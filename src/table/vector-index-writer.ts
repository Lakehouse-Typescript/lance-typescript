import { appendValues } from '../append-values.js';
import { LanceError } from '../errors.js';
import type { LanceFieldDescriptor, LanceSchemaDescriptor } from '../file/descriptor.js';
import { FIXED_SIZE_LIST_ITEM_NULLABILITY_METADATA_KEY } from '../file/fixed-size-list.js';
import { encodeFloat16 } from '../file/float16.js';
import { writePartitionedVectorFile, writePrimitiveLanceFile, type LancePrimitiveColumnValue } from '../file/primitive-writer.js';
import { concatBytes, encodePackedUint64, encodeProtoBytes, encodeProtoInt32, encodeProtoString, encodeProtoUint } from '../protobuf/writer.js';
import type { LanceVectorMetric } from './vector-index-search.js';
import { lanceCosineDistance, normalizeLanceVector } from './vector-math.js';
import {
  encodeLancePcaModel,
  projectLancePcaVector,
  trainLancePcaModel,
  type LancePcaModel,
  type LancePcaParams,
} from './vector-pca.js';

export interface LanceVectorIndexRow {
  /** Value stored in _rowid, which is a physical address on standard tables. */
  readonly rowAddress: bigint;
  readonly vector: readonly number[];
}

export interface BuildLanceIvfFlatIndexSegmentInput {
  readonly uuid: Uint8Array;
  readonly name: string;
  readonly field: LanceFieldDescriptor;
  readonly datasetVersion: bigint;
  readonly fragmentBitmap: Uint8Array;
  readonly rows: readonly LanceVectorIndexRow[];
  readonly stableRowIds?: boolean;
  readonly metric: LanceVectorMetric;
  readonly numPartitions: number;
  readonly targetPartitionSize: number;
  readonly maxIterations: number;
  readonly sampleRate: number;
  readonly seed: number;
  readonly hnsw?: LanceHnswBuildParams;
}

export interface BuildLanceIvfPqIndexSegmentInput extends BuildLanceIvfFlatIndexSegmentInput {
  readonly numBits: 4 | 8;
  readonly numSubVectors: number;
}

export interface BuildLanceIvfSqIndexSegmentInput extends BuildLanceIvfFlatIndexSegmentInput {
  readonly numBits: 8;
}

export type LanceRqRotationType = 'fast' | 'matrix';

export interface LanceHnswBuildParams {
  readonly maxConnections: number;
  readonly constructionEf: number;
  readonly maxLevel: number;
}

export interface BuildLanceIvfRqIndexSegmentInput extends BuildLanceIvfFlatIndexSegmentInput {
  readonly numBits: number;
  readonly rotationType: LanceRqRotationType;
  readonly pca?: LancePcaParams;
  readonly trainedPcaModel?: LancePcaModel;
}

export interface LanceRqRotation {
  readonly type: LanceRqRotationType;
  readonly matrix?: readonly number[];
  readonly signs?: Uint8Array;
}

export interface LanceIvfFlatIndexSegment {
  readonly indexFileContents: Uint8Array;
  readonly auxiliaryFileContents: Uint8Array;
  readonly metadata: Uint8Array;
}

interface FixedSizeListType {
  readonly itemType: string;
  readonly dimension: number;
}

function fixedSizeListType(logicalType: string): FixedSizeListType | undefined {
  const match = /^fixed_size_list:(.+):(\d+)$/u.exec(logicalType);
  if (match === null) return undefined;
  const dimension = Number(match[2]);
  if (!Number.isSafeInteger(dimension) || dimension < 1) {
    throw new LanceError('INVALID_ARGUMENT', 'Vector dimension must be a positive safe integer');
  }
  return { itemType: match[1]!, dimension };
}

function metadataField(
  id: number,
  name: string,
  logicalType: string,
  nullable: boolean,
  metadata: ReadonlyMap<string, Uint8Array> = new Map(),
): LanceFieldDescriptor {
  return { id, parentId: -1, name, logicalType, nullable, kind: 'leaf', metadata };
}

export const VECTOR_ROW_ID_KIND = 'lance-typescript:row-id-kind';

function vectorRowIdField(input: BuildLanceIvfFlatIndexSegmentInput): LanceFieldDescriptor {
  // Earlier V3/V4 files also named their physical address column _rowid.
  const metadata = input.stableRowIds ? new Map([[VECTOR_ROW_ID_KIND, new TextEncoder().encode('stable')]]) : undefined;
  return metadataField(0, '_rowid', 'uint64', true, metadata);
}

function encodeTensor(values: readonly (readonly number[])[], useFloat64: boolean): Uint8Array {
  const dimension = values[0]?.length ?? 0;
  const bytesPerValue = useFloat64 ? 8 : 4;
  const data = new Uint8Array(values.length * dimension * bytesPerValue);
  const view = new DataView(data.buffer);
  let offset = 0;
  for (const row of values) {
    for (const value of row) {
      if (!Number.isFinite(value)) {
        throw new LanceError('INVALID_ARGUMENT', 'IVF centroids must contain finite values');
      }
      if (useFloat64) {
        view.setFloat64(offset, value, true);
      } else {
        view.setFloat32(offset, value, true);
        if (!Number.isFinite(view.getFloat32(offset, true))) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'IVF centroid exceeds the Float32 tensor range');
        }
      }
      offset += bytesPerValue;
    }
  }
  return concatBytes([
    encodeProtoUint(1, useFloat64 ? 3n : 2n),
    encodePackedUint64(2, [BigInt(values.length), BigInt(dimension)]),
    encodeProtoBytes(3, data),
  ]);
}

function numberToBfloat16(value: number): number {
  const bits = new Uint32Array(new Float32Array([value]).buffer)[0]!;
  if ((bits & 0x7f80_0000) === 0x7f80_0000 && (bits & 0x007f_ffff) !== 0) {
    return (bits >>> 16) | 0x40;
  }
  return (bits + 0x7fff + ((bits >>> 16) & 1)) >>> 16;
}

function bfloat16ToNumber(bits: number): number {
  const view = new DataView(new ArrayBuffer(4));
  view.setUint32(0, bits << 16, true);
  return view.getFloat32(0, true);
}

function roundToBfloat16(value: number): number {
  return bfloat16ToNumber(numberToBfloat16(value));
}

function normalizeBfloat16Rows<T extends {
  readonly field: LanceFieldDescriptor;
  readonly rows: readonly LanceVectorIndexRow[];
}>(input: T): T {
  if (fixedSizeListType(input.field.logicalType)?.itemType !== 'lance.bfloat16') return input;
  return {
    ...input,
    rows: input.rows.map((row) => ({ ...row, vector: row.vector.map(roundToBfloat16) })),
  } as T;
}

function vectorForStorage(vector: readonly number[], itemType: string): readonly (number | Uint8Array)[] {
  if (itemType !== 'lance.bfloat16') return [...vector];
  return vector.map((value) => {
    const bits = numberToBfloat16(value);
    return Uint8Array.of(bits & 0xff, bits >>> 8);
  });
}

function float16ToNumber(half: number): number {
  const sign = (half & 0x8000) === 0 ? 1 : -1;
  const exponent = (half >>> 10) & 0x1f;
  const mantissa = half & 0x03ff;
  if (exponent === 0) return sign * Math.pow(2, -14) * (mantissa / 1024);
  if (exponent === 0x1f) return mantissa === 0 ? sign * Infinity : Number.NaN;
  return sign * Math.pow(2, exponent - 15) * (1 + mantissa / 1024);
}

function roundToPqStorageType(value: number, itemType: string): number {
  if (itemType === 'lance.bfloat16') return roundToBfloat16(value);
  if (itemType === 'float16' || itemType === 'halffloat') {
    return float16ToNumber(encodeFloat16(value));
  }
  if (itemType === 'float64' || itemType === 'double') return value;
  return Math.fround(value);
}

function encodePqTensor(
  values: readonly number[],
  numCentroids: number,
  dimension: number,
  itemType: string,
): Uint8Array {
  const useBfloat16 = itemType === 'lance.bfloat16';
  const useFloat16 = itemType === 'float16' || itemType === 'halffloat';
  const useFloat64 = itemType === 'float64' || itemType === 'double';
  const bytesPerValue = useBfloat16 || useFloat16 ? 2 : useFloat64 ? 8 : 4;
  const data = new Uint8Array(values.length * bytesPerValue);
  const view = new DataView(data.buffer);
  for (let index = 0; index < values.length; index += 1) {
    const value = values[index]!;
    if (!Number.isFinite(value)) {
      throw new LanceError('INVALID_ARGUMENT', 'PQ codebook must contain finite values');
    }
    const offset = index * bytesPerValue;
    if (useBfloat16) {
      view.setUint16(offset, numberToBfloat16(value), true);
    } else if (useFloat16) {
      const half = encodeFloat16(value);
      if ((half & 0x7c00) === 0x7c00) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'PQ codebook exceeds the Float16 tensor range');
      }
      view.setUint16(offset, half, true);
    } else if (useFloat64) {
      view.setFloat64(offset, value, true);
    } else {
      view.setFloat32(offset, value, true);
      if (!Number.isFinite(view.getFloat32(offset, true))) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'PQ codebook exceeds the Float32 tensor range');
      }
    }
  }
  return concatBytes([
    encodeProtoUint(1, useBfloat16 ? 0n : useFloat16 ? 1n : useFloat64 ? 3n : 2n),
    encodePackedUint64(2, [BigInt(numCentroids), BigInt(dimension)]),
    encodeProtoBytes(3, data),
  ]);
}

function rqFloatType(itemType: string): 'bfloat16' | 'float16' | 'float32' | 'float64' {
  if (itemType === 'lance.bfloat16') return 'bfloat16';
  if (itemType === 'float16' || itemType === 'halffloat') return 'float16';
  if (itemType === 'float64' || itemType === 'double') return 'float64';
  return 'float32';
}

function encodeRqRotationTensor(
  matrix: readonly number[],
  dimension: number,
  itemType: string,
): Uint8Array {
  const type = rqFloatType(itemType);
  const bytesPerValue = type === 'bfloat16' || type === 'float16' ? 2 : type === 'float64' ? 8 : 4;
  const data = new Uint8Array(matrix.length * bytesPerValue);
  const view = new DataView(data.buffer);
  for (let index = 0; index < matrix.length; index += 1) {
    const value = matrix[index]!;
    if (!Number.isFinite(value)) {
      throw new LanceError('INVALID_ARGUMENT', 'IVF_RQ rotation matrix must contain finite values');
    }
    const offset = index * bytesPerValue;
    if (type === 'bfloat16') {
      view.setUint16(offset, numberToBfloat16(value), true);
    } else if (type === 'float16') {
      const half = encodeFloat16(value);
      if ((half & 0x7c00) === 0x7c00) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'IVF_RQ rotation matrix exceeds the Float16 tensor range');
      }
      view.setUint16(offset, half, true);
    } else if (type === 'float64') {
      view.setFloat64(offset, value, true);
    } else {
      view.setFloat32(offset, value, true);
      if (!Number.isFinite(view.getFloat32(offset, true))) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'IVF_RQ rotation matrix exceeds the Float32 tensor range');
      }
    }
  }
  const typeCode = type === 'bfloat16' ? 0n : type === 'float16' ? 1n : type === 'float64' ? 3n : 2n;
  return concatBytes([
    encodeProtoUint(1, typeCode),
    encodePackedUint64(2, [BigInt(dimension), BigInt(dimension)]),
    encodeProtoBytes(3, data),
  ]);
}

function randomRqFastSigns(dimension: number, seed: number): Uint8Array {
  const random = seededRandom(seed);
  const bytesPerRound = Math.ceil(dimension / 8);
  return Uint8Array.from({ length: bytesPerRound * 4 }, () => Math.floor(random() * 256));
}

function randomRqMatrix(dimension: number, seed: number, itemType: string): number[] {
  const random = seededRandom(seed);
  const permutation = Array.from({ length: dimension }, (_, index) => index);
  for (let index = dimension - 1; index > 0; index -= 1) {
    const swapIndex = Math.floor(random() * (index + 1));
    [permutation[index], permutation[swapIndex]] = [permutation[swapIndex]!, permutation[index]!];
  }
  const signs = Array.from({ length: dimension }, () => random() < 0.5 ? -1 : 1);
  const matrix = new Array<number>(dimension * dimension);
  const baseScale = Math.sqrt(2 / dimension);
  for (let row = 0; row < dimension; row += 1) {
    const scale = row === 0 ? Math.sqrt(1 / dimension) : baseScale;
    for (let column = 0; column < dimension; column += 1) {
      const value = scale * Math.cos(Math.PI * row * (permutation[column]! + 0.5) / dimension) * signs[column]!;
      matrix[row * dimension + column] = roundToPqStorageType(value, itemType);
    }
  }
  return matrix;
}

function fwhtRqRange(values: number[], start: number, length: number): void {
  let half = 1;
  while (half < length) {
    const step = half * 2;
    for (let block = start; block < start + length; block += step) {
      for (let index = 0; index < half; index += 1) {
        const left = values[block + index]!;
        const right = values[block + index + half]!;
        values[block + index] = Math.fround(left + right);
        values[block + index + half] = Math.fround(left - right);
      }
    }
    half = step;
  }
}

function applyRqFastRotation(vector: readonly number[], signs: Uint8Array): number[] {
  const dimension = vector.length;
  const bytesPerRound = Math.ceil(dimension / 8);
  if (signs.length !== bytesPerRound * 4) {
    throw new LanceError('CORRUPT_FILE', 'IVF_RQ fast rotation signs have an invalid length');
  }
  const output = vector.map((value) => Math.fround(value));
  if (dimension === 0) return output;
  const truncDimension = 2 ** Math.floor(Math.log2(dimension));
  const scale = 1 / Math.sqrt(truncDimension);
  const rounds = 4;
  for (let round = 0; round < rounds; round += 1) {
    const signsStart = round * bytesPerRound;
    for (let index = 0; index < dimension; index += 1) {
      if (((signs[signsStart + Math.floor(index / 8)]! >>> (index % 8)) & 1) !== 0) {
        output[index] = Math.fround(-output[index]!);
      }
    }
    if (truncDimension === dimension) {
      fwhtRqRange(output, 0, dimension);
      for (let index = 0; index < dimension; index += 1) {
        output[index] = Math.fround(output[index]! * scale);
      }
      continue;
    }
    const start = dimension - truncDimension;
    const transformStart = round % 2 === 0 ? 0 : start;
    fwhtRqRange(output, transformStart, truncDimension);
    for (let index = transformStart; index < transformStart + truncDimension; index += 1) {
      output[index] = Math.fround(output[index]! * scale);
    }
    const half = Math.floor(dimension / 2);
    for (let index = 0; index < half; index += 1) {
      const left = output[index]!;
      const right = output[half + index]!;
      output[index] = Math.fround(left + right);
      output[half + index] = Math.fround(left - right);
    }
  }
  if (truncDimension !== dimension) {
    for (let index = 0; index < dimension; index += 1) output[index] = Math.fround(output[index]! * 0.25);
  }
  return output;
}

export function rotateLanceRqVector(vector: readonly number[], rotation: LanceRqRotation): number[] {
  if (rotation.type === 'fast') {
    if (rotation.signs === undefined) {
      throw new LanceError('CORRUPT_FILE', 'IVF_RQ fast rotation metadata has no signs');
    }
    return applyRqFastRotation(vector, rotation.signs);
  }
  const dimension = vector.length;
  if (rotation.matrix === undefined || rotation.matrix.length !== dimension * dimension) {
    throw new LanceError('CORRUPT_FILE', 'IVF_RQ rotation matrix has an invalid shape');
  }
  const output = new Array<number>(dimension);
  for (let row = 0; row < dimension; row += 1) {
    let value = 0;
    const start = row * dimension;
    for (let column = 0; column < dimension; column += 1) {
      value += rotation.matrix[start + column]! * vector[column]!;
    }
    output[row] = Math.fround(value);
  }
  return output;
}

function packRqTopPlane(values: readonly number[], bit: number): Uint8Array {
  let plane = 0n;
  for (let group = 0; group < 4; group += 1) {
    for (let index = 0; index < 16; index += 1) {
      const value = (values[16 * group + index]! >>> bit) & 1;
      const bitPosition = 8 * (index % 8) + 2 * group + Math.floor(index / 8);
      plane |= BigInt(value) << BigInt(bitPosition);
    }
  }
  const packed = new Uint8Array(8);
  for (let index = 0; index < packed.length; index += 1) {
    packed[index] = Number((plane >> BigInt(8 * index)) & 0xffn);
  }
  return packed;
}

function packRqBlock(values: readonly number[], exBits: number): Uint8Array {
  const packed = new Uint8Array(8 * exBits);
  if (exBits === 1) {
    for (let byte = 0; byte < 8; byte += 1) {
      for (let bit = 0; bit < 8; bit += 1) {
        packed[byte] = packed[byte]! | ((values[8 * byte + bit]! & 1) << bit);
      }
    }
  } else if (exBits === 2 || exBits === 3) {
    for (let index = 0; index < 16; index += 1) {
      packed[index] = (values[index]! & 3) |
        ((values[16 + index]! & 3) << 2) |
        ((values[32 + index]! & 3) << 4) |
        ((values[48 + index]! & 3) << 6);
    }
    if (exBits === 3) packed.set(packRqTopPlane(values, 2), 16);
  } else if (exBits === 4) {
    for (let group = 0; group < 4; group += 1) {
      for (let index = 0; index < 8; index += 1) {
        packed[8 * group + index] = (values[16 * group + index]! & 15) |
          ((values[16 * group + 8 + index]! & 15) << 4);
      }
    }
  } else if (exBits === 5) {
    for (let index = 0; index < 16; index += 1) {
      packed[index] = (values[index]! & 15) | ((values[16 + index]! & 15) << 4);
      packed[16 + index] = (values[32 + index]! & 15) | ((values[48 + index]! & 15) << 4);
    }
    packed.set(packRqTopPlane(values, 4), 32);
  } else if (exBits === 6 || exBits === 7) {
    for (let group = 0; group < 3; group += 1) {
      for (let index = 0; index < 16; index += 1) {
        packed[16 * group + index] = (values[16 * group + index]! & 63) |
          (((values[48 + index]! >>> (2 * group)) & 3) << 6);
      }
    }
    if (exBits === 7) packed.set(packRqTopPlane(values, 6), 48);
  } else if (exBits === 8) {
    packed.set(values);
  } else {
    throw new LanceError('INVALID_ARGUMENT', 'IVF_RQ ex-code width must be between 1 and 8 bits');
  }
  return packed;
}

function packBlockedRqExCodes(values: readonly number[], exBits: number): number[] {
  const bytesPerBlock = 8 * exBits;
  const output = new Uint8Array(Math.ceil(values.length / 64) * bytesPerBlock);
  for (let block = 0; block * bytesPerBlock < output.length; block += 1) {
    const blockValues = new Array<number>(64).fill(0);
    const start = block * 64;
    for (let index = 0; index < 64 && start + index < values.length; index += 1) {
      blockValues[index] = values[start + index]!;
    }
    output.set(packRqBlock(blockValues, exBits), block * bytesPerBlock);
  }
  return [...output];
}

function quantizeRqExCodes(rotatedResidual: readonly number[], exBits: number): {
  readonly values: number[];
  readonly residualDot: number;
} {
  const normSquared = rotatedResidual.reduce((sum, value) => sum + value * value, 0);
  const maxCode = 2 ** exBits - 1;
  const bias = -(2 ** exBits - 0.5);
  if (normSquared <= Number.EPSILON || !Number.isFinite(normSquared)) {
    return { values: new Array<number>(rotatedResidual.length).fill(0), residualDot: 0 };
  }
  const norm = Math.sqrt(normSquared);
  let maxNormalized = 0;
  for (const value of rotatedResidual) maxNormalized = Math.max(maxNormalized, Math.abs(value) / norm);
  const tightStart = [0, 0.15, 0.20, 0.52, 0.59, 0.71, 0.75, 0.77, 0.81][exBits]!;
  const scale = ((maxCode + 10) / maxNormalized) * tightStart;
  const values = new Array<number>(rotatedResidual.length);
  let residualDot = 0;
  for (let index = 0; index < rotatedResidual.length; index += 1) {
    const residual = rotatedResidual[index]!;
    let code = Math.floor(scale * Math.abs(residual) / norm + 1e-5);
    code = Math.min(maxCode, Math.max(0, code));
    const sign = residual >= 0 && !Object.is(residual, -0) ? 1 : 0;
    if (sign === 0) code = (~code) & maxCode;
    values[index] = code;
    const factor = sign * (2 ** exBits) + code + bias;
    residualDot += residual * factor;
  }
  return { values, residualDot: Math.fround(residualDot) };
}

function vectorDistance(
  left: readonly number[],
  right: readonly number[],
  metric: LanceVectorMetric,
): number {
  if (metric === 'cosine') return lanceCosineDistance(left, right);
  if (metric === 'dot') {
    let dot = 0;
    for (let index = 0; index < left.length; index += 1) dot += left[index]! * right[index]!;
    return 1 - dot;
  }
  let squaredDistance = 0;
  for (let index = 0; index < left.length; index += 1) {
    const delta = left[index]! - right[index]!;
    squaredDistance += delta * delta;
  }
  return squaredDistance;
}

function seededRandom(seed: number): () => number {
  let state = seed >>> 0;
  if (state === 0) state = 0x6d2b79f5;
  return () => {
    state ^= state << 13;
    state ^= state >>> 17;
    state ^= state << 5;
    return (state >>> 0) / 0x1_0000_0000;
  };
}

function sampleRows(
  rows: readonly LanceVectorIndexRow[],
  count: number,
  random: () => number,
): readonly LanceVectorIndexRow[] {
  if (count >= rows.length) return rows;
  const selected = new Set<number>();
  for (let index = rows.length - count; index < rows.length; index += 1) {
    const candidate = Math.floor(random() * (index + 1));
    selected.add(selected.has(candidate) ? index : candidate);
  }
  return [...selected]
    .sort((left, right) => left - right)
    .map((index) => rows[index]!);
}

function nearestCentroid(
  vector: readonly number[],
  centroids: readonly (readonly number[])[],
  metric: LanceVectorMetric,
): number {
  if (metric === 'l2') {
    let bestIndex = 0;
    let bestDistance = Infinity;
    for (let index = 0; index < centroids.length; index += 1) {
      const centroid = centroids[index]!;
      let distance = 0;
      for (let coordinate = 0; coordinate < vector.length; coordinate += 1) {
        const delta = vector[coordinate]! - centroid[coordinate]!;
        distance += delta * delta;
        if (distance >= bestDistance) break;
      }
      if (distance < bestDistance) {
        bestIndex = index;
        bestDistance = distance;
      }
    }
    return bestIndex;
  }
  let bestIndex = 0;
  let bestDistance = vectorDistance(vector, centroids[0]!, metric);
  if (!Number.isFinite(bestDistance)) bestDistance = Infinity;
  for (let index = 1; index < centroids.length; index += 1) {
    let distance = vectorDistance(vector, centroids[index]!, metric);
    if (!Number.isFinite(distance)) distance = Infinity;
    if (distance < bestDistance) {
      bestDistance = distance;
      bestIndex = index;
    }
  }
  return bestIndex;
}

function normalizeCentroid(centroid: number[]): void {
  const normalized = normalizeLanceVector(centroid);
  for (let index = 0; index < centroid.length; index += 1) {
    centroid[index] = normalized[index]!;
  }
}

function trainCentroids(input: BuildLanceIvfFlatIndexSegmentInput, dimension: number): number[][] {
  const maximumSampleRows = 65_536;
  const sampleCount = Math.min(
    input.rows.length,
    input.numPartitions * input.sampleRate,
    maximumSampleRows,
  );
  const random = seededRandom(input.seed);
  const samples = [...sampleRows(input.rows, sampleCount, random)];
  if (samples.length < input.numPartitions) {
    throw new LanceError('INVALID_ARGUMENT', 'Vector index partition count exceeds the number of finite vectors');
  }
  for (let index = samples.length - 1; index > 0; index -= 1) {
    const swapIndex = Math.floor(random() * (index + 1));
    [samples[index], samples[swapIndex]] = [samples[swapIndex]!, samples[index]!];
  }
  const centroids = samples.slice(0, input.numPartitions).map((row) => [...row.vector]);
  let sumScale = 1;
  if (input.metric === 'cosine') {
    let maximum = 0;
    for (const row of samples) {
      for (const value of row.vector) maximum = Math.max(maximum, Math.abs(value));
    }
    if (maximum > Number.MAX_VALUE / samples.length / 2) sumScale = maximum;
  }

  for (let iteration = 0; iteration < input.maxIterations; iteration += 1) {
    const sums = new Float64Array(input.numPartitions * dimension);
    const counts = new Uint32Array(input.numPartitions);
    for (const row of samples) {
      const partition = nearestCentroid(row.vector, centroids, input.metric);
      counts[partition] = counts[partition]! + 1;
      const start = partition * dimension;
      for (let coordinate = 0; coordinate < dimension; coordinate += 1) {
        sums[start + coordinate] = sums[start + coordinate]! + row.vector[coordinate]! / sumScale;
      }
    }

    let movement = 0;
    for (let partition = 0; partition < input.numPartitions; partition += 1) {
      const count = counts[partition]!;
      if (count === 0) continue;
      const start = partition * dimension;
      const centroid = centroids[partition]!;
      const next = new Array<number>(dimension);
      for (let coordinate = 0; coordinate < dimension; coordinate += 1) {
        const value = (sums[start + coordinate]! / count) * sumScale;
        const delta = value - centroid[coordinate]!;
        movement += delta * delta;
        next[coordinate] = value;
      }
      if (input.metric === 'cosine') normalizeCentroid(next);
      centroids[partition] = next;
    }
    if (movement <= 1e-12) break;
  }
  return centroids;
}

function metricNumber(metric: LanceVectorMetric): bigint {
  return metric === 'cosine' ? 1n : metric === 'dot' ? 2n : 0n;
}

function encodeIndexFile(path: string, sizeBytes: bigint): Uint8Array {
  return concatBytes([
    encodeProtoString(1, path),
    encodeProtoUint(2, sizeBytes),
    encodeProtoUint(3, 0n),
  ]);
}

function encodeVectorIndexDetails(
  metric: LanceVectorMetric,
  targetPartitionSize: number,
  pq?: { readonly numBits: number; readonly numSubVectors: number },
  sq?: { readonly numBits: 8 },
  rq?: { readonly numBits: number; readonly rotationType: LanceRqRotationType },
  hnsw?: LanceHnswBuildParams,
): Uint8Array {
  const details = concatBytes([
    encodeProtoUint(1, metricNumber(metric)),
    encodeProtoUint(2, BigInt(targetPartitionSize)),
    ...(hnsw === undefined
      ? []
      : [encodeProtoBytes(3, concatBytes([
        encodeProtoUint(1, BigInt(hnsw.maxConnections)),
        encodeProtoUint(2, BigInt(hnsw.constructionEf)),
        encodeProtoUint(3, BigInt(hnsw.maxLevel)),
      ]))]),
    ...(rq !== undefined
      ? [encodeProtoBytes(6, concatBytes([
        encodeProtoUint(1, BigInt(rq.numBits)),
        encodeProtoUint(2, rq.rotationType === 'matrix' ? 1n : 0n),
      ]))]
      : sq !== undefined
      ? [encodeProtoBytes(5, encodeProtoUint(1, BigInt(sq.numBits)))]
      : pq !== undefined
        ? [encodeProtoBytes(4, concatBytes([
          encodeProtoUint(1, BigInt(pq.numBits)),
          encodeProtoUint(2, BigInt(pq.numSubVectors)),
        ]))]
        : [encodeProtoBytes(8, new Uint8Array(0))]),
  ]);
  return concatBytes([
    encodeProtoString(1, 'type.googleapis.com/lance.index.pb.VectorIndexDetails'),
    encodeProtoBytes(2, details),
  ]);
}

function encodeIndexMetadata(input: {
  readonly uuid: Uint8Array;
  readonly fieldId: number;
  readonly name: string;
  readonly datasetVersion: bigint;
  readonly fragmentBitmap: Uint8Array;
  readonly targetPartitionSize: number;
  readonly metric: LanceVectorMetric;
  readonly pq?: { readonly numBits: number; readonly numSubVectors: number };
  readonly sq?: { readonly numBits: 8 };
  readonly rq?: { readonly numBits: number; readonly rotationType: LanceRqRotationType };
  readonly hnsw?: LanceHnswBuildParams;
  readonly indexVersion?: 3 | 4;
  readonly indexFileSize: bigint;
  readonly auxiliaryFileSize: bigint;
}): Uint8Array {
  return concatBytes([
    encodeProtoBytes(1, encodeProtoBytes(1, input.uuid)),
    encodeProtoInt32(2, input.fieldId),
    encodeProtoString(3, input.name),
    encodeProtoUint(4, input.datasetVersion),
    encodeProtoBytes(5, input.fragmentBitmap),
    encodeProtoBytes(6, encodeVectorIndexDetails(
      input.metric,
      input.targetPartitionSize,
      input.pq,
      input.sq,
      input.rq,
      input.hnsw,
    )),
    encodeProtoUint(7, BigInt(input.indexVersion ?? 3)),
    encodeProtoUint(8, BigInt(Date.now())),
    encodeProtoBytes(10, encodeIndexFile('index.idx', input.indexFileSize)),
    encodeProtoBytes(10, encodeIndexFile('auxiliary.idx', input.auxiliaryFileSize)),
  ]);
}

function floatFieldMetadata(field: LanceFieldDescriptor): ReadonlyMap<string, Uint8Array> {
  const itemNullability = field.metadata.get(FIXED_SIZE_LIST_ITEM_NULLABILITY_METADATA_KEY);
  return itemNullability === undefined
    ? new Map()
    : new Map([[FIXED_SIZE_LIST_ITEM_NULLABILITY_METADATA_KEY, itemNullability]]);
}

export function buildLanceIvfFlatIndexSegment(
  input: BuildLanceIvfFlatIndexSegmentInput,
): LanceIvfFlatIndexSegment {
  input = normalizeBfloat16Rows(input);
  const vectorType = fixedSizeListType(input.field.logicalType);
  if (vectorType === undefined) {
    throw new LanceError('INVALID_ARGUMENT', 'IVF_FLAT requires a FixedSizeList vector field');
  }
  if (input.rows.length === 0) {
    throw new LanceError('INVALID_ARGUMENT', 'IVF_FLAT requires at least one finite non-null vector');
  }
  if (!Number.isInteger(input.numPartitions) || input.numPartitions < 1 || input.numPartitions > 4096) {
    throw new LanceError('INVALID_ARGUMENT', 'IVF partition count must be between 1 and 4096');
  }
  if (input.rows.some((row) => row.vector.length !== vectorType.dimension ||
      row.vector.some((value) => !Number.isFinite(value)))) {
    throw new LanceError('INVALID_ARGUMENT', 'IVF_FLAT rows must contain finite vectors of the indexed dimension');
  }

  const centroids = trainCentroids(input, vectorType.dimension);
  const partitions: LanceVectorIndexRow[][] = Array.from(
    { length: input.numPartitions },
    () => [],
  );
  for (const row of input.rows) {
    partitions[nearestCentroid(row.vector, centroids, input.metric)]!.push(row);
  }
  for (const partition of partitions) {
    partition.sort((left, right) =>
      left.rowAddress < right.rowAddress ? -1 : left.rowAddress > right.rowAddress ? 1 : 0);
  }

  const auxiliaryOffsets: bigint[] = [];
  const auxiliaryLengths: bigint[] = [];
  let nextAuxiliaryOffset = 0n;
  for (const partition of partitions) {
    if (partition.length > 0xffff_ffff) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'An IVF partition exceeds the Lance uint32 row limit');
    }
    auxiliaryOffsets.push(nextAuxiliaryOffset);
    auxiliaryLengths.push(BigInt(partition.length));
    nextAuxiliaryOffset += BigInt(partition.length);
  }

  let indexFileContents: Uint8Array;
  if (input.hnsw === undefined) {
    const indexSchema: LanceSchemaDescriptor = {
      fields: [metadataField(0, '__flat_marker', 'uint64', true)],
      metadata: new Map([
        ['lance:index', new TextEncoder().encode(JSON.stringify({
          type: 'IVF_FLAT',
          distance_type: input.metric,
        }))],
        ['lance:ivf', new TextEncoder().encode('1')],
        ['lance:flat', new TextEncoder().encode(JSON.stringify(
          partitions.map(() => ''),
        ))],
      ]),
    };
    const ivfBuffer = concatBytes([
      encodePackedUint64(2, auxiliaryOffsets),
      encodePackedUint64(3, auxiliaryLengths),
      encodeProtoBytes(4, encodeTensor(
        centroids,
        vectorType.itemType === 'float64' || vectorType.itemType === 'double',
      )),
    ]);
    indexFileContents = writePrimitiveLanceFile({
      schema: indexSchema,
      columns: [{ fieldId: 0, values: [] }],
      globalBuffers: [ivfBuffer],
      version: { major: 2, minor: 2 },
    });
  } else {
    const graphIndex = encodeHnswIndexFile(
      'IVF_HNSW_FLAT', input, vectorType, centroids, partitions,
    );
    indexFileContents = graphIndex.contents;
  }

  const flatMetadata = floatFieldMetadata(input.field);
  const auxiliarySchema: LanceSchemaDescriptor = {
    fields: [
      vectorRowIdField(input),
      metadataField(1, 'flat', input.field.logicalType, true, flatMetadata),
    ],
    metadata: new Map([
      ['distance_type', new TextEncoder().encode(input.metric)],
      ['lance:ivf', new TextEncoder().encode('1')],
      ['storage_metadata', new TextEncoder().encode(JSON.stringify([
        JSON.stringify({ dim: vectorType.dimension }),
      ]))],
    ]),
  };
  const { itemType } = vectorType;
  function* partitionColumns() {
    for (const partition of partitions) {
      if (partition.length === 0) continue;
      yield [
        { fieldId: 0, values: partition.map((row) => row.rowAddress) },
        { fieldId: 1, values: partition.map((row) => vectorForStorage(row.vector, itemType)) },
      ];
    }
  }
  const auxiliaryFileContents = writePartitionedVectorFile({
    schema: auxiliarySchema,
    globalBuffers: [concatBytes([
      encodePackedUint64(2, auxiliaryOffsets),
      encodePackedUint64(3, auxiliaryLengths),
    ])],
    version: { major: 2, minor: 2 },
  }, partitionColumns());

  return {
    indexFileContents,
    auxiliaryFileContents,
    metadata: encodeIndexMetadata({
      uuid: input.uuid,
      fieldId: input.field.id,
      name: input.name,
      datasetVersion: input.datasetVersion,
      fragmentBitmap: input.fragmentBitmap,
      targetPartitionSize: input.targetPartitionSize,
      metric: input.metric,
      ...(input.hnsw === undefined ? {} : { hnsw: input.hnsw }),
      indexFileSize: BigInt(indexFileContents.byteLength),
      auxiliaryFileSize: BigInt(auxiliaryFileContents.byteLength),
    }),
  };
}

interface LanceHnswCandidate {
  readonly id: number;
  readonly distance: number;
}

interface LanceHnswNode {
  readonly neighbors: number[][];
}

interface LanceHnswPartitionGraph {
  readonly entryPoint: number;
  readonly levelOffsets: readonly number[];
  readonly vectorIds: readonly number[];
  readonly neighborRows: readonly (readonly number[])[];
  readonly distanceRows: readonly (readonly number[])[];
}

function vectorIndexDistance(
  left: readonly number[],
  right: readonly number[],
  metric: LanceVectorMetric,
): number {
  if (metric === 'cosine') {
    const distance = lanceCosineDistance(left, right);
    return Number.isNaN(distance) ? 1 : distance;
  }
  if (metric === 'dot') {
    let dot = 0;
    for (let index = 0; index < left.length; index += 1) dot += left[index]! * right[index]!;
    return 1 - dot;
  }
  let squaredDistance = 0;
  for (let index = 0; index < left.length; index += 1) {
    const delta = left[index]! - right[index]!;
    squaredDistance += delta * delta;
  }
  return squaredDistance;
}

function compareHnswCandidates(left: LanceHnswCandidate, right: LanceHnswCandidate): number {
  return left.distance - right.distance || left.id - right.id;
}

function insertHnswCandidate(
  queue: LanceHnswCandidate[],
  candidate: LanceHnswCandidate,
  maximumSize?: number,
): void {
  let low = 0;
  let high = queue.length;
  while (low < high) {
    const middle = low + ((high - low) >>> 1);
    if (compareHnswCandidates(queue[middle]!, candidate) <= 0) low = middle + 1;
    else high = middle;
  }
  queue.splice(low, 0, candidate);
  if (maximumSize !== undefined && queue.length > maximumSize) queue.pop();
}

function pushHnswCandidate(queue: LanceHnswCandidate[], candidate: LanceHnswCandidate): void {
  let index = queue.length;
  queue.push(candidate);
  while (index > 0) {
    const parent = (index - 1) >>> 1;
    if (compareHnswCandidates(queue[parent]!, candidate) <= 0) break;
    queue[index] = queue[parent]!;
    index = parent;
  }
  queue[index] = candidate;
}

function popHnswCandidate(queue: LanceHnswCandidate[]): LanceHnswCandidate {
  const first = queue[0]!;
  const last = queue.pop()!;
  if (queue.length === 0) return first;
  let index = 0;
  while (index * 2 + 1 < queue.length) {
    let child = index * 2 + 1;
    if (child + 1 < queue.length && compareHnswCandidates(queue[child + 1]!, queue[child]!) < 0) child++;
    if (compareHnswCandidates(last, queue[child]!) <= 0) break;
    queue[index] = queue[child]!;
    index = child;
  }
  queue[index] = last;
  return first;
}

function searchHnswLayer(
  distance: (left: number, right: number) => number,
  nodes: readonly LanceHnswNode[],
  query: number,
  entryPoint: number,
  level: number,
  effort: number,
  visited: Uint32Array,
  visitId: number,
): LanceHnswCandidate[] {
  const entry = {
    id: entryPoint,
    distance: distance(query, entryPoint),
  };
  const candidates = [entry];
  const results = [entry];
  visited[entryPoint] = visitId;
  while (candidates.length > 0) {
    const current = popHnswCandidate(candidates);
    const worst = results[results.length - 1]!;
    if (results.length >= effort && compareHnswCandidates(current, worst) > 0) break;
    for (const neighbor of nodes[current.id]!.neighbors[level] ?? []) {
      if (visited[neighbor] === visitId) continue;
      visited[neighbor] = visitId;
      const candidate = {
        id: neighbor,
        distance: distance(query, neighbor),
      };
      if (results.length >= effort &&
          compareHnswCandidates(candidate, results[results.length - 1]!) >= 0) continue;
      pushHnswCandidate(candidates, candidate);
      insertHnswCandidate(results, candidate, effort);
    }
  }
  return results;
}

function selectHnswNeighbors(
  distance: (left: number, right: number) => number,
  candidates: readonly LanceHnswCandidate[],
  maximumConnections: number,
): number[] {
  // Layer search and reverse-link pruning both supply unique, ranked IDs.
  const selected: number[] = [];
  const deferred: number[] = [];
  for (const candidate of candidates) {
    if (selected.length === maximumConnections) break;
    let diverse = true;
    for (const neighbor of selected) {
      if (!(distance(candidate.id, neighbor) >= candidate.distance)) {
        diverse = false;
        break;
      }
    }
    if (diverse) selected.push(candidate.id);
    else if (deferred.length < maximumConnections) deferred.push(candidate.id);
  }
  for (const id of deferred) {
    if (selected.length >= maximumConnections) break;
    selected.push(id);
  }
  return selected;
}

function connectHnswLevelZero(
  vectors: readonly (readonly number[])[],
  nodes: readonly LanceHnswNode[],
  entryPoint: number,
  metric: LanceVectorMetric,
): void {
  const reachable = new Uint8Array(nodes.length);
  const reachableIds: number[] = [];
  const markReachable = (start: number): void => {
    if (reachable[start] !== 0) return;
    const pending = [start];
    reachable[start] = 1;
    while (pending.length > 0) {
      const current = pending.pop()!;
      reachableIds.push(current);
      for (const neighbor of nodes[current]!.neighbors[0]!) {
        if (reachable[neighbor] !== 0) continue;
        reachable[neighbor] = 1;
        pending.push(neighbor);
      }
    }
  };
  markReachable(entryPoint);
  const anchored = new Uint8Array(nodes.length);
  let chainTail: number | undefined;
  for (let nodeId = 0; nodeId < nodes.length; nodeId += 1) {
    if (reachable[nodeId] !== 0) continue;
    const reachableNeighbors = nodes[nodeId]!.neighbors[0]!.filter((neighbor) => reachable[neighbor] !== 0);
    const candidates = (reachableNeighbors.length > 0 ? reachableNeighbors : reachableIds)
      .map((id) => ({ id, distance: vectorIndexDistance(vectors[nodeId]!, vectors[id]!, metric) }))
      .sort(compareHnswCandidates);
    const anchor = candidates.find((candidate) => anchored[candidate.id] === 0)?.id ??
      chainTail ?? candidates[0]?.id;
    if (anchor === undefined) {
      throw new LanceError('INTERNAL_ERROR', 'HNSW level-zero graph has no reachable anchor');
    }
    nodes[anchor]!.neighbors[0]!.push(nodeId);
    anchored[anchor] = 1;
    chainTail = nodeId;
    markReachable(nodeId);
  }
}

function buildHnswPartitionGraph(
  vectors: readonly (readonly number[])[],
  metric: LanceVectorMetric,
  params: LanceHnswBuildParams,
  seed: number,
): LanceHnswPartitionGraph {
  if (vectors.length === 0) {
    return {
      entryPoint: 0,
      levelOffsets: new Array<number>(params.maxLevel + 1).fill(0),
      vectorIds: [],
      neighborRows: [],
      distanceRows: [],
    };
  }
  // Pruning revisits the same pairs repeatedly. Store one triangle for small
  // partitions and keep scratch space below 16 MiB for larger ones.
  const pairs = vectors.length <= 2048
    ? new Float64Array(vectors.length * (vectors.length - 1) / 2).fill(NaN)
    : undefined;
  // Larger partitions use a bounded direct-mapped cache. Keeping the pair
  // identity alongside the distance makes collisions safe to evict.
  const cacheKeys = pairs ? undefined : new Float64Array(1 << 20);
  const cacheDistances = pairs ? undefined : new Float64Array(1 << 20);
  const pairDistance = (left: number, right: number): number => {
    if (left === right) return vectorIndexDistance(vectors[left]!, vectors[right]!, metric);
    const high = Math.max(left, right);
    const low = Math.min(left, right);
    if (!pairs) {
      const slot = (Math.imul(high, 0x9e3779b1) ^ Math.imul(low, 0x85ebca6b)) & ((1 << 20) - 1);
      const key = high * vectors.length + low + 1;
      if (cacheKeys![slot] === key) return cacheDistances![slot]!;
      const result = vectorIndexDistance(vectors[left]!, vectors[right]!, metric);
      cacheKeys![slot] = key;
      cacheDistances![slot] = result;
      return result;
    }
    const offset = high * (high - 1) / 2 + low;
    const cached = pairs[offset]!;
    if (!Number.isNaN(cached)) return cached;
    const result = vectorIndexDistance(vectors[left]!, vectors[right]!, metric);
    pairs[offset] = result;
    return result;
  };
  const random = seededRandom(seed);
  const visited = new Uint32Array(vectors.length);
  let visitId = 0;
  const nodes: LanceHnswNode[] = [];
  const levels: number[] = [];
  let entryPoint = 0;
  let highestLevel = 0;
  for (let id = 0; id < vectors.length; id += 1) {
    const level = Math.min(
      Math.trunc(-Math.log(Math.max(random(), Number.MIN_VALUE)) / Math.log(params.maxConnections)),
      params.maxLevel - 1,
    );
    const node: LanceHnswNode = { neighbors: Array.from({ length: level + 1 }, () => []) };
    nodes.push(node);
    levels.push(level);
    if (id === 0) {
      highestLevel = level;
      continue;
    }

    let candidateEntry = entryPoint;
    for (let currentLevel = highestLevel; currentLevel > level; currentLevel -= 1) {
      let improved = true;
      while (improved) {
        improved = false;
        let currentDistance = pairDistance(id, candidateEntry);
        for (const neighbor of nodes[candidateEntry]!.neighbors[currentLevel] ?? []) {
          const distance = pairDistance(id, neighbor);
          if (distance < currentDistance ||
              distance === currentDistance && neighbor < candidateEntry) {
            candidateEntry = neighbor;
            currentDistance = distance;
            improved = true;
          }
        }
      }
    }

    for (let currentLevel = Math.min(level, highestLevel); currentLevel >= 0; currentLevel -= 1) {
      if (visitId === 0xffff_ffff) {
        visited.fill(0);
        visitId = 0;
      }
      const candidates = searchHnswLayer(
        pairDistance,
        nodes,
        id,
        candidateEntry,
        currentLevel,
        params.constructionEf,
        visited,
        ++visitId,
      );
      const maximumConnections = currentLevel === 0
        ? params.maxConnections * 2
        : params.maxConnections;
      const selected = selectHnswNeighbors(
        pairDistance,
        candidates,
        params.maxConnections,
      );
      nodes[id]!.neighbors[currentLevel] = selected;
      for (const neighbor of selected) {
        const links = nodes[neighbor]!.neighbors[currentLevel]!;
        if (!links.includes(id)) links.push(id);
        if (links.length > maximumConnections) {
          const ranked = links.map((candidateId) => ({
            id: candidateId,
            distance: pairDistance(neighbor, candidateId),
          })).sort(compareHnswCandidates);
          nodes[neighbor]!.neighbors[currentLevel] = selectHnswNeighbors(
            pairDistance,
            ranked,
            maximumConnections,
          );
        }
      }
      candidateEntry = candidates[0]?.id ?? candidateEntry;
    }
    if (level > highestLevel) {
      highestLevel = level;
      entryPoint = id;
    }
  }

  connectHnswLevelZero(vectors, nodes, entryPoint, metric);

  const configuredLevels = params.maxLevel;
  const actualLevels = highestLevel + 1;
  const vectorIds: number[] = [];
  const neighborRows: number[][] = [];
  const distanceRows: number[][] = [];
  const levelOffsets = [0];
  for (let level = 0; level < configuredLevels; level += 1) {
    if (level < actualLevels) {
      for (let id = 0; id < nodes.length; id += 1) {
        const neighbors = nodes[id]!.neighbors[level];
        if (neighbors === undefined) continue;
        const ranked = neighbors
          .map((neighbor) => ({
            id: neighbor,
            distance: vectorIndexDistance(vectors[id]!, vectors[neighbor]!, metric),
          }))
          .sort(compareHnswCandidates);
        vectorIds.push(id);
        neighborRows.push(ranked.map((candidate) => candidate.id));
        distanceRows.push(ranked.map((candidate) => candidate.distance));
      }
    }
    levelOffsets.push(vectorIds.length);
  }
  return { entryPoint, levelOffsets, vectorIds, neighborRows, distanceRows };
}

function nearestPqCentroid(
  vector: readonly number[],
  centroids: readonly (readonly number[])[],
  offset = 0,
): number {
  // Four- and eight-coordinate subvectors are common in PQ indexes.
  const dimension = centroids[0]!.length;
  let bestIndex = 0;
  let bestDistance = Infinity;
  if (dimension === 4) {
    const v0 = vector[offset + 0]!;
    const v1 = vector[offset + 1]!;
    const v2 = vector[offset + 2]!;
    const v3 = vector[offset + 3]!;
    for (let index = 0; index < centroids.length; index += 1) {
      const centroid = centroids[index]!;
      const d0 = v0 - centroid[0]!;
      const d1 = v1 - centroid[1]!;
      const d2 = v2 - centroid[2]!;
      const d3 = v3 - centroid[3]!;
      const distance = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
      if (distance < bestDistance) {
        bestDistance = distance;
        bestIndex = index;
      }
    }
    return bestIndex;
  }
  if (dimension === 8) {
    const v0 = vector[offset + 0]!;
    const v1 = vector[offset + 1]!;
    const v2 = vector[offset + 2]!;
    const v3 = vector[offset + 3]!;
    const v4 = vector[offset + 4]!;
    const v5 = vector[offset + 5]!;
    const v6 = vector[offset + 6]!;
    const v7 = vector[offset + 7]!;
    for (let index = 0; index < centroids.length; index += 1) {
      const centroid = centroids[index]!;
      const d0 = v0 - centroid[0]!;
      const d1 = v1 - centroid[1]!;
      const d2 = v2 - centroid[2]!;
      const d3 = v3 - centroid[3]!;
      const d4 = v4 - centroid[4]!;
      const d5 = v5 - centroid[5]!;
      const d6 = v6 - centroid[6]!;
      const d7 = v7 - centroid[7]!;
      const distance = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3 +
        d4 * d4 + d5 * d5 + d6 * d6 + d7 * d7;
      if (distance < bestDistance) {
        bestDistance = distance;
        bestIndex = index;
      }
    }
    return bestIndex;
  }
  for (let index = 0; index < centroids.length; index += 1) {
    const centroid = centroids[index]!;
    let distance = 0;
    for (let coordinate = 0; coordinate < dimension; coordinate += 1) {
      const delta = vector[offset + coordinate]! - centroid[coordinate]!;
      distance += delta * delta;
    }
    if (distance < bestDistance) {
      bestDistance = distance;
      bestIndex = index;
    }
  }
  return bestIndex;
}

function quantizationVector(
  vector: readonly number[],
  centroid: readonly number[],
  metric: LanceVectorMetric,
): number[] {
  const input = metric === 'cosine' ? normalizeLanceVector(vector) : [...vector];
  if (metric === 'dot') return input;
  return input.map((value, index) => value - centroid[index]!);
}

function trainPqSubVectorCentroids(input: {
  readonly vectors: readonly (readonly number[])[];
  readonly start: number;
  readonly width: number;
  readonly numCentroids: number;
  readonly maxIterations: number;
  readonly sampleRate: number;
  readonly seed: number;
}): number[][] {
  const sampleCount = Math.min(input.vectors.length, input.numCentroids * input.sampleRate, 65_536);
  if (sampleCount === 0) {
    throw new LanceError('INVALID_ARGUMENT', 'IVF_PQ requires at least one finite vector');
  }
  const random = seededRandom(input.seed);
  const indices = Array.from({ length: input.vectors.length }, (_, index) => index);
  if (sampleCount < indices.length) {
    for (let index = 0; index < sampleCount; index += 1) {
      const swapIndex = index + Math.floor(random() * (indices.length - index));
      [indices[index], indices[swapIndex]] = [indices[swapIndex]!, indices[index]!];
    }
    indices.length = sampleCount;
  }
  const samples = indices.map((index) =>
    input.vectors[index]!.slice(input.start, input.start + input.width));
  for (let index = samples.length - 1; index > 0; index -= 1) {
    const swapIndex = Math.floor(random() * (index + 1));
    [samples[index], samples[swapIndex]] = [samples[swapIndex]!, samples[index]!];
  }
  const centroids = Array.from(
    { length: input.numCentroids },
    (_, index) => [...samples[index % samples.length]!],
  );
  const dimension = centroids[0]!.length;
  for (let iteration = 0; iteration < input.maxIterations; iteration += 1) {
    const sums = new Float64Array(input.numCentroids * dimension);
    const counts = new Uint32Array(input.numCentroids);
    for (const row of samples) {
      const partition = nearestPqCentroid(row, centroids);
      counts[partition] = counts[partition]! + 1;
      const start = partition * dimension;
      for (let coordinate = 0; coordinate < dimension; coordinate += 1) {
        sums[start + coordinate] = sums[start + coordinate]! + row[coordinate]!;
      }
    }
    let movement = 0;
    for (let partition = 0; partition < input.numCentroids; partition += 1) {
      const count = counts[partition]!;
      if (count === 0) continue;
      const start = partition * dimension;
      const next = new Array<number>(dimension);
      for (let coordinate = 0; coordinate < dimension; coordinate += 1) {
        const value = sums[start + coordinate]! / count;
        const delta = value - centroids[partition]![coordinate]!;
        movement += delta * delta;
        next[coordinate] = value;
      }
      centroids[partition] = next;
    }
    if (movement <= 1e-12) break;
  }
  return centroids;
}

function trainPqCodebook(input: BuildLanceIvfPqIndexSegmentInput, vectors: readonly (readonly number[])[]): number[] {
  const vectorType = fixedSizeListType(input.field.logicalType)!;
  const subVectorDimension = vectorType.dimension / input.numSubVectors;
  const numCentroids = 2 ** input.numBits;
  const codebook: number[] = [];
  for (let subVector = 0; subVector < input.numSubVectors; subVector += 1) {
    const start = subVector * subVectorDimension;
    const centroids = trainPqSubVectorCentroids({
      vectors,
      start,
      width: subVectorDimension,
      numCentroids,
      maxIterations: input.maxIterations,
      sampleRate: input.sampleRate,
      seed: (input.seed + subVector) >>> 0,
    });
    for (const centroid of centroids) codebook.push(...centroid);
  }
  return codebook;
}

function pqSubVectorCentroids(
  codebook: readonly number[],
  dimension: number,
  numSubVectors: number,
  numBits: 4 | 8,
): number[][][] {
  const numCentroids = 2 ** numBits;
  const subDimension = dimension / numSubVectors;
  return Array.from({ length: numSubVectors }, (_, subVector) => {
    const codebookStart = subVector * numCentroids * subDimension;
    return Array.from({ length: numCentroids }, (_, centroid) => {
      const start = codebookStart + centroid * subDimension;
      return codebook.slice(start, start + subDimension);
    });
  });
}

function encodePqCodes(
  vector: readonly number[],
  centroidsBySubVector: readonly (readonly (readonly number[])[])[],
  numBits: 4 | 8,
): number[] {
  const numSubVectors = centroidsBySubVector.length;
  const subDimension = vector.length / numSubVectors;
  const codes: number[] = [];
  for (let subVector = 0; subVector < numSubVectors; subVector += 1) {
    const start = subVector * subDimension;
    codes.push(nearestPqCentroid(
      vector,
      centroidsBySubVector[subVector]!,
      start,
    ));
  }
  if (numBits === 8) return codes;
  const packed: number[] = [];
  for (let index = 0; index < codes.length; index += 2) {
    packed.push(codes[index]! | (codes[index + 1]! << 4));
  }
  return packed;
}

function encodeAuxiliaryIvfBuffer(offsets: readonly bigint[], lengths: readonly bigint[]): Uint8Array {
  return concatBytes([encodePackedUint64(2, offsets), encodePackedUint64(3, lengths)]);
}

function encodeIvfIndexFile(
  indexType: 'IVF_FLAT' | 'IVF_PQ' | 'IVF_SQ' | 'IVF_RQ',
  metric: LanceVectorMetric,
  centroids: readonly (readonly number[])[],
  offsets: readonly bigint[],
  lengths: readonly bigint[],
  field: LanceFieldDescriptor,
  pcaModel?: LancePcaModel,
): Uint8Array {
  const pcaPosition = pcaModel === undefined ? undefined : 2;
  const indexSchema: LanceSchemaDescriptor = {
    fields: [metadataField(0, '__flat_marker', 'uint64', true)],
    metadata: new Map([
      ['lance:index', new TextEncoder().encode(JSON.stringify({ type: indexType, distance_type: metric }))],
      ['lance:ivf', new TextEncoder().encode('1')],
      ...(pcaPosition === undefined ? [] : [['lance:pca', new TextEncoder().encode(String(pcaPosition))] as const]),
      ['lance:flat', new TextEncoder().encode(JSON.stringify(centroids.map(() => '')))],
    ]),
  };
  const ivfBuffer = concatBytes([
    encodePackedUint64(2, offsets),
    encodePackedUint64(3, lengths),
    encodeProtoBytes(4, encodeTensor(
      centroids,
      pcaModel === undefined &&
        (field.logicalType.includes('float64') || field.logicalType.includes('double')),
    )),
  ]);
  return writePrimitiveLanceFile({
    schema: indexSchema,
    columns: [{ fieldId: 0, values: [] }],
    globalBuffers: [ivfBuffer, ...(pcaModel === undefined ? [] : [encodeLancePcaModel(pcaModel)])],
    version: { major: 2, minor: 2 },
  });
}

function encodeHnswIndexFile(
  indexType: 'IVF_HNSW_FLAT' | 'IVF_HNSW_PQ' | 'IVF_HNSW_SQ',
  input: BuildLanceIvfFlatIndexSegmentInput,
  vectorType: FixedSizeListType,
  centroids: readonly (readonly number[])[],
  partitions: readonly (readonly LanceVectorIndexRow[])[],
): { readonly contents: Uint8Array; readonly offsets: readonly bigint[]; readonly lengths: readonly bigint[] } {
  const hnsw = input.hnsw;
  if (hnsw === undefined) {
    throw new LanceError('INTERNAL_ERROR', `${indexType} graph creation requires HNSW parameters`);
  }
  const graphMetadata: string[] = [];
  const graphVectorIds: number[] = [];
  const graphNeighbors: number[][] = [];
  const graphDistances: number[][] = [];
  const offsets: bigint[] = [];
  const lengths: bigint[] = [];
  let nextOffset = 0n;
  for (const partition of partitions) {
    const graph = buildHnswPartitionGraph(
      partition.map((row) => row.vector),
      input.metric,
      hnsw,
      42,
    );
    offsets.push(nextOffset);
    lengths.push(BigInt(graph.vectorIds.length));
    nextOffset += BigInt(graph.vectorIds.length);
    graphMetadata.push(JSON.stringify({
      entry_point: graph.entryPoint,
      params: {
        max_level: hnsw.maxLevel,
        m: hnsw.maxConnections,
        ef_construction: hnsw.constructionEf,
        prefetch_distance: 2,
      },
      level_offsets: graph.levelOffsets,
    }));
    appendValues(graphVectorIds, graph.vectorIds);
    for (const row of graph.neighborRows) graphNeighbors.push([...row]);
    for (const row of graph.distanceRows) graphDistances.push([...row]);
  }
  const graphIvfBuffer = concatBytes([
    encodePackedUint64(2, offsets),
    encodePackedUint64(3, lengths),
    encodeProtoBytes(4, encodeTensor(
      centroids,
      vectorType.itemType === 'float64' || vectorType.itemType === 'double',
    )),
  ]);
  const graphSchema: LanceSchemaDescriptor = {
    fields: [
      metadataField(0, '__vector_id', 'uint32', true),
      { ...metadataField(1, '__neighbors', 'list', true), kind: 'repeated' },
      { ...metadataField(2, 'item', 'uint32', true), parentId: 1 },
      { ...metadataField(3, '_distance', 'list', true), kind: 'repeated' },
      { ...metadataField(4, 'item', 'float', true), parentId: 3 },
    ],
    metadata: new Map([
      ['lance:index', new TextEncoder().encode(JSON.stringify({
        type: indexType,
        distance_type: input.metric,
      }))],
      ['lance:ivf', new TextEncoder().encode('1')],
      ['lance:hnsw', new TextEncoder().encode(JSON.stringify(graphMetadata))],
    ]),
  };
  return {
    contents: writePrimitiveLanceFile({
      schema: graphSchema,
      globalBuffers: [graphIvfBuffer],
      columns: [
        { fieldId: 0, values: graphVectorIds },
        { fieldId: 1, values: graphNeighbors },
        { fieldId: 3, values: graphDistances },
      ],
      version: { major: 2, minor: 2 },
    }),
    offsets,
    lengths,
  };
}

export function buildLanceIvfPqIndexSegment(
  input: BuildLanceIvfPqIndexSegmentInput,
): LanceIvfFlatIndexSegment {
  input = normalizeBfloat16Rows(input);
  const vectorType = fixedSizeListType(input.field.logicalType);
  if (vectorType === undefined) {
    throw new LanceError('INVALID_ARGUMENT', 'IVF_PQ requires a FixedSizeList vector field');
  }
  if (input.rows.length === 0) {
    throw new LanceError('INVALID_ARGUMENT', 'IVF_PQ requires at least one finite non-null vector');
  }
  if (!Number.isInteger(input.numPartitions) || input.numPartitions < 1 || input.numPartitions > 4096) {
    throw new LanceError('INVALID_ARGUMENT', 'IVF partition count must be between 1 and 4096');
  }
  if (!Number.isSafeInteger(input.numSubVectors) || input.numSubVectors < 1 ||
      input.numSubVectors > vectorType.dimension || vectorType.dimension % input.numSubVectors !== 0) {
    throw new LanceError('INVALID_ARGUMENT', 'IVF_PQ numSubVectors must evenly divide the vector dimension');
  }
  if (input.numBits !== 4 && input.numBits !== 8) {
    throw new LanceError('INVALID_ARGUMENT', 'IVF_PQ numBits must be 4 or 8');
  }
  if (input.numBits === 4 && input.numSubVectors % 2 !== 0) {
    throw new LanceError('INVALID_ARGUMENT', 'IVF_PQ numSubVectors must be even for 4-bit codes');
  }
  if (input.rows.some((row) => row.vector.length !== vectorType.dimension ||
      row.vector.some((value) => !Number.isFinite(value)))) {
    throw new LanceError('INVALID_ARGUMENT', 'IVF_PQ rows must contain finite vectors of the indexed dimension');
  }

  const ivfCentroids = trainCentroids(input, vectorType.dimension).map((centroid) =>
    centroid.map((value) => vectorType.itemType === 'float64' || vectorType.itemType === 'double'
      ? value
      : Math.fround(value)));
  const partitions: LanceVectorIndexRow[][] = Array.from({ length: input.numPartitions }, () => []);
  const trainingVectors: number[][] = [];
  for (const row of input.rows) {
    const partition = nearestCentroid(row.vector, ivfCentroids, input.metric);
    partitions[partition]!.push(row);
    trainingVectors.push(quantizationVector(row.vector, ivfCentroids[partition]!, input.metric));
  }
  for (const partition of partitions) {
    partition.sort((left, right) =>
      left.rowAddress < right.rowAddress ? -1 : left.rowAddress > right.rowAddress ? 1 : 0);
  }
  const trainingByAddress = new Map<bigint, number[]>();
  for (let index = 0; index < input.rows.length; index += 1) {
    trainingByAddress.set(input.rows[index]!.rowAddress, trainingVectors[index]!);
  }

  const offsets: bigint[] = [];
  const lengths: bigint[] = [];
  let nextOffset = 0n;
  for (const partition of partitions) {
    if (partition.length > 0xffff_ffff) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'An IVF partition exceeds the Lance uint32 row limit');
    }
    offsets.push(nextOffset);
    lengths.push(BigInt(partition.length));
    nextOffset += BigInt(partition.length);
  }

  const numCentroids = 2 ** input.numBits;
  if (trainingVectors.length < numCentroids) {
    throw new LanceError(
      'INVALID_ARGUMENT',
      `IVF_PQ requires at least ${numCentroids} finite vectors to train its codebook`,
    );
  }
  const codebook = trainPqCodebook(input, trainingVectors)
    .map((value) => roundToPqStorageType(value, vectorType.itemType));
  const expectedCodebookBytes = BigInt(codebook.length) * BigInt(
    vectorType.itemType === 'lance.bfloat16' || vectorType.itemType === 'float16' || vectorType.itemType === 'halffloat' ? 2 :
      vectorType.itemType === 'float64' || vectorType.itemType === 'double' ? 8 : 4,
  );
  if (expectedCodebookBytes > 0xffff_ffffn) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'IVF_PQ codebook exceeds the in-memory Lance writer limit');
  }
  const pqCodebookTensor = encodePqTensor(
    codebook,
    numCentroids,
    vectorType.dimension,
    vectorType.itemType,
  );
  const codebookCentroids = pqSubVectorCentroids(
    codebook,
    vectorType.dimension,
    input.numSubVectors,
    input.numBits,
  );
  const indexFileContents = input.hnsw === undefined
    ? encodeIvfIndexFile('IVF_PQ', input.metric, ivfCentroids, offsets, lengths, input.field)
    : encodeHnswIndexFile(
      'IVF_HNSW_PQ', input, vectorType, ivfCentroids, partitions,
    ).contents;
  const codeBytesPerVector = input.numSubVectors * input.numBits / 8;
  const rowAddresses: bigint[] = [];
  const storedCodes: number[][] = [];
  for (const partition of partitions) {
    const partitionCodes = partition.map((row) => encodePqCodes(
      trainingByAddress.get(row.rowAddress)!,
      codebookCentroids,
      input.numBits,
    ));
    for (const row of partition) rowAddresses.push(row.rowAddress);
    const transposed = new Uint8Array(partition.length * codeBytesPerVector);
    let transposedOffset = 0;
    for (let codeByte = 0; codeByte < codeBytesPerVector; codeByte += 1) {
      for (const code of partitionCodes) transposed[transposedOffset++] = code[codeByte]!;
    }
    for (let row = 0; row < partition.length; row += 1) {
      const start = row * codeBytesPerVector;
      storedCodes.push(Array.from(transposed.subarray(start, start + codeBytesPerVector)));
    }
  }

  const auxiliarySchema: LanceSchemaDescriptor = {
    fields: [
      vectorRowIdField(input),
      metadataField(1, '__pq_code', `fixed_size_list:uint8:${codeBytesPerVector}`, true),
    ],
    metadata: new Map([
      ['distance_type', new TextEncoder().encode(input.metric)],
      ['lance:ivf', new TextEncoder().encode('1')],
      ['storage_metadata', new TextEncoder().encode(JSON.stringify([JSON.stringify({
        codebook_position: 2,
        nbits: input.numBits,
        num_sub_vectors: input.numSubVectors,
        dimension: vectorType.dimension,
        codebook_tensor: [],
        transposed: true,
      })]))],
    ]),
  };
  const auxiliaryFileContents = writePrimitiveLanceFile({
    schema: auxiliarySchema,
    columns: [
      { fieldId: 0, values: rowAddresses },
      { fieldId: 1, values: storedCodes as LancePrimitiveColumnValue[] },
    ],
    globalBuffers: [encodeAuxiliaryIvfBuffer(offsets, lengths), pqCodebookTensor],
    version: { major: 2, minor: 2 },
  });

  return {
    indexFileContents,
    auxiliaryFileContents,
    metadata: encodeIndexMetadata({
      uuid: input.uuid,
      fieldId: input.field.id,
      name: input.name,
      datasetVersion: input.datasetVersion,
      fragmentBitmap: input.fragmentBitmap,
      targetPartitionSize: input.targetPartitionSize,
      metric: input.metric,
      pq: { numBits: input.numBits, numSubVectors: input.numSubVectors },
      ...(input.hnsw === undefined ? {} : { hnsw: input.hnsw }),
      indexFileSize: BigInt(indexFileContents.byteLength),
      auxiliaryFileSize: BigInt(auxiliaryFileContents.byteLength),
    }),
  };
}

function scalarQuantize(value: number, minimum: number, maximum: number): number {
  if (minimum === maximum || value <= minimum) return 0;
  if (value >= maximum) return 0xff;
  return Math.trunc((value - minimum) * 0xff / (maximum - minimum));
}

export function buildLanceIvfSqIndexSegment(
  input: BuildLanceIvfSqIndexSegmentInput,
): LanceIvfFlatIndexSegment {
  input = normalizeBfloat16Rows(input);
  const vectorType = fixedSizeListType(input.field.logicalType);
  if (vectorType === undefined) {
    throw new LanceError('INVALID_ARGUMENT', 'IVF_SQ requires a FixedSizeList vector field');
  }
  if (input.rows.length === 0) {
    throw new LanceError('INVALID_ARGUMENT', 'IVF_SQ requires at least one finite non-null vector');
  }
  if (!Number.isInteger(input.numPartitions) || input.numPartitions < 1 || input.numPartitions > 4096) {
    throw new LanceError('INVALID_ARGUMENT', 'IVF partition count must be between 1 and 4096');
  }
  if (input.numBits !== 8) {
    throw new LanceError('INVALID_ARGUMENT', 'IVF_SQ supports 8-bit scalar quantization');
  }
  if (input.rows.some((row) => row.vector.length !== vectorType.dimension ||
      row.vector.some((value) => !Number.isFinite(value)))) {
    throw new LanceError('INVALID_ARGUMENT', 'IVF_SQ rows must contain finite vectors of the indexed dimension');
  }

  const ivfCentroids = trainCentroids(input, vectorType.dimension).map((centroid) =>
    centroid.map((value) => vectorType.itemType === 'float64' || vectorType.itemType === 'double'
      ? value
      : Math.fround(value)));
  const partitions: LanceVectorIndexRow[][] = Array.from({ length: input.numPartitions }, () => []);
  let minimum = Infinity;
  let maximum = -Infinity;
  for (const row of input.rows) {
    const partition = nearestCentroid(row.vector, ivfCentroids, input.metric);
    partitions[partition]!.push(row);
    const vector = input.metric === 'cosine' ? normalizeLanceVector(row.vector) : [...row.vector];
    for (const value of vector) {
      minimum = Math.min(minimum, value);
      maximum = Math.max(maximum, value);
    }
  }
  if (!Number.isFinite(maximum - minimum)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'IVF_SQ scalar quantization bounds exceed the finite numeric range');
  }
  for (const partition of partitions) {
    partition.sort((left, right) =>
      left.rowAddress < right.rowAddress ? -1 : left.rowAddress > right.rowAddress ? 1 : 0);
  }

  const offsets: bigint[] = [];
  const lengths: bigint[] = [];
  let nextOffset = 0n;
  for (const partition of partitions) {
    if (partition.length > 0xffff_ffff) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'An IVF partition exceeds the Lance uint32 row limit');
    }
    offsets.push(nextOffset);
    lengths.push(BigInt(partition.length));
    nextOffset += BigInt(partition.length);
  }

  const indexFileContents = input.hnsw === undefined
    ? encodeIvfIndexFile('IVF_SQ', input.metric, ivfCentroids, offsets, lengths, input.field)
    : encodeHnswIndexFile(
      'IVF_HNSW_SQ', input, vectorType, ivfCentroids, partitions,
    ).contents;
  const rowAddresses: bigint[] = [];
  const storedCodes: number[][] = [];
  for (const partition of partitions) {
    for (const row of partition) {
      const vector = input.metric === 'cosine' ? normalizeLanceVector(row.vector) : row.vector;
      rowAddresses.push(row.rowAddress);
      storedCodes.push(vector.map((value) => scalarQuantize(value, minimum, maximum)));
    }
  }

  const bounds = { start: minimum, end: maximum };
  const sqMetadata = {
    dim: vectorType.dimension,
    num_bits: input.numBits,
    bounds,
  };
  const auxiliarySchema: LanceSchemaDescriptor = {
    fields: [
      vectorRowIdField(input),
      metadataField(1, '__sq_code', `fixed_size_list:uint8:${vectorType.dimension}`, true),
    ],
    metadata: new Map([
      ['distance_type', new TextEncoder().encode(input.metric)],
      ['lance:ivf', new TextEncoder().encode('1')],
      ['storage_metadata', new TextEncoder().encode(JSON.stringify([JSON.stringify(sqMetadata)]))],
    ]),
  };
  const auxiliaryFileContents = writePrimitiveLanceFile({
    schema: auxiliarySchema,
    columns: [
      { fieldId: 0, values: rowAddresses },
      { fieldId: 1, values: storedCodes as LancePrimitiveColumnValue[] },
    ],
    globalBuffers: [encodeAuxiliaryIvfBuffer(offsets, lengths)],
    version: { major: 2, minor: 2 },
  });

  return {
    indexFileContents,
    auxiliaryFileContents,
    metadata: encodeIndexMetadata({
      uuid: input.uuid,
      fieldId: input.field.id,
      name: input.name,
      datasetVersion: input.datasetVersion,
      fragmentBitmap: input.fragmentBitmap,
      targetPartitionSize: input.targetPartitionSize,
      metric: input.metric,
      sq: { numBits: input.numBits },
      ...(input.hnsw === undefined ? {} : { hnsw: input.hnsw }),
      indexFileSize: BigInt(indexFileContents.byteLength),
      auxiliaryFileSize: BigInt(auxiliaryFileContents.byteLength),
    }),
  };
}

export function buildLanceIvfRqIndexSegment(
  input: BuildLanceIvfRqIndexSegmentInput,
): LanceIvfFlatIndexSegment {
  input = normalizeBfloat16Rows(input);
  const vectorType = fixedSizeListType(input.field.logicalType);
  if (vectorType === undefined) {
    throw new LanceError('INVALID_ARGUMENT', 'IVF_RQ requires a FixedSizeList vector field');
  }
  if (input.rows.length === 0) {
    throw new LanceError('INVALID_ARGUMENT', 'IVF_RQ requires at least one finite non-null vector');
  }
  if (!Number.isInteger(input.numPartitions) || input.numPartitions < 1 || input.numPartitions > 4096) {
    throw new LanceError('INVALID_ARGUMENT', 'IVF partition count must be between 1 and 4096');
  }
  if (!Number.isSafeInteger(input.numBits) || input.numBits < 1 || input.numBits > 9) {
    throw new LanceError('INVALID_ARGUMENT', 'IVF_RQ numBits must be between 1 and 9');
  }
  if (input.rotationType !== 'fast' && input.rotationType !== 'matrix') {
    throw new LanceError('INVALID_ARGUMENT', 'IVF_RQ rotationType must be fast or matrix');
  }
  if (input.rows.some((row) => row.vector.length !== vectorType.dimension ||
      row.vector.some((value) => !Number.isFinite(value)))) {
    throw new LanceError('INVALID_ARGUMENT', 'IVF_RQ rows must contain finite vectors of the indexed dimension');
  }
  if ((input.pca !== undefined || input.trainedPcaModel !== undefined) && input.metric !== 'l2') {
    throw new LanceError('INVALID_ARGUMENT', 'IVF_RQ PCA pre-transforms require the L2 metric');
  }
  if (input.pca !== undefined && input.trainedPcaModel !== undefined) {
    throw new LanceError('INVALID_ARGUMENT', 'IVF_RQ accepts PCA training parameters or a trained model, not both');
  }

  const pcaModel = input.trainedPcaModel ?? (input.pca === undefined
    ? undefined
    : trainLancePcaModel(input.rows, vectorType.dimension, input.pca));
  if (pcaModel !== undefined && (pcaModel.inputDimension !== vectorType.dimension ||
      !Number.isSafeInteger(pcaModel.outputDimension) || pcaModel.outputDimension < 1 ||
      pcaModel.outputDimension >= vectorType.dimension ||
      pcaModel.transformMatrix.length !== pcaModel.outputDimension * pcaModel.inputDimension ||
      pcaModel.mean.length !== pcaModel.inputDimension)) {
    throw new LanceError('INVALID_ARGUMENT', 'IVF_RQ trained PCA model dimensions do not match the indexed vector field');
  }
  const indexDimension = pcaModel?.outputDimension ?? vectorType.dimension;
  const indexItemType = pcaModel === undefined ? vectorType.itemType : 'float';
  const indexedRows = pcaModel === undefined
    ? input.rows
    : input.rows.map((row) => ({
      ...row,
      vector: projectLancePcaVector(row.vector, pcaModel),
    }));

  const rotationBytesPerValue = indexItemType === 'lance.bfloat16' ||
    indexItemType === 'float16' || indexItemType === 'halffloat'
    ? 2n
    : indexItemType === 'float64' || indexItemType === 'double' ? 8n : 4n;
  const rotationValueCount = BigInt(indexDimension) * BigInt(indexDimension);
  if (!Number.isSafeInteger(indexDimension) || rotationValueCount * rotationBytesPerValue > 0xffff_ffffn ||
      rotationValueCount > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'IVF_RQ rotation model exceeds the in-memory Lance writer limit');
  }

  const ivfCentroids = trainCentroids({ ...input, rows: indexedRows }, indexDimension).map((centroid) =>
    centroid.map((value) => indexItemType === 'float64' || indexItemType === 'double'
      ? value
      : Math.fround(value)));
  const partitions: LanceVectorIndexRow[][] = Array.from({ length: input.numPartitions }, () => []);
  const rqVectors = new Map<bigint, number[]>();
  for (const row of indexedRows) {
    const partition = nearestCentroid(row.vector, ivfCentroids, input.metric);
    partitions[partition]!.push(row);
    rqVectors.set(row.rowAddress, input.metric === 'cosine' ? normalizeLanceVector(row.vector) : [...row.vector]);
  }
  for (const partition of partitions) {
    partition.sort((left, right) =>
      left.rowAddress < right.rowAddress ? -1 : left.rowAddress > right.rowAddress ? 1 : 0);
  }

  const offsets: bigint[] = [];
  const lengths: bigint[] = [];
  let nextOffset = 0n;
  for (const partition of partitions) {
    if (partition.length > 0xffff_ffff) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'An IVF partition exceeds the Lance uint32 row limit');
    }
    offsets.push(nextOffset);
    lengths.push(BigInt(partition.length));
    nextOffset += BigInt(partition.length);
  }

  const rotation: LanceRqRotation = input.rotationType === 'fast'
    ? { type: 'fast', signs: randomRqFastSigns(indexDimension, input.seed) }
    : { type: 'matrix', matrix: randomRqMatrix(indexDimension, input.seed, indexItemType) };
  const rotationTensor = rotation.type === 'matrix'
    ? encodeRqRotationTensor(rotation.matrix!, indexDimension, indexItemType)
    : undefined;
  const indexFileContents = encodeIvfIndexFile(
    'IVF_RQ', input.metric, ivfCentroids, offsets, lengths, input.field, pcaModel,
  );
  const codeBytes = Math.ceil(indexDimension / 8);
  const exBits = input.numBits - 1;
  const exCodeBytes = exBits === 0 ? 0 : Math.ceil(indexDimension / 64) * 8 * exBits;
  const rowAddresses: bigint[] = [];
  const binaryCodes: number[][] = [];
  const addFactors: number[] = [];
  const scaleFactors: number[] = [];
  const errorFactors: number[] = [];
  const blockedExCodes: number[][] = [];
  const exAddFactors: number[] = [];
  const exScaleFactors: number[] = [];
  const rowMetric = input.metric === 'dot' ? 'dot' : 'l2';

  for (let partition = 0; partition < partitions.length; partition += 1) {
    const centroid = ivfCentroids[partition]!;
    const rotatedCentroid = rotateLanceRqVector(centroid, rotation);
    for (const row of partitions[partition]!) {
      const vector = rqVectors.get(row.rowAddress)!;
      const residual = vector.map((value, index) => Math.fround(value - centroid[index]!));
      const rotatedResidual = rotateLanceRqVector(residual, rotation);
      let normSquared = 0;
      for (const value of residual) normSquared = Math.fround(normSquared + Math.fround(value * value));
      let binaryResidualDot = 0;
      let binaryCentroidDot = 0;
      let residualCentroidDot = 0;
      const signs = new Uint8Array(codeBytes);
      for (let index = 0; index < rotatedResidual.length; index += 1) {
        const value = rotatedResidual[index]!;
        const sign = value >= 0 && !Object.is(value, -0) ? 1 : 0;
        if (sign !== 0) signs[Math.floor(index / 8)]! |= 1 << (index % 8);
        const binaryFactor = sign === 1 ? 0.5 : -0.5;
        binaryResidualDot = Math.fround(binaryResidualDot + Math.fround(value * binaryFactor));
        binaryCentroidDot = Math.fround(binaryCentroidDot +
          Math.fround(rotatedCentroid[index]! * binaryFactor));
        if (rowMetric === 'dot') {
          residualCentroidDot = Math.fround(residualCentroidDot +
            Math.fround(value * rotatedCentroid[index]!));
        }
      }
      const ratio = (numerator: number, denominator: number): number => denominator === 0
        ? 0
        : Math.fround(numerator / denominator);
      const binaryCorrection = ratio(Math.fround(normSquared * binaryCentroidDot), binaryResidualDot);
      const rowBase = rowMetric === 'dot' ? 1 - residualCentroidDot : normSquared;
      addFactors.push(Math.fround(rowBase + (rowMetric === 'dot' ? binaryCorrection : 2 * binaryCorrection)));
      scaleFactors.push(ratio(rowMetric === 'dot' ? -normSquared : -2 * normSquared, binaryResidualDot));

      if (indexDimension <= 1 || normSquared <= 0 || binaryResidualDot === 0) {
        errorFactors.push(0);
      } else {
        const alignment = normSquared * indexDimension * 0.25 / (binaryResidualDot * binaryResidualDot);
        const angularError = Math.sqrt(Math.max(alignment - 1, 0) / (indexDimension - 1));
        const error = Math.sqrt(normSquared) * 1.9 * angularError;
        errorFactors.push(Math.fround(rowMetric === 'dot' ? error : 2 * error));
      }

      rowAddresses.push(row.rowAddress);
      binaryCodes.push([...signs]);
      if (exBits > 0) {
        const quantized = quantizeRqExCodes(rotatedResidual, exBits);
        const bias = -(2 ** exBits - 0.5);
        let exCentroidDot = 0;
        for (let index = 0; index < rotatedResidual.length; index += 1) {
          const sign = rotatedResidual[index]! >= 0 && !Object.is(rotatedResidual[index], -0) ? 1 : 0;
          const factor = sign * (2 ** exBits) + quantized.values[index]! + bias;
          exCentroidDot = Math.fround(exCentroidDot +
            Math.fround(rotatedCentroid[index]! * factor));
        }
        const exCorrection = ratio(Math.fround(normSquared * exCentroidDot), quantized.residualDot);
        exAddFactors.push(Math.fround(rowBase +
          (rowMetric === 'dot' ? exCorrection : 2 * exCorrection)));
        exScaleFactors.push(ratio(rowMetric === 'dot' ? -normSquared : -2 * normSquared, quantized.residualDot));
        blockedExCodes.push(packBlockedRqExCodes(quantized.values, exBits));
      }
    }
  }

  const fields = [
    vectorRowIdField(input),
    metadataField(1, '_rabit_codes', `fixed_size_list:uint8:${codeBytes}`, true),
    metadataField(2, '__add_factors', 'float', true),
    metadataField(3, '__scale_factors', 'float', true),
    metadataField(4, '__error_factors', 'float', true),
  ];
  const columns: { fieldId: number; values: readonly LancePrimitiveColumnValue[] }[] = [
    { fieldId: 0, values: rowAddresses },
    { fieldId: 1, values: binaryCodes },
    { fieldId: 2, values: addFactors },
    { fieldId: 3, values: scaleFactors },
    { fieldId: 4, values: errorFactors },
  ];
  if (exBits > 0) {
    fields.push(
      metadataField(5, '__blocked_ex_codes', `fixed_size_list:uint8:${exCodeBytes}`, true),
      metadataField(6, '__add_factors_ex', 'float', true),
      metadataField(7, '__scale_factors_ex', 'float', true),
    );
    columns.push(
      { fieldId: 5, values: blockedExCodes },
      { fieldId: 6, values: exAddFactors },
      { fieldId: 7, values: exScaleFactors },
    );
  }

  const rabitMetadata = {
    rotate_mat_position: rotation.type === 'matrix' ? 2 : null,
    ...(rotation.type === 'fast' ? { fast_rotation_signs: [...rotation.signs!] } : {}),
    rotation_type: rotation.type,
    code_dim: indexDimension,
    num_bits: input.numBits,
    packed: false,
    query_estimator: 'raw_query',
  };
  const auxiliarySchema: LanceSchemaDescriptor = {
    fields,
    metadata: new Map([
      ['distance_type', new TextEncoder().encode(input.metric)],
      ['lance:ivf', new TextEncoder().encode('1')],
      ['storage_metadata', new TextEncoder().encode(JSON.stringify([JSON.stringify(rabitMetadata)]))],
    ]),
  };
  const auxiliaryFileContents = writePrimitiveLanceFile({
    schema: auxiliarySchema,
    columns,
    globalBuffers: [encodeAuxiliaryIvfBuffer(offsets, lengths), ...(rotationTensor === undefined ? [] : [rotationTensor])],
    version: { major: 2, minor: 2 },
  });

  return {
    indexFileContents,
    auxiliaryFileContents,
    metadata: encodeIndexMetadata({
      uuid: input.uuid,
      fieldId: input.field.id,
      name: input.name,
      datasetVersion: input.datasetVersion,
      fragmentBitmap: input.fragmentBitmap,
      targetPartitionSize: input.targetPartitionSize,
      metric: input.metric,
      rq: { numBits: input.numBits, rotationType: input.rotationType },
      indexVersion: pcaModel === undefined ? 3 : 4,
      indexFileSize: BigInt(indexFileContents.byteLength),
      auxiliaryFileSize: BigInt(auxiliaryFileContents.byteLength),
    }),
  };
}
