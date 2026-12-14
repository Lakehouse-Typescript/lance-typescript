import { LanceError } from '../errors.js';
import { encodePackedUint64, encodeProtoBytes, encodeProtoUint, concatBytes } from '../protobuf/writer.js';

export interface LancePcaParams {
  readonly dimension: number;
  readonly sampleSize?: number;
  readonly samplingSeed?: number;
}

export interface LancePcaModel {
  readonly inputDimension: number;
  readonly outputDimension: number;
  readonly transformMatrix: readonly number[];
  readonly mean: readonly number[];
}

export interface LancePcaTrainingRow {
  readonly vector: readonly number[];
}

export interface NormalizedLancePcaParams {
  readonly dimension: number;
  readonly sampleSize: number;
  readonly samplingSeed: number;
}

const DEFAULT_SAMPLE_SIZE = 65_536;
const DEFAULT_SAMPLING_SEED = 42;
const MAX_MATRIX_BYTES = 0xffff_ffff;

export function normalizeLancePcaParams(
  params: LancePcaParams,
  inputDimension: number,
  rowCount: number,
): NormalizedLancePcaParams {
  const sampleSize = params.sampleSize ?? DEFAULT_SAMPLE_SIZE;
  const samplingSeed = params.samplingSeed ?? DEFAULT_SAMPLING_SEED;
  if (!Number.isSafeInteger(params.dimension) || params.dimension < 1 || params.dimension >= inputDimension) {
    throw new LanceError('INVALID_ARGUMENT',
      `PCA dimension must be between 1 and input dimension ${inputDimension - 1}`);
  }
  if (!Number.isSafeInteger(sampleSize) || sampleSize < params.dimension + 1) {
    throw new LanceError('INVALID_ARGUMENT',
      `PCA sampleSize must be at least dimension + 1 (${params.dimension + 1})`);
  }
  if (!Number.isSafeInteger(samplingSeed) || samplingSeed < 0) {
    throw new LanceError('INVALID_ARGUMENT', 'PCA samplingSeed must be a non-negative safe integer');
  }
  if (!Number.isSafeInteger(rowCount) || rowCount < params.dimension + 1) {
    throw new LanceError('INVALID_ARGUMENT',
      `PCA training requires at least ${params.dimension + 1} finite vectors; received ${rowCount}`);
  }
  const matrixElements = inputDimension * inputDimension;
  if (!Number.isSafeInteger(matrixElements) || matrixElements * 16 > MAX_MATRIX_BYTES) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'PCA training matrix exceeds the in-memory runtime limit');
  }
  return { dimension: params.dimension, sampleSize, samplingSeed };
}

function seededRandom(seed: number): () => number {
  let state = ((seed >>> 0) ^ Math.floor(seed / 0x1_0000_0000)) >>> 0;
  if (state === 0) state = 0x6d2b79f5;
  return () => {
    state ^= state << 13;
    state ^= state >>> 17;
    state ^= state << 5;
    return (state >>> 0) / 0x1_0000_0000;
  };
}

function sampledRowIndices(rowCount: number, count: number, seed: number): number[] {
  if (count >= rowCount) return Array.from({ length: rowCount }, (_, index) => index);
  const random = seededRandom(seed);
  const selected = new Set<number>();
  for (let index = rowCount - count; index < rowCount; index += 1) {
    const candidate = Math.floor(random() * (index + 1));
    selected.add(selected.has(candidate) ? index : candidate);
  }
  return [...selected].sort((left, right) => left - right);
}

function computeMean(rows: readonly LancePcaTrainingRow[], sample: readonly number[], dimension: number): Float64Array {
  const sums = new Float64Array(dimension);
  const corrections = new Float64Array(dimension);
  for (const rowIndex of sample) {
    const vector = rows[rowIndex]!.vector;
    for (let column = 0; column < dimension; column += 1) {
      const value = vector[column]!;
      if (!Number.isFinite(value) || !Number.isFinite(Math.fround(value))) {
        throw new LanceError('INVALID_ARGUMENT',
          `PCA input contains a value outside the finite Float32 range at dimension ${column}`);
      }
      const adjusted = value - corrections[column]!;
      const next = sums[column]! + adjusted;
      corrections[column] = (next - sums[column]!) - adjusted;
      sums[column] = next;
    }
  }
  const count = sample.length;
  for (let column = 0; column < dimension; column += 1) {
    sums[column] = sums[column]! / count;
    if (!Number.isFinite(sums[column]!)) {
      throw new LanceError('INVALID_ARGUMENT', 'PCA mean calculation produced a non-finite value');
    }
  }
  return sums;
}

function computeScatter(
  rows: readonly LancePcaTrainingRow[],
  sample: readonly number[],
  mean: Float64Array,
  dimension: number,
): Float64Array {
  const matrix = new Float64Array(dimension * dimension);
  const centered = new Float64Array(dimension);
  for (const rowIndex of sample) {
    const vector = rows[rowIndex]!.vector;
    if (vector.length !== dimension) {
      throw new LanceError('INVALID_ARGUMENT', 'PCA input vectors have inconsistent dimensions');
    }
    for (let column = 0; column < dimension; column += 1) {
      const value = vector[column]!;
      if (!Number.isFinite(value)) {
        throw new LanceError('INVALID_ARGUMENT', `PCA input contains a non-finite value at dimension ${column}`);
      }
      centered[column] = value - mean[column]!;
    }
    for (let row = 0; row < dimension; row += 1) {
      const rowValue = centered[row]!;
      const rowStart = row * dimension;
      for (let column = row; column < dimension; column += 1) {
        const offset = rowStart + column;
        const value = matrix[offset]! + rowValue * centered[column]!;
        if (!Number.isFinite(value)) {
          throw new LanceError('INVALID_ARGUMENT', `PCA scatter calculation overflowed at [${row}, ${column}]`);
        }
        matrix[offset] = value;
      }
    }
  }
  const count = sample.length;
  for (let row = 0; row < dimension; row += 1) {
    for (let column = row; column < dimension; column += 1) {
      const offset = row * dimension + column;
      const value = matrix[offset]! / count;
      matrix[offset] = value;
      matrix[column * dimension + row] = value;
    }
  }
  return matrix;
}

function symmetricEigen(matrix: Float64Array, dimension: number): Float64Array {
  let eigenvectors: Float64Array;
  try {
    eigenvectors = new Float64Array(dimension * dimension);
  } catch (error) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'PCA eigenvectors exceed the in-memory runtime limit', { cause: error });
  }
  for (let index = 0; index < dimension; index += 1) eigenvectors[index * dimension + index] = 1;

  let largestDiagonal = 0;
  for (let index = 0; index < dimension; index += 1) {
    largestDiagonal = Math.max(largestDiagonal, Math.abs(matrix[index * dimension + index]!));
  }
  const tolerance = Number.EPSILON * dimension * Math.max(largestDiagonal, Number.MIN_VALUE);
  const maxSweeps = Math.min(64, Math.max(12, Math.ceil(Math.log2(dimension)) * 2));
  let converged = dimension < 2;

  for (let sweep = 0; sweep < maxSweeps && !converged; sweep += 1) {
    for (let p = 0; p < dimension - 1; p += 1) {
      for (let q = p + 1; q < dimension; q += 1) {
        const pqOffset = p * dimension + q;
        const apq = matrix[pqOffset]!;
        if (Math.abs(apq) <= tolerance) continue;
        const ppOffset = p * dimension + p;
        const qqOffset = q * dimension + q;
        const tau = (matrix[qqOffset]! - matrix[ppOffset]!) / (2 * apq);
        const t = (tau >= 0 ? 1 : -1) / (Math.abs(tau) + Math.hypot(1, tau));
        const c = 1 / Math.sqrt(1 + t * t);
        const s = t * c;
        matrix[ppOffset] = matrix[ppOffset]! - t * apq;
        matrix[qqOffset] = matrix[qqOffset]! + t * apq;
        matrix[pqOffset] = 0;
        matrix[q * dimension + p] = 0;

        for (let k = 0; k < dimension; k += 1) {
          if (k === p || k === q) continue;
          const kpOffset = k * dimension + p;
          const kqOffset = k * dimension + q;
          const akp = matrix[kpOffset]!;
          const akq = matrix[kqOffset]!;
          const nextKp = c * akp - s * akq;
          const nextKq = s * akp + c * akq;
          matrix[kpOffset] = nextKp;
          matrix[p * dimension + k] = nextKp;
          matrix[kqOffset] = nextKq;
          matrix[q * dimension + k] = nextKq;
        }
        for (let k = 0; k < dimension; k += 1) {
          const kpOffset = k * dimension + p;
          const kqOffset = k * dimension + q;
          const vkp = eigenvectors[kpOffset]!;
          const vkq = eigenvectors[kqOffset]!;
          eigenvectors[kpOffset] = c * vkp - s * vkq;
          eigenvectors[kqOffset] = s * vkp + c * vkq;
        }
      }
    }
    let maxOffDiagonal = 0;
    for (let row = 0; row < dimension; row += 1) {
      for (let column = row + 1; column < dimension; column += 1) {
        maxOffDiagonal = Math.max(maxOffDiagonal, Math.abs(matrix[row * dimension + column]!));
      }
    }
    converged = maxOffDiagonal <= tolerance;
  }
  if (!converged) {
    throw new LanceError('UNSUPPORTED_FEATURE', `PCA eigendecomposition did not converge for dimension ${dimension}`);
  }
  return eigenvectors;
}

export function trainLancePcaModel(
  rows: readonly LancePcaTrainingRow[],
  inputDimension: number,
  params: LancePcaParams,
): LancePcaModel {
  const normalized = normalizeLancePcaParams(params, inputDimension, rows.length);
  if (rows.some((row) => row.vector.length !== inputDimension)) {
    throw new LanceError('INVALID_ARGUMENT', 'PCA input vectors have inconsistent dimensions');
  }
  const sample = sampledRowIndices(rows.length, Math.min(rows.length, normalized.sampleSize), normalized.samplingSeed);
  const mean64 = computeMean(rows, sample, inputDimension);
  const scatter = computeScatter(rows, sample, mean64, inputDimension);
  const eigenvectors = symmetricEigen(scatter, inputDimension);
  const eigenvalues = Array.from({ length: inputDimension }, (_, index) => scatter[index * inputDimension + index]!);
  const order = Array.from({ length: inputDimension }, (_, index) => index)
    .sort((left, right) => eigenvalues[right]! - eigenvalues[left]!);
  const lambdaMax = eigenvalues[order[0]!]!;
  const rankTolerance = Math.max(Number.MIN_VALUE, 1e-10 * Math.abs(lambdaMax));
  let effectiveRank = 0;
  for (let index = 0; index < inputDimension; index += 1) {
    const value = eigenvalues[index]!;
    if (!Number.isFinite(value) || value < -rankTolerance) {
      throw new LanceError('INVALID_ARGUMENT', `PCA eigendecomposition produced an invalid eigenvalue at ${index}`);
    }
    if (value > rankTolerance) effectiveRank += 1;
  }
  if (effectiveRank < normalized.dimension) {
    throw new LanceError('INVALID_ARGUMENT',
      `PCA training data has effective rank ${effectiveRank}, below output dimension ${normalized.dimension}`);
  }

  const transformMatrix: number[] = [];
  for (const component of order.slice(0, normalized.dimension)) {
    let normSquared = 0;
    let pivot = 0;
    let pivotMagnitude = -1;
    const basis = new Array<number>(inputDimension);
    for (let row = 0; row < inputDimension; row += 1) {
      const value = eigenvectors[row * inputDimension + component]!;
      basis[row] = value;
      normSquared += value * value;
      const magnitude = Math.abs(value);
      if (magnitude > pivotMagnitude) {
        pivot = row;
        pivotMagnitude = magnitude;
      }
    }
    const norm = Math.sqrt(normSquared);
    if (!Number.isFinite(norm) || norm <= 0) {
      throw new LanceError('INVALID_ARGUMENT', 'PCA eigenvector has an invalid norm');
    }
    const sign = basis[pivot]! < 0 ? -1 : 1;
    for (const value of basis) {
      const converted = Math.fround(sign * value / norm);
      if (!Number.isFinite(converted)) {
        throw new LanceError('INVALID_ARGUMENT', 'PCA transform matrix exceeds the Float32 range');
      }
      transformMatrix.push(converted === 0 ? 0 : converted);
    }
  }
  const mean = Array.from(mean64, (value) => {
    const converted = Math.fround(value);
    if (!Number.isFinite(converted)) {
      throw new LanceError('INVALID_ARGUMENT', 'PCA mean exceeds the Float32 range');
    }
    return converted === 0 ? 0 : converted;
  });
  return {
    inputDimension,
    outputDimension: normalized.dimension,
    transformMatrix,
    mean,
  };
}

export function projectLancePcaVector(query: readonly number[], model: LancePcaModel): number[] {
  if (query.length !== model.inputDimension) {
    throw new LanceError('INVALID_ARGUMENT', 'PCA vector dimension does not match its model');
  }
  const centered = query.map((value, index) => {
    const converted = Math.fround(value);
    if (!Number.isFinite(converted)) {
      throw new LanceError('INVALID_ARGUMENT', `PCA input is outside the finite Float32 range at dimension ${index}`);
    }
    const result = Math.fround(converted - model.mean[index]!);
    if (!Number.isFinite(result)) {
      throw new LanceError('INVALID_ARGUMENT', `PCA centering produced a non-finite value at dimension ${index}`);
    }
    return result;
  });
  const projected = new Array<number>(model.outputDimension);
  for (let row = 0; row < model.outputDimension; row += 1) {
    let value = 0;
    const rowStart = row * model.inputDimension;
    for (let column = 0; column < model.inputDimension; column += 1) {
      value = Math.fround(value + Math.fround(
        model.transformMatrix[rowStart + column]! * centered[column]!,
      ));
    }
    if (!Number.isFinite(value)) {
      throw new LanceError('INVALID_ARGUMENT', `PCA projection produced a non-finite value at dimension ${row}`);
    }
    projected[row] = value;
  }
  return projected;
}

function encodeFloat32Tensor(values: readonly number[], shape: readonly number[]): Uint8Array {
  const count = shape.reduce((product, dimension) => product * dimension, 1);
  if (count !== values.length || shape.length === 0 || shape.some((dimension) => !Number.isSafeInteger(dimension) || dimension < 1)) {
    throw new LanceError('INVALID_ARGUMENT', 'PCA tensor shape does not match its values');
  }
  const data = new Uint8Array(values.length * 4);
  const view = new DataView(data.buffer);
  for (let index = 0; index < values.length; index += 1) {
    const value = values[index]!;
    if (!Number.isFinite(value) || !Number.isFinite(Math.fround(value))) {
      throw new LanceError('INVALID_ARGUMENT', 'PCA tensors must contain finite Float32 values');
    }
    view.setFloat32(index * 4, value, true);
  }
  return concatBytes([
    encodeProtoUint(1, 2n),
    encodePackedUint64(2, shape.map(BigInt)),
    encodeProtoBytes(3, data),
  ]);
}

export function encodeLancePcaModel(model: LancePcaModel): Uint8Array {
  if (model.outputDimension < 1 || model.outputDimension >= model.inputDimension ||
      model.mean.length !== model.inputDimension ||
      model.transformMatrix.length !== model.outputDimension * model.inputDimension) {
    throw new LanceError('INVALID_ARGUMENT', 'PCA model dimensions are inconsistent');
  }
  return concatBytes([
    encodeProtoUint(1, 1n),
    encodeProtoBytes(2, encodeFloat32Tensor(
      model.transformMatrix,
      [model.outputDimension, model.inputDimension],
    )),
    encodeProtoBytes(3, encodeFloat32Tensor(model.mean, [model.inputDimension])),
  ]);
}
