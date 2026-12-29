import { appendValues } from '../append-values.js';
import { LanceError } from '../errors.js';
import { rotateLanceRqVector, VECTOR_ROW_ID_KIND, type LanceRqRotation } from './vector-index-writer.js';
import { LanceFileReader } from '../file/reader.js';
import {
  primitivePhysicalColumnFields,
} from '../file/primitive-writer.js';
import type { LanceFixedSizeListValue, LancePrimitiveValue } from '../file/primitive-reader.js';
import type { LanceCompressionCodecs } from '../file/compression.js';
import type { LanceFieldDescriptor } from '../file/descriptor.js';
import {
  decodePrimitiveColumnLevelsPage, DenseFloatPage, readFixedSizeListPage, type FixedSizeListPage,
} from '../file/primitive-reader.js';
import type { LancePageMetadata } from '../file/column-metadata.js';
import { asBytes, asInteger, readPackedVarints, readProtoFields } from '../protobuf/wire.js';
import type { LanceStorage } from '../io/storage.js';
import { parseLanceRoaringDeletionVector } from './deletion-vector.js';
import type { LanceManifest, LanceManifestBasePath } from './manifest.js';
import type { LanceIndexMetadata } from './index-section.js';
import { projectLancePcaVector, type LancePcaModel } from './vector-pca.js';
import { lanceCosineDistance, normalizeLanceVector, readFiniteVector } from './vector-math.js';
import { canSkipPqDistance, createPqDistanceLookup } from './vector-pq-lookup.js';
import type { LanceScalarPredicate, LanceScalarPredicateExpression } from './scalar-predicate.js';

export type LanceVectorMetric = 'l2' | 'cosine' | 'dot';
export type LanceVectorQuery = readonly number[] | Float32Array | Float64Array;

export interface LanceVectorSearchOptions {
  readonly k?: number;
  readonly nprobes?: number;
  readonly ef?: number;
  readonly refineFactor?: number;
  readonly metric?: LanceVectorMetric;
  readonly fieldIds?: readonly number[];
  readonly predicate?: LanceScalarPredicate;
  readonly filter?: LanceScalarPredicateExpression;
  readonly signal?: AbortSignal;
}

export interface LanceVectorCandidate {
  readonly rowAddress: bigint;
  readonly distance: number;
}

export interface LanceIvfFlatSearch {
  readonly metric: LanceVectorMetric;
  readonly coveredFragments: ReadonlySet<bigint>;
  readonly candidates: readonly LanceVectorCandidate[];
  readonly quantized: boolean;
}

interface IvfModel {
  readonly offsets: readonly bigint[];
  readonly lengths: readonly bigint[];
  readonly centroids: readonly (readonly number[])[];
}

interface HnswPartitionMetadata {
  readonly entryPoint: number;
  readonly maxLevel: number;
  readonly maxConnections: number;
  readonly levelOffsets: readonly number[];
}

interface RowRange {
  readonly start: bigint;
  readonly end: bigint;
}

interface PageLocation {
  readonly start: bigint;
  readonly end: bigint;
}

const MAX_FRAGMENT_SPACE = 0x1_0000_0000n;
const UINT32_MAX = 0xffff_ffffn;
const UINT64_MAX = 0xffff_ffff_ffff_ffffn;

function resolveCandidateRowAddress(
  storedRowAddress: bigint,
  resolveRowAddress?: (rowAddress: bigint) => bigint | undefined,
  includeRowAddress?: (rowAddress: bigint) => boolean,
): bigint | undefined {
  const rowAddress = resolveRowAddress === undefined
    ? storedRowAddress
    : resolveRowAddress(storedRowAddress);
  if (rowAddress === undefined || includeRowAddress?.(rowAddress) === false) return undefined;
  return rowAddress;
}

function fieldText(metadata: ReadonlyMap<string, Uint8Array>, key: string): string | undefined {
  const value = metadata.get(key);
  if (value === undefined) return undefined;
  try {
    return new TextDecoder('utf-8', { fatal: true }).decode(value);
  } catch (error) {
    throw new LanceError('CORRUPT_FILE', `Vector index metadata ${key} is not valid UTF-8`, { cause: error });
  }
}

function uuidPath(uuid: Uint8Array): string {
  if (uuid.byteLength !== 16) throw new LanceError('CORRUPT_FILE', 'Index UUID must contain 16 bytes');
  const hex = Array.from(uuid, (value) => value.toString(16).padStart(2, '0')).join('');
  return `${hex.slice(0, 8)}-${hex.slice(8, 12)}-${hex.slice(12, 16)}-${hex.slice(16, 20)}-${hex.slice(20)}`;
}

function validRelativePath(path: string): boolean {
  return path.length > 0 && !path.startsWith('/') && !path.includes('\\') &&
    path.split('/').every((part) => part.length > 0 && part !== '.' && part !== '..');
}

async function openIndexFile(
  storage: LanceStorage,
  basePaths: readonly LanceManifestBasePath[],
  metadata: LanceIndexMetadata,
  path: string,
): Promise<Awaited<ReturnType<LanceStorage['open']>> | undefined> {
  if (!validRelativePath(path)) return undefined;
  const uuid = uuidPath(metadata.uuid);
  if (metadata.baseId === undefined) return storage.open(`_indices/${uuid}/${path}`);
  const base = basePaths.find((candidate) => candidate.id === metadata.baseId);
  if (base === undefined || storage.openBasePath === undefined) return undefined;
  return storage.openBasePath(base.path, base.isDatasetRoot ? `_indices/${uuid}/${path}` : `${uuid}/${path}`);
}

function repeatedUnsigned(fields: ReturnType<typeof readProtoFields>, number: number, label: string): bigint[] {
  const values: bigint[] = [];
  for (const field of fields) {
    if (field.number !== number) continue;
    if (field.wireType === 0) values.push(asInteger(field, label));
    else if (field.wireType === 2) appendValues(values, readPackedVarints(asBytes(field, label)));
    else throw new LanceError('CORRUPT_FILE', `IVF ${label} has an invalid wire type`);
  }
  return values;
}

function readFloat32Values(bytes: Uint8Array, label: string): number[] {
  if (bytes.byteLength % 4 !== 0) throw new LanceError('CORRUPT_FILE', `${label} byte length is not divisible by four`);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const values: number[] = [];
  for (let offset = 0; offset < bytes.byteLength; offset += 4) values.push(view.getFloat32(offset, true));
  return values;
}

function readPackedFloats(fields: ReturnType<typeof readProtoFields>, number: number, label: string): number[] {
  const values: number[] = [];
  for (const field of fields) {
    if (field.number !== number) continue;
    if (field.wireType === 5 && field.bytes !== undefined) {
      values.push(new DataView(field.bytes.buffer, field.bytes.byteOffset, 4).getFloat32(0, true));
    } else if (field.wireType === 2 && field.bytes !== undefined) {
      appendValues(values, readFloat32Values(field.bytes, label));
    } else {
      throw new LanceError('CORRUPT_FILE', `IVF ${label} has an invalid wire type`);
    }
  }
  return values;
}

function halfToNumber(half: number): number {
  const sign = (half & 0x8000) === 0 ? 1 : -1;
  const exponent = (half >>> 10) & 0x1f;
  const mantissa = half & 0x03ff;
  if (exponent === 0) return sign * Math.pow(2, -14) * (mantissa / 1024);
  if (exponent === 0x1f) return mantissa === 0 ? sign * Infinity : Number.NaN;
  return sign * Math.pow(2, exponent - 15) * (1 + mantissa / 1024);
}

function bfloat16ToNumber(bits: number): number {
  const view = new DataView(new ArrayBuffer(4));
  view.setUint32(0, bits << 16, true);
  return view.getFloat32(0, true);
}

function readTensor(bytes: Uint8Array, label: string): {
  readonly dataType: bigint;
  readonly shape: readonly bigint[];
  readonly values: readonly number[];
} {
  let dataType: bigint | undefined;
  let data: Uint8Array | undefined;
  const shape: bigint[] = [];
  for (const field of readProtoFields(bytes)) {
    if (field.number === 1) dataType = asInteger(field, `${label} data type`);
    else if (field.number === 2) appendValues(shape, repeatedUnsigned([field], 2, `${label} shape`));
    else if (field.number === 3) data = asBytes(field, `${label} data`);
  }
  if (dataType === undefined || data === undefined || shape.length === 0) {
    throw new LanceError('CORRUPT_FILE', `${label} tensor is incomplete`);
  }
  const length = shape.reduce((product, value) => product * value, 1n);
  if (length > BigInt(Number.MAX_SAFE_INTEGER)) throw new LanceError('UNSUPPORTED_FEATURE', `${label} tensor is too large for this runtime`);
  const elementCount = Number(length);
  let values: number[];
  if (dataType === 0n) {
    if (data.byteLength !== elementCount * 2) throw new LanceError('CORRUPT_FILE', `${label} BFloat16 tensor length is invalid`);
    const view = new DataView(data.buffer, data.byteOffset, data.byteLength);
    values = Array.from({ length: elementCount }, (_, index) => bfloat16ToNumber(view.getUint16(index * 2, true)));
  } else if (dataType === 1n) {
    if (data.byteLength !== elementCount * 2) throw new LanceError('CORRUPT_FILE', `${label} Float16 tensor length is invalid`);
    const view = new DataView(data.buffer, data.byteOffset, data.byteLength);
    values = Array.from({ length: elementCount }, (_, index) => halfToNumber(view.getUint16(index * 2, true)));
  } else if (dataType === 2n) {
    if (data.byteLength !== elementCount * 4) throw new LanceError('CORRUPT_FILE', `${label} Float32 tensor length is invalid`);
    values = readFloat32Values(data, label);
  } else if (dataType === 3n) {
    if (data.byteLength !== elementCount * 8) throw new LanceError('CORRUPT_FILE', `${label} Float64 tensor length is invalid`);
    const view = new DataView(data.buffer, data.byteOffset, data.byteLength);
    values = Array.from({ length: elementCount }, (_, index) => view.getFloat64(index * 8, true));
  } else {
    throw new LanceError('UNSUPPORTED_FEATURE', `${label} tensor must contain floating-point values`);
  }
  if (values.some((value) => !Number.isFinite(value))) throw new LanceError('CORRUPT_FILE', `${label} tensor contains a non-finite value`);
  return { dataType, shape, values };
}

export function readLancePcaModel(bytes: Uint8Array): LancePcaModel {
  let version: bigint | undefined;
  let transformBytes: Uint8Array | undefined;
  let meanBytes: Uint8Array | undefined;
  for (const field of readProtoFields(bytes)) {
    if (field.number === 1) {
      if (version !== undefined) throw new LanceError('CORRUPT_FILE', 'PCA model version is repeated');
      version = asInteger(field, 'PCA model version');
    } else if (field.number === 2) {
      if (transformBytes !== undefined) throw new LanceError('CORRUPT_FILE', 'PCA transform matrix is repeated');
      transformBytes = asBytes(field, 'PCA transform matrix');
    } else if (field.number === 3) {
      if (meanBytes !== undefined) throw new LanceError('CORRUPT_FILE', 'PCA mean is repeated');
      meanBytes = asBytes(field, 'PCA mean');
    }
  }
  if (version !== 1n || transformBytes === undefined || meanBytes === undefined) {
    throw new LanceError('CORRUPT_FILE', 'PCA model is incomplete or uses an unsupported model version');
  }

  const transform = readTensor(transformBytes, 'PCA transform matrix');
  const mean = readTensor(meanBytes, 'PCA mean');
  if (transform.dataType !== 2n || mean.dataType !== 2n ||
      transform.shape.length !== 2 || mean.shape.length !== 1) {
    throw new LanceError('CORRUPT_FILE', 'PCA tensors must use the declared Float32 matrix and vector shapes');
  }
  const outputDimension = transform.shape[0]!;
  const inputDimension = transform.shape[1]!;
  if (outputDimension === 0n || inputDimension === 0n || outputDimension >= inputDimension ||
      inputDimension !== mean.shape[0] ||
      outputDimension > BigInt(Number.MAX_SAFE_INTEGER) ||
      inputDimension > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new LanceError('CORRUPT_FILE', 'PCA model dimensions are invalid or inconsistent');
  }
  return {
    inputDimension: Number(inputDimension),
    outputDimension: Number(outputDimension),
    transformMatrix: transform.values,
    mean: mean.values,
  };
}

export async function readLanceIvfRqPcaModel(
  storage: LanceStorage,
  manifest: LanceManifest,
  metadata: LanceIndexMetadata,
  fieldId: number,
  options: {
    readonly signal?: AbortSignal;
    readonly compressionCodecs?: LanceCompressionCodecs;
    readonly enableUnstableFileVersion23?: boolean;
  } = {},
): Promise<LancePcaModel> {
  if (metadata.indexVersion !== 4 || metadata.indexFeatureFlags !== 0n) {
    throw new LanceError('CORRUPT_FILE', 'PCA model loading requires a V4 vector index');
  }
  const indexFileEntry = metadata.files.find((file) => file.path.endsWith('index.idx'));
  if (indexFileEntry === undefined) {
    throw new LanceError('CORRUPT_FILE', 'V4 vector index has no index file');
  }
  const indexFile = await openIndexFile(storage, manifest.basePaths, metadata, indexFileEntry.path);
  if (indexFile === undefined) {
    throw new LanceError('IO_FAILURE', 'V4 vector index file could not be opened');
  }
  try {
    const indexReader = await LanceFileReader.open(indexFile, {
      ...(options.signal === undefined ? {} : { signal: options.signal }),
      ...(options.compressionCodecs === undefined ? {} : { compressionCodecs: options.compressionCodecs }),
      ...(options.enableUnstableFileVersion23 === undefined
        ? {}
        : { enableUnstableFileVersion23: options.enableUnstableFileVersion23 }),
    });
    const indexMetadata = indexReader.schema.metadata;
    const indexConfigurationText = fieldText(indexMetadata, 'lance:index');
    if (indexConfigurationText === undefined) {
      throw new LanceError('CORRUPT_FILE', 'V4 vector index has no physical index configuration');
    }
    let indexConfiguration: unknown;
    try {
      indexConfiguration = JSON.parse(indexConfigurationText);
    } catch (error) {
      throw new LanceError('CORRUPT_FILE', 'IVF index configuration is not valid JSON', { cause: error });
    }
    if (typeof indexConfiguration !== 'object' || indexConfiguration === null) {
      throw new LanceError('CORRUPT_FILE', 'IVF index configuration must be a JSON object');
    }
    const config = indexConfiguration as { type?: unknown; distance_type?: unknown };
    if (config.type !== 'IVF_RQ' || config.distance_type !== 'l2') {
      throw new LanceError('CORRUPT_FILE', 'V4 vector indexes require IVF_RQ with the L2 metric');
    }
    const pcaBufferText = fieldText(indexMetadata, 'lance:pca');
    if (pcaBufferText === undefined || !/^[1-9][0-9]*$/u.test(pcaBufferText)) {
      throw new LanceError('CORRUPT_FILE', 'V4 vector index has an invalid PCA global buffer reference');
    }
    const pcaBufferPosition = Number(pcaBufferText);
    if (!Number.isSafeInteger(pcaBufferPosition) || pcaBufferPosition >= indexReader.footer.numGlobalBuffers) {
      throw new LanceError('CORRUPT_FILE', 'PCA global buffer reference is out of range');
    }
    const pcaModel = readLancePcaModel(await indexReader.readGlobalBuffer(pcaBufferPosition));
    const vectorField = manifest.fields.find((field) => field.id === fieldId);
    const vectorType = vectorField === undefined ? undefined : fixedSizeListType(vectorField.logicalType);
    if (vectorType === undefined || vectorType.dimension !== pcaModel.inputDimension) {
      throw new LanceError('CORRUPT_FILE', 'PCA model input dimension does not match the indexed vector field');
    }
    return pcaModel;
  } finally {
    await indexFile.close?.();
  }
}

function readIvfModel(bytes: Uint8Array, expectedDimension: number): IvfModel {
  const fields = readProtoFields(bytes);
  const offsets = repeatedUnsigned(fields, 2, 'partition offsets');
  const lengths = repeatedUnsigned(fields, 3, 'partition lengths');
  if (lengths.length === 0 || lengths.some((length) => length > UINT32_MAX)) {
    throw new LanceError('CORRUPT_FILE', 'IVF partition lengths are empty or exceed uint32');
  }
  if (offsets.length !== 0 && offsets.length !== lengths.length) {
    throw new LanceError('CORRUPT_FILE', 'IVF partition offsets and lengths have different counts');
  }
  const normalizedOffsets: bigint[] = [];
  let nextOffset = 0n;
  for (let index = 0; index < lengths.length; index += 1) {
    const offset = offsets[index] ?? nextOffset;
    if (offset < nextOffset) throw new LanceError('CORRUPT_FILE', 'IVF partition ranges overlap or are out of order');
    normalizedOffsets.push(offset);
    nextOffset = offset + lengths[index]!;
  }

  const tensorField = fields.find((field) => field.number === 4);
  let flatCentroids = readPackedFloats(fields, 1, 'centroids');
  if (tensorField !== undefined) {
    const tensor = readTensor(asBytes(tensorField, 'IVF centroid tensor'), 'IVF centroids');
    if (tensor.shape.length !== 2 || tensor.shape[0] !== BigInt(lengths.length) ||
        tensor.shape[1] !== BigInt(expectedDimension)) {
      throw new LanceError('CORRUPT_FILE', 'IVF centroid tensor shape does not match its partitions and vector dimension');
    }
    flatCentroids = [...tensor.values];
  }
  if (flatCentroids.length !== lengths.length * expectedDimension) {
    throw new LanceError('CORRUPT_FILE', 'IVF centroid count does not match its partition count and vector dimension');
  }
  const centroids: number[][] = [];
  for (let start = 0; start < flatCentroids.length; start += expectedDimension) {
    const centroid = flatCentroids.slice(start, start + expectedDimension);
    if (centroid.some((value) => !Number.isFinite(value))) throw new LanceError('CORRUPT_FILE', 'IVF centroid contains a non-finite value');
    centroids.push(centroid);
  }
  return { offsets: normalizedOffsets, lengths, centroids };
}

export function lanceVectorDistance(
  query: readonly number[],
  vector: readonly number[],
  metric: LanceVectorMetric,
): number {
  if (query.length !== vector.length) throw new LanceError('CORRUPT_FILE', 'Vector dimension does not match its IVF index');
  if (metric === 'cosine') return Math.fround(lanceCosineDistance(query, vector));
  if (metric === 'dot') {
    let dot = 0;
    for (let index = 0; index < query.length; index += 1) dot += query[index]! * vector[index]!;
    return Math.fround(1 - dot);
  }
  let l2 = 0;
  for (let index = 0; index < query.length; index += 1) {
    const delta = query[index]! - vector[index]!;
    l2 += delta * delta;
  }
  return Math.fround(l2);
}

function compareCandidates(left: LanceVectorCandidate, right: LanceVectorCandidate): number {
  const leftDistance = Number.isNaN(left.distance) ? Infinity : left.distance;
  const rightDistance = Number.isNaN(right.distance) ? Infinity : right.distance;
  if (leftDistance < rightDistance) return -1;
  if (leftDistance > rightDistance) return 1;
  return left.rowAddress < right.rowAddress ? -1 : left.rowAddress > right.rowAddress ? 1 : 0;
}

export class LanceVectorTopK<T extends LanceVectorCandidate = LanceVectorCandidate> {
  private readonly heap: T[] = [];

  constructor(readonly k: number) {}

  add(candidate: T): void {
    if (this.k === 0) return;
    if (this.heap.length < this.k) {
      this.heap.push(candidate);
      this.siftUp(this.heap.length - 1);
      return;
    }
    if (compareCandidates(candidate, this.heap[0]!) >= 0) return;
    this.heap[0] = candidate;
    this.siftDown(0);
  }

  values(): readonly T[] {
    return [...this.heap].sort(compareCandidates);
  }

  distanceLimit(): number | undefined {
    return this.k > 0 && this.heap.length === this.k
      ? this.heap[0]!.distance : undefined;
  }

  private siftUp(index: number): void {
    while (index > 0) {
      const parent = Math.floor((index - 1) / 2);
      if (compareCandidates(this.heap[parent]!, this.heap[index]!) >= 0) break;
      [this.heap[parent], this.heap[index]] = [this.heap[index]!, this.heap[parent]!];
      index = parent;
    }
  }

  private siftDown(index: number): void {
    while (true) {
      const left = index * 2 + 1;
      const right = left + 1;
      let worse = index;
      if (left < this.heap.length && compareCandidates(this.heap[left]!, this.heap[worse]!) > 0) worse = left;
      if (right < this.heap.length && compareCandidates(this.heap[right]!, this.heap[worse]!) > 0) worse = right;
      if (worse === index) return;
      [this.heap[index], this.heap[worse]] = [this.heap[worse]!, this.heap[index]!];
      index = worse;
    }
  }
}

function fixedSizeListType(logicalType: string): { readonly itemType: string; readonly dimension: number } | undefined {
  const match = /^fixed_size_list:(.+):(\d+)$/u.exec(logicalType);
  if (match === null) return undefined;
  const dimension = Number(match[2]);
  if (!Number.isSafeInteger(dimension) || dimension < 1) {
    throw new LanceError('CORRUPT_FILE', 'FixedSizeList dimension must be a positive safe integer');
  }
  return { itemType: match[1]!, dimension };
}

function pageLocations(pages: readonly { readonly numRows: bigint }[], rowCount: bigint, label: string): PageLocation[] {
  let start = 0n;
  const locations = pages.map((page) => {
    const location = { start, end: start + page.numRows };
    start = location.end;
    return location;
  });
  if (start !== rowCount) throw new LanceError('CORRUPT_FILE', `${label} pages do not cover the row domain`);
  return locations;
}

async function cachedColumnReader<T>(input: {
  readonly reader: LanceFileReader;
  readonly columnIndex: number;
  readonly rowCount: bigint;
  readonly label: string;
  readonly decodePage: (pageIndex: number, page: LancePageMetadata) => Promise<readonly T[]>;
}): Promise<(row: bigint) => Promise<T | undefined>> {
  const column = await input.reader.readColumn(input.columnIndex);
  const locations = pageLocations(column.pages, input.rowCount, input.label);
  const cachedPages = new Map<number, readonly T[]>();
  return async (row) => {
    if (row < 0n || row >= input.rowCount) {
      throw new LanceError('CORRUPT_FILE', `${input.label} row is outside the column`);
    }
    let low = 0;
    let high = locations.length - 1;
    while (low <= high) {
      const middle = low + Math.floor((high - low) / 2);
      const location = locations[middle]!;
      if (row < location.start) high = middle - 1;
      else if (row >= location.end) low = middle + 1;
      else {
        let pageValues = cachedPages.get(middle);
        if (pageValues === undefined) {
          pageValues = await input.decodePage(middle, column.pages[middle]!);
          if (BigInt(pageValues.length) !== column.pages[middle]!.numRows) {
            throw new LanceError('CORRUPT_FILE', `${input.label} page has an invalid row count`);
          }
          cachedPages.set(middle, pageValues);
          if (cachedPages.size > 8) cachedPages.delete(cachedPages.keys().next().value!);
        } else {
          cachedPages.delete(middle);
          cachedPages.set(middle, pageValues);
        }
        return pageValues[Number(row - location.start)];
      }
    }
    throw new LanceError('CORRUPT_FILE', `${input.label} pages do not cover a selected row`);
  };
}

interface HnswCandidate {
  readonly id: number;
  readonly distance: number;
}

function compareHnswCandidates(left: HnswCandidate, right: HnswCandidate): number {
  const leftDistance = Number.isNaN(left.distance) ? Infinity : left.distance;
  const rightDistance = Number.isNaN(right.distance) ? Infinity : right.distance;
  if (leftDistance < rightDistance) return -1;
  if (leftDistance > rightDistance) return 1;
  return left.id - right.id;
}

function insertHnswCandidate(queue: HnswCandidate[], candidate: HnswCandidate, limit = Number.MAX_SAFE_INTEGER): void {
  let low = 0;
  let high = queue.length;
  while (low < high) {
    const middle = low + Math.floor((high - low) / 2);
    if (compareHnswCandidates(queue[middle]!, candidate) <= 0) low = middle + 1;
    else high = middle;
  }
  queue.splice(low, 0, candidate);
  if (queue.length > limit) queue.pop();
}

async function searchHnswPartition(input: {
  readonly entryPoint: number;
  readonly highestLevel: number;
  readonly levelNeighbors: readonly ReadonlyMap<number, readonly number[]>[];
  readonly distanceAt: (id: number) => Promise<number>;
  readonly ef: number;
}): Promise<readonly HnswCandidate[]> {
  const distances = new Map<number, number>();
  const distanceAt = async (id: number): Promise<number> => {
    const known = distances.get(id);
    if (known !== undefined) return known;
    const distance = await input.distanceAt(id);
    distances.set(id, distance);
    return distance;
  };
  let entryPoint = input.entryPoint;
  for (let level = input.highestLevel; level > 0; level -= 1) {
    let entryDistance = await distanceAt(entryPoint);
    let improved = true;
    while (improved) {
      improved = false;
      for (const neighbor of input.levelNeighbors[level]!.get(entryPoint) ?? []) {
        const distance = await distanceAt(neighbor);
        if (distance < entryDistance || distance === entryDistance && neighbor < entryPoint) {
          entryPoint = neighbor;
          entryDistance = distance;
          improved = true;
        }
      }
    }
  }

  const start = { id: entryPoint, distance: await distanceAt(entryPoint) };
  const candidates = [start];
  const results = [start];
  const visited = new Set([entryPoint]);
  const neighbors = input.levelNeighbors[0]!;
  while (candidates.length > 0) {
    const current = candidates.shift()!;
    const worst = results[results.length - 1]!;
    if (results.length >= input.ef && compareHnswCandidates(current, worst) > 0) break;
    for (const neighbor of neighbors.get(current.id) ?? []) {
      if (visited.has(neighbor)) continue;
      visited.add(neighbor);
      const candidate = { id: neighbor, distance: await distanceAt(neighbor) };
      if (results.length < input.ef || compareHnswCandidates(candidate, results[results.length - 1]!) < 0) {
        insertHnswCandidate(candidates, candidate);
        insertHnswCandidate(results, candidate, input.ef);
      }
    }
  }
  return results;
}

function selectedRanges(model: IvfModel, query: readonly number[], metric: LanceVectorMetric, nprobes: number): RowRange[] {
  const selected = model.centroids
    .map((centroid, partition) => ({
      partition,
      distance: lanceVectorDistance(query, centroid, metric),
    }))
    .sort((left, right) => {
      if (left.distance < right.distance) return -1;
      if (left.distance > right.distance) return 1;
      return left.partition - right.partition;
    })
    .slice(0, nprobes)
    .map(({ partition }) => ({
      start: model.offsets[partition]!,
      end: model.offsets[partition]! + model.lengths[partition]!,
    }))
    .filter((range) => range.end > range.start)
    .sort((left, right) => left.start < right.start ? -1 : left.start > right.start ? 1 : 0);
  const merged: RowRange[] = [];
  for (const range of selected) {
    const previous = merged.at(-1);
    if (previous === undefined || range.start > previous.end) merged.push(range);
    else if (range.end > previous.end) merged[merged.length - 1] = { start: previous.start, end: range.end };
  }
  return merged;
}

function selectedPartitionIds(
  model: IvfModel,
  query: readonly number[],
  metric: LanceVectorMetric,
  nprobes: number,
): number[] {
  return model.centroids
    .map((centroid, partition) => ({ partition, distance: lanceVectorDistance(query, centroid, metric) }))
    .sort((left, right) => left.distance < right.distance ? -1 :
      left.distance > right.distance ? 1 : left.partition - right.partition)
    .slice(0, nprobes)
    .map(({ partition }) => partition)
    .sort((left, right) => left - right);
}

function uint64(value: unknown, label: string): bigint | undefined {
  if (typeof value === 'bigint' && value >= 0n && value <= UINT64_MAX) return value;
  if (typeof value === 'number' && Number.isSafeInteger(value) && value >= 0) return BigInt(value);
  if (value === null) return undefined;
  throw new LanceError('CORRUPT_FILE', `${label} contains an invalid uint64 value`);
}

function numericVector(value: unknown, dimension: number, itemType: string): readonly number[] | undefined {
  if (value === null) return undefined;
  if (!Array.isArray(value) || value.length !== dimension) {
    throw new LanceError('CORRUPT_FILE', 'IVF_FLAT vector has an invalid shape or element type');
  }
  if (itemType === 'lance.bfloat16') {
    const vector = value.map((item) => {
      if (!(item instanceof Uint8Array) || item.byteLength !== 2) {
        throw new LanceError('CORRUPT_FILE', 'BFloat16 vector contains an invalid two-byte value');
      }
      return bfloat16ToNumber(new DataView(item.buffer, item.byteOffset, 2).getUint16(0, true));
    });
    return vector.every(Number.isFinite) ? vector : undefined;
  }
  if (value.some((item) => typeof item !== 'number')) {
    throw new LanceError('CORRUPT_FILE', 'IVF_FLAT vector has an invalid shape or element type');
  }
  return (value as number[]).every(Number.isFinite) ? value as number[] : undefined;
}

function uint32Number(value: unknown, label: string): number {
  if (typeof value === 'number' && Number.isSafeInteger(value) && value >= 0 && value <= 0xffff_ffff) {
    return value;
  }
  if (typeof value === 'bigint' && value >= 0n && value <= UINT32_MAX) return Number(value);
  throw new LanceError('CORRUPT_FILE', `${label} contains an invalid uint32 value`);
}

function numericByteVector(
  value: unknown,
  dimension: number,
  label = 'IVF_PQ code',
): readonly number[] | undefined {
  if (value === null) return undefined;
  if (!Array.isArray(value) || value.length !== dimension || value.some((item) =>
    typeof item !== 'number' || !Number.isInteger(item) || item < 0 || item > 0xff)) {
    throw new LanceError('CORRUPT_FILE', `${label} has an invalid shape or byte value`);
  }
  return value as number[];
}

interface PqStorageMetadata {
  readonly codebookPosition: number;
  readonly numBits: 4 | 8;
  readonly numSubVectors: number;
  readonly dimension: number;
  readonly transposed: boolean;
}

interface SqStorageMetadata {
  readonly numBits: 8;
  readonly dimension: number;
  readonly minimum: number;
  readonly maximum: number;
}

function parsePqStorageMetadata(metadata: ReadonlyMap<string, Uint8Array>): PqStorageMetadata | undefined {
  const metadataText = fieldText(metadata, 'storage_metadata');
  if (metadataText === undefined) return undefined;
  let outer: unknown;
  try {
    outer = JSON.parse(metadataText);
  } catch (error) {
    throw new LanceError('CORRUPT_FILE', 'IVF_PQ storage metadata is not valid JSON', { cause: error });
  }
  if (!Array.isArray(outer) || outer.length !== 1) {
    throw new LanceError('CORRUPT_FILE', 'IVF_PQ storage metadata must contain one quantizer entry');
  }
  let value: unknown = outer[0];
  if (typeof value === 'string') {
    try {
      value = JSON.parse(value);
    } catch (error) {
      throw new LanceError('CORRUPT_FILE', 'IVF_PQ quantizer metadata is not valid JSON', { cause: error });
    }
  }
  if (typeof value !== 'object' || value === null) {
    throw new LanceError('CORRUPT_FILE', 'IVF_PQ quantizer metadata must be an object');
  }
  const root = value as Record<string, unknown>;
  const pq = typeof root.pq === 'object' && root.pq !== null ? root.pq as Record<string, unknown> : root;
  const codebookPosition = pq.codebook_position;
  const numBits = pq.nbits;
  const numSubVectors = pq.num_sub_vectors;
  const dimension = pq.dimension;
  const transposed = pq.transposed;
  if (!Number.isSafeInteger(codebookPosition) || (codebookPosition as number) < 1 ||
      (numBits !== 4 && numBits !== 8) || !Number.isSafeInteger(numSubVectors) ||
      (numSubVectors as number) < 1 || !Number.isSafeInteger(dimension) ||
      (dimension as number) < 1 || typeof transposed !== 'boolean') {
    throw new LanceError('CORRUPT_FILE', 'IVF_PQ quantizer metadata contains invalid parameters');
  }
  if (numBits === 4 && (numSubVectors as number) % 2 !== 0) {
    throw new LanceError('CORRUPT_FILE', 'IVF_PQ 4-bit subvector count is not even');
  }
  return {
    codebookPosition: codebookPosition as number,
    numBits,
    numSubVectors: numSubVectors as number,
    dimension: dimension as number,
    transposed,
  };
}

function parseSqStorageMetadata(metadata: ReadonlyMap<string, Uint8Array>): SqStorageMetadata | undefined {
  const metadataText = fieldText(metadata, 'storage_metadata');
  if (metadataText === undefined) return undefined;
  let outer: unknown;
  try {
    outer = JSON.parse(metadataText);
  } catch (error) {
    throw new LanceError('CORRUPT_FILE', 'IVF_SQ storage metadata is not valid JSON', { cause: error });
  }
  if (!Array.isArray(outer) || outer.length !== 1) {
    throw new LanceError('CORRUPT_FILE', 'IVF_SQ storage metadata must contain one quantizer entry');
  }
  let entry: unknown = outer[0];
  if (typeof entry === 'string') {
    try {
      entry = JSON.parse(entry);
    } catch (error) {
      throw new LanceError('CORRUPT_FILE', 'IVF_SQ quantizer metadata is not valid JSON', { cause: error });
    }
  }
  if (typeof entry !== 'object' || entry === null) {
    throw new LanceError('CORRUPT_FILE', 'IVF_SQ quantizer metadata must be an object');
  }
  const root = entry as Record<string, unknown>;
  const value = typeof root.sq === 'object' && root.sq !== null
    ? root.sq as Record<string, unknown>
    : root;
  const dimension = value.dim;
  const numBits = value.num_bits;
  const bounds = value.bounds;
  if (typeof bounds !== 'object' || bounds === null) {
    throw new LanceError('CORRUPT_FILE', 'IVF_SQ quantizer metadata has no bounds object');
  }
  const minimum = (bounds as Record<string, unknown>).start;
  const maximum = (bounds as Record<string, unknown>).end;
  if (!Number.isSafeInteger(dimension) || (dimension as number) < 1 || numBits !== 8 ||
      typeof minimum !== 'number' || !Number.isFinite(minimum) ||
      typeof maximum !== 'number' || !Number.isFinite(maximum) || minimum > maximum ||
      !Number.isFinite(maximum - minimum)) {
    throw new LanceError('CORRUPT_FILE', 'IVF_SQ quantizer metadata contains invalid bounds or parameters');
  }
  return {
    numBits,
    dimension: dimension as number,
    minimum,
    maximum,
  };
}

interface AuxiliaryIvfPartitions {
  readonly offsets: readonly bigint[];
  readonly lengths: readonly bigint[];
}

function parseRqStorageMetadata(metadata: ReadonlyMap<string, Uint8Array>): {
  readonly numBits: number;
  readonly codeDim: number;
  readonly rotationType: 'fast' | 'matrix';
  readonly packed: boolean;
  readonly queryEstimator: 'raw_query' | 'residual_query';
  readonly rotationPosition?: number;
  readonly fastRotationSigns?: Uint8Array;
} | undefined {
  const legacyText = fieldText(metadata, 'lance:rabit');
  const metadataText = legacyText ?? fieldText(metadata, 'storage_metadata');
  if (metadataText === undefined) return undefined;
  let value: unknown;
  try {
    value = JSON.parse(metadataText);
    if (legacyText === undefined) {
      if (!Array.isArray(value) || value.length !== 1) {
        throw new LanceError('CORRUPT_FILE', 'IVF_RQ storage metadata must contain one quantizer entry');
      }
      value = typeof value[0] === 'string' ? JSON.parse(value[0]) : value[0];
    }
  } catch (error) {
    throw new LanceError('CORRUPT_FILE', 'IVF_RQ metadata is not valid JSON', { cause: error });
  }
  if (typeof value !== 'object' || value === null) {
    throw new LanceError('CORRUPT_FILE', 'IVF_RQ metadata must be a JSON object');
  }
  const object = value as Record<string, unknown>;
  const numBits = object.num_bits;
  const codeDim = object.code_dim;
  const rotationType = object.rotation_type ?? 'matrix';
  const queryEstimator = object.query_estimator ?? 'residual_query';
  const rotationPosition = object.rotate_mat_position ?? undefined;
  if (!Number.isSafeInteger(numBits) || (numBits as number) < 1 || (numBits as number) > 9 ||
      !Number.isSafeInteger(codeDim) || (codeDim as number) < 1 ||
      (rotationType !== 'fast' && rotationType !== 'matrix') ||
      (queryEstimator !== 'raw_query' && queryEstimator !== 'residual_query') ||
      (rotationPosition !== undefined && (!Number.isSafeInteger(rotationPosition) ||
        (rotationPosition as number) < 1))) {
    throw new LanceError('CORRUPT_FILE', 'IVF_RQ metadata contains invalid parameters');
  }
  let fastRotationSigns: Uint8Array | undefined;
  if (object.fast_rotation_signs !== undefined) {
    if (!Array.isArray(object.fast_rotation_signs) || object.fast_rotation_signs.some((entry) =>
      !Number.isInteger(entry) || (entry as number) < 0 || (entry as number) > 0xff)) {
      throw new LanceError('CORRUPT_FILE', 'IVF_RQ fast rotation signs contain an invalid byte');
    }
    fastRotationSigns = Uint8Array.from(object.fast_rotation_signs as number[]);
  }
  if (rotationType === 'fast' && fastRotationSigns === undefined) {
    throw new LanceError('CORRUPT_FILE', 'IVF_RQ fast rotation metadata has no signs');
  }
  return {
    numBits: numBits as number,
    codeDim: codeDim as number,
    rotationType,
    packed: legacyText === undefined && object.packed === true,
    queryEstimator,
    ...(rotationPosition === undefined ? {} : { rotationPosition: rotationPosition as number }),
    ...(fastRotationSigns === undefined ? {} : { fastRotationSigns }),
  };
}

export function unpackLanceRqSignBlock(bytes: Uint8Array, count: number, codeBytes: number): number[][] {
  if (!Number.isSafeInteger(count) || count < 1 || count > 32 ||
      !Number.isSafeInteger(codeBytes) || codeBytes < 1 || bytes.length !== count * codeBytes) {
    throw new LanceError('CORRUPT_FILE', 'IVF_RQ packed binary block has an invalid shape');
  }
  const rows = Array.from({ length: count }, () => new Array<number>(codeBytes));
  if (count < 32) {
    for (let row = 0; row < count; row += 1) {
      for (let column = 0; column < codeBytes; column += 1) {
        rows[row]![column] = bytes[column * count + row]!;
      }
    }
    return rows;
  }
  const permutation = [0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15];
  for (let column = 0; column < codeBytes; column += 1) {
    const start = column * 32;
    for (let index = 0; index < 16; index += 1) {
      const first = bytes[start + index]!;
      const second = bytes[start + index + 16]!;
      const row = permutation[index]!;
      rows[row]![column] = (first & 15) | ((second & 15) << 4);
      rows[row + 16]![column] = (first >>> 4) | ((second >>> 4) << 4);
    }
  }
  return rows;
}

function unpackBlockedRqExCodes(bytes: readonly number[], dimension: number, exBits: number): number[] {
  const bytesPerBlock = 8 * exBits;
  const expectedBytes = Math.ceil(dimension / 64) * bytesPerBlock;
  if (bytes.length !== expectedBytes) {
    throw new LanceError('CORRUPT_FILE', 'IVF_RQ blocked ex-code row has an invalid byte count');
  }
  const values = new Array<number>(dimension);
  for (let block = 0; block * 64 < dimension; block += 1) {
    const start = block * bytesPerBlock;
    const blockValues = new Array<number>(64).fill(0);
    if (exBits === 1) {
      for (let index = 0; index < 64; index += 1) {
        blockValues[index] = (bytes[start + Math.floor(index / 8)]! >>> (index % 8)) & 1;
      }
    } else if (exBits === 2 || exBits === 3) {
      for (let index = 0; index < 16; index += 1) {
        const packed = bytes[start + index]!;
        for (let group = 0; group < 4; group += 1) {
          blockValues[group * 16 + index] = (packed >>> (2 * group)) & 3;
        }
      }
      if (exBits === 3) {
        for (let group = 0; group < 4; group += 1) {
          for (let index = 0; index < 16; index += 1) {
            const position = 8 * (index % 8) + 2 * group + Math.floor(index / 8);
            const bit = (bytes[start + 16 + Math.floor(position / 8)]! >>> (position % 8)) & 1;
            const offset = group * 16 + index;
            blockValues[offset] = blockValues[offset]! | (bit << 2);
          }
        }
      }
    } else if (exBits === 4) {
      for (let group = 0; group < 4; group += 1) {
        for (let index = 0; index < 8; index += 1) {
          const packed = bytes[start + 8 * group + index]!;
          blockValues[16 * group + index] = packed & 15;
          blockValues[16 * group + 8 + index] = packed >>> 4;
        }
      }
    } else if (exBits === 5) {
      for (let index = 0; index < 16; index += 1) {
        const first = bytes[start + index]!;
        const second = bytes[start + 16 + index]!;
        blockValues[index] = first & 15;
        blockValues[16 + index] = first >>> 4;
        blockValues[32 + index] = second & 15;
        blockValues[48 + index] = second >>> 4;
      }
      for (let group = 0; group < 4; group += 1) {
        for (let index = 0; index < 16; index += 1) {
          const position = 8 * (index % 8) + 2 * group + Math.floor(index / 8);
          const bit = (bytes[start + 32 + Math.floor(position / 8)]! >>> (position % 8)) & 1;
          const offset = group * 16 + index;
          blockValues[offset] = blockValues[offset]! | (bit << 4);
        }
      }
    } else if (exBits === 6 || exBits === 7) {
      for (let group = 0; group < 3; group += 1) {
        for (let index = 0; index < 16; index += 1) {
          blockValues[group * 16 + index] = bytes[start + group * 16 + index]! & 63;
        }
      }
      for (let index = 0; index < 16; index += 1) {
        blockValues[48 + index] = blockValues[48 + index]! | ((bytes[start + index]! >>> 6) & 3) |
          (((bytes[start + 16 + index]! >>> 6) & 3) << 2) |
          (((bytes[start + 32 + index]! >>> 6) & 3) << 4);
      }
      if (exBits === 7) {
        for (let group = 0; group < 4; group += 1) {
          for (let index = 0; index < 16; index += 1) {
            const position = 8 * (index % 8) + 2 * group + Math.floor(index / 8);
            const bit = (bytes[start + 48 + Math.floor(position / 8)]! >>> (position % 8)) & 1;
            const offset = group * 16 + index;
            blockValues[offset] = blockValues[offset]! | (bit << 6);
          }
        }
      }
    } else if (exBits === 8) {
      for (let index = 0; index < 64; index += 1) blockValues[index] = bytes[start + index]!;
    } else {
      throw new LanceError('UNSUPPORTED_FEATURE', 'IVF_RQ ex-code width is not supported');
    }
    for (let index = 0; index < 64 && block * 64 + index < dimension; index += 1) {
      values[block * 64 + index] = blockValues[index]!;
    }
  }
  return values;
}

function unpackSequentialRqExCodes(bytes: readonly number[], dimension: number, exBits: number): number[] {
  const expectedBytes = Math.ceil(dimension * exBits / 8);
  if (bytes.length !== expectedBytes) {
    throw new LanceError('CORRUPT_FILE', 'IVF_RQ legacy ex-code row has an invalid byte count');
  }
  const mask = 2 ** exBits - 1;
  return Array.from({ length: dimension }, (_, index) => {
    const bitOffset = index * exBits;
    const byteOffset = Math.floor(bitOffset / 8);
    const shift = bitOffset % 8;
    let value = bytes[byteOffset]! >>> shift;
    if (shift + exBits > 8) value |= bytes[byteOffset + 1]! << (8 - shift);
    return value & mask;
  });
}

function parseAuxiliaryIvfPartitions(
  metadata: ReadonlyMap<string, Uint8Array>,
  indexType = 'IVF_PQ',
): AuxiliaryIvfPartitions | undefined {
  const metadataText = fieldText(metadata, 'lance:ivf');
  if (metadataText === undefined) return undefined;
  let value: unknown;
  try {
    value = JSON.parse(metadataText);
  } catch (error) {
    throw new LanceError('CORRUPT_FILE', `${indexType} auxiliary partition metadata is not valid JSON`, { cause: error });
  }
  if (typeof value !== 'object' || value === null) {
    throw new LanceError('CORRUPT_FILE', `${indexType} auxiliary partition metadata must be an object`);
  }
  const partitions = value as { offsets?: unknown; lengths?: unknown };
  if (!Array.isArray(partitions.offsets) || !Array.isArray(partitions.lengths)) {
    throw new LanceError('CORRUPT_FILE', `${indexType} auxiliary partition metadata must contain offsets and lengths`);
  }
  const parseValues = (values: readonly unknown[], label: string): bigint[] => values.map((entry) => {
    if (typeof entry !== 'number' || !Number.isSafeInteger(entry) || entry < 0) {
      throw new LanceError('CORRUPT_FILE', `${indexType} auxiliary ${label} contain an invalid value`);
    }
    return BigInt(entry);
  });
  const offsets = parseValues(partitions.offsets, 'partition offsets');
  const lengths = parseValues(partitions.lengths, 'partition lengths');
  if (offsets.length !== lengths.length) {
    throw new LanceError('CORRUPT_FILE', `${indexType} auxiliary partition offsets and lengths differ`);
  }
  return { offsets, lengths };
}

async function readAuxiliaryPartitions(
  reader: LanceFileReader,
  indexType = 'IVF_FLAT',
): Promise<AuxiliaryIvfPartitions | undefined> {
  const reference = fieldText(reader.schema.metadata, 'lance:ivf');
  if (reference === undefined) return undefined;
  if (!/^[0-9]+$/u.test(reference)) return parseAuxiliaryIvfPartitions(reader.schema.metadata, indexType);
  const index = Number(reference);
  if (!Number.isSafeInteger(index) || index < 1 || index >= reader.footer.numGlobalBuffers) {
    throw new LanceError('CORRUPT_FILE', `${indexType} auxiliary global buffer reference is out of range`);
  }
  const fields = readProtoFields(await reader.readGlobalBuffer(index));
  const offsets = repeatedUnsigned(fields, 2, 'partition offsets');
  const lengths = repeatedUnsigned(fields, 3, 'partition lengths');
  if (offsets.length !== lengths.length || lengths.length === 0 || lengths.some((length) => length > UINT32_MAX)) {
    throw new LanceError('CORRUPT_FILE', `${indexType} auxiliary partition metadata is invalid`);
  }
  return { offsets, lengths };
}

function withAuxiliaryPartitions(
  model: IvfModel,
  auxiliary: AuxiliaryIvfPartitions | undefined,
  indexType: string,
): IvfModel {
  if (auxiliary === undefined) return model;
  const hasIndexRanges = model.offsets.some((value) => value !== 0n) ||
    model.lengths.some((value) => value !== 0n);
  if (auxiliary.offsets.length !== model.centroids.length ||
      auxiliary.lengths.length !== model.centroids.length ||
      (hasIndexRanges && model.offsets.some((offset, index) =>
        offset !== auxiliary.offsets[index] || model.lengths[index] !== auxiliary.lengths[index]))) {
    throw new LanceError('CORRUPT_FILE', `${indexType} auxiliary partition metadata does not match the IVF model`);
  }
  return { ...model, ...auxiliary };
}

function parseHnswPartitionMetadata(
  metadata: ReadonlyMap<string, Uint8Array>,
  expectedPartitions: number,
  indexType = 'IVF_HNSW_FLAT',
): HnswPartitionMetadata[] {
  const metadataText = fieldText(metadata, 'lance:hnsw');
  if (metadataText === undefined) {
    throw new LanceError('CORRUPT_FILE', `${indexType} index has no HNSW partition metadata`);
  }
  let value: unknown;
  try {
    value = JSON.parse(metadataText);
  } catch (error) {
    throw new LanceError('CORRUPT_FILE', `${indexType} metadata is not valid JSON`, { cause: error });
  }
  if (!Array.isArray(value) || value.length !== expectedPartitions) {
    throw new LanceError('CORRUPT_FILE', `${indexType} metadata does not match the partition count`);
  }
  return value.map((raw, partition) => {
    if (typeof raw !== 'string') {
      throw new LanceError('CORRUPT_FILE', `${indexType} partition metadata must contain JSON strings`);
    }
    let parsed: unknown;
    try {
      parsed = JSON.parse(raw);
    } catch (error) {
      throw new LanceError('CORRUPT_FILE', `${indexType} partition metadata is not valid JSON`, { cause: error });
    }
    if (typeof parsed !== 'object' || parsed === null) {
      throw new LanceError('CORRUPT_FILE', `${indexType} partition metadata must be an object`);
    }
    const metadata = parsed as {
      entry_point?: unknown;
      params?: { max_level?: unknown; m?: unknown; ef_construction?: unknown };
      level_offsets?: unknown;
    };
    const entryPoint = metadata.entry_point;
    const maxLevel = metadata.params?.max_level;
    const maxConnections = metadata.params?.m;
    const constructionEf = metadata.params?.ef_construction;
    const levelOffsets = metadata.level_offsets;
    if (!Number.isSafeInteger(entryPoint) || (entryPoint as number) < 0 ||
        !Number.isSafeInteger(maxLevel) || (maxLevel as number) < 1 || (maxLevel as number) > 0xffff ||
        !Number.isSafeInteger(maxConnections) || (maxConnections as number) < 4 ||
        (maxConnections as number) > 0xffff_ffff ||
        !Number.isSafeInteger(constructionEf) || (constructionEf as number) < (maxConnections as number) ||
        (constructionEf as number) > 0xffff_ffff ||
        !Array.isArray(levelOffsets) || levelOffsets.length !== (maxLevel as number) + 1 ||
        levelOffsets.some((offset) => !Number.isSafeInteger(offset) || (offset as number) < 0)) {
      throw new LanceError('CORRUPT_FILE', 'IVF_HNSW_FLAT partition ' + partition + ' has invalid graph parameters');
    }
    const numericOffsets = levelOffsets as number[];
    if (numericOffsets[0] !== 0 ||
        numericOffsets.some((offset, index) => index > 0 && offset < numericOffsets[index - 1]!)) {
      throw new LanceError('CORRUPT_FILE', `${indexType} level offsets are invalid`);
    }
    return {
      entryPoint: entryPoint as number,
      maxLevel: maxLevel as number,
      maxConnections: maxConnections as number,
      levelOffsets: numericOffsets,
    };
  });
}

function pqDistance(
  query: readonly number[],
  centroid: readonly number[],
  metric: LanceVectorMetric,
  codebook: readonly number[],
  code: readonly number[],
  numBits: 4 | 8,
  numSubVectors: number,
  residual: boolean,
): number {
  const numCentroids = 2 ** numBits;
  const subDimension = Math.floor(query.length / numSubVectors);
  const queryVector = metric === 'cosine' ? normalizeLanceVector(query) : query;
  let distance = 0;
  for (let subVector = 0; subVector < numSubVectors; subVector += 1) {
    const codeByteIndex = numBits === 8 ? subVector : Math.floor(subVector / 2);
    const packedCode = code[codeByteIndex]!;
    const codeIndex = numBits === 8
      ? packedCode
      : (subVector % 2 === 0 ? packedCode & 0x0f : packedCode >>> 4);
    const subVectorOffset = subVector * subDimension;
    const codebookOffset = subVector * numCentroids * subDimension + codeIndex * subDimension;
    for (let coordinate = 0; coordinate < subDimension; coordinate += 1) {
      const queryValue = queryVector[subVectorOffset + coordinate]! -
        (residual ? centroid[subVectorOffset + coordinate]! : 0);
      const codebookValue = codebook[codebookOffset + coordinate]!;
      if (metric === 'dot') distance -= queryValue * codebookValue;
      else {
        const delta = queryValue - codebookValue;
        distance += delta * delta;
      }
    }
  }
  if (metric === 'dot') return Math.fround(1 + distance);
  if (metric === 'cosine') return Math.fround(distance / 2);
  return Math.fround(distance);
}

async function readLanceIvfPqCandidates(input: {
  readonly manifest: LanceManifest;
  readonly metadata: LanceIndexMetadata;
  readonly fieldId: number;
  readonly query: readonly number[];
  readonly requestedNprobes: number;
  readonly topK: LanceVectorTopK;
  readonly indexReader: LanceFileReader;
  readonly auxiliaryReader: LanceFileReader;
  readonly metric: LanceVectorMetric;
  readonly resolveRowAddress?: (rowAddress: bigint) => bigint | undefined;
  readonly includeRowAddress?: (rowAddress: bigint) => boolean;
  readonly signal?: AbortSignal;
}): Promise<LanceIvfFlatSearch | undefined> {
  const { manifest, fieldId, query, metric, auxiliaryReader, indexReader } = input;
  const pq = parsePqStorageMetadata(auxiliaryReader.schema.metadata);
  if (pq === undefined) return undefined;
  const vectorField = manifest.fields.find((field) => field.id === fieldId);
  const vectorType = vectorField === undefined ? undefined : fixedSizeListType(vectorField.logicalType);
  if (vectorType === undefined || vectorType.dimension !== query.length || pq.dimension !== query.length ||
      pq.numSubVectors > pq.dimension || pq.dimension % pq.numSubVectors !== 0) return undefined;
  const codeBytesPerVector = pq.numSubVectors * pq.numBits / 8;
  const rowAddressField = auxiliaryReader.schema.fields.find((field) =>
    field.parentId === -1 && (field.name === '_rowaddr' || field.name === '_rowid'));
  const codeField = auxiliaryReader.schema.fields.find((field) => field.parentId === -1 && field.name === '__pq_code');
  const codeType = codeField === undefined ? undefined : fixedSizeListType(codeField.logicalType);
  if (rowAddressField?.kind !== 'leaf' || rowAddressField.logicalType !== 'uint64' ||
      codeField?.kind !== 'leaf' || codeType?.itemType !== 'uint8' || codeType.dimension !== codeBytesPerVector) {
    return undefined;
  }
  const auxiliaryPartitions = await readAuxiliaryPartitions(auxiliaryReader, 'IVF_PQ');
  if (pq.codebookPosition >= auxiliaryReader.footer.numGlobalBuffers) {
    throw new LanceError('CORRUPT_FILE', 'IVF_PQ codebook global buffer reference is out of range');
  }
  const codebookTensor = readTensor(
    await auxiliaryReader.readGlobalBuffer(pq.codebookPosition),
    'IVF_PQ codebook',
  );
  const numCentroids = 2 ** pq.numBits;
  const itemTypeCode = vectorType.itemType === 'lance.bfloat16' ? 0n :
    ['float16', 'halffloat'].includes(vectorType.itemType) ? 1n :
    ['float32', 'float'].includes(vectorType.itemType) ? 2n :
      ['float64', 'double'].includes(vectorType.itemType) ? 3n : undefined;
  const validTensorShape = (codebookTensor.shape.length === 2 &&
    codebookTensor.shape[0] === BigInt(numCentroids) && codebookTensor.shape[1] === BigInt(pq.dimension)) ||
    (codebookTensor.shape.length === 3 && codebookTensor.shape[0] === BigInt(numCentroids) &&
      codebookTensor.shape[1] === BigInt(pq.numSubVectors) &&
      codebookTensor.shape[2] === BigInt(pq.dimension / pq.numSubVectors));
  if (!validTensorShape || codebookTensor.dataType !== itemTypeCode ||
      codebookTensor.values.length !== numCentroids * pq.dimension) {
    throw new LanceError('CORRUPT_FILE', 'IVF_PQ codebook tensor shape or type does not match its metadata');
  }

  const indexMetadata = fieldText(indexReader.schema.metadata, 'lance:ivf');
  if (indexMetadata === undefined) return undefined;
  const indexBufferPosition = Number(indexMetadata);
  if (!Number.isSafeInteger(indexBufferPosition) || indexBufferPosition < 1 ||
      indexBufferPosition >= indexReader.footer.numGlobalBuffers) {
    throw new LanceError('CORRUPT_FILE', 'IVF global buffer reference is out of range');
  }
  const ivfModel = withAuxiliaryPartitions(
    readIvfModel(await indexReader.readGlobalBuffer(indexBufferPosition), query.length),
    auxiliaryPartitions,
    'IVF_PQ',
  );
  if (ivfModel.offsets.length !== ivfModel.lengths.length || ivfModel.offsets.length !== ivfModel.centroids.length) {
    throw new LanceError('CORRUPT_FILE', 'IVF partition metadata is inconsistent');
  }
  for (let index = 0; index < ivfModel.offsets.length; index += 1) {
    const end = ivfModel.offsets[index]! + ivfModel.lengths[index]!;
    if (end > auxiliaryReader.numRows) throw new LanceError('CORRUPT_FILE', 'IVF partition extends past auxiliary rows');
    if (index > 0 && ivfModel.offsets[index]! < ivfModel.offsets[index - 1]! + ivfModel.lengths[index - 1]!) {
      throw new LanceError('CORRUPT_FILE', 'IVF partition ranges overlap or are out of order');
    }
  }

  const physicalFields = primitivePhysicalColumnFields(auxiliaryReader.schema);
  const rowAddressColumn = physicalFields.findIndex((field) => field.id === rowAddressField.id);
  const codeColumn = physicalFields.findIndex((field) => field.id === codeField.id);
  if (rowAddressColumn < 0 || codeColumn < 0) return undefined;
  const rowAddressMetadata = await auxiliaryReader.readColumn(rowAddressColumn);
  const codeMetadata = await auxiliaryReader.readColumn(codeColumn);
  const rowAddressLocations = pageLocations(rowAddressMetadata.pages, auxiliaryReader.numRows, 'IVF_PQ row-address column');
  const codeLocations = pageLocations(codeMetadata.pages, auxiliaryReader.numRows, 'IVF_PQ code column');
  let rowAddressPageIndex = 0;
  let codePageIndex = 0;
  let rowAddressPageValues: readonly LancePrimitiveValue[] | undefined;
  let codePageValues: readonly LanceFixedSizeListValue[] | undefined;

  const coveredFragments = new Set(
    parseLanceRoaringDeletionVector(input.metadata.fragmentBitmap, MAX_FRAGMENT_SPACE).values(),
  );
  const partitionIds = selectedPartitionIds(
    ivfModel,
    query,
    metric,
    Math.min(input.requestedNprobes, ivfModel.centroids.length),
  );
  const residual = metric === 'l2' || metric === 'cosine';
  for (const partition of partitionIds) {
    const start = ivfModel.offsets[partition]!;
    const end = start + ivfModel.lengths[partition]!;
    const partitionLength = Number(ivfModel.lengths[partition]!);
    if (partitionLength === 0) continue;
    const rowAddresses: (bigint | undefined)[] = [];
    const codes: (readonly number[] | undefined)[] = [];
    let cursor = start;
    while (cursor < end) {
      input.signal?.throwIfAborted();
      while (rowAddressPageIndex < rowAddressLocations.length && rowAddressLocations[rowAddressPageIndex]!.end <= cursor) {
        rowAddressPageIndex += 1;
        rowAddressPageValues = undefined;
      }
      while (codePageIndex < codeLocations.length && codeLocations[codePageIndex]!.end <= cursor) {
        codePageIndex += 1;
        codePageValues = undefined;
      }
      const rowAddressLocation = rowAddressLocations[rowAddressPageIndex];
      const codeLocation = codeLocations[codePageIndex];
      if (rowAddressLocation === undefined || codeLocation === undefined ||
          cursor < rowAddressLocation.start || cursor < codeLocation.start) {
        throw new LanceError('CORRUPT_FILE', 'IVF_PQ auxiliary pages do not cover a selected partition row');
      }
      if (rowAddressPageValues === undefined) {
        const page = rowAddressMetadata.pages[rowAddressPageIndex]!;
        rowAddressPageValues = await auxiliaryReader.decodePrimitivePage(rowAddressColumn, rowAddressPageIndex, page, 'uint64');
        if (BigInt(rowAddressPageValues.length) !== page.numRows) {
          throw new LanceError('CORRUPT_FILE', 'IVF_PQ row-address page has an invalid row count');
        }
      }
      if (codePageValues === undefined) {
        const page = codeMetadata.pages[codePageIndex]!;
        codePageValues = await auxiliaryReader.decodeFixedSizeListPage(codeColumn, codePageIndex, page, codeField.logicalType);
        if (BigInt(codePageValues.length) !== page.numRows) {
          throw new LanceError('CORRUPT_FILE', 'IVF_PQ code page has an invalid row count');
        }
      }
      const next = [end, rowAddressLocation.end, codeLocation.end].reduce((left, right) => left < right ? left : right);
      for (let row = cursor; row < next; row += 1n) {
        const pageOffset = Number(row - rowAddressLocation.start);
        rowAddresses.push(uint64(rowAddressPageValues[pageOffset], 'IVF_PQ row-address column'));
        codes.push(numericByteVector(codePageValues[Number(row - codeLocation.start)], codeBytesPerVector));
      }
      cursor = next;
    }
    if (rowAddresses.length !== partitionLength || codes.length !== partitionLength) {
      throw new LanceError('CORRUPT_FILE', 'IVF_PQ partition rows do not match its metadata');
    }
    const transposedBytes = pq.transposed ? codes.flatMap((code) => code ?? []) : undefined;
    if (pq.transposed && transposedBytes?.length !== partitionLength * codeBytesPerVector) {
      throw new LanceError('CORRUPT_FILE', 'IVF_PQ transposed code rows have an invalid byte count');
    }
    const lookup = metric !== 'dot' && partitionLength >= numCentroids * 2
      ? createPqDistanceLookup(query, ivfModel.centroids[partition]!, metric,
        codebookTensor.values, pq.numBits, pq.numSubVectors)
      : undefined;
    for (let rowIndex = 0; rowIndex < partitionLength; rowIndex += 1) {
      const storedRowAddress = rowAddresses[rowIndex];
      const rowAddress = storedRowAddress === undefined
        ? undefined
        : resolveCandidateRowAddress(storedRowAddress, input.resolveRowAddress, input.includeRowAddress);
      if (rowAddress === undefined) continue;
      const rowCode = codes[rowIndex];
      if (!pq.transposed && rowCode === undefined) continue;
      const lookupBytes = pq.transposed ? transposedBytes : rowCode;
      if (lookup && lookupBytes && canSkipPqDistance(
        lookup, lookupBytes, pq.transposed ? rowIndex : 0,
        pq.transposed ? partitionLength : 1, input.topK.distanceLimit(),
      )) continue;
      let code: readonly number[];
      if (pq.transposed) {
        code = Array.from({ length: codeBytesPerVector }, (_, byte) =>
          transposedBytes![byte * partitionLength + rowIndex]!);
      } else {
        code = rowCode!;
      }
      input.topK.add({
        rowAddress,
        distance: pqDistance(
          query,
          ivfModel.centroids[partition]!,
          metric,
          codebookTensor.values,
          code,
          pq.numBits,
          pq.numSubVectors,
          residual,
        ),
      });
    }
  }
  return { metric, coveredFragments, candidates: input.topK.values(), quantized: true };
}

function scalarQuantize(value: number, minimum: number, maximum: number): number {
  if (minimum === maximum || value <= minimum) return 0;
  if (value >= maximum) return 0xff;
  return Math.trunc((value - minimum) * 0xff / (maximum - minimum));
}

function sqDistance(
  query: readonly number[],
  code: readonly number[],
  metric: LanceVectorMetric,
  metadata: SqStorageMetadata,
): number {
  const valueScale = Math.fround((metadata.maximum - metadata.minimum) / 0xff);
  if (metric === 'dot') {
    let dot = 0;
    for (let index = 0; index < query.length; index += 1) {
      dot += (metadata.minimum + valueScale * code[index]!) * query[index]!;
    }
    return Math.fround(1 - dot);
  }

  const queryValues = metric === 'cosine' ? normalizeLanceVector(query) : query;
  let squaredDistance = 0;
  for (let index = 0; index < queryValues.length; index += 1) {
    const queryCode = scalarQuantize(queryValues[index]!, metadata.minimum, metadata.maximum);
    const delta = code[index]! - queryCode;
    squaredDistance += delta * delta;
  }
  const metricScale = metric === 'cosine' ? 0.5 : 1;
  return Math.fround(Math.fround(squaredDistance) * Math.fround(valueScale * valueScale) * metricScale);
}

async function readLanceIvfSqCandidates(input: {
  readonly manifest: LanceManifest;
  readonly metadata: LanceIndexMetadata;
  readonly fieldId: number;
  readonly query: readonly number[];
  readonly requestedNprobes: number;
  readonly topK: LanceVectorTopK;
  readonly indexReader: LanceFileReader;
  readonly auxiliaryReader: LanceFileReader;
  readonly metric: LanceVectorMetric;
  readonly resolveRowAddress?: (rowAddress: bigint) => bigint | undefined;
  readonly includeRowAddress?: (rowAddress: bigint) => boolean;
  readonly signal?: AbortSignal;
}): Promise<LanceIvfFlatSearch | undefined> {
  const { manifest, fieldId, query, metric, auxiliaryReader, indexReader } = input;
  const sq = parseSqStorageMetadata(auxiliaryReader.schema.metadata);
  if (sq === undefined) return undefined;
  const vectorField = manifest.fields.find((field) => field.id === fieldId);
  const vectorType = vectorField === undefined ? undefined : fixedSizeListType(vectorField.logicalType);
  if (vectorType === undefined || vectorType.dimension !== query.length ||
      !['lance.bfloat16', 'float16', 'float32', 'float64', 'halffloat', 'float', 'double'].includes(vectorType.itemType) ||
      sq.dimension !== query.length) return undefined;

  const rowAddressField = auxiliaryReader.schema.fields.find((field) =>
    field.parentId === -1 && (field.name === '_rowaddr' || field.name === '_rowid'));
  const codeField = auxiliaryReader.schema.fields.find((field) => field.parentId === -1 && field.name === '__sq_code');
  const codeType = codeField === undefined ? undefined : fixedSizeListType(codeField.logicalType);
  if (rowAddressField?.kind !== 'leaf' || rowAddressField.logicalType !== 'uint64' ||
      codeField?.kind !== 'leaf' || codeType?.itemType !== 'uint8' || codeType.dimension !== sq.dimension) {
    return undefined;
  }

  const auxiliaryPartitions = await readAuxiliaryPartitions(auxiliaryReader, 'IVF_SQ');
  const indexMetadata = fieldText(indexReader.schema.metadata, 'lance:ivf');
  if (indexMetadata === undefined) return undefined;
  const indexBufferPosition = Number(indexMetadata);
  if (!Number.isSafeInteger(indexBufferPosition) || indexBufferPosition < 1 ||
      indexBufferPosition >= indexReader.footer.numGlobalBuffers) {
    throw new LanceError('CORRUPT_FILE', 'IVF global buffer reference is out of range');
  }
  const ivfModel = withAuxiliaryPartitions(
    readIvfModel(await indexReader.readGlobalBuffer(indexBufferPosition), query.length),
    auxiliaryPartitions,
    'IVF_SQ',
  );
  if (ivfModel.offsets.length !== ivfModel.lengths.length || ivfModel.offsets.length !== ivfModel.centroids.length) {
    throw new LanceError('CORRUPT_FILE', 'IVF partition metadata is inconsistent');
  }
  for (let index = 0; index < ivfModel.offsets.length; index += 1) {
    const end = ivfModel.offsets[index]! + ivfModel.lengths[index]!;
    if (end > auxiliaryReader.numRows) throw new LanceError('CORRUPT_FILE', 'IVF partition extends past auxiliary rows');
    if (index > 0 && ivfModel.offsets[index]! < ivfModel.offsets[index - 1]! + ivfModel.lengths[index - 1]!) {
      throw new LanceError('CORRUPT_FILE', 'IVF partition ranges overlap or are out of order');
    }
  }

  const physicalFields = primitivePhysicalColumnFields(auxiliaryReader.schema);
  const rowAddressColumn = physicalFields.findIndex((field) => field.id === rowAddressField.id);
  const codeColumn = physicalFields.findIndex((field) => field.id === codeField.id);
  if (rowAddressColumn < 0 || codeColumn < 0) return undefined;
  const rowAddressMetadata = await auxiliaryReader.readColumn(rowAddressColumn);
  const codeMetadata = await auxiliaryReader.readColumn(codeColumn);
  const rowAddressLocations = pageLocations(rowAddressMetadata.pages, auxiliaryReader.numRows, 'IVF_SQ row-address column');
  const codeLocations = pageLocations(codeMetadata.pages, auxiliaryReader.numRows, 'IVF_SQ code column');
  let rowAddressPageIndex = 0;
  let codePageIndex = 0;
  let rowAddressPageValues: readonly LancePrimitiveValue[] | undefined;
  let codePageValues: readonly LanceFixedSizeListValue[] | undefined;

  const coveredFragments = new Set(
    parseLanceRoaringDeletionVector(input.metadata.fragmentBitmap, MAX_FRAGMENT_SPACE).values(),
  );
  const partitionIds = selectedPartitionIds(
    ivfModel,
    query,
    metric,
    Math.min(input.requestedNprobes, ivfModel.centroids.length),
  );
  for (const partition of partitionIds) {
    const start = ivfModel.offsets[partition]!;
    const end = start + ivfModel.lengths[partition]!;
    const partitionLength = Number(ivfModel.lengths[partition]!);
    if (partitionLength === 0) continue;
    const rowAddresses: (bigint | undefined)[] = [];
    const codes: (readonly number[] | undefined)[] = [];
    let cursor = start;
    while (cursor < end) {
      input.signal?.throwIfAborted();
      while (rowAddressPageIndex < rowAddressLocations.length && rowAddressLocations[rowAddressPageIndex]!.end <= cursor) {
        rowAddressPageIndex += 1;
        rowAddressPageValues = undefined;
      }
      while (codePageIndex < codeLocations.length && codeLocations[codePageIndex]!.end <= cursor) {
        codePageIndex += 1;
        codePageValues = undefined;
      }
      const rowAddressLocation = rowAddressLocations[rowAddressPageIndex];
      const codeLocation = codeLocations[codePageIndex];
      if (rowAddressLocation === undefined || codeLocation === undefined ||
          cursor < rowAddressLocation.start || cursor < codeLocation.start) {
        throw new LanceError('CORRUPT_FILE', 'IVF_SQ auxiliary pages do not cover a selected partition row');
      }
      if (rowAddressPageValues === undefined) {
        const page = rowAddressMetadata.pages[rowAddressPageIndex]!;
        rowAddressPageValues = await auxiliaryReader.decodePrimitivePage(rowAddressColumn, rowAddressPageIndex, page, 'uint64');
        if (BigInt(rowAddressPageValues.length) !== page.numRows) {
          throw new LanceError('CORRUPT_FILE', 'IVF_SQ row-address page has an invalid row count');
        }
      }
      if (codePageValues === undefined) {
        const page = codeMetadata.pages[codePageIndex]!;
        codePageValues = await auxiliaryReader.decodeFixedSizeListPage(codeColumn, codePageIndex, page, codeField.logicalType);
        if (BigInt(codePageValues.length) !== page.numRows) {
          throw new LanceError('CORRUPT_FILE', 'IVF_SQ code page has an invalid row count');
        }
      }
      const next = [end, rowAddressLocation.end, codeLocation.end].reduce((left, right) => left < right ? left : right);
      for (let row = cursor; row < next; row += 1n) {
        const pageOffset = Number(row - rowAddressLocation.start);
        rowAddresses.push(uint64(rowAddressPageValues[pageOffset], 'IVF_SQ row-address column'));
        codes.push(numericByteVector(
          codePageValues[Number(row - codeLocation.start)],
          sq.dimension,
          'IVF_SQ code',
        ));
      }
      cursor = next;
    }
    if (rowAddresses.length !== partitionLength || codes.length !== partitionLength) {
      throw new LanceError('CORRUPT_FILE', 'IVF_SQ partition rows do not match its metadata');
    }
    for (let rowIndex = 0; rowIndex < partitionLength; rowIndex += 1) {
      const storedRowAddress = rowAddresses[rowIndex];
      const code = codes[rowIndex];
      const rowAddress = storedRowAddress === undefined
        ? undefined
        : resolveCandidateRowAddress(storedRowAddress, input.resolveRowAddress, input.includeRowAddress);
      if (rowAddress === undefined || code === undefined) continue;
      input.topK.add({
        rowAddress,
        distance: sqDistance(query, code, metric, sq),
      });
    }
  }
  return { metric, coveredFragments, candidates: input.topK.values(), quantized: true };
}

type RqColumnMetadata = Awaited<ReturnType<LanceFileReader['readColumn']>>;

interface RqColumnPageCache {
  readonly field: LanceFieldDescriptor;
  readonly columnIndex: number;
  readonly metadata: RqColumnMetadata;
  readonly locations: readonly PageLocation[];
  pageIndex: number;
  pageValues: readonly unknown[] | undefined;
}

async function readLanceIvfRqCandidates(input: {
  readonly manifest: LanceManifest;
  readonly metadata: LanceIndexMetadata;
  readonly fieldId: number;
  readonly query: readonly number[];
  readonly pcaModel?: LancePcaModel;
  readonly requestedNprobes: number;
  readonly topK: LanceVectorTopK;
  readonly indexReader: LanceFileReader;
  readonly auxiliaryReader: LanceFileReader;
  readonly metric: LanceVectorMetric;
  readonly resolveRowAddress?: (rowAddress: bigint) => bigint | undefined;
  readonly includeRowAddress?: (rowAddress: bigint) => boolean;
  readonly signal?: AbortSignal;
}): Promise<LanceIvfFlatSearch | undefined> {
  const { manifest, metadata, fieldId, query, pcaModel, requestedNprobes, topK, indexReader, auxiliaryReader, metric } = input;
  const rq = parseRqStorageMetadata(auxiliaryReader.schema.metadata);
  if (rq === undefined || rq.queryEstimator !== 'raw_query') return undefined;
  const vectorField = manifest.fields.find((field) => field.id === fieldId);
  const vectorType = vectorField === undefined ? undefined : fixedSizeListType(vectorField.logicalType);
  if (vectorType === undefined || vectorType.dimension !== query.length) return undefined;
  const indexedQuery = pcaModel === undefined ? [...query] : projectLancePcaVector(query, pcaModel);
  if (pcaModel !== undefined &&
      (pcaModel.inputDimension !== vectorType.dimension || pcaModel.outputDimension !== rq.codeDim)) {
    throw new LanceError('CORRUPT_FILE', 'PCA model dimensions do not match the vector field and IVF_RQ code');
  }
  if (rq.codeDim !== indexedQuery.length) return undefined;
  if (metric === 'cosine' && indexedQuery.every((value) => value === 0)) return undefined;

  const findField = (names: readonly string[]): LanceFieldDescriptor | undefined => {
    const matches = auxiliaryReader.schema.fields.filter((field) =>
      field.parentId === -1 && names.includes(field.name));
    if (matches.length > 1) {
      throw new LanceError('CORRUPT_FILE', 'IVF_RQ auxiliary schema has duplicate row or code columns');
    }
    return matches[0];
  };
  const rowAddressField = findField(['_rowaddr', '_rowid']);
  const binaryCodeField = findField(['_rabit_codes']);
  const addField = findField(['__add_factors']);
  const scaleField = findField(['__scale_factors']);
  const binaryCodeBytes = Math.ceil(rq.codeDim / 8);
  const binaryCodeType = binaryCodeField === undefined ? undefined : fixedSizeListType(binaryCodeField.logicalType);
  if (rowAddressField?.kind !== 'leaf' || rowAddressField.logicalType !== 'uint64' ||
      binaryCodeField?.kind !== 'leaf' || binaryCodeType?.itemType !== 'uint8' ||
      binaryCodeType.dimension !== binaryCodeBytes ||
      addField?.kind !== 'leaf' || addField.logicalType !== 'float' ||
      scaleField?.kind !== 'leaf' || scaleField.logicalType !== 'float') return undefined;

  const exBits = rq.numBits - 1;
  let exCodeField: LanceFieldDescriptor | undefined;
  let exCodeLayout: 'blocked' | 'sequential' | undefined;
  let exAddField: LanceFieldDescriptor | undefined;
  let exScaleField: LanceFieldDescriptor | undefined;
  if (exBits > 0) {
    exCodeField = findField(['__blocked_ex_codes', '__ex_codes']);
    exAddField = findField(['__add_factors_ex']);
    exScaleField = findField(['__scale_factors_ex']);
    const exCodeType = exCodeField === undefined ? undefined : fixedSizeListType(exCodeField.logicalType);
    const blockedBytes = Math.ceil(rq.codeDim / 64) * 8 * exBits;
    const sequentialBytes = Math.ceil(rq.codeDim * exBits / 8);
    if (exCodeField?.kind !== 'leaf' || exCodeType?.itemType !== 'uint8' ||
        (exCodeField.name === '__blocked_ex_codes' && exCodeType.dimension !== blockedBytes) ||
        (exCodeField.name === '__ex_codes' && exCodeType.dimension !== sequentialBytes) ||
        exAddField?.kind !== 'leaf' || exAddField.logicalType !== 'float' ||
        exScaleField?.kind !== 'leaf' || exScaleField.logicalType !== 'float') return undefined;
    exCodeLayout = exCodeField.name === '__blocked_ex_codes' ? 'blocked' : 'sequential';
  }

  const rotation: LanceRqRotation = rq.rotationType === 'fast'
    ? { type: 'fast', signs: rq.fastRotationSigns! }
    : (() => {
      if (rq.rotationPosition === undefined || rq.rotationPosition >= auxiliaryReader.footer.numGlobalBuffers) {
        throw new LanceError('CORRUPT_FILE', 'IVF_RQ rotation matrix global buffer reference is out of range');
      }
      return { type: 'matrix' as const, matrix: [] as number[] };
    })();
  let resolvedRotation = rotation;
  if (rq.rotationType === 'matrix') {
    const tensor = readTensor(
      await auxiliaryReader.readGlobalBuffer(rq.rotationPosition!),
      'IVF_RQ rotation matrix',
    );
    if (tensor.shape.length !== 2 || tensor.shape[0] !== BigInt(rq.codeDim) ||
        tensor.shape[1] !== BigInt(rq.codeDim)) {
      throw new LanceError('CORRUPT_FILE', 'IVF_RQ rotation matrix shape does not match its code dimension');
    }
    resolvedRotation = { type: 'matrix', matrix: tensor.values };
  } else if (rq.fastRotationSigns?.length !== Math.ceil(rq.codeDim / 8) * 4) {
    throw new LanceError('CORRUPT_FILE', 'IVF_RQ fast rotation signs have an invalid length');
  }

  const indexBufferText = fieldText(indexReader.schema.metadata, 'lance:ivf');
  if (indexBufferText === undefined) return undefined;
  const indexBufferPosition = Number(indexBufferText);
  if (!Number.isSafeInteger(indexBufferPosition) || indexBufferPosition < 1 ||
      indexBufferPosition >= indexReader.footer.numGlobalBuffers) {
    throw new LanceError('CORRUPT_FILE', 'IVF global buffer reference is out of range');
  }
  const auxiliaryPartitions = await readAuxiliaryPartitions(auxiliaryReader, 'IVF_RQ');
  const ivfModel = withAuxiliaryPartitions(
    readIvfModel(await indexReader.readGlobalBuffer(indexBufferPosition), indexedQuery.length),
    auxiliaryPartitions,
    'IVF_RQ',
  );
  if (ivfModel.offsets.length !== ivfModel.lengths.length || ivfModel.offsets.length !== ivfModel.centroids.length) {
    throw new LanceError('CORRUPT_FILE', 'IVF partition metadata is inconsistent');
  }
  for (let index = 0; index < ivfModel.offsets.length; index += 1) {
    const end = ivfModel.offsets[index]! + ivfModel.lengths[index]!;
    if (end > auxiliaryReader.numRows) throw new LanceError('CORRUPT_FILE', 'IVF partition extends past auxiliary rows');
    if (index > 0 && ivfModel.offsets[index]! < ivfModel.offsets[index - 1]! + ivfModel.lengths[index - 1]!) {
      throw new LanceError('CORRUPT_FILE', 'IVF partition ranges overlap or are out of order');
    }
  }

  const physicalFields = primitivePhysicalColumnFields(auxiliaryReader.schema);
  const caches = new Map<string, RqColumnPageCache>();
  const addCache = async (field: LanceFieldDescriptor): Promise<void> => {
    const columnIndex = physicalFields.findIndex((candidate) => candidate.id === field.id);
    if (columnIndex < 0) throw new LanceError('CORRUPT_FILE', `IVF_RQ column ${field.name} is not physical`);
    const columnMetadata = await auxiliaryReader.readColumn(columnIndex);
    caches.set(field.name, {
      field,
      columnIndex,
      metadata: columnMetadata,
      locations: pageLocations(columnMetadata.pages, auxiliaryReader.numRows, `IVF_RQ ${field.name} column`),
      pageIndex: 0,
      pageValues: undefined,
    });
  };
  const columns = [rowAddressField, binaryCodeField, addField, scaleField,
    ...(exCodeField === undefined ? [] : [exCodeField]),
    ...(exAddField === undefined ? [] : [exAddField]),
    ...(exScaleField === undefined ? [] : [exScaleField])];
  for (const field of columns) await addCache(field);

  const valueAt = async (name: string, row: bigint): Promise<unknown> => {
    const cache = caches.get(name);
    if (cache === undefined) throw new LanceError('INTERNAL_ERROR', `Missing IVF_RQ column cache ${name}`);
    while (cache.pageIndex < cache.locations.length && cache.locations[cache.pageIndex]!.end <= row) {
      cache.pageIndex += 1;
      cache.pageValues = undefined;
    }
    const location = cache.locations[cache.pageIndex];
    if (location === undefined || row < location.start || row >= location.end) {
      throw new LanceError('CORRUPT_FILE', `IVF_RQ ${name} pages do not cover a selected partition row`);
    }
    if (cache.pageValues === undefined) {
      const page = cache.metadata.pages[cache.pageIndex]!;
      cache.pageValues = cache.field.logicalType.startsWith('fixed_size_list:')
        ? await auxiliaryReader.decodeFixedSizeListPage(
          cache.columnIndex, cache.pageIndex, page, cache.field.logicalType,
        )
        : await auxiliaryReader.decodePrimitivePage(
          cache.columnIndex, cache.pageIndex, page, cache.field.logicalType,
        );
      if (BigInt(cache.pageValues.length) !== page.numRows) {
        throw new LanceError('CORRUPT_FILE', `IVF_RQ ${name} page has an invalid row count`);
      }
    }
    return cache.pageValues[Number(row - location.start)];
  };

  const coveredFragments = new Set(
    parseLanceRoaringDeletionVector(metadata.fragmentBitmap, MAX_FRAGMENT_SPACE).values(),
  );
  const nprobes = Math.min(requestedNprobes, ivfModel.centroids.length);
  const partitions = selectedPartitionIds(ivfModel, indexedQuery, metric, nprobes);
  const queryVector = metric === 'cosine' ? normalizeLanceVector(indexedQuery) : [...indexedQuery];
  const rotatedQuery = rotateLanceRqVector(queryVector, resolvedRotation);
  let querySum = 0;
  for (const value of rotatedQuery) querySum = Math.fround(querySum + value);

  for (const partition of partitions) {
    const centroid = ivfModel.centroids[partition]!;
    const rotatedCentroid = rotateLanceRqVector(centroid, resolvedRotation);
    let centroidDotQuery = 0;
    let centroidSquared = 0;
    let queryCentroidSquaredDistance = 0;
    for (let dimension = 0; dimension < rq.codeDim; dimension += 1) {
      const queryValue = rotatedQuery[dimension]!;
      const centroidValue = rotatedCentroid[dimension]!;
      centroidDotQuery = Math.fround(centroidDotQuery + Math.fround(queryValue * centroidValue));
      centroidSquared = Math.fround(centroidSquared + Math.fround(centroidValue * centroidValue));
      if (metric !== 'dot') {
        const delta = queryVector[dimension]! - centroid[dimension]!;
        queryCentroidSquaredDistance = Math.fround(queryCentroidSquaredDistance + Math.fround(delta * delta));
      }
    }
    const queryFactor = metric === 'dot' ? Math.fround(1 - centroidDotQuery) : queryCentroidSquaredDistance;
    const addFactorScale = metric === 'dot' && centroidSquared !== 0
      ? Math.fround(centroidDotQuery / centroidSquared)
      : metric === 'dot' ? 0 : 1;
    const addFactorOffset = metric === 'dot' ? 1 : 0;
    const start = ivfModel.offsets[partition]!;
    const end = start + ivfModel.lengths[partition]!;
    let signBlock: number[][] | undefined;
    for (let row = start; row < end; row += 1n) {
      input.signal?.throwIfAborted();
      const rowAddress = uint64(await valueAt(rowAddressField.name, row), 'IVF_RQ row-address column');
      let binaryCode: readonly number[] | undefined;
      if (rq.packed) {
        const blockOffset = Number((row - start) % 32n);
        if (blockOffset === 0) {
          const count = Number(end - row < 32n ? end - row : 32n);
          const bytes = new Uint8Array(count * binaryCodeBytes);
          for (let index = 0; index < count; index += 1) {
            const stored = numericByteVector(
              await valueAt(binaryCodeField.name, row + BigInt(index)), binaryCodeBytes, 'IVF_RQ binary code',
            );
            if (stored === undefined) throw new LanceError('CORRUPT_FILE', 'IVF_RQ packed binary code is null');
            bytes.set(stored, index * binaryCodeBytes);
          }
          signBlock = unpackLanceRqSignBlock(bytes, count, binaryCodeBytes);
        }
        binaryCode = signBlock?.[blockOffset];
      } else {
        binaryCode = numericByteVector(
          await valueAt(binaryCodeField.name, row), binaryCodeBytes, 'IVF_RQ binary code',
        );
      }
      const addFactor = rqScalarFactor(await valueAt(addField.name, row), addField.name);
      const scaleFactor = rqScalarFactor(await valueAt(scaleField.name, row), scaleField.name);
      if (rowAddress === undefined || binaryCode === undefined || addFactor === undefined || scaleFactor === undefined) continue;
      const resolvedRowAddress = resolveCandidateRowAddress(
        rowAddress,
        input.resolveRowAddress,
        input.includeRowAddress,
      );
      if (resolvedRowAddress === undefined) continue;
      let binaryIp = 0;
      for (let dimension = 0; dimension < rq.codeDim; dimension += 1) {
        const sign = (binaryCode[Math.floor(dimension / 8)]! >>> (dimension % 8)) & 1;
        if (sign !== 0) binaryIp = Math.fround(binaryIp + rotatedQuery[dimension]!);
      }
      let distance: number;
      if (exBits === 0) {
        distance = Math.fround(
          Math.fround(binaryIp - 0.5 * querySum) * scaleFactor +
          addFactorScale * (addFactor - addFactorOffset) + queryFactor,
        );
      } else {
        const exCode = numericByteVector(
          await valueAt(exCodeField!.name, row),
          exCodeField!.name === '__blocked_ex_codes'
            ? Math.ceil(rq.codeDim / 64) * 8 * exBits
            : Math.ceil(rq.codeDim * exBits / 8),
          'IVF_RQ ex-code',
        );
        const exAddFactor = rqScalarFactor(await valueAt(exAddField!.name, row), exAddField!.name);
        const exScaleFactor = rqScalarFactor(await valueAt(exScaleField!.name, row), exScaleField!.name);
        if (exCode === undefined || exAddFactor === undefined || exScaleFactor === undefined) continue;
        const exValues = exCodeLayout === 'blocked'
          ? unpackBlockedRqExCodes(exCode, rq.codeDim, exBits)
          : unpackSequentialRqExCodes(exCode, rq.codeDim, exBits);
        let exIp = 0;
        for (let dimension = 0; dimension < rq.codeDim; dimension += 1) {
          exIp = Math.fround(exIp + Math.fround(rotatedQuery[dimension]! * exValues[dimension]!));
        }
        const scale = 2 ** exBits;
        const bias = -(scale - 0.5);
        const fullDot = Math.fround(Math.fround(scale * binaryIp) + exIp + Math.fround(bias * querySum));
        distance = Math.fround(
          fullDot * exScaleFactor +
          addFactorScale * (exAddFactor - addFactorOffset) + queryFactor,
        );
      }
      if (metric === 'cosine') distance = Math.fround(distance * 0.5);
      topK.add({ rowAddress: resolvedRowAddress, distance });
    }
  }
  return { metric, coveredFragments, candidates: topK.values(), quantized: true };
}

// An open dataset owns immutable index metadata. Keep only decoded data here,
// so visibility, distances and query options are evaluated on every search.
interface HnswPartition {
  levels: Map<number, readonly number[]>[];
  vectors?: Map<number, readonly number[]>;
  graphWeight: number;
  vectorWeight: number;
}

const hnswCaches = new WeakMap<LanceStorage, WeakMap<LanceIndexMetadata, Map<number, HnswPartition>>>();

function hnswCache(storage: LanceStorage, metadata: LanceIndexMetadata) {
  let indices = hnswCaches.get(storage);
  if (!indices) hnswCaches.set(storage, indices = new WeakMap());
  let partitions = indices.get(metadata);
  if (!partitions) indices.set(metadata, partitions = new Map());
  return partitions;
}

async function readLanceIvfHnswCandidates(input: {
  readonly cache: Map<number, HnswPartition>;
  readonly indexType: 'IVF_HNSW_FLAT' | 'IVF_HNSW_PQ' | 'IVF_HNSW_SQ';
  readonly manifest: LanceManifest;
  readonly metadata: LanceIndexMetadata;
  readonly fieldId: number;
  readonly query: readonly number[];
  readonly requestedNprobes: number;
  readonly ef?: number;
  readonly topK: LanceVectorTopK;
  readonly indexReader: LanceFileReader;
  readonly auxiliaryReader: LanceFileReader;
  readonly metric: LanceVectorMetric;
  readonly resolveRowAddress?: (rowAddress: bigint) => bigint | undefined;
  readonly includeRowAddress?: (rowAddress: bigint) => boolean;
  readonly signal?: AbortSignal;
}): Promise<LanceIvfFlatSearch | undefined> {
  const { indexType, manifest, metadata, fieldId, query, metric, indexReader, auxiliaryReader } = input;
  const vectorField = manifest.fields.find((field) => field.id === fieldId);
  const vectorType = vectorField === undefined ? undefined : fixedSizeListType(vectorField.logicalType);
  if (vectorType === undefined || vectorType.dimension !== query.length || ![
    'lance.bfloat16', 'float16', 'float32', 'float64', 'halffloat', 'float', 'double',
  ].includes(vectorType.itemType)) return undefined;

  const indexIvfText = fieldText(indexReader.schema.metadata, 'lance:ivf');
  const auxiliaryPartitions = await readAuxiliaryPartitions(auxiliaryReader, indexType);
  if (indexIvfText === undefined || auxiliaryPartitions === undefined) {
    throw new LanceError('CORRUPT_FILE', `${indexType} files are missing partition metadata`);
  }
  const ivfBufferPosition = Number(indexIvfText);
  if (!Number.isSafeInteger(ivfBufferPosition) || ivfBufferPosition < 1 ||
      ivfBufferPosition >= indexReader.footer.numGlobalBuffers) {
    throw new LanceError('CORRUPT_FILE', `${indexType} global buffer reference is out of range`);
  }
  const graphModel = readIvfModel(await indexReader.readGlobalBuffer(ivfBufferPosition), query.length);
  const hnswPartitions = parseHnswPartitionMetadata(
    indexReader.schema.metadata,
    graphModel.offsets.length,
    indexType,
  );
  if (graphModel.offsets.length !== graphModel.lengths.length ||
      graphModel.offsets.length !== graphModel.centroids.length ||
      auxiliaryPartitions.offsets.length !== graphModel.offsets.length ||
      auxiliaryPartitions.lengths.length !== graphModel.lengths.length) {
    throw new LanceError('CORRUPT_FILE', `${indexType} partition metadata is inconsistent`);
  }
  for (let partition = 0; partition < graphModel.offsets.length; partition += 1) {
    const graphEnd = graphModel.offsets[partition]! + graphModel.lengths[partition]!;
    const vectorEnd = auxiliaryPartitions.offsets[partition]! + auxiliaryPartitions.lengths[partition]!;
    const graphLength = graphModel.lengths[partition]!;
    const vectorLength = auxiliaryPartitions.lengths[partition]!;
    const levelOffsets = hnswPartitions[partition]!.levelOffsets;
    if (graphEnd > indexReader.numRows || vectorEnd > auxiliaryReader.numRows ||
        graphLength > BigInt(Number.MAX_SAFE_INTEGER) || vectorLength > BigInt(Number.MAX_SAFE_INTEGER) ||
        levelOffsets.at(-1) !== Number(graphLength) ||
        BigInt(levelOffsets[1]! - levelOffsets[0]!) !== vectorLength ||
        (vectorLength === 0n && graphLength !== 0n) || (vectorLength > 0n && graphLength === 0n)) {
      throw new LanceError('CORRUPT_FILE', `${indexType} partition ${partition} has invalid graph ranges`);
    }
    if (partition > 0) {
      if (graphModel.offsets[partition]! < graphModel.offsets[partition - 1]! + graphModel.lengths[partition - 1]! ||
          auxiliaryPartitions.offsets[partition]! < auxiliaryPartitions.offsets[partition - 1]! + auxiliaryPartitions.lengths[partition - 1]!) {
        throw new LanceError('CORRUPT_FILE', `${indexType} partition ranges overlap or are out of order`);
      }
    }
    if (vectorLength > 0n && BigInt(hnswPartitions[partition]!.entryPoint) >= vectorLength) {
      throw new LanceError('CORRUPT_FILE', `${indexType} partition ${partition} has an invalid entry point`);
    }
  }

  const rowAddressField = auxiliaryReader.schema.fields.find((field) =>
    field.parentId === -1 && (field.name === '_rowaddr' || field.name === '_rowid'));
  const valueFieldName = indexType === 'IVF_HNSW_FLAT'
    ? 'flat'
    : indexType === 'IVF_HNSW_PQ' ? '__pq_code' : '__sq_code';
  const valueField = auxiliaryReader.schema.fields.find((field) =>
    field.parentId === -1 && field.name === valueFieldName);
  const rowAddressColumn = rowAddressField === undefined
    ? -1
    : primitivePhysicalColumnFields(auxiliaryReader.schema).findIndex((field) => field.id === rowAddressField.id);
  const auxiliaryPhysicalFields = primitivePhysicalColumnFields(auxiliaryReader.schema);
  const valueColumn = valueField === undefined
    ? -1
    : auxiliaryPhysicalFields.findIndex((field) => field.id === valueField.id);
  if (rowAddressField?.kind !== 'leaf' || rowAddressField.logicalType !== 'uint64' ||
      valueField?.kind !== 'leaf' || valueColumn < 0 || rowAddressColumn < 0) return undefined;

  const valueType = fixedSizeListType(valueField.logicalType);
  let pq: PqStorageMetadata | undefined;
  let pqCodebook: readonly number[] | undefined;
  let sq: SqStorageMetadata | undefined;
  if (indexType === 'IVF_HNSW_FLAT') {
    if (valueType?.dimension !== vectorType.dimension) return undefined;
  } else if (indexType === 'IVF_HNSW_PQ') {
    pq = parsePqStorageMetadata(auxiliaryReader.schema.metadata);
    if (pq === undefined) {
      throw new LanceError('CORRUPT_FILE', 'IVF_HNSW_PQ has no PQ storage metadata');
    }
    const codeBytesPerVector = pq.numSubVectors * pq.numBits / 8;
    if (valueType?.itemType !== 'uint8' || valueType.dimension !== codeBytesPerVector ||
        pq.dimension !== vectorType.dimension || pq.numSubVectors > pq.dimension ||
        pq.dimension % pq.numSubVectors !== 0) {
      throw new LanceError('CORRUPT_FILE', 'IVF_HNSW_PQ code schema does not match its quantizer metadata');
    }
    if (pq.codebookPosition >= auxiliaryReader.footer.numGlobalBuffers) {
      throw new LanceError('CORRUPT_FILE', 'IVF_HNSW_PQ codebook global buffer reference is out of range');
    }
    const tensor = readTensor(
      await auxiliaryReader.readGlobalBuffer(pq.codebookPosition),
      'IVF_HNSW_PQ codebook',
    );
    const numCentroids = 2 ** pq.numBits;
    const itemTypeCode = vectorType.itemType === 'lance.bfloat16' ? 0n :
      ['float16', 'halffloat'].includes(vectorType.itemType) ? 1n :
      ['float32', 'float'].includes(vectorType.itemType) ? 2n :
      ['float64', 'double'].includes(vectorType.itemType) ? 3n : undefined;
    const validShape = (tensor.shape.length === 2 &&
      tensor.shape[0] === BigInt(numCentroids) && tensor.shape[1] === BigInt(pq.dimension)) ||
      (tensor.shape.length === 3 && tensor.shape[0] === BigInt(numCentroids) &&
        tensor.shape[1] === BigInt(pq.numSubVectors) &&
        tensor.shape[2] === BigInt(pq.dimension / pq.numSubVectors));
    if (!validShape || tensor.dataType !== itemTypeCode ||
        tensor.values.length !== numCentroids * pq.dimension) {
      throw new LanceError('CORRUPT_FILE', 'IVF_HNSW_PQ codebook tensor shape or type is invalid');
    }
    pqCodebook = tensor.values;
  } else {
    sq = parseSqStorageMetadata(auxiliaryReader.schema.metadata);
    if (sq === undefined || valueType?.itemType !== 'uint8' ||
        valueType.dimension !== vectorType.dimension || sq.dimension !== vectorType.dimension) {
      throw new LanceError('CORRUPT_FILE', 'IVF_HNSW_SQ code schema does not match its quantizer metadata');
    }
  }

  const graphVectorIdField = indexReader.schema.fields.find((field) =>
    field.parentId === -1 && field.name === '__vector_id');
  const graphNeighborsField = indexReader.schema.fields.find((field) =>
    field.parentId === -1 && field.name === '__neighbors');
  const graphDistanceField = indexReader.schema.fields.find((field) =>
    field.parentId === -1 && field.name === '_distance');
  const graphNeighborsItemField = graphNeighborsField === undefined
    ? undefined
    : indexReader.schema.fields.find((field) => field.parentId === graphNeighborsField.id && field.name === 'item');
  const graphDistanceItemField = graphDistanceField === undefined
    ? undefined
    : indexReader.schema.fields.find((field) => field.parentId === graphDistanceField.id && field.name === 'item');
  const graphPhysicalFields = primitivePhysicalColumnFields(indexReader.schema);
  const graphVectorIdColumn = graphVectorIdField === undefined
    ? -1
    : graphPhysicalFields.findIndex((field) => field.id === graphVectorIdField.id);
  const graphNeighborsColumn = graphNeighborsItemField === undefined
    ? -1
    : graphPhysicalFields.findIndex((field) => field.id === graphNeighborsItemField.id);
  if (graphVectorIdField?.kind !== 'leaf' || graphVectorIdField.logicalType !== 'uint32' ||
      graphNeighborsField?.kind !== 'repeated' || graphNeighborsField.logicalType !== 'list' ||
      graphNeighborsItemField?.kind !== 'leaf' || graphNeighborsItemField.logicalType !== 'uint32' ||
      graphDistanceField?.kind !== 'repeated' || graphDistanceField.logicalType !== 'list' ||
      graphDistanceItemField?.kind !== 'leaf' || graphDistanceItemField.logicalType !== 'float' ||
      graphVectorIdColumn < 0 || graphNeighborsColumn < 0) {
      throw new LanceError('CORRUPT_FILE', `${indexType} graph schema is invalid`);
  }

  const rowAddressAt = await cachedColumnReader<LancePrimitiveValue>({
    reader: auxiliaryReader,
    columnIndex: rowAddressColumn,
    rowCount: auxiliaryReader.numRows,
    label: `${indexType} row-address column`,
    decodePage: (pageIndex, page) => auxiliaryReader.decodePrimitivePage(rowAddressColumn, pageIndex, page, 'uint64'),
  });
  const valueAtRow = await cachedColumnReader<LanceFixedSizeListValue>({
    reader: auxiliaryReader,
    columnIndex: valueColumn,
    rowCount: auxiliaryReader.numRows,
    label: `${indexType} ${valueFieldName} column`,
    decodePage: (pageIndex, page) => auxiliaryReader.decodeFixedSizeListPage(
      valueColumn,
      pageIndex,
      page,
      valueField.logicalType,
    ),
  });
  const graphVectorIdAt = await cachedColumnReader<LancePrimitiveValue>({
    reader: indexReader,
    columnIndex: graphVectorIdColumn,
    rowCount: indexReader.numRows,
    label: `${indexType} vector-id column`,
    decodePage: (pageIndex, page) => indexReader.decodePrimitivePage(
      graphVectorIdColumn,
      pageIndex,
      page,
      'uint32',
    ),
  });
  const { decodeListPage } = await import('./dataset.js');
  const graphNeighborsAt = await cachedColumnReader<readonly unknown[] | null>({
    reader: indexReader,
    columnIndex: graphNeighborsColumn,
    rowCount: indexReader.numRows,
    label: `${indexType} neighbor column`,
    decodePage: async (pageIndex, page) => {
      const levels = await decodePrimitiveColumnLevelsPage(
        indexReader,
        graphNeighborsColumn,
        pageIndex,
        page,
        'uint32',
      );
      return decodeListPage(levels, [graphNeighborsField], graphNeighborsItemField) as readonly (readonly unknown[] | null)[];
    },
  });

  const coveredFragments = new Set(
    parseLanceRoaringDeletionVector(metadata.fragmentBitmap, MAX_FRAGMENT_SPACE).values(),
  );
  const selectedPartitions = selectedPartitionIds(
    graphModel,
    query,
    metric,
    Math.min(input.requestedNprobes, graphModel.centroids.length),
  );
  const defaultEf = Math.max(256, input.topK.k + Math.floor(input.topK.k / 2));
  for (const partition of selectedPartitions) {
    input.signal?.throwIfAborted();
    const vectorCount = Number(auxiliaryPartitions.lengths[partition]!);
    if (vectorCount === 0) continue;
    const graphStart = graphModel.offsets[partition]!;
    const vectorStart = auxiliaryPartitions.offsets[partition]!;
    const partitionMetadata = hnswPartitions[partition]!;
    const cachedPartition = input.cache.get(partition);
    const levelNeighbors = cachedPartition?.levels ?? Array.from(
      { length: partitionMetadata.levelOffsets.length - 1 },
      () => new Map<number, readonly number[]>(),
    );
    let graphWeight = 0;
    if (!cachedPartition) {
      for (let level = 0; level < levelNeighbors.length; level += 1) {
        const start = partitionMetadata.levelOffsets[level]!;
        const end = partitionMetadata.levelOffsets[level + 1]!;
        for (let localRow = start; localRow < end; localRow += 1) {
          input.signal?.throwIfAborted();
          const graphRow = graphStart + BigInt(localRow);
          const nodeId = uint32Number(await graphVectorIdAt(graphRow), `${indexType} vector-id column`);
          const rawNeighbors = await graphNeighborsAt(graphRow);
          if (nodeId >= vectorCount || rawNeighbors === undefined || rawNeighbors === null) {
            throw new LanceError('CORRUPT_FILE', `${indexType} partition ${partition} contains an invalid graph row`);
          }
          if (levelNeighbors[level]!.has(nodeId)) {
            throw new LanceError('CORRUPT_FILE', `${indexType} partition ${partition} repeats a node at level ${level}`);
          }
          const neighborIds = rawNeighbors.map((neighbor) =>
            uint32Number(neighbor, `${indexType} neighbor list`));
          if (neighborIds.some((neighbor) => neighbor >= vectorCount || neighbor === nodeId) ||
              new Set(neighborIds).size !== neighborIds.length) {
            throw new LanceError('CORRUPT_FILE', `${indexType} partition ${partition} has invalid neighbors`);
          }
          graphWeight += 16 + neighborIds.length;
          levelNeighbors[level]!.set(nodeId, neighborIds);
        }
        if (level === 0 && levelNeighbors[level]!.size !== vectorCount) {
          throw new LanceError('CORRUPT_FILE', `${indexType} partition ${partition} level zero does not cover every vector`);
        }
        if (level > 0 && [...levelNeighbors[level]!.keys()].some((id) => !levelNeighbors[level - 1]!.has(id))) {
          throw new LanceError('CORRUPT_FILE', `${indexType} partition ${partition} has inconsistent level membership`);
        }
      }
    }
    let highestLevel = levelNeighbors.length - 1;
    while (highestLevel > 0 && levelNeighbors[highestLevel]!.size === 0) highestLevel -= 1;
    if (!levelNeighbors[highestLevel]!.has(partitionMetadata.entryPoint)) {
      throw new LanceError('CORRUPT_FILE', `${indexType} partition ${partition} entry point is missing from its graph`);
    }
    // Keep validated graphs when a scan touches more vectors than the cache can hold.
    // Detach vector maps rather than clearing them while another query is reading.
    const vectors = cachedPartition?.vectors ?? new Map<number, readonly number[]>();
    const entry = cachedPartition ?? {
      levels: levelNeighbors,
      graphWeight,
      vectorWeight: indexType === 'IVF_HNSW_FLAT' ? vectorCount * (vectorType.dimension + 16) : 0,
    };
    const budget = 4_000_000;
    if (entry.graphWeight <= budget) {
      if (entry.vectorWeight) entry.vectors = vectors;
      input.cache.delete(partition);
      input.cache.set(partition, entry);
      let total = 0;
      for (const item of input.cache.values()) {
        total += item.graphWeight + (item.vectors ? item.vectorWeight : 0);
      }
      for (const item of input.cache.values()) {
        if (total <= budget) break;
        if (item.vectors) {
          total -= item.vectorWeight;
          delete item.vectors;
        }
      }
      for (const [id, item] of input.cache) {
        if (total <= budget) break;
        total -= item.graphWeight;
        input.cache.delete(id);
      }
    }
    let transposedPqCodes: readonly (readonly number[])[] | undefined;
    if (pq?.transposed === true) {
      const packedRows: (readonly number[])[] = [];
      for (let id = 0; id < vectorCount; id += 1) {
        input.signal?.throwIfAborted();
        const code = numericByteVector(
          await valueAtRow(vectorStart + BigInt(id)),
          pq.numSubVectors * pq.numBits / 8,
          `${indexType} code`,
        );
        if (code === undefined) throw new LanceError('CORRUPT_FILE', `${indexType} partition ${partition} has a null code`);
        packedRows.push(code);
      }
      const transposed = packedRows.flatMap((code) => [...code]);
      transposedPqCodes = Array.from({ length: vectorCount }, (_, id) =>
        Array.from({ length: pq.numSubVectors * pq.numBits / 8 }, (_, byte) =>
          transposed[byte * vectorCount + id]!),
      );
    }
    const distanceAt = async (id: number): Promise<number> => {
      const row = vectorStart + BigInt(id);
      let distance: number;
      if (indexType === 'IVF_HNSW_FLAT') {
        let vector = vectors.get(id);
        if (!vector) {
          vector = numericVector(await valueAtRow(row), vectorType.dimension, vectorType.itemType);
          if (vector === undefined || vector.some((coordinate) => !Number.isFinite(coordinate))) {
            throw new LanceError('CORRUPT_FILE', `${indexType} partition ${partition} has an invalid vector`);
          }
          vectors.set(id, vector);
        }
        distance = lanceVectorDistance(query, vector, metric);
      } else if (pq !== undefined && pqCodebook !== undefined) {
        const code = transposedPqCodes?.[id] ?? numericByteVector(
          await valueAtRow(row),
          pq.numSubVectors * pq.numBits / 8,
          `${indexType} code`,
        );
        if (code === undefined) throw new LanceError('CORRUPT_FILE', `${indexType} partition ${partition} has a null code`);
        distance = pqDistance(
          query,
          graphModel.centroids[partition]!,
          metric,
          pqCodebook,
          code,
          pq.numBits,
          pq.numSubVectors,
          metric === 'l2' || metric === 'cosine',
        );
      } else if (sq !== undefined) {
        const code = numericByteVector(
          await valueAtRow(row),
          sq.dimension,
          `${indexType} code`,
        );
        if (code === undefined) throw new LanceError('CORRUPT_FILE', `${indexType} partition ${partition} has a null code`);
        distance = sqDistance(query, code, metric, sq);
      } else {
        throw new LanceError('CORRUPT_FILE', `${indexType} quantizer metadata is invalid`);
      }
      return distance;
    };
    const candidates = await searchHnswPartition({
      entryPoint: partitionMetadata.entryPoint,
      highestLevel,
      levelNeighbors,
      distanceAt,
      ef: Math.min(input.ef ?? defaultEf, vectorCount),
    });
    for (const candidate of candidates) {
      const storedRowAddress = uint64(await rowAddressAt(vectorStart + BigInt(candidate.id)), `${indexType} row-address column`);
      const rowAddress = storedRowAddress === undefined
        ? undefined
        : resolveCandidateRowAddress(storedRowAddress, input.resolveRowAddress, input.includeRowAddress);
      if (rowAddress === undefined) continue;
      input.topK.add({ rowAddress, distance: candidate.distance });
    }
  }
  return { metric, coveredFragments, candidates: input.topK.values(), quantized: indexType !== 'IVF_HNSW_FLAT' };
}

function rqScalarFactor(value: unknown, label: string): number | undefined {
  if (value === null) return undefined;
  if (typeof value !== 'number' || !Number.isFinite(value)) {
    throw new LanceError('CORRUPT_FILE', `IVF_RQ ${label} contains an invalid Float32 value`);
  }
  return value;
}

export async function readLanceIvfFlatCandidates(
  storage: LanceStorage,
  manifest: LanceManifest,
  metadata: LanceIndexMetadata,
  fieldId: number,
  query: readonly number[],
  requestedNprobes: number,
  topK: LanceVectorTopK,
  options: {
    readonly signal?: AbortSignal;
    readonly compressionCodecs?: LanceCompressionCodecs;
    readonly enableUnstableFileVersion23?: boolean;
    readonly stableRowAddresses?: () => Promise<(rowId: bigint) => bigint | undefined>;
    readonly resolveRowAddress?: (rowAddress: bigint) => bigint | undefined;
    readonly includeRowAddress?: (rowAddress: bigint) => boolean;
    readonly ef?: number;
  } = {},
): Promise<LanceIvfFlatSearch | undefined> {
  if ((metadata.indexVersion !== 1 && metadata.indexVersion !== 2 && metadata.indexVersion !== 3 && metadata.indexVersion !== 4) || metadata.indexFeatureFlags !== 0n ||
      !metadata.fields.includes(fieldId) || metadata.fragmentBitmap.byteLength === 0) return undefined;
  const indexFileEntry = metadata.files.find((file) => file.path.endsWith('index.idx'));
  const auxiliaryFileEntry = metadata.files.find((file) => file.path.endsWith('auxiliary.idx'));
  if (indexFileEntry === undefined || auxiliaryFileEntry === undefined) return undefined;
  const coveredFragments = new Set(
    parseLanceRoaringDeletionVector(metadata.fragmentBitmap, MAX_FRAGMENT_SPACE).values(),
  );
  if (coveredFragments.size === 0) return undefined;

  const indexFile = await openIndexFile(storage, manifest.basePaths, metadata, indexFileEntry.path);
  if (indexFile === undefined) return undefined;
  const auxiliaryFile = await openIndexFile(storage, manifest.basePaths, metadata, auxiliaryFileEntry.path);
  if (auxiliaryFile === undefined) {
    await indexFile.close?.();
    return undefined;
  }
  try {
    options.signal?.throwIfAborted();
    const indexReader = await LanceFileReader.open(indexFile, {
      ...(options.signal === undefined ? {} : { signal: options.signal }),
      ...(options.compressionCodecs === undefined ? {} : { compressionCodecs: options.compressionCodecs }),
      ...(options.enableUnstableFileVersion23 === undefined ? {} : { enableUnstableFileVersion23: options.enableUnstableFileVersion23 }),
    });
    const indexMetadata = indexReader.schema.metadata;
    const indexConfigurationText = fieldText(indexMetadata, 'lance:index');
    const ivfBufferText = fieldText(indexMetadata, 'lance:ivf');
    if (metadata.indexVersion === 4 &&
        (indexConfigurationText === undefined || ivfBufferText === undefined)) {
      throw new LanceError('CORRUPT_FILE', 'IVF_RQ PCA index metadata is incomplete');
    }
    if (indexConfigurationText === undefined || ivfBufferText === undefined) return undefined;
    let indexConfiguration: unknown;
    try {
      indexConfiguration = JSON.parse(indexConfigurationText);
    } catch (error) {
      throw new LanceError('CORRUPT_FILE', 'IVF index configuration is not valid JSON', { cause: error });
    }
    if (typeof indexConfiguration !== 'object' || indexConfiguration === null) {
      throw new LanceError('CORRUPT_FILE', 'IVF index configuration must be a JSON object');
    }
    const config = indexConfiguration as { type?: unknown; distance_type?: unknown };
    if (metadata.indexVersion === 2 && config.type !== 'IVF_RQ') return undefined;
    if (metadata.indexVersion === 4 && config.type !== 'IVF_RQ') {
      throw new LanceError('CORRUPT_FILE', 'Index metadata version 4 requires a physical IVF_RQ index');
    }
    if (config.type !== 'IVF_FLAT' && config.type !== 'IVF_HNSW_FLAT' &&
        config.type !== 'IVF_HNSW_PQ' && config.type !== 'IVF_HNSW_SQ' &&
        config.type !== 'IVF_PQ' && config.type !== 'IVF_SQ' && config.type !== 'IVF_RQ') return undefined;
    if (config.distance_type !== 'l2' && config.distance_type !== 'cosine' && config.distance_type !== 'dot') {
      throw new LanceError('CORRUPT_FILE', 'IVF index has an unsupported distance metric');
    }
    const metric = config.distance_type as LanceVectorMetric;
    const pcaBufferText = fieldText(indexMetadata, 'lance:pca');
    if (metadata.indexVersion === 4 && metric !== 'l2') {
      throw new LanceError('CORRUPT_FILE', 'IVF_RQ PCA indices require the L2 metric');
    }
    if ((metadata.indexVersion === 4 && pcaBufferText === undefined) ||
        (metadata.indexVersion !== 4 && pcaBufferText !== undefined)) {
      throw new LanceError('CORRUPT_FILE', 'PCA model metadata does not match the index metadata version');
    }
    let pcaModel: LancePcaModel | undefined;
    if (pcaBufferText !== undefined) {
      if (!/^[1-9][0-9]*$/.test(pcaBufferText)) {
        throw new LanceError('CORRUPT_FILE', 'PCA global buffer reference is not a one-based decimal index');
      }
      const pcaBufferPosition = Number(pcaBufferText);
      if (!Number.isSafeInteger(pcaBufferPosition) ||
          pcaBufferPosition >= indexReader.footer.numGlobalBuffers) {
        throw new LanceError('CORRUPT_FILE', 'PCA global buffer reference is out of range');
      }
      pcaModel = readLancePcaModel(await indexReader.readGlobalBuffer(pcaBufferPosition));
      const vectorField = manifest.fields.find((field) => field.id === fieldId);
      const vectorType = vectorField === undefined ? undefined : fixedSizeListType(vectorField.logicalType);
      if (vectorType === undefined || vectorType.dimension !== pcaModel.inputDimension) {
        throw new LanceError('CORRUPT_FILE', 'PCA model input dimension does not match the indexed vector field');
      }
    }
    const bufferIndex = Number(ivfBufferText);
    if (!Number.isSafeInteger(bufferIndex) || bufferIndex < 1 || bufferIndex >= indexReader.footer.numGlobalBuffers) {
      throw new LanceError('CORRUPT_FILE', 'IVF global buffer reference is out of range');
    }
    if (metric === 'cosine' && query.every((value) => value === 0)) {
      return { metric, coveredFragments: new Set(), candidates: [], quantized: false };
    }
    const auxiliaryReader = await LanceFileReader.open(auxiliaryFile, {
      ...(options.signal === undefined ? {} : { signal: options.signal }),
      ...(options.compressionCodecs === undefined ? {} : { compressionCodecs: options.compressionCodecs }),
      ...(options.enableUnstableFileVersion23 === undefined ? {} : { enableUnstableFileVersion23: options.enableUnstableFileVersion23 }),
    });

    const rowAddressField = auxiliaryReader.schema.fields.find((field) =>
      field.parentId === -1 && (field.name === '_rowid' || field.name === '_rowaddr'));
    let resolveRowAddress = options.resolveRowAddress;
    if (rowAddressField?.name === '_rowid' && options.stableRowAddresses !== undefined) {
      // Older V3/V4 writers stored physical addresses under this same name.
      // Keep the index metric and score the data when the identity is ambiguous.
      if (metadata.indexVersion >= 3 && fieldText(rowAddressField.metadata, VECTOR_ROW_ID_KIND) !== 'stable') {
        return { metric, coveredFragments: new Set(), candidates: [], quantized: false };
      }
      resolveRowAddress = await options.stableRowAddresses();
    }

    if (config.type === 'IVF_RQ') {
      return await readLanceIvfRqCandidates({
        manifest,
        metadata,
        fieldId,
        query,
        ...(pcaModel === undefined ? {} : { pcaModel }),
        requestedNprobes,
        topK,
        indexReader,
        auxiliaryReader,
        metric,
        ...(resolveRowAddress === undefined ? {} : { resolveRowAddress }),
        ...(options.includeRowAddress === undefined ? {} : { includeRowAddress: options.includeRowAddress }),
        ...(options.signal === undefined ? {} : { signal: options.signal }),
      });
    }

    if (config.type === 'IVF_HNSW_FLAT' || config.type === 'IVF_HNSW_PQ' || config.type === 'IVF_HNSW_SQ') {
      return await readLanceIvfHnswCandidates({
        cache: hnswCache(storage, metadata),
        indexType: config.type,
        manifest,
        metadata,
        fieldId,
        query,
        requestedNprobes,
        ...(options.ef === undefined ? {} : { ef: options.ef }),
        topK,
        indexReader,
        auxiliaryReader,
        metric,
        ...(resolveRowAddress === undefined ? {} : { resolveRowAddress }),
        ...(options.includeRowAddress === undefined ? {} : { includeRowAddress: options.includeRowAddress }),
        ...(options.signal === undefined ? {} : { signal: options.signal }),
      });
    }

    if (config.type === 'IVF_PQ') {
      return await readLanceIvfPqCandidates({
        manifest,
        metadata,
        fieldId,
        query,
        requestedNprobes,
        topK,
        indexReader,
        auxiliaryReader,
        metric,
        ...(resolveRowAddress === undefined ? {} : { resolveRowAddress }),
        ...(options.includeRowAddress === undefined ? {} : { includeRowAddress: options.includeRowAddress }),
        ...(options.signal === undefined ? {} : { signal: options.signal }),
      });
    }

    if (config.type === 'IVF_SQ') {
      return await readLanceIvfSqCandidates({
        manifest,
        metadata,
        fieldId,
        query,
        requestedNprobes,
        topK,
        indexReader,
        auxiliaryReader,
        metric,
        ...(resolveRowAddress === undefined ? {} : { resolveRowAddress }),
        ...(options.includeRowAddress === undefined ? {} : { includeRowAddress: options.includeRowAddress }),
        ...(options.signal === undefined ? {} : { signal: options.signal }),
      });
    }

    const flatField = auxiliaryReader.schema.fields.find((field) => field.parentId === -1 && field.name === 'flat');
    const flatType = flatField === undefined ? undefined : fixedSizeListType(flatField.logicalType);
    if (rowAddressField?.kind !== 'leaf' || rowAddressField.logicalType !== 'uint64' ||
        flatField?.kind !== 'leaf' || flatType === undefined ||
        ![
          'lance.bfloat16', 'float16', 'float32', 'float64',
          'halffloat', 'float', 'double',
        ].includes(flatType.itemType) || flatType.dimension !== query.length) {
      return undefined;
    }
    const physicalFields = primitivePhysicalColumnFields(auxiliaryReader.schema);
    const rowAddressColumn = physicalFields.findIndex((field) => field.id === rowAddressField.id);
    const flatColumn = physicalFields.findIndex((field) => field.id === flatField.id);
    if (rowAddressColumn < 0 || flatColumn < 0) return undefined;
    const indexModel = readIvfModel(await indexReader.readGlobalBuffer(bufferIndex), query.length);
    const partitions = await readAuxiliaryPartitions(auxiliaryReader);
    const ivfModel = partitions === undefined ? indexModel : { ...indexModel, ...partitions };
    if (ivfModel.offsets.length !== ivfModel.lengths.length || ivfModel.offsets.length !== ivfModel.centroids.length) {
      throw new LanceError('CORRUPT_FILE', 'IVF partition metadata is inconsistent');
    }
    for (let index = 0; index < ivfModel.offsets.length; index += 1) {
      const end = ivfModel.offsets[index]! + ivfModel.lengths[index]!;
      if (end > auxiliaryReader.numRows) throw new LanceError('CORRUPT_FILE', 'IVF partition extends past auxiliary rows');
      if (index > 0 && ivfModel.offsets[index]! < ivfModel.offsets[index - 1]! + ivfModel.lengths[index - 1]!) {
        throw new LanceError('CORRUPT_FILE', 'IVF partition ranges overlap or are out of order');
      }
    }
    const nprobes = Math.min(requestedNprobes, ivfModel.centroids.length);
    const ranges = selectedRanges(ivfModel, query, metric, nprobes);
    const rowAddressMetadata = await auxiliaryReader.readColumn(rowAddressColumn);
    const flatMetadata = await auxiliaryReader.readColumn(flatColumn);
    const rowAddressLocations = pageLocations(rowAddressMetadata.pages, auxiliaryReader.numRows, 'IVF_FLAT row-address column');
    const flatLocations = pageLocations(flatMetadata.pages, auxiliaryReader.numRows, 'IVF_FLAT vector column');
    let rowAddressPageIndex = 0;
    let flatPageIndex = 0;
    let rowAddressPageValues: readonly import('../file/primitive-reader.js').LancePrimitiveValue[] | undefined;
    let flatPageValues: FixedSizeListPage | undefined;
    const scratch = new Array<number>(flatType.dimension);

    for (const range of ranges) {
      let cursor = range.start;
      while (cursor < range.end) {
        options.signal?.throwIfAborted();
        while (rowAddressPageIndex < rowAddressLocations.length && rowAddressLocations[rowAddressPageIndex]!.end <= cursor) {
          rowAddressPageIndex += 1;
          rowAddressPageValues = undefined;
        }
        while (flatPageIndex < flatLocations.length && flatLocations[flatPageIndex]!.end <= cursor) {
          flatPageIndex += 1;
          flatPageValues = undefined;
        }
        const rowAddressLocation = rowAddressLocations[rowAddressPageIndex];
        const flatLocation = flatLocations[flatPageIndex];
        if (rowAddressLocation === undefined || flatLocation === undefined ||
            cursor < rowAddressLocation.start || cursor < flatLocation.start) {
          throw new LanceError('CORRUPT_FILE', 'IVF_FLAT auxiliary pages do not cover a selected partition row');
        }
        if (rowAddressPageValues === undefined) {
          const page = rowAddressMetadata.pages[rowAddressPageIndex]!;
          rowAddressPageValues = await auxiliaryReader.decodePrimitivePage(rowAddressColumn, rowAddressPageIndex, page, 'uint64');
          if (BigInt(rowAddressPageValues.length) !== page.numRows) {
            throw new LanceError('CORRUPT_FILE', 'IVF_FLAT row-address page has an invalid row count');
          }
        }
        if (flatPageValues === undefined) {
          const page = flatMetadata.pages[flatPageIndex]!;
          flatPageValues = await readFixedSizeListPage(auxiliaryReader, flatColumn, flatPageIndex, page, flatField.logicalType);
          if (BigInt(flatPageValues.length) !== page.numRows) {
            throw new LanceError('CORRUPT_FILE', 'IVF_FLAT vector page has an invalid row count');
          }
        }
        const end = [range.end, rowAddressLocation.end, flatLocation.end].reduce((left, right) => left < right ? left : right);
        // Page-local offsets are bounded by the decoded array lengths.
        const addressStart = Number(cursor - rowAddressLocation.start);
        const vectorStart = Number(cursor - flatLocation.start);
        const count = Number(end - cursor);
        for (let i = 0; i < count; i += 1) {
          const storedRowAddress = uint64(rowAddressPageValues[addressStart + i], 'IVF_FLAT row-address column');
          const vector = flatPageValues instanceof DenseFloatPage
            ? readFiniteVector(flatPageValues, vectorStart + i, scratch)
            : numericVector(flatPageValues[vectorStart + i], flatType.dimension, flatType.itemType);
          const rowAddress = storedRowAddress === undefined
            ? undefined
            : resolveCandidateRowAddress(storedRowAddress, resolveRowAddress, options.includeRowAddress);
          if (rowAddress === undefined || vector === undefined) continue;
          topK.add({ rowAddress, distance: lanceVectorDistance(query, vector, metric) });
        }
        cursor = end;
      }
    }
    return { metric, coveredFragments, candidates: topK.values(), quantized: false };
  } finally {
    await Promise.all([indexFile.close?.(), auxiliaryFile.close?.()]);
  }
}
