import { LanceError } from '../errors.js';
import { LanceFileReader } from '../file/reader.js';
import { primitivePhysicalColumnFields } from '../file/primitive-writer.js';
import type { LancePrimitiveValue } from '../file/primitive-reader.js';
import type { LanceDataset } from './dataset.js';
import { parseLanceRoaringDeletionVector } from './deletion-vector.js';
import {
  translateLanceIndexFragmentId,
  type LanceIndexMetadata,
} from './index-section.js';
import { lanceBloomHashValue, LanceSplitBlockBloomFilter } from './bloomfilter.js';
import type { LanceScalarPredicate } from './scalar-predicate.js';
import type { LanceCandidateInterval } from './zone-map-query.js';

const BLOOM_FILTER_TYPE_URL = '/lance.index.pb.bloomfilterindexdetails';
const UINT32_FRAGMENT_SPACE = 0x1_0000_0000n;
const ZONE_COLUMNS = [
  ['fragment_id', 'uint64'],
  ['zone_start', 'uint64'],
  ['zone_length', 'uint64'],
  ['has_null', 'bool'],
  ['bloom_filter_data', 'binary'],
] as const;

interface BloomFilterZone {
  readonly fragmentId: bigint;
  readonly start: bigint;
  readonly length: bigint;
  readonly hasNull: boolean;
  readonly filter: LanceSplitBlockBloomFilter;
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

function isBloomFilterIndex(metadata: LanceIndexMetadata, fieldId: number): boolean {
  return metadata.indexVersion === 0 && metadata.indexFeatureFlags === 0n &&
    metadata.fields.length === 1 && metadata.fields[0] === fieldId &&
    metadata.coveringFields.length === 0 &&
    metadata.details?.typeUrl.toLowerCase().endsWith(BLOOM_FILTER_TYPE_URL) === true;
}

async function openBloomFilterFile(
  dataset: LanceDataset,
  metadata: LanceIndexMetadata,
): Promise<Awaited<ReturnType<typeof dataset.storage.open>> | undefined> {
  const entry = metadata.files.find((file) => file.path.endsWith('bloomfilter.lance')) ??
    (metadata.files.length === 0 ? { path: 'bloomfilter.lance' } : undefined);
  if (entry === undefined || !validRelativePath(entry.path)) return undefined;
  const uuid = uuidPath(metadata.uuid);
  if (metadata.baseId === undefined) return dataset.storage.open(`_indices/${uuid}/${entry.path}`);
  const base = dataset.manifest.basePaths.find((candidate) => candidate.id === metadata.baseId);
  if (base === undefined || dataset.storage.openBasePath === undefined) return undefined;
  const path = base.isDatasetRoot ? `_indices/${uuid}/${entry.path}` : `${uuid}/${entry.path}`;
  return dataset.storage.openBasePath(base.path, path);
}

function validateColumn(reader: LanceFileReader, name: string, logicalType: string): number {
  const field = reader.schema.fields.find((candidate) => candidate.parentId === -1 && candidate.name === name);
  if (field === undefined || field.kind !== 'leaf' || field.logicalType !== logicalType) {
    throw new LanceError('CORRUPT_FILE', `Bloom Filter file has an invalid ${name} field`);
  }
  const index = primitivePhysicalColumnFields(reader.schema).findIndex((candidate) => candidate.id === field.id);
  if (index < 0) throw new LanceError('CORRUPT_FILE', `Bloom Filter file has no physical ${name} column`);
  return index;
}

async function readColumn(
  reader: LanceFileReader,
  columnIndex: number,
  logicalType: string,
  signal?: AbortSignal,
): Promise<LancePrimitiveValue[]> {
  const values: LancePrimitiveValue[] = [];
  for await (const value of reader.streamPrimitiveColumn(columnIndex, logicalType)) {
    signal?.throwIfAborted();
    values.push(value);
  }
  if (BigInt(values.length) !== reader.numRows) {
    throw new LanceError('CORRUPT_FILE', 'Bloom Filter column length does not match its file row count');
  }
  return values;
}

function mergeIntervals(intervals: readonly LanceCandidateInterval[]): LanceCandidateInterval[] {
  const sorted = [...intervals].sort((left, right) =>
    left.start < right.start ? -1 : left.start > right.start ? 1 : 0);
  const merged: LanceCandidateInterval[] = [];
  for (const interval of sorted) {
    const previous = merged.at(-1);
    if (previous === undefined || interval.start > previous.end) merged.push(interval);
    else if (interval.end > previous.end) {
      merged[merged.length - 1] = { start: previous.start, end: interval.end };
    }
  }
  return merged;
}

function matchesBloomFilter(
  zone: BloomFilterZone,
  predicate: LanceScalarPredicate,
  hashes: readonly bigint[],
): boolean {
  if (predicate.operator === 'isNull') return zone.hasNull;
  if (predicate.operator !== 'eq' && predicate.operator !== 'in') return false;
  return hashes.some((hash) => zone.filter.mightContainHash(hash));
}

async function readSegmentCandidateIntervals(
  dataset: LanceDataset,
  metadata: LanceIndexMetadata,
  predicate: LanceScalarPredicate,
  hashes: readonly bigint[],
  signal?: AbortSignal,
): Promise<Map<bigint, readonly LanceCandidateInterval[]> | undefined> {
  const fragments = new Map(dataset.manifest.fragments.map((fragment) => [fragment.id, fragment]));
  const storedCoverage = new Set(parseLanceRoaringDeletionVector(
    metadata.fragmentBitmap,
    UINT32_FRAGMENT_SPACE,
  ).values());
  const coverage = new Set([...storedCoverage].map((fragmentId) =>
    translateLanceIndexFragmentId(metadata.localFragmentAliases, fragmentId)));
  const file = await openBloomFilterFile(dataset, metadata);
  if (file === undefined) return undefined;

  try {
    const reader = await LanceFileReader.open(file, signal === undefined ? {} : { signal });
    const columnIndices = ZONE_COLUMNS.map(([name, logicalType]) => validateColumn(reader, name, logicalType));
    const columns: LancePrimitiveValue[][] = [];
    for (let index = 0; index < columnIndices.length; index += 1) {
      columns.push(await readColumn(reader, columnIndices[index]!, ZONE_COLUMNS[index]![1], signal));
    }
    const intervals = new Map<bigint, LanceCandidateInterval[]>();

    for (let rowIndex = 0; rowIndex < columns[0]!.length; rowIndex += 1) {
      signal?.throwIfAborted();
      const fragmentId = columns[0]![rowIndex];
      const start = columns[1]![rowIndex];
      const length = columns[2]![rowIndex];
      const hasNull = columns[3]![rowIndex];
      const filterBytes = columns[4]![rowIndex];
      if (typeof fragmentId !== 'bigint' || typeof start !== 'bigint' || typeof length !== 'bigint' ||
          typeof hasNull !== 'boolean' || !(filterBytes instanceof Uint8Array) || length <= 0n ||
          !storedCoverage.has(fragmentId)) {
        throw new LanceError('CORRUPT_FILE', 'Bloom Filter zone has invalid values or fragment coverage');
      }
      const translatedFragmentId = translateLanceIndexFragmentId(metadata.localFragmentAliases, fragmentId);
      const fragment = fragments.get(translatedFragmentId);
      if (fragment === undefined) continue;
      if (start + length > fragment.physicalRows) {
        throw new LanceError('CORRUPT_FILE', 'Bloom Filter zone exceeds its fragment row count');
      }
      const zone: BloomFilterZone = {
        fragmentId: translatedFragmentId,
        start,
        length,
        hasNull,
        filter: LanceSplitBlockBloomFilter.fromBytes(filterBytes),
      };
      if (!matchesBloomFilter(zone, predicate, hashes)) continue;
      const candidates = intervals.get(zone.fragmentId) ?? [];
      candidates.push({ start: zone.start, end: zone.start + zone.length });
      intervals.set(zone.fragmentId, candidates);
    }

    const result = new Map<bigint, readonly LanceCandidateInterval[]>();
    for (const fragmentId of coverage) {
      if (!fragments.has(fragmentId)) continue;
      result.set(fragmentId, mergeIntervals(intervals.get(fragmentId) ?? []));
    }
    return result;
  } finally {
    await file.close?.();
  }
}

/** Returns row intervals for Bloom Filter v0 equality, membership, and null predicates. */
export async function readLanceBloomFilterCandidateIntervals(
  dataset: LanceDataset,
  predicate: LanceScalarPredicate,
  logicalType: string,
  signal?: AbortSignal,
): Promise<ReadonlyMap<bigint, readonly LanceCandidateInterval[]>> {
  const selected = new Map<bigint, readonly LanceCandidateInterval[]>();
  if (predicate.operator !== 'isNull' && predicate.operator !== 'eq' && predicate.operator !== 'in') {
    return selected;
  }
  const values = predicate.operator === 'eq'
    ? [predicate.value]
    : predicate.operator === 'in'
      ? predicate.values
      : [];
  if ((logicalType === 'float' || logicalType === 'double') &&
      values.some((value) => typeof value === 'number' && (value === 0 || Number.isNaN(value)))) {
    return selected;
  }
  let hashes: bigint[];
  try {
    hashes = values.map((value) => lanceBloomHashValue(value, logicalType));
  } catch {
    return selected;
  }

  const selectedSizes = new Map<bigint, bigint>();
  for (const metadata of dataset.indices) {
    signal?.throwIfAborted();
    if (!isBloomFilterIndex(metadata, predicate.fieldId) || metadata.fragmentBitmap.byteLength === 0 ||
        metadata.datasetVersion > dataset.version) continue;
    try {
      const candidates = await readSegmentCandidateIntervals(
        dataset,
        metadata,
        predicate,
        hashes,
        signal,
      );
      if (candidates === undefined) continue;
      for (const [fragmentId, intervals] of candidates) {
        const size = intervals.reduce((total, interval) => total + interval.end - interval.start, 0n);
        const fragmentRows = dataset.manifest.fragments.find((fragment) => fragment.id === fragmentId)?.physicalRows ?? 0n;
        if (size < (selectedSizes.get(fragmentId) ?? fragmentRows + 1n)) {
          selected.set(fragmentId, intervals);
          selectedSizes.set(fragmentId, size);
        }
      }
    } catch {
      signal?.throwIfAborted();
    }
  }
  return selected;
}
