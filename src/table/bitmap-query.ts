import { appendValues } from '../append-values.js';
import { LanceError } from '../errors.js';
import { LanceFileReader } from '../file/reader.js';
import { primitivePhysicalColumnFields } from '../file/primitive-writer.js';
import type { LancePrimitiveValue } from '../file/primitive-reader.js';
import { parseLanceRoaringDeletionVector } from './deletion-vector.js';
import type { LanceDataset } from './dataset.js';
import type { LanceIndexMetadata } from './index-section.js';
import { matchesLanceScalarPredicate, type LanceScalarPredicate } from './scalar-predicate.js';
import { parseLanceRowAddrTreeMap } from './row-addr-tree-map.js';
import type { LanceCandidateInterval } from './zone-map-query.js';

const BITMAP_TYPE_URL = '/lance.table.bitmapindexdetails';
const UINT32_FRAGMENT_SPACE = 0x1_0000_0000n;

function uuidPath(uuid: Uint8Array): string {
  if (uuid.byteLength !== 16) throw new LanceError('CORRUPT_FILE', 'Index UUID must contain 16 bytes');
  const hex = Array.from(uuid, (value) => value.toString(16).padStart(2, '0')).join('');
  return `${hex.slice(0, 8)}-${hex.slice(8, 12)}-${hex.slice(12, 16)}-${hex.slice(16, 20)}-${hex.slice(20)}`;
}

function validRelativePath(path: string): boolean {
  return path.length > 0 && !path.startsWith('/') && !path.includes('\\') &&
    path.split('/').every((part) => part.length > 0 && part !== '.' && part !== '..');
}

function isBitmapIndex(metadata: LanceIndexMetadata, fieldId: number): boolean {
  return metadata.indexVersion === 1 && metadata.indexFeatureFlags === 0n &&
    metadata.fields.length === 1 && metadata.fields[0] === fieldId &&
    metadata.coveringFields.length === 0 &&
    metadata.details?.typeUrl.toLowerCase().endsWith(BITMAP_TYPE_URL) === true;
}

async function openBitmapFile(
  dataset: LanceDataset,
  metadata: LanceIndexMetadata,
): Promise<Awaited<ReturnType<typeof dataset.storage.open>> | undefined> {
  const entry = metadata.files.find((file) => file.path.endsWith('bitmap_page_lookup.lance'));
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
    throw new LanceError('CORRUPT_FILE', `Bitmap file has an invalid ${name} field`);
  }
  const index = primitivePhysicalColumnFields(reader.schema).findIndex((candidate) => candidate.id === field.id);
  if (index < 0) throw new LanceError('CORRUPT_FILE', `Bitmap file has no physical ${name} column`);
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
    throw new LanceError('CORRUPT_FILE', 'Bitmap column length does not match its file row count');
  }
  return values;
}

async function readColumnAtIndices(
  reader: LanceFileReader,
  columnIndex: number,
  logicalType: string,
  selectedRows: readonly number[],
  signal?: AbortSignal,
): Promise<LancePrimitiveValue[]> {
  if (selectedRows.length === 0) return [];
  const column = await reader.readColumn(columnIndex);
  const values: LancePrimitiveValue[] = [];
  let pageStart = 0n;
  let selectedIndex = 0;
  for (let pageIndex = 0; pageIndex < column.pages.length; pageIndex += 1) {
    signal?.throwIfAborted();
    const page = column.pages[pageIndex]!;
    const pageEnd = pageStart + page.numRows;
    while (selectedIndex < selectedRows.length && BigInt(selectedRows[selectedIndex]!) < pageStart) selectedIndex += 1;
    if (selectedIndex < selectedRows.length && BigInt(selectedRows[selectedIndex]!) < pageEnd) {
      const decoded = await reader.decodePrimitivePage(columnIndex, pageIndex, page, logicalType);
      if (BigInt(decoded.length) !== page.numRows) {
        throw new LanceError('CORRUPT_FILE', 'Bitmap value page row count is invalid');
      }
      while (selectedIndex < selectedRows.length && BigInt(selectedRows[selectedIndex]!) < pageEnd) {
        const localIndex = BigInt(selectedRows[selectedIndex]!) - pageStart;
        const value = decoded[Number(localIndex)];
        if (value === undefined) throw new LanceError('CORRUPT_FILE', 'Bitmap selected row is missing');
        values.push(value);
        selectedIndex += 1;
      }
    }
    pageStart = pageEnd;
  }
  if (pageStart !== reader.numRows || selectedIndex !== selectedRows.length) {
    throw new LanceError('CORRUPT_FILE', 'Bitmap pages do not cover selected index rows');
  }
  return values;
}

function mergeIntervals(intervals: readonly LanceCandidateInterval[]): LanceCandidateInterval[] {
  const sorted = [...intervals].sort((left, right) => left.start < right.start ? -1 : left.start > right.start ? 1 : 0);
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

async function readBitmapSegmentCandidateIntervals(
  dataset: LanceDataset,
  metadata: LanceIndexMetadata,
  predicate: LanceScalarPredicate,
  logicalType: string,
  signal?: AbortSignal,
): Promise<Map<bigint, readonly LanceCandidateInterval[]> | undefined> {
  const fragments = new Map(dataset.manifest.fragments.map((fragment) => [fragment.id, fragment]));
  const coveredValues = [...parseLanceRoaringDeletionVector(metadata.fragmentBitmap, UINT32_FRAGMENT_SPACE).values()];
  const covered = new Set(coveredValues);
  const fragmentRows = new Map([...fragments].map(([fragmentId, fragment]) => [fragmentId, fragment.physicalRows]));
  const file = await openBitmapFile(dataset, metadata);
  if (file === undefined) return undefined;
  try {
    const reader = await LanceFileReader.open(file, signal === undefined ? {} : { signal });
    const keysIndex = validateColumn(reader, 'keys', logicalType);
    const bitmapsIndex = validateColumn(reader, 'bitmaps', 'binary');
    const keys = await readColumn(reader, keysIndex, logicalType, signal);
    const matchedRows: number[] = [];
    for (let row = 0; row < keys.length; row += 1) {
      signal?.throwIfAborted();
      if (matchesLanceScalarPredicate(keys[row]!, predicate, logicalType)) matchedRows.push(row);
    }
    const bitmapValues = await readColumnAtIndices(reader, bitmapsIndex, 'binary', matchedRows, signal);
    const intervalsByFragment = new Map<bigint, LanceCandidateInterval[]>();
    for (const bitmapValue of bitmapValues) {
      if (!(bitmapValue instanceof Uint8Array)) {
        throw new LanceError('CORRUPT_FILE', 'Bitmap value is not binary');
      }
      const rowIntervals = parseLanceRowAddrTreeMap(
        bitmapValue,
        covered,
        fragmentRows,
        metadata.localFragmentAliases,
      );
      for (const [fragmentId, intervals] of rowIntervals) {
        const target = intervalsByFragment.get(fragmentId) ?? [];
        appendValues(target, intervals);
        intervalsByFragment.set(fragmentId, target);
      }
    }
    const result = new Map<bigint, readonly LanceCandidateInterval[]>();
    for (const fragmentId of covered) {
      if (!fragments.has(fragmentId)) continue;
      result.set(fragmentId, mergeIntervals(intervalsByFragment.get(fragmentId) ?? []));
    }
    return result;
  } finally {
    await file.close?.();
  }
}

/** Returns candidate intervals from Bitmap v1; isNotNull falls back to scanning. */
export async function readLanceBitmapCandidateIntervals(
  dataset: LanceDataset,
  predicate: LanceScalarPredicate,
  logicalType: string,
  signal?: AbortSignal,
): Promise<ReadonlyMap<bigint, readonly LanceCandidateInterval[]>> {
  const selected = new Map<bigint, readonly LanceCandidateInterval[]>();
  if (predicate.operator === 'isNotNull') return selected;
  const selectedSizes = new Map<bigint, bigint>();
  for (const metadata of dataset.indices) {
    signal?.throwIfAborted();
    if (!isBitmapIndex(metadata, predicate.fieldId) || metadata.fragmentBitmap.byteLength === 0 ||
        metadata.datasetVersion > dataset.version) continue;
    try {
      const candidates = await readBitmapSegmentCandidateIntervals(dataset, metadata, predicate, logicalType, signal);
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
