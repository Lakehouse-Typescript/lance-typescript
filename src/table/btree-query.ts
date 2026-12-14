import { LanceError } from '../errors.js';
import { LanceFileReader } from '../file/reader.js';
import { primitivePhysicalColumnFields } from '../file/primitive-writer.js';
import type { LancePrimitiveValue } from '../file/primitive-reader.js';
import { parseLanceRoaringDeletionVector } from './deletion-vector.js';
import type { LanceDataset } from './dataset.js';
import { translateLanceIndexRowAddress, type LanceIndexMetadata } from './index-section.js';
import { lanceZoneMayMatch, type LanceScalarPredicate } from './scalar-predicate.js';
import type { LanceCandidateInterval } from './zone-map-query.js';

const BTREE_TYPE_URL = '/lance.table.btreeindexdetails';
const UINT32_FRAGMENT_SPACE = 0x1_0000_0000n;
const UINT32_MASK = 0xffff_ffffn;

interface BTreePage {
  readonly min: LancePrimitiveValue;
  readonly max: LancePrimitiveValue;
  readonly nullCount: number;
  readonly pageIndex: number;
  readonly start: bigint;
  readonly end: bigint;
}

interface RowRange {
  readonly start: bigint;
  readonly end: bigint;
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

function isBTreeIndex(metadata: LanceIndexMetadata, fieldId: number): boolean {
  return metadata.indexVersion === 1 && metadata.indexFeatureFlags === 0n &&
    metadata.fields.length === 1 && metadata.fields[0] === fieldId &&
    metadata.coveringFields.length === 0 &&
    metadata.details?.typeUrl.toLowerCase().endsWith(BTREE_TYPE_URL) === true;
}

async function openBTreeFile(
  dataset: LanceDataset,
  metadata: LanceIndexMetadata,
  filename: string,
): Promise<Awaited<ReturnType<typeof dataset.storage.open>> | undefined> {
  const entry = metadata.files.find((file) => file.path.endsWith(filename));
  if (entry === undefined || !validRelativePath(entry.path)) return undefined;
  if (metadata.baseId === undefined) {
    return dataset.storage.open(`_indices/${uuidPath(metadata.uuid)}/${entry.path}`);
  }
  const base = dataset.manifest.basePaths.find((candidate) => candidate.id === metadata.baseId);
  if (base === undefined || dataset.storage.openBasePath === undefined) return undefined;
  const path = base.isDatasetRoot
    ? `_indices/${uuidPath(metadata.uuid)}/${entry.path}`
    : `${uuidPath(metadata.uuid)}/${entry.path}`;
  return dataset.storage.openBasePath(base.path, path);
}

function mergeRanges(ranges: readonly RowRange[]): RowRange[] {
  const sorted = [...ranges].sort((left, right) => left.start < right.start ? -1 : left.start > right.start ? 1 : 0);
  const merged: RowRange[] = [];
  for (const range of sorted) {
    const previous = merged.at(-1);
    if (previous === undefined || range.start > previous.end) merged.push(range);
    else if (range.end > previous.end) merged[merged.length - 1] = { start: previous.start, end: range.end };
  }
  return merged;
}

function validateSchemaField(
  reader: LanceFileReader,
  name: string,
  logicalType: string,
): number {
  const field = reader.schema.fields.find((candidate) => candidate.parentId === -1 && candidate.name === name);
  if (field === undefined || field.kind !== 'leaf' || field.logicalType !== logicalType) {
    throw new LanceError('CORRUPT_FILE', `BTree file has an invalid ${name} field`);
  }
  const columnIndex = primitivePhysicalColumnFields(reader.schema).findIndex((candidate) => candidate.id === field.id);
  if (columnIndex < 0) throw new LanceError('CORRUPT_FILE', `BTree file has no physical ${name} column`);
  return columnIndex;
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
    throw new LanceError('CORRUPT_FILE', 'BTree column length does not match its file row count');
  }
  return values;
}

async function readSelectedColumnRows(
  reader: LanceFileReader,
  columnIndex: number,
  logicalType: string,
  ranges: readonly RowRange[],
  signal?: AbortSignal,
): Promise<bigint[]> {
  if (ranges.length === 0) return [];
  const column = await reader.readColumn(columnIndex);
  const values: bigint[] = [];
  let pageStart = 0n;
  let rangeIndex = 0;
  for (let pageIndex = 0; pageIndex < column.pages.length; pageIndex += 1) {
    signal?.throwIfAborted();
    const page = column.pages[pageIndex]!;
    const pageEnd = pageStart + page.numRows;
    while (rangeIndex < ranges.length && ranges[rangeIndex]!.end <= pageStart) rangeIndex += 1;
    if (rangeIndex < ranges.length && ranges[rangeIndex]!.start < pageEnd) {
      const decoded = await reader.decodePrimitivePage(columnIndex, pageIndex, page, logicalType);
      if (BigInt(decoded.length) !== page.numRows) {
        throw new LanceError('CORRUPT_FILE', 'BTree ID page row count is invalid');
      }
      let selectedRange = rangeIndex;
      while (selectedRange < ranges.length && ranges[selectedRange]!.start < pageEnd) {
        const range = ranges[selectedRange]!;
        const start = range.start > pageStart ? range.start - pageStart : 0n;
        const end = range.end < pageEnd ? range.end - pageStart : page.numRows;
        for (let offset = start; offset < end; offset += 1n) {
          const rowAddress = decoded[Number(offset)];
          if (typeof rowAddress !== 'bigint' || rowAddress < 0n) {
            throw new LanceError('CORRUPT_FILE', 'BTree row address is not a uint64 value');
          }
          values.push(rowAddress);
        }
        selectedRange += 1;
      }
    }
    pageStart = pageEnd;
  }
  if (pageStart !== reader.numRows) throw new LanceError('CORRUPT_FILE', 'BTree ID pages do not cover the file rows');
  return values;
}

function pageMayMatch(
  page: BTreePage,
  predicate: LanceScalarPredicate,
  logicalType: string,
): boolean {
  const pageLength = page.end - page.start;
  if (predicate.operator === 'isNull') return page.nullCount > 0;
  if (predicate.operator === 'isNotNull') return BigInt(page.nullCount) < pageLength;
  const hasNanBound = (typeof page.min === 'number' && Number.isNaN(page.min)) ||
    (typeof page.max === 'number' && Number.isNaN(page.max));
  if (hasNanBound && (logicalType === 'float' || logicalType === 'double' || logicalType === 'halffloat')) {
    return true;
  }
  return lanceZoneMayMatch({
    min: page.min,
    max: page.max,
    nullCount: page.nullCount,
    nanCount: 0,
    zoneLength: pageLength,
  }, predicate, logicalType);
}

function intervalsForAddresses(
  addresses: readonly bigint[],
  covered: ReadonlySet<bigint>,
  fragments: ReadonlyMap<bigint, { readonly physicalRows: bigint }>,
  aliases: ReadonlyMap<number, number>,
): Map<bigint, readonly LanceCandidateInterval[]> {
  const offsets = new Map<bigint, bigint[]>();
  for (const storedAddress of addresses) {
    const address = translateLanceIndexRowAddress(aliases, storedAddress);
    const fragmentId = address >> 32n;
    const rowOffset = address & UINT32_MASK;
    const fragment = fragments.get(fragmentId);
    if (!covered.has(fragmentId) || fragment === undefined) continue;
    if (rowOffset >= fragment.physicalRows) {
      throw new LanceError('CORRUPT_FILE', 'BTree contains a row address outside its fragment coverage');
    }
    const fragmentOffsets = offsets.get(fragmentId) ?? [];
    fragmentOffsets.push(rowOffset);
    offsets.set(fragmentId, fragmentOffsets);
  }
  const result = new Map<bigint, readonly LanceCandidateInterval[]>();
  for (const fragmentId of covered) {
    if (!fragments.has(fragmentId)) continue;
    const sorted = (offsets.get(fragmentId) ?? []).sort((left, right) =>
      left < right ? -1 : left > right ? 1 : 0);
    const intervals: LanceCandidateInterval[] = [];
    for (const offset of sorted) {
      const previous = intervals.at(-1);
      if (previous === undefined || offset > previous.end) {
        intervals.push({ start: offset, end: offset + 1n });
      } else if (offset === previous.end) {
        intervals[intervals.length - 1] = { start: previous.start, end: offset + 1n };
      }
    }
    result.set(fragmentId, intervals);
  }
  return result;
}

function intervalSize(intervals: readonly LanceCandidateInterval[]): bigint {
  return intervals.reduce((size, interval) => size + interval.end - interval.start, 0n);
}

async function readBTreeSegmentCandidateIntervals(
  dataset: LanceDataset,
  metadata: LanceIndexMetadata,
  predicate: LanceScalarPredicate,
  logicalType: string,
  signal?: AbortSignal,
): Promise<Map<bigint, readonly LanceCandidateInterval[]> | undefined> {
  const fragments = new Map(dataset.manifest.fragments.map((fragment) => [fragment.id, fragment]));
  const coveredValues = [...parseLanceRoaringDeletionVector(metadata.fragmentBitmap, UINT32_FRAGMENT_SPACE).values()];
  const covered = new Set(coveredValues);
  const lookupFile = await openBTreeFile(dataset, metadata, 'page_lookup.lance');
  const dataFile = await openBTreeFile(dataset, metadata, 'page_data.lance');
  if (lookupFile === undefined || dataFile === undefined) {
    await lookupFile?.close?.();
    await dataFile?.close?.();
    return undefined;
  }
  try {
    const [lookupReader, dataReader] = await Promise.all([
      LanceFileReader.open(lookupFile, signal === undefined ? {} : { signal }),
      LanceFileReader.open(dataFile, signal === undefined ? {} : { signal }),
    ]);
    const lookupMinIndex = validateSchemaField(lookupReader, 'min', logicalType);
    const lookupMaxIndex = validateSchemaField(lookupReader, 'max', logicalType);
    const lookupNullIndex = validateSchemaField(lookupReader, 'null_count', 'uint32');
    const lookupPageIndex = validateSchemaField(lookupReader, 'page_idx', 'uint32');
    validateSchemaField(dataReader, 'values', logicalType);
    const dataIdsIndex = validateSchemaField(dataReader, 'ids', 'uint64');
    const batchSizeBytes = dataReader.schema.metadata.get('batch_size');
    const batchSize = batchSizeBytes === undefined
      ? 4096
      : Number(new TextDecoder().decode(batchSizeBytes));
    if (!Number.isSafeInteger(batchSize) || batchSize <= 0 || batchSize > 0xffff_ffff) {
      throw new LanceError('CORRUPT_FILE', 'BTree batch_size schema metadata is invalid');
    }
    const [mins, maxs, nullCounts, pageIndices] = await Promise.all([
      readColumn(lookupReader, lookupMinIndex, logicalType, signal),
      readColumn(lookupReader, lookupMaxIndex, logicalType, signal),
      readColumn(lookupReader, lookupNullIndex, 'uint32', signal),
      readColumn(lookupReader, lookupPageIndex, 'uint32', signal),
    ]);
    if (mins.length !== maxs.length || mins.length !== nullCounts.length || mins.length !== pageIndices.length) {
      throw new LanceError('CORRUPT_FILE', 'BTree page lookup columns have inconsistent lengths');
    }
    const expectedPages = dataReader.numRows === 0n
      ? 0n
      : (dataReader.numRows + BigInt(batchSize) - 1n) / BigInt(batchSize);
    if (BigInt(mins.length) !== expectedPages) {
      throw new LanceError('CORRUPT_FILE', 'BTree page lookup does not cover every page_data block');
    }
    const pages: BTreePage[] = [];
    const seenPageIndices = new Set<number>();
    for (let row = 0; row < mins.length; row += 1) {
      const rawNullCount = nullCounts[row];
      const rawPageIndex = pageIndices[row];
      if (typeof rawNullCount !== 'number' || !Number.isInteger(rawNullCount) || rawNullCount < 0 ||
          typeof rawPageIndex !== 'number' || !Number.isInteger(rawPageIndex) || rawPageIndex < 0 ||
          rawPageIndex > 0xffff_ffff || seenPageIndices.has(rawPageIndex)) {
        throw new LanceError('CORRUPT_FILE', 'BTree page lookup contains an invalid page record');
      }
      seenPageIndices.add(rawPageIndex);
      const start = BigInt(rawPageIndex) * BigInt(batchSize);
      if (start >= dataReader.numRows) throw new LanceError('CORRUPT_FILE', 'BTree page index is outside page_data');
      const end = start + BigInt(batchSize) > dataReader.numRows
        ? dataReader.numRows
        : start + BigInt(batchSize);
      if (BigInt(rawNullCount) > end - start) {
        throw new LanceError('CORRUPT_FILE', 'BTree null_count exceeds its page length');
      }
      pages.push({
        min: mins[row]!,
        max: maxs[row]!,
        nullCount: rawNullCount,
        pageIndex: rawPageIndex,
        start,
        end,
      });
    }
    if (seenPageIndices.size !== Number(expectedPages)) {
      throw new LanceError('CORRUPT_FILE', 'BTree page lookup has a missing page index');
    }
    const selectedPages = pages.filter((page) => pageMayMatch(page, predicate, logicalType));
    const ranges = mergeRanges(selectedPages.map((page) => ({ start: page.start, end: page.end })));
    const addresses = await readSelectedColumnRows(dataReader, dataIdsIndex, 'uint64', ranges, signal);
    return intervalsForAddresses(addresses, covered, fragments, metadata.localFragmentAliases);
  } finally {
    await Promise.all([lookupFile.close?.(), dataFile.close?.()]);
  }
}

/** Returns candidate physical intervals from BTree v1 segments, with uncovered fragments omitted. */
export async function readLanceBTreeCandidateIntervals(
  dataset: LanceDataset,
  predicate: LanceScalarPredicate,
  logicalType: string,
  signal?: AbortSignal,
): Promise<ReadonlyMap<bigint, readonly LanceCandidateInterval[]>> {
  const selected = new Map<bigint, readonly LanceCandidateInterval[]>();
  const selectedSizes = new Map<bigint, bigint>();
  for (const metadata of dataset.indices) {
    signal?.throwIfAborted();
    if (!isBTreeIndex(metadata, predicate.fieldId) || metadata.fragmentBitmap.byteLength === 0 ||
        metadata.datasetVersion > dataset.version) continue;
    try {
      const candidates = await readBTreeSegmentCandidateIntervals(
        dataset,
        metadata,
        predicate,
        logicalType,
        signal,
      );
      if (candidates === undefined) continue;
      for (const [fragmentId, intervals] of candidates) {
        const size = intervalSize(intervals);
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
