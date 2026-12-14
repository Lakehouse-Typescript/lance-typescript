import { LanceError } from '../errors.js';
import { LanceFileReader } from '../file/reader.js';
import { primitivePhysicalColumnFields } from '../file/primitive-writer.js';
import type { LancePrimitiveValue } from '../file/primitive-reader.js';
import { parseLanceRoaringDeletionVector } from './deletion-vector.js';
import type { LanceDataset } from './dataset.js';
import { translateLanceIndexFragmentId, type LanceIndexMetadata } from './index-section.js';
import { lanceZoneMayMatch, type LanceScalarPredicate } from './scalar-predicate.js';
import { parseLanceRowAddrTreeMap } from './row-addr-tree-map.js';

export interface LanceCandidateInterval {
  readonly start: bigint;
  readonly end: bigint;
}

interface LanceZoneRecord {
  readonly fragmentId: bigint;
  readonly start: bigint;
  readonly zoneLength: bigint;
  readonly min: LancePrimitiveValue;
  readonly max: LancePrimitiveValue;
  readonly nullCount: number;
  readonly nanCount: number;
}

interface LanceZoneMapRecords {
  readonly records: readonly LanceZoneRecord[];
  readonly nullBitmap?: Uint8Array;
}

const ZONE_MAP_TYPE_URL = '/lance.table.zonemapindexdetails';
const UINT32_MAX = 0xffff_ffffn;
const UINT32_FRAGMENT_SPACE = 0x1_0000_0000n;
const ZONE_MAP_V0_COLUMNS = [
  'min',
  'max',
  'null_count',
  'nan_count',
  'fragment_id',
  'zone_start',
  'zone_length',
] as const;
const ZONE_MAP_V1_COLUMNS = [
  'min',
  'max',
  'null_count',
  'nan_count',
  'negative_nan_count',
  'fragment_id',
  'zone_start',
  'zone_length',
] as const;

function uuidPath(uuid: Uint8Array): string {
  if (uuid.byteLength !== 16) throw new LanceError('CORRUPT_FILE', 'Index UUID must contain 16 bytes');
  const hex = Array.from(uuid, (value) => value.toString(16).padStart(2, '0')).join('');
  return `${hex.slice(0, 8)}-${hex.slice(8, 12)}-${hex.slice(12, 16)}-${hex.slice(16, 20)}-${hex.slice(20)}`;
}

function validRelativePath(path: string): boolean {
  return path.length > 0 && !path.startsWith('/') && !path.includes('\\') &&
    path.split('/').every((part) => part.length > 0 && part !== '.' && part !== '..');
}

function isZoneMapIndex(metadata: LanceIndexMetadata, fieldId: number): boolean {
  return (metadata.indexVersion === 0 || metadata.indexVersion === 1) &&
    metadata.indexFeatureFlags === 0n &&
    metadata.fields.includes(fieldId) &&
    metadata.details?.typeUrl.toLowerCase().endsWith(ZONE_MAP_TYPE_URL) === true;
}

async function openZoneMapFile(
  dataset: LanceDataset,
  metadata: LanceIndexMetadata,
): Promise<Awaited<ReturnType<typeof dataset.storage.open>> | undefined> {
  const fileEntry = metadata.files.find((file) => file.path.endsWith('zonemap.lance')) ??
    (metadata.files.length === 0 ? { path: 'zonemap.lance' } : undefined);
  if (fileEntry === undefined || !validRelativePath(fileEntry.path)) return undefined;
  const uuid = uuidPath(metadata.uuid);
  if (metadata.baseId === undefined) {
    return dataset.storage.open(`_indices/${uuid}/${fileEntry.path}`);
  }
  const base = dataset.manifest.basePaths.find((candidate) => candidate.id === metadata.baseId);
  if (base === undefined || dataset.storage.openBasePath === undefined) return undefined;
  const path = base.isDatasetRoot
    ? `_indices/${uuid}/${fileEntry.path}`
    : `${uuid}/${fileEntry.path}`;
  return dataset.storage.openBasePath(base.path, path);
}

async function readZoneRecords(
  dataset: LanceDataset,
  metadata: LanceIndexMetadata,
  indexedType: string,
  includeNullBitmap: boolean,
  signal?: AbortSignal,
): Promise<LanceZoneMapRecords | undefined> {
  const requiredColumns = metadata.indexVersion === 0
    ? ZONE_MAP_V0_COLUMNS
    : metadata.indexVersion === 1
      ? ZONE_MAP_V1_COLUMNS
      : undefined;
  if (requiredColumns === undefined) return undefined;
  const file = await openZoneMapFile(dataset, metadata);
  if (file === undefined) return undefined;
  try {
    const reader = await LanceFileReader.open(file, signal === undefined ? {} : { signal });
    const columns = new Map<string, { readonly fieldId: number; readonly logicalType: string }>();
    for (const field of reader.schema.fields) {
      if (field.parentId === -1 && requiredColumns.some((name) => name === field.name)) {
        columns.set(field.name, { fieldId: field.id, logicalType: field.logicalType });
      }
    }
    if (columns.size !== requiredColumns.length) return undefined;
    if (columns.get('min')!.logicalType !== indexedType ||
        columns.get('max')!.logicalType !== indexedType ||
        columns.get('null_count')!.logicalType !== 'uint32' ||
        columns.get('nan_count')!.logicalType !== 'uint32' ||
        (metadata.indexVersion === 1 && columns.get('negative_nan_count')!.logicalType !== 'uint32') ||
        columns.get('fragment_id')!.logicalType !== 'uint64' ||
        columns.get('zone_start')!.logicalType !== 'uint64' ||
        columns.get('zone_length')!.logicalType !== 'uint64') return undefined;
    const physicalFields = primitivePhysicalColumnFields(reader.schema);
    const columnIndices = new Map<string, number>();
    for (const name of requiredColumns) {
      const field = columns.get(name)!;
      const index = physicalFields.findIndex((candidate) => candidate.id === field.fieldId);
      if (index < 0) return undefined;
      columnIndices.set(name, index);
    }
    const expectedRows = reader.numRows;
    if (expectedRows > BigInt(Number.MAX_SAFE_INTEGER)) return undefined;
    const values = new Map<string, LancePrimitiveValue[]>();
    for (const name of requiredColumns) {
      signal?.throwIfAborted();
      const column = columns.get(name)!;
      const output: LancePrimitiveValue[] = [];
      for await (const value of reader.streamPrimitiveColumn(columnIndices.get(name)!, column.logicalType)) {
        output.push(value);
      }
      if (BigInt(output.length) !== expectedRows) return undefined;
      values.set(name, output);
    }
    const min = values.get('min')!;
    const max = values.get('max')!;
    const nullCount = values.get('null_count')!;
    const nanCount = values.get('nan_count')!;
    const negativeNanCount = values.get('negative_nan_count');
    const fragmentId = values.get('fragment_id')!;
    const zoneStart = values.get('zone_start')!;
    const zoneLength = values.get('zone_length')!;
    const records: LanceZoneRecord[] = [];
    for (let index = 0; index < min.length; index += 1) {
      const rowFragment = fragmentId[index];
      const rowStart = zoneStart[index];
      const rowLength = zoneLength[index];
      const rowNullCount = nullCount[index];
      const rowNanCount = nanCount[index];
      const rowNegativeNanCount = negativeNanCount?.[index];
      if (typeof rowFragment !== 'bigint' || rowFragment < 0n || rowFragment > UINT32_MAX ||
          typeof rowStart !== 'bigint' || rowStart < 0n ||
          typeof rowLength !== 'bigint' || rowLength <= 0n ||
          typeof rowNullCount !== 'number' || !Number.isInteger(rowNullCount) || rowNullCount < 0 ||
          typeof rowNanCount !== 'number' || !Number.isInteger(rowNanCount) || rowNanCount < 0 ||
          (metadata.indexVersion === 1 &&
            (typeof rowNegativeNanCount !== 'number' || !Number.isInteger(rowNegativeNanCount) ||
              rowNegativeNanCount < 0 || rowNegativeNanCount > rowNanCount)) ||
          BigInt(rowNullCount) > rowLength || BigInt(rowNanCount) > rowLength ||
          BigInt(rowNullCount) + BigInt(rowNanCount) > rowLength) {
        return undefined;
      }
      records.push({
        fragmentId: rowFragment,
        start: rowStart,
        zoneLength: rowLength,
        min: min[index]!,
        max: max[index]!,
        nullCount: rowNullCount,
        nanCount: rowNanCount,
      });
    }
    const nullBitmapValue = includeNullBitmap ? reader.schema.metadata.get('null_bitmap') : undefined;
    if (nullBitmapValue === undefined) return { records };
    const bufferIndexText = new TextDecoder().decode(nullBitmapValue);
    if (!/^[1-9]\d*$/u.test(bufferIndexText)) {
      throw new LanceError('CORRUPT_FILE', 'Zone Map null bitmap buffer index is invalid');
    }
    const bufferIndex = Number(bufferIndexText);
    if (!Number.isSafeInteger(bufferIndex) || bufferIndex >= reader.footer.numGlobalBuffers) {
      throw new LanceError('CORRUPT_FILE', 'Zone Map null bitmap buffer index is out of range');
    }
    return { records, nullBitmap: await reader.readGlobalBuffer(bufferIndex) };
  } finally {
    await file.close?.();
  }
}

function mergeIntervals(intervals: readonly LanceCandidateInterval[]): LanceCandidateInterval[] {
  const sorted = [...intervals].sort((left, right) => left.start < right.start ? -1 : left.start > right.start ? 1 : 0);
  const merged: LanceCandidateInterval[] = [];
  for (const interval of sorted) {
    const previous = merged.at(-1);
    if (previous === undefined || interval.start > previous.end) {
      merged.push(interval);
    } else if (interval.end > previous.end) {
      merged[merged.length - 1] = { start: previous.start, end: interval.end };
    }
  }
  return merged;
}

function zoneCandidateIntervals(
  fragmentRows: bigint,
  zones: readonly LanceZoneRecord[],
  predicate: LanceScalarPredicate,
  logicalType: string,
  indexVersion: number,
): readonly LanceCandidateInterval[] | undefined {
  const sorted = [...zones].sort((left, right) => left.start < right.start ? -1 : left.start > right.start ? 1 : 0);
  const intervals: LanceCandidateInterval[] = [];
  let coveredThrough = 0n;
  for (const zone of sorted) {
    const end = zone.start + zone.zoneLength;
    if (end > fragmentRows || zone.start < coveredThrough) return undefined;
    if (zone.start > coveredThrough) intervals.push({ start: coveredThrough, end: zone.start });
    const hasNanBound = (typeof zone.min === 'number' && Number.isNaN(zone.min)) ||
      (typeof zone.max === 'number' && Number.isNaN(zone.max));
    if (hasNanBound) {
      // V0 may store a NaN marker in max without preserving its sign or ordinary maximum.
      if (indexVersion !== 0) return undefined;
      intervals.push({ start: zone.start, end });
      coveredThrough = end;
      continue;
    }
    if (lanceZoneMayMatch(zone, predicate, logicalType)) {
      intervals.push({ start: zone.start, end });
    }
    coveredThrough = end;
  }
  if (coveredThrough < fragmentRows) intervals.push({ start: coveredThrough, end: fragmentRows });
  return mergeIntervals(intervals);
}

function intervalSize(intervals: readonly LanceCandidateInterval[]): bigint {
  return intervals.reduce((size, interval) => size + interval.end - interval.start, 0n);
}

function complementIntervals(
  intervals: readonly LanceCandidateInterval[],
  physicalRows: bigint,
): readonly LanceCandidateInterval[] {
  const complement: LanceCandidateInterval[] = [];
  let cursor = 0n;
  for (const interval of mergeIntervals(intervals)) {
    if (interval.start > cursor) complement.push({ start: cursor, end: interval.start });
    if (interval.end > cursor) cursor = interval.end;
  }
  if (cursor < physicalRows) complement.push({ start: cursor, end: physicalRows });
  return complement;
}

/** Returns candidate physical intervals for covered fragments; missing fragments require a full scan. */
export async function readLanceZoneMapCandidateIntervals(
  dataset: LanceDataset,
  predicate: LanceScalarPredicate,
  logicalType: string,
  signal?: AbortSignal,
): Promise<ReadonlyMap<bigint, readonly LanceCandidateInterval[]>> {
  const selected = new Map<bigint, readonly LanceCandidateInterval[]>();
  const selectedSizes = new Map<bigint, bigint>();
  const fragments = new Map(dataset.manifest.fragments.map((fragment) => [fragment.id, fragment]));
  for (const metadata of dataset.indices) {
    signal?.throwIfAborted();
    if (!isZoneMapIndex(metadata, predicate.fieldId) || metadata.fragmentBitmap.byteLength === 0 ||
        metadata.datasetVersion > dataset.version) continue;
    let covered: readonly bigint[];
    let segment: LanceZoneMapRecords | undefined;
    let nullIntervals: ReadonlyMap<bigint, readonly LanceCandidateInterval[]> | undefined;
    try {
      covered = [...parseLanceRoaringDeletionVector(metadata.fragmentBitmap, UINT32_FRAGMENT_SPACE).values()];
      segment = await readZoneRecords(
        dataset,
        metadata,
        logicalType,
        predicate.operator === 'isNull' || predicate.operator === 'isNotNull',
        signal,
      );
      if (segment?.nullBitmap !== undefined) {
        nullIntervals = parseLanceRowAddrTreeMap(
          segment.nullBitmap,
          new Set(covered),
          new Map([...fragments].map(([fragmentId, fragment]) => [fragmentId, fragment.physicalRows])),
          metadata.localFragmentAliases,
        );
      }
    } catch {
      signal?.throwIfAborted();
      continue;
    }
    if (segment === undefined) continue;
    const zonesByFragment = new Map<bigint, LanceZoneRecord[]>();
    for (const zone of segment.records) {
      const fragmentId = translateLanceIndexFragmentId(metadata.localFragmentAliases, zone.fragmentId);
      const zones = zonesByFragment.get(fragmentId) ?? [];
      zones.push({ ...zone, fragmentId });
      zonesByFragment.set(fragmentId, zones);
    }
    for (const fragmentId of covered) {
      const fragment = fragments.get(fragmentId);
      if (fragment === undefined) continue;
      const exactNullIntervals = nullIntervals?.get(fragmentId) ?? [];
      const intervals = nullIntervals !== undefined && predicate.operator === 'isNull'
        ? exactNullIntervals
        : nullIntervals !== undefined && predicate.operator === 'isNotNull'
          ? complementIntervals(exactNullIntervals, fragment.physicalRows)
          : zoneCandidateIntervals(
            fragment.physicalRows,
            zonesByFragment.get(fragmentId) ?? [],
            predicate,
            logicalType,
            metadata.indexVersion,
          );
      if (intervals === undefined) continue;
      const size = intervalSize(intervals);
      if (size < (selectedSizes.get(fragmentId) ?? fragment.physicalRows + 1n)) {
        selected.set(fragmentId, intervals);
        selectedSizes.set(fragmentId, size);
      }
    }
  }
  return selected;
}
