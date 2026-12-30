import { LanceError } from '../../../errors.js';
import type { LanceFileReader } from '../../reader.js';
import type { LancePageMetadata } from '../../column-metadata.js';
import { asBytes, asInteger, readProtoFields } from '../../../protobuf/wire.js';
import type { LanceLegacyListPageRanges, LanceLegacyListRowRange } from '../types.js';
import { legacyArrayVariant, legacyRowCount } from './layout.js';
import { decodeLegacyArrayEncoding } from './array.js';

export async function decodeLegacyListPageRanges(
  reader: LanceFileReader,
  columnIndex: number,
  pageIndex: number,
  page: LancePageMetadata,
): Promise<LanceLegacyListPageRanges> {
  const { offsetsEncoding, nullOffsetAdjustment, numItems } = legacyListPageEncoding(page);
  const rowCount = legacyRowCount(page.numRows);
  const offsets = await decodeLegacyArrayEncoding(
    reader, columnIndex, pageIndex, offsetsEncoding, 'uint64', page.numRows,
  );
  if (offsets.length !== rowCount) {
    throw new LanceError('CORRUPT_FILE', 'Legacy List offsets do not match the page row count');
  }
  const rows: LanceLegacyListRowRange[] = [];
  let previousEnd = 0n;
  for (const rawOffset of offsets) {
    if (typeof rawOffset !== 'bigint' || rawOffset < 0n) {
      throw new LanceError('CORRUPT_FILE', 'Legacy List offsets must be unsigned integers');
    }
    const isNull = rawOffset >= nullOffsetAdjustment;
    const end = isNull ? rawOffset - nullOffsetAdjustment : rawOffset;
    if (end < previousEnd || end > numItems) {
      throw new LanceError('CORRUPT_FILE', 'Legacy List offsets move backward or exceed the page item count');
    }
    rows.push({ start: previousEnd, end, isNull });
    previousEnd = end;
  }
  if (previousEnd !== numItems) {
    throw new LanceError('CORRUPT_FILE', 'Legacy List offsets do not cover the page item count');
  }
  return { numRows: page.numRows, numItems, rows };
}

export function legacyListPageItemCount(page: LancePageMetadata): bigint {
  return legacyListPageEncoding(page).numItems;
}

function legacyListPageEncoding(page: LancePageMetadata): {
  readonly offsetsEncoding: Uint8Array;
  readonly nullOffsetAdjustment: bigint;
  readonly numItems: bigint;
} {
  const payload = page.encoding.layoutPayload;
  if (page.encoding.layout !== 'legacy-array' ||
    page.encoding.location.kind !== 'direct' || payload === undefined) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Legacy List pages must use inline array encodings');
  }
  const variant = legacyArrayVariant(payload);
  if (variant.number !== 4) {
    throw new LanceError('CORRUPT_FILE', 'Repeated field page does not use the legacy List encoding');
  }
  let offsetsEncoding: Uint8Array | undefined;
  let nullOffsetAdjustment = 0n;
  let numItems = 0n;
  for (const field of readProtoFields(variant.value)) {
    if (field.number === 1) offsetsEncoding = asBytes(field, 'legacy List offsets');
    else if (field.number === 2) nullOffsetAdjustment = asInteger(field, 'legacy List null adjustment');
    else if (field.number === 3) numItems = asInteger(field, 'legacy List item count');
  }
  if (offsetsEncoding === undefined) {
    throw new LanceError('CORRUPT_FILE', 'Legacy List encoding has no offsets');
  }
  if (numItems < 0n || nullOffsetAdjustment <= numItems) {
    throw new LanceError('CORRUPT_FILE', 'Legacy List null adjustment must exceed its item count');
  }
  return { offsetsEncoding, nullOffsetAdjustment, numItems };
}

export async function validateLegacySimpleStructColumn(
  reader: LanceFileReader,
  columnIndex: number,
  expectedRows: bigint,
): Promise<void> {
  if (reader.version.major !== 2 || reader.version.minor !== 0) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'SimpleStruct columns require Lance 2.0 pages');
  }
  const column = await reader.readColumn(columnIndex);
  let numRows = 0n;
  for (const page of column.pages) {
    const payload = page.encoding.layoutPayload;
    if (page.encoding.layout !== 'legacy-array' ||
      page.encoding.location.kind !== 'direct' || payload === undefined) {
      throw new LanceError('CORRUPT_FILE', 'Struct parent page does not use a legacy array encoding');
    }
    const variant = legacyArrayVariant(payload);
    if (variant.number !== 5 || readProtoFields(variant.value).length !== 0 || page.buffers.length !== 0) {
      throw new LanceError('CORRUPT_FILE', 'Struct parent page is not an empty SimpleStruct marker');
    }
    numRows += page.numRows;
  }
  if (numRows !== expectedRows) {
    throw new LanceError('CORRUPT_FILE', 'SimpleStruct page count does not match its fragment');
  }
}
