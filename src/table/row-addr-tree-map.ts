import { LanceError } from '../errors.js';
import { parseLanceRoaringDeletionVector, writeLanceRoaringDeletionVector } from './deletion-vector.js';
import type { LanceCandidateInterval } from './zone-map-query.js';

const UINT32_SPACE = 0x1_0000_0000n;

function writeUint32LE(view: DataView, offset: number, value: number): void {
  if (!Number.isSafeInteger(value) || value < 0 || value > 0xffff_ffff) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'RowAddrTreeMap values must fit in uint32');
  }
  view.setUint32(offset, value, true);
}

/** Serialize the stable RowAddrTreeMap body used by Lance Bitmap index values. */
export function writeLanceRowAddrTreeMap(
  fragmentOffsets: ReadonlyMap<bigint, readonly bigint[]>,
): Uint8Array {
  const bitmaps = new Map<bigint, Uint8Array>();
  for (const [fragmentId, offsets] of fragmentOffsets) {
    if (offsets.length > 0) bitmaps.set(fragmentId, writeLanceRoaringDeletionVector(offsets));
  }
  return writeLanceRowAddrTreeMapFromBitmaps(bitmaps);
}

/** Serializes prebuilt Roaring row-offset bitmaps; an empty value means every row in that fragment. */
export function writeLanceRowAddrTreeMapFromBitmaps(
  fragmentBitmaps: ReadonlyMap<bigint, Uint8Array>,
): Uint8Array {
  const bitmaps = [...fragmentBitmaps.entries()]
    .sort(([left], [right]) => left < right ? -1 : left > right ? 1 : 0)
    .map(([fragmentId, offsets]) => {
      if (fragmentId < 0n || fragmentId > 0xffff_ffffn) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'RowAddrTreeMap fragment IDs must fit in uint32');
      }
      return { fragmentId: Number(fragmentId), bytes: offsets };
    });
  if (bitmaps.length > 0xffff_ffff) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'RowAddrTreeMap contains too many fragments');
  }
  const length = 4 + bitmaps.reduce((size, bitmap) => size + 8 + bitmap.bytes.byteLength, 0);
  if (!Number.isSafeInteger(length) || length > 0xffff_ffff) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Serialized RowAddrTreeMap exceeds the uint32 bitmap size limit');
  }
  const bytes = new Uint8Array(length);
  const view = new DataView(bytes.buffer);
  writeUint32LE(view, 0, bitmaps.length);
  let offset = 4;
  for (const bitmap of bitmaps) {
    writeUint32LE(view, offset, bitmap.fragmentId);
    writeUint32LE(view, offset + 4, bitmap.bytes.byteLength);
    bytes.set(bitmap.bytes, offset + 8);
    offset += 8 + bitmap.bytes.byteLength;
  }
  return bytes;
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

/** Read a RowAddrTreeMap bitmap as per-fragment physical row intervals. */
export function parseLanceRowAddrTreeMap(
  bytes: Uint8Array,
  coveredFragments: ReadonlySet<bigint>,
  fragmentRows: ReadonlyMap<bigint, bigint>,
  aliases: ReadonlyMap<number, number> = new Map(),
): Map<bigint, readonly LanceCandidateInterval[]> {
  if (bytes.byteLength < 4) throw new LanceError('CORRUPT_FILE', 'RowAddrTreeMap is truncated');
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const entryCount = view.getUint32(0, true);
  if (entryCount > Math.floor((bytes.byteLength - 4) / 8)) {
    throw new LanceError('CORRUPT_FILE', 'RowAddrTreeMap fragment count exceeds its serialized length');
  }
  const offsets = new Map<bigint, bigint[]>();
  const seen = new Set<bigint>();
  const resolvedSeen = new Set<bigint>();
  let position = 4;
  for (let entry = 0; entry < entryCount; entry += 1) {
    const fragmentId = BigInt(view.getUint32(position, true));
    const bitmapLength = view.getUint32(position + 4, true);
    position += 8;
    const committedFragmentId = BigInt(aliases.get(Number(fragmentId)) ?? Number(fragmentId));
    if (seen.has(fragmentId) || resolvedSeen.has(committedFragmentId)) {
      throw new LanceError('CORRUPT_FILE', 'RowAddrTreeMap has duplicate fragments');
    }
    seen.add(fragmentId);
    resolvedSeen.add(committedFragmentId);
    const fragmentRowsCount = fragmentRows.get(committedFragmentId);
    if (bitmapLength === 0) {
      if (!coveredFragments.has(committedFragmentId) || fragmentRowsCount === undefined) continue;
      const intervals = offsets.get(committedFragmentId) ?? [];
      intervals.push(0n);
      intervals.push(fragmentRowsCount);
      offsets.set(committedFragmentId, intervals);
      continue;
    }
    if (position + bitmapLength > bytes.byteLength) {
      throw new LanceError('CORRUPT_FILE', 'RowAddrTreeMap bitmap extends past its serialized length');
    }
    const physicalRows = fragmentRowsCount ?? UINT32_SPACE;
    const bitmap = parseLanceRoaringDeletionVector(bytes.subarray(position, position + bitmapLength), physicalRows);
    position += bitmapLength;
    if (!coveredFragments.has(committedFragmentId) || fragmentRowsCount === undefined) continue;
    const fragmentOffsets = offsets.get(committedFragmentId) ?? [];
    for (const rowOffset of bitmap.values()) fragmentOffsets.push(rowOffset);
    offsets.set(committedFragmentId, fragmentOffsets);
  }
  if (position !== bytes.byteLength) throw new LanceError('CORRUPT_FILE', 'RowAddrTreeMap has trailing bytes');
  const result = new Map<bigint, readonly LanceCandidateInterval[]>();
  for (const [fragmentId, rowOffsets] of offsets) {
    if (rowOffsets.length === 2 && rowOffsets[0] === 0n && rowOffsets[1] === fragmentRows.get(fragmentId)) {
      result.set(fragmentId, [{ start: 0n, end: rowOffsets[1]! }]);
      continue;
    }
    rowOffsets.sort((left, right) => left < right ? -1 : left > right ? 1 : 0);
    const intervals: LanceCandidateInterval[] = [];
    for (const rowOffset of rowOffsets) {
      const previous = intervals.at(-1);
      if (previous === undefined || rowOffset > previous.end) {
        intervals.push({ start: rowOffset, end: rowOffset + 1n });
      } else if (rowOffset === previous.end) {
        intervals[intervals.length - 1] = { start: previous.start, end: rowOffset + 1n };
      }
    }
    result.set(fragmentId, mergeIntervals(intervals));
  }
  return result;
}
