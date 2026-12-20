import { CompressionType, Int, MessageReader, RecordBatchReader } from 'apache-arrow';
import { LanceError } from '../errors.js';
import {
  DEFAULT_MAX_DECOMPRESSED_BUFFER_BYTES,
  decompressLanceBuffer,
  runLanceDecompressor,
  type LanceCompressionCodecs,
} from '../file/compression.js';

const SERIAL_COOKIE_NO_RUN = 12346;
const SERIAL_COOKIE_RUN = 12347;
const BITMAP_CONTAINER_THRESHOLD = 4096;

type RoaringContainer =
  | { readonly kind: 'array'; readonly lows: Uint16Array; readonly max: number }
  | { readonly kind: 'bitmap'; readonly bytes: Uint8Array; readonly max: number }
  | { readonly kind: 'run'; readonly starts: Uint16Array; readonly ends: Uint16Array; readonly max: number };

export interface LanceDeletionVector {
  readonly cardinality: bigint;
  has(rowOffset: bigint): boolean;
  values(): Iterable<bigint>;
}

interface EncodedRoaringContainer {
  readonly key: number;
  readonly cardinality: number;
  readonly kind: 'array' | 'bitmap' | 'run';
  readonly bytes: Uint8Array;
}

const EMPTY_VECTOR: LanceDeletionVector = {
  cardinality: 0n,
  has: () => false,
  values: () => [],
};

function* containerValues(key: number, container: RoaringContainer): Iterable<bigint> {
  const prefix = BigInt(key) << 16n;
  if (container.kind === 'array') {
    for (const low of container.lows) yield prefix | BigInt(low);
    return;
  }
  if (container.kind === 'run') {
    for (let index = 0; index < container.starts.length; index += 1) {
      const start = container.starts[index] ?? 0;
      const end = container.ends[index] ?? -1;
      for (let low = start; low <= end; low += 1) yield prefix | BigInt(low);
    }
    return;
  }
  for (let byteIndex = 0; byteIndex < container.bytes.length; byteIndex += 1) {
    let byte = container.bytes[byteIndex] ?? 0;
    while (byte !== 0) {
      const bit = 31 - Math.clz32(byte & -byte);
      yield prefix | BigInt((byteIndex << 3) + bit);
      byte &= byte - 1;
    }
  }
}

function corrupt(message: string): never {
  throw new LanceError('CORRUPT_FILE', message);
}

function popcount(byte: number): number {
  let value = byte;
  value -= (value >>> 1) & 0x55;
  value = (value & 0x33) + ((value >>> 2) & 0x33);
  return (value + (value >>> 4)) & 0x0f;
}

function readU16(view: DataView, offset: number, label: string): number {
  if (offset + 2 > view.byteLength) corrupt(`Roaring bitmap ${label} extends past the input`);
  return view.getUint16(offset, true);
}

function readU32(view: DataView, offset: number, label: string): number {
  if (offset + 4 > view.byteLength) corrupt(`Roaring bitmap ${label} extends past the input`);
  return view.getUint32(offset, true);
}

function parseArrayContainer(
  view: DataView,
  offset: number,
  cardinality: number,
): { readonly container: RoaringContainer; readonly nextOffset: number } {
  const byteLength = cardinality * 2;
  if (offset + byteLength > view.byteLength) corrupt('Roaring array container extends past the input');
  const lows = new Uint16Array(cardinality);
  let previous = -1;
  for (let index = 0; index < cardinality; index += 1) {
    const low = view.getUint16(offset + index * 2, true);
    if (low <= previous) corrupt('Roaring array container values are not strictly increasing');
    lows[index] = low;
    previous = low;
  }
  return {
    container: { kind: 'array', lows, max: lows[cardinality - 1] ?? -1 },
    nextOffset: offset + byteLength,
  };
}

function parseBitmapContainer(
  view: DataView,
  offset: number,
  cardinality: number,
): { readonly container: RoaringContainer; readonly nextOffset: number } {
  const byteLength = 8192;
  if (offset + byteLength > view.byteLength) corrupt('Roaring bitmap container extends past the input');
  const bytes = new Uint8Array(
    view.buffer,
    view.byteOffset + offset,
    byteLength,
  );
  let actualCardinality = 0;
  let max = -1;
  for (let index = 0; index < bytes.length; index += 1) {
    const byte = bytes[index] ?? 0;
    actualCardinality += popcount(byte);
    if (byte !== 0) max = (index << 3) + (31 - Math.clz32(byte));
  }
  if (actualCardinality !== cardinality) {
    corrupt('Roaring bitmap container cardinality does not match its contents');
  }
  return {
    container: { kind: 'bitmap', bytes, max },
    nextOffset: offset + byteLength,
  };
}

function parseRunContainer(
  view: DataView,
  offset: number,
  cardinality: number,
): { readonly container: RoaringContainer; readonly nextOffset: number } {
  const runCount = readU16(view, offset, 'run count');
  let cursor = offset + 2;
  if (cursor + runCount * 4 > view.byteLength) corrupt('Roaring run container extends past the input');
  const starts = new Uint16Array(runCount);
  const ends = new Uint16Array(runCount);
  let actualCardinality = 0;
  let previousEnd = -1;
  for (let index = 0; index < runCount; index += 1) {
    const start = view.getUint16(cursor, true);
    const length = view.getUint16(cursor + 2, true);
    const end = start + length;
    if (end > 0xffff || start <= previousEnd) {
      corrupt('Roaring run container ranges overlap or exceed their container');
    }
    starts[index] = start;
    ends[index] = end;
    actualCardinality += length + 1;
    previousEnd = end;
    cursor += 4;
  }
  if (actualCardinality !== cardinality) {
    corrupt('Roaring run container cardinality does not match its contents');
  }
  return {
    container: { kind: 'run', starts, ends, max: ends[runCount - 1] ?? -1 },
    nextOffset: cursor,
  };
}

function containerHas(container: RoaringContainer, low: number): boolean {
  if (container.kind === 'array') {
    let start = 0;
    let end = container.lows.length - 1;
    while (start <= end) {
      const middle = (start + end) >>> 1;
      const value = container.lows[middle] ?? -1;
      if (value === low) return true;
      if (value < low) start = middle + 1;
      else end = middle - 1;
    }
    return false;
  }
  if (container.kind === 'bitmap') {
    const byte = container.bytes[low >>> 3] ?? 0;
    return (byte & (1 << (low & 7))) !== 0;
  }
  let start = 0;
  let end = container.starts.length - 1;
  while (start <= end) {
    const middle = (start + end) >>> 1;
    const rangeStart = container.starts[middle] ?? 0;
    const rangeEnd = container.ends[middle] ?? -1;
    if (low < rangeStart) end = middle - 1;
    else if (low > rangeEnd) start = middle + 1;
    else return true;
  }
  return false;
}

export function parseLanceRoaringBitmap(
  bytes: Uint8Array,
  physicalRows: bigint,
): LanceDeletionVector {
  if (bytes.byteLength < 4) corrupt('Roaring bitmap is too short');
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const cookie = readU32(view, 0, 'cookie');
  const hasRuns = (cookie & 0xffff) === SERIAL_COOKIE_RUN;
  if (!hasRuns && cookie !== SERIAL_COOKIE_NO_RUN) corrupt('Roaring bitmap has an unknown cookie');

  let containerCount: number;
  let cursor: number;
  if (hasRuns) {
    containerCount = (cookie >>> 16) + 1;
    cursor = 4;
  } else {
    containerCount = readU32(view, 4, 'container count');
    cursor = 8;
  }
  if (containerCount > 0x10000) corrupt('Roaring bitmap has too many containers');

  const runBitmapLength = hasRuns ? Math.ceil(containerCount / 8) : 0;
  if (cursor + runBitmapLength > bytes.byteLength) corrupt('Roaring run-container bitmap extends past the input');
  const runBitmap = bytes.subarray(cursor, cursor + runBitmapLength);
  if (hasRuns && containerCount % 8 !== 0 && runBitmapLength > 0) {
    const unusedMask = 0xff << (containerCount % 8);
    if (((runBitmap[runBitmapLength - 1] ?? 0) & unusedMask) !== 0) {
      corrupt('Roaring run-container bitmap has nonzero padding bits');
    }
  }
  cursor += runBitmapLength;

  const keys = new Uint16Array(containerCount);
  const cardinalities = new Uint32Array(containerCount);
  let previousKey = -1;
  for (let index = 0; index < containerCount; index += 1) {
    const key = readU16(view, cursor, 'container key');
    const cardinality = readU16(view, cursor + 2, 'container cardinality') + 1;
    if (key <= previousKey) corrupt('Roaring container keys are not strictly increasing');
    keys[index] = key;
    cardinalities[index] = cardinality;
    previousKey = key;
    cursor += 4;
  }

  const offsetsStart = cursor;
  const hasOffsets = !hasRuns || containerCount >= 4;
  if (hasOffsets) {
    for (let index = 0; index < containerCount; index += 1) {
      const offset = readU32(view, offsetsStart + index * 4, 'container offset');
      const expected = offsetsStart + containerCount * 4;
      if (offset < expected || offset >= bytes.byteLength) {
        corrupt('Roaring container offset is outside the payload');
      }
    }
    cursor += containerCount * 4;
  }

  const containers = new Map<number, RoaringContainer>();
  let cardinality = 0n;
  let expectedOffset = cursor;
  let maximumValue = -1n;
  for (let index = 0; index < containerCount; index += 1) {
    if (hasOffsets) {
      const storedOffset = readU32(view, offsetsStart + index * 4, 'container offset');
      if (storedOffset !== expectedOffset) corrupt('Roaring container offsets do not match the payload layout');
    }
    const key = keys[index] ?? 0;
    const itemCount = cardinalities[index] ?? 0;
    const isRun = hasRuns && ((runBitmap[index >>> 3] ?? 0) & (1 << (index & 7))) !== 0;
    const parsed = isRun
      ? parseRunContainer(view, expectedOffset, itemCount)
      : itemCount <= BITMAP_CONTAINER_THRESHOLD
        ? parseArrayContainer(view, expectedOffset, itemCount)
        : parseBitmapContainer(view, expectedOffset, itemCount);
    if (parsed.container.max < 0) corrupt('Roaring container is empty');
    containers.set(key, parsed.container);
    expectedOffset = parsed.nextOffset;
    cardinality += BigInt(itemCount);
    maximumValue = (BigInt(key) << 16n) | BigInt(parsed.container.max);
  }
  if (expectedOffset !== bytes.byteLength) corrupt('Roaring bitmap has trailing bytes');
  if (maximumValue >= physicalRows && cardinality > 0n) {
    corrupt('Roaring bitmap row offset exceeds fragment physical rows');
  }
  if (cardinality === 0n) return EMPTY_VECTOR;
  return {
    cardinality,
    has(rowOffset) {
      if (rowOffset < 0n || rowOffset > 0xffff_ffffn) return false;
      const key = Number(rowOffset >> 16n);
      const container = containers.get(key);
      return container === undefined ? false : containerHas(container, Number(rowOffset & 0xffffn));
    },
    values() {
      return (function* () {
        for (const [key, container] of containers) yield* containerValues(key, container);
      })();
    },
  };
}

export function parseLanceRoaringDeletionVector(
  bytes: Uint8Array,
  physicalRows: bigint,
): LanceDeletionVector {
  return parseLanceRoaringBitmap(bytes, physicalRows);
}

/** Builds a portable Roaring bitmap from sorted, non-overlapping half-open ranges. */
export class LanceRoaringDeletionVectorBuilder {
  private currentKey: number | undefined;
  private currentBitmap: Uint8Array | undefined;
  private currentCardinality = 0;
  private previousEnd = 0n;
  private readonly containers: EncodedRoaringContainer[] = [];
  private finished = false;

  addRange(start: bigint, end: bigint): void {
    if (this.finished) throw new LanceError('INVALID_ARGUMENT', 'Roaring bitmap builder is already finished');
    if (start < this.previousEnd || start < 0n || end <= start || end > 0x1_0000_0000n) {
      throw new LanceError('INVALID_ARGUMENT', 'Roaring bitmap ranges must be sorted uint32 intervals');
    }
    let cursor = start;
    while (cursor < end) {
      const key = Number(cursor >> 16n);
      if (key !== this.currentKey) {
        this.flushContainer();
        this.currentKey = key;
        this.currentBitmap = new Uint8Array(8192);
        this.currentCardinality = 0;
      }
      const containerStart = BigInt(key) << 16n;
      const containerEnd = containerStart + 0x1_0000n;
      const rangeEnd = end < containerEnd ? end : containerEnd;
      const startBit = Number(cursor - containerStart);
      const endBit = Number(rangeEnd - containerStart);
      const bitmap = this.currentBitmap!;
      const firstByte = startBit >>> 3;
      const lastByte = (endBit - 1) >>> 3;
      if (firstByte === lastByte) {
        const mask = (0xff << (startBit & 7)) & (0xff >>> (7 - ((endBit - 1) & 7)));
        bitmap[firstByte] = (bitmap[firstByte] ?? 0) | mask;
      } else {
        const firstMask = 0xff << (startBit & 7);
        bitmap[firstByte] = (bitmap[firstByte] ?? 0) | firstMask;
        if (lastByte > firstByte + 1) bitmap.fill(0xff, firstByte + 1, lastByte);
        const lastMask = 0xff >>> (7 - ((endBit - 1) & 7));
        bitmap[lastByte] = (bitmap[lastByte] ?? 0) | lastMask;
      }
      this.currentCardinality += endBit - startBit;
      cursor = rangeEnd;
    }
    this.previousEnd = end;
  }

  finish(maxBytes = Number.MAX_SAFE_INTEGER): Uint8Array {
    if (this.finished) throw new LanceError('INVALID_ARGUMENT', 'Roaring bitmap builder is already finished');
    this.finished = true;
    this.flushContainer();
    if (!Number.isSafeInteger(maxBytes) || maxBytes < 8) {
      throw new LanceError('INVALID_ARGUMENT', 'Roaring bitmap byte limit must be a safe integer of at least 8');
    }
    const containerCount = this.containers.length;
    if (containerCount === 0) {
      const empty = new Uint8Array(8);
      new DataView(empty.buffer).setUint32(0, SERIAL_COOKIE_NO_RUN, true);
      return empty;
    }
    const hasRuns = this.containers.some((container) => container.kind === 'run');
    const runBitmapLength = hasRuns ? Math.ceil(containerCount / 8) : 0;
    const descriptorStart = hasRuns ? 4 + runBitmapLength : 8;
    const offsetsStart = descriptorStart + containerCount * 4;
    const hasOffsets = !hasRuns || containerCount >= 4;
    const payloadStart = offsetsStart + (hasOffsets ? containerCount * 4 : 0);
    const payloadLength = this.containers.reduce((length, container) => length + container.bytes.byteLength, 0);
    const length = payloadStart + payloadLength;
    if (!Number.isSafeInteger(length) || length > maxBytes || length > 0xffff_ffff) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Roaring deletion bitmap exceeds the configured byte limit');
    }
    const bytes = new Uint8Array(length);
    const view = new DataView(bytes.buffer);
    if (hasRuns) {
      view.setUint32(0, (SERIAL_COOKIE_RUN | ((containerCount - 1) << 16)) >>> 0, true);
    } else {
      view.setUint32(0, SERIAL_COOKIE_NO_RUN, true);
      view.setUint32(4, containerCount, true);
    }
    let cursor = descriptorStart;
    let payloadOffset = payloadStart;
    for (let index = 0; index < containerCount; index += 1) {
      const container = this.containers[index]!;
      view.setUint16(cursor, container.key, true);
      view.setUint16(cursor + 2, container.cardinality - 1, true);
      if (container.kind === 'run') bytes[4 + (index >>> 3)] = (bytes[4 + (index >>> 3)] ?? 0) | (1 << (index & 7));
      if (hasOffsets) view.setUint32(offsetsStart + index * 4, payloadOffset, true);
      cursor += 4;
      payloadOffset += container.bytes.byteLength;
    }
    cursor = payloadStart;
    for (const container of this.containers) {
      bytes.set(container.bytes, cursor);
      cursor += container.bytes.byteLength;
    }
    return bytes;
  }

  private flushContainer(): void {
    const key = this.currentKey;
    const bitmap = this.currentBitmap;
    const cardinality = this.currentCardinality;
    if (key === undefined || bitmap === undefined || cardinality === 0) return;
    const runStarts: number[] = [];
    const runEnds: number[] = [];
    let runStart = -1;
    for (let byteIndex = 0; byteIndex < bitmap.length; byteIndex += 1) {
      const byte = bitmap[byteIndex] ?? 0;
      for (let bitIndex = 0; bitIndex < 8; bitIndex += 1) {
        const low = (byteIndex << 3) + bitIndex;
        if ((byte & (1 << bitIndex)) !== 0) {
          if (runStart < 0) runStart = low;
        } else if (runStart >= 0) {
          runStarts.push(runStart);
          runEnds.push(low - 1);
          runStart = -1;
        }
      }
    }
    if (runStart >= 0) {
      runStarts.push(runStart);
      runEnds.push(0xffff);
    }
    const runLength = 2 + runStarts.length * 4;
    const arrayLength = cardinality * 2;
    let kind: EncodedRoaringContainer['kind'];
    let bytes: Uint8Array;
    if (runLength <= 8192 && runLength < arrayLength) {
      kind = 'run';
      bytes = new Uint8Array(runLength);
      const view = new DataView(bytes.buffer);
      view.setUint16(0, runStarts.length, true);
      for (let index = 0; index < runStarts.length; index += 1) {
        view.setUint16(2 + index * 4, runStarts[index]!, true);
        view.setUint16(4 + index * 4, runEnds[index]! - runStarts[index]!, true);
      }
    } else if (arrayLength <= 8192) {
      kind = 'array';
      bytes = new Uint8Array(arrayLength);
      const view = new DataView(bytes.buffer);
      let offset = 0;
      for (let index = 0; index < runStarts.length; index += 1) {
        for (let low = runStarts[index]!; low <= runEnds[index]!; low += 1) {
          view.setUint16(offset, low, true);
          offset += 2;
        }
      }
    } else {
      kind = 'bitmap';
      bytes = bitmap;
    }
    this.containers.push({ key, cardinality, kind, bytes });
    this.currentKey = undefined;
    this.currentBitmap = undefined;
    this.currentCardinality = 0;
  }
}

/** Encode physical row offsets as a portable Roaring bitmap without run containers. */
export function writeLanceRoaringDeletionVector(
  rowOffsets: Iterable<bigint>,
  maxBytes = Number.MAX_SAFE_INTEGER,
): Uint8Array {
  if (!Number.isSafeInteger(maxBytes) || maxBytes < 8) {
    throw new LanceError('INVALID_ARGUMENT', 'Roaring bitmap byte limit must be a safe integer of at least 8');
  }
  const groups = new Map<number, Set<number>>();
  for (const rowOffset of rowOffsets) {
    if (rowOffset < 0n || rowOffset > 0xffff_ffffn) {
      throw new LanceError('INVALID_ARGUMENT', 'Roaring deletion row offsets must fit in uint32');
    }
    const value = Number(rowOffset);
    const key = value >>> 16;
    let lows = groups.get(key);
    if (lows === undefined) groups.set(key, (lows = new Set()));
    const low = value & 0xffff;
    lows.add(low);
  }

  const containers = [...groups.entries()]
    .map(([key, lows]) => [key, [...lows].sort((left, right) => left - right)] as const)
    .sort(([left], [right]) => left - right);
  let payloadLength = 8 + containers.length * 8;
  for (const [, lows] of containers) {
    payloadLength += lows.length <= BITMAP_CONTAINER_THRESHOLD ? lows.length * 2 : 8192;
  }
  if (payloadLength > maxBytes) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Roaring deletion bitmap exceeds the configured byte limit');
  }
  const bytes = new Uint8Array(payloadLength);
  const view = new DataView(bytes.buffer);
  view.setUint32(0, SERIAL_COOKIE_NO_RUN, true);
  view.setUint32(4, containers.length, true);
  let descriptorOffset = 8;
  let containerIndex = 0;
  let payloadOffset = 8 + containers.length * 8;
  for (const [key, lows] of containers) {
    view.setUint16(descriptorOffset, key, true);
    view.setUint16(descriptorOffset + 2, lows.length - 1, true);
    view.setUint32(8 + containers.length * 4 + containerIndex * 4, payloadOffset, true);
    descriptorOffset += 4;
    containerIndex += 1;
    if (lows.length <= BITMAP_CONTAINER_THRESHOLD) {
      for (const low of lows) {
        view.setUint16(payloadOffset, low, true);
        payloadOffset += 2;
      }
      continue;
    }
    const bitmapEnd = payloadOffset + 8192;
    for (const low of lows) {
      const byteIndex = payloadOffset + (low >>> 3);
      bytes[byteIndex] = (bytes[byteIndex] ?? 0) | (1 << (low & 7));
    }
    payloadOffset = bitmapEnd;
  }
  return bytes;
}

function* arrowDeletionBatches(bytes: Uint8Array, reader: RecordBatchReader) {
  const readBatches = function* (messages: MessageReader, single: boolean) {
    for (let message = messages.readMessage(); message !== null; message = messages.readMessage()) {
      if (message.isSchema() && !single) continue;
      if (!message.isRecordBatch()) corrupt('Arrow deletion file must contain record batches');
      yield { header: message.header(), body: messages.readMessageBody(message.bodyLength) };
      if (single) return;
    }
  };
  if (!reader.isFile()) {
    yield* readBatches(new MessageReader(bytes), false);
    return;
  }
  const footer = reader.footer;
  if (footer === null || footer.numDictionaries !== 0) corrupt('Arrow deletion file has invalid dictionaries');
  for (const block of footer.recordBatches()) {
    const end = block.offset + block.metaDataLength + block.bodyLength;
    if (!Number.isSafeInteger(block.offset) || !Number.isSafeInteger(end) ||
        block.offset < 0 || end > bytes.byteLength || end < block.offset) {
      corrupt('Arrow deletion batch extends past the file');
    }
    const batches = readBatches(new MessageReader(bytes.subarray(block.offset, end)), true);
    const batch = batches.next();
    if (batch.done) corrupt('Arrow deletion file has a missing record batch');
    yield batch.value;
  }
}

async function arrowDeletionBuffer(
  body: Uint8Array,
  region: { readonly offset: number; readonly length: number },
  compression: CompressionType | undefined,
  requiredLength: number,
  codecs: LanceCompressionCodecs | undefined,
  maxOutputLength: number,
): Promise<Uint8Array> {
  if (!Number.isSafeInteger(region.offset) || !Number.isSafeInteger(region.length) ||
      region.offset < 0 || region.length < 0 || region.offset + region.length > body.byteLength) {
    corrupt('Arrow deletion buffer extends past its batch');
  }
  if (region.length === 0 && requiredLength === 0) return new Uint8Array(0);
  let data = body.subarray(region.offset, region.offset + region.length);
  if (compression !== undefined) {
    if (data.byteLength < 8) corrupt('Arrow deletion buffer is missing its compression prefix');
    const length = new DataView(data.buffer, data.byteOffset, data.byteLength).getBigInt64(0, true);
    data = data.subarray(8);
    if (length !== -1n) {
      if (length < BigInt(requiredLength)) corrupt('Arrow deletion buffer is shorter than its values');
      if (length > BigInt(maxOutputLength)) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Arrow deletion buffer exceeds the decompression limit');
      }
      const expected = Number(length);
      if (compression === CompressionType.ZSTD) {
        data = await decompressLanceBuffer(codecs, 'zstd', data, expected, maxOutputLength);
      } else if (compression === CompressionType.LZ4_FRAME) {
        const decode = codecs?.lz4Frame;
        if (decode === undefined) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'An LZ4 frame decompressor must be supplied to read this Arrow file');
        }
        data = await runLanceDecompressor('lz4 frame', () => decode(data.slice(), expected, maxOutputLength));
        if (!(data instanceof Uint8Array) || data.byteLength !== expected) {
          throw new LanceError('CORRUPT_FILE', 'LZ4 frame decompressor returned an unexpected length');
        }
      } else {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Arrow deletion buffer uses an unsupported compression type');
      }
    }
  }
  if (data.byteLength < requiredLength) corrupt('Arrow deletion buffer is shorter than its values');
  return data.subarray(0, requiredLength);
}

export async function parseLanceArrowDeletionVector(
  bytes: Uint8Array,
  physicalRows: bigint,
  codecs?: LanceCompressionCodecs,
  maxOutputLength = DEFAULT_MAX_DECOMPRESSED_BUFFER_BYTES,
): Promise<LanceDeletionVector> {
  if (!Number.isSafeInteger(maxOutputLength) || maxOutputLength < 1) {
    throw new LanceError('INVALID_ARGUMENT', 'Maximum decompressed buffer size must be a positive safe integer');
  }
  try {
    const reader = RecordBatchReader.from(bytes).open();
    if (reader.schema.fields.length !== 1) corrupt('Arrow deletion file must contain one column');
    const type = reader.schema.fields[0]!.type;
    if (!(type instanceof Int) || type.bitWidth !== 32) {
      corrupt('Arrow deletion file column must be UInt32 or legacy nonnegative Int32');
    }
    const rows = new Set<number>();
    for (const { header, body } of arrowDeletionBatches(bytes, reader)) {
      const node = header.nodes[0];
      const validity = header.buffers[0];
      const values = header.buffers[1];
      if (header.nodes.length !== 1 || header.buffers.length !== 2 || node === undefined ||
          validity === undefined || values === undefined || !Number.isSafeInteger(header.length) ||
          header.length < 0 || node.length !== header.length || node.nullCount !== 0) {
        corrupt('Arrow deletion batch has invalid values or null offsets');
      }
      if (header.compression !== null && header.compression.method !== 0) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Arrow deletion file uses an unsupported compression method');
      }
      const byteLength = header.length * 4;
      if (!Number.isSafeInteger(byteLength) || byteLength > maxOutputLength) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Arrow deletion buffer exceeds the decompression limit');
      }
      const compression = header.compression?.type;
      if (validity.length !== 0) {
        const bitmap = await arrowDeletionBuffer(body, validity, compression, Math.ceil(header.length / 8), codecs, maxOutputLength);
        for (let index = 0; index < header.length; index += 1) {
          if ((bitmap[index >>> 3]! & (1 << (index & 7))) === 0) corrupt('Arrow deletion file cannot contain null offsets');
        }
      }
      const data = await arrowDeletionBuffer(body, values, compression, byteLength, codecs, maxOutputLength);
      const view = new DataView(data.buffer, data.byteOffset, data.byteLength);
      for (let index = 0; index < header.length; index += 1) {
        const rowOffset = type.isSigned ? view.getInt32(index * 4, true) : view.getUint32(index * 4, true);
        if (rowOffset < 0 || BigInt(rowOffset) >= physicalRows) {
          corrupt('Arrow deletion file contains an invalid row offset');
        }
        rows.add(rowOffset);
      }
    }
    return {
      cardinality: BigInt(rows.size),
      has(rowOffset) {
        return rowOffset >= 0n && rowOffset <= BigInt(Number.MAX_SAFE_INTEGER) && rows.has(Number(rowOffset));
      },
      values() {
        return (function* () {
          for (const rowOffset of rows) yield BigInt(rowOffset);
        })();
      },
    };
  } catch (error) {
    if (error instanceof LanceError) throw error;
    throw new LanceError('CORRUPT_FILE', 'Arrow deletion file could not be decoded', { cause: error });
  }
}
