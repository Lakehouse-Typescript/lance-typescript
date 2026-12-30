import { LanceError } from '../../../errors.js';
import type { LanceFileReader } from '../../reader.js';
import { asBytes, asInteger, readProtoFields } from '../../../protobuf/wire.js';
import { parseLanceBufferCompression, type LanceBufferCompression } from '../../compression.js';
import { decodeScalar, primitiveBitWidth } from '../scalar.js';
import type { LancePrimitiveValue } from '../types.js';
import { decodePlanarChunkedInlineBitpacked } from '../planar/bitpacking.js';

export function parseMiniBlockInlineBitpackingLayout(
  valueEncoding: Uint8Array,
  label: string,
  expectedBits: number,
): LanceBufferCompression | undefined {
  let bitsPerValue: bigint | undefined;
  let valuesCompression: Uint8Array | undefined;
  for (const field of readProtoFields(valueEncoding)) {
    if (field.number === 1) bitsPerValue = asInteger(field, `${label} bit width`);
    else if (field.number === 2) valuesCompression = asBytes(field, `${label} value compression`);
  }
  if (bitsPerValue !== BigInt(expectedBits)) {
    throw new LanceError('CORRUPT_FILE', `${label} bit width does not match the value type`);
  }
  return valuesCompression === undefined
    ? undefined
    : parseLanceBufferCompression(valuesCompression, `${label} values`);
}

export function decodeFastLanesUIntBlock(
  bytes: Uint8Array,
  packedBits: number,
  valuesToRead: number,
  valueBits: 8 | 16 | 32 | 64,
  output: number[],
  outputStart: number,
): void {
  if (packedBits === 0) {
    for (let index = 0; index < valuesToRead; index += 1) output[outputStart + index] = 0;
    return;
  }
  const lanes = 1024 / valueBits;
  const wordBytes = valueBits / 8;
  const byteLength = packedBits * 128;
  if (bytes.byteLength !== byteLength) {
    throw new LanceError('CORRUPT_FILE', 'InlineBitpacking block length does not match its packed width');
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const order = [0, 4, 2, 6, 1, 5, 3, 7] as const;
  if (valueBits === 64 && packedBits <= 32) {
    const mask = 2 ** packedBits - 1;
    for (let row = 0; row < 64; row += 1) {
      const bitOffset = row * packedBits;
      const wordIndex = Math.floor(bitOffset / 64);
      const shift = bitOffset % 64;
      const half = Math.floor(shift / 32);
      const halfShift = shift % 32;
      const rowOffset = order[Math.floor(row / 8)]! * 16 + (row % 8) * 128;
      for (let lane = 0; lane < lanes; lane += 1) {
        const index = rowOffset + lane;
        if (index >= valuesToRead) continue;
        const offset = (wordIndex * lanes + lane) * 8 + half * 4;
        let value = view.getUint32(offset, true) >>> halfShift;
        if (halfShift + packedBits > 32) {
          const next = half === 0 ? offset + 4 : ((wordIndex + 1) * lanes + lane) * 8;
          value |= view.getUint32(next, true) << (32 - halfShift);
        }
        output[outputStart + index] = (value & mask) >>> 0;
      }
    }
    return;
  }
  if (valueBits <= 32) {
    const mask = 2 ** packedBits - 1;
    const readWord = valueBits === 8
      ? (offset: number) => view.getUint8(offset)
      : valueBits === 16
        ? (offset: number) => view.getUint16(offset, true)
        : (offset: number) => view.getUint32(offset, true);
    for (let row = 0; row < valueBits; row += 1) {
      const bitOffset = row * packedBits;
      const wordIndex = Math.floor(bitOffset / valueBits);
      const shift = bitOffset % valueBits;
      const rowOffset = order[Math.floor(row / 8)]! * 16 + (row % 8) * 128;
      for (let lane = 0; lane < lanes; lane += 1) {
        const index = rowOffset + lane;
        if (index >= valuesToRead) continue;
        const offset = (wordIndex * lanes + lane) * wordBytes;
        let value = readWord(offset) >>> shift;
        if (shift + packedBits > valueBits) {
          value |= readWord(((wordIndex + 1) * lanes + lane) * wordBytes) << (valueBits - shift);
        }
        output[outputStart + index] = (value & mask) >>> 0;
      }
    }
    return;
  }
  const mask = (1n << BigInt(packedBits)) - 1n;
  for (let row = 0; row < valueBits; row += 1) {
    for (let lane = 0; lane < lanes; lane += 1) {
      const index = order[Math.floor(row / 8)]! * 16 + (row % 8) * 128 + lane;
      if (index >= valuesToRead) continue;
      const bitOffset = row * packedBits;
      const wordIndex = Math.floor(bitOffset / valueBits);
      const offsetInWord = bitOffset % valueBits;
      const wordOffset = (wordIndex * lanes + lane) * wordBytes;
      const readWord = (offset: number): bigint => {
        if (valueBits === 8) return BigInt(view.getUint8(offset));
        if (valueBits === 16) return BigInt(view.getUint16(offset, true));
        if (valueBits === 32) return BigInt(view.getUint32(offset, true));
        return view.getBigUint64(offset, true);
      };
      let value = readWord(wordOffset) >> BigInt(offsetInWord);
      if (offsetInWord + packedBits > valueBits) {
        const nextWordOffset = ((wordIndex + 1) * lanes + lane) * wordBytes;
        value |= readWord(nextWordOffset) << BigInt(valueBits - offsetInWord);
      }
      const decoded = value & mask;
      if (decoded > BigInt(Number.MAX_SAFE_INTEGER)) {
        throw new LanceError('CORRUPT_FILE', 'InlineBitpacking value exceeds the supported integer range');
      }
      output[outputStart + index] = Number(decoded);
    }
  }
}

export async function decodeMiniBlockInlineUIntValues(
  reader: LanceFileReader,
  encoded: Uint8Array,
  count: number,
  inlineBufferCompression: LanceBufferCompression | undefined,
  valueBits: 8 | 16 | 32 | 64,
): Promise<readonly number[]> {
  let bytes = encoded;
  if (inlineBufferCompression !== undefined) {
    bytes = await reader.decompressBuffer(inlineBufferCompression, bytes);
  }
  const output = new Array<number>(count);
  let cursor = 0;
  const headerBytes = valueBits / 8;
  for (let offset = 0; offset < count; offset += 1024) {
    if (cursor + headerBytes > bytes.byteLength) {
      throw new LanceError('CORRUPT_FILE', 'InlineBitpacking dictionary index header is truncated');
    }
    const header = new DataView(bytes.buffer, bytes.byteOffset + cursor, headerBytes);
    const packedBits = valueBits === 8
      ? header.getUint8(0)
      : valueBits === 16
        ? header.getUint16(0, true)
        : valueBits === 32
          ? header.getUint32(0, true)
          : Number(header.getBigUint64(0, true));
    cursor += headerBytes;
    if (packedBits > valueBits) {
      throw new LanceError(
        'CORRUPT_FILE',
        `InlineBitpacking dictionary index width ${packedBits} exceeds its ${valueBits}-bit integer type`,
      );
    }
    const packedBytes = packedBits * 128;
    if (cursor + packedBytes > bytes.byteLength) {
      throw new LanceError('CORRUPT_FILE', 'InlineBitpacking dictionary index block is truncated');
    }
    decodeFastLanesUIntBlock(
      bytes.subarray(cursor, cursor + packedBytes),
      packedBits,
      Math.min(1024, count - offset),
      valueBits,
      output,
      offset,
    );
    cursor += packedBytes;
  }
  if (cursor !== bytes.byteLength) {
    throw new LanceError('CORRUPT_FILE', 'InlineBitpacking buffer has trailing bytes');
  }
  return output;
}

export async function decodeMiniBlockInlineValues(
  reader: LanceFileReader,
  encoded: Uint8Array,
  numValues: bigint,
  logicalType: string,
  valueEncoding: Uint8Array,
): Promise<readonly LancePrimitiveValue[]> {
  const bits = primitiveBitWidth(logicalType);
  if (![8, 16, 32, 64, 128].includes(bits) || (bits === 128 && reader.version.minor < 3)) {
    throw new LanceError('UNSUPPORTED_FEATURE', `InlineBitpacking is not supported for ${logicalType} values`);
  }
  if (numValues > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'InlineBitpacking value count is too large for this runtime');
  }
  const width = bits as 8 | 16 | 32 | 64 | 128;
  const compression = parseMiniBlockInlineBitpackingLayout(valueEncoding, 'Mini-block value', width);
  if ((width === 8 || width === 16 || width === 32) &&
      (logicalType === 'int8' || logicalType === 'int16' || logicalType === 'int32' ||
       logicalType === 'uint8' || logicalType === 'uint16' || logicalType === 'uint32' ||
       logicalType === 'date32:day' || logicalType === 'time32:s' || logicalType === 'time32:ms')) {
    const values = await decodeMiniBlockInlineUIntValues(reader, encoded, Number(numValues), compression, width);
    const shift = 32 - width;
    return logicalType.startsWith('uint') ? values : values.map((value) => (value << shift) >> shift);
  }
  const data = compression === undefined ? encoded : await reader.decompressBuffer(compression, encoded);
  if (width === 64 && (logicalType === 'int64' || logicalType === 'uint64' || logicalType === 'date64:ms' ||
      logicalType.startsWith('timestamp:') || logicalType.startsWith('duration:') ||
      logicalType === 'time64:us' || logicalType === 'time64:ns')) {
    const view = new DataView(data.buffer, data.byteOffset, data.byteLength);
    let cursor = 0;
    let small = true;
    for (let start = 0; start < Number(numValues); start += 1024) {
      if (cursor + 8 > data.byteLength) throw new LanceError('CORRUPT_FILE', 'InlineBitpacking header is truncated');
      const packedBits = view.getBigUint64(cursor, true);
      if (packedBits > 64n) throw new LanceError('CORRUPT_FILE', 'InlineBitpacking width exceeds the scalar width');
      if (packedBits > 32n) {
        small = false;
        break;
      }
      cursor += 8 + Number(packedBits) * 128;
      if (cursor > data.byteLength) throw new LanceError('CORRUPT_FILE', 'InlineBitpacking block is truncated');
    }
    if (small) {
      if (cursor !== data.byteLength) throw new LanceError('CORRUPT_FILE', 'InlineBitpacking buffer has trailing bytes');
      const values = await decodeMiniBlockInlineUIntValues(reader, data, Number(numValues), undefined, 64);
      return values.map(BigInt);
    }
  }
  const bytes = decodePlanarChunkedInlineBitpacked(data, Number(numValues), width);
  return Array.from({ length: Number(numValues) }, (_, index) => decodeScalar(bytes, index * (width / 8), logicalType));
}
