import { LanceError } from '../../errors.js';
import { parseLanceDecimalType } from '../decimal.js';
import type { LancePrimitiveValue } from './types.js';

export const utf8Decoder = new TextDecoder('utf-8', { fatal: true, ignoreBOM: true });

export function isVariableWidthType(logicalType: string): boolean {
  return logicalType === 'string' || logicalType === 'large_string' ||
    logicalType === 'binary' || logicalType === 'large_binary' || logicalType === 'json';
}

function primitiveDictionaryTypes(logicalType: string): { readonly valueType: string; readonly indexType: string } {
  const match = /^dict:(.+):(int8|int16|int32|int64|uint8|uint16|uint32|uint64):(?:true|false)$/u.exec(logicalType);
  if (match?.[1] === undefined || match[2] === undefined) {
    throw new LanceError('UNSUPPORTED_FEATURE', `Dictionary type ${logicalType} is not supported`);
  }
  return { valueType: match[1], indexType: match[2] };
}

export function primitiveValueType(logicalType: string): string {
  return logicalType.startsWith('dict:')
    ? primitiveDictionaryTypes(logicalType).valueType
    : logicalType;
}

export function primitiveDictionaryIndexType(logicalType: string): string {
  return logicalType.startsWith('dict:')
    ? primitiveDictionaryTypes(logicalType).indexType
    : 'uint32';
}

export function variableOffsetBits(logicalType: string): 32 | 64 {
  if (logicalType === 'string' || logicalType === 'binary') return 32;
  if (logicalType === 'large_string' || logicalType === 'large_binary' || logicalType === 'json') return 64;
  throw new LanceError('UNSUPPORTED_FEATURE', `Variable-width type ${logicalType} is not supported`);
}

export function primitiveByteWidth(logicalType: string): number {
  if (logicalType === 'bool' || logicalType === 'int8' || logicalType === 'uint8') return 1;
  if (logicalType === 'int16' || logicalType === 'uint16' || logicalType === 'halffloat' ||
      logicalType === 'lance.bfloat16') return 2;
  if (
    logicalType === 'int32' || logicalType === 'uint32' ||
    logicalType === 'float' || logicalType === 'date32:day' ||
    logicalType === 'time32:s' || logicalType === 'time32:ms'
  ) return 4;
  if (
    logicalType === 'int64' || logicalType === 'uint64' ||
    logicalType === 'double' || logicalType === 'date64:ms' ||
    logicalType.startsWith('timestamp:') || logicalType.startsWith('duration:') ||
    logicalType === 'time64:us' || logicalType === 'time64:ns'
  ) return 8;
  const decimal = parseLanceDecimalType(logicalType);
  if (decimal !== undefined) return decimal.bitWidth / 8;
  const fixedBinary = /^fixed_size_binary:(\d+)$/u.exec(logicalType);
  if (fixedBinary?.[1] !== undefined) {
    const width = Number(fixedBinary[1]);
    if (Number.isSafeInteger(width) && width > 0) return width;
  }
  throw new LanceError('UNSUPPORTED_FEATURE', `Primitive type ${logicalType} is not supported`);
}

export function primitiveBitWidth(logicalType: string): number {
  return logicalType === 'bool' ? 1 : primitiveByteWidth(logicalType) * 8;
}

const scalarViews = new WeakMap<Uint8Array, DataView>();
export const littleEndian = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1;

function scalarView(bytes: Uint8Array): DataView {
  let view = scalarViews.get(bytes);
  if (!view || view.byteLength !== bytes.byteLength) {
    view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    scalarViews.set(bytes, view);
  }
  return view;
}

function float16(bytes: Uint8Array, offset: number): number {
  const bits = scalarView(bytes).getUint16(offset, true);
  const sign = (bits & 0x8000) === 0 ? 1 : -1;
  const exponent = (bits >> 10) & 0x1f;
  const fraction = bits & 0x03ff;
  if (exponent === 0) return sign * 2 ** -14 * (fraction / 1024);
  if (exponent === 0x1f) return fraction === 0 ? sign * Infinity : Number.NaN;
  return sign * 2 ** (exponent - 15) * (1 + fraction / 1024);
}

export function littleEndianInteger(bytes: Uint8Array, offset: number, width: number): bigint {
  let value = 0n;
  for (let index = width - 1; index >= 0; index -= 1) {
    value = (value << 8n) | BigInt(bytes[offset + index]!);
  }
  return value;
}

export function decodeScalar(bytes: Uint8Array, offset: number, logicalType: string): LancePrimitiveValue {
  const width = primitiveByteWidth(logicalType);
  if (offset < 0 || offset + width > bytes.byteLength) {
    throw new LanceError('CORRUPT_FILE', 'Encoded value extends past the page buffer');
  }
  if (logicalType === 'bool') {
    const value = bytes[offset];
    if (value !== 0 && value !== 1) throw new LanceError('CORRUPT_FILE', 'Invalid boolean value');
    return value === 1;
  }
  if (logicalType === 'int8') return scalarView(bytes).getInt8(offset);
  if (logicalType === 'uint8') return bytes[offset]!;
  if (logicalType === 'int16') return scalarView(bytes).getInt16(offset, true);
  if (logicalType === 'uint16') return scalarView(bytes).getUint16(offset, true);
  if (logicalType === 'halffloat') return float16(bytes, offset);
  if (logicalType === 'int32' || logicalType === 'date32:day' || logicalType === 'time32:s' || logicalType === 'time32:ms') {
    return scalarView(bytes).getInt32(offset, true);
  }
  if (logicalType === 'uint32') return scalarView(bytes).getUint32(offset, true);
  if (logicalType === 'float') return scalarView(bytes).getFloat32(offset, true);
  if (logicalType === 'int64' || logicalType === 'date64:ms' || logicalType.startsWith('timestamp:') || logicalType.startsWith('duration:') || logicalType === 'time64:us' || logicalType === 'time64:ns') {
    return scalarView(bytes).getBigInt64(offset, true);
  }
  if (logicalType === 'uint64') {
    return scalarView(bytes).getBigUint64(offset, true);
  }
  if (logicalType === 'double') return scalarView(bytes).getFloat64(offset, true);
  if (logicalType.startsWith('decimal:')) {
    const widthBits = width * 8;
    const value = littleEndianInteger(bytes, offset, width);
    return (bytes[offset + width - 1]! & 0x80) === 0
      ? value
      : value - (1n << BigInt(widthBits));
  }
  return bytes.slice(offset, offset + width);
}

export function decodeVariableValues(
  bytes: Uint8Array,
  numValues: bigint,
  logicalType: string,
  offsetBits: 32 | 64,
): readonly (string | Uint8Array)[] {
  if (numValues > BigInt(Number.MAX_SAFE_INTEGER - 1)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Variable-width mini-block has too many values for this runtime');
  }
  const count = Number(numValues);
  const offsetWidth = offsetBits / 8;
  const offsetCount = count + 1;
  const tableBytes = offsetCount * offsetWidth;
  if (!Number.isSafeInteger(tableBytes) || tableBytes > bytes.byteLength) {
    throw new LanceError('CORRUPT_FILE', 'Variable-width mini-block offset table is truncated');
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const offsets = new Array<number>(offsetCount);
  for (let index = 0; index < offsetCount; index += 1) {
    let value: number;
    if (offsetBits === 32) {
      value = view.getInt32(index * 4, true);
      if (value < 0) throw new LanceError('CORRUPT_FILE', 'Variable-width mini-block has a negative offset');
    } else {
      const wide = view.getBigInt64(index * 8, true);
      if (wide < 0n) throw new LanceError('CORRUPT_FILE', 'Variable-width mini-block has a negative offset');
      if (wide > BigInt(Number.MAX_SAFE_INTEGER)) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Variable-width mini-block offset is too large for this runtime');
      }
      value = Number(wide);
    }
    if (value > bytes.byteLength || (index === 0 && value !== tableBytes)) {
      throw new LanceError('CORRUPT_FILE', 'Variable-width mini-block offsets do not match the chunk buffer');
    }
    if (index > 0 && value < offsets[index - 1]!) {
      throw new LanceError('CORRUPT_FILE', 'Variable-width mini-block offsets are not monotonic');
    }
    offsets[index] = value;
  }
  const payloadEnd = offsets[offsetCount - 1]!;
  if (bytes.byteLength - payloadEnd >= 8) {
    throw new LanceError('CORRUPT_FILE', 'Variable-width mini-block has excessive trailing padding');
  }
  const decoder = logicalType === 'string' || logicalType === 'large_string'
    ? utf8Decoder
    : undefined;
  const values: (string | Uint8Array)[] = [];
  for (let index = 0; index < count; index += 1) {
    const valueBytes = bytes.subarray(offsets[index]!, offsets[index + 1]!);
    if (decoder === undefined) {
      values.push(valueBytes.slice());
    } else {
      try {
        values.push(decoder.decode(valueBytes));
      } catch (error) {
        throw new LanceError('CORRUPT_FILE', 'String mini-block contains invalid UTF-8', { cause: error });
      }
    }
  }
  return values;
}
