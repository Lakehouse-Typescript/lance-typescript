import { LanceError } from '../../errors.js';
import { parseLanceDecimalType } from '../decimal.js';
import { encodeFloat16 } from '../float16.js';
import { primitiveByteWidth, type LancePrimitiveValue } from '../primitive-reader.js';

export function integerValue(value: LancePrimitiveValue, label: string): bigint {
  if (typeof value === 'bigint') return value;
  if (typeof value === 'number' && Number.isSafeInteger(value)) return BigInt(value);
  throw new LanceError('INVALID_ARGUMENT', `${label} must be a bigint or a safe integer number`);
}

function setSigned(view: DataView, offset: number, width: number, value: bigint, label: string): void {
  const bits = BigInt(width * 8);
  const minimum = -(1n << (bits - 1n));
  const maximum = (1n << (bits - 1n)) - 1n;
  if (value < minimum || value > maximum) {
    throw new LanceError('INVALID_ARGUMENT', `${label} is outside its signed integer range`);
  }
  if (width === 1) view.setInt8(offset, Number(value));
  else if (width === 2) view.setInt16(offset, Number(value), true);
  else if (width === 4) view.setInt32(offset, Number(value), true);
  else if (width === 8) view.setBigInt64(offset, value, true);
}

function setUnsigned(view: DataView, offset: number, width: number, value: bigint, label: string): void {
  const maximum = (1n << BigInt(width * 8)) - 1n;
  if (value < 0n || value > maximum) {
    throw new LanceError('INVALID_ARGUMENT', `${label} is outside its unsigned integer range`);
  }
  if (width === 1) view.setUint8(offset, Number(value));
  else if (width === 2) view.setUint16(offset, Number(value), true);
  else if (width === 4) view.setUint32(offset, Number(value), true);
  else if (width === 8) view.setBigUint64(offset, value, true);
}

function littleEndianBigInt(value: bigint, width: number): Uint8Array {
  const bytes = new Uint8Array(width);
  let remaining = BigInt.asUintN(width * 8, value);
  for (let index = 0; index < width; index += 1) {
    bytes[index] = Number(remaining & 0xffn);
    remaining >>= 8n;
  }
  return bytes;
}

export function encodeScalar(value: LancePrimitiveValue, logicalType: string): Uint8Array {
  const width = primitiveByteWidth(logicalType);
  const bytes = new Uint8Array(width);
  const view = new DataView(bytes.buffer);
  if (logicalType === 'bool') {
    if (typeof value !== 'boolean') throw new LanceError('INVALID_ARGUMENT', 'Boolean fields require boolean values');
    bytes[0] = value ? 1 : 0;
    return bytes;
  }
  if (logicalType === 'int8' || logicalType === 'int16' || logicalType === 'int32' ||
      logicalType === 'date32:day' || logicalType === 'time32:s' || logicalType === 'time32:ms') {
    setSigned(view, 0, width, integerValue(value, logicalType), logicalType);
    return bytes;
  }
  if (logicalType === 'uint8' || logicalType === 'uint16' || logicalType === 'uint32' || logicalType === 'uint64') {
    setUnsigned(view, 0, width, integerValue(value, logicalType), logicalType);
    return bytes;
  }
  if (logicalType === 'int64' || logicalType === 'date64:ms' || logicalType.startsWith('timestamp:') ||
      logicalType.startsWith('duration:') || logicalType === 'time64:us' || logicalType === 'time64:ns') {
    setSigned(view, 0, width, integerValue(value, logicalType), logicalType);
    return bytes;
  }
  if (logicalType === 'halffloat' || logicalType === 'float' || logicalType === 'double') {
    if (typeof value !== 'number') throw new LanceError('INVALID_ARGUMENT', `${logicalType} fields require number values`);
    if (logicalType === 'halffloat') view.setUint16(0, encodeFloat16(value), true);
    else if (logicalType === 'float') view.setFloat32(0, value, true);
    else view.setFloat64(0, value, true);
    return bytes;
  }
  if (logicalType.startsWith('decimal:')) {
    if (typeof value !== 'bigint') throw new LanceError('INVALID_ARGUMENT', 'Decimal fields require bigint unscaled values');
    const decimal = parseLanceDecimalType(logicalType, 'INVALID_ARGUMENT')!;
    const precisionLimit = 10n ** BigInt(decimal.precision);
    if (value <= -precisionLimit || value >= precisionLimit) {
      throw new LanceError('INVALID_ARGUMENT', `${logicalType} value exceeds its declared precision`);
    }
    const bits = BigInt(width * 8);
    const minimum = -(1n << (bits - 1n));
    const maximum = (1n << (bits - 1n)) - 1n;
    if (value < minimum || value > maximum) {
      throw new LanceError('INVALID_ARGUMENT', `${logicalType} value is outside its signed integer range`);
    }
    return littleEndianBigInt(value, width);
  }
  if (logicalType === 'lance.bfloat16' || logicalType.startsWith('fixed_size_binary:')) {
    if (!(value instanceof Uint8Array) || value.byteLength !== width) {
      throw new LanceError('INVALID_ARGUMENT', `${logicalType} fields require a Uint8Array of ${width} bytes`);
    }
    return value.slice();
  }
  throw new LanceError('UNSUPPORTED_FEATURE', `Primitive type ${logicalType} is not supported`);
}

export function encodeVariableScalar(value: LancePrimitiveValue, logicalType: string): Uint8Array {
  if (logicalType === 'string' || logicalType === 'large_string') {
    if (typeof value !== 'string') {
      throw new LanceError('INVALID_ARGUMENT', `${logicalType} fields require string values`);
    }
    return new TextEncoder().encode(value);
  }
  if (logicalType === 'binary' || logicalType === 'large_binary' || logicalType === 'json') {
    if (!(value instanceof Uint8Array)) {
      throw new LanceError('INVALID_ARGUMENT', `${logicalType} fields require Uint8Array values`);
    }
    return value.slice();
  }
  throw new LanceError('UNSUPPORTED_FEATURE', `Variable-width type ${logicalType} is not supported`);
}
