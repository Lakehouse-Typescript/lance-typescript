import { LanceError } from '../../../errors.js';
import type { LanceFileReader } from '../../reader.js';
import { asBytes, readProtoFields } from '../../../protobuf/wire.js';
import { parseLanceBufferCompression, type LanceBufferCompression } from '../../compression.js';
import { decodeScalar, primitiveByteWidth, utf8Decoder } from '../scalar.js';
import type { LancePrimitiveValue } from '../types.js';

export function oneCompressiveVariant(bytes: Uint8Array, label: string, maxVariant = 13) {
  const variants = readProtoFields(bytes).filter((field) => field.number >= 1 && field.number <= maxVariant);
  if (variants.length !== 1) {
    throw new LanceError('CORRUPT_FILE', `${label} must contain exactly one encoding variant`);
  }
  return variants[0]!;
}

export function generalBlockChild(bytes: Uint8Array): {
  readonly compression: LanceBufferCompression;
  readonly values: Uint8Array;
} {
  let compression: Uint8Array | undefined;
  let values: Uint8Array | undefined;
  for (const field of readProtoFields(bytes)) {
    if (field.number === 1) compression = asBytes(field, 'General block compression');
    else if (field.number === 3) values = asBytes(field, 'General block values');
  }
  if (compression === undefined || values === undefined) {
    throw new LanceError('CORRUPT_FILE', 'General dictionary encoding is incomplete');
  }
  return {
    compression: parseLanceBufferCompression(compression, 'General dictionary encoding'),
    values,
  };
}

export async function unwrapGeneralDictionaryBlock(
  reader: LanceFileReader,
  encoding: Uint8Array,
  bytes: Uint8Array | undefined,
): Promise<{ readonly encoding: Uint8Array; readonly bytes: Uint8Array | undefined }> {
  let inner = encoding;
  let decoded = bytes;
  for (let depth = 0; depth < 64; depth += 1) {
    const variant = oneCompressiveVariant(inner, 'Mini-block dictionary encoding', 20);
    if (variant.number !== 10) return { encoding: inner, bytes: decoded };
    const wrapped = generalBlockChild(asBytes(variant, 'General dictionary encoding'));
    if (decoded === undefined) {
      throw new LanceError('CORRUPT_FILE', 'General dictionary encoding has no data buffer');
    }
    decoded = await reader.decompressBuffer(wrapped.compression, decoded);
    inner = wrapped.values;
  }
  throw new LanceError('CORRUPT_FILE', 'Mini-block dictionary encoding is too deeply nested');
}

export function decodeDictionaryScalar(
  bytes: Uint8Array,
  logicalType: string,
): LancePrimitiveValue {
  if (logicalType === 'null') return null;
  if (logicalType === 'string' || logicalType === 'large_string') {
    try {
      return utf8Decoder.decode(bytes);
    } catch (error) {
      throw new LanceError('CORRUPT_FILE', 'Dictionary string contains invalid UTF-8', { cause: error });
    }
  }
  if (logicalType === 'binary' || logicalType === 'large_binary' || logicalType === 'json') return bytes.slice();
  if (bytes.byteLength !== primitiveByteWidth(logicalType)) {
    throw new LanceError('CORRUPT_FILE', 'Dictionary scalar width does not match the field type');
  }
  return decodeScalar(bytes, 0, logicalType);
}

export function dictionaryIndexAsNumber(value: LancePrimitiveValue): number {
  if (typeof value === 'bigint') {
    if (value < 0n || value > BigInt(Number.MAX_SAFE_INTEGER)) {
      throw new LanceError('CORRUPT_FILE', 'Mini-block dictionary index is outside the supported range');
    }
    return Number(value);
  }
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < 0) {
    throw new LanceError('CORRUPT_FILE', 'Mini-block dictionary index is invalid');
  }
  return value;
}
