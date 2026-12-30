import { LanceError } from '../../../errors.js';
import type { LanceFileReader } from '../../reader.js';
import { asBytes, readProtoFields } from '../../../protobuf/wire.js';
import {
  decodeScalar, isVariableWidthType, primitiveByteWidth, utf8Decoder, variableOffsetBits,
} from '../scalar.js';
import type { LancePackedStructField, LancePrimitiveValue } from '../types.js';
import { planarEncodingVariant } from './encoding.js';
import { validatePlanarVariableScalarEncoding } from './variable.js';
import type { VariablePackedStructFieldEncoding } from '../full-zip/layout.js';
import { decodeVariablePackedField } from '../full-zip/variable-field.js';
import { decodeFullZipOffsets } from '../full-zip/offsets.js';

export function decodePlanarScalar(bytes: Uint8Array, logicalType: string): LancePrimitiveValue {
  if (bytes.byteLength !== primitiveByteWidth(logicalType)) {
    throw new LanceError('CORRUPT_FILE', 'Planar scalar width does not match the primitive field type');
  }
  return logicalType === 'bool' ? bytes[0] !== 0 : decodeScalar(bytes, 0, logicalType);
}

export function decodePlanarPerValueConstantScalar(
  compression: Uint8Array,
  logicalType: string,
  numItems: bigint,
): LancePrimitiveValue {
  const variant = planarEncodingVariant(compression, 'planar per-value Constant encoding');
  if (variant.number !== 3) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Planar zero-width scalar values must use Constant encoding');
  }
  let scalar: Uint8Array | undefined;
  for (const field of readProtoFields(variant.value)) {
    if (field.number === 1) scalar = asBytes(field, 'planar per-value Constant scalar');
  }
  if (scalar === undefined) {
    throw new LanceError('CORRUPT_FILE', 'Planar per-value Constant has no scalar value');
  }
  if (!isVariableWidthType(logicalType)) return decodePlanarScalar(scalar, logicalType);

  const totalLength = numItems * BigInt(scalar.byteLength);
  const maxOffset = variableOffsetBits(logicalType) === 32
    ? 0x7fff_ffffn
    : 0x7fff_ffff_ffff_ffffn;
  if (totalLength > maxOffset) {
    throw new LanceError('CORRUPT_FILE', 'Planar per-value Constant exceeds the Arrow offset limit');
  }
  if (logicalType === 'binary' || logicalType === 'large_binary' || logicalType === 'json') return scalar.slice();
  try {
    return utf8Decoder.decode(scalar);
  } catch (error) {
    throw new LanceError('CORRUPT_FILE', 'Planar per-value Constant string contains invalid UTF-8', { cause: error });
  }
}

export async function decodePlanarVariableItems(
  reader: LanceFileReader,
  logicalType: string,
  compression: Uint8Array,
  bitsPerOffset: 32 | 64,
  numItems: bigint,
  valueBuffers: readonly Uint8Array[],
): Promise<readonly LancePrimitiveValue[]> {
  if (numItems > BigInt(Number.MAX_SAFE_INTEGER - 1)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Planar variable item count is too large for this runtime');
  }
  if (bitsPerOffset !== variableOffsetBits(logicalType) || valueBuffers.length !== 2) {
    throw new LanceError('CORRUPT_FILE', 'Planar variable items need a matching byte width, data buffer, and offset index');
  }
  validatePlanarVariableScalarEncoding(compression, logicalType);
  const payload = valueBuffers[0]!;
  const offsets = decodeFullZipOffsets(valueBuffers[1]!, numItems, payload.byteLength);
  const prefixBytes = bitsPerOffset / 8;
  const field: LancePackedStructField = { name: 'value', logicalType, nullable: false };
  const descriptor: VariablePackedStructFieldEncoding = {
    kind: 'variable',
    bits: bitsPerOffset,
    valueEncoding: compression,
  };
  const view = new DataView(payload.buffer, payload.byteOffset, payload.byteLength);
  const values: LancePrimitiveValue[] = [];
  let totalValueBytes = 0n;
  for (let index = 0; index < Number(numItems); index += 1) {
    const start = Number(offsets[index]!);
    const end = Number(offsets[index + 1]!);
    if (end - start < prefixBytes) {
      throw new LanceError('CORRUPT_FILE', 'Planar variable frame is shorter than its length prefix');
    }
    const valueLength = bitsPerOffset === 32
      ? BigInt(view.getUint32(start, true))
      : view.getBigUint64(start, true);
    const valueStart = start + prefixBytes;
    if (valueLength > BigInt(Number.MAX_SAFE_INTEGER) ||
      valueLength !== BigInt(end - valueStart)) {
      throw new LanceError('CORRUPT_FILE', 'Planar variable frame length does not match its byte index');
    }
    const value = await decodeVariablePackedField(
      reader,
      field,
      descriptor,
      payload.subarray(valueStart, end),
    ) as LancePrimitiveValue;
    totalValueBytes += BigInt(typeof value === 'string'
      ? new TextEncoder().encode(value).byteLength
      : (value as Uint8Array).byteLength);
    if (totalValueBytes > (bitsPerOffset === 32 ? 0x7fff_ffffn : 0x7fff_ffff_ffff_ffffn)) {
      throw new LanceError('CORRUPT_FILE', 'Planar variable items exceed the Arrow offset limit');
    }
    values.push(value);
  }
  return values;
}
