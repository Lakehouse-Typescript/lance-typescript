import { LanceError } from '../../../errors.js';
import type { LanceFileReader } from '../../reader.js';
import { asInteger, readProtoFields } from '../../../protobuf/wire.js';
import { decodeScalar, isVariableWidthType, primitiveBitWidth, primitiveByteWidth } from '../scalar.js';
import type { LanceFixedSizeListValue, LancePrimitiveValue } from '../types.js';
import type { PlanarZippedCompressionLayout } from './layout.js';
import { planarEncodingVariant } from './encoding.js';
import { decodePlanarFixedLengthVariableScalar, planarRangeVariableByteLength } from './variable.js';
import { decodePlanarAxisDeltaZippedRow, decodePlanarFixedSizeListZippedRow } from './zipped-lists.js';
import { decodeFullZipOffsets } from '../full-zip/offsets.js';

export function decodePlanarZippedFixedRow(
  frame: Uint8Array,
  logicalType: string,
  compression: PlanarZippedCompressionLayout,
  allowInlineBitpacking = false,
): LanceFixedSizeListValue {
  if (compression.axisDelta !== undefined) {
    return decodePlanarAxisDeltaZippedRow(frame, logicalType, compression);
  }
  return decodePlanarFixedSizeListZippedRow(
    frame,
    logicalType,
    compression.fixedSizeListLayers,
    compression.leafCompression,
    allowInlineBitpacking,
  );
}

export async function decodePlanarGeneralZippedFrame(
  reader: LanceFileReader,
  frame: Uint8Array,
  logicalType: string,
  compression: PlanarZippedCompressionLayout,
): Promise<LancePrimitiveValue | LanceFixedSizeListValue> {
  let decoded = frame;
  for (const scheme of compression.generalCompressions) {
    decoded = await reader.decompressBuffer(scheme, decoded);
  }
  if (compression.fixedSizeListLayers.length > 0) {
    return decodePlanarZippedFixedRow(decoded, logicalType, compression, true);
  }
  if (isVariableWidthType(logicalType)) {
    const itemByteLength = planarRangeVariableByteLength(compression.leafCompression, logicalType);
    if (decoded.byteLength !== itemByteLength) {
      throw new LanceError('CORRUPT_FILE', 'Planar General Zipped Range frame does not match its fixed width');
    }
    return decodePlanarFixedLengthVariableScalar(decoded, logicalType);
  }

  const variant = planarEncodingVariant(compression.leafCompression, 'planar General Zipped scalar leaf');
  if (variant.number !== 1) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Planar General Zipped scalar values must wrap Flat encoding');
  }
  let bits: bigint | undefined;
  let hasDataCompression = false;
  for (const field of readProtoFields(variant.value)) {
    if (field.number === 1) bits = asInteger(field, 'planar General Zipped Flat width');
    else if (field.number === 2) hasDataCompression = true;
  }
  const expectedBits = logicalType === 'bool' ? 8 : primitiveBitWidth(logicalType);
  const expectedBytes = primitiveByteWidth(logicalType);
  if (bits !== BigInt(expectedBits) || hasDataCompression || decoded.byteLength !== expectedBytes) {
    throw new LanceError('CORRUPT_FILE', 'Planar General Zipped Flat frame does not match its scalar type');
  }
  return logicalType === 'bool' ? decoded[0] !== 0 : decodeScalar(decoded, 0, logicalType);
}

export async function decodePlanarGeneralZippedItems(
  reader: LanceFileReader,
  logicalType: string,
  compression: PlanarZippedCompressionLayout,
  bitsPerOffset: 32 | 64,
  numItems: bigint,
  valueBuffers: readonly Uint8Array[],
): Promise<readonly (LancePrimitiveValue | LanceFixedSizeListValue)[]> {
  if (bitsPerOffset !== 32 && bitsPerOffset !== 64) {
    throw new LanceError('CORRUPT_FILE', 'Planar General Zipped offset width must be 32 or 64 bits');
  }
  if (numItems > BigInt(Number.MAX_SAFE_INTEGER) || valueBuffers.length !== 2) {
    throw new LanceError('CORRUPT_FILE', 'Planar General Zipped values need data and row-offset buffers');
  }
  const payload = valueBuffers[0]!;
  const offsets = decodeFullZipOffsets(valueBuffers[1]!, numItems, payload.byteLength);
  const prefixBytes = bitsPerOffset / 8;
  const view = new DataView(payload.buffer, payload.byteOffset, payload.byteLength);
  const values: Array<LancePrimitiveValue | LanceFixedSizeListValue> = [];
  let totalVariableBytes = 0n;
  for (let index = 0; index < Number(numItems); index += 1) {
    const start = Number(offsets[index]!);
    const end = Number(offsets[index + 1]!);
    if (end - start < prefixBytes) {
      throw new LanceError('CORRUPT_FILE', 'Planar General Zipped frame is shorter than its length prefix');
    }
    const frameLength = bitsPerOffset === 32
      ? BigInt(view.getUint32(start, true))
      : view.getBigUint64(start, true);
    const frameStart = start + prefixBytes;
    if (frameLength > BigInt(Number.MAX_SAFE_INTEGER) || frameLength !== BigInt(end - frameStart)) {
      throw new LanceError('CORRUPT_FILE', 'Planar General Zipped frame length does not match its row offset');
    }
    const value = await decodePlanarGeneralZippedFrame(
      reader,
      payload.subarray(frameStart, end),
      logicalType,
      compression,
    );
    if (isVariableWidthType(logicalType)) {
      totalVariableBytes += BigInt(typeof value === 'string'
        ? new TextEncoder().encode(value).byteLength
        : (value as Uint8Array).byteLength);
      const maxOffset = bitsPerOffset === 32 ? 0x7fff_ffffn : 0x7fff_ffff_ffff_ffffn;
      if (totalVariableBytes > maxOffset) {
        throw new LanceError('CORRUPT_FILE', 'Planar General Zipped values exceed the Arrow offset limit');
      }
    }
    values.push(value);
  }
  return values;
}
