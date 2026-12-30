import { LanceError } from '../../../errors.js';
import type { FsstEncoder } from '../../fsst.js';
import { concatBytes, encodeProtoBytes, encodeProtoUint } from '../../../protobuf/writer.js';
import { compressLanceBuffer, type LanceCompressionEncoders } from '../../compression.js';
import { variableOffsetBits } from '../../primitive-reader.js';
import { fsstCompressiveEncoding } from '../page-layout.js';
import { fullZipRowIndexWidth } from '../full-zip/variable.js';
import type { PlanarGeneralCompressionSettings } from './options.js';
import { planarGeneralCompressionEncoding } from '../tensor/compression.js';

export function makePlanarVariableBuffers(
  values: readonly (Uint8Array | null)[],
  logicalType: string,
  controlWordBytes: number,
  fsst?: FsstEncoder,
  generalCompression?: PlanarGeneralCompressionSettings,
  compressionEncoders?: LanceCompressionEncoders,
): readonly [Uint8Array, Uint8Array] {
  const offsetBits = variableOffsetBits(logicalType);
  const prefixBytes = offsetBits / 8;
  const maxValueBytes = offsetBits === 32 ? 0x7fff_ffffn : 0x7fff_ffff_ffff_ffffn;
  if (fsst !== undefined && generalCompression !== undefined) {
    throw new LanceError('INTERNAL_ERROR', 'Planar variable values cannot combine FSST and General in one frame');
  }
  const storedValues = values.map((value) => value === null
    ? null
    : fsst !== undefined
      ? fsst.encode(value)
      : generalCompression !== undefined
        ? compressLanceBuffer(
          compressionEncoders,
          generalCompression.scheme,
          value,
          generalCompression.level,
        )
        : value);
  let dataLength = 0;
  let totalValueBytes = 0n;
  for (let index = 0; index < storedValues.length; index += 1) {
    const value = storedValues[index]!;
    if (value === null) {
      dataLength += controlWordBytes;
    } else {
      const original = values[index]!;
      if (original === null) {
        throw new LanceError('INTERNAL_ERROR', 'Planar compressed value does not match its input row');
      }
      if (offsetBits === 32 && original.byteLength > 0x7fff_ffff) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Variable-width value exceeds the 32-bit Arrow offset limit');
      }
      totalValueBytes += BigInt(original.byteLength);
      if (totalValueBytes > maxValueBytes) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Variable-width values exceed the Arrow offset limit');
      }
      dataLength += controlWordBytes + prefixBytes + value.byteLength;
    }
    if (!Number.isSafeInteger(dataLength) || dataLength > 0xffff_ffff) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Lance 2.3 variable-width page exceeds the in-memory writer limit');
    }
  }

  const data = new Uint8Array(dataLength);
  const dataView = new DataView(data.buffer);
  const rowOffsets = new Array<number>(values.length + 1);
  let dataOffset = 0;
  rowOffsets[0] = 0;
  for (let row = 0; row < values.length; row += 1) {
    const value = storedValues[row]!;
    if (controlWordBytes === 1) dataView.setUint8(dataOffset, value === null ? 1 : 0);
    else if (controlWordBytes === 2) dataView.setUint16(dataOffset, value === null ? 1 : 0, true);
    else if (controlWordBytes === 4) dataView.setUint32(dataOffset, value === null ? 1 : 0, true);
    dataOffset += controlWordBytes;
    if (value !== null) {
      if (offsetBits === 32) dataView.setUint32(dataOffset, value.byteLength, true);
      else dataView.setBigUint64(dataOffset, BigInt(value.byteLength), true);
      dataOffset += prefixBytes;
      data.set(value, dataOffset);
      dataOffset += value.byteLength;
    }
    rowOffsets[row + 1] = dataOffset;
  }

  const indexWidth = fullZipRowIndexWidth(dataLength);
  const indexLength = rowOffsets.length * indexWidth;
  if (!Number.isSafeInteger(indexLength) || indexLength > 0xffff_ffff) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Lance 2.3 variable-width byte index exceeds the in-memory writer limit');
  }
  const index = new Uint8Array(indexLength);
  const indexView = new DataView(index.buffer);
  for (let entry = 0; entry < rowOffsets.length; entry += 1) {
    const offset = rowOffsets[entry]!;
    const byteOffset = entry * indexWidth;
    if (indexWidth === 1) indexView.setUint8(byteOffset, offset);
    else if (indexWidth === 2) indexView.setUint16(byteOffset, offset, true);
    else if (indexWidth === 4) indexView.setUint32(byteOffset, offset, true);
    else indexView.setBigUint64(byteOffset, BigInt(offset), true);
  }
  return [data, index];
}

export function planarVariableConstantFits(
  logicalType: string,
  numItems: number,
  value: Uint8Array,
): boolean {
  const maxOffset = variableOffsetBits(logicalType) === 32
    ? 0x7fff_ffffn
    : 0x7fff_ffff_ffff_ffffn;
  return BigInt(numItems) * BigInt(value.byteLength) <= maxOffset;
}

export function planarVariableValuesFit(
  logicalType: string,
  values: readonly Uint8Array[],
): boolean {
  const maxOffset = variableOffsetBits(logicalType) === 32
    ? 0x7fff_ffffn
    : 0x7fff_ffff_ffff_ffffn;
  let total = 0n;
  for (const value of values) {
    total += BigInt(value.byteLength);
    if (total > maxOffset) return false;
  }
  return true;
}

export function planarVariableZippedDescriptor(
  numItems: number,
  logicalType: string,
  definitionBits = 0,
  fsst?: FsstEncoder,
  generalCompression?: PlanarGeneralCompressionSettings,
  dense = false,
): Uint8Array {
  const offsetBits = variableOffsetBits(logicalType);
  const offsets = encodeProtoUint(1, BigInt(offsetBits));
  const variable = encodeProtoBytes(2, encodeProtoBytes(1, encodeProtoBytes(1, offsets)));
  if (fsst !== undefined && generalCompression !== undefined) {
    throw new LanceError('INTERNAL_ERROR', 'Planar variable values cannot combine FSST and General in one frame');
  }
  const valueCompression = generalCompression !== undefined
    ? planarGeneralCompressionEncoding(generalCompression.scheme, variable)
    : fsst === undefined
      ? variable
      : fsstCompressiveEncoding(fsst, variable);
  const compression = valueCompression;
  const levels = planarZipLevels(definitionBits, dense);
  const zipped = concatBytes([
    encodeProtoBytes(1, compression),
    ...levels,
    encodeProtoUint(4, BigInt(offsetBits)),
    encodeProtoUint(5, BigInt(numItems)),
    encodeProtoUint(6, BigInt(numItems)),
  ]);
  return zipped;
}

export function planarVariableZippedValuePlane(
  numItems: number,
  logicalType: string,
  definitionBits = 0,
  fsst?: FsstEncoder,
  generalCompression?: PlanarGeneralCompressionSettings,
  dense = false,
): Uint8Array {
  return encodeProtoBytes(2, planarVariableZippedDescriptor(
    numItems,
    logicalType,
    definitionBits,
    fsst,
    generalCompression,
    dense,
  ));
}

export function planarZipLevels(definitionBits: number, dense: boolean): Uint8Array[] {
  if (!dense) return [];
  return [encodeProtoBytes(2, definitionBits === 0
    ? new Uint8Array(0)
    : encodeProtoUint(2, BigInt(definitionBits)))];
}

export function planarFixedLengthVariableByteLength(
  logicalType: string,
  values: readonly Uint8Array[],
): number | undefined {
  if ((logicalType !== 'string' && logicalType !== 'large_string' &&
      logicalType !== 'binary' && logicalType !== 'large_binary') ||
    values.length === 0 || values[0]!.byteLength === 0 ||
    !values.every((value) => value.byteLength === values[0]!.byteLength) ||
    !planarVariableValuesFit(logicalType, values)) {
    return undefined;
  }
  const byteLength = values[0]!.byteLength;
  const bitsPerValue = BigInt(byteLength) * 8n;
  if (!Number.isSafeInteger(byteLength) || bitsPerValue > 0xffff_ffffn) return undefined;
  return byteLength;
}

function planarFixedLengthVariableEncoding(
  logicalType: string,
  itemByteLength: number,
): Uint8Array {
  const offsets = encodeProtoBytes(14, concatBytes([
    encodeProtoUint(1, BigInt(variableOffsetBits(logicalType))),
    encodeProtoUint(2, 0n),
    encodeProtoUint(3, BigInt(itemByteLength)),
  ]));
  const variable = encodeProtoBytes(1, offsets);
  return encodeProtoBytes(2, variable);
}

function planarFixedLengthVariableZippedDescriptor(
  numItems: number,
  logicalType: string,
  itemByteLength: number,
  definitionBits = 0,
  dense = false,
): Uint8Array {
  const variable = planarFixedLengthVariableEncoding(logicalType, itemByteLength);
  const compression = variable;
  const levels = planarZipLevels(definitionBits, dense);
  return concatBytes([
    encodeProtoBytes(1, compression),
    ...levels,
    encodeProtoUint(3, BigInt(itemByteLength) * 8n),
    encodeProtoUint(5, BigInt(numItems)),
    encodeProtoUint(6, BigInt(numItems)),
  ]);
}

function planarFixedLengthVariableGeneralZippedDescriptor(
  numItems: number,
  logicalType: string,
  itemByteLength: number,
  generalCompression: PlanarGeneralCompressionSettings,
  definitionBits = 0,
  dense = false,
): Uint8Array {
  const variable = planarFixedLengthVariableEncoding(logicalType, itemByteLength);
  const compression = encodeProtoBytes(1, planarGeneralCompressionEncoding(
    generalCompression.scheme,
    variable,
  ));
  const levels = planarZipLevels(definitionBits, dense);
  return concatBytes([
    encodeProtoBytes(1, compression),
    ...levels,
    encodeProtoUint(4, BigInt(variableOffsetBits(logicalType))),
    encodeProtoUint(5, BigInt(numItems)),
    encodeProtoUint(6, BigInt(numItems)),
  ]);
}

export function planarFixedLengthVariableZippedValuePlane(
  numItems: number,
  logicalType: string,
  itemByteLength: number,
  definitionBits = 0,
  dense = false,
): Uint8Array {
  return encodeProtoBytes(2, planarFixedLengthVariableZippedDescriptor(
    numItems,
    logicalType,
    itemByteLength,
    definitionBits,
    dense,
  ));
}

export function planarFixedLengthVariableGeneralZippedValuePlane(
  numItems: number,
  logicalType: string,
  itemByteLength: number,
  generalCompression: PlanarGeneralCompressionSettings,
  definitionBits = 0,
  dense = false,
): Uint8Array {
  return encodeProtoBytes(2, planarFixedLengthVariableGeneralZippedDescriptor(
    numItems,
    logicalType,
    itemByteLength,
    generalCompression,
    definitionBits,
    dense,
  ));
}
