import { LanceError } from '../../../errors.js';
import type { FsstEncoder } from '../../fsst.js';
import { concatBytes, encodeProtoBytes, encodeProtoUint } from '../../../protobuf/writer.js';
import { primitiveByteWidth, variableOffsetBits } from '../../primitive-reader.js';
import { MAX_MINI_BLOCK_BYTES, PAGE_LAYOUT_TYPE, fsstCompressiveEncoding } from '../page-layout.js';
import { makeConstantPage } from '../constant-page.js';

export function fullZipRowIndexWidth(dataLength: number): 1 | 2 | 4 | 8 {
  if (dataLength <= 0xff) return 1;
  if (dataLength <= 0xffff) return 2;
  if (dataLength <= 0xffff_ffff) return 4;
  return 8;
}

export function needsWideFixedBinaryFullZip(logicalType: string): boolean {
  return logicalType.startsWith('fixed_size_binary:') &&
    primitiveByteWidth(logicalType) >= MAX_MINI_BLOCK_BYTES / 2 - 16;
}

export function makeFixedBinaryFullZipPage(
  values: readonly (Uint8Array | null)[],
  byteWidth: number,
  definitionLevels?: readonly number[],
  structuralLayers?: readonly number[],
): ReturnType<typeof makeConstantPage> {
  const definitions = definitionLevels ?? values.map((value) => value === null ? 1 : 0);
  const layers = structuralLayers ?? [definitions.some((level) => level > 0) ? 3 : 1];
  if (definitions.length !== values.length || layers.some((layer) => layer !== 1 && layer !== 3)) {
    throw new LanceError('INTERNAL_ERROR', 'Fixed-size binary definitions do not match their values');
  }
  const maxDefinition = layers.filter((layer) => layer === 3).length;
  const definitionBits = maxDefinition === 0 ? 0 : Math.ceil(Math.log2(maxDefinition + 1));
  const controlBytes = definitionBits === 0 ? 0 : definitionBits <= 8 ? 1 : definitionBits <= 16 ? 2 : 4;
  const rowWidth = byteWidth + controlBytes;
  const bufferLength = rowWidth * values.length;
  if (!Number.isSafeInteger(bufferLength) || bufferLength > 0xffff_ffff || byteWidth * 8 > 0xffff_ffff) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'FullZip fixed-size binary page exceeds the stable format limit');
  }
  const data = new Uint8Array(bufferLength);
  const view = new DataView(data.buffer);
  for (let row = 0; row < values.length; row += 1) {
    const definition = definitions[row]!;
    if (!Number.isInteger(definition) || definition < 0 || definition > maxDefinition) {
      throw new LanceError('INTERNAL_ERROR', 'Fixed-size binary definition is outside its structural layers');
    }
    const offset = row * rowWidth;
    if (controlBytes === 1) view.setUint8(offset, definition);
    else if (controlBytes === 2) view.setUint16(offset, definition, true);
    else if (controlBytes === 4) view.setUint32(offset, definition, true);
    if (definition === 0) {
      const value = values[row];
      if (value === null || value === undefined || value.byteLength !== byteWidth) {
        throw new LanceError('INTERNAL_ERROR', 'FullZip fixed-size binary value does not match its width');
      }
      data.set(value, offset + controlBytes);
    }
  }
  const flat = encodeProtoBytes(1, encodeProtoUint(1, BigInt(byteWidth * 8)));
  const layout = concatBytes([
    ...(definitionBits === 0 ? [] : [encodeProtoUint(2, BigInt(definitionBits))]),
    encodeProtoUint(3, BigInt(byteWidth * 8)),
    encodeProtoUint(5, BigInt(values.length)),
    encodeProtoUint(6, BigInt(values.length)),
    encodeProtoBytes(7, flat),
    ...layers.map((layer) => encodeProtoUint(8, BigInt(layer))),
  ]);
  return { numRows: BigInt(values.length), priority: 0n, typeUrl: PAGE_LAYOUT_TYPE,
    encoding: encodeProtoBytes(3, layout), buffers: [data] };
}

export function makeVariableFullZipPage(
  values: readonly (Uint8Array | null)[],
  logicalType: string,
  definitionLevels?: readonly number[],
  structuralLayers?: readonly number[],
  fsst?: FsstEncoder,
): ReturnType<typeof makeConstantPage> {
  if (values.length > 0xffff_ffff) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'FullZip page row count exceeds the stable format limit');
  }
  const offsetBits = variableOffsetBits(logicalType);
  const prefixBytes = offsetBits / 8;
  const hasDefinition = definitionLevels === undefined
    ? values.some((value) => value === null)
    : definitionLevels.some((level) => level > 0);
  if (definitionLevels !== undefined && definitionLevels.length !== values.length) {
    throw new LanceError('INTERNAL_ERROR', 'FullZip definition count does not match its values');
  }
  const storedValues = fsst === undefined
    ? values
    : values.map((value) => value === null ? null : fsst.encode(value));
  const rowDefinitions = definitionLevels ?? values.map((value) => value === null ? 1 : 0);
  const maxDefinition = rowDefinitions.reduce((maximum, level) => Math.max(maximum, level), 0);
  const definitionBits = maxDefinition === 0 ? 0 : Math.ceil(Math.log2(maxDefinition + 1));
  const controlWordBytes = definitionBits === 0 ? 0 : definitionBits <= 8 ? 1 : definitionBits <= 16 ? 2 : 4;
  let dataLength = 0;
  for (let row = 0; row < values.length; row += 1) {
    const value = storedValues[row]!;
    const definition = rowDefinitions[row]!;
    if (!Number.isInteger(definition) || definition < 0 || definition > 0xffff) {
      throw new LanceError('INTERNAL_ERROR', 'FullZip definition level is outside the supported range');
    }
    if (definition > 0) {
      dataLength += controlWordBytes;
    } else {
      if (value === null || value === undefined) {
        throw new LanceError('INTERNAL_ERROR', 'FullZip valid rows cannot have null values');
      }
      if (offsetBits === 32 && value.byteLength > 0xffff_ffff) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Variable-width value exceeds the 32-bit FullZip limit');
      }
      dataLength += controlWordBytes + prefixBytes + value.byteLength;
    }
    if (!Number.isSafeInteger(dataLength) || dataLength > 0xffff_ffff) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'FullZip variable-width page exceeds the stable file size limit');
    }
  }

  const data = new Uint8Array(dataLength);
  const dataView = new DataView(data.buffer);
  const rowOffsets: number[] = [0];
  let dataOffset = 0;
  for (let row = 0; row < values.length; row += 1) {
    const value = storedValues[row]!;
    const definition = rowDefinitions[row]!;
    if (controlWordBytes === 1) dataView.setUint8(dataOffset, definition);
    else if (controlWordBytes === 2) dataView.setUint16(dataOffset, definition, true);
    else if (controlWordBytes === 4) dataView.setUint32(dataOffset, definition, true);
    dataOffset += controlWordBytes;
    if (definition === 0) {
      if (value === null || value === undefined) {
        throw new LanceError('INTERNAL_ERROR', 'FullZip valid rows cannot have null values');
      }
      if (offsetBits === 32) dataView.setUint32(dataOffset, value.byteLength, true);
      else dataView.setBigUint64(dataOffset, BigInt(value.byteLength), true);
      dataOffset += prefixBytes;
      data.set(value, dataOffset);
      dataOffset += value.byteLength;
    }
    rowOffsets.push(dataOffset);
  }

  const rowIndexWidth = fullZipRowIndexWidth(dataLength);
  const rowIndexLength = rowOffsets.length * rowIndexWidth;
  if (!Number.isSafeInteger(rowIndexLength) || rowIndexLength > 0xffff_ffff) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'FullZip row index exceeds the stable file size limit');
  }
  const rowIndex = new Uint8Array(rowIndexLength);
  const rowIndexView = new DataView(rowIndex.buffer);
  for (let index = 0; index < rowOffsets.length; index += 1) {
    const offset = rowOffsets[index]!;
    const byteOffset = index * rowIndexWidth;
    if (rowIndexWidth === 1) rowIndexView.setUint8(byteOffset, offset);
    else if (rowIndexWidth === 2) rowIndexView.setUint16(byteOffset, offset, true);
    else if (rowIndexWidth === 4) rowIndexView.setUint32(byteOffset, offset, true);
    else rowIndexView.setBigUint64(byteOffset, BigInt(offset), true);
  }

  const offsetFlat = encodeProtoUint(1, BigInt(offsetBits));
  const variable = encodeProtoBytes(1, encodeProtoBytes(1, offsetFlat));
  const valueCompression = fsst === undefined
    ? encodeProtoBytes(2, variable)
    : fsstCompressiveEncoding(fsst, encodeProtoBytes(2, variable));
  const fullZip = concatBytes([
    ...(definitionBits > 0 ? [encodeProtoUint(2, BigInt(definitionBits))] : []),
    encodeProtoUint(4, BigInt(offsetBits)),
    encodeProtoUint(5, BigInt(values.length)),
    encodeProtoUint(6, BigInt(values.length)),
    encodeProtoBytes(7, valueCompression),
    ...(structuralLayers === undefined
      ? hasDefinition ? [encodeProtoUint(8, 3n)] : []
      : structuralLayers.map((layer) => encodeProtoUint(8, BigInt(layer)))),
  ]);
  return {
    numRows: BigInt(values.length),
    priority: 0n,
    typeUrl: PAGE_LAYOUT_TYPE,
    encoding: encodeProtoBytes(3, fullZip),
    buffers: [data, rowIndex],
  };
}
