import { LanceError } from '../../../errors.js';
import { concatBytes, encodeProtoBytes, encodeProtoUint } from '../../../protobuf/writer.js';
import type { LanceFieldDescriptor } from '../../descriptor.js';
import {
  compressLanceBuffer, type LanceBufferCompression, type LanceCompressionEncoders,
} from '../../compression.js';
import { primitiveBitWidth, primitiveByteWidth } from '../../primitive-reader.js';
import { PAGE_LAYOUT_TYPE } from '../page-layout.js';
import { isNullType } from '../fields.js';
import { encodeScalar } from '../scalar.js';
import { makeConstantPage } from '../constant-page.js';
import { encodedMiniBlockPageSize } from '../mini-block/variable-dictionary.js';
import { fullZipRowIndexWidth } from './variable.js';
import {
  type StableFixedSizeListValues, sliceBitmap, stableFixedSizeListCompression,
} from '../fixed-size-list.js';
import { planarGeneralCompressionSettings } from '../planar/options.js';
import { planarGeneralCompressionEncoding } from '../tensor/compression.js';

function makeFullZipGeneralFixedSizeListPage(
  rows: readonly Uint8Array[],
  valueCompression: Uint8Array,
  scheme: LanceBufferCompression,
): ReturnType<typeof makeConstantPage> {
  const prefixBytes = 4;
  const rowOffsets: number[] = [0];
  let dataLength = 0;
  for (const row of rows) {
    dataLength += prefixBytes + row.byteLength;
    if (!Number.isSafeInteger(dataLength) || dataLength > 0xffff_ffff) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'FullZip General FixedSizeList data exceeds the stable file size limit');
    }
    rowOffsets.push(dataLength);
  }
  const data = new Uint8Array(dataLength);
  const dataView = new DataView(data.buffer);
  let dataOffset = 0;
  for (const row of rows) {
    dataView.setUint32(dataOffset, row.byteLength, true);
    dataOffset += prefixBytes;
    data.set(row, dataOffset);
    dataOffset += row.byteLength;
  }

  const rowIndexWidth = fullZipRowIndexWidth(dataLength);
  const rowIndexLength = rowOffsets.length * rowIndexWidth;
  if (!Number.isSafeInteger(rowIndexLength) || rowIndexLength > 0xffff_ffff) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'FullZip General FixedSizeList row index exceeds the stable file size limit');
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

  const fullZip = concatBytes([
    encodeProtoUint(4, 32n),
    encodeProtoUint(5, BigInt(rows.length)),
    encodeProtoUint(6, BigInt(rows.length)),
    encodeProtoBytes(7, planarGeneralCompressionEncoding(scheme, valueCompression)),
  ]);
  return {
    numRows: BigInt(rows.length),
    priority: 0n,
    typeUrl: PAGE_LAYOUT_TYPE,
    encoding: encodeProtoBytes(3, fullZip),
    buffers: [data, rowIndex],
  };
}

export function makeFixedSizeListFullZipPage(
  data: StableFixedSizeListValues,
  field: LanceFieldDescriptor,
  compressionEncoders?: LanceCompressionEncoders,
  definitionLevels?: readonly number[],
  structuralLayers?: readonly number[],
): ReturnType<typeof makeConstantPage> {
  if (data.rowCount === 0 || data.rowCount > 0xffff_ffff) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'FullZip FixedSizeList page row count is outside the stable format range');
  }
  const itemsPerRow = data.dimensions.reduce((total, dimension) => total * dimension, 1);
  if (data.itemType === 'bool' && itemsPerRow % 8 !== 0) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'FullZip FixedSizeList boolean dimensions must be byte aligned');
  }
  const allItemsNull = isNullType(data.itemType) && data.values.length > 0;
  const bitsPerItem = isNullType(data.itemType) ? 0 : primitiveBitWidth(data.itemType);
  const width = data.itemType === 'bool' || isNullType(data.itemType) ? 0 : primitiveByteWidth(data.itemType);
  const validityBytesByLayer = data.dimensions.map((_, index) => {
    if (!data.hasValidityByLayer[index]) return 0;
    const childCount = data.dimensions.slice(0, index + 1)
      .reduce((total, layerDimension) => total * layerDimension, 1);
    return Math.ceil(childCount / 8);
  });
  const validityBytesPerRow = validityBytesByLayer.reduce((total, bytes) => total + bytes, 0);
  const valueBytesPerRow = allItemsNull
    ? 0
    : data.itemType === 'bool'
      ? itemsPerRow / 8
      : itemsPerRow * width;
  const bytesPerRow = validityBytesPerRow + valueBytesPerRow;
  const bitsPerValue = bytesPerRow * 8;
  const definitions = definitionLevels ?? data.rootValidity.map((valid) => valid ? 0 : 1);
  const layers = structuralLayers ?? (data.rootValidity.some((valid) => !valid) ? [3] : []);
  if (definitions.length !== data.rowCount || layers.some((layer) => layer !== 1 && layer !== 3)) {
    throw new LanceError('INTERNAL_ERROR', 'FullZip FixedSizeList definitions do not match their rows');
  }
  const maxDefinition = layers.filter((layer) => layer === 3).length;
  const definitionBits = maxDefinition === 0 ? 0 : Math.ceil(Math.log2(maxDefinition + 1));
  const controlBytes = definitionBits === 0 ? 0 : definitionBits <= 8 ? 1 : definitionBits <= 16 ? 2 : 4;
  const storedBytesPerRow = bytesPerRow + controlBytes;
  const bufferLength = data.rowCount * storedBytesPerRow;
  if (!Number.isSafeInteger(bitsPerValue) || bitsPerValue > 0xffff_ffff ||
      !Number.isSafeInteger(bufferLength) || bufferLength > 0xffff_ffff) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'FullZip FixedSizeList page is too large for the stable format');
  }

  const output = new Uint8Array(bufferLength);
  const floatView = data.itemType === 'float' || data.itemType === 'double'
    ? new DataView(output.buffer)
    : undefined;
  const outputView = new DataView(output.buffer);
  for (let row = 0; row < data.rowCount; row += 1) {
    const definition = definitions[row]!;
    if (!Number.isInteger(definition) || definition < 0 || definition > maxDefinition) {
      throw new LanceError('INTERNAL_ERROR', 'FullZip FixedSizeList definition is outside its structural layers');
    }
    const controlOffset = row * storedBytesPerRow;
    if (controlBytes === 1) outputView.setUint8(controlOffset, definition);
    else if (controlBytes === 2) outputView.setUint16(controlOffset, definition, true);
    else if (controlBytes === 4) outputView.setUint32(controlOffset, definition, true);
    const rowOffset = controlOffset + controlBytes;
    let validityOffset = 0;
    let cumulativeDimension = 1;
    for (let layer = 0; layer < data.dimensions.length; layer += 1) {
      cumulativeDimension *= data.dimensions[layer]!;
      if (!data.hasValidityByLayer[layer]) continue;
      const bitmap = sliceBitmap(
        data.validityByLayer[layer]!,
        row * cumulativeDimension,
        cumulativeDimension,
      );
      output.set(bitmap, rowOffset + validityOffset);
      validityOffset += bitmap.byteLength;
    }
    if (allItemsNull) continue;
    const valueOffset = rowOffset + validityBytesPerRow;
    const itemOffset = row * itemsPerRow;
    for (let item = 0; item < itemsPerRow; item += 1) {
      const value = data.values[itemOffset + item]!;
      if (value === null) continue;
      if (floatView !== undefined) {
        if (typeof value !== 'number') {
          throw new LanceError('INVALID_ARGUMENT', `${data.itemType} fields require number values`);
        }
        const offset = valueOffset + item * width;
        if (data.itemType === 'float') floatView.setFloat32(offset, value, true);
        else floatView.setFloat64(offset, value, true);
        continue;
      }
      const encoded = encodeScalar(value, data.itemType);
      if (bitsPerItem === 1) {
        if (encoded[0] === 1) output[valueOffset + Math.floor(item / 8)]! |= 1 << (item % 8);
      } else {
        output.set(encoded, valueOffset + item * width);
      }
    }
  }

  const flatLeaf = encodeProtoBytes(1, encodeProtoUint(1, BigInt(bitsPerItem)));
  const leafEncoding = allItemsNull ? encodeProtoBytes(3, new Uint8Array(0)) : flatLeaf;
  const valueCompression = stableFixedSizeListCompression(
    data.dimensions,
    data.hasValidityByLayer,
    leafEncoding,
  );
  const fullZip = concatBytes([
    ...(definitionBits === 0 ? [] : [encodeProtoUint(2, BigInt(definitionBits))]),
    encodeProtoUint(3, BigInt(bitsPerValue)),
    encodeProtoUint(5, BigInt(data.rowCount)),
    encodeProtoUint(6, BigInt(data.rowCount)),
    encodeProtoBytes(7, valueCompression),
    ...layers.map((layer) => encodeProtoUint(8, BigInt(layer))),
  ]);
  const directPage = {
    numRows: BigInt(data.rowCount),
    priority: 0n,
    typeUrl: PAGE_LAYOUT_TYPE,
    encoding: encodeProtoBytes(3, fullZip),
    buffers: [output],
  };

  const generalCompression = planarGeneralCompressionSettings(field);
  if (generalCompression === undefined || controlBytes > 0) return directPage;
  const encoder = generalCompression.scheme === 'lz4'
    ? compressionEncoders?.lz4
    : compressionEncoders?.zstd;
  if (encoder === undefined) {
    throw new LanceError(
      'UNSUPPORTED_FEATURE',
      `Writing ${generalCompression.scheme} FullZip FixedSizeList values requires a compression encoder`,
    );
  }
  const compressedRows = Array.from({ length: data.rowCount }, (_, row) => compressLanceBuffer(
    compressionEncoders,
    generalCompression.scheme,
    output.subarray(row * bytesPerRow, (row + 1) * bytesPerRow),
    generalCompression.level,
  ));
  const compressedPage = makeFullZipGeneralFixedSizeListPage(
    compressedRows,
    valueCompression,
    generalCompression.scheme,
  );
  return encodedMiniBlockPageSize(compressedPage, data.rowCount) <
      encodedMiniBlockPageSize(directPage, data.rowCount)
    ? compressedPage
    : directPage;
}
