import { LanceError } from '../../../errors.js';
import { concatBytes, encodeProtoBytes, encodeProtoUint } from '../../../protobuf/writer.js';
import type { LanceFileVersion } from '../../footer.js';
import { primitiveBitWidth, primitiveByteWidth } from '../../primitive-reader.js';
import {
  MAX_MINI_BLOCK_BYTES, MAX_MINI_BLOCK_ITEMS, PAGE_LAYOUT_TYPE, alignEight,
} from '../page-layout.js';
import { isNullType } from '../fields.js';
import { makeConstantPage } from '../constant-page.js';
import {
  type StableFixedSizeListValues, encodeStableFixedSizeListValues, sliceBitmap,
  stableFixedSizeListCompression,
} from '../fixed-size-list.js';

function fixedSizeListChunkLength(
  numRows: number,
  dimensions: readonly number[],
  bitsPerItem: number,
  hasValidityByLayer: readonly boolean[],
  hasDefinition: boolean,
  hasValues: boolean,
  valueSizeWidth: 2 | 4,
): number {
  const numBuffers = hasValidityByLayer.filter(Boolean).length + 1;
  const headerSize = alignEight(2 + (hasDefinition ? 2 : 0) + numBuffers * valueSizeWidth);
  const totalDimension = dimensions.reduce((total, dimension) => total * dimension, 1);
  const numItems = numRows * totalDimension;
  let offset = headerSize;
  if (hasDefinition) offset = alignEight(offset + numRows * 2);
  let cumulativeDimension = 1;
  for (let layer = 0; layer < dimensions.length; layer += 1) {
    cumulativeDimension *= dimensions[layer]!;
    if (hasValidityByLayer[layer]) {
      offset = alignEight(offset + Math.ceil(numRows * cumulativeDimension / 8));
    }
  }
  const valueBytes = hasValues ? Math.ceil(numItems * bitsPerItem / 8) : 0;
  return alignEight(offset + valueBytes);
}

function chooseFixedSizeListChunkRows(
  remainingRows: number,
  dimensions: readonly number[],
  bitsPerItem: number,
  hasValidityByLayer: readonly boolean[],
  hasDefinition: boolean,
  hasValues: boolean,
  valueSizeWidth: 2 | 4,
): number {
  const maxRows = hasDefinition ? 1 << 14 : MAX_MINI_BLOCK_ITEMS;
  const rowDimension = dimensions.reduce((total, dimension) => total * dimension, 1);
  const rowBits = rowDimension * bitsPerItem;
  if (!Number.isSafeInteger(rowBits)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'FixedSizeList row width is too large for this runtime');
  }
  if (remainingRows <= maxRows && fixedSizeListChunkLength(
    remainingRows, dimensions, bitsPerItem, hasValidityByLayer, hasDefinition, hasValues, valueSizeWidth,
  ) <= MAX_MINI_BLOCK_BYTES) {
    return remainingRows;
  }

  let largest = 0;
  const limit = Math.min(remainingRows, maxRows);
  const minimumChunkRows = rowBits % 8 === 0 ? 2 : 8;
  for (let candidate = 1; candidate <= limit; candidate *= 2) {
    if (candidate < minimumChunkRows) continue;
    const length = fixedSizeListChunkLength(
      candidate, dimensions, bitsPerItem, hasValidityByLayer, hasDefinition, hasValues, valueSizeWidth,
    );
    if (length > MAX_MINI_BLOCK_BYTES) break;
    largest = candidate;
  }
  if (largest === 0) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'FixedSizeList row does not fit a stable mini-block chunk');
  }
  return largest;
}

export function makeFixedSizeListMiniBlockPage(
  data: StableFixedSizeListValues,
  version: LanceFileVersion,
  definitionLevels?: readonly number[],
  structuralLayers?: readonly number[],
): ReturnType<typeof makeConstantPage> {
  if (data.rowCount === 0) {
    throw new LanceError('INTERNAL_ERROR', 'Cannot create a FixedSizeList page with no rows');
  }
  if (definitionLevels !== undefined && definitionLevels.length !== data.rowCount) {
    throw new LanceError('INTERNAL_ERROR', 'FixedSizeList definition count does not match its rows');
  }
  const totalDimension = data.dimensions.reduce((total, dimension) => total * dimension, 1);
  const expectedItemCount = data.rowCount * totalDimension;
  if (!Number.isSafeInteger(expectedItemCount) || expectedItemCount !== data.values.length) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'FixedSizeList page has too many items for this runtime');
  }
  const hasDefinition = definitionLevels === undefined
    ? data.rootValidity.some((valid) => !valid)
    : definitionLevels.some((level) => level > 0);
  const allItemsNull = isNullType(data.itemType) && data.values.length > 0;
  const bitsPerItem = isNullType(data.itemType) ? 0 : primitiveBitWidth(data.itemType);
  const width = data.itemType === 'bool' || isNullType(data.itemType) ? 0 : primitiveByteWidth(data.itemType);
  const valueByteLength = allItemsNull
    ? 0
    : bitsPerItem === 1
      ? Math.ceil(expectedItemCount / 8)
      : expectedItemCount * width;
  if (!Number.isSafeInteger(valueByteLength) || valueByteLength > 0xffff_ffff ||
      data.validityByLayer.some((bitmap, index) =>
        data.hasValidityByLayer[index] && bitmap.byteLength > 0xffff_ffff)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'FixedSizeList value buffer is too large for this runtime');
  }

  const values = encodeStableFixedSizeListValues(data, 0, expectedItemCount);

  const chunks: Uint8Array[] = [];
  const metadataWords: number[] = [];
  const hasLargeChunk = version.minor >= 2;
  const valueSizeWidth: 2 | 4 = hasLargeChunk ? 4 : 2;
  let rowOffset = 0;
  while (rowOffset < data.rowCount) {
    const numRows = chooseFixedSizeListChunkRows(
      data.rowCount - rowOffset,
      data.dimensions,
      bitsPerItem,
      data.hasValidityByLayer,
      hasDefinition,
      !allItemsNull,
      valueSizeWidth,
    );
    const itemOffset = rowOffset * totalDimension;
    const chunkItemCount = numRows * totalDimension;
    const definition = hasDefinition ? new Uint8Array(numRows * 2) : undefined;
    if (definition !== undefined) {
      const view = new DataView(definition.buffer);
      for (let index = 0; index < numRows; index += 1) {
        const level = definitionLevels === undefined
          ? data.rootValidity[rowOffset + index] ? 0 : 1
          : definitionLevels[rowOffset + index]!;
        if (!Number.isInteger(level) || level < 0 || level > 0xffff) {
          throw new LanceError('INVALID_ARGUMENT', 'FixedSizeList definition level is outside the supported range');
        }
        view.setUint16(index * 2, level, true);
      }
    }

    const validityChunks: Uint8Array[] = [];
    let cumulativeDimension = 1;
    for (let layer = 0; layer < data.dimensions.length; layer += 1) {
      cumulativeDimension *= data.dimensions[layer]!;
      if (data.hasValidityByLayer[layer]) {
        validityChunks.push(sliceBitmap(
          data.validityByLayer[layer]!,
          rowOffset * cumulativeDimension,
          numRows * cumulativeDimension,
        ));
      }
    }
    const valueChunk = allItemsNull
      ? new Uint8Array(0)
      : bitsPerItem === 1
        ? sliceBitmap(values, itemOffset, chunkItemCount)
        : values.slice(itemOffset * width, (itemOffset + chunkItemCount) * width);
    const valueBuffers = [...validityChunks, valueChunk];
    const headerSize = 2 + (definition === undefined ? 0 : 2) + valueBuffers.length * valueSizeWidth;
    let bufferOffset = alignEight(headerSize);
    if (definition !== undefined) bufferOffset = alignEight(bufferOffset + definition.byteLength);
    const bufferOffsets: number[] = [];
    for (const buffer of valueBuffers) {
      bufferOffsets.push(bufferOffset);
      bufferOffset = alignEight(bufferOffset + buffer.byteLength);
    }
    const chunk = new Uint8Array(bufferOffset);
    const chunkView = new DataView(chunk.buffer);
    chunkView.setUint16(0, definition === undefined ? 0 : numRows, true);
    let sizeOffset = 2;
    if (definition !== undefined) {
      chunkView.setUint16(sizeOffset, definition.byteLength, true);
      sizeOffset += 2;
    }
    for (const buffer of valueBuffers) {
      if (valueSizeWidth === 2 && buffer.byteLength > 0xffff) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'FixedSizeList mini-block buffer exceeds the stable 2.1 size limit');
      }
      if (valueSizeWidth === 4) chunkView.setUint32(sizeOffset, buffer.byteLength, true);
      else chunkView.setUint16(sizeOffset, buffer.byteLength, true);
      sizeOffset += valueSizeWidth;
    }
    if (definition !== undefined) chunk.set(definition, alignEight(headerSize));
    for (let index = 0; index < valueBuffers.length; index += 1) {
      chunk.set(valueBuffers[index]!, bufferOffsets[index]!);
    }
    chunks.push(chunk);
    const isLast = rowOffset + numRows === data.rowCount;
    const countCode = isLast ? 0 : Math.log2(numRows);
    if (!Number.isInteger(countCode) || countCode < 0 || countCode > 15) {
      throw new LanceError('INTERNAL_ERROR', 'FixedSizeList mini-block row count does not fit its metadata');
    }
    metadataWords.push(((chunk.byteLength / 8 - 1) << 4) | countCode);
    rowOffset += numRows;
  }

  const metadata = new Uint8Array(metadataWords.length * valueSizeWidth);
  const metadataView = new DataView(metadata.buffer);
  for (let index = 0; index < metadataWords.length; index += 1) {
    if (hasLargeChunk) metadataView.setUint32(index * 4, metadataWords[index]!, true);
    else metadataView.setUint16(index * 2, metadataWords[index]!, true);
  }
  const flatLeaf = encodeProtoBytes(1, encodeProtoUint(1, BigInt(bitsPerItem)));
  const leafEncoding = allItemsNull ? encodeProtoBytes(3, new Uint8Array(0)) : flatLeaf;
  const valueCompression = stableFixedSizeListCompression(
    data.dimensions,
    data.hasValidityByLayer,
    leafEncoding,
  );
  const definitionEncoding = encodeProtoBytes(1, encodeProtoUint(1, 16n));
  const layers = structuralLayers ?? [hasDefinition ? 3 : 1];
  const miniBlock = concatBytes([
    ...(hasDefinition ? [encodeProtoBytes(2, definitionEncoding)] : []),
    encodeProtoBytes(3, valueCompression),
    ...layers.map((layer) => encodeProtoUint(6, BigInt(layer))),
    encodeProtoUint(7, BigInt(data.hasValidityByLayer.filter(Boolean).length + 1)),
    encodeProtoUint(9, BigInt(data.rowCount)),
    ...(hasLargeChunk ? [encodeProtoUint(10, 1n)] : []),
  ]);
  return {
    numRows: BigInt(data.rowCount),
    priority: 0n,
    typeUrl: PAGE_LAYOUT_TYPE,
    encoding: encodeProtoBytes(1, miniBlock),
    buffers: [metadata, concatBytes(chunks)],
  };
}
