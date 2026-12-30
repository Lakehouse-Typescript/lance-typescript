import { LanceError } from '../../../errors.js';
import { concatBytes, encodeProtoBytes, encodeProtoUint } from '../../../protobuf/writer.js';
import type { LanceFieldDescriptor } from '../../descriptor.js';
import { compressLanceBuffer, type LanceCompressionEncoders } from '../../compression.js';
import { PLANAR_LAYOUT_TYPE, alignEight } from '../page-layout.js';
import type { LancePrimitiveColumnValue } from '../types.js';
import { makeConstantPage } from '../constant-page.js';
import { planarChunkedValuePlane } from '../planar/value-plane.js';
import { planarChunkedGeneralCompressionSettings } from '../planar/chunk-settings.js';
import { type PlanarAlpBuffers, planarAlpChunk } from '../planar/alp.js';
import { type PlanarGeneralCompressionSettings, planarAlpShouldScan } from '../planar/options.js';
import { encodePlanarSparseValiditySet } from '../planar/sparse-structure.js';
import {
  encodePlanarFixedSizeListCompression, makePlanarFixedSizeListZeroPlaceholder,
  planarFixedSizeListValidityBitmap,
} from './shape.js';
import { planarGeneralCompressionEncoding } from './compression.js';
import { planarFixedSizeListDictionaryRow } from './dictionary-rows.js';

function makePlanarChunkedFixedSizeListAlpPage(
  rows: readonly LancePrimitiveColumnValue[],
  field: LanceFieldDescriptor,
  dimensions: readonly number[],
  scalarType: string,
  generalCompression?: PlanarGeneralCompressionSettings,
  compressionEncoders?: LanceCompressionEncoders,
): ReturnType<typeof makeConstantPage> | undefined {
  const valueBits = scalarType === 'float' ? 32 : scalarType === 'double' ? 64 : undefined;
  if (rows.length === 0 || valueBits === undefined || !rows.some((row) => row !== null)) return undefined;

  const scalarCountBig = dimensions.reduce((count, dimension) => count * BigInt(dimension), 1n);
  const rowByteLengthBig = scalarCountBig * BigInt(valueBits / 8);
  if (scalarCountBig > BigInt(Number.MAX_SAFE_INTEGER) ||
      rowByteLengthBig > BigInt(Number.MAX_SAFE_INTEGER) ||
      rowByteLengthBig * BigInt(rows.length) > BigInt(Number.MAX_SAFE_INTEGER)) {
    return undefined;
  }
  const placeholder = makePlanarFixedSizeListZeroPlaceholder(dimensions) as LancePrimitiveColumnValue;
  const encodedRows = rows.map((row) => planarFixedSizeListDictionaryRow(
    row ?? placeholder,
    dimensions,
    scalarType,
    field.id,
  ));
  if (!encodedRows.some((row, index) => rows[index] !== null && !row.allLeafValuesNull)) return undefined;

  const hasValidityLayers = dimensions.map((_, layerIndex) =>
    encodedRows.some((row, rowIndex) => rows[rowIndex] !== null &&
      row.validity[layerIndex]!.some((valid) => !valid)));
  const sampleByteLength = Math.min(encodedRows.length * Number(rowByteLengthBig), 64 * (valueBits / 8));
  const sample = new Uint8Array(sampleByteLength);
  let sampleOffset = 0;
  for (const row of encodedRows) {
    const take = Math.min(row.leafValues.byteLength, sampleByteLength - sampleOffset);
    sample.set(row.leafValues.subarray(0, take), sampleOffset);
    sampleOffset += take;
    if (sampleOffset === sampleByteLength) break;
  }
  if (!planarAlpShouldScan(field, sample, valueBits)) return undefined;

  const alpEncoding = encodeProtoBytes(17, encodeProtoUint(1, BigInt(valueBits)));
  const leafEncoding = generalCompression === undefined
    ? alpEncoding
    : planarGeneralCompressionEncoding(generalCompression.scheme, alpEncoding);
  const compression = encodePlanarFixedSizeListCompression(
    dimensions,
    valueBits,
    leafEncoding,
    hasValidityLayers,
  );
  const valueBufferCount = hasValidityLayers.filter(Boolean).length + 4;
  const valuePlane = planarChunkedValuePlane(
    compression, 0, false, undefined, valueBufferCount, false, false,
  );

  const rootValidity = rows.map((row) => row !== null);
  if (rootValidity.some((valid) => !valid) && !field.nullable) {
    throw new LanceError('INVALID_ARGUMENT', `FixedSizeList field ${field.id} is not nullable`);
  }
  const rootValiditySet = encodePlanarSparseValiditySet(rootValidity);
  const sparseLayers = rootValiditySet === undefined
    ? []
    : [encodeProtoBytes(1, rootValiditySet.payload)];
  const sparseStructure = concatBytes(sparseLayers.map((layer) => encodeProtoBytes(1, layer)));
  const structure = encodeProtoBytes(2, sparseStructure);

  const metadata: Uint8Array[] = [];
  const chunks: Uint8Array[] = [];
  const maxChunkRowsBySize = Math.floor(0x1fff_ffff / Number(rowByteLengthBig));
  const maxChunkRows = Math.min(1024, maxChunkRowsBySize);
  if (maxChunkRows < 1 || (maxChunkRows < 2 && encodedRows.length > maxChunkRows)) return undefined;
  let rowOffset = 0;
  while (rowOffset < encodedRows.length) {
    const remainingRows = encodedRows.length - rowOffset;
    let chunkCount = Math.min(maxChunkRows, remainingRows);
    if (chunkCount < remainingRows) {
      let powerOfTwo = 1;
      while (powerOfTwo * 2 <= chunkCount) powerOfTwo *= 2;
      chunkCount = powerOfTwo;
    }
    const chunkRows = encodedRows.slice(rowOffset, rowOffset + chunkCount);
    const valueBuffers: Uint8Array[] = [];
    let childCountPerRow = 1;
    for (let layerIndex = 0; layerIndex < dimensions.length; layerIndex += 1) {
      childCountPerRow *= dimensions[layerIndex]!;
      if (hasValidityLayers[layerIndex]) {
        valueBuffers.push(planarFixedSizeListValidityBitmap(
          chunkRows,
          layerIndex,
          childCountPerRow,
        ));
      }
    }

    const chunkRawValues = concatBytes(chunkRows.map((row) => row.leafValues));
    const alpBuffers = planarAlpChunk(chunkRawValues, valueBits);
    const storedAlpBuffers: PlanarAlpBuffers = generalCompression === undefined
      ? alpBuffers
      : [
        compressLanceBuffer(
          compressionEncoders,
          generalCompression.scheme,
          alpBuffers[0],
          generalCompression.level,
        ),
        alpBuffers[1],
        alpBuffers[2],
        alpBuffers[3],
      ];
    valueBuffers.push(...storedAlpBuffers);

    const headerLength = 2 + valueBuffers.length * 4;
    let bufferOffset = alignEight(headerLength);
    const bufferOffsets: number[] = [];
    for (const buffer of valueBuffers) {
      bufferOffsets.push(bufferOffset);
      bufferOffset = alignEight(bufferOffset + buffer.byteLength);
    }
    if (!Number.isSafeInteger(bufferOffset) || bufferOffset > 0x8000_0000 ||
        valueBuffers.some((buffer) => buffer.byteLength > 0xffff_ffff)) {
      return undefined;
    }

    const chunk = new Uint8Array(bufferOffset);
    chunk.fill(0xfe);
    const chunkView = new DataView(chunk.buffer);
    chunkView.setUint16(0, 0, true);
    let sizeOffset = 2;
    for (const buffer of valueBuffers) {
      chunkView.setUint32(sizeOffset, buffer.byteLength, true);
      sizeOffset += 4;
    }
    for (let index = 0; index < valueBuffers.length; index += 1) {
      chunk.set(valueBuffers[index]!, bufferOffsets[index]!);
    }

    const isLast = rowOffset + chunkCount === encodedRows.length;
    const countCode = isLast ? 0 : Math.log2(chunkCount);
    const word = (chunk.byteLength / 8 - 1) * 16 + countCode;
    if (!Number.isSafeInteger(word) || word > 0xffff_ffff) {
      return undefined;
    }
    const metadataWord = new Uint8Array(4);
    new DataView(metadataWord.buffer).setUint32(0, word, true);
    metadata.push(metadataWord);
    chunks.push(chunk);
    rowOffset += chunkCount;
  }

  return {
    numRows: BigInt(rows.length),
    priority: 0n,
    typeUrl: PLANAR_LAYOUT_TYPE,
    encoding: concatBytes([encodeProtoBytes(1, structure), encodeProtoBytes(2, valuePlane)]),
    buffers: [
      concatBytes(metadata),
      concatBytes(chunks),
      ...(rootValiditySet?.buffer === undefined ? [] : [rootValiditySet.buffer]),
    ],
  };
}

export function makePlanarChunkedFixedSizeListAlpCandidates(
  rows: readonly LancePrimitiveColumnValue[],
  field: LanceFieldDescriptor,
  dimensions: readonly number[],
  scalarType: string,
  compressionEncoders: LanceCompressionEncoders | undefined,
): ReturnType<typeof makeConstantPage>[] {
  const direct = makePlanarChunkedFixedSizeListAlpPage(rows, field, dimensions, scalarType);
  if (direct === undefined) return [];
  const candidates = [direct];
  const generalCompression = planarChunkedGeneralCompressionSettings(field, compressionEncoders);
  if (generalCompression !== undefined) {
    const compressed = makePlanarChunkedFixedSizeListAlpPage(
      rows,
      field,
      dimensions,
      scalarType,
      generalCompression,
      compressionEncoders,
    );
    if (compressed !== undefined) candidates.push(compressed);
  }
  return candidates;
}
