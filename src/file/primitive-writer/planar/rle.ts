import { LanceError } from '../../../errors.js';
import { parseLanceDecimalType } from '../../decimal.js';
import { concatBytes, encodeProtoBytes, encodeProtoUint } from '../../../protobuf/writer.js';
import type { LanceFieldDescriptor } from '../../descriptor.js';
import { compressLanceBuffer, type LanceCompressionEncoders } from '../../compression.js';
import { isVariableWidthType, primitiveBitWidth } from '../../primitive-reader.js';
import { PLANAR_LAYOUT_TYPE, alignEight } from '../page-layout.js';
import { bytesEqual } from '../fields.js';
import { makeConstantPage } from '../constant-page.js';
import { planarChunkedValueBuffer, planarChunkedValuePlane } from './value-plane.js';
import { planarChunkedChunkRows } from './chunks.js';
import { planarChunkedGeneralCompressionSettings } from './chunk-settings.js';
import type { PlanarGeneralCompressionSettings } from './options.js';
import { planarGeneralCompressionEncoding } from '../tensor/compression.js';

function makePlanarChunkedRlePage(
  field: LanceFieldDescriptor,
  values: readonly (Uint8Array | null)[],
  sparseStructure?: Uint8Array,
  dictionary?: { readonly compression: Uint8Array; readonly numItems: number },
  generalCompression?: PlanarGeneralCompressionSettings,
  rleValuesGeneralCompression?: PlanarGeneralCompressionSettings,
  rleRunLengthsGeneralCompression?: PlanarGeneralCompressionSettings,
  compressionEncoders?: LanceCompressionEncoders,
  runLengthBits: 8 | 16 | 32 = 16,
): ReturnType<typeof makeConstantPage> | undefined {
  if (values.length === 0 || isVariableWidthType(field.logicalType)) return undefined;
  const widthBits = field.logicalType === 'bool' ? 1 : primitiveBitWidth(field.logicalType);
  const decimalType = parseLanceDecimalType(field.logicalType);
  if (![8, 16, 32, 64].includes(widthBits) &&
      decimalType?.bitWidth !== 128 && decimalType?.bitWidth !== 256) return undefined;

  const widthBytes = widthBits / 8;
  const flatValues = encodeProtoBytes(1, encodeProtoUint(1, BigInt(widthBits)));
  const flatRunLengths = encodeProtoBytes(1, encodeProtoUint(1, BigInt(runLengthBits)));
  const rle = encodeProtoBytes(8, concatBytes([
    encodeProtoBytes(1, rleValuesGeneralCompression === undefined
      ? flatValues
      : planarGeneralCompressionEncoding(rleValuesGeneralCompression.scheme, flatValues)),
    encodeProtoBytes(2, rleRunLengthsGeneralCompression === undefined
      ? flatRunLengths
      : planarGeneralCompressionEncoding(rleRunLengthsGeneralCompression.scheme, flatRunLengths)),
  ]));
  const compression = generalCompression === undefined
    ? rle
    : planarGeneralCompressionEncoding(generalCompression.scheme, rle);
  const hasDefinition = values.some((value) => value === null);
  if (sparseStructure !== undefined && hasDefinition) {
    throw new LanceError('INTERNAL_ERROR', 'Sparse Planar Chunked RLE values cannot contain definition levels');
  }
  const valuePlane = planarChunkedValuePlane(
    compression,
    sparseStructure === undefined ? values.length : 0,
    hasDefinition,
    dictionary,
    2,
    false,
    sparseStructure === undefined,
  );
  const denseStructure = encodeProtoUint(1, hasDefinition ? 3n : 1n);
  const structure = sparseStructure === undefined
    ? encodeProtoBytes(1, denseStructure)
    : encodeProtoBytes(2, sparseStructure);
  const metadata: Uint8Array[] = [];
  const chunks: Uint8Array[] = [];
  let rowOffset = 0;

  while (rowOffset < values.length) {
    const chunkCount = planarChunkedChunkRows(values, rowOffset, field.logicalType, hasDefinition);
    const chunkValues = values.slice(rowOffset, rowOffset + chunkCount);
    const definition = hasDefinition ? new Uint8Array(chunkCount * 2) : undefined;
    if (definition !== undefined) {
      const definitionView = new DataView(definition.buffer);
      for (let index = 0; index < chunkCount; index += 1) {
        definitionView.setUint16(index * 2, chunkValues[index] === null ? 1 : 0, true);
      }
    }

    const flatValueBuffer = planarChunkedValueBuffer(chunkValues, field.logicalType);
    const runValues: Uint8Array[] = [];
    const runLengths: number[] = [];
    const maxRunLength = runLengthBits === 32 ? 0xffff_ffff : (2 ** runLengthBits) - 1;
    for (let index = 0; index < chunkCount; index += 1) {
      const value = flatValueBuffer.subarray(index * widthBytes, (index + 1) * widthBytes);
      const previousRun = runValues.length - 1;
      if (previousRun >= 0 && runLengths[previousRun]! < maxRunLength &&
          bytesEqual(runValues[previousRun]!, value)) {
        runLengths[previousRun] = runLengths[previousRun]! + 1;
      } else {
        runValues.push(value.slice());
        runLengths.push(1);
      }
    }
    const valuesBuffer = concatBytes(runValues);
    const runLengthWidth = runLengthBits / 8;
    const runLengthsBuffer = new Uint8Array(runLengths.length * runLengthWidth);
    const runLengthsView = new DataView(runLengthsBuffer.buffer);
    for (let index = 0; index < runLengths.length; index += 1) {
      const runLength = runLengths[index]!;
      if (runLength <= 0 || runLength > maxRunLength) {
        throw new LanceError('INTERNAL_ERROR', 'Planar Chunked RLE run length does not fit its declared width');
      }
      const offset = index * runLengthWidth;
      if (runLengthBits === 8) runLengthsView.setUint8(offset, runLength);
      else if (runLengthBits === 16) runLengthsView.setUint16(offset, runLength, true);
      else runLengthsView.setUint32(offset, runLength, true);
    }
    const encodedValuesBuffer = rleValuesGeneralCompression === undefined
      ? valuesBuffer
      : compressLanceBuffer(
        compressionEncoders,
        rleValuesGeneralCompression.scheme,
        valuesBuffer,
        rleValuesGeneralCompression.level,
      );
    const encodedRunLengthsBuffer = rleRunLengthsGeneralCompression === undefined
      ? runLengthsBuffer
      : compressLanceBuffer(
        compressionEncoders,
        rleRunLengthsGeneralCompression.scheme,
        runLengthsBuffer,
        rleRunLengthsGeneralCompression.level,
      );
    const storedValuesBuffer = generalCompression === undefined
      ? encodedValuesBuffer
      : compressLanceBuffer(
        compressionEncoders,
        generalCompression.scheme,
        encodedValuesBuffer,
        generalCompression.level,
      );
    const encodedBuffers = [storedValuesBuffer, encodedRunLengthsBuffer];
    const headerLength = 2 + (definition === undefined ? 0 : 2) + encodedBuffers.length * 4;
    const headerEnd = alignEight(headerLength);
    const firstValueOffset = alignEight(headerEnd + (definition?.byteLength ?? 0));
    const bufferOffsets: number[] = [];
    let chunkLength = firstValueOffset;
    for (const buffer of encodedBuffers) {
      bufferOffsets.push(chunkLength);
      chunkLength = alignEight(chunkLength + buffer.byteLength);
    }
    if (!Number.isSafeInteger(chunkLength) || chunkLength > 0x8000_0000 ||
        encodedBuffers.some((buffer) => buffer.byteLength > 0xffff_ffff) ||
        (definition?.byteLength ?? 0) > 0xffff) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Planar Chunked RLE block exceeds its physical size limit');
    }

    const chunk = new Uint8Array(chunkLength);
    const chunkView = new DataView(chunk.buffer);
    chunkView.setUint16(0, definition === undefined ? 0 : chunkCount, true);
    let sizeOffset = 2;
    if (definition !== undefined) {
      chunkView.setUint16(sizeOffset, definition.byteLength, true);
      sizeOffset += 2;
    }
    for (const buffer of encodedBuffers) {
      chunkView.setUint32(sizeOffset, buffer.byteLength, true);
      sizeOffset += 4;
    }
    if (definition !== undefined) chunk.set(definition, headerEnd);
    for (let index = 0; index < encodedBuffers.length; index += 1) {
      chunk.set(encodedBuffers[index]!, bufferOffsets[index]!);
    }

    const isLast = rowOffset + chunkCount === values.length;
    const countCode = isLast ? 0 : Math.log2(chunkCount);
    if (!Number.isInteger(countCode) || countCode < 0 || countCode > 15) {
      throw new LanceError('INTERNAL_ERROR', 'Planar Chunked row count does not fit its metadata');
    }
    const word = (chunkLength / 8 - 1) * 16 + countCode;
    if (!Number.isSafeInteger(word) || word > 0xffff_ffff) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Planar Chunked metadata word exceeds its 32-bit range');
    }
    const metadataWord = new Uint8Array(4);
    new DataView(metadataWord.buffer).setUint32(0, word, true);
    metadata.push(metadataWord);
    chunks.push(chunk);
    rowOffset += chunkCount;
  }

  return {
    numRows: BigInt(values.length),
    priority: 0n,
    typeUrl: PLANAR_LAYOUT_TYPE,
    encoding: concatBytes([encodeProtoBytes(1, structure), encodeProtoBytes(2, valuePlane)]),
    buffers: [concatBytes(metadata), concatBytes(chunks)],
  };
}

export function makePlanarChunkedRleCandidates(
  field: LanceFieldDescriptor,
  values: readonly (Uint8Array | null)[],
  sparseStructure: Uint8Array | undefined,
  dictionary: { readonly compression: Uint8Array; readonly numItems: number } | undefined,
  compressionEncoders: LanceCompressionEncoders | undefined,
): ReturnType<typeof makeConstantPage>[] {
  const generalCompression = planarChunkedGeneralCompressionSettings(field, compressionEncoders);
  const variants: Array<{
    readonly generalCompression?: PlanarGeneralCompressionSettings;
    readonly rleValuesGeneralCompression?: PlanarGeneralCompressionSettings;
    readonly rleRunLengthsGeneralCompression?: PlanarGeneralCompressionSettings;
  }> = generalCompression === undefined
    ? [{}]
    : [
      { generalCompression },
      { rleValuesGeneralCompression: generalCompression },
      { rleRunLengthsGeneralCompression: generalCompression },
      {
        rleValuesGeneralCompression: generalCompression,
        rleRunLengthsGeneralCompression: generalCompression,
      },
      {
        generalCompression,
        rleRunLengthsGeneralCompression: generalCompression,
      },
    ];
  const candidates: ReturnType<typeof makeConstantPage>[] = [];
  for (const runLengthBits of [8, 16, 32] as const) {
    for (const variant of variants) {
      const candidate = makePlanarChunkedRlePage(
        field,
        values,
        sparseStructure,
        dictionary,
        variant.generalCompression,
        variant.rleValuesGeneralCompression,
        variant.rleRunLengthsGeneralCompression,
        compressionEncoders,
        runLengthBits,
      );
      if (candidate !== undefined) candidates.push(candidate);
    }
  }
  return candidates;
}
