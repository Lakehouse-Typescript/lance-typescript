import { LanceError } from '../../../errors.js';
import type { FsstEncoder } from '../../fsst.js';
import { concatBytes, encodeProtoBytes, encodeProtoUint } from '../../../protobuf/writer.js';
import type { LanceFieldDescriptor } from '../../descriptor.js';
import { compressLanceBuffer, type LanceCompressionEncoders } from '../../compression.js';
import { encodePcoFloatFile } from '../../pco-writer.js';
import { isVariableWidthType, primitiveBitWidth, variableOffsetBits } from '../../primitive-reader.js';
import {
  MAX_MINI_BLOCK_BYTES, MAX_MINI_BLOCK_ITEMS, PLANAR_LAYOUT_TYPE, alignEight,
  fsstCompressiveEncoding,
} from '../page-layout.js';
import { makeConstantPage } from '../constant-page.js';
import {
  planarByteStreamSplit, planarChunkedValueBuffer, planarChunkedValuePlane,
} from './value-plane.js';
import { encodePlanarByteStreamSplitFrame } from './bitpacking.js';
import type { PlanarGeneralCompressionSettings } from './options.js';
import { encodePlanarFixedSizeListCompression } from '../tensor/shape.js';
import { encodePlanarTensorInlineBitpackedBuffer } from '../tensor/bitpacking.js';
import { planarGeneralCompressionEncoding } from '../tensor/compression.js';

export function planarChunkedChunkRows(
  values: readonly (Uint8Array | null)[],
  start: number,
  logicalType: string,
  hasDefinition: boolean,
): number {
  const remaining = values.length - start;
  const limit = Math.min(MAX_MINI_BLOCK_ITEMS, remaining);
  const chunkLength = (count: number): number => {
    const headerLength = 2 + (hasDefinition ? 2 : 0) + 4;
    const definitionLength = hasDefinition ? count * 2 : 0;
    let valueLength: number;
    if (isVariableWidthType(logicalType)) {
      let bytes = (count + 1) * (variableOffsetBits(logicalType) / 8);
      for (let index = start; index < start + count; index += 1) {
        const value = values[index];
        if (value !== null) bytes += value!.byteLength;
      }
      valueLength = alignEight(bytes);
    } else {
      const bitWidth = logicalType === 'bool' ? 1 : primitiveBitWidth(logicalType);
      valueLength = bitWidth === 1 ? Math.ceil(count / 8) : count * (bitWidth / 8);
    }
    const valueOffset = alignEight(alignEight(headerLength) + definitionLength);
    return alignEight(valueOffset + valueLength);
  };
  if (remaining <= MAX_MINI_BLOCK_ITEMS && chunkLength(remaining) <= MAX_MINI_BLOCK_BYTES) {
    return remaining;
  }
  let selected = 0;
  for (let count = 2; count <= limit; count *= 2) {
    if (chunkLength(count) > MAX_MINI_BLOCK_BYTES) break;
    selected = count;
  }
  return selected > 0 ? selected : Math.min(2, remaining);
}

export function makePlanarChunkedPrimitivePage(
  field: LanceFieldDescriptor,
  values: readonly (Uint8Array | null)[],
  packedBits?: number,
  dictionary?: { readonly compression: Uint8Array; readonly numItems: number },
  sparseStructure?: Uint8Array,
  fsst?: FsstEncoder,
  generalCompression?: PlanarGeneralCompressionSettings,
  compressionEncoders?: LanceCompressionEncoders,
  byteStreamSplit = false,
): ReturnType<typeof makeConstantPage> {
  const variable = isVariableWidthType(field.logicalType);
  const hasDefinition = values.some((value) => value === null);
  if (sparseStructure !== undefined && hasDefinition) {
    throw new LanceError('INTERNAL_ERROR', 'Sparse Planar Chunked values cannot contain definition levels');
  }
  const widthBits = variable ? 0 : field.logicalType === 'bool' ? 1 : primitiveBitWidth(field.logicalType);
  if (byteStreamSplit && (variable || packedBits !== undefined ||
      (widthBits !== 16 && widthBits !== 32 && widthBits !== 64))) {
    throw new LanceError('INTERNAL_ERROR', 'Planar Chunked ByteStreamSplit input has an unsupported shape');
  }
  const variableEncoding = variable
    ? encodeProtoBytes(1, encodeProtoBytes(
      1,
      encodeProtoUint(1, BigInt(variableOffsetBits(field.logicalType))),
    ))
    : undefined;
  const valueCompression = variable
    ? fsst === undefined
      ? encodeProtoBytes(2, variableEncoding!)
      : fsstCompressiveEncoding(fsst, encodeProtoBytes(2, variableEncoding!))
    : byteStreamSplit
      ? planarByteStreamSplit(widthBits)
      : packedBits === undefined
        ? encodeProtoBytes(1, encodeProtoUint(1, BigInt(widthBits)))
        : encodeProtoBytes(5, encodeProtoUint(1, BigInt(widthBits)));
  const compression = generalCompression === undefined
    ? valueCompression
    : planarGeneralCompressionEncoding(generalCompression.scheme, valueCompression);
  const valuePlane = planarChunkedValuePlane(
    compression,
    sparseStructure === undefined ? values.length : 0,
    hasDefinition,
    dictionary,
    1,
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
    const chunkRows = planarChunkedChunkRows(values, rowOffset, field.logicalType, hasDefinition);
    const chunkCount = packedBits === undefined ? chunkRows : Math.min(chunkRows, 1024);
    const chunkValues = values.slice(rowOffset, rowOffset + chunkCount);
    const definition = hasDefinition ? new Uint8Array(chunkCount * 2) : undefined;
    if (definition !== undefined) {
      const definitionView = new DataView(definition.buffer);
      for (let index = 0; index < chunkCount; index += 1) {
        definitionView.setUint16(index * 2, chunkValues[index] === null ? 1 : 0, true);
      }
    }
    const chunkStoredValues = fsst === undefined
      ? chunkValues
      : chunkValues.map((value) => value === null ? null : fsst.encode(value));
    const flatValueBuffer = planarChunkedValueBuffer(chunkStoredValues, field.logicalType);
    const valueBuffer = byteStreamSplit
      ? encodePlanarByteStreamSplitFrame(flatValueBuffer, widthBits as 16 | 32 | 64)
      : packedBits === undefined
        ? flatValueBuffer
        : encodePlanarTensorInlineBitpackedBuffer(
          flatValueBuffer,
          widthBits as 8 | 16 | 32 | 64,
          packedBits,
        );
    const storedValueBuffer = generalCompression === undefined
      ? valueBuffer
      : compressLanceBuffer(
        compressionEncoders,
        generalCompression.scheme,
        valueBuffer,
        generalCompression.level,
      );
    const headerLength = 2 + (definition === undefined ? 0 : 2) + 4;
    const valueOffset = alignEight(alignEight(headerLength) + (definition?.byteLength ?? 0));
    const chunkLength = alignEight(valueOffset + storedValueBuffer.byteLength);
    if (!Number.isSafeInteger(chunkLength) || chunkLength > 0x8000_0000 ||
      storedValueBuffer.byteLength > 0xffff_ffff || (definition?.byteLength ?? 0) > 0xffff) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Planar Chunked block exceeds its physical size limit');
    }
    const chunk = new Uint8Array(chunkLength);
    const chunkView = new DataView(chunk.buffer);
    chunkView.setUint16(0, definition === undefined ? 0 : chunkCount, true);
    let headerOffset = 2;
    if (definition !== undefined) {
      chunkView.setUint16(headerOffset, definition.byteLength, true);
      headerOffset += 2;
    }
    chunkView.setUint32(headerOffset, storedValueBuffer.byteLength, true);
    if (definition !== undefined) chunk.set(definition, alignEight(headerLength));
    chunk.set(storedValueBuffer, valueOffset);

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

function planarPcodecChunkRows(remaining: number, bytesPerRow: number): number | undefined {
  if (!Number.isSafeInteger(remaining) || remaining <= 0 ||
    !Number.isSafeInteger(bytesPerRow) || bytesPerRow <= 0) return undefined;
  const maxRows = Math.min(MAX_MINI_BLOCK_ITEMS, Math.floor(MAX_MINI_BLOCK_BYTES / bytesPerRow));
  if (remaining <= maxRows) return remaining;
  if (maxRows < 2) return undefined;
  let count = 1;
  while (count * 2 <= maxRows) count *= 2;
  return count;
}

export function makePlanarChunkedPcodecPage(
  field: LanceFieldDescriptor,
  rows: readonly (Uint8Array | null)[],
  scalarType: string,
  widthBits: 16 | 32 | 64,
  compressionLevel: number = 8,
  dimensions: readonly number[] = [],
  sparseStructure?: Uint8Array,
): ReturnType<typeof makeConstantPage> | undefined {
  if (rows.length === 0) return undefined;
  let valueDimension = 1;
  for (const dimension of dimensions) {
    valueDimension *= dimension;
    if (!Number.isSafeInteger(valueDimension) || valueDimension <= 0) return undefined;
  }
  const bytesPerScalar = widthBits / 8;
  const bytesPerRow = valueDimension * bytesPerScalar;
  if (!Number.isSafeInteger(bytesPerRow) || bytesPerRow <= 0 || bytesPerRow > MAX_MINI_BLOCK_BYTES) {
    return undefined;
  }
  const hasDefinition = sparseStructure === undefined && rows.some((row) => row === null);
  if (hasDefinition && !field.nullable) {
    throw new LanceError('INVALID_ARGUMENT', `Field ${field.id} is not nullable`);
  }
  const valueEncoding = encodePlanarFixedSizeListCompression(dimensions, widthBits);
  const compression = encodeProtoBytes(18, encodeProtoBytes(1, valueEncoding));
  const valuePlane = planarChunkedValuePlane(
    compression,
    sparseStructure === undefined ? rows.length : 0,
    hasDefinition,
    undefined,
    1,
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
  while (rowOffset < rows.length) {
    const chunkCount = planarPcodecChunkRows(rows.length - rowOffset, bytesPerRow);
    if (chunkCount === undefined) return undefined;
    const chunkRows = rows.slice(rowOffset, rowOffset + chunkCount);
    const rawValues = new Uint8Array(chunkCount * bytesPerRow);
    const definition = hasDefinition ? new Uint8Array(chunkCount * 2) : undefined;
    const definitionView = definition === undefined ? undefined : new DataView(definition.buffer);
    for (let index = 0; index < chunkCount; index += 1) {
      const row = chunkRows[index];
      if (row === null) {
        definitionView?.setUint16(index * 2, 1, true);
        continue;
      }
      if (row === undefined || row.byteLength !== bytesPerRow) {
        throw new LanceError('INTERNAL_ERROR', `Pcodec ${scalarType} row does not match its value shape`);
      }
      definitionView?.setUint16(index * 2, 0, true);
      rawValues.set(row, index * bytesPerRow);
    }
    const valueBuffer = encodePcoFloatFile(
      rawValues,
      widthBits,
      chunkCount,
      valueDimension,
      compressionLevel,
    );
    const headerLength = 2 + (definition === undefined ? 0 : 2) + 4;
    const valueOffset = alignEight(alignEight(headerLength) + (definition?.byteLength ?? 0));
    const chunkLength = alignEight(valueOffset + valueBuffer.byteLength);
    if (!Number.isSafeInteger(chunkLength) || chunkLength > 0x8000_0000 ||
      valueBuffer.byteLength > 0xffff_ffff || (definition?.byteLength ?? 0) > 0xffff) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Planar Pcodec block exceeds its physical size limit');
    }
    const chunk = new Uint8Array(chunkLength);
    const chunkView = new DataView(chunk.buffer);
    chunkView.setUint16(0, definition === undefined ? 0 : chunkCount, true);
    let headerOffset = 2;
    if (definition !== undefined) {
      chunkView.setUint16(headerOffset, definition.byteLength, true);
      headerOffset += 2;
      chunk.set(definition, alignEight(headerLength));
    }
    chunkView.setUint32(headerOffset, valueBuffer.byteLength, true);
    chunk.set(valueBuffer, valueOffset);

    const isLast = rowOffset + chunkCount === rows.length;
    const countCode = isLast ? 0 : Math.log2(chunkCount);
    if (!Number.isInteger(countCode) || countCode < 0 || countCode > 15) {
      throw new LanceError('INTERNAL_ERROR', 'Planar Pcodec row count does not fit its metadata');
    }
    const word = (chunkLength / 8 - 1) * 16 + countCode;
    if (!Number.isSafeInteger(word) || word > 0xffff_ffff) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Planar Pcodec metadata word exceeds its 32-bit range');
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
    buffers: [concatBytes(metadata), concatBytes(chunks)],
  };
}
