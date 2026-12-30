import { LanceError } from '../../../errors.js';
import { encodeProtoBytes, encodeProtoUint } from '../../../protobuf/writer.js';
import type { LanceFieldDescriptor } from '../../descriptor.js';
import { compressLanceBuffer, type LanceCompressionEncoders } from '../../compression.js';
import { isVariableWidthType, primitiveBitWidth, variableOffsetBits } from '../../primitive-reader.js';
import { makeConstantPage } from '../constant-page.js';
import { miniBlockDictionaryKey } from '../mini-block/variable-dictionary.js';
import {
  planarByteStreamSplit, planarChunkedValueBuffer, planarOutOfLineBitpacking,
} from './value-plane.js';
import {
  encodePlanarByteStreamSplitDictionaryBuffer, encodePlanarChunkedOutOfLineBuffer,
  encodePlanarDictionaryInlineBitpackingBuffer, planarChunkedPackedBitWidth,
} from './bitpacking.js';
import { makePlanarChunkedPrimitivePage } from './chunks.js';
import { makePlanarChunkedPrimitiveCandidates } from './chunk-candidates.js';
import { makePlanarChunkedRleCandidates } from './rle.js';
import {
  type PlanarDictionaryItemCandidate, lanceDictionaryCardinalityLimit,
  lanceDictionarySettings, planarByteStreamSplitShouldUse, planarDictionaryMeetsSizeRatio,
  planarDictionaryValuesCompressionSettings, planarPcodecSettings,
} from './options.js';
import { choosePlanarPage } from './page-size.js';
import { planarGeneralCompressionEncoding } from '../tensor/compression.js';

interface PlanarVariableDictionaryOffsetCandidate {
  readonly compression: Uint8Array;
  readonly buffer: Uint8Array;
}

function makePlanarVariableDictionaryOffsetCandidates(
  values: readonly Uint8Array[],
  offsetBits: 32 | 64,
): PlanarVariableDictionaryOffsetCandidate[] {
  const width = offsetBits / 8;
  const byteLength = (values.length + 1) * width;
  if (!Number.isSafeInteger(byteLength) || byteLength > 0xffff_ffff) return [];
  const offsets = new Uint8Array(byteLength);
  const view = new DataView(offsets.buffer);
  const maxOffset = offsetBits === 32 ? 0x7fff_ffff : Number.MAX_SAFE_INTEGER;
  let offset = 0;
  for (let index = 0; index < values.length; index += 1) {
    offset += values[index]!.byteLength;
    if (!Number.isSafeInteger(offset) || offset > maxOffset) return [];
    if (offsetBits === 32) view.setUint32((index + 1) * width, offset, true);
    else view.setBigUint64((index + 1) * width, BigInt(offset), true);
  }
  // Dictionary values are buffer-backed and require flat offsets.
  return [{ compression: encodeProtoBytes(1, encodeProtoUint(1, BigInt(offsetBits))), buffer: offsets }];
}

function makePlanarVariableDictionaryBuffer(
  values: readonly Uint8Array[],
  offsetBits: 32 | 64,
  encodedOffsets: Uint8Array,
): Uint8Array | undefined {
  const offsetWidth = offsetBits / 8;
  const headerBytes = offsetWidth * 2;
  const bytesStart = headerBytes + encodedOffsets.byteLength;
  let dataLength = 0;
  for (const value of values) {
    dataLength += value.byteLength;
    if (!Number.isSafeInteger(dataLength)) return undefined;
  }
  const bufferLength = bytesStart + dataLength;
  if (!Number.isSafeInteger(bufferLength) || bufferLength > 0xffff_ffff || bytesStart > 0xffff_ffff ||
      (offsetBits === 32 && (bytesStart > 0x7fff_ffff || dataLength > 0x7fff_ffff))) {
    return undefined;
  }

  const buffer = new Uint8Array(bufferLength);
  const view = new DataView(buffer.buffer);
  if (offsetBits === 32) {
    view.setUint32(0, offsetBits, true);
    view.setUint32(offsetWidth, bytesStart, true);
  } else {
    view.setBigUint64(0, BigInt(offsetBits), true);
    view.setBigUint64(offsetWidth, BigInt(bytesStart), true);
  }
  buffer.set(encodedOffsets, headerBytes);
  let dataOffset = bytesStart;
  for (const value of values) {
    buffer.set(value, dataOffset);
    dataOffset += value.byteLength;
  }
  return buffer;
}

type PlanarDictionaryOrderKey = string | bigint;

function planarDictionaryUnsignedWord(value: Uint8Array, widthBits: number): bigint {
  if (![8, 16, 32, 64, 128].includes(widthBits) || value.byteLength !== widthBits / 8) {
    throw new LanceError('INTERNAL_ERROR', 'Chunked dictionary value width does not match its type');
  }
  let integer = 0n;
  for (let byte = value.byteLength - 1; byte >= 0; byte -= 1) {
    integer = (integer << 8n) | BigInt(value[byte]!);
  }
  return integer;
}

function planarDictionaryOrderKey(
  field: LanceFieldDescriptor,
  value: Uint8Array,
): PlanarDictionaryOrderKey | undefined {
  if (isVariableWidthType(field.logicalType)) return miniBlockDictionaryKey(value);
  if (field.logicalType === 'bool') {
    if (value.byteLength !== 1 || value[0]! > 1) {
      throw new LanceError('INTERNAL_ERROR', 'Chunked dictionary boolean value is not normalized');
    }
    return BigInt(value[0]!);
  }
  const valueBits = primitiveBitWidth(field.logicalType);
  if (![8, 16, 32, 64, 128].includes(valueBits)) return undefined;
  return planarDictionaryUnsignedWord(value, valueBits);
}

function comparePlanarDictionaryOrderKeys(
  left: PlanarDictionaryOrderKey,
  right: PlanarDictionaryOrderKey,
): number {
  if (typeof left === 'string' && typeof right === 'string') {
    return left < right ? -1 : left > right ? 1 : 0;
  }
  if (typeof left !== 'bigint' || typeof right !== 'bigint') {
    throw new LanceError('INTERNAL_ERROR', 'Chunked dictionary order keys use different scalar types');
  }
  return left < right ? -1 : left > right ? 1 : 0;
}

function makePlanarChunkedDictionaryItemCandidates(
  field: LanceFieldDescriptor,
  dictionaryValues: readonly Uint8Array[],
): PlanarDictionaryItemCandidate[] {
  const dictionaryCandidates: PlanarDictionaryItemCandidate[] = [];
  if (isVariableWidthType(field.logicalType)) {
    const offsetBits = variableOffsetBits(field.logicalType);
    for (const offsets of makePlanarVariableDictionaryOffsetCandidates(dictionaryValues, offsetBits)) {
      const dictionaryBuffer = makePlanarVariableDictionaryBuffer(dictionaryValues, offsetBits, offsets.buffer);
      if (dictionaryBuffer === undefined) continue;
      dictionaryCandidates.push({
        compression: encodeProtoBytes(2, encodeProtoBytes(1, offsets.compression)),
        buffer: dictionaryBuffer,
      });
    }
    if (dictionaryValues.length === 1) {
      dictionaryCandidates.push({
        compression: encodeProtoBytes(3, encodeProtoBytes(1, dictionaryValues[0]!)),
        buffer: new Uint8Array(0),
      });
    }
    return dictionaryCandidates;
  }

  const valueBits = field.logicalType === 'bool' ? 1 : primitiveBitWidth(field.logicalType);
  const dictionaryBuffer = planarChunkedValueBuffer(dictionaryValues, field.logicalType);
  dictionaryCandidates.push({
    compression: encodeProtoBytes(1, encodeProtoUint(1, BigInt(valueBits))),
    buffer: dictionaryBuffer,
  });

  if (dictionaryValues.length === 1) {
    dictionaryCandidates.push({
      compression: encodeProtoBytes(3, encodeProtoBytes(1, dictionaryValues[0]!)),
      buffer: new Uint8Array(0),
    });
  }

  if ((valueBits === 16 || valueBits === 32 || valueBits === 64) &&
      planarByteStreamSplitShouldUse(field, dictionaryValues, valueBits)) {
    dictionaryCandidates.push({
      compression: planarByteStreamSplit(valueBits),
      buffer: encodePlanarByteStreamSplitDictionaryBuffer(
        dictionaryValues,
        valueBits as 16 | 32 | 64,
      ),
    });
  }

  // Lance's bitpacking codecs accept words up to 64 bits. Wider decimals use
  // the flat dictionary representation for compatibility with native readers.
  if (valueBits === 8 || valueBits === 16 || valueBits === 32 || valueBits === 64) {
    const packedBits = planarChunkedPackedBitWidth(dictionaryValues, valueBits);
    if (packedBits !== undefined && packedBits > 0 && packedBits < valueBits) {
      dictionaryCandidates.push({
        compression: encodeProtoBytes(5, encodeProtoUint(1, BigInt(valueBits))),
        buffer: encodePlanarDictionaryInlineBitpackingBuffer(dictionaryValues, valueBits, packedBits),
      });
      dictionaryCandidates.push({
        compression: planarOutOfLineBitpacking(valueBits, packedBits),
        buffer: encodePlanarChunkedOutOfLineBuffer(
          dictionaryBuffer,
          dictionaryValues.length,
          valueBits,
          packedBits,
        ),
      });
    }
  }
  return dictionaryCandidates;
}

function makePlanarChunkedDictionaryPageForOrder(
  field: LanceFieldDescriptor,
  dictionaryValues: readonly Uint8Array[],
  indexValues: readonly (Uint8Array | null)[],
  sparseStructure: Uint8Array | undefined,
  compressionEncoders: LanceCompressionEncoders | undefined,
): ReturnType<typeof makeConstantPage> | undefined {
  const dictionaryCandidates = makePlanarChunkedDictionaryItemCandidates(field, dictionaryValues);
  const dictionaryCompression = planarDictionaryValuesCompressionSettings(field);
  if (dictionaryCompression !== undefined && compressionEncoders !== undefined) {
    const encoder = dictionaryCompression.scheme === 'lz4'
      ? compressionEncoders.lz4
      : compressionEncoders.zstd;
    if (encoder !== undefined) {
      for (const candidate of [...dictionaryCandidates]) {
        if (candidate.generalCompressionAllowed === false || candidate.buffer.byteLength === 0) continue;
        dictionaryCandidates.push({
          compression: planarGeneralCompressionEncoding(dictionaryCompression.scheme, candidate.compression),
          buffer: compressLanceBuffer(
            compressionEncoders,
            dictionaryCompression.scheme,
            candidate.buffer,
            dictionaryCompression.level,
          ),
        });
      }
    }
  }

  const indexField: LanceFieldDescriptor = { ...field, logicalType: 'uint32' };
  const packedBits = planarChunkedPackedBitWidth(indexValues, 32);
  let bestPage: ReturnType<typeof makeConstantPage> | undefined;
  for (const itemCandidate of dictionaryCandidates) {
    const dictionary = { compression: itemCandidate.compression, numItems: dictionaryValues.length };
    const indexPages = makePlanarChunkedPrimitiveCandidates(
      indexField,
      indexValues,
      undefined,
      dictionary,
      sparseStructure,
      undefined,
      compressionEncoders,
    );
    if (packedBits !== undefined) {
      indexPages.push(...makePlanarChunkedPrimitiveCandidates(
        indexField,
        indexValues,
        packedBits,
        dictionary,
        sparseStructure,
        undefined,
        compressionEncoders,
      ));
    }
    for (const indexPage of indexPages) {
      const candidate = {
        ...indexPage,
        buffers: [...indexPage.buffers, itemCandidate.buffer],
      };
      bestPage = bestPage === undefined ? candidate : choosePlanarPage(bestPage, candidate);
    }
    for (const rleIndexPage of makePlanarChunkedRleCandidates(
      indexField,
      indexValues,
      sparseStructure,
      dictionary,
      compressionEncoders,
    )) {
      const candidate = {
        ...rleIndexPage,
        buffers: [...rleIndexPage.buffers, itemCandidate.buffer],
      };
      bestPage = bestPage === undefined ? candidate : choosePlanarPage(bestPage, candidate);
    }
  }
  return bestPage;
}

export function makePlanarChunkedDictionaryPage(
  field: LanceFieldDescriptor,
  values: readonly (Uint8Array | null)[],
  sparseStructure?: Uint8Array,
  compressionEncoders?: LanceCompressionEncoders,
): ReturnType<typeof makeConstantPage> | undefined {
  if (planarPcodecSettings(field, field.logicalType) !== undefined) return undefined;
  const settings = lanceDictionarySettings(field);
  const maxDictionaryItems = lanceDictionaryCardinalityLimit(values.length, settings);
  if (values.length < settings.minimumValues || maxDictionaryItems === 0) return undefined;

  const dictionaryValues: Uint8Array[] = [];
  const dictionaryIndices = new Map<string, number>();
  const rowDictionaryIndices = new Array<number | null>(values.length).fill(null);
  let dictionaryByteLength = 0;
  const maxDictionaryBytes = 8 * 1024 * 1024;

  for (let row = 0; row < values.length; row += 1) {
    const value = values[row]!;
    if (value === null) continue;
    const key = miniBlockDictionaryKey(value);
    let index = dictionaryIndices.get(key);
    if (index === undefined) {
      if (dictionaryValues.length >= maxDictionaryItems) return undefined;
      dictionaryByteLength += value.byteLength;
      if (!Number.isSafeInteger(dictionaryByteLength) || dictionaryByteLength > maxDictionaryBytes) {
        return undefined;
      }
      index = dictionaryValues.length;
      dictionaryIndices.set(key, index);
      dictionaryValues.push(value);
    }
    rowDictionaryIndices[row] = index;
  }

  if (dictionaryValues.length === 0 || dictionaryValues.length >= values.length) return undefined;
  const rawPage = makePlanarChunkedPrimitivePage(
    field,
    values,
    undefined,
    undefined,
    sparseStructure,
  );

  const dictionaryOrders: Array<{
    readonly values: readonly Uint8Array[];
    readonly originalToOrderedIndex: readonly number[];
  }> = [{
    values: dictionaryValues,
    originalToOrderedIndex: dictionaryValues.map((_, index) => index),
  }];
  const sortedEntries = dictionaryValues.map((value, originalIndex) => ({
    value,
    originalIndex,
    sortKey: planarDictionaryOrderKey(field, value),
  }));
  if (sortedEntries.every((entry) => entry.sortKey !== undefined)) {
    const sortableEntries = sortedEntries as Array<{
      readonly value: Uint8Array;
      readonly originalIndex: number;
      readonly sortKey: PlanarDictionaryOrderKey;
    }>;
    sortableEntries.sort((left, right) =>
      comparePlanarDictionaryOrderKeys(left.sortKey, right.sortKey) ||
      left.originalIndex - right.originalIndex);
    if (sortableEntries.some((entry, index) => entry.originalIndex !== index)) {
      const originalToOrderedIndex = new Array<number>(dictionaryValues.length);
      sortableEntries.forEach((entry, index) => {
        originalToOrderedIndex[entry.originalIndex] = index;
      });
      dictionaryOrders.push({
        values: sortableEntries.map((entry) => entry.value),
        originalToOrderedIndex,
      });
    }
  }

  let bestPage: ReturnType<typeof makeConstantPage> | undefined;
  for (const order of dictionaryOrders) {
    const indexValues = rowDictionaryIndices.map((originalIndex) => {
      if (originalIndex === null && sparseStructure === undefined) return null;
      const encodedIndex = new Uint8Array(4);
      new DataView(encodedIndex.buffer).setUint32(
        0,
        originalIndex === null ? 0 : order.originalToOrderedIndex[originalIndex]!,
        true,
      );
      return encodedIndex;
    });
    const candidate = makePlanarChunkedDictionaryPageForOrder(
      field,
      order.values,
      indexValues,
      sparseStructure,
      compressionEncoders,
    );
    if (candidate !== undefined &&
        !planarDictionaryMeetsSizeRatio(candidate, rawPage, settings.sizeRatio)) continue;
    bestPage = bestPage === undefined
      ? candidate
      : choosePlanarPage(bestPage, candidate);
  }
  return bestPage;
}
