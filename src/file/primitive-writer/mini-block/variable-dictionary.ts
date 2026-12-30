import { LanceError } from '../../../errors.js';
import {
  concatBytes, encodePackedUint64, encodeProtoBytes, encodeProtoString, encodeProtoUint,
} from '../../../protobuf/writer.js';
import { readProtoFields } from '../../../protobuf/wire.js';
import type { LanceFieldDescriptor } from '../../descriptor.js';
import { compressLanceBuffer, type LanceCompressionEncoders } from '../../compression.js';
import type { LanceFileVersion } from '../../footer.js';
import { variableOffsetBits } from '../../primitive-reader.js';
import { PAGE_LAYOUT_TYPE } from '../page-layout.js';
import { encodeMiniBlockInlineBitpackedIndices, encodeMiniBlockPage } from './page.js';
import { encodeVariableMiniBlockPage } from './variable.js';
import {
  encodePlanarChunkedOutOfLineBuffer, encodePlanarDictionaryInlineBitpackingBuffer,
  planarChunkedPackedBitWidth, writePlanarLittleEndianWord,
} from '../planar/bitpacking.js';
import {
  lanceDictionaryCardinalityLimit, lanceDictionarySettings,
  planarDictionaryValuesCompressionSettings,
} from '../planar/options.js';
import { planarGeneralCompressionEncoding } from '../tensor/compression.js';

export function miniBlockDictionaryKey(bytes: Uint8Array): string {
  const chunks: string[] = [];
  const chunkSize = 16_384;
  for (let start = 0; start < bytes.byteLength; start += chunkSize) {
    chunks.push(String.fromCharCode(...bytes.subarray(start, start + chunkSize)));
  }
  return chunks.join('');
}

export function encodedMiniBlockPageSize(page: {
  readonly encoding: Uint8Array;
  readonly buffers: readonly Uint8Array[];
}, numRows: number): number {
  let size = 0;
  for (const buffer of page.buffers) {
    size += Math.ceil(buffer.byteLength / 64) * 64;
    if (!Number.isSafeInteger(size)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Mini-block page is too large for this runtime');
    }
  }

  const maxOffset = 0xffff_ffff_ffff_ffffn;
  const offsets = encodePackedUint64(1, page.buffers.map(() => maxOffset));
  const sizes = encodePackedUint64(2, page.buffers.map((buffer) => BigInt(buffer.byteLength)));
  const any = concatBytes([
    encodeProtoString(1, PAGE_LAYOUT_TYPE),
    encodeProtoBytes(2, page.encoding),
  ]);
  const direct = encodeProtoBytes(1, any);
  const descriptor = encodeProtoBytes(4, encodeProtoBytes(2, direct));
  const rows = numRows === 0 ? new Uint8Array(0) : encodeProtoUint(3, BigInt(numRows));
  const pageMetadata = concatBytes([offsets, sizes, rows, descriptor]);
  return size + encodeProtoBytes(2, pageMetadata).byteLength;
}

export function encodeVariableDictionaryMiniBlockPage(
  values: readonly (Uint8Array | null)[],
  field: LanceFieldDescriptor,
  version: LanceFileVersion,
  compressionEncoders?: LanceCompressionEncoders,
): { readonly encoding: Uint8Array; readonly buffers: readonly Uint8Array[] } | undefined {
  const logicalType = field.logicalType;
  const offsetBits = variableOffsetBits(logicalType);
  const offsetWidth = offsetBits / 8;
  const dictionaryIndex = new Map<string, number>();
  const dictionaryValues: Uint8Array[] = [];
  const indices = new Array<number>(values.length);
  let dictionaryBytes = 0;
  const settings = lanceDictionarySettings(field);
  const maxDictionaryItems = lanceDictionaryCardinalityLimit(values.length, settings);
  if (values.length < settings.minimumValues || maxDictionaryItems === 0) return undefined;
  const maxDictionaryBytes = 8 * 1024 * 1024;

  for (let row = 0; row < values.length; row += 1) {
    const value = values[row]!;
    if (value === null) {
      indices[row] = 0;
      continue;
    }
    const key = miniBlockDictionaryKey(value!);
    let index = dictionaryIndex.get(key);
    if (index === undefined) {
      if (dictionaryValues.length >= maxDictionaryItems) return undefined;
      dictionaryBytes += value!.byteLength;
      if (!Number.isSafeInteger(dictionaryBytes) || dictionaryBytes > maxDictionaryBytes) return undefined;
      index = dictionaryValues.length;
      dictionaryIndex.set(key, index);
      dictionaryValues.push(value!);
    }
    indices[row] = index;
  }

  if (dictionaryValues.length === 0 || dictionaryValues.length >= values.length) return undefined;
  if (offsetBits === 32 && dictionaryBytes > 0x7fff_ffff) return undefined;

  const supportsGenericOffsets = version.major === 2 && version.minor >= 3;
  const makeUnsignedBlockCandidates = (
    values: readonly number[],
    includeGeneric: boolean,
  ): { readonly encoding: Uint8Array; readonly bytes: Uint8Array }[] => {
    const valueBytes = values.map((value) => {
      const bytes = new Uint8Array(offsetWidth);
      writePlanarLittleEndianWord(bytes, 0, offsetWidth, BigInt(value));
      return bytes;
    });
    const flatBytes = concatBytes(valueBytes);
    const candidates: { readonly encoding: Uint8Array; readonly bytes: Uint8Array }[] = [{
      encoding: encodeProtoBytes(1, encodeProtoUint(1, BigInt(offsetBits))),
      bytes: flatBytes,
    }];
    if (!includeGeneric) return candidates;

    const allEqual = values.every((value) => value === values[0]);
    if (allEqual) {
      candidates.push({
        encoding: encodeProtoBytes(3, encodeProtoBytes(1, valueBytes[0]!)),
        bytes: new Uint8Array(0),
      });
    }
    if (values.length >= 2) {
      const rangeStart = values[0]!;
      const rangeStep = values[1]! - rangeStart;
      if (rangeStep > 0 && values.every((value, index) => value === rangeStart + rangeStep * index)) {
        candidates.push({
          encoding: encodeProtoBytes(14, concatBytes([
            encodeProtoUint(1, BigInt(offsetBits)),
            encodeProtoUint(2, BigInt(rangeStart)),
            encodeProtoUint(3, BigInt(rangeStep)),
          ])),
          bytes: new Uint8Array(0),
        });
      }
    }
    const packedBits = planarChunkedPackedBitWidth(valueBytes, offsetBits);
    if (packedBits !== undefined && packedBits > 0 && packedBits < offsetBits) {
      const bitpackingWidth = offsetBits as 32 | 64;
      candidates.push({
        encoding: encodeProtoBytes(5, encodeProtoUint(1, BigInt(offsetBits))),
        bytes: encodePlanarDictionaryInlineBitpackingBuffer(valueBytes, bitpackingWidth, packedBits),
      });
      candidates.push({
        encoding: encodeProtoBytes(4, concatBytes([
          encodeProtoUint(1, BigInt(offsetBits)),
          encodeProtoBytes(3, encodeProtoBytes(1, encodeProtoUint(1, BigInt(packedBits)))),
        ])),
        bytes: encodePlanarChunkedOutOfLineBuffer(
          flatBytes,
          values.length,
          bitpackingWidth,
          packedBits,
        ),
      });
    }
    return candidates;
  };
  const makeOffsetCandidates = (entries: readonly Uint8Array[]) => {
    const itemOffsets = [0];
    for (const value of entries) itemOffsets.push(itemOffsets.at(-1)! + value.byteLength);
    const candidates = makeUnsignedBlockCandidates(itemOffsets, supportsGenericOffsets);
    if (supportsGenericOffsets && entries.length >= 2) {
      const deltas = entries.map((value) => value.byteLength);
      for (const deltaCandidate of makeUnsignedBlockCandidates(deltas, true)) {
        candidates.push({
          encoding: encodeProtoBytes(15, concatBytes([
            encodeProtoUint(1, BigInt(offsetBits)),
            encodeProtoUint(2, 0n),
            encodeProtoBytes(3, deltaCandidate.encoding),
          ])),
          bytes: deltaCandidate.bytes,
        });
      }
    }
    return candidates;
  };

  const makeDictionaryBuffer = (
    entries: readonly Uint8Array[],
    encodedOffsets: Uint8Array,
  ): Uint8Array | undefined => {
    let encodedBytes = 0;
    for (const value of entries) {
      encodedBytes += value.byteLength;
      if (!Number.isSafeInteger(encodedBytes) ||
        (offsetBits === 32 && encodedBytes > 0x7fff_ffff)) {
        return undefined;
      }
    }
    const headerBytes = offsetWidth * 2;
    const bytesStart = headerBytes + encodedOffsets.byteLength;
    const bufferLength = bytesStart + encodedBytes;
    if (!Number.isSafeInteger(bufferLength) || bufferLength > 0xffff_ffff ||
      (offsetBits === 32 && bytesStart > 0xffff_ffff)) {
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
    let valueBufferOffset = bytesStart;
    for (let item = 0; item < entries.length; item += 1) {
      const value = entries[item]!;
      buffer.set(value, valueBufferOffset);
      valueBufferOffset += value.byteLength;
    }
    return buffer;
  };

  const writeIndex = (view: DataView, offset: number, index: number): void => {
    view.setUint32(offset, indices[index]!, true);
  };
  let indexPage = encodeMiniBlockPage(values, 'uint32', version, undefined, undefined, writeIndex);
  const packedBits = dictionaryValues.length <= 1 ? 0 : Math.ceil(Math.log2(dictionaryValues.length));
  if (values.length >= 1024 && packedBits < 32) {
    const indexValues = Uint32Array.from(indices);
    const packed = encodeMiniBlockPage(values, 'uint32', version, undefined, undefined, writeIndex, {
      encoding: encodeProtoBytes(5, encodeProtoUint(1, 32n)),
      maxItemsPerChunk: 1024,
      encodeChunk: (start, count) => encodeMiniBlockInlineBitpackedIndices(indexValues, start, count, packedBits),
    });
    if (encodedMiniBlockPageSize(packed, values.length) < encodedMiniBlockPageSize(indexPage, values.length)) {
      indexPage = packed;
    }
  }
  const makePage = (valueEncoding: Uint8Array, valuesBuffer: Uint8Array) => {
    const layout = readProtoFields(indexPage.encoding)[0]!;
    if (layout.wireType !== 2 || layout.bytes === undefined) {
      throw new LanceError('INTERNAL_ERROR', 'Mini-block index page has no descriptor');
    }
    const fields: Uint8Array[] = [];
    for (const field of readProtoFields(layout.bytes)) {
      fields.push(field.encoded);
      if (field.number === 3) {
        fields.push(encodeProtoBytes(4, valueEncoding), encodeProtoUint(5, BigInt(dictionaryValues.length)));
      }
    }
    return { encoding: encodeProtoBytes(1, concatBytes(fields)), buffers: [...indexPage.buffers, valuesBuffer] };
  };

  const candidates: { readonly encoding: Uint8Array; readonly buffers: readonly Uint8Array[] }[] = [];
  const dictionaryCompression = version.major === 2 && version.minor >= 1 && version.minor <= 2
    ? planarDictionaryValuesCompressionSettings(field)
    : undefined;
  const dictionaryEncoder = dictionaryCompression === undefined || compressionEncoders === undefined
    ? undefined
    : dictionaryCompression.scheme === 'lz4'
      ? compressionEncoders.lz4
      : compressionEncoders.zstd;
  // Dictionary items are decoded as blocks, where FSST is unavailable in Lance 2.1 and 2.2.
  const addDictionaryCandidates = (entries: readonly Uint8Array[]): void => {
    for (const offsetCandidate of makeOffsetCandidates(entries)) {
      const dictionaryBuffer = makeDictionaryBuffer(entries, offsetCandidate.bytes);
      if (dictionaryBuffer === undefined) continue;
      const variableDictionary = encodeProtoBytes(2, encodeProtoBytes(1, offsetCandidate.encoding));
      const dictionaryEncoding = variableDictionary;
      candidates.push(makePage(dictionaryEncoding, dictionaryBuffer));
      if (dictionaryEncoder !== undefined && dictionaryBuffer.byteLength > 0) {
        candidates.push(makePage(
          planarGeneralCompressionEncoding(dictionaryCompression!.scheme, dictionaryEncoding),
          compressLanceBuffer(
            compressionEncoders,
            dictionaryCompression!.scheme,
            dictionaryBuffer,
            dictionaryCompression!.level,
          ),
        ));
      }
    }
  };
  addDictionaryCandidates(dictionaryValues);
  const best = candidates.reduce<typeof candidates[number] | undefined>((selected, candidate) =>
    selected === undefined || encodedMiniBlockPageSize(candidate, values.length) <
      encodedMiniBlockPageSize(selected, values.length)
      ? candidate
      : selected, undefined);
  const rawPage = encodeVariableMiniBlockPage(values, logicalType, version);
  return best !== undefined &&
    encodedMiniBlockPageSize(best, values.length) <=
      encodedMiniBlockPageSize(rawPage, values.length) * settings.sizeRatio
    ? best
    : undefined;
}
