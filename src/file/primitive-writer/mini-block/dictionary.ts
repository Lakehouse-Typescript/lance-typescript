import { LanceError } from '../../../errors.js';
import { concatBytes, encodeProtoBytes, encodeProtoUint } from '../../../protobuf/writer.js';
import { readProtoFields } from '../../../protobuf/wire.js';
import type { LanceFieldDescriptor } from '../../descriptor.js';
import { compressLanceBuffer, type LanceCompressionEncoders } from '../../compression.js';
import type { LanceFileVersion } from '../../footer.js';
import { isVariableWidthType, primitiveBitWidth, primitiveByteWidth } from '../../primitive-reader.js';
import { isNullType } from '../fields.js';
import {
  type MiniBlockFixedWidthValueCodec, encodeMiniBlockInlineBitpackedIndices,
  encodeMiniBlockPage,
} from './page.js';
import { encodedMiniBlockPageSize, miniBlockDictionaryKey } from './variable-dictionary.js';
import { encodePlanarChunkedOutOfLineBuffer } from '../planar/bitpacking.js';
import {
  lanceDictionaryCardinalityLimit, lanceDictionarySettings,
  planarDictionaryValuesCompressionSettings,
} from '../planar/options.js';
import { planarGeneralCompressionEncoding } from '../tensor/compression.js';

export function encodeStableMiniBlockDictionaryPage(
  values: readonly (Uint8Array | null)[],
  field: LanceFieldDescriptor,
  version: LanceFileVersion,
  rawPage: { readonly encoding: Uint8Array; readonly buffers: readonly Uint8Array[] },
  definitionLevels?: readonly number[],
  structuralLayers?: readonly number[],
  compressionEncoders?: LanceCompressionEncoders,
): { readonly encoding: Uint8Array; readonly buffers: readonly Uint8Array[] } | undefined {
  const logicalType = field.logicalType;
  if (isVariableWidthType(logicalType) || isNullType(logicalType) || values.length === 0 ||
      values.length * 4 > 0xffff_ffff) {
    return undefined;
  }

  const settings = lanceDictionarySettings(field);
  if (values.length < settings.minimumValues) return undefined;
  const maximumDictionaryItems = lanceDictionaryCardinalityLimit(values.length, settings);
  if (maximumDictionaryItems === 0) return undefined;

  const valueBits = primitiveBitWidth(logicalType);
  const valueWidth = primitiveByteWidth(logicalType);
  if ((valueBits !== 1 && valueBits !== valueWidth * 8) || valueWidth < 1) return undefined;

  const dictionaryIndex = new Map<string, number>();
  const dictionaryValues: Uint8Array[] = [];
  const indices = new Uint32Array(values.length);
  let dictionaryBytes = 0;
  const maxDictionaryBytes = 8 * 1024 * 1024;
  for (let row = 0; row < values.length; row += 1) {
    const value = values[row];
    if (value === null) continue;
    if (value === undefined || value.byteLength !== valueWidth ||
        (valueBits === 1 && value[0] !== 0 && value[0] !== 1)) {
      throw new LanceError('INTERNAL_ERROR', 'Mini-block dictionary value does not match its scalar width');
    }
    const key = miniBlockDictionaryKey(value);
    let index = dictionaryIndex.get(key);
    if (index === undefined) {
      if (dictionaryValues.length >= maximumDictionaryItems || dictionaryValues.length > 0xffff_ffff) {
        return undefined;
      }
      dictionaryBytes += valueWidth;
      if (!Number.isSafeInteger(dictionaryBytes) || dictionaryBytes > maxDictionaryBytes) return undefined;
      index = dictionaryValues.length;
      dictionaryIndex.set(key, index);
      dictionaryValues.push(value);
    }
    indices[row] = index;
  }

  if (dictionaryValues.length === 0 || dictionaryValues.length >= values.length) return undefined;

  const dictionaryBuffer = new Uint8Array(valueBits === 1
    ? Math.ceil(dictionaryValues.length / 8)
    : dictionaryValues.length * valueWidth);
  if (valueBits === 1) {
    for (let index = 0; index < dictionaryValues.length; index += 1) {
      if (dictionaryValues[index]![0] === 1) {
        dictionaryBuffer[Math.floor(index / 8)]! |= 1 << (index % 8);
      }
    }
  } else {
    for (let index = 0; index < dictionaryValues.length; index += 1) {
      dictionaryBuffer.set(dictionaryValues[index]!, index * valueWidth);
    }
  }

  const makeIndexPage = (valueCodec?: MiniBlockFixedWidthValueCodec) => encodeMiniBlockPage(
    values,
    'uint32',
    version,
    definitionLevels,
    structuralLayers,
    (view, byteOffset, valueIndex) => view.setUint32(byteOffset, indices[valueIndex]!, true),
    valueCodec,
  );
  const indexPages = [makeIndexPage()];
  const indexPackedBits = dictionaryValues.length <= 1
    ? 0
    : Math.ceil(Math.log2(dictionaryValues.length));
  if (indexPackedBits < 32) {
    indexPages.push(makeIndexPage({
      encoding: encodeProtoBytes(5, encodeProtoUint(1, 32n)),
      maxItemsPerChunk: 1024,
      encodeChunk: (startIndex, itemCount) => encodeMiniBlockInlineBitpackedIndices(
        indices,
        startIndex,
        itemCount,
        indexPackedBits,
      ),
    }));
  }
  const flatDictionaryEncoding = encodeProtoBytes(
    1,
    encodeProtoUint(1, BigInt(valueBits)),
  );
  const dictionaryCount = encodeProtoUint(5, BigInt(dictionaryValues.length));
  const makeCandidate = (
    indexPage: { readonly encoding: Uint8Array; readonly buffers: readonly Uint8Array[] },
    dictionaryEncoding: Uint8Array,
    dictionaryData: Uint8Array,
  ) => {
    const outerField = readProtoFields(indexPage.encoding).find((candidate) => candidate.number === 1);
    if (outerField?.wireType !== 2 || outerField.bytes === undefined) {
      throw new LanceError('INTERNAL_ERROR', 'Mini-block index page has no descriptor');
    }
    let insertedDictionaryFields = false;
    const descriptorFields: Uint8Array[] = [];
    for (const descriptorField of readProtoFields(outerField.bytes)) {
      descriptorFields.push(descriptorField.encoded);
      if (descriptorField.number === 3) {
        descriptorFields.push(encodeProtoBytes(4, dictionaryEncoding), dictionaryCount);
        insertedDictionaryFields = true;
      }
    }
    if (!insertedDictionaryFields) {
      throw new LanceError('INTERNAL_ERROR', 'Mini-block index page has no value descriptor');
    }
    return {
      encoding: encodeProtoBytes(1, concatBytes(descriptorFields)),
      buffers: [...indexPage.buffers, dictionaryData],
    };
  };

  const dictionaryItemCandidates: { readonly encoding: Uint8Array; readonly data: Uint8Array }[] = [
    { encoding: flatDictionaryEncoding, data: dictionaryBuffer },
  ];
  // Native bitpacking accepts 8-, 16-, 32-, and 64-bit words.
  if ([8, 16, 32, 64].includes(valueBits)) {
    let packedBits = 0;
    for (const value of dictionaryValues) {
      let word = 0n;
      for (let byte = value.byteLength - 1; byte >= 0; byte -= 1) {
        word = (word << 8n) | BigInt(value[byte]!);
      }
      packedBits = Math.max(packedBits, word === 0n ? 0 : word.toString(2).length);
    }
    if (packedBits < valueBits) {
      const widthBits = valueBits as 8 | 16 | 32 | 64;
      const bitpackedEncoding = encodeProtoBytes(4, concatBytes([
        encodeProtoUint(1, BigInt(valueBits)),
        encodeProtoBytes(3, encodeProtoBytes(1, encodeProtoUint(1, BigInt(packedBits)))),
      ]));
      const bitpackedBuffer = encodePlanarChunkedOutOfLineBuffer(
        dictionaryBuffer,
        dictionaryValues.length,
        widthBits,
        packedBits,
      );
      dictionaryItemCandidates.push({ encoding: bitpackedEncoding, data: bitpackedBuffer });
    }
  }
  let candidate: ReturnType<typeof makeCandidate> | undefined;
  let candidateSize: number | undefined;
  const dictionaryCompression = planarDictionaryValuesCompressionSettings(field);
  const encoder = dictionaryCompression === undefined || compressionEncoders === undefined
    ? undefined
    : dictionaryCompression.scheme === 'lz4'
      ? compressionEncoders.lz4
      : compressionEncoders.zstd;
  for (const indexPage of indexPages) {
    for (const dictionaryItem of dictionaryItemCandidates) {
      const pageCandidate = makeCandidate(indexPage, dictionaryItem.encoding, dictionaryItem.data);
      const pageSize = encodedMiniBlockPageSize(pageCandidate, values.length);
      if (candidateSize === undefined || pageSize < candidateSize) {
        candidate = pageCandidate;
        candidateSize = pageSize;
      }
      if (encoder !== undefined && dictionaryItem.data.byteLength > 0) {
        const compressedCandidate = makeCandidate(
          indexPage,
          planarGeneralCompressionEncoding(dictionaryCompression!.scheme, dictionaryItem.encoding),
          compressLanceBuffer(
            compressionEncoders,
            dictionaryCompression!.scheme,
            dictionaryItem.data,
            dictionaryCompression!.level,
          ),
        );
        const compressedSize = encodedMiniBlockPageSize(compressedCandidate, values.length);
        if (compressedSize < candidateSize!) {
          candidate = compressedCandidate;
          candidateSize = compressedSize;
        }
      }
    }
  }
  if (candidate === undefined) {
    throw new LanceError('INTERNAL_ERROR', 'Mini-block dictionary has no item encoding candidate');
  }
  const denominator = 1_000_000_000n;
  const ratioNumerator = BigInt(Math.floor(settings.sizeRatio * Number(denominator)));
  return BigInt(encodedMiniBlockPageSize(candidate, values.length)) * denominator <=
    BigInt(encodedMiniBlockPageSize(rawPage, values.length)) * ratioNumerator
    ? candidate
    : undefined;
}
