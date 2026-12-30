import { LanceError } from '../../../errors.js';
import { encodeProtoBytes, encodeProtoUint } from '../../../protobuf/writer.js';
import type { LanceFieldDescriptor } from '../../descriptor.js';
import type { LanceCompressionEncoders } from '../../compression.js';
import type { LanceFileVersion } from '../../footer.js';
import { primitiveBitWidth } from '../../primitive-reader.js';
import { encodeMiniBlockByteStreamSplitPage, encodeMiniBlockPage } from './page.js';
import { encodeMiniBlockRlePageCandidates } from './rle.js';
import { encodeStableMiniBlockDictionaryPage } from './dictionary.js';
import { encodedMiniBlockPageSize } from './variable-dictionary.js';
import { encodePlanarDictionaryInlineBitpackingBuffer } from '../planar/bitpacking.js';
import { planarByteStreamSplitMode, planarByteStreamSplitShouldUse } from '../planar/options.js';
import { isPlanarIntegerBitpackingType } from '../planar/integer.js';

export function encodeStableMiniBlockPage(
  values: readonly (Uint8Array | null)[],
  field: LanceFieldDescriptor,
  version: LanceFileVersion,
  definitionLevels?: readonly number[],
  structuralLayers?: readonly number[],
  compressionEncoders?: LanceCompressionEncoders,
): { readonly encoding: Uint8Array; readonly buffers: readonly Uint8Array[] } {
  const plain = encodeMiniBlockPage(values, field.logicalType, version, definitionLevels, structuralLayers);
  let selected = plain;
  for (const candidate of encodeMiniBlockRlePageCandidates(
    values,
    field.logicalType,
    version,
    definitionLevels,
    structuralLayers,
  )) {
    if (encodedMiniBlockPageSize(candidate, values.length) < encodedMiniBlockPageSize(selected, values.length)) {
      selected = candidate;
    }
  }

  const valueBits = primitiveBitWidth(field.logicalType);
  if (values.length >= 1024 && isPlanarIntegerBitpackingType(field.logicalType) &&
      (valueBits === 8 || valueBits === 16 || valueBits === 32 || valueBits === 64)) {
    const width = valueBits as 8 | 16 | 32 | 64;
    let packedBits = 0;
    for (const value of values) {
      if (value === null) continue;
      for (let byte = value.byteLength - 1; byte >= 0; byte -= 1) {
        if (value[byte] === 0) continue;
        packedBits = Math.max(packedBits, byte * 8 + 32 - Math.clz32(value[byte]!));
        break;
      }
      if (packedBits === width) break;
    }
    if (packedBits > 0 && packedBits < width) {
      const zero = new Uint8Array(width / 8);
      const candidate = encodeMiniBlockPage(values, field.logicalType, version, definitionLevels, structuralLayers,
        undefined, {
          encoding: encodeProtoBytes(5, encodeProtoUint(1, BigInt(width))),
          maxItemsPerChunk: 1024,
          encodeChunk: (start, count) => encodePlanarDictionaryInlineBitpackingBuffer(
            values.slice(start, start + count).map((value) => value ?? zero), width, packedBits,
          ),
        });
      if (encodedMiniBlockPageSize(candidate, values.length) < encodedMiniBlockPageSize(selected, values.length)) {
        selected = candidate;
      }
    }
  }

  const dictionary = encodeStableMiniBlockDictionaryPage(
    values,
    field,
    version,
    plain,
    definitionLevels,
    structuralLayers,
    compressionEncoders,
  );
  if (dictionary !== undefined &&
      encodedMiniBlockPageSize(dictionary, values.length) < encodedMiniBlockPageSize(selected, values.length)) {
    selected = dictionary;
  }

  const bssMode = planarByteStreamSplitMode(field);
  if (bssMode === 'on' && valueBits !== 32 && valueBits !== 64) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Stable ByteStreamSplit writing requires 32- or 64-bit scalar values');
  }
  if (bssMode !== 'off' && planarByteStreamSplitShouldUse(field, values, primitiveBitWidth(field.logicalType))) {
    const candidate = encodeMiniBlockByteStreamSplitPage(
      values,
      field.logicalType,
      version,
      definitionLevels,
      structuralLayers,
    );
    if (candidate !== undefined && (bssMode === 'on' ||
        encodedMiniBlockPageSize(candidate, values.length) < encodedMiniBlockPageSize(selected, values.length))) {
      selected = candidate;
    }
  }
  return selected;
}
