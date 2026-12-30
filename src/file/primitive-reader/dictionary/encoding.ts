import { LanceError } from '../../../errors.js';
import { asBytes, asInteger, readProtoFields } from '../../../protobuf/wire.js';
import { generalBlockChild } from './general.js';
import { planarEncodingVariant } from '../planar/encoding.js';

export function planarDictionaryUsesByteStreamSplit(encoding: Uint8Array): boolean {
  let current = encoding;
  for (let depth = 0; depth < 64; depth += 1) {
    const variant = planarEncodingVariant(current, 'Planar Chunked dictionary encoding');
    if (variant.number === 9) return true;
    if (variant.number !== 10) return false;
    current = generalBlockChild(variant.value).values;
  }
  throw new LanceError('CORRUPT_FILE', 'Planar Chunked dictionary encoding is too deeply nested');
}

export function planarDictionaryUsesGeneralBitpacking(encoding: Uint8Array): boolean {
  let current = encoding;
  let depth = 0;
  while (depth < 64) {
    const variant = planarEncodingVariant(current, 'Planar Chunked dictionary encoding');
    if (variant.number === 4 || variant.number === 5) return depth > 0;
    if (variant.number !== 10) return false;
    current = generalBlockChild(variant.value).values;
    depth += 1;
  }
  throw new LanceError('CORRUPT_FILE', 'Planar Chunked dictionary encoding is too deeply nested');
}

export function planarDictionaryUsesFramedRle(encoding: Uint8Array): boolean {
  let current = encoding;
  let depth = 0;
  while (depth < 64) {
    const variant = planarEncodingVariant(current, 'Planar Chunked dictionary encoding');
    if (variant.number === 8) {
      if (depth > 0) return true;
      const lengths = readProtoFields(variant.value).find((field) => field.number === 2);
      if (lengths === undefined) return false;
      let child = planarEncodingVariant(asBytes(lengths, 'Planar dictionary RLE lengths'), 'Planar dictionary RLE lengths');
      if (child.number === 10) {
        child = planarEncodingVariant(generalBlockChild(child.value).values, 'Planar dictionary RLE lengths');
      }
      if (child.number !== 1 && child.number !== 4) return false;
      const bits = readProtoFields(child.value).find((field) => field.number === 1);
      return bits !== undefined && (asInteger(bits, 'Planar dictionary RLE length width') === 8n ||
        asInteger(bits, 'Planar dictionary RLE length width') === 16n);
    }
    if (variant.number !== 10) return false;
    current = generalBlockChild(variant.value).values;
    depth += 1;
  }
  throw new LanceError('CORRUPT_FILE', 'Planar Chunked dictionary encoding is too deeply nested');
}

export function validatePlanarDictionaryVariableEncoding(encoding: Uint8Array): void {
  const variable = planarEncodingVariant(encoding, 'Planar Chunked dictionary Variable encoding');
  if (variable.number !== 2) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Planar Chunked dictionary FSST values must use Variable encoding');
  }
  let offsetsEncoding: Uint8Array | undefined;
  let hasValueCompression = false;
  for (const field of readProtoFields(variable.value)) {
    if (field.number === 1) offsetsEncoding = asBytes(field, 'Planar Chunked dictionary Variable offsets');
    else if (field.number === 2) hasValueCompression = true;
  }
  if (offsetsEncoding === undefined || hasValueCompression) {
    throw new LanceError('CORRUPT_FILE', 'Planar Chunked dictionary Variable descriptor is incomplete or compressed');
  }
  const offsets = planarEncodingVariant(offsetsEncoding, 'Planar Chunked dictionary offset codec');
  if (offsets.number === 1) {
    for (const field of readProtoFields(offsets.value)) {
      if (field.number === 2) {
        throw new LanceError('CORRUPT_FILE', 'Planar Chunked dictionary offsets cannot use direct buffer compression');
      }
    }
  } else if (![3, 4, 5, 7, 8, 10, 14, 15].includes(offsets.number)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Planar Chunked dictionary uses an unsupported offset codec');
  }
}
