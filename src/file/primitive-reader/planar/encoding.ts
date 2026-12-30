import { LanceError } from '../../../errors.js';
import { asBytes, asInteger, readProtoFields } from '../../../protobuf/wire.js';

export function planarEncodingVariant(
  bytes: Uint8Array,
  label: string,
): { readonly number: number; readonly value: Uint8Array } {
  const variants = readProtoFields(bytes).filter((field) => field.number >= 1 && field.number <= 20);
  if (variants.length !== 1) {
    throw new LanceError('CORRUPT_FILE', `${label} must contain exactly one Planar compression variant`);
  }
  return { number: variants[0]!.number, value: asBytes(variants[0]!, label) };
}

export function planarBitpackingWidths(bytes: Uint8Array, label: string): {
  readonly bits: bigint | undefined;
  readonly packedBits: bigint | undefined;
  readonly hasBufferCompression: boolean;
} {
  let bits: bigint | undefined;
  let packedBits: bigint | undefined;
  let hasBufferCompression = false;
  for (const field of readProtoFields(bytes)) {
    if (field.number === 1) bits = asInteger(field, `${label} value width`);
    else if (field.number === 2) hasBufferCompression = true;
    else if (field.number === 3) {
      if (field.wireType === 0) {
        packedBits = asInteger(field, `${label} packed width`);
      } else {
        const values = planarEncodingVariant(asBytes(field, `${label} values`), `${label} values`);
        if (values.number !== 1) {
          throw new LanceError('UNSUPPORTED_FEATURE', `${label} packed values must use Flat encoding`);
        }
        for (const flatField of readProtoFields(values.value)) {
          if (flatField.number === 1) packedBits = asInteger(flatField, `${label} packed width`);
          else if (flatField.number === 2) hasBufferCompression = true;
        }
      }
    }
  }
  return { bits, packedBits, hasBufferCompression };
}

export function planarByteStreamSplitWidth(bytes: Uint8Array, label: string): bigint | undefined {
  let bits: bigint | undefined;
  for (const field of readProtoFields(bytes)) {
    if (field.number !== 1) continue;
    if (field.wireType === 0) {
      bits = asInteger(field, `${label} width`);
    } else {
      const values = planarEncodingVariant(asBytes(field, `${label} values`), `${label} values`);
      if (values.number !== 1) {
        throw new LanceError('UNSUPPORTED_FEATURE', `${label} values must use Flat encoding`);
      }
      for (const flatField of readProtoFields(values.value)) {
        if (flatField.number === 1) bits = asInteger(flatField, `${label} width`);
        else if (flatField.number === 2) {
          throw new LanceError('UNSUPPORTED_FEATURE', `${label} Flat values cannot use buffer compression`);
        }
      }
    }
  }
  return bits;
}
