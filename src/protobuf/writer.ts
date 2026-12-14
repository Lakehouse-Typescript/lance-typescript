import { LanceError } from '../errors.js';

function encodeVarint(value: bigint): Uint8Array {
  if (value < 0n || value > 0xffff_ffff_ffff_ffffn) {
    throw new LanceError('INVALID_ARGUMENT', 'Protobuf varint is outside uint64');
  }
  const bytes: number[] = [];
  let remaining = value;
  while (remaining >= 0x80n) {
    bytes.push(Number(remaining & 0x7fn) | 0x80);
    remaining >>= 7n;
  }
  bytes.push(Number(remaining));
  return Uint8Array.from(bytes);
}

export function encodeProtoUint(field: number, value: bigint): Uint8Array {
  return concatBytes([
    encodeVarint(BigInt(field) << 3n),
    encodeVarint(value),
  ]);
}

export function encodeProtoInt32(field: number, value: number): Uint8Array {
  if (!Number.isInteger(value) || value < -0x8000_0000 || value > 0x7fff_ffff) {
    throw new LanceError('INVALID_ARGUMENT', 'Protobuf int32 is out of range');
  }
  return encodeProtoUint(field, BigInt.asUintN(64, BigInt(value)));
}

export function encodeProtoBytes(field: number, value: Uint8Array): Uint8Array {
  return concatBytes([
    encodeVarint((BigInt(field) << 3n) | 2n),
    encodeVarint(BigInt(value.byteLength)),
    value,
  ]);
}

export function encodeProtoString(field: number, value: string): Uint8Array {
  return encodeProtoBytes(field, new TextEncoder().encode(value));
}

export function encodePackedUint64(field: number, values: readonly bigint[]): Uint8Array {
  if (values.length === 0) {
    return new Uint8Array(0);
  }
  return encodeProtoBytes(field, concatBytes(values.map(encodeVarint)));
}

export function concatBytes(chunks: readonly Uint8Array[]): Uint8Array {
  let length = 0;
  for (const chunk of chunks) {
    length += chunk.byteLength;
    if (!Number.isSafeInteger(length)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Encoded metadata is too large');
    }
  }
  const result = new Uint8Array(length);
  let offset = 0;
  for (const chunk of chunks) {
    result.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return result;
}
