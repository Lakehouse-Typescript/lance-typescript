import { LanceError } from '../errors.js';

const utf8Decoder = new TextDecoder('utf-8', { fatal: true, ignoreBOM: true });

export interface ProtoField {
  readonly number: number;
  readonly wireType: 0 | 1 | 2 | 5;
  readonly integer?: bigint;
  readonly bytes?: Uint8Array;
  readonly encoded: Uint8Array;
}

function readVarint(bytes: Uint8Array, offset: number): [bigint, number] {
  let value = 0n;
  let shift = 0n;
  for (let index = 0; index < 10; index += 1) {
    const byte = bytes[offset];
    if (byte === undefined) {
      throw new LanceError('CORRUPT_FILE', 'Truncated protobuf varint');
    }
    offset += 1;
    if (index === 9 && (byte & 0xfe) !== 0) {
      throw new LanceError('CORRUPT_FILE', 'Protobuf varint exceeds 64 bits');
    }
    value |= BigInt(byte & 0x7f) << shift;
    if ((byte & 0x80) === 0) {
      return [value, offset];
    }
    shift += 7n;
  }
  throw new LanceError('CORRUPT_FILE', 'Protobuf varint exceeds 64 bits');
}

export function readPackedVarints(bytes: Uint8Array): bigint[] {
  const values: bigint[] = [];
  let offset = 0;
  while (offset < bytes.byteLength) {
    const [value, nextOffset] = readVarint(bytes, offset);
    values.push(value);
    offset = nextOffset;
  }
  return values;
}

export function readProtoFields(bytes: Uint8Array): ProtoField[] {
  const fields: ProtoField[] = [];
  let offset = 0;
  while (offset < bytes.byteLength) {
    const start = offset;
    const [tag, afterTag] = readVarint(bytes, offset);
    offset = afterTag;
    const number = Number(tag >> 3n);
    const wireType = Number(tag & 7n);
    if (number < 1 || number > 536_870_911 || number >= 19_000 && number <= 19_999) {
      throw new LanceError('CORRUPT_FILE', 'Invalid protobuf field number');
    }
    if (wireType === 0) {
      const [integer, afterValue] = readVarint(bytes, offset);
      offset = afterValue;
      fields.push({ number, wireType, integer, encoded: bytes.subarray(start, offset) });
    } else if (wireType === 1 || wireType === 5) {
      const width = wireType === 1 ? 8 : 4;
      if (offset + width > bytes.byteLength) {
        throw new LanceError('CORRUPT_FILE', 'Truncated protobuf fixed-width field');
      }
      offset += width;
      fields.push({ number, wireType, bytes: bytes.subarray(offset - width, offset), encoded: bytes.subarray(start, offset) });
    } else if (wireType === 2) {
      const [length, afterLength] = readVarint(bytes, offset);
      if (length > BigInt(Number.MAX_SAFE_INTEGER)) {
        throw new LanceError('CORRUPT_FILE', 'Protobuf field is too large');
      }
      offset = afterLength;
      const end = offset + Number(length);
      if (end > bytes.byteLength) {
        throw new LanceError('CORRUPT_FILE', 'Truncated protobuf byte field');
      }
      fields.push({ number, wireType, bytes: bytes.subarray(offset, end), encoded: bytes.subarray(start, end) });
      offset = end;
    } else {
      throw new LanceError('UNSUPPORTED_FEATURE', `Unsupported protobuf wire type ${wireType}`);
    }
  }
  return fields;
}

export function asInteger(field: ProtoField, name: string): bigint {
  if (field.wireType !== 0 || field.integer === undefined) {
    throw new LanceError('CORRUPT_FILE', `Protobuf ${name} must be a varint`);
  }
  return field.integer;
}

export function asBytes(field: ProtoField, name: string): Uint8Array {
  if (field.wireType !== 2 || field.bytes === undefined) {
    throw new LanceError('CORRUPT_FILE', `Protobuf ${name} must be length-delimited`);
  }
  return field.bytes;
}

export function asString(field: ProtoField, name: string): string {
  try {
    return utf8Decoder.decode(asBytes(field, name));
  } catch (error) {
    if (error instanceof LanceError) {
      throw error;
    }
    throw new LanceError('CORRUPT_FILE', `Protobuf ${name} is not valid UTF-8`, {
      cause: error,
    });
  }
}
