import { readProtoFields } from '../../dist/protobuf/wire.js';
import { concatBytes, encodeProtoBytes, encodeProtoUint } from '../../dist/protobuf/writer.js';

// Rebuild enclosing messages so each mutation reaches the relevant decoder.
export function* protobufMutations(bytes, message, messages, integerFields = {}) {
  const fields = readProtoFields(bytes);
  // Older Chunked dictionaries store the value encoding directly. Newer ones
  // wrap it with the dictionary item count.
  if (message === 'ChunkDictionary' && !fields.some((field) => field.number === 2 && field.wireType === 0)) {
    message = 'Encoding';
  }
  const present = new Set(fields.map((field) => field.number));
  // Optional fields and alternate variants can also appear in malformed metadata.
  for (const number of Object.keys(messages[message] ?? {}).map(Number)) {
    if (present.has(number)) continue;
    yield concatBytes([bytes, encodeProtoBytes(number, new Uint8Array())]);
    yield concatBytes([bytes, encodeProtoUint(number, 0n)]);
  }
  // Protobuf writers may omit scalar defaults. Check how decoders handle
  // explicit values for those fields as well as fields already present.
  for (const number of integerFields[message] ?? []) {
    if (present.has(number)) continue;
    for (const value of [0n, 1n, 32n]) {
      yield concatBytes([bytes, encodeProtoUint(number, value)]);
    }
    yield concatBytes([bytes, encodeProtoBytes(number, new Uint8Array())]);
  }
  for (let index = 0; index < fields.length; index += 1) {
    const field = fields[index];
    const replace = (replacement) => concatBytes(fields.flatMap((entry, position) =>
      position === index ? (replacement === undefined ? [] : [replacement]) : [entry.encoded]));
    yield replace(undefined);
    // Exercise decoders with a valid protobuf field using the wrong wire type.
    yield replace(field.wireType === 0
      ? encodeProtoBytes(field.number, new Uint8Array())
      : encodeProtoUint(field.number, 0n));
    if (field.wireType === 0) {
      for (const value of [0n, 1n, 2n, 7n, 8n, 16n, 31n, 32n, 63n, 64n, 127n, 128n, 255n]) {
        if (value !== field.integer) yield replace(encodeProtoUint(field.number, value));
      }
    }
    if (field.wireType === 2) {
      if (field.bytes.length > 0) yield replace(encodeProtoBytes(field.number, new Uint8Array()));
      const child = messages[message]?.[field.number];
      if (child !== undefined) {
        for (const changed of protobufMutations(field.bytes, child, messages, integerFields)) {
          yield replace(encodeProtoBytes(field.number, changed));
        }
      } else if (field.bytes.length > 0) {
        // Scalar bytes can be corrupted without changing their length.
        for (const offset of new Set([0, Math.floor(field.bytes.length / 2), field.bytes.length - 1])) {
          const changed = Uint8Array.from(field.bytes);
          changed[offset] ^= 1;
          yield replace(encodeProtoBytes(field.number, changed));
        }
      }
    }
  }
}
