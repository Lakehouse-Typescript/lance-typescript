import { LanceError } from '../errors.js';

const encoder = new TextEncoder();
const decoder = new TextDecoder('utf-8', { fatal: true, ignoreBOM: true });
const MAX_ENTRY_LENGTH = 0x0fff_ffff;
const MAX_CONTAINER_COUNT = 0x1fff_ffff;
const MAX_NESTING_DEPTH = 512;
const EMPTY_BYTES = new Uint8Array(0);

type JsonInputValue = null | boolean | string | number | bigint | JsonInputValue[] | Map<string, JsonInputValue>;

interface JsonbEntry {
  readonly type: number;
  readonly payload: Uint8Array;
}

class JsonbObject {
  constructor(readonly entries: readonly (readonly [string, JsonbValue])[]) {}
}

type JsonbValue = null | boolean | string | number | bigint | JsonbValue[] | JsonbObject;

class ExtendedJsonParser {
  private offset = 0;

  constructor(private readonly text: string) {}

  parse(): JsonInputValue {
    this.skipWhitespace();
    if (this.offset === this.text.length) return null;
    const value = this.parseValue();
    this.skipWhitespace();
    if (this.offset !== this.text.length) this.fail('Unexpected content after the JSON value');
    return value;
  }

  private parseValue(): JsonInputValue {
    this.skipWhitespace();
    const char = this.text[this.offset];
    if (char === '{') return this.parseObject();
    if (char === '[') return this.parseArray();
    if (char === '"' || char === "'") return this.parseString();
    return this.parseAtom();
  }

  private parseObject(): Map<string, JsonInputValue> {
    this.offset += 1;
    const entries = new Map<string, JsonInputValue>();
    this.skipWhitespace();
    if (this.text[this.offset] === '}') {
      this.offset += 1;
      return entries;
    }
    while (true) {
      this.skipWhitespace();
      const char = this.text[this.offset];
      const key = char === '"' || char === "'" ? this.parseString() : this.parseBareKey();
      if (entries.has(key)) this.fail(`Duplicate object key ${JSON.stringify(key)}`);
      this.skipWhitespace();
      if (this.text[this.offset] !== ':') this.fail('Expected a colon after the object key');
      this.offset += 1;
      entries.set(key, this.parseValue());
      this.skipWhitespace();
      if (this.text[this.offset] === '}') {
        this.offset += 1;
        return entries;
      }
      if (this.text[this.offset] !== ',') this.fail('Expected a comma or closing brace in the object');
      this.offset += 1;
      this.skipWhitespace();
      if (this.text[this.offset] === '}') {
        this.offset += 1;
        return entries;
      }
    }
  }

  private parseArray(): JsonInputValue[] {
    this.offset += 1;
    const values: JsonInputValue[] = [];
    this.skipWhitespace();
    if (this.text[this.offset] === ']') {
      this.offset += 1;
      return values;
    }
    while (true) {
      this.skipWhitespace();
      if (this.text[this.offset] === ',') {
        values.push(null);
        this.offset += 1;
        this.skipWhitespace();
        if (this.text[this.offset] === ']') {
          values.push(null);
          this.offset += 1;
          return values;
        }
        continue;
      }
      values.push(this.parseValue());
      this.skipWhitespace();
      if (this.text[this.offset] === ']') {
        this.offset += 1;
        return values;
      }
      if (this.text[this.offset] !== ',') this.fail('Expected a comma or closing bracket in the array');
      this.offset += 1;
      this.skipWhitespace();
      if (this.text[this.offset] === ']') {
        values.push(null);
        this.offset += 1;
        return values;
      }
    }
  }

  private parseString(): string {
    const quote = this.text[this.offset]!;
    this.offset += 1;
    let value = '';
    while (this.offset < this.text.length) {
      const char = this.text[this.offset++]!;
      if (char === quote) {
        assertUnicodeScalarString(value, 'JSON string');
        return value;
      }
      if (char === '\\') {
        if (this.offset >= this.text.length) this.fail('Unterminated escape sequence');
        const escaped = this.text[this.offset++]!;
        if (escaped === '\n') continue;
        if (escaped === '\r') {
          if (this.text[this.offset] === '\n') this.offset += 1;
          continue;
        }
        switch (escaped) {
          case '"': value += '"'; continue;
          case "'": value += "'"; continue;
          case '\\': value += '\\'; continue;
          case '/': value += '/'; continue;
          case 'b': value += '\b'; continue;
          case 'f': value += '\f'; continue;
          case 'n': value += '\n'; continue;
          case 'r': value += '\r'; continue;
          case 't': value += '\t'; continue;
          case 'v': value += '\v'; continue;
          case '0':
            if (/\d/u.test(this.text[this.offset] ?? '')) this.fail('Octal string escapes are not supported');
            value += '\0';
            continue;
          case 'x': value += String.fromCharCode(this.readHexEscape(2)); continue;
          case 'u': {
            if (this.text[this.offset] === '{') {
              this.offset += 1;
              const start = this.offset;
              while (/[0-9a-f]/iu.test(this.text[this.offset] ?? '')) this.offset += 1;
              if (this.offset === start || this.text[this.offset] !== '}') this.fail('Invalid Unicode code point escape');
              const codePoint = Number.parseInt(this.text.slice(start, this.offset), 16);
              this.offset += 1;
              if (codePoint > 0x10ffff || (codePoint >= 0xd800 && codePoint <= 0xdfff)) {
                this.fail('Unicode code point escape is outside the scalar range');
              }
              value += String.fromCodePoint(codePoint);
            } else {
              value += String.fromCharCode(this.readHexEscape(4));
            }
            continue;
          }
          default: value += escaped;
        }
        continue;
      }
      if (char.charCodeAt(0) < 0x20) this.fail('Unescaped control character in JSON string');
      value += char;
    }
    this.fail('Unterminated JSON string');
  }

  private readHexEscape(width: number): number {
    const hex = this.text.slice(this.offset, this.offset + width);
    if (hex.length !== width || !new RegExp(`^[0-9a-f]{${width}}$`, 'iu').test(hex)) {
      this.fail('Invalid hexadecimal escape');
    }
    this.offset += width;
    return Number.parseInt(hex, 16);
  }

  private parseBareKey(): string {
    const start = this.offset;
    while (this.offset < this.text.length && !/[\s,:{}\[\]]/u.test(this.text[this.offset]!)) this.offset += 1;
    const key = this.text.slice(start, this.offset);
    if (!/^[\p{ID_Start}_$][\p{ID_Continue}_$]*$/u.test(key)) this.fail('Expected a quoted string or identifier as an object key');
    return key;
  }

  private parseAtom(): JsonInputValue {
    const start = this.offset;
    while (this.offset < this.text.length && !/[\s,:\]}]/u.test(this.text[this.offset]!)) this.offset += 1;
    if (start === this.offset) this.fail('Expected a JSON value');
    const token = this.text.slice(start, this.offset);
    const lower = token.toLowerCase();
    if (lower === 'null') return null;
    if (lower === 'true') return true;
    if (lower === 'false') return false;
    if (lower === 'nan' || lower === '+nan' || lower === '-nan') return Number.NaN;
    if (lower === 'infinity' || lower === '+infinity' || lower === '+inf') return Number.POSITIVE_INFINITY;
    if (lower === '-infinity' || lower === '-inf') return Number.NEGATIVE_INFINITY;
    try {
      return parseJsonNumber(token);
    } catch (error) {
      if (error instanceof LanceError) this.fail(error.message);
      this.fail('Invalid JSON value');
    }
  }

  private skipWhitespace(): void {
    while (this.offset < this.text.length && /\s/u.test(this.text[this.offset]!)) this.offset += 1;
  }

  private fail(message: string): never {
    throw new LanceError('INVALID_ARGUMENT', `${message} at character offset ${this.offset}`);
  }
}

function parseJsonNumber(token: string): number | bigint {
  const hexadecimal = /^([+-]?)0x([0-9a-f]+)$/iu.exec(token);
  if (hexadecimal !== null) {
    const magnitude = BigInt(`0x${hexadecimal[2]}`);
    if (magnitude > ((1n << 128n) - 1n)) {
      throw new LanceError('INVALID_ARGUMENT', 'Hexadecimal JSON numbers exceed the parser range');
    }
    if (magnitude === 0n) return 0n;
    const negative = hexadecimal[1] === '-';
    if (negative && magnitude !== 0n && magnitude <= (1n << 63n)) return -magnitude;
    if (!negative && magnitude <= ((1n << 64n) - 1n)) return magnitude;
    return Number(negative ? -magnitude : magnitude);
  }
  if (!/^[+-]?(?:(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?)$/iu.test(token)) {
    throw new LanceError('INVALID_ARGUMENT', 'Invalid JSON number');
  }
  if (!/[.e]/iu.test(token)) {
    const negative = token.startsWith('-');
    const digits = token.replace(/^[+-]/u, '').replace(/^0+(?=\d)/u, '');
    const integer = BigInt(digits || '0');
    if (integer === 0n) return 0n;
    if (negative && integer <= (1n << 63n)) return -integer;
    if (!negative && integer <= ((1n << 64n) - 1n)) return integer;
  }
  return Number(token);
}

function assertUnicodeScalarString(value: string, label: string): void {
  for (let index = 0; index < value.length; index += 1) {
    const code = value.charCodeAt(index);
    if (code >= 0xd800 && code <= 0xdbff) {
      const next = value.charCodeAt(index + 1);
      if (!(next >= 0xdc00 && next <= 0xdfff)) {
        throw new LanceError('INVALID_ARGUMENT', `${label} contains an unpaired UTF-16 surrogate`);
      }
      index += 1;
    } else if (code >= 0xdc00 && code <= 0xdfff) {
      throw new LanceError('INVALID_ARGUMENT', `${label} contains an unpaired UTF-16 surrogate`);
    }
  }
}

function bytesToBigInt(bytes: Uint8Array, signed: boolean): bigint {
  let value = 0n;
  for (const byte of bytes) value = (value << 8n) | BigInt(byte);
  return signed ? BigInt.asIntN(bytes.byteLength * 8, value) : value;
}

function bigIntToBytes(value: bigint, width: number): Uint8Array {
  const bytes = new Uint8Array(width);
  let bits = BigInt.asUintN(width * 8, value);
  for (let index = width - 1; index >= 0; index -= 1) {
    bytes[index] = Number(bits & 0xffn);
    bits >>= 8n;
  }
  return bytes;
}

function concat(parts: readonly Uint8Array[]): Uint8Array {
  const length = parts.reduce((total, part) => total + part.byteLength, 0);
  if (!Number.isSafeInteger(length)) throw new LanceError('UNSUPPORTED_FEATURE', 'JSONB value exceeds the runtime size limit');
  const result = new Uint8Array(length);
  let offset = 0;
  for (const part of parts) {
    result.set(part, offset);
    offset += part.byteLength;
  }
  return result;
}

function entry(type: number, payload: Uint8Array = EMPTY_BYTES): JsonbEntry {
  if (payload.byteLength > MAX_ENTRY_LENGTH) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'A JSONB value exceeds the JEntry payload limit');
  }
  return { type, payload };
}

function scalarEntry(value: JsonInputValue): JsonbEntry {
  if (value === null) return entry(0);
  if (value === false) return entry(3);
  if (value === true) return entry(4);
  if (typeof value === 'string') {
    assertUnicodeScalarString(value, 'JSON string');
    return entry(1, encoder.encode(value));
  }
  if (typeof value === 'bigint') return integerEntry(value);
  if (typeof value === 'number') return floatingEntry(value);
  throw new LanceError('INTERNAL_ERROR', 'JSONB scalar encoder received a container value');
}

function integerEntry(value: bigint): JsonbEntry {
  if (value === 0n) return entry(2, Uint8Array.of(0));
  if (value < 0n) {
    for (const width of [1, 2, 4, 8]) {
      if (value >= -(1n << BigInt(width * 8 - 1))) {
        return entry(2, concat([Uint8Array.of(0x40), bigIntToBytes(value, width)]));
      }
    }
    return floatingEntry(Number(value));
  }
  if (value <= ((1n << 64n) - 1n)) {
    for (const width of [1, 2, 4, 8]) {
      if (value < (1n << BigInt(width * 8))) {
        return entry(2, concat([Uint8Array.of(0x50), bigIntToBytes(value, width)]));
      }
    }
  }
  return floatingEntry(Number(value));
}

function floatingEntry(value: number): JsonbEntry {
  if (Number.isNaN(value)) return entry(2, Uint8Array.of(0x10));
  if (value === Number.POSITIVE_INFINITY) return entry(2, Uint8Array.of(0x20));
  if (value === Number.NEGATIVE_INFINITY) return entry(2, Uint8Array.of(0x30));
  const payload = new Uint8Array(9);
  payload[0] = 0x60;
  new DataView(payload.buffer).setFloat64(1, value, false);
  return entry(2, payload);
}

function valueEntry(value: JsonInputValue, depth: number): JsonbEntry {
  if (depth > MAX_NESTING_DEPTH) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'JSON text exceeds the supported nesting depth');
  }
  if (Array.isArray(value)) {
    if (value.length > MAX_CONTAINER_COUNT) throw new LanceError('UNSUPPORTED_FEATURE', 'JSON array has too many entries');
    const items = value.map((item) => valueEntry(item, depth + 1));
    return entry(5, encodeArray(items));
  }
  if (value instanceof Map) {
    if (value.size > MAX_CONTAINER_COUNT) throw new LanceError('UNSUPPORTED_FEATURE', 'JSON object has too many entries');
    const sorted = [...value.entries()].map(([key, item]) => {
      assertUnicodeScalarString(key, 'JSON object key');
      return { key, keyBytes: encoder.encode(key), value: valueEntry(item, depth + 1) };
    }).sort((left, right) => compareBytes(left.keyBytes, right.keyBytes));
    for (let index = 1; index < sorted.length; index += 1) {
      if (compareBytes(sorted[index - 1]!.keyBytes, sorted[index]!.keyBytes) === 0) {
        throw new LanceError('INVALID_ARGUMENT', `Duplicate object key ${JSON.stringify(sorted[index]!.key)}`);
      }
    }
    const keys = sorted.map(({ keyBytes }) => entry(1, keyBytes));
    const values = sorted.map(({ value: item }) => item);
    return entry(5, encodeObject(keys, values));
  }
  return scalarEntry(value);
}

function encodeRoot(value: JsonInputValue): Uint8Array {
  if (Array.isArray(value) || value instanceof Map) {
    const encoded = valueEntry(value, 0);
    return encoded.payload;
  }
  const encoded = scalarEntry(value);
  return encodeContainer(0x2000_0000, [encoded]);
}

function encodeArray(values: readonly JsonbEntry[]): Uint8Array {
  return encodeContainer((0x8000_0000 | values.length) >>> 0, values);
}

function encodeObject(keys: readonly JsonbEntry[], values: readonly JsonbEntry[]): Uint8Array {
  if (keys.length !== values.length) throw new LanceError('INTERNAL_ERROR', 'JSONB object key/value counts differ');
  return encodeContainer((0x4000_0000 | keys.length) >>> 0, [...keys, ...values]);
}

function encodeContainer(header: number, entries: readonly JsonbEntry[]): Uint8Array {
  const payloadBytes = entries.reduce((total, item) => total + item.payload.byteLength, 0);
  const tableBytes = entries.length * 4;
  const totalBytes = 4 + tableBytes + payloadBytes;
  if (!Number.isSafeInteger(totalBytes)) throw new LanceError('UNSUPPORTED_FEATURE', 'JSONB value exceeds the runtime size limit');
  const result = new Uint8Array(totalBytes);
  const view = new DataView(result.buffer);
  view.setUint32(0, header, false);
  let payloadOffset = 4 + tableBytes;
  for (let index = 0; index < entries.length; index += 1) {
    const item = entries[index]!;
    view.setUint32(4 + index * 4, ((item.type << 28) | item.payload.byteLength) >>> 0, false);
    result.set(item.payload, payloadOffset);
    payloadOffset += item.payload.byteLength;
  }
  return result;
}

function compareBytes(left: Uint8Array, right: Uint8Array): number {
  const length = Math.min(left.byteLength, right.byteLength);
  for (let index = 0; index < length; index += 1) {
    const difference = left[index]! - right[index]!;
    if (difference !== 0) return difference;
  }
  return left.byteLength - right.byteLength;
}

/** Parses Lance's extended JSON text and writes one complete JSONB value. */
export function encodeLanceJsonText(text: string): Uint8Array {
  try {
    return encodeRoot(new ExtendedJsonParser(text).parse());
  } catch (error) {
    if (error instanceof LanceError) throw error;
    throw new LanceError('INVALID_ARGUMENT', 'Unable to encode JSON text', { cause: error });
  }
}

/** Reads one complete JSONB value and renders compact JSON text. */
export function decodeLanceJsonText(bytes: Uint8Array): string {
  try {
    return renderJsonbValue(decodeRoot(bytes, 0));
  } catch (error) {
    if (error instanceof LanceError) throw error;
    throw new LanceError('CORRUPT_FILE', 'Unable to decode JSONB value', { cause: error });
  }
}

function decodeRoot(bytes: Uint8Array, depth: number): JsonbValue {
  if (depth > MAX_NESTING_DEPTH) throw new LanceError('CORRUPT_FILE', 'JSONB value exceeds the supported nesting depth');
  if (bytes.byteLength < 4) throw new LanceError('CORRUPT_FILE', 'JSONB value is missing its container header');
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const header = view.getUint32(0, false);
  const kind = (header & 0xe000_0000) >>> 0;
  const count = header & 0x1fff_ffff;
  if (kind === 0x2000_0000) {
    if (count !== 0 || bytes.byteLength < 8) throw new LanceError('CORRUPT_FILE', 'JSONB scalar header or descriptor is invalid');
    const descriptor = view.getUint32(4, false);
    const payload = bytes.subarray(8);
    if ((descriptor & 0x0fff_ffff) !== payload.byteLength) {
      throw new LanceError('CORRUPT_FILE', 'JSONB scalar payload length does not match its descriptor');
    }
    return decodeEntry(descriptor, payload, depth + 1);
  }
  if (kind === 0x8000_0000) {
    const tableEnd = checkedTableEnd(4, count, bytes.byteLength);
    const descriptors = readDescriptors(view, 4, count);
    let payloadOffset = tableEnd;
    const values: JsonbValue[] = [];
    for (const descriptor of descriptors) {
      const length = descriptor & 0x0fff_ffff;
      const end = checkedEnd(payloadOffset, length, bytes.byteLength);
      values.push(decodeEntry(descriptor, bytes.subarray(payloadOffset, end), depth + 1));
      payloadOffset = end;
    }
    if (payloadOffset !== bytes.byteLength) throw new LanceError('CORRUPT_FILE', 'JSONB array has trailing bytes');
    return values;
  }
  if (kind === 0x4000_0000) {
    const descriptorCount = count * 2;
    if (!Number.isSafeInteger(descriptorCount)) throw new LanceError('CORRUPT_FILE', 'JSONB object descriptor count overflows');
    const tableEnd = checkedTableEnd(4, descriptorCount, bytes.byteLength);
    const descriptors = readDescriptors(view, 4, descriptorCount);
    const keyDescriptors = descriptors.slice(0, count);
    const valueDescriptors = descriptors.slice(count);
    let payloadOffset = tableEnd;
    const keyPayloads: Uint8Array[] = [];
    const valuePayloads: Uint8Array[] = [];
    for (const descriptor of keyDescriptors) {
      if ((descriptor & 0x7000_0000) !== 0x1000_0000) {
        throw new LanceError('CORRUPT_FILE', 'JSONB object key descriptor is not a string');
      }
      const length = descriptor & 0x0fff_ffff;
      const end = checkedEnd(payloadOffset, length, bytes.byteLength);
      keyPayloads.push(bytes.subarray(payloadOffset, end));
      payloadOffset = end;
    }
    const keyStrings = keyPayloads.map(decodeUtf8);
    for (let index = 1; index < keyPayloads.length; index += 1) {
      if (compareBytes(keyPayloads[index - 1]!, keyPayloads[index]!) >= 0) {
        throw new LanceError('CORRUPT_FILE', 'JSONB object keys are not unique and byte-sorted');
      }
    }
    for (const descriptor of valueDescriptors) {
      const length = descriptor & 0x0fff_ffff;
      const end = checkedEnd(payloadOffset, length, bytes.byteLength);
      valuePayloads.push(bytes.subarray(payloadOffset, end));
      payloadOffset = end;
    }
    if (payloadOffset !== bytes.byteLength) throw new LanceError('CORRUPT_FILE', 'JSONB object has trailing bytes');
    const entries: (readonly [string, JsonbValue])[] = [];
    for (let index = 0; index < count; index += 1) {
      entries.push([keyStrings[index]!, decodeEntry(valueDescriptors[index]!, valuePayloads[index]!, depth + 1)]);
    }
    return new JsonbObject(entries);
  }
  throw new LanceError('CORRUPT_FILE', 'JSONB container header has an undefined type');
}

function checkedTableEnd(start: number, count: number, available: number): number {
  const bytes = count * 4;
  const end = start + bytes;
  if (!Number.isSafeInteger(bytes) || !Number.isSafeInteger(end) || end > available) {
    throw new LanceError('CORRUPT_FILE', 'JSONB descriptor table extends beyond its value');
  }
  return end;
}

function checkedEnd(start: number, length: number, available: number): number {
  const end = start + length;
  if (!Number.isSafeInteger(end) || end > available) throw new LanceError('CORRUPT_FILE', 'JSONB payload extends beyond its container');
  return end;
}

function readDescriptors(view: DataView, start: number, count: number): number[] {
  const descriptors: number[] = [];
  for (let index = 0; index < count; index += 1) {
    const descriptor = view.getUint32(start + index * 4, false);
    if ((descriptor & 0x8000_0000) !== 0 || (descriptor & 0x7000_0000) === 0x7000_0000) {
      throw new LanceError('CORRUPT_FILE', 'JSONB descriptor uses a reserved bit or undefined type');
    }
    descriptors.push(descriptor);
  }
  return descriptors;
}

function decodeEntry(descriptor: number, payload: Uint8Array, depth: number): JsonbValue {
  if ((descriptor & 0x8000_0000) !== 0) throw new LanceError('CORRUPT_FILE', 'JSONB descriptor uses the reserved offset bit');
  const type = descriptor & 0x7000_0000;
  const length = descriptor & 0x0fff_ffff;
  if (length !== payload.byteLength) throw new LanceError('CORRUPT_FILE', 'JSONB payload length does not match its descriptor');
  if (type === 0x0000_0000) {
    if (length !== 0) throw new LanceError('CORRUPT_FILE', 'JSONB null entry must have an empty payload');
    return null;
  }
  if (type === 0x1000_0000) return decodeUtf8(payload);
  if (type === 0x2000_0000) return decodeNumber(payload);
  if (type === 0x3000_0000 || type === 0x4000_0000) {
    if (length !== 0) throw new LanceError('CORRUPT_FILE', 'JSONB boolean entry must have an empty payload');
    return type === 0x4000_0000;
  }
  if (type === 0x5000_0000) return decodeRoot(payload, depth);
  if (type === 0x6000_0000) return decodeExtension(payload);
  throw new LanceError('CORRUPT_FILE', 'JSONB entry has an undefined type');
}

function decodeUtf8(bytes: Uint8Array): string {
  try {
    return decoder.decode(bytes);
  } catch (error) {
    throw new LanceError('CORRUPT_FILE', 'JSONB string is not valid UTF-8', { cause: error });
  }
}

function decodeNumber(payload: Uint8Array): number | bigint {
  if (payload.byteLength === 0) throw new LanceError('CORRUPT_FILE', 'JSONB number payload is empty');
  const tag = payload[0]!;
  if (tag === 0x00 && payload.byteLength === 1) return 0n;
  if (tag === 0x10 && payload.byteLength === 1) return Number.NaN;
  if (tag === 0x20 && payload.byteLength === 1) return Number.POSITIVE_INFINITY;
  if (tag === 0x30 && payload.byteLength === 1) return Number.NEGATIVE_INFINITY;
  if (tag === 0x40 || tag === 0x50) {
    if (![2, 3, 5, 9].includes(payload.byteLength)) throw new LanceError('CORRUPT_FILE', 'JSONB integer payload has an invalid width');
    return bytesToBigInt(payload.subarray(1), tag === 0x40);
  }
  if (tag === 0x60 && payload.byteLength === 9) {
    return new DataView(payload.buffer, payload.byteOffset, payload.byteLength).getFloat64(1, false);
  }
  if (tag === 0x70 && [10, 18, 34, 19, 35].includes(payload.byteLength)) {
    const historical = payload.byteLength === 19 || payload.byteLength === 35;
    const coefficientEnd = payload.byteLength - 1 - (historical ? 1 : 0);
    const coefficient = bytesToBigInt(payload.subarray(1, coefficientEnd), true);
    const scale = payload[payload.byteLength - 1]!;
    return Number(coefficient) / (10 ** scale);
  }
  throw new LanceError('CORRUPT_FILE', 'JSONB number tag or payload length is invalid');
}

function readInt32(bytes: Uint8Array, offset: number): number {
  return new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength).getInt32(offset, false);
}

function readBigInt64(bytes: Uint8Array, offset: number): bigint {
  return new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength).getBigInt64(offset, false);
}

function decodeExtension(payload: Uint8Array): JsonbValue {
  if (payload.byteLength === 0) throw new LanceError('CORRUPT_FILE', 'JSONB extension payload is empty');
  const tag = payload[0]!;
  if (tag === 0x00) {
    let hex = '';
    for (const byte of payload.subarray(1)) hex += byte.toString(16).padStart(2, '0').toUpperCase();
    return hex;
  }
  if (tag === 0x10 && payload.byteLength === 5) return formatDate(readInt32(payload, 1));
  if (tag === 0x20 && payload.byteLength === 9) return formatTimestamp(readBigInt64(payload, 1));
  if (tag === 0x30 && payload.byteLength === 13) {
    const timestamp = readBigInt64(payload, 1);
    const offsetSeconds = readInt32(payload, 9);
    return formatOffsetTimestamp(timestamp, offsetSeconds);
  }
  if (tag === 0x30 && payload.byteLength === 10) {
    const timestamp = readBigInt64(payload, 1);
    const offsetSeconds = new DataView(payload.buffer, payload.byteOffset, payload.byteLength).getInt8(9) * 3600;
    return formatOffsetTimestamp(timestamp, offsetSeconds);
  }
  if (tag === 0x40 && payload.byteLength === 17) {
    const view = new DataView(payload.buffer, payload.byteOffset, payload.byteLength);
    return formatInterval(view.getInt32(1, false), view.getInt32(5, false), view.getBigInt64(9, false));
  }
  throw new LanceError('CORRUPT_FILE', 'JSONB extension tag or payload length is invalid');
}

function formatDate(daysSinceEpoch: number): string {
  const { year, month, day } = civilFromDays(daysSinceEpoch);
  return `${formatYear(year)}-${String(month).padStart(2, '0')}-${String(day).padStart(2, '0')}`;
}

function formatTimestamp(microseconds: bigint): string {
  microseconds = clampTimestamp(microseconds);
  const perDay = 86_400_000_000n;
  const days = floorDiv(microseconds, perDay);
  let dayMicros = microseconds - days * perDay;
  const hour = Number(dayMicros / 3_600_000_000n);
  dayMicros %= 3_600_000_000n;
  const minute = Number(dayMicros / 60_000_000n);
  dayMicros %= 60_000_000n;
  const second = Number(dayMicros / 1_000_000n);
  const fraction = Number(dayMicros % 1_000_000n);
  const { year, month, day } = civilFromDays(Number(days));
  return `${formatDateParts(year, month, day)} ${String(hour).padStart(2, '0')}:${String(minute).padStart(2, '0')}:${String(second).padStart(2, '0')}.${String(fraction).padStart(6, '0')}`;
}

function formatOffsetTimestamp(microseconds: bigint, offsetSeconds: number): string {
  const local = clampTimestamp(microseconds) + BigInt(offsetSeconds) * 1_000_000n;
  return `${formatTimestamp(local)} ${formatOffset(offsetSeconds)}`;
}

function formatOffset(offsetSeconds: number): string {
  const sign = offsetSeconds < 0 ? '-' : '+';
  let remaining = Math.abs(offsetSeconds);
  const hours = Math.floor(remaining / 3600);
  remaining -= hours * 3600;
  const minutes = Math.floor(remaining / 60);
  return `${sign}${String(hours).padStart(2, '0')}${String(minutes).padStart(2, '0')}`;
}

function clampTimestamp(microseconds: bigint): bigint {
  const microsPerSecond = 1_000_000n;
  let seconds = microseconds / microsPerSecond;
  let nanos = (microseconds % microsPerSecond) * 1000n;
  if (nanos < 0n) {
    seconds -= 1n;
    nanos += 1_000_000_000n;
  }
  const maximumSeconds = 253_402_207_200n;
  const minimumSeconds = -377_705_023_201n;
  if (seconds > maximumSeconds) return maximumSeconds * microsPerSecond;
  if (seconds < minimumSeconds) return minimumSeconds * microsPerSecond;
  return seconds * microsPerSecond + nanos / 1000n;
}

function formatInterval(months: number, days: number, microseconds: bigint): string {
  const years = Math.trunc(months / 12);
  const remainingMonths = months % 12;
  const components: string[] = [];
  const addComponent = (value: number, singular: string, plural: string): void => {
    if (value === 0) return;
    const unit = Math.abs(value) === 1 ? singular : plural;
    components.push(`${value < 0 ? '-' : ''}${Math.abs(value)} ${unit}`);
  };
  addComponent(years, 'year', 'years');
  addComponent(remainingMonths, 'month', 'months');
  addComponent(days, 'day', 'days');

  if (microseconds !== 0n) {
    let magnitude = microseconds < 0n ? -microseconds : microseconds;
    const hours = magnitude / 3_600_000_000n;
    magnitude %= 3_600_000_000n;
    const minutes = magnitude / 60_000_000n;
    magnitude %= 60_000_000n;
    const seconds = magnitude / 1_000_000n;
    const fractional = magnitude % 1_000_000n;
    const hourText = hours < 100n ? hours.toString().padStart(2, '0') : hours.toString();
    const time = `${hourText}:${minutes.toString().padStart(2, '0')}:${seconds.toString().padStart(2, '0')}` +
      (fractional === 0n ? '' : `.${fractional.toString().padStart(6, '0')}`);
    components.push(`${microseconds < 0n ? '-' : ''}${time}`);
  } else if (components.length === 0) {
    components.push('00:00:00');
  }
  return components.join(' ');
}

function floorDiv(value: bigint, divisor: bigint): bigint {
  const quotient = value / divisor;
  return value % divisor < 0n ? quotient - 1n : quotient;
}

function civilFromDays(daysSinceEpoch: number): { year: number; month: number; day: number } {
  let z = daysSinceEpoch + 719_468;
  const era = Math.floor(z / 146_097);
  const dayOfEra = z - era * 146_097;
  const yearOfEra = Math.floor((dayOfEra - Math.floor(dayOfEra / 1460) + Math.floor(dayOfEra / 36_524) - Math.floor(dayOfEra / 146_096)) / 365);
  let year = yearOfEra + era * 400;
  const dayOfYear = dayOfEra - (365 * yearOfEra + Math.floor(yearOfEra / 4) - Math.floor(yearOfEra / 100));
  const monthPrime = Math.floor((5 * dayOfYear + 2) / 153);
  const day = dayOfYear - Math.floor((153 * monthPrime + 2) / 5) + 1;
  const month = monthPrime + (monthPrime < 10 ? 3 : -9);
  year += month <= 2 ? 1 : 0;
  return { year, month, day };
}

function formatYear(year: number): string {
  if (year >= 0 && year <= 9999) return String(year).padStart(4, '0');
  const sign = year < 0 ? '-' : '+';
  return `${sign}${String(Math.abs(year)).padStart(6, '0')}`;
}

function formatDateParts(year: number, month: number, day: number): string {
  return `${formatYear(year)}-${String(month).padStart(2, '0')}-${String(day).padStart(2, '0')}`;
}

function renderJsonbValue(value: JsonbValue): string {
  if (value === null) return 'null';
  if (typeof value === 'string') return JSON.stringify(value);
  if (typeof value === 'boolean') return value ? 'true' : 'false';
  if (typeof value === 'bigint') return value.toString();
  if (typeof value === 'number') {
    if (!Number.isFinite(value)) return 'null';
    if (Object.is(value, -0)) return '-0.0';
    return JSON.stringify(value) ?? 'null';
  }
  if (Array.isArray(value)) return `[${value.map(renderJsonbValue).join(',')}]`;
  return `{${value.entries.map(([key, item]) => `${JSON.stringify(key)}:${renderJsonbValue(item)}`).join(',')}}`;
}
