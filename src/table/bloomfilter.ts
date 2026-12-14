import { LanceError } from '../errors.js';
import type { LancePrimitiveValue } from '../file/primitive-reader.js';

const MASK64 = (1n << 64n) - 1n;
const PRIME1 = 11_400_714_785_074_694_791n;
const PRIME2 = 14_029_467_366_897_019_727n;
const PRIME3 = 1_609_587_929_392_839_161n;
const PRIME4 = 9_650_029_242_287_828_579n;
const PRIME5 = 2_870_177_450_012_600_261n;
const SALT = [
  0x47b6137b, 0x44974d91, 0x8824ad5b, 0xa2b7289d,
  0x705495c7, 0x2df1424b, 0x9efc4947, 0x5c6bfb31,
] as const;
const FILTER_SIZE_CACHE = new Map<string, number>();

function rotateLeft64(value: bigint, bits: bigint): bigint {
  return ((value << bits) | (value >> (64n - bits))) & MASK64;
}

function round(accumulator: bigint, input: bigint): bigint {
  return (rotateLeft64((accumulator + input * PRIME2) & MASK64, 31n) * PRIME1) & MASK64;
}

function mergeRound(accumulator: bigint, value: bigint): bigint {
  accumulator ^= round(0n, value);
  return (accumulator * PRIME1 + PRIME4) & MASK64;
}

function readUint64LE(bytes: Uint8Array, offset: number): bigint {
  let result = 0n;
  for (let index = 7; index >= 0; index -= 1) {
    result = (result << 8n) | BigInt(bytes[offset + index]!);
  }
  return result;
}

function readUint32LE(bytes: Uint8Array, offset: number): bigint {
  return BigInt(bytes[offset]!) |
    (BigInt(bytes[offset + 1]!) << 8n) |
    (BigInt(bytes[offset + 2]!) << 16n) |
    (BigInt(bytes[offset + 3]!) << 24n);
}

/** Lance hashes scalar bytes with xxHash64 and seed zero. */
export function lanceBloomHashBytes(bytes: Uint8Array): bigint {
  let offset = 0;
  let hash: bigint;
  if (bytes.byteLength >= 32) {
    let v1 = (PRIME1 + PRIME2) & MASK64;
    let v2 = PRIME2;
    let v3 = 0n;
    let v4 = (-PRIME1) & MASK64;
    const limit = bytes.byteLength - 32;
    while (offset <= limit) {
      v1 = round(v1, readUint64LE(bytes, offset));
      v2 = round(v2, readUint64LE(bytes, offset + 8));
      v3 = round(v3, readUint64LE(bytes, offset + 16));
      v4 = round(v4, readUint64LE(bytes, offset + 24));
      offset += 32;
    }
    hash = (rotateLeft64(v1, 1n) + rotateLeft64(v2, 7n) +
      rotateLeft64(v3, 12n) + rotateLeft64(v4, 18n)) & MASK64;
    hash = mergeRound(hash, v1);
    hash = mergeRound(hash, v2);
    hash = mergeRound(hash, v3);
    hash = mergeRound(hash, v4);
  } else {
    hash = PRIME5;
  }

  hash = (hash + BigInt(bytes.byteLength)) & MASK64;
  while (offset + 8 <= bytes.byteLength) {
    hash ^= round(0n, readUint64LE(bytes, offset));
    hash = (rotateLeft64(hash, 27n) * PRIME1 + PRIME4) & MASK64;
    offset += 8;
  }
  if (offset + 4 <= bytes.byteLength) {
    hash ^= (readUint32LE(bytes, offset) * PRIME1) & MASK64;
    hash = (rotateLeft64(hash, 23n) * PRIME2 + PRIME3) & MASK64;
    offset += 4;
  }
  while (offset < bytes.byteLength) {
    hash ^= (BigInt(bytes[offset]!) * PRIME5) & MASK64;
    hash = (rotateLeft64(hash, 11n) * PRIME1) & MASK64;
    offset += 1;
  }
  hash ^= hash >> 33n;
  hash = (hash * PRIME2) & MASK64;
  hash ^= hash >> 29n;
  hash = (hash * PRIME3) & MASK64;
  hash ^= hash >> 32n;
  return hash & MASK64;
}

const LANCZOS = [
  676.5203681218851,
  -1259.1392167224028,
  771.3234287776531,
  -176.6150291621406,
  12.507343278686905,
  -0.13857109526572012,
  9.984369578019572e-6,
  1.5056327351493116e-7,
] as const;

function logGamma(value: number): number {
  const z = value - 1;
  let sum = 0.99999999999980993;
  for (let index = 0; index < LANCZOS.length; index += 1) {
    sum += LANCZOS[index]! / (z + index + 1);
  }
  const t = z + 7.5;
  return 0.9189385332046727 + (z + 0.5) * Math.log(t) - t + Math.log(sum);
}

function sbbfFalsePositiveProbability(expectedItems: number, log2Bytes: number): number {
  const bytes = 2 ** log2Bytes;
  if (expectedItems / (bytes * 8) > 2) return 1;
  const lambda = (32 * expectedItems) / bytes;
  const logLambda = Math.log(lambda);
  let result = 0;
  for (let index = 749; index >= 0; index -= 1) {
    const logP = index * logLambda - lambda - logGamma(index + 1);
    const logInner = 8 * Math.log(1 - (31 / 32) ** index);
    result += Math.exp(logP + logInner);
  }
  return Math.min(1, result);
}

/** Lance Split Block Bloom Filter using Parquet's eight lane salts. */
export class LanceSplitBlockBloomFilter {
  private readonly words: Uint32Array;

  private constructor(words: Uint32Array) {
    this.words = words;
  }

  static create(expectedItems: number, falsePositiveProbability: number): LanceSplitBlockBloomFilter {
    if (!Number.isSafeInteger(expectedItems) || expectedItems < 1) {
      throw new LanceError('INVALID_ARGUMENT', 'Bloom Filter numberOfItems must be a positive safe integer');
    }
    if (!Number.isFinite(falsePositiveProbability) || falsePositiveProbability <= 0 ||
        falsePositiveProbability >= 1) {
      throw new LanceError('INVALID_ARGUMENT', 'Bloom Filter probability must be between zero and one');
    }
    const cacheKey = `${expectedItems}:${falsePositiveProbability}`;
    let log2Bytes = FILTER_SIZE_CACHE.get(cacheKey);
    if (log2Bytes === undefined) {
      let low = 0;
      let high = 64;
      while (high > low + 1) {
        const middle = Math.floor((high + low) / 2);
        if (sbbfFalsePositiveProbability(expectedItems, middle) <= falsePositiveProbability) high = middle;
        else low = middle;
      }
      log2Bytes = Math.max(5, Math.min(27, high));
      FILTER_SIZE_CACHE.set(cacheKey, log2Bytes);
    }
    return new LanceSplitBlockBloomFilter(new Uint32Array((2 ** log2Bytes) / 4));
  }

  static fromBytes(bytes: Uint8Array): LanceSplitBlockBloomFilter {
    if (bytes.byteLength === 0 || bytes.byteLength % 32 !== 0) {
      throw new LanceError('CORRUPT_FILE', 'Bloom Filter bytes must contain one or more 32-byte blocks');
    }
    const words = new Uint32Array(bytes.byteLength / 4);
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    for (let index = 0; index < words.length; index += 1) words[index] = view.getUint32(index * 4, true);
    return new LanceSplitBlockBloomFilter(words);
  }

  addHash(hash: bigint): void {
    const normalized = hash & MASK64;
    const blockIndex = Number((((normalized >> 32n) * BigInt(this.words.length / 8)) >> 32n));
    const low = normalized & 0xffff_ffffn;
    for (let lane = 0; lane < SALT.length; lane += 1) {
      const bit = Number(((low * BigInt(SALT[lane]!)) & 0xffff_ffffn) >> 27n);
      const wordIndex = blockIndex * 8 + lane;
      this.words[wordIndex] = (this.words[wordIndex]! | (1 << bit)) >>> 0;
    }
  }

  mightContainHash(hash: bigint): boolean {
    const normalized = hash & MASK64;
    const blockIndex = Number((((normalized >> 32n) * BigInt(this.words.length / 8)) >> 32n));
    const low = normalized & 0xffff_ffffn;
    for (let lane = 0; lane < SALT.length; lane += 1) {
      const bit = Number(((low * BigInt(SALT[lane]!)) & 0xffff_ffffn) >> 27n);
      if ((this.words[blockIndex * 8 + lane]! & (1 << bit)) === 0) return false;
    }
    return true;
  }

  toBytes(): Uint8Array {
    const bytes = new Uint8Array(this.words.length * 4);
    const view = new DataView(bytes.buffer);
    for (let index = 0; index < this.words.length; index += 1) view.setUint32(index * 4, this.words[index]!, true);
    return bytes;
  }
}

function integerBytes(value: LancePrimitiveValue, bits: 8 | 16 | 32 | 64, unsigned: boolean): Uint8Array {
  if ((bits === 64 && typeof value !== 'bigint') || (bits !== 64 && typeof value !== 'number')) {
    throw new LanceError('CORRUPT_FILE', 'Bloom Filter value does not match its integer type');
  }
  const bytes = new Uint8Array(bits / 8);
  const view = new DataView(bytes.buffer);
  if (bits === 8) {
    const number = value as number;
    if (!Number.isInteger(number)) throw new LanceError('CORRUPT_FILE', 'Bloom Filter integer is not integral');
    unsigned ? view.setUint8(0, number) : view.setInt8(0, number);
  } else if (bits === 16) {
    const number = value as number;
    if (!Number.isInteger(number)) throw new LanceError('CORRUPT_FILE', 'Bloom Filter integer is not integral');
    unsigned ? view.setUint16(0, number, true) : view.setInt16(0, number, true);
  } else if (bits === 32) {
    const number = value as number;
    if (!Number.isInteger(number)) throw new LanceError('CORRUPT_FILE', 'Bloom Filter integer is not integral');
    unsigned ? view.setUint32(0, number, true) : view.setInt32(0, number, true);
  } else {
    const integer = value as bigint;
    unsigned ? view.setBigUint64(0, integer, true) : view.setBigInt64(0, integer, true);
  }
  return bytes;
}

/** Hash a scalar using the physical little-endian bytes used by Lance's index. */
export function lanceBloomHashValue(value: LancePrimitiveValue, logicalType: string): bigint {
  if (value === null) throw new LanceError('INVALID_ARGUMENT', 'Bloom Filter values cannot be null');
  if (logicalType === 'string' || logicalType === 'large_string') {
    if (typeof value !== 'string') throw new LanceError('CORRUPT_FILE', 'Bloom Filter value is not a string');
    return lanceBloomHashBytes(new TextEncoder().encode(value));
  }
  if (logicalType === 'binary' || logicalType === 'large_binary') {
    if (!(value instanceof Uint8Array)) throw new LanceError('CORRUPT_FILE', 'Bloom Filter value is not binary');
    return lanceBloomHashBytes(value);
  }

  let bytes: Uint8Array;
  if (logicalType === 'int8') bytes = integerBytes(value, 8, false);
  else if (logicalType === 'uint8') bytes = integerBytes(value, 8, true);
  else if (logicalType === 'int16') bytes = integerBytes(value, 16, false);
  else if (logicalType === 'uint16') bytes = integerBytes(value, 16, true);
  else if (logicalType === 'int32' || logicalType === 'date32:day' ||
      logicalType === 'time32:s' || logicalType === 'time32:ms') bytes = integerBytes(value, 32, false);
  else if (logicalType === 'uint32') bytes = integerBytes(value, 32, true);
  else if (logicalType === 'int64' || logicalType === 'date64:ms' || logicalType.startsWith('timestamp:') ||
      logicalType === 'time64:us' || logicalType === 'time64:ns') bytes = integerBytes(value, 64, false);
  else if (logicalType === 'uint64') bytes = integerBytes(value, 64, true);
  else if (logicalType === 'float' || logicalType === 'double') {
    if (typeof value !== 'number') throw new LanceError('CORRUPT_FILE', 'Bloom Filter value is not floating point');
    const width = logicalType === 'float' ? 4 : 8;
    bytes = new Uint8Array(width);
    const view = new DataView(bytes.buffer);
    if (width === 4) view.setFloat32(0, value, true);
    else view.setFloat64(0, value, true);
  } else {
    throw new LanceError('UNSUPPORTED_FEATURE', `Bloom Filter does not support Lance type ${logicalType}`);
  }
  return lanceBloomHashBytes(bytes);
}
