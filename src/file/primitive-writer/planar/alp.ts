import { LanceError } from '../../../errors.js';
import { concatBytes } from '../../../protobuf/writer.js';
import { MAX_MINI_BLOCK_BYTES } from '../page-layout.js';
import { encodePlanarChunkedOutOfLineBuffer, writePlanarLittleEndianWord } from './bitpacking.js';

interface PlanarAlpParameters {
  readonly e: number;
  readonly f: number;
  readonly divide: boolean;
}

export type PlanarAlpBuffers = readonly [Uint8Array, Uint8Array, Uint8Array, Uint8Array];
export type PlanarAlpMode = 'off' | 'on' | 'auto';

const PLANAR_ALP_F32_POWERS = [
  1, 10, 100, 1_000, 10_000, 100_000, 1_000_000, 10_000_000, 100_000_000, 1_000_000_000,
  10_000_000_000,
] as const;
const PLANAR_ALP_F32_INVERSE_POWERS = [
  1, 0.1, 0.01, 0.001, 0.0001, 0.00001, 0.000001, 0.0000001, 0.00000001, 0.000000001,
  0.0000000001,
] as const;
const PLANAR_ALP_F64_POWERS = [
  1, 10, 100, 1_000, 10_000, 100_000, 1_000_000, 10_000_000, 100_000_000, 1_000_000_000,
  10_000_000_000, 100_000_000_000, 1_000_000_000_000, 10_000_000_000_000,
  100_000_000_000_000, 1_000_000_000_000_000, 10_000_000_000_000_000,
  100_000_000_000_000_000, 1_000_000_000_000_000_000,
] as const;
const PLANAR_ALP_F64_INVERSE_POWERS = [
  1, 0.1, 0.01, 0.001, 0.0001, 0.00001, 0.000001, 0.0000001, 0.00000001, 0.000000001,
  0.0000000001, 0.00000000001, 0.000000000001, 0.0000000000001, 0.00000000000001,
  0.000000000000001, 0.0000000000000001, 0.00000000000000001, 0.000000000000000001,
] as const;

function planarAlpValues(bytes: Uint8Array, valueBits: 32 | 64): { readonly values: number[]; readonly words: bigint[] } {
  const widthBytes = valueBits / 8;
  if (bytes.byteLength % widthBytes !== 0) {
    throw new LanceError('INTERNAL_ERROR', 'Planar ALP input does not match its float width');
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const values: number[] = [];
  const words: bigint[] = [];
  for (let offset = 0; offset < bytes.byteLength; offset += widthBytes) {
    if (valueBits === 32) {
      values.push(view.getFloat32(offset, true));
      words.push(BigInt(view.getUint32(offset, true)));
    } else {
      values.push(view.getFloat64(offset, true));
      words.push(view.getBigUint64(offset, true));
    }
  }
  return { values, words };
}

function planarAlpRoundTiesEven(value: number): number {
  const truncated = Math.trunc(value);
  const fraction = Math.abs(value - truncated);
  if (fraction < 0.5) return truncated;
  const direction = value < 0 ? -1 : 1;
  if (fraction > 0.5 || Math.abs(truncated) % 2 === 1) return truncated + direction;
  return truncated;
}

function planarAlpTryEncode(
  value: number,
  valueBits: 32 | 64,
  parameters: PlanarAlpParameters,
): bigint | undefined {
  if (!Number.isFinite(value) || Object.is(value, -0)) return undefined;
  const powers = valueBits === 32 ? PLANAR_ALP_F32_POWERS : PLANAR_ALP_F64_POWERS;
  const inversePowers = valueBits === 32 ? PLANAR_ALP_F32_INVERSE_POWERS : PLANAR_ALP_F64_INVERSE_POWERS;
  const round = valueBits === 32 ? Math.fround : (number: number) => number;
  const factorE = round(powers[parameters.e]!);
  const factorF = round(inversePowers[parameters.f]!);
  const scaled = parameters.divide
    ? round(value * factorE)
    : round(round(value * factorE) * factorF);
  if (!Number.isFinite(scaled)) return undefined;
  const encodedNumber = planarAlpRoundTiesEven(scaled);
  const limit = 2 ** (valueBits - 1);
  if (!Number.isInteger(encodedNumber) || encodedNumber < -limit || encodedNumber >= limit) return undefined;
  const encoded = BigInt(encodedNumber);
  const restored = parameters.divide
    ? round(encodedNumber / factorE)
    : round(round(encodedNumber * round(powers[parameters.f]!)) * round(inversePowers[parameters.e]!));
  return Object.is(restored, value) ? encoded : undefined;
}

function planarAlpPackedBytes(valueCount: number, packedBits: number, valueBits: 32 | 64): number {
  if (valueCount === 0) return 0;
  const fullBlocks = Math.floor(valueCount / 1024);
  const tailCount = valueCount % 1024;
  const fullBytes = fullBlocks * packedBits * 128;
  if (tailCount === 0) return fullBytes;
  return fullBytes + Math.min(tailCount * (valueBits / 8), packedBits * 128);
}

function planarAlpBitWidth(value: bigint): number {
  let bits = 0;
  for (let remaining = value; remaining > 0n; remaining >>= 1n) bits += 1;
  return bits;
}

function planarAlpCandidateParameters(maxExponent: number): PlanarAlpParameters[] {
  const candidates: PlanarAlpParameters[] = [];
  for (let e = 1; e <= maxExponent; e += 1) {
    for (let f = 0; f < e; f += 1) candidates.push({ e, f, divide: false });
  }
  for (let e = 1; e <= maxExponent; e += 1) candidates.push({ e, f: 0, divide: true });
  return candidates;
}

function planarAlpSampleIndices(valueCount: number): number[] {
  const sampleCount = Math.min(32, valueCount);
  return Array.from({ length: sampleCount }, (_, index) => Math.floor(index * valueCount / sampleCount));
}

function planarAlpSelectParameters(
  values: readonly number[],
  valueBits: 32 | 64,
): PlanarAlpParameters | undefined {
  const sampleIndices = planarAlpSampleIndices(values.length);
  const wordBytes = valueBits / 8;
  let best: PlanarAlpParameters | undefined;
  let bestCost = Number.POSITIVE_INFINITY;
  for (const parameters of planarAlpCandidateParameters(valueBits === 32 ? 10 : 18)) {
    const encoded: bigint[] = [];
    let exceptions = 0;
    for (const index of sampleIndices) {
      const result = planarAlpTryEncode(values[index]!, valueBits, parameters);
      if (result === undefined) exceptions += 1;
      else encoded.push(result);
    }
    if (encoded.length === 0) continue;
    const min = encoded.reduce((left, right) => left < right ? left : right);
    const max = encoded.reduce((left, right) => left > right ? left : right);
    const forBits = Math.max(1, planarAlpBitWidth(max - min));
    let cost = forBits < valueBits
      ? planarAlpPackedBytes(encoded.length, forBits, valueBits) + 4 + wordBytes
      : Number.POSITIVE_INFINITY;
    if (encoded.length > 1) {
      let minDelta: bigint | undefined;
      let maxDelta: bigint | undefined;
      for (let index = 1; index < encoded.length; index += 1) {
        const delta = encoded[index]! - encoded[index - 1]!;
        minDelta = minDelta === undefined || delta < minDelta ? delta : minDelta;
        maxDelta = maxDelta === undefined || delta > maxDelta ? delta : maxDelta;
      }
      const deltaBits = Math.max(1, planarAlpBitWidth(maxDelta! - minDelta!));
      if (deltaBits < valueBits) {
        cost = Math.min(cost,
          planarAlpPackedBytes(encoded.length - 1, deltaBits, valueBits) + 4 + wordBytes * 2);
      }
    }
    cost += exceptions * (wordBytes + 2);
    if (cost < bestCost) {
      best = parameters;
      bestCost = cost;
    }
  }
  return best;
}

function planarAlpIntegerBytes(values: readonly bigint[], valueBits: 32 | 64): Uint8Array {
  const widthBytes = valueBits / 8;
  const bytes = new Uint8Array(values.length * widthBytes);
  for (let index = 0; index < values.length; index += 1) {
    writePlanarLittleEndianWord(bytes, index * widthBytes, widthBytes, values[index]!);
  }
  return bytes;
}

function planarAlpPack(
  values: readonly bigint[],
  packedBits: number,
  valueBits: 32 | 64,
): Uint8Array {
  return encodePlanarChunkedOutOfLineBuffer(
    planarAlpIntegerBytes(values, valueBits),
    values.length,
    valueBits,
    packedBits,
  );
}

function planarAlpDecimalChunk(
  bytes: Uint8Array,
  valueBits: 32 | 64,
): PlanarAlpBuffers {
  const { values } = planarAlpValues(bytes, valueBits);
  const parameters = planarAlpSelectParameters(values, valueBits) ?? { e: 1, f: 0, divide: true };
  const encoded = new Array<bigint>(values.length).fill(0n);
  const exceptionPositions: number[] = [];
  let firstEncodable: bigint | undefined;
  for (let index = 0; index < values.length; index += 1) {
    const value = planarAlpTryEncode(values[index]!, valueBits, parameters);
    if (value === undefined) exceptionPositions.push(index);
    else {
      encoded[index] = value;
      if (firstEncodable === undefined) firstEncodable = value;
    }
  }
  let running = firstEncodable ?? 0n;
  let exceptionIndex = 0;
  for (let index = 0; index < encoded.length; index += 1) {
    if (exceptionPositions[exceptionIndex] === index) {
      encoded[index] = running;
      exceptionIndex += 1;
    } else {
      running = encoded[index]!;
    }
  }

  const widthBytes = valueBits / 8;
  const min = encoded.reduce((left, right) => left < right ? left : right);
  const max = encoded.reduce((left, right) => left > right ? left : right);
  const forBits = Math.max(1, planarAlpBitWidth(max - min));
  const candidates: Array<{ readonly cost: number; readonly packed: Uint8Array; readonly header: Uint8Array }> = [];
  if (forBits < valueBits) {
    const offsets = encoded.map((value) => value - min);
    const header = new Uint8Array(4 + widthBytes);
    header[0] = parameters.divide ? 0x02 : 0;
    header[1] = parameters.e;
    header[2] = parameters.divide ? 0 : parameters.f;
    header[3] = forBits;
    const headerView = new DataView(header.buffer);
    if (valueBits === 32) headerView.setInt32(4, Number(min), true);
    else headerView.setBigInt64(4, min, true);
    const packed = planarAlpPack(offsets, forBits, valueBits);
    candidates.push({ cost: packed.byteLength + header.byteLength, packed, header });
  }

  if (encoded.length > 1) {
    const deltas = encoded.slice(1).map((value, index) => value - encoded[index]!);
    const minDelta = deltas.reduce((left, right) => left < right ? left : right);
    const maxDelta = deltas.reduce((left, right) => left > right ? left : right);
    const deltaBits = Math.max(1, planarAlpBitWidth(maxDelta - minDelta));
    if (deltaBits < valueBits) {
      const offsets = deltas.map((value) => value - minDelta);
      const header = new Uint8Array(4 + widthBytes * 2);
      header[0] = 0x01 | (parameters.divide ? 0x02 : 0);
      header[1] = parameters.e;
      header[2] = parameters.divide ? 0 : parameters.f;
      header[3] = deltaBits;
      const headerView = new DataView(header.buffer);
      if (valueBits === 32) {
        headerView.setInt32(4, Number(encoded[0]!), true);
        headerView.setInt32(4 + widthBytes, Number(minDelta), true);
      } else {
        headerView.setBigInt64(4, encoded[0]!, true);
        headerView.setBigInt64(4 + widthBytes, minDelta, true);
      }
      const packed = planarAlpPack(offsets, deltaBits, valueBits);
      candidates.push({ cost: packed.byteLength + header.byteLength, packed, header });
    }
  }

  let best = candidates[0];
  for (const candidate of candidates.slice(1)) {
    if (best === undefined || candidate.cost < best.cost) best = candidate;
  }
  if (best === undefined) {
    throw new LanceError('INTERNAL_ERROR', 'Planar ALP could not pack its signed integer stream');
  }
  const exceptionPositionBuffer = new Uint8Array(exceptionPositions.length * 2);
  const positionsView = new DataView(exceptionPositionBuffer.buffer);
  for (let index = 0; index < exceptionPositions.length; index += 1) {
    positionsView.setUint16(index * 2, exceptionPositions[index]!, true);
  }
  const rawExceptionValues = exceptionPositions.map((position) =>
    bytes.subarray(position * widthBytes, (position + 1) * widthBytes));
  return [best.packed, best.header, exceptionPositionBuffer, concatBytes(rawExceptionValues)];
}

function planarAlpRdChunk(bytes: Uint8Array): PlanarAlpBuffers | undefined {
  const { words } = planarAlpValues(bytes, 64);
  if (words.length === 0) return undefined;
  const rawBytes = words.length * 8;
  let best: { readonly cost: number; readonly buffers: PlanarAlpBuffers } | undefined;
  for (let rightBits = 8; rightBits <= 56; rightBits += 8) {
    const mask = (1n << BigInt(rightBits)) - 1n;
    const dictionary = [...new Set(words.map((word) => (word >> BigInt(rightBits)) << BigInt(rightBits)))]
      .sort((left, right) => left < right ? -1 : left > right ? 1 : 0);
    const dictionaryIndex = new Map(dictionary.map((word, index) => [word, index]));
    const rightParts = words.map((word) => word & mask);
    const indexBits = planarAlpBitWidth(BigInt(dictionary.length - 1));
    const indices = indexBits === 0
      ? []
      : words.map((word) => BigInt(dictionaryIndex.get((word >> BigInt(rightBits)) << BigInt(rightBits))!));
    const rightBuffer = planarAlpPack(rightParts, rightBits, 64);
    const indexBuffer = indexBits === 0 ? new Uint8Array(0) : planarAlpPack(indices, indexBits, 64);
    const dictionaryBuffer = planarAlpIntegerBytes(dictionary, 64);
    const header = new Uint8Array(8);
    header[0] = 0x04;
    header[1] = rightBits;
    header[2] = indexBits;
    new DataView(header.buffer).setUint32(4, dictionary.length, true);
    const cost = rightBuffer.byteLength + header.byteLength + dictionaryBuffer.byteLength + indexBuffer.byteLength;
    if (cost < rawBytes && cost <= MAX_MINI_BLOCK_BYTES && (best === undefined || cost < best.cost)) {
      best = { cost, buffers: [rightBuffer, header, dictionaryBuffer, indexBuffer] };
    }
  }
  return best?.buffers;
}

export function planarAlpChunk(bytes: Uint8Array, valueBits: 32 | 64): PlanarAlpBuffers {
  const decimal = planarAlpDecimalChunk(bytes, valueBits);
  if (valueBits === 32) return decimal;
  const rd = planarAlpRdChunk(bytes);
  const decimalSize = decimal.reduce((size, buffer) => size + buffer.byteLength, 0);
  const rdSize = rd?.reduce((size, buffer) => size + buffer.byteLength, 0);
  return rd !== undefined && rdSize! < decimalSize ? rd : decimal;
}
