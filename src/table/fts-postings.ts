import { LanceError } from '../errors.js';

export type LanceFtsPostingFormatVersion = 2 | 3;

export interface LanceFtsPostingEntry {
  readonly documentId: number;
  readonly frequency: number;
  readonly positions?: readonly number[];
}

export interface LanceFtsEncodedPostingList {
  readonly blocks: readonly Uint8Array[];
  readonly positions?: Uint8Array;
  readonly positionBlockOffsets?: readonly number[];
}

export interface LanceFtsDecodedPosting {
  readonly documentId: number;
  readonly frequency: number;
}

const UINT32_MAX = 0xffff_ffff;
const INT32_MAX = 0x7fff_ffff;
const MAX_PFOR_EXCEPTIONS = 31;
const MAX_FLOAT32 = 3.4028234663852886e38;

function bitWidth(value: number): number {
  return value === 0 ? 0 : 32 - Math.clz32(value);
}

function maxBitWidth(values: readonly number[]): number {
  let max = 0;
  for (const value of values) max = Math.max(max, bitWidth(value));
  return max;
}

function packUnsigned(values: readonly number[], width: number): Uint8Array {
  if (width === 0) return new Uint8Array();
  const lanes = values.length === 256 ? 8 : 4;
  const wordCount = Math.ceil(values.length * width / 32);
  const words = new Uint32Array(wordCount);
  const mask = width === 32 ? UINT32_MAX : 2 ** width - 1;
  for (let index = 0; index < values.length; index += 1) {
    const value = values[index]!;
    if (value > mask) throw new LanceError('CORRUPT_FILE', 'FTS bitpacked value exceeds its declared width');
    const bitOffset = Math.floor(index / lanes) * width;
    const wordIndex = Math.floor(bitOffset / 32) * lanes + index % lanes;
    const shift = bitOffset % 32;
    words[wordIndex] = (words[wordIndex]! | (value << shift)) >>> 0;
    if (shift + width > 32) {
      words[wordIndex + lanes] = (words[wordIndex + lanes]! | (value >>> (32 - shift))) >>> 0;
    }
  }
  const bytes = new Uint8Array(wordCount * 4);
  const view = new DataView(bytes.buffer);
  for (let index = 0; index < wordCount; index += 1) view.setUint32(index * 4, words[index]!, true);
  return bytes;
}

function unpackUnsigned(bytes: Uint8Array, width: number, count: number): number[] {
  const expectedLength = count * width / 8;
  if (!Number.isInteger(expectedLength) || bytes.byteLength !== expectedLength) {
    throw new LanceError('CORRUPT_FILE', 'FTS bitpacked block has an invalid byte length');
  }
  if (width === 0) return new Array<number>(count).fill(0);
  const words = new Uint32Array(bytes.byteLength / 4);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  for (let index = 0; index < words.length; index += 1) words[index] = view.getUint32(index * 4, true);
  const mask = width === 32 ? UINT32_MAX : 2 ** width - 1;
  const lanes = count === 256 ? 8 : 4;
  const values = new Array<number>(count);
  for (let index = 0; index < count; index += 1) {
    const bitOffset = Math.floor(index / lanes) * width;
    const wordIndex = Math.floor(bitOffset / 32) * lanes + index % lanes;
    const shift = bitOffset % 32;
    let value = words[wordIndex]! >>> shift;
    if (shift + width > 32) value |= words[wordIndex + lanes]! << (32 - shift);
    values[index] = (value & mask) >>> 0;
  }
  return values;
}

function appendU32(bytes: number[], value: number): void {
  bytes.push(value & 0xff, (value >>> 8) & 0xff, (value >>> 16) & 0xff, (value >>> 24) & 0xff);
}

function readU32(bytes: Uint8Array, offset: number, label: string): number {
  if (offset + 4 > bytes.byteLength) throw new LanceError('CORRUPT_FILE', `${label} is truncated`);
  return new DataView(bytes.buffer, bytes.byteOffset + offset, 4).getUint32(0, true);
}

function encodeVarint(bytes: number[], value: number): void {
  if (!Number.isSafeInteger(value) || value < 0 || value > UINT32_MAX) {
    throw new LanceError('CORRUPT_FILE', 'FTS varint value must be a uint32');
  }
  let remaining = value;
  while (remaining >= 0x80) {
    bytes.push((remaining & 0x7f) | 0x80);
    remaining = Math.floor(remaining / 0x80);
  }
  bytes.push(remaining);
}

function decodeVarint(bytes: Uint8Array, state: { offset: number }, label: string): number {
  let value = 0;
  let shift = 0;
  for (let count = 0; count < 5; count += 1) {
    if (state.offset >= bytes.byteLength) throw new LanceError('CORRUPT_FILE', `${label} contains a truncated varint`);
    const byte = bytes[state.offset++]!;
    const part = byte & 0x7f;
    if (shift === 28 && part > 0x0f) throw new LanceError('CORRUPT_FILE', `${label} contains an overflowing varint`);
    value += part * 2 ** shift;
    if ((byte & 0x80) === 0) return value;
    shift += 7;
  }
  throw new LanceError('CORRUPT_FILE', `${label} contains an invalid varint`);
}

function encodeFullBlock(
  entries: readonly LanceFtsPostingEntry[],
  size: 128 | 256,
): Uint8Array {
  if (entries.length !== size) throw new LanceError('CORRUPT_FILE', 'FTS full posting block has the wrong number of documents');
  const documentIds = entries.map((entry) => entry.documentId);
  const frequencies = entries.map((entry) => entry.frequency);
  const base = documentIds[0]!;
  const deltas = documentIds.map((documentId, index) => documentId - (index === 0 ? base : documentIds[index - 1]!));
  const documentWidth = maxBitWidth(deltas);
  const frequencyWidth = maxBitWidth(frequencies);
  const bytes: number[] = [];
  if (size === 128) {
    const score = new Uint8Array(4);
    new DataView(score.buffer).setFloat32(0, MAX_FLOAT32, true);
    bytes.push(...score);
  }
  appendU32(bytes, base);
  bytes.push(documentWidth, ...packUnsigned(deltas, documentWidth));
  if (size === 128) {
    bytes.push(frequencyWidth, ...packUnsigned(frequencies, frequencyWidth));
  } else {
    const maxBits = frequencyWidth;
    let bestWidth = maxBits;
    let bestCost = size * maxBits / 8;
    for (let width = maxBits - 1; width >= 0; width -= 1) {
      let exceptionCount = 0;
      let exceptionBytes = 0;
      for (const frequency of frequencies) {
        if (bitWidth(frequency) > width) {
          exceptionCount += 1;
          exceptionBytes += 1 + Math.ceil(bitWidth(Math.floor(frequency / 2 ** width)) / 7);
        }
      }
      if (exceptionCount > MAX_PFOR_EXCEPTIONS) break;
      const cost = size * width / 8 + exceptionBytes;
      if (cost < bestCost) {
        bestWidth = width;
        bestCost = cost;
      }
    }
    const frequencyMask = bestWidth === 0 ? 0 : 2 ** bestWidth - 1;
    const body = frequencies.map((frequency) => frequency & frequencyMask);
    const exceptions: number[] = [];
    let exceptionCount = 0;
    for (let index = 0; index < frequencies.length; index += 1) {
      const frequency = frequencies[index]!;
      if (bitWidth(frequency) > bestWidth) {
        exceptions.push(index);
        encodeVarint(exceptions, Math.floor(frequency / 2 ** bestWidth));
        exceptionCount += 1;
      }
    }
    bytes.push(bestWidth, exceptionCount, ...packUnsigned(body, bestWidth), ...exceptions);
  }
  return Uint8Array.from(bytes);
}

function encodeTail(
  entries: readonly LanceFtsPostingEntry[],
  size: 128 | 256,
): Uint8Array {
  const bytes: number[] = [];
  if (size === 128) {
    const score = new Uint8Array(4);
    new DataView(score.buffer).setFloat32(0, MAX_FLOAT32, true);
    bytes.push(...score);
  }
  let previous = 0;
  for (let index = 0; index < entries.length; index += 1) {
    const documentId = entries[index]!.documentId;
    encodeVarint(bytes, index === 0 ? documentId : documentId - previous);
    previous = documentId;
  }
  for (const entry of entries) encodeVarint(bytes, entry.frequency);
  return Uint8Array.from(bytes);
}

function encodePositionBlock(entries: readonly LanceFtsPostingEntry[]): Uint8Array {
  const bytes: number[] = [];
  for (const entry of entries) {
    const positions = entry.positions;
    if (positions === undefined || positions.length !== entry.frequency) {
      throw new LanceError('CORRUPT_FILE', 'FTS positions do not match their posting frequency');
    }
    let previous = 0;
    for (let index = 0; index < positions.length; index += 1) {
      const position = positions[index]!;
      if (!Number.isSafeInteger(position) || position < 0 || position > INT32_MAX ||
          (index > 0 && position < previous)) {
        throw new LanceError('CORRUPT_FILE', 'FTS token positions must be ordered non-negative int32 values');
      }
      encodeVarint(bytes, index === 0 ? position : position - previous);
      previous = position;
    }
  }
  return Uint8Array.from(bytes);
}

export function encodeLanceFtsPostingList(
  entries: readonly LanceFtsPostingEntry[],
  version: LanceFtsPostingFormatVersion,
  size: 128 | 256,
  withPositions: boolean,
): LanceFtsEncodedPostingList {
  if (version === 2 && size !== 128) {
    throw new LanceError('INVALID_ARGUMENT', 'FTS format version 2 requires 128-document posting blocks');
  }
  let previousDocumentId = -1;
  for (const entry of entries) {
    if (!Number.isSafeInteger(entry.documentId) || entry.documentId < 0 || entry.documentId > UINT32_MAX ||
        entry.documentId <= previousDocumentId) {
      throw new LanceError('CORRUPT_FILE', 'FTS posting document IDs must be strictly increasing uint32 values');
    }
    if (!Number.isSafeInteger(entry.frequency) || entry.frequency < 1 || entry.frequency > UINT32_MAX) {
      throw new LanceError('CORRUPT_FILE', 'FTS posting frequency must be a positive uint32');
    }
    if (withPositions && (entry.positions === undefined || entry.positions.length !== entry.frequency)) {
      throw new LanceError('CORRUPT_FILE', 'FTS positions do not match their posting frequency');
    }
    previousDocumentId = entry.documentId;
  }
  const blocks: Uint8Array[] = [];
  const positionParts: Uint8Array[] = [];
  const positionBlockOffsets: number[] = [];
  let positionByteLength = 0;
  for (let start = 0; start < entries.length; start += size) {
    const chunk = entries.slice(start, start + size);
    if (chunk.length === size) blocks.push(encodeFullBlock(chunk, size));
    else blocks.push(encodeTail(chunk, size));
    if (withPositions) {
      if (positionByteLength > UINT32_MAX) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'FTS position offsets exceed the uint32 format limit');
      }
      positionBlockOffsets.push(positionByteLength);
      const part = encodePositionBlock(chunk);
      positionParts.push(part);
      positionByteLength += part.byteLength;
    }
  }
  if (!withPositions) return { blocks };
  const positionBytes = new Uint8Array(positionByteLength);
  let offset = 0;
  for (const part of positionParts) {
    positionBytes.set(part, offset);
    offset += part.byteLength;
  }
  return { blocks, positions: positionBytes, positionBlockOffsets };
}

function decodeFullBlock(
  block: Uint8Array,
  size: 128 | 256,
): LanceFtsDecodedPosting[] {
  const scorePrefixLength = size === 128 ? 4 : 0;
  let offset = scorePrefixLength;
  const base = readU32(block, offset, 'FTS posting block');
  offset += 4;
  if (offset >= block.byteLength) throw new LanceError('CORRUPT_FILE', 'FTS posting block is missing the document bit width');
  const documentWidth = block[offset++]!;
  if (documentWidth > 32) throw new LanceError('CORRUPT_FILE', 'FTS document bit width exceeds 32');
  const documentByteLength = size * documentWidth / 8;
  const documentDeltas = unpackUnsigned(block.subarray(offset, offset + documentByteLength), documentWidth, size);
  offset += documentByteLength;
  let frequencyWidth: number;
  let frequencies: number[];
  if (size === 128) {
    if (offset >= block.byteLength) throw new LanceError('CORRUPT_FILE', 'FTS posting block is missing the frequency bit width');
    frequencyWidth = block[offset++]!;
    if (frequencyWidth > 32) throw new LanceError('CORRUPT_FILE', 'FTS frequency bit width exceeds 32');
    const frequencyByteLength = size * frequencyWidth / 8;
    frequencies = unpackUnsigned(block.subarray(offset, offset + frequencyByteLength), frequencyWidth, size);
    offset += frequencyByteLength;
  } else {
    if (offset + 2 > block.byteLength) throw new LanceError('CORRUPT_FILE', 'FTS PFor block is truncated');
    frequencyWidth = block[offset++]!;
    const exceptionCount = block[offset++]!;
    if (frequencyWidth > 32 || exceptionCount > MAX_PFOR_EXCEPTIONS) {
      throw new LanceError('CORRUPT_FILE', 'FTS PFor block metadata is invalid');
    }
    const frequencyByteLength = size * frequencyWidth / 8;
    frequencies = unpackUnsigned(block.subarray(offset, offset + frequencyByteLength), frequencyWidth, size);
    offset += frequencyByteLength;
    const seenExceptions = new Set<number>();
    for (let index = 0; index < exceptionCount; index += 1) {
      if (offset >= block.byteLength) throw new LanceError('CORRUPT_FILE', 'FTS PFor exception is truncated');
      const itemIndex = block[offset++]!;
      if (itemIndex >= size || seenExceptions.has(itemIndex)) {
        throw new LanceError('CORRUPT_FILE', 'FTS PFor exception index is invalid');
      }
      seenExceptions.add(itemIndex);
      const varintState = { offset };
      const high = decodeVarint(block, varintState, 'FTS PFor block');
      offset = varintState.offset;
      const value = frequencies[itemIndex]! + high * 2 ** frequencyWidth;
      if (!Number.isSafeInteger(value) || value > UINT32_MAX) {
        throw new LanceError('CORRUPT_FILE', 'FTS PFor frequency exceeds uint32');
      }
      frequencies[itemIndex] = value;
    }
  }
  if (offset !== block.byteLength) throw new LanceError('CORRUPT_FILE', 'FTS posting block has trailing bytes');
  const postings: LanceFtsDecodedPosting[] = [];
  let documentId = base;
  for (let index = 0; index < size; index += 1) {
    documentId += documentDeltas[index]!;
    const frequency = frequencies[index]!;
    if (!Number.isSafeInteger(documentId) || documentId > UINT32_MAX || frequency < 1) {
      throw new LanceError('CORRUPT_FILE', 'FTS posting block contains an invalid document or frequency');
    }
    if (index > 0 && documentId <= postings[index - 1]!.documentId) {
      throw new LanceError('CORRUPT_FILE', 'FTS posting block document IDs are not strictly increasing');
    }
    postings.push({ documentId, frequency });
  }
  return postings;
}

function decodeTail(
  block: Uint8Array,
  count: number,
  size: 128 | 256,
): LanceFtsDecodedPosting[] {
  const offset = { offset: size === 128 ? 4 : 0 };
  if (offset.offset > block.byteLength) throw new LanceError('CORRUPT_FILE', 'FTS posting tail is truncated');
  const documentIds: number[] = [];
  let previous = 0;
  for (let index = 0; index < count; index += 1) {
    const delta = decodeVarint(block, offset, 'FTS posting tail');
    const documentId = index === 0 ? delta : previous + delta;
    if (!Number.isSafeInteger(documentId) || documentId > UINT32_MAX || (index > 0 && documentId <= previous)) {
      throw new LanceError('CORRUPT_FILE', 'FTS posting tail document IDs are invalid');
    }
    documentIds.push(documentId);
    previous = documentId;
  }
  const postings: LanceFtsDecodedPosting[] = [];
  for (const documentId of documentIds) {
    const frequency = decodeVarint(block, offset, 'FTS posting tail');
    if (frequency < 1) throw new LanceError('CORRUPT_FILE', 'FTS posting tail frequency must be positive');
    postings.push({ documentId, frequency });
  }
  if (offset.offset !== block.byteLength) throw new LanceError('CORRUPT_FILE', 'FTS posting tail has trailing bytes');
  return postings;
}

export function decodeLanceFtsPostingList(
  blocks: readonly Uint8Array[],
  length: number,
  version: LanceFtsPostingFormatVersion,
  size: 128 | 256,
): LanceFtsDecodedPosting[] {
  if (!Number.isSafeInteger(length) || length < 1 || length > UINT32_MAX) {
    throw new LanceError('CORRUPT_FILE', 'FTS posting list length must be a positive uint32');
  }
  if (version === 2 && size !== 128) {
    throw new LanceError('CORRUPT_FILE', 'FTS format version 2 requires 128-document posting blocks');
  }
  const expectedBlocks = Math.ceil(length / size);
  if (blocks.length !== expectedBlocks) throw new LanceError('CORRUPT_FILE', 'FTS posting block count does not match its length');
  const fullBlockCount = Math.floor(length / size);
  const postings: LanceFtsDecodedPosting[] = [];
  for (let index = 0; index < fullBlockCount; index += 1) {
    postings.push(...decodeFullBlock(blocks[index]!, size));
  }
  const tailCount = length % size;
  if (tailCount > 0) postings.push(...decodeTail(blocks[fullBlockCount]!, tailCount, size));
  if (postings.length !== length) throw new LanceError('CORRUPT_FILE', 'FTS posting list decoded to the wrong length');
  return postings;
}

export function decodeLanceFtsPositionBlocks(
  encoded: Uint8Array,
  offsets: readonly number[],
  frequencies: readonly number[],
  size: 128 | 256,
  codec: 'varint_doc_delta_v2' | 'packed_delta_v1' = 'varint_doc_delta_v2',
): number[][] {
  const expectedBlocks = Math.ceil(frequencies.length / size);
  if (offsets.length !== expectedBlocks || (offsets.length > 0 && offsets[0] !== 0)) {
    throw new LanceError('CORRUPT_FILE', 'FTS position block offsets do not match the posting block count');
  }
  let previousOffset = 0;
  const positions: number[][] = [];
  for (let blockIndex = 0; blockIndex < offsets.length; blockIndex += 1) {
    const start = offsets[blockIndex]!;
    const end = offsets[blockIndex + 1] ?? encoded.byteLength;
    if (!Number.isSafeInteger(start) || start !== previousOffset || end < start || end > encoded.byteLength) {
      throw new LanceError('CORRUPT_FILE', 'FTS position block offsets are invalid');
    }
    const bytes = encoded.subarray(start, end);
    const entryStart = blockIndex * size;
    const entryEnd = Math.min(entryStart + size, frequencies.length);
    const offset = { offset: 0 };
    const totalPositions = frequencies.slice(entryStart, entryEnd).reduce((sum, count) => sum + count, 0);
    const packedPositions = codec === 'packed_delta_v1' ? Math.floor(totalPositions / 128) * 128 : 0;
    let consumed = 0;
    let packedValues: number[] = [];
    const readDelta = (): number => {
      if (consumed < packedPositions) {
        if (consumed % 128 === 0) {
          if (offset.offset >= bytes.length) throw new LanceError('CORRUPT_FILE', 'FTS position block is truncated');
          const width = bytes[offset.offset++]!;
          if (width > 32) throw new LanceError('CORRUPT_FILE', 'FTS position bit width exceeds 32');
          const length = width * 16;
          packedValues = unpackUnsigned(bytes.subarray(offset.offset, offset.offset + length), width, 128);
          offset.offset += length;
        }
        return packedValues[consumed++ % 128]!;
      }
      consumed += 1;
      return decodeVarint(bytes, offset, 'FTS position block');
    };
    for (let entryIndex = entryStart; entryIndex < entryEnd; entryIndex += 1) {
      const frequency = frequencies[entryIndex]!;
      const documentPositions: number[] = [];
      let position = 0;
      for (let index = 0; index < frequency; index += 1) {
        const delta = readDelta();
        position += delta;
        if (!Number.isSafeInteger(position) || position > INT32_MAX) {
          throw new LanceError('CORRUPT_FILE', 'FTS position exceeds the int32 format limit');
        }
        documentPositions.push(position);
      }
      positions.push(documentPositions);
    }
    if (offset.offset !== bytes.byteLength) throw new LanceError('CORRUPT_FILE', 'FTS position block has trailing bytes');
    previousOffset = end;
  }
  if (previousOffset !== encoded.byteLength || positions.length !== frequencies.length) {
    throw new LanceError('CORRUPT_FILE', 'FTS position stream does not match its postings');
  }
  return positions;
}
