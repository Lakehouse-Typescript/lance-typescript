import { LanceError } from '../../../errors.js';
import { concatBytes } from '../../../protobuf/writer.js';

export function planarChunkedPackedBitWidth(
  values: readonly (Uint8Array | null)[],
  widthBits: number,
): number | undefined {
  if (![8, 16, 32, 64, 128].includes(widthBits)) return undefined;
  let bitwiseOr = 0n;
  for (const value of values) {
    if (value === null) continue;
    let integer = 0n;
    for (let index = value.byteLength - 1; index >= 0; index -= 1) {
      integer = (integer << 8n) | BigInt(value[index]!);
    }
    bitwiseOr |= integer;
  }
  return bitwiseOr === 0n ? 0 : bitwiseOr.toString(2).length;
}

export function writePlanarLittleEndianWord(
  bytes: Uint8Array,
  offset: number,
  widthBytes: number,
  value: bigint,
): void {
  for (let index = 0; index < widthBytes; index += 1) {
    bytes[offset + index] = Number((value >> BigInt(index * 8)) & 0xffn);
  }
}

export function encodePlanarFastLanesBlock(
  values: readonly bigint[],
  widthBits: 8 | 16 | 32 | 64,
  packedBits: number,
): Uint8Array {
  if (values.length !== 1024 || packedBits < 0 || packedBits > widthBits) {
    throw new LanceError('INTERNAL_ERROR', 'Planar FastLanes block has an invalid shape');
  }
  if (packedBits === 0) return new Uint8Array(0);
  const lanes = 1024 / widthBits;
  const wordBytes = widthBits / 8;
  const wordMask = (1n << BigInt(widthBits)) - 1n;
  const valueMask = (1n << BigInt(packedBits)) - 1n;
  const words = Array.from({ length: packedBits * lanes }, () => 0n);
  const order = [0, 4, 2, 6, 1, 5, 3, 7] as const;
  for (let row = 0; row < widthBits; row += 1) {
    for (let lane = 0; lane < lanes; lane += 1) {
      const valueIndex = order[Math.floor(row / 8)]! * 16 + (row % 8) * 128 + lane;
      const value = values[valueIndex]! & valueMask;
      const bitOffset = row * packedBits;
      const wordIndex = Math.floor(bitOffset / widthBits);
      const offsetInWord = bitOffset % widthBits;
      const outputIndex = wordIndex * lanes + lane;
      words[outputIndex] = (words[outputIndex]! | (value << BigInt(offsetInWord))) & wordMask;
      if (offsetInWord + packedBits > widthBits) {
        const nextIndex = (wordIndex + 1) * lanes + lane;
        words[nextIndex] = (words[nextIndex]! | (value >> BigInt(widthBits - offsetInWord))) & wordMask;
      }
    }
  }
  const output = new Uint8Array(packedBits * 128);
  for (let index = 0; index < words.length; index += 1) {
    writePlanarLittleEndianWord(output, index * wordBytes, wordBytes, words[index]!);
  }
  return output;
}

export function encodePlanarPackedBlock128(values: readonly bigint[], packedBits: number): Uint8Array {
  if (values.length !== 1024 || packedBits < 0 || packedBits > 128) {
    throw new LanceError('INTERNAL_ERROR', 'Planar 128-bit FastLanes block has an invalid shape');
  }
  if (packedBits === 0) return new Uint8Array(0);
  if (packedBits === 128) {
    const output = new Uint8Array(1024 * 16);
    for (let index = 0; index < values.length; index += 1) {
      writePlanarLittleEndianWord(output, index * 16, 16, values[index]!);
    }
    return output;
  }
  if (packedBits <= 64) {
    return encodePlanarFastLanesBlock(
      values,
      packedBits <= 32 ? 32 : 64,
      packedBits,
    );
  }
  const lows = new Uint8Array(1024 * 8);
  const highs = new Array<bigint>(1024);
  for (let index = 0; index < values.length; index += 1) {
    writePlanarLittleEndianWord(lows, index * 8, 8, values[index]!);
    highs[index] = values[index]! >> 64n;
  }
  return concatBytes([lows, encodePlanarFastLanesBlock(highs, 64, packedBits - 64)]);
}

export function encodePlanarChunkedOutOfLineBuffer(
  bytes: Uint8Array,
  itemCount: number,
  widthBits: 8 | 16 | 32 | 64 | 128,
  packedBits: number,
): Uint8Array {
  const widthBytes = widthBits / 8;
  const expectedLength = itemCount * widthBytes;
  if (!Number.isSafeInteger(expectedLength) || bytes.byteLength !== expectedLength) {
    throw new LanceError('INTERNAL_ERROR', 'Planar OutOfLineBitpacking input has an invalid byte length');
  }
  const fullBlocks = Math.floor(itemCount / 1024);
  const tailCount = itemCount % 1024;
  const packedBlockBytes = packedBits * 128;
  const blocks: Uint8Array[] = [];
  const readBlock = (start: number, count: number): bigint[] => {
    const values = Array.from({ length: 1024 }, () => 0n);
    for (let index = 0; index < count; index += 1) {
      const offset = (start + index) * widthBytes;
      let value = 0n;
      for (let byte = widthBytes - 1; byte >= 0; byte -= 1) {
        value = (value << 8n) | BigInt(bytes[offset + byte]!);
      }
      values[index] = value;
    }
    return values;
  };
  const packBlock = (values: readonly bigint[]): Uint8Array => widthBits === 128
    ? encodePlanarPackedBlock128(values, packedBits)
    : encodePlanarFastLanesBlock(values, widthBits, packedBits);

  for (let block = 0; block < fullBlocks; block += 1) {
    blocks.push(packBlock(readBlock(block * 1024, 1024)));
  }
  if (tailCount > 0) {
    const rawTailLength = tailCount * widthBytes;
    if (rawTailLength <= packedBlockBytes) {
      blocks.push(bytes.subarray(fullBlocks * 1024 * widthBytes).slice());
    } else {
      blocks.push(packBlock(readBlock(fullBlocks * 1024, tailCount)));
    }
  }
  return concatBytes(blocks);
}

export function encodePlanarDictionaryInlineBitpackingBuffer(
  values: readonly Uint8Array[],
  widthBits: 8 | 16 | 32 | 64 | 128,
  packedBits: number,
): Uint8Array {
  if (packedBits <= 0 || packedBits >= widthBits) {
    throw new LanceError('INTERNAL_ERROR', 'Generic InlineBitpacking width is invalid');
  }
  const widthBytes = widthBits / 8;
  const blocks: Uint8Array[] = [];
  for (let start = 0; start < values.length; start += 1024) {
    const block = Array.from({ length: 1024 }, () => 0n);
    const blockCount = Math.min(1024, values.length - start);
    for (let index = 0; index < blockCount; index += 1) {
      const value = values[start + index]!;
      if (value.byteLength !== widthBytes) {
        throw new LanceError('INTERNAL_ERROR', 'Generic InlineBitpacking value width is invalid');
      }
      let integer = 0n;
      for (let byte = widthBytes - 1; byte >= 0; byte -= 1) {
        integer = (integer << 8n) | BigInt(value[byte]!);
      }
      block[index] = integer;
    }
    const header = new Uint8Array(widthBytes);
    writePlanarLittleEndianWord(header, 0, widthBytes, BigInt(packedBits));
    blocks.push(header, widthBits === 128
      ? encodePlanarPackedBlock128(block, packedBits)
      : encodePlanarFastLanesBlock(block, widthBits, packedBits));
  }
  return concatBytes(blocks);
}

export function encodePlanarByteStreamSplitDictionaryBuffer(
  values: readonly Uint8Array[],
  widthBits: 16 | 32 | 64,
): Uint8Array {
  const widthBytes = widthBits / 8;
  const byteLength = values.length * widthBytes;
  if (!Number.isSafeInteger(byteLength)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Planar ByteStreamSplit dictionary exceeds the in-memory limit');
  }
  const output = new Uint8Array(byteLength);
  for (let index = 0; index < values.length; index += 1) {
    const value = values[index]!;
    if (value.byteLength !== widthBytes) {
      throw new LanceError('INTERNAL_ERROR', 'Planar ByteStreamSplit dictionary item width is invalid');
    }
    for (let byte = 0; byte < widthBytes; byte += 1) {
      output[byte * values.length + index] = value[byte]!;
    }
  }
  return output;
}

export function encodePlanarByteStreamSplitFrame(
  values: Uint8Array,
  widthBits: 16 | 32 | 64,
): Uint8Array {
  const widthBytes = widthBits / 8;
  if (values.byteLength % widthBytes !== 0) {
    throw new LanceError('INTERNAL_ERROR', 'Planar ByteStreamSplit frame does not match its scalar width');
  }
  const itemCount = values.byteLength / widthBytes;
  const output = new Uint8Array(values.byteLength);
  for (let byte = 0; byte < widthBytes; byte += 1) {
    for (let index = 0; index < itemCount; index += 1) {
      output[byte * itemCount + index] = values[index * widthBytes + byte]!;
    }
  }
  return output;
}
