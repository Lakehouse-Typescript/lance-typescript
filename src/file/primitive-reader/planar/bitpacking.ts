import { LanceError } from '../../../errors.js';
import { decodeScalar, isVariableWidthType, littleEndianInteger, primitiveBitWidth } from '../scalar.js';
import type { LancePrimitiveValue } from '../types.js';

export function decodePlanarFastLanesBlock(
  bytes: Uint8Array,
  widthBits: 8 | 16 | 32 | 64,
  packedBits: number,
): readonly bigint[] {
  if (bytes.byteLength !== packedBits * 128) {
    throw new LanceError('CORRUPT_FILE', 'Planar FastLanes block length does not match its packed width');
  }
  if (packedBits === 0) return Array.from({ length: 1024 }, () => 0n);
  const lanes = 1024 / widthBits;
  const wordBytes = widthBits / 8;
  const order = [0, 4, 2, 6, 1, 5, 3, 7] as const;
  const mask = (1n << BigInt(packedBits)) - 1n;
  const values = new Array<bigint>(1024);
  for (let row = 0; row < widthBits; row += 1) {
    for (let lane = 0; lane < lanes; lane += 1) {
      const index = order[Math.floor(row / 8)]! * 16 + (row % 8) * 128 + lane;
      const bitOffset = row * packedBits;
      const wordIndex = Math.floor(bitOffset / widthBits);
      const offsetInWord = bitOffset % widthBits;
      const wordOffset = (wordIndex * lanes + lane) * wordBytes;
      let value = littleEndianInteger(bytes, wordOffset, wordBytes) >> BigInt(offsetInWord);
      if (offsetInWord + packedBits > widthBits) {
        const nextWordOffset = ((wordIndex + 1) * lanes + lane) * wordBytes;
        value |= littleEndianInteger(bytes, nextWordOffset, wordBytes) << BigInt(widthBits - offsetInWord);
      }
      values[index] = value & mask;
    }
  }
  return values;
}

function decodePlanarPackedBlock128(bytes: Uint8Array, packedBits: number): readonly bigint[] {
  if (bytes.byteLength !== packedBits * 128) {
    throw new LanceError('CORRUPT_FILE', 'Planar 128-bit FastLanes block length does not match its packed width');
  }
  if (packedBits === 0) return Array.from({ length: 1024 }, () => 0n);
  if (packedBits === 128) {
    return Array.from({ length: 1024 }, (_, index) => littleEndianInteger(bytes, index * 16, 16));
  }
  if (packedBits <= 64) {
    const wordWidth: 32 | 64 = packedBits <= 32 ? 32 : 64;
    return decodePlanarFastLanesBlock(bytes, wordWidth, packedBits);
  }
  const lowBytes = 1024 * 8;
  const highBits = packedBits - 64;
  const lows = Array.from(
    { length: 1024 },
    (_, index) => littleEndianInteger(bytes, index * 8, 8),
  );
  const highs = decodePlanarFastLanesBlock(bytes.subarray(lowBytes), 64, highBits);
  return lows.map((low, index) => low | (highs[index]! << 64n));
}

function writePlanarLittleEndianWord(
  bytes: Uint8Array,
  offset: number,
  widthBytes: number,
  value: bigint,
): void {
  for (let index = 0; index < widthBytes; index += 1) {
    bytes[offset + index] = Number((value >> BigInt(index * 8)) & 0xffn);
  }
}

function decodePlanarDenseBitpackedValues(
  bytes: Uint8Array,
  valueCount: number,
  packedBits: number,
): readonly bigint[] {
  if (!Number.isInteger(valueCount) || valueCount < 0 || !Number.isInteger(packedBits) ||
    packedBits < 0 || packedBits > 64) {
    throw new LanceError('CORRUPT_FILE', 'Planar dense bitpacking dimensions are invalid');
  }
  const bitCount = BigInt(valueCount) * BigInt(packedBits);
  const expectedBytes = Number((bitCount + 7n) / 8n);
  if (!Number.isSafeInteger(expectedBytes) || bytes.byteLength !== expectedBytes) {
    throw new LanceError('CORRUPT_FILE', 'Planar dense bitpacked buffer length does not match its values');
  }
  const values = new Array<bigint>(valueCount);
  for (let index = 0; index < valueCount; index += 1) {
    let value = 0n;
    const bitOffset = index * packedBits;
    for (let bit = 0; bit < packedBits; bit += 1) {
      const sourceBit = bitOffset + bit;
      if ((bytes[Math.floor(sourceBit / 8)]! & (1 << (sourceBit % 8))) !== 0) {
        value |= 1n << BigInt(bit);
      }
    }
    values[index] = value;
  }
  const usedBitsInFinalByte = Number(bitCount % 8n);
  if (usedBitsInFinalByte !== 0 && bytes.byteLength > 0) {
    const unusedMask = (0xff << usedBitsInFinalByte) & 0xff;
    if ((bytes[bytes.byteLength - 1]! & unusedMask) !== 0) {
      throw new LanceError('CORRUPT_FILE', 'Planar dense bitpacked buffer has nonzero padding bits');
    }
  }
  return values;
}

export function decodePlanarShiftedBitpacked(
  bytes: Uint8Array,
  itemCount: number,
  widthBits: 16 | 32 | 64,
  packedBits: number,
  trailingZeroBits: number,
): Uint8Array {
  if (!Number.isInteger(itemCount) || itemCount < 0 || !Number.isInteger(packedBits) || packedBits < 1 ||
    !Number.isInteger(trailingZeroBits) || trailingZeroBits < 1 || packedBits + trailingZeroBits > widthBits) {
    throw new LanceError('CORRUPT_FILE', 'Planar ShiftedBitpacking dimensions are invalid');
  }
  const widthBytes = widthBits / 8;
  const fullBlockCount = Math.floor(itemCount / 1024);
  const tailCount = itemCount % 1024;
  const packedBlockBytes = packedBits * 128;
  const fullBytes = fullBlockCount * packedBlockBytes;
  const tailBytes = Math.ceil(tailCount * packedBits / 8);
  const expectedBytes = fullBytes + tailBytes;
  const outputByteLength = itemCount * widthBytes;
  if (!Number.isSafeInteger(expectedBytes) || !Number.isSafeInteger(outputByteLength) || bytes.byteLength !== expectedBytes) {
    throw new LanceError('CORRUPT_FILE', 'Planar ShiftedBitpacking payload length does not match its leaf count');
  }
  const outputBytes = new Uint8Array(outputByteLength);
  const wordMask = (1n << BigInt(widthBits)) - 1n;
  let sourceOffset = 0;
  for (let block = 0; block < fullBlockCount; block += 1) {
    const residuals = decodePlanarFastLanesBlock(
      bytes.subarray(sourceOffset, sourceOffset + packedBlockBytes),
      widthBits,
      packedBits,
    );
    for (let index = 0; index < 1024; index += 1) {
      writePlanarLittleEndianWord(
        outputBytes,
        (block * 1024 + index) * widthBytes,
        widthBytes,
        (residuals[index]! << BigInt(trailingZeroBits)) & wordMask,
      );
    }
    sourceOffset += packedBlockBytes;
  }
  if (tailCount > 0) {
    const residuals = decodePlanarDenseBitpackedValues(
      bytes.subarray(sourceOffset),
      tailCount,
      packedBits,
    );
    for (let index = 0; index < tailCount; index += 1) {
      writePlanarLittleEndianWord(
        outputBytes,
        (fullBlockCount * 1024 + index) * widthBytes,
        widthBytes,
        (residuals[index]! << BigInt(trailingZeroBits)) & wordMask,
      );
    }
  }
  return outputBytes;
}

export function decodePlanarIntegerBitpackingChunk(
  bytes: Uint8Array,
  itemCount: number,
  logicalType: string,
  widthBits: 8 | 16 | 32 | 64,
): readonly LancePrimitiveValue[] {
  if (!Number.isInteger(itemCount) || itemCount < 1 || itemCount > 1024) {
    throw new LanceError('CORRUPT_FILE', 'Planar IntegerBitpacking chunk count must be between 1 and 1024');
  }
  const widthBytes = widthBits / 8;
  if (bytes.byteLength < widthBytes) {
    throw new LanceError('CORRUPT_FILE', 'Planar IntegerBitpacking control word is truncated');
  }
  const control = littleEndianInteger(bytes, 0, widthBytes);
  const mode = Number(control & 3n);
  const packedBitsValue = control >> 2n;
  if (mode > 1 || packedBitsValue > BigInt(widthBits)) {
    throw new LanceError('CORRUPT_FILE', 'Planar IntegerBitpacking control word has an invalid mode or packed width');
  }
  if (mode === 1 && itemCount < 2) {
    throw new LanceError('CORRUPT_FILE', 'Planar IntegerBitpacking delta mode requires at least two values');
  }
  const packedBits = Number(packedBitsValue);
  const referenceWords = mode === 0 ? 1 : 2;
  const payloadOffset = widthBytes * (1 + referenceWords);
  const residualCount = itemCount === 1024 ? 1024 : itemCount - (mode === 1 ? 1 : 0);
  const payloadBitCount = BigInt(residualCount) * BigInt(packedBits);
  const payloadByteCount = Number((payloadBitCount + 7n) / 8n);
  const expectedLength = payloadOffset + payloadByteCount;
  if (!Number.isSafeInteger(expectedLength) || expectedLength > 8186 || bytes.byteLength !== expectedLength) {
    throw new LanceError('CORRUPT_FILE', 'Planar IntegerBitpacking value buffer length does not match its chunk');
  }

  let residuals: readonly bigint[];
  const payload = bytes.subarray(payloadOffset);
  if (itemCount === 1024) {
    residuals = decodePlanarFastLanesBlock(payload, widthBits, packedBits);
  } else {
    residuals = decodePlanarDenseBitpackedValues(payload, residualCount, packedBits);
  }

  if (mode === 1 && itemCount === 1024 && residuals[1023] !== 0n) {
    throw new LanceError('CORRUPT_FILE', 'Planar IntegerBitpacking delta chunk has a nonzero final residual');
  }
  const base = littleEndianInteger(bytes, widthBytes, widthBytes);
  const delta = mode === 1 ? littleEndianInteger(bytes, widthBytes * 2, widthBytes) : 0n;
  const wordMask = (1n << BigInt(widthBits)) - 1n;
  const outputBytes = new Uint8Array(itemCount * widthBytes);
  if (mode === 0) {
    for (let index = 0; index < itemCount; index += 1) {
      writePlanarLittleEndianWord(
        outputBytes,
        index * widthBytes,
        widthBytes,
        (base + residuals[index]!) & wordMask,
      );
    }
  } else {
    let previous = base;
    writePlanarLittleEndianWord(outputBytes, 0, widthBytes, previous);
    for (let index = 1; index < itemCount; index += 1) {
      previous = (previous + delta + residuals[index - 1]!) & wordMask;
      writePlanarLittleEndianWord(outputBytes, index * widthBytes, widthBytes, previous);
    }
  }
  return Array.from({ length: itemCount }, (_, index) =>
    decodeScalar(outputBytes, index * widthBytes, logicalType));
}

export function decodePlanarChunkedInlineBitpacked(
  bytes: Uint8Array,
  itemCount: number,
  widthBits: 8 | 16 | 32 | 64 | 128,
): Uint8Array {
  const widthBytes = widthBits / 8;
  const output = new Uint8Array(itemCount * widthBytes);
  let cursor = 0;
  for (let start = 0; start < itemCount; start += 1024) {
    if (cursor + widthBytes > bytes.byteLength) {
      throw new LanceError('CORRUPT_FILE', 'Planar InlineBitpacking segment header is truncated');
    }
    const packedBitsValue = littleEndianInteger(bytes, cursor, widthBytes);
    cursor += widthBytes;
    if (packedBitsValue > BigInt(widthBits)) {
      throw new LanceError('CORRUPT_FILE', 'Planar InlineBitpacking width exceeds the scalar width');
    }
    const packedBits = Number(packedBitsValue);
    const packedBytes = packedBits * 128;
    if (cursor + packedBytes > bytes.byteLength) {
      throw new LanceError('CORRUPT_FILE', 'Planar InlineBitpacking payload is truncated');
    }
    const segment = widthBits === 128
      ? decodePlanarPackedBlock128(bytes.subarray(cursor, cursor + packedBytes), packedBits)
      : decodePlanarFastLanesBlock(
        bytes.subarray(cursor, cursor + packedBytes),
        widthBits,
        packedBits,
      );
    const segmentCount = Math.min(1024, itemCount - start);
    for (let index = 0; index < segmentCount; index += 1) {
      writePlanarLittleEndianWord(output, (start + index) * widthBytes, widthBytes, segment[index]!);
    }
    cursor += packedBytes;
  }
  if (cursor !== bytes.byteLength) {
    throw new LanceError('CORRUPT_FILE', 'Planar InlineBitpacking buffer has trailing bytes');
  }
  return output;
}

export function decodePlanarChunkedOutOfLineBitpacked(
  bytes: Uint8Array,
  itemCount: number,
  widthBits: 8 | 16 | 32 | 64 | 128,
  packedBits: number,
): Uint8Array {
  const widthBytes = widthBits / 8;
  const fullBlockCount = Math.floor(itemCount / 1024);
  const tailCount = itemCount % 1024;
  const packedBlockBytes = packedBits * 128;
  const fullBytes = fullBlockCount * packedBlockBytes;
  const rawTailBytes = tailCount * widthBytes;
  const packedTailBytes = tailCount === 0 ? 0 : packedBlockBytes;
  if (!Number.isSafeInteger(fullBytes + rawTailBytes) || !Number.isSafeInteger(fullBytes + packedTailBytes)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Planar OutOfLineBitpacking payload is too large for this runtime');
  }
  let tailIsRaw = true;
  if (tailCount > 0) {
    if (fullBytes + rawTailBytes === bytes.byteLength) tailIsRaw = true;
    else if (fullBytes + packedTailBytes === bytes.byteLength) tailIsRaw = false;
    else throw new LanceError('CORRUPT_FILE', 'Planar OutOfLineBitpacking length does not match its item count');
  } else if (fullBytes !== bytes.byteLength) {
    throw new LanceError('CORRUPT_FILE', 'Planar OutOfLineBitpacking length does not match its item count');
  }
  const output = new Uint8Array(itemCount * widthBytes);
  let cursor = 0;
  for (let block = 0; block < fullBlockCount; block += 1) {
    const packed = bytes.subarray(cursor, cursor + packedBlockBytes);
    const values = widthBits === 128
      ? decodePlanarPackedBlock128(packed, packedBits)
      : decodePlanarFastLanesBlock(packed, widthBits, packedBits);
    for (let index = 0; index < 1024; index += 1) {
      writePlanarLittleEndianWord(output, (block * 1024 + index) * widthBytes, widthBytes, values[index]!);
    }
    cursor += packedBlockBytes;
  }
  if (tailCount > 0) {
    if (tailIsRaw) {
      output.set(bytes.subarray(cursor, cursor + rawTailBytes), fullBlockCount * 1024 * widthBytes);
      cursor += rawTailBytes;
    } else {
      const packed = bytes.subarray(cursor, cursor + packedBlockBytes);
      const values = widthBits === 128
        ? decodePlanarPackedBlock128(packed, packedBits)
        : decodePlanarFastLanesBlock(packed, widthBits, packedBits);
      for (let index = 0; index < tailCount; index += 1) {
        writePlanarLittleEndianWord(
          output,
          (fullBlockCount * 1024 + index) * widthBytes,
          widthBytes,
          values[index]!,
        );
      }
      cursor += packedBlockBytes;
    }
  }
  if (cursor !== bytes.byteLength) {
    throw new LanceError('CORRUPT_FILE', 'Planar OutOfLineBitpacking buffer has trailing bytes');
  }
  return output;
}

export function decodePlanarByteStreamSplitValues(
  bytes: Uint8Array,
  itemCount: number,
  logicalType: string,
): readonly LancePrimitiveValue[] {
  if (!Number.isSafeInteger(itemCount) || itemCount < 0 || isVariableWidthType(logicalType) ||
    logicalType === 'bool' || logicalType === 'null') {
    throw new LanceError('CORRUPT_FILE', 'ByteStreamSplit does not match the scalar type or item count');
  }
  const widthBits = primitiveBitWidth(logicalType);
  if (widthBits !== 16 && widthBits !== 32 && widthBits !== 64) {
    throw new LanceError('CORRUPT_FILE', 'ByteStreamSplit requires a 16-, 32-, or 64-bit scalar');
  }
  const widthBytes = widthBits / 8;
  const expectedLength = itemCount * widthBytes;
  if (!Number.isSafeInteger(expectedLength) || bytes.byteLength !== expectedLength) {
    throw new LanceError('CORRUPT_FILE', 'ByteStreamSplit buffer length does not match its item count');
  }
  const valueMajor = new Uint8Array(expectedLength);
  for (let byte = 0; byte < widthBytes; byte += 1) {
    for (let index = 0; index < itemCount; index += 1) {
      valueMajor[index * widthBytes + byte] = bytes[byte * itemCount + index]!;
    }
  }
  return Array.from({ length: itemCount }, (_, index) =>
    decodeScalar(valueMajor, index * widthBytes, logicalType));
}
