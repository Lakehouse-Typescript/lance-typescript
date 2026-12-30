import { LanceError } from '../../../errors.js';
import { decodeScalar, littleEndianInteger } from '../scalar.js';
import type { LancePrimitiveValue } from '../types.js';
import { decodePlanarFastLanesBlock } from './bitpacking.js';

function decodePlanarAlpPackedValues(
  bytes: Uint8Array,
  valueCount: number,
  valueBits: 32 | 64,
  packedBits: number,
): readonly bigint[] {
  if (!Number.isSafeInteger(valueCount) || valueCount < 0 ||
    !Number.isInteger(packedBits) || packedBits < 0 || packedBits > valueBits) {
    throw new LanceError('CORRUPT_FILE', 'Planar ALP packed-stream dimensions are invalid');
  }
  if (valueCount === 0) return [];

  const wordBytes = valueBits / 8;
  const fullBlockCount = Math.floor(valueCount / 1024);
  const tailCount = valueCount % 1024;
  const packedBlockBytes = packedBits * 128;
  const fullBytes = fullBlockCount * packedBlockBytes;
  const rawTailBytes = tailCount * wordBytes;
  const packedTailBytes = tailCount === 0 ? 0 : packedBlockBytes;
  if (!Number.isSafeInteger(fullBytes + rawTailBytes) ||
    !Number.isSafeInteger(fullBytes + packedTailBytes)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Planar ALP packed stream is too large for this runtime');
  }

  let tailIsRaw = true;
  if (tailCount > 0) {
    if (fullBytes + rawTailBytes === bytes.byteLength) {
      tailIsRaw = true;
    } else if (fullBytes + packedTailBytes === bytes.byteLength) {
      tailIsRaw = false;
    } else {
      throw new LanceError('CORRUPT_FILE', 'Planar ALP packed stream length does not match its values');
    }
  } else if (fullBytes !== bytes.byteLength) {
    throw new LanceError('CORRUPT_FILE', 'Planar ALP packed stream length does not match its values');
  }

  const values: bigint[] = [];
  let cursor = 0;
  for (let blockIndex = 0; blockIndex < fullBlockCount; blockIndex += 1) {
    const block = decodePlanarFastLanesBlock(
      bytes.subarray(cursor, cursor + packedBlockBytes),
      valueBits,
      packedBits,
    );
    values.push(...block);
    cursor += packedBlockBytes;
  }
  if (tailCount > 0) {
    if (tailIsRaw) {
      const maxValue = packedBits === 0 ? 0n : (1n << BigInt(packedBits)) - 1n;
      for (let index = 0; index < tailCount; index += 1) {
        const value = littleEndianInteger(bytes, cursor + index * wordBytes, wordBytes);
        if (value > maxValue) {
          throw new LanceError('CORRUPT_FILE', 'Planar ALP raw tail value exceeds its packed width');
        }
        values.push(value);
      }
      cursor += rawTailBytes;
    } else {
      const block = decodePlanarFastLanesBlock(
        bytes.subarray(cursor, cursor + packedBlockBytes),
        valueBits,
        packedBits,
      );
      for (let index = 0; index < tailCount; index += 1) values.push(block[index]!);
      cursor += packedBlockBytes;
    }
  }
  if (cursor !== bytes.byteLength || values.length !== valueCount) {
    throw new LanceError('CORRUPT_FILE', 'Planar ALP packed stream contains trailing values');
  }
  return values;
}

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

export function decodePlanarAlpChunk(
  valueBuffers: readonly Uint8Array[],
  valueCount: number,
  logicalType: string,
  valueBits: 32 | 64,
): readonly LancePrimitiveValue[] {
  if (valueCount === 0) return [];
  if (valueBuffers.length !== 4 ||
    (valueBits === 32 && logicalType !== 'float') ||
    (valueBits === 64 && logicalType !== 'double')) {
    throw new LanceError('CORRUPT_FILE', 'Planar ALP buffers do not match an f32 or f64 chunk');
  }
  const [packed, header, sideBuffer, finalBuffer] = valueBuffers as [
    Uint8Array,
    Uint8Array,
    Uint8Array,
    Uint8Array,
  ];
  const valueBytes = valueBits / 8;
  const outputByteLength = valueCount * valueBytes;
  if (!Number.isSafeInteger(outputByteLength)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Planar ALP output is too large for this runtime');
  }
  const output = new Uint8Array(outputByteLength);
  const outputView = new DataView(output.buffer, output.byteOffset, output.byteLength);

  if (header[0] === 0x04) {
    if (valueBits !== 64 || header.byteLength !== 8) {
      throw new LanceError('CORRUPT_FILE', 'Planar ALP-RD requires an f64 chunk and an 8-byte header');
    }
    const rightBits = header[1]!;
    const indexBits = header[2]!;
    const headerView = new DataView(header.buffer, header.byteOffset, header.byteLength);
    const declaredDictionaryCount = headerView.getUint32(4, true);
    if (rightBits === 0 || rightBits > 63 || indexBits > 31 || declaredDictionaryCount === 0) {
      throw new LanceError('CORRUPT_FILE', 'Planar ALP-RD header fields are invalid');
    }
    const dictionaryByteLength = declaredDictionaryCount * 8;
    if (!Number.isSafeInteger(dictionaryByteLength) || sideBuffer.byteLength !== dictionaryByteLength) {
      throw new LanceError('CORRUPT_FILE', 'Planar ALP-RD dictionary length does not match its header');
    }
    if (indexBits > 0 &&
      BigInt(declaredDictionaryCount - 1) >= (1n << BigInt(indexBits))) {
      throw new LanceError('CORRUPT_FILE', 'Planar ALP-RD index width cannot address its dictionary');
    }
    const dictionary = new Array<bigint>(declaredDictionaryCount);
    const dictionaryView = new DataView(sideBuffer.buffer, sideBuffer.byteOffset, sideBuffer.byteLength);
    const rightMask = (1n << BigInt(rightBits)) - 1n;
    let previousHigh: bigint | undefined;
    for (let index = 0; index < declaredDictionaryCount; index += 1) {
      const high = dictionaryView.getBigUint64(index * 8, true);
      if ((high & rightMask) !== 0n || (previousHigh !== undefined && high <= previousHigh)) {
        throw new LanceError('CORRUPT_FILE', 'Planar ALP-RD dictionary entries must be ordered high parts');
      }
      dictionary[index] = high;
      previousHigh = high;
    }
    const rightParts = decodePlanarAlpPackedValues(packed, valueCount, 64, rightBits);
    const indices = indexBits === 0
      ? undefined
      : decodePlanarAlpPackedValues(finalBuffer, valueCount, 64, indexBits);
    for (let index = 0; index < valueCount; index += 1) {
      const dictionaryIndex = indices === undefined ? 0 : Number(indices[index]!);
      if (dictionaryIndex >= declaredDictionaryCount) {
        throw new LanceError('CORRUPT_FILE', 'Planar ALP-RD dictionary index is out of range');
      }
      outputView.setBigUint64(
        index * valueBytes,
        dictionary[dictionaryIndex]! | rightParts[index]!,
        true,
      );
    }
    return Array.from({ length: valueCount }, (_, index) =>
      decodeScalar(output, index * valueBytes, logicalType));
  }

  const delta = ((header[0] ?? 0) & 0x01) !== 0;
  const divide = ((header[0] ?? 0) & 0x02) !== 0;
  const exponentE = header[1];
  const exponentF = header[2];
  const packedBits = header[3];
  const expectedHeaderLength = 4 + valueBytes * (delta ? 2 : 1);
  const maxExponent = valueBits === 32 ? 10 : 18;
  const maxPackedBits = valueBits - 1;
  if (header.byteLength !== expectedHeaderLength || exponentE === undefined || exponentF === undefined ||
    packedBits === undefined || exponentE > maxExponent || exponentF > maxExponent ||
    (!divide && exponentF >= exponentE) || packedBits > maxPackedBits) {
    throw new LanceError('CORRUPT_FILE', 'Planar ALP decimal header is invalid');
  }

  const headerView = new DataView(header.buffer, header.byteOffset, header.byteLength);
  const readSignedBase = (offset: number): bigint => valueBits === 32
    ? BigInt(headerView.getInt32(offset, true))
    : headerView.getBigInt64(offset, true);
  const base = readSignedBase(4);
  const deltaBase = delta ? readSignedBase(4 + valueBytes) : 0n;
  const offsetCount = valueCount - (delta ? 1 : 0);
  const offsets = decodePlanarAlpPackedValues(packed, offsetCount, valueBits, packedBits);
  const powers = valueBits === 32 ? PLANAR_ALP_F32_POWERS : PLANAR_ALP_F64_POWERS;
  const inversePowers = valueBits === 32 ? PLANAR_ALP_F32_INVERSE_POWERS : PLANAR_ALP_F64_INVERSE_POWERS;
  const factorE = valueBits === 32 ? Math.fround(powers[exponentE]!) : powers[exponentE]!;
  const factorF = valueBits === 32 ? Math.fround(powers[exponentF]!) : powers[exponentF]!;
  const inverseE = valueBits === 32 ? Math.fround(inversePowers[exponentE]!) : inversePowers[exponentE]!;
  const restoreFloat = (encoded: bigint): number => {
    const signed = BigInt.asIntN(valueBits, encoded);
    let value = Number(signed);
    if (valueBits === 32) value = Math.fround(value);
    if (divide) {
      return valueBits === 32 ? Math.fround(value / factorE) : value / factorE;
    }
    const scaled = valueBits === 32 ? Math.fround(value * factorF) : value * factorF;
    return valueBits === 32 ? Math.fround(scaled * inverseE) : scaled * inverseE;
  };

  if (delta) {
    let current = base;
    for (let index = 0; index < valueCount; index += 1) {
      outputView[valueBits === 32 ? 'setFloat32' : 'setFloat64'](
        index * valueBytes,
        restoreFloat(current),
        true,
      );
      if (index < offsets.length) {
        current = BigInt.asIntN(valueBits, current + deltaBase + offsets[index]!);
      }
    }
  } else {
    for (let index = 0; index < valueCount; index += 1) {
      const encoded = BigInt.asIntN(valueBits, base + offsets[index]!);
      outputView[valueBits === 32 ? 'setFloat32' : 'setFloat64'](
        index * valueBytes,
        restoreFloat(encoded),
        true,
      );
    }
  }

  if (sideBuffer.byteLength % 2 !== 0) {
    throw new LanceError('CORRUPT_FILE', 'Planar ALP exception positions must use 16-bit values');
  }
  const exceptionCount = sideBuffer.byteLength / 2;
  const expectedExceptionBytes = exceptionCount * valueBytes;
  if (!Number.isSafeInteger(expectedExceptionBytes) || finalBuffer.byteLength !== expectedExceptionBytes) {
    throw new LanceError('CORRUPT_FILE', 'Planar ALP exception values do not match their positions');
  }
  const positionsView = new DataView(sideBuffer.buffer, sideBuffer.byteOffset, sideBuffer.byteLength);
  for (let index = 0; index < exceptionCount; index += 1) {
    const position = positionsView.getUint16(index * 2, true);
    if (position >= valueCount) {
      throw new LanceError('CORRUPT_FILE', 'Planar ALP exception position is outside its chunk');
    }
    output.set(finalBuffer.subarray(index * valueBytes, (index + 1) * valueBytes), position * valueBytes);
  }
  return Array.from({ length: valueCount }, (_, index) =>
    decodeScalar(output, index * valueBytes, logicalType));
}
