import { LanceError } from '../../../errors.js';
import { concatBytes, encodeProtoBytes, encodeProtoUint } from '../../../protobuf/writer.js';
import { primitiveByteWidth } from '../../primitive-reader.js';
import {
  encodePlanarFastLanesBlock, encodePlanarPackedBlock128, writePlanarLittleEndianWord,
} from '../planar/bitpacking.js';
import { encodePlanarDenseBitpackedValues } from '../planar/integer.js';
import { encodePlanarFixedSizeListCompression } from './shape.js';

export function encodePlanarTensorInlineBitpackedBuffer(
  bytes: Uint8Array,
  widthBits: 8 | 16 | 32 | 64 | 128,
  packedBits: number,
): Uint8Array {
  const widthBytes = widthBits / 8;
  if (bytes.byteLength % widthBytes !== 0 || packedBits < 0 || packedBits > widthBits) {
    throw new LanceError('INTERNAL_ERROR', 'Planar FixedSizeList InlineBitpacking input is invalid');
  }
  const itemCount = bytes.byteLength / widthBytes;
  const blocks: Uint8Array[] = [];
  for (let start = 0; start < itemCount; start += 1024) {
    const values = Array.from({ length: 1024 }, () => 0n);
    const segmentCount = Math.min(1024, itemCount - start);
    for (let index = 0; index < segmentCount; index += 1) {
      const offset = (start + index) * widthBytes;
      let value = 0n;
      for (let byte = widthBytes - 1; byte >= 0; byte -= 1) {
        value = (value << 8n) | BigInt(bytes[offset + byte]!);
      }
      values[index] = value;
    }
    const header = new Uint8Array(widthBytes);
    writePlanarLittleEndianWord(header, 0, widthBytes, BigInt(packedBits));
    const payload = widthBits === 128
      ? encodePlanarPackedBlock128(values, packedBits)
      : encodePlanarFastLanesBlock(values, widthBits, packedBits);
    blocks.push(header, payload);
  }
  return concatBytes(blocks);
}

export function encodePlanarTensorShiftedBitpackedRow(
  bytes: Uint8Array,
  widthBits: 16 | 32 | 64,
  packedBits: number,
  trailingZeroBits: number,
): Uint8Array {
  const widthBytes = widthBits / 8;
  if (bytes.byteLength % widthBytes !== 0) {
    throw new LanceError('INTERNAL_ERROR', 'Planar ShiftedBitpacking input has an invalid byte length');
  }
  const itemCount = bytes.byteLength / widthBytes;
  const blocks: Uint8Array[] = [];
  for (let start = 0; start < itemCount; start += 1024) {
    const count = Math.min(1024, itemCount - start);
    const values = new Array<bigint>(count);
    for (let index = 0; index < count; index += 1) {
      const offset = (start + index) * widthBytes;
      let value = 0n;
      for (let byte = widthBytes - 1; byte >= 0; byte -= 1) {
        value = (value << 8n) | BigInt(bytes[offset + byte]!);
      }
      values[index] = value >> BigInt(trailingZeroBits);
    }
    blocks.push(count === 1024
      ? encodePlanarFastLanesBlock(values, widthBits, packedBits)
      : encodePlanarDenseBitpackedValues(values, packedBits));
  }
  return concatBytes(blocks);
}

export function planarTensorShiftedBitpackingParameters(
  scalarValues: readonly Uint8Array[],
  widthBits: number,
): { readonly packedBits: number; readonly trailingZeroBits: number } | undefined {
  if (scalarValues.length === 0 || (widthBits !== 16 && widthBits !== 32 && widthBits !== 64)) return undefined;
  const widthBytes = widthBits / 8;
  let trailingZeroBits = widthBits;
  const words: bigint[] = [];
  for (const bytes of scalarValues) {
    if (bytes.byteLength !== widthBytes) {
      throw new LanceError('INTERNAL_ERROR', 'Planar ShiftedBitpacking scalar width is invalid');
    }
    let word = 0n;
    for (let byte = widthBytes - 1; byte >= 0; byte -= 1) {
      word = (word << 8n) | BigInt(bytes[byte]!);
    }
    words.push(word);
    let zeros = 0;
    while (zeros < widthBits && ((word >> BigInt(zeros)) & 1n) === 0n) zeros += 1;
    trailingZeroBits = Math.min(trailingZeroBits, zeros);
  }
  if (trailingZeroBits === 0) return undefined;
  trailingZeroBits = Math.min(trailingZeroBits, widthBits - 1);
  let packedBits = 0;
  for (const word of words) {
    const shifted = word >> BigInt(trailingZeroBits);
    const bits = shifted === 0n ? 0 : shifted.toString(2).length;
    packedBits = Math.max(packedBits, bits);
  }
  packedBits = Math.max(packedBits, 1);
  if (packedBits + trailingZeroBits > widthBits) return undefined;
  return { packedBits, trailingZeroBits };
}

export function encodePlanarAxisDeltaCompression(
  dimensions: readonly number[],
  scalarBits: number,
  axis: number,
): Uint8Array {
  let innerStride = 1n;
  for (let index = axis + 1; index < dimensions.length; index += 1) {
    innerStride *= BigInt(dimensions[index]!);
  }
  return encodeProtoBytes(16, concatBytes([
    encodeProtoBytes(1, encodePlanarFixedSizeListCompression(dimensions, scalarBits)),
    encodeProtoUint(2, BigInt(dimensions[axis]!)),
    encodeProtoUint(3, innerStride),
  ]));
}

export function planarAxisDeltaRow(
  input: Uint8Array,
  dimensions: readonly number[],
  scalarType: string,
  axis: number,
): Uint8Array {
  const widthBytes = primitiveByteWidth(scalarType);
  if (input.byteLength % widthBytes !== 0) {
    throw new LanceError('INTERNAL_ERROR', 'AxisDelta input row does not match its integer width');
  }
  const elementCount = input.byteLength / widthBytes;
  let innerStride = 1;
  for (let index = axis + 1; index < dimensions.length; index += 1) {
    innerStride *= dimensions[index]!;
  }
  const spanLength = dimensions[axis]! * innerStride;
  if (!Number.isSafeInteger(spanLength) || spanLength <= 0 || elementCount % spanLength !== 0) {
    throw new LanceError('INTERNAL_ERROR', 'AxisDelta span does not divide its integer tensor');
  }
  const mask = (1n << BigInt(widthBytes * 8)) - 1n;
  const originals = new Array<bigint>(elementCount);
  for (let index = 0; index < elementCount; index += 1) {
    let value = 0n;
    const offset = index * widthBytes;
    for (let byteIndex = 0; byteIndex < widthBytes; byteIndex += 1) {
      value |= BigInt(input[offset + byteIndex]!) << BigInt(byteIndex * 8);
    }
    originals[index] = value;
  }
  const output = input.slice();
  for (let base = 0; base < elementCount; base += spanLength) {
    for (let index = innerStride; index < spanLength; index += 1) {
      const position = base + index;
      const delta = (originals[position]! - originals[position - innerStride]!) & mask;
      let value = delta;
      const offset = position * widthBytes;
      for (let byteIndex = 0; byteIndex < widthBytes; byteIndex += 1) {
        output[offset + byteIndex] = Number(value & 0xffn);
        value >>= 8n;
      }
    }
  }
  return output;
}
