import { LanceError } from '../../../errors.js';
import { concatBytes, encodeProtoBytes, encodeProtoUint } from '../../../protobuf/writer.js';
import { isVariableWidthType, primitiveBitWidth, variableOffsetBits } from '../../primitive-reader.js';
import { alignEight } from '../page-layout.js';
import { planarZipLevels } from './variable.js';

export function planarIndexedValuePlane(
  indicesEncoding: Uint8Array,
  itemsEncoding: Uint8Array,
): Uint8Array {
  const indexed = concatBytes([
    encodeProtoBytes(1, indicesEncoding),
    encodeProtoBytes(2, itemsEncoding),
  ]);
  return encodeProtoBytes(5, indexed);
}

export function planarOutOfLineBitpacking(valueBits: number, packedBits: number): Uint8Array {
  return encodeProtoBytes(4, concatBytes([
    encodeProtoUint(1, BigInt(valueBits)),
    encodeProtoBytes(3, encodeProtoBytes(1, encodeProtoUint(1, BigInt(packedBits)))),
  ]));
}

export function planarByteStreamSplit(valueBits: number): Uint8Array {
  return encodeProtoBytes(9, encodeProtoBytes(1, encodeProtoBytes(1, encodeProtoUint(1, BigInt(valueBits)))));
}

export function planarVariableConstantValuePlane(
  numItems: number,
  value: Uint8Array,
  definitionBits = 0,
  dense = false,
): Uint8Array {
  const constant = encodeProtoBytes(3, encodeProtoBytes(1, value));
  const levels = planarZipLevels(definitionBits, dense);
  const zipped = concatBytes([
    encodeProtoBytes(1, constant),
    ...levels,
    encodeProtoUint(3, 0n),
    encodeProtoUint(5, BigInt(numItems)),
    encodeProtoUint(6, BigInt(numItems)),
  ]);
  return encodeProtoBytes(2, zipped);
}

export function planarChunkedValuePlane(
  compression: Uint8Array,
  numItems: number,
  hasDefinition: boolean,
  dictionary?: { readonly compression: Uint8Array; readonly numItems: number },
  numBuffers = 1,
  hasRepetition = false,
  dense = true,
): Uint8Array {
  const levelFields = [
    ...(hasRepetition
      ? [encodeProtoBytes(1, encodeProtoBytes(1, encodeProtoUint(1, 16n)))]
      : []),
    ...(hasDefinition
      ? [encodeProtoBytes(2, encodeProtoBytes(1, encodeProtoUint(1, 16n)))]
      : []),
  ];
  const chunked = concatBytes([
    encodeProtoBytes(1, compression),
    ...(dense ? [encodeProtoBytes(2, concatBytes(levelFields))] : []),
    ...(dictionary === undefined
      ? []
      : [encodeProtoBytes(3, dictionary.compression), encodeProtoUint(4, BigInt(dictionary.numItems))]),
    encodeProtoUint(5, BigInt(numBuffers)),
    encodeProtoUint(6, BigInt(numItems)),
  ]);
  return encodeProtoBytes(1, chunked);
}

function planarChunkedVariableBuffer(
  values: readonly (Uint8Array | null)[],
  offsetBits: 32 | 64,
): Uint8Array {
  const offsetWidth = offsetBits / 8;
  const offsetTableBytes = (values.length + 1) * offsetWidth;
  let valueBytes = 0;
  for (const value of values) {
    if (value !== null) valueBytes += value.byteLength;
    if (!Number.isSafeInteger(valueBytes)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Planar Chunked variable values are too large');
    }
  }
  const rawLength = offsetTableBytes + valueBytes;
  if (!Number.isSafeInteger(rawLength) || rawLength > 0x7fff_ffff) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Planar Chunked variable block exceeds the physical size limit');
  }
  const buffer = new Uint8Array(alignEight(rawLength));
  const view = new DataView(buffer.buffer);
  let valueOffset = offsetTableBytes;
  const writeOffset = (index: number): void => {
    if (offsetBits === 32) {
      if (valueOffset > 0x7fff_ffff) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Planar Chunked values exceed the 32-bit Arrow offset limit');
      }
      view.setInt32(index * offsetWidth, valueOffset, true);
    } else {
      if (valueOffset > Number.MAX_SAFE_INTEGER) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Planar Chunked values exceed the safe 64-bit offset range');
      }
      view.setBigInt64(index * offsetWidth, BigInt(valueOffset), true);
    }
  };
  writeOffset(0);
  for (let index = 0; index < values.length; index += 1) {
    const value = values[index];
    if (value !== null) {
      buffer.set(value!, valueOffset);
      valueOffset += value!.byteLength;
    }
    writeOffset(index + 1);
  }
  return buffer;
}

export function planarChunkedValueBuffer(
  values: readonly (Uint8Array | null)[],
  logicalType: string,
): Uint8Array {
  if (isVariableWidthType(logicalType)) {
    return planarChunkedVariableBuffer(values, variableOffsetBits(logicalType));
  }
  const bitWidth = logicalType === 'bool' ? 1 : primitiveBitWidth(logicalType);
  const bufferLength = bitWidth === 1
    ? Math.ceil(values.length / 8)
    : values.length * (bitWidth / 8);
  if (!Number.isSafeInteger(bufferLength)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Planar Chunked fixed-width values are too large');
  }
  const buffer = new Uint8Array(bufferLength);
  if (bitWidth === 1) {
    for (let index = 0; index < values.length; index += 1) {
      const value = values[index];
      if (value !== null && value![0] === 1) buffer[Math.floor(index / 8)]! |= 1 << (index % 8);
    }
  } else {
    const width = bitWidth / 8;
    for (let index = 0; index < values.length; index += 1) {
      const value = values[index];
      if (value !== null) {
        if (value!.byteLength !== width) {
          throw new LanceError('INTERNAL_ERROR', 'Planar Chunked scalar width does not match the field type');
        }
        buffer.set(value!, index * width);
      }
    }
  }
  return buffer;
}
