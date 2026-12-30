import { LanceError } from '../../../errors.js';
import { asBytes, asInteger, readProtoFields } from '../../../protobuf/wire.js';
import { decodeScalar, littleEndianInteger, primitiveBitWidth, primitiveByteWidth } from '../scalar.js';
import type { LanceFixedSizeListValue, LancePrimitiveValue } from '../types.js';
import { decodePlanarConstantScalar } from '../constant-page.js';
import {
  type PlanarValueFixedSizeListLayer, type PlanarZippedCompressionLayout,
  parsePlanarShiftedBitpackingDescriptor,
} from './layout.js';
import {
  planarBitpackingWidths, planarByteStreamSplitWidth, planarEncodingVariant,
} from './encoding.js';
import {
  decodePlanarByteStreamSplitValues, decodePlanarChunkedInlineBitpacked,
  decodePlanarChunkedOutOfLineBitpacked, decodePlanarShiftedBitpacked,
} from './bitpacking.js';
import { safePlanarSparseDomainSize } from './sparse-structure.js';

export function decodePlanarFixedSizeListValidity(
  bytes: Uint8Array,
  itemCount: number,
  label: string,
): readonly boolean[] {
  const expectedByteLength = Math.ceil(itemCount / 8);
  if (!Number.isSafeInteger(expectedByteLength) || bytes.byteLength !== expectedByteLength) {
    throw new LanceError('CORRUPT_FILE', `${label} validity length does not match its child domain`);
  }
  return Array.from({ length: itemCount }, (_, index) =>
    (bytes[Math.floor(index / 8)]! & (1 << (index % 8))) !== 0);
}

export function assemblePlanarFixedSizeListValues(
  leafValues: readonly LancePrimitiveValue[],
  rowCount: number,
  layers: readonly PlanarValueFixedSizeListLayer[],
  validityByLayer: readonly (readonly boolean[] | undefined)[],
): readonly (LancePrimitiveValue | LanceFixedSizeListValue)[] {
  if (layers.length === 0) return leafValues;
  if (validityByLayer.length !== layers.length) {
    throw new LanceError('INTERNAL_ERROR', 'Planar FixedSizeList validity layers do not match their descriptors');
  }
  let values: Array<LancePrimitiveValue | LanceFixedSizeListValue> = [...leafValues];
  for (let layerIndex = layers.length - 1; layerIndex >= 0; layerIndex -= 1) {
    const layer = layers[layerIndex]!;
    const validity = validityByLayer[layerIndex];
    if (validity !== undefined) {
      if (validity.length !== values.length) {
        throw new LanceError('CORRUPT_FILE', 'Planar FixedSizeList child validity does not match its domain');
      }
      values = values.map((value, index) => validity[index] ? value : null);
    }
    if (values.length % layer.dimension !== 0) {
      throw new LanceError('CORRUPT_FILE', 'Planar FixedSizeList item count does not match its dimension');
    }
    const parentCount = values.length / layer.dimension;
    const parents: LanceFixedSizeListValue[] = new Array(parentCount);
    for (let parent = 0; parent < parentCount; parent += 1) {
      const start = parent * layer.dimension;
      parents[parent] = values.slice(start, start + layer.dimension);
    }
    values = parents;
  }
  if (values.length !== rowCount) {
    throw new LanceError('CORRUPT_FILE', 'Planar FixedSizeList values do not cover their row domain');
  }
  return values;
}

function decodePlanarFixedSizeListRleFrame(
  frame: Uint8Array,
  descriptor: Uint8Array,
  logicalType: string,
  itemCount: number,
): LancePrimitiveValue[] {
  if (frame.byteLength < 8 || logicalType === 'bool') {
    throw new LanceError('CORRUPT_FILE', 'Planar Zipped FixedSizeList RLE frame is truncated or mismatched');
  }
  let valuesEncoding: Uint8Array | undefined;
  let runLengthsEncoding: Uint8Array | undefined;
  for (const field of readProtoFields(descriptor)) {
    if (field.number === 1) valuesEncoding = asBytes(field, 'Planar Zipped FixedSizeList RLE values');
    else if (field.number === 2) runLengthsEncoding = asBytes(field, 'Planar Zipped FixedSizeList RLE run lengths');
  }
  if (valuesEncoding === undefined || runLengthsEncoding === undefined) {
    throw new LanceError('CORRUPT_FILE', 'Planar Zipped FixedSizeList RLE descriptor is incomplete');
  }

  const parseFlatWidth = (encoding: Uint8Array, label: string): number => {
    const variant = planarEncodingVariant(encoding, label);
    if (variant.number !== 1) {
      throw new LanceError('UNSUPPORTED_FEATURE', `${label} must use Flat encoding`);
    }
    let bits: bigint | undefined;
    let hasBufferCompression = false;
    for (const field of readProtoFields(variant.value)) {
      if (field.number === 1) bits = asInteger(field, `${label} width`);
      else if (field.number === 2) hasBufferCompression = true;
    }
    if (bits === undefined || bits === 0n || bits > 256n || hasBufferCompression) {
      throw new LanceError('CORRUPT_FILE', `${label} Flat descriptor is invalid`);
    }
    return Number(bits);
  };
  const valuesBits = parseFlatWidth(valuesEncoding, 'Planar Zipped FixedSizeList RLE values');
  const runLengthBits = parseFlatWidth(runLengthsEncoding, 'Planar Zipped FixedSizeList RLE run lengths');
  const expectedBits = primitiveBitWidth(logicalType);
  if (valuesBits !== expectedBits || ![8, 16, 32].includes(runLengthBits)) {
    throw new LanceError('CORRUPT_FILE', 'Planar Zipped FixedSizeList RLE widths do not match the leaf type');
  }

  const valuesLength = new DataView(frame.buffer, frame.byteOffset, frame.byteLength).getBigUint64(0, true);
  if (valuesLength > BigInt(frame.byteLength - 8) || valuesLength > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new LanceError('CORRUPT_FILE', 'Planar Zipped FixedSizeList RLE values exceed their frame');
  }
  const valuesStart = 8;
  const valuesEnd = valuesStart + Number(valuesLength);
  const valuesBytes = frame.subarray(valuesStart, valuesEnd);
  const runLengthsBytes = frame.subarray(valuesEnd);
  const valueWidth = valuesBits / 8;
  const runLengthWidth = runLengthBits / 8;
  if (valuesBytes.byteLength === 0 || valuesBytes.byteLength % valueWidth !== 0) {
    throw new LanceError('CORRUPT_FILE', 'Planar Zipped FixedSizeList RLE values are misaligned');
  }
  const runCount = valuesBytes.byteLength / valueWidth;
  if (runCount < 1 || runCount > itemCount || runLengthsBytes.byteLength !== runCount * runLengthWidth) {
    throw new LanceError('CORRUPT_FILE', 'Planar Zipped FixedSizeList RLE run counts do not match the frame');
  }

  const lengths = new DataView(
    runLengthsBytes.buffer,
    runLengthsBytes.byteOffset,
    runLengthsBytes.byteLength,
  );
  const values = new Array<LancePrimitiveValue>(itemCount);
  let outputOffset = 0;
  for (let run = 0; run < runCount; run += 1) {
    const lengthOffset = run * runLengthWidth;
    const runLength = runLengthBits === 8
      ? lengths.getUint8(lengthOffset)
      : runLengthBits === 16
        ? lengths.getUint16(lengthOffset, true)
        : lengths.getUint32(lengthOffset, true);
    if (runLength === 0 || runLength > itemCount - outputOffset) {
      throw new LanceError('CORRUPT_FILE', 'Planar Zipped FixedSizeList RLE runs do not cover the row');
    }
    const value = decodeScalar(valuesBytes, run * valueWidth, logicalType);
    values.fill(value, outputOffset, outputOffset + runLength);
    outputOffset += runLength;
  }
  if (outputOffset !== itemCount) {
    throw new LanceError('CORRUPT_FILE', 'Planar Zipped FixedSizeList RLE runs do not cover the row');
  }
  return values;
}

export function decodePlanarFixedSizeListZippedRow(
  frame: Uint8Array,
  logicalType: string,
  layers: readonly PlanarValueFixedSizeListLayer[],
  leafCompression: Uint8Array,
  allowInlineBitpacking = false,
): LanceFixedSizeListValue {
  let itemCount = 1n;
  let validityOffset = 0;
  const validityByLayer: Array<readonly boolean[] | undefined> = [];
  for (const layer of layers) {
    itemCount *= BigInt(layer.dimension);
    if (itemCount > BigInt(Number.MAX_SAFE_INTEGER)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Planar Zipped FixedSizeList row is too large for this runtime');
    }
    if (!layer.hasValidity) {
      validityByLayer.push(undefined);
      continue;
    }
    const childCount = safePlanarSparseDomainSize(itemCount, 'Zipped FixedSizeList child');
    const bitmapBytes = Math.ceil(childCount / 8);
    const end = validityOffset + bitmapBytes;
    if (!Number.isSafeInteger(end) || end > frame.byteLength) {
      throw new LanceError('CORRUPT_FILE', 'Planar Zipped FixedSizeList child validity is truncated');
    }
    validityByLayer.push(decodePlanarFixedSizeListValidity(
      frame.subarray(validityOffset, end),
      childCount,
      'Planar Zipped FixedSizeList',
    ));
    validityOffset = end;
  }

  const leafBytes = frame.subarray(validityOffset);
  const leafCount = safePlanarSparseDomainSize(itemCount, 'Zipped FixedSizeList leaf');
  const variant = planarEncodingVariant(leafCompression, 'planar Zipped FixedSizeList leaf codec');
  let scalarValues: LancePrimitiveValue[];
  if (variant.number === 1) {
    let bits: bigint | undefined;
    let hasDataCompression = false;
    for (const field of readProtoFields(variant.value)) {
      if (field.number === 1) bits = asInteger(field, 'planar Zipped FixedSizeList Flat width');
      else if (field.number === 2) hasDataCompression = true;
    }
    const expandedBoolean = allowInlineBitpacking && logicalType === 'bool' && bits === 8n;
    const expectedBits = expandedBoolean ? 8 : logicalType === 'bool' ? 1 : primitiveBitWidth(logicalType);
    const expectedBytes = logicalType === 'bool' && !expandedBoolean
      ? Math.ceil(leafCount / 8)
      : leafCount * primitiveByteWidth(logicalType);
    if (bits !== BigInt(expectedBits) || hasDataCompression || !Number.isSafeInteger(expectedBytes) ||
      leafBytes.byteLength !== expectedBytes) {
      throw new LanceError('CORRUPT_FILE', 'Planar Zipped FixedSizeList Flat values do not match their shape');
    }
    scalarValues = logicalType === 'bool' && !expandedBoolean
      ? Array.from({ length: leafCount }, (_, index) =>
        (leafBytes[Math.floor(index / 8)]! & (1 << (index % 8))) !== 0)
      : Array.from({ length: leafCount }, (_, index) =>
        decodeScalar(leafBytes, index * primitiveByteWidth(logicalType), logicalType));
  } else if (variant.number === 3) {
    if (leafBytes.byteLength !== 0) {
      throw new LanceError('CORRUPT_FILE', 'Planar Zipped FixedSizeList Constant values must not contain leaf bytes');
    }
    const scalar = decodePlanarConstantScalar(
      variant.value,
      logicalType,
      'Planar Zipped FixedSizeList',
    );
    scalarValues = Array.from({ length: leafCount }, () => scalar);
  } else if (variant.number === 4) {
    const { bits, packedBits, hasBufferCompression } = planarBitpackingWidths(
      variant.value, 'Planar Zipped FixedSizeList bitpacking',
    );
    const expectedBits = primitiveBitWidth(logicalType);
    if (bits !== BigInt(expectedBits) || hasBufferCompression || packedBits === undefined || packedBits > bits ||
      ![8, 16, 32, 64, 128].includes(expectedBits)) {
      throw new LanceError('CORRUPT_FILE', 'Planar Zipped FixedSizeList bitpacking descriptor is invalid');
    }
    const decoded = decodePlanarChunkedOutOfLineBitpacked(
      leafBytes,
      leafCount,
      expectedBits as 8 | 16 | 32 | 64 | 128,
      Number(packedBits),
    );
    const valueWidth = expectedBits / 8;
    scalarValues = Array.from({ length: leafCount }, (_, index) =>
      decodeScalar(decoded, index * valueWidth, logicalType));
  } else if (variant.number === 5) {
    if (!allowInlineBitpacking) {
      throw new LanceError('CORRUPT_FILE', 'Planar Zipped FixedSizeList InlineBitpacking requires a General frame or dictionary item');
    }
    let bits: bigint | undefined;
    let hasBufferCompression = false;
    for (const field of readProtoFields(variant.value)) {
      if (field.number === 1) bits = asInteger(field, 'planar Zipped FixedSizeList InlineBitpacking width');
      else if (field.number === 2) hasBufferCompression = true;
    }
    const expectedBits = primitiveBitWidth(logicalType);
    if (bits !== BigInt(expectedBits) || hasBufferCompression ||
      ![8, 16, 32, 64, 128].includes(expectedBits)) {
      throw new LanceError('CORRUPT_FILE', 'Planar Zipped FixedSizeList InlineBitpacking descriptor is invalid');
    }
    const decoded = decodePlanarChunkedInlineBitpacked(
      leafBytes,
      leafCount,
      expectedBits as 8 | 16 | 32 | 64 | 128,
    );
    const valueWidth = expectedBits / 8;
    scalarValues = Array.from({ length: leafCount }, (_, index) =>
      decodeScalar(decoded, index * valueWidth, logicalType));
  } else if (variant.number === 8) {
    scalarValues = decodePlanarFixedSizeListRleFrame(
      leafBytes,
      variant.value,
      logicalType,
      leafCount,
    );
  } else if (variant.number === 9) {
    const bits = planarByteStreamSplitWidth(variant.value, 'Planar Zipped FixedSizeList ByteStreamSplit');
    const expectedBits = primitiveBitWidth(logicalType);
    if (bits !== BigInt(expectedBits) || ![16, 32, 64].includes(expectedBits)) {
      throw new LanceError('CORRUPT_FILE', 'Planar Zipped FixedSizeList ByteStreamSplit descriptor is invalid');
    }
    scalarValues = [...decodePlanarByteStreamSplitValues(leafBytes, leafCount, logicalType)];
  } else if (variant.number === 20) {
    if (layers.length === 0) {
      throw new LanceError('CORRUPT_FILE', 'Planar Zipped ShiftedBitpacking requires a FixedSizeList value layer');
    }
    const shifted = parsePlanarShiftedBitpackingDescriptor(variant.value, logicalType);
    const decoded = decodePlanarShiftedBitpacked(
      leafBytes,
      leafCount,
      shifted.widthBits,
      shifted.packedBits,
      shifted.trailingZeroBits,
    );
    const valueWidth = shifted.widthBits / 8;
    scalarValues = Array.from({ length: leafCount }, (_, index) =>
      decodeScalar(decoded, index * valueWidth, logicalType));
  } else {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Planar Zipped FixedSizeList leaf codec is not supported');
  }

  const values = assemblePlanarFixedSizeListValues(scalarValues, 1, layers, validityByLayer);
  const value = values[0];
  if (value === undefined || value === null || !Array.isArray(value)) {
    throw new LanceError('CORRUPT_FILE', 'Planar Zipped FixedSizeList row did not decode as a list');
  }
  return value as LanceFixedSizeListValue;
}

export function decodePlanarAxisDeltaZippedRow(
  frame: Uint8Array,
  logicalType: string,
  compression: PlanarZippedCompressionLayout,
): LanceFixedSizeListValue {
  const axisDelta = compression.axisDelta;
  if (axisDelta === undefined || compression.fixedSizeListLayers.length === 0) {
    throw new LanceError('INTERNAL_ERROR', 'Planar AxisDelta decoder needs its tensor descriptor');
  }
  const widthBytes = primitiveByteWidth(logicalType);
  const elementCount = compression.fixedSizeListLayers.reduce((count, layer) => count * layer.dimension, 1);
  const spanLength = axisDelta.axisLength * axisDelta.innerStride;
  const expectedBytes = elementCount * widthBytes;
  if (!Number.isSafeInteger(elementCount) || !Number.isSafeInteger(spanLength) ||
    !Number.isSafeInteger(expectedBytes) || frame.byteLength !== expectedBytes ||
    spanLength > elementCount || elementCount % spanLength !== 0) {
    throw new LanceError('CORRUPT_FILE', 'Planar AxisDelta frame length does not match its tensor shape');
  }

  const valueBits = widthBytes * 8;
  const valueMask = (1n << BigInt(valueBits)) - 1n;
  const words = new Array<bigint>(elementCount);
  for (let spanStart = 0; spanStart < elementCount; spanStart += spanLength) {
    const firstPredicted = spanStart + axisDelta.innerStride;
    for (let index = spanStart; index < firstPredicted; index += 1) {
      words[index] = littleEndianInteger(frame, index * widthBytes, widthBytes);
    }
    for (let index = firstPredicted; index < spanStart + spanLength; index += 1) {
      const delta = littleEndianInteger(frame, index * widthBytes, widthBytes);
      words[index] = (words[index - axisDelta.innerStride]! + delta) & valueMask;
    }
  }

  const decoded = new Uint8Array(expectedBytes);
  for (let index = 0; index < elementCount; index += 1) {
    let value = words[index]!;
    for (let byte = 0; byte < widthBytes; byte += 1) {
      decoded[index * widthBytes + byte] = Number(value & 0xffn);
      value >>= 8n;
    }
  }
  const scalarValues = Array.from({ length: elementCount }, (_, index) =>
    decodeScalar(decoded, index * widthBytes, logicalType));
  const values = assemblePlanarFixedSizeListValues(
    scalarValues,
    1,
    compression.fixedSizeListLayers,
    compression.fixedSizeListLayers.map(() => undefined),
  );
  const value = values[0];
  if (value === undefined || value === null || !Array.isArray(value)) {
    throw new LanceError('CORRUPT_FILE', 'Planar AxisDelta tensor did not decode as a FixedSizeList value');
  }
  return value as LanceFixedSizeListValue;
}
