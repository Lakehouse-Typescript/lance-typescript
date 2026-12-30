import { LanceError } from '../../../errors.js';
import { concatBytes, encodeProtoBytes, encodeProtoUint } from '../../../protobuf/writer.js';
import type { LanceFieldDescriptor } from '../../descriptor.js';
import { fixedSizeListItemNullability } from '../../fixed-size-list.js';
import {
  isVariableWidthType, primitiveBitWidth, primitiveByteWidth, variableOffsetBits,
  type LancePrimitiveValue,
} from '../../primitive-reader.js';
import { bytesEqual, fixedSizeListShape, fixedSizeListType, isNullType } from '../fields.js';
import { encodeScalar } from '../scalar.js';
import { type StableFixedSizeListValues, sliceBitmap } from '../fixed-size-list.js';
import { planarByteStreamSplit } from './value-plane.js';
import {
  encodePlanarByteStreamSplitFrame, encodePlanarChunkedOutOfLineBuffer,
  planarChunkedPackedBitWidth,
} from './bitpacking.js';
import { planarByteStreamSplitShouldUse, planarUsesCurrentCodecs } from './options.js';
import { encodePlanarFixedSizeListCompression, packPlanarTensorBooleans } from '../tensor/shape.js';
import {
  encodePlanarAxisDeltaCompression, encodePlanarTensorInlineBitpackedBuffer,
  encodePlanarTensorShiftedBitpackedRow, planarAxisDeltaRow,
  planarTensorShiftedBitpackingParameters,
} from '../tensor/bitpacking.js';
import { planarTensorRleCandidates } from '../tensor/rle.js';

export interface PlanarPackedStructFieldWrite {
  readonly field: LanceFieldDescriptor;
  readonly values: readonly Uint8Array[];
  readonly kind: 'fixed' | 'variable';
  readonly bits: number;
  readonly encoding: Uint8Array;
  readonly children?: readonly PlanarPackedStructFieldWrite[];
  readonly fixedSizeListCodecs?: readonly string[];
}

interface PlanarPackedStructFixedSizeListCodecCandidate {
  readonly name: string;
  readonly values: readonly Uint8Array[];
  readonly encoding: Uint8Array;
  readonly kind: 'fixed' | 'variable';
  readonly bits: number;
}

export interface PlanarPackedStructRowWrite {
  readonly fields: readonly PlanarPackedStructFieldWrite[];
  readonly rows: readonly Uint8Array[];
  readonly fixedBitsPerValue: number;
  readonly hasVariableLengthFields: boolean;
}

export function encodePackedLength(length: number, bits: number): Uint8Array {
  const bytes = new Uint8Array(bits / 8);
  const view = new DataView(bytes.buffer);
  if (bits === 32) {
    if (length > 0xffff_ffff) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Packed Struct value exceeds its 32-bit length limit');
    }
    view.setUint32(0, length, true);
  } else if (bits === 64) {
    view.setBigUint64(0, BigInt(length), true);
  } else {
    throw new LanceError('INTERNAL_ERROR', 'Packed Struct length width must be 32 or 64 bits');
  }
  return bytes;
}

export function packedStructFieldDescriptor(field: PlanarPackedStructFieldWrite): Uint8Array {
  return encodeProtoBytes(1, concatBytes([
    encodeProtoBytes(1, field.encoding),
    encodeProtoUint(field.kind === 'fixed' ? 2 : 3, BigInt(field.bits)),
  ]));
}

export function packedStructGeneralInnerEncoding(field: LanceFieldDescriptor): Uint8Array {
  if (fixedSizeListType(field.logicalType) !== undefined) {
    const { dimensions, itemType } = fixedSizeListShape(field.logicalType);
    const scalarBits = isNullType(itemType) ? 0 : itemType === 'bool' ? 8 : primitiveBitWidth(itemType);
    const leafCodec = isNullType(itemType)
      ? encodeProtoBytes(3, new Uint8Array(0))
      : encodeProtoBytes(1, encodeProtoUint(1, BigInt(scalarBits)));
    return encodePlanarFixedSizeListCompression(
      dimensions,
      isNullType(itemType) ? 0 : scalarBits,
      leafCodec,
      fixedSizeListItemNullability(field.logicalType, field.metadata, 'INVALID_ARGUMENT'),
    );
  }
  if (isVariableWidthType(field.logicalType)) {
    const bits = variableOffsetBits(field.logicalType);
    return encodeProtoBytes(2, encodeProtoBytes(1, encodeProtoBytes(1, encodeProtoUint(1, BigInt(bits)))));
  }
  const bits = field.logicalType === 'bool' ? 8 : primitiveBitWidth(field.logicalType);
  return encodeProtoBytes(1, encodeProtoUint(1, BigInt(bits)));
}

export function packedStructGeneralLengthBits(field: LanceFieldDescriptor): 32 | 64 {
  return isVariableWidthType(field.logicalType) ? variableOffsetBits(field.logicalType) : 32;
}

export function planarPackedStructFixedSizeListRowBytes(
  dimensions: readonly number[],
  itemType: string,
  validityLayers: readonly boolean[],
): number {
  if (dimensions.length === 0 || dimensions.length !== validityLayers.length) {
    throw new LanceError('INTERNAL_ERROR', 'Packed Struct FixedSizeList dimensions do not match their validity layers');
  }
  let itemCount = 1;
  let validityBytes = 0;
  for (let layer = 0; layer < dimensions.length; layer += 1) {
    itemCount *= dimensions[layer]!;
    if (!Number.isSafeInteger(itemCount)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Packed Struct FixedSizeList exceeds the runtime size limit');
    }
    if (validityLayers[layer]) validityBytes += Math.ceil(itemCount / 8);
  }
  const leafBytes = isNullType(itemType) ? 0 : itemCount * primitiveByteWidth(itemType);
  const rowBytes = validityBytes + leafBytes;
  const zeroWidthNullItems = isNullType(itemType) && validityBytes === 0;
  if (!Number.isSafeInteger(rowBytes) || rowBytes < 0 ||
      (rowBytes === 0 && !zeroWidthNullItems) || rowBytes * 8 > 0xffff_ffff) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Packed Struct FixedSizeList row width is outside the Planar format range');
  }
  return rowBytes;
}

export function planarPackedStructFixedSizeListCodecCandidates(
  field: LanceFieldDescriptor,
  dimensions: readonly number[],
  itemType: string,
  normalized: StableFixedSizeListValues,
  validityLayers: readonly boolean[],
): PlanarPackedStructFixedSizeListCodecCandidate[] {
  const scalarBits = isNullType(itemType) ? 0 : itemType === 'bool' ? 1 : primitiveBitWidth(itemType);
  const widthBytes = isNullType(itemType) ? 0 : primitiveByteWidth(itemType);
  const itemCountsByLayer: number[] = [];
  let itemCount = 1;
  for (const dimension of dimensions) {
    itemCount *= dimension;
    if (!Number.isSafeInteger(itemCount)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Packed Struct FixedSizeList exceeds the runtime size limit');
    }
    itemCountsByLayer.push(itemCount);
  }

  const zero = new Uint8Array(widthBytes);
  const flatLeafRows: Uint8Array[] = [];
  const validityRows: Uint8Array[] = [];
  const scalarBytes: Uint8Array[] = [];
  for (let rowIndex = 0; rowIndex < normalized.rowCount; rowIndex += 1) {
    const rowValues = normalized.values.slice(rowIndex * itemCount, (rowIndex + 1) * itemCount);
    const encodedScalars = rowValues.map((value) =>
      value === null ? zero : encodeScalar(value, itemType));
    for (const encoded of encodedScalars) scalarBytes.push(encoded);
    flatLeafRows.push(itemType === 'bool'
      ? packPlanarTensorBooleans(Uint8Array.from(rowValues, (value) => value === true ? 1 : 0))
      : concatBytes(encodedScalars));

    const validity: Uint8Array[] = [];
    for (let layer = 0; layer < dimensions.length; layer += 1) {
      if (!validityLayers[layer]) continue;
      const count = itemCountsByLayer[layer]!;
      validity.push(sliceBitmap(normalized.validityByLayer[layer]!, rowIndex * count, count));
    }
    validityRows.push(concatBytes(validity));
  }

  const candidates: PlanarPackedStructFixedSizeListCodecCandidate[] = [];
  const addCandidate = (
    name: string,
    leafCodec: Uint8Array,
    encodeLeaf: (flatLeaf: Uint8Array, rowIndex: number) => Uint8Array,
    allowVariable = false,
  ): void => {
    const values = flatLeafRows.map((flatLeaf, rowIndex) =>
      concatBytes([validityRows[rowIndex]!, encodeLeaf(flatLeaf, rowIndex)]));
    if (values.length === 0) return;
    const fixedWidth = values.every((value) => value.byteLength === values[0]!.byteLength);
    if (!fixedWidth && !allowVariable) return;
    const encoding = encodePlanarFixedSizeListCompression(
      dimensions,
      scalarBits,
      leafCodec,
      validityLayers,
    );
    candidates.push({
      name,
      values,
      encoding,
      kind: fixedWidth ? 'fixed' : 'variable',
      bits: fixedWidth ? values[0]!.byteLength * 8 : 32,
    });
  };

  if (isNullType(itemType)) {
    if (normalized.values.some((value) => value !== null)) {
      throw new LanceError('INVALID_ARGUMENT', 'Packed Struct FixedSizeList Null items must all be null');
    }
    addCandidate('constant-null', encodeProtoBytes(3, new Uint8Array(0)), () => new Uint8Array(0));
    return candidates;
  }

  const flatLeaf = encodeProtoBytes(1, encodeProtoUint(1, BigInt(scalarBits)));
  addCandidate('flat', flatLeaf, (bytes) => bytes);
  if (!planarUsesCurrentCodecs(field)) return candidates;

  const validScalars = normalized.values
    .filter((value): value is Exclude<LancePrimitiveValue, null> => value !== null)
    .map((value) => encodeScalar(value, itemType));
  const constant = validScalars[0] ?? zero;
  if (validScalars.every((value) => bytesEqual(value, constant))) {
    addCandidate('constant', encodeProtoBytes(3, encodeProtoBytes(1, constant)), () => new Uint8Array(0));
  }

  if (itemType !== 'bool' && [8, 16, 32, 64, 128].includes(scalarBits)) {
    const packedBits = planarChunkedPackedBitWidth(scalarBytes, scalarBits);
    if (packedBits !== undefined) {
      const width = scalarBits as 8 | 16 | 32 | 64 | 128;
      addCandidate(
        `inline-bitpacking:${packedBits}`,
        encodeProtoBytes(5, encodeProtoUint(1, BigInt(scalarBits))),
        (bytes) => encodePlanarTensorInlineBitpackedBuffer(bytes, width, packedBits),
      );
      addCandidate(
        `out-of-line-bitpacking:${packedBits}`,
        encodeProtoBytes(4, concatBytes([
          encodeProtoUint(1, BigInt(scalarBits)),
          encodeProtoBytes(3, encodeProtoBytes(1, encodeProtoUint(1, BigInt(packedBits)))),
        ])),
        (bytes) => encodePlanarChunkedOutOfLineBuffer(bytes, itemCount, width, packedBits),
      );
    }
  }

  if (itemType !== 'bool') {
    for (const candidate of planarTensorRleCandidates(flatLeafRows, scalarBits)) {
      addCandidate(
        `rle:${candidate.runLengthBits}`,
        candidate.leafEncoding,
        (_bytes, rowIndex) => candidate.frames[rowIndex]!,
        true,
      );
    }
  }

  if ((scalarBits === 16 || scalarBits === 32 || scalarBits === 64) &&
      planarByteStreamSplitShouldUse(field, scalarBytes, scalarBits)) {
    const width = scalarBits as 16 | 32 | 64;
    addCandidate(
      'byte-stream-split',
      planarByteStreamSplit(scalarBits),
      (bytes) => encodePlanarByteStreamSplitFrame(bytes, width),
    );
  }

  if (scalarBits === 16 || scalarBits === 32 || scalarBits === 64) {
    const width = scalarBits as 16 | 32 | 64;
    const shifted = planarUsesCurrentCodecs(field)
      ? planarTensorShiftedBitpackingParameters(scalarBytes, scalarBits) : undefined;
    if (shifted !== undefined) {
      addCandidate(
        `shifted-bitpacking:${shifted.packedBits}:${shifted.trailingZeroBits}`,
        encodeProtoBytes(20, concatBytes([
          encodeProtoUint(1, BigInt(scalarBits)),
          encodeProtoUint(2, BigInt(shifted.packedBits)),
          encodeProtoUint(3, BigInt(shifted.trailingZeroBits)),
        ])),
        (bytes) => encodePlanarTensorShiftedBitpackedRow(
          bytes,
          width,
          shifted.packedBits,
          shifted.trailingZeroBits,
        ),
      );
    }
  }

  if (['int8', 'uint8', 'int16', 'uint16', 'int32', 'uint32', 'int64', 'uint64'].includes(itemType) &&
      validityLayers.every((hasValidity) => !hasValidity)) {
    for (let axis = 0; axis < dimensions.length; axis += 1) {
      const encoding = encodePlanarAxisDeltaCompression(dimensions, scalarBits, axis);
      const values = flatLeafRows.map((bytes) => planarAxisDeltaRow(bytes, dimensions, itemType, axis));
      if (values.length > 0 && values.every((value) => value.byteLength === values[0]!.byteLength)) {
        candidates.push({
          name: `axis-delta:${axis}`,
          values,
          encoding,
          kind: 'fixed',
          bits: values[0]!.byteLength * 8,
        });
      }
    }
  }

  return candidates;
}
