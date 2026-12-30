import { LanceError } from '../../errors.js';
import { concatBytes, encodeProtoBytes, encodeProtoUint } from '../../protobuf/writer.js';
import type { LanceFieldDescriptor } from '../descriptor.js';
import { fixedSizeListItemNullability } from '../fixed-size-list.js';
import {
  isVariableWidthType, primitiveBitWidth, primitiveByteWidth, type LancePrimitiveValue,
} from '../primitive-reader.js';
import { PAGE_LAYOUT_TYPE } from './page-layout.js';
import type { LancePrimitiveColumnValue } from './types.js';
import { isNullType } from './fields.js';
import { encodeScalar } from './scalar.js';
import { makeConstantPage } from './constant-page.js';

export function sliceBitmap(bytes: Uint8Array, startBit: number, bitCount: number): Uint8Array {
  const result = new Uint8Array(Math.ceil(bitCount / 8));
  for (let bit = 0; bit < bitCount; bit += 1) {
    const sourceBit = startBit + bit;
    if ((bytes[Math.floor(sourceBit / 8)]! & (1 << (sourceBit % 8))) !== 0) {
      result[Math.floor(bit / 8)]! |= 1 << (bit % 8);
    }
  }
  return result;
}

export interface StableFixedSizeListValues {
  readonly rowCount: number;
  readonly rootValidity: readonly boolean[];
  readonly dimensions: readonly number[];
  readonly itemType: string;
  readonly values: readonly LancePrimitiveValue[];
  readonly validityByLayer: readonly Uint8Array[];
  readonly hasValidityByLayer: readonly boolean[];
}

export function normalizeStableFixedSizeListValues(
  inputValues: readonly LancePrimitiveColumnValue[],
  field: LanceFieldDescriptor,
  dimensions: readonly number[],
  itemType: string,
): StableFixedSizeListValues {
  let parents: LancePrimitiveColumnValue[] = [...inputValues];
  const itemNullability = fixedSizeListItemNullability(
    field.logicalType,
    field.metadata,
    'INVALID_ARGUMENT',
  );
  const validityByLayer: Uint8Array[] = [];
  const hasValidityByLayer: boolean[] = [];
  const rootValidity = inputValues.map((value) => value !== null);
  if (!field.nullable && rootValidity.some((valid) => !valid)) {
    throw new LanceError('INVALID_ARGUMENT', `FixedSizeList field ${field.id} is not nullable`);
  }
  for (let layerIndex = 0; layerIndex < dimensions.length; layerIndex += 1) {
    const dimension = dimensions[layerIndex]!;
    const childCount = parents.length * dimension;
    if (!Number.isSafeInteger(childCount)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'FixedSizeList child domain is too large for this runtime');
    }
    const validity = new Uint8Array(Math.ceil(childCount / 8));
    const children: LancePrimitiveColumnValue[] = [];
    let hasInvalid = false;
    for (const parent of parents) {
      if (parent === null) {
        hasInvalid = true;
        for (let index = 0; index < dimension; index += 1) children.push(null);
        continue;
      }
      if (!Array.isArray(parent)) {
        throw new LanceError('INVALID_ARGUMENT', `FixedSizeList field ${field.id} values must be arrays or null`);
      }
      if (parent.length !== dimension) {
        throw new LanceError('INVALID_ARGUMENT', `FixedSizeList field ${field.id} rows must contain ${dimension} items`);
      }
      for (const child of parent) {
        if (child === null) {
          if (!itemNullability[layerIndex]!) {
            throw new LanceError('INVALID_ARGUMENT', `FixedSizeList item field ${field.id} is not nullable`);
          }
          hasInvalid = true;
          children.push(null);
          continue;
        }
        if (child === undefined || (layerIndex + 1 < dimensions.length
          ? !Array.isArray(child)
          : Array.isArray(child) || (typeof child === 'object' && !(child instanceof Uint8Array)))) {
          throw new LanceError('INVALID_ARGUMENT', `FixedSizeList field ${field.id} contains a value with the wrong nested shape`);
        }
        const bit = children.length;
        validity[Math.floor(bit / 8)]! |= 1 << (bit % 8);
        children.push(child as LancePrimitiveColumnValue);
      }
    }
    validityByLayer.push(validity);
    hasValidityByLayer.push(hasInvalid);
    parents = children;
  }
  if (isVariableWidthType(itemType)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Stable FixedSizeList items require fixed-width primitive values');
  }
  if (isNullType(itemType) && parents.some((value) => value !== null)) {
    throw new LanceError('INVALID_ARGUMENT', 'FixedSizeList Null items must all be null');
  }
  return {
    rowCount: inputValues.length,
    rootValidity,
    dimensions,
    itemType,
    values: parents as LancePrimitiveValue[],
    validityByLayer,
    hasValidityByLayer,
  };
}

export function stableFixedSizeListPlaceholderValue(
  dimensions: readonly number[],
  itemType: string,
): LancePrimitiveColumnValue {
  let value: LancePrimitiveColumnValue = isNullType(itemType)
    ? null
    : itemType === 'bool'
      ? false
      : itemType === 'halffloat' || itemType === 'float' || itemType === 'double'
        ? 0
        : itemType === 'lance.bfloat16' || itemType.startsWith('fixed_size_binary:')
          ? new Uint8Array(primitiveByteWidth(itemType))
          : 0n;
  for (let index = dimensions.length - 1; index >= 0; index -= 1) {
    value = Array.from({ length: dimensions[index]! }, () => value);
  }
  return value;
}

export function stableFixedSizeListCompression(
  dimensions: readonly number[],
  hasValidityByLayer: readonly boolean[],
  leafEncoding: Uint8Array,
): Uint8Array {
  let childEncoding = leafEncoding;
  for (let index = dimensions.length - 1; index >= 0; index -= 1) {
    childEncoding = encodeProtoBytes(11, concatBytes([
      encodeProtoUint(1, BigInt(dimensions[index]!)),
      encodeProtoBytes(2, childEncoding),
      ...(hasValidityByLayer[index] ? [encodeProtoUint(3, 1n)] : []),
    ]));
  }
  return childEncoding;
}

export function encodeStableFixedSizeListValues(
  data: StableFixedSizeListValues,
  itemOffset: number,
  itemCount: number,
): Uint8Array {
  if (isNullType(data.itemType)) return new Uint8Array(0);
  const bits = primitiveBitWidth(data.itemType);
  const width = bits === 1 ? 0 : primitiveByteWidth(data.itemType);
  const values = new Uint8Array(Math.ceil(itemCount * bits / 8));
  const view = data.itemType === 'float' || data.itemType === 'double' ? new DataView(values.buffer) : undefined;
  for (let index = 0; index < itemCount; index += 1) {
    const value = data.values[itemOffset + index]!;
    if (value === null) continue;
    if (view !== undefined) {
      if (typeof value !== 'number') {
        throw new LanceError('INVALID_ARGUMENT', `${data.itemType} fields require number values`);
      }
      if (data.itemType === 'float') view.setFloat32(index * width, value, true);
      else view.setFloat64(index * width, value, true);
      continue;
    }
    const encoded = encodeScalar(value, data.itemType);
    if (bits === 1) {
      if (encoded[0] === 1) values[Math.floor(index / 8)]! |= 1 << (index % 8);
    } else {
      values.set(encoded, index * width);
    }
  }
  return values;
}

export function encodeStableFixedSizeListValueBuffers(
  data: StableFixedSizeListValues,
  rowOffset: number,
  rowCount: number,
): readonly Uint8Array[] {
  const totalDimension = data.dimensions.reduce((total, dimension) => total * dimension, 1);
  const itemOffset = rowOffset * totalDimension;
  const itemCount = rowCount * totalDimension;
  if (!Number.isSafeInteger(itemOffset) || !Number.isSafeInteger(itemCount) ||
      itemOffset + itemCount > data.values.length) {
    throw new LanceError('INTERNAL_ERROR', 'FixedSizeList chunk range does not match its values');
  }
  const values = encodeStableFixedSizeListValues(data, itemOffset, itemCount);

  const validityBuffers: Uint8Array[] = [];
  let cumulativeDimension = 1;
  for (let layer = 0; layer < data.dimensions.length; layer += 1) {
    cumulativeDimension *= data.dimensions[layer]!;
    if (data.hasValidityByLayer[layer]) {
      validityBuffers.push(sliceBitmap(
        data.validityByLayer[layer]!,
        rowOffset * cumulativeDimension,
        rowCount * cumulativeDimension,
      ));
    }
  }
  return [...validityBuffers, values];
}

export function makeNullFixedSizeListFullZipPage(
  data: StableFixedSizeListValues,
  layers: readonly number[],
  events: readonly { readonly repetition: number; readonly definition: number }[],
  numRows: bigint,
  repeated: boolean,
): ReturnType<typeof makeConstantPage> {
  const validityLayers = data.hasValidityByLayer.map((valid, index) =>
    valid || index === data.dimensions.length - 1);
  let maxDefinition = 0;
  let maxVisibleDefinition = 0;
  let maxRepetition = 0;
  let inValues = true;
  for (const layer of layers) {
    const list = layer === 2 || layer === 4 || layer === 5 || layer === 6;
    const width = layer === 6 ? 2 : layer === 3 || layer === 4 || layer === 5 ? 1 : 0;
    if (list) {
      maxRepetition += 1;
      inValues = false;
    }
    maxDefinition += width;
    if (inValues) maxVisibleDefinition += width;
  }
  const repetitionBits = maxRepetition === 0 ? 0 : Math.ceil(Math.log2(maxRepetition + 1));
  const definitionBits = maxDefinition === 0 ? 0 : Math.ceil(Math.log2(maxDefinition + 1));
  const controlBits = repetitionBits + definitionBits;
  const controlBytes = controlBits === 0 ? 0 : controlBits <= 8 ? 1 : controlBits <= 16 ? 2 : 4;
  if (controlBits > 32) throw new LanceError('UNSUPPORTED_FEATURE', 'FixedSizeList control words exceed 32 bits');
  const chunks: Uint8Array[] = [];
  let valueIndex = 0;
  for (const event of events) {
    if (controlBytes > 0) {
      const control = new Uint8Array(controlBytes);
      const view = new DataView(control.buffer);
      const word = event.repetition * 2 ** definitionBits + event.definition;
      if (controlBytes === 1) view.setUint8(0, word);
      else if (controlBytes === 2) view.setUint16(0, word, true);
      else view.setUint32(0, word, true);
      chunks.push(control);
    }
    if (event.definition > maxVisibleDefinition) continue;
    let dimension = 1;
    for (let layer = 0; layer < data.dimensions.length; layer += 1) {
      dimension *= data.dimensions[layer]!;
      if (validityLayers[layer]) {
        chunks.push(sliceBitmap(data.validityByLayer[layer]!, valueIndex * dimension, dimension));
      }
    }
    valueIndex += 1;
  }
  if (valueIndex !== data.rowCount) throw new LanceError('INTERNAL_ERROR', 'FixedSizeList values do not match their levels');
  const values = concatBytes(chunks);
  const compression = stableFixedSizeListCompression(data.dimensions, validityLayers, encodeProtoBytes(3, new Uint8Array(0)));
  const rowBytes = data.dimensions.reduce((result, _size, index) => {
    const count = data.dimensions.slice(0, index + 1).reduce((total, dimension) => total * dimension, 1);
    return result + (validityLayers[index] ? Math.ceil(count / 8) : 0);
  }, 0);
  const layout = concatBytes([
    ...(repetitionBits === 0 ? [] : [encodeProtoUint(1, BigInt(repetitionBits))]),
    ...(definitionBits === 0 ? [] : [encodeProtoUint(2, BigInt(definitionBits))]),
    encodeProtoUint(3, BigInt(rowBytes * 8)),
    encodeProtoUint(5, BigInt(events.length)),
    encodeProtoUint(6, BigInt(valueIndex)),
    encodeProtoBytes(7, compression),
    ...layers.map((layer) => encodeProtoUint(8, BigInt(layer))),
  ]);
  const buffers = [values];
  if (repeated) {
    const offsets = new Uint8Array(8);
    new DataView(offsets.buffer).setUint32(4, values.byteLength, true);
    buffers.push(offsets);
  }
  return { numRows, priority: 0n, typeUrl: PAGE_LAYOUT_TYPE, encoding: encodeProtoBytes(3, layout), buffers };
}
