import { LanceError } from '../../../errors.js';
import { concatBytes, encodeProtoBytes, encodeProtoUint } from '../../../protobuf/writer.js';
import type { LancePrimitiveValue } from '../../primitive-reader.js';
import { fixedSizeListType } from '../fields.js';
import { encodeScalar } from '../scalar.js';
import type { PlanarFixedSizeListDictionaryRow } from './dictionary-rows.js';

export function isPlanarAxisDeltaIntegerType(logicalType: string): boolean {
  return logicalType === 'int8' || logicalType === 'uint8' ||
    logicalType === 'int16' || logicalType === 'uint16' ||
    logicalType === 'int32' || logicalType === 'uint32' ||
    logicalType === 'int64' || logicalType === 'uint64';
}

export function planarFixedSizeListShape(logicalType: string): {
  readonly dimensions: readonly number[];
  readonly scalarType: string;
} {
  const dimensions: number[] = [];
  let scalarType = logicalType;
  while (fixedSizeListType(scalarType) !== undefined) {
    const fixed = fixedSizeListType(scalarType)!;
    dimensions.push(fixed.dimension);
    scalarType = fixed.itemType;
  }
  if (dimensions.length === 0) {
    throw new LanceError('INTERNAL_ERROR', 'Planar tensor writer needs a FixedSizeList type');
  }
  return { dimensions, scalarType };
}

export function flattenPlanarTensorValue(
  value: unknown,
  dimensions: readonly number[],
  scalarType: string,
  fieldId: number,
  depth = 0,
): Uint8Array | undefined {
  if (depth === dimensions.length) {
    if (value === null) return undefined;
    if (value === undefined || (typeof value !== 'string' && typeof value !== 'number' &&
        typeof value !== 'bigint' && typeof value !== 'boolean' && !(value instanceof Uint8Array))) {
      throw new LanceError('INVALID_ARGUMENT', `FixedSizeList field ${fieldId} must contain primitive values`);
    }
    return encodeScalar(value as LancePrimitiveValue, scalarType);
  }
  if (value === null) return undefined;
  if (!Array.isArray(value)) {
    throw new LanceError('INVALID_ARGUMENT', `FixedSizeList field ${fieldId} rows must contain arrays`);
  }
  const dimension = dimensions[depth]!;
  if (value.length !== dimension) {
    throw new LanceError(
      'INVALID_ARGUMENT',
      `FixedSizeList field ${fieldId} rows must contain ${dimension} items at dimension ${depth}`,
    );
  }
  const encoded: Uint8Array[] = [];
  let hasNullChild = false;
  for (const child of value) {
    const item = flattenPlanarTensorValue(child, dimensions, scalarType, fieldId, depth + 1);
    if (item === undefined) hasNullChild = true;
    else encoded.push(item);
  }
  return hasNullChild ? undefined : concatBytes(encoded);
}

export function packPlanarTensorBooleans(values: Uint8Array): Uint8Array {
  const packed = new Uint8Array(Math.ceil(values.byteLength / 8));
  for (let index = 0; index < values.byteLength; index += 1) {
    if (values[index] === 1) packed[Math.floor(index / 8)]! |= 1 << (index % 8);
  }
  return packed;
}

export function encodePlanarFixedSizeListCompression(
  dimensions: readonly number[],
  scalarBits: number,
  leafCodec?: Uint8Array,
  validityLayers?: readonly boolean[],
): Uint8Array {
  let values = leafCodec ?? encodeProtoBytes(1, encodeProtoUint(1, BigInt(scalarBits)));
  for (let index = dimensions.length - 1; index >= 0; index -= 1) {
    values = encodeProtoBytes(11, concatBytes([
      encodeProtoUint(1, BigInt(dimensions[index]!)),
      encodeProtoBytes(2, values),
      ...(validityLayers?.[index] === true ? [encodeProtoUint(3, 1n)] : []),
    ]));
  }
  return values;
}

export function planarPcodecCompression(
  dimensions: readonly number[],
  scalarBits: 16 | 32 | 64,
): Uint8Array {
  return encodeProtoBytes(18, encodeProtoBytes(
    1,
    encodePlanarFixedSizeListCompression(dimensions, scalarBits),
  ));
}

export function planarTensorScalarValues(
  rows: readonly Uint8Array[],
  widthBits: number,
): Uint8Array[] {
  const widthBytes = widthBits / 8;
  const values: Uint8Array[] = [];
  for (const row of rows) {
    if (row.byteLength % widthBytes !== 0) {
      throw new LanceError('INTERNAL_ERROR', 'FixedSizeList row does not match its scalar width');
    }
    for (let offset = 0; offset < row.byteLength; offset += widthBytes) {
      values.push(row.subarray(offset, offset + widthBytes));
    }
  }
  return values;
}

export function makePlanarFixedSizeListZeroPlaceholder(dimensions: readonly number[], depth = 0): unknown {
  if (depth === dimensions.length) return 0;
  return Array.from(
    { length: dimensions[depth]! },
    () => makePlanarFixedSizeListZeroPlaceholder(dimensions, depth + 1),
  );
}

export function planarFixedSizeListValidityBitmap(
  rows: readonly PlanarFixedSizeListDictionaryRow[],
  layerIndex: number,
  childCountPerRow: number,
): Uint8Array {
  const valueCount = rows.length * childCountPerRow;
  const bitmap = new Uint8Array(Math.ceil(valueCount / 8));
  let position = 0;
  for (const row of rows) {
    const validity = row.validity[layerIndex];
    if (validity === undefined || validity.length !== childCountPerRow) {
      throw new LanceError('INTERNAL_ERROR', 'FixedSizeList ALP validity does not match its row shape');
    }
    for (const valid of validity) {
      if (valid) bitmap[Math.floor(position / 8)]! |= 1 << (position % 8);
      position += 1;
    }
  }
  return bitmap;
}
