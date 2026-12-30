import { LanceError } from '../../../errors.js';
import type { LanceFileReader } from '../../reader.js';
import { asBytes, asInteger, readProtoFields } from '../../../protobuf/wire.js';
import { decodeScalar, isVariableWidthType, primitiveByteWidth } from '../scalar.js';
import type {
  LanceFixedSizeListValue, LancePackedStructField, LancePackedStructValue,
  LancePrimitiveValue,
} from '../types.js';
import {
  assemblePlanarFixedSizeListValues, decodePlanarFixedSizeListValidity,
} from '../planar/zipped-lists.js';
import { fixedSizeListShape } from '../fixed-size-list-shape.js';
import { legacyArrayVariant, legacyBuffer, legacyFlatLayout, legacyRowCount } from './layout.js';
import { decodeLegacyArrayEncoding } from './array.js';

interface LegacyPackedStructFixedSizeListLayer {
  readonly dimension: number;
  readonly hasValidity: boolean;
}

interface LegacyPackedStructFixedSizeListLayout {
  readonly dimensions: readonly number[];
  readonly itemCount: number;
  readonly itemType: string;
  readonly layers: readonly LegacyPackedStructFixedSizeListLayer[];
  readonly rowBytes: number;
  readonly scalarOffset: number;
  readonly scalarWidth: number;
}

function legacyPackedStructChildEncoding(encoding: Uint8Array): Uint8Array {
  let current = encoding;
  for (let depth = 0; depth < 64; depth += 1) {
    const variant = legacyArrayVariant(current);
    if (variant.number !== 2) return current;
    const nullable = readProtoFields(variant.value).filter((field) => field.number >= 1 && field.number <= 3);
    if (nullable.length !== 1 || nullable[0]!.number !== 1) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Legacy PackedStruct children must contain non-null values');
    }
    const values = readProtoFields(asBytes(nullable[0]!, 'legacy PackedStruct non-null encoding'))
      .filter((field) => field.number === 1);
    if (values.length !== 1) {
      throw new LanceError('CORRUPT_FILE', 'Legacy PackedStruct non-null encoding has no values');
    }
    current = asBytes(values[0]!, 'legacy PackedStruct child values');
  }
  throw new LanceError('CORRUPT_FILE', 'Legacy PackedStruct child encoding is too deeply nested');
}

function legacyPackedStructFixedSizeListLayout(
  encoding: Uint8Array,
  logicalType: string,
): LegacyPackedStructFixedSizeListLayout {
  const shape = fixedSizeListShape(logicalType);
  let descriptor = encoding;
  let itemCount = 1;
  let scalarOffset = 0;
  const layers: LegacyPackedStructFixedSizeListLayer[] = [];
  for (const expectedDimension of shape.dimensions) {
    const variant = legacyArrayVariant(legacyPackedStructChildEncoding(descriptor));
    if (variant.number !== 3) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Legacy PackedStruct FixedSizeList children must use FixedSizeList encoding');
    }
    let dimension = 0n;
    let hasValidity = false;
    let itemsEncoding: Uint8Array | undefined;
    for (const field of readProtoFields(variant.value)) {
      if (field.number === 1) dimension = asInteger(field, 'legacy PackedStruct FixedSizeList dimension');
      else if (field.number === 2) itemsEncoding = asBytes(field, 'legacy PackedStruct FixedSizeList items');
      else if (field.number === 3) {
        const value = asInteger(field, 'legacy PackedStruct FixedSizeList validity flag');
        if (value !== 0n && value !== 1n) {
          throw new LanceError('CORRUPT_FILE', 'Legacy PackedStruct FixedSizeList validity flag must be a boolean');
        }
        hasValidity = value === 1n;
      }
    }
    if (dimension !== BigInt(expectedDimension)) {
      throw new LanceError('CORRUPT_FILE', 'Legacy PackedStruct FixedSizeList dimension does not match the schema');
    }
    if (itemsEncoding === undefined) {
      throw new LanceError('CORRUPT_FILE', 'Legacy PackedStruct FixedSizeList has no item encoding');
    }
    itemCount *= expectedDimension;
    if (!Number.isSafeInteger(itemCount)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Legacy PackedStruct FixedSizeList child is too large for this runtime');
    }
    if (hasValidity) scalarOffset += Math.ceil(itemCount / 8);
    layers.push({ dimension: expectedDimension, hasValidity });
    descriptor = itemsEncoding;
  }

  const itemType = shape.itemType;
  if (isVariableWidthType(itemType) || itemType === 'null') {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Legacy PackedStruct requires fixed-width primitive children');
  }
  const scalarWidth = primitiveByteWidth(itemType);
  const variant = legacyArrayVariant(legacyPackedStructChildEncoding(descriptor));
  if (variant.number !== 1) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Legacy PackedStruct primitive children must use Flat encoding');
  }
  const flat = legacyFlatLayout(variant.value);
  if (flat.bitsPerValue !== BigInt(scalarWidth * 8)) {
    throw new LanceError('CORRUPT_FILE', 'Legacy PackedStruct child width does not match the schema');
  }
  if (flat.compression !== undefined) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Legacy PackedStruct child values must be stored without compression');
  }
  const scalarBytes = itemCount * scalarWidth;
  const rowBytes = scalarOffset + scalarBytes;
  if (!Number.isSafeInteger(rowBytes)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Legacy PackedStruct FixedSizeList child is too large for this runtime');
  }
  return {
    dimensions: shape.dimensions,
    itemCount,
    itemType,
    layers,
    rowBytes,
    scalarOffset,
    scalarWidth,
  };
}

function legacyPackedStructChildByteWidth(
  encoding: Uint8Array,
  logicalType: string,
  depth = 0,
): number {
  if (depth > 64) {
    throw new LanceError('CORRUPT_FILE', 'Legacy PackedStruct child encoding tree is too deeply nested');
  }
  if (logicalType.startsWith('fixed_size_list:')) {
    return legacyPackedStructFixedSizeListLayout(encoding, logicalType).rowBytes;
  }

  if (isVariableWidthType(logicalType) || logicalType === 'null') {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Legacy PackedStruct requires fixed-width primitive children');
  }
  let width: number;
  try {
    width = primitiveByteWidth(logicalType);
  } catch (error) {
    throw new LanceError(
      'UNSUPPORTED_FEATURE',
      'Legacy PackedStruct requires fixed-width primitive children',
      { cause: error },
    );
  }
  const variant = legacyArrayVariant(legacyPackedStructChildEncoding(encoding));
  if (variant.number !== 1) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Legacy PackedStruct primitive children must use Flat encoding');
  }
  const flat = legacyFlatLayout(variant.value);
  if (flat.bitsPerValue !== BigInt(width * 8)) {
    throw new LanceError('CORRUPT_FILE', 'Legacy PackedStruct child width does not match the schema');
  }
  if (flat.compression !== undefined) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Legacy PackedStruct child values must be stored without compression');
  }
  return width;
}

function decodeLegacyPackedStructChildValue(
  bytes: Uint8Array,
  offset: number,
  logicalType: string,
  encoding: Uint8Array,
  field: LancePackedStructField,
): LancePrimitiveValue | LanceFixedSizeListValue {
  if (!logicalType.startsWith('fixed_size_list:')) {
    return decodeScalar(bytes, offset, logicalType);
  }
  const layout = legacyPackedStructFixedSizeListLayout(encoding, logicalType);
  if (offset < 0 || offset + layout.rowBytes > bytes.byteLength) {
    throw new LanceError('CORRUPT_FILE', `Legacy PackedStruct FixedSizeList field ${field.name} extends past its row`);
  }
  const itemNullability = field.fixedSizeListItemNullability;
  if (itemNullability !== undefined && itemNullability.length !== layout.layers.length) {
    throw new LanceError('CORRUPT_FILE', `Legacy PackedStruct FixedSizeList item nullability does not match field ${field.name}`);
  }
  let validityOffset = offset;
  let itemCount = 1;
  const validityByLayer: Array<readonly boolean[] | undefined> = [];
  for (const [index, layer] of layout.layers.entries()) {
    itemCount *= layer.dimension;
    if (!layer.hasValidity) {
      validityByLayer.push(undefined);
      continue;
    }
    const byteLength = Math.ceil(itemCount / 8);
    const validity = decodePlanarFixedSizeListValidity(
      bytes.subarray(validityOffset, validityOffset + byteLength),
      itemCount,
      'Legacy PackedStruct FixedSizeList',
    );
    if (itemNullability?.[index] === false && validity.some((valid) => !valid)) {
      throw new LanceError('CORRUPT_FILE', `Legacy PackedStruct FixedSizeList field ${field.name} has a null in a non-nullable item layer`);
    }
    validityByLayer.push(validity);
    validityOffset += byteLength;
  }
  if (validityOffset !== offset + layout.scalarOffset) {
    throw new LanceError('CORRUPT_FILE', 'Legacy PackedStruct FixedSizeList validity width is inconsistent');
  }
  const scalarValues = Array.from({ length: layout.itemCount }, (_, index) =>
    decodeScalar(bytes, validityOffset + index * layout.scalarWidth, layout.itemType));
  const values = assemblePlanarFixedSizeListValues(scalarValues, 1, layout.layers, validityByLayer);
  return values[0] as LanceFixedSizeListValue;
}

export async function decodeLegacyPackedStructEncoding(
  reader: LanceFileReader,
  columnIndex: number,
  pageIndex: number,
  encoding: Uint8Array,
  numRows: bigint,
  fields: readonly LancePackedStructField[],
  nullableRoot: boolean,
  depth = 0,
): Promise<(LancePackedStructValue | null)[]> {
  if (depth > 64) {
    throw new LanceError('CORRUPT_FILE', 'Legacy PackedStruct encoding tree is too deeply nested');
  }
  const rowCount = legacyRowCount(numRows);
  const variant = legacyArrayVariant(encoding);
  if (variant.number === 2) {
    const nullability = readProtoFields(variant.value).filter((field) => field.number >= 1 && field.number <= 3);
    if (nullability.length !== 1) {
      throw new LanceError('CORRUPT_FILE', 'Legacy PackedStruct nullability must contain exactly one variant');
    }
    const nullable = nullability[0]!;
    const nullableValue = asBytes(nullable, 'legacy PackedStruct nullability');
    if (nullable.number === 1) {
      let valuesEncoding: Uint8Array | undefined;
      for (const field of readProtoFields(nullableValue)) {
        if (field.number === 1) valuesEncoding = asBytes(field, 'legacy non-null PackedStruct values');
      }
      if (valuesEncoding === undefined) {
        throw new LanceError('CORRUPT_FILE', 'Legacy non-null PackedStruct encoding has no values');
      }
      return decodeLegacyPackedStructEncoding(
        reader, columnIndex, pageIndex, valuesEncoding, numRows, fields, nullableRoot, depth + 1,
      );
    }
    if (nullable.number === 3) {
      if (!nullableRoot) {
        throw new LanceError('CORRUPT_FILE', 'Non-nullable Legacy PackedStruct root contains null rows');
      }
      return Array.from({ length: rowCount }, () => null);
    }
    let validityEncoding: Uint8Array | undefined;
    let valuesEncoding: Uint8Array | undefined;
    for (const field of readProtoFields(nullableValue)) {
      if (field.number === 1) validityEncoding = asBytes(field, 'legacy PackedStruct validity');
      else if (field.number === 2) valuesEncoding = asBytes(field, 'legacy nullable PackedStruct values');
    }
    if (validityEncoding === undefined || valuesEncoding === undefined) {
      throw new LanceError('CORRUPT_FILE', 'Legacy nullable PackedStruct encoding is incomplete');
    }
    const [validity, values] = await Promise.all([
      decodeLegacyArrayEncoding(
        reader, columnIndex, pageIndex, validityEncoding, 'bool', numRows, depth + 1,
      ),
      decodeLegacyPackedStructEncoding(
        reader, columnIndex, pageIndex, valuesEncoding, numRows, fields, nullableRoot, depth + 1,
      ),
    ]);
    if (validity.length !== rowCount || values.length !== rowCount) {
      throw new LanceError('CORRUPT_FILE', 'Legacy nullable PackedStruct children have inconsistent lengths');
    }
    return values.map((value, index) => {
      const isValid = validity[index];
      if (typeof isValid !== 'boolean') {
        throw new LanceError('CORRUPT_FILE', 'Legacy PackedStruct validity contains a non-boolean value');
      }
      if (!isValid) {
        if (!nullableRoot) {
          throw new LanceError('CORRUPT_FILE', 'Non-nullable Legacy PackedStruct root contains a null row');
        }
        return null;
      }
      if (value === null) {
        throw new LanceError('CORRUPT_FILE', 'Legacy PackedStruct has a null value under a valid row');
      }
      return value;
    });
  }
  if (variant.number !== 9) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Legacy Struct page does not use the PackedStruct encoding');
  }
  let valueBufferEncoding: Uint8Array | undefined;
  const childEncodings: Uint8Array[] = [];
  for (const field of readProtoFields(variant.value)) {
    if (field.number === 1) childEncodings.push(asBytes(field, 'legacy PackedStruct child encoding'));
    else if (field.number === 2) valueBufferEncoding = asBytes(field, 'legacy PackedStruct value buffer');
  }
  if (valueBufferEncoding === undefined || childEncodings.length !== fields.length) {
    throw new LanceError('CORRUPT_FILE', 'Legacy PackedStruct encoding does not match its child fields');
  }
  if (fields.length === 0) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Legacy PackedStruct needs at least one child field');
  }

  const childWidths: number[] = [];
  let rowWidth = 0;
  for (let index = 0; index < fields.length; index += 1) {
    const child = fields[index]!;
    if (child.children !== undefined || isVariableWidthType(child.logicalType)) {
      throw new LanceError(
        'UNSUPPORTED_FEATURE',
        'Legacy PackedStruct requires fixed-width child fields',
      );
    }
    const width = legacyPackedStructChildByteWidth(childEncodings[index]!, child.logicalType);
    if (!Number.isSafeInteger(rowWidth + width)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Legacy PackedStruct row width is too large for this runtime');
    }
    childWidths.push(width);
    rowWidth += width;
  }

  const expectedBytes = numRows * BigInt(rowWidth);
  if (expectedBytes > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Legacy PackedStruct page is too large for this runtime');
  }
  const valueBytes = await legacyBuffer(reader, columnIndex, pageIndex, valueBufferEncoding);
  if (valueBytes.byteLength !== Number(expectedBytes)) {
    throw new LanceError('CORRUPT_FILE', 'Legacy PackedStruct buffer length does not match its row count');
  }

  const values: LancePackedStructValue[] = [];
  for (let row = 0; row < rowCount; row += 1) {
    const rowOffset = row * rowWidth;
    let childOffset = 0;
    const entries: [string, LancePrimitiveValue | LanceFixedSizeListValue][] = [];
    for (let fieldIndex = 0; fieldIndex < fields.length; fieldIndex += 1) {
      const child = fields[fieldIndex]!;
      entries.push([
        child.name,
        decodeLegacyPackedStructChildValue(
          valueBytes,
          rowOffset + childOffset,
          child.logicalType,
          childEncodings[fieldIndex]!,
          child,
        ),
      ]);
      childOffset += childWidths[fieldIndex]!;
    }
    values.push(Object.fromEntries(entries) as LancePackedStructValue);
  }
  return values;
}
