import { LanceError } from '../../../errors.js';
import type { LanceFileReader } from '../../reader.js';
import type { LancePageMetadata } from '../../column-metadata.js';
import { asBytes, asInteger, readProtoFields } from '../../../protobuf/wire.js';
import { parseLanceBufferCompression } from '../../compression.js';
import { decodeScalar, littleEndian, primitiveBitWidth, primitiveByteWidth } from '../scalar.js';
import {
  DenseFloatPage, type FixedSizeListPage, type LanceFixedSizeListValue,
  type LancePackedStructField, type LancePrimitiveValue,
} from '../types.js';
import type { MiniBlockFixedSizeListLayer } from '../mini-block/layout.js';
import { encodingVariant, flatCompression } from '../page-layout.js';
import { assertNullConstantEncoding } from '../constant-page.js';
import {
  assemblePlanarFixedSizeListValues, decodePlanarFixedSizeListValidity,
} from '../planar/zipped-lists.js';
import type {
  FullZipFixedSizeListEncoding, FullZipPackedFixedSizeListLayout, FullZipValueLayout,
  VariablePackedStructFieldEncoding,
} from './layout.js';
import { fixedSizeListShape } from '../fixed-size-list-shape.js';
import { legacyRowCount } from '../legacy/layout.js';

export function parseFullZipFixedSizeListEncoding(bytes: Uint8Array): FullZipFixedSizeListEncoding {
  const layers: MiniBlockFixedSizeListLayer[] = [];
  let descriptor = bytes;
  for (let depth = 0; depth < 64; depth += 1) {
    let dimension: bigint | undefined;
    let hasValidity = false;
    let values: Uint8Array | undefined;
    for (const field of readProtoFields(descriptor)) {
      if (field.number === 1) dimension = asInteger(field, 'FixedSizeList dimension');
      else if (field.number === 2) values = asBytes(field, 'FixedSizeList child encoding');
      else if (field.number === 3) hasValidity = asInteger(field, 'FixedSizeList validity flag') !== 0n;
    }
    if (dimension === undefined || dimension < 1n || dimension > BigInt(Number.MAX_SAFE_INTEGER) || values === undefined) {
      throw new LanceError('CORRUPT_FILE', 'Full-zip FixedSizeList value descriptor is incomplete');
    }
    layers.push({ dimension: Number(dimension), hasValidity });
    const childVariants = readProtoFields(values).filter((field) => field.number >= 1 && field.number <= 13);
    if (childVariants.length !== 1) {
      throw new LanceError('CORRUPT_FILE', 'Full-zip FixedSizeList child encoding must contain exactly one variant');
    }
    if (childVariants[0]!.number === 11) {
      descriptor = asBytes(childVariants[0]!, 'nested full-zip FixedSizeList value encoding');
      continue;
    }
    if (childVariants[0]!.number !== 1 && childVariants[0]!.number !== 3) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Full-zip FixedSizeList leaves must use Flat or Constant encoding');
    }
    const leafEncoding = asBytes(childVariants[0]!, 'full-zip FixedSizeList leaf encoding');
    if (childVariants[0]!.number === 3) assertNullConstantEncoding(leafEncoding, 'Full-zip FixedSizeList');
    return {
      layers,
      leafKind: childVariants[0]!.number === 1 ? 'flat' : 'constant',
      leafEncoding,
    };
  }
  throw new LanceError('CORRUPT_FILE', 'Full-zip FixedSizeList value descriptor is too deeply nested');
}

export function fullZipPackedFixedSizeListLayout(
  field: LancePackedStructField,
  compression: Uint8Array,
  depth = 0,
): FullZipPackedFixedSizeListLayout {
  if (depth > 8) {
    throw new LanceError('CORRUPT_FILE', 'PackedStruct FixedSizeList compression is too deeply nested');
  }
  const variant = encodingVariant(compression, `PackedStruct FixedSizeList field ${field.name} encoding`);
  if (variant.number === 10) {
    let innerCompression: Uint8Array | undefined;
    let innerValues: Uint8Array | undefined;
    for (const detail of readProtoFields(variant.value)) {
      if (detail.number === 1) innerCompression = asBytes(detail, 'PackedStruct FixedSizeList General compression');
      else if (detail.number === 3) innerValues = asBytes(detail, 'PackedStruct FixedSizeList General values');
    }
    if (innerCompression === undefined || innerValues === undefined) {
      throw new LanceError('CORRUPT_FILE', 'PackedStruct FixedSizeList General encoding is incomplete');
    }
    parseLanceBufferCompression(innerCompression, 'PackedStruct FixedSizeList General encoding');
    return fullZipPackedFixedSizeListLayout(field, innerValues, depth + 1);
  }
  if (variant.number !== 11 || !field.logicalType.startsWith('fixed_size_list:')) {
    throw new LanceError('UNSUPPORTED_FEATURE', `PackedStruct FixedSizeList field ${field.name} requires FixedSizeList encoding`);
  }
  const encoding = parseFullZipFixedSizeListEncoding(variant.value);
  const schema = fixedSizeListShape(field.logicalType);
  if (encoding.layers.length !== schema.dimensions.length ||
      encoding.layers.some((layer, index) => layer.dimension !== schema.dimensions[index])) {
    throw new LanceError('CORRUPT_FILE', `PackedStruct FixedSizeList dimensions do not match field ${field.name}`);
  }
  const itemNullability = field.fixedSizeListItemNullability ?? new Array<boolean>(schema.dimensions.length).fill(true);
  if (itemNullability.length !== schema.dimensions.length) {
    throw new LanceError('CORRUPT_FILE', `PackedStruct FixedSizeList item nullability does not match field ${field.name}`);
  }
  if (schema.itemType === 'null' && encoding.leafKind !== 'constant') {
    throw new LanceError('CORRUPT_FILE', `PackedStruct FixedSizeList Null leaves must use Constant encoding`);
  }
  let childCount = 1;
  let validityBytes = 0;
  for (const layer of encoding.layers) {
    childCount *= layer.dimension;
    if (!Number.isSafeInteger(childCount)) {
      throw new LanceError('UNSUPPORTED_FEATURE', `PackedStruct FixedSizeList field ${field.name} exceeds the runtime size limit`);
    }
    if (layer.hasValidity) validityBytes += Math.ceil(childCount / 8);
  }
  let leafBytes = 0;
  if (encoding.leafKind === 'flat') {
    const leafBits = primitiveBitWidth(schema.itemType);
    if (flatCompression(encoding.leafEncoding, leafBits) !== undefined) {
      throw new LanceError('UNSUPPORTED_FEATURE', `Compressed PackedStruct FixedSizeList leaves are not supported for field ${field.name}`);
    }
    if (schema.itemType === 'bool') {
      if (childCount % 8 !== 0) {
        throw new LanceError('CORRUPT_FILE', 'Full-zip boolean FixedSizeList dimensions must be byte aligned');
      }
      leafBytes = childCount / 8;
    } else {
      leafBytes = childCount * primitiveByteWidth(schema.itemType);
    }
  } else if (!encoding.layers.at(-1)!.hasValidity || !itemNullability.at(-1)) {
    throw new LanceError('CORRUPT_FILE', 'Constant null FixedSizeList leaves require nullable item validity');
  }
  const rowBytes = validityBytes + leafBytes;
  if (!Number.isSafeInteger(rowBytes) || rowBytes <= 0) {
    throw new LanceError('UNSUPPORTED_FEATURE', `PackedStruct FixedSizeList field ${field.name} has an invalid row width`);
  }
  return { encoding, dimensions: schema.dimensions, itemType: schema.itemType, rowBytes };
}

export function decodeFullZipPackedFixedSizeListValue(
  field: LancePackedStructField,
  descriptor: VariablePackedStructFieldEncoding,
  encoded: Uint8Array,
): LanceFixedSizeListValue {
  const layout = fullZipPackedFixedSizeListLayout(field, descriptor.valueEncoding);
  if (descriptor.kind !== 'fixed' || descriptor.bits !== layout.rowBytes * 8 ||
      encoded.byteLength !== layout.rowBytes) {
    throw new LanceError('CORRUPT_FILE', `PackedStruct FixedSizeList width does not match field ${field.name}`);
  }
  const validityByLayer: Array<readonly boolean[] | undefined> = [];
  let offset = 0;
  for (const [index, layer] of layout.encoding.layers.entries()) {
    const childCount = layout.dimensions.slice(0, index + 1)
      .reduce((count, dimension) => count * dimension, 1);
    if (!layer.hasValidity) {
      validityByLayer.push(undefined);
      continue;
    }
    const byteLength = Math.ceil(childCount / 8);
    const validity = decodePlanarFixedSizeListValidity(
      encoded.subarray(offset, offset + byteLength),
      childCount,
      'PackedStruct FullZip FixedSizeList',
    );
    if (!(field.fixedSizeListItemNullability?.[index] ?? true) && validity.some((valid) => !valid)) {
      throw new LanceError('CORRUPT_FILE', `PackedStruct FixedSizeList contains a null for non-nullable items in field ${field.name}`);
    }
    validityByLayer.push(validity);
    offset += byteLength;
  }
  const leafValidity = validityByLayer.at(-1);
  if (layout.encoding.leafKind === 'constant' && leafValidity?.some(Boolean)) {
    throw new LanceError('CORRUPT_FILE', 'Constant null FixedSizeList leaf has a valid item');
  }
  const itemCount = layout.dimensions.reduce((count, dimension) => count * dimension, 1);
  const items: LancePrimitiveValue[] = [];
  if (layout.encoding.leafKind === 'constant') {
    for (let item = 0; item < itemCount; item += 1) items.push(null);
  } else if (layout.itemType === 'bool') {
    for (let item = 0; item < itemCount; item += 1) {
      items.push((encoded[offset + Math.floor(item / 8)]! & (1 << (item % 8))) !== 0);
    }
  } else {
    const width = primitiveByteWidth(layout.itemType);
    for (let item = 0; item < itemCount; item += 1) {
      items.push(decodeScalar(encoded, offset + item * width, layout.itemType));
    }
  }
  return assemblePlanarFixedSizeListValues(items, 1, layout.encoding.layers, validityByLayer)[0] as LanceFixedSizeListValue;
}

export async function decodeFullZipFixedSizeListPage(
  reader: LanceFileReader,
  columnIndex: number,
  pageIndex: number,
  page: LancePageMetadata,
  logicalType: string,
  layout: FullZipValueLayout,
): Promise<FixedSizeListPage> {
  const schema = fixedSizeListShape(logicalType);
  const encoding = layout.fixedSizeList;
  if (encoding === undefined) {
    throw new LanceError('CORRUPT_FILE', 'Full-zip FixedSizeList field has a scalar value encoding');
  }
  if (encoding.layers.length !== schema.dimensions.length ||
    encoding.layers.some((layer, index) => layer.dimension !== schema.dimensions[index])) {
    throw new LanceError('CORRUPT_FILE', 'Full-zip FixedSizeList dimension does not match the schema');
  }
  if (layout.numItems !== page.numRows) {
    throw new LanceError('CORRUPT_FILE', 'Full-zip FixedSizeList item count does not match the page row count');
  }
  if (page.buffers.length !== 1) {
    throw new LanceError('CORRUPT_FILE', 'Full-zip FixedSizeList page must contain one buffer');
  }
  if (schema.itemType === 'null' && encoding.leafKind !== 'constant') {
    throw new LanceError('CORRUPT_FILE', 'Full-zip FixedSizeList Null leaves must use Constant encoding');
  }
  const leafBits = encoding.leafKind === 'flat' ? primitiveBitWidth(schema.itemType) : 0;
  const leafCompression = encoding.leafKind === 'flat'
    ? flatCompression(encoding.leafEncoding, leafBits)
    : undefined;
  if (leafCompression !== undefined) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Compressed full-zip FixedSizeList leaves are not supported');
  }
  const legacyZeroWidthNulls = layout.bitsPerValue === 0 &&
    encoding.leafKind === 'constant' &&
    encoding.layers.every((layer) => !layer.hasValidity);
  if (encoding.leafKind === 'constant' && !encoding.layers.at(-1)!.hasValidity && !legacyZeroWidthNulls) {
    throw new LanceError('CORRUPT_FILE', 'Constant null FixedSizeList leaves require item validity');
  }
  const layerValidityBytes = encoding.layers.map((layer, index) => {
    if (!layer.hasValidity) return 0;
    const childCount = schema.dimensions.slice(0, index + 1).reduce((count, dimension) => count * dimension, 1);
    return Math.ceil(childCount / 8);
  });
  const validityBytesPerRow = layerValidityBytes.reduce((total, size) => total + size, 0);
  const itemCountPerRow = schema.dimensions.reduce((total, dimension) => total * dimension, 1);
  if (schema.itemType === 'bool' && encoding.leafKind === 'flat' && itemCountPerRow % 8 !== 0) {
    throw new LanceError('CORRUPT_FILE', 'Full-zip boolean FixedSizeList dimensions must be byte aligned');
  }
  const valueBytesPerRow = encoding.leafKind === 'constant'
    ? 0
    : schema.itemType === 'bool'
      ? itemCountPerRow / 8
      : primitiveByteWidth(schema.itemType) * itemCountPerRow;
  const bytesPerRow = validityBytesPerRow + valueBytesPerRow;
  const expectedBits = bytesPerRow * 8;
  if (!Number.isSafeInteger(expectedBits) || layout.bitsPerValue !== expectedBits) {
    throw new LanceError('CORRUPT_FILE', 'Full-zip FixedSizeList value width does not match its descriptor');
  }
  const rowCount = legacyRowCount(page.numRows);
  const expectedBytes = rowCount * bytesPerRow;
  if (!Number.isSafeInteger(expectedBytes)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Full-zip FixedSizeList page is too large for this runtime');
  }
  const [encoded] = await reader.readPageBuffers(columnIndex, pageIndex);
  if (encoded === undefined || encoded.byteLength !== expectedBytes) {
    throw new LanceError('CORRUPT_FILE', 'Full-zip FixedSizeList buffer length does not match its row count');
  }

  if (encoding.leafKind === 'flat' && encoding.layers.length === 1 &&
      validityBytesPerRow === 0 && (schema.itemType === 'float' || schema.itemType === 'double')) {
    const width = schema.itemType === 'float' ? 4 : 8;
    if (littleEndian && encoded.byteOffset % width === 0) {
      const values = width === 4
        ? new Float32Array(encoded.buffer, encoded.byteOffset, rowCount * itemCountPerRow)
        : new Float64Array(encoded.buffer, encoded.byteOffset, rowCount * itemCountPerRow);
      return new DenseFloatPage(values, itemCountPerRow);
    }
    const view = new DataView(encoded.buffer, encoded.byteOffset, encoded.byteLength);
    const rows: number[][] = new Array(rowCount);
    for (let row = 0; row < rowCount; row += 1) {
      const rowValues = new Array<number>(itemCountPerRow);
      const start = row * bytesPerRow;
      for (let item = 0; item < itemCountPerRow; item += 1) {
        const offset = start + item * width;
        rowValues[item] = width === 4 ? view.getFloat32(offset, true) : view.getFloat64(offset, true);
      }
      rows[row] = rowValues;
    }
    return rows;
  }

  const rows: LanceFixedSizeListValue[] = [];
  for (let row = 0; row < rowCount; row += 1) {
    const rowOffset = row * bytesPerRow;
    let validityOffset = rowOffset;
    const validityByLayer: Array<readonly boolean[] | undefined> = [];
    for (let layerIndex = 0; layerIndex < encoding.layers.length; layerIndex += 1) {
      const layer = encoding.layers[layerIndex]!;
      const byteLength = layerValidityBytes[layerIndex]!;
      if (!layer.hasValidity) {
        validityByLayer.push(undefined);
        continue;
      }
      const childCount = schema.dimensions.slice(0, layerIndex + 1)
        .reduce((count, dimension) => count * dimension, 1);
      validityByLayer.push(decodePlanarFixedSizeListValidity(
        encoded.subarray(validityOffset, validityOffset + byteLength),
        childCount,
        'Full-zip FixedSizeList',
      ));
      validityOffset += byteLength;
    }
    const valueOffset = rowOffset + validityBytesPerRow;
    const leafValidity = validityByLayer.at(-1);
    if (encoding.leafKind === 'constant' && leafValidity?.some(Boolean)) {
      throw new LanceError('CORRUPT_FILE', 'Constant null FixedSizeList leaf has a valid item');
    }
    const items: LancePrimitiveValue[] = [];
    for (let item = 0; item < itemCountPerRow; item += 1) {
      if (encoding.leafKind === 'constant') {
        items.push(null);
      } else if (schema.itemType === 'bool') {
        items.push((encoded[valueOffset + Math.floor(item / 8)]! & (1 << (item % 8))) !== 0);
      } else {
        const width = primitiveByteWidth(schema.itemType);
        items.push(decodeScalar(encoded, valueOffset + item * width, schema.itemType));
      }
    }
    rows.push(assemblePlanarFixedSizeListValues(items, 1, encoding.layers, validityByLayer)[0] as LanceFixedSizeListValue);
  }
  return rows;
}
