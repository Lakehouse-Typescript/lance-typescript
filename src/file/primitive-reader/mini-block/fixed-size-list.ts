import { LanceError } from '../../../errors.js';
import type { LanceFileReader } from '../../reader.js';
import type { LanceBufferCompression } from '../../compression.js';
import { decodeScalar, primitiveBitWidth, primitiveByteWidth } from '../scalar.js';
import type { LanceFixedSizeListValue, LancePrimitiveValue } from '../types.js';
import type { MiniBlockFixedSizeListLayer } from './layout.js';
import { decodeFlatBuffer } from '../page-layout.js';
import { assemblePlanarFixedSizeListValues } from '../planar/zipped-lists.js';
import { fixedSizeListShape } from '../fixed-size-list-shape.js';

export async function decodeFixedSizeListChunk(
  reader: LanceFileReader,
  buffers: readonly Uint8Array[],
  numRows: bigint,
  logicalType: string,
  layers: readonly MiniBlockFixedSizeListLayer[],
  leafKind: 'flat' | 'constant',
  leafCompression: LanceBufferCompression | undefined,
): Promise<readonly LanceFixedSizeListValue[]> {
  const schema = fixedSizeListShape(logicalType);
  if (layers.length !== schema.dimensions.length ||
    layers.some((layer, index) => layer.dimension !== schema.dimensions[index])) {
    throw new LanceError('CORRUPT_FILE', 'FixedSizeList value dimensions do not match the schema');
  }
  if (numRows > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'FixedSizeList chunk has too many rows for this runtime');
  }
  const rowCount = Number(numRows);
  const totalDimension = schema.dimensions.reduce((total, dimension) => total * BigInt(dimension), 1n);
  const itemCountBig = numRows * totalDimension;
  if (itemCountBig > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'FixedSizeList chunk has too many items for this runtime');
  }
  const itemCount = Number(itemCountBig);
  const validityBufferCount = layers.filter((layer) => layer.hasValidity).length;
  if (buffers.length !== validityBufferCount + 1) {
    throw new LanceError('CORRUPT_FILE', 'FixedSizeList chunk has an unexpected buffer count');
  }
  const validityByLayer: Array<readonly boolean[] | undefined> = [];
  let validityBufferIndex = 0;
  let cumulativeDimension = 1n;
  for (const layer of layers) {
    cumulativeDimension *= BigInt(layer.dimension);
    const childCountBig = numRows * cumulativeDimension;
    if (childCountBig > BigInt(Number.MAX_SAFE_INTEGER)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'FixedSizeList validity domain is too large for this runtime');
    }
    if (!layer.hasValidity) {
      validityByLayer.push(undefined);
      continue;
    }
    const bitmap = buffers[validityBufferIndex]!;
    const childCount = Number(childCountBig);
    const expectedValidityBytes = Math.ceil(childCount / 8);
    if (bitmap.byteLength !== expectedValidityBytes) {
      throw new LanceError('CORRUPT_FILE', 'FixedSizeList item validity length does not match its dimension');
    }
    validityByLayer.push(Array.from({ length: childCount }, (_, index) =>
      (bitmap[Math.floor(index / 8)]! & (1 << (index % 8))) !== 0));
    validityBufferIndex += 1;
  }
  if (leafKind === 'constant') {
    const leafValidity = validityByLayer.at(-1);
    if (leafValidity === undefined) {
      throw new LanceError('CORRUPT_FILE', 'Constant null FixedSizeList leaves require item validity');
    }
    for (const isValid of leafValidity) {
      if (isValid) {
        throw new LanceError('CORRUPT_FILE', 'Constant null FixedSizeList leaf has a valid item');
      }
    }
  }
  if (schema.itemType === 'null' && leafKind !== 'constant') {
    throw new LanceError('CORRUPT_FILE', 'FixedSizeList Null leaves must use Constant encoding');
  }
  const valuesBuffer = buffers[buffers.length - 1]!;
  const valueBits = schema.itemType === 'null' ? 0 : primitiveBitWidth(schema.itemType);
  const expectedValueBytesBig = leafKind === 'constant'
    ? 0n
    : (itemCountBig * BigInt(valueBits) + 7n) / 8n;
  if (expectedValueBytesBig > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'FixedSizeList value buffer is too large for this runtime');
  }
  const decodedItems: LancePrimitiveValue[] = [];
  if (leafKind === 'constant') {
    if (valuesBuffer.byteLength !== 0) {
      throw new LanceError('CORRUPT_FILE', 'Constant FixedSizeList leaf has an unexpected value buffer');
    }
    for (let item = 0; item < itemCount; item += 1) decodedItems.push(null);
  } else {
    const valueBytes = await decodeFlatBuffer(
      reader,
      valuesBuffer,
      { outer: [], buffer: leafCompression },
      Number(expectedValueBytesBig),
    );
    if (schema.itemType === 'uint8' && layers.length === 1) {
      const dimension = layers[0]!.dimension;
      const validity = validityByLayer[0];
      const rows: LanceFixedSizeListValue[] = new Array(rowCount);
      for (let row = 0; row < rowCount; row += 1) {
        const start = row * dimension;
        if (validity === undefined) {
          rows[row] = Array.from(valueBytes.subarray(start, start + dimension));
        } else {
          const values: LancePrimitiveValue[] = new Array(dimension);
          for (let item = 0; item < dimension; item += 1) {
            values[item] = validity[start + item] ? valueBytes[start + item]! : null;
          }
          rows[row] = values;
        }
      }
      return rows;
    }
    if (schema.itemType === 'bool') {
      for (let item = 0; item < itemCount; item += 1) {
        decodedItems.push((valueBytes[Math.floor(item / 8)]! & (1 << (item % 8))) !== 0);
      }
    } else {
      const width = primitiveByteWidth(schema.itemType);
      for (let item = 0; item < itemCount; item += 1) {
        decodedItems.push(decodeScalar(valueBytes, item * width, schema.itemType));
      }
    }
  }
  return assemblePlanarFixedSizeListValues(decodedItems, rowCount, layers, validityByLayer) as readonly LanceFixedSizeListValue[];
}
