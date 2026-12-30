import { LanceError } from '../../../errors.js';
import { decodePcoFloatFile } from '../../pco.js';
import type { LanceFileReader } from '../../reader.js';
import { asBytes, asInteger, readProtoFields } from '../../../protobuf/wire.js';
import { decodeScalar } from '../scalar.js';
import type { LanceFixedSizeListValue, LancePrimitiveValue } from '../types.js';
import { generalBlockChild } from './general.js';
import {
  type PlanarChunkedValuesLayout, type PlanarValueFixedSizeListLayer,
  parsePlanarValueFixedSizeListCompression,
} from '../planar/layout.js';
import { planarEncodingVariant } from '../planar/encoding.js';
import { decodePlanarFixedSizeListZippedRow } from '../planar/zipped-lists.js';

export function findPlanarDictionaryPcodecEncoding(encoding: Uint8Array): Uint8Array | undefined {
  let current = encoding;
  for (let depth = 0; depth < 64; depth += 1) {
    const variant = planarEncodingVariant(current, 'Planar dictionary item encoding');
    if (variant.number === 18) return variant.value;
    if (variant.number !== 10) return undefined;
    current = generalBlockChild(variant.value).values;
  }
  throw new LanceError('CORRUPT_FILE', 'Planar dictionary item compression is too deeply nested');
}

export function parsePlanarPcodecValuesDescriptor(
  encoding: Uint8Array,
  label: string,
): { readonly layers: readonly PlanarValueFixedSizeListLayer[]; readonly values: Uint8Array } {
  let valuesEncoding: Uint8Array | undefined;
  for (const field of readProtoFields(encoding)) {
    if (field.number === 1) valuesEncoding = asBytes(field, `${label} values`);
  }
  if (valuesEncoding === undefined) {
    throw new LanceError('CORRUPT_FILE', `${label} is missing its values descriptor`);
  }
  return parsePlanarValueFixedSizeListCompression(valuesEncoding, `${label} values`);
}

async function unwrapPlanarDictionaryItemEncoding(
  reader: LanceFileReader,
  encoding: Uint8Array,
  bytes: Uint8Array,
): Promise<{ readonly encoding: Uint8Array; readonly bytes: Uint8Array }> {
  let currentEncoding = encoding;
  let currentBytes = bytes;
  for (let depth = 0; depth < 64; depth += 1) {
    const variant = planarEncodingVariant(currentEncoding, 'Planar dictionary item encoding');
    if (variant.number !== 10) return { encoding: currentEncoding, bytes: currentBytes };
    const wrapped = generalBlockChild(variant.value);
    currentBytes = await reader.decompressBuffer(wrapped.compression, currentBytes);
    currentEncoding = wrapped.values;
  }
  throw new LanceError('CORRUPT_FILE', 'Planar dictionary item compression is too deeply nested');
}

export async function decodePlanarPcodecDictionaryItems(
  reader: LanceFileReader,
  dictionary: NonNullable<PlanarChunkedValuesLayout['dictionary']>,
  bytes: Uint8Array,
  logicalType: string,
  itemCount: number,
): Promise<readonly (LancePrimitiveValue | LanceFixedSizeListValue)[]> {
  const unwrapped = await unwrapPlanarDictionaryItemEncoding(reader, dictionary.compression, bytes);
  const variant = planarEncodingVariant(unwrapped.encoding, 'Planar dictionary Pcodec encoding');
  if (variant.number !== 18) {
    throw new LanceError('CORRUPT_FILE', 'Planar dictionary Pcodec wrapper does not contain Pcodec');
  }

  const expectedBits = logicalType === 'halffloat' ? 16
    : logicalType === 'float' ? 32
      : logicalType === 'double' ? 64
        : undefined;
  if (expectedBits === undefined) {
    throw new LanceError('CORRUPT_FILE', 'Planar dictionary Pcodec does not match a float scalar field');
  }

  const pcodecValues = parsePlanarPcodecValuesDescriptor(
    variant.value,
    'Planar dictionary Pcodec',
  );
  if (pcodecValues.layers.length !== dictionary.fixedSizeListLayers.length ||
    pcodecValues.layers.some((layer, index) =>
      layer.dimension !== dictionary.fixedSizeListLayers[index]!.dimension ||
      layer.hasValidity !== dictionary.fixedSizeListLayers[index]!.hasValidity)) {
    throw new LanceError('CORRUPT_FILE', 'Planar dictionary Pcodec dimensions do not match its descriptor');
  }
  if (pcodecValues.layers.some((layer) => layer.hasValidity)) {
    throw new LanceError('CORRUPT_FILE', 'Planar dictionary Pcodec does not support nullable FixedSizeList items');
  }
  const leaf = planarEncodingVariant(pcodecValues.values, 'Planar dictionary Pcodec Flat leaf');
  if (leaf.number !== 1) {
    throw new LanceError('CORRUPT_FILE', 'Planar dictionary Pcodec values must end in a Flat leaf');
  }
  let bits: bigint | undefined;
  let hasBufferCompression = false;
  for (const field of readProtoFields(leaf.value)) {
    if (field.number === 1) bits = asInteger(field, 'Planar dictionary Pcodec Flat width');
    else if (field.number === 2) hasBufferCompression = true;
  }
  if (bits !== BigInt(expectedBits) || hasBufferCompression || unwrapped.bytes.byteLength === 0) {
    throw new LanceError('CORRUPT_FILE', 'Planar dictionary Pcodec Flat leaf does not match its float field');
  }

  const leafCount = pcodecValues.layers.reduce(
    (count, layer) => count * BigInt(layer.dimension),
    1n,
  );
  const totalScalarCount = BigInt(itemCount) * leafCount;
  if (leafCount > BigInt(Number.MAX_SAFE_INTEGER) ||
    totalScalarCount > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Planar dictionary Pcodec values are too large for this runtime');
  }
  const scalarCount = Number(totalScalarCount);
  const decoded = decodePcoFloatFile(unwrapped.bytes, expectedBits, scalarCount);
  const valueWidth = expectedBits / 8;
  if (decoded.byteLength !== scalarCount * valueWidth) {
    throw new LanceError('CORRUPT_FILE', 'Planar dictionary Pcodec values do not match the item count');
  }
  if (pcodecValues.layers.length === 0) {
    return Array.from({ length: itemCount }, (_, index) =>
      decodeScalar(decoded, index * valueWidth, logicalType));
  }

  const rowByteLength = Number(leafCount) * valueWidth;
  const rowMajorValues = new Uint8Array(decoded.byteLength);
  const leafItems = Number(leafCount);
  for (let position = 0; position < leafItems; position += 1) {
    for (let row = 0; row < itemCount; row += 1) {
      const itemMajorIndex = position * itemCount + row;
      const rowMajorIndex = row * leafItems + position;
      rowMajorValues.set(
        decoded.subarray(itemMajorIndex * valueWidth, (itemMajorIndex + 1) * valueWidth),
        rowMajorIndex * valueWidth,
      );
    }
  }
  return Array.from({ length: itemCount }, (_, index) =>
    decodePlanarFixedSizeListZippedRow(
      rowMajorValues.subarray(index * rowByteLength, (index + 1) * rowByteLength),
      logicalType,
      pcodecValues.layers,
      pcodecValues.values,
    ));
}
