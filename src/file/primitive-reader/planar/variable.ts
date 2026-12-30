import { LanceError } from '../../../errors.js';
import type { LanceFileReader } from '../../reader.js';
import { asBytes, asInteger, readProtoFields } from '../../../protobuf/wire.js';
import { parseLanceBufferCompression } from '../../compression.js';
import { decodeLanceGenericUnsignedBlock } from '../../generic-unsigned.js';
import { decodeVariableValues, utf8Decoder, variableOffsetBits } from '../scalar.js';
import type { LancePrimitiveValue } from '../types.js';
import { flatCompression } from '../page-layout.js';
import type { PlanarChunkedValuesLayout } from './layout.js';
import { planarEncodingVariant } from './encoding.js';
import { parseFsstSymbolTable } from '../fsst.js';

export async function decodePlanarChunkedVariableBytes(
  reader: LanceFileReader,
  layout: PlanarChunkedValuesLayout,
  chunkItems: bigint,
  valueBuffers: readonly Uint8Array[],
): Promise<readonly Uint8Array[]> {
  if (layout.offsetEncoding === undefined || layout.offsetBits === undefined) {
    throw new LanceError('CORRUPT_FILE', 'Planar Chunked Variable offsets are incomplete');
  }
  if (planarEncodingVariant(layout.offsetEncoding, 'planar Chunked Variable offset codec').number === 1) {
    return decodeVariableValues(valueBuffers[0]!, chunkItems, 'binary', layout.offsetBits) as readonly Uint8Array[];
  }

  const offsetsBlock = await decodeLanceGenericUnsignedBlock(
    reader,
    layout.offsetEncoding,
    chunkItems + 1n,
    layout.offsetBits,
    valueBuffers,
  );
  if (offsetsBlock.values.length !== Number(chunkItems + 1n)) {
    throw new LanceError('CORRUPT_FILE', 'Planar Chunked offset count does not match its item count');
  }
  if (offsetsBlock.buffersConsumed > 1 || valueBuffers.length !== offsetsBlock.buffersConsumed + 1) {
    throw new LanceError('CORRUPT_FILE', 'Planar Chunked offset codec consumed an invalid buffer count');
  }
  const valueBytes = valueBuffers[offsetsBlock.buffersConsumed]!;
  const maxOffset = layout.offsetBits === 32 ? 0x7fff_ffffn : 0x7fff_ffff_ffff_ffffn;
  const offsets: number[] = [];
  let previous = 0n;
  for (let index = 0; index < offsetsBlock.values.length; index += 1) {
    const offset = offsetsBlock.values[index]!;
    if ((index === 0 && offset !== 0n) || offset < previous || offset > maxOffset ||
      offset > BigInt(Number.MAX_SAFE_INTEGER)) {
      throw new LanceError('CORRUPT_FILE', 'Planar Chunked offsets must start at zero and increase within the Arrow offset range');
    }
    offsets.push(Number(offset));
    previous = offset;
  }
  if (previous !== BigInt(valueBytes.byteLength)) {
    throw new LanceError('CORRUPT_FILE', 'Planar Chunked final offset does not match its value buffer');
  }
  return Array.from(
    { length: Number(chunkItems) },
    (_, index) => valueBytes.subarray(offsets[index]!, offsets[index + 1]!).slice(),
  );
}

export function validatePlanarVariableScalarEncoding(
  bytes: Uint8Array,
  logicalType: string,
  depth = 0,
): void {
  if (depth > 8) {
    throw new LanceError('CORRUPT_FILE', 'Planar variable encoding is too deeply nested');
  }
  const variant = planarEncodingVariant(bytes, 'Planar variable value encoding');
  if (variant.number === 10) {
    let compression: Uint8Array | undefined;
    let values: Uint8Array | undefined;
    for (const detail of readProtoFields(variant.value)) {
      if (detail.number === 1) compression = asBytes(detail, 'Planar General compression');
      else if (detail.number === 3) values = asBytes(detail, 'Planar General values');
    }
    if (compression === undefined || values === undefined) {
      throw new LanceError('CORRUPT_FILE', 'Planar General variable encoding is incomplete');
    }
    parseLanceBufferCompression(compression, 'Planar General variable encoding');
    validatePlanarVariableScalarEncoding(values, logicalType, depth + 1);
    return;
  }
  if (variant.number === 6) {
    let symbolTable: Uint8Array | undefined;
    let values: Uint8Array | undefined;
    for (const detail of readProtoFields(variant.value)) {
      if (detail.number === 1) symbolTable = asBytes(detail, 'Planar FSST symbol table');
      else if (detail.number === 2) values = asBytes(detail, 'Planar FSST values encoding');
    }
    if (symbolTable === undefined || values === undefined) {
      throw new LanceError('CORRUPT_FILE', 'Planar FSST variable encoding is incomplete');
    }
    parseFsstSymbolTable(symbolTable);
    const valuesVariant = planarEncodingVariant(values, 'Planar FSST values encoding');
    if (valuesVariant.number !== 2) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Planar FSST values must use Variable encoding');
    }
    validatePlanarVariableScalarEncoding(values, logicalType, depth + 1);
    return;
  }
  if (variant.number === 2) {
    let offsets: Uint8Array | undefined;
    let valuesCompression: Uint8Array | undefined;
    for (const detail of readProtoFields(variant.value)) {
      if (detail.number === 1) offsets = asBytes(detail, 'Planar Variable offsets encoding');
      else if (detail.number === 2) valuesCompression = asBytes(detail, 'Planar Variable value compression');
    }
    if (offsets === undefined) {
      throw new LanceError('CORRUPT_FILE', 'Planar Variable encoding has no offsets descriptor');
    }
    if (valuesCompression !== undefined) {
      throw new LanceError('CORRUPT_FILE', 'Planar Variable value buffers cannot have direct buffer compression');
    }
    const offsetVariant = planarEncodingVariant(offsets, 'Planar Variable offsets descriptor');
    if (offsetVariant.number !== 1 ||
      flatCompression(offsetVariant.value, variableOffsetBits(logicalType)) !== undefined) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Planar Variable offsets must use plain Flat encoding');
    }
    return;
  }
  throw new LanceError('UNSUPPORTED_FEATURE', 'Planar variable scalar values must use Variable, FSST, or General encoding');
}

function isPlanarFixedLengthVariableType(logicalType: string): boolean {
  return logicalType === 'string' || logicalType === 'large_string' ||
    logicalType === 'binary' || logicalType === 'large_binary';
}

export function planarHasRangeVariableOffset(encoding: Uint8Array): boolean {
  const variable = planarEncodingVariant(encoding, 'Planar fixed-length Variable encoding');
  if (variable.number !== 2) return false;
  let offsetsEncoding: Uint8Array | undefined;
  for (const field of readProtoFields(variable.value)) {
    if (field.number === 1) offsetsEncoding = asBytes(field, 'Planar fixed-length Variable offsets');
  }
  return offsetsEncoding !== undefined &&
    planarEncodingVariant(offsetsEncoding, 'Planar fixed-length Variable offsets').number === 14;
}

export function planarRangeVariableByteLength(encoding: Uint8Array, logicalType: string): number {
  if (!isPlanarFixedLengthVariableType(logicalType)) {
    throw new LanceError('CORRUPT_FILE', 'Fixed-length Variable values require a string or binary field');
  }
  const variable = planarEncodingVariant(encoding, 'Planar fixed-length Variable encoding');
  if (variable.number !== 2) {
    throw new LanceError('CORRUPT_FILE', 'Fixed-length zipped values must use Variable encoding');
  }
  let offsetsEncoding: Uint8Array | undefined;
  let hasValueCompression = false;
  for (const field of readProtoFields(variable.value)) {
    if (field.number === 1) offsetsEncoding = asBytes(field, 'Planar fixed-length Variable offsets');
    else if (field.number === 2) hasValueCompression = true;
  }
  if (offsetsEncoding === undefined || hasValueCompression) {
    throw new LanceError('CORRUPT_FILE', 'Planar fixed-length Variable descriptor is incomplete or compressed');
  }
  const range = planarEncodingVariant(offsetsEncoding, 'Planar fixed-length Variable offsets');
  if (range.number !== 14) {
    throw new LanceError('CORRUPT_FILE', 'Fixed-length Variable values require Range offsets');
  }
  let offsetBits: bigint | undefined;
  let start = 0n;
  let step: bigint | undefined;
  for (const field of readProtoFields(range.value)) {
    if (field.number === 1) offsetBits = asInteger(field, 'Planar fixed-length offset width');
    else if (field.number === 2) start = asInteger(field, 'Planar fixed-length offset start');
    else if (field.number === 3) step = asInteger(field, 'Planar fixed-length offset step');
  }
  if (offsetBits !== BigInt(variableOffsetBits(logicalType)) || start !== 0n || step === undefined ||
    step === 0n || step > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new LanceError('CORRUPT_FILE', 'Planar fixed-length Variable descriptor is invalid');
  }
  return Number(step);
}

export function planarFixedLengthVariableByteLength(
  encoding: Uint8Array,
  logicalType: string,
  bitsPerValue: bigint,
): number {
  const itemByteLength = planarRangeVariableByteLength(encoding, logicalType);
  if (BigInt(itemByteLength) * 8n !== bitsPerValue) {
    throw new LanceError('CORRUPT_FILE', 'Planar fixed-length Variable descriptor does not match its row width');
  }
  return itemByteLength;
}

export function decodePlanarFixedLengthVariableScalar(
  encoded: Uint8Array,
  logicalType: string,
): LancePrimitiveValue {
  if (logicalType === 'binary' || logicalType === 'large_binary' || logicalType === 'json') return encoded.slice();
  try {
    return utf8Decoder.decode(encoded);
  } catch (error) {
    throw new LanceError('CORRUPT_FILE', 'Planar fixed-length string contains invalid UTF-8', { cause: error });
  }
}

export function decodePlanarFixedLengthVariableItems(
  encoding: Uint8Array,
  logicalType: string,
  bitsPerValue: bigint,
  numItems: bigint,
  bytes: Uint8Array,
): readonly LancePrimitiveValue[] {
  if (numItems > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Planar fixed-length Variable item count is too large for this runtime');
  }
  const itemByteLength = planarFixedLengthVariableByteLength(encoding, logicalType, bitsPerValue);
  const expectedByteLength = numItems * BigInt(itemByteLength);
  const maxOffset = variableOffsetBits(logicalType) === 32
    ? 0x7fff_ffffn
    : 0x7fff_ffff_ffff_ffffn;
  if (expectedByteLength > BigInt(Number.MAX_SAFE_INTEGER) ||
    expectedByteLength > maxOffset || expectedByteLength !== BigInt(bytes.byteLength)) {
    throw new LanceError('CORRUPT_FILE', 'Planar fixed-length Variable buffer does not match its rows or Arrow offset limit');
  }
  return Array.from({ length: Number(numItems) }, (_, index) => {
    const start = index * itemByteLength;
    return decodePlanarFixedLengthVariableScalar(bytes.subarray(start, start + itemByteLength), logicalType);
  });
}
