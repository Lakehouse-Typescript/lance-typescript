import { LanceError } from '../../../errors.js';
import { asBytes, asInteger, readPackedVarints, readProtoFields } from '../../../protobuf/wire.js';
import { parseLanceBufferCompression } from '../../compression.js';
import { isVariableWidthType, primitiveBitWidth, variableOffsetBits } from '../scalar.js';
import type { LanceRepDefLayer } from '../types.js';
import {
  encodingVariant, flatCompression, isListRepDefLayer, maxDefinitionLevel,
  maxVisibleDefinitionLevel,
} from '../page-layout.js';
import type { FullZipPerValueScalarLayout } from './layout.js';
import {
  fullZipPackedFixedSizeListLayout, parseFullZipFixedSizeListEncoding,
} from './fixed-size-list.js';
import { fixedSizeListShape } from '../fixed-size-list-shape.js';
import { parseFsstSymbolTable } from '../fsst.js';

function validateFullZipGeneralScalarEncoding(
  bytes: Uint8Array,
  logicalType: string,
  depth = 0,
): void {
  if (depth > 8) {
    throw new LanceError('CORRUPT_FILE', 'FullZip General encoding is too deeply nested');
  }
  const variant = encodingVariant(bytes, 'FullZip scalar value encoding');
  if (variant.number === 10) {
    let compression: Uint8Array | undefined;
    let values: Uint8Array | undefined;
    for (const detail of readProtoFields(variant.value)) {
      if (detail.number === 1) compression = asBytes(detail, 'FullZip General compression');
      else if (detail.number === 3) values = asBytes(detail, 'FullZip General values');
    }
    if (compression === undefined || values === undefined) {
      throw new LanceError('CORRUPT_FILE', 'FullZip General encoding is incomplete');
    }
    parseLanceBufferCompression(compression, 'FullZip General encoding');
    validateFullZipGeneralScalarEncoding(values, logicalType, depth + 1);
    return;
  }
  if (variant.number === 11 && logicalType.startsWith('fixed_size_list:')) {
    const encoding = parseFullZipFixedSizeListEncoding(variant.value);
    const schema = fixedSizeListShape(logicalType);
    if (encoding.layers.length !== schema.dimensions.length ||
        encoding.layers.some((layer, index) => layer.dimension !== schema.dimensions[index])) {
      throw new LanceError('CORRUPT_FILE', 'FullZip General FixedSizeList dimensions do not match the schema');
    }
    if (schema.itemType === 'bool' && encoding.leafKind === 'flat' &&
        schema.dimensions.reduce((count, dimension) => count * dimension, 1) % 8 !== 0) {
      throw new LanceError('CORRUPT_FILE', 'FullZip boolean FixedSizeList dimensions must be byte aligned');
    }
    return;
  }
  if (variant.number !== 1) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'FullZip General values must wrap Flat or FixedSizeList encoding');
  }
  if (logicalType.startsWith('fixed_size_list:')) {
    throw new LanceError('CORRUPT_FILE', 'FullZip FixedSizeList General values need a FixedSizeList descriptor');
  }
  const bits = logicalType === 'bool' ? 8 : primitiveBitWidth(logicalType);
  flatCompression(variant.value, bits);
}

export function fullZipGeneralScalarLayout(
  bytes: Uint8Array,
  logicalType: string,
): FullZipPerValueScalarLayout | undefined {
  let bitsRep = 0n;
  let bitsDef = 0n;
  let bitsPerValue: bigint | undefined;
  let bitsPerOffset: bigint | undefined;
  let numItems: bigint | undefined;
  let numVisibleItems: bigint | undefined;
  let valueCompression: Uint8Array | undefined;
  const layers: bigint[] = [];
  for (const field of readProtoFields(bytes)) {
    if (field.number === 1) bitsRep = asInteger(field, 'full-zip repetition width');
    else if (field.number === 2) bitsDef = asInteger(field, 'full-zip definition width');
    else if (field.number === 3) bitsPerValue = asInteger(field, 'full-zip value width');
    else if (field.number === 4) bitsPerOffset = asInteger(field, 'full-zip offset width');
    else if (field.number === 5) numItems = asInteger(field, 'full-zip item count');
    else if (field.number === 6) numVisibleItems = asInteger(field, 'full-zip visible item count');
    else if (field.number === 7) valueCompression = asBytes(field, 'full-zip value encoding');
    else if (field.number === 8) layers.push(...(field.wireType === 2
      ? readPackedVarints(asBytes(field, 'full-zip structural layers'))
      : [asInteger(field, 'full-zip structural layer')]));
  }
  if (valueCompression === undefined) {
    throw new LanceError('CORRUPT_FILE', 'FullZip page has no value encoding');
  }
  const variant = encodingVariant(valueCompression, 'FullZip value encoding');
  if (variant.number !== 10 || (isVariableWidthType(logicalType) &&
      !logicalType.startsWith('fixed_size_list:'))) return undefined;
  if (logicalType === 'null') throw new LanceError('UNSUPPORTED_FEATURE', 'FullZip General null scalars are not supported');
  if (layers.some((layer) => layer < 1n || layer > 6n)) {
    throw new LanceError('CORRUPT_FILE', 'FullZip General scalar page has invalid structural layers');
  }
  const typedLayers = layers.map((layer) => Number(layer) as LanceRepDefLayer);
  const maxDefinition = maxDefinitionLevel(typedLayers);
  const expectedDefinitionBits = maxDefinition === 0 ? 0 : Math.ceil(Math.log2(maxDefinition + 1));
  const maxRepetition = typedLayers.filter(isListRepDefLayer).length;
  const expectedRepetitionBits = maxRepetition === 0 ? 0 : Math.ceil(Math.log2(maxRepetition + 1));
  if (bitsRep !== BigInt(expectedRepetitionBits) || bitsDef !== BigInt(expectedDefinitionBits)) {
    throw new LanceError('CORRUPT_FILE', 'FullZip General repetition or definition width does not match its structural layers');
  }
  if (bitsPerValue !== undefined || (bitsPerOffset !== 32n && bitsPerOffset !== 64n)) {
    throw new LanceError('CORRUPT_FILE', 'FullZip General scalar pages require 32-bit or 64-bit offsets');
  }
  if (numItems === undefined || numVisibleItems === undefined || numVisibleItems > numItems) {
    throw new LanceError('CORRUPT_FILE', 'FullZip General scalar item counts are inconsistent');
  }
  validateFullZipGeneralScalarEncoding(valueCompression, logicalType);
  return {
    bitsPerOffset: Number(bitsPerOffset) as 32 | 64,
    numItems,
    numVisibleItems,
    valueEncoding: valueCompression,
    repetitionBits: Number(bitsRep),
    definitionBits: Number(bitsDef),
    maxRepetition,
    maxVisibleDefinition: maxVisibleDefinitionLevel(typedLayers),
    nullable: typedLayers[0] === 3,
    layers: typedLayers,
  };
}

function validateFullZipVariableScalarEncoding(
  bytes: Uint8Array,
  logicalType: string,
  depth = 0,
): void {
  if (depth > 8) {
    throw new LanceError('CORRUPT_FILE', 'FullZip variable encoding is too deeply nested');
  }
  const variant = encodingVariant(bytes, 'FullZip variable value encoding');
  if (variant.number === 10) {
    let compression: Uint8Array | undefined;
    let values: Uint8Array | undefined;
    for (const detail of readProtoFields(variant.value)) {
      if (detail.number === 1) compression = asBytes(detail, 'FullZip General compression');
      else if (detail.number === 3) values = asBytes(detail, 'FullZip General values');
    }
    if (compression === undefined || values === undefined) {
      throw new LanceError('CORRUPT_FILE', 'FullZip General encoding is incomplete');
    }
    parseLanceBufferCompression(compression, 'FullZip General encoding');
    validateFullZipVariableScalarEncoding(values, logicalType, depth + 1);
    return;
  }
  if (variant.number === 2) {
    let offsets: Uint8Array | undefined;
    let valuesCompression: Uint8Array | undefined;
    for (const detail of readProtoFields(variant.value)) {
      if (detail.number === 1) offsets = asBytes(detail, 'FullZip variable offsets encoding');
      else if (detail.number === 2) valuesCompression = asBytes(detail, 'FullZip variable values compression');
    }
    if (offsets === undefined) {
      throw new LanceError('CORRUPT_FILE', 'FullZip Variable encoding has no offsets descriptor');
    }
    const offsetVariant = encodingVariant(offsets, 'FullZip variable offsets descriptor');
    if (offsetVariant.number !== 1 || flatCompression(offsetVariant.value, variableOffsetBits(logicalType)) !== undefined) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'FullZip Variable offsets must use plain Flat encoding');
    }
    if (valuesCompression !== undefined) {
      parseLanceBufferCompression(valuesCompression, 'FullZip Variable values');
    }
    return;
  }
  if (variant.number === 6) {
    let symbolTable: Uint8Array | undefined;
    let values: Uint8Array | undefined;
    for (const detail of readProtoFields(variant.value)) {
      if (detail.number === 1) symbolTable = asBytes(detail, 'FullZip FSST symbol table');
      else if (detail.number === 2) values = asBytes(detail, 'FullZip FSST values encoding');
    }
    if (symbolTable === undefined || values === undefined) {
      throw new LanceError('CORRUPT_FILE', 'FullZip FSST encoding is incomplete');
    }
    parseFsstSymbolTable(symbolTable);
    const valuesVariant = encodingVariant(values, 'FullZip FSST values encoding');
    if (valuesVariant.number !== 2) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'FullZip FSST values must use Variable encoding');
    }
    validateFullZipVariableScalarEncoding(values, logicalType, depth + 1);
    return;
  }
  throw new LanceError('UNSUPPORTED_FEATURE', 'FullZip variable scalar values must use Variable, FSST, or General encoding');
}

export function fullZipVariableScalarLayout(
  bytes: Uint8Array,
  logicalType: string,
): FullZipPerValueScalarLayout | undefined {
  let bitsRep = 0n;
  let bitsDef = 0n;
  let bitsPerValue: bigint | undefined;
  let bitsPerOffset: bigint | undefined;
  let numItems: bigint | undefined;
  let numVisibleItems: bigint | undefined;
  let valueCompression: Uint8Array | undefined;
  const layers: bigint[] = [];
  for (const field of readProtoFields(bytes)) {
    if (field.number === 1) bitsRep = asInteger(field, 'full-zip repetition width');
    else if (field.number === 2) bitsDef = asInteger(field, 'full-zip definition width');
    else if (field.number === 3) bitsPerValue = asInteger(field, 'full-zip value width');
    else if (field.number === 4) bitsPerOffset = asInteger(field, 'full-zip offset width');
    else if (field.number === 5) numItems = asInteger(field, 'full-zip item count');
    else if (field.number === 6) numVisibleItems = asInteger(field, 'full-zip visible item count');
    else if (field.number === 7) valueCompression = asBytes(field, 'full-zip value encoding');
    else if (field.number === 8) layers.push(...(field.wireType === 2
      ? readPackedVarints(asBytes(field, 'full-zip structural layers'))
      : [asInteger(field, 'full-zip structural layer')]));
  }
  if (valueCompression === undefined) {
    throw new LanceError('CORRUPT_FILE', 'FullZip page has no value encoding');
  }
  const variant = encodingVariant(valueCompression, 'FullZip value encoding');
  if (!isVariableWidthType(logicalType) ||
      (variant.number !== 2 && variant.number !== 6 && variant.number !== 10)) return undefined;
  if (layers.some((layer) => layer < 1n || layer > 6n)) {
    throw new LanceError('CORRUPT_FILE', 'FullZip variable scalar page has invalid structural layers');
  }
  const typedLayers = layers.map((layer) => Number(layer) as LanceRepDefLayer);
  const maxDefinition = maxDefinitionLevel(typedLayers);
  const expectedDefinitionBits = maxDefinition === 0 ? 0 : Math.ceil(Math.log2(maxDefinition + 1));
  const maxRepetition = typedLayers.filter(isListRepDefLayer).length;
  const expectedRepetitionBits = maxRepetition === 0 ? 0 : Math.ceil(Math.log2(maxRepetition + 1));
  if (bitsRep !== BigInt(expectedRepetitionBits) || bitsDef !== BigInt(expectedDefinitionBits)) {
    throw new LanceError('CORRUPT_FILE', 'FullZip repetition or definition width does not match its structural layers');
  }
  if (bitsPerValue !== undefined || (bitsPerOffset !== 32n && bitsPerOffset !== 64n)) {
    throw new LanceError('CORRUPT_FILE', 'FullZip variable scalar pages require 32-bit or 64-bit offsets');
  }
  if (bitsPerOffset !== BigInt(variableOffsetBits(logicalType))) {
    throw new LanceError('CORRUPT_FILE', 'FullZip offset width does not match the field type');
  }
  if (numItems === undefined || numVisibleItems === undefined || numVisibleItems > numItems) {
    throw new LanceError('CORRUPT_FILE', 'FullZip variable scalar item counts are inconsistent');
  }
  validateFullZipVariableScalarEncoding(valueCompression, logicalType);
  return {
    bitsPerOffset: Number(bitsPerOffset) as 32 | 64,
    numItems,
    numVisibleItems,
    valueEncoding: valueCompression,
    repetitionBits: Number(bitsRep),
    definitionBits: Number(bitsDef),
    maxRepetition,
    maxVisibleDefinition: maxVisibleDefinitionLevel(typedLayers),
    nullable: typedLayers[0] === 3,
    layers: typedLayers,
  };
}

export function fullZipFlatScalarLayout(
  bytes: Uint8Array,
  logicalType: string,
): FullZipPerValueScalarLayout | undefined {
  if (isVariableWidthType(logicalType) || logicalType === 'null') return undefined;
  let bitsRep = 0n;
  let bitsDef = 0n;
  let bitsPerValue: bigint | undefined;
  let bitsPerOffset: bigint | undefined;
  let numItems: bigint | undefined;
  let numVisibleItems: bigint | undefined;
  let valueCompression: Uint8Array | undefined;
  const layers: bigint[] = [];
  for (const field of readProtoFields(bytes)) {
    if (field.number === 1) bitsRep = asInteger(field, 'full-zip repetition width');
    else if (field.number === 2) bitsDef = asInteger(field, 'full-zip definition width');
    else if (field.number === 3) bitsPerValue = asInteger(field, 'full-zip value width');
    else if (field.number === 4) bitsPerOffset = asInteger(field, 'full-zip offset width');
    else if (field.number === 5) numItems = asInteger(field, 'full-zip item count');
    else if (field.number === 6) numVisibleItems = asInteger(field, 'full-zip visible item count');
    else if (field.number === 7) valueCompression = asBytes(field, 'full-zip value encoding');
    else if (field.number === 8) layers.push(...(field.wireType === 2
      ? readPackedVarints(asBytes(field, 'full-zip structural layers'))
      : [asInteger(field, 'full-zip structural layer')]));
  }
  if (valueCompression === undefined) return undefined;
  const variant = encodingVariant(valueCompression, 'FullZip fixed value encoding');
  const fixedSizeList = logicalType.startsWith('fixed_size_list:');
  if (variant.number !== 1 && !(fixedSizeList && variant.number === 11)) return undefined;
  if (layers.some((layer) => layer < 1n || layer > 6n)) {
    throw new LanceError('CORRUPT_FILE', 'FullZip fixed scalar page has invalid structural layers');
  }
  const typedLayers = layers.map((layer) => Number(layer) as LanceRepDefLayer);
  const maxRepetition = typedLayers.filter(isListRepDefLayer).length;
  const maxDefinition = maxDefinitionLevel(typedLayers);
  if (maxRepetition === 0 && maxDefinition === 0) return undefined;
  const expectedRepetitionBits = maxRepetition === 0 ? 0 : Math.ceil(Math.log2(maxRepetition + 1));
  const expectedDefinitionBits = maxDefinition === 0 ? 0 : Math.ceil(Math.log2(maxDefinition + 1));
  const expectedValueBits = fixedSizeList
    ? fullZipPackedFixedSizeListLayout(
      { name: 'value', logicalType, nullable: typedLayers[0] === 3 }, valueCompression,
    ).rowBytes * 8
    : logicalType === 'bool' ? 8 : primitiveBitWidth(logicalType);
  if (bitsRep !== BigInt(expectedRepetitionBits) || bitsDef !== BigInt(expectedDefinitionBits)) {
    throw new LanceError('CORRUPT_FILE', 'FullZip fixed repetition or definition width does not match its structural layers');
  }
  if (bitsPerValue !== BigInt(expectedValueBits) || bitsPerOffset !== undefined) {
    throw new LanceError('CORRUPT_FILE', 'FullZip fixed value width does not match its field type');
  }
  if (numItems === undefined || numVisibleItems === undefined || numVisibleItems > numItems) {
    throw new LanceError('CORRUPT_FILE', 'FullZip fixed scalar item counts are inconsistent');
  }
  if (!fixedSizeList) flatCompression(variant.value, expectedValueBits);
  return {
    bitsPerOffset: 32,
    bitsPerValue: expectedValueBits,
    numItems,
    numVisibleItems,
    valueEncoding: valueCompression,
    repetitionBits: Number(bitsRep),
    definitionBits: Number(bitsDef),
    maxRepetition,
    maxVisibleDefinition: maxVisibleDefinitionLevel(typedLayers),
    nullable: typedLayers[0] === 3,
    layers: typedLayers,
  };
}
