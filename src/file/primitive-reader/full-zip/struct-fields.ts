import { appendValues } from '../../../append-values.js';
import { LanceError } from '../../../errors.js';
import { asBytes, asInteger, readPackedVarints, readProtoFields } from '../../../protobuf/wire.js';
import { concatBytes, encodeProtoBytes, encodeProtoUint } from '../../../protobuf/writer.js';
import { isVariableWidthType, primitiveBitWidth } from '../scalar.js';
import type { LancePackedStructField, LanceRepDefLayer } from '../types.js';
import {
  definitionLevelsForLayer, encodingVariant, flatCompression, isListRepDefLayer,
  maxVisibleDefinitionLevel,
} from '../page-layout.js';
import type { FullZipVariablePackedStructLayout, VariablePackedStructFieldEncoding } from './layout.js';
import { fixedSizeListShape } from '../fixed-size-list-shape.js';

function fixedPackedStructFieldEncoding(
  field: LancePackedStructField,
  depth: number,
): VariablePackedStructFieldEncoding {
  if (depth > 32 || isVariableWidthType(field.logicalType)) {
    throw new LanceError('UNSUPPORTED_FEATURE', `Fixed PackedStruct field ${field.name} is not fixed-width`);
  }
  if (field.logicalType === 'struct') {
    if (field.children === undefined || field.children.length === 0) {
      throw new LanceError('CORRUPT_FILE', `Fixed PackedStruct field ${field.name} has no children`);
    }
    const children = field.children.map((child) => fixedPackedStructFieldEncoding(child, depth + 1));
    const bits = children.reduce((sum, child) => sum + child.bits, 0);
    if (!Number.isSafeInteger(bits) || bits > 0xffff_ffff) {
      throw new LanceError('CORRUPT_FILE', 'Fixed PackedStruct row width exceeds uint32');
    }
    const valueEncoding = encodeProtoBytes(12, concatBytes([
      ...children.map((child) => encodeProtoUint(1, BigInt(child.bits))),
      encodeProtoBytes(2, encodeProtoBytes(1, encodeProtoUint(1, BigInt(bits)))),
    ]));
    return { kind: 'fixed', bits, valueEncoding, children };
  }
  if (field.logicalType.startsWith('fixed_size_list:')) {
    const { dimensions, itemType } = fixedSizeListShape(field.logicalType);
    if (isVariableWidthType(itemType)) {
      throw new LanceError('UNSUPPORTED_FEATURE', `Fixed PackedStruct field ${field.name} has variable-width items`);
    }
    const validity = field.fixedSizeListItemNullability ?? dimensions.map(() => true);
    if (validity.length !== dimensions.length) {
      throw new LanceError('CORRUPT_FILE', `Fixed PackedStruct field ${field.name} has invalid item nullability`);
    }
    let items = 1;
    let bytes = 0;
    for (const [index, dimension] of dimensions.entries()) {
      items *= dimension;
      if (validity[index]) bytes += Math.ceil(items / 8);
    }
    const leafBits = itemType === 'null' ? 0 : primitiveBitWidth(itemType);
    bytes += Math.ceil(items * leafBits / 8);
    const bits = bytes * 8;
    if (!Number.isSafeInteger(bits) || bits <= 0 || bits > 0xffff_ffff) {
      throw new LanceError('CORRUPT_FILE', `Fixed PackedStruct field ${field.name} has an invalid width`);
    }
    let valueEncoding = itemType === 'null'
      ? encodeProtoBytes(3, new Uint8Array(0))
      : encodeProtoBytes(1, encodeProtoUint(1, BigInt(leafBits)));
    for (let index = dimensions.length - 1; index >= 0; index -= 1) {
      valueEncoding = encodeProtoBytes(11, concatBytes([
        encodeProtoUint(1, BigInt(dimensions[index]!)),
        encodeProtoBytes(2, valueEncoding),
        ...(validity[index] ? [encodeProtoUint(3, 1n)] : []),
      ]));
    }
    return { kind: 'fixed', bits, valueEncoding };
  }
  const bits = field.logicalType === 'bool' ? 8 : primitiveBitWidth(field.logicalType);
  return { kind: 'fixed', bits, valueEncoding: encodeProtoBytes(1, encodeProtoUint(1, BigInt(bits))) };
}

function parseFullZipFixedPackedStructFields(
  bytes: Uint8Array,
  fields: readonly LancePackedStructField[],
  depth: number,
): readonly VariablePackedStructFieldEncoding[] {
  const variant = encodingVariant(bytes, 'fixed PackedStruct encoding');
  if (variant.number !== 12) throw new LanceError('CORRUPT_FILE', 'Expected fixed PackedStruct encoding');
  const widths: bigint[] = [];
  let values: Uint8Array | undefined;
  for (const detail of readProtoFields(variant.value)) {
    if (detail.number === 1) {
      if (detail.wireType === 0) widths.push(asInteger(detail, 'PackedStruct field width'));
      else if (detail.wireType === 2) appendValues(widths, readPackedVarints(asBytes(detail, 'PackedStruct field widths')));
      else throw new LanceError('CORRUPT_FILE', 'PackedStruct field width has an invalid wire type');
    } else if (detail.number === 2) values = asBytes(detail, 'PackedStruct values');
  }
  if (values === undefined || widths.length !== fields.length || widths.length === 0 ||
      widths.some((width) => width <= 0n || width > 0xffff_ffffn || width % 8n !== 0n)) {
    throw new LanceError('CORRUPT_FILE', 'PackedStruct fixed field widths are invalid');
  }
  const total = widths.reduce((sum, width) => sum + width, 0n);
  const flat = encodingVariant(values, 'PackedStruct values');
  if (total > 0xffff_ffffn || flat.number !== 1 || flatCompression(flat.value, Number(total)) !== undefined) {
    throw new LanceError('CORRUPT_FILE', 'PackedStruct values must use matching uncompressed Flat encoding');
  }
  return fields.map((field, index) => {
    const descriptor = fixedPackedStructFieldEncoding(field, depth + 1);
    if (BigInt(descriptor.bits) !== widths[index]) {
      throw new LanceError('CORRUPT_FILE', `PackedStruct width does not match field ${field.name}`);
    }
    return descriptor;
  });
}

function parseFullZipVariablePackedStructFields(
  bytes: Uint8Array,
  schemaFields: readonly LancePackedStructField[],
  depth = 0,
): readonly VariablePackedStructFieldEncoding[] {
  if (depth > 32) {
    throw new LanceError('CORRUPT_FILE', 'VariablePackedStruct encoding is too deeply nested');
  }
  const variant = encodingVariant(bytes, 'VariablePackedStruct field encoding');
  if (variant.number !== 13) {
    throw new LanceError('CORRUPT_FILE', 'Packed Struct child must use VariablePackedStruct encoding');
  }
  const fields: VariablePackedStructFieldEncoding[] = [];
  for (const field of readProtoFields(variant.value)) {
    if (field.number !== 1) continue;
    let valueEncoding: Uint8Array | undefined;
    let bitsPerValue: bigint | undefined;
    let bitsPerLength: bigint | undefined;
    for (const detail of readProtoFields(asBytes(field, 'VariablePackedStruct field encoding'))) {
      if (detail.number === 1) valueEncoding = asBytes(detail, 'packed field value encoding');
      else if (detail.number === 2) bitsPerValue = asInteger(detail, 'packed field value width');
      else if (detail.number === 3) bitsPerLength = asInteger(detail, 'packed field length width');
    }
    if (valueEncoding === undefined || (bitsPerValue === undefined) === (bitsPerLength === undefined)) {
      throw new LanceError('CORRUPT_FILE', 'VariablePackedStruct field layout is incomplete');
    }
    const bits = bitsPerValue ?? bitsPerLength!;
    if (bits <= 0n || bits > BigInt(Number.MAX_SAFE_INTEGER) || bits % 8n !== 0n ||
        (bitsPerLength !== undefined && bits !== 32n && bits !== 64n)) {
      throw new LanceError('CORRUPT_FILE', 'VariablePackedStruct field width is invalid');
    }
    fields.push({
      kind: bitsPerValue === undefined ? 'variable' : 'fixed',
      bits: Number(bits),
      valueEncoding,
    });
  }
  if (fields.length === 0 || fields.length !== schemaFields.length) {
    throw new LanceError('CORRUPT_FILE', 'VariablePackedStruct field count does not match the schema');
  }
  for (let index = 0; index < schemaFields.length; index += 1) {
    const field = schemaFields[index]!;
    const encoding = fields[index]!;
    if (field.logicalType !== 'struct') continue;
    const nestedVariant = encodingVariant(encoding.valueEncoding, 'nested PackedStruct encoding');
    if (field.children === undefined || field.children.length === 0 ||
        (nestedVariant.number !== 13 && (nestedVariant.number !== 12 || encoding.kind !== 'fixed'))) {
      throw new LanceError('UNSUPPORTED_FEATURE', `Nested PackedStruct field ${field.name} requires VariablePackedStruct encoding`);
    }
    const children = nestedVariant.number === 12
      ? parseFullZipFixedPackedStructFields(encoding.valueEncoding, field.children, depth + 1)
      : parseFullZipVariablePackedStructFields(encoding.valueEncoding, field.children, depth + 1);
    if (encoding.kind === 'fixed' && (children.some((child) => child.kind !== 'fixed') ||
        children.reduce((sum, child) => sum + child.bits, 0) !== encoding.bits)) {
      throw new LanceError('CORRUPT_FILE', `Nested PackedStruct width does not match field ${field.name}`);
    }
    fields[index] = {
      ...encoding,
      children,
    };
  }
  return fields;
}

export function fullZipVariablePackedStructLayout(
  bytes: Uint8Array,
  schemaFields: readonly LancePackedStructField[],
  expectedStructuralLayers?: readonly LanceRepDefLayer[],
): FullZipVariablePackedStructLayout {
  let bitsRep = 0n;
  let bitsDef = 0n;
  let bitsPerOffset: bigint | undefined;
  let numItems: bigint | undefined;
  let numVisibleItems: bigint | undefined;
  let valueCompression: Uint8Array | undefined;
  const layers: bigint[] = [];
  for (const field of readProtoFields(bytes)) {
    if (field.number === 1) bitsRep = asInteger(field, 'full-zip repetition width');
    else if (field.number === 2) bitsDef = asInteger(field, 'full-zip definition width');
    else if (field.number === 4) bitsPerOffset = asInteger(field, 'full-zip offset width');
    else if (field.number === 5) numItems = asInteger(field, 'full-zip item count');
    else if (field.number === 6) numVisibleItems = asInteger(field, 'full-zip visible item count');
    else if (field.number === 7) valueCompression = asBytes(field, 'full-zip value encoding');
    else if (field.number === 8) layers.push(...(field.wireType === 2
      ? readPackedVarints(asBytes(field, 'full-zip structural layers'))
      : [asInteger(field, 'full-zip structural layer')]));
  }
  if (layers.length === 0 || layers.some((layer) => layer < 1n || layer > 6n)) {
    throw new LanceError('CORRUPT_FILE', 'PackedStruct FullZip page has invalid structural layers');
  }
  if (expectedStructuralLayers !== undefined) {
    if (layers.length !== expectedStructuralLayers.length || layers.some((layer, index) => {
      const expected = expectedStructuralLayers[index]!;
      if (isListRepDefLayer(expected)) {
        const actualNullableList = layer === 4n || layer === 6n;
        const schemaNullableList = expected === 4 || expected === 6;
        // A null Struct can mask a required List in a FullZip page.
        const hasNullableStructAncestor = expectedStructuralLayers.slice(index + 1).includes(3);
        return !isListRepDefLayer(layer) || (!schemaNullableList && actualNullableList && !hasNullableStructAncestor);
      }
      const actualNullableValue = layer === 3n;
      return (layer !== 1n && layer !== 3n) || (expected === 1 && actualNullableValue);
    })) {
      throw new LanceError('CORRUPT_FILE', 'PackedStruct FullZip structural layers do not match the schema path');
    }
  }
  const maxRepetition = layers.filter(isListRepDefLayer).length;
  const expectedRepetitionBits = maxRepetition === 0 ? 0 : Math.ceil(Math.log2(maxRepetition + 1));
  if (bitsRep !== BigInt(expectedRepetitionBits)) {
    throw new LanceError('CORRUPT_FILE', 'PackedStruct FullZip repetition width does not match its structural layers');
  }
  let maxDefinition = 0;
  for (const layer of layers) {
    const levelWidth = definitionLevelsForLayer(Number(layer) as LanceRepDefLayer);
    maxDefinition += levelWidth;
  }
  const maxVisibleDefinition = maxVisibleDefinitionLevel(layers.map((layer) => Number(layer) as LanceRepDefLayer));
  const expectedDefinitionBits = maxDefinition === 0 ? 0 : Math.ceil(Math.log2(maxDefinition + 1));
  if (bitsDef !== BigInt(expectedDefinitionBits)) {
    throw new LanceError('CORRUPT_FILE', 'PackedStruct FullZip definition width does not match its row layer');
  }
  if (numItems === undefined || numVisibleItems === undefined || numVisibleItems > numItems ||
      valueCompression === undefined) {
    throw new LanceError('CORRUPT_FILE', 'PackedStruct FullZip value layout is incomplete');
  }
  if (bitsPerOffset !== 32n && bitsPerOffset !== 64n) {
    throw new LanceError('CORRUPT_FILE', 'PackedStruct FullZip rows require 32-bit or 64-bit lengths');
  }
  const fields = parseFullZipVariablePackedStructFields(valueCompression, schemaFields);
  return {
    bitsPerOffset: Number(bitsPerOffset) as 32 | 64,
    numItems,
    numVisibleItems,
    repetitionBits: Number(bitsRep),
    definitionBits: Number(bitsDef),
    maxRepetition,
    maxVisibleDefinition,
    layers: layers.map((layer) => Number(layer) as LanceRepDefLayer),
    fields,
  };
}
