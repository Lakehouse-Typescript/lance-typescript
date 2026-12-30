import { LanceError } from '../../../errors.js';
import type { FsstEncoder } from '../../fsst.js';
import { concatBytes, encodeProtoBytes, encodeProtoUint } from '../../../protobuf/writer.js';
import type { LanceFieldDescriptor } from '../../descriptor.js';
import { compressLanceBuffer, type LanceCompressionEncoders } from '../../compression.js';
import { fixedSizeListItemNullability } from '../../fixed-size-list.js';
import {
  isVariableWidthType, primitiveBitWidth, primitiveByteWidth, variableOffsetBits,
  type LancePrimitiveValue,
} from '../../primitive-reader.js';
import { fsstCompressiveEncoding } from '../page-layout.js';
import type { LancePrimitiveColumnValue } from '../types.js';
import { fixedSizeListShape, fixedSizeListType, isNullType, isStructRecord } from '../fields.js';
import { encodeScalar, encodeVariableScalar } from '../scalar.js';
import {
  normalizeStableFixedSizeListValues, stableFixedSizeListCompression,
} from '../fixed-size-list.js';
import type { PlanarGeneralCompressionSettings } from '../planar/options.js';
import { encodePackedLength } from '../planar/struct-fields.js';
import { planarGeneralCompressionEncoding } from '../tensor/compression.js';

export type FullZipPackedStructCompression =
  | { readonly kind: 'fsst'; readonly encoder: FsstEncoder }
  | { readonly kind: 'general'; readonly settings: PlanarGeneralCompressionSettings };

export interface FullZipPackedStructFieldWrite {
  readonly field: LanceFieldDescriptor;
  readonly kind: 'fixed' | 'variable';
  readonly bits: number;
  readonly valueEncoding: Uint8Array;
  readonly compression?: FullZipPackedStructCompression;
  readonly children?: readonly FullZipPackedStructFieldWrite[];
  readonly fixedSizeList?: {
    readonly dimensions: readonly number[];
    readonly itemType: string;
    readonly hasValidityByLayer: readonly boolean[];
    readonly rowBytes: number;
  };
}

export function packedStructFullZipFieldDescriptor(field: FullZipPackedStructFieldWrite): Uint8Array {
  return encodeProtoBytes(1, concatBytes([
    encodeProtoBytes(1, field.valueEncoding),
    encodeProtoUint(field.kind === 'fixed' ? 2 : 3, BigInt(field.bits)),
  ]));
}

function fullZipPackedStructFixedSizeListWrite(
  field: LanceFieldDescriptor,
  generalCompression?: PlanarGeneralCompressionSettings,
): FullZipPackedStructFieldWrite {
  const { dimensions, itemType } = fixedSizeListShape(field.logicalType);
  if (isVariableWidthType(itemType)) {
    throw new LanceError(
      'UNSUPPORTED_FEATURE',
      'Packed Struct FixedSizeList children require fixed-width primitive items',
    );
  }
  const hasValidityByLayer = fixedSizeListItemNullability(
    field.logicalType,
    field.metadata,
    'INVALID_ARGUMENT',
  );
  // Native FullZip readers require byte-aligned values when unzipping validity.
  if (itemType === 'bool' && hasValidityByLayer.some(Boolean)) {
    throw new LanceError(
      'UNSUPPORTED_FEATURE',
      'Packed Struct FullZip Boolean tensors require non-nullable items',
    );
  }
  let itemCount = 1;
  let validityBytes = 0;
  for (let layer = 0; layer < dimensions.length; layer += 1) {
    itemCount *= dimensions[layer]!;
    if (!Number.isSafeInteger(itemCount)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Packed Struct FixedSizeList exceeds the runtime size limit');
    }
    if (hasValidityByLayer[layer]) validityBytes += Math.ceil(itemCount / 8);
  }
  if (itemType === 'bool' && itemCount % 8 !== 0) {
    throw new LanceError(
      'UNSUPPORTED_FEATURE',
      'Packed Struct FullZip boolean FixedSizeList dimensions must be byte aligned',
    );
  }
  const valueBytes = itemType === 'bool'
    ? itemCount / 8
    : isNullType(itemType) ? 0 : itemCount * primitiveByteWidth(itemType);
  const rowBytes = validityBytes + valueBytes;
  const bits = rowBytes * 8;
  if (!Number.isSafeInteger(bits) || bits <= 0 || bits > 0xffff_ffff) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Packed Struct FixedSizeList row width is outside the stable format range');
  }
  const leafEncoding = isNullType(itemType)
    ? encodeProtoBytes(3, new Uint8Array(0))
    : encodeProtoBytes(1, encodeProtoUint(1, BigInt(primitiveBitWidth(itemType))));
  const fixedSizeListEncoding = stableFixedSizeListCompression(dimensions, hasValidityByLayer, leafEncoding);
  return {
    field,
    kind: generalCompression === undefined ? 'fixed' : 'variable',
    bits: generalCompression === undefined ? bits : 32,
    valueEncoding: generalCompression === undefined
      ? fixedSizeListEncoding
      : planarGeneralCompressionEncoding(generalCompression.scheme, fixedSizeListEncoding),
    ...(generalCompression === undefined
      ? {}
      : { compression: { kind: 'general' as const, settings: generalCompression } }),
    fixedSizeList: { dimensions, itemType, hasValidityByLayer, rowBytes },
  };
}

export function fullZipPackedStructFieldWrite(
  field: LanceFieldDescriptor,
  childrenByParent: ReadonlyMap<number, readonly LanceFieldDescriptor[]>,
  depth = 0,
  compressionByField: ReadonlyMap<number, FullZipPackedStructCompression> = new Map(),
): FullZipPackedStructFieldWrite {
  if (depth > 32) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Packed Struct nesting exceeds the supported depth');
  }
  if (field.kind === 'parent' && field.logicalType === 'struct') {
    const children = (childrenByParent.get(field.id) ?? []).map((child) =>
      fullZipPackedStructFieldWrite(child, childrenByParent, depth + 1, compressionByField));
    if (children.length === 0) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Packed Struct writing requires at least one child field');
    }
    const hasVariableChildren = children.some((child) => child.kind === 'variable');
    const fixedBits = children.reduce((total, child) => total + (child.kind === 'fixed' ? child.bits : 0), 0);
    if (!Number.isSafeInteger(fixedBits) || fixedBits > 0xffff_ffff || fixedBits % 8 !== 0) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Packed Struct fixed row width must fit a byte-aligned uint32');
    }
    return {
      field,
      kind: hasVariableChildren ? 'variable' : 'fixed',
      bits: hasVariableChildren ? 32 : fixedBits,
      valueEncoding: hasVariableChildren
        ? encodeProtoBytes(13, concatBytes(children.map(packedStructFullZipFieldDescriptor)))
        : encodeProtoBytes(12, concatBytes([
          ...children.map((child) => encodeProtoUint(1, BigInt(child.bits))),
          encodeProtoBytes(2, encodeProtoBytes(1, encodeProtoUint(1, BigInt(fixedBits)))),
        ])),
      children,
    };
  }
  if (field.kind === 'leaf' && fixedSizeListType(field.logicalType) !== undefined) {
    const compression = compressionByField.get(field.id);
    if (compression?.kind === 'fsst') {
      throw new LanceError('INTERNAL_ERROR', 'FSST cannot encode a PackedStruct FixedSizeList child');
    }
    return fullZipPackedStructFixedSizeListWrite(field, compression?.settings);
  }
  if (field.kind !== 'leaf') {
    throw new LanceError('UNSUPPORTED_FEATURE', `Packed Struct child ${field.id} must be a primitive or Struct`);
  }
  const variable = isVariableWidthType(field.logicalType);
  const bits = variable
    ? variableOffsetBits(field.logicalType)
    : field.logicalType === 'bool' ? 8 : primitiveBitWidth(field.logicalType);
  const valueEncoding = variable
    ? encodeProtoBytes(2, encodeProtoBytes(1, encodeProtoBytes(1, encodeProtoUint(1, BigInt(bits)))))
    : encodeProtoBytes(1, encodeProtoUint(1, BigInt(bits)));
  const compression = variable ? compressionByField.get(field.id) : undefined;
  const compressedEncoding = compression?.kind === 'fsst'
    ? fsstCompressiveEncoding(compression.encoder, valueEncoding)
    : compression?.kind === 'general'
      ? planarGeneralCompressionEncoding(compression.settings.scheme, valueEncoding)
      : valueEncoding;
  return {
    field,
    kind: variable ? 'variable' : 'fixed',
    bits,
    valueEncoding: compressedEncoding,
    ...(compression === undefined ? {} : { compression }),
  };
}

function encodeFullZipPackedFixedSizeListValue(
  field: LanceFieldDescriptor,
  value: unknown,
  layout: NonNullable<FullZipPackedStructFieldWrite['fixedSizeList']>,
): Uint8Array {
  if (!Array.isArray(value)) {
    throw new LanceError('INVALID_ARGUMENT', 'Packed Struct FixedSizeList child must be an array');
  }
  const normalized = normalizeStableFixedSizeListValues(
    [value as LancePrimitiveColumnValue],
    field,
    layout.dimensions,
    layout.itemType,
  );
  const encoded = new Uint8Array(layout.rowBytes);
  let offset = 0;
  for (let layer = 0; layer < layout.dimensions.length; layer += 1) {
    if (!layout.hasValidityByLayer[layer]) continue;
    const validity = normalized.validityByLayer[layer]!;
    encoded.set(validity, offset);
    offset += validity.byteLength;
  }
  if (!isNullType(layout.itemType)) {
    if (layout.itemType === 'bool') {
      for (let index = 0; index < normalized.values.length; index += 1) {
        if (normalized.values[index] === true) {
          encoded[offset + Math.floor(index / 8)]! |= 1 << (index % 8);
        }
      }
    } else {
      const width = primitiveByteWidth(layout.itemType);
      for (let index = 0; index < normalized.values.length; index += 1) {
        const item = normalized.values[index]!;
        if (item !== null) encoded.set(encodeScalar(item, layout.itemType), offset + index * width);
      }
    }
  }
  const valueBytes = layout.itemType === 'bool'
    ? Math.ceil(normalized.values.length / 8)
    : isNullType(layout.itemType) ? 0 : normalized.values.length * primitiveByteWidth(layout.itemType);
  if (offset + valueBytes !== encoded.byteLength) {
    throw new LanceError('INTERNAL_ERROR', 'Packed Struct FixedSizeList row has an inconsistent byte width');
  }
  return encoded;
}

export function encodeFullZipPackedStructRow(
  fields: readonly FullZipPackedStructFieldWrite[],
  row: Readonly<Record<string, unknown>>,
  depth = 0,
  compressionEncoders?: LanceCompressionEncoders,
  compressionValuesByField?: Map<number, Uint8Array[]>,
): Uint8Array {
  if (depth > 32) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Packed Struct nesting exceeds the supported depth');
  }
  const parts: Uint8Array[] = [];
  for (const descriptor of fields) {
    const field = descriptor.field;
    if (!Object.prototype.hasOwnProperty.call(row, field.name) || row[field.name] === undefined) {
      throw new LanceError('INVALID_ARGUMENT', `Packed Struct field ${field.parentId} row is missing child ${field.name}`);
    }
    const value = row[field.name];
    if (value === null) {
      throw new LanceError('INVALID_ARGUMENT', `Packed Struct child ${field.name} must be non-null`);
    }
    let encoded: Uint8Array;
    if (field.kind === 'parent' && field.logicalType === 'struct') {
      if (!isStructRecord(value) || descriptor.children === undefined) {
        throw new LanceError('INVALID_ARGUMENT', `Packed Struct child ${field.name} must be a non-null Struct`);
      }
      encoded = encodeFullZipPackedStructRow(
        descriptor.children,
        value,
        depth + 1,
        compressionEncoders,
        compressionValuesByField,
      );
    } else if (descriptor.fixedSizeList !== undefined) {
      encoded = encodeFullZipPackedFixedSizeListValue(field, value, descriptor.fixedSizeList);
      if (compressionValuesByField !== undefined) {
        const values = compressionValuesByField.get(field.id) ?? [];
        values.push(encoded);
        compressionValuesByField.set(field.id, values);
      }
      if (descriptor.compression?.kind === 'general') {
        encoded = compressLanceBuffer(
          compressionEncoders,
          descriptor.compression.settings.scheme,
          encoded,
          descriptor.compression.settings.level,
        );
      }
    } else if (field.kind === 'leaf') {
      if (typeof value !== 'string' && typeof value !== 'number' && typeof value !== 'bigint' &&
          typeof value !== 'boolean' && !(value instanceof Uint8Array)) {
        throw new LanceError('INVALID_ARGUMENT', `Packed Struct child ${field.name} must be a primitive value`);
      }
      encoded = isVariableWidthType(field.logicalType)
        ? encodeVariableScalar(value as LancePrimitiveValue, field.logicalType)
        : encodeScalar(value as LancePrimitiveValue, field.logicalType);
      if (isVariableWidthType(field.logicalType)) {
        if (compressionValuesByField !== undefined) {
          const values = compressionValuesByField.get(field.id) ?? [];
          values.push(encoded);
          compressionValuesByField.set(field.id, values);
        }
        if (descriptor.compression?.kind === 'fsst') {
          encoded = descriptor.compression.encoder.encode(encoded);
        } else if (descriptor.compression?.kind === 'general') {
          encoded = compressLanceBuffer(
            compressionEncoders,
            descriptor.compression.settings.scheme,
            encoded,
            descriptor.compression.settings.level,
          );
        }
      }
    } else {
      throw new LanceError('UNSUPPORTED_FEATURE', `Packed Struct child ${field.id} must be a primitive, FixedSizeList, or Struct`);
    }

    if (descriptor.kind === 'fixed') {
      if (encoded.byteLength * 8 !== descriptor.bits) {
        throw new LanceError('INTERNAL_ERROR', `Packed Struct fixed field ${field.id} has an inconsistent value width`);
      }
      parts.push(encoded);
    } else {
      parts.push(encodePackedLength(encoded.byteLength, descriptor.bits), encoded);
    }
  }
  return concatBytes(parts);
}
