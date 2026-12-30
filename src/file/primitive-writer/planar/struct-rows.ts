import { LanceError } from '../../../errors.js';
import { createFsstEncoder } from '../../fsst.js';
import { concatBytes, encodeProtoBytes, encodeProtoUint } from '../../../protobuf/writer.js';
import type { LanceFieldDescriptor } from '../../descriptor.js';
import { compressLanceBuffer, type LanceCompressionEncoders } from '../../compression.js';
import { fixedSizeListItemNullability } from '../../fixed-size-list.js';
import {
  isVariableWidthType, primitiveBitWidth, variableOffsetBits, type LancePrimitiveValue,
} from '../../primitive-reader.js';
import { fsstCompressiveEncoding } from '../page-layout.js';
import type { LancePrimitiveColumnValue } from '../types.js';
import { fixedSizeListShape, fixedSizeListType, isNullType, isStructRecord } from '../fields.js';
import { encodeScalar, encodeVariableScalar } from '../scalar.js';
import { normalizeStableFixedSizeListValues } from '../fixed-size-list.js';
import type { PlanarGeneralCompressionSettings } from './options.js';
import {
  type PlanarPackedStructFieldWrite, type PlanarPackedStructRowWrite, encodePackedLength,
  packedStructFieldDescriptor, packedStructGeneralInnerEncoding,
  packedStructGeneralLengthBits, planarPackedStructFixedSizeListCodecCandidates,
  planarPackedStructFixedSizeListRowBytes,
} from './struct-fields.js';
import { encodePlanarFixedSizeListCompression } from '../tensor/shape.js';
import { planarGeneralCompressionEncoding } from '../tensor/compression.js';

export function makePlanarPackedStructRows(
  owner: LanceFieldDescriptor,
  fields: readonly LanceFieldDescriptor[],
  rows: readonly LancePrimitiveColumnValue[],
  childrenByParent: ReadonlyMap<number, readonly LanceFieldDescriptor[]>,
  enableFsst = false,
  generalCompressionByField: ReadonlyMap<number, PlanarGeneralCompressionSettings> = new Map(),
  fixedSizeListCodecByField: ReadonlyMap<number, string> = new Map(),
  compressionEncoders?: LanceCompressionEncoders,
  generalValuesCache: Map<string, readonly Uint8Array[]> = new Map(),
): PlanarPackedStructRowWrite {
  const fieldWrites = fields.map((field): PlanarPackedStructFieldWrite => {
    const fieldValues: LancePrimitiveColumnValue[] = [];
    for (const [rowIndex, row] of rows.entries()) {
      if (row === null || !isStructRecord(row)) {
        throw new LanceError('INVALID_ARGUMENT', `Packed Struct field ${owner.id} rows must be non-null records`);
      }
      if (!Object.prototype.hasOwnProperty.call(row, field.name)) {
        throw new LanceError('INVALID_ARGUMENT', `Packed Struct field ${owner.id} row ${rowIndex} is missing child ${field.name}`);
      }
      fieldValues.push(row[field.name] as LancePrimitiveColumnValue);
    }
    const generalCompression = generalCompressionByField.get(field.id);

    if (field.kind === 'parent' && field.logicalType === 'struct') {
      if (field.nullable) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Nested Packed Struct fields must be non-nullable');
      }
      const nestedRows = fieldValues.map((value, rowIndex) => {
        if (value === null || !isStructRecord(value)) {
          throw new LanceError('INVALID_ARGUMENT', `Packed Struct child ${field.id} row ${rowIndex} must be a non-null Struct`);
        }
        return value as LancePrimitiveColumnValue;
      });
      const nestedFields = childrenByParent.get(field.id) ?? [];
      const nested = makePlanarPackedStructRows(
        field,
        nestedFields,
        nestedRows,
        childrenByParent,
        enableFsst,
        generalCompressionByField,
        fixedSizeListCodecByField,
        compressionEncoders,
        generalValuesCache,
      );
      return {
        field,
        values: nested.rows,
        kind: 'variable',
        bits: 32,
        encoding: encodeProtoBytes(13, concatBytes(nested.fields.map(packedStructFieldDescriptor))),
        children: nested.fields,
      };
    }

    if (field.kind === 'leaf' && fixedSizeListType(field.logicalType) !== undefined) {
      const { dimensions, itemType } = fixedSizeListShape(field.logicalType);
      const itemNullability = fixedSizeListItemNullability(
        field.logicalType,
        field.metadata,
        'INVALID_ARGUMENT',
      );
      const scalarBits = isNullType(itemType) ? 0 : itemType === 'bool' ? 8 : primitiveBitWidth(itemType);
      const flatLeaf = isNullType(itemType)
        ? encodeProtoBytes(3, new Uint8Array(0))
        : encodeProtoBytes(1, encodeProtoUint(1, BigInt(scalarBits)));
      const generalInner = encodePlanarFixedSizeListCompression(
        dimensions,
        scalarBits,
        flatLeaf,
        itemNullability,
      );
      if (fieldValues.length === 0) {
        if (generalCompression !== undefined) {
          return {
            field,
            values: [],
            kind: 'variable',
            bits: 32,
            encoding: planarGeneralCompressionEncoding(generalCompression.scheme, generalInner),
          fixedSizeListCodecs: ['flat'],
          };
        }
        return {
          field,
          values: [],
          kind: 'fixed',
          bits: planarPackedStructFixedSizeListRowBytes(dimensions, itemType, itemNullability) * 8,
          encoding: generalInner,
        fixedSizeListCodecs: ['flat'],
        };
      }

      const normalized = normalizeStableFixedSizeListValues(
        fieldValues,
        field,
        dimensions,
        itemType,
      );
      const validityLayers = normalized.hasValidityByLayer;
      const candidates = planarPackedStructFixedSizeListCodecCandidates(
        field,
        dimensions,
        itemType,
        normalized,
        validityLayers,
      );
      const codecNames = candidates.map((candidate) => candidate.name);
      const selectedCodecName = fixedSizeListCodecByField.get(field.id) ?? 'flat';
      const selectedCodec = candidates.find((candidate) => candidate.name === selectedCodecName) ?? candidates[0]!;
      if (generalCompression !== undefined) {
        const cacheKey = `${field.id}:${selectedCodec.name}:${generalCompression.scheme}:${generalCompression.level ?? ''}`;
        let compressedValues = generalValuesCache.get(cacheKey);
        if (compressedValues === undefined) {
          compressedValues = selectedCodec.values.map((value) => compressLanceBuffer(
            compressionEncoders,
            generalCompression.scheme,
            value,
            generalCompression.level,
          ));
          generalValuesCache.set(cacheKey, compressedValues);
        }
        return {
          field,
          values: compressedValues,
          kind: 'variable',
          bits: 32,
          encoding: planarGeneralCompressionEncoding(generalCompression.scheme, selectedCodec.encoding),
          fixedSizeListCodecs: codecNames,
        };
      }
      return {
        field,
        values: selectedCodec.values,
        kind: selectedCodec.kind,
        bits: selectedCodec.bits,
        encoding: selectedCodec.encoding,
        fixedSizeListCodecs: codecNames,
      };
    }

    if (field.kind !== 'leaf') {
      throw new LanceError('UNSUPPORTED_FEATURE', `Packed Struct child ${field.id} must be a leaf or Struct`);
    }
    const variableWidth = isVariableWidthType(field.logicalType);
    if (fieldValues.length === 0) {
      if (generalCompression !== undefined) {
        return {
          field,
          values: [],
          kind: 'variable',
          bits: packedStructGeneralLengthBits(field),
          encoding: planarGeneralCompressionEncoding(
            generalCompression.scheme,
            packedStructGeneralInnerEncoding(field),
          ),
        };
      }
      if (variableWidth) {
        const bits = variableOffsetBits(field.logicalType);
        return {
          field,
          values: [],
          kind: 'variable',
          bits,
          encoding: encodeProtoBytes(2, encodeProtoBytes(1, encodeProtoBytes(1, encodeProtoUint(1, BigInt(bits))))),
        };
      }
      const bits = field.logicalType === 'bool' ? 8 : primitiveBitWidth(field.logicalType);
      return {
        field,
        values: [],
        kind: 'fixed',
        bits,
        encoding: encodeProtoBytes(1, encodeProtoUint(1, BigInt(bits))),
      };
    }
    const values: Uint8Array[] = [];
    let totalValueBytes = 0n;
    const maximumValueBytes = variableWidth
      ? variableOffsetBits(field.logicalType) === 32
        ? 0x7fff_ffffn
        : 0x7fff_ffff_ffff_ffffn
      : undefined;
    for (const [rowIndex, value] of fieldValues.entries()) {
      if (value === null || value === undefined ||
          (typeof value !== 'string' && typeof value !== 'number' && typeof value !== 'bigint' &&
            typeof value !== 'boolean' && !(value instanceof Uint8Array))) {
        throw new LanceError('INVALID_ARGUMENT', `Packed Struct child ${field.id} row ${rowIndex} must be a non-null primitive value`);
      }
      const encoded = variableWidth
        ? encodeVariableScalar(value as LancePrimitiveValue, field.logicalType)
        : encodeScalar(value as LancePrimitiveValue, field.logicalType);
      totalValueBytes += BigInt(encoded.byteLength);
      if (maximumValueBytes !== undefined && totalValueBytes > maximumValueBytes) {
        throw new LanceError('UNSUPPORTED_FEATURE', `Packed Struct child ${field.id} values exceed the Arrow offset limit`);
      }
      values.push(encoded);
    }

    if (generalCompression !== undefined) {
      const cacheKey = `${field.id}:${generalCompression.scheme}:${generalCompression.level ?? ''}`;
      let compressedValues = generalValuesCache.get(cacheKey);
      if (compressedValues === undefined) {
        compressedValues = values.map((value) => compressLanceBuffer(
          compressionEncoders,
          generalCompression.scheme,
          value,
          generalCompression.level,
        ));
        generalValuesCache.set(cacheKey, compressedValues);
      }
      return {
        field,
        values: compressedValues,
        kind: 'variable',
        bits: packedStructGeneralLengthBits(field),
        encoding: planarGeneralCompressionEncoding(
          generalCompression.scheme,
          packedStructGeneralInnerEncoding(field),
        ),
      };
    }

    if (variableWidth) {
      if (enableFsst) {
        const fsst = createFsstEncoder(values);
        if (fsst !== undefined) {
          const fsstValues = values.map((value) => fsst.encode(value));
          const fsstValueBytes = fsstValues.reduce((total, value) => total + BigInt(value.byteLength), 0n);
          const variableEncoding = encodeProtoBytes(
            2,
            encodeProtoBytes(1, encodeProtoBytes(1, encodeProtoUint(1, BigInt(variableOffsetBits(field.logicalType))))),
          );
          const fsstEncoding = fsstCompressiveEncoding(fsst, variableEncoding);
          if (fsstValueBytes + BigInt(fsstEncoding.byteLength) < totalValueBytes + BigInt(variableEncoding.byteLength)) {
            return {
              field,
              values: fsstValues,
              kind: 'variable',
              bits: variableOffsetBits(field.logicalType),
              encoding: fsstEncoding,
            };
          }
        }
      }

      const offsets = encodeProtoBytes(1, encodeProtoUint(1, BigInt(variableOffsetBits(field.logicalType))));
      return {
        field,
        values,
        kind: 'variable',
        bits: variableOffsetBits(field.logicalType),
        encoding: encodeProtoBytes(2, encodeProtoBytes(1, offsets)),
      };
    }

    const bits = field.logicalType === 'bool' ? 8 : primitiveBitWidth(field.logicalType);
    return {
      field,
      values,
      kind: 'fixed',
      bits,
      encoding: encodeProtoBytes(1, encodeProtoUint(1, BigInt(bits))),
    };
  });

  const fixedBitsPerValue = fieldWrites.reduce((total, field) => total + (field.kind === 'fixed' ? field.bits : 0), 0);
  if (!Number.isSafeInteger(fixedBitsPerValue) || fixedBitsPerValue > 0xffff_ffff || fixedBitsPerValue % 8 !== 0) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Packed Struct fixed row width must fit a byte-aligned uint32');
  }
  const hasVariableLengthFields = fieldWrites.some((field) => field.kind === 'variable');
  const encodedRows = rows.map((_, rowIndex) => {
    const parts: Uint8Array[] = [];
    for (const field of fieldWrites) {
      const value = field.values[rowIndex]!;
      if (field.kind === 'fixed') {
        if (field.bits === 0) continue;
        if (value.byteLength * 8 !== field.bits) {
          throw new LanceError('INTERNAL_ERROR', `Packed Struct fixed field ${field.field.id} has an inconsistent value width`);
        }
        parts.push(value);
      } else {
        parts.push(encodePackedLength(value.byteLength, field.bits), value);
      }
    }
    return concatBytes(parts);
  });
  return { fields: fieldWrites, rows: encodedRows, fixedBitsPerValue, hasVariableLengthFields };
}
