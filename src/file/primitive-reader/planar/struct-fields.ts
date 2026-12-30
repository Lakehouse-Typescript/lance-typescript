import { LanceError } from '../../../errors.js';
import type { LanceFileReader } from '../../reader.js';
import { decodeScalar, isVariableWidthType, primitiveBitWidth, variableOffsetBits } from '../scalar.js';
import type {
  LanceFixedSizeListValue, LancePackedStructField, LancePackedStructValue,
  LancePrimitiveValue,
} from '../types.js';
import { flatCompression } from '../page-layout.js';
import { parsePlanarZippedCompression } from './layout.js';
import { planarEncodingVariant } from './encoding.js';
import { decodePlanarPerValueConstantScalar } from './scalar.js';
import {
  decodePlanarFixedLengthVariableScalar, planarFixedLengthVariableByteLength,
} from './variable.js';
import { decodePlanarZippedFixedRow } from './zipped.js';
import {
  sparsePlanarLeafLogicalType, validatePlanarFixedSizeListDimensions,
} from './sparse-structure.js';
import type { VariablePackedStructFieldEncoding } from '../full-zip/layout.js';
import { decodeVariablePackedField } from '../full-zip/variable-field.js';
import { validatePackedStructFixedSizeListNullability } from '../fixed-size-list-shape.js';

function decodePlanarFixedLengthPackedVariableField(
  field: LancePackedStructField,
  descriptor: VariablePackedStructFieldEncoding,
  encoded: Uint8Array,
  numRows: bigint,
): LancePrimitiveValue {
  const itemByteLength = planarFixedLengthVariableByteLength(
    descriptor.valueEncoding,
    field.logicalType,
    BigInt(descriptor.bits),
  );
  if (numRows === 0n || encoded.byteLength !== itemByteLength) {
    throw new LanceError('CORRUPT_FILE', `Fixed-length PackedStruct field ${field.name} does not match its Range descriptor`);
  }
  const maxOffset = variableOffsetBits(field.logicalType) === 32
    ? 0x7fff_ffffn
    : 0x7fff_ffff_ffff_ffffn;
  if (numRows * BigInt(itemByteLength) > maxOffset) {
    throw new LanceError('CORRUPT_FILE', `Fixed-length PackedStruct field ${field.name} exceeds the Arrow offset limit`);
  }
  try {
    return decodePlanarFixedLengthVariableScalar(encoded, field.logicalType);
  } catch (error) {
    if (error instanceof LanceError && field.logicalType !== 'binary' && field.logicalType !== 'large_binary' &&
        field.logicalType !== 'json') {
      throw new LanceError('CORRUPT_FILE', `PackedStruct string field ${field.name} contains invalid UTF-8`, { cause: error });
    }
    throw error;
  }
}

async function decodePlanarFixedPackedStructField(
  reader: LanceFileReader,
  field: LancePackedStructField,
  descriptor: VariablePackedStructFieldEncoding,
  encoded: Uint8Array,
  numRows: bigint,
): Promise<LancePrimitiveValue | LanceFixedSizeListValue | LancePackedStructValue> {
  if (field.logicalType === 'struct') {
    if (field.children === undefined || descriptor.children === undefined) {
      throw new LanceError('CORRUPT_FILE', `Nested PackedStruct field ${field.name} has no child schema`);
    }
    return decodePackedStructRow(reader, field.children, descriptor.children, encoded, 'planar', numRows);
  }
  if (field.logicalType.startsWith('fixed_size_list:')) {
    const scalarType = sparsePlanarLeafLogicalType(field.logicalType);
    const compression = parsePlanarZippedCompression(
      descriptor.valueEncoding,
      `PackedStruct FixedSizeList field ${field.name}`,
      scalarType,
    );
    const dimensions = validatePlanarFixedSizeListDimensions(
      field.logicalType,
      [],
      compression.fixedSizeListLayers,
    );
    if (compression.generalCompressions.length > 0) {
      throw new LanceError('CORRUPT_FILE', `PackedStruct FixedSizeList field ${field.name} has an invalid fixed-width encoding`);
    }
    const decoded = decodePlanarZippedFixedRow(encoded, scalarType, compression, true);
    validatePackedStructFixedSizeListNullability(decoded, dimensions, field);
    return decoded;
  }
  if (descriptor.bits === 0) {
    return decodePlanarPerValueConstantScalar(descriptor.valueEncoding, field.logicalType, numRows);
  }
  if (isVariableWidthType(field.logicalType)) {
    return decodePlanarFixedLengthPackedVariableField(field, descriptor, encoded, numRows);
  }
  const variant = planarEncodingVariant(descriptor.valueEncoding, 'Planar PackedStruct fixed field encoding');
  if (variant.number !== 1) {
    throw new LanceError('UNSUPPORTED_FEATURE', `PackedStruct fixed field ${field.name} must use Flat encoding`);
  }
  const bits = field.logicalType === 'bool' ? 8 : primitiveBitWidth(field.logicalType);
  const compression = flatCompression(variant.value, bits);
  const width = bits / 8;
  const bytes = compression === undefined
    ? encoded
    : await reader.decompressBuffer(compression, encoded, width);
  if (bytes.byteLength !== width) {
    throw new LanceError('CORRUPT_FILE', `PackedStruct field ${field.name} has an invalid fixed-width value`);
  }
  return decodeScalar(bytes, 0, field.logicalType);
}

export async function decodePackedStructRow(
  reader: LanceFileReader,
  fields: readonly LancePackedStructField[],
  encodings: readonly VariablePackedStructFieldEncoding[],
  data: Uint8Array,
  kind: 'planar' | 'full-zip',
  numRows = 1n,
  depth = 0,
): Promise<LancePackedStructValue> {
  if (depth > 32 || fields.length !== encodings.length) {
    throw new LanceError('CORRUPT_FILE', 'Nested VariablePackedStruct layout does not match its schema');
  }
  const view = new DataView(data.buffer, data.byteOffset, data.byteLength);
  const value: Record<string, LancePrimitiveValue | LanceFixedSizeListValue | LancePackedStructValue | null> = {};
  let offset = 0;
  for (let index = 0; index < fields.length; index += 1) {
    const field = fields[index]!;
    const descriptor = encodings[index]!;
    let encoded: Uint8Array;
    if (descriptor.kind === 'fixed') {
      const length = descriptor.bits / 8;
      if (offset + length > data.byteLength) {
        throw new LanceError('CORRUPT_FILE', `PackedStruct field ${field.name} extends past its row`);
      }
      encoded = data.subarray(offset, offset + length);
      offset += length;
    } else {
      const prefixBytes = descriptor.bits / 8;
      if (offset + prefixBytes > data.byteLength) {
        throw new LanceError('CORRUPT_FILE', `PackedStruct field ${field.name} has a truncated length prefix`);
      }
      const length = descriptor.bits === 32
        ? BigInt(view.getUint32(offset, true))
        : descriptor.bits === 64
          ? view.getBigUint64(offset, true)
          : -1n;
      offset += prefixBytes;
      if (length < 0n || length > BigInt(Number.MAX_SAFE_INTEGER) ||
          length > BigInt(data.byteLength - offset)) {
        throw new LanceError('CORRUPT_FILE', `PackedStruct field ${field.name} extends past its row`);
      }
      encoded = data.subarray(offset, offset + Number(length));
      offset += Number(length);
    }

    let decoded: LancePrimitiveValue | LanceFixedSizeListValue | LancePackedStructValue;
    if (field.logicalType === 'struct') {
      if (field.children === undefined || descriptor.children === undefined) {
        throw new LanceError('CORRUPT_FILE', `Nested PackedStruct field ${field.name} has no child schema`);
      }
      decoded = await decodePackedStructRow(
        reader,
        field.children,
        descriptor.children,
        encoded,
        kind,
        numRows,
        depth + 1,
      );
    } else if (kind === 'planar' && descriptor.kind === 'fixed') {
      decoded = await decodePlanarFixedPackedStructField(reader, field, descriptor, encoded, numRows);
    } else {
      decoded = await decodeVariablePackedField(reader, field, descriptor, encoded, depth, kind);
    }
    value[field.name] = decoded instanceof Uint8Array ? decoded.slice() : decoded;
  }
  if (offset !== data.byteLength) {
    throw new LanceError('CORRUPT_FILE', 'PackedStruct row contains unclaimed bytes');
  }
  return value;
}
