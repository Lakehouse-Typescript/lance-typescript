import { LanceError } from '../../../errors.js';
import type { LanceFileReader } from '../../reader.js';
import { asBytes, readProtoFields } from '../../../protobuf/wire.js';
import { parseLanceBufferCompression } from '../../compression.js';
import {
  decodeScalar, isVariableWidthType, primitiveBitWidth, primitiveByteWidth, utf8Decoder,
  variableOffsetBits,
} from '../scalar.js';
import type { LanceFixedSizeListValue, LancePackedStructField, LancePrimitiveValue } from '../types.js';
import { encodingVariant, flatCompression } from '../page-layout.js';
import { parsePlanarZippedCompression } from '../planar/layout.js';
import { decodePlanarZippedFixedRow } from '../planar/zipped.js';
import {
  sparsePlanarLeafLogicalType, validatePlanarFixedSizeListDimensions,
} from '../planar/sparse-structure.js';
import type { VariablePackedStructFieldEncoding } from './layout.js';
import {
  decodeFullZipPackedFixedSizeListValue, fullZipPackedFixedSizeListLayout,
} from './fixed-size-list.js';
import { validatePackedStructFixedSizeListNullability } from '../fixed-size-list-shape.js';
import { decodeFsstValue, parseFsstSymbolTable } from '../fsst.js';

export async function decodeVariablePackedField(
  reader: LanceFileReader,
  field: LancePackedStructField,
  descriptor: VariablePackedStructFieldEncoding,
  encoded: Uint8Array,
  depth = 0,
  kind: 'planar' | 'full-zip' = 'full-zip',
): Promise<LancePrimitiveValue | LanceFixedSizeListValue> {
  if (depth > 8) {
    throw new LanceError('CORRUPT_FILE', 'VariablePackedStruct encoding is too deeply nested');
  }
  if (kind === 'planar' && field.logicalType.startsWith('fixed_size_list:')) {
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
    let frame = encoded;
    for (const scheme of compression.generalCompressions) {
      frame = await reader.decompressBuffer(scheme, frame);
    }
    const decoded = decodePlanarZippedFixedRow(frame, scalarType, compression, true);
    validatePackedStructFixedSizeListNullability(decoded, dimensions, field);
    return decoded;
  }
  const variant = encodingVariant(descriptor.valueEncoding, 'packed field value encoding');
  if (variant.number === 10) {
    let compression: Uint8Array | undefined;
    let values: Uint8Array | undefined;
    for (const detail of readProtoFields(variant.value)) {
      if (detail.number === 1) compression = asBytes(detail, 'packed field general compression');
      else if (detail.number === 3) values = asBytes(detail, 'packed field general values');
    }
    if (compression === undefined || values === undefined) {
      throw new LanceError('CORRUPT_FILE', 'VariablePackedStruct General encoding is incomplete');
    }
    const innerVariant = encodingVariant(values, 'packed field inner encoding');
    const innerKind = innerVariant.number === 10
      ? descriptor.kind
      : innerVariant.number === 1 || innerVariant.number === 3 || innerVariant.number === 11
        ? 'fixed'
        : innerVariant.number === 2 || innerVariant.number === 6
          ? 'variable'
          : undefined;
    if (innerKind === undefined) {
      throw new LanceError('UNSUPPORTED_FEATURE', `Packed field ${field.name} uses an unsupported General inner encoding`);
    }
    const fixedSizeListRowBytes = field.logicalType.startsWith('fixed_size_list:')
      ? fullZipPackedFixedSizeListLayout(field, values).rowBytes
      : undefined;
    const scheme = parseLanceBufferCompression(compression, 'Packed field General encoding');
    let expectedLength: number | undefined;
    if ((descriptor.kind === 'fixed' || fixedSizeListRowBytes !== undefined) && innerVariant.number !== 10) {
      expectedLength = fixedSizeListRowBytes ?? primitiveByteWidth(field.logicalType);
    }
    const decoded = await reader.decompressBuffer(scheme, encoded, expectedLength);
    let innerBits: number;
    if (innerVariant.number === 10) {
      innerBits = descriptor.bits;
    } else if (innerKind === 'fixed') {
      innerBits = fixedSizeListRowBytes === undefined
        ? (field.logicalType === 'bool' ? 8 : primitiveBitWidth(field.logicalType))
        : fixedSizeListRowBytes * 8;
    } else {
      innerBits = variableOffsetBits(field.logicalType);
    }
    return decodeVariablePackedField(
      reader,
      field,
      { kind: innerKind, bits: innerBits, valueEncoding: values },
      decoded,
      depth + 1,
      kind,
    );
  }

  if (field.logicalType.startsWith('fixed_size_list:')) {
    return decodeFullZipPackedFixedSizeListValue(field, descriptor, encoded);
  }

  if (variant.number === 6) {
    if (descriptor.kind !== 'variable' || !isVariableWidthType(field.logicalType)) {
      throw new LanceError('CORRUPT_FILE', `Packed field ${field.name} uses FSST with a fixed-width layout`);
    }
    let symbolTable: Uint8Array | undefined;
    let values: Uint8Array | undefined;
    for (const detail of readProtoFields(variant.value)) {
      if (detail.number === 1) symbolTable = asBytes(detail, 'packed FSST symbol table');
      else if (detail.number === 2) values = asBytes(detail, 'packed FSST values encoding');
    }
    if (symbolTable === undefined || values === undefined) {
      throw new LanceError('CORRUPT_FILE', `Packed FSST field ${field.name} is incomplete`);
    }
    const valuesVariant = encodingVariant(values, 'packed FSST values encoding');
    if (valuesVariant.number !== 2) {
      throw new LanceError('UNSUPPORTED_FEATURE', `Packed FSST field ${field.name} needs Variable values`);
    }
    let offsets: Uint8Array | undefined;
    let valuesCompression: Uint8Array | undefined;
    for (const detail of readProtoFields(valuesVariant.value)) {
      if (detail.number === 1) offsets = asBytes(detail, 'packed FSST offsets encoding');
      else if (detail.number === 2) valuesCompression = asBytes(detail, 'packed FSST values compression');
    }
    if (offsets === undefined) {
      throw new LanceError('CORRUPT_FILE', `Packed FSST field ${field.name} has no offsets descriptor`);
    }
    const offsetVariant = encodingVariant(offsets, 'packed FSST offsets descriptor');
    const expectedBits = variableOffsetBits(field.logicalType);
    if (offsetVariant.number !== 1 || flatCompression(offsetVariant.value, expectedBits) !== undefined) {
      throw new LanceError('UNSUPPORTED_FEATURE', `Packed FSST field ${field.name} needs plain Flat offsets`);
    }
    let compressed = encoded;
    if (valuesCompression !== undefined) {
      compressed = await reader.decompressBuffer(
        parseLanceBufferCompression(valuesCompression, 'Packed FSST values'),
        compressed,
      );
    }
    const decoded = decodeFsstValue(compressed, parseFsstSymbolTable(symbolTable));
    if (field.logicalType === 'binary' || field.logicalType === 'large_binary' || field.logicalType === 'json') return decoded;
    try {
      return utf8Decoder.decode(decoded);
    } catch (error) {
      throw new LanceError('CORRUPT_FILE', `Packed FSST string field ${field.name} contains invalid UTF-8`, { cause: error });
    }
  }

  if (descriptor.kind === 'fixed') {
    const expectedBits = field.logicalType === 'bool' ? 8 : primitiveBitWidth(field.logicalType);
    if (descriptor.bits !== expectedBits || descriptor.bits % 8 !== 0) {
      throw new LanceError('CORRUPT_FILE', `Packed field width does not match field ${field.name}`);
    }
    if (variant.number !== 1) {
      throw new LanceError('UNSUPPORTED_FEATURE', `Packed fixed field ${field.name} must use Flat encoding`);
    }
    const compression = flatCompression(variant.value, descriptor.bits);
    const width = descriptor.bits / 8;
    const bytes = compression === undefined
      ? encoded
      : await reader.decompressBuffer(compression, encoded, width);
    if (bytes.byteLength !== width) {
      throw new LanceError('CORRUPT_FILE', `Packed field ${field.name} has an invalid fixed-width value`);
    }
    return decodeScalar(bytes, 0, field.logicalType);
  }

  if (!isVariableWidthType(field.logicalType)) {
    throw new LanceError('CORRUPT_FILE', `Packed field ${field.name} uses a variable layout for a fixed-width type`);
  }
  const expectedBits = variableOffsetBits(field.logicalType);
  if (descriptor.bits !== expectedBits) {
    throw new LanceError('CORRUPT_FILE', `Packed field length width does not match field ${field.name}`);
  }
  if (variant.number !== 2) {
    throw new LanceError('UNSUPPORTED_FEATURE', `Packed variable field ${field.name} must use Variable encoding`);
  }
  let offsets: Uint8Array | undefined;
  let valuesCompression: Uint8Array | undefined;
  for (const detail of readProtoFields(variant.value)) {
    if (detail.number === 1) offsets = asBytes(detail, 'packed variable offsets encoding');
    else if (detail.number === 2) valuesCompression = asBytes(detail, 'packed variable value compression');
  }
  if (offsets === undefined) {
    throw new LanceError('CORRUPT_FILE', 'Packed Variable encoding has no offsets descriptor');
  }
  const offsetVariant = encodingVariant(offsets, 'packed variable offsets descriptor');
  if (offsetVariant.number !== 1 || flatCompression(offsetVariant.value, descriptor.bits) !== undefined) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Packed Variable offsets must use plain Flat encoding');
  }
  let bytes = encoded;
  if (valuesCompression !== undefined) {
    bytes = await reader.decompressBuffer(
      parseLanceBufferCompression(valuesCompression, 'Packed Variable values'),
      bytes,
    );
  }
  if (field.logicalType === 'binary' || field.logicalType === 'large_binary' || field.logicalType === 'json') return bytes.slice();
  try {
    return utf8Decoder.decode(bytes);
  } catch (error) {
    throw new LanceError('CORRUPT_FILE', `Packed string field ${field.name} contains invalid UTF-8`, { cause: error });
  }
}
