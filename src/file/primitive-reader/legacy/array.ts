import { LanceError } from '../../../errors.js';
import type { LanceFileReader } from '../../reader.js';
import { asBytes, asInteger, readProtoFields } from '../../../protobuf/wire.js';
import {
  decodeScalar, isVariableWidthType, primitiveBitWidth, primitiveByteWidth,
  primitiveDictionaryIndexType, primitiveValueType, utf8Decoder,
} from '../scalar.js';
import type { LanceFixedSizeListValue, LancePrimitiveValue } from '../types.js';
import { dictionaryIndexAsNumber } from '../dictionary/general.js';
import {
  decodePlanarByteStreamSplitValues, decodePlanarChunkedInlineBitpacked,
  decodePlanarChunkedOutOfLineBitpacked,
} from '../planar/bitpacking.js';
import { fixedSizeListLogicalType } from '../fixed-size-list-shape.js';
import {
  decodeLegacyFlatBuffer, legacyArrayVariant, legacyFlatByteLength, legacyImplicitPageBuffer,
  legacyRowCount,
} from './layout.js';
import { decodeFsstValue, parseFsstSymbolTable } from '../fsst.js';
import {
  decodeLegacyBitpackedEncoding, decodeLegacyRleEncoding, isLegacyIntegerType,
} from './integer.js';

async function decodeLegacyBinaryBytes(
  reader: LanceFileReader,
  columnIndex: number,
  pageIndex: number,
  encoding: Uint8Array,
): Promise<Uint8Array> {
  const variant = legacyArrayVariant(encoding);
  if (variant.number !== 1) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Legacy binary byte values must use flat encoding');
  }
  return decodeLegacyFlatBuffer(reader, columnIndex, pageIndex, variant.value, 8n);
}

async function decodeLegacyBinaryEncoding(
  reader: LanceFileReader,
  columnIndex: number,
  pageIndex: number,
  encoding: Uint8Array,
  logicalType: string,
  numRows: bigint,
  depth: number,
): Promise<LancePrimitiveValue[]> {
  if (!isVariableWidthType(logicalType)) {
    throw new LanceError('CORRUPT_FILE', 'Legacy binary encoding does not match the field type');
  }
  let indicesEncoding: Uint8Array | undefined;
  let bytesEncoding: Uint8Array | undefined;
  let nullAdjustment = 0n;
  for (const field of readProtoFields(encoding)) {
    if (field.number === 1) indicesEncoding = asBytes(field, 'legacy binary indices');
    else if (field.number === 2) bytesEncoding = asBytes(field, 'legacy binary bytes');
    else if (field.number === 3) nullAdjustment = asInteger(field, 'legacy binary null adjustment');
  }
  if (indicesEncoding === undefined || bytesEncoding === undefined) {
    throw new LanceError('CORRUPT_FILE', 'Legacy binary encoding is missing indices or bytes');
  }
  const rowCount = legacyRowCount(numRows);
  if (rowCount > 0 && nullAdjustment === 0n) {
    throw new LanceError('CORRUPT_FILE', 'Legacy binary null adjustment must be positive');
  }
  const [indices, valueBytes] = await Promise.all([
    decodeLegacyArrayEncoding(
      reader, columnIndex, pageIndex, indicesEncoding, 'uint64', numRows, depth + 1,
    ),
    decodeLegacyBinaryBytes(reader, columnIndex, pageIndex, bytesEncoding),
  ]);
  if (indices.length !== rowCount) {
    throw new LanceError('CORRUPT_FILE', 'Legacy binary indices do not match the row count');
  }
  if (rowCount > 0 && nullAdjustment <= BigInt(valueBytes.byteLength)) {
    throw new LanceError('CORRUPT_FILE', 'Legacy binary null adjustment must exceed the values buffer length');
  }
  const decoded: LancePrimitiveValue[] = [];
  const textDecoder = logicalType === 'string' || logicalType === 'large_string'
    ? utf8Decoder
    : undefined;
  let previousEnd = 0n;
  for (const index of indices) {
    if (typeof index !== 'bigint' || index < 0n) {
      throw new LanceError('CORRUPT_FILE', 'Legacy binary indices must be unsigned integers');
    }
    const isNull = index >= nullAdjustment;
    const end = isNull ? index - nullAdjustment : index;
    if (end < previousEnd || end > BigInt(valueBytes.byteLength)) {
      throw new LanceError('CORRUPT_FILE', 'Legacy binary indices extend past or move backward in the values buffer');
    }
    const startOffset = Number(previousEnd);
    const endOffset = Number(end);
    if (isNull) {
      decoded.push(null);
    } else {
      const value = valueBytes.subarray(startOffset, endOffset);
      if (textDecoder === undefined) {
        decoded.push(value.slice());
      } else {
        try {
          decoded.push(textDecoder.decode(value));
        } catch (error) {
          throw new LanceError('CORRUPT_FILE', 'Legacy string value contains invalid UTF-8', { cause: error });
        }
      }
    }
    previousEnd = end;
  }
  if (previousEnd !== BigInt(valueBytes.byteLength)) {
    throw new LanceError('CORRUPT_FILE', 'Legacy binary indices do not cover the values buffer');
  }
  return decoded;
}

async function decodeLegacyDictionaryEncoding(
  reader: LanceFileReader,
  columnIndex: number,
  pageIndex: number,
  encoding: Uint8Array,
  logicalType: string,
  numRows: bigint,
  depth: number,
): Promise<LancePrimitiveValue[]> {
  let indicesEncoding: Uint8Array | undefined;
  let itemsEncoding: Uint8Array | undefined;
  let numDictionaryItems = 0n;
  for (const field of readProtoFields(encoding)) {
    if (field.number === 1) indicesEncoding = asBytes(field, 'legacy dictionary indices');
    else if (field.number === 2) itemsEncoding = asBytes(field, 'legacy dictionary items');
    else if (field.number === 3) numDictionaryItems = asInteger(field, 'legacy dictionary item count');
  }
  if (indicesEncoding === undefined || itemsEncoding === undefined) {
    throw new LanceError('CORRUPT_FILE', 'Legacy dictionary encoding is missing indices or items');
  }
  if (numDictionaryItems > 0xffff_ffffn) {
    throw new LanceError('CORRUPT_FILE', 'Legacy dictionary item count exceeds its 32-bit field');
  }
  const itemCount = legacyRowCount(numDictionaryItems);
  const explicitDictionary = logicalType.startsWith('dict:');
  const [indices, items] = await Promise.all([
    decodeLegacyArrayEncoding(
      reader, columnIndex, pageIndex, indicesEncoding,
      explicitDictionary ? primitiveDictionaryIndexType(logicalType) : 'uint8',
      numRows, depth + 1,
    ),
    decodeLegacyArrayEncoding(
      reader, columnIndex, pageIndex, itemsEncoding, primitiveValueType(logicalType), numDictionaryItems, depth + 1,
    ),
  ]);
  if (indices.length !== legacyRowCount(numRows) || items.length !== itemCount) {
    throw new LanceError('CORRUPT_FILE', 'Legacy dictionary children have inconsistent lengths');
  }
  return indices.map((index) => {
    if (index === null) return null;
    const code = dictionaryIndexAsNumber(index);
    if (!explicitDictionary && code === 0) return null;
    const item = items[explicitDictionary ? code : code - 1];
    if (item === undefined) {
      throw new LanceError('CORRUPT_FILE', 'Legacy dictionary index is outside the dictionary');
    }
    return item;
  });
}

async function decodeLegacyFsstEncoding(
  reader: LanceFileReader,
  columnIndex: number,
  pageIndex: number,
  encoding: Uint8Array,
  logicalType: string,
  numRows: bigint,
  depth: number,
): Promise<LancePrimitiveValue[]> {
  if (!isVariableWidthType(logicalType)) {
    throw new LanceError('CORRUPT_FILE', 'Legacy FSST encoding does not match a variable-width field');
  }
  let binaryEncoding: Uint8Array | undefined;
  let symbolTableEncoding: Uint8Array | undefined;
  for (const field of readProtoFields(encoding)) {
    if (field.number === 1) binaryEncoding = asBytes(field, 'legacy FSST binary encoding');
    else if (field.number === 2) symbolTableEncoding = asBytes(field, 'legacy FSST symbol table');
  }
  if (binaryEncoding === undefined || symbolTableEncoding === undefined) {
    throw new LanceError('CORRUPT_FILE', 'Legacy FSST encoding is missing its binary child or symbol table');
  }
  const table = parseFsstSymbolTable(symbolTableEncoding);
  const compressedValues = await decodeLegacyArrayEncoding(
    reader, columnIndex, pageIndex, binaryEncoding, 'binary', numRows, depth + 1,
  );
  const textDecoder = logicalType === 'string' || logicalType === 'large_string'
    ? utf8Decoder
    : undefined;
  return compressedValues.map((compressed) => {
    if (compressed === null) return null;
    if (!(compressed instanceof Uint8Array)) {
      throw new LanceError('CORRUPT_FILE', 'Legacy FSST child did not decode to bytes');
    }
    const value = decodeFsstValue(compressed, table);
    if (textDecoder === undefined) return value;
    try {
      return textDecoder.decode(value);
    } catch (error) {
      throw new LanceError('CORRUPT_FILE', 'Legacy FSST string contains invalid UTF-8', { cause: error });
    }
  });
}

async function decodeLegacyFixedSizeBinaryEncoding(
  reader: LanceFileReader,
  columnIndex: number,
  pageIndex: number,
  encoding: Uint8Array,
  logicalType: string,
  numRows: bigint,
): Promise<LancePrimitiveValue[]> {
  let bytesEncoding: Uint8Array | undefined;
  let byteWidth = 0n;
  for (const field of readProtoFields(encoding)) {
    if (field.number === 1) bytesEncoding = asBytes(field, 'legacy fixed-size binary bytes');
    else if (field.number === 2) byteWidth = asInteger(field, 'legacy fixed-size binary width');
  }
  if (bytesEncoding === undefined) {
    throw new LanceError('CORRUPT_FILE', 'Legacy fixed-size binary encoding has no bytes child');
  }
  if (byteWidth > 0xffff_ffffn) {
    throw new LanceError('CORRUPT_FILE', 'Legacy fixed-size binary width exceeds its 32-bit field');
  }
  const fixedBinary = /^fixed_size_binary:(\d+)$/u.exec(logicalType);
  if (!isVariableWidthType(logicalType) && fixedBinary === null) {
    throw new LanceError('CORRUPT_FILE', 'Legacy fixed-size binary encoding does not match the field type');
  }
  if (fixedBinary !== null && BigInt(fixedBinary[1]!) !== byteWidth) {
    throw new LanceError('CORRUPT_FILE', 'Legacy fixed-size binary width does not match the field type');
  }
  const rowCount = legacyRowCount(numRows);
  const expectedLength = legacyFlatByteLength(numRows * byteWidth, 8n);
  const valueBytes = await decodeLegacyBinaryBytes(reader, columnIndex, pageIndex, bytesEncoding);
  if (valueBytes.byteLength !== expectedLength) {
    throw new LanceError('CORRUPT_FILE', 'Legacy fixed-size binary byte count does not match its row count');
  }
  const byteCount = Number(byteWidth);
  const textDecoder = logicalType === 'string' || logicalType === 'large_string'
    ? utf8Decoder
    : undefined;
  const values: LancePrimitiveValue[] = [];
  for (let row = 0; row < rowCount; row += 1) {
    const value = valueBytes.subarray(row * byteCount, (row + 1) * byteCount);
    if (textDecoder === undefined) {
      values.push(value.slice());
    } else {
      try {
        values.push(textDecoder.decode(value));
      } catch (error) {
        throw new LanceError('CORRUPT_FILE', 'Legacy fixed-size string contains invalid UTF-8', { cause: error });
      }
    }
  }
  return values;
}

export async function decodeLegacyArrayEncoding(
  reader: LanceFileReader,
  columnIndex: number,
  pageIndex: number,
  bytes: Uint8Array,
  logicalType: string,
  numRows: bigint,
  depth = 0,
  implicitBufferIndex = 0,
): Promise<LancePrimitiveValue[]> {
  if (depth > 64) {
    throw new LanceError('CORRUPT_FILE', 'Legacy array encoding tree is too deeply nested');
  }
  const rowCount = legacyRowCount(numRows);
  const variant = legacyArrayVariant(bytes);
  if (variant.number === 1) {
    if (logicalType === 'null' || isVariableWidthType(logicalType)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Legacy flat encoding requires a fixed-width primitive type');
    }
    const bitsPerValue = BigInt(primitiveBitWidth(logicalType));
    const valueBytes = await decodeLegacyFlatBuffer(
      reader,
      columnIndex,
      pageIndex,
      variant.value,
      bitsPerValue,
      legacyFlatByteLength(numRows, bitsPerValue),
    );
    const width = primitiveByteWidth(logicalType);
    const values: LancePrimitiveValue[] = [];
    for (let row = 0; row < rowCount; row += 1) {
      if (logicalType === 'bool') {
        values.push((valueBytes[Math.floor(row / 8)]! & (1 << (row % 8))) !== 0);
      } else {
        values.push(decodeScalar(valueBytes, row * width, logicalType));
      }
    }
    return values;
  }
  if (variant.number === 2) {
    const nullability = readProtoFields(variant.value).filter((field) => field.number >= 1 && field.number <= 3);
    if (nullability.length !== 1) {
      throw new LanceError('CORRUPT_FILE', 'Legacy nullable encoding must contain exactly one variant');
    }
    const nullable = nullability[0]!;
    const nullableValue = asBytes(nullable, 'legacy nullable encoding');
    if (nullable.number === 1) {
      let valuesEncoding: Uint8Array | undefined;
      for (const field of readProtoFields(nullableValue)) {
        if (field.number === 1) valuesEncoding = asBytes(field, 'legacy non-null values');
      }
      if (valuesEncoding === undefined) {
        throw new LanceError('CORRUPT_FILE', 'Legacy non-null encoding has no values');
      }
      return decodeLegacyArrayEncoding(
        reader, columnIndex, pageIndex, valuesEncoding, logicalType, numRows, depth + 1,
        implicitBufferIndex,
      );
    }
    if (nullable.number === 3) return Array.from({ length: rowCount }, () => null);
    let validityEncoding: Uint8Array | undefined;
    let valuesEncoding: Uint8Array | undefined;
    for (const field of readProtoFields(nullableValue)) {
      if (field.number === 1) validityEncoding = asBytes(field, 'legacy validity encoding');
      else if (field.number === 2) valuesEncoding = asBytes(field, 'legacy nullable values');
    }
    if (validityEncoding === undefined || valuesEncoding === undefined) {
      throw new LanceError('CORRUPT_FILE', 'Legacy nullable encoding is missing validity or values');
    }
    const [validity, values] = await Promise.all([
      decodeLegacyArrayEncoding(
        reader, columnIndex, pageIndex, validityEncoding, 'bool', numRows, depth + 1,
        implicitBufferIndex,
      ),
      decodeLegacyArrayEncoding(
        reader, columnIndex, pageIndex, valuesEncoding, logicalType, numRows, depth + 1,
        implicitBufferIndex + 1,
      ),
    ]);
    if (validity.length !== rowCount || values.length !== rowCount) {
      throw new LanceError('CORRUPT_FILE', 'Legacy nullable children have inconsistent lengths');
    }
    return values.map((value, index) => {
      if (typeof validity[index] !== 'boolean') {
        throw new LanceError('CORRUPT_FILE', 'Legacy validity encoding contains a non-boolean value');
      }
      return validity[index] ? value! : null;
    });
  }
  if (variant.number === 13) {
    let value: Uint8Array<ArrayBufferLike> = new Uint8Array(0);
    for (const field of readProtoFields(variant.value)) {
      if (field.number === 1) value = asBytes(field, 'legacy constant value');
    }
    if (logicalType === 'null') return Array.from({ length: rowCount }, () => null);
    let scalar: LancePrimitiveValue;
    if (isVariableWidthType(logicalType)) {
      if (logicalType === 'string' || logicalType === 'large_string') {
        try {
          scalar = utf8Decoder.decode(value);
        } catch (error) {
          throw new LanceError('CORRUPT_FILE', 'Legacy string constant contains invalid UTF-8', { cause: error });
        }
      } else {
        scalar = value.slice();
      }
    } else {
      if (value.byteLength !== primitiveByteWidth(logicalType)) {
        throw new LanceError('CORRUPT_FILE', 'Legacy constant width does not match the field type');
      }
      scalar = decodeScalar(value, 0, logicalType);
    }
    return Array.from({ length: rowCount }, () => scalar);
  }
  if (variant.number === 6) {
    return decodeLegacyBinaryEncoding(
      reader, columnIndex, pageIndex, variant.value, logicalType, numRows, depth,
    );
  }
  if (variant.number === 7) {
    return decodeLegacyDictionaryEncoding(
      reader, columnIndex, pageIndex, variant.value, logicalType, numRows, depth,
    );
  }
  if (variant.number === 8) {
    return decodeLegacyFsstEncoding(
      reader, columnIndex, pageIndex, variant.value, logicalType, numRows, depth,
    );
  }
  if (variant.number === 14) {
    let bitsPerValue: bigint | undefined;
    for (const field of readProtoFields(variant.value)) {
      if (field.number === 2) bitsPerValue = asInteger(field, 'legacy InlineBitpacking value width');
    }
    const typeBits = primitiveBitWidth(logicalType);
    if (bitsPerValue === undefined || ![8n, 16n, 32n, 64n].includes(bitsPerValue) ||
      bitsPerValue !== BigInt(typeBits)) {
      throw new LanceError('CORRUPT_FILE', 'Legacy InlineBitpacking width does not match an 8- to 64-bit field');
    }
    legacyFlatByteLength(numRows, bitsPerValue);
    const valuesBuffer = await legacyImplicitPageBuffer(
      reader, columnIndex, pageIndex, implicitBufferIndex, 'Legacy InlineBitpacking',
    );
    const widthBits = Number(bitsPerValue) as 8 | 16 | 32 | 64;
    const valueBytes = decodePlanarChunkedInlineBitpacked(valuesBuffer, rowCount, widthBits);
    const widthBytes = widthBits / 8;
    return Array.from({ length: rowCount }, (_, index) =>
      decodeScalar(valueBytes, index * widthBytes, logicalType));
  }
  if (variant.number === 15) {
    let uncompressedBits: bigint | undefined;
    let compressedBits: bigint | undefined;
    for (const field of readProtoFields(variant.value)) {
      if (field.number === 2) {
        uncompressedBits = asInteger(field, 'legacy OutOfLineBitpacking value width');
      } else if (field.number === 3) {
        compressedBits = asInteger(field, 'legacy OutOfLineBitpacking packed width');
      }
    }
    const typeBits = primitiveBitWidth(logicalType);
    if (!isLegacyIntegerType(logicalType) || uncompressedBits === undefined ||
      compressedBits === undefined || ![8n, 16n, 32n, 64n].includes(uncompressedBits) ||
      uncompressedBits !== BigInt(typeBits) || compressedBits > uncompressedBits) {
      throw new LanceError('CORRUPT_FILE', 'Legacy OutOfLineBitpacking widths do not match an integer field');
    }
    legacyFlatByteLength(numRows, uncompressedBits);
    const valuesBuffer = await legacyImplicitPageBuffer(
      reader, columnIndex, pageIndex, implicitBufferIndex, 'Legacy OutOfLineBitpacking',
    );
    const widthBits = Number(uncompressedBits) as 8 | 16 | 32 | 64;
    const valueBytes = decodePlanarChunkedOutOfLineBitpacked(
      valuesBuffer, rowCount, widthBits, Number(compressedBits),
    );
    const widthBytes = widthBits / 8;
    return Array.from({ length: rowCount }, (_, index) =>
      decodeScalar(valueBytes, index * widthBytes, logicalType));
  }
  if (variant.number === 19) {
    return decodeLegacyRleEncoding(
      reader, columnIndex, pageIndex, variant.value, logicalType, numRows, implicitBufferIndex,
    );
  }
  if (variant.number === 10 || variant.number === 12) {
    return decodeLegacyBitpackedEncoding(
      reader, columnIndex, pageIndex, variant.value, logicalType, numRows, variant.number === 12,
    );
  }
  if (variant.number === 11) {
    return decodeLegacyFixedSizeBinaryEncoding(
      reader, columnIndex, pageIndex, variant.value, logicalType, numRows,
    );
  }
  if (variant.number === 21) {
    let bitsPerValue: bigint | undefined;
    for (const field of readProtoFields(variant.value)) {
      if (field.number === 1) bitsPerValue = asInteger(field, 'legacy ByteStreamSplit value width');
    }
    const typeBits = primitiveBitWidth(logicalType);
    if ((bitsPerValue !== 32n && bitsPerValue !== 64n) || bitsPerValue !== BigInt(typeBits)) {
      throw new LanceError('CORRUPT_FILE', 'Legacy ByteStreamSplit width does not match a 32- or 64-bit field');
    }
    const valuesBuffer = await legacyImplicitPageBuffer(
      reader, columnIndex, pageIndex, implicitBufferIndex, 'Legacy ByteStreamSplit',
    );
    return [...decodePlanarByteStreamSplitValues(valuesBuffer, rowCount, logicalType)];
  }
  throw new LanceError('UNSUPPORTED_FEATURE', `Lance 2.0 array encoding variant ${variant.number} is not supported`);
}

export async function decodeLegacyFixedSizeListEncoding(
  reader: LanceFileReader,
  columnIndex: number,
  pageIndex: number,
  encoding: Uint8Array,
  logicalType: string,
  numRows: bigint,
  depth = 0,
): Promise<LanceFixedSizeListValue[]> {
  if (depth > 64) {
    throw new LanceError('CORRUPT_FILE', 'Legacy FixedSizeList encoding tree is too deeply nested');
  }
  const rowCount = legacyRowCount(numRows);
  const variant = legacyArrayVariant(encoding);
  if (variant.number === 2) {
    const nullability = readProtoFields(variant.value).filter((field) => field.number >= 1 && field.number <= 3);
    if (nullability.length !== 1) {
      throw new LanceError('CORRUPT_FILE', 'Legacy FixedSizeList nullability must contain exactly one variant');
    }
    const nullable = nullability[0]!;
    const value = asBytes(nullable, 'legacy FixedSizeList nullability');
    if (nullable.number === 1) {
      let valuesEncoding: Uint8Array | undefined;
      for (const field of readProtoFields(value)) {
        if (field.number === 1) valuesEncoding = asBytes(field, 'legacy non-null FixedSizeList values');
      }
      if (valuesEncoding === undefined) {
        throw new LanceError('CORRUPT_FILE', 'Legacy non-null FixedSizeList encoding has no values');
      }
      return decodeLegacyFixedSizeListEncoding(
        reader, columnIndex, pageIndex, valuesEncoding, logicalType, numRows, depth + 1,
      );
    }
    if (nullable.number === 3) return Array.from({ length: rowCount }, () => null);
    let validityEncoding: Uint8Array | undefined;
    let valuesEncoding: Uint8Array | undefined;
    for (const field of readProtoFields(value)) {
      if (field.number === 1) validityEncoding = asBytes(field, 'legacy FixedSizeList validity');
      else if (field.number === 2) valuesEncoding = asBytes(field, 'legacy nullable FixedSizeList values');
    }
    if (validityEncoding === undefined || valuesEncoding === undefined) {
      throw new LanceError('CORRUPT_FILE', 'Legacy nullable FixedSizeList encoding is incomplete');
    }
    const [validity, values] = await Promise.all([
      decodeLegacyArrayEncoding(reader, columnIndex, pageIndex, validityEncoding, 'bool', numRows, depth + 1),
      decodeLegacyFixedSizeListEncoding(
        reader, columnIndex, pageIndex, valuesEncoding, logicalType, numRows, depth + 1,
      ),
    ]);
    if (validity.length !== rowCount || values.length !== rowCount) {
      throw new LanceError('CORRUPT_FILE', 'Legacy nullable FixedSizeList children have inconsistent lengths');
    }
    return values.map((item, index) => {
      if (typeof validity[index] !== 'boolean') {
        throw new LanceError('CORRUPT_FILE', 'Legacy FixedSizeList validity contains a non-boolean value');
      }
      return validity[index] ? item! : null;
    });
  }
  if (variant.number !== 3) {
    throw new LanceError('CORRUPT_FILE', 'FixedSizeList field does not use the legacy FixedSizeList encoding');
  }
  let dimension = 0n;
  let itemsEncoding: Uint8Array | undefined;
  for (const field of readProtoFields(variant.value)) {
    if (field.number === 1) dimension = asInteger(field, 'legacy FixedSizeList dimension');
    else if (field.number === 2) itemsEncoding = asBytes(field, 'legacy FixedSizeList items');
  }
  if (itemsEncoding === undefined) {
    throw new LanceError('CORRUPT_FILE', 'Legacy FixedSizeList encoding has no item values');
  }
  const expected = fixedSizeListLogicalType(logicalType);
  if (dimension !== BigInt(expected.dimension)) {
    throw new LanceError('CORRUPT_FILE', 'Legacy FixedSizeList dimension does not match the schema');
  }
  const itemCount = numRows * dimension;
  const items = expected.itemType.startsWith('fixed_size_list:')
    ? await decodeLegacyFixedSizeListEncoding(
      reader, columnIndex, pageIndex, itemsEncoding, expected.itemType, itemCount, depth + 1,
    )
    : await decodeLegacyArrayEncoding(
      reader, columnIndex, pageIndex, itemsEncoding, expected.itemType, itemCount, depth + 1,
    );
  if (BigInt(items.length) !== itemCount) {
    throw new LanceError('CORRUPT_FILE', 'Legacy FixedSizeList item count does not match its dimension');
  }
  const values: LanceFixedSizeListValue[] = [];
  for (let row = 0; row < rowCount; row += 1) {
    const start = row * expected.dimension;
    values.push(items.slice(start, start + expected.dimension));
  }
  return values;
}
