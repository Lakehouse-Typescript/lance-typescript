import { LanceError } from '../../../errors.js';
import { concatBytes, encodeProtoBytes, encodeProtoUint } from '../../../protobuf/writer.js';
import type { LanceFieldDescriptor } from '../../descriptor.js';
import type { LanceFileVersion } from '../../footer.js';
import {
  isVariableWidthType, primitiveBitWidth, type LancePrimitiveValue,
} from '../../primitive-reader.js';
import { PAGE_LAYOUT_TYPE, alignEight, maxChunkItems } from '../page-layout.js';
import type { LancePrimitiveColumnValue } from '../types.js';
import { isStructRecord } from '../fields.js';
import { encodeScalar } from '../scalar.js';
import type { LanceColumnWriteInputShape } from '../column-pages.js';

export function makePackedStructMiniBlockPage(
  root: LanceFieldDescriptor,
  schemaFields: readonly LanceFieldDescriptor[],
  rows: readonly (LancePrimitiveColumnValue | undefined)[],
  version: LanceFileVersion,
): LanceColumnWriteInputShape {
  if (rows.length === 0) return { pages: [] };
  const fields = schemaFields.filter((field) => field.parentId === root.id);
  if (fields.length === 0 || fields.some((field) => field.kind !== 'leaf' || field.nullable ||
      isVariableWidthType(field.logicalType))) {
    throw new LanceError(
      'UNSUPPORTED_FEATURE',
      'Lance 2.1 PackedStruct pages require non-nullable fixed-width primitive children',
    );
  }
  const widths = fields.map((field) => field.logicalType === 'bool'
    ? 8
    : primitiveBitWidth(field.logicalType));
  const bitsPerRow = widths.reduce((total, bits) => total + bits, 0);
  if (!Number.isSafeInteger(bitsPerRow) || bitsPerRow <= 0 || bitsPerRow % 8 !== 0) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'PackedStruct row width must be a positive byte-aligned value');
  }
  const bytesPerRow = bitsPerRow / 8;
  const encodedRows = rows.map((row, rowIndex) => {
    if (row === undefined) {
      throw new LanceError('INVALID_ARGUMENT', `Packed Struct field ${root.id} row ${rowIndex} is missing`);
    }
    if (row === null) {
      if (!root.nullable) {
        throw new LanceError('INVALID_ARGUMENT', `Packed Struct field ${root.id} row ${rowIndex} is not nullable`);
      }
      return undefined;
    }
    if (!isStructRecord(row)) {
      throw new LanceError('INVALID_ARGUMENT', `Packed Struct field ${root.id} row ${rowIndex} must be a Struct`);
    }
    const parts: Uint8Array[] = [];
    for (const field of fields) {
      if (!Object.prototype.hasOwnProperty.call(row, field.name) || row[field.name] === undefined) {
        throw new LanceError('INVALID_ARGUMENT', `Packed Struct field ${root.id} row ${rowIndex} is missing child ${field.name}`);
      }
      const value = row[field.name];
      if (value === null) {
        throw new LanceError('INVALID_ARGUMENT', `Packed Struct child ${field.name} must be non-null`);
      }
      if (typeof value !== 'string' && typeof value !== 'number' && typeof value !== 'bigint' &&
          typeof value !== 'boolean' && !(value instanceof Uint8Array)) {
        throw new LanceError('INVALID_ARGUMENT', `Packed Struct child ${field.name} must be a primitive value`);
      }
      parts.push(encodeScalar(value as LancePrimitiveValue, field.logicalType));
    }
    const encoded = concatBytes(parts);
    if (encoded.byteLength !== bytesPerRow) {
      throw new LanceError('INTERNAL_ERROR', 'PackedStruct row width does not match its primitive fields');
    }
    return encoded;
  });

  const hasDefinition = encodedRows.some((row) => row === undefined);
  const itemLimit = maxChunkItems(bitsPerRow, hasDefinition);
  const chunkWordBytes = version.minor >= 2 ? 4 : 2;
  const metadata = new Uint8Array(Math.ceil(rows.length / itemLimit) * chunkWordBytes);
  const metadataView = new DataView(metadata.buffer);
  const chunks: Uint8Array[] = [];
  let rowOffset = 0;
  let chunkIndex = 0;
  while (rowOffset < rows.length) {
    const itemCount = Math.min(itemLimit, rows.length - rowOffset);
    const valueBytesLength = itemCount * bytesPerRow;
    const definitionBytesLength = hasDefinition ? itemCount * 2 : 0;
    const valueStart = alignEight(alignEight(hasDefinition ? 6 : 4) + definitionBytesLength);
    const chunkLength = alignEight(valueStart + valueBytesLength);
    const chunk = new Uint8Array(chunkLength);
    const chunkView = new DataView(chunk.buffer);
    chunkView.setUint16(0, hasDefinition ? itemCount : 0, true);
    if (hasDefinition) chunkView.setUint16(2, definitionBytesLength, true);
    if (chunkWordBytes === 4) chunkView.setUint32(hasDefinition ? 4 : 2, valueBytesLength, true);
    else chunkView.setUint16(hasDefinition ? 4 : 2, valueBytesLength, true);
    if (hasDefinition) {
      for (let index = 0; index < itemCount; index += 1) {
        chunkView.setUint16(8 + index * 2, encodedRows[rowOffset + index] === undefined ? 1 : 0, true);
      }
    }
    for (let index = 0; index < itemCount; index += 1) {
      const value = encodedRows[rowOffset + index];
      if (value !== undefined) chunk.set(value, valueStart + index * bytesPerRow);
    }
    const finalChunk = rowOffset + itemCount === rows.length;
    const countCode = finalChunk ? 0 : Math.log2(itemCount);
    if (!Number.isInteger(countCode) || countCode < 0 || countCode > 15) {
      throw new LanceError('INTERNAL_ERROR', 'PackedStruct mini-block item count does not fit its metadata');
    }
    const word = (((chunkLength / 8) - 1) << 4) | countCode;
    if (chunkWordBytes === 4) metadataView.setUint32(chunkIndex * 4, word, true);
    else metadataView.setUint16(chunkIndex * 2, word, true);
    chunks.push(chunk);
    rowOffset += itemCount;
    chunkIndex += 1;
  }

  const flatValues = encodeProtoBytes(1, encodeProtoUint(1, BigInt(bitsPerRow)));
  const packedStructValues = concatBytes([
    ...widths.map((bits) => encodeProtoUint(1, BigInt(bits))),
    encodeProtoBytes(2, flatValues),
  ]);
  const layers = [hasDefinition ? 3 : 1];
  const miniBlock = concatBytes([
    ...(hasDefinition ? [encodeProtoBytes(2, encodeProtoBytes(1, encodeProtoUint(1, 16n)))] : []),
    encodeProtoBytes(3, encodeProtoBytes(12, packedStructValues)),
    ...layers.map((layer) => encodeProtoUint(6, BigInt(layer))),
    encodeProtoUint(7, 1n),
    encodeProtoUint(9, BigInt(rows.length)),
    ...(chunkWordBytes === 4 ? [encodeProtoUint(10, 1n)] : []),
  ]);
  return {
    pages: [{
      numRows: BigInt(rows.length),
      priority: 0n,
      typeUrl: PAGE_LAYOUT_TYPE,
      encoding: encodeProtoBytes(1, miniBlock),
      buffers: [metadata, concatBytes(chunks)],
    }],
  };
}
