import { LanceError } from '../../../errors.js';
import { createFsstEncoder } from '../../fsst.js';
import { concatBytes, encodeProtoBytes, encodeProtoUint } from '../../../protobuf/writer.js';
import type { LanceFieldDescriptor } from '../../descriptor.js';
import type { LanceCompressionEncoders } from '../../compression.js';
import { isVariableWidthType, type LanceRepDefLayer } from '../../primitive-reader.js';
import { PAGE_LAYOUT_TYPE } from '../page-layout.js';
import type { LancePrimitiveColumnValue } from '../types.js';
import { fieldMetadataText, isStructRecord } from '../fields.js';
import { encodedMiniBlockPageSize } from '../mini-block/variable-dictionary.js';
import { fullZipRowIndexWidth } from './variable.js';
import {
  PLANAR_GENERAL_COMPRESSION_METADATA_KEY, planarGeneralCompressionCandidates,
} from '../planar/options.js';
import {
  type FullZipPackedStructCompression, type FullZipPackedStructFieldWrite,
  encodeFullZipPackedStructRow, fullZipPackedStructFieldWrite,
  packedStructFullZipFieldDescriptor,
} from './struct-fields.js';
import type { LanceColumnWriteInputShape } from '../column-pages.js';

export function makeFullZipPackedStructPage(
  root: LanceFieldDescriptor,
  schemaFields: readonly LanceFieldDescriptor[],
  rows: readonly (LancePrimitiveColumnValue | undefined)[],
  options: {
    readonly definitions?: readonly number[];
    readonly repetitions?: readonly number[];
    readonly layers?: readonly LanceRepDefLayer[];
    readonly numRows?: bigint;
  } = {},
  compressionEncoders?: LanceCompressionEncoders,
  compressionByField?: ReadonlyMap<number, FullZipPackedStructCompression>,
): LanceColumnWriteInputShape {
  if (rows.length === 0) return { pages: [] };
  const children = schemaFields.filter((field) => field.parentId === root.id);
  if (children.length === 0 || children.some((field) => field.nullable)) {
    throw new LanceError('INVALID_ARGUMENT', 'Packed Structs require non-nullable child fields');
  }
  const childrenByParent = new Map<number, LanceFieldDescriptor[]>();
  for (const field of schemaFields) {
    if (field.parentId === -1) continue;
    const siblings = childrenByParent.get(field.parentId) ?? [];
    siblings.push(field);
    childrenByParent.set(field.parentId, siblings);
  }
  const fieldWrites = children.map((field) => fullZipPackedStructFieldWrite(
    field,
    childrenByParent,
    0,
    compressionByField,
  ));

  const layers = options.layers ?? [root.nullable ? 3 : 1];
  const definitions = options.definitions ?? rows.map((row) => row === null ? 1 : 0);
  const repetitions = options.repetitions ?? rows.map(() => 0);
  if (layers.length === 0 || definitions.length !== rows.length ||
      repetitions.length !== rows.length ||
      layers.some((layer) => ![1, 2, 3, 4, 5, 6].includes(layer))) {
    throw new LanceError('INVALID_ARGUMENT', 'Packed Struct validity does not match its schema path');
  }
  let nullableLayers = 0;
  const allowedDefinitions = new Set<number>();
  for (const layer of layers) {
    if (layer === 3) {
      allowedDefinitions.add(++nullableLayers);
    } else if (layer === 4 || layer === 5) {
      allowedDefinitions.add(++nullableLayers);
    } else if (layer === 6) {
      allowedDefinitions.add(++nullableLayers);
      allowedDefinitions.add(++nullableLayers);
    }
  }
  const maximumDefinition = nullableLayers;
  const isListLayer = (layer: LanceRepDefLayer): boolean =>
    layer === 2 || layer === 4 || layer === 5 || layer === 6;
  const maxRepetition = layers.filter(isListLayer).length;
  const firstListLayer = layers.findIndex(isListLayer);
  const maxVisibleDefinition = layers
    .slice(0, firstListLayer < 0 ? layers.length : firstListLayer)
    .reduce((sum, layer) => sum + (layer === 3 ? 1 : 0), 0);
  const numRows = options.numRows ?? BigInt(rows.length);
  const encodedRows: Array<Uint8Array | undefined> = new Array(rows.length);
  const compressionValuesByField = compressionByField === undefined
    ? new Map<number, Uint8Array[]>()
    : undefined;
  for (let rowIndex = 0; rowIndex < rows.length; rowIndex += 1) {
    const definition = definitions[rowIndex]!;
    const repetition = repetitions[rowIndex]!;
    const value = rows[rowIndex];
    if (!Number.isInteger(definition) || definition < 0 || definition > maximumDefinition ||
        (definition > 0 && !allowedDefinitions.has(definition)) ||
        !Number.isInteger(repetition) || repetition < 0 || repetition > maxRepetition ||
        (definition <= maxVisibleDefinition) !== (value !== undefined)) {
      throw new LanceError('INVALID_ARGUMENT', `Packed Struct row ${rowIndex} has an invalid definition level`);
    }
    if (definition > maxVisibleDefinition || value === null) continue;
    if (definition !== 0) {
      throw new LanceError('INVALID_ARGUMENT', `Packed Struct row ${rowIndex} has a value at a null definition level`);
    }
    if (value === undefined) {
      throw new LanceError('INVALID_ARGUMENT', `Packed Struct row ${rowIndex} is missing a visible value`);
    }
    if (!isStructRecord(value)) {
      throw new LanceError('INVALID_ARGUMENT', `Packed Struct row ${rowIndex} must be a Struct`);
    }
    encodedRows[rowIndex] = encodeFullZipPackedStructRow(
      fieldWrites,
      value,
      0,
      compressionEncoders,
      compressionValuesByField,
    );
  }
  const visibleCount = definitions.reduce(
    (count, definition) => count + Number(definition <= maxVisibleDefinition),
    0,
  );
  const definitionBits = maximumDefinition === 0 ? 0 : Math.ceil(Math.log2(maximumDefinition + 1));
  const repetitionBits = maxRepetition === 0 ? 0 : Math.ceil(Math.log2(maxRepetition + 1));
  const controlBits = definitionBits + repetitionBits;
  const controlWordBytes = controlBits === 0 ? 0 : controlBits <= 8 ? 1 : controlBits <= 16 ? 2 : 4;
  const rowLengths = encodedRows.map((row) => row?.byteLength ?? 0);
  let dataLength = 0;
  for (let index = 0; index < encodedRows.length; index += 1) {
    const row = encodedRows[index];
    dataLength += controlWordBytes + (row === undefined ? 0 : 4 + row.byteLength);
    if (!Number.isSafeInteger(dataLength) || dataLength > 0xffff_ffff) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Packed Struct page exceeds the stable FullZip size limit');
    }
  }

  const data = new Uint8Array(dataLength);
  const view = new DataView(data.buffer);
  const rowOffsets: number[] = [0];
  let dataOffset = 0;
  for (let rowIndex = 0; rowIndex < encodedRows.length; rowIndex += 1) {
    const encoded = encodedRows[rowIndex];
    if (rowIndex > 0 && repetitions[rowIndex] === maxRepetition) rowOffsets.push(dataOffset);
    if (controlWordBytes > 0) {
      const controlWord = (BigInt(repetitions[rowIndex]!) << BigInt(definitionBits)) |
        BigInt(definitions[rowIndex]!);
      if (controlWordBytes === 1) view.setUint8(dataOffset, Number(controlWord));
      else if (controlWordBytes === 2) view.setUint16(dataOffset, Number(controlWord), true);
      else view.setUint32(dataOffset, Number(controlWord), true);
      dataOffset += controlWordBytes;
    }
    if (encoded !== undefined) {
      view.setUint32(dataOffset, rowLengths[rowIndex]!, true);
      dataOffset += 4;
      data.set(encoded, dataOffset);
      dataOffset += encoded.byteLength;
    }
  }
  rowOffsets.push(dataOffset);
  if (BigInt(rowOffsets.length - 1) !== numRows || rowOffsets[0] !== 0 || rowOffsets.at(-1) !== dataLength) {
    throw new LanceError('INVALID_ARGUMENT', 'Packed Struct repetition levels do not match the page row count');
  }

  const indexWidth = fullZipRowIndexWidth(dataLength);
  const rowIndex = new Uint8Array(rowOffsets.length * indexWidth);
  const rowIndexView = new DataView(rowIndex.buffer);
  for (let index = 0; index < rowOffsets.length; index += 1) {
    const offset = rowOffsets[index]!;
    const byteOffset = index * indexWidth;
    if (indexWidth === 1) rowIndexView.setUint8(byteOffset, offset);
    else if (indexWidth === 2) rowIndexView.setUint16(byteOffset, offset, true);
    else if (indexWidth === 4) rowIndexView.setUint32(byteOffset, offset, true);
    else rowIndexView.setBigUint64(byteOffset, BigInt(offset), true);
  }

  const valueEncoding = encodeProtoBytes(13, concatBytes(fieldWrites.map(packedStructFullZipFieldDescriptor)));
  const fullZip = concatBytes([
    ...(repetitionBits === 0 ? [] : [encodeProtoUint(1, BigInt(repetitionBits))]),
    ...(definitionBits === 0 ? [] : [encodeProtoUint(2, BigInt(definitionBits))]),
    encodeProtoUint(4, 32n),
    encodeProtoUint(5, BigInt(rows.length)),
    encodeProtoUint(6, BigInt(visibleCount)),
    encodeProtoBytes(7, valueEncoding),
    ...layers.map((layer) => encodeProtoUint(8, BigInt(layer))),
  ]);
  const result: LanceColumnWriteInputShape = {
    pages: [{
      numRows,
      priority: 0n,
      typeUrl: PAGE_LAYOUT_TYPE,
      encoding: encodeProtoBytes(3, fullZip),
      buffers: [data, rowIndex],
    }],
  };
  if (compressionByField !== undefined) return result;

  const compressibleWrites: FullZipPackedStructFieldWrite[] = [];
  const collectCompressibleWrites = (fields: readonly FullZipPackedStructFieldWrite[]): void => {
    for (const field of fields) {
      if (field.fixedSizeList !== undefined ||
          field.field.kind === 'leaf' && isVariableWidthType(field.field.logicalType)) {
        compressibleWrites.push(field);
      }
      if (field.children !== undefined) collectCompressibleWrites(field.children);
    }
  };
  collectCompressibleWrites(fieldWrites);

  const pageSize = (page: LanceColumnWriteInputShape): number =>
    encodedMiniBlockPageSize(page.pages[0]!, Number(numRows));
  let bestPage = result;
  let bestPageSize = pageSize(bestPage);
  let selectedCompression = new Map<number, FullZipPackedStructCompression>();
  for (const fieldWrite of compressibleWrites) {
    const values = compressionValuesByField!.get(fieldWrite.field.id) ?? [];
    const isVariableScalar = fieldWrite.fixedSizeList === undefined;
    const compressionMode = isVariableScalar
      ? fieldMetadataText(fieldWrite.field, PLANAR_GENERAL_COMPRESSION_METADATA_KEY)
      : undefined;
    const compressionCandidates: FullZipPackedStructCompression[] = [];
    if (isVariableScalar && (compressionMode === undefined || compressionMode === 'fsst')) {
      const fsst = createFsstEncoder(values);
      if (fsst !== undefined) compressionCandidates.push({ kind: 'fsst', encoder: fsst });
    }
    if (!isVariableScalar || compressionMode !== 'fsst') {
      compressionCandidates.push(...planarGeneralCompressionCandidates(
        fieldWrite.field,
        values,
        compressionEncoders,
      ).map((settings) => ({ kind: 'general' as const, settings })));
    }
    let fieldBestPage = bestPage;
    let fieldBestPageSize = bestPageSize;
    let fieldBestCompression: FullZipPackedStructCompression | undefined;
    for (const candidateCompressionMode of compressionCandidates) {
      if (candidateCompressionMode.kind === 'general') {
        const settings = candidateCompressionMode.settings;
        const encoder = settings.scheme === 'lz4'
          ? compressionEncoders?.lz4
          : compressionEncoders?.zstd;
        if (encoder === undefined) {
          throw new LanceError(
            'UNSUPPORTED_FEATURE',
            `Writing ${settings.scheme} PackedStruct child values requires a compression encoder`,
          );
        }
      }
      const candidateCompression = new Map(selectedCompression);
      candidateCompression.set(fieldWrite.field.id, candidateCompressionMode);
      const candidatePage = makeFullZipPackedStructPage(
        root,
        schemaFields,
        rows,
        options,
        compressionEncoders,
        candidateCompression,
      );
      const candidatePageSize = pageSize(candidatePage);
      if (candidatePageSize < fieldBestPageSize) {
        fieldBestPage = candidatePage;
        fieldBestPageSize = candidatePageSize;
        fieldBestCompression = candidateCompressionMode;
      }
    }
    if (fieldBestCompression !== undefined) {
      selectedCompression = new Map(selectedCompression);
      selectedCompression.set(fieldWrite.field.id, fieldBestCompression);
      bestPage = fieldBestPage;
      bestPageSize = fieldBestPageSize;
    }
  }
  return bestPage;
}
