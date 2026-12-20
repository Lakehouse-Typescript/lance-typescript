import { LanceError } from '../errors.js';
import type { LanceFileReader } from '../file/reader.js';
import type { LanceFieldDescriptor } from '../file/descriptor.js';
import type { LanceManifestDataFile, LanceManifestFragment } from './manifest.js';
import { parseLanceManifestTreeFragment } from './manifest.js';
import { decodeListPage, type LanceScanValue } from './dataset.js';
import {
  decodeLegacyListPageRanges,
  validateLegacySimpleStructColumn,
} from '../file/primitive-reader.js';
import type { LanceV1FileReader } from '../file/v1-reader.js';

type TreeField = LanceFieldDescriptor;

interface DataFileColumns {
  readonly path: TreeField;
  readonly fieldIds: TreeField;
  readonly columnIndices: TreeField;
  readonly majorVersion: TreeField;
  readonly minorVersion: TreeField;
  readonly fileSizeBytes: TreeField;
  readonly baseId: TreeField;
}

function fieldsForParent(reader: LanceFileReader, parentId: number): readonly TreeField[] {
  return fieldsForParentIn(reader.schema.fields, parentId);
}

function fieldsForParentIn(
  fields: readonly TreeField[],
  parentId: number,
): readonly TreeField[] {
  return fields.filter((field) => field.parentId === parentId);
}

function fieldForName(
  reader: LanceFileReader,
  parentId: number,
  name: string,
): TreeField {
  const matches = fieldsForParent(reader, parentId).filter((field) => field.name === name);
  if (matches.length !== 1) {
    throw new LanceError('CORRUPT_FILE', `Fragment-tree leaf schema has an invalid ${name} field`);
  }
  return matches[0]!;
}

function assertField(
  field: TreeField,
  name: string,
  kind: TreeField['kind'],
  logicalType: string,
  nullable: boolean,
): void {
  if (field.name !== name || field.kind !== kind || field.logicalType !== logicalType || field.nullable !== nullable) {
    throw new LanceError('CORRUPT_FILE', `Fragment-tree leaf field ${name} does not match its required schema`);
  }
}

function assertMappingField(field: TreeField, name: string): void {
  if (
    field.name !== name || field.kind !== 'leaf' || field.nullable ||
    (field.logicalType !== 'binary' && field.logicalType !== 'dict:binary:int32:false')
  ) {
    throw new LanceError('CORRUPT_FILE', `Fragment-tree leaf field ${name} does not match its required mapping schema`);
  }
}

function mappingValueLogicalType(field: TreeField): string {
  return field.logicalType === 'dict:binary:int32:false' ? 'binary' : field.logicalType;
}

function requireStruct(reader: LanceFileReader, field: TreeField, name: string): readonly TreeField[] {
  assertField(field, name, 'parent', 'struct', false);
  return fieldsForParent(reader, field.id);
}

function validateRootSchema(reader: LanceFileReader): {
  readonly id: TreeField;
  readonly fragmentMeta: TreeField;
  readonly files: TreeField;
  readonly overlays: TreeField;
} {
  const rootFields = reader.schema.fields.filter((field) => field.parentId === -1);
  if (rootFields.length !== 4 || rootFields.map((field) => field.name).join(',') !== 'id,fragment_meta,files,overlays') {
    throw new LanceError('CORRUPT_FILE', 'Fragment-tree leaf must have four root fields');
  }
  const [id, fragmentMeta, files, overlays] = rootFields;
  assertField(id!, 'id', 'leaf', 'uint64', false);
  assertField(fragmentMeta!, 'fragment_meta', 'leaf', 'binary', false);
  for (const [field, name] of [[files!, 'files'], [overlays!, 'overlays']] as const) {
    if (field.kind !== 'repeated' || field.nullable ||
        (field.logicalType !== 'list' && field.logicalType !== 'list.struct')) {
      throw new LanceError('CORRUPT_FILE', `Fragment-tree leaf field ${name} does not match its required schema`);
    }
  }
  if (reader.version.major !== 2) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Fragment-tree leaves require Lance 2.0 or later');
  }
  return { id: id!, fragmentMeta: fragmentMeta!, files: files!, overlays: overlays! };
}

function validateDataFileSchema(
  reader: LanceFileReader,
  item: TreeField,
  structName: string,
): DataFileColumns {
  const children = requireStruct(reader, item, structName);
  if (children.length !== 7 || children.map((field) => field.name).join(',') !==
    'path,field_ids,column_indices,major_version,minor_version,file_size_bytes,base_id') {
    throw new LanceError('CORRUPT_FILE', 'Fragment-tree data-file struct has the wrong number of fields');
  }
  const columns: DataFileColumns = {
    path: fieldForName(reader, item.id, 'path'),
    fieldIds: fieldForName(reader, item.id, 'field_ids'),
    columnIndices: fieldForName(reader, item.id, 'column_indices'),
    majorVersion: fieldForName(reader, item.id, 'major_version'),
    minorVersion: fieldForName(reader, item.id, 'minor_version'),
    fileSizeBytes: fieldForName(reader, item.id, 'file_size_bytes'),
    baseId: fieldForName(reader, item.id, 'base_id'),
  };
  assertField(columns.path, 'path', 'leaf', 'string', false);
  assertMappingField(columns.fieldIds, 'field_ids');
  assertMappingField(columns.columnIndices, 'column_indices');
  assertField(columns.majorVersion, 'major_version', 'leaf', 'uint32', false);
  assertField(columns.minorVersion, 'minor_version', 'leaf', 'uint32', false);
  assertField(columns.fileSizeBytes, 'file_size_bytes', 'leaf', 'uint64', false);
  assertField(columns.baseId, 'base_id', 'leaf', 'uint32', true);
  return columns;
}

function validateOverlaySchema(reader: LanceFileReader, item: TreeField): {
  readonly dataFile: TreeField;
  readonly dataFileColumns: DataFileColumns;
  readonly metadata: TreeField;
} {
  const children = requireStruct(reader, item, 'item');
  if (children.length !== 2 || children.map((field) => field.name).join(',') !== 'data_file,overlay_meta') {
    throw new LanceError('CORRUPT_FILE', 'Fragment-tree overlay struct has the wrong number of fields');
  }
  const dataFile = fieldForName(reader, item.id, 'data_file');
  const metadata = fieldForName(reader, item.id, 'overlay_meta');
  assertField(metadata, 'overlay_meta', 'leaf', 'binary', false);
  return { dataFile, dataFileColumns: validateDataFileSchema(reader, dataFile, 'data_file'), metadata };
}

function findPhysicalColumnIndices(reader: LanceFileReader): ReadonlyMap<number, number> {
  if (reader.version.minor === 0) {
    if (reader.schema.fields.length !== reader.footer.numColumns) {
      throw new LanceError('CORRUPT_FILE', 'Lance 2.0 fragment-tree leaf field and column counts differ');
    }
    return new Map(reader.schema.fields.map((field, index) => [field.id, index]));
  }
  const primitiveFields = reader.schema.fields.filter((field) => field.kind === 'leaf');
  if (primitiveFields.length !== reader.footer.numColumns) {
    throw new LanceError(
      'UNSUPPORTED_FEATURE',
      'Fragment-tree leaf uses a packed or legacy struct column layout',
    );
  }
  return new Map(primitiveFields.map((field, index) => [field.id, index]));
}

function requireColumnIndex(field: TreeField, columnIndices: ReadonlyMap<number, number>): number {
  const columnIndex = columnIndices.get(field.id);
  if (columnIndex === undefined) {
    throw new LanceError('CORRUPT_FILE', `Fragment-tree leaf field ${field.name} has no physical column`);
  }
  return columnIndex;
}

function requireString(value: LanceScanValue | undefined, name: string): string {
  if (typeof value !== 'string') {
    throw new LanceError('CORRUPT_FILE', `Fragment-tree leaf ${name} value is not a string`);
  }
  return value;
}

function requireBytes(value: LanceScanValue | undefined, name: string): Uint8Array {
  if (!(value instanceof Uint8Array)) {
    throw new LanceError('CORRUPT_FILE', `Fragment-tree leaf ${name} value is not binary`);
  }
  return value;
}

function requireBigInt(value: LanceScanValue | undefined, name: string): bigint {
  if (typeof value !== 'bigint') {
    throw new LanceError('CORRUPT_FILE', `Fragment-tree leaf ${name} value is not uint64`);
  }
  return value;
}

function requireNumber(value: LanceScanValue | undefined, name: string): number {
  if (typeof value !== 'number' || !Number.isInteger(value) || value < 0 || value > 0xffff_ffff) {
    throw new LanceError('CORRUPT_FILE', `Fragment-tree leaf ${name} value is outside uint32`);
  }
  return value;
}

function readMappingVector(
  value: LanceScanValue | undefined,
  name: string,
  options: { readonly emptyValueMayDecodeAsNull?: boolean } = {},
): readonly number[] {
  if (options.emptyValueMayDecodeAsNull === true && value === null) return [];
  const bytes = requireBytes(value, name);
  if (bytes.byteLength % 4 !== 0) {
    throw new LanceError('CORRUPT_FILE', `Fragment-tree ${name} vector has an invalid byte length`);
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  return Array.from({ length: bytes.byteLength / 4 }, (_unused, index) => view.getInt32(index * 4, true));
}

function makeDataFile(values: ReadonlyMap<string, LanceScanValue>): LanceManifestDataFile {
  const path = requireString(values.get('path'), 'data-file path');
  const fieldIds = readMappingVector(values.get('field_ids'), 'field_ids');
  const fileMajorVersion = requireNumber(values.get('major_version'), 'major_version');
  const fileMinorVersion = requireNumber(values.get('minor_version'), 'minor_version');
  const isLegacyV1File = fileMajorVersion === 0 && fileMinorVersion <= 2;
  // V1 binary dictionaries represent the spec-defined empty mapping as a zero-length value,
  // which the legacy decoder surfaces as null.
  const columnIndices = readMappingVector(values.get('column_indices'), 'column_indices', {
    emptyValueMayDecodeAsNull: isLegacyV1File,
  });
  const fileSizeBytes = requireBigInt(values.get('file_size_bytes'), 'file_size_bytes');
  const baseIdValue = values.get('base_id');
  const baseId = baseIdValue === null || baseIdValue === undefined
    ? undefined
    : requireNumber(baseIdValue, 'base_id');
  if (path.length === 0 || new Set(fieldIds).size !== fieldIds.length) {
    throw new LanceError('CORRUPT_FILE', 'Fragment-tree data-file path or field mapping is invalid');
  }
  if (isLegacyV1File) {
    if (columnIndices.length !== 0) {
      throw new LanceError('CORRUPT_FILE', 'Lance v1 data-file mappings must omit column indices');
    }
    if (fieldIds.some((fieldId, index) => index > 0 && fieldId <= fieldIds[index - 1]!)) {
      throw new LanceError('CORRUPT_FILE', 'Lance v1 data-file field ids must be strictly increasing');
    }
  } else if (columnIndices.length !== fieldIds.length) {
    throw new LanceError('CORRUPT_FILE', 'Fragment-tree data-file mapping vectors have different lengths');
  }
  const physicalColumns = columnIndices.filter((columnIndex) => columnIndex !== -1);
  if (
    physicalColumns.some((columnIndex) => columnIndex < 0) ||
    new Set(physicalColumns).size !== physicalColumns.length
  ) {
    throw new LanceError('CORRUPT_FILE', 'Fragment-tree data-file column mapping is invalid');
  }
  return {
    path,
    fieldIds,
    columnIndices,
    fileMajorVersion,
    fileMinorVersion,
    fileSizeBytes,
    fileMetadataSizeBytes: 0n,
    ...(baseId === undefined ? {} : { baseId }),
  };
}

async function readListLeafColumn(
  reader: LanceFileReader,
  listField: TreeField,
  leafField: TreeField,
  columnIndex: number,
): Promise<readonly (readonly LanceScanValue[])[]> {
  const rows: (readonly LanceScanValue[])[] = [];
  let rowCount = 0n;
  let structDepth = 0;
  let parentId = leafField.parentId;
  while (parentId !== listField.id) {
    const parent = reader.schema.fields.find((field) => field.id === parentId);
    if (parent === undefined || parent.kind !== 'parent' || parent.nullable || ++structDepth > 64) {
      throw new LanceError('CORRUPT_FILE', 'Fragment-tree list has an invalid Struct path');
    }
    parentId = parent.parentId;
  }
  for await (const page of reader.streamPrimitiveColumnLevels(
    columnIndex,
    mappingValueLogicalType(leafField),
  )) {
    if (page.sparseStructure === undefined &&
        (page.layers.length !== structDepth + 2 || page.layers.slice(1, structDepth + 1).some((layer) => layer !== 1))) {
      throw new LanceError('CORRUPT_FILE', 'Fragment-tree list has invalid Struct layers');
    }
    const scalarPage = page.sparseStructure === undefined
      ? { ...page, layers: [page.layers[0]!, ...page.layers.slice(structDepth + 1)] }
      : page;
    const pageRows = decodeListPage(scalarPage, [listField], leafField);
    rows.push(...pageRows.map((row) => {
      if (!Array.isArray(row)) {
        throw new LanceError('CORRUPT_FILE', 'Fragment-tree list column is not an array');
      }
      return row;
    }));
    rowCount += page.numRows;
  }
  if (rowCount !== reader.numRows) {
    throw new LanceError('CORRUPT_FILE', 'Fragment-tree list column row count does not match its leaf');
  }
  return rows;
}

async function readStructListColumns(
  reader: LanceFileReader,
  listField: TreeField,
  struct: TreeField,
  fields: readonly TreeField[],
  columnIndices: ReadonlyMap<number, number>,
): Promise<ReadonlyMap<string, readonly (readonly LanceScanValue[])[]>> {
  if (reader.version.minor === 0) {
    return readLegacyStructListColumns(reader, listField, struct, fields, columnIndices);
  }
  const rowsByField = new Map<string, readonly (readonly LanceScanValue[])[]>();
  for (const field of fields) {
    rowsByField.set(field.name, await readListLeafColumn(
      reader,
      listField,
      field,
      requireColumnIndex(field, columnIndices),
    ));
  }
  for (const [name, rows] of rowsByField) {
    if (BigInt(rows.length) !== reader.numRows) {
      throw new LanceError('CORRUPT_FILE', `Fragment-tree list field ${name} has an invalid row count`);
    }
  }
  if (struct.kind !== 'parent') {
    throw new LanceError('CORRUPT_FILE', 'Fragment-tree list item is not a struct');
  }
  return rowsByField;
}

async function readLegacyStructListColumns(
  reader: LanceFileReader,
  listField: TreeField,
  struct: TreeField,
  fields: readonly TreeField[],
  columnIndices: ReadonlyMap<number, number>,
): Promise<ReadonlyMap<string, readonly (readonly LanceScanValue[])[]>> {
  const listColumnIndex = requireColumnIndex(listField, columnIndices);
  const listColumn = await reader.readColumn(listColumnIndex);
  const ranges: { readonly start: bigint; readonly end: bigint }[] = [];
  let rowCount = 0n;
  let itemCount = 0n;
  for (let pageIndex = 0; pageIndex < listColumn.pages.length; pageIndex += 1) {
    const page = listColumn.pages[pageIndex]!;
    const decoded = await decodeLegacyListPageRanges(reader, listColumnIndex, pageIndex, page);
    for (const row of decoded.rows) {
      if (row.isNull) {
        throw new LanceError('CORRUPT_FILE', `Non-nullable fragment-tree List ${listField.name} contains a null row`);
      }
      ranges.push({ start: itemCount + row.start, end: itemCount + row.end });
    }
    rowCount += decoded.numRows;
    itemCount += decoded.numItems;
  }
  if (rowCount !== reader.numRows) {
    throw new LanceError('CORRUPT_FILE', `Fragment-tree List ${listField.name} row count does not match its leaf`);
  }
  if (itemCount > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Fragment-tree List has too many entries for this runtime');
  }
  if (struct.kind !== 'parent') {
    throw new LanceError('CORRUPT_FILE', 'Fragment-tree list item is not a struct');
  }
  await validateLegacySimpleStructColumn(
    reader,
    requireColumnIndex(struct, columnIndices),
    itemCount,
  );

  const rowsByField = new Map<string, readonly (readonly LanceScanValue[])[]>();
  for (const field of fields) {
    if (field.kind !== 'leaf') {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Lance 2.0 fragment-tree struct children must be scalar fields');
    }
    const values: LanceScanValue[] = [];
    for await (const value of reader.streamPrimitiveColumn(
      requireColumnIndex(field, columnIndices),
      mappingValueLogicalType(field),
    )) {
      values.push(value);
    }
    if (BigInt(values.length) !== itemCount) {
      throw new LanceError('CORRUPT_FILE', `Fragment-tree List field ${field.name} has an invalid entry count`);
    }
    rowsByField.set(field.name, ranges.map(({ start, end }) =>
      values.slice(Number(start), Number(end))));
  }
  return rowsByField;
}

function legacyListItemFields(
  reader: LanceV1FileReader,
  listField: TreeField,
): readonly TreeField[] {
  const fields = reader.schemaFields;
  const children = fieldsForParentIn(fields, listField.id);
  const item = children.filter((field) => field.name === 'item' &&
    field.kind === 'parent' && field.logicalType === 'struct');
  if (item.length === 1 && children.length === 1) {
    if (item[0]!.nullable) {
      throw new LanceError('CORRUPT_FILE', `Legacy fragment-tree List ${listField.name} has nullable struct items`);
    }
    return fieldsForParentIn(fields, item[0]!.id);
  }
  if (listField.logicalType === 'list.struct' || listField.logicalType === 'large_list.struct') {
    return children;
  }
  throw new LanceError('CORRUPT_FILE', `Legacy fragment-tree List ${listField.name} has no struct item`);
}

function requireLegacyDataFileFields(
  fields: readonly TreeField[],
  name: string,
): DataFileColumns {
  const expectedNames = 'path,field_ids,column_indices,major_version,minor_version,file_size_bytes,base_id';
  if (fields.length !== 7 || fields.map((field) => field.name).join(',') !== expectedNames) {
    throw new LanceError('CORRUPT_FILE', `Legacy fragment-tree ${name} struct has the wrong fields`);
  }
  const columns = new Map(fields.map((field) => [field.name, field]));
  const path = columns.get('path')!;
  const fieldIds = columns.get('field_ids')!;
  const columnIndices = columns.get('column_indices')!;
  const majorVersion = columns.get('major_version')!;
  const minorVersion = columns.get('minor_version')!;
  const fileSizeBytes = columns.get('file_size_bytes')!;
  const baseId = columns.get('base_id')!;
  const assertLegacyLeaf = (
    field: TreeField,
    fieldName: string,
    logicalType: string,
    nullable = false,
  ): void => {
    if (field.kind !== 'leaf' || field.name !== fieldName ||
        field.logicalType !== logicalType || field.nullable !== nullable) {
      throw new LanceError('CORRUPT_FILE', `Legacy fragment-tree field ${fieldName} has the wrong type`);
    }
  };
  const assertMappingLeaf = (field: TreeField, fieldName: string): void => {
    if (field.kind !== 'leaf' || field.name !== fieldName || field.nullable ||
        (field.logicalType !== 'binary' &&
          !/^dict:binary:int32:(?:true|false)$/u.test(field.logicalType))) {
      throw new LanceError('CORRUPT_FILE', `Legacy fragment-tree field ${fieldName} has the wrong type`);
    }
  };
  assertLegacyLeaf(path, 'path', 'string');
  assertMappingLeaf(fieldIds, 'field_ids');
  assertMappingLeaf(columnIndices, 'column_indices');
  assertLegacyLeaf(majorVersion, 'major_version', 'uint32');
  assertLegacyLeaf(minorVersion, 'minor_version', 'uint32');
  assertLegacyLeaf(fileSizeBytes, 'file_size_bytes', 'uint64');
  assertLegacyLeaf(baseId, 'base_id', 'uint32', true);
  return { path, fieldIds, columnIndices, majorVersion, minorVersion, fileSizeBytes, baseId };
}

function validateLegacyRootSchema(reader: LanceV1FileReader): {
  readonly id: TreeField;
  readonly fragmentMeta: TreeField;
  readonly files: TreeField;
  readonly overlays: TreeField;
} {
  const rootFields = fieldsForParentIn(reader.schemaFields, -1);
  if (rootFields.length !== 4 || rootFields.map((field) => field.name).join(',') !==
      'id,fragment_meta,files,overlays') {
    throw new LanceError('CORRUPT_FILE', 'Legacy fragment-tree leaf must have four root fields');
  }
  const [id, fragmentMeta, files, overlays] = rootFields;
  assertField(id!, 'id', 'leaf', 'uint64', false);
  assertField(fragmentMeta!, 'fragment_meta', 'leaf', 'binary', false);
  if (files!.kind !== 'repeated' || files!.nullable ||
      (files!.logicalType !== 'list' && files!.logicalType !== 'list.struct')) {
    throw new LanceError('CORRUPT_FILE', 'Legacy fragment-tree files field is not a non-null List');
  }
  if (overlays!.kind !== 'repeated' || overlays!.nullable ||
      (overlays!.logicalType !== 'list' && overlays!.logicalType !== 'list.struct')) {
    throw new LanceError('CORRUPT_FILE', 'Legacy fragment-tree overlays field is not a non-null List');
  }
  return { id: id!, fragmentMeta: fragmentMeta!, files: files!, overlays: overlays! };
}

async function readLegacyV1StructListColumns(
  reader: LanceV1FileReader,
  listField: TreeField,
  fields: readonly TreeField[],
  columnIndices: ReadonlyMap<number, number>,
): Promise<ReadonlyMap<string, readonly (readonly LanceScanValue[])[]>> {
  const listFieldId = requireColumnIndex(listField, columnIndices);
  const ranges: { readonly start: bigint; readonly end: bigint; readonly isNull: boolean }[] = [];
  const batchRowCounts = reader.batchRowCounts;
  let rowCount = 0n;
  let itemCount = 0n;
  for (let batchIndex = 0; batchIndex < reader.numBatches; batchIndex += 1) {
    const decoded = await reader.readListPageRanges(
      listFieldId,
      batchIndex,
      batchRowCounts[batchIndex],
    );
    for (const row of decoded.rows) {
      if (row.isNull) {
        throw new LanceError('CORRUPT_FILE', `Non-nullable legacy List ${listField.name} contains null`);
      }
      ranges.push({
        start: itemCount + row.start,
        end: itemCount + row.end,
        isNull: row.isNull,
      });
    }
    rowCount += decoded.numRows;
    itemCount += decoded.numItems;
  }
  if (rowCount !== reader.numRows) {
    throw new LanceError('CORRUPT_FILE', `Legacy fragment-tree List ${listField.name} row count is invalid`);
  }
  if (itemCount > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Legacy fragment-tree List has too many entries for this runtime');
  }

  const rowsByField = new Map<string, readonly (readonly LanceScanValue[])[]>();
  for (const field of fields) {
    if (field.kind !== 'leaf') {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Legacy fragment-tree List struct fields must be primitive');
    }
    const values: LanceScanValue[] = [];
    for await (const value of reader.streamPrimitiveColumn(
      requireColumnIndex(field, columnIndices),
      { allowRepeatedAncestors: true },
    )) {
      values.push(value);
    }
    if (BigInt(values.length) !== itemCount) {
      throw new LanceError('CORRUPT_FILE', `Legacy fragment-tree List field ${field.name} has an invalid entry count`);
    }
    rowsByField.set(field.name, ranges.map(({ start, end }) =>
      values.slice(Number(start), Number(end))));
  }
  return rowsByField;
}

export async function readLanceV1FragmentTreeLeaf(
  reader: LanceV1FileReader,
): Promise<readonly LanceManifestFragment[]> {
  if (reader.numRows > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Fragment-tree leaf has too many rows for this runtime');
  }
  const root = validateLegacyRootSchema(reader);
  const fileItemFields = legacyListItemFields(reader, root.files);
  requireLegacyDataFileFields(fileItemFields, 'data-file');
  const overlayItemFields = legacyListItemFields(reader, root.overlays);
  if (overlayItemFields.length !== 2 || overlayItemFields.map((field) => field.name).join(',') !==
      'data_file,overlay_meta') {
    throw new LanceError('CORRUPT_FILE', 'Legacy fragment-tree overlay struct has the wrong fields');
  }
  const dataFile = overlayItemFields[0]!;
  const overlayMeta = overlayItemFields[1]!;
  if (dataFile.kind !== 'parent' || dataFile.logicalType !== 'struct' || dataFile.nullable) {
    throw new LanceError('CORRUPT_FILE', 'Legacy fragment-tree overlay data_file field is not a struct');
  }
  const dataFileFields = fieldsForParentIn(reader.schemaFields, dataFile.id);
  requireLegacyDataFileFields(dataFileFields, 'overlay data-file');
  if (overlayMeta.kind !== 'leaf' || overlayMeta.logicalType !== 'binary' || overlayMeta.nullable) {
    throw new LanceError('CORRUPT_FILE', 'Legacy fragment-tree overlay_meta field has the wrong type');
  }
  const columnIndices = new Map(reader.schemaFields.map((field) => [field.id, field.id]));
  const ids: bigint[] = [];
  const fragmentMetadata: Uint8Array[] = [];
  for await (const value of reader.streamPrimitiveColumn(requireColumnIndex(root.id, columnIndices))) {
    ids.push(requireBigInt(value, 'id'));
  }
  for await (const value of reader.streamPrimitiveColumn(
    requireColumnIndex(root.fragmentMeta, columnIndices),
  )) {
    fragmentMetadata.push(requireBytes(value, 'fragment_meta'));
  }
  if (ids.length !== fragmentMetadata.length || BigInt(ids.length) !== reader.numRows) {
    throw new LanceError('CORRUPT_FILE', 'Legacy fragment-tree leaf columns have different row counts');
  }

  const fileRows = await readLegacyV1StructListColumns(
    reader,
    root.files,
    fileItemFields,
    columnIndices,
  );
  const overlayDataFileRows = await readLegacyV1StructListColumns(
    reader,
    root.overlays,
    dataFileFields,
    columnIndices,
  );
  const overlayMetadataRows = await readLegacyV1StructListColumns(
    reader,
    root.overlays,
    [overlayMeta],
    columnIndices,
  );

  const fragments: LanceManifestFragment[] = [];
  for (let rowIndex = 0; rowIndex < ids.length; rowIndex += 1) {
    const files = structRows(rowIndex, fileItemFields, fileRows).map((values) => makeDataFile(values));
    const overlayDataFiles = structRows(rowIndex, dataFileFields, overlayDataFileRows);
    const overlayMetadata = structRows(rowIndex, [overlayMeta], overlayMetadataRows);
    if (overlayDataFiles.length !== overlayMetadata.length) {
      throw new LanceError('CORRUPT_FILE', 'Legacy fragment-tree overlay columns have different list lengths');
    }
    const overlays = overlayDataFiles.map((_overlay, index) => ({
      dataFile: makeDataFile(overlayDataFiles[index]!),
      metadataBytes: requireBytes(overlayMetadata[index]!.get('overlay_meta'), 'overlay_meta'),
    }));
    const id = ids[rowIndex]!;
    if (id > 0xffff_ffffn || (rowIndex > 0 && id <= ids[rowIndex - 1]!)) {
      throw new LanceError('CORRUPT_FILE', 'Legacy fragment-tree ids are not strictly increasing uint32 values');
    }
    fragments.push(parseLanceManifestTreeFragment(id, fragmentMetadata[rowIndex]!, files, overlays));
  }
  return fragments;
}

function structRows(
  rowIndex: number,
  fields: readonly TreeField[],
  rowsByField: ReadonlyMap<string, readonly (readonly LanceScanValue[])[]>,
): readonly (ReadonlyMap<string, LanceScanValue>)[] {
  const columns = fields.map((field) => {
    const rows = rowsByField.get(field.name);
    if (rows === undefined) throw new LanceError('INTERNAL_ERROR', 'Fragment-tree list column is missing');
    const values = rows[rowIndex];
    if (values === undefined) throw new LanceError('CORRUPT_FILE', 'Fragment-tree list row is missing');
    return { name: field.name, values };
  });
  const length = columns[0]?.values.length ?? 0;
  if (columns.some((column) => column.values.length !== length)) {
    throw new LanceError('CORRUPT_FILE', 'Fragment-tree struct fields have different list lengths');
  }
  return Array.from({ length }, (_unused, entryIndex) => new Map(
    columns.map((column) => [column.name, column.values[entryIndex]!]),
  ));
}

export async function readLanceFragmentTreeLeaf(
  reader: LanceFileReader,
): Promise<readonly LanceManifestFragment[]> {
  if (reader.numRows > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Fragment-tree leaf has too many rows for this runtime');
  }
  const root = validateRootSchema(reader);
  const fileItem = fieldForName(reader, root.files.id, 'item');
  validateDataFileSchema(reader, fileItem, 'item');
  const overlayItem = fieldForName(reader, root.overlays.id, 'item');
  const overlayColumns = validateOverlaySchema(reader, overlayItem);
  const overlayMetadataFields = [overlayColumns.metadata];
  const leafColumns = findPhysicalColumnIndices(reader);
  const ids: bigint[] = [];
  const fragmentMetadata: Uint8Array[] = [];
  for await (const value of reader.streamPrimitiveColumn(requireColumnIndex(root.id, leafColumns), 'uint64')) {
    ids.push(requireBigInt(value, 'id'));
  }
  for await (const value of reader.streamPrimitiveColumn(
    requireColumnIndex(root.fragmentMeta, leafColumns),
    'binary',
  )) {
    fragmentMetadata.push(requireBytes(value, 'fragment_meta'));
  }
  if (ids.length !== fragmentMetadata.length || BigInt(ids.length) !== reader.numRows) {
    throw new LanceError('CORRUPT_FILE', 'Fragment-tree leaf columns have different row counts');
  }

  const itemFields = fieldsForParent(reader, fileItem.id);
  const fileRows = await readStructListColumns(reader, root.files, fileItem, itemFields, leafColumns);
  const overlayDataFileRows = await readStructListColumns(
    reader,
    root.overlays,
    overlayColumns.dataFile,
    fieldsForParent(reader, overlayColumns.dataFile.id),
    leafColumns,
  );
  const overlayMetaRows = await readStructListColumns(
    reader,
    root.overlays,
    overlayItem,
    overlayMetadataFields,
    leafColumns,
  );

  const fragments: LanceManifestFragment[] = [];
  for (let rowIndex = 0; rowIndex < ids.length; rowIndex += 1) {
    const files = structRows(rowIndex, itemFields, fileRows).map((values) => makeDataFile(values));
    const overlayDataFiles = structRows(
      rowIndex,
      fieldsForParent(reader, overlayColumns.dataFile.id),
      overlayDataFileRows,
    );
    const overlayMetadata = structRows(rowIndex, overlayMetadataFields, overlayMetaRows);
    if (overlayDataFiles.length !== overlayMetadata.length) {
      throw new LanceError('CORRUPT_FILE', 'Fragment-tree overlay columns have different list lengths');
    }
    const overlays = overlayDataFiles.map((_overlay, index) => ({
      dataFile: makeDataFile(overlayDataFiles[index]!),
      metadataBytes: requireBytes(overlayMetadata[index]!.get('overlay_meta'), 'overlay_meta'),
    }));
    const id = ids[rowIndex]!;
    if (id > 0xffff_ffffn || (rowIndex > 0 && id <= ids[rowIndex - 1]!)) {
      throw new LanceError('CORRUPT_FILE', 'Fragment-tree leaf ids are not strictly increasing uint32 values');
    }
    fragments.push(parseLanceManifestTreeFragment(id, fragmentMetadata[rowIndex]!, files, overlays));
  }
  return fragments;
}
