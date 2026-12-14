import { LanceError } from '../errors.js';
import { LanceFileReader } from '../file/reader.js';
import type { LanceCompressionCodecs } from '../file/compression.js';
import type { LanceFieldDescriptor, LanceSchemaDescriptor } from '../file/descriptor.js';
import { writePrimitiveLanceFile, type LancePrimitiveColumnValue } from '../file/primitive-writer.js';
import type { LancePrimitiveValue } from '../file/primitive-reader.js';
import type { LanceStorage } from '../io/storage.js';
import { concatBytes, encodeProtoBytes, encodeProtoInt32, encodeProtoString, encodeProtoUint } from '../protobuf/writer.js';
import { LanceDataset } from './dataset.js';
import { writeLanceRoaringDeletionVector } from './deletion-vector.js';
import type { LanceManifestDataFile, LanceManifestFragment } from './manifest.js';

export const LANCE_BTREE_PAGE_SIZE = 4096;

export interface LanceBTreeIndexSegment {
  readonly pageLookupPath: string;
  readonly pageLookupContents: Uint8Array;
  readonly pageDataPath: string;
  readonly pageDataContents: Uint8Array;
  readonly metadata: Uint8Array;
}

export interface BuildLanceBTreeIndexOptions {
  readonly compressionCodecs?: LanceCompressionCodecs;
  readonly enableUnstableFileVersion23?: boolean;
  readonly signal?: AbortSignal;
}

interface BTreeEntry {
  readonly value: LancePrimitiveValue;
  readonly rowAddress: bigint;
}

function normalizedDataPath(path: string): string {
  if (
    path.length === 0 || path.includes('\\') || path.startsWith('/') ||
    path.split('/').some((segment) => segment.length === 0 || segment === '.' || segment === '..')
  ) {
    throw new LanceError('CORRUPT_FILE', 'Data file path is not a normalized relative POSIX path');
  }
  return path;
}

function openDataFile(
  storage: LanceStorage,
  dataset: LanceDataset,
  dataFile: LanceManifestDataFile,
) {
  const path = normalizedDataPath(dataFile.path);
  if (dataFile.baseId === undefined) return storage.open(`data/${path}`);
  const base = dataset.manifest.basePaths.find((candidate) => candidate.id === dataFile.baseId);
  if (base === undefined) {
    throw new LanceError('CORRUPT_FILE', `Data file references missing base path ${dataFile.baseId}`);
  }
  if (storage.openBasePath === undefined) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Storage adapter does not support external Lance base paths');
  }
  return storage.openBasePath(base.path, base.isDatasetRoot ? `data/${path}` : path);
}

function isFloatType(logicalType: string): boolean {
  return logicalType === 'halffloat' || logicalType === 'float' || logicalType === 'double';
}

function floatOrderKey(value: number): bigint {
  const bytes = new ArrayBuffer(8);
  const view = new DataView(bytes);
  view.setFloat64(0, value, false);
  const bits = view.getBigUint64(0, false);
  const sign = 1n << 63n;
  const mask = (1n << 64n) - 1n;
  return (bits & sign) !== 0n ? (~bits & mask) : (bits | sign);
}

function compareBytes(left: Uint8Array, right: Uint8Array): number {
  const length = Math.min(left.byteLength, right.byteLength);
  for (let index = 0; index < length; index += 1) {
    if (left[index] !== right[index]) return left[index]! < right[index]! ? -1 : 1;
  }
  return left.byteLength === right.byteLength ? 0 : left.byteLength < right.byteLength ? -1 : 1;
}

function compareStrings(left: string, right: string): number {
  let leftOffset = 0;
  let rightOffset = 0;
  while (leftOffset < left.length && rightOffset < right.length) {
    const leftPoint = left.codePointAt(leftOffset)!;
    const rightPoint = right.codePointAt(rightOffset)!;
    if (leftPoint !== rightPoint) return leftPoint < rightPoint ? -1 : 1;
    leftOffset += leftPoint > 0xffff ? 2 : 1;
    rightOffset += rightPoint > 0xffff ? 2 : 1;
  }
  return leftOffset === left.length ? (rightOffset === right.length ? 0 : -1) : 1;
}

export function compareLanceBTreeValues(
  left: LancePrimitiveValue,
  right: LancePrimitiveValue,
  logicalType: string,
): number {
  if (left === null) return right === null ? 0 : -1;
  if (right === null) return 1;
  if (typeof left === 'number' && typeof right === 'number') {
    if (isFloatType(logicalType)) {
      const leftKey = floatOrderKey(left);
      const rightKey = floatOrderKey(right);
      return leftKey === rightKey ? 0 : leftKey < rightKey ? -1 : 1;
    }
    return left === right ? 0 : left < right ? -1 : 1;
  }
  if (typeof left === 'bigint' && typeof right === 'bigint') {
    return left === right ? 0 : left < right ? -1 : 1;
  }
  if (typeof left === 'boolean' && typeof right === 'boolean') {
    return left === right ? 0 : left ? 1 : -1;
  }
  if (typeof left === 'string' && typeof right === 'string') return compareStrings(left, right);
  if (left instanceof Uint8Array && right instanceof Uint8Array) return compareBytes(left, right);
  throw new LanceError('CORRUPT_FILE', `BTree values do not match logical type ${logicalType}`);
}

function metadataField(id: number, name: string, logicalType: string, nullable: boolean): LanceFieldDescriptor {
  return {
    id,
    parentId: -1,
    name,
    logicalType,
    nullable,
    kind: 'leaf',
    metadata: new Map(),
  };
}

function pageDataSchema(field: LanceFieldDescriptor): LanceSchemaDescriptor {
  return {
    fields: [
      metadataField(0, 'values', field.logicalType, true),
      metadataField(1, 'ids', 'uint64', false),
    ],
    metadata: new Map([['batch_size', new TextEncoder().encode(String(LANCE_BTREE_PAGE_SIZE))]]),
  };
}

function pageLookupSchema(field: LanceFieldDescriptor): LanceSchemaDescriptor {
  return {
    fields: [
      metadataField(0, 'min', field.logicalType, true),
      metadataField(1, 'max', field.logicalType, true),
      metadataField(2, 'null_count', 'uint32', false),
      metadataField(3, 'page_idx', 'uint32', false),
    ],
    metadata: new Map(),
  };
}

function encodeIndexFile(path: string, sizeBytes: bigint): Uint8Array {
  return concatBytes([encodeProtoString(1, path), encodeProtoUint(2, sizeBytes), encodeProtoUint(3, 0n)]);
}

function encodeBTreeMetadata(input: {
  readonly uuid: Uint8Array;
  readonly fieldId: number;
  readonly name: string;
  readonly datasetVersion: bigint;
  readonly fragmentBitmap: Uint8Array;
  readonly pageLookupSizeBytes: bigint;
  readonly pageDataSizeBytes: bigint;
}): Uint8Array {
  const details = concatBytes([
    encodeProtoString(1, 'type.googleapis.com/lance.table.BTreeIndexDetails'),
    encodeProtoBytes(2, new Uint8Array(0)),
  ]);
  return concatBytes([
    encodeProtoBytes(1, encodeProtoBytes(1, input.uuid)),
    encodeProtoInt32(2, input.fieldId),
    encodeProtoString(3, input.name),
    encodeProtoUint(4, input.datasetVersion),
    encodeProtoBytes(5, input.fragmentBitmap),
    encodeProtoBytes(6, details),
    encodeProtoUint(7, 1n),
    encodeProtoUint(8, BigInt(Date.now())),
    encodeProtoBytes(10, encodeIndexFile('page_lookup.lance', input.pageLookupSizeBytes)),
    encodeProtoBytes(10, encodeIndexFile('page_data.lance', input.pageDataSizeBytes)),
  ]);
}

function pushNullRows(
  fragment: LanceManifestFragment,
  deleted: { has(rowOffset: bigint): boolean },
  field: LanceFieldDescriptor,
  entries: BTreeEntry[],
): void {
  if (!field.nullable) {
    throw new LanceError('CORRUPT_FILE', `Fragment ${fragment.id} has no data for required field ${field.id}`);
  }
  for (let rowOffset = 0n; rowOffset < fragment.physicalRows; rowOffset += 1n) {
    if (!deleted.has(rowOffset)) entries.push({ value: null, rowAddress: (fragment.id << 32n) | rowOffset });
  }
}

export async function buildLanceBTreeIndexSegment(
  storage: LanceStorage,
  dataset: LanceDataset,
  field: LanceFieldDescriptor,
  input: {
    readonly uuid: { readonly text: string; readonly bytes: Uint8Array };
    readonly name: string;
  },
  options: BuildLanceBTreeIndexOptions,
): Promise<LanceBTreeIndexSegment> {
  const entries: BTreeEntry[] = [];
  const coveredFragments: bigint[] = [];

  for (const fragment of dataset.manifest.fragments) {
    options.signal?.throwIfAborted();
    if (fragment.id > 0xffff_ffffn || fragment.physicalRows > 0x1_0000_0000n) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'BTree physical row addresses require uint32 fragment and row offsets');
    }
    if (fragment.overlays.length > 0) continue;
    const deleted = await dataset.getFragmentDeletionVector(fragment.id, options);
    const matchingFiles = fragment.files.filter((dataFile) => dataFile.fieldIds.includes(field.id));
    if (matchingFiles.length > 1) {
      throw new LanceError('CORRUPT_FILE', `Fragment ${fragment.id} maps field ${field.id} more than once`);
    }
    const dataFile = matchingFiles[0];
    if (dataFile === undefined) {
      pushNullRows(fragment, deleted, field, entries);
      coveredFragments.push(fragment.id);
      continue;
    }
    const fieldIndex = dataFile.fieldIds.indexOf(field.id);
    const columnIndex = dataFile.columnIndices[fieldIndex];
    if (columnIndex === undefined || columnIndex < 0) continue;
    if (dataFile.fileMajorVersion !== 2) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'BTree creation currently reads Lance 2.x data files');
    }
    const file = await openDataFile(storage, dataset, dataFile);
    try {
      const reader = await LanceFileReader.open(file, {
        ...(options.signal === undefined ? {} : { signal: options.signal }),
        ...(options.compressionCodecs === undefined ? {} : { compressionCodecs: options.compressionCodecs }),
        ...(options.enableUnstableFileVersion23 ? { enableUnstableFileVersion23: true } : {}),
      });
      const storedField = reader.schema.fields.find((candidate) => candidate.id === field.id);
      if (storedField === undefined || storedField.kind !== 'leaf' || storedField.parentId !== -1 ||
          storedField.logicalType !== field.logicalType) {
        throw new LanceError('CORRUPT_FILE', `Field ${field.id} does not match its stored Lance data column`);
      }
      let rowOffset = 0n;
      for await (const value of reader.streamPrimitiveColumn(columnIndex, field.logicalType)) {
        options.signal?.throwIfAborted();
        if (rowOffset >= fragment.physicalRows) {
          throw new LanceError('CORRUPT_FILE', `Field ${field.id} has more values than fragment ${fragment.id}`);
        }
        if (value === null && !field.nullable) {
          throw new LanceError('CORRUPT_FILE', `Required field ${field.id} contains a null value`);
        }
        if (!deleted.has(rowOffset)) {
          entries.push({ value, rowAddress: (fragment.id << 32n) | rowOffset });
        }
        rowOffset += 1n;
      }
      if (rowOffset !== fragment.physicalRows) {
        throw new LanceError('CORRUPT_FILE', `Field ${field.id} value count does not match fragment ${fragment.id}`);
      }
      coveredFragments.push(fragment.id);
    } finally {
      await file.close?.();
    }
  }

  entries.sort((left, right) =>
    compareLanceBTreeValues(left.value, right.value, field.logicalType) ||
    (left.rowAddress === right.rowAddress ? 0 : left.rowAddress < right.rowAddress ? -1 : 1));

  const values: LancePrimitiveColumnValue[] = [];
  const ids: LancePrimitiveColumnValue[] = [];
  const min: LancePrimitiveColumnValue[] = [];
  const max: LancePrimitiveColumnValue[] = [];
  const nullCount: LancePrimitiveColumnValue[] = [];
  const pageIdx: LancePrimitiveColumnValue[] = [];
  for (let start = 0, page = 0; start < entries.length; start += LANCE_BTREE_PAGE_SIZE, page += 1) {
    if (page > 0xffff_ffff) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'BTree page count exceeds the uint32 page index range');
    }
    const end = Math.min(entries.length, start + LANCE_BTREE_PAGE_SIZE);
    let firstNonNull: LancePrimitiveValue | null = null;
    let lastNonNull: LancePrimitiveValue | null = null;
    let pageNullCount = 0;
    for (let index = start; index < end; index += 1) {
      const entry = entries[index]!;
      values.push(entry.value);
      ids.push(entry.rowAddress);
      if (entry.value === null) pageNullCount += 1;
      else {
        if (firstNonNull === null) firstNonNull = entry.value;
        lastNonNull = entry.value;
      }
    }
    min.push(firstNonNull);
    max.push(lastNonNull);
    nullCount.push(pageNullCount);
    pageIdx.push(page);
  }

  const pageDataContents = writePrimitiveLanceFile({
    schema: pageDataSchema(field),
    columns: [{ fieldId: 0, values }, { fieldId: 1, values: ids }],
    version: { major: 2, minor: 2 },
  });
  const pageLookupContents = writePrimitiveLanceFile({
    schema: pageLookupSchema(field),
    columns: [
      { fieldId: 0, values: min },
      { fieldId: 1, values: max },
      { fieldId: 2, values: nullCount },
      { fieldId: 3, values: pageIdx },
    ],
    version: { major: 2, minor: 2 },
  });
  const pageLookupPath = `_indices/${input.uuid.text}/page_lookup.lance`;
  const pageDataPath = `_indices/${input.uuid.text}/page_data.lance`;
  const metadata = encodeBTreeMetadata({
    uuid: input.uuid.bytes,
    fieldId: field.id,
    name: input.name,
    datasetVersion: dataset.version,
    fragmentBitmap: writeLanceRoaringDeletionVector(coveredFragments),
    pageLookupSizeBytes: BigInt(pageLookupContents.byteLength),
    pageDataSizeBytes: BigInt(pageDataContents.byteLength),
  });
  return { pageLookupPath, pageLookupContents, pageDataPath, pageDataContents, metadata };
}

export function lanceBTreeIndexName(field: LanceFieldDescriptor): string {
  return `${field.name}_idx`;
}
