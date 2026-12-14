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
import type { LanceManifestDataFile } from './manifest.js';
import { compareLanceBTreeValues } from './btree-index.js';
import { writeLanceRowAddrTreeMap } from './row-addr-tree-map.js';

export interface LanceBitmapIndexSegment {
  readonly filePath: string;
  readonly fileContents: Uint8Array;
  readonly metadata: Uint8Array;
}

export interface BuildLanceBitmapIndexOptions {
  readonly compressionCodecs?: LanceCompressionCodecs;
  readonly enableUnstableFileVersion23?: boolean;
  readonly signal?: AbortSignal;
}

interface BitmapValue {
  readonly value: LancePrimitiveValue;
  readonly offsetsByFragment: Map<bigint, bigint[]>;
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

function openDataFile(storage: LanceStorage, dataset: LanceDataset, dataFile: LanceManifestDataFile) {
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

function bitmapValueKey(value: LancePrimitiveValue): string {
  if (value === null) return 'null';
  if (typeof value === 'number') return `number:${value === 0 ? '0' : String(value)}`;
  if (typeof value === 'bigint') return `bigint:${value}`;
  if (typeof value === 'boolean') return `boolean:${value}`;
  if (typeof value === 'string') return `string:${value}`;
  return `binary:${Array.from(value, (byte) => byte.toString(16).padStart(2, '0')).join('')}`;
}

function addBitmapValue(
  values: Map<string, BitmapValue>,
  value: LancePrimitiveValue,
  fragmentId: bigint,
  rowOffset: bigint,
): void {
  const key = bitmapValueKey(value);
  let bitmap = values.get(key);
  if (bitmap === undefined) {
    bitmap = { value, offsetsByFragment: new Map() };
    values.set(key, bitmap);
  }
  const offsets = bitmap.offsetsByFragment.get(fragmentId) ?? [];
  offsets.push(rowOffset);
  bitmap.offsetsByFragment.set(fragmentId, offsets);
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

function bitmapSchema(field: LanceFieldDescriptor): LanceSchemaDescriptor {
  return {
    fields: [
      metadataField(0, 'keys', field.logicalType, true),
      metadataField(1, 'bitmaps', 'binary', true),
    ],
    metadata: new Map(),
  };
}

function encodeIndexFile(path: string, sizeBytes: bigint): Uint8Array {
  return concatBytes([encodeProtoString(1, path), encodeProtoUint(2, sizeBytes), encodeProtoUint(3, 0n)]);
}

function encodeBitmapMetadata(input: {
  readonly uuid: Uint8Array;
  readonly fieldId: number;
  readonly name: string;
  readonly datasetVersion: bigint;
  readonly fragmentBitmap: Uint8Array;
  readonly fileSizeBytes: bigint;
}): Uint8Array {
  const details = concatBytes([
    encodeProtoString(1, 'type.googleapis.com/lance.table.BitmapIndexDetails'),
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
    encodeProtoBytes(10, encodeIndexFile('bitmap_page_lookup.lance', input.fileSizeBytes)),
  ]);
}

export async function buildLanceBitmapIndexSegment(
  storage: LanceStorage,
  dataset: LanceDataset,
  field: LanceFieldDescriptor,
  input: {
    readonly uuid: { readonly text: string; readonly bytes: Uint8Array };
    readonly name: string;
  },
  options: BuildLanceBitmapIndexOptions,
): Promise<LanceBitmapIndexSegment> {
  const values = new Map<string, BitmapValue>();
  const coveredFragments: bigint[] = [];

  for (const fragment of dataset.manifest.fragments) {
    options.signal?.throwIfAborted();
    if (fragment.id > 0xffff_ffffn || fragment.physicalRows > 0x1_0000_0000n) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Bitmap physical row addresses require uint32 fragment and row offsets');
    }
    if (fragment.overlays.length > 0) continue;
    const deleted = await dataset.getFragmentDeletionVector(fragment.id, options);
    const matchingFiles = fragment.files.filter((dataFile) => dataFile.fieldIds.includes(field.id));
    if (matchingFiles.length > 1) {
      throw new LanceError('CORRUPT_FILE', `Fragment ${fragment.id} maps field ${field.id} more than once`);
    }
    const dataFile = matchingFiles[0];
    if (dataFile === undefined) {
      if (!field.nullable) {
        throw new LanceError('CORRUPT_FILE', `Fragment ${fragment.id} has no data for required field ${field.id}`);
      }
      for (let rowOffset = 0n; rowOffset < fragment.physicalRows; rowOffset += 1n) {
        if (!deleted.has(rowOffset)) addBitmapValue(values, null, fragment.id, rowOffset);
      }
      coveredFragments.push(fragment.id);
      continue;
    }
    const fieldIndex = dataFile.fieldIds.indexOf(field.id);
    const columnIndex = dataFile.columnIndices[fieldIndex];
    if (columnIndex === undefined || columnIndex < 0) continue;
    if (dataFile.fileMajorVersion !== 2) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Bitmap creation currently reads Lance 2.x data files');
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
        if (!deleted.has(rowOffset)) addBitmapValue(values, value, fragment.id, rowOffset);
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

  const sortedValues = [...values.values()].sort((left, right) =>
    compareLanceBTreeValues(left.value, right.value, field.logicalType));
  const keys: LancePrimitiveColumnValue[] = [];
  const bitmaps: LancePrimitiveColumnValue[] = [];
  for (const item of sortedValues) {
    keys.push(item.value);
    bitmaps.push(writeLanceRowAddrTreeMap(item.offsetsByFragment));
  }
  const fileContents = writePrimitiveLanceFile({
    schema: bitmapSchema(field),
    columns: [{ fieldId: 0, values: keys }, { fieldId: 1, values: bitmaps }],
    version: { major: 2, minor: 2 },
  });
  const filePath = `_indices/${input.uuid.text}/bitmap_page_lookup.lance`;
  const metadata = encodeBitmapMetadata({
    uuid: input.uuid.bytes,
    fieldId: field.id,
    name: input.name,
    datasetVersion: dataset.version,
    fragmentBitmap: writeLanceRoaringDeletionVector(coveredFragments),
    fileSizeBytes: BigInt(fileContents.byteLength),
  });
  return { filePath, fileContents, metadata };
}

export function lanceBitmapIndexName(field: LanceFieldDescriptor): string {
  return `${field.name}_idx`;
}
