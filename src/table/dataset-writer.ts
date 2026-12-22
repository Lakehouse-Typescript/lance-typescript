import {
  Binary,
  BinaryView,
  Bool,
  Date_,
  DateUnit,
  Decimal,
  Dictionary,
  Duration,
  Field as ArrowField,
  FixedSizeBinary,
  FixedSizeList,
  Float,
  Int,
  LargeBinary,
  LargeList,
  LargeUtf8,
  List,
  Map_,
  Null,
  RecordBatch,
  Struct,
  Table,
  Precision,
  Time,
  TimeUnit,
  Timestamp,
  Utf8,
  Utf8View,
  Vector,
  type DataType as ArrowDataType,
  type Vector as ArrowVector,
} from 'apache-arrow';
import { LanceError } from '../errors.js';
import { uuidV4 } from '../uuid.js';
import { lanceLogicalTypeUsesDecimal32Or64, parseLanceDecimalType } from '../file/decimal.js';
import { encodeLanceJsonText } from './jsonb.js';
import type {
  LanceFieldDescriptor,
  LanceSchemaDescriptor,
} from '../file/descriptor.js';
import { FIXED_SIZE_LIST_ITEM_NULLABILITY_METADATA_KEY } from '../file/fixed-size-list.js';
import { copyEncodedLanceFieldDescriptorFields } from '../file/descriptor.js';
import type { LanceFileVersion } from '../file/footer.js';
import type { LanceCompressionCodecs, LanceCompressionEncoders } from '../file/compression.js';
import { LanceFileReader } from '../file/reader.js';
import { encodeLanceFieldDescriptor } from '../file/writer.js';
import type { RandomAccessFile } from '../io/random-access-file.js';
import {
  isPackedStructField,
  primitivePhysicalColumnFields,
  writePrimitiveLanceFile,
  writePrimitiveLanceFileToSink,
  type LancePrimitiveColumnInput,
  type LancePrimitiveColumnValue,
  type WritePrimitiveLanceFileInput,
} from '../file/primitive-writer.js';
import type { LancePrimitiveValue } from '../file/primitive-reader.js';
import type { LanceWritableStorage } from '../io/storage.js';
import { writeVerifiedLanceFile } from '../io/immutable-file.js';
import { storageForLanceBranch } from '../io/branch-storage.js';
import { readExact } from '../io/random-access-file.js';
import {
  concatBytes,
  encodeProtoBytes,
  encodeProtoInt32,
  encodeProtoString,
  encodeProtoUint,
} from '../protobuf/writer.js';
import { asBytes, asInteger, asString, readPackedVarints, readProtoFields } from '../protobuf/wire.js';
import type { LanceExternalManifestStore } from './external-manifest-store.js';
import {
  manifestNamingSchemeForStore,
  resolveExternalManifestPath,
} from './external-manifest-store.js';
import {
  DEFAULT_MAX_DELETION_FILE_BYTES,
  LanceDataset,
  type LanceScanValue,
} from './dataset.js';
import { parseLanceIndexSection } from './index-section.js';
import type { LanceIndexMetadata } from './index-section.js';
import {
  parseLanceRoaringDeletionVector,
  writeLanceRoaringDeletionVector,
} from './deletion-vector.js';
import {
  encodeLanceManifestDataFile,
  encodeLanceManifestFragment,
  writeLanceManifestFile,
} from './manifest-writer.js';
import {
  assertLanceWritableManifest,
  type LanceFragmentTreeMutation,
  getLanceManifestFragmentOverlays,
  getEncodedLanceManifestFragmentFields,
  type LanceManifest,
  type LanceManifestBasePath,
  type LanceManifestDataFile,
  type LanceManifestFragment,
  type LanceManifestFragmentTree,
} from './manifest.js';
import { writeLanceFragmentTreeSnapshot } from './fragment-tree-writer.js';
import {
  writeLanceRowDatasetVersionRunSequence,
  writeLanceRowDatasetVersionSequence,
  writeLanceRowIdSequence,
  writeLanceRowIdRangeSequence,
} from './row-lineage.js';
import { formatLanceManifestPath, parseLanceExternalManifestPath } from './version-path.js';
import { buildLanceBTreeIndexSegment, lanceBTreeIndexName } from './btree-index.js';
import { buildLanceBitmapIndexSegment, lanceBitmapIndexName } from './bitmap-index.js';
import {
  buildLanceBloomFilterIndexSegment,
  lanceBloomFilterIndexName,
  readLanceBloomFilterParameters,
  type LanceBloomFilterParameters,
} from './bloomfilter-index.js';
import { buildLanceZoneMapSegment, zoneMapIndexName } from './zone-map-index.js';
import { prepareLanceZoneWriteSeeds, type LanceZoneWriteSeedSettings } from './zone-write-seeds.js';
import {
  DEFAULT_LANCE_FTS_TARGET_PARTITION_BYTES,
  LanceFtsIndexSegmentBuilder,
} from './fts-index-writer.js';
import type { LanceFtsBaseTokenizer, LanceFtsTokenizerOptions } from './fts-tokenizer.js';
import { resolveLanceFtsTokenizerOptions, tokenizeLanceBaseText } from './fts-tokenizer.js';
import {
  buildLanceIvfSqIndexSegment,
  buildLanceIvfPqIndexSegment,
  buildLanceIvfFlatIndexSegment,
  buildLanceIvfRqIndexSegment,
  type LanceHnswBuildParams,
  type LanceRqRotationType,
  type LanceVectorIndexRow,
} from './vector-index-writer.js';
import { normalizeLancePcaParams, type LancePcaParams } from './vector-pca.js';
import { readLanceIvfRqPcaModel, type LanceVectorMetric } from './vector-index-search.js';
import { MAX_NESTED_REPEATED_FIELD_DEPTH } from '../structure-limits.js';

type LanceWritableColumnValue = LancePrimitiveColumnValue;
const MAX_ROW_ID = 0xffff_ffff_ffff_ffffn;

function bfloat16BytesToNumber(value: Uint8Array): number {
  if (value.byteLength !== 2) return Number.NaN;
  const bits = new DataView(value.buffer, value.byteOffset, 2).getUint16(0, true);
  const view = new DataView(new ArrayBuffer(4));
  view.setUint32(0, bits << 16, true);
  return view.getFloat32(0, true);
}

function indexVector(value: unknown, itemType: string, dimension: number): readonly number[] | null | undefined {
  if (value === null) return null;
  if (!Array.isArray(value) || value.length !== dimension) return undefined;
  if (itemType === 'lance.bfloat16') {
    const vector: number[] = [];
    for (const item of value) {
      if (!(item instanceof Uint8Array)) return undefined;
      const number = bfloat16BytesToNumber(item);
      if (!Number.isFinite(number)) return undefined;
      vector.push(number);
    }
    return vector;
  }
  for (const item of value) if (typeof item !== 'number' || !Number.isFinite(item)) return undefined;
  return value as readonly number[];
}

function fileVersionReadOptions(options: {
  readonly fileVersion?: LanceFileVersion;
  readonly enableUnstableFileVersion23?: boolean;
}): { readonly enableUnstableFileVersion23?: boolean } {
  const enabled = options.enableUnstableFileVersion23;
  if (enabled !== undefined && typeof enabled !== 'boolean') {
    throw new LanceError('INVALID_ARGUMENT', 'The enableUnstableFileVersion23 option must be a boolean');
  }
  const writesVersion23 = options.fileVersion?.major === 2 && options.fileVersion.minor === 3;
  if (writesVersion23 && enabled === false) {
    throw new LanceError('INVALID_ARGUMENT', 'Lance 2.3 requires enableUnstableFileVersion23 to be enabled');
  }
  return enabled === undefined && !writesVersion23 ? {} : { enableUnstableFileVersion23: enabled ?? true };
}

function datasetOpenOptions(options: {
  readonly branch?: string;
  readonly signal?: AbortSignal;
  readonly enableUnstableDataOverlayFiles?: boolean;
  readonly compressionCodecs?: LanceCompressionCodecs;
  readonly fileVersion?: LanceFileVersion;
  readonly enableUnstableFileVersion23?: boolean;
  readonly externalManifestStore?: LanceExternalManifestStore;
  readonly enableUnstableFragmentTrees?: boolean;
}) {
  return {
    ...(options.branch === undefined ? {} : { branch: options.branch }),
    ...(options.signal === undefined ? {} : { signal: options.signal }),
    ...(options.enableUnstableDataOverlayFiles === undefined
      ? {}
      : { enableUnstableDataOverlayFiles: options.enableUnstableDataOverlayFiles }),
    ...(options.enableUnstableFragmentTrees === undefined
      ? {}
      : { enableUnstableFragmentTrees: options.enableUnstableFragmentTrees }),
    ...(options.compressionCodecs === undefined ? {} : { compressionCodecs: options.compressionCodecs }),
    ...fileVersionReadOptions(options),
    ...(options.externalManifestStore === undefined
      ? {}
      : { externalManifestStore: options.externalManifestStore }),
  };
}

function openPublishedLanceDataset(
  storage: LanceWritableStorage,
  openOptions: ReturnType<typeof datasetOpenOptions>,
  version: bigint,
): Promise<LanceDataset> {
  // A published version remains available even if cancellation arrives during publication.
  const { signal: _signal, ...options } = openOptions;
  return LanceDataset.open(storage, { ...options, version });
}

async function openWritableLanceDataset(
  storage: LanceWritableStorage,
  options: ReturnType<typeof datasetOpenOptions>,
): Promise<LanceDataset> {
  const dataset = await LanceDataset.open(storage, options);
  assertLanceWritableManifest(dataset.manifest);
  return dataset;
}

export interface LanceExternalManifestOptions {
  readonly externalManifestStore?: LanceExternalManifestStore;
}

export interface LanceDatasetWriteOptions extends LanceExternalManifestOptions {
  /** Allows operations and their returned datasets to read Lance 2.3 files. */
  readonly enableUnstableFileVersion23?: boolean;
}

interface LanceVersionPrecondition {
  /** Require this version to be current and fail if another commit wins. */
  readonly expectedVersion?: bigint;
}

function validateExpectedVersion(version: bigint | undefined): void {
  if (version !== undefined && (typeof version !== 'bigint' || version < 1n)) {
    throw new LanceError('INVALID_ARGUMENT', 'Expected Lance dataset version must be a positive bigint');
  }
}

function requireExpectedVersion(version: bigint | undefined, current: LanceDataset): void {
  if (version !== undefined && current.version !== version) {
    throw new LanceError('CONFLICT', `Expected Lance dataset version ${version}, found ${current.version}`);
  }
}

function requireUnchangedVersion(version: bigint | undefined): void {
  if (version !== undefined) {
    throw new LanceError('CONFLICT', 'Lance dataset version changed before commit');
  }
}

interface LanceManifestPublishOptions extends LanceExternalManifestOptions {
  readonly branch?: string;
  readonly signal?: AbortSignal;
}

async function manifestBytesMatch(
  storage: LanceWritableStorage,
  path: string,
  contents: Uint8Array,
): Promise<boolean> {
  const file = await storage.open(path);
  try {
    if (file.size !== BigInt(contents.byteLength)) return false;
    const existing = await readExact(file, 0n, contents.byteLength);
    for (let index = 0; index < contents.byteLength; index += 1) {
      if (existing[index] !== contents[index]) return false;
    }
    return true;
  } finally {
    await file.close?.();
  }
}

function isMissingManifest(error: unknown, depth = 0): boolean {
  if (error instanceof LanceError && error.lanceCode === 'NOT_FOUND') return true;
  if (typeof error !== 'object' || error === null) return false;
  const failure = error as { readonly code?: unknown; readonly name?: unknown; readonly status?: unknown;
    readonly statusCode?: unknown; readonly cause?: unknown };
  return failure.code === 'ENOENT' || failure.code === 'NoSuchKey' || failure.code === 'NotFound' ||
    failure.name === 'NoSuchKey' || failure.name === 'NotFound' ||
    failure.status === 404 || failure.statusCode === 404 ||
    (depth < 4 && failure.cause !== undefined && isMissingManifest(failure.cause, depth + 1));
}

async function writeManifestAtPath(
  storage: LanceWritableStorage,
  path: string,
  contents: Uint8Array,
): Promise<void> {
  if (await writeVerifiedLanceFile(storage, path, contents)) return;
  if (!await manifestBytesMatch(storage, path, contents)) {
    throw new LanceError('CORRUPT_FILE', 'An existing Lance manifest path contains different bytes');
  }
}

async function publishLanceManifest(
  storage: LanceWritableStorage,
  version: bigint,
  naming: 'direct' | 'inverted',
  manifestBytes: Uint8Array,
  options: LanceManifestPublishOptions,
): Promise<boolean> {
  options.signal?.throwIfAborted();
  const canonicalPath = formatLanceManifestPath(version, naming);
  const externalManifestStore = options.externalManifestStore;
  if (externalManifestStore === undefined) {
    try {
      if (await storage.writeIfAbsent(canonicalPath, manifestBytes)) return true;
    } catch (error) {
      // A cloud write can succeed before its response is lost. Only acknowledge
      // the commit when the stored manifest is exactly the one we published.
      try {
        if (await manifestBytesMatch(storage, canonicalPath, manifestBytes)) return true;
      } catch {
        // Preserve the original write error when the outcome cannot be verified.
      }
      throw error;
    }
    try {
      return await manifestBytesMatch(storage, canonicalPath, manifestBytes);
    } catch (error) {
      if (isMissingManifest(error)) return false;
      throw error;
    }
  }

  const branchPrefix = options.branch === undefined || options.branch === 'main'
    ? ''
    : `tree/${options.branch}/`;
  const stagedPath = `${branchPrefix}${canonicalPath}-${uuidV4().text}`;
  if (!await writeVerifiedLanceFile(storage, stagedPath, manifestBytes)) {
    throw new LanceError('IO_FAILURE', 'Generated staged Lance manifest path already exists');
  }
  if (options.signal?.aborted) {
    try {
      await storage.deleteIfExists?.(stagedPath);
    } catch {
      // The stage is unreferenced until the catalog creates the version.
    }
    options.signal.throwIfAborted();
  }
  let record;
  try {
    record = await externalManifestStore.createVersion({
      version,
      manifestPath: stagedPath,
      manifestSize: BigInt(manifestBytes.byteLength),
      namingScheme: manifestNamingSchemeForStore(naming),
      ...(options.branch === undefined ? {} : { branch: options.branch }),
    });
  } catch (error) {
    if (!(error instanceof LanceError) || error.lanceCode !== 'CONFLICT') throw error;
    try {
      const existing = await externalManifestStore.getVersion(version, options.branch);
      if (existing.version !== version) throw error;
      if (resolveExternalManifestPath(storage, existing.manifestPath) === stagedPath) {
        record = existing;
      } else {
        try {
          await storage.deleteIfExists?.(stagedPath);
        } catch {
          // The catalog owns a different stage, so this one is unreferenced.
        }
        return false;
      }
    } catch {
      // The catalog could have registered this stage before reporting a conflict.
      throw error;
    }
  }

  if (record.version !== version) {
    throw new LanceError('CORRUPT_FILE', 'External manifest store reserved a different version');
  }
  const recordedPath = resolveExternalManifestPath(storage, record.manifestPath);
  const parsedPath = parseLanceExternalManifestPath(recordedPath);
  if (parsedPath === undefined || parsedPath.version !== version) {
    throw new LanceError('CORRUPT_FILE', 'External manifest store returned a path for a different version');
  }
  await writeManifestAtPath(storage, recordedPath, manifestBytes);
  await writeManifestAtPath(storage, canonicalPath, manifestBytes);
  if (recordedPath !== stagedPath) await storage.deleteIfExists?.(stagedPath);
  return true;
}

interface ArrowSchemaConversion {
  readonly schema: LanceSchemaDescriptor;
  readonly rootFields: readonly { readonly arrow: ArrowField; readonly descriptor: LanceFieldDescriptor }[];
}

function metadataBytes(metadata: ReadonlyMap<string, string>): ReadonlyMap<string, Uint8Array> {
  const encoded = new Map<string, Uint8Array>();
  for (const [key, value] of metadata) encoded.set(key, new TextEncoder().encode(value));
  return encoded;
}

function arrowTimeUnit(unit: TimeUnit): string {
  switch (unit) {
    case TimeUnit.SECOND: return 's';
    case TimeUnit.MILLISECOND: return 'ms';
    case TimeUnit.MICROSECOND: return 'us';
    case TimeUnit.NANOSECOND: return 'ns';
    default: throw new LanceError('INVALID_ARGUMENT', 'Arrow time unit is invalid');
  }
}

function arrowPrimitiveType(type: ArrowDataType): string {
  if (type instanceof Dictionary) {
    return arrowPrimitiveType(type.dictionary);
  }
  if (type instanceof Null) return 'null';
  if (type instanceof Bool) return 'bool';
  if (type instanceof Int && [8, 16, 32, 64].includes(type.bitWidth)) {
    return `${type.isSigned ? 'int' : 'uint'}${type.bitWidth}`;
  }
  if (type instanceof Float) {
    switch (type.precision) {
      case Precision.HALF: return 'halffloat';
      case Precision.SINGLE: return 'float';
      case Precision.DOUBLE: return 'double';
    }
  }
  if (type instanceof Utf8 || type instanceof Utf8View) return 'string';
  if (type instanceof LargeUtf8) return 'large_string';
  if (type instanceof Binary || type instanceof BinaryView) return 'binary';
  if (type instanceof LargeBinary) return 'large_binary';
  if (type instanceof Date_) {
    if (type.unit === DateUnit.DAY) return 'date32:day';
    if (type.unit === DateUnit.MILLISECOND) return 'date64:ms';
  }
  if (type instanceof Time) return `time${type.bitWidth}:${arrowTimeUnit(type.unit)}`;
  if (type instanceof Timestamp) return `timestamp:${arrowTimeUnit(type.unit)}:${type.timezone || '-'}`;
  if (type instanceof Duration) return `duration:${arrowTimeUnit(type.unit)}`;
  if (type instanceof Decimal) {
    const logicalType = `decimal:${type.bitWidth}:${type.precision}:${type.scale}`;
    parseLanceDecimalType(logicalType, 'INVALID_ARGUMENT');
    return logicalType;
  }
  if (type instanceof FixedSizeBinary) return `fixed_size_binary:${type.byteWidth}`;
  throw new LanceError('UNSUPPORTED_FEATURE', `Arrow table creation does not support ${type.toString()}`);
}

function arrowFieldLogicalType(field: ArrowField): string {
  const extensionName = field.metadata.get('ARROW:extension:name');
  if (extensionName === 'lance.json') {
    if (!(field.type instanceof LargeBinary)) {
      throw new LanceError('INVALID_ARGUMENT', 'Lance JSON fields require LargeBinary JSONB values');
    }
    return 'json';
  }
  if (extensionName === 'arrow.json') {
    if (!(field.type instanceof Utf8) && !(field.type instanceof Utf8View) &&
        !(field.type instanceof LargeUtf8)) {
      throw new LanceError('INVALID_ARGUMENT', 'Arrow JSON text fields require Utf8, Utf8View, or LargeUtf8 values');
    }
    return 'json';
  }
  if (field.type instanceof FixedSizeList) {
    return `fixed_size_list:${arrowFieldLogicalType(field.type.valueField)}:${field.type.listSize}`;
  }
  if (field.type instanceof FixedSizeBinary && field.type.byteWidth === 2 &&
      field.metadata.get('ARROW:extension:name') === 'lance.bfloat16') {
    return 'lance.bfloat16';
  }
  return arrowPrimitiveType(field.type);
}

function arrowFixedSizeListLogicalType(field: ArrowField): string {
  if (!(field.type instanceof FixedSizeList)) {
    throw new LanceError('INTERNAL_ERROR', 'Arrow FixedSizeList schema conversion requires a FixedSizeList field');
  }
  let scalarField = field;
  while (scalarField.type instanceof FixedSizeList) scalarField = scalarField.type.valueField;
  const scalarLogicalType = arrowFieldLogicalType(scalarField);
  if (scalarLogicalType === 'string' || scalarLogicalType === 'large_string' || scalarLogicalType === 'binary' ||
      scalarLogicalType === 'large_binary' || scalarLogicalType === 'json') {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Arrow FixedSizeList creation requires fixed-width primitive items');
  }
  return arrowFieldLogicalType(field);
}

function arrowField(
  field: ArrowField,
  id: number,
  parentId: number,
  kind: LanceFieldDescriptor['kind'],
  logicalType: string,
): LanceFieldDescriptor {
  const fieldMetadata = new Map(field.metadata);
  if (fieldMetadata.get('ARROW:extension:name') === 'arrow.json') {
    fieldMetadata.set('ARROW:extension:name', 'lance.json');
  }
  if (field.type instanceof FixedSizeList) {
    const itemNullability: string[] = [];
    let itemType: ArrowDataType = field.type;
    while (itemType instanceof FixedSizeList) {
      itemNullability.push(itemType.valueField.nullable ? '1' : '0');
      itemType = itemType.valueType;
    }
    fieldMetadata.set(FIXED_SIZE_LIST_ITEM_NULLABILITY_METADATA_KEY, itemNullability.join(','));
  }
  return {
    id,
    parentId,
    name: field.name,
    logicalType,
    nullable: field.nullable,
    kind,
    metadata: metadataBytes(fieldMetadata),
  };
}

function appendArrowListChild(
  field: ArrowField,
  parentId: number,
  fields: LanceFieldDescriptor[],
  allocateId: () => number,
): void {
  if (field.type instanceof List || field.type instanceof LargeList) {
    const id = allocateId();
    const descriptor = arrowField(
      field,
      id,
      parentId,
      'repeated',
      field.type instanceof LargeList ? 'large_list' : 'list',
    );
    fields.push(descriptor);
    appendArrowListChild(field.type.valueField, id, fields, allocateId);
    return;
  }
  if (field.type instanceof Struct) {
    appendArrowStructChild(field, parentId, fields, allocateId);
    return;
  }
  if (field.type instanceof FixedSizeList) {
    const id = allocateId();
    fields.push(arrowField(
      field,
      id,
      parentId,
      'leaf',
      arrowFixedSizeListLogicalType(field),
    ));
    return;
  }
  if (field.type instanceof Map_) {
    appendArrowMapField(field, parentId, fields, allocateId);
    return;
  }
  const id = allocateId();
  fields.push(arrowField(field, id, parentId, 'leaf', arrowFieldLogicalType(field)));
}

function appendArrowMapEntries(
  field: ArrowField,
  parentId: number,
  fields: LanceFieldDescriptor[],
  allocateId: () => number,
): void {
  if (!(field.type instanceof Struct) || field.type.children.length !== 2 ||
      field.type.children[0]!.name !== 'key' || field.type.children[1]!.name !== 'value' ||
      field.nullable || field.type.children[0]!.nullable) {
    throw new LanceError('INVALID_ARGUMENT', 'Arrow Map entries require a non-nullable key/value Struct');
  }
  const entriesId = allocateId();
  fields.push(arrowField(field, entriesId, parentId, 'parent', 'struct'));
  const [key, value] = field.type.children;
  if (key === undefined || value === undefined || key.nullable) {
    throw new LanceError('INVALID_ARGUMENT', 'Arrow Map entries require a non-nullable key field and value field');
  }
  if (key.type instanceof Null || key.type instanceof Struct || key.type instanceof List ||
      key.type instanceof LargeList || key.type instanceof FixedSizeList || key.type instanceof Map_) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Arrow Map keys currently require primitive scalar types');
  }
  fields.push(arrowField(key, allocateId(), entriesId, 'leaf', arrowFieldLogicalType(key)));
  if (value.type instanceof Map_) {
    appendArrowMapField(value, entriesId, fields, allocateId);
    return;
  }
  const assertMapStructType = (type: Struct, listDepth = 0): void => {
    if (type.children.length === 0) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Arrow Map List Struct values require supported leaves');
    }
    for (const child of type.children) {
      if (child.type instanceof Struct) {
        assertMapStructType(child.type, listDepth);
      } else if (child.type instanceof List || child.type instanceof LargeList) {
        if (listDepth >= MAX_NESTED_REPEATED_FIELD_DEPTH) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'Arrow Map Struct values exceed the supported nesting depth');
        }
        assertMapStructListType(child.type.valueField, listDepth + 1);
      } else if (child.type instanceof FixedSizeList) {
        arrowFixedSizeListLogicalType(child);
      } else if (child.type instanceof Map_) {
        assertMapValueType(child, listDepth);
      } else {
        arrowFieldLogicalType(child);
      }
    }
  };
  const assertMapStructListType = (field: ArrowField, listDepth: number): void => {
    if (field.type instanceof List || field.type instanceof LargeList) {
      if (listDepth >= MAX_NESTED_REPEATED_FIELD_DEPTH) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Arrow Map Struct values exceed the supported nesting depth');
      }
      assertMapStructListType(field.type.valueField, listDepth + 1);
      return;
    }
    if (field.type instanceof Struct) {
      assertMapStructType(field.type, listDepth);
      return;
    }
    if (field.type instanceof FixedSizeList) {
      arrowFixedSizeListLogicalType(field);
      return;
    }
    if (field.type instanceof Map_) {
      assertMapValueType(field, listDepth);
      return;
    }
    arrowFieldLogicalType(field);
  };
  const assertMapValueType = (field: ArrowField, depth: number): void => {
    const type = field.type;
    if (type instanceof List || type instanceof LargeList) {
      if (depth >= MAX_NESTED_REPEATED_FIELD_DEPTH) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Arrow Map values exceed the supported nesting depth');
      }
      assertMapValueType(type.valueField, depth + 1);
      return;
    }
    if (type instanceof FixedSizeList) {
      arrowFixedSizeListLogicalType(field);
      return;
    }
    if (type instanceof Struct) {
      assertMapStructType(type);
      return;
    }
    if (type instanceof Map_) return;
    if (type instanceof Null) return;
    arrowFieldLogicalType(field);
  };
  if (value.type instanceof FixedSizeList) {
    fields.push(arrowField(
      value,
      allocateId(),
      entriesId,
      'leaf',
      arrowFixedSizeListLogicalType(value),
    ));
  } else if (value.type instanceof Struct) {
    if (value.type.children.length === 0) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Arrow Map Struct values require at least one primitive leaf');
    }
    appendArrowStructChild(value, entriesId, fields, allocateId);
  } else {
    assertMapValueType(value, 0);
    if (value.type instanceof List || value.type instanceof LargeList) {
      appendArrowListChild(value, entriesId, fields, allocateId);
    } else {
      fields.push(arrowField(value, allocateId(), entriesId, 'leaf', arrowFieldLogicalType(value)));
    }
  }
}

function appendArrowMapField(
  field: ArrowField,
  parentId: number,
  fields: LanceFieldDescriptor[],
  allocateId: () => number,
): void {
  if (!(field.type instanceof Map_)) {
    throw new LanceError('INTERNAL_ERROR', 'Recursive Arrow Map schema conversion requires a Map field');
  }
  if (field.type.keysSorted) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Arrow Map creation supports unordered keys');
  }
  const id = allocateId();
  fields.push(arrowField(field, id, parentId, 'repeated', 'map'));
  appendArrowMapEntries(field.type.children[0]!, id, fields, allocateId);
}

function appendArrowStructChild(
  field: ArrowField,
  parentId: number,
  fields: LanceFieldDescriptor[],
  allocateId: () => number,
): void {
  const id = allocateId();
  if (field.type instanceof Struct) {
    if (field.type.children.length === 0) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Empty Arrow Struct fields are not supported by this writer');
    }
    fields.push(arrowField(field, id, parentId, 'parent', 'struct'));
    for (const child of field.type.children) {
      appendArrowStructChild(child, id, fields, allocateId);
    }
    return;
  }
  if (field.type instanceof FixedSizeList) {
    fields.push(arrowField(
      field,
      id,
      parentId,
      'leaf',
      arrowFixedSizeListLogicalType(field),
    ));
    return;
  }
  if (field.type instanceof Map_) {
    if (field.type.keysSorted) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Arrow Map creation supports unordered keys');
    }
    fields.push(arrowField(field, id, parentId, 'repeated', 'map'));
    appendArrowMapEntries(field.type.children[0]!, id, fields, allocateId);
    return;
  }
  if (field.type instanceof List || field.type instanceof LargeList) {
    appendArrowListChild(field, parentId, fields, allocateId);
    return;
  }
  fields.push(arrowField(field, id, parentId, 'leaf', arrowFieldLogicalType(field)));
}

function validateArrowFieldNames(fields: readonly ArrowField[], parent?: string): void {
  const names = new Set<string>();
  for (const field of fields) {
    if (names.has(field.name)) {
      throw new LanceError('INVALID_ARGUMENT', `Duplicate Arrow field name ${JSON.stringify(field.name)}`);
    }
    names.add(field.name);
    if (parent === undefined && (field.name.length === 0 || field.name.includes('.') ||
        field.name === '_rowid' || field.name === '_rowaddr')) {
      throw new LanceError('INVALID_ARGUMENT', `Invalid top-level Lance field name ${JSON.stringify(field.name)}`);
    }
    if (field.type instanceof Struct) validateArrowFieldNames(field.type.children, field.name);
    else if (field.type instanceof List || field.type instanceof LargeList || field.type instanceof FixedSizeList) {
      validateArrowFieldNames([field.type.valueField], field.name);
    } else if (field.type instanceof Map_) {
      const entries = field.type.children[0];
      if (entries !== undefined) validateArrowFieldNames([entries], field.name);
    }
  }
}

function convertArrowSchema(schema: Table['schema'] | RecordBatch['schema']): ArrowSchemaConversion {
  validateArrowFieldNames(schema.fields);
  const fields: LanceFieldDescriptor[] = [];
  const roots: { arrow: ArrowField; descriptor: LanceFieldDescriptor }[] = [];
  let nextId = 0;
  for (const field of schema.fields) {
    const id = nextId++;
    if (field.type instanceof FixedSizeList) {
      const descriptor = arrowField(
        field,
        id,
        -1,
        'leaf',
        arrowFixedSizeListLogicalType(field),
      );
      fields.push(descriptor);
      roots.push({ arrow: field, descriptor });
      continue;
    }
    if (field.type instanceof Struct) {
      if (field.type.children.length === 0) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Empty Arrow Struct fields are not supported by this writer');
      }
      const descriptor = arrowField(field, id, -1, 'parent', 'struct');
      fields.push(descriptor);
      for (const child of field.type.children) {
        appendArrowStructChild(child, id, fields, () => nextId++);
      }
      roots.push({ arrow: field, descriptor });
      continue;
    }
    if (field.type instanceof Map_) {
      if (field.type.keysSorted) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Arrow Map creation supports unordered keys');
      }
      const descriptor = arrowField(field, id, -1, 'repeated', 'map');
      fields.push(descriptor);
      appendArrowMapEntries(field.type.children[0]!, id, fields, () => nextId++);
      roots.push({ arrow: field, descriptor });
      continue;
    }
    if (field.type instanceof List || field.type instanceof LargeList) {
      const listType = field.type instanceof LargeList ? 'large_list' : 'list';
      const listDescriptor = arrowField(field, id, -1, 'repeated', listType);
      fields.push(listDescriptor);
      appendArrowListChild(field.type.valueField, id, fields, () => nextId++);
      roots.push({ arrow: field, descriptor: listDescriptor });
      continue;
    }
    const descriptor = arrowField(field, id, -1, 'leaf', arrowFieldLogicalType(field));
    fields.push(descriptor);
    roots.push({ arrow: field, descriptor });
  }
  return {
    schema: { fields, metadata: metadataBytes(schema.metadata) },
    rootFields: roots,
  };
}

function integerArrowValues(vector: ArrowVector, type: ArrowDataType): LancePrimitiveValue[] {
  if (type instanceof Int || (type instanceof Float && type.precision !== Precision.HALF)) {
    const values: LancePrimitiveValue[] = new Array(vector.length);
    let position = 0;
    for (const chunk of vector.data) {
      const allValid = chunk.nullCount === 0;
      for (let index = 0; index < chunk.length; index += 1) {
        if (!allValid && !chunk.getValid(index)) {
          values[position++] = null;
          continue;
        }
        const value = chunk.values[index * chunk.stride];
        if (typeof value !== 'number' && typeof value !== 'bigint') {
          throw new LanceError('INVALID_ARGUMENT', `Arrow ${type.toString()} storage is not numeric`);
        }
        values[position++] = value;
      }
    }
    if (position !== vector.length) {
      throw new LanceError('INVALID_ARGUMENT', 'Arrow numeric vector chunks do not cover every row');
    }
    return values;
  }
  if (
    type instanceof Decimal || type instanceof Date_ || type instanceof Timestamp ||
    type instanceof Time || type instanceof Duration
  ) {
    const values: LancePrimitiveValue[] = [];
    for (const chunk of vector.data) {
      for (let index = 0; index < chunk.length; index += 1) {
        if (!chunk.getValid(index)) {
          values.push(null);
          continue;
        }
        const start = index * chunk.stride;
        if (type instanceof Decimal) {
          const words = chunk.values.subarray(start, start + chunk.stride);
          const wordsPerValue = type.bitWidth / 32;
          if (words.length !== wordsPerValue) {
            throw new LanceError('INVALID_ARGUMENT', 'Arrow decimal storage does not match its declared width');
          }
          let value = 0n;
          for (let word = 0; word < wordsPerValue; word += 1) {
            value |= BigInt(words[word]!) << BigInt(word * 32);
          }
          values.push(BigInt.asIntN(type.bitWidth, value));
          continue;
        }
        const value = chunk.values[start];
        if (typeof value !== 'number' && typeof value !== 'bigint') {
          throw new LanceError('INVALID_ARGUMENT', `Arrow ${type.toString()} storage is not numeric`);
        }
        values.push(value);
      }
    }
    if (values.length !== vector.length) {
      throw new LanceError('INVALID_ARGUMENT', 'Arrow temporal vector chunks do not cover every row');
    }
    return values;
  }
  const values: LancePrimitiveValue[] = [];
  for (let index = 0; index < vector.length; index += 1) {
    const value = vector.get(index);
    if (value === null) {
      values.push(null);
    } else {
      values.push(value as LancePrimitiveValue);
    }
  }
  return values;
}

function readArrowVector(
  vector: ArrowVector,
  type: ArrowDataType,
  metadata?: ReadonlyMap<string, string> | null,
): LanceWritableColumnValue[] {
  if (type instanceof Dictionary) {
    const values: LanceWritableColumnValue[] = [];
    for (const chunk of vector.data) {
      if (chunk.dictionary === undefined) {
        throw new LanceError('INVALID_ARGUMENT', 'Arrow dictionary storage is missing its values');
      }
      const dictionary = readArrowVector(chunk.dictionary, type.dictionary, metadata);
      for (let index = 0; index < chunk.length; index += 1) {
        if (!chunk.getValid(index)) {
          values.push(null);
          continue;
        }
        const key = chunk.values[index];
        const position = typeof key === 'bigint' ? Number(key) : key;
        if (typeof position !== 'number' || !Number.isSafeInteger(position) || position < 0 ||
            position >= dictionary.length) {
          throw new LanceError('INVALID_ARGUMENT', 'Arrow dictionary index is outside its values');
        }
        values.push(dictionary[position]!);
      }
    }
    return values;
  }
  if (metadata?.get('ARROW:extension:name') === 'arrow.json') {
    if (!(type instanceof Utf8) && !(type instanceof Utf8View) && !(type instanceof LargeUtf8)) {
      throw new LanceError('INVALID_ARGUMENT', 'Arrow JSON text fields require Utf8, Utf8View, or LargeUtf8 values');
    }
    const values: LanceWritableColumnValue[] = [];
    for (let index = 0; index < vector.length; index += 1) {
      const value = vector.get(index);
      if (value === null) values.push(null);
      else if (typeof value === 'string') values.push(encodeLanceJsonText(value));
      else throw new LanceError('INVALID_ARGUMENT', 'Arrow JSON storage contains a non-text value');
    }
    return values;
  }
  if (type instanceof Map_) {
    const entryField = type.children[0]!;
    const entryType = entryField.type as Struct;
    const keyField = entryType.children[0]!;
    const valueField = entryType.children[1]!;
    const values: LanceWritableColumnValue[] = [];
    let rowCount = 0;
    for (const mapChunk of vector.data) {
      const entriesData = mapChunk.children[0];
      const offsets = mapChunk.valueOffsets;
      if (entriesData === undefined || offsets === undefined || offsets.length < mapChunk.length + 1) {
        throw new LanceError('INVALID_ARGUMENT', 'Arrow Map storage is missing entry data or row offsets');
      }
      const entriesVector = new Vector([entriesData]) as ArrowVector;
      const keyVector = entriesVector.getChild(keyField.name);
      const valueVector = entriesVector.getChild(valueField.name);
      if (keyVector === null || valueVector === null) {
        throw new LanceError('INVALID_ARGUMENT', 'Arrow Map entries are missing key or value child vectors');
      }
      for (let index = 0; index < mapChunk.length; index += 1) {
        const start = Number(offsets[index]);
        const end = Number(offsets[index + 1]);
        if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end) || start < 0 || end < start ||
            end > entriesVector.length) {
          throw new LanceError('INVALID_ARGUMENT', 'Arrow Map row offsets are invalid');
        }
        if (!mapChunk.getValid(index)) {
          values.push(null);
          continue;
        }
        const keyValues = start === end
          ? []
          : readArrowVector(keyVector.slice(start, end), keyField.type, keyField.metadata);
        const entryValues = start === end
          ? []
          : readArrowVector(valueVector.slice(start, end), valueField.type, valueField.metadata);
        if (keyValues.length !== end - start || entryValues.length !== end - start) {
          throw new LanceError('INVALID_ARGUMENT', 'Arrow Map entry fields have different lengths');
        }
        const entries: LanceWritableColumnValue[] = [];
        for (let entryIndex = 0; entryIndex < keyValues.length; entryIndex += 1) {
          entries.push({
            [keyField.name]: keyValues[entryIndex]!,
            [valueField.name]: entryValues[entryIndex]!,
          });
        }
        values.push(entries);
      }
      rowCount += mapChunk.length;
    }
    if (rowCount !== vector.length) {
      throw new LanceError('INVALID_ARGUMENT', 'Arrow Map chunks do not cover every row');
    }
    return values;
  }
  if (type instanceof Struct) {
    const childValues = type.children.map((child) => {
      const childVector = vector.getChild(child.name);
      if (childVector === null || childVector.length !== vector.length) {
        throw new LanceError('INVALID_ARGUMENT', `Arrow Struct is missing child vector ${child.name}`);
      }
      return readArrowVector(childVector, child.type, child.metadata);
    });
    const values: LanceWritableColumnValue[] = [];
    for (let index = 0; index < vector.length; index += 1) {
      if (!vector.isValid(index)) {
        values.push(null);
        continue;
      }
      const row: Record<string, LanceWritableColumnValue> = {};
      for (let childIndex = 0; childIndex < type.children.length; childIndex += 1) {
        row[type.children[childIndex]!.name] = childValues[childIndex]![index]!;
      }
      values.push(row);
    }
    return values;
  }
  if (type instanceof FixedSizeList && (type.valueType instanceof Int ||
      (type.valueType instanceof Float && type.valueType.precision !== Precision.HALF))) {
    const values: LanceWritableColumnValue[] = [];
    for (const chunk of vector.data) {
      const child = chunk.children[0];
      const dimension = type.listSize;
      const itemCount = chunk.length * dimension;
      if (child === undefined || !Number.isSafeInteger(itemCount) || child.length < itemCount) {
        throw new LanceError('INVALID_ARGUMENT', 'Arrow FixedSizeList storage is missing its values');
      }
      const items = integerArrowValues(new Vector([child]) as ArrowVector, type.valueType);
      for (let index = 0; index < chunk.length; index += 1) {
        values.push(chunk.getValid(index) ? items.slice(index * dimension, (index + 1) * dimension) : null);
      }
    }
    if (values.length !== vector.length) {
      throw new LanceError('INVALID_ARGUMENT', 'Arrow FixedSizeList chunks do not cover every row');
    }
    return values;
  }
  if (type instanceof List || type instanceof LargeList || type instanceof FixedSizeList) {
    const values: LanceWritableColumnValue[] = [];
    for (let index = 0; index < vector.length; index += 1) {
      const value = vector.get(index);
      if (value === null) {
        values.push(null);
      } else if (Vector.isVector(value)) {
        values.push(readArrowVector(value, type.valueType, type.valueField.metadata));
      } else {
        throw new LanceError('INVALID_ARGUMENT', 'Arrow nested values must be vectors');
      }
    }
    return values;
  }
  return integerArrowValues(vector, type);
}

interface WritableArrowTable {
  readonly schema: LanceSchemaDescriptor;
  readonly columns: readonly {
    readonly fieldId: number;
    readonly values: readonly LanceWritableColumnValue[];
  }[];
  readonly numRows: number;
}

function readArrowTable(input: Table | RecordBatch): WritableArrowTable {
  const batches = Table.isTable(input) ? input.batches : [input];
  const arrowSchema = input.schema;
  const converted = convertArrowSchema(arrowSchema);
  const columns = converted.rootFields.map(({ arrow, descriptor }, columnIndex) => {
    const values: LanceWritableColumnValue[] = [];
    for (const batch of batches) {
      if (batch.numCols !== arrowSchema.fields.length) {
        throw new LanceError('INVALID_ARGUMENT', 'Arrow batches must have matching column counts');
      }
      const vector = batch.getChildAt(columnIndex);
      if (vector === null) throw new LanceError('INVALID_ARGUMENT', `Arrow batch is missing column ${arrow.name}`);
      for (const value of readArrowVector(vector, arrow.type, arrow.metadata)) {
        values.push(value);
      }
    }
    return { fieldId: descriptor.id, values };
  });
  const numRows = batches.reduce((total, batch) => total + batch.numRows, 0);
  for (const column of columns) {
    if (column.values.length !== numRows) {
      throw new LanceError('INVALID_ARGUMENT', 'Arrow batches have different row counts');
    }
  }
  return { schema: converted.schema, columns, numRows };
}

function lanceBlobFieldPath(
  field: LanceFieldDescriptor,
  fields: readonly LanceFieldDescriptor[],
): readonly LanceFieldDescriptor[] {
  const reversePath: LanceFieldDescriptor[] = [field];
  let parentId = field.parentId;
  while (parentId !== -1) {
    const parent = fields.find((candidate) => candidate.id === parentId);
    if (parent === undefined) {
      throw new LanceError('CORRUPT_FILE', `Blob field ${field.name} has a missing schema ancestor`);
    }
    reversePath.push(parent);
    parentId = parent.parentId;
  }
  return reversePath.reverse();
}

function blobDescriptorRecord(value: LanceScanValue | undefined): Readonly<Record<string, LanceScanValue>> | null {
  if (value === null) return null;
  if (value === undefined || typeof value !== 'object' || value instanceof Uint8Array || Array.isArray(value)) {
    throw new LanceError('CORRUPT_FILE', 'Blob descriptor scan returned an invalid descriptor value');
  }
  const record = value as Readonly<Record<string, LanceScanValue>>;
  for (const name of ['kind', 'position', 'size', 'blob_id', 'blob_uri']) {
    if (!Object.hasOwn(record, name)) {
      throw new LanceError('CORRUPT_FILE', `Blob descriptor scan is missing ${name}`);
    }
  }
  return record;
}

function markBlobRewriteValue(
  value: LanceWritableColumnValue,
  descriptorValue: LanceScanValue | undefined,
  dataFile: LanceManifestDataFile | undefined,
): LanceWritableColumnValue {
  const descriptor = blobDescriptorRecord(descriptorValue);
  if (descriptor === null) {
    if (value !== null) {
      throw new LanceError('CORRUPT_FILE', 'A non-null Blob value has no stored descriptor');
    }
    return null;
  }
  if (descriptor.kind === null) {
    if (value !== null) {
      throw new LanceError('CORRUPT_FILE', 'A non-null Blob value has a null descriptor kind');
    }
    return null;
  }
  if (!(value instanceof Uint8Array)) {
    throw new LanceError('CORRUPT_FILE', 'A non-null Blob descriptor has no materialized bytes');
  }
  if (dataFile === undefined) {
    throw new LanceError('CORRUPT_FILE', 'A non-null Blob descriptor has no source data file');
  }
  const marked: BlobRewriteInput = {
    [BLOB_REWRITE_INPUT]: { descriptor, dataFile, payload: value },
  };
  return marked as unknown as LanceWritableColumnValue;
}

function patchBlobRewriteRow(
  rootValue: LanceWritableColumnValue,
  path: readonly LanceFieldDescriptor[],
  descriptorValue: LanceScanValue | undefined,
  dataFile: LanceManifestDataFile | undefined,
): LanceWritableColumnValue {
  if (path.length === 0 || path[0]!.parentId !== -1) {
    throw new LanceError('INTERNAL_ERROR', 'Blob rewrite path must begin at a root field');
  }
  const firstListIndex = path.findIndex((field) => field.kind === 'repeated');
  if (firstListIndex < 0) {
    const patchStruct = (value: LanceWritableColumnValue, index: number): LanceWritableColumnValue => {
      if (index === path.length - 1) return markBlobRewriteValue(value, descriptorValue, dataFile);
      if (value === null) {
        if (descriptorValue !== null) {
          throw new LanceError('CORRUPT_FILE', 'Null Blob Struct has non-null descriptor structure');
        }
        return null;
      }
      if (value === null || Array.isArray(value) || value instanceof Uint8Array || typeof value !== 'object') {
        throw new LanceError('CORRUPT_FILE', 'Blob rewrite encountered an invalid Struct path');
      }
      const child = path[index + 1]!;
      const record = value as Readonly<Record<string, LanceWritableColumnValue>>;
      if (!Object.hasOwn(record, child.name)) {
        throw new LanceError('CORRUPT_FILE', `Blob rewrite Struct is missing ${child.name}`);
      }
      return { ...record, [child.name]: patchStruct(record[child.name]!, index + 1) };
    };
    return patchStruct(rootValue, 0);
  }

  const patchNested = (
    value: LanceWritableColumnValue,
    descriptor: LanceScanValue | undefined,
    index: number,
  ): LanceWritableColumnValue => {
    if (index === path.length - 1) return markBlobRewriteValue(value, descriptor, dataFile);
    const field = path[index]!;
    if (field.kind === 'repeated') {
      if (value === null) {
        if (descriptor !== null) {
          throw new LanceError('CORRUPT_FILE', 'Null Blob List has non-null descriptor structure');
        }
        return null;
      }
      if (!Array.isArray(value) || !Array.isArray(descriptor) || value.length !== descriptor.length) {
        throw new LanceError('CORRUPT_FILE', 'Blob List values and descriptors have different shapes');
      }
      return value.map((child, childIndex) =>
        patchNested(child, descriptor[childIndex], index + 1));
    }
    if (field.kind !== 'parent' || field.logicalType !== 'struct') {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Blob rewrite paths support Struct and List containers');
    }
    if (value === null) {
      if (descriptor !== null) {
        throw new LanceError('CORRUPT_FILE', 'Null Blob Struct has non-null descriptor structure');
      }
      return null;
    }
    if (typeof value !== 'object' || Array.isArray(value) || value instanceof Uint8Array ||
        descriptor === null || descriptor === undefined || typeof descriptor !== 'object' ||
        descriptor instanceof Uint8Array || Array.isArray(descriptor)) {
      throw new LanceError('CORRUPT_FILE', 'Blob Struct values and descriptors have different shapes');
    }
    const child = path[index + 1]!;
    const record = value as Readonly<Record<string, LanceWritableColumnValue>>;
    const descriptorRecord = descriptor as Readonly<Record<string, LanceScanValue>>;
    if (!Object.hasOwn(record, child.name) || !Object.hasOwn(descriptorRecord, child.name)) {
      throw new LanceError('CORRUPT_FILE', `Blob descriptor Struct is missing ${child.name}`);
    }
    return {
      ...record,
      [child.name]: patchNested(record[child.name]!, descriptorRecord[child.name], index + 1),
    };
  };

  const descendOuterStructs = (
    value: LanceWritableColumnValue,
    index: number,
  ): LanceWritableColumnValue => {
    if (index === firstListIndex) return patchNested(value, descriptorValue, index);
    if (value === null) {
      if (descriptorValue !== null) {
        throw new LanceError('CORRUPT_FILE', 'Null outer Blob Struct has non-null descriptor structure');
      }
      return null;
    }
    if (typeof value !== 'object' || Array.isArray(value) || value instanceof Uint8Array) {
      throw new LanceError('CORRUPT_FILE', 'Blob rewrite encountered an invalid outer Struct');
    }
    const child = path[index + 1]!;
    const record = value as Readonly<Record<string, LanceWritableColumnValue>>;
    if (!Object.hasOwn(record, child.name)) {
      throw new LanceError('CORRUPT_FILE', `Blob rewrite Struct is missing ${child.name}`);
    }
    return { ...record, [child.name]: descendOuterStructs(record[child.name]!, index + 1) };
  };

  return descendOuterStructs(rootValue, 0);
}

const BLOB_EXTENSION_NAME = 'lance.blob.v2';
const BLOB_EXTENSION_METADATA_KEY = 'ARROW:extension:name';
const BLOB_DESCRIPTOR_METADATA_KEY = 'lance-encoding:blob';
const PACKED_STRUCT_METADATA_KEY = 'lance-encoding:packed';
const BLOB_INLINE_THRESHOLD_METADATA_KEY = 'lance-encoding:blob-inline-size-threshold';
const BLOB_DEDICATED_THRESHOLD_METADATA_KEY = 'lance-encoding:blob-dedicated-size-threshold';
const BLOB_MANAGED_SCHEMA_METADATA_KEY = 'lance.blob.managed';
const DEFAULT_BLOB_INLINE_THRESHOLD = 64 * 1024;
const DEFAULT_BLOB_DEDICATED_THRESHOLD = 4 * 1024 * 1024;
const DEFAULT_BLOB_PACK_FILE_SIZE_THRESHOLD = 1024 * 1024 * 1024;
const MAX_BLOB_UINT64 = (1n << 64n) - 1n;

interface BlobWriteConfiguration {
  readonly externalBlobMode?: 'reference' | 'ingest';
  readonly allowExternalBlobOutsideBases?: boolean;
  readonly blobPackFileSizeThreshold?: number;
  readonly blobRewriteDataFileBaseId?: number;
}

const BLOB_REWRITE_INPUT = Symbol('lance.blob.rewrite-input');

interface BlobRewriteInputDetails {
  readonly descriptor: Readonly<Record<string, LanceScanValue>>;
  readonly dataFile: LanceManifestDataFile;
  readonly payload: Uint8Array;
}

interface BlobRewriteInput {
  readonly [BLOB_REWRITE_INPUT]: BlobRewriteInputDetails;
}

function blobRewriteInput(value: LancePrimitiveColumnValue): BlobRewriteInputDetails | undefined {
  if (value === null || typeof value !== 'object' || value instanceof Uint8Array || Array.isArray(value)) {
    return undefined;
  }
  return (value as unknown as BlobRewriteInput)[BLOB_REWRITE_INPUT];
}

interface PreparedBlobSidecar {
  readonly id: number;
  readonly contents: Uint8Array;
}

interface PreparedManagedBlob {
  readonly path: string;
  readonly contents: Uint8Array;
}

interface PreparedBlobWriteTable {
  readonly schema: LanceSchemaDescriptor;
  readonly columns: readonly LancePrimitiveColumnInput[];
  readonly sidecars: readonly PreparedBlobSidecar[];
  readonly managedBlobs: readonly PreparedManagedBlob[];
}

function isBlobInputRecord(
  value: LancePrimitiveColumnValue,
): value is { readonly [key: string]: LancePrimitiveColumnValue } {
  return value !== null && typeof value === 'object' && !Array.isArray(value) &&
    !(value instanceof Uint8Array);
}

function blobFieldMetadataText(field: LanceFieldDescriptor, key: string): string | undefined {
  const value = field.metadata.get(key);
  return value === undefined ? undefined : new TextDecoder().decode(value);
}

function isBlobV2Field(field: LanceFieldDescriptor): boolean {
  return field.kind === 'parent' && field.logicalType === 'struct' &&
    blobFieldMetadataText(field, BLOB_EXTENSION_METADATA_KEY) === BLOB_EXTENSION_NAME;
}

function isBlobDescriptorEncodingField(field: LanceFieldDescriptor): boolean {
  return field.kind === 'parent' && field.logicalType === 'struct' &&
    blobFieldMetadataText(field, BLOB_DESCRIPTOR_METADATA_KEY) === 'true';
}

function managedBlobSchemaEnabled(metadata: ReadonlyMap<string, Uint8Array>): boolean {
  const value = metadata.get(BLOB_MANAGED_SCHEMA_METADATA_KEY);
  if (value === undefined) return false;
  const text = new TextDecoder().decode(value);
  if (text !== 'true' && text !== 'false') {
    throw new LanceError('INVALID_ARGUMENT', 'Lance managed-Blob schema metadata must be true or false');
  }
  return text === 'true';
}

function validateBlobWriteSchema(
  field: LanceFieldDescriptor,
  fields: readonly LanceFieldDescriptor[],
): readonly LanceFieldDescriptor[] {
  const children = fields.filter((candidate) => candidate.parentId === field.id);
  const complete = children.length === 4;
  if (children.length !== 2 && !complete) {
    throw new LanceError('INVALID_ARGUMENT', `Blob field ${field.name} must use the minimal or complete Blob v2 schema`);
  }
  const expected = complete
    ? [['data', 'large_binary', true], ['uri', 'string', true], ['position', 'uint64', undefined], ['size', 'uint64', undefined]] as const
    : [['data', 'large_binary', true], ['uri', 'string', true]] as const;
  for (let index = 0; index < expected.length; index += 1) {
    const child = children[index]!;
    const [name, logicalType, nullable] = expected[index]!;
    if (child.kind !== 'leaf' || child.name !== name || child.logicalType !== logicalType ||
        (nullable !== undefined && child.nullable !== nullable)) {
      throw new LanceError('INVALID_ARGUMENT', `Blob field ${field.name} has an invalid ${name} child`);
    }
  }
  return children;
}

function blobFieldAncestors(
  field: LanceFieldDescriptor,
  fields: readonly LanceFieldDescriptor[],
): readonly LanceFieldDescriptor[] {
  const ancestors: LanceFieldDescriptor[] = [];
  let parentId = field.parentId;
  while (parentId !== -1) {
    const parent = fields.find((candidate) => candidate.id === parentId);
    if (parent === undefined) {
      throw new LanceError('INVALID_ARGUMENT', `Blob field ${field.name} has a missing schema ancestor`);
    }
    if (parent.kind === 'repeated' &&
        (parent.logicalType === 'list' || parent.logicalType === 'large_list')) {
      ancestors.push(parent);
      parentId = parent.parentId;
      continue;
    }
    if (parent.kind !== 'parent' || parent.logicalType !== 'struct') {
      throw new LanceError(
        'UNSUPPORTED_FEATURE',
        `Blob field ${field.name} may only be nested beneath Struct, List, or LargeList fields`,
      );
    }
    ancestors.push(parent);
    parentId = parent.parentId;
  }
  return ancestors.reverse();
}

function blobFieldPathKey(
  field: LanceFieldDescriptor,
  fields: readonly LanceFieldDescriptor[],
): string {
  const parts: string[] = [];
  let current: LanceFieldDescriptor | undefined = field;
  for (let depth = 0; current !== undefined && depth < 64; depth += 1) {
    const siblings = fields.filter((candidate) => candidate.parentId === current!.parentId);
    const index = siblings.findIndex((candidate) => candidate.id === current!.id);
    if (index < 0) throw new LanceError('INVALID_ARGUMENT', `Blob field ${current.id} is missing from its parent schema`);
    parts.push(`${index}:${current.name}`);
    if (current.parentId === -1) return JSON.stringify(parts.reverse());
    current = fields.find((candidate) => candidate.id === current!.parentId);
  }
  throw new LanceError('UNSUPPORTED_FEATURE', 'Blob field path exceeds the supported depth');
}

function blobPhysicalSchema(schema: LanceSchemaDescriptor): LanceSchemaDescriptor {
  const blobFields = schema.fields.filter(isBlobV2Field);
  if (blobFields.length === 0) return schema;
  const fieldsById = new Map(schema.fields.map((field) => [field.id, field]));
  for (const field of blobFields) {
    blobFieldAncestors(field, schema.fields);
    validateBlobWriteSchema(field, schema.fields);
  }
  const blobRootIds = new Set(blobFields.map((field) => field.id));
  const isBlobDescendant = (field: LanceFieldDescriptor): boolean => {
    let parentId = field.parentId;
    while (parentId !== -1) {
      if (blobRootIds.has(parentId)) return true;
      const parent = fieldsById.get(parentId);
      if (parent === undefined) return false;
      parentId = parent.parentId;
    }
    return false;
  };
  let nextId = schema.fields.reduce((maximum, field) => Math.max(maximum, field.id), -1) + 1;
  const output: LanceFieldDescriptor[] = [];
  const encoder = new TextEncoder();
  for (const field of schema.fields) {
    if (isBlobDescendant(field)) continue;
    if (!isBlobV2Field(field)) {
      output.push(field);
      continue;
    }
    output.push({
      ...field,
      metadata: new Map([
        [BLOB_DESCRIPTOR_METADATA_KEY, encoder.encode('true')],
        [PACKED_STRUCT_METADATA_KEY, encoder.encode('true')],
      ]),
    });
    for (const [name, logicalType] of [
      ['kind', 'uint8'],
      ['position', 'uint64'],
      ['size', 'uint64'],
      ['blob_id', 'uint32'],
      ['blob_uri', 'string'],
    ] as const) {
      if (!Number.isSafeInteger(nextId) || nextId > 0x7fff_ffff) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Blob descriptor field ids exceed the int32 range');
      }
      output.push({
        id: nextId++,
        parentId: field.id,
        name,
        logicalType,
        nullable: false,
        kind: 'leaf',
        metadata: new Map(),
      });
    }
  }
  return { fields: output, metadata: schema.metadata };
}

function blobUnsignedInput(value: unknown, label: string): bigint {
  const parsed = typeof value === 'bigint'
    ? value
    : typeof value === 'number' && Number.isSafeInteger(value)
      ? BigInt(value)
      : undefined;
  if (parsed === undefined || parsed < 0n || parsed > MAX_BLOB_UINT64) {
    throw new LanceError('INVALID_ARGUMENT', `${label} must be an unsigned 64-bit integer`);
  }
  return parsed;
}

function blobSizeThreshold(field: LanceFieldDescriptor, key: string, fallback: number, minimum: number): number {
  const value = blobFieldMetadataText(field, key);
  if (value === undefined) return fallback;
  if (!/^\d+$/u.test(value)) {
    throw new LanceError('INVALID_ARGUMENT', `Blob field ${field.name} has an invalid size threshold`);
  }
  const parsed = BigInt(value);
  if (parsed < BigInt(minimum) || parsed > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new LanceError('INVALID_ARGUMENT', `Blob field ${field.name} size threshold is out of range`);
  }
  return Number(parsed);
}

function blobSidecarName(blobId: number): string {
  if (!Number.isInteger(blobId) || blobId <= 0 || blobId > 0xffff_ffff) {
    throw new LanceError('INVALID_ARGUMENT', 'Blob sidecar id must be a non-zero uint32');
  }
  return `${Array.from({ length: 32 }, (_, bit) => ((blobId >>> bit) & 1).toString()).join('')}.blob`;
}

function canonicalBlobRelativeUri(uri: string): boolean {
  return uri.length > 0 && !uri.includes('://') && !uri.includes('\\') && !uri.startsWith('/') &&
    !uri.endsWith('/') && uri.split('/').every((segment) =>
      segment.length > 0 && segment !== '.' && segment !== '..');
}

function findBlobBase(uri: string, basePaths: readonly LanceManifestBasePath[]): {
  readonly basePath: LanceManifestBasePath;
  readonly relativePath: string;
} | undefined {
  let source: URL;
  try {
    source = new URL(uri);
  } catch {
    return undefined;
  }
  if (source.search.length > 0 || source.hash.length > 0) return undefined;
  let match: { readonly basePath: LanceManifestBasePath; readonly relativePath: string; readonly length: number } | undefined;
  for (const basePath of basePaths) {
    if (basePath.id <= 0 || basePath.id > 0xffff_ffff || basePath.isDatasetRoot) continue;
    let baseProtocol = '';
    let baseHost = '';
    let basePathname = '';
    try {
      const base = new URL(basePath.path);
      baseProtocol = base.protocol;
      baseHost = base.host;
      basePathname = base.pathname;
    } catch {
      if (source.protocol !== 'file:' || !basePath.path.startsWith('/')) continue;
      baseProtocol = 'file:';
      basePathname = basePath.path;
    }
    if (source.protocol !== baseProtocol || source.host !== baseHost) continue;
    const prefix = basePathname.endsWith('/') ? basePathname : `${basePathname}/`;
    if (!source.pathname.startsWith(prefix)) continue;
    let relativePath: string;
    try {
      relativePath = decodeURIComponent(source.pathname.slice(prefix.length));
    } catch {
      continue;
    }
    if (!canonicalBlobRelativeUri(relativePath)) continue;
    if (match === undefined || prefix.length > match.length) {
      match = { basePath, relativePath, length: prefix.length };
    }
  }
  return match;
}

interface MutableBlobSidecar {
  readonly id: number;
  readonly chunks: Uint8Array[];
  size: number;
}

async function readBlobUriForIngest(
  storage: LanceWritableStorage,
  uri: string,
  position: bigint | undefined,
  size: bigint | undefined,
  basePaths: readonly LanceManifestBasePath[],
): Promise<Uint8Array> {
  const base = findBlobBase(uri, basePaths);
  let file: RandomAccessFile;
  if (base !== undefined) {
    if (storage.openBasePath === undefined) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Storage adapter cannot open registered Blob base paths');
    }
    file = await storage.openBasePath(base.basePath.path, base.relativePath);
  } else {
    if (storage.openExternalBlob === undefined) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Storage adapter cannot open absolute Blob URIs for ingest');
    }
    file = await storage.openExternalBlob(uri);
  }
  try {
    const start = position ?? 0n;
    const length = size ?? file.size;
    if (start + length > file.size) {
      throw new LanceError('INVALID_ARGUMENT', 'Blob URI range extends past the source object');
    }
    if (length > BigInt(Number.MAX_SAFE_INTEGER)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Blob URI payload is too large for this runtime');
    }
    return await readExact(file, start, Number(length));
  } finally {
    await file.close?.();
  }
}

async function prepareBlobWriteTable(
  storage: LanceWritableStorage,
  arrowTable: WritableArrowTable,
  configuration: BlobWriteConfiguration,
  basePaths: readonly LanceManifestBasePath[] = [],
): Promise<PreparedBlobWriteTable> {
  const blobRoots = arrowTable.schema.fields.filter(isBlobV2Field);
  if (blobRoots.length === 0) {
    return {
      schema: arrowTable.schema,
      columns: arrowTable.columns.map(({ fieldId, values }) => ({ fieldId, values })),
      sidecars: [],
      managedBlobs: [],
    };
  }
  const managedValue = arrowTable.schema.metadata.get(BLOB_MANAGED_SCHEMA_METADATA_KEY);
  const managedText = managedValue === undefined ? undefined : new TextDecoder().decode(managedValue);
  if (managedText !== undefined && managedText !== 'true' && managedText !== 'false') {
    throw new LanceError('INVALID_ARGUMENT', 'Lance managed-Blob schema metadata must be true or false');
  }
  const managedWrites = managedText === 'true';
  const externalMode = configuration.externalBlobMode ?? 'reference';
  if (externalMode !== 'reference' && externalMode !== 'ingest') {
    throw new LanceError('INVALID_ARGUMENT', 'External Blob mode must be reference or ingest');
  }
  const packThreshold = configuration.blobPackFileSizeThreshold ?? DEFAULT_BLOB_PACK_FILE_SIZE_THRESHOLD;
  if (!Number.isSafeInteger(packThreshold) || packThreshold < 1) {
    throw new LanceError('INVALID_ARGUMENT', 'Blob packed sidecar size threshold must be a positive safe integer');
  }

  const physicalSchema = blobPhysicalSchema(arrowTable.schema);
  const sidecars: MutableBlobSidecar[] = [];
  const inlinePartsByField = new Map<number, Uint8Array[]>();
  const inlineSizesByField = new Map<number, number>();
  const managedParts: Uint8Array[] = [];
  let managedSize = 0;
  let managedPath: string | undefined;
  let nextSidecarId = 1;
  let activePack: MutableBlobSidecar | undefined;
  const sidecar = (chunks: Uint8Array[], size: number): MutableBlobSidecar => {
    if (nextSidecarId > 0xffff_ffff) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Blob sidecar id space is exhausted for this data file');
    }
    const created = { id: nextSidecarId++, chunks, size };
    sidecars.push(created);
    return created;
  };
  const storeBytes = (
    fieldId: number,
    payload: Uint8Array,
    inlineThreshold: number,
    dedicatedThreshold: number,
  ): LancePrimitiveColumnValue => {
    const size = payload.byteLength;
    if (managedWrites) {
      if (size <= inlineThreshold) {
        const chunks = inlinePartsByField.get(fieldId) ?? [];
        const position = inlineSizesByField.get(fieldId) ?? 0;
        chunks.push(payload.slice());
        inlinePartsByField.set(fieldId, chunks);
        inlineSizesByField.set(fieldId, position + size);
        return { kind: 0n, position: BigInt(position), size: BigInt(size), blob_id: 0n, blob_uri: '' };
      }
      managedPath ??= `_blobs/${uuidV4().text}.blob`;
      const position = managedSize;
      managedParts.push(payload.slice());
      managedSize += size;
      return { kind: 4n, position: BigInt(position), size: BigInt(size), blob_id: 0n, blob_uri: managedPath };
    }
    if (size > dedicatedThreshold) {
      const object = sidecar([payload.slice()], size);
      return { kind: 2n, position: 0n, size: BigInt(size), blob_id: BigInt(object.id), blob_uri: '' };
    }
    if (size <= inlineThreshold) {
      return storeInlineBytes(fieldId, payload);
    }
    if (activePack === undefined || (activePack.size > 0 && activePack.size + size > packThreshold)) {
      activePack = sidecar([], 0);
    }
    const position = activePack.size;
    activePack.chunks.push(payload.slice());
    activePack.size += size;
    return { kind: 1n, position: BigInt(position), size: BigInt(size), blob_id: BigInt(activePack.id), blob_uri: '' };
  };
  const storeInlineBytes = (fieldId: number, payload: Uint8Array): LancePrimitiveColumnValue => {
    const chunks = inlinePartsByField.get(fieldId) ?? [];
    const position = inlineSizesByField.get(fieldId) ?? 0;
    chunks.push(payload.slice());
    inlinePartsByField.set(fieldId, chunks);
    inlineSizesByField.set(fieldId, position + payload.byteLength);
    return {
      kind: 0n,
      position: BigInt(position),
      size: BigInt(payload.byteLength),
      blob_id: 0n,
      blob_uri: '',
    };
  };
  const managedBaseReference = (
    sourceBaseId: number | undefined,
    targetBaseId: number | undefined,
  ): { readonly kind: 4n | 5n; readonly blobId: bigint } => {
    if (sourceBaseId === targetBaseId) return { kind: 4n, blobId: 0n };
    const explicitBaseId = sourceBaseId ?? targetBaseId;
    return explicitBaseId === undefined
      ? { kind: 4n, blobId: 0n }
      : { kind: 5n, blobId: BigInt(explicitBaseId) };
  };
  const sidecarRelativeUri = (dataFile: LanceManifestDataFile, blobId: number): string => {
    if (!Number.isInteger(blobId) || blobId <= 0 || blobId > 0xffff_ffff) {
      throw new LanceError('CORRUPT_FILE', 'Packed and Dedicated Blob descriptors need a non-zero sidecar id');
    }
    const path = dataFile.path;
    if (path.length === 0 || path.includes('\\') || path.startsWith('/') ||
        path.split('/').some((segment) => segment.length === 0 || segment === '.' || segment === '..')) {
      throw new LanceError('CORRUPT_FILE', 'Blob sidecar owner path is not a normalized relative path');
    }
    const fileName = path.split('/').at(-1)!;
    if (!fileName.endsWith('.lance')) {
      throw new LanceError('CORRUPT_FILE', 'Blob sidecar owner path must end in .lance');
    }
    const dataFileKey = fileName.slice(0, -'.lance'.length);
    const directory = path.slice(0, path.length - fileName.length);
    const sidecarPath = `${directory}${dataFileKey}/${blobSidecarName(blobId)}`;
    if (dataFile.baseId === undefined) return `data/${sidecarPath}`;
    const basePath = basePaths.find((candidate) => candidate.id === dataFile.baseId);
    if (basePath === undefined) {
      throw new LanceError('CORRUPT_FILE', `Blob data file references missing base path ${dataFile.baseId}`);
    }
    return basePath.isDatasetRoot ? `data/${sidecarPath}` : sidecarPath;
  };
  const prepareRewriteDescriptor = (
    field: LanceFieldDescriptor,
    rewrite: BlobRewriteInputDetails,
  ): LancePrimitiveColumnValue => {
    const descriptor = rewrite.descriptor;
    const kindValue = descriptor.kind;
    const kind = typeof kindValue === 'bigint'
      ? Number(kindValue)
      : typeof kindValue === 'number' && Number.isSafeInteger(kindValue)
        ? kindValue
        : undefined;
    const descriptorInteger = (name: string): bigint => {
      const value = descriptor[name];
      const parsed = typeof value === 'bigint'
        ? value
        : typeof value === 'number' && Number.isSafeInteger(value)
          ? BigInt(value)
          : undefined;
      if (parsed === undefined || parsed < 0n || parsed > MAX_BLOB_UINT64) {
        throw new LanceError('CORRUPT_FILE', `Blob rewrite descriptor has an invalid ${name}`);
      }
      return parsed;
    };
    const position = descriptorInteger('position');
    const size = descriptorInteger('size');
    const blobId = descriptorInteger('blob_id');
    const uri = descriptor.blob_uri;
    if (typeof uri !== 'string') {
      throw new LanceError('CORRUPT_FILE', 'Blob rewrite descriptor has no URI value');
    }
    const payload = rewrite.payload;
    const storeMaterializedPayload = (): LancePrimitiveColumnValue =>
      storeBytes(field.id, payload, blobSizeThreshold(
        field,
        BLOB_INLINE_THRESHOLD_METADATA_KEY,
        DEFAULT_BLOB_INLINE_THRESHOLD,
        0,
      ), blobSizeThreshold(
        field,
        BLOB_DEDICATED_THRESHOLD_METADATA_KEY,
        DEFAULT_BLOB_DEDICATED_THRESHOLD,
        1,
      ));
    if (kind === 0) return storeInlineBytes(field.id, payload);
    if (kind === 1 || kind === 2) {
      if (!managedWrites) return storeMaterializedPayload();
      if (blobId > 0xffff_ffffn) {
        throw new LanceError('CORRUPT_FILE', 'Blob sidecar id exceeds uint32');
      }
      const base = managedBaseReference(rewrite.dataFile.baseId, configuration.blobRewriteDataFileBaseId);
      return {
        kind: base.kind,
        position: kind === 2 ? 0n : position,
        size,
        blob_id: base.blobId,
        blob_uri: sidecarRelativeUri(rewrite.dataFile, Number(blobId)),
      };
    }
    if (kind === 3) {
      return { kind: 3n, position, size, blob_id: blobId, blob_uri: uri };
    }
    if (kind === 4) {
      if (!managedWrites) return storeMaterializedPayload();
      const base = managedBaseReference(rewrite.dataFile.baseId, configuration.blobRewriteDataFileBaseId);
      return {
        kind: base.kind,
        position,
        size,
        blob_id: base.blobId,
        blob_uri: uri,
      };
    }
    if (kind === 5) {
      if (!managedWrites) return storeMaterializedPayload();
      return { kind: 5n, position, size, blob_id: blobId, blob_uri: uri };
    }
    throw new LanceError('CORRUPT_FILE', `Unknown Blob rewrite descriptor kind ${String(kindValue)}`);
  };

  const fieldsByParent = new Map<number, LanceFieldDescriptor[]>();
  for (const field of arrowTable.schema.fields) {
    if (field.parentId === -1) continue;
    const children = fieldsByParent.get(field.parentId) ?? [];
    children.push(field);
    fieldsByParent.set(field.parentId, children);
  }
  const blobsByTopLevel = new Map<number, LanceFieldDescriptor[]>();
  const blobPathBranchIds = new Set<number>();
  for (const blobField of blobRoots) {
    const ancestors = blobFieldAncestors(blobField, arrowTable.schema.fields);
    for (const ancestor of ancestors) {
      blobPathBranchIds.add(ancestor.id);
    }
    blobPathBranchIds.add(blobField.id);
    const topLevel = ancestors[0] ?? blobField;
    const list = blobsByTopLevel.get(topLevel.id) ?? [];
    list.push(blobField);
    blobsByTopLevel.set(topLevel.id, list);
  }

  const prepareBlobValue = async (
    field: LanceFieldDescriptor,
    blob: LancePrimitiveColumnValue | undefined,
    rowIndex: number,
  ): Promise<LancePrimitiveColumnValue> => {
    if (blob === undefined) {
      throw new LanceError('INVALID_ARGUMENT', `Blob field ${field.name} row ${rowIndex} has no value`);
    }
    const rewrite = blobRewriteInput(blob);
    if (rewrite !== undefined) return prepareRewriteDescriptor(field, rewrite);
    if (blob === null) {
      if (!field.nullable) {
        throw new LanceError('INVALID_ARGUMENT', `Blob field ${field.name} row ${rowIndex} is not nullable`);
      }
      return null;
    }
    if (!isBlobInputRecord(blob)) {
      throw new LanceError('INVALID_ARGUMENT', `Blob field ${field.name} row ${rowIndex} must be a Struct or null`);
    }
    const children = validateBlobWriteSchema(field, arrowTable.schema.fields);
    const complete = children.length === 4;
    const inlineThreshold = blobSizeThreshold(
      field,
      BLOB_INLINE_THRESHOLD_METADATA_KEY,
      DEFAULT_BLOB_INLINE_THRESHOLD,
      0,
    );
    const dedicatedThreshold = blobSizeThreshold(
      field,
      BLOB_DEDICATED_THRESHOLD_METADATA_KEY,
      DEFAULT_BLOB_DEDICATED_THRESHOLD,
      1,
    );
    for (const childName of ['data', 'uri', ...(complete ? ['position', 'size'] : [])]) {
      if (!Object.prototype.hasOwnProperty.call(blob, childName)) {
        throw new LanceError('INVALID_ARGUMENT', `Blob field ${field.name} row ${rowIndex} is missing ${childName}`);
      }
    }
    const data = blob.data;
    const uri = blob.uri;
    const rangePosition = complete && blob.position !== null
      ? blobUnsignedInput(blob.position, `Blob field ${field.name} row ${rowIndex} position`)
      : undefined;
    const rangeSize = complete && blob.size !== null
      ? blobUnsignedInput(blob.size, `Blob field ${field.name} row ${rowIndex} size`)
      : undefined;
    if ((rangePosition === undefined) !== (rangeSize === undefined)) {
      throw new LanceError('INVALID_ARGUMENT', `Blob field ${field.name} row ${rowIndex} must set both position and size`);
    }
    if (rangeSize === 0n) {
      throw new LanceError('INVALID_ARGUMENT', `Blob field ${field.name} row ${rowIndex} range size must be greater than zero`);
    }
    if (rangePosition !== undefined && rangeSize !== undefined && rangePosition + rangeSize > MAX_BLOB_UINT64) {
      throw new LanceError('INVALID_ARGUMENT', `Blob field ${field.name} row ${rowIndex} range overflows uint64`);
    }
    if (data !== null && uri !== null) {
      throw new LanceError('INVALID_ARGUMENT', `Blob field ${field.name} row ${rowIndex} must set exactly one of data and uri`);
    }
    if (data === null && uri === null) {
      throw new LanceError('INVALID_ARGUMENT', `Blob field ${field.name} row ${rowIndex} must set data or uri`);
    }
    if (data !== null) {
      if (!(data instanceof Uint8Array)) {
        throw new LanceError('INVALID_ARGUMENT', `Blob field ${field.name} row ${rowIndex} data must be binary`);
      }
      if (rangePosition !== undefined) {
        throw new LanceError('INVALID_ARGUMENT', `Blob field ${field.name} row ${rowIndex} cannot set a range for data`);
      }
      return storeBytes(field.id, data, inlineThreshold, dedicatedThreshold);
    }
    if (typeof uri !== 'string' || uri.length === 0) {
      throw new LanceError('INVALID_ARGUMENT', `Blob field ${field.name} row ${rowIndex} URI must be a non-empty string`);
    }
    try {
      new URL(uri);
    } catch (error) {
      throw new LanceError('INVALID_ARGUMENT', `Blob field ${field.name} row ${rowIndex} URI must be absolute`, { cause: error });
    }
    if (externalMode === 'ingest') {
      const payload = await readBlobUriForIngest(storage, uri, rangePosition, rangeSize, basePaths);
      return storeBytes(field.id, payload, inlineThreshold, dedicatedThreshold);
    }
    const base = findBlobBase(uri, basePaths);
    if (base === undefined && configuration.allowExternalBlobOutsideBases !== true) {
      throw new LanceError(
        'INVALID_ARGUMENT',
        `Blob field ${field.name} row ${rowIndex} URI is outside registered bases; enable allowExternalBlobOutsideBases to reference it`,
      );
    }
    return base === undefined
      ? {
        kind: 3n,
        position: rangePosition ?? 0n,
        size: rangeSize ?? 0n,
        blob_id: 0n,
        blob_uri: uri,
      }
      : {
        kind: 3n,
        position: rangePosition ?? 0n,
        size: rangeSize ?? 0n,
        blob_id: BigInt(base.basePath.id),
        blob_uri: base.relativePath,
      };
  };

  const transformBlobPaths = async (
    field: LanceFieldDescriptor,
    value: LancePrimitiveColumnValue,
    rowIndex: number,
  ): Promise<LancePrimitiveColumnValue> => {
    if (isBlobV2Field(field)) return prepareBlobValue(field, value, rowIndex);
    if (!blobPathBranchIds.has(field.id)) return value;
    if (field.kind === 'repeated' &&
        (field.logicalType === 'list' || field.logicalType === 'large_list')) {
      if (value === null) {
        if (!field.nullable) {
          throw new LanceError('INVALID_ARGUMENT', `List field ${field.name} row ${rowIndex} is not nullable`);
        }
        return null;
      }
      if (!Array.isArray(value)) {
        throw new LanceError('INVALID_ARGUMENT', `List field ${field.name} row ${rowIndex} must be an array or null`);
      }
      const child = fieldsByParent.get(field.id)?.[0];
      if (child === undefined) {
        throw new LanceError('INVALID_ARGUMENT', `List field ${field.name} has no item field`);
      }
      return Promise.all(value.map((item) => transformBlobPaths(child, item, rowIndex)));
    }
    if (field.kind !== 'parent' || field.logicalType !== 'struct') {
      throw new LanceError('UNSUPPORTED_FEATURE', `Blob field ${field.name} requires Struct, List, or LargeList ancestors`);
    }
    if (value === null) {
      if (!field.nullable) {
        throw new LanceError('INVALID_ARGUMENT', `Struct field ${field.name} row ${rowIndex} is not nullable`);
      }
      return null;
    }
    if (!isBlobInputRecord(value)) {
      throw new LanceError('INVALID_ARGUMENT', `Struct field ${field.name} row ${rowIndex} must be a Struct or null for nested Blob writing`);
    }
    const transformed: Record<string, LancePrimitiveColumnValue> = { ...value };
    for (const child of fieldsByParent.get(field.id) ?? []) {
      if (!blobPathBranchIds.has(child.id)) continue;
      if (!Object.prototype.hasOwnProperty.call(value, child.name)) {
        throw new LanceError('INVALID_ARGUMENT', `Struct field ${field.name} row ${rowIndex} is missing child ${child.name}`);
      }
      transformed[child.name] = await transformBlobPaths(child, value[child.name]!, rowIndex);
    }
    return transformed;
  };

  const columns: LancePrimitiveColumnInput[] = [];
  for (const column of arrowTable.columns) {
    const blobFields = blobsByTopLevel.get(column.fieldId);
    if (blobFields === undefined) {
      columns.push({ fieldId: column.fieldId, values: column.values });
      continue;
    }
    const rootField = arrowTable.schema.fields.find((field) => field.id === column.fieldId);
    if (rootField === undefined) {
      throw new LanceError('INTERNAL_ERROR', `Arrow column ${column.fieldId} has no schema field`);
    }
    const values: LancePrimitiveColumnValue[] = [];
    for (let rowIndex = 0; rowIndex < column.values.length; rowIndex += 1) {
      values.push(await transformBlobPaths(rootField, column.values[rowIndex]!, rowIndex));
    }
    const inlineBlobPayloadsByFieldPath = new Map<string, Uint8Array>();
    for (const field of blobFields) {
      if (field.parentId === -1) continue;
      const inlineSize = inlineSizesByField.get(field.id) ?? 0;
      if (inlineSize > 0) {
        inlineBlobPayloadsByFieldPath.set(
          blobFieldPathKey(field, arrowTable.schema.fields),
          concatBytes(inlinePartsByField.get(field.id) ?? []),
        );
      }
    }
    const directBlob = isBlobV2Field(rootField);
    const directInlineSize = directBlob ? inlineSizesByField.get(rootField.id) ?? 0 : 0;
    columns.push({
      fieldId: column.fieldId,
      values,
      ...(directInlineSize === 0
        ? {}
        : { inlineBlobPayloads: concatBytes(inlinePartsByField.get(rootField.id) ?? []) }),
      ...(inlineBlobPayloadsByFieldPath.size === 0 ? {} : { inlineBlobPayloadsByFieldPath }),
    });
  }

  return {
    schema: physicalSchema,
    columns,
    sidecars: sidecars.map(({ id, chunks }) => ({ id, contents: concatBytes(chunks) })),
    managedBlobs: managedPath === undefined || managedSize === 0
      ? []
      : [{ path: managedPath, contents: concatBytes(managedParts) }],
  };
}

async function writePreparedBlobPayloads(
  storage: LanceWritableStorage,
  dataPath: string,
  prepared: PreparedBlobWriteTable,
): Promise<readonly string[]> {
  const fileName = dataPath.split('/').at(-1)!;
  const fileKey = fileName.endsWith('.lance') ? fileName.slice(0, -'.lance'.length) : fileName;
  const directory = dataPath.slice(0, dataPath.length - fileName.length);
  const writtenPaths: string[] = [];
  try {
    for (const sidecar of prepared.sidecars) {
      const path = `data/${directory}${fileKey}/${blobSidecarName(sidecar.id)}`;
      if (!await writeVerifiedLanceFile(storage, path, sidecar.contents)) {
        throw new LanceError('IO_FAILURE', 'Generated Blob sidecar path already exists');
      }
      writtenPaths.push(path);
    }
    for (const blob of prepared.managedBlobs) {
      if (!await writeVerifiedLanceFile(storage, blob.path, blob.contents)) {
        throw new LanceError('IO_FAILURE', 'Generated Managed Blob path already exists');
      }
      writtenPaths.push(blob.path);
    }
  } catch (error) {
    await Promise.allSettled(writtenPaths.map(async (path) => storage.deleteIfExists?.(path)));
    throw error;
  }
  return writtenPaths;
}

async function discardUnreferencedLanceFiles(storage: LanceWritableStorage, paths: readonly string[]): Promise<void> {
  await Promise.allSettled(paths.map(async (path) => storage.deleteIfExists?.(path)));
}

function lanceDataFileName(uuidBytes: Uint8Array): string {
  const binaryPrefix = Array.from(uuidBytes.subarray(0, 3), (value) => value.toString(2).padStart(8, '0')).join('');
  const hexSuffix = Array.from(uuidBytes.subarray(3), (value) => value.toString(16).padStart(2, '0')).join('');
  return `${binaryPrefix}${hexSuffix}.lance`;
}

function dataFileMetadata(
  file: Uint8Array | bigint,
  schema: LanceSchemaDescriptor,
  path: string,
  version: LanceFileVersion,
  physicalSchema: LanceSchemaDescriptor = schema,
  baseId?: number,
): LanceManifestDataFile {
  const physicalFields = primitivePhysicalColumnFields(physicalSchema);
  const physicalColumnIndices = new Map(physicalFields.map((field, index) => [field.id, index]));
  const fieldsById = new Map(physicalSchema.fields.map((field) => [field.id, field]));
  const packedRootIds = new Set(physicalSchema.fields.filter(isPackedStructField).map((field) => field.id));
  const packedChildIds = new Set<number>();
  for (const field of schema.fields) {
    let parentId = field.parentId;
    while (parentId !== -1) {
      if (packedRootIds.has(parentId)) {
        packedChildIds.add(field.id);
        break;
      }
      const parent = fieldsById.get(parentId);
      if (parent === undefined) break;
      parentId = parent.parentId;
    }
  }
  const fieldIds: number[] = [];
  const columnIndices: number[] = [];
  const blobRootIds = new Set(schema.fields.filter(isBlobV2Field).map((field) => field.id));
  const isBlobChild = (field: LanceFieldDescriptor): boolean => {
    let parentId = field.parentId;
    while (parentId !== -1) {
      if (blobRootIds.has(parentId)) return true;
      const parent = schema.fields.find((candidate) => candidate.id === parentId);
      if (parent === undefined) return false;
      parentId = parent.parentId;
    }
    return false;
  };
  for (const field of schema.fields) {
    if (isBlobChild(field) || packedChildIds.has(field.id)) continue;
    fieldIds.push(field.id);
    const columnIndex = physicalColumnIndices.get(field.id);
    if (columnIndex !== undefined) {
      columnIndices.push(columnIndex);
    } else if (field.kind === 'leaf') {
      throw new LanceError('INTERNAL_ERROR', `Leaf field ${field.id} has no physical data column`);
    } else {
      columnIndices.push(-1);
    }
  }
  return {
    path,
    fieldIds,
    columnIndices,
    fileMajorVersion: version.major,
    fileMinorVersion: version.minor,
    fileSizeBytes: typeof file === 'bigint' ? file : BigInt(file.byteLength),
    fileMetadataSizeBytes: 0n,
    ...(baseId === undefined ? {} : { baseId }),
  };
}

function assertSchemaFileVersion(schema: LanceSchemaDescriptor, version: LanceFileVersion): void {
  const usesDecimal32Or64 = schema.fields.some((field) =>
    lanceLogicalTypeUsesDecimal32Or64(field.logicalType));
  if (usesDecimal32Or64 && (version.major !== 2 || version.minor < 3)) {
    throw new LanceError('UNSUPPORTED_VERSION', 'Decimal32 and Decimal64 fields require Lance file version 2.3 or later');
  }
  const hasBlobV2 = schema.fields.some((field) => isBlobV2Field(field) || isBlobDescriptorEncodingField(field));
  const usesManagedBlobs = managedBlobSchemaEnabled(schema.metadata);
  if ((hasBlobV2 || usesManagedBlobs) && (version.major !== 2 || version.minor < 2)) {
    throw new LanceError('UNSUPPORTED_VERSION', 'Blob v2 requires Lance file version 2.2 or later');
  }
  if ((version.major !== 2 || version.minor < 2) &&
      schema.fields.some((field) => field.kind === 'repeated' && field.logicalType === 'map')) {
    throw new LanceError('UNSUPPORTED_VERSION', 'Map fields require stable Lance file version 2.2');
  }
  if (schema.fields.some((field) => isPackedStructField(field) &&
      !isBlobV2Field(field) && !isBlobDescriptorEncodingField(field)) &&
      (version.major !== 2 || version.minor < 1 || version.minor > 3)) {
    throw new LanceError('UNSUPPORTED_VERSION', 'Packed Struct writing requires Lance file version 2.1 or later');
  }
}

function encodePendingFragment(fragment: LanceManifestFragment): Uint8Array {
  const chunks: Uint8Array[] = [];
  for (const file of fragment.files) {
    const encodedDataFile = concatBytes([
      encodeProtoString(1, file.path),
      ...file.fieldIds.map((fieldId) => encodeProtoInt32(2, fieldId)),
      ...file.columnIndices.map((columnIndex) => encodeProtoInt32(3, columnIndex)),
      encodeProtoUint(4, BigInt(file.fileMajorVersion)),
      encodeProtoUint(5, BigInt(file.fileMinorVersion)),
      encodeProtoUint(6, file.fileSizeBytes),
    ]);
    chunks.push(encodeProtoBytes(2, encodedDataFile));
  }
  if (fragment.physicalRows !== 0n) chunks.push(encodeProtoUint(4, fragment.physicalRows));
  const lineageSequences = [
    { sequence: fragment.rowIdSequence, inlineField: 5, columnField: 12 },
    { sequence: fragment.lastUpdatedAtVersionSequence, inlineField: 7, columnField: 13 },
    { sequence: fragment.createdAtVersionSequence, inlineField: 9, columnField: 14 },
  ];
  for (const { sequence, inlineField, columnField } of lineageSequences) {
    if (sequence === undefined) continue;
    chunks.push(sequence.kind === 'inline'
      ? encodeProtoBytes(inlineField, sequence.bytes)
      : encodeProtoBytes(columnField, new Uint8Array(0)));
  }
  return concatBytes(chunks);
}

function encodeOverwriteTransaction(
  uuid: string,
  schema: LanceSchemaDescriptor,
  schemaMetadata: ReadonlyMap<string, Uint8Array>,
  fragment: LanceManifestFragment | undefined,
): Uint8Array {
  const overwrite: Uint8Array[] = [];
  if (fragment !== undefined) overwrite.push(encodeProtoBytes(1, encodePendingFragment(fragment)));
  for (const field of schema.fields) overwrite.push(encodeProtoBytes(2, encodeLanceFieldDescriptor(field)));
  for (const [key, value] of schemaMetadata) {
    overwrite.push(encodeProtoBytes(3, concatBytes([
      encodeProtoString(1, key),
      encodeProtoBytes(2, value),
    ])));
  }
  return concatBytes([
    encodeProtoString(2, uuid),
    encodeProtoBytes(102, concatBytes(overwrite)),
  ]);
}

export interface CreateLanceDatasetOptions extends LanceDatasetWriteOptions {
  readonly branch?: string;
  readonly allowExternalBlobOutsideBases?: boolean;
  readonly basePaths?: readonly LanceManifestBasePath[];
  readonly blobPackFileSizeThreshold?: number;
  readonly fileVersion?: LanceFileVersion;
  readonly compressionEncoders?: LanceCompressionEncoders;
  readonly externalBlobMode?: 'reference' | 'ingest';
  readonly enableStableRowIds?: boolean;
  /** Writes a fragment-tree snapshot that readers open with the same opt-in. */
  readonly enableUnstableFragmentTrees?: boolean;
}

export interface CreateLanceZoneMapIndexOptions extends LanceDatasetWriteOptions {
  readonly branch?: string;
  readonly compressionCodecs?: LanceCompressionCodecs;
  readonly enableUnstableDataOverlayFiles?: boolean;
  readonly enableUnstableFragmentTrees?: boolean;
  readonly fileVersion?: LanceFileVersion;
  readonly maxCommitRetries?: number;
  readonly name?: string;
  readonly rowsPerZone?: number;
  readonly signal?: AbortSignal;
  readonly useSeeds?: boolean;
  readonly storeNullBitmap?: boolean;
}

export interface CreateLanceBTreeIndexOptions extends LanceDatasetWriteOptions {
  readonly branch?: string;
  readonly compressionCodecs?: LanceCompressionCodecs;
  readonly enableUnstableDataOverlayFiles?: boolean;
  readonly enableUnstableFragmentTrees?: boolean;
  readonly fileVersion?: LanceFileVersion;
  readonly maxCommitRetries?: number;
  readonly name?: string;
  readonly signal?: AbortSignal;
}

export interface CreateLanceBitmapIndexOptions extends LanceDatasetWriteOptions {
  readonly branch?: string;
  readonly compressionCodecs?: LanceCompressionCodecs;
  readonly enableUnstableDataOverlayFiles?: boolean;
  readonly enableUnstableFragmentTrees?: boolean;
  readonly fileVersion?: LanceFileVersion;
  readonly maxCommitRetries?: number;
  readonly name?: string;
  readonly signal?: AbortSignal;
}

export interface CreateLanceBloomFilterIndexOptions extends LanceDatasetWriteOptions {
  readonly branch?: string;
  readonly compressionCodecs?: LanceCompressionCodecs;
  readonly enableUnstableDataOverlayFiles?: boolean;
  readonly enableUnstableFragmentTrees?: boolean;
  readonly fileVersion?: LanceFileVersion;
  readonly maxCommitRetries?: number;
  readonly name?: string;
  readonly numberOfItems?: number;
  readonly probability?: number;
  readonly signal?: AbortSignal;
}

export interface CreateLanceFtsIndexOptions extends LanceDatasetWriteOptions {
  readonly branch?: string;
  readonly enableUnstableDataOverlayFiles?: boolean;
  readonly enableUnstableFragmentTrees?: boolean;
  readonly fileVersion?: LanceFileVersion;
  readonly maxCommitRetries?: number;
  readonly name?: string;
  readonly signal?: AbortSignal;
  readonly targetPartitionBytes?: number;
  readonly tokenizer?: LanceFtsTokenizerOptions;
  readonly withPosition?: boolean;
}

export interface CreateLanceIvfFlatIndexOptions extends LanceDatasetWriteOptions {
  readonly branch?: string;
  readonly compressionCodecs?: LanceCompressionCodecs;
  readonly enableUnstableDataOverlayFiles?: boolean;
  readonly enableUnstableFragmentTrees?: boolean;
  readonly maxCommitRetries?: number;
  readonly maxIterations?: number;
  readonly metric?: LanceVectorMetric;
  readonly name?: string;
  readonly numPartitions?: number;
  readonly sampleRate?: number;
  readonly seed?: number;
  readonly signal?: AbortSignal;
  readonly targetPartitionSize?: number;
}

export interface CreateLanceIvfPqIndexOptions extends CreateLanceIvfFlatIndexOptions {
  readonly numBits?: 4 | 8;
  readonly numSubVectors?: number;
}

export type CreateLanceIvfSqIndexOptions = CreateLanceIvfFlatIndexOptions;

export interface CreateLanceIvfRqIndexOptions extends CreateLanceIvfFlatIndexOptions {
  readonly numBits?: number;
  readonly rotationType?: LanceRqRotationType;
  readonly pca?: LancePcaParams;
}

export interface CreateLanceIvfHnswFlatIndexOptions extends CreateLanceIvfFlatIndexOptions {
  readonly hnsw?: Partial<LanceHnswBuildParams>;
}

export interface CreateLanceIvfHnswPqIndexOptions extends CreateLanceIvfPqIndexOptions {
  readonly hnsw?: Partial<LanceHnswBuildParams>;
}

export interface CreateLanceIvfHnswSqIndexOptions extends CreateLanceIvfSqIndexOptions {
  readonly hnsw?: Partial<LanceHnswBuildParams>;
}

export interface MigrateLanceStableRowIdsOptions extends LanceDatasetWriteOptions {
  /** Selects the branch to update. Defaults to `main`. */
  readonly branch?: string;
  readonly enableUnstableDataOverlayFiles?: boolean;
  /** Opens and updates a fragment-tree dataset created with the same opt-in. */
  readonly enableUnstableFragmentTrees?: boolean;
  readonly signal?: AbortSignal;
}

export interface AppendLanceDatasetOptions extends LanceDatasetWriteOptions, LanceVersionPrecondition {
  /** Selects the branch to update. Defaults to `main`. */
  readonly branch?: string;
  readonly allowExternalBlobOutsideBases?: boolean;
  readonly blobPackFileSizeThreshold?: number;
  readonly enableUnstableDataOverlayFiles?: boolean;
  /** Opens and appends to a fragment-tree dataset created with the same opt-in. */
  readonly enableUnstableFragmentTrees?: boolean;
  readonly fileVersion?: LanceFileVersion;
  readonly compressionEncoders?: LanceCompressionEncoders;
  readonly externalBlobMode?: 'reference' | 'ingest';
  readonly maxCommitRetries?: number;
  readonly signal?: AbortSignal;
}

export interface CompactLanceDatasetOptions extends LanceDatasetWriteOptions {
  /** Selects the branch to update. Defaults to `main`. */
  readonly branch?: string;
  readonly blobPackFileSizeThreshold?: number;
  /** Allows compaction to discard coverage for indexes it cannot rebuild. Defaults to false. */
  readonly allowIndexCoverageLoss?: boolean;
  readonly compressionCodecs?: LanceCompressionCodecs;
  readonly compressionEncoders?: LanceCompressionEncoders;
  readonly enableUnstableDataOverlayFiles?: boolean;
  /** Opens and updates a fragment-tree dataset created with the same opt-in. */
  readonly enableUnstableFragmentTrees?: boolean;
  readonly fileVersion?: LanceFileVersion;
  /** Maximum retries when the source fragments remain unchanged. */
  readonly maxCommitRetries?: number;
  /** Defaults to every fragment. */
  readonly fragmentIds?: readonly bigint[];
  readonly signal?: AbortSignal;
  /** Maximum visible rows written to one replacement fragment. Defaults to 1,000,000. */
  readonly targetRowsPerFragment?: number;
}

export interface LanceSchemaProjection {
  readonly renames?: readonly {
    readonly fieldId: number;
    readonly name: string;
  }[];
  readonly dropFieldIds?: readonly number[];
}

export interface ProjectLanceSchemaOptions extends LanceDatasetWriteOptions {
  /** Selects the branch to update. Defaults to `main`. */
  readonly branch?: string;
  readonly enableUnstableDataOverlayFiles?: boolean;
  /** Opens and updates a fragment-tree dataset created with the same opt-in. */
  readonly enableUnstableFragmentTrees?: boolean;
  readonly maxCommitRetries?: number;
  readonly signal?: AbortSignal;
}

export interface LanceStringMapUpdate {
  readonly updates: ReadonlyMap<string, string | null>;
  /** Replaces this metadata map with the entries in `updates`. */
  readonly replace?: boolean;
}

export interface UpdateLanceDatasetMetadata {
  readonly config?: LanceStringMapUpdate;
  readonly tableMetadata?: LanceStringMapUpdate;
  readonly schemaMetadata?: LanceStringMapUpdate;
  readonly fieldMetadata?: ReadonlyMap<number, LanceStringMapUpdate>;
}

export interface UpdateLanceDatasetMetadataOptions extends LanceDatasetWriteOptions, LanceVersionPrecondition {
  /** Selects the branch to update. Defaults to `main`. */
  readonly branch?: string;
  readonly enableUnstableDataOverlayFiles?: boolean;
  /** Opens and updates a fragment-tree dataset created with the same opt-in. */
  readonly enableUnstableFragmentTrees?: boolean;
  readonly maxCommitRetries?: number;
  readonly signal?: AbortSignal;
}

export interface UpdateLanceDatasetConfigOptions extends UpdateLanceDatasetMetadataOptions {
  /** Replaces the table config with the entries in `updates`. */
  readonly replace?: boolean;
}

export interface AddLanceColumnsBackfill {
  readonly fragmentId: bigint;
  readonly rows: Table | RecordBatch;
}

export interface AddLanceColumnsOptions extends LanceDatasetWriteOptions {
  /** Selects the branch to update. Defaults to `main`. */
  readonly branch?: string;
  readonly backfills?: readonly AddLanceColumnsBackfill[];
  readonly compressionEncoders?: LanceCompressionEncoders;
  readonly enableUnstableDataOverlayFiles?: boolean;
  /** Opens and updates a fragment-tree dataset created with the same opt-in. */
  readonly enableUnstableFragmentTrees?: boolean;
  readonly fileVersion?: LanceFileVersion;
  readonly maxCommitRetries?: number;
  readonly signal?: AbortSignal;
}

export interface ReplaceLanceColumnsSelection {
  readonly fragmentId: bigint;
  readonly rows: Table | RecordBatch;
}

export interface ReplaceLanceColumnsOptions extends LanceDatasetWriteOptions, BlobWriteConfiguration {
  /** Selects the branch to update. Defaults to `main`. */
  readonly branch?: string;
  /** Defaults to true, matching the Lance transaction contract. */
  readonly dataChange?: boolean;
  readonly compressionEncoders?: LanceCompressionEncoders;
  readonly enableUnstableDataOverlayFiles?: boolean;
  /** Opens and updates a fragment-tree dataset created with the same opt-in. */
  readonly enableUnstableFragmentTrees?: boolean;
  readonly fileVersion?: LanceFileVersion;
  /** Maximum retries when the source fragments remain unchanged. */
  readonly maxCommitRetries?: number;
  readonly signal?: AbortSignal;
}

export interface DeleteLanceRowsSelection {
  readonly fragmentId: bigint;
  readonly rowOffsets: readonly (bigint | number)[];
}

export interface DeleteLanceRowsOptions extends LanceDatasetWriteOptions, LanceVersionPrecondition {
  /** Selects the branch to update. Defaults to `main`. */
  readonly branch?: string;
  readonly enableUnstableDataOverlayFiles?: boolean;
  /** Opens and updates a fragment-tree dataset created with the same opt-in. */
  readonly enableUnstableFragmentTrees?: boolean;
  readonly maxCommitRetries?: number;
  readonly signal?: AbortSignal;
}

export interface UpdateLanceRowsSelection {
  readonly fragmentId: bigint;
  readonly rowOffsets: readonly (bigint | number)[];
  readonly rows: Table | RecordBatch;
}

export interface UpdateLanceRowsOptions extends LanceDatasetWriteOptions, BlobWriteConfiguration, LanceVersionPrecondition {
  /** Selects the branch to update. Defaults to `main`. */
  readonly branch?: string;
  readonly compressionEncoders?: LanceCompressionEncoders;
  readonly enableUnstableDataOverlayFiles?: boolean;
  /** Opens and updates a fragment-tree dataset created with the same opt-in. */
  readonly enableUnstableFragmentTrees?: boolean;
  readonly fileVersion?: LanceFileVersion;
  readonly maxCommitRetries?: number;
  readonly signal?: AbortSignal;
}

function assignNewRowLineage(
  fragment: LanceManifestFragment,
  firstRowId: bigint,
  datasetVersion: bigint,
): LanceManifestFragment {
  return {
    ...fragment,
    rowIdSequence: {
      kind: 'inline',
      bytes: writeLanceRowIdRangeSequence(firstRowId, fragment.physicalRows),
    },
    createdAtVersionSequence: {
      kind: 'inline',
      bytes: writeLanceRowDatasetVersionRunSequence(fragment.physicalRows, datasetVersion),
    },
    lastUpdatedAtVersionSequence: {
      kind: 'inline',
      bytes: writeLanceRowDatasetVersionRunSequence(fragment.physicalRows, datasetVersion),
    },
  };
}

function fragmentVisibleRowCount(fragment: LanceManifestFragment): bigint {
  const deletedRows = fragment.deletionFile?.numDeletedRows ?? 0n;
  if (fragment.deletionFile !== undefined && fragment.deletionFile.numDeletedRows === undefined) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Fragment-tree mutations require a known deletion count');
  }
  if (deletedRows > fragment.physicalRows) {
    throw new LanceError('CORRUPT_FILE', 'Fragment deletion count exceeds its physical row count');
  }
  return fragment.physicalRows - deletedRows;
}

function updateFragmentTreeState(
  tree: LanceManifestFragmentTree,
  previousFragments: readonly LanceManifestFragment[],
  nextFragments: readonly LanceManifestFragment[],
): LanceManifestFragmentTree {
  const previousById = new Map(previousFragments.map((fragment) => [fragment.id, fragment]));
  const nextById = new Map(nextFragments.map((fragment) => [fragment.id, fragment]));
  if (previousById.size !== previousFragments.length || nextById.size !== nextFragments.length) {
    throw new LanceError('CORRUPT_FILE', 'Fragment-tree state contains duplicate fragment IDs');
  }
  const fragmentIds = [...new Set([...previousById.keys(), ...nextById.keys()])]
    .sort((left, right) => left < right ? -1 : left > right ? 1 : 0);
  const mutations: LanceFragmentTreeMutation[] = [];
  let nextActionSequence = tree.nextActionSequence;
  for (const fragmentId of fragmentIds) {
    const previous = previousById.get(fragmentId);
    const next = nextById.get(fragmentId);
    if (previous === next) continue;
    if (nextActionSequence < 1n || nextActionSequence >= MAX_ROW_ID) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Fragment-tree action sequence space is exhausted');
    }
    const previousCount = previous === undefined ? 0n : 1n;
    const nextCount = next === undefined ? 0n : 1n;
    const previousRows = previous?.physicalRows ?? 0n;
    const nextRows = next?.physicalRows ?? 0n;
    const previousVisibleRows = previous === undefined ? 0n : fragmentVisibleRowCount(previous);
    const nextVisibleRows = next === undefined ? 0n : fragmentVisibleRowCount(next);
    mutations.push({
      actionSequence: nextActionSequence,
      action: next === undefined
        ? { kind: 'remove_fragment', fragmentId }
        : { kind: 'upsert_fragment', fragment: next },
      fragmentCountDelta: nextCount - previousCount,
      totalRowsDelta: nextRows - previousRows,
      visibleRowsDelta: nextVisibleRows - previousVisibleRows,
    });
    nextActionSequence += 1n;
  }
  if (mutations.length === 0) return tree;
  if (tree.root.kind === 'inline') {
    if (tree.root.value.nextActionSequence !== tree.nextActionSequence || tree.mutationsSinceRoot.length !== 0) {
      throw new LanceError('CORRUPT_FILE', 'Inline fragment-tree sequence state is inconsistent');
    }
    return {
      root: {
        kind: 'inline',
        value: {
          ...tree.root.value,
          buffer: [...tree.root.value.buffer, ...mutations],
          nextActionSequence,
        },
      },
      mutationsSinceRoot: [],
      nextActionSequence,
    };
  }
  return {
    ...tree,
    mutationsSinceRoot: [...tree.mutationsSinceRoot, ...mutations],
    nextActionSequence,
  };
}

const MAX_FRAGMENT_TREE_MUTATIONS_BEFORE_SNAPSHOT = 512;

async function updateFragmentTreeStateForCommit(
  storage: LanceWritableStorage,
  tree: LanceManifestFragmentTree,
  previousFragments: readonly LanceManifestFragment[],
  nextFragments: readonly LanceManifestFragment[],
  signal?: AbortSignal,
): Promise<LanceManifestFragmentTree> {
  const updatedTree = updateFragmentTreeState(tree, previousFragments, nextFragments);
  if (updatedTree === tree) return tree;
  const bufferedMutationCount = updatedTree.root.kind === 'inline'
    ? updatedTree.root.value.buffer.length
    : updatedTree.mutationsSinceRoot.length;
  if (bufferedMutationCount < MAX_FRAGMENT_TREE_MUTATIONS_BEFORE_SNAPSHOT) return updatedTree;

  signal?.throwIfAborted();
  const snapshot = writeLanceFragmentTreeSnapshot(
    nextFragments,
    `_bt/leaf/${uuidV4().text}.lance`,
    { major: 2, minor: 2 },
  );
  for (const object of snapshot.objects) {
    signal?.throwIfAborted();
    if (!await writeVerifiedLanceFile(storage, object.path, object.contents)) {
      throw new LanceError('IO_FAILURE', 'Generated Lance fragment-tree object path already exists');
    }
  }
  return snapshot.tree;
}

/** Create a Lance table from an Arrow Table or RecordBatch. */
export async function createLanceDataset(
  storage: LanceWritableStorage,
  input: Table | RecordBatch,
  options: CreateLanceDatasetOptions = {},
): Promise<LanceDataset> {
  const openOptions = datasetOpenOptions(options);
  storage = storageForLanceBranch(storage, options.branch);
  if (options.enableStableRowIds !== undefined && typeof options.enableStableRowIds !== 'boolean') {
    throw new LanceError('INVALID_ARGUMENT', 'The enableStableRowIds option must be a boolean');
  }
  if (options.enableUnstableFragmentTrees !== undefined &&
      typeof options.enableUnstableFragmentTrees !== 'boolean') {
    throw new LanceError('INVALID_ARGUMENT', 'The enableUnstableFragmentTrees option must be a boolean');
  }
  const enableStableRowIds = options.enableStableRowIds ?? false;
  const version = options.fileVersion ?? { major: 2, minor: 2 };
  if (version.major !== 2 || version.minor < 1 || version.minor > 3) {
    throw new LanceError('UNSUPPORTED_VERSION', 'Table creation supports Lance data file versions 2.1–2.3');
  }
  const arrowTable = readArrowTable(input);
  const { schema, numRows } = arrowTable;
  assertSchemaFileVersion(schema, version);
  const prepared = await prepareBlobWriteTable(storage, arrowTable, options, options.basePaths ?? []);
  let dataFileSizeBytes: bigint | undefined;
  let fragment: LanceManifestFragment | undefined;
  let dataPath: string | undefined;
  if (numRows > 0) {
    const dataUuid = uuidV4();
    dataPath = lanceDataFileName(dataUuid.bytes);
    const writeResult = await writePrimitiveLanceFileIfAbsent(storage, `data/${dataPath}`, {
      schema: prepared.schema,
      columns: prepared.columns,
      version,
      ...(options.compressionEncoders === undefined ? {} : { compressionEncoders: options.compressionEncoders }),
    });
    if (!writeResult.created) {
      throw new LanceError('IO_FAILURE', 'Generated Lance data file path already exists');
    }
    dataFileSizeBytes = writeResult.fileSizeBytes;
    const dataFile = dataFileMetadata(dataFileSizeBytes, schema, dataPath, version, prepared.schema);
    const initialFragment: LanceManifestFragment = {
      id: 0n,
      files: [dataFile],
      physicalRows: BigInt(numRows),
      overlays: [],
      metadata: new Map(),
    };
    fragment = enableStableRowIds
      ? assignNewRowLineage(initialFragment, 0n, 1n)
      : initialFragment;
  }
  const transactionUuid = uuidV4().text;
  const transactionFile = `0-${transactionUuid}.txn`;
  const transaction = encodeOverwriteTransaction(
    transactionUuid,
    schema,
    schema.metadata,
    fragment,
  );
  const managedBlobFlags = managedBlobSchemaEnabled(schema.metadata) ? (1n << 14n) : 0n;
  const stableRowIdFlags = enableStableRowIds ? (1n << 1n) : 0n;
  const fragmentTreeEnabled = options.enableUnstableFragmentTrees ?? false;
  const fragmentTreeLeafPath = fragmentTreeEnabled
    ? `_bt/leaf/${uuidV4().text}.lance`
    : undefined;
  const fragmentTreeSnapshot = fragmentTreeEnabled
    ? writeLanceFragmentTreeSnapshot(fragment === undefined ? [] : [fragment], fragmentTreeLeafPath!, version)
    : undefined;
  const fragmentTreeFlag = fragmentTreeSnapshot === undefined ? 0n : (1n << 12n);
  const decimal32And64Flags = schema.fields.some((field) =>
    lanceLogicalTypeUsesDecimal32Or64(field.logicalType)) ? (1n << 23n) : 0n;
  const manifest: LanceManifest = {
    version: 1n,
    fields: schema.fields,
    schemaMetadata: schema.metadata,
    fragments: fragmentTreeSnapshot === undefined
      ? (fragment === undefined ? [] : [fragment])
      : [],
    dataFormat: { fileFormat: 'lance', version: `${version.major}.${version.minor}` },
    readerFeatureFlags: managedBlobFlags | stableRowIdFlags | fragmentTreeFlag | decimal32And64Flags,
    writerFeatureFlags: managedBlobFlags | stableRowIdFlags | fragmentTreeFlag | decimal32And64Flags,
    ...(fragment === undefined ? {} : { maxFragmentId: 0 }),
    ...(enableStableRowIds ? { nextRowId: BigInt(numRows) } : {}),
    ...(fragmentTreeSnapshot === undefined ? {} : { fragmentTree: fragmentTreeSnapshot.tree }),
    config: new Map(),
    tableMetadata: new Map(),
    basePaths: options.basePaths ?? [],
    fragmentTreePresent: fragmentTreeSnapshot !== undefined,
  };
  if (dataFileSizeBytes !== undefined && dataPath !== undefined) {
    await writePreparedBlobPayloads(storage, dataPath, prepared);
  }
  for (const object of fragmentTreeSnapshot?.objects ?? []) {
    if (!await writeVerifiedLanceFile(storage, object.path, object.contents)) {
      throw new LanceError('IO_FAILURE', 'Generated Lance fragment-tree object path already exists');
    }
  }
  if (!await writeVerifiedLanceFile(storage, `_transactions/${transactionFile}`, transaction)) {
    throw new LanceError('IO_FAILURE', 'Generated Lance transaction path already exists');
  }
  const manifestBytes = writeLanceManifestFile(manifest, {
    transactionFile,
    inlineTransaction: transaction,
  });
  if (!await publishLanceManifest(storage, 1n, 'inverted', manifestBytes, options)) {
    throw new LanceError('INVALID_ARGUMENT', 'A Lance dataset already has a version 1 manifest');
  }
  return LanceDataset.open(storage, {
    ...openOptions,
    version: 1n,
  });
}

function byteMapsEqual(
  left: ReadonlyMap<string, Uint8Array>,
  right: ReadonlyMap<string, Uint8Array>,
): boolean {
  if (left.size !== right.size) return false;
  for (const [key, leftValue] of left) {
    const rightValue = right.get(key);
    if (rightValue === undefined || leftValue.byteLength !== rightValue.byteLength) return false;
    for (let index = 0; index < leftValue.byteLength; index += 1) {
      if (leftValue[index] !== rightValue[index]) return false;
    }
  }
  return true;
}

function assertArrowSchemaMatches(
  candidate: LanceSchemaDescriptor,
  dataset: LanceDataset,
): void {
  assertArrowSchemaMatchesDescriptors(candidate, {
    fields: dataset.manifest.fields,
    metadata: dataset.manifest.schemaMetadata,
  });
}

function assertArrowSchemaMatchesDescriptors(
  candidate: LanceSchemaDescriptor,
  existingSchema: LanceSchemaDescriptor,
): void {
  const existing = existingSchema.fields;
  if (candidate.fields.length !== existing.length ||
      !byteMapsEqual(candidate.metadata, existingSchema.metadata)) {
    throw new LanceError('INVALID_ARGUMENT', 'Arrow schema must exactly match the Lance dataset schema');
  }
  const canonicalTimestamp = (type: string): string =>
    /^timestamp:(s|ms|us|ns)$/u.test(type) ? `${type}:-` : type;
  const mappedIds = new Map<number, number>();
  for (let index = 0; index < candidate.fields.length; index += 1) {
    const incoming = candidate.fields[index]!;
    const current = existing[index]!;
    const sameShape = incoming.name === current.name &&
      canonicalTimestamp(incoming.logicalType) === canonicalTimestamp(current.logicalType) &&
      incoming.nullable === current.nullable &&
      incoming.kind === current.kind &&
      byteMapsEqual(incoming.metadata, current.metadata);
    const sameParent = incoming.parentId === -1
      ? current.parentId === -1
      : mappedIds.get(incoming.parentId) === current.parentId;
    if (!sameShape || !sameParent) {
      throw new LanceError('INVALID_ARGUMENT', 'Arrow schema must exactly match the Lance dataset schema');
    }
    mappedIds.set(incoming.id, current.id);
  }
}

function schemaWithoutBlobChildren(schema: LanceSchemaDescriptor): LanceSchemaDescriptor {
  const blobRoots = new Set(schema.fields.filter(isBlobV2Field).map((field) => field.id));
  if (blobRoots.size === 0) return schema;
  const fieldsById = new Map(schema.fields.map((field) => [field.id, field]));
  const hasBlobAncestor = (field: LanceFieldDescriptor): boolean => {
    let parentId = field.parentId;
    while (parentId !== -1) {
      if (blobRoots.has(parentId)) return true;
      const parent = fieldsById.get(parentId);
      if (parent === undefined) return false;
      parentId = parent.parentId;
    }
    return false;
  };
  return {
    fields: schema.fields.filter((field) => !hasBlobAncestor(field)),
    metadata: schema.metadata,
  };
}

function assertArrowSchemaCompatibleForAppend(
  candidate: LanceSchemaDescriptor,
  dataset: LanceDataset,
): void {
  const existingSchema = {
    fields: dataset.manifest.fields,
    metadata: dataset.manifest.schemaMetadata,
  };
  for (const field of candidate.fields.filter(isBlobV2Field)) {
    validateBlobWriteSchema(field, candidate.fields);
  }
  for (const field of existingSchema.fields.filter(isBlobV2Field)) {
    validateBlobWriteSchema(field, existingSchema.fields);
  }
  assertArrowSchemaMatchesDescriptors(
    schemaWithoutBlobChildren(candidate),
    schemaWithoutBlobChildren(existingSchema),
  );
}

function alignArrowTableForAppend(table: WritableArrowTable, dataset: LanceDataset): WritableArrowTable {
  // Arrow assigns fresh IDs, while projected tables retain their original IDs.
  const incoming = schemaWithoutBlobChildren(table.schema).fields;
  const existing = schemaWithoutBlobChildren({
    fields: dataset.manifest.fields,
    metadata: dataset.manifest.schemaMetadata,
  }).fields;
  const ids = new Map(incoming.map((field, index) => [field.id, existing[index]!.id]));
  let nextId = dataset.manifest.fields.reduce((max, field) => Math.max(max, field.id), -1) + 1;
  for (const field of table.schema.fields) {
    if (ids.has(field.id)) continue;
    const parentId = ids.get(field.parentId);
    const matching = dataset.manifest.fields.find((candidate) =>
      candidate.parentId === parentId && candidate.name === field.name);
    ids.set(field.id, matching?.id ?? nextId++);
  }
  const existingById = new Map(dataset.manifest.fields.map((field) => [field.id, field]));
  const fields = table.schema.fields.map((field): LanceFieldDescriptor => {
    const id = ids.get(field.id)!;
    return {
      ...field,
      id,
      parentId: field.parentId === -1 ? -1 : ids.get(field.parentId)!,
      logicalType: existingById.get(id)?.logicalType ?? field.logicalType,
    };
  });
  return {
    ...table,
    schema: { ...table.schema, fields },
    columns: table.columns.map((column) => ({ ...column, fieldId: ids.get(column.fieldId)! })),
  };
}

function appendFileVersion(
  dataFormatVersion: string | undefined,
  requested: LanceFileVersion | undefined,
): LanceFileVersion {
  const match = /^2\.(1|2|3)$/u.exec(dataFormatVersion ?? '');
  if (match === null) {
    throw new LanceError('UNSUPPORTED_VERSION', 'Table append requires a Lance data format version of 2.1, 2.2, or 2.3');
  }
  const manifestVersion = { major: 2, minor: Number(match[1]) };
  if (requested !== undefined &&
      (requested.major !== manifestVersion.major || requested.minor !== manifestVersion.minor)) {
    throw new LanceError('UNSUPPORTED_VERSION', 'Appended data files must match the dataset data format version');
  }
  if (manifestVersion.major !== 2 || manifestVersion.minor < 1 || manifestVersion.minor > 3) {
    throw new LanceError('UNSUPPORTED_VERSION', 'Table append supports Lance data file versions 2.1–2.3');
  }
  return manifestVersion;
}

function nextFragmentId(dataset: LanceDataset): number {
  let maximum = dataset.manifest.maxFragmentId ?? -1;
  for (const fragment of dataset.manifest.fragments) {
    if (fragment.id > 0xffff_ffffn) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Lance fragment IDs exceed the manifest maximum fragment ID range');
    }
    if (fragment.id > BigInt(maximum)) maximum = Number(fragment.id);
  }
  if (maximum >= 0xffff_ffff) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Lance fragment ID space is exhausted');
  }
  return maximum + 1;
}

function encodeAppendTransaction(
  readVersion: bigint,
  uuid: string,
  fragment: LanceManifestFragment,
): Uint8Array {
  return concatBytes([
    encodeProtoUint(1, readVersion),
    encodeProtoString(2, uuid),
    encodeProtoBytes(100, encodeProtoBytes(1, encodePendingFragment(fragment))),
  ]);
}

function encodeReserveFragmentsTransaction(
  readVersion: bigint,
  uuid: string,
  count: number,
): Uint8Array {
  return concatBytes([
    encodeProtoUint(1, readVersion),
    encodeProtoString(2, uuid),
    encodeProtoBytes(107, encodeProtoUint(1, BigInt(count))),
  ]);
}

function encodeRewriteTransaction(
  readVersion: bigint,
  uuid: string,
  groups: readonly {
    readonly oldFragments: readonly LanceManifestFragment[];
    readonly newFragments: readonly LanceManifestFragment[];
  }[],
  rewrittenIndices: readonly {
    readonly oldId: Uint8Array;
    readonly metadata: LanceIndexMetadata;
  }[] = [],
): Uint8Array {
  const encodedGroups = groups.map((group) => encodeProtoBytes(3, concatBytes([
    ...group.oldFragments.map((fragment) =>
      encodeProtoBytes(1, encodeLanceManifestFragment(fragment))),
    ...group.newFragments.map((fragment) =>
      encodeProtoBytes(2, encodeLanceManifestFragment(fragment))),
  ])));
  const encodedIndices = rewrittenIndices.map(({ oldId, metadata }) => {
    const details = metadata.details;
    if (details === undefined) {
      throw new LanceError('CORRUPT_FILE', 'Rewritten index metadata has no index details');
    }
    return encodeProtoBytes(4, concatBytes([
      encodeProtoBytes(1, encodeProtoBytes(1, oldId)),
      encodeProtoBytes(2, encodeProtoBytes(1, metadata.uuid)),
      encodeProtoBytes(3, concatBytes([
        encodeProtoString(1, details.typeUrl),
        encodeProtoBytes(2, details.value),
      ])),
      encodeProtoUint(4, BigInt(metadata.indexVersion)),
      ...metadata.files.map((file) => encodeProtoBytes(5, concatBytes([
        encodeProtoString(1, file.path),
        encodeProtoUint(2, file.sizeBytes),
      ]))),
    ]));
  });
  return concatBytes([
    encodeProtoUint(1, readVersion),
    encodeProtoString(2, uuid),
    encodeProtoBytes(104, concatBytes([...encodedGroups, ...encodedIndices])),
  ]);
}

async function readTransactionOperation(
  storage: LanceWritableStorage,
  dataset: LanceDataset,
): Promise<number | undefined> {
  const transactionFile = dataset.manifest.transactionFile;
  if (transactionFile === undefined || !/^\d+-[0-9a-f-]+\.txn$/iu.test(transactionFile)) {
    return undefined;
  }
  const file = await storage.open(`_transactions/${transactionFile}`);
  try {
    if (file.size > 512n * 1024n * 1024n || file.size > BigInt(Number.MAX_SAFE_INTEGER)) {
      return undefined;
    }
    const fields = readProtoFields(await readExact(file, 0n, Number(file.size)));
    const operations = fields.filter((field) => field.number >= 100 && field.number <= 199);
    return operations.length === 1 ? operations[0]!.number : undefined;
  } finally {
    await file.close?.();
  }
}

async function readDataReplacementDetails(
  storage: LanceWritableStorage,
  dataset: LanceDataset,
): Promise<{ readonly fieldIds: ReadonlySet<number>; readonly dataChange: boolean }> {
  const transactionFile = dataset.manifest.transactionFile;
  if (transactionFile === undefined || !/^\d+-[0-9a-f-]+\.txn$/iu.test(transactionFile)) {
    throw new LanceError('CORRUPT_FILE', 'Data replacement transaction file is unavailable');
  }
  const file = await storage.open('_transactions/' + transactionFile);
  try {
    if (file.size > 512n * 1024n * 1024n || file.size > BigInt(Number.MAX_SAFE_INTEGER)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Data replacement transaction exceeds the writer read limit');
    }
    const transactionFields = readProtoFields(await readExact(file, 0n, Number(file.size)));
    const operationFields = transactionFields.filter((field) => field.number === 111);
    if (operationFields.length !== 1) {
      throw new LanceError('CORRUPT_FILE', 'Data replacement transaction must contain one operation');
    }
    const replacementFields = readProtoFields(asBytes(operationFields[0]!, 'data replacement operation'));
    let dataChange = true;
    for (const field of replacementFields) {
      if (field.number === 2) dataChange = asInteger(field, 'data replacement change flag') !== 0n;
    }
    const fieldIds = new Set<number>();
    for (const groupField of replacementFields) {
      if (groupField.number !== 1) continue;
      const groupFields = readProtoFields(asBytes(groupField, 'data replacement group'));
      for (const newFileField of groupFields) {
        if (newFileField.number !== 2) continue;
        const dataFileFields = readProtoFields(asBytes(newFileField, 'replacement data file'));
        for (const field of dataFileFields) {
          if (field.number !== 2) continue;
          const encodedIds = field.wireType === 0
            ? [asInteger(field, 'replacement data file field id')]
            : field.wireType === 2
              ? readPackedVarints(asBytes(field, 'packed replacement data file field ids'))
              : undefined;
          if (encodedIds === undefined) {
            throw new LanceError('CORRUPT_FILE', 'Replacement data file field IDs have an invalid wire type');
          }
          for (const fieldId of encodedIds) fieldIds.add(Number(BigInt.asIntN(32, fieldId)));
        }
      }
    }
    return { fieldIds, dataChange };
  } finally {
    await file.close?.();
  }
}

async function readIndexSectionBytes(
  storage: LanceWritableStorage,
  dataset: LanceDataset,
  signal?: AbortSignal,
): Promise<Uint8Array | undefined> {
  const position = dataset.manifest.indexSectionPosition;
  if (position === undefined) return undefined;
  const file = await storage.open(dataset.manifestPath);
  try {
    if (position < 0n || position + 4n > file.size) {
      throw new LanceError('CORRUPT_FILE', 'Lance index section position is outside the manifest file');
    }
    const prefix = await readExact(file, position, 4, signal);
    const length = new DataView(prefix.buffer, prefix.byteOffset, prefix.byteLength).getUint32(0, true);
    if (length > 512 * 1024 * 1024) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Lance index section exceeds the writer read limit');
    }
    const sectionLength = length + 4;
    if (position + BigInt(sectionLength) > file.size) {
      throw new LanceError('CORRUPT_FILE', 'Lance index section extends past the manifest file');
    }
    return await readExact(file, position, sectionLength, signal);
  } finally {
    await file.close?.();
  }
}

function updateIndexSectionForReplacement(
  section: Uint8Array | undefined,
  dataset: LanceDataset,
  name: string,
  newMetadata: Uint8Array,
): { readonly section: Uint8Array; readonly removedMetadata: readonly Uint8Array[] } {
  if (section === undefined) {
    if (dataset.indices.length !== 0) {
      throw new LanceError('CORRUPT_FILE', 'Index metadata count is inconsistent');
    }
    return {
      section: lengthPrefixSection(encodeProtoBytes(1, newMetadata), 'Lance index section'),
      removedMetadata: [],
    };
  }
  if (section.byteLength < 4) throw new LanceError('CORRUPT_FILE', 'Lance index section is truncated');
  const sectionLength = new DataView(section.buffer, section.byteOffset, section.byteLength).getUint32(0, true);
  if (sectionLength !== section.byteLength - 4) {
    throw new LanceError('CORRUPT_FILE', 'Lance index section length prefix does not match its payload');
  }
  const chunks: Uint8Array[] = [];
  const removedMetadata: Uint8Array[] = [];
  const fields = readProtoFields(section.subarray(4));
  let index = 0;
  for (const field of fields) {
    if (field.number !== 1) {
      chunks.push(field.encoded);
      continue;
    }
    const metadata = dataset.indices[index++];
    if (metadata === undefined) throw new LanceError('CORRUPT_FILE', 'Index metadata count is inconsistent');
    const metadataBytes = asBytes(field, 'index metadata');
    if (metadata.name === name) removedMetadata.push(metadataBytes);
    else chunks.push(field.encoded);
  }
  if (index !== dataset.indices.length) throw new LanceError('CORRUPT_FILE', 'Index metadata count is inconsistent');
  chunks.push(encodeProtoBytes(1, newMetadata));
  return {
    section: lengthPrefixSection(concatBytes(chunks), 'Lance index section'),
    removedMetadata,
  };
}

function encodeCreateIndexTransaction(
  readVersion: bigint,
  uuid: string,
  newMetadata: Uint8Array,
  removedMetadata: readonly Uint8Array[],
): Uint8Array {
  return concatBytes([
    encodeProtoUint(1, readVersion),
    encodeProtoString(2, uuid),
    encodeProtoBytes(103, concatBytes([
      encodeProtoBytes(1, newMetadata),
      ...removedMetadata.map((metadata) => encodeProtoBytes(2, metadata)),
    ])),
  ]);
}

/** Build a stable Zone Map segment for one top-level primitive field. */
export async function createLanceZoneMapIndex(
  storage: LanceWritableStorage,
  fieldId: number,
  options: CreateLanceZoneMapIndexOptions = {},
): Promise<LanceDataset> {
  storage = storageForLanceBranch(storage, options.branch);
  const rowsPerZone = options.rowsPerZone ?? 8192;
  const maxCommitRetries = options.maxCommitRetries ?? 8;
  if (!Number.isSafeInteger(rowsPerZone) || rowsPerZone <= 0 || rowsPerZone > 0xffff_ffff) {
    throw new LanceError('INVALID_ARGUMENT', 'Zone Map rows per zone must be a positive uint32');
  }
  if (!Number.isSafeInteger(maxCommitRetries) || maxCommitRetries < 0) {
    throw new LanceError('INVALID_ARGUMENT', 'Maximum index commit retries must be a non-negative safe integer');
  }
  if (options.useSeeds !== undefined && typeof options.useSeeds !== 'boolean') {
    throw new LanceError('INVALID_ARGUMENT', 'Zone Map useSeeds must be a boolean');
  }
  if (options.storeNullBitmap !== undefined && typeof options.storeNullBitmap !== 'boolean') {
    throw new LanceError('INVALID_ARGUMENT', 'Zone Map storeNullBitmap must be a boolean');
  }
  validateSchemaFieldId(fieldId);
  const openOptions = datasetOpenOptions(options);
  let current = await openWritableLanceDataset(storage, openOptions);
  let retries = 0;
  while (true) {
    options.signal?.throwIfAborted();
    if (current.version >= 0xffff_ffff_ffff_ffffn) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Lance dataset version space is exhausted');
    }
    const field = current.manifest.fields.find((candidate) => candidate.id === fieldId);
    if (field === undefined) throw new LanceError('INVALID_ARGUMENT', `Lance dataset has no field id ${fieldId}`);
    if (field.parentId !== -1 || field.kind !== 'leaf') {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Zone Map creation currently supports top-level primitive fields');
    }
    const name = options.name ?? zoneMapIndexName(field);
    if (typeof name !== 'string' || name.length === 0) {
      throw new LanceError('INVALID_ARGUMENT', 'Zone Map index name must be a non-empty string');
    }

    const indexUuid = uuidV4();
    const segment = await buildLanceZoneMapSegment(
      storage,
      current,
      field,
      {
        uuid: indexUuid,
        name,
        rowsPerZone,
        ...(options.useSeeds === undefined ? {} : { useSeeds: options.useSeeds }),
        ...(options.storeNullBitmap === undefined ? {} : { storeNullBitmap: options.storeNullBitmap }),
      },
      {
        ...(options.compressionCodecs === undefined ? {} : { compressionCodecs: options.compressionCodecs }),
        ...fileVersionReadOptions(options),
        ...(options.signal === undefined ? {} : { signal: options.signal }),
      },
    );
    const transactionUuid = uuidV4().text;
    const transactionFile = `${current.version}-${transactionUuid}.txn`;
    let wroteIndex = false;
    let wroteTransaction = false;
    // An unknown publication outcome must retain the files referenced by the manifest.
    let published: boolean | undefined = false;
    const nextVersion = current.version + 1n;
    try {
      if (!await writeVerifiedLanceFile(storage, segment.filePath, segment.fileContents)) {
        throw new LanceError('IO_FAILURE', 'Generated Zone Map index path already exists');
      }
      wroteIndex = true;
      const previousSection = await readIndexSectionBytes(storage, current, options.signal);
      const updatedSection = updateIndexSectionForReplacement(previousSection, current, name, segment.metadata);
      const transaction = encodeCreateIndexTransaction(
        current.version,
        transactionUuid,
        segment.metadata,
        updatedSection.removedMetadata,
      );
      if (!await writeVerifiedLanceFile(storage, `_transactions/${transactionFile}`, transaction)) {
        throw new LanceError('IO_FAILURE', 'Generated Lance transaction path already exists');
      }
      wroteTransaction = true;
      const manifest: LanceManifest = {
        ...current.manifest,
        version: nextVersion,
        ...(current.manifest.fragmentTreePresent ? { fragments: [] } : {}),
        transactionFile,
        transactionSectionPosition: 0n,
        indexSectionPosition: current.manifest.indexSectionPosition ?? 0n,
      };
      const manifestBytes = writeLanceManifestFile(manifest, {
        transactionFile,
        inlineTransaction: transaction,
        indexSection: updatedSection.section,
        preserveExistingManifest: current.manifest,
      });
      const naming = parseLanceExternalManifestPath(current.manifestPath)?.naming ?? 'inverted';
      options.signal?.throwIfAborted();
      published = undefined;
      published = await publishLanceManifest(storage, nextVersion, naming, manifestBytes, options);
    } finally {
      if (published === false) {
        await Promise.all([
          ...(wroteIndex ? [storage.deleteIfExists?.(segment.filePath)] : []),
          ...(wroteTransaction ? [storage.deleteIfExists?.(`_transactions/${transactionFile}`)] : []),
        ]);
      }
    }
    if (published) return openPublishedLanceDataset(storage, openOptions, nextVersion);
    const latest = await openWritableLanceDataset(storage, openOptions);
    if (latest.version <= current.version) {
      throw new LanceError('CONFLICT', 'The next Lance manifest version already exists');
    }
    if (retries >= maxCommitRetries) {
      throw new LanceError('CONFLICT', 'Zone Map index creation could not commit within the configured retry limit');
    }
    current = latest;
    retries += 1;
  }
}

/** Build and transactionally publish a Lance full-text index for a scalar text field. */
export async function createLanceFtsIndex(
  storage: LanceWritableStorage,
  fieldId: number,
  options: CreateLanceFtsIndexOptions = {},
): Promise<LanceDataset> {
  storage = storageForLanceBranch(storage, options.branch);
  const maxCommitRetries = options.maxCommitRetries ?? 8;
  if (!Number.isSafeInteger(maxCommitRetries) || maxCommitRetries < 0) {
    throw new LanceError('INVALID_ARGUMENT', 'Maximum index commit retries must be a non-negative safe integer');
  }
  if (options.withPosition !== undefined && typeof options.withPosition !== 'boolean') {
    throw new LanceError('INVALID_ARGUMENT', 'FTS withPosition must be a boolean');
  }
  const targetPartitionBytes = options.targetPartitionBytes ?? DEFAULT_LANCE_FTS_TARGET_PARTITION_BYTES;
  if (!Number.isSafeInteger(targetPartitionBytes) || targetPartitionBytes < 1) {
    throw new LanceError('INVALID_ARGUMENT', 'FTS targetPartitionBytes must be a positive safe integer');
  }
  validateSchemaFieldId(fieldId);
  const openOptions = datasetOpenOptions(options);
  const requestedTokenizer = options.tokenizer ?? {};
  const baseTokenizer: LanceFtsBaseTokenizer = requestedTokenizer.baseTokenizer ?? 'simple';
  if (baseTokenizer !== 'code' && (
    requestedTokenizer.splitIdentifiers !== undefined ||
    requestedTokenizer.splitOnNumerics !== undefined ||
    requestedTokenizer.preserveOriginal !== undefined ||
    requestedTokenizer.indexOperators !== undefined
  )) {
    throw new LanceError('INVALID_ARGUMENT', 'Code tokenizer options require the code base tokenizer');
  }
  if (baseTokenizer !== 'ngram' && (
    requestedTokenizer.minNgramLength !== undefined ||
    requestedTokenizer.maxNgramLength !== undefined ||
    requestedTokenizer.prefixOnly !== undefined
  )) {
    throw new LanceError('INVALID_ARGUMENT', 'N-gram options require the ngram base tokenizer');
  }
  const tokenizer = resolveLanceFtsTokenizerOptions({
    ...requestedTokenizer,
    baseTokenizer,
    maxTokenLength: requestedTokenizer.maxTokenLength === undefined ? 40 : requestedTokenizer.maxTokenLength,
    lowerCase: requestedTokenizer.lowerCase ?? true,
    asciiFolding: requestedTokenizer.asciiFolding ?? true,
  });
  tokenizeLanceBaseText('', tokenizer);

  let current = await openWritableLanceDataset(storage, openOptions);
  let retries = 0;
  while (true) {
    options.signal?.throwIfAborted();
    if (current.version >= 0xffff_ffff_ffff_ffffn) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Lance dataset version space is exhausted');
    }
    const field = current.manifest.fields.find((candidate) => candidate.id === fieldId);
    if (field === undefined) throw new LanceError('INVALID_ARGUMENT', `Lance dataset has no field id ${fieldId}`);
    if (field.parentId !== -1 || field.kind !== 'leaf') {
      throw new LanceError('UNSUPPORTED_FEATURE', 'FTS creation currently supports top-level scalar text fields');
    }
    if (field.logicalType !== 'string' && field.logicalType !== 'large_string') {
      throw new LanceError('INVALID_ARGUMENT', `FTS requires a Utf8 or LargeUtf8 field, got ${field.logicalType}`);
    }
    const name = options.name ?? `${field.name}_idx`;
    if (typeof name !== 'string' || name.length === 0) {
      throw new LanceError('INVALID_ARGUMENT', 'FTS index name must be a non-empty string');
    }

    const indexUuid = uuidV4();
    const fragmentIds = current.manifest.fragments.map((fragment) => {
      if (fragment.id < 0n || fragment.id > 0xffff_ffffn) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'FTS fragment coverage requires uint32 fragment IDs');
      }
      return fragment.id;
    });
    const segmentBuilder = new LanceFtsIndexSegmentBuilder({
      uuid: indexUuid.bytes,
      name,
      field,
      datasetVersion: current.version,
      fragmentBitmap: writeLanceRoaringDeletionVector(fragmentIds),
      targetPartitionBytes,
      tokenizer,
      withPosition: options.withPosition ?? false,
    });
    const wrotePaths: string[] = [];
    let wroteTransaction = false;
    let transactionPath: string | undefined;
    const cleanup = async (): Promise<void> => {
      await Promise.all([
        ...wrotePaths.map((path) => storage.deleteIfExists?.(path)),
        ...(wroteTransaction && transactionPath !== undefined
          ? [storage.deleteIfExists?.(transactionPath)]
          : []),
      ]);
    };
    const stageIndexFiles = async (
      files: readonly { readonly path: string; readonly contents: Uint8Array }[],
    ): Promise<void> => {
      for (const file of files) {
        const path = `_indices/${indexUuid.text}/${file.path}`;
        if (!await writeVerifiedLanceFile(storage, path, file.contents)) {
          throw new LanceError('IO_FAILURE', 'Generated FTS index path already exists');
        }
        wrotePaths.push(path);
      }
    };

    let published: boolean | undefined = false;
    const nextVersion = current.version + 1n;
    try {
      const rowIdIterator = current.scanPrimitiveColumn(-3, options.signal === undefined
        ? {}
        : { signal: options.signal })[Symbol.asyncIterator]();
      try {
        for await (const value of current.scanPrimitiveColumn(fieldId, options.signal === undefined
          ? {}
          : { signal: options.signal })) {
          const rowId = await rowIdIterator.next();
          if (rowId.done || typeof rowId.value !== 'bigint') {
            throw new LanceError('CORRUPT_FILE', 'FTS text rows do not align with the dataset row identity scan');
          }
          if (value !== null && typeof value !== 'string') {
            throw new LanceError('CORRUPT_FILE', 'FTS text scan returned a non-string value');
          }
          segmentBuilder.addDocument({ rowId: rowId.value, text: value });
          await stageIndexFiles(segmentBuilder.takeCompletedFiles());
        }
        if (!(await rowIdIterator.next()).done) {
          throw new LanceError('CORRUPT_FILE', 'FTS row identity scan contains excess rows');
        }
      } finally {
        await rowIdIterator.return?.();
      }
      const segment = segmentBuilder.finish();
      await stageIndexFiles(segment.files);
      const indexSection = await readIndexSectionBytes(storage, current, options.signal);
      const updatedSection = updateIndexSectionForReplacement(indexSection, current, name, segment.metadata);
      const transactionUuid = uuidV4().text;
      const transactionFile = `${current.version}-${transactionUuid}.txn`;
      const transaction = encodeCreateIndexTransaction(
        current.version,
        transactionUuid,
        segment.metadata,
        updatedSection.removedMetadata,
      );
      transactionPath = `_transactions/${transactionFile}`;
      if (!await writeVerifiedLanceFile(storage, transactionPath, transaction)) {
        throw new LanceError('IO_FAILURE', 'Generated Lance transaction path already exists');
      }
      wroteTransaction = true;
      const manifest: LanceManifest = {
        ...current.manifest,
        version: nextVersion,
        ...(current.manifest.fragmentTreePresent ? { fragments: [] } : {}),
        transactionFile,
        transactionSectionPosition: 0n,
        indexSectionPosition: current.manifest.indexSectionPosition ?? 0n,
      };
      const manifestBytes = writeLanceManifestFile(manifest, {
        transactionFile,
        inlineTransaction: transaction,
        indexSection: updatedSection.section,
        preserveExistingManifest: current.manifest,
      });
      const naming = parseLanceExternalManifestPath(current.manifestPath)?.naming ?? 'inverted';
      options.signal?.throwIfAborted();
      published = undefined;
      published = await publishLanceManifest(storage, nextVersion, naming, manifestBytes, options);
    } catch (error) {
      if (published === false) await cleanup();
      throw error;
    }
    if (published) return openPublishedLanceDataset(storage, openOptions, nextVersion);
    await cleanup();

    const latest = await openWritableLanceDataset(storage, openOptions);
    if (latest.version <= current.version) {
      throw new LanceError('CONFLICT', 'The next Lance manifest version already exists');
    }
    if (retries >= maxCommitRetries) {
      throw new LanceError('CONFLICT', 'FTS index creation could not commit within the configured retry limit');
    }
    current = latest;
    retries += 1;
  }
}

/** Build and transactionally publish a stable BTree v1 index for a top-level primitive field. */
export async function createLanceBTreeIndex(
  storage: LanceWritableStorage,
  fieldId: number,
  options: CreateLanceBTreeIndexOptions = {},
): Promise<LanceDataset> {
  storage = storageForLanceBranch(storage, options.branch);
  const maxCommitRetries = options.maxCommitRetries ?? 8;
  if (!Number.isSafeInteger(maxCommitRetries) || maxCommitRetries < 0) {
    throw new LanceError('INVALID_ARGUMENT', 'Maximum index commit retries must be a non-negative safe integer');
  }
  validateSchemaFieldId(fieldId);
  const openOptions = datasetOpenOptions(options);
  let current = await openWritableLanceDataset(storage, openOptions);
  let retries = 0;
  while (true) {
    options.signal?.throwIfAborted();
    if (current.version >= 0xffff_ffff_ffff_ffffn) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Lance dataset version space is exhausted');
    }
    const field = current.manifest.fields.find((candidate) => candidate.id === fieldId);
    if (field === undefined) throw new LanceError('INVALID_ARGUMENT', `Lance dataset has no field id ${fieldId}`);
    if (field.parentId !== -1 || field.kind !== 'leaf') {
      throw new LanceError('UNSUPPORTED_FEATURE', 'BTree creation currently supports top-level primitive fields');
    }
    const btreeType = field.logicalType;
    const supportedBTreeType = new Set([
      'null', 'bool', 'int8', 'int16', 'int32', 'int64', 'uint8', 'uint16', 'uint32', 'uint64',
      'halffloat', 'float', 'double', 'string', 'large_string', 'binary', 'large_binary',
      'date32:day', 'date64:ms', 'time32:s', 'time32:ms', 'time64:us', 'time64:ns',
    ]).has(btreeType) || btreeType.startsWith('timestamp:') || btreeType.startsWith('duration:') ||
      btreeType.startsWith('decimal:') || /^fixed_size_binary:\d+$/u.test(btreeType);
    if (!supportedBTreeType) {
      throw new LanceError('UNSUPPORTED_FEATURE', `BTree creation does not support field type ${btreeType}`);
    }
    const name = options.name ?? lanceBTreeIndexName(field);
    if (typeof name !== 'string' || name.length === 0) {
      throw new LanceError('INVALID_ARGUMENT', 'BTree index name must be a non-empty string');
    }

    const indexUuid = uuidV4();
    const segment = await buildLanceBTreeIndexSegment(
      storage,
      current,
      field,
      { uuid: indexUuid, name },
      {
        ...(options.compressionCodecs === undefined ? {} : { compressionCodecs: options.compressionCodecs }),
        ...fileVersionReadOptions(options),
        ...(options.signal === undefined ? {} : { signal: options.signal }),
      },
    );

    const transactionUuid = uuidV4().text;
    const transactionFile = `${current.version}-${transactionUuid}.txn`;
    let wrotePageLookup = false;
    let wrotePageData = false;
    let wroteTransaction = false;
    const cleanup = async (): Promise<void> => {
      await Promise.all([
        ...(wrotePageLookup ? [storage.deleteIfExists?.(segment.pageLookupPath)] : []),
        ...(wrotePageData ? [storage.deleteIfExists?.(segment.pageDataPath)] : []),
        ...(wroteTransaction ? [storage.deleteIfExists?.(`_transactions/${transactionFile}`)] : []),
      ]);
    };

    let published: boolean | undefined = false;
    const nextVersion = current.version + 1n;
    try {
      if (!await writeVerifiedLanceFile(storage, segment.pageLookupPath, segment.pageLookupContents)) {
        throw new LanceError('IO_FAILURE', 'Generated BTree page lookup path already exists');
      }
      wrotePageLookup = true;
      if (!await writeVerifiedLanceFile(storage, segment.pageDataPath, segment.pageDataContents)) {
        throw new LanceError('IO_FAILURE', 'Generated BTree page data path already exists');
      }
      wrotePageData = true;

      const previousSection = await readIndexSectionBytes(storage, current, options.signal);
      const updatedSection = updateIndexSectionForReplacement(previousSection, current, name, segment.metadata);
      const transaction = encodeCreateIndexTransaction(
        current.version,
        transactionUuid,
        segment.metadata,
        updatedSection.removedMetadata,
      );
      if (!await writeVerifiedLanceFile(storage, `_transactions/${transactionFile}`, transaction)) {
        throw new LanceError('IO_FAILURE', 'Generated Lance transaction path already exists');
      }
      wroteTransaction = true;
      const manifest: LanceManifest = {
        ...current.manifest,
        version: nextVersion,
        ...(current.manifest.fragmentTreePresent ? { fragments: [] } : {}),
        transactionFile,
        transactionSectionPosition: 0n,
        indexSectionPosition: current.manifest.indexSectionPosition ?? 0n,
      };
      const manifestBytes = writeLanceManifestFile(manifest, {
        transactionFile,
        inlineTransaction: transaction,
        indexSection: updatedSection.section,
        preserveExistingManifest: current.manifest,
      });
      const naming = parseLanceExternalManifestPath(current.manifestPath)?.naming ?? 'inverted';
      options.signal?.throwIfAborted();
      published = undefined;
      published = await publishLanceManifest(storage, nextVersion, naming, manifestBytes, options);
      if (published) return openPublishedLanceDataset(storage, openOptions, nextVersion);
    } finally {
      if (published === false) await cleanup();
    }

    const latest = await openWritableLanceDataset(storage, openOptions);
    if (latest.version <= current.version) {
      throw new LanceError('CONFLICT', 'The next Lance manifest version already exists');
    }
    if (retries >= maxCommitRetries) {
      throw new LanceError('CONFLICT', 'BTree index creation could not commit within the configured retry limit');
    }
    current = latest;
    retries += 1;
  }
}

/** Build and transactionally publish a stable Bitmap v1 index for a top-level primitive field. */
export async function createLanceBitmapIndex(
  storage: LanceWritableStorage,
  fieldId: number,
  options: CreateLanceBitmapIndexOptions = {},
): Promise<LanceDataset> {
  storage = storageForLanceBranch(storage, options.branch);
  const maxCommitRetries = options.maxCommitRetries ?? 8;
  if (!Number.isSafeInteger(maxCommitRetries) || maxCommitRetries < 0) {
    throw new LanceError('INVALID_ARGUMENT', 'Maximum index commit retries must be a non-negative safe integer');
  }
  validateSchemaFieldId(fieldId);
  const openOptions = datasetOpenOptions(options);
  let current = await openWritableLanceDataset(storage, openOptions);
  let retries = 0;
  while (true) {
    options.signal?.throwIfAborted();
    if (current.version >= 0xffff_ffff_ffff_ffffn) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Lance dataset version space is exhausted');
    }
    const field = current.manifest.fields.find((candidate) => candidate.id === fieldId);
    if (field === undefined) throw new LanceError('INVALID_ARGUMENT', `Lance dataset has no field id ${fieldId}`);
    if (field.parentId !== -1 || field.kind !== 'leaf') {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Bitmap creation currently supports top-level primitive fields');
    }
    const bitmapType = field.logicalType;
    const supportedBitmapType = new Set([
      'null', 'bool', 'int8', 'int16', 'int32', 'int64', 'uint8', 'uint16', 'uint32', 'uint64',
      'halffloat', 'float', 'double', 'string', 'large_string', 'binary', 'large_binary',
      'date32:day', 'date64:ms', 'time32:s', 'time32:ms', 'time64:us', 'time64:ns',
    ]).has(bitmapType) || bitmapType.startsWith('timestamp:') || bitmapType.startsWith('duration:') ||
      bitmapType.startsWith('decimal:') || /^fixed_size_binary:\d+$/u.test(bitmapType);
    if (!supportedBitmapType) {
      throw new LanceError('UNSUPPORTED_FEATURE', `Bitmap creation does not support field type ${bitmapType}`);
    }
    const name = options.name ?? lanceBitmapIndexName(field);
    if (typeof name !== 'string' || name.length === 0) {
      throw new LanceError('INVALID_ARGUMENT', 'Bitmap index name must be a non-empty string');
    }

    const indexUuid = uuidV4();
    const segment = await buildLanceBitmapIndexSegment(
      storage,
      current,
      field,
      { uuid: indexUuid, name },
      {
        ...(options.compressionCodecs === undefined ? {} : { compressionCodecs: options.compressionCodecs }),
        ...fileVersionReadOptions(options),
        ...(options.signal === undefined ? {} : { signal: options.signal }),
      },
    );

    const transactionUuid = uuidV4().text;
    const transactionFile = `${current.version}-${transactionUuid}.txn`;
    let wroteIndex = false;
    let wroteTransaction = false;
    const cleanup = async (): Promise<void> => {
      await Promise.all([
        ...(wroteIndex ? [storage.deleteIfExists?.(segment.filePath)] : []),
        ...(wroteTransaction ? [storage.deleteIfExists?.(`_transactions/${transactionFile}`)] : []),
      ]);
    };

    let published: boolean | undefined = false;
    const nextVersion = current.version + 1n;
    try {
      if (!await writeVerifiedLanceFile(storage, segment.filePath, segment.fileContents)) {
        throw new LanceError('IO_FAILURE', 'Generated Bitmap index path already exists');
      }
      wroteIndex = true;
      const previousSection = await readIndexSectionBytes(storage, current, options.signal);
      const updatedSection = updateIndexSectionForReplacement(previousSection, current, name, segment.metadata);
      const transaction = encodeCreateIndexTransaction(
        current.version,
        transactionUuid,
        segment.metadata,
        updatedSection.removedMetadata,
      );
      if (!await writeVerifiedLanceFile(storage, `_transactions/${transactionFile}`, transaction)) {
        throw new LanceError('IO_FAILURE', 'Generated Lance transaction path already exists');
      }
      wroteTransaction = true;
      const manifest: LanceManifest = {
        ...current.manifest,
        version: nextVersion,
        ...(current.manifest.fragmentTreePresent ? { fragments: [] } : {}),
        transactionFile,
        transactionSectionPosition: 0n,
        indexSectionPosition: current.manifest.indexSectionPosition ?? 0n,
      };
      const manifestBytes = writeLanceManifestFile(manifest, {
        transactionFile,
        inlineTransaction: transaction,
        indexSection: updatedSection.section,
        preserveExistingManifest: current.manifest,
      });
      const naming = parseLanceExternalManifestPath(current.manifestPath)?.naming ?? 'inverted';
      options.signal?.throwIfAborted();
      published = undefined;
      published = await publishLanceManifest(storage, nextVersion, naming, manifestBytes, options);
    } catch (error) {
      if (published === false) await cleanup();
      throw error;
    }
    if (published) return openPublishedLanceDataset(storage, openOptions, nextVersion);
    await cleanup();

    const latest = await openWritableLanceDataset(storage, openOptions);
    if (latest.version <= current.version) {
      throw new LanceError('CONFLICT', 'The next Lance manifest version already exists');
    }
    if (retries >= maxCommitRetries) {
      throw new LanceError('CONFLICT', 'Bitmap index creation could not commit within the configured retry limit');
    }
    current = latest;
    retries += 1;
  }
}

/** Build and transactionally publish a Bloom Filter v0 index for a top-level scalar field. */
export async function createLanceBloomFilterIndex(
  storage: LanceWritableStorage,
  fieldId: number,
  options: CreateLanceBloomFilterIndexOptions = {},
): Promise<LanceDataset> {
  storage = storageForLanceBranch(storage, options.branch);
  const maxCommitRetries = options.maxCommitRetries ?? 8;
  if (!Number.isSafeInteger(maxCommitRetries) || maxCommitRetries < 0) {
    throw new LanceError('INVALID_ARGUMENT', 'Maximum index commit retries must be a non-negative safe integer');
  }
  const parameters: LanceBloomFilterParameters = {
    numberOfItems: options.numberOfItems ?? 8192,
    probability: options.probability ?? 0.00057,
  };
  if (!Number.isSafeInteger(parameters.numberOfItems) || parameters.numberOfItems < 1) {
    throw new LanceError('INVALID_ARGUMENT', 'Bloom Filter numberOfItems must be a positive safe integer');
  }
  if (!Number.isFinite(parameters.probability) || parameters.probability <= 0 || parameters.probability >= 1) {
    throw new LanceError('INVALID_ARGUMENT', 'Bloom Filter probability must be between zero and one');
  }
  validateSchemaFieldId(fieldId);
  const openOptions = datasetOpenOptions(options);
  let current = await openWritableLanceDataset(storage, openOptions);
  let retries = 0;
  while (true) {
    options.signal?.throwIfAborted();
    if (current.version >= 0xffff_ffff_ffff_ffffn) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Lance dataset version space is exhausted');
    }
    const field = current.manifest.fields.find((candidate) => candidate.id === fieldId);
    if (field === undefined) throw new LanceError('INVALID_ARGUMENT', `Lance dataset has no field id ${fieldId}`);
    if (field.parentId !== -1 || field.kind !== 'leaf') {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Bloom Filter creation currently supports top-level scalar fields');
    }
    const name = options.name ?? lanceBloomFilterIndexName(field);
    if (typeof name !== 'string' || name.length === 0) {
      throw new LanceError('INVALID_ARGUMENT', 'Bloom Filter index name must be a non-empty string');
    }

    const indexUuid = uuidV4();
    const segment = await buildLanceBloomFilterIndexSegment(
      storage,
      current,
      field,
      { uuid: indexUuid, name, ...parameters },
      {
        ...(options.compressionCodecs === undefined ? {} : { compressionCodecs: options.compressionCodecs }),
        ...fileVersionReadOptions(options),
        ...(options.signal === undefined ? {} : { signal: options.signal }),
      },
    );

    const transactionUuid = uuidV4().text;
    const transactionFile = `${current.version}-${transactionUuid}.txn`;
    let wroteIndex = false;
    let wroteTransaction = false;
    const cleanup = async (): Promise<void> => {
      await Promise.all([
        ...(wroteIndex ? [storage.deleteIfExists?.(segment.filePath)] : []),
        ...(wroteTransaction ? [storage.deleteIfExists?.(`_transactions/${transactionFile}`)] : []),
      ]);
    };

    let published: boolean | undefined = false;
    const nextVersion = current.version + 1n;
    try {
      if (!await writeVerifiedLanceFile(storage, segment.filePath, segment.fileContents)) {
        throw new LanceError('IO_FAILURE', 'Generated Bloom Filter index path already exists');
      }
      wroteIndex = true;
      const previousSection = await readIndexSectionBytes(storage, current, options.signal);
      const updatedSection = updateIndexSectionForReplacement(previousSection, current, name, segment.metadata);
      const transaction = encodeCreateIndexTransaction(
        current.version,
        transactionUuid,
        segment.metadata,
        updatedSection.removedMetadata,
      );
      if (!await writeVerifiedLanceFile(storage, `_transactions/${transactionFile}`, transaction)) {
        throw new LanceError('IO_FAILURE', 'Generated Lance transaction path already exists');
      }
      wroteTransaction = true;
      const manifest: LanceManifest = {
        ...current.manifest,
        version: nextVersion,
        ...(current.manifest.fragmentTreePresent ? { fragments: [] } : {}),
        transactionFile,
        transactionSectionPosition: 0n,
        indexSectionPosition: current.manifest.indexSectionPosition ?? 0n,
      };
      const manifestBytes = writeLanceManifestFile(manifest, {
        transactionFile,
        inlineTransaction: transaction,
        indexSection: updatedSection.section,
        preserveExistingManifest: current.manifest,
      });
      const naming = parseLanceExternalManifestPath(current.manifestPath)?.naming ?? 'inverted';
      options.signal?.throwIfAborted();
      published = undefined;
      published = await publishLanceManifest(storage, nextVersion, naming, manifestBytes, options);
    } catch (error) {
      if (published === false) await cleanup();
      throw error;
    }
    if (published) return openPublishedLanceDataset(storage, openOptions, nextVersion);
    await cleanup();

    const latest = await openWritableLanceDataset(storage, openOptions);
    if (latest.version <= current.version) {
      throw new LanceError('CONFLICT', 'The next Lance manifest version already exists');
    }
    if (retries >= maxCommitRetries) {
      throw new LanceError('CONFLICT', 'Bloom Filter index creation could not commit within the configured retry limit');
    }
    current = latest;
    retries += 1;
  }
}

/** Creates and commits a V3 IVF_FLAT vector index for a top-level vector field. */
export function createLanceIvfFlatIndex(
  storage: LanceWritableStorage,
  fieldId: number,
  options: CreateLanceIvfFlatIndexOptions = {},
): Promise<LanceDataset> {
  return createLanceIvfIndex(storage, fieldId, options);
}

/** Creates and commits a V3 IVF_PQ vector index for a top-level vector field. */
export function createLanceIvfPqIndex(
  storage: LanceWritableStorage,
  fieldId: number,
  options: CreateLanceIvfPqIndexOptions = {},
): Promise<LanceDataset> {
  const numBits = options.numBits ?? 8;
  if (numBits !== 4 && numBits !== 8) {
    throw new LanceError('INVALID_ARGUMENT', 'IVF_PQ numBits must be 4 or 8');
  }
  const numSubVectors = options.numSubVectors ?? 16;
  if (!Number.isSafeInteger(numSubVectors) || numSubVectors < 1) {
    throw new LanceError('INVALID_ARGUMENT', 'IVF_PQ numSubVectors must be a positive safe integer');
  }
  if (numBits === 4 && numSubVectors % 2 !== 0) {
    throw new LanceError('INVALID_ARGUMENT', 'IVF_PQ numSubVectors must be even for 4-bit codes');
  }
  return createLanceIvfIndex(storage, fieldId, options, { numBits, numSubVectors });
}

/** Creates and commits a V3 IVF_SQ vector index for a top-level vector field. */
export function createLanceIvfSqIndex(
  storage: LanceWritableStorage,
  fieldId: number,
  options: CreateLanceIvfSqIndexOptions = {},
): Promise<LanceDataset> {
  return createLanceIvfIndex(storage, fieldId, options, undefined, true);
}

/** Creates and commits a V3 IVF_RQ index, or a V4 index when PCA is enabled. */
export function createLanceIvfRqIndex(
  storage: LanceWritableStorage,
  fieldId: number,
  options: CreateLanceIvfRqIndexOptions = {},
): Promise<LanceDataset> {
  const numBits = options.numBits ?? 5;
  if (!Number.isSafeInteger(numBits) || numBits < 1 || numBits > 9) {
    throw new LanceError('INVALID_ARGUMENT', 'IVF_RQ numBits must be between 1 and 9');
  }
  const rotationType = options.rotationType ?? 'fast';
  if (rotationType !== 'fast' && rotationType !== 'matrix') {
    throw new LanceError('INVALID_ARGUMENT', 'IVF_RQ rotationType must be fast or matrix');
  }
  return createLanceIvfIndex(storage, fieldId, options, undefined, false, {
    numBits,
    rotationType,
    ...(options.pca === undefined ? {} : { pca: options.pca }),
  });
}

/** Creates and commits a V3 IVF_HNSW_FLAT vector index for a top-level vector field. */
export function createLanceIvfHnswFlatIndex(
  storage: LanceWritableStorage,
  fieldId: number,
  options: CreateLanceIvfHnswFlatIndexOptions = {},
): Promise<LanceDataset> {
  const hnsw = lanceHnswBuildParams(options.hnsw);
  return createLanceIvfIndex(storage, fieldId, options, undefined, false, undefined, hnsw);
}

/** Creates and commits a V3 IVF_HNSW_PQ vector index for a top-level vector field. */
export function createLanceIvfHnswPqIndex(
  storage: LanceWritableStorage,
  fieldId: number,
  options: CreateLanceIvfHnswPqIndexOptions = {},
): Promise<LanceDataset> {
  const numBits = options.numBits ?? 8;
  if (numBits !== 4 && numBits !== 8) {
    throw new LanceError('INVALID_ARGUMENT', 'IVF_HNSW_PQ numBits must be 4 or 8');
  }
  const numSubVectors = options.numSubVectors ?? 16;
  if (!Number.isSafeInteger(numSubVectors) || numSubVectors < 1 ||
      (numBits === 4 && numSubVectors % 2 !== 0)) {
    throw new LanceError('INVALID_ARGUMENT', 'IVF_HNSW_PQ numSubVectors is invalid for its bit width');
  }
  return createLanceIvfIndex(
    storage,
    fieldId,
    options,
    { numBits, numSubVectors },
    false,
    undefined,
    lanceHnswBuildParams(options.hnsw),
  );
}

/** Creates and commits a V3 IVF_HNSW_SQ vector index for a top-level vector field. */
export function createLanceIvfHnswSqIndex(
  storage: LanceWritableStorage,
  fieldId: number,
  options: CreateLanceIvfHnswSqIndexOptions = {},
): Promise<LanceDataset> {
  return createLanceIvfIndex(
    storage,
    fieldId,
    options,
    undefined,
    true,
    undefined,
    lanceHnswBuildParams(options.hnsw),
  );
}

function lanceHnswBuildParams(options?: Partial<LanceHnswBuildParams>): LanceHnswBuildParams {
  const hnsw = {
    maxConnections: options?.maxConnections ?? 20,
    constructionEf: options?.constructionEf ?? 150,
    maxLevel: options?.maxLevel ?? 7,
  };
  if (!Number.isSafeInteger(hnsw.maxConnections) || hnsw.maxConnections < 4 ||
      hnsw.maxConnections > 0xffff_ffff) {
    throw new LanceError('INVALID_ARGUMENT', 'HNSW maxConnections must be a uint32 of at least 4');
  }
  if (!Number.isSafeInteger(hnsw.constructionEf) || hnsw.constructionEf > 0xffff_ffff ||
      hnsw.constructionEf < hnsw.maxConnections) {
    throw new LanceError('INVALID_ARGUMENT', 'HNSW constructionEf must be a uint32 at least maxConnections');
  }
  if (!Number.isSafeInteger(hnsw.maxLevel) || hnsw.maxLevel < 1 || hnsw.maxLevel > 0xffff) {
    throw new LanceError('INVALID_ARGUMENT', 'HNSW maxLevel must be between 1 and 65535');
  }
  return hnsw;
}

async function createLanceIvfIndex(
  storage: LanceWritableStorage,
  fieldId: number,
  options: CreateLanceIvfFlatIndexOptions,
  pq?: { readonly numBits: 4 | 8; readonly numSubVectors: number },
  sq = false,
  rq?: {
    readonly numBits: number;
    readonly rotationType: LanceRqRotationType;
    readonly pca?: LancePcaParams;
  },
  hnsw?: LanceHnswBuildParams,
): Promise<LanceDataset> {
  const indexTypeLabel = hnsw !== undefined
    ? pq !== undefined ? 'IVF_HNSW_PQ' : sq ? 'IVF_HNSW_SQ' : 'IVF_HNSW_FLAT'
    : pq !== undefined ? 'IVF_PQ' : sq ? 'IVF_SQ' : rq !== undefined ? 'IVF_RQ' : 'IVF_FLAT';
  storage = storageForLanceBranch(storage, options.branch);
  const maxCommitRetries = options.maxCommitRetries ?? 8;
  if (!Number.isSafeInteger(maxCommitRetries) || maxCommitRetries < 0) {
    throw new LanceError('INVALID_ARGUMENT', 'Maximum index commit retries must be a non-negative safe integer');
  }
  if (options.metric !== undefined &&
      options.metric !== 'l2' && options.metric !== 'cosine' && options.metric !== 'dot') {
    throw new LanceError('INVALID_ARGUMENT', 'Vector index metric must be l2, cosine, or dot');
  }
  if (options.numPartitions !== undefined && options.targetPartitionSize !== undefined) {
    throw new LanceError('INVALID_ARGUMENT', 'Set either numPartitions or targetPartitionSize, not both');
  }
  const targetPartitionSize = options.targetPartitionSize ?? 8192;
  if (!Number.isSafeInteger(targetPartitionSize) || targetPartitionSize < 1 ||
      targetPartitionSize > 0xffff_ffff) {
    throw new LanceError('INVALID_ARGUMENT', 'Vector target partition size must be a positive uint32');
  }
  const maxIterations = options.maxIterations ?? 50;
  if (!Number.isSafeInteger(maxIterations) || maxIterations < 1 || maxIterations > 1000) {
    throw new LanceError('INVALID_ARGUMENT', 'Vector k-means iterations must be between 1 and 1000');
  }
  const sampleRate = options.sampleRate ?? 256;
  if (!Number.isSafeInteger(sampleRate) || sampleRate < 1 || sampleRate > 1_000_000) {
    throw new LanceError('INVALID_ARGUMENT', 'Vector k-means sample rate must be between 1 and 1000000');
  }
  const seed = options.seed ?? 42;
  if (!Number.isSafeInteger(seed) || seed < 0 || seed > 0xffff_ffff) {
    throw new LanceError('INVALID_ARGUMENT', 'Vector k-means seed must be a uint32');
  }

  validateSchemaFieldId(fieldId);
  const openOptions = datasetOpenOptions(options);
  let current = await openWritableLanceDataset(storage, openOptions);
  let retries = 0;
  while (true) {
    options.signal?.throwIfAborted();
    if (current.version >= 0xffff_ffff_ffff_ffffn) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Lance dataset version space is exhausted');
    }
    const field = current.manifest.fields.find((candidate) => candidate.id === fieldId);
    if (field === undefined) throw new LanceError('INVALID_ARGUMENT', 'Lance dataset has no field id ' + fieldId);
    if (field.parentId !== -1 || field.kind !== 'leaf') {
      throw new LanceError('UNSUPPORTED_FEATURE', `${indexTypeLabel} creation supports top-level FixedSizeList vector fields`);
    }
    const match = /^fixed_size_list:(.+):(\d+)$/u.exec(field.logicalType);
    if (match === null) {
      throw new LanceError('INVALID_ARGUMENT', `${indexTypeLabel} requires a floating-point FixedSizeList vector field`);
    }
    const itemType = match[1]!;
    const dimension = Number(match[2]);
    if (!Number.isSafeInteger(dimension) || dimension < 1 ||
        !['lance.bfloat16', 'float16', 'float32', 'float64', 'halffloat', 'float', 'double'].includes(itemType)) {
      throw new LanceError('INVALID_ARGUMENT', `${indexTypeLabel} requires a floating-point FixedSizeList vector field`);
    }
    if (pq !== undefined && (pq.numSubVectors > dimension || dimension % pq.numSubVectors !== 0)) {
      throw new LanceError('INVALID_ARGUMENT', 'IVF_PQ numSubVectors must evenly divide the vector dimension');
    }
    const name = options.name ?? field.name + '_idx';
    if (typeof name !== 'string' || name.length === 0) {
      throw new LanceError('INVALID_ARGUMENT', 'Vector index name must be a non-empty string');
    }
    const metric = options.metric ?? 'l2';
    if (rq?.pca !== undefined && metric !== 'l2') {
      throw new LanceError('INVALID_ARGUMENT', 'IVF_RQ PCA pre-transforms require the L2 metric');
    }
    const rows: LanceVectorIndexRow[] = [];
    let nullVectors = 0;
    let invalidVectors = 0;
    for (const fragment of current.manifest.fragments) {
      options.signal?.throwIfAborted();
      if (fragment.id > 0xffff_ffffn || fragment.physicalRows > 0x1_0000_0000n) {
        throw new LanceError('UNSUPPORTED_FEATURE', `${indexTypeLabel} row addresses require uint32 fragment and row offsets`);
      }
      const deletion = await current.getFragmentDeletionVector(fragment.id, options);
      if (deletion.cardinality > fragment.physicalRows) {
        throw new LanceError('CORRUPT_FILE', 'Fragment deletion count exceeds its physical row count');
      }
      let rowOffset = 0n;
      const scanOptions = options.signal === undefined ? {} : { signal: options.signal };
      for await (const value of current.scanFixedSizeListColumn(fieldId, scanOptions, [fragment])) {
        while (rowOffset < fragment.physicalRows && deletion.has(rowOffset)) rowOffset += 1n;
        if (rowOffset >= fragment.physicalRows) throw new LanceError('CORRUPT_FILE', 'Vector scan returned too many rows');
        const vector = indexVector(value, itemType, dimension);
        if (vector === null) nullVectors += 1;
        else if (vector === undefined) invalidVectors += 1;
        else rows.push({ rowAddress: (fragment.id << 32n) | rowOffset, vector });
        rowOffset += 1n;
      }
      while (rowOffset < fragment.physicalRows && deletion.has(rowOffset)) rowOffset += 1n;
      if (rowOffset !== fragment.physicalRows) throw new LanceError('CORRUPT_FILE', 'Vector scan returned too few rows');
    }
    if (rows.length === 0) {
      throw new LanceError('INVALID_ARGUMENT',
        `${indexTypeLabel} requires at least one finite non-null vector in field ${field.id} ` +
        `(dimension ${dimension}, ${nullVectors} null, ${invalidVectors} invalid)`);
    }
    if (rq?.pca !== undefined) normalizeLancePcaParams(rq.pca, dimension, rows.length);

    const scalarByteWidth = itemType === 'lance.bfloat16' || itemType === 'float16' || itemType === 'halffloat'
      ? 2n
      : itemType === 'float64' || itemType === 'double' ? 8n : 4n;
    const indexDimension = rq?.pca?.dimension ?? dimension;
    const vectorBytes = pq !== undefined
      ? BigInt(pq.numSubVectors) * BigInt(pq.numBits) / 8n
      : rq !== undefined
        ? BigInt(Math.ceil(indexDimension / 8)) +
          (rq.numBits === 1 ? 0n : BigInt(Math.ceil(indexDimension / 64) * 8 * (rq.numBits - 1))) +
          (rq.numBits === 1 ? 12n : 20n)
        : sq ? BigInt(dimension) : BigInt(dimension) * scalarByteWidth;
    const estimatedAuxiliaryBytes = BigInt(rows.length) * (8n + vectorBytes);
    if (estimatedAuxiliaryBytes > 0xffff_ffffn) {
      throw new LanceError('UNSUPPORTED_FEATURE', `${indexTypeLabel} auxiliary file exceeds the in-memory Lance writer limit`);
    }
    const numPartitions = options.numPartitions ?? Math.max(
      1,
      Math.min(4096, Math.floor(rows.length / targetPartitionSize)),
    );
    if (!Number.isSafeInteger(numPartitions) || numPartitions < 1 || numPartitions > 4096 ||
        numPartitions > rows.length) {
      throw new LanceError('INVALID_ARGUMENT', 'Vector partition count must be between 1 and the finite vector count, up to 4096');
    }
    const effectiveTargetSize = options.targetPartitionSize ?? (options.numPartitions === undefined
      ? targetPartitionSize
      : Math.max(1, Math.floor(rows.length / numPartitions)));
    const indexUuid = uuidV4();
    const segmentInput = {
      uuid: indexUuid.bytes,
      name,
      field,
      datasetVersion: current.version,
      fragmentBitmap: writeLanceRoaringDeletionVector(current.manifest.fragments.map((fragment) => fragment.id)),
      rows,
      metric,
      numPartitions,
      targetPartitionSize: effectiveTargetSize,
      maxIterations,
      sampleRate,
      seed,
      ...(hnsw === undefined ? {} : { hnsw }),
    };
    const segment = pq !== undefined
      ? buildLanceIvfPqIndexSegment({ ...segmentInput, ...pq })
      : rq !== undefined
        ? buildLanceIvfRqIndexSegment({ ...segmentInput, ...rq })
      : sq
        ? buildLanceIvfSqIndexSegment({ ...segmentInput, numBits: 8 })
        : buildLanceIvfFlatIndexSegment(segmentInput);
    const indexPath = '_indices/' + indexUuid.text + '/index.idx';
    const auxiliaryPath = '_indices/' + indexUuid.text + '/auxiliary.idx';
    const indexSection = await readIndexSectionBytes(storage, current, options.signal);
    const updatedSection = updateIndexSectionForReplacement(indexSection, current, name, segment.metadata);
    const transactionUuid = uuidV4().text;
    const transactionFile = current.version.toString() + '-' + transactionUuid + '.txn';
    const transaction = encodeCreateIndexTransaction(
      current.version,
      transactionUuid,
      segment.metadata,
      updatedSection.removedMetadata,
    );
    let wroteIndex = false;
    let wroteAuxiliary = false;
    let wroteTransaction = false;
    const cleanup = async (): Promise<void> => {
      await Promise.all([
        ...(wroteIndex ? [storage.deleteIfExists?.(indexPath)] : []),
        ...(wroteAuxiliary ? [storage.deleteIfExists?.(auxiliaryPath)] : []),
        ...(wroteTransaction ? [storage.deleteIfExists?.('_transactions/' + transactionFile)] : []),
      ]);
    };

    let published: boolean | undefined = false;
    const nextVersion = current.version + 1n;
    try {
      if (!await writeVerifiedLanceFile(storage, indexPath, segment.indexFileContents)) {
        throw new LanceError('IO_FAILURE', `Generated ${indexTypeLabel} index path already exists`);
      }
      wroteIndex = true;
      if (!await writeVerifiedLanceFile(storage, auxiliaryPath, segment.auxiliaryFileContents)) {
        throw new LanceError('IO_FAILURE', `Generated ${indexTypeLabel} auxiliary path already exists`);
      }
      wroteAuxiliary = true;
      if (!await writeVerifiedLanceFile(storage, '_transactions/' + transactionFile, transaction)) {
        throw new LanceError('IO_FAILURE', 'Generated Lance transaction path already exists');
      }
      wroteTransaction = true;
      const manifest: LanceManifest = {
        ...current.manifest,
        version: nextVersion,
        ...(current.manifest.fragmentTreePresent ? { fragments: [] } : {}),
        transactionFile,
        transactionSectionPosition: 0n,
        indexSectionPosition: current.manifest.indexSectionPosition ?? 0n,
      };
      const manifestBytes = writeLanceManifestFile(manifest, {
        transactionFile,
        inlineTransaction: transaction,
        indexSection: updatedSection.section,
        preserveExistingManifest: current.manifest,
      });
      const naming = parseLanceExternalManifestPath(current.manifestPath)?.naming ?? 'inverted';
      options.signal?.throwIfAborted();
      published = undefined;
      published = await publishLanceManifest(storage, nextVersion, naming, manifestBytes, options);
    } catch (error) {
      if (published === false) await cleanup();
      throw error;
    }
    if (published) {
      return openPublishedLanceDataset(storage, openOptions, nextVersion);
    }
    await cleanup();

    const latest = await openWritableLanceDataset(storage, openOptions);
    if (latest.version <= current.version) {
      throw new LanceError('CONFLICT', 'The next Lance manifest version already exists');
    }
    if (retries >= maxCommitRetries) {
      throw new LanceError('CONFLICT', `${indexTypeLabel} index creation could not commit within the configured retry limit`);
    }
    current = latest;
    retries += 1;
  }
}

const REBASEABLE_DATASET_OPERATIONS = new Set([
  100, 101, 103, 104, 105, 107, 108, 109, 110, 111, 114, 115,
]);

function assertRebaseSchemaUnchanged(previous: LanceManifest, current: LanceManifest): void {
  const before = previous.fields;
  const after = current.fields;
  if (before.length !== after.length || before.some((field, index) => {
    const other = after[index]!;
    return field.id !== other.id || field.parentId !== other.parentId || field.name !== other.name ||
      field.logicalType !== other.logicalType || field.nullable !== other.nullable || field.kind !== other.kind ||
      !byteMapsEqual(field.metadata, other.metadata);
  }) || ((previous.readerFeatureFlags ^ current.readerFeatureFlags) & 2n) !== 0n ||
      previous.dataFormat?.version !== current.dataFormat?.version) {
    throw new LanceError('CONFLICT', 'Lance dataset schema changed while the operation was being prepared');
  }
}

async function assertAppendCompatibleCommits(
  storage: LanceWritableStorage,
  fromVersion: bigint,
  toVersion: bigint,
  openOptions: ReturnType<typeof datasetOpenOptions>,
): Promise<void> {
  for (let version = fromVersion + 1n; version <= toVersion; version += 1n) {
    let committed: LanceDataset;
    try {
      committed = await LanceDataset.open(storage, { ...openOptions, version });
    } catch (error) {
      throw new LanceError('CONFLICT', `Append cannot rebase across unreadable version ${version}`, { cause: error });
    }
    let operation: number | undefined;
    try {
      operation = await readTransactionOperation(storage, committed);
    } catch (error) {
      throw new LanceError('CONFLICT', `Append cannot read the transaction for version ${version}`, { cause: error });
    }
    if (operation === undefined || !REBASEABLE_DATASET_OPERATIONS.has(operation)) {
      throw new LanceError('CONFLICT', `Append cannot automatically rebase across version ${version}`);
    }
  }
}

async function assertAppendDeleteCompatibleCommits(
  storage: LanceWritableStorage,
  fromVersion: bigint,
  toVersion: bigint,
  openOptions: ReturnType<typeof datasetOpenOptions>,
): Promise<void> {
  for (let version = fromVersion + 1n; version <= toVersion; version += 1n) {
    let committed: LanceDataset;
    try {
      committed = await LanceDataset.open(storage, { ...openOptions, version });
    } catch (error) {
      throw new LanceError('CONFLICT', 'Row mutation cannot rebase across unreadable version ' + version, { cause: error });
    }
    let operation: number | undefined;
    try {
      operation = await readTransactionOperation(storage, committed);
    } catch (error) {
      throw new LanceError('CONFLICT', 'Row mutation cannot read the transaction for version ' + version, { cause: error });
    }
    if (operation === undefined || !REBASEABLE_DATASET_OPERATIONS.has(operation)) {
      throw new LanceError('CONFLICT', 'Row mutation cannot automatically rebase across version ' + version);
    }
  }
}

async function assertProjectCompatibleCommits(
  storage: LanceWritableStorage,
  fromVersion: bigint,
  toVersion: bigint,
  projection: LanceSchemaProjection,
  openOptions: ReturnType<typeof datasetOpenOptions>,
): Promise<void> {
  const compatibleOperations = new Set([100, 101, 103, 104, 105, 107, 108, 109, 110, 114, 115]);
  for (let version = fromVersion + 1n; version <= toVersion; version += 1n) {
    let committed: LanceDataset;
    try {
      committed = await LanceDataset.open(storage, { ...openOptions, version });
    } catch (error) {
      throw new LanceError('CONFLICT', `Schema projection cannot rebase across unreadable version ${version}`, { cause: error });
    }
    let operation: number | undefined;
    try {
      operation = await readTransactionOperation(storage, committed);
    } catch (error) {
      throw new LanceError('CONFLICT', `Schema projection cannot read the transaction for version ${version}`, { cause: error });
    }

    if (operation === 111) {
      let details: Awaited<ReturnType<typeof readDataReplacementDetails>>;
      let droppedFieldIds: Set<number>;
      try {
        details = await readDataReplacementDetails(storage, committed);
        const projected = projectedSchemaFields(committed, projection);
        const projectedIds = new Set(projected.map((field) => field.id));
        droppedFieldIds = new Set(committed.manifest.fields
          .filter((field) => !projectedIds.has(field.id))
          .map((field) => field.id));
      } catch (error) {
        throw new LanceError('CONFLICT', `Schema projection cannot rebase across data replacement at version ${version}`, { cause: error });
      }
      const replacesDroppedField = [...details.fieldIds].some((fieldId) => droppedFieldIds.has(fieldId));
      if (!details.dataChange || !replacesDroppedField) continue;
      throw new LanceError('CONFLICT', `Schema projection cannot drop a field replaced at version ${version}`);
    }
    if (operation === undefined || !compatibleOperations.has(operation)) {
      throw new LanceError('CONFLICT', `Schema projection cannot automatically rebase across version ${version}`);
    }
  }
}

function fragmentsMatchExceptDeletion(
  expected: LanceManifestFragment,
  actual: LanceManifestFragment | undefined,
): actual is LanceManifestFragment {
  if (actual === undefined || expected.id !== actual.id) return false;
  const expectedFields = getEncodedLanceManifestFragmentFields(expected)
    ?.filter((field) => field.number !== 3);
  const actualFields = getEncodedLanceManifestFragmentFields(actual)
    ?.filter((field) => field.number !== 3);
  if (expectedFields === undefined || actualFields === undefined || expectedFields.length !== actualFields.length) {
    return false;
  }
  return expectedFields.every((field, index) => {
    const other = actualFields[index];
    if (other === undefined || field.number !== other.number || field.encoded.byteLength !== other.encoded.byteLength) {
      return false;
    }
    return field.encoded.every((byte, byteIndex) => byte === other.encoded[byteIndex]);
  });
}

function assertRewriteSourcesUnchanged(
  previous: LanceManifest,
  current: LanceManifest,
  fragments: readonly LanceManifestFragment[],
): void {
  assertRebaseSchemaUnchanged(previous, current);
  const currentBases = new Map(current.basePaths.map((base) => [base.id, base]));
  if (previous.basePaths.length !== current.basePaths.length || previous.basePaths.some((base) => {
    const other = currentBases.get(base.id);
    return other === undefined || base.path !== other.path || base.name !== other.name ||
      base.isDatasetRoot !== other.isDatasetRoot;
  })) {
    throw new LanceError('CONFLICT', 'Lance base paths changed while the rewrite was being prepared');
  }
  const currentById = new Map(current.fragments.map((fragment) => [fragment.id, fragment]));
  for (const fragment of fragments) {
    const actual = currentById.get(fragment.id);
    const expectedFields = getEncodedLanceManifestFragmentFields(fragment);
    const actualFields = actual === undefined ? undefined : getEncodedLanceManifestFragmentFields(actual);
    if (expectedFields === undefined || actualFields === undefined || expectedFields.length !== actualFields.length ||
        expectedFields.some((field, index) => {
          const other = actualFields[index];
          return other === undefined || field.number !== other.number || field.encoded.byteLength !== other.encoded.byteLength ||
            field.encoded.some((byte, offset) => byte !== other.encoded[offset]);
        })) {
      throw new LanceError('CONFLICT', 'Rewrite source fragment changed during a concurrent commit');
    }
  }
}

async function assertRewriteCompatibleCommits(
  storage: LanceWritableStorage,
  fromVersion: bigint,
  toVersion: bigint,
  openOptions: ReturnType<typeof datasetOpenOptions>,
): Promise<void> {
  for (let version = fromVersion + 1n; version <= toVersion; version += 1n) {
    let operation: number | undefined;
    try {
      const committed = await LanceDataset.open(storage, { ...openOptions, version });
      operation = await readTransactionOperation(storage, committed);
    } catch (error) {
      throw new LanceError('CONFLICT', `Rewrite cannot read the transaction for version ${version}`, { cause: error });
    }
    if (operation === undefined || !REBASEABLE_DATASET_OPERATIONS.has(operation)) {
      throw new LanceError('CONFLICT', `Rewrite cannot automatically rebase across version ${version}`);
    }
  }
}

function rewriteCommitRetries(value: number | undefined): number {
  const retries = value ?? 8;
  if (!Number.isSafeInteger(retries) || retries < 0) {
    throw new LanceError('INVALID_ARGUMENT', 'Maximum rewrite retries must be a non-negative safe integer');
  }
  return retries;
}

function validateLanceRowSelections(
  selections: readonly DeleteLanceRowsSelection[],
  operation: 'delete' | 'update',
): void {
  if (!Array.isArray(selections)) {
    throw new LanceError('INVALID_ARGUMENT', `Lance row ${operation} selections must be an array`);
  }
  for (const selection of selections) {
    if (selection === null || typeof selection !== 'object') {
      throw new LanceError('INVALID_ARGUMENT', `Each Lance row ${operation} must name a fragment and row offsets`);
    }
    if (typeof selection.fragmentId !== 'bigint' || selection.fragmentId < 0n) {
      throw new LanceError('INVALID_ARGUMENT', 'Lance fragment ids must be non-negative');
    }
    if (!Array.isArray(selection.rowOffsets)) {
      throw new LanceError('INVALID_ARGUMENT', 'Lance row offsets must be an array');
    }
    if (operation === 'update') {
      const rows = 'rows' in selection ? selection.rows : undefined;
      if (!Table.isTable(rows) && !RecordBatch.isRecordBatch(rows)) {
        throw new LanceError('INVALID_ARGUMENT', 'Lance row updates require an Arrow Table or RecordBatch');
      }
    }
  }
}

function normalizeDeleteSelections(
  selections: readonly DeleteLanceRowsSelection[],
  dataset: LanceDataset,
): Map<bigint, Set<bigint>> {
  const normalized = new Map<bigint, Set<bigint>>();
  for (const selection of selections) {
    const fragment = dataset.manifest.fragments.find((candidate) => candidate.id === selection.fragmentId);
    if (fragment === undefined) {
      throw new LanceError('INVALID_ARGUMENT', 'Lance dataset has no fragment id ' + selection.fragmentId);
    }
    let offsets = normalized.get(selection.fragmentId);
    if (offsets === undefined) normalized.set(selection.fragmentId, (offsets = new Set()));
    for (const rawOffset of selection.rowOffsets) {
      let offset: bigint;
      if (typeof rawOffset === 'number') {
        if (!Number.isSafeInteger(rawOffset) || rawOffset < 0) {
          throw new LanceError('INVALID_ARGUMENT', 'Lance row offsets must be non-negative safe integers');
        }
        offset = BigInt(rawOffset);
      } else if (typeof rawOffset === 'bigint') {
        offset = rawOffset;
      } else {
        throw new LanceError('INVALID_ARGUMENT', 'Lance row offsets must be bigint values or safe integers');
      }
      if (offset < 0n || offset > 0xffff_ffffn) {
        throw new LanceError('INVALID_ARGUMENT', 'Lance deletion row offsets must fit in uint32');
      }
      if (offset >= fragment.physicalRows) {
        throw new LanceError('INVALID_ARGUMENT', 'Lance deletion row offset exceeds fragment physical rows');
      }
      offsets.add(offset);
    }
  }
  return normalized;
}

function opaqueDeletionId(uuidBytes: Uint8Array): bigint {
  let id = 0n;
  for (let index = 0; index < 8; index += 1) {
    id = (id << 8n) | BigInt(uuidBytes[index] ?? 0);
  }
  return id;
}

function encodeDeleteTransaction(
  readVersion: bigint,
  uuid: string,
  updatedFragments: readonly {
    readonly fragment: LanceManifestFragment;
    readonly preserveFrom: LanceManifestFragment;
  }[],
): Uint8Array {
  const deletion = updatedFragments.map((update) =>
    encodeProtoBytes(1, encodeLanceManifestFragment(update.fragment, update.preserveFrom)));
  return concatBytes([
    encodeProtoUint(1, readVersion),
    encodeProtoString(2, uuid),
    encodeProtoBytes(101, concatBytes(deletion)),
  ]);
}

function encodeUpdateTransaction(
  readVersion: bigint,
  uuid: string,
  removedFragmentIds: readonly bigint[],
  updatedFragments: readonly {
    readonly fragment: LanceManifestFragment;
    readonly preserveFrom: LanceManifestFragment;
  }[],
  newFragments: readonly LanceManifestFragment[],
  modifiedFieldIds: readonly number[],
): Uint8Array {
  const update: Uint8Array[] = [];
  for (const fragmentId of removedFragmentIds) update.push(encodeProtoUint(1, fragmentId));
  for (const fragment of updatedFragments) {
    update.push(encodeProtoBytes(2, encodeLanceManifestFragment(fragment.fragment, fragment.preserveFrom)));
  }
  for (const fragment of newFragments) {
    update.push(encodeProtoBytes(3, encodePendingFragment(fragment)));
  }
  for (const fieldId of modifiedFieldIds) update.push(encodeProtoUint(4, BigInt(fieldId)));
  update.push(encodeProtoUint(7, 0n));
  return concatBytes([
    encodeProtoUint(1, readVersion),
    encodeProtoString(2, uuid),
    encodeProtoBytes(108, concatBytes(update)),
  ]);
}

function encodeDataReplacementTransaction(
  readVersion: bigint,
  uuid: string,
  replacements: readonly {
    readonly fragmentId: bigint;
    readonly file: LanceManifestDataFile;
  }[],
  dataChange: boolean,
): Uint8Array {
  const operation: Uint8Array[] = replacements.map((replacement) =>
    encodeProtoBytes(1, concatBytes([
      encodeProtoUint(1, replacement.fragmentId),
      encodeProtoBytes(2, encodeLanceManifestDataFile(replacement.file)),
    ])));
  operation.push(encodeProtoUint(2, dataChange ? 1n : 0n));
  return concatBytes([
    encodeProtoUint(1, readVersion),
    encodeProtoString(2, uuid),
    encodeProtoBytes(111, concatBytes(operation)),
  ]);
}

function encodeProjectTransaction(
  readVersion: bigint,
  uuid: string,
  schema: readonly LanceFieldDescriptor[],
): Uint8Array {
  const project: Uint8Array[] = schema.map((field) =>
    encodeProtoBytes(1, encodeLanceFieldDescriptor(field)));
  project.push(encodeProtoUint(2, 1n));
  return concatBytes([
    encodeProtoUint(1, readVersion),
    encodeProtoString(2, uuid),
    encodeProtoBytes(109, concatBytes(project)),
  ]);
}

function encodeUpdateMap(update: LanceStringMapUpdate): Uint8Array {
  const updateEntries = [...update.updates].map(([key, value]) => encodeProtoBytes(1, concatBytes([
    encodeProtoString(1, key),
    ...(value === null ? [] : [encodeProtoString(2, value)]),
  ])));
  return concatBytes([
    ...updateEntries,
    ...(update.replace === true ? [encodeProtoUint(2, 1n)] : []),
  ]);
}

function encodeUpdateConfigTransaction(
  readVersion: bigint,
  uuid: string,
  updates: UpdateLanceDatasetMetadata,
): Uint8Array {
  const updateConfig: Uint8Array[] = [];
  if (updates.config !== undefined) updateConfig.push(encodeProtoBytes(6, encodeUpdateMap(updates.config)));
  if (updates.tableMetadata !== undefined) {
    updateConfig.push(encodeProtoBytes(7, encodeUpdateMap(updates.tableMetadata)));
  }
  if (updates.schemaMetadata !== undefined) {
    updateConfig.push(encodeProtoBytes(8, encodeUpdateMap(updates.schemaMetadata)));
  }
  if (updates.fieldMetadata !== undefined) {
    for (const [fieldId, update] of updates.fieldMetadata) {
      updateConfig.push(encodeProtoBytes(9, concatBytes([
        encodeProtoInt32(1, fieldId),
        encodeProtoBytes(2, encodeUpdateMap(update)),
      ])));
    }
  }
  return concatBytes([
    encodeProtoUint(1, readVersion),
    encodeProtoString(2, uuid),
    encodeProtoBytes(110, concatBytes(updateConfig)),
  ]);
}

function encodeMergeTransaction(
  readVersion: bigint,
  uuid: string,
  updatedFragments: readonly {
    readonly fragment: LanceManifestFragment;
    readonly preserveFrom: LanceManifestFragment;
    readonly appendedFiles: readonly LanceManifestDataFile[];
  }[],
  schema: readonly LanceFieldDescriptor[],
  schemaMetadata: ReadonlyMap<string, Uint8Array>,
  preservesNullability: boolean,
): Uint8Array {
  const merge: Uint8Array[] = [];
  for (const update of updatedFragments) {
    merge.push(encodeProtoBytes(1, encodeLanceManifestFragment(
      update.fragment,
      update.preserveFrom,
      update.appendedFiles,
    )));
  }
  for (const field of schema) merge.push(encodeProtoBytes(2, encodeLanceFieldDescriptor(field)));
  for (const [key, value] of schemaMetadata) {
    merge.push(encodeProtoBytes(3, concatBytes([
      encodeProtoString(1, key),
      encodeProtoBytes(2, value),
    ])));
  }
  if (preservesNullability) merge.push(encodeProtoUint(4, 1n));
  return concatBytes([
    encodeProtoUint(1, readVersion),
    encodeProtoString(2, uuid),
    encodeProtoBytes(105, concatBytes(merge)),
  ]);
}

function validateSchemaFieldId(fieldId: number): void {
  if (!Number.isSafeInteger(fieldId) || fieldId < 0 || fieldId > 0x7fff_ffff) {
    throw new LanceError('INVALID_ARGUMENT', 'Lance field IDs must be non-negative int32 values');
  }
}

function maxAllocatedFieldId(dataset: LanceDataset): number {
  const storedMaximum = dataset.manifest.maxAllocatedFieldId;
  const nonReusableFieldIdFlag = 1n << 15n;
  const nonReusable = (dataset.manifest.writerFeatureFlags & nonReusableFieldIdFlag) !== 0n;
  if (nonReusable !== (storedMaximum !== undefined)) {
    throw new LanceError('CORRUPT_FILE', 'Lance field-ID allocator metadata and writer feature flag do not match');
  }
  if (storedMaximum !== undefined) return storedMaximum;
  let maximum = -1;
  for (const field of dataset.manifest.fields) {
    if (field.id >= 0) maximum = Math.max(maximum, field.id);
  }
  for (const fragment of dataset.manifest.fragments) {
    for (const file of fragment.files) {
      for (const fieldId of file.fieldIds) {
        if (fieldId >= 0) maximum = Math.max(maximum, fieldId);
      }
    }
    for (const overlay of getLanceManifestFragmentOverlays(fragment)) {
      for (const fieldId of overlay.dataFile.fieldIds) {
        if (fieldId >= 0) maximum = Math.max(maximum, fieldId);
      }
    }
  }
  return maximum;
}

function allocateSchemaFieldIds(
  schema: LanceSchemaDescriptor,
  firstId: number,
): LanceSchemaDescriptor {
  const idMap = new Map<number, number>();
  const fields = schema.fields.map((field, index) => {
    const id = firstId + index;
    validateSchemaFieldId(id);
    idMap.set(field.id, id);
    return id;
  });
  return {
    ...schema,
    fields: schema.fields.map((field, index) => {
      const parentId = field.parentId === -1 ? -1 : idMap.get(field.parentId);
      if (parentId === undefined) {
        throw new LanceError('INVALID_ARGUMENT', `New field ${field.name} has an unresolved parent`);
      }
      return { ...field, id: fields[index]!, parentId };
    }),
  };
}

function metadataBytesEqual(
  left: ReadonlyMap<string, Uint8Array>,
  right: ReadonlyMap<string, Uint8Array>,
): boolean {
  if (left.size !== right.size) return false;
  for (const [key, value] of left) {
    const other = right.get(key);
    if (other === undefined || value.byteLength !== other.byteLength) return false;
    if (!value.every((byte, index) => byte === other[index])) return false;
  }
  return true;
}

function selectedLanceSchema(
  candidate: LanceSchemaDescriptor,
  dataset: LanceDataset,
): {
  readonly schema: LanceSchemaDescriptor;
  readonly rootFieldIds: ReadonlyMap<number, number>;
  readonly fieldIds: ReadonlySet<number>;
} {
  const selectedIds = new Set<number>();
  const rootFieldIds = new Map<number, number>();
  const candidateRoots = candidate.fields.filter((field) => field.parentId === -1);
  const candidateRootNames = new Set<string>();
  const manifestRoots = dataset.manifest.fields.filter((field) => field.parentId === -1);

  const compareTree = (candidateId: number, existingId: number): void => {
    const candidateField = candidate.fields.find((field) => field.id === candidateId);
    const existingField = dataset.manifest.fields.find((field) => field.id === existingId);
    if (candidateField === undefined || existingField === undefined) {
      throw new LanceError('INVALID_ARGUMENT', 'Replacement Arrow schema references an unknown nested field');
    }
    if (
      candidateField.name !== existingField.name ||
      candidateField.logicalType !== existingField.logicalType ||
      candidateField.nullable !== existingField.nullable ||
      candidateField.kind !== existingField.kind ||
      !metadataBytesEqual(candidateField.metadata, existingField.metadata)
    ) {
      throw new LanceError(
        'INVALID_ARGUMENT',
        `Replacement Arrow field ${candidateField.name} does not match the Lance schema`,
      );
    }
    selectedIds.add(existingId);
    const candidateChildren = candidate.fields.filter((field) => field.parentId === candidateId);
    const existingChildren = dataset.manifest.fields.filter((field) => field.parentId === existingId);
    if (candidateChildren.length !== existingChildren.length) {
      throw new LanceError(
        'INVALID_ARGUMENT',
        `Replacement Arrow field ${candidateField.name} has a different nested schema`,
      );
    }
    for (let index = 0; index < candidateChildren.length; index += 1) {
      compareTree(candidateChildren[index]!.id, existingChildren[index]!.id);
    }
  };

  if (candidateRoots.length === 0) {
    throw new LanceError('INVALID_ARGUMENT', 'Replacement Arrow schema must contain at least one field');
  }
  for (const root of candidateRoots) {
    if (root.name.length === 0 || candidateRootNames.has(root.name)) {
      throw new LanceError('INVALID_ARGUMENT', 'Replacement Arrow fields must have unique non-empty names');
    }
    candidateRootNames.add(root.name);
    const existingRoot = manifestRoots.find((field) => field.name === root.name);
    if (existingRoot === undefined) {
      throw new LanceError('INVALID_ARGUMENT', `Lance dataset has no field named ${root.name}`);
    }
    rootFieldIds.set(root.id, existingRoot.id);
    compareTree(root.id, existingRoot.id);
  }

  return {
    schema: {
      fields: dataset.manifest.fields.filter((field) => selectedIds.has(field.id)),
      metadata: dataset.manifest.schemaMetadata,
    },
    rootFieldIds,
    fieldIds: selectedIds,
  };
}

function replaceEncodedProtoField(
  message: Uint8Array,
  number: number,
  replacements: readonly Uint8Array[],
): Uint8Array {
  const chunks: Uint8Array[] = [];
  let written = false;
  for (const field of readProtoFields(message)) {
    if (field.number !== number) {
      chunks.push(field.encoded);
    } else if (!written) {
      chunks.push(...replacements);
      written = true;
    }
  }
  if (!written) chunks.push(...replacements);
  return concatBytes(chunks);
}

function replaceIndexCoverage(
  encodedMetadata: Uint8Array,
  remainingFragments: readonly bigint[],
): Uint8Array {
  return replaceEncodedProtoField(
    encodedMetadata,
    5,
    [encodeProtoBytes(5, writeLanceRoaringDeletionVector(remainingFragments))],
  );
}

function mergeRebuiltIndexMetadata(
  existing: Uint8Array,
  rebuilt: Uint8Array,
): Uint8Array {
  const replaceNumbers = new Set([1, 4, 5, 6, 7, 9, 10]);
  const replacements = new Map<number, Uint8Array[]>();
  for (const field of readProtoFields(rebuilt)) {
    if (!replaceNumbers.has(field.number)) continue;
    const values = replacements.get(field.number) ?? [];
    values.push(field.encoded);
    replacements.set(field.number, values);
  }
  const written = new Set<number>();
  const chunks: Uint8Array[] = [];
  for (const field of readProtoFields(existing)) {
    // Rebuilt files have new fragment IDs and may have a new base path.
    if (field.number === 14 || (field.number === 9 && !replacements.has(9))) continue;
    const replacement = replacements.get(field.number);
    if (replacement === undefined) chunks.push(field.encoded);
    else if (!written.has(field.number)) {
      chunks.push(...replacement);
      written.add(field.number);
    }
  }
  for (const [number, replacement] of replacements) {
    if (!written.has(number)) chunks.push(...replacement);
  }
  return concatBytes(chunks);
}

function readInt32List(fields: ReturnType<typeof readProtoFields>, number: number, label: string): number[] {
  const values: number[] = [];
  for (const field of fields) {
    if (field.number !== number) continue;
    if (field.wireType === 0) values.push(Number(BigInt.asIntN(32, asInteger(field, label))));
    else if (field.wireType === 2) {
      values.push(...readPackedVarints(asBytes(field, label))
        .map((value) => Number(BigInt.asIntN(32, value))));
    } else {
      throw new LanceError('CORRUPT_FILE', `${label} has an invalid wire type`);
    }
  }
  return values;
}

function rewriteOverlayFieldIds(
  overlay: Uint8Array,
  replacedFieldIds: ReadonlySet<number>,
  liveSchemaFieldIds: ReadonlySet<number>,
  readVersion: bigint,
): { readonly overlay?: Uint8Array; readonly changed: boolean } {
  const overlayFields = readProtoFields(overlay);
  let committedVersion = 0n;
  let dataFileField: ReturnType<typeof readProtoFields>[number] | undefined;
  for (const field of overlayFields) {
    if (field.number === 1) dataFileField = field;
    else if (field.number === 3) committedVersion = asInteger(field, 'overlay committed version');
  }
  if (committedVersion > readVersion) return { overlay, changed: false };
  if (dataFileField === undefined) {
    throw new LanceError('CORRUPT_FILE', 'Data overlay has no data file mapping');
  }
  const dataFileBytes = asBytes(dataFileField, 'overlay data file');
  const dataFileFields = readProtoFields(dataFileBytes);
  const fieldIds = readInt32List(dataFileFields, 2, 'overlay data file field ids');
  const tombstoned = fieldIds.map((fieldId) => replacedFieldIds.has(fieldId) ? -2 : fieldId);
  if (tombstoned.every((fieldId, index) => fieldId === fieldIds[index])) {
    return { overlay, changed: false };
  }
  const hasLiveField = tombstoned.some((fieldId) =>
    liveSchemaFieldIds.has(fieldId) || fieldId === -3 || fieldId === -4 || fieldId === -5);
  if (!hasLiveField) return { changed: true };
  const updatedDataFile = replaceEncodedProtoField(
    dataFileBytes,
    2,
    tombstoned.map((fieldId) => encodeProtoInt32(2, fieldId)),
  );
  return {
    overlay: replaceEncodedProtoField(overlay, 1, [encodeProtoBytes(1, updatedDataFile)]),
    changed: true,
  };
}

function lengthPrefixSection(bytes: Uint8Array, label: string): Uint8Array {
  if (bytes.byteLength > 0xffff_ffff) {
    throw new LanceError('UNSUPPORTED_FEATURE', `${label} exceeds its uint32 length prefix`);
  }
  const prefix = new Uint8Array(4);
  new DataView(prefix.buffer).setUint32(0, bytes.byteLength, true);
  return concatBytes([prefix, bytes]);
}

function pruneDroppedFieldIndexes(
  section: Uint8Array | undefined,
  dataset: LanceDataset,
  droppedFieldIds: ReadonlySet<number>,
): Uint8Array | undefined {
  if (section === undefined || droppedFieldIds.size === 0) return section;
  if (section.byteLength < 4) throw new LanceError('CORRUPT_FILE', 'Lance index section is truncated');
  const sectionLength = new DataView(section.buffer, section.byteOffset, section.byteLength).getUint32(0, true);
  if (sectionLength !== section.byteLength - 4) {
    throw new LanceError('CORRUPT_FILE', 'Lance index section length prefix does not match its payload');
  }
  const chunks: Uint8Array[] = [];
  let index = 0;
  let changed = false;
  for (const field of readProtoFields(section.subarray(4))) {
    if (field.number !== 1) {
      chunks.push(field.encoded);
      continue;
    }
    const metadata = dataset.indices[index++];
    if (metadata === undefined) throw new LanceError('CORRUPT_FILE', 'Index metadata count is inconsistent');
    if (metadata.fields.some((fieldId) => droppedFieldIds.has(fieldId)) ||
        metadata.coveringFields.some((fieldId) => droppedFieldIds.has(fieldId))) {
      changed = true;
      continue;
    }
    chunks.push(field.encoded);
  }
  if (index !== dataset.indices.length) throw new LanceError('CORRUPT_FILE', 'Index metadata count is inconsistent');
  return changed ? lengthPrefixSection(concatBytes(chunks), 'Lance index section') : section;
}

function pruneIndexCoverage(
  section: Uint8Array | undefined,
  dataset: LanceDataset,
  replacedFieldIds: ReadonlySet<number>,
  replacedFragmentIds: ReadonlySet<bigint>,
): Uint8Array | undefined {
  if (section === undefined || replacedFieldIds.size === 0 || replacedFragmentIds.size === 0) {
    return section;
  }
  if (section.byteLength < 4) throw new LanceError('CORRUPT_FILE', 'Lance index section is truncated');
  const sectionLength = new DataView(section.buffer, section.byteOffset, section.byteLength).getUint32(0, true);
  if (sectionLength !== section.byteLength - 4) {
    throw new LanceError('CORRUPT_FILE', 'Lance index section length prefix does not match its payload');
  }
  const sectionFields = readProtoFields(section.subarray(4));
  const chunks: Uint8Array[] = [];
  let index = 0;
  let changed = false;
  for (const field of sectionFields) {
    if (field.number !== 1) {
      chunks.push(field.encoded);
      continue;
    }
    const metadata = dataset.indices[index++];
    if (metadata === undefined) throw new LanceError('CORRUPT_FILE', 'Index metadata count is inconsistent');
    if (metadata.indexFeatureFlags !== 0n) {
      chunks.push(field.encoded);
      continue;
    }
    const carriesReplacedField = [...metadata.fields, ...metadata.coveringFields]
      .some((fieldId) => replacedFieldIds.has(fieldId));
    if (!carriesReplacedField) {
      chunks.push(field.encoded);
      continue;
    }
    const coveredFragments = metadata.fragmentBitmap.byteLength === 0
      ? []
      : [...parseLanceRoaringDeletionVector(metadata.fragmentBitmap, 0x1_0000_0000n).values()];
    if (!coveredFragments.some((fragmentId) => replacedFragmentIds.has(fragmentId))) {
      chunks.push(field.encoded);
      continue;
    }
    const remainingFragments = coveredFragments.filter((fragmentId) => !replacedFragmentIds.has(fragmentId));
    const rewrittenMetadata = replaceIndexCoverage(
      asBytes(field, 'index metadata'),
      remainingFragments,
    );
    chunks.push(encodeProtoBytes(1, rewrittenMetadata));
    changed = true;
  }
  if (index !== dataset.indices.length) throw new LanceError('CORRUPT_FILE', 'Index metadata count is inconsistent');
  return changed ? lengthPrefixSection(concatBytes(chunks), 'Lance index section') : section;
}

function pruneRewriteIndexCoverage(
  section: Uint8Array | undefined,
  dataset: LanceDataset,
  replacedFragmentIds: ReadonlySet<bigint>,
): Uint8Array | undefined {
  if (section === undefined || replacedFragmentIds.size === 0) return section;
  if (section.byteLength < 4) throw new LanceError('CORRUPT_FILE', 'Lance index section is truncated');
  const sectionLength = new DataView(section.buffer, section.byteOffset, section.byteLength).getUint32(0, true);
  if (sectionLength !== section.byteLength - 4) {
    throw new LanceError('CORRUPT_FILE', 'Lance index section length prefix does not match its payload');
  }
  const chunks: Uint8Array[] = [];
  let index = 0;
  let changed = false;
  for (const field of readProtoFields(section.subarray(4))) {
    if (field.number !== 1) {
      chunks.push(field.encoded);
      continue;
    }
    const metadata = dataset.indices[index++];
    if (metadata === undefined) throw new LanceError('CORRUPT_FILE', 'Index metadata count is inconsistent');
    if (metadata.indexFeatureFlags !== 0n) {
      chunks.push(field.encoded);
      continue;
    }
    const coveredFragments = metadata.fragmentBitmap.byteLength === 0
      ? []
      : [...parseLanceRoaringDeletionVector(metadata.fragmentBitmap, 0x1_0000_0000n).values()];
    if (!coveredFragments.some((fragmentId) => replacedFragmentIds.has(fragmentId))) {
      chunks.push(field.encoded);
      continue;
    }
    const remainingFragments = coveredFragments.filter((fragmentId) => !replacedFragmentIds.has(fragmentId));
    const rewrittenMetadata = replaceIndexCoverage(
      asBytes(field, 'index metadata'),
      remainingFragments,
    );
    chunks.push(encodeProtoBytes(1, rewrittenMetadata));
    changed = true;
  }
  if (index !== dataset.indices.length) throw new LanceError('CORRUPT_FILE', 'Index metadata count is inconsistent');
  return changed ? lengthPrefixSection(concatBytes(chunks), 'Lance index section') : section;
}

function replaceIndexSectionMetadataAt(
  section: Uint8Array,
  dataset: LanceDataset,
  indexPosition: number,
  metadata: Uint8Array,
): Uint8Array {
  if (section.byteLength < 4) throw new LanceError('CORRUPT_FILE', 'Lance index section is truncated');
  const sectionLength = new DataView(section.buffer, section.byteOffset, section.byteLength).getUint32(0, true);
  if (sectionLength !== section.byteLength - 4) {
    throw new LanceError('CORRUPT_FILE', 'Lance index section length prefix does not match its payload');
  }
  const chunks: Uint8Array[] = [];
  let index = 0;
  let replaced = false;
  for (const field of readProtoFields(section.subarray(4))) {
    if (field.number !== 1) {
      chunks.push(field.encoded);
      continue;
    }
    if (dataset.indices[index] === undefined) {
      throw new LanceError('CORRUPT_FILE', 'Index metadata count is inconsistent');
    }
    const existingMetadata = asBytes(field, 'index metadata');
    chunks.push(encodeProtoBytes(
      1,
      index === indexPosition ? mergeRebuiltIndexMetadata(existingMetadata, metadata) : existingMetadata,
    ));
    if (index === indexPosition) replaced = true;
    index += 1;
  }
  if (index !== dataset.indices.length || !replaced) {
    throw new LanceError('CORRUPT_FILE', 'Rewritten index position is outside the index section');
  }
  return lengthPrefixSection(concatBytes(chunks), 'Lance index section');
}

interface RebuiltRewriteIndex {
  readonly oldId: Uint8Array;
  readonly metadata: LanceIndexMetadata;
}

function rewriteableIndexKind(
  metadata: LanceIndexMetadata,
): 'btree' | 'bitmap' | 'bloom_filter' | 'zone_map' | 'vector' | 'fts' | undefined {
  if (metadata.indexFeatureFlags !== 0n || metadata.fields.length !== 1 ||
      metadata.coveringFields.length > 0 || metadata.details === undefined) return undefined;
  const typeUrl = metadata.details.typeUrl.toLowerCase();
  if (typeUrl.endsWith('lance.table.btreeindexdetails') && (metadata.indexVersion === 0 || metadata.indexVersion === 1)) return 'btree';
  if (typeUrl.endsWith('lance.table.bitmapindexdetails') && (metadata.indexVersion === 0 || metadata.indexVersion === 1)) return 'bitmap';
  if (typeUrl.endsWith('lance.index.pb.bloomfilterindexdetails') && metadata.indexVersion === 0) {
    return 'bloom_filter';
  }
  if (typeUrl.endsWith('lance.table.zonemapindexdetails') &&
      (metadata.indexVersion === 0 || metadata.indexVersion === 1)) return 'zone_map';
  if (typeUrl.endsWith('lance.index.pb.vectorindexdetails') &&
      (metadata.indexVersion === 1 || metadata.indexVersion === 3 || metadata.indexVersion === 4)) return 'vector';
  if ((typeUrl.endsWith('lance.index.pb.invertedindexdetails') ||
      typeUrl.endsWith('lance.table.invertedindexdetails')) &&
      (metadata.indexVersion === 0 || metadata.indexVersion === 2 || metadata.indexVersion === 3)) return 'fts';
  return undefined;
}

function assertRewriteIndexCoverage(
  dataset: LanceDataset,
  replacedFragmentIds: ReadonlySet<bigint>,
  allowCoverageLoss: boolean,
): void {
  const usesIndexManifest = (dataset.manifest.writerFeatureFlags & (1n << 25n)) !== 0n;
  for (const metadata of dataset.indices) {
    if (metadata.fragmentBitmap.byteLength === 0) continue;
    const covered = parseLanceRoaringDeletionVector(metadata.fragmentBitmap, 0x1_0000_0000n);
    let affected = false;
    for (const id of covered.values()) {
      if (replacedFragmentIds.has(id)) { affected = true; break; }
    }
    if (!affected) continue;
    if (metadata.indexFeatureFlags !== 0n) {
      throw new LanceError('UNSUPPORTED_FEATURE', `Compaction cannot rewrite index ${metadata.name} with unknown feature flags`);
    }
    const field = dataset.manifest.fields.find((candidate) => candidate.id === metadata.fields[0]);
    const baseAvailable = metadata.baseId === undefined || (dataset.storage.openBasePath !== undefined &&
      dataset.manifest.basePaths.some((base) => base.id === metadata.baseId));
    if (usesIndexManifest || rewriteableIndexKind(metadata) === undefined || !baseAvailable ||
        field?.kind !== 'leaf' || field.parentId !== -1) {
      if (!allowCoverageLoss) {
        throw new LanceError('UNSUPPORTED_FEATURE',
          `Compaction cannot preserve index ${metadata.name}. Set allowIndexCoverageLoss to discard its rewritten coverage`);
      }
    }
  }
}

function zoneMapRowsPerZone(metadata: LanceIndexMetadata): number {
  const rowsPerZoneField = readProtoFields(metadata.details!.value)
    .find((field) => field.number === 1);
  if (rowsPerZoneField === undefined) {
    throw new LanceError('CORRUPT_FILE', 'Zone Map index details have no rows-per-zone value');
  }
  const rowsPerZone = Number(asInteger(rowsPerZoneField, 'Zone Map rows per zone'));
  if (!Number.isSafeInteger(rowsPerZone) || rowsPerZone < 1 || rowsPerZone > 0xffff_ffff) {
    throw new LanceError('CORRUPT_FILE', 'Zone Map rows-per-zone value is outside the uint32 range');
  }
  return rowsPerZone;
}

function zoneMapDetailBoolean(
  metadata: LanceIndexMetadata,
  fieldNumber: number,
  label: string,
): boolean {
  const field = readProtoFields(metadata.details!.value).find((candidate) => candidate.number === fieldNumber);
  return field !== undefined && asInteger(field, label) !== 0n;
}

function zoneMapUsesSeeds(metadata: LanceIndexMetadata): boolean {
  return metadata.details !== undefined &&
    metadata.details.typeUrl.toLowerCase().endsWith('lance.table.zonemapindexdetails') &&
    zoneMapDetailBoolean(metadata, 2, 'Zone Map use_seeds');
}

function zoneWriteSeedFormatVersion(manifest: LanceManifest): 0 | 1 {
  const configured = manifest.config.get('lance.zone_write_seeds.version');
  if (configured !== undefined && configured !== '0' && configured !== '1') {
    throw new LanceError('CORRUPT_FILE', 'lance.zone_write_seeds.version must be 0 or 1');
  }
  if (configured === '0') return 0;
  return (manifest.readerFeatureFlags & (1n << 16n)) !== 0n ? 1 : 0;
}

function zoneWriteSeedSettings(
  schema: LanceSchemaDescriptor,
  manifest: LanceManifest,
  indices: readonly LanceIndexMetadata[],
): ReadonlyMap<number, LanceZoneWriteSeedSettings> {
  const enabledValue = manifest.config.get('lance.zone_write_seeds.enabled');
  if (enabledValue !== undefined && enabledValue !== 'true' && enabledValue !== 'false') {
    throw new LanceError('CORRUPT_FILE', 'lance.zone_write_seeds.enabled must be true or false');
  }
  const enabled = enabledValue === 'true';
  const rowsPerZoneValue = manifest.config.get('lance.zone_write_seeds.rows_per_zone') ?? '8192';
  const rowsPerZone = /^\d+$/u.test(rowsPerZoneValue) ? Number(rowsPerZoneValue) : 0;
  if (!Number.isSafeInteger(rowsPerZone) || rowsPerZone < 1 || rowsPerZone > 0xffff_ffff) {
    throw new LanceError('CORRUPT_FILE', 'lance.zone_write_seeds.rows_per_zone must be between 1 and 4294967295');
  }
  const storeNullBitmapValue = manifest.config.get('lance.zone_write_seeds.store_null_bitmap') ?? 'true';
  if (storeNullBitmapValue !== 'true' && storeNullBitmapValue !== 'false') {
    throw new LanceError('CORRUPT_FILE', 'lance.zone_write_seeds.store_null_bitmap must be true or false');
  }
  const configuredSettings = { rowsPerZone, storeNullBitmap: storeNullBitmapValue === 'true' };
  const settings = new Map<number, LanceZoneWriteSeedSettings>();
  for (const field of schema.fields) {
    if (field.parentId !== -1 || field.kind !== 'leaf') continue;
    const seededIndex = indices.find((metadata) =>
      metadata.indexFeatureFlags === 0n && metadata.fields.includes(field.id) && zoneMapUsesSeeds(metadata));
    if (seededIndex !== undefined) {
      settings.set(field.id, {
        rowsPerZone: zoneMapRowsPerZone(seededIndex),
        storeNullBitmap: zoneMapDetailBoolean(seededIndex, 3, 'Zone Map has_null_bitmap'),
      });
    } else if (enabled) {
      settings.set(field.id, configuredSettings);
    }
  }
  return settings;
}

function writeDatasetDataFile(
  dataset: LanceDataset,
  schema: LanceSchemaDescriptor,
  columns: readonly LancePrimitiveColumnInput[],
  version: LanceFileVersion,
  compressionEncoders?: LanceCompressionEncoders,
): WritePrimitiveLanceFileInput {
  const prepared = prepareLanceZoneWriteSeeds(
    schema,
    columns,
    [],
    zoneWriteSeedSettings(schema, dataset.manifest, dataset.indices),
    zoneWriteSeedFormatVersion(dataset.manifest),
  );
  return {
    schema: prepared.schema,
    columns,
    version,
    globalBuffers: prepared.globalBuffers,
    ...(compressionEncoders === undefined ? {} : { compressionEncoders }),
  };
}

async function writePrimitiveLanceFileIfAbsent(
  storage: LanceWritableStorage,
  path: string,
  input: WritePrimitiveLanceFileInput,
): Promise<{ readonly created: boolean; readonly fileSizeBytes: bigint }> {
  if (storage.writeIfAbsentStream !== undefined) {
    let fileSizeBytes = 0n;
    let failure: { readonly error: unknown } | undefined;
    try {
      const created = await storage.writeIfAbsentStream(path, async (writeChunk) => {
        fileSizeBytes = await writePrimitiveLanceFileToSink(input, writeChunk);
        return fileSizeBytes;
      });
      if (created) return { created, fileSizeBytes };
    } catch (error) {
      failure = { error };
    }
    try {
      const file = await storage.open(path);
      try {
        let offset = 0n;
        const mismatch = new Error('Lance file contents differ');
        fileSizeBytes = await writePrimitiveLanceFileToSink(input, async (chunk) => {
          if (offset + BigInt(chunk.byteLength) > file.size) throw mismatch;
          const existing = await readExact(file, offset, chunk.byteLength);
          if (existing.some((value, index) => value !== chunk[index])) throw mismatch;
          offset += BigInt(chunk.byteLength);
        });
        if (offset === file.size) return { created: true, fileSizeBytes };
      } finally {
        await file.close?.();
      }
    } catch {
      // An unverified write must retain its original outcome.
    }
    if (failure !== undefined) throw failure.error;
    return { created: false, fileSizeBytes };
  }
  const contents = writePrimitiveLanceFile(input);
  return {
    created: await writeVerifiedLanceFile(storage, path, contents),
    fileSizeBytes: BigInt(contents.byteLength),
  };
}

function detailsInteger(
  fields: ReturnType<typeof readProtoFields>,
  number: number,
  label: string,
): number | undefined {
  const field = fields.find((candidate) => candidate.number === number);
  if (field === undefined) return undefined;
  const value = Number(asInteger(field, label));
  if (!Number.isSafeInteger(value) || value < 0 || value > 0xffff_ffff) {
    throw new LanceError('CORRUPT_FILE', `${label} is outside the uint32 range`);
  }
  return value;
}

interface VectorRewriteConfig {
  readonly metric: LanceVectorMetric;
  readonly targetPartitionSize: number;
  readonly pq?: { readonly numBits: 4 | 8; readonly numSubVectors: number };
  readonly sq?: true;
  readonly rq?: { readonly numBits: number; readonly rotationType: LanceRqRotationType };
  readonly hnsw?: LanceHnswBuildParams;
}

function vectorRewriteConfig(metadata: LanceIndexMetadata): VectorRewriteConfig {
  const fields = readProtoFields(metadata.details!.value);
  const metricValue = detailsInteger(fields, 1, 'Vector index metric') ?? 0;
  const targetPartitionSize = detailsInteger(fields, 2, 'Vector target partition size');
  if (metricValue > 2 || targetPartitionSize === undefined || targetPartitionSize < 1) {
    throw new LanceError('CORRUPT_FILE', 'Vector index details have invalid metric or partition size');
  }
  const metric: LanceVectorMetric = metricValue === 0 ? 'l2' : metricValue === 1 ? 'cosine' : 'dot';
  const hnswConfigFields = fields.filter((field) => field.number === 3);
  if (hnswConfigFields.length > 1) {
    throw new LanceError('CORRUPT_FILE', 'Vector index details contain multiple HNSW configurations');
  }
  let hnsw: LanceHnswBuildParams | undefined;
  if (hnswConfigFields.length === 1) {
    const hnswField = hnswConfigFields[0]!;
    const hnswParameterFields = readProtoFields(asBytes(hnswField, 'HNSW parameters'));
    const maxConnections = detailsInteger(hnswParameterFields, 1, 'HNSW maximum connections');
    const constructionEf = detailsInteger(hnswParameterFields, 2, 'HNSW construction effort');
    const maxLevel = detailsInteger(hnswParameterFields, 3, 'HNSW maximum level');
    if (maxConnections === undefined || maxConnections < 4 || constructionEf === undefined ||
        constructionEf < maxConnections || maxLevel === undefined || maxLevel < 1 || maxLevel > 0xffff) {
      throw new LanceError('CORRUPT_FILE', 'HNSW index details have invalid construction parameters');
    }
    hnsw = { maxConnections, constructionEf, maxLevel };
  }
  const layouts = [4, 5, 6, 8].filter((number) => fields.some((field) => field.number === number));
  if (layouts.length > 1) {
    throw new LanceError('CORRUPT_FILE', 'Vector index details select multiple quantization layouts');
  }
  const layout = layouts[0];
  if (layout === undefined) {
    if (hnsw !== undefined) return { metric, targetPartitionSize, hnsw };
    throw new LanceError('CORRUPT_FILE', 'Vector index details do not select an index layout');
  }
  if (layout === 4 || layout === 5 || layout === 6) {
    const configField = fields.find((field) => field.number === layout)!;
    const config = readProtoFields(asBytes(configField, 'Vector quantization parameters'));
    const numBits = detailsInteger(config, 1, 'Vector quantization bits');
    if (numBits === undefined) throw new LanceError('CORRUPT_FILE', 'Vector quantization details have no bit width');
    if (layout === 4) {
      const numSubVectors = detailsInteger(config, 2, 'PQ subvector count');
      if ((numBits !== 4 && numBits !== 8) || numSubVectors === undefined || numSubVectors < 1) {
        throw new LanceError('CORRUPT_FILE', 'IVF_PQ details have invalid quantization parameters');
      }
      return { metric, targetPartitionSize, pq: { numBits, numSubVectors }, ...(hnsw === undefined ? {} : { hnsw }) };
    }
    if (layout === 5) {
      if (numBits !== 8) throw new LanceError('CORRUPT_FILE', 'IVF_SQ details require 8-bit quantization');
      return { metric, targetPartitionSize, sq: true, ...(hnsw === undefined ? {} : { hnsw }) };
    }
    const rotationValue = detailsInteger(config, 2, 'RQ rotation type');
    if (numBits < 1 || numBits > 9 || (rotationValue !== 0 && rotationValue !== 1)) {
      throw new LanceError('CORRUPT_FILE', 'IVF_RQ details have invalid quantization parameters');
    }
    return {
      metric,
      targetPartitionSize,
      rq: { numBits, rotationType: rotationValue === 0 ? 'fast' : 'matrix' },
      ...(hnsw === undefined ? {} : { hnsw }),
    };
  }
  return { metric, targetPartitionSize, ...(hnsw === undefined ? {} : { hnsw }) };
}

function parseFtsTokenizerParameters(value: string): {
  readonly tokenizer: LanceFtsTokenizerOptions & { readonly baseTokenizer: LanceFtsBaseTokenizer };
  readonly withPosition: boolean;
} {
  let parsed: unknown;
  try {
    parsed = JSON.parse(value);
  } catch (error) {
    throw new LanceError('CORRUPT_FILE', 'FTS tokenizer parameters are not valid JSON', { cause: error });
  }
  if (parsed === null || typeof parsed !== 'object' || Array.isArray(parsed)) {
    throw new LanceError('CORRUPT_FILE', 'FTS tokenizer parameters must be a JSON object');
  }
  const params = parsed as Record<string, unknown>;
  if (params.lance_tokenizer !== undefined && params.lance_tokenizer !== 'text') {
    throw new LanceError('UNSUPPORTED_FEATURE', 'FTS compaction currently supports text documents');
  }
  const baseTokenizer = params.base_tokenizer ?? 'simple';
  if (baseTokenizer !== 'simple' && baseTokenizer !== 'whitespace' && baseTokenizer !== 'raw' &&
      baseTokenizer !== 'code' && baseTokenizer !== 'ngram') {
    throw new LanceError('UNSUPPORTED_FEATURE', `FTS tokenizer ${String(baseTokenizer)} is unsupported`);
  }
  const booleanValue = (key: string, fallback: boolean): boolean => {
    const value = params[key];
    if (value === undefined) return fallback;
    if (typeof value !== 'boolean') throw new LanceError('CORRUPT_FILE', `FTS parameter ${key} must be boolean`);
    return value;
  };
  const uintValue = (key: string): number | undefined => {
    const value = params[key];
    if (value === undefined) return undefined;
    if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < 0 || value > 0xffff_ffff) {
      throw new LanceError('CORRUPT_FILE', `FTS parameter ${key} must be uint32`);
    }
    return value;
  };
  const maxTokenLength = params.max_token_length;
  if (maxTokenLength !== undefined && maxTokenLength !== null &&
      (typeof maxTokenLength !== 'number' || !Number.isSafeInteger(maxTokenLength) || maxTokenLength < 0)) {
    throw new LanceError('CORRUPT_FILE', 'FTS max_token_length must be a non-negative integer or null');
  }
  const language = params.language;
  if (language !== undefined && typeof language !== 'string') {
    throw new LanceError('CORRUPT_FILE', 'FTS language must be a string');
  }
  const customStopWords = params.custom_stop_words;
  if (customStopWords !== undefined && customStopWords !== null &&
      (!Array.isArray(customStopWords) || customStopWords.some((word) => typeof word !== 'string'))) {
    throw new LanceError('CORRUPT_FILE', 'FTS custom_stop_words must be an array of strings');
  }
  const withPosition = params.with_position ?? false;
  if (typeof withPosition !== 'boolean') {
    throw new LanceError('CORRUPT_FILE', 'FTS with_position must be boolean');
  }
  const tokenizer = resolveLanceFtsTokenizerOptions({
    baseTokenizer,
    ...(language === undefined ? {} : { language: language as NonNullable<LanceFtsTokenizerOptions['language']> }),
    stem: booleanValue('stem', baseTokenizer !== 'code' && baseTokenizer !== 'ngram'),
    removeStopWords: booleanValue('remove_stop_words', baseTokenizer !== 'code' && baseTokenizer !== 'ngram'),
    lowerCase: booleanValue('lower_case', true),
    asciiFolding: booleanValue('ascii_folding', true),
    ...(customStopWords == null ? {} : { customStopWords: customStopWords as string[] }),
    ...(maxTokenLength === null ? { maxTokenLength: null } :
      maxTokenLength === undefined ? {} : { maxTokenLength: maxTokenLength as number }),
    ...(baseTokenizer !== 'ngram' || uintValue('min_ngram_length') === undefined
      ? {} : { minNgramLength: uintValue('min_ngram_length')! }),
    ...(baseTokenizer !== 'ngram' || uintValue('max_ngram_length') === undefined
      ? {} : { maxNgramLength: uintValue('max_ngram_length')! }),
    ...(baseTokenizer !== 'ngram' || params.prefix_only === undefined
      ? {} : { prefixOnly: booleanValue('prefix_only', false) }),
    ...(baseTokenizer !== 'code' || params.split_identifiers === undefined
      ? {} : { splitIdentifiers: booleanValue('split_identifiers', false) }),
    ...(baseTokenizer !== 'code' || params.split_on_numerics === undefined
      ? {} : { splitOnNumerics: booleanValue('split_on_numerics', true) }),
    ...(baseTokenizer !== 'code' || params.preserve_original === undefined
      ? {} : { preserveOriginal: booleanValue('preserve_original', true) }),
    ...(baseTokenizer !== 'code' || params.index_operators === undefined
      ? {} : { indexOperators: booleanValue('index_operators', false) }),
  });
  return { tokenizer, withPosition };
}

function indexUuidPath(uuid: Uint8Array): string {
  if (uuid.byteLength !== 16) throw new LanceError('CORRUPT_FILE', 'Index UUID must contain 16 bytes');
  const hex = Array.from(uuid, (value) => value.toString(16).padStart(2, '0')).join('');
  return `${hex.slice(0, 8)}-${hex.slice(8, 12)}-${hex.slice(12, 16)}-${hex.slice(16, 20)}-${hex.slice(20)}`;
}

async function readFtsTokenizerParameters(
  dataset: LanceDataset,
  metadata: LanceIndexMetadata,
  options: CompactLanceDatasetOptions,
): Promise<{
  readonly tokenizer: LanceFtsTokenizerOptions & { readonly baseTokenizer: LanceFtsBaseTokenizer };
  readonly withPosition: boolean;
}> {
  const metadataFile = metadata.files.find((file) => file.path.endsWith('metadata.lance'));
  if (metadataFile === undefined || metadataFile.path.startsWith('/') || metadataFile.path.includes('\\') ||
      metadataFile.path.split('/').some((part) => part.length === 0 || part === '.' || part === '..')) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'FTS index metadata file is not available for rebuilding');
  }
  const uuid = indexUuidPath(metadata.uuid);
  let file: RandomAccessFile;
  if (metadata.baseId === undefined) {
    file = await dataset.storage.open(`_indices/${uuid}/${metadataFile.path}`);
  } else {
    const base = dataset.manifest.basePaths.find((candidate) => candidate.id === metadata.baseId);
    if (base === undefined || dataset.storage.openBasePath === undefined) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'FTS index base path is unavailable for rebuilding');
    }
    file = await dataset.storage.openBasePath(
      base.path,
      base.isDatasetRoot ? `_indices/${uuid}/${metadataFile.path}` : `${uuid}/${metadataFile.path}`,
    );
  }
  try {
    const reader = await LanceFileReader.open(file, {
      ...(options.signal === undefined ? {} : { signal: options.signal }),
      ...(options.compressionCodecs === undefined ? {} : { compressionCodecs: options.compressionCodecs }),
      ...fileVersionReadOptions(options),
    });
    const params = reader.schema.metadata.get('params');
    if (params === undefined) {
      throw new LanceError('CORRUPT_FILE', 'FTS metadata file has no tokenizer parameters');
    }
    let paramsText: string;
    try {
      paramsText = new TextDecoder('utf-8', { fatal: true }).decode(params);
    } catch (error) {
      throw new LanceError('CORRUPT_FILE', 'FTS tokenizer parameters are not valid UTF-8', { cause: error });
    }
    return parseFtsTokenizerParameters(paramsText);
  } finally {
    await file.close?.();
  }
}

async function rebuildVectorIndexForRewrite(
  storage: LanceWritableStorage,
  dataset: LanceDataset,
  metadata: LanceIndexMetadata,
  field: LanceFieldDescriptor,
  uuid: { readonly text: string; readonly bytes: Uint8Array },
  rewriteVersion: bigint,
  options: CompactLanceDatasetOptions,
): Promise<{
  readonly metadata: Uint8Array;
  readonly files: readonly { readonly path: string; readonly contents: Uint8Array }[];
} | undefined> {
  const match = /^fixed_size_list:(.+):(\d+)$/u.exec(field.logicalType);
  if (match === null) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Vector index field is not a FixedSizeList');
  }
  const itemType = match[1]!;
  const dimension = Number(match[2]);
  if (!Number.isSafeInteger(dimension) || dimension < 1 ||
      !['lance.bfloat16', 'float16', 'float32', 'float64', 'halffloat', 'float', 'double'].includes(itemType)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Vector index field has an unsupported element type');
  }
  const config = vectorRewriteConfig(metadata);
  if (metadata.indexVersion === 4 && config.rq === undefined) {
    throw new LanceError('CORRUPT_FILE', 'V4 vector index details must select IVF_RQ');
  }
  const pcaModel = metadata.indexVersion === 4
    ? await readLanceIvfRqPcaModel(storage, dataset.manifest, metadata, field.id, {
      ...(options.signal === undefined ? {} : { signal: options.signal }),
      ...(options.compressionCodecs === undefined ? {} : { compressionCodecs: options.compressionCodecs }),
      ...fileVersionReadOptions(options),
    })
    : undefined;
  const rows: LanceVectorIndexRow[] = [];
  for (const fragment of dataset.manifest.fragments) {
    options.signal?.throwIfAborted();
    if (fragment.id > 0xffff_ffffn || fragment.physicalRows > 0x1_0000_0000n) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Vector index row addresses exceed their uint32 fragment or offset range');
    }
    const deletion = await dataset.getFragmentDeletionVector(fragment.id, options);
    if (deletion.cardinality > fragment.physicalRows) {
      throw new LanceError('CORRUPT_FILE', 'Fragment deletion count exceeds its physical row count');
    }
    let rowOffset = 0n;
    const scanOptions = options.signal === undefined ? {} : { signal: options.signal };
    for await (const value of dataset.scanFixedSizeListColumn(field.id, scanOptions, [fragment])) {
      while (rowOffset < fragment.physicalRows && deletion.has(rowOffset)) rowOffset += 1n;
      if (rowOffset >= fragment.physicalRows) throw new LanceError('CORRUPT_FILE', 'Vector scan returned too many rows');
      const vector = indexVector(value, itemType, dimension);
      if (vector != null) rows.push({ rowAddress: (fragment.id << 32n) | rowOffset, vector });
      rowOffset += 1n;
    }
    while (rowOffset < fragment.physicalRows && deletion.has(rowOffset)) rowOffset += 1n;
    if (rowOffset !== fragment.physicalRows) throw new LanceError('CORRUPT_FILE', 'Vector scan returned too few rows');
  }
  if (rows.length === 0) return undefined;

  const numPartitions = Math.max(1, Math.min(4096, Math.floor(rows.length / config.targetPartitionSize)));
  const input = {
    uuid: uuid.bytes,
    name: metadata.name,
    field,
    datasetVersion: rewriteVersion,
    fragmentBitmap: writeLanceRoaringDeletionVector(dataset.manifest.fragments.map((fragment) => fragment.id)),
    rows,
    metric: config.metric,
    numPartitions,
    targetPartitionSize: config.targetPartitionSize,
    maxIterations: 50,
    sampleRate: 256,
    seed: 42,
    ...(config.hnsw === undefined ? {} : { hnsw: config.hnsw }),
    ...(pcaModel === undefined ? {} : { trainedPcaModel: pcaModel }),
  };
  const segment = config.pq !== undefined
    ? buildLanceIvfPqIndexSegment({ ...input, ...config.pq })
    : config.rq !== undefined
      ? buildLanceIvfRqIndexSegment({ ...input, ...config.rq })
      : config.sq === true
        ? buildLanceIvfSqIndexSegment({ ...input, numBits: 8 })
        : buildLanceIvfFlatIndexSegment(input);
  return {
    metadata: segment.metadata,
    files: [
      { path: `_indices/${uuid.text}/index.idx`, contents: segment.indexFileContents },
      { path: `_indices/${uuid.text}/auxiliary.idx`, contents: segment.auxiliaryFileContents },
    ],
  };
}

async function rebuildFtsIndexForRewrite(
  storage: LanceWritableStorage,
  dataset: LanceDataset,
  metadata: LanceIndexMetadata,
  field: LanceFieldDescriptor,
  uuid: { readonly text: string; readonly bytes: Uint8Array },
  rewriteVersion: bigint,
  options: CompactLanceDatasetOptions,
  artifacts: string[],
): Promise<Uint8Array> {
  if (field.logicalType !== 'string' && field.logicalType !== 'large_string') {
    throw new LanceError('UNSUPPORTED_FEATURE', 'FTS index field is not Utf8 or LargeUtf8');
  }
  const tokenizerConfig = await readFtsTokenizerParameters(dataset, metadata, options);
  const builder = new LanceFtsIndexSegmentBuilder({
    uuid: uuid.bytes,
    name: metadata.name,
    field,
    datasetVersion: rewriteVersion,
    fragmentBitmap: writeLanceRoaringDeletionVector(dataset.manifest.fragments.map((fragment) => fragment.id)),
    targetPartitionBytes: DEFAULT_LANCE_FTS_TARGET_PARTITION_BYTES,
    tokenizer: tokenizerConfig.tokenizer,
    withPosition: tokenizerConfig.withPosition,
  });
  const stageFiles = async (
    files: readonly { readonly path: string; readonly contents: Uint8Array }[],
  ): Promise<void> => {
    for (const output of files) {
      const path = `_indices/${uuid.text}/${output.path}`;
      if (!await writeVerifiedLanceFile(storage, path, output.contents)) {
        throw new LanceError('IO_FAILURE', 'Generated compacted FTS index path already exists');
      }
      artifacts.push(path);
    }
  };
  const rowIdIterator = dataset.scanPrimitiveColumn(-3, options.signal === undefined
    ? {}
    : { signal: options.signal })[Symbol.asyncIterator]();
  try {
    for await (const value of dataset.scanPrimitiveColumn(field.id, options.signal === undefined
      ? {}
      : { signal: options.signal })) {
      options.signal?.throwIfAborted();
      const rowId = await rowIdIterator.next();
      if (rowId.done || typeof rowId.value !== 'bigint') {
        throw new LanceError('CORRUPT_FILE', 'FTS rows do not align with the row identity scan');
      }
      if (value !== null && typeof value !== 'string') {
        throw new LanceError('CORRUPT_FILE', 'FTS scan returned a non-string value');
      }
      builder.addDocument({ rowId: rowId.value, text: value });
      await stageFiles(builder.takeCompletedFiles());
    }
    if (!(await rowIdIterator.next()).done) {
      throw new LanceError('CORRUPT_FILE', 'FTS row identity scan contains excess rows');
    }
  } finally {
    await rowIdIterator.return?.();
  }
  const segment = builder.finish();
  await stageFiles(segment.files);
  return segment.metadata;
}

async function rebuildIndexesForRewrite(
  storage: LanceWritableStorage,
  dataset: LanceDataset,
  section: Uint8Array | undefined,
  rewriteGroups: readonly {
    readonly oldFragments: readonly LanceManifestFragment[];
    readonly newFragments: readonly LanceManifestFragment[];
  }[],
  finalFragments: readonly LanceManifestFragment[],
  rewriteVersion: bigint,
  options: CompactLanceDatasetOptions,
  artifacts: string[],
): Promise<{ readonly section: Uint8Array | undefined; readonly indices: readonly RebuiltRewriteIndex[] }> {
  if (section === undefined || dataset.indices.length === 0) {
    return { section, indices: [] };
  }
  const replacedFragmentIds = new Set(rewriteGroups.flatMap((group) =>
    group.oldFragments.map((fragment) => fragment.id)));
  let updatedSection = pruneRewriteIndexCoverage(section, dataset, replacedFragmentIds);
  if (updatedSection === undefined) return { section: undefined, indices: [] };
  if ((dataset.manifest.writerFeatureFlags & (1n << 25n)) !== 0n) {
    return { section: updatedSection, indices: [] };
  }
  const rebuilt: RebuiltRewriteIndex[] = [];
  for (let indexPosition = 0; indexPosition < dataset.indices.length; indexPosition += 1) {
    options.signal?.throwIfAborted();
    const metadata = dataset.indices[indexPosition]!;
    const kind = rewriteableIndexKind(metadata);
    if (kind === undefined || metadata.fragmentBitmap.byteLength === 0) continue;
    const covered = new Set(parseLanceRoaringDeletionVector(
      metadata.fragmentBitmap,
      0x1_0000_0000n,
    ).values());
    if (![...covered].some((fragmentId) => replacedFragmentIds.has(fragmentId))) continue;

    const indexFragmentIds = new Set([...covered].filter((fragmentId) => !replacedFragmentIds.has(fragmentId)));
    for (const group of rewriteGroups) {
      if (group.oldFragments.some((fragment) => covered.has(fragment.id))) {
        for (const fragment of group.newFragments) indexFragmentIds.add(fragment.id);
      }
    }
    const indexFragments = finalFragments.filter((fragment) => indexFragmentIds.has(fragment.id));
    if (indexFragments.length === 0) continue;

    const { fragmentTree: _fragmentTree, fragmentTreePresent: _fragmentTreePresent, ...manifestBase } =
      dataset.manifest;
    const indexManifest: LanceManifest = {
      ...manifestBase,
      version: rewriteVersion,
      fragments: indexFragments,
      fragmentTreePresent: false,
    };
    const indexDataset = LanceDataset.createWriterView(dataset, indexManifest);
    const field = indexManifest.fields.find((candidate) => candidate.id === metadata.fields[0]);
    if (field === undefined || field.kind !== 'leaf' || field.parentId !== -1) continue;
    const uuid = uuidV4();
    let metadataBytes: Uint8Array;
    let files: readonly { readonly path: string; readonly contents: Uint8Array }[];
    try {
      if (kind === 'btree') {
        const segment = await buildLanceBTreeIndexSegment(storage, indexDataset, field, {
          uuid,
          name: metadata.name,
        }, {
          ...(options.compressionCodecs === undefined ? {} : { compressionCodecs: options.compressionCodecs }),
          ...fileVersionReadOptions(options),
          ...(options.signal === undefined ? {} : { signal: options.signal }),
        });
        metadataBytes = segment.metadata;
        files = [
          { path: segment.pageLookupPath, contents: segment.pageLookupContents },
          { path: segment.pageDataPath, contents: segment.pageDataContents },
        ];
      } else if (kind === 'bitmap') {
        const segment = await buildLanceBitmapIndexSegment(storage, indexDataset, field, {
          uuid,
          name: metadata.name,
        }, {
          ...(options.compressionCodecs === undefined ? {} : { compressionCodecs: options.compressionCodecs }),
          ...fileVersionReadOptions(options),
          ...(options.signal === undefined ? {} : { signal: options.signal }),
        });
        metadataBytes = segment.metadata;
        files = [{ path: segment.filePath, contents: segment.fileContents }];
      } else if (kind === 'bloom_filter') {
        const parameters = await readLanceBloomFilterParameters(dataset, metadata, {
          ...(options.compressionCodecs === undefined ? {} : { compressionCodecs: options.compressionCodecs }),
          ...fileVersionReadOptions(options),
          ...(options.signal === undefined ? {} : { signal: options.signal }),
        });
        const segment = await buildLanceBloomFilterIndexSegment(storage, indexDataset, field, {
          uuid,
          name: metadata.name,
          ...parameters,
        }, {
          ...(options.compressionCodecs === undefined ? {} : { compressionCodecs: options.compressionCodecs }),
          ...fileVersionReadOptions(options),
          ...(options.signal === undefined ? {} : { signal: options.signal }),
        });
        metadataBytes = segment.metadata;
        files = [{ path: segment.filePath, contents: segment.fileContents }];
      } else if (kind === 'zone_map') {
        const segment = await buildLanceZoneMapSegment(storage, indexDataset, field, {
          uuid,
          name: metadata.name,
          rowsPerZone: zoneMapRowsPerZone(metadata),
          useSeeds: zoneMapDetailBoolean(metadata, 2, 'Zone Map use_seeds'),
          storeNullBitmap: zoneMapDetailBoolean(metadata, 3, 'Zone Map has_null_bitmap'),
        }, {
          ...(options.compressionCodecs === undefined ? {} : { compressionCodecs: options.compressionCodecs }),
          ...fileVersionReadOptions(options),
          ...(options.signal === undefined ? {} : { signal: options.signal }),
        });
        metadataBytes = segment.metadata;
        files = [{ path: segment.filePath, contents: segment.fileContents }];
      } else if (kind === 'vector') {
        const segment = await rebuildVectorIndexForRewrite(
          storage,
          indexDataset,
          metadata,
          field,
          uuid,
          rewriteVersion,
          options,
        );
        if (segment === undefined) continue;
        metadataBytes = segment.metadata;
        files = segment.files;
      } else {
        metadataBytes = await rebuildFtsIndexForRewrite(
          storage,
          indexDataset,
          metadata,
          field,
          uuid,
          rewriteVersion,
          options,
          artifacts,
        );
        files = [];
      }
    } catch (error) {
      if (error instanceof LanceError &&
          (error.lanceCode === 'UNSUPPORTED_FEATURE' || error.lanceCode === 'UNSUPPORTED_VERSION')) {
        if (options.allowIndexCoverageLoss === true) continue;
        throw new LanceError('UNSUPPORTED_FEATURE',
          `Compaction cannot preserve index ${metadata.name}. Set allowIndexCoverageLoss to discard its rewritten coverage`,
          { cause: error });
      }
      throw error;
    }

    for (const file of files) {
      if (!await writeVerifiedLanceFile(storage, file.path, file.contents)) {
        throw new LanceError('IO_FAILURE', 'Generated compacted index path already exists');
      }
      artifacts.push(file.path);
    }
    const rootUri = dataset.storage.getRootUri?.();
    if (dataset.manifest.branch !== undefined && rootUri !== undefined) {
      const branchUri = new URL(`tree/${dataset.manifest.branch}/`, rootUri.endsWith('/') ? rootUri : `${rootUri}/`).href;
      const base = dataset.manifest.basePaths.find((candidate) => candidate.isDatasetRoot && candidate.path === branchUri);
      if (base !== undefined) metadataBytes = replaceEncodedProtoField(metadataBytes, 9, [encodeProtoUint(9, BigInt(base.id))]);
    }
    const newMetadata = parseLanceIndexSection(encodeProtoBytes(1, metadataBytes)).indices[0];
    if (newMetadata === undefined) throw new LanceError('CORRUPT_FILE', 'Rebuilt index metadata could not be parsed');
    updatedSection = replaceIndexSectionMetadataAt(updatedSection, dataset, indexPosition, metadataBytes);
    rebuilt.push({
      oldId: metadata.uuid,
      metadata: newMetadata,
    });
  }
  return { section: updatedSection, indices: rebuilt };
}

function planFragmentDataReplacement(
  fragment: LanceManifestFragment,
  newFile: LanceManifestDataFile,
  schemaFieldIds: ReadonlySet<number>,
): {
  readonly fragment: LanceManifestFragment;
  readonly appendedFiles: readonly LanceManifestDataFile[];
  readonly updatedFiles: readonly {
    readonly index: number;
    readonly file: LanceManifestDataFile;
    readonly preserveFrom: LanceManifestDataFile;
  }[];
  readonly removedFiles: readonly { readonly index: number }[];
} {
  const exactIndex = fragment.files.findIndex((file) =>
    file.fileMajorVersion === newFile.fileMajorVersion &&
    file.fileMinorVersion === newFile.fileMinorVersion &&
    file.fieldIds.length === newFile.fieldIds.length &&
    file.fieldIds.every((fieldId, index) => fieldId === newFile.fieldIds[index]));
  if (exactIndex >= 0) {
    const existing = fragment.files[exactIndex]!;
    const files = [...fragment.files];
    files[exactIndex] = newFile;
    return {
      fragment: { ...fragment, files },
      appendedFiles: [],
      updatedFiles: [{ index: exactIndex, file: newFile, preserveFrom: existing }],
      removedFiles: [],
    };
  }

  const newFieldIds = new Set(newFile.fieldIds.filter((fieldId) => schemaFieldIds.has(fieldId)));
  if (newFieldIds.size !== newFile.fieldIds.length || newFieldIds.size === 0) {
    throw new LanceError('INVALID_ARGUMENT', 'Replacement data file must contain existing Lance schema fields');
  }
  const existingSchemaFieldIds = new Set(fragment.files.flatMap((file) =>
    file.fieldIds.filter((fieldId) => schemaFieldIds.has(fieldId))));
  const overlapsExistingData = [...newFieldIds].some((fieldId) => existingSchemaFieldIds.has(fieldId));
  if (!overlapsExistingData) {
    return {
      fragment: { ...fragment, files: [...fragment.files, newFile] },
      appendedFiles: [newFile],
      updatedFiles: [],
      removedFiles: [],
    };
  }
  if (![...newFieldIds].every((fieldId) => existingSchemaFieldIds.has(fieldId))) {
    throw new LanceError(
      'INVALID_ARGUMENT',
      'A replacement data file must either append new fields or replace fields already stored by the fragment',
    );
  }

  const updatedFiles: {
    readonly index: number;
    readonly file: LanceManifestDataFile;
    readonly preserveFrom: LanceManifestDataFile;
  }[] = [];
  const removedFiles: { readonly index: number }[] = [];
  const files: LanceManifestDataFile[] = [];
  for (let index = 0; index < fragment.files.length; index += 1) {
    const existing = fragment.files[index]!;
    const fieldIds = existing.fieldIds.map((fieldId) => newFieldIds.has(fieldId) ? -2 : fieldId);
    if (fieldIds.every((fieldId, fieldIndex) => fieldId === existing.fieldIds[fieldIndex])) {
      files.push(existing);
      continue;
    }
    if (existing.fileMajorVersion < 2) {
      throw new LanceError(
        'UNSUPPORTED_FEATURE',
        'Legacy V1 data files can only be replaced when the field list and file version match exactly',
      );
    }
    const updated: LanceManifestDataFile = { ...existing, fieldIds };
    const hasLiveField = fieldIds.some((fieldId) =>
      schemaFieldIds.has(fieldId) || fieldId === -3 || fieldId === -4 || fieldId === -5);
    if (!hasLiveField) {
      removedFiles.push({ index });
      continue;
    }
    files.push(updated);
    updatedFiles.push({ index, file: updated, preserveFrom: existing });
  }
  files.push(newFile);
  return {
    fragment: { ...fragment, files },
    appendedFiles: [newFile],
    updatedFiles,
    removedFiles,
  };
}

function assertAddedArrowSchemaMatches(
  actual: LanceSchemaDescriptor,
  expected: LanceSchemaDescriptor,
): void {
  if (actual.fields.length !== expected.fields.length ||
      !metadataBytesEqual(actual.metadata, expected.metadata)) {
    throw new LanceError('INVALID_ARGUMENT', 'Backfill Arrow schema must match the added column schema');
  }
  for (let index = 0; index < actual.fields.length; index += 1) {
    const field = actual.fields[index]!;
    const expectedField = expected.fields[index]!;
    if (
      field.id !== expectedField.id ||
      field.parentId !== expectedField.parentId ||
      field.name !== expectedField.name ||
      field.logicalType !== expectedField.logicalType ||
      field.nullable !== expectedField.nullable ||
      field.kind !== expectedField.kind ||
      !metadataBytesEqual(field.metadata, expectedField.metadata)
    ) {
      throw new LanceError('INVALID_ARGUMENT', 'Backfill Arrow schema must match the added column schema');
    }
  }
}

function validateAddedFieldNames(
  dataset: LanceDataset,
  addedSchema: LanceSchemaDescriptor,
): void {
  const names = new Set(dataset.manifest.fields
    .filter((field) => field.parentId === -1)
    .map((field) => field.name));
  for (const field of addedSchema.fields) {
    if (field.parentId !== -1) continue;
    if (field.name.length === 0 || names.has(field.name)) {
      throw new LanceError('INVALID_ARGUMENT', `Added Lance field name is empty or already exists: ${field.name}`);
    }
    names.add(field.name);
  }
}

async function assertMergeCompatibleCommits(
  storage: LanceWritableStorage,
  fromVersion: bigint,
  toVersion: bigint,
  openOptions: ReturnType<typeof datasetOpenOptions>,
): Promise<void> {
  const compatibleOperations = new Set([100, 101, 103, 104, 105, 107, 108, 110, 111, 114, 115]);
  for (let version = fromVersion + 1n; version <= toVersion; version += 1n) {
    let committed: LanceDataset;
    try {
      committed = await LanceDataset.open(storage, { ...openOptions, version });
    } catch (error) {
      throw new LanceError('CONFLICT', `Column merge cannot rebase across unreadable version ${version}`, { cause: error });
    }
    let operation: number | undefined;
    try {
      operation = await readTransactionOperation(storage, committed);
    } catch (error) {
      throw new LanceError('CONFLICT', `Column merge cannot read the transaction for version ${version}`, { cause: error });
    }
    if (operation === undefined || !compatibleOperations.has(operation)) {
      throw new LanceError('CONFLICT', `Column merge cannot automatically rebase across version ${version}`);
    }
  }
}

function projectedSchemaFields(
  dataset: LanceDataset,
  projection: LanceSchemaProjection,
): readonly LanceFieldDescriptor[] {
  const currentFields = dataset.manifest.fields;
  const fieldsById = new Map(currentFields.map((field) => [field.id, field]));
  const renameById = new Map<number, string>();
  const dropRoots = new Set<number>();

  for (const rename of projection.renames ?? []) {
    validateSchemaFieldId(rename.fieldId);
    if (typeof rename.name !== 'string' || rename.name.length === 0) {
      throw new LanceError('INVALID_ARGUMENT', 'A Lance field name must be a non-empty string');
    }
    if (renameById.has(rename.fieldId)) {
      throw new LanceError('INVALID_ARGUMENT', `Field ${rename.fieldId} is renamed more than once`);
    }
    if (!fieldsById.has(rename.fieldId)) {
      throw new LanceError('INVALID_ARGUMENT', `Lance dataset has no field id ${rename.fieldId}`);
    }
    renameById.set(rename.fieldId, rename.name);
  }
  for (const fieldId of projection.dropFieldIds ?? []) {
    validateSchemaFieldId(fieldId);
    if (dropRoots.has(fieldId)) {
      throw new LanceError('INVALID_ARGUMENT', `Field ${fieldId} is dropped more than once`);
    }
    if (!fieldsById.has(fieldId)) {
      throw new LanceError('INVALID_ARGUMENT', `Lance dataset has no field id ${fieldId}`);
    }
    dropRoots.add(fieldId);
  }
  for (const fieldId of renameById.keys()) {
    if (dropRoots.has(fieldId)) {
      throw new LanceError('INVALID_ARGUMENT', `Field ${fieldId} cannot be renamed and dropped together`);
    }
  }

  const dropped = new Set(dropRoots);
  let changed = true;
  while (changed) {
    changed = false;
    for (const field of currentFields) {
      if (dropped.has(field.parentId) && !dropped.has(field.id)) {
        dropped.add(field.id);
        changed = true;
      }
    }
  }
  for (const fieldId of renameById.keys()) {
    if (dropped.has(fieldId)) {
      throw new LanceError('INVALID_ARGUMENT', `Field ${fieldId} is inside a dropped field`);
    }
  }

  const fields = currentFields.flatMap((field): LanceFieldDescriptor[] => {
    if (dropped.has(field.id)) return [];
    const name = renameById.get(field.id);
    if (name === undefined || name === field.name) return [field];
    const renamed: LanceFieldDescriptor = { ...field, name };
    copyEncodedLanceFieldDescriptorFields(renamed, field);
    return [renamed];
  });
  for (const fieldId of renameById.keys()) {
    const field = fields.find((candidate) => candidate.id === fieldId);
    if (field === undefined) continue;
    if (fields.some((candidate) =>
      candidate.id !== field.id && candidate.parentId === field.parentId && candidate.name === field.name)) {
      throw new LanceError('INVALID_ARGUMENT', `A sibling field is already named ${field.name}`);
    }
  }

  const childrenByParent = new Map<number, LanceFieldDescriptor[]>();
  for (const field of fields) {
    const children = childrenByParent.get(field.parentId) ?? [];
    children.push(field);
    childrenByParent.set(field.parentId, children);
  }
  for (const field of fields) {
    const children = childrenByParent.get(field.id) ?? [];
    if (field.kind === 'parent' && field.logicalType === 'struct' && children.length === 0) {
      throw new LanceError('INVALID_ARGUMENT', `Struct field ${field.name} must retain at least one child`);
    }
    if (field.kind !== 'repeated') continue;
    if (children.length !== 1) {
      throw new LanceError('INVALID_ARGUMENT', `Repeated field ${field.name} must retain its child`);
    }
    if (field.logicalType === 'map') {
      const entries = children[0]!;
      const entryChildren = childrenByParent.get(entries.id) ?? [];
      const [key, value] = entryChildren;
      if (entries.kind !== 'parent' || entries.logicalType !== 'struct' || entries.nullable ||
          (renameById.has(entries.id) && renameById.get(entries.id) !== fieldsById.get(entries.id)!.name) ||
          entryChildren.length !== 2 || key?.name !== 'key' || key.nullable || value?.name !== 'value') {
        throw new LanceError('INVALID_ARGUMENT', `Map field ${field.name} must retain its key and value`);
      }
    }
  }
  for (const field of currentFields) {
    if (dropped.has(field.id)) continue;
    if (isBlobV2Field(field) || isBlobDescriptorEncodingField(field)) {
      for (const child of currentFields.filter((candidate) => candidate.parentId === field.id)) {
        if (dropped.has(child.id) || (renameById.has(child.id) && renameById.get(child.id) !== child.name)) {
          throw new LanceError('UNSUPPORTED_FEATURE', `Blob field ${field.name} requires its descriptor children`);
        }
      }
    }
  }
  for (const fieldId of dropRoots) {
    let parentId = fieldsById.get(fieldId)!.parentId;
    while (parentId !== -1) {
      const parent = fieldsById.get(parentId);
      if (parent === undefined) break;
      if (isPackedStructField(parent) && !dropped.has(parent.id)) {
        throw new LanceError('UNSUPPORTED_FEATURE', `Packed Struct field ${parent.name} cannot drop children`);
      }
      parentId = parent.parentId;
    }
  }
  return fields;
}

/** Apply field renames and drops as one metadata-only Project transaction. */
export async function projectLanceSchema(
  storage: LanceWritableStorage,
  projection: LanceSchemaProjection,
  options: ProjectLanceSchemaOptions = {},
): Promise<LanceDataset> {
  storage = storageForLanceBranch(storage, options.branch);
  const maxCommitRetries = options.maxCommitRetries ?? 8;
  if (!Number.isSafeInteger(maxCommitRetries) || maxCommitRetries < 0) {
    throw new LanceError('INVALID_ARGUMENT', 'Maximum schema projection retries must be a non-negative safe integer');
  }
  if (projection === null || typeof projection !== 'object') {
    throw new LanceError('INVALID_ARGUMENT', 'A Lance schema projection is required');
  }
  const renames = projection.renames ?? [];
  const dropFieldIds = projection.dropFieldIds ?? [];
  if (!Array.isArray(renames) || !Array.isArray(dropFieldIds)) {
    throw new LanceError('INVALID_ARGUMENT', 'Schema renames and drops must be arrays');
  }

  options.signal?.throwIfAborted();
  const openOptions = datasetOpenOptions(options);
  let current = await openWritableLanceDataset(storage, openOptions);
  let retries = 0;
  while (true) {
    options.signal?.throwIfAborted();
    let fields: readonly LanceFieldDescriptor[];
    try {
      fields = projectedSchemaFields(current, { renames, dropFieldIds });
    } catch (error) {
      if (retries > 0) {
        throw new LanceError('CONFLICT', 'The schema changed while the projection was being committed', { cause: error });
      }
      throw error;
    }
    const schemaChanged = fields.length !== current.manifest.fields.length ||
      fields.some((field, index) => field !== current.manifest.fields[index]);
    if (!schemaChanged) return current;
    if (current.version >= 0xffff_ffff_ffff_ffffn) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Lance dataset version space is exhausted');
    }

    const fieldIdHighWaterMark = maxAllocatedFieldId(current);
    const nonReusableFieldIdFlag = 1n << 15n;

    const transactionUuid = uuidV4().text;
    const transactionFile = current.version + '-' + transactionUuid + '.txn';
    const transaction = encodeProjectTransaction(current.version, transactionUuid, fields);
    if (!await writeVerifiedLanceFile(storage, '_transactions/' + transactionFile, transaction)) {
      throw new LanceError('IO_FAILURE', 'Generated Lance transaction path already exists');
    }
    const nextVersion = current.version + 1n;
    const manifest: LanceManifest = {
      ...current.manifest,
      version: nextVersion,
      fields,
      writerFeatureFlags: current.manifest.writerFeatureFlags | nonReusableFieldIdFlag,
      maxAllocatedFieldId: fieldIdHighWaterMark,
      ...(current.manifest.fragmentTreePresent ? { fragments: [] } : {}),
      transactionFile,
      transactionSectionPosition: 0n,
    };
    const rawIndexSection = await readIndexSectionBytes(storage, current, options.signal);
    const retainedFieldIds = new Set(fields.map((field) => field.id));
    const droppedFieldIds = new Set(current.manifest.fields
      .filter((field) => !retainedFieldIds.has(field.id))
      .map((field) => field.id));
    const indexSection = pruneDroppedFieldIndexes(rawIndexSection, current, droppedFieldIds);
    const manifestBytes = writeLanceManifestFile(manifest, {
      transactionFile,
      inlineTransaction: transaction,
      preserveExistingManifest: current.manifest,
      replaceSchema: true,
      replaceMaxAllocatedFieldId: true,
      ...(indexSection === undefined ? {} : { indexSection }),
    });
    const naming = parseLanceExternalManifestPath(current.manifestPath)?.naming ?? 'inverted';
    if (await publishLanceManifest(storage, nextVersion, naming, manifestBytes, options)) {
      return openPublishedLanceDataset(storage, openOptions, nextVersion);
    }

    const latest = await openWritableLanceDataset(storage, openOptions);
    if (latest.version <= current.version) {
      throw new LanceError('CONFLICT', 'The next Lance manifest version already exists');
    }
    if (retries >= maxCommitRetries) {
      throw new LanceError('CONFLICT', 'Schema projection could not commit within the configured retry limit');
    }
    await assertProjectCompatibleCommits(
      storage,
      current.version,
      latest.version,
      { renames, dropFieldIds },
      openOptions,
    );
    current = latest;
    retries += 1;
  }
}

function changedStringMapKeys(
  previous: ReadonlyMap<string, string>,
  current: ReadonlyMap<string, string>,
): Set<string> {
  const keys = new Set([...previous.keys(), ...current.keys()]);
  return new Set([...keys].filter((key) => previous.get(key) !== current.get(key) ||
    previous.has(key) !== current.has(key)));
}

function changedBytesMapKeys(
  previous: ReadonlyMap<string, Uint8Array>,
  current: ReadonlyMap<string, Uint8Array>,
): Set<string> {
  const keys = new Set([...previous.keys(), ...current.keys()]);
  return new Set([...keys].filter((key) => {
    const previousValue = previous.get(key);
    const currentValue = current.get(key);
    return previousValue === undefined || currentValue === undefined ||
      previousValue.byteLength !== currentValue.byteLength ||
      !previousValue.every((byte, index) => byte === currentValue[index]);
  }));
}

function updateMapMutationsConflict(
  local: LanceStringMapUpdate | undefined,
  committed: { readonly keys: ReadonlySet<string>; readonly replace: boolean } | undefined,
): boolean {
  if (local === undefined || committed === undefined) return false;
  const localKeys = new Set(local.updates.keys());
  if (local.replace === true && (committed.replace || committed.keys.size > 0)) return true;
  if (committed.replace && (local.replace === true || localKeys.size > 0)) return true;
  return [...localKeys].some((key) => committed.keys.has(key));
}

function stringMapEntryKey(bytes: Uint8Array): string {
  let key = '';
  for (const field of readProtoFields(bytes)) {
    if (field.number === 1) key = asString(field, 'transaction map key');
  }
  return key;
}

function updateMapMutation(bytes: Uint8Array): {
  readonly keys: ReadonlySet<string>;
  readonly replace: boolean;
} {
  const keys = new Set<string>();
  let replace = false;
  for (const field of readProtoFields(bytes)) {
    if (field.number === 1) {
      let key = '';
      for (const entryField of readProtoFields(asBytes(field, 'config update entry'))) {
        if (entryField.number === 1) key = asString(entryField, 'config update key');
      }
      keys.add(key);
    } else if (field.number === 2) {
      replace = asInteger(field, 'config update replace flag') !== 0n;
    }
  }
  return { keys, replace };
}

interface CommittedUpdateConfigMutation {
  readonly config?: { readonly keys: ReadonlySet<string>; readonly replace: boolean };
  readonly tableMetadata?: { readonly keys: ReadonlySet<string>; readonly replace: boolean };
  readonly schemaMetadata?: { readonly keys: ReadonlySet<string>; readonly replace: boolean };
  readonly fieldMetadata: ReadonlyMap<number, { readonly keys: ReadonlySet<string>; readonly replace: boolean }>;
}

function mergeUpdateMapMutation(
  previous: { readonly keys: ReadonlySet<string>; readonly replace: boolean } | undefined,
  next: { readonly keys: ReadonlySet<string>; readonly replace: boolean },
): { readonly keys: ReadonlySet<string>; readonly replace: boolean } {
  return {
    keys: new Set([...(previous?.keys ?? []), ...next.keys]),
    replace: previous?.replace === true || next.replace,
  };
}

function legacyFieldMetadataMutation(bytes: Uint8Array): {
  readonly fieldId: number;
  readonly mutation: { readonly keys: ReadonlySet<string>; readonly replace: boolean };
} {
  let fieldId = 0;
  const keys = new Set<string>();
  for (const field of readProtoFields(bytes)) {
    if (field.number === 1) fieldId = Number(BigInt.asIntN(32, asInteger(field, 'field metadata field id')));
    else if (field.number === 2) {
      for (const updateField of readProtoFields(asBytes(field, 'field metadata update'))) {
        if (updateField.number !== 5) continue;
        keys.add(stringMapEntryKey(asBytes(updateField, 'field metadata entry')));
      }
    }
  }
  return { fieldId, mutation: { keys, replace: false } };
}

function fieldMetadataMutationEntry(bytes: Uint8Array): {
  readonly fieldId: number;
  readonly mutation: { readonly keys: ReadonlySet<string>; readonly replace: boolean };
} {
  let fieldId = 0;
  let mutation: { readonly keys: ReadonlySet<string>; readonly replace: boolean } = {
    keys: new Set(),
    replace: false,
  };
  for (const field of readProtoFields(bytes)) {
    if (field.number === 1) fieldId = Number(BigInt.asIntN(32, asInteger(field, 'field metadata field id')));
    else if (field.number === 2) mutation = updateMapMutation(asBytes(field, 'field metadata updates'));
  }
  return { fieldId, mutation };
}

async function readCommittedUpdateConfigMutation(
  storage: LanceWritableStorage,
  dataset: LanceDataset,
): Promise<CommittedUpdateConfigMutation> {
  const transactionFile = dataset.manifest.transactionFile;
  if (transactionFile === undefined || !/^\d+-[0-9a-f-]+\.txn$/iu.test(transactionFile)) {
    throw new LanceError('CORRUPT_FILE', 'Metadata transaction file is unavailable');
  }
  const file = await storage.open('_transactions/' + transactionFile);
  try {
    if (file.size > 512n * 1024n * 1024n || file.size > BigInt(Number.MAX_SAFE_INTEGER)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Config transaction exceeds the writer read limit');
    }
    const transactionFields = readProtoFields(await readExact(file, 0n, Number(file.size)));
    const operations = transactionFields.filter((field) => field.number >= 100 && field.number <= 199);
    if (operations.length !== 1 || operations[0]!.number !== 110) {
      throw new LanceError('CORRUPT_FILE', 'Metadata transaction must contain one UpdateConfig operation');
    }
    const operationFields = readProtoFields(asBytes(operations[0]!, 'config transaction operation'));
    let config: { readonly keys: ReadonlySet<string>; readonly replace: boolean } | undefined;
    let tableMetadata: { readonly keys: ReadonlySet<string>; readonly replace: boolean } | undefined;
    let schemaMetadata: { readonly keys: ReadonlySet<string>; readonly replace: boolean } | undefined;
    const fieldMetadata = new Map<number, { readonly keys: ReadonlySet<string>; readonly replace: boolean }>();
    for (const field of operationFields) {
      if (field.number === 6) {
        config = mergeUpdateMapMutation(config, updateMapMutation(asBytes(field, 'table config updates')));
      } else if (field.number === 7) {
        tableMetadata = mergeUpdateMapMutation(tableMetadata, updateMapMutation(asBytes(field, 'table metadata updates')));
      } else if (field.number === 8) {
        schemaMetadata = mergeUpdateMapMutation(schemaMetadata, updateMapMutation(asBytes(field, 'schema metadata updates')));
      } else if (field.number === 9) {
        const entry = fieldMetadataMutationEntry(asBytes(field, 'field metadata update entry'));
        fieldMetadata.set(entry.fieldId, mergeUpdateMapMutation(fieldMetadata.get(entry.fieldId), entry.mutation));
      } else if (field.number === 1) {
        config = mergeUpdateMapMutation(config, {
          keys: new Set([stringMapEntryKey(asBytes(field, 'legacy config upsert'))]),
          replace: false,
        });
      } else if (field.number === 2) {
        config = mergeUpdateMapMutation(config, { keys: new Set([asString(field, 'legacy config delete key')]), replace: false });
      } else if (field.number === 3) {
        schemaMetadata = mergeUpdateMapMutation(schemaMetadata, {
          keys: new Set([stringMapEntryKey(asBytes(field, 'legacy schema metadata entry'))]),
          replace: false,
        });
      } else if (field.number === 4) {
        const entry = legacyFieldMetadataMutation(asBytes(field, 'legacy field metadata entry'));
        fieldMetadata.set(entry.fieldId, mergeUpdateMapMutation(fieldMetadata.get(entry.fieldId), entry.mutation));
      }
    }
    return { ...(config === undefined ? {} : { config }),
      ...(tableMetadata === undefined ? {} : { tableMetadata }),
      ...(schemaMetadata === undefined ? {} : { schemaMetadata }),
      fieldMetadata };
  } finally {
    await file.close?.();
  }
}

function validateLanceConfigUpdates(
  entries: readonly (readonly [string, string | null])[],
): void {
  for (const [key, value] of entries) {
    if (value === null) continue;
    if ((key === 'lance.zone_write_seeds.enabled' ||
        key === 'lance.zone_write_seeds.store_null_bitmap') &&
        value !== 'true' && value !== 'false') {
      throw new LanceError('INVALID_ARGUMENT', `${key} must be true or false`);
    }
    if (key === 'lance.zone_write_seeds.rows_per_zone') {
      const rowsPerZone = /^\d+$/u.test(value) ? BigInt(value) : 0n;
      if (rowsPerZone < 1n || rowsPerZone > 0xffff_ffffn) {
        throw new LanceError('INVALID_ARGUMENT', 'lance.zone_write_seeds.rows_per_zone must be between 1 and 4294967295');
      }
    }
    if (key === 'lance.zone_write_seeds.version') {
      if (value !== '0' && value !== '1') {
        throw new LanceError('INVALID_ARGUMENT', 'lance.zone_write_seeds.version must be 0 or 1');
      }
    }
  }
}

function normalizeStringMapUpdate(
  update: LanceStringMapUpdate | undefined,
  label: string,
): LanceStringMapUpdate | undefined {
  if (update === undefined) return undefined;
  if (update === null || typeof update !== 'object' || update.updates === null ||
      typeof update.updates !== 'object' || typeof update.updates[Symbol.iterator] !== 'function') {
    throw new LanceError('INVALID_ARGUMENT', `${label} updates must be a map`);
  }
  if (update.replace !== undefined && typeof update.replace !== 'boolean') {
    throw new LanceError('INVALID_ARGUMENT', `${label} replace must be a boolean`);
  }
  const entries: [string, string | null][] = [];
  for (const entry of update.updates) {
    if (!Array.isArray(entry) || entry.length !== 2) {
      throw new LanceError('INVALID_ARGUMENT', `${label} updates must contain key-value pairs`);
    }
    const [key, value] = entry as [unknown, unknown];
    if (typeof key !== 'string' || (value !== null && typeof value !== 'string')) {
      throw new LanceError('INVALID_ARGUMENT', `${label} updates must map strings to strings or null`);
    }
    entries.push([key, value]);
  }
  if (entries.length === 0 && update.replace !== true) return undefined;
  return { updates: new Map(entries), replace: update.replace === true };
}

function normalizeMetadataUpdates(
  updates: UpdateLanceDatasetMetadata,
): UpdateLanceDatasetMetadata {
  if (updates === null || typeof updates !== 'object') {
    throw new LanceError('INVALID_ARGUMENT', 'Lance metadata updates must be an object');
  }
  const config = normalizeStringMapUpdate(updates.config, 'Lance config');
  const tableMetadata = normalizeStringMapUpdate(updates.tableMetadata, 'Lance table metadata');
  const schemaMetadata = normalizeStringMapUpdate(updates.schemaMetadata, 'Lance schema metadata');
  let fieldMetadata: Map<number, LanceStringMapUpdate> | undefined;
  if (updates.fieldMetadata !== undefined) {
    if (updates.fieldMetadata === null || typeof updates.fieldMetadata !== 'object' ||
        typeof updates.fieldMetadata[Symbol.iterator] !== 'function') {
      throw new LanceError('INVALID_ARGUMENT', 'Lance field metadata updates must be a map');
    }
    fieldMetadata = new Map();
    for (const [fieldId, rawUpdate] of updates.fieldMetadata) {
      validateSchemaFieldId(fieldId);
      const update = normalizeStringMapUpdate(rawUpdate, `Metadata for field ${fieldId}`);
      if (update !== undefined) fieldMetadata.set(fieldId, update);
    }
    if (fieldMetadata.size === 0) fieldMetadata = undefined;
  }
  if (config !== undefined) validateLanceConfigUpdates([...config.updates]);
  return {
    ...(config === undefined ? {} : { config }),
    ...(tableMetadata === undefined ? {} : { tableMetadata }),
    ...(schemaMetadata === undefined ? {} : { schemaMetadata }),
    ...(fieldMetadata === undefined ? {} : { fieldMetadata }),
  };
}

function applyStringMapUpdate(
  previous: ReadonlyMap<string, string>,
  update: LanceStringMapUpdate | undefined,
): Map<string, string> {
  const result = update?.replace === true ? new Map<string, string>() : new Map(previous);
  if (update === undefined) return result;
  for (const [key, value] of update.updates) {
    if (value === null) result.delete(key);
    else result.set(key, value);
  }
  return result;
}

function applyBytesMapUpdate(
  previous: ReadonlyMap<string, Uint8Array>,
  update: LanceStringMapUpdate | undefined,
  encoder: TextEncoder,
): Map<string, Uint8Array> {
  const result = update?.replace === true ? new Map<string, Uint8Array>() : new Map(previous);
  if (update === undefined) return result;
  for (const [key, value] of update.updates) {
    if (value === null) result.delete(key);
    else result.set(key, encoder.encode(value));
  }
  return result;
}

async function assertMetadataUpdateCompatibleCommits(
  storage: LanceWritableStorage,
  fromVersion: bigint,
  toVersion: bigint,
  updates: UpdateLanceDatasetMetadata,
  openOptions: ReturnType<typeof datasetOpenOptions>,
): Promise<void> {
  let previous = await LanceDataset.open(storage, { ...openOptions, version: fromVersion });
  const compatibleOperations = new Set([100, 101, 103, 104, 105, 107, 108, 109, 111, 112, 113, 114, 115]);
  for (let version = fromVersion + 1n; version <= toVersion; version += 1n) {
    let committed: LanceDataset;
    try {
      committed = await LanceDataset.open(storage, { ...openOptions, version });
    } catch (error) {
      throw new LanceError('CONFLICT', `Config update cannot rebase across unreadable version ${version}`, { cause: error });
    }
    let operation: number | undefined;
    try {
      operation = await readTransactionOperation(storage, committed);
    } catch (error) {
      throw new LanceError('CONFLICT', `Config update cannot read the transaction for version ${version}`, { cause: error });
    }
    if (operation === 106) {
      const updatesTableMetadata = updates.tableMetadata !== undefined &&
        (updates.tableMetadata.replace === true || updates.tableMetadata.updates.size > 0);
      const updatesSchemaMetadata = updates.schemaMetadata !== undefined &&
        (updates.schemaMetadata.replace === true || updates.schemaMetadata.updates.size > 0);
      const updatesFieldMetadata = (updates.fieldMetadata?.size ?? 0) > 0;
      if (updatesTableMetadata || updatesSchemaMetadata || updatesFieldMetadata) {
        throw new LanceError('CONFLICT', `Metadata update cannot rebase across restore at version ${version}`);
      }
      previous = committed;
      continue;
    }
    const updatesSchemaMetadata = updates.schemaMetadata !== undefined &&
      (updates.schemaMetadata.replace === true || updates.schemaMetadata.updates.size > 0);
    const updatesFieldMetadata = [...(updates.fieldMetadata ?? [])].some(([, update]) =>
      update.replace === true || update.updates.size > 0);
    if ((operation === 105 || operation === 109) &&
        (updatesSchemaMetadata || updatesFieldMetadata)) {
      const operationName = operation === 105 ? 'merge' : 'project';
      throw new LanceError(
        'CONFLICT',
        `Schema or field metadata update cannot rebase across ${operationName} at version ${version}`,
      );
    }
    if (operation === 102) {
      throw new LanceError('CONFLICT', `Metadata update cannot automatically rebase across overwrite at version ${version}`);
    }
    if (operation === 110) {
      let mutation: CommittedUpdateConfigMutation;
      try {
        mutation = await readCommittedUpdateConfigMutation(storage, committed);
      } catch (error) {
        throw new LanceError('CONFLICT', `Metadata update cannot read changes for version ${version}`, { cause: error });
      }
      mutation = {
        ...mutation,
        config: mergeUpdateMapMutation(mutation.config, {
          keys: changedStringMapKeys(previous.manifest.config, committed.manifest.config), replace: false,
        }),
        tableMetadata: mergeUpdateMapMutation(mutation.tableMetadata, {
          keys: changedStringMapKeys(previous.manifest.tableMetadata, committed.manifest.tableMetadata), replace: false,
        }),
        schemaMetadata: mergeUpdateMapMutation(mutation.schemaMetadata, {
          keys: changedBytesMapKeys(previous.manifest.schemaMetadata, committed.manifest.schemaMetadata), replace: false,
        }),
      };
      const fieldMutations = new Map(mutation.fieldMetadata);
      const previousFields = new Map(previous.manifest.fields.map((field) => [field.id, field]));
      for (const field of committed.manifest.fields) {
        const oldField = previousFields.get(field.id);
        if (oldField === undefined) continue;
        const changedKeys = changedBytesMapKeys(oldField.metadata, field.metadata);
        if (changedKeys.size > 0) {
          fieldMutations.set(field.id, mergeUpdateMapMutation(fieldMutations.get(field.id), {
            keys: changedKeys,
            replace: false,
          }));
        }
      }
      mutation = { ...mutation, fieldMetadata: fieldMutations };
      const conflicts = updateMapMutationsConflict(updates.config, mutation.config) ||
        updateMapMutationsConflict(updates.tableMetadata, mutation.tableMetadata) ||
        updateMapMutationsConflict(updates.schemaMetadata, mutation.schemaMetadata) ||
        [...(updates.fieldMetadata ?? [])].some(([fieldId, update]) =>
          updateMapMutationsConflict(update, mutation.fieldMetadata.get(fieldId)));
      if (conflicts) {
        throw new LanceError('CONFLICT', `Metadata update conflicts with version ${version}`);
      }
    } else if (operation === undefined || !compatibleOperations.has(operation)) {
      throw new LanceError('CONFLICT', `Metadata update cannot automatically rebase across version ${version}`);
    }
    const availableFieldIds = new Set(committed.manifest.fields.map((field) => field.id));
    if ([...(updates.fieldMetadata ?? []).keys()].some((fieldId) => !availableFieldIds.has(fieldId))) {
      throw new LanceError('CONFLICT', `Metadata update targets a field removed by version ${version}`);
    }
    previous = committed;
  }
}

/** Apply table metadata changes as one metadata-only UpdateConfig transaction. */
export async function updateLanceDatasetMetadata(
  storage: LanceWritableStorage,
  updates: UpdateLanceDatasetMetadata,
  options: UpdateLanceDatasetMetadataOptions = {},
): Promise<LanceDataset> {
  validateExpectedVersion(options.expectedVersion);
  storage = storageForLanceBranch(storage, options.branch);
  const maxCommitRetries = options.maxCommitRetries ?? 8;
  if (!Number.isSafeInteger(maxCommitRetries) || maxCommitRetries < 0) {
    throw new LanceError('INVALID_ARGUMENT', 'Maximum metadata update retries must be a non-negative safe integer');
  }
  const normalizedUpdates = normalizeMetadataUpdates(updates);
  options.signal?.throwIfAborted();
  const openOptions = datasetOpenOptions(options);
  let current = await openWritableLanceDataset(storage, openOptions);
  requireExpectedVersion(options.expectedVersion, current);
  let retries = 0;
  while (true) {
    options.signal?.throwIfAborted();
    const fieldUpdates = normalizedUpdates.fieldMetadata ?? new Map<number, LanceStringMapUpdate>();
    const availableFieldIds = new Set(current.manifest.fields.map((field) => field.id));
    for (const fieldId of fieldUpdates.keys()) {
      if (!availableFieldIds.has(fieldId)) {
        throw new LanceError(
          retries === 0 ? 'INVALID_ARGUMENT' : 'CONFLICT',
          `Lance dataset has no field id ${fieldId} for metadata update`,
        );
      }
    }
    const config = applyStringMapUpdate(current.manifest.config, normalizedUpdates.config);
    const tableMetadata = applyStringMapUpdate(current.manifest.tableMetadata, normalizedUpdates.tableMetadata);
    const encoder = new TextEncoder();
    const schemaMetadata = applyBytesMapUpdate(current.manifest.schemaMetadata, normalizedUpdates.schemaMetadata, encoder);
    const managedBlobsFlag = managedBlobSchemaEnabled(schemaMetadata) ? 1n << 14n : 0n;
    if (managedBlobsFlag !== 0n && normalizedUpdates.schemaMetadata !== undefined) {
      assertSchemaFileVersion(
        { fields: current.manifest.fields, metadata: schemaMetadata },
        appendFileVersion(current.manifest.dataFormat?.version, undefined),
      );
    }
    let fieldMetadataChanged = false;
    const fields = current.manifest.fields.map((field): LanceFieldDescriptor => {
      const update = fieldUpdates.get(field.id);
      if (update === undefined) return field;
      const metadata = applyBytesMapUpdate(field.metadata, update, encoder);
      if (changedBytesMapKeys(field.metadata, metadata).size === 0) return field;
      fieldMetadataChanged = true;
      const updatedField: LanceFieldDescriptor = { ...field, metadata };
      copyEncodedLanceFieldDescriptorFields(updatedField, field);
      return updatedField;
    });
    const configChanged = changedStringMapKeys(current.manifest.config, config).size > 0;
    const tableMetadataChanged = changedStringMapKeys(current.manifest.tableMetadata, tableMetadata).size > 0;
    const schemaMetadataChanged = changedBytesMapKeys(current.manifest.schemaMetadata, schemaMetadata).size > 0;
    const zoneWriteSeedsFlag = 1n << 16n;
    const explicitlyEnablesZoneWriteSeeds = normalizedUpdates.config?.updates.get('lance.zone_write_seeds.version') === '1';
    const zoneWriteSeedsFlagNeeded = explicitlyEnablesZoneWriteSeeds &&
      ((current.manifest.readerFeatureFlags & zoneWriteSeedsFlag) === 0n ||
        (current.manifest.writerFeatureFlags & zoneWriteSeedsFlag) === 0n);
    if (!configChanged && !tableMetadataChanged && !schemaMetadataChanged && !fieldMetadataChanged &&
        !zoneWriteSeedsFlagNeeded) return current;
    if (current.version >= 0xffff_ffff_ffff_ffffn) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Lance dataset version space is exhausted');
    }

    const transactionUuid = uuidV4().text;
    const transactionFile = current.version + '-' + transactionUuid + '.txn';
    const transaction = encodeUpdateConfigTransaction(current.version, transactionUuid, normalizedUpdates);
    if (!await writeVerifiedLanceFile(storage, '_transactions/' + transactionFile, transaction)) {
      throw new LanceError('IO_FAILURE', 'Generated Lance transaction path already exists');
    }
    const nextVersion = current.version + 1n;
    const tableConfigFlag = 1n << 3n;
    const hasConfig = config.size > 0;
    const manifest: LanceManifest = {
      ...current.manifest,
      version: nextVersion,
      config,
      tableMetadata,
      schemaMetadata,
      fields,
      readerFeatureFlags: explicitlyEnablesZoneWriteSeeds
        ? current.manifest.readerFeatureFlags | zoneWriteSeedsFlag | managedBlobsFlag
        : current.manifest.readerFeatureFlags | managedBlobsFlag,
      writerFeatureFlags: hasConfig
        ? current.manifest.writerFeatureFlags | tableConfigFlag | managedBlobsFlag |
          (explicitlyEnablesZoneWriteSeeds ? zoneWriteSeedsFlag : 0n)
        : (current.manifest.writerFeatureFlags & ~tableConfigFlag) | managedBlobsFlag |
          (explicitlyEnablesZoneWriteSeeds ? zoneWriteSeedsFlag : 0n),
      ...(current.manifest.fragmentTreePresent ? { fragments: [] } : {}),
      transactionFile,
      transactionSectionPosition: 0n,
    };
    const indexSection = await readIndexSectionBytes(storage, current, options.signal);
    const manifestBytes = writeLanceManifestFile(manifest, {
      transactionFile,
      inlineTransaction: transaction,
      preserveExistingManifest: current.manifest,
      replaceConfig: normalizedUpdates.config !== undefined,
      replaceTableMetadata: normalizedUpdates.tableMetadata !== undefined,
      replaceSchemaMetadata: normalizedUpdates.schemaMetadata !== undefined,
      replaceSchema: fieldMetadataChanged,
      ...(indexSection === undefined ? {} : { indexSection }),
    });
    const naming = parseLanceExternalManifestPath(current.manifestPath)?.naming ?? 'inverted';
    if (await publishLanceManifest(storage, nextVersion, naming, manifestBytes, options)) {
      return openPublishedLanceDataset(storage, openOptions, nextVersion);
    }

    const latest = await openWritableLanceDataset(storage, openOptions);
    if (latest.version <= current.version) {
      throw new LanceError('CONFLICT', 'The next Lance manifest version already exists');
    }
    requireUnchangedVersion(options.expectedVersion);
    if (retries >= maxCommitRetries) {
      throw new LanceError('CONFLICT', 'Metadata update could not commit within the configured retry limit');
    }
    await assertMetadataUpdateCompatibleCommits(
      storage,
      current.version,
      latest.version,
      normalizedUpdates,
      openOptions,
    );
    current = latest;
    retries += 1;
  }
}

/** Apply table config changes as a metadata-only UpdateConfig transaction. */
export async function updateLanceDatasetConfig(
  storage: LanceWritableStorage,
  updates: ReadonlyMap<string, string | null>,
  options: UpdateLanceDatasetConfigOptions = {},
): Promise<LanceDataset> {
  return updateLanceDatasetMetadata(storage, {
    config: { updates, replace: options.replace ?? false },
  }, options);
}

/** Rename a Lance field while keeping its stable field ID. */
export async function renameLanceField(
  storage: LanceWritableStorage,
  fieldId: number,
  name: string,
  options: ProjectLanceSchemaOptions = {},
): Promise<LanceDataset> {
  return projectLanceSchema(storage, { renames: [{ fieldId, name }] }, options);
}

/** Drop a Lance field and its nested descendants. */
export async function dropLanceField(
  storage: LanceWritableStorage,
  fieldId: number,
  options: ProjectLanceSchemaOptions = {},
): Promise<LanceDataset> {
  return projectLanceSchema(storage, { dropFieldIds: [fieldId] }, options);
}

/** Add Arrow fields to a Lance table, optionally backfilling physical rows per fragment. */
export async function addLanceColumns(
  storage: LanceWritableStorage,
  schema: Table['schema'] | RecordBatch['schema'],
  options: AddLanceColumnsOptions = {},
): Promise<LanceDataset> {
  storage = storageForLanceBranch(storage, options.branch);
  const maxCommitRetries = options.maxCommitRetries ?? 8;
  if (!Number.isSafeInteger(maxCommitRetries) || maxCommitRetries < 0) {
    throw new LanceError('INVALID_ARGUMENT', 'Maximum column merge retries must be a non-negative safe integer');
  }
  if (options.backfills !== undefined && !Array.isArray(options.backfills)) {
    throw new LanceError('INVALID_ARGUMENT', 'Column backfills must be an array');
  }
  options.signal?.throwIfAborted();
  const openOptions = datasetOpenOptions(options);
  let current = await openWritableLanceDataset(storage, openOptions);
  const converted = convertArrowSchema(schema);
  if (converted.schema.fields.some((field) =>
    (field.kind === 'repeated' && field.logicalType === 'map') || isPackedStructField(field) ||
    field.logicalType.startsWith('fixed_size_list:fixed_size_list:') ||
    lanceLogicalTypeUsesDecimal32Or64(field.logicalType))) {
    const mapFileVersion = appendFileVersion(current.manifest.dataFormat?.version, options.fileVersion);
    assertSchemaFileVersion(converted.schema, mapFileVersion);
  }
  if (converted.schema.fields.length === 0) return current;
  const backfills = new Map<bigint, WritableArrowTable>();
  for (const backfill of options.backfills ?? []) {
    if (typeof backfill.fragmentId !== 'bigint' || backfill.fragmentId < 0n) {
      throw new LanceError('INVALID_ARGUMENT', 'Backfill fragment ids must be non-negative bigint values');
    }
    if (backfills.has(backfill.fragmentId)) {
      throw new LanceError('INVALID_ARGUMENT', `Fragment ${backfill.fragmentId} has more than one column backfill`);
    }
    const rows = readArrowTable(backfill.rows);
    assertAddedArrowSchemaMatches(rows.schema, converted.schema);
    backfills.set(backfill.fragmentId, rows);
  }

  const initialFragments = new Map(current.manifest.fragments.map((fragment) => [fragment.id, fragment]));
  for (const [fragmentId, rows] of backfills) {
    const fragment = initialFragments.get(fragmentId);
    if (fragment === undefined) {
      throw new LanceError('INVALID_ARGUMENT', `Lance dataset has no fragment id ${fragmentId}`);
    }
    if (BigInt(rows.numRows) !== fragment.physicalRows) {
      throw new LanceError('INVALID_ARGUMENT', `Backfill row count does not match fragment ${fragmentId}`);
    }
  }

  const requiredFields = converted.schema.fields.filter(
    (field) => field.parentId === -1 && !field.nullable,
  );
  if (requiredFields.some((field) => field.logicalType === 'null')) {
    throw new LanceError('INVALID_ARGUMENT', 'A non-nullable Arrow null field cannot be added to a Lance table');
  }
  if (requiredFields.length > 0) {
    for (const fragment of current.manifest.fragments) {
      if (!backfills.has(fragment.id)) {
        throw new LanceError('INVALID_ARGUMENT', `Required columns need a backfill for fragment ${fragment.id}`);
      }
    }
  }

  validateAddedFieldNames(current, converted.schema);
  const preservesNullability = converted.schema.fields
    .filter((field) => field.parentId === -1)
    .every((field) => field.nullable);
  const hasBackfillFiles = backfills.size > 0;
  let retries = 0;
  while (true) {
    options.signal?.throwIfAborted();
    if (current.version >= 0xffff_ffff_ffff_ffffn) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Lance dataset version space is exhausted');
    }
    try {
      validateAddedFieldNames(current, converted.schema);
    } catch (error) {
      if (retries > 0) {
        throw new LanceError('CONFLICT', 'An added field name was claimed by a concurrent column merge', { cause: error });
      }
      throw error;
    }

    for (const [fragmentId, rows] of backfills) {
      const original = initialFragments.get(fragmentId)!;
      const latest = current.manifest.fragments.find((fragment) => fragment.id === fragmentId);
      if (latest === undefined || latest.physicalRows !== original.physicalRows ||
          BigInt(rows.numRows) !== latest.physicalRows) {
        throw new LanceError('CONFLICT', `Backfill row offsets for fragment ${fragmentId} changed during column merge`);
      }
    }
    if (requiredFields.length > 0) {
      for (const fragment of current.manifest.fragments) {
        if (!backfills.has(fragment.id)) {
          throw new LanceError('CONFLICT', `Required columns need a backfill for concurrent fragment ${fragment.id}`);
        }
      }
    }

    const previousMaximum = maxAllocatedFieldId(current);
    if (converted.schema.fields.length > 0x7fff_ffff - previousMaximum) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Lance field ID space is exhausted');
    }
    const assignedSchema = allocateSchemaFieldIds(converted.schema, previousMaximum + 1);
    const assignedFieldIds = new Map(converted.schema.fields.map((field, index) => [
      field.id,
      assignedSchema.fields[index]!.id,
    ]));
    const fields = [...current.manifest.fields, ...assignedSchema.fields];
    const schemaMetadata = new Map(current.manifest.schemaMetadata);
    for (const [key, value] of assignedSchema.metadata) schemaMetadata.set(key, value);
    const addedColumnsFileSchema: LanceSchemaDescriptor = {
      fields: assignedSchema.fields,
      metadata: schemaMetadata,
    };
    const nonReusableFieldIdFlag = 1n << 15n;
    const newMaxAllocatedFieldId = previousMaximum + assignedSchema.fields.length;
    const fileVersion = hasBackfillFiles
      ? appendFileVersion(current.manifest.dataFormat?.version, options.fileVersion)
      : undefined;

    const updatedFragments: {
      readonly fragment: LanceManifestFragment;
      readonly preserveFrom: LanceManifestFragment;
      readonly appendedFiles: readonly LanceManifestDataFile[];
    }[] = [];
    for (const fragment of current.manifest.fragments) {
      options.signal?.throwIfAborted();
      const rows = backfills.get(fragment.id);
      const appendedFiles: LanceManifestDataFile[] = [];
      let updated = fragment;
      if (rows !== undefined) {
        const columns = rows.columns.map((column) => {
          const fieldId = assignedFieldIds.get(column.fieldId);
          if (fieldId === undefined) {
            throw new LanceError('INTERNAL_ERROR', 'Backfill column could not be matched to its assigned field ID');
          }
          return { fieldId, values: column.values };
        });
        const dataUuid = uuidV4();
        const dataPath = lanceDataFileName(dataUuid.bytes);
        const writeResult = await writePrimitiveLanceFileIfAbsent(
          storage,
          `data/${dataPath}`,
          writeDatasetDataFile(
            current,
            addedColumnsFileSchema,
            columns,
            fileVersion!,
            options.compressionEncoders,
          ),
        );
        if (!writeResult.created) {
          throw new LanceError('IO_FAILURE', 'Generated Lance data file path already exists');
        }
        const dataFile = dataFileMetadata(
          writeResult.fileSizeBytes,
          addedColumnsFileSchema,
          dataPath,
          fileVersion!,
          undefined,
          undefined,
        );
        appendedFiles.push(dataFile);
        updated = { ...fragment, files: [...fragment.files, dataFile] };
      }
      updatedFragments.push({ fragment: updated, preserveFrom: fragment, appendedFiles });
    }

    const transactionUuid = uuidV4().text;
    const transactionFile = current.version + '-' + transactionUuid + '.txn';
    const transaction = encodeMergeTransaction(
      current.version,
      transactionUuid,
      updatedFragments,
      fields,
      schemaMetadata,
      preservesNullability,
    );
    if (!await writeVerifiedLanceFile(storage, '_transactions/' + transactionFile, transaction)) {
      throw new LanceError('IO_FAILURE', 'Generated Lance transaction path already exists');
    }
    const fragmentsById = new Map(updatedFragments.map((update) => [update.fragment.id, update.fragment]));
    const nextVersion = current.version + 1n;
    const nextFragments = current.manifest.fragments.map((fragment) => fragmentsById.get(fragment.id) ?? fragment);
    const fragmentTree = current.manifest.fragmentTreePresent
      ? await updateFragmentTreeStateForCommit(
        storage,
        current.manifest.fragmentTree!,
        current.manifest.fragments,
        nextFragments,
        options.signal,
      )
      : undefined;
    const manifest: LanceManifest = {
      ...current.manifest,
      version: nextVersion,
      fields,
      schemaMetadata,
      readerFeatureFlags: converted.schema.fields.some((field) =>
        lanceLogicalTypeUsesDecimal32Or64(field.logicalType))
        ? current.manifest.readerFeatureFlags | (1n << 23n)
        : current.manifest.readerFeatureFlags,
      writerFeatureFlags: current.manifest.writerFeatureFlags | nonReusableFieldIdFlag |
        (converted.schema.fields.some((field) => lanceLogicalTypeUsesDecimal32Or64(field.logicalType))
          ? 1n << 23n
          : 0n),
      fragments: fragmentTree === undefined ? nextFragments : [],
      ...(fragmentTree === undefined ? {} : { fragmentTree }),
      maxAllocatedFieldId: newMaxAllocatedFieldId,
      transactionFile,
      transactionSectionPosition: 0n,
    };
    const indexSection = await readIndexSectionBytes(storage, current, options.signal);
    const manifestBytes = writeLanceManifestFile(manifest, {
      transactionFile,
      inlineTransaction: transaction,
      preserveExistingManifest: current.manifest,
      replaceSchema: true,
      replaceSchemaMetadata: true,
      replaceMaxAllocatedFieldId: true,
      ...(fragmentTree === undefined ? { updatedFragments } : {}),
      ...(indexSection === undefined ? {} : { indexSection }),
    });
    const naming = parseLanceExternalManifestPath(current.manifestPath)?.naming ?? 'inverted';
    if (await publishLanceManifest(storage, nextVersion, naming, manifestBytes, options)) {
      return openPublishedLanceDataset(storage, openOptions, nextVersion);
    }

    const latest = await openWritableLanceDataset(storage, openOptions);
    if (latest.version <= current.version) {
      throw new LanceError('CONFLICT', 'The next Lance manifest version already exists');
    }
    if (retries >= maxCommitRetries) {
      throw new LanceError('CONFLICT', 'Column merge could not commit within the configured retry limit');
    }
    await assertMergeCompatibleCommits(storage, current.version, latest.version, openOptions);
    current = latest;
    retries += 1;
  }
}

/** Replace selected base columns in place while preserving fragment row offsets. */
export async function replaceLanceColumns(
  storage: LanceWritableStorage,
  selections: readonly ReplaceLanceColumnsSelection[],
  options: ReplaceLanceColumnsOptions = {},
): Promise<LanceDataset> {
  const maxCommitRetries = rewriteCommitRetries(options.maxCommitRetries);
  storage = storageForLanceBranch(storage, options.branch);
  if (!Array.isArray(selections)) {
    throw new LanceError('INVALID_ARGUMENT', 'Column replacements must be an array');
  }
  if (options.dataChange !== undefined && typeof options.dataChange !== 'boolean') {
    throw new LanceError('INVALID_ARGUMENT', 'The dataChange option must be a boolean');
  }
  options.signal?.throwIfAborted();
  const openOptions = datasetOpenOptions(options);
  let current = await openWritableLanceDataset(storage, openOptions);
  const originalManifest = current.manifest;
  const dataChange = options.dataChange ?? true;
  if (selections.length === 0) return current;

  const fieldIdsByFragment = new Map<bigint, Set<number>>();
  const prepared: {
    readonly fragment: LanceManifestFragment;
    readonly selectedSchema: LanceSchemaDescriptor;
    readonly physicalSchema: LanceSchemaDescriptor;
    readonly fieldIds: ReadonlySet<number>;
    readonly dataFileInput: WritePrimitiveLanceFileInput;
    readonly blobPayloads: PreparedBlobWriteTable;
  }[] = [];
  const version = appendFileVersion(current.manifest.dataFormat?.version, options.fileVersion);
  for (const selection of selections) {
    if (selection === null || typeof selection !== 'object') {
      throw new LanceError('INVALID_ARGUMENT', 'Each column replacement must name a fragment and Arrow rows');
    }
    if (typeof selection.fragmentId !== 'bigint' || selection.fragmentId < 0n) {
      throw new LanceError('INVALID_ARGUMENT', 'Replacement fragment ids must be non-negative bigint values');
    }
    const fragment = current.manifest.fragments.find((candidate) => candidate.id === selection.fragmentId);
    if (fragment === undefined) {
      throw new LanceError('INVALID_ARGUMENT', `Lance dataset has no fragment id ${selection.fragmentId}`);
    }
    const arrowTable = readArrowTable(selection.rows);
    if (BigInt(arrowTable.numRows) !== fragment.physicalRows) {
      throw new LanceError(
        'INVALID_ARGUMENT',
        `Replacement row count does not match fragment ${selection.fragmentId} physical rows`,
      );
    }
    const selected = selectedLanceSchema(arrowTable.schema, current);
    let fragmentFields = fieldIdsByFragment.get(selection.fragmentId);
    if (fragmentFields === undefined) fieldIdsByFragment.set(selection.fragmentId, (fragmentFields = new Set()));
    for (const fieldId of selected.fieldIds) {
      if (fragmentFields.has(fieldId)) {
        throw new LanceError(
          'INVALID_ARGUMENT',
          `Field ${fieldId} is replaced more than once in fragment ${selection.fragmentId}`,
        );
      }
      fragmentFields.add(fieldId);
    }
    for (const column of arrowTable.columns) {
      const fieldId = selected.rootFieldIds.get(column.fieldId);
      if (fieldId === undefined) {
        throw new LanceError('INVALID_ARGUMENT', 'Replacement Arrow schema has an unmapped top-level field');
      }
      const field = current.manifest.fields.find((candidate) => candidate.id === fieldId);
      if (field !== undefined && !field.nullable && column.values.some((value) => value === null)) {
        throw new LanceError('INVALID_ARGUMENT', `Non-nullable Lance field ${field.name} cannot contain null values`);
      }
      const requiredListItem = selected.schema.fields.find((candidate) =>
        candidate.parentId === fieldId && !candidate.nullable);
      if (field?.kind === 'repeated' && requiredListItem !== undefined &&
          column.values.some((value) => Array.isArray(value) && value.some((item) => item === null))) {
        throw new LanceError(
          'INVALID_ARGUMENT',
          `Non-nullable Lance list items in field ${field.name} cannot contain null values`,
        );
      }
    }
    if (arrowTable.numRows === 0) continue;
    const mappedColumns = arrowTable.columns.map((column) => {
      const fieldId = selected.rootFieldIds.get(column.fieldId);
      if (fieldId === undefined) {
        throw new LanceError('INVALID_ARGUMENT', 'Replacement Arrow schema has an unmapped top-level field');
      }
      return { fieldId, values: column.values };
    });
    const mappedArrowTable: WritableArrowTable = {
      ...arrowTable,
      schema: selected.schema,
      columns: mappedColumns,
    };
    const blobPayloads = await prepareBlobWriteTable(
      storage,
      mappedArrowTable,
      options,
      current.manifest.basePaths,
    );
    assertSchemaFileVersion(blobPayloads.schema, version);
    const dataFileInput = writeDatasetDataFile(
      current,
      blobPayloads.schema,
      blobPayloads.columns,
      version,
      options.compressionEncoders,
    );
    prepared.push({
      fragment,
      selectedSchema: selected.schema,
      physicalSchema: blobPayloads.schema,
      fieldIds: selected.fieldIds,
      dataFileInput,
      blobPayloads,
    });
  }
  if (prepared.length === 0) return current;
  if (current.version >= 0xffff_ffff_ffff_ffffn) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Lance dataset version space is exhausted');
  }

  const schemaFieldIds = new Set(current.manifest.fields.map((field) => field.id));
  const requiredRootFieldIds = current.manifest.fields
    .filter((field) => field.parentId === -1 && !field.nullable)
    .map((field) => field.id);
  const replacements: { readonly fragmentId: bigint; readonly file: LanceManifestDataFile }[] = [];
  const fragmentStates = new Map<bigint, {
    readonly preserveFrom: LanceManifestFragment;
    entries: { readonly file: LanceManifestDataFile; readonly originalIndex?: number }[];
    readonly replacedFieldIds: Set<number>;
  }>();
  const plannedFragments: {
    readonly fragment: LanceManifestFragment;
    readonly preserveFrom: LanceManifestFragment;
    readonly appendedFiles: readonly LanceManifestDataFile[];
    readonly updatedFiles: readonly {
      readonly index: number;
      readonly file: LanceManifestDataFile;
      readonly preserveFrom: LanceManifestDataFile;
    }[];
    readonly removedFiles: readonly { readonly index: number }[];
    readonly replaceOverlays: boolean;
  }[] = [];

  const stagedPaths: string[] = [];
  let mayBePublished = false;
  try {
    for (const item of prepared) {
      options.signal?.throwIfAborted();
      const dataUuid = uuidV4();
      const dataPath = lanceDataFileName(dataUuid.bytes);
      const writeResult = await writePrimitiveLanceFileIfAbsent(
        storage,
        `data/${dataPath}`,
        item.dataFileInput,
      );
      if (!writeResult.created) {
        throw new LanceError('IO_FAILURE', 'Generated Lance data file path already exists');
      }
      stagedPaths.push(`data/${dataPath}`);
      for (const path of await writePreparedBlobPayloads(storage, dataPath, item.blobPayloads)) stagedPaths.push(path);
      const newFile = dataFileMetadata(
        writeResult.fileSizeBytes,
        item.selectedSchema,
        dataPath,
        version,
        item.physicalSchema,
        undefined,
      );
      let state = fragmentStates.get(item.fragment.id);
      if (state === undefined) {
        state = {
          preserveFrom: item.fragment,
          entries: item.fragment.files.map((file, index) => ({ file, originalIndex: index })),
          replacedFieldIds: new Set(),
        };
        fragmentStates.set(item.fragment.id, state);
      }
      const workingFragment: LanceManifestFragment = {
        ...state.preserveFrom,
        files: state.entries.map((entry) => entry.file),
      };
      const plan = planFragmentDataReplacement(workingFragment, newFile, schemaFieldIds);
      const updatedByIndex = new Map(plan.updatedFiles.map((update) => [update.index, update.file]));
      const removedIndexes = new Set(plan.removedFiles.map((file) => file.index));
      const entries = state.entries.flatMap((entry, index) => {
        if (removedIndexes.has(index)) return [];
        return [{ file: updatedByIndex.get(index) ?? entry.file, ...(entry.originalIndex === undefined ? {} : { originalIndex: entry.originalIndex }) }];
      });
      for (const file of plan.appendedFiles) entries.push({ file });
      state.entries = entries;
      for (const fieldId of item.fieldIds) state.replacedFieldIds.add(fieldId);
      replacements.push({ fragmentId: item.fragment.id, file: newFile });
    }

    for (const state of fragmentStates.values()) {
      const finalFiles = state.entries.map((entry) => entry.file);
      for (const requiredFieldId of requiredRootFieldIds) {
        if (!finalFiles.some((file) => file.fieldIds.includes(requiredFieldId))) {
          throw new LanceError(
            'INVALID_ARGUMENT',
            `Replacement would leave required field ${requiredFieldId} without data in fragment ${state.preserveFrom.id}`,
          );
        }
      }
      let overlays = state.preserveFrom.overlays;
      let overlaysChanged = false;
      if (dataChange && overlays.length > 0) {
        const rewrittenOverlays: Uint8Array[] = [];
        for (const overlay of overlays) {
          const rewritten = rewriteOverlayFieldIds(
            overlay,
            state.replacedFieldIds,
            schemaFieldIds,
            current.version,
          );
          overlaysChanged ||= rewritten.changed;
          if (rewritten.overlay !== undefined) rewrittenOverlays.push(rewritten.overlay);
        }
        if (overlaysChanged) overlays = rewrittenOverlays;
      }
      const originalIndexes = new Set(state.entries
        .flatMap((entry) => entry.originalIndex === undefined ? [] : [entry.originalIndex]));
      const updatedFiles = state.entries.flatMap((entry) => {
        if (entry.originalIndex === undefined) return [];
        const preserveFrom = state.preserveFrom.files[entry.originalIndex];
        if (preserveFrom === undefined || preserveFrom === entry.file) return [];
        return [{ index: entry.originalIndex, file: entry.file, preserveFrom }];
      });
      const removedFiles = state.preserveFrom.files.flatMap((_, index) =>
        originalIndexes.has(index) ? [] : [{ index }]);
      const appendedFiles = state.entries.flatMap((entry) =>
        entry.originalIndex === undefined ? [entry.file] : []);
      const fragment: LanceManifestFragment = {
        ...state.preserveFrom,
        files: finalFiles,
        ...(overlaysChanged ? { overlays } : {}),
      };
      plannedFragments.push({
        fragment,
        preserveFrom: state.preserveFrom,
        appendedFiles,
        updatedFiles,
        removedFiles,
        replaceOverlays: overlaysChanged,
      });
    }

    let retries = 0;
    while (true) {
      const replacedFieldIds = new Set(replacements.flatMap((replacement) => replacement.file.fieldIds));
      const replacedFragmentIds = new Set(replacements.map((replacement) => replacement.fragmentId));
      const nextVersion = current.version + 1n;
      const stableRowIds =
        ((current.manifest.readerFeatureFlags | current.manifest.writerFeatureFlags) & (1n << 1n)) !== 0n;
      const committedFragments = dataChange && stableRowIds
        ? plannedFragments.map((update) => ({
          ...update,
          fragment: {
            ...update.fragment,
            lastUpdatedAtVersionSequence: {
              kind: 'inline' as const,
              bytes: writeLanceRowDatasetVersionRunSequence(update.fragment.physicalRows, nextVersion),
            },
          },
        }))
        : plannedFragments;
      const transactionUuid = uuidV4().text;
      const transactionFile = current.version + '-' + transactionUuid + '.txn';
      const transaction = encodeDataReplacementTransaction(
        current.version,
        transactionUuid,
        replacements,
        dataChange,
      );
      if (!await writeVerifiedLanceFile(storage, '_transactions/' + transactionFile, transaction)) {
        throw new LanceError('IO_FAILURE', 'Generated Lance transaction path already exists');
      }
      const transactionPath = '_transactions/' + transactionFile;
      stagedPaths.push(transactionPath);

      const updatedById = new Map(committedFragments.map((update) => [update.fragment.id, update.fragment]));
      const nextFragments = current.manifest.fragments.map((fragment) => updatedById.get(fragment.id) ?? fragment);
      const fragmentTree = current.manifest.fragmentTreePresent
        ? await updateFragmentTreeStateForCommit(
          storage,
          current.manifest.fragmentTree!,
          current.manifest.fragments,
          nextFragments,
          options.signal,
        )
        : undefined;
      const storedIndexSection = await readIndexSectionBytes(storage, current, options.signal);
      const indexSection = dataChange
        ? pruneIndexCoverage(storedIndexSection, current, replacedFieldIds, replacedFragmentIds)
        : storedIndexSection;
      const aliasFlag = 1n << 20n;
      const hasLocalIndexAliases = indexSection !== undefined &&
        parseLanceIndexSection(indexSection.subarray(4)).indices.some((metadata) =>
          metadata.localFragmentAliases.size > 0);
      const manifest: LanceManifest = {
        ...current.manifest,
        version: nextVersion,
        readerFeatureFlags: hasLocalIndexAliases
          ? current.manifest.readerFeatureFlags | aliasFlag
          : current.manifest.readerFeatureFlags & ~aliasFlag,
        writerFeatureFlags: hasLocalIndexAliases
          ? current.manifest.writerFeatureFlags | aliasFlag
          : current.manifest.writerFeatureFlags & ~aliasFlag,
        fragments: fragmentTree === undefined ? nextFragments : [],
        ...(fragmentTree === undefined ? {} : { fragmentTree }),
        transactionFile,
        transactionSectionPosition: 0n,
      };
      const manifestBytes = writeLanceManifestFile(manifest, {
        transactionFile,
        inlineTransaction: transaction,
        preserveExistingManifest: current.manifest,
        ...(current.manifest.fragmentTreePresent ? {} : { updatedFragments: committedFragments }),
        ...(indexSection === undefined ? {} : { indexSection }),
      });
      const naming = parseLanceExternalManifestPath(current.manifestPath)?.naming ?? 'inverted';
      options.signal?.throwIfAborted();
      mayBePublished = true;
      if (await publishLanceManifest(storage, nextVersion, naming, manifestBytes, options)) {
        return openPublishedLanceDataset(storage, openOptions, nextVersion);
      }
      mayBePublished = false;
      await discardUnreferencedLanceFiles(storage, [transactionPath]);
      stagedPaths.pop();
      const latest = await openWritableLanceDataset(storage, openOptions);
      if (latest.version <= current.version) throw new LanceError('CONFLICT', 'The next Lance manifest version already exists');
      if (retries >= maxCommitRetries) throw new LanceError('CONFLICT', 'Column replacement exceeded the configured retry limit');
      await assertRewriteCompatibleCommits(storage, current.version, latest.version, openOptions);
      assertRewriteSourcesUnchanged(originalManifest, latest.manifest, prepared.map((item) => item.fragment));
      current = latest;
      retries += 1;
    }
  } finally {
    if (!mayBePublished) await discardUnreferencedLanceFiles(storage, stagedPaths);
  }
}

/** Append an Arrow table as a new fragment and publish an atomic manifest version. */
export async function appendLanceDataset(
  storage: LanceWritableStorage,
  input: Table | RecordBatch,
  options: AppendLanceDatasetOptions = {},
): Promise<LanceDataset> {
  validateExpectedVersion(options.expectedVersion);
  storage = storageForLanceBranch(storage, options.branch);
  const maxCommitRetries = options.maxCommitRetries ?? 32;
  if (!Number.isSafeInteger(maxCommitRetries) || maxCommitRetries < 0) {
    throw new LanceError('INVALID_ARGUMENT', 'Maximum append retries must be a non-negative safe integer');
  }
  const arrowTable = readArrowTable(input);
  const openOptions = datasetOpenOptions(options);
  let current = await openWritableLanceDataset(storage, openOptions);
  const originalManifest = current.manifest;
  requireExpectedVersion(options.expectedVersion, current);
  assertArrowSchemaCompatibleForAppend(arrowTable.schema, current);
  if (arrowTable.numRows === 0) return current;

  const version = appendFileVersion(current.manifest.dataFormat?.version, options.fileVersion);
  const currentRoots = current.manifest.fields.filter((field) => field.parentId === -1);
  if (currentRoots.length !== arrowTable.columns.length) {
    throw new LanceError('INVALID_ARGUMENT', 'Arrow schema must exactly match the Lance dataset schema');
  }
  const lanceSchema = {
    fields: current.manifest.fields,
    metadata: current.manifest.schemaMetadata,
  };
  assertSchemaFileVersion(lanceSchema, version);
  const aligned = alignArrowTableForAppend(arrowTable, current);
  const prepared = await prepareBlobWriteTable(storage, aligned, options, current.manifest.basePaths);
  const dataUuid = uuidV4();
  const dataPath = lanceDataFileName(dataUuid.bytes);
  const writeResult = await writePrimitiveLanceFileIfAbsent(
    storage,
    `data/${dataPath}`,
    writeDatasetDataFile(current, prepared.schema, prepared.columns, version, options.compressionEncoders),
  );
  if (!writeResult.created) {
    throw new LanceError('IO_FAILURE', 'Generated Lance data file path already exists');
  }
  const stagedPaths = [`data/${dataPath}`];
  let mayBePublished = false;
  try {
    for (const path of await writePreparedBlobPayloads(storage, dataPath, prepared)) stagedPaths.push(path);
    const dataFile = dataFileMetadata(
      writeResult.fileSizeBytes,
      lanceSchema,
      dataPath,
      version,
      prepared.schema,
      undefined,
    );
    let retries = 0;
    const stableRowIds = (current.manifest.readerFeatureFlags & (1n << 1n)) !== 0n;

    while (true) {
      assertArrowSchemaCompatibleForAppend(arrowTable.schema, current);
      const fragmentId = nextFragmentId(current);
      if (current.version >= MAX_ROW_ID) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Lance dataset version space is exhausted');
      }
      const nextVersion = current.version + 1n;
      const initialFragment: LanceManifestFragment = {
        id: BigInt(fragmentId),
        files: [dataFile],
        physicalRows: BigInt(arrowTable.numRows),
        overlays: [],
        metadata: new Map(),
      };
      const firstRowId = current.manifest.nextRowId ?? 0n;
      const nextRowId = firstRowId + initialFragment.physicalRows;
      if (stableRowIds && nextRowId > MAX_ROW_ID) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Stable Lance row ID space is exhausted');
      }
      const fragment = stableRowIds
        ? assignNewRowLineage(initialFragment, firstRowId, nextVersion)
        : initialFragment;
      const transactionUuid = uuidV4().text;
      const transactionFile = `${current.version}-${transactionUuid}.txn`;
      const transaction = encodeAppendTransaction(current.version, transactionUuid, fragment);
      if (!await writeVerifiedLanceFile(storage, `_transactions/${transactionFile}`, transaction)) {
        throw new LanceError('IO_FAILURE', 'Generated Lance transaction path already exists');
      }
      const transactionPath = `_transactions/${transactionFile}`;
      stagedPaths.push(transactionPath);
      const fragmentTree = current.manifest.fragmentTreePresent
        ? await updateFragmentTreeStateForCommit(
          storage,
          current.manifest.fragmentTree!,
          current.manifest.fragments,
          [...current.manifest.fragments, fragment],
        )
        : undefined;
      const manifest: LanceManifest = {
        ...current.manifest,
        version: nextVersion,
        fragments: fragmentTree === undefined ? [...current.manifest.fragments, fragment] : [],
        ...(fragmentTree === undefined ? {} : { fragmentTree }),
        maxFragmentId: fragmentId,
        ...(stableRowIds ? { nextRowId } : {}),
        transactionFile,
        transactionSectionPosition: 0n,
      };
      const indexSection = await readIndexSectionBytes(storage, current);
      const manifestBytes = writeLanceManifestFile(manifest, {
        transactionFile,
        inlineTransaction: transaction,
        preserveExistingManifest: current.manifest,
        ...(fragmentTree === undefined ? { appendedFragments: [fragment] } : {}),
        ...(indexSection === undefined ? {} : { indexSection }),
      });
      const naming = parseLanceExternalManifestPath(current.manifestPath)?.naming ?? 'inverted';
      options.signal?.throwIfAborted();
      mayBePublished = true;
      if (await publishLanceManifest(storage, nextVersion, naming, manifestBytes, options)) {
        return openPublishedLanceDataset(storage, openOptions, nextVersion);
      }
      mayBePublished = false;
      await discardUnreferencedLanceFiles(storage, [transactionPath]);
      stagedPaths.pop();

      const latest = await openWritableLanceDataset(storage, openOptions);
      if (latest.version <= current.version) {
        throw new LanceError('CONFLICT', 'The next Lance manifest version already exists');
      }
      requireUnchangedVersion(options.expectedVersion);
      if (retries >= maxCommitRetries) {
        throw new LanceError('CONFLICT', 'Append could not commit within the configured retry limit');
      }
      await assertAppendCompatibleCommits(storage, current.version, latest.version, openOptions);
      assertRebaseSchemaUnchanged(originalManifest, latest.manifest);
      current = latest;
      const delay = Math.min(2 ** Math.min(retries, 6), 64) * (0.5 + Math.random());
      await new Promise<void>((resolve) => setTimeout(resolve, delay));
      retries += 1;
    }
  } finally {
    if (!mayBePublished) await discardUnreferencedLanceFiles(storage, stagedPaths);
  }
}

interface LanceCompactionFragmentSpan {
  readonly fragment: LanceManifestFragment;
  readonly manifestIndex: number;
  readonly visibleStart: bigint;
  readonly visibleEnd: bigint;
  readonly deletedRows: bigint;
}

interface LanceCompactionRewritePlan {
  readonly spans: readonly LanceCompactionFragmentSpan[];
  readonly visibleStart: bigint;
  readonly visibleRows: bigint;
  readonly newFragmentCount: number;
}

function fragmentMetadataMatches(
  left: ReadonlyMap<string, string>,
  right: ReadonlyMap<string, string>,
): boolean {
  if (left.size !== right.size) return false;
  for (const [key, value] of left) if (right.get(key) !== value) return false;
  return true;
}

function manifestFragmentsAfterRewrite(
  fragments: readonly LanceManifestFragment[],
  groups: readonly {
    readonly oldFragments: readonly LanceManifestFragment[];
    readonly newFragments: readonly LanceManifestFragment[];
  }[],
): readonly LanceManifestFragment[] {
  const replacementById = new Map<bigint, {
    readonly firstId: bigint;
    readonly newFragments: readonly LanceManifestFragment[];
  }>();
  for (const group of groups) {
    const firstId = group.oldFragments[0]?.id;
    if (firstId === undefined) throw new LanceError('INTERNAL_ERROR', 'Rewrite group has no source fragments');
    for (const fragment of group.oldFragments) {
      replacementById.set(fragment.id, { firstId, newFragments: group.newFragments });
    }
  }
  const result: LanceManifestFragment[] = [];
  for (const fragment of fragments) {
    const replacement = replacementById.get(fragment.id);
    if (replacement === undefined) {
      result.push(fragment);
      continue;
    }
    if (fragment.id === replacement.firstId) result.push(...replacement.newFragments);
  }
  if (replacementById.size !== groups.reduce((total, group) => total + group.oldFragments.length, 0)) {
    throw new LanceError('INTERNAL_ERROR', 'Rewrite groups contain duplicate source fragments');
  }
  return result.sort((left, right) => left.id < right.id ? -1 : left.id > right.id ? 1 : 0);
}

/** Rewrites selected fragments, materializes deletions, and preserves row and Blob identity. */
export async function compactLanceDataset(
  storage: LanceWritableStorage,
  options: CompactLanceDatasetOptions = {},
): Promise<LanceDataset> {
  return compactLanceDatasetWithRebase(storage, options, rewriteCommitRetries(options.maxCommitRetries));
}

async function compactLanceDatasetWithRebase(
  storage: LanceWritableStorage,
  options: CompactLanceDatasetOptions,
  retriesRemaining: number,
  rebase?: {
    readonly manifest: LanceManifest;
    readonly fragments: readonly LanceManifestFragment[];
    readonly afterVersion: bigint;
  },
): Promise<LanceDataset> {
  const rootStorage = storage;
  storage = storageForLanceBranch(storage, options.branch);
  if (options.allowIndexCoverageLoss !== undefined && typeof options.allowIndexCoverageLoss !== 'boolean') {
    throw new LanceError('INVALID_ARGUMENT', 'allowIndexCoverageLoss must be a boolean');
  }
  const openOptions = datasetOpenOptions(options);
  const targetRows = options.targetRowsPerFragment ?? 1_000_000;
  if (!Number.isSafeInteger(targetRows) || targetRows < 1 || targetRows > 0xffff_ffff) {
    throw new LanceError('INVALID_ARGUMENT', 'Compaction target rows per fragment must be a positive uint32');
  }
  if (options.blobPackFileSizeThreshold !== undefined &&
      (!Number.isSafeInteger(options.blobPackFileSizeThreshold) || options.blobPackFileSizeThreshold < 1)) {
    throw new LanceError('INVALID_ARGUMENT', 'Blob packed sidecar size threshold must be a positive safe integer');
  }
  const current = await openWritableLanceDataset(storage, openOptions);
  if (rebase !== undefined) {
    if (current.version <= rebase.afterVersion) {
      throw new LanceError('CONFLICT', 'Lance fragment rewrite conflicted with a concurrent commit');
    }
    await assertRewriteCompatibleCommits(storage, rebase.manifest.version, current.version, openOptions);
    assertRewriteSourcesUnchanged(rebase.manifest, current.manifest, rebase.fragments);
  }
  const version = appendFileVersion(current.manifest.dataFormat?.version, options.fileVersion);
  const stableRowIds = (current.manifest.readerFeatureFlags & (1n << 1n)) !== 0n;

  const requestedIds = options.fragmentIds;
  const requestedSet = requestedIds === undefined
    ? undefined
    : new Set(requestedIds);
  if (requestedSet !== undefined && requestedSet.size !== requestedIds!.length) {
    throw new LanceError('INVALID_ARGUMENT', 'Compaction fragment IDs must be unique');
  }
  const spans: LanceCompactionFragmentSpan[] = [];
  let visibleCursor = 0n;
  for (let manifestIndex = 0; manifestIndex < current.manifest.fragments.length; manifestIndex += 1) {
    options.signal?.throwIfAborted();
    const fragment = current.manifest.fragments[manifestIndex]!;
    const deletionVector = await current.getFragmentDeletionVector(fragment.id, {
      ...(options.signal === undefined ? {} : { signal: options.signal }),
    });
    const visibleRows = fragment.physicalRows - deletionVector.cardinality;
    if (visibleRows < 0n) {
      throw new LanceError('CORRUPT_FILE', 'Fragment deletion count exceeds its physical row count');
    }
    if (requestedSet === undefined || requestedSet.has(fragment.id)) {
      spans.push({
        fragment,
        manifestIndex,
        visibleStart: visibleCursor,
        visibleEnd: visibleCursor + visibleRows,
        deletedRows: deletionVector.cardinality,
      });
    }
    visibleCursor += visibleRows;
  }
  if (requestedSet !== undefined) {
    const existingIds = new Set(current.manifest.fragments.map((fragment) => fragment.id));
    for (const fragmentId of requestedSet) {
      if (!existingIds.has(fragmentId)) {
        throw new LanceError('INVALID_ARGUMENT', `Lance dataset has no fragment id ${fragmentId}`);
      }
    }
  }
  if (spans.length === 0) return current;
  const retryCompaction = (afterVersion: bigint): Promise<LanceDataset> => {
    if (retriesRemaining === 0) {
      throw new LanceError('CONFLICT', 'Compaction exceeded the configured retry limit');
    }
    const fragments = spans.map((span) => span.fragment);
    return compactLanceDatasetWithRebase(rootStorage, { ...options, fragmentIds: fragments.map((fragment) => fragment.id) },
      retriesRemaining - 1, { manifest: current.manifest, fragments, afterVersion });
  };

  const selectedGroups: LanceCompactionFragmentSpan[][] = [];
  for (const span of spans) {
    const previous = selectedGroups.at(-1);
    const previousSpan = previous?.at(-1);
    if (previous !== undefined && previousSpan !== undefined &&
        previousSpan.manifestIndex + 1 === span.manifestIndex &&
        fragmentMetadataMatches(previousSpan.fragment.metadata, span.fragment.metadata)) {
      previous.push(span);
    } else {
      selectedGroups.push([span]);
    }
  }

  const plans: LanceCompactionRewritePlan[] = [];
  const targetBigInt = BigInt(targetRows);
  for (const group of selectedGroups) {
    const visibleRows = group.reduce((total, span) => total + span.visibleEnd - span.visibleStart, 0n);
    const outputCountBigInt = visibleRows === 0n ? 0n : (visibleRows + targetBigInt - 1n) / targetBigInt;
    const hasDeletions = group.some((span) => span.deletedRows > 0n);
    const hasOversizedFragment = group.some((span) => span.fragment.physicalRows > targetBigInt);
    const reducesFragmentCount = outputCountBigInt < BigInt(group.length);
    if (!hasDeletions && !hasOversizedFragment && !reducesFragmentCount) continue;
    if (outputCountBigInt > 0xffff_ffffn || outputCountBigInt > BigInt(Number.MAX_SAFE_INTEGER)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Compaction output fragment count exceeds the supported range');
    }
    plans.push({
      spans: group,
      visibleStart: group[0]!.visibleStart,
      visibleRows,
      newFragmentCount: Number(outputCountBigInt),
    });
  }
  if (plans.length === 0) return current;
  const rewrittenIds = new Set(plans.filter((plan) => plan.newFragmentCount > 0)
    .flatMap((plan) => plan.spans.map((span) => span.fragment.id)));
  assertRewriteIndexCoverage(current, rewrittenIds, options.allowIndexCoverageLoss === true);
  const outputFragmentCount = plans.reduce((total, plan) => total + plan.newFragmentCount, 0);
  if (!Number.isSafeInteger(outputFragmentCount) || outputFragmentCount > 0xffff_ffff) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Compaction output fragment count exceeds the supported range');
  }
  const versionSteps = outputFragmentCount === 0 ? 1n : 2n;
  if (current.version > MAX_ROW_ID - versionSteps) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Lance dataset version space is exhausted');
  }
  const rootFields = current.manifest.fields.filter((field) => field.parentId === -1);
  const blobFields = current.manifest.fields.filter(isBlobV2Field);
  if (rootFields.length === 0 && plans.some((plan) => plan.visibleRows > 0n)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Compaction requires at least one top-level data field');
  }
  const blobPaths = new Map(blobFields.map((field) => [
    field.id,
    lanceBlobFieldPath(field, current.manifest.fields),
  ]));
  const takeFieldIds = [
    ...rootFields.map((field) => field.id),
    ...(stableRowIds ? [-3, -4, -5] : []),
  ];

  let reserved = current;
  let firstFragmentId: number | undefined;
  if (outputFragmentCount > 0) {
    firstFragmentId = nextFragmentId(current);
    const lastFragmentId = firstFragmentId + outputFragmentCount - 1;
    if (lastFragmentId > 0xffff_ffff) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Lance fragment ID space is exhausted');
    }
    const reserveVersion = current.version + 1n;
    const reserveUuid = uuidV4().text;
    const reserveFile = `${current.version}-${reserveUuid}.txn`;
    const reserveTransaction = encodeReserveFragmentsTransaction(
      current.version,
      reserveUuid,
      outputFragmentCount,
    );
    if (!await writeVerifiedLanceFile(storage, `_transactions/${reserveFile}`, reserveTransaction)) {
      throw new LanceError('IO_FAILURE', 'Generated Lance transaction path already exists');
    }
    let reserveMayBePublished = false;
    try {
      const indexSection = await readIndexSectionBytes(storage, current, options.signal);
      const reserveManifest: LanceManifest = {
        ...current.manifest,
        version: reserveVersion,
        ...(current.manifest.fragmentTreePresent ? { fragments: [] } : {}),
        maxFragmentId: lastFragmentId,
        transactionFile: reserveFile,
        transactionSectionPosition: 0n,
      };
      const reserveBytes = writeLanceManifestFile(reserveManifest, {
        transactionFile: reserveFile,
        inlineTransaction: reserveTransaction,
        preserveExistingManifest: current.manifest,
        ...(indexSection === undefined ? {} : { indexSection }),
      });
      const naming = parseLanceExternalManifestPath(current.manifestPath)?.naming ?? 'inverted';
      options.signal?.throwIfAborted();
      reserveMayBePublished = true;
      if (!await publishLanceManifest(storage, reserveVersion, naming, reserveBytes, options)) {
        reserveMayBePublished = false;
        return retryCompaction(current.version);
      }
      reserved = await LanceDataset.open(storage, { ...openOptions, version: reserveVersion });
    } finally {
      if (!reserveMayBePublished) await discardUnreferencedLanceFiles(storage, [`_transactions/${reserveFile}`]);
    }
  }

  const descriptorIterators = new Map<number, AsyncIterator<LanceScanValue>>(
    blobFields.map((field) => [
      field.id,
      current.scanBlobDescriptors(field.id, options.signal === undefined ? {} : { signal: options.signal })[
        Symbol.asyncIterator
      ](),
    ]),
  );
  const artifacts: string[] = [];
  let transactionFile: string | undefined;
  let committed: boolean | undefined = false;
  let retryRewrite = false;
  let descriptorCursor = 0n;
  const advanceBlobDescriptors = async (rows: bigint): Promise<void> => {
    while (descriptorCursor < rows) {
      options.signal?.throwIfAborted();
      for (const iterator of descriptorIterators.values()) {
        const next = await iterator.next();
        if (next.done) throw new LanceError('CORRUPT_FILE', 'Blob descriptor scan ended before the table rows');
      }
      descriptorCursor += 1n;
    }
    if (descriptorCursor !== rows) {
      throw new LanceError('INTERNAL_ERROR', 'Blob descriptor cursor moved past the requested table row');
    }
  };
  const nextBlobDescriptorRows = async (rowCount: number): Promise<Map<number, LanceScanValue[]>> => {
    const values = new Map<number, LanceScanValue[]>();
    for (const field of blobFields) values.set(field.id, []);
    for (let row = 0; row < rowCount; row += 1) {
      for (const field of blobFields) {
        const next = await descriptorIterators.get(field.id)!.next();
        if (next.done) throw new LanceError('CORRUPT_FILE', 'Blob descriptor scan ended before the table rows');
        values.get(field.id)!.push(next.value);
      }
      descriptorCursor += 1n;
    }
    return values;
  };

  try {
    const rewriteGroups: {
      readonly oldFragments: readonly LanceManifestFragment[];
      readonly newFragments: readonly LanceManifestFragment[];
    }[] = [];
    let nextId = firstFragmentId;
    const sourceSpans = new Array<LanceCompactionFragmentSpan | undefined>(current.manifest.fragments.length);
    for (const span of spans) sourceSpans[span.manifestIndex] = span;
    let sourceSpanIndex = 0;
    for (const plan of plans) {
      options.signal?.throwIfAborted();
      await advanceBlobDescriptors(plan.visibleStart);
      const newFragments: LanceManifestFragment[] = [];
      let rowOffset = 0n;
      while (rowOffset < plan.visibleRows) {
        options.signal?.throwIfAborted();
        const remaining = plan.visibleRows - rowOffset;
        const rowCount = Number(remaining > targetBigInt ? targetBigInt : remaining);
        const batchStart = plan.visibleStart + rowOffset;
        const rowIndices = Array.from({ length: rowCount }, (_value, index) => batchStart + BigInt(index));
        const batch = await current.take(rowIndices, takeFieldIds, {
          ...(options.signal === undefined ? {} : { signal: options.signal }),
          jsonOutput: 'binary',
        });
        if (batch.numRows !== rowCount) {
          throw new LanceError('CORRUPT_FILE', 'Compaction row selection returned a different row count');
        }
        const rootValues = new Map<number, LanceWritableColumnValue[]>();
        for (let column = 0; column < rootFields.length; column += 1) {
          const root = rootFields[column]!;
          const vector = batch.getChildAt(column);
          const arrowField = batch.schema.fields[column];
          if (vector === null || arrowField === undefined) {
            throw new LanceError('CORRUPT_FILE', `Compaction row selection is missing field ${root.name}`);
          }
          rootValues.set(root.id, readArrowVector(vector, arrowField.type, arrowField.metadata));
        }
        const descriptorRows = await nextBlobDescriptorRows(rowCount);
        const rowIds: bigint[] = [];
        const createdAtVersions: bigint[] = [];
        const lastUpdatedAtVersions: bigint[] = [];
        if (stableRowIds) {
          const lineageFields = [
            { id: -3, values: rowIds },
            { id: -4, values: createdAtVersions },
            { id: -5, values: lastUpdatedAtVersions },
          ];
          for (let lineageIndex = 0; lineageIndex < lineageFields.length; lineageIndex += 1) {
            const vector = batch.getChildAt(rootFields.length + lineageIndex);
            const arrowField = batch.schema.fields[rootFields.length + lineageIndex];
            if (vector === null || arrowField === undefined) {
              throw new LanceError('CORRUPT_FILE', 'Compaction row selection is missing stable row lineage');
            }
            const values = readArrowVector(vector, arrowField.type, arrowField.metadata);
            for (const value of values) {
              if (typeof value !== 'bigint') {
                throw new LanceError('CORRUPT_FILE', `Compaction lineage field ${lineageFields[lineageIndex]!.id} is not uint64`);
              }
              lineageFields[lineageIndex]!.values.push(value);
            }
          }
        }
        for (let row = 0; row < rowCount; row += 1) {
          const globalRowIndex = batchStart + BigInt(row);
          while (sourceSpanIndex < sourceSpans.length &&
              (sourceSpans[sourceSpanIndex] === undefined ||
               globalRowIndex >= sourceSpans[sourceSpanIndex]!.visibleEnd)) {
            sourceSpanIndex += 1;
          }
          const sourceSpan = sourceSpans[sourceSpanIndex];
          if (sourceSpan === undefined || globalRowIndex < sourceSpan.visibleStart) {
            throw new LanceError('CORRUPT_FILE', 'Compaction row does not belong to a source fragment');
          }
          for (const field of blobFields) {
            const path = blobPaths.get(field.id)!;
            const root = path[0]!;
            const values = rootValues.get(root.id)!;
            const descriptor = descriptorRows.get(field.id)![row];
            const dataFile = sourceSpan.fragment.files.find((candidate) => candidate.fieldIds.includes(field.id));
            values[row] = patchBlobRewriteRow(values[row]!, path, descriptor, dataFile);
          }
        }
        const writableTable: WritableArrowTable = {
          schema: { fields: current.manifest.fields, metadata: current.manifest.schemaMetadata },
          columns: rootFields.map((field) => ({ fieldId: field.id, values: rootValues.get(field.id)! })),
          numRows: rowCount,
        };
        const prepared = await prepareBlobWriteTable(
          storage,
          writableTable,
          {
            allowExternalBlobOutsideBases: true,
            ...(options.blobPackFileSizeThreshold === undefined
              ? {}
              : { blobPackFileSizeThreshold: options.blobPackFileSizeThreshold }),
          },
          reserved.manifest.basePaths,
        );
        const dataPath = lanceDataFileName(uuidV4().bytes);
        const storagePath = `data/${dataPath}`;
        const writeResult = await writePrimitiveLanceFileIfAbsent(
          storage,
          storagePath,
          writeDatasetDataFile(reserved, prepared.schema, prepared.columns, version, options.compressionEncoders),
        );
        if (!writeResult.created) {
          throw new LanceError('IO_FAILURE', 'Generated Lance data file path already exists');
        }
        artifacts.push(storagePath);
        artifacts.push(...await writePreparedBlobPayloads(storage, dataPath, prepared));
        const dataFile = dataFileMetadata(
          writeResult.fileSizeBytes,
          { fields: current.manifest.fields, metadata: current.manifest.schemaMetadata },
          dataPath,
          version,
          prepared.schema,
          undefined,
        );
        if (nextId === undefined) {
          throw new LanceError('INTERNAL_ERROR', 'Compaction did not reserve replacement fragment IDs');
        }
        const fragment: LanceManifestFragment = {
          id: BigInt(nextId++),
          files: [dataFile],
          physicalRows: BigInt(rowCount),
          overlays: [],
          metadata: new Map(plan.spans[0]!.fragment.metadata),
          ...(stableRowIds
            ? {
              rowIdSequence: { kind: 'inline' as const, bytes: writeLanceRowIdSequence(rowIds) },
              createdAtVersionSequence: {
                kind: 'inline' as const,
                bytes: writeLanceRowDatasetVersionSequence(createdAtVersions),
              },
              lastUpdatedAtVersionSequence: {
                kind: 'inline' as const,
                bytes: writeLanceRowDatasetVersionSequence(lastUpdatedAtVersions),
              },
            }
            : {}),
        };
        newFragments.push(fragment);
        rowOffset += BigInt(rowCount);
      }
      rewriteGroups.push({
        oldFragments: plan.spans.map((span) => span.fragment),
        newFragments,
      });
    }

    const rewriteVersion = reserved.version + 1n;
    const finalFragments = manifestFragmentsAfterRewrite(reserved.manifest.fragments, rewriteGroups);
    const indexSection = await readIndexSectionBytes(storage, reserved, options.signal);
    const rewrittenIndexes = await rebuildIndexesForRewrite(
      storage,
      reserved,
      indexSection,
      rewriteGroups,
      finalFragments,
      rewriteVersion,
      options,
      artifacts,
    );
    const rewriteUuid = uuidV4().text;
    transactionFile = `${reserved.version}-${rewriteUuid}.txn`;
    const transaction = encodeRewriteTransaction(
      reserved.version,
      rewriteUuid,
      rewriteGroups,
      rewrittenIndexes.indices,
    );
    if (!await writeVerifiedLanceFile(storage, `_transactions/${transactionFile}`, transaction)) {
      throw new LanceError('IO_FAILURE', 'Generated Lance transaction path already exists');
    }
    const fragmentTree = reserved.manifest.fragmentTreePresent
      ? await updateFragmentTreeStateForCommit(
        storage,
        reserved.manifest.fragmentTree!,
        reserved.manifest.fragments,
        finalFragments,
        options.signal,
      )
      : undefined;
    const indexAliasesFlag = 1n << 20n;
    const sectionWithAliases = rewrittenIndexes.section ?? indexSection;
    const hasLocalIndexAliases = sectionWithAliases !== undefined &&
      parseLanceIndexSection(sectionWithAliases.subarray(4)).indices.some((metadata) =>
        metadata.localFragmentAliases.size > 0);
    const manifest: LanceManifest = {
      ...reserved.manifest,
      version: rewriteVersion,
      readerFeatureFlags: hasLocalIndexAliases
        ? reserved.manifest.readerFeatureFlags | indexAliasesFlag
        : reserved.manifest.readerFeatureFlags & ~indexAliasesFlag,
      writerFeatureFlags: hasLocalIndexAliases
        ? reserved.manifest.writerFeatureFlags | indexAliasesFlag
        : reserved.manifest.writerFeatureFlags & ~indexAliasesFlag,
      fragments: fragmentTree === undefined ? finalFragments : [],
      ...(fragmentTree === undefined ? {} : { fragmentTree }),
      transactionFile,
      transactionSectionPosition: 0n,
    };
    const manifestBytes = writeLanceManifestFile(manifest, {
      transactionFile,
      inlineTransaction: transaction,
      preserveExistingManifest: reserved.manifest,
      ...(fragmentTree === undefined ? { rewrittenFragmentGroups: rewriteGroups } : {}),
      ...(rewrittenIndexes.section === undefined ? {} : { indexSection: rewrittenIndexes.section }),
    });
    const naming = parseLanceExternalManifestPath(reserved.manifestPath)?.naming ?? 'inverted';
    options.signal?.throwIfAborted();
    committed = undefined;
    committed = await publishLanceManifest(storage, rewriteVersion, naming, manifestBytes, options);
    if (!committed) {
      retryRewrite = true;
      throw new LanceError('CONFLICT', 'Lance fragment rewrite conflicted with a concurrent commit');
    }
    return openPublishedLanceDataset(storage, openOptions, rewriteVersion);
  } catch (error) {
    if (committed === false) {
      await discardUnreferencedLanceFiles(storage, artifacts);
      if (transactionFile !== undefined) {
        await discardUnreferencedLanceFiles(storage, [`_transactions/${transactionFile}`]);
      }
    }
    if (retryRewrite) return retryCompaction(reserved.version);
    throw error;
  } finally {
    await Promise.allSettled([...descriptorIterators.values()].map(async (iterator) => iterator.return?.()));
  }
}

/** Assign stable row IDs to every physical row in an existing table. */
export async function migrateLanceStableRowIds(
  storage: LanceWritableStorage,
  options: MigrateLanceStableRowIdsOptions = {},
): Promise<LanceDataset> {
  storage = storageForLanceBranch(storage, options.branch);
  options.signal?.throwIfAborted();
  const openOptions = datasetOpenOptions(options);
  const current = await openWritableLanceDataset(storage, openOptions);
  const stableRowIdsFlag = 1n << 1n;
  if (((current.manifest.readerFeatureFlags | current.manifest.writerFeatureFlags) & stableRowIdsFlag) !== 0n) {
    return current;
  }
  if (current.manifest.version >= MAX_ROW_ID) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Lance dataset version space is exhausted');
  }
  const indexSection = await readIndexSectionBytes(storage, current, options.signal);
  if (indexSection !== undefined && parseLanceIndexSection(indexSection.subarray(4)).indices.length > 0) {
    throw new LanceError('INVALID_ARGUMENT', 'Drop all indexes before migrating stable row IDs');
  }

  let nextRowId = current.manifest.nextRowId ?? 0n;
  const updatedFragments = current.manifest.fragments.map((fragment) => {
    options.signal?.throwIfAborted();
    const end = nextRowId + fragment.physicalRows;
    if (end > MAX_ROW_ID) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Stable Lance row ID space is exhausted');
    }
    const updated = {
      ...fragment,
      rowIdSequence: {
        kind: 'inline' as const,
        bytes: writeLanceRowIdRangeSequence(nextRowId, fragment.physicalRows),
      },
    };
    nextRowId = end;
    return { fragment: updated, preserveFrom: fragment, appendedFiles: [] };
  });
  const transactionUuid = uuidV4().text;
  const transactionFile = current.version + '-' + transactionUuid + '.txn';
  const transaction = encodeMergeTransaction(
    current.version,
    transactionUuid,
    updatedFragments,
    current.manifest.fields,
    current.manifest.schemaMetadata,
    true,
  );
  if (!await writeVerifiedLanceFile(storage, '_transactions/' + transactionFile, transaction)) {
    throw new LanceError('IO_FAILURE', 'Generated Lance transaction path already exists');
  }

  const nextVersion = current.version + 1n;
  const updatedById = new Map(updatedFragments.map((update) => [update.fragment.id, update.fragment]));
  const nextFragments = current.manifest.fragments.map((fragment) => updatedById.get(fragment.id) ?? fragment);
  const fragmentTree = current.manifest.fragmentTreePresent
    ? await updateFragmentTreeStateForCommit(
      storage,
      current.manifest.fragmentTree!,
      current.manifest.fragments,
      nextFragments,
      options.signal,
    )
    : undefined;
  const manifest: LanceManifest = {
    ...current.manifest,
    version: nextVersion,
    fragments: fragmentTree === undefined ? nextFragments : [],
    ...(fragmentTree === undefined ? {} : { fragmentTree }),
    readerFeatureFlags: current.manifest.readerFeatureFlags | stableRowIdsFlag,
    writerFeatureFlags: current.manifest.writerFeatureFlags | stableRowIdsFlag,
    nextRowId,
    transactionFile,
    transactionSectionPosition: 0n,
  };
  options.signal?.throwIfAborted();
  const manifestBytes = writeLanceManifestFile(manifest, {
    transactionFile,
    inlineTransaction: transaction,
    preserveExistingManifest: current.manifest,
    ...(fragmentTree === undefined ? { updatedFragments } : {}),
    ...(indexSection === undefined ? {} : { indexSection }),
  });
  const naming = parseLanceExternalManifestPath(current.manifestPath)?.naming ?? 'inverted';
  if (!await publishLanceManifest(storage, nextVersion, naming, manifestBytes, options)) {
    throw new LanceError('CONFLICT', 'Stable row ID migration could not commit against the current version');
  }
  return openPublishedLanceDataset(storage, openOptions, nextVersion);
}

/** Delete physical row offsets from one or more Lance fragments. */
export async function deleteLanceRows(
  storage: LanceWritableStorage,
  selections: readonly DeleteLanceRowsSelection[],
  options: DeleteLanceRowsOptions = {},
): Promise<LanceDataset> {
  validateExpectedVersion(options.expectedVersion);
  validateLanceRowSelections(selections, 'delete');
  storage = storageForLanceBranch(storage, options.branch);
  const maxCommitRetries = options.maxCommitRetries ?? 8;
  if (!Number.isSafeInteger(maxCommitRetries) || maxCommitRetries < 0) {
    throw new LanceError('INVALID_ARGUMENT', 'Maximum delete retries must be a non-negative safe integer');
  }
  const openOptions = datasetOpenOptions(options);
  let current = await openWritableLanceDataset(storage, openOptions);
  requireExpectedVersion(options.expectedVersion, current);
  const selectedOffsets = normalizeDeleteSelections(selections, current);
  const sourceFragments = new Map<bigint, LanceManifestFragment>();
  for (const [fragmentId, offsets] of selectedOffsets) {
    if (offsets.size === 0) continue;
    sourceFragments.set(fragmentId, current.manifest.fragments.find((fragment) => fragment.id === fragmentId)!);
  }
  if (sourceFragments.size === 0) return current;

  let retries = 0;
  while (true) {
    const stagedPaths: string[] = [];
    let mayBePublished = false;
    try {
      options.signal?.throwIfAborted();
      const updatedFragments: {
        readonly fragment: LanceManifestFragment;
        readonly preserveFrom: LanceManifestFragment;
      }[] = [];
      for (const [fragmentId, requestedOffsets] of selectedOffsets) {
        if (requestedOffsets.size === 0) continue;
        options.signal?.throwIfAborted();
        const fragment = current.manifest.fragments.find((candidate) => candidate.id === fragmentId);
        if (!fragmentsMatchExceptDeletion(sourceFragments.get(fragmentId)!, fragment)) {
          throw new LanceError('CONFLICT', 'Delete target fragment changed after row offsets were selected');
        }
        const existing = await current.getFragmentDeletionVector(
          fragmentId,
          options.signal === undefined ? {} : { signal: options.signal },
        );
        const mergedOffsets = new Set(existing.values());
        for (const rowOffset of requestedOffsets) mergedOffsets.add(rowOffset);
        if (BigInt(mergedOffsets.size) === existing.cardinality) continue;

        const bitmap = writeLanceRoaringDeletionVector(mergedOffsets, DEFAULT_MAX_DELETION_FILE_BYTES);
        const deletionUuid = uuidV4();
        const deletionId = opaqueDeletionId(deletionUuid.bytes);
        const deletionPath = '_deletions/' + fragmentId + '-' + current.version + '-' + deletionId + '.bin';
        if (!await writeVerifiedLanceFile(storage, deletionPath, bitmap)) {
          throw new LanceError('IO_FAILURE', 'Generated Lance deletion file path already exists');
        }
        stagedPaths.push(deletionPath);
        const deletionFile: LanceManifestFragment['deletionFile'] = {
          fileType: 1,
          readVersion: current.version,
          id: deletionId,
          numDeletedRows: BigInt(mergedOffsets.size),
        };
        updatedFragments.push({
          fragment: { ...fragment, deletionFile },
          preserveFrom: fragment,
        });
      }
      if (updatedFragments.length === 0) return current;

      const transactionUuid = uuidV4().text;
      const transactionFile = current.version + '-' + transactionUuid + '.txn';
      const transaction = encodeDeleteTransaction(current.version, transactionUuid, updatedFragments);
      if (!await writeVerifiedLanceFile(storage, '_transactions/' + transactionFile, transaction)) {
        throw new LanceError('IO_FAILURE', 'Generated Lance transaction path already exists');
      }
      stagedPaths.push('_transactions/' + transactionFile);
      const updatedById = new Map(updatedFragments.map((update) => [update.fragment.id, update.fragment]));
      const nextVersion = current.version + 1n;
      const nextFragments = current.manifest.fragments.map((fragment) => updatedById.get(fragment.id) ?? fragment);
      const fragmentTree = current.manifest.fragmentTreePresent
        ? await updateFragmentTreeStateForCommit(
          storage,
          current.manifest.fragmentTree!,
          current.manifest.fragments,
          nextFragments,
          options.signal,
        )
        : undefined;
      const manifest: LanceManifest = {
        ...current.manifest,
        version: nextVersion,
        fragments: fragmentTree === undefined ? nextFragments : [],
        ...(fragmentTree === undefined ? {} : { fragmentTree }),
        readerFeatureFlags: current.manifest.readerFeatureFlags | 1n,
        writerFeatureFlags: current.manifest.writerFeatureFlags | 1n,
        transactionFile,
        transactionSectionPosition: 0n,
      };
      const indexSection = await readIndexSectionBytes(storage, current, options.signal);
      const manifestBytes = writeLanceManifestFile(manifest, {
        transactionFile,
        inlineTransaction: transaction,
        preserveExistingManifest: current.manifest,
        ...(fragmentTree === undefined ? { updatedFragments } : {}),
        ...(indexSection === undefined ? {} : { indexSection }),
      });
      const naming = parseLanceExternalManifestPath(current.manifestPath)?.naming ?? 'inverted';
      options.signal?.throwIfAborted();
      mayBePublished = true;
      if (await publishLanceManifest(storage, nextVersion, naming, manifestBytes, options)) {
        return openPublishedLanceDataset(storage, openOptions, nextVersion);
      }
      mayBePublished = false;

      const latest = await openWritableLanceDataset(storage, openOptions);
      if (latest.version <= current.version) {
        throw new LanceError('CONFLICT', 'The next Lance manifest version already exists');
      }
      requireUnchangedVersion(options.expectedVersion);
      if (retries >= maxCommitRetries) {
        throw new LanceError('CONFLICT', 'Delete could not commit within the configured retry limit');
      }
      await assertAppendDeleteCompatibleCommits(storage, current.version, latest.version, openOptions);
      for (const [fragmentId, sourceFragment] of sourceFragments) {
        const latestFragment = latest.manifest.fragments.find((fragment) => fragment.id === fragmentId);
        if (!fragmentsMatchExceptDeletion(sourceFragment, latestFragment)) {
          throw new LanceError('CONFLICT', 'Delete target fragment changed during a concurrent commit');
        }
      }
      current = latest;
      retries += 1;
    } finally {
      if (!mayBePublished) await discardUnreferencedLanceFiles(storage, stagedPaths);
    }
  }
}

/** Replace complete rows selected by physical offsets with same-schema Arrow rows. */
export async function updateLanceRows(
  storage: LanceWritableStorage,
  selections: readonly UpdateLanceRowsSelection[],
  options: UpdateLanceRowsOptions = {},
): Promise<LanceDataset> {
  validateExpectedVersion(options.expectedVersion);
  validateLanceRowSelections(selections, 'update');
  storage = storageForLanceBranch(storage, options.branch);
  const maxCommitRetries = options.maxCommitRetries ?? 8;
  if (!Number.isSafeInteger(maxCommitRetries) || maxCommitRetries < 0) {
    throw new LanceError('INVALID_ARGUMENT', 'Maximum update retries must be a non-negative safe integer');
  }
  const openOptions = datasetOpenOptions(options);
  let current = await openWritableLanceDataset(storage, openOptions);
  const originalManifest = current.manifest;
  requireExpectedVersion(options.expectedVersion, current);
  const stableRowIds = ((current.manifest.readerFeatureFlags | current.manifest.writerFeatureFlags) & 2n) !== 0n;

  const seenFragments = new Set<bigint>();
  const prepared: {
    readonly fragmentId: bigint;
    readonly sourceFragment: LanceManifestFragment;
    readonly rowOffsets: readonly bigint[];
    readonly arrowTable: WritableArrowTable;
  }[] = [];
  for (const selection of selections) {
    if (seenFragments.has(selection.fragmentId)) {
      throw new LanceError('INVALID_ARGUMENT', 'Use one row update selection per Lance fragment');
    }
    seenFragments.add(selection.fragmentId);
    const sourceFragment = current.manifest.fragments.find((fragment) => fragment.id === selection.fragmentId);
    if (sourceFragment === undefined) {
      throw new LanceError('INVALID_ARGUMENT', 'Lance dataset has no fragment id ' + selection.fragmentId);
    }
    const arrowTable = readArrowTable(selection.rows);
    assertArrowSchemaMatches(arrowTable.schema, current);
    if (arrowTable.numRows !== selection.rowOffsets.length) {
      throw new LanceError('INVALID_ARGUMENT', 'Each row offset must have one replacement Arrow row');
    }
    if (arrowTable.numRows === 0) continue;
    const rowOffsets: bigint[] = [];
    const uniqueOffsets = new Set<bigint>();
    for (const rawOffset of selection.rowOffsets) {
      let offset: bigint;
      if (typeof rawOffset === 'number') {
        if (!Number.isSafeInteger(rawOffset) || rawOffset < 0) {
          throw new LanceError('INVALID_ARGUMENT', 'Lance row offsets must be non-negative safe integers');
        }
        offset = BigInt(rawOffset);
      } else if (typeof rawOffset === 'bigint') {
        offset = rawOffset;
      } else {
        throw new LanceError('INVALID_ARGUMENT', 'Lance row offsets must be bigint values or safe integers');
      }
      if (offset < 0n || offset > 0xffff_ffffn) {
        throw new LanceError('INVALID_ARGUMENT', 'Lance row offsets must fit in uint32');
      }
      if (offset >= sourceFragment.physicalRows) {
        throw new LanceError('INVALID_ARGUMENT', 'Lance row offset exceeds fragment physical rows');
      }
      if (uniqueOffsets.has(offset)) {
        throw new LanceError('INVALID_ARGUMENT', 'Lance row update offsets must be unique');
      }
      uniqueOffsets.add(offset);
      rowOffsets.push(offset);
    }
    const existing = await current.getFragmentDeletionVector(
      selection.fragmentId,
      options.signal === undefined ? {} : { signal: options.signal },
    );
    if (rowOffsets.some((offset) => existing.has(offset))) {
      throw new LanceError('CONFLICT', 'A Lance row update target is already deleted');
    }
    prepared.push({ fragmentId: selection.fragmentId, sourceFragment, rowOffsets, arrowTable });
  }
  if (prepared.length === 0) return current;

  const lineage = new Map<bigint, { readonly rowIds: readonly bigint[]; readonly createdAt: readonly bigint[] }>();
  if (stableRowIds) {
    const patches = new Map(prepared.map((patch) => [patch.fragmentId, patch]));
    let visibleStart = 0n;
    const readOptions = options.signal === undefined ? {} : { signal: options.signal };
    for (const fragment of current.manifest.fragments) {
      options.signal?.throwIfAborted();
      const deleted = await current.getFragmentDeletionVector(fragment.id, readOptions);
      const patch = patches.get(fragment.id);
      if (patch !== undefined) {
        const deletedOffsets = [...deleted.values()].sort((left, right) => left < right ? -1 : left > right ? 1 : 0);
        const visibleIndices = patch.rowOffsets.map((offset) => {
          let low = 0;
          let high = deletedOffsets.length;
          while (low < high) {
            const middle = Math.floor((low + high) / 2);
            if (deletedOffsets[middle]! < offset) low = middle + 1;
            else high = middle;
          }
          return visibleStart + offset - BigInt(low);
        });
        const batch = await current.take(visibleIndices, [-3, -4], readOptions);
        const ids = batch.getChildAt(0);
        const created = batch.getChildAt(1);
        if (ids === null || created === null || batch.numRows !== patch.rowOffsets.length) {
          throw new LanceError('CORRUPT_FILE', 'Row update selection is missing stable row lineage');
        }
        const rowIds: bigint[] = [];
        const createdAt: bigint[] = [];
        for (let index = 0; index < batch.numRows; index += 1) {
          const rowId = ids.get(index);
          const version = created.get(index);
          if (typeof rowId !== 'bigint' || typeof version !== 'bigint') {
            throw new LanceError('CORRUPT_FILE', 'Row update lineage must contain uint64 values');
          }
          rowIds.push(rowId);
          createdAt.push(version);
        }
        lineage.set(fragment.id, { rowIds, createdAt });
      }
      visibleStart += fragment.physicalRows - deleted.cardinality;
    }
  }

  const version = appendFileVersion(current.manifest.dataFormat?.version, options.fileVersion);
  const currentRoots = current.manifest.fields.filter((field) => field.parentId === -1);
  const lanceSchema = {
    fields: current.manifest.fields,
    metadata: current.manifest.schemaMetadata,
  };
  const stagedPaths: string[] = [];
  let mayBePublished = false;
  try {
    const staged: {
      readonly fragmentId: bigint;
      readonly sourceFragment: LanceManifestFragment;
      readonly rowOffsets: readonly bigint[];
      readonly newFragment: LanceManifestFragment;
    }[] = [];
    for (const patch of prepared) {
      options.signal?.throwIfAborted();
      const mappedArrowTable: WritableArrowTable = {
        ...patch.arrowTable,
        schema: lanceSchema,
        columns: patch.arrowTable.columns.map((column, index) => ({
          fieldId: currentRoots[index]!.id,
          values: column.values,
        })),
      };
      const blobPayloads = await prepareBlobWriteTable(
        storage,
        mappedArrowTable,
        options,
        current.manifest.basePaths,
      );
      assertSchemaFileVersion(blobPayloads.schema, version);
      const dataUuid = uuidV4();
      const dataPath = lanceDataFileName(dataUuid.bytes);
      const writeResult = await writePrimitiveLanceFileIfAbsent(
        storage,
        'data/' + dataPath,
        writeDatasetDataFile(
          current,
          blobPayloads.schema,
          blobPayloads.columns,
          version,
          options.compressionEncoders,
        ),
      );
      if (!writeResult.created) {
        throw new LanceError('IO_FAILURE', 'Generated Lance data file path already exists');
      }
      stagedPaths.push('data/' + dataPath);
      for (const path of await writePreparedBlobPayloads(storage, dataPath, blobPayloads)) stagedPaths.push(path);
      const dataFile = dataFileMetadata(
        writeResult.fileSizeBytes,
        lanceSchema,
        dataPath,
        version,
        blobPayloads.schema,
        undefined,
      );
      staged.push({
        fragmentId: patch.fragmentId,
        sourceFragment: patch.sourceFragment,
        rowOffsets: patch.rowOffsets,
        newFragment: {
          id: 0n,
          files: [dataFile],
          physicalRows: BigInt(patch.arrowTable.numRows),
          overlays: [],
          metadata: new Map(),
        },
      });
    }

    let retries = 0;
    while (true) {
      const attemptStart = stagedPaths.length;
      options.signal?.throwIfAborted();
      const updatedFragments: {
        readonly fragment: LanceManifestFragment;
        readonly preserveFrom: LanceManifestFragment;
      }[] = [];
      const removedFragmentIds: bigint[] = [];
      for (const patch of staged) {
        const fragment = current.manifest.fragments.find((candidate) => candidate.id === patch.fragmentId);
        if (!fragmentsMatchExceptDeletion(patch.sourceFragment, fragment)) {
          throw new LanceError('CONFLICT', 'Row update source fragment changed after offsets were selected');
        }
        const existing = await current.getFragmentDeletionVector(
          patch.fragmentId,
          options.signal === undefined ? {} : { signal: options.signal },
        );
        if (patch.rowOffsets.some((offset) => existing.has(offset))) {
          throw new LanceError('CONFLICT', 'A Lance row update target was deleted during a concurrent commit');
        }
        const mergedOffsets = new Set(existing.values());
        for (const rowOffset of patch.rowOffsets) mergedOffsets.add(rowOffset);
        if (BigInt(mergedOffsets.size) === fragment.physicalRows) {
          removedFragmentIds.push(fragment.id);
          continue;
        }

        const bitmap = writeLanceRoaringDeletionVector(mergedOffsets, DEFAULT_MAX_DELETION_FILE_BYTES);
        const deletionUuid = uuidV4();
        const deletionId = opaqueDeletionId(deletionUuid.bytes);
        const deletionPath = '_deletions/' + fragment.id + '-' + current.version + '-' + deletionId + '.bin';
        if (!await writeVerifiedLanceFile(storage, deletionPath, bitmap)) {
          throw new LanceError('IO_FAILURE', 'Generated Lance deletion file path already exists');
        }
        stagedPaths.push(deletionPath);
        updatedFragments.push({
          fragment: {
            ...fragment,
            deletionFile: {
              fileType: 1,
              readVersion: current.version,
              id: deletionId,
              numDeletedRows: BigInt(mergedOffsets.size),
            },
          },
          preserveFrom: fragment,
        });
      }

      const firstFragmentId = nextFragmentId(current);
      const lastFragmentId = firstFragmentId + staged.length - 1;
      if (BigInt(lastFragmentId) > 0xffff_ffffn) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Lance fragment ID space is exhausted');
      }
      const newFragments = staged.map((patch, index) => {
        const rowLineage = lineage.get(patch.fragmentId);
        return {
          ...patch.newFragment,
          id: BigInt(firstFragmentId + index),
          ...(rowLineage === undefined ? {} : {
            rowIdSequence: { kind: 'inline' as const, bytes: writeLanceRowIdSequence(rowLineage.rowIds) },
            createdAtVersionSequence: {
              kind: 'inline' as const, bytes: writeLanceRowDatasetVersionSequence(rowLineage.createdAt),
            },
            lastUpdatedAtVersionSequence: {
              kind: 'inline' as const,
              bytes: writeLanceRowDatasetVersionRunSequence(patch.newFragment.physicalRows, current.version + 1n),
            },
          }),
        };
      });
      const transactionUuid = uuidV4().text;
      const transactionFile = current.version + '-' + transactionUuid + '.txn';
      const modifiedFieldIds = current.manifest.fields.map((field) => field.id);
      const transaction = encodeUpdateTransaction(
        current.version,
        transactionUuid,
        removedFragmentIds,
        updatedFragments,
        newFragments,
        modifiedFieldIds,
      );
      if (!await writeVerifiedLanceFile(storage, '_transactions/' + transactionFile, transaction)) {
        throw new LanceError('IO_FAILURE', 'Generated Lance transaction path already exists');
      }
      stagedPaths.push('_transactions/' + transactionFile);

      const removed = new Set(removedFragmentIds);
      const updatedById = new Map(updatedFragments.map((update) => [update.fragment.id, update.fragment]));
      const nextVersion = current.version + 1n;
      const nextFragments = [
        ...current.manifest.fragments
          .filter((fragment) => !removed.has(fragment.id))
          .map((fragment) => updatedById.get(fragment.id) ?? fragment),
        ...newFragments,
      ];
      const fragmentTree = current.manifest.fragmentTreePresent
        ? await updateFragmentTreeStateForCommit(
          storage,
          current.manifest.fragmentTree!,
          current.manifest.fragments,
          nextFragments,
          options.signal,
        )
        : undefined;
      const manifest: LanceManifest = {
        ...current.manifest,
        version: nextVersion,
        fragments: fragmentTree === undefined ? nextFragments : [],
        ...(fragmentTree === undefined ? {} : { fragmentTree }),
        maxFragmentId: lastFragmentId,
        readerFeatureFlags: updatedFragments.length === 0
          ? current.manifest.readerFeatureFlags
          : current.manifest.readerFeatureFlags | 1n,
        writerFeatureFlags: updatedFragments.length === 0
          ? current.manifest.writerFeatureFlags
          : current.manifest.writerFeatureFlags | 1n,
        transactionFile,
        transactionSectionPosition: 0n,
      };
      const indexSection = await readIndexSectionBytes(storage, current, options.signal);
      const manifestBytes = writeLanceManifestFile(manifest, {
        transactionFile,
        inlineTransaction: transaction,
        preserveExistingManifest: current.manifest,
        ...(fragmentTree === undefined ? {
          appendedFragments: newFragments,
          updatedFragments,
          rewrittenFragmentGroups: removedFragmentIds.map((fragmentId) => ({
            oldFragments: [current.manifest.fragments.find((fragment) => fragment.id === fragmentId)!],
            newFragments: [],
          })),
        } : {}),
        ...(indexSection === undefined ? {} : { indexSection }),
      });
      const naming = parseLanceExternalManifestPath(current.manifestPath)?.naming ?? 'inverted';
      options.signal?.throwIfAborted();
      mayBePublished = true;
      if (await publishLanceManifest(storage, nextVersion, naming, manifestBytes, options)) {
        return openPublishedLanceDataset(storage, openOptions, nextVersion);
      }
      mayBePublished = false;
      await discardUnreferencedLanceFiles(storage, stagedPaths.slice(attemptStart));
      stagedPaths.length = attemptStart;

      const latest = await openWritableLanceDataset(storage, openOptions);
      if (latest.version <= current.version) {
        throw new LanceError('CONFLICT', 'The next Lance manifest version already exists');
      }
      requireUnchangedVersion(options.expectedVersion);
      if (retries >= maxCommitRetries) {
        throw new LanceError('CONFLICT', 'Update could not commit within the configured retry limit');
      }
      await assertAppendDeleteCompatibleCommits(storage, current.version, latest.version, openOptions);
      assertRebaseSchemaUnchanged(originalManifest, latest.manifest);
      for (const patch of staged) {
        const latestFragment = latest.manifest.fragments.find((fragment) => fragment.id === patch.fragmentId);
        if (!fragmentsMatchExceptDeletion(patch.sourceFragment, latestFragment)) {
          throw new LanceError('CONFLICT', 'Row update source fragment changed during a concurrent commit');
        }
      }
      current = latest;
      retries += 1;
    }
  } finally {
    if (!mayBePublished) await discardUnreferencedLanceFiles(storage, stagedPaths);
  }
}
