import { LanceError } from '../errors.js';
import { TopK } from '../top-k.js';
import { fuseLanceRanks, type LanceHybridQuery, type LanceHybridSearchOptions } from './hybrid-search.js';
import { decodeLanceJsonText } from './jsonb.js';
import { parseLanceDecimalType } from '../file/decimal.js';
import { encodeFloat16 } from '../file/float16.js';
import { fixedSizeListItemNullability } from '../file/fixed-size-list.js';
import {
  decimal as makeDecimal, field as makeField, schema as makeSchema, struct,
  timestamp as makeTimestamp, RecordBatch, Table as ArrowTable, vectorFromArray, vectorFromBuffers,
  type Schema as ArrowSchema, type VectorBuffers,
  type DataType as ArrowDataType, type Vector as ArrowVector,
} from 'arrow-typescript';
import {
  copyEncodedLanceManifestFields,
  countManifestRows,
  getLanceManifestFragmentOverlays,
  getLanceManifestOverlayCoverage,
  validateLanceInlineDeletionMetadata,
  validateLanceRowLineageMetadata,
  type LanceManifest,
  type LanceManifestDataOverlay,
} from './manifest.js';
import { collectLanceOverlayTouchedOffsets } from './overlay-invalidation.js';
import type { LanceFieldDescriptor } from '../file/descriptor.js';
import {
  parseLanceRowDatasetVersionSequence,
  parseLanceRowIdSequence,
} from './row-lineage.js';
import {
  readLanceFragmentTreeFragments,
  type LanceV1FragmentTreeLeafSchemaResolver,
} from './fragment-tree-reader.js';
import {
  readLanceManifestFile,
  type ReadLanceManifestOptions,
} from './manifest-file.js';
import {
  findLatestLanceManifest,
  parseLanceExternalManifestPath,
  type LanceManifestPath,
} from './version-path.js';
import {
  resolveExternalManifestPath,
  type LanceExternalManifestStore,
} from './external-manifest-store.js';
import { resolveLanceDatasetReference } from './references.js';
import {
  readLanceIndexSection,
  translateLanceIndexRowAddress,
  validateLanceIndexAliases,
  validateLanceIndexFeatures,
  type LanceIndexMetadata,
} from './index-section.js';
import type { LanceStorage } from '../io/storage.js';
import { readableStorageForLanceBranch } from '../io/branch-storage.js';
import type { LanceManifestDataFile, LanceManifestFragment } from './manifest.js';
import { DEFAULT_MAX_MATERIALIZED_PAGE_ROWS, LanceFileReader } from '../file/reader.js';
import { LanceV1FileReader } from '../file/v1-reader.js';
import type { LancePageMetadata } from '../file/column-metadata.js';
import {
  DEFAULT_MAX_DECOMPRESSED_BUFFER_BYTES,
  type LanceCompressionCodecs,
} from '../file/compression.js';
import {
  decodeLegacyListPageRanges,
  DenseFloatPage,
  readFixedSizeListPage,
  legacyListPageItemCount,
  validateLegacySimpleStructColumn,
  type LancePrimitiveLevelItem,
  type LancePrimitiveLevelPage,
  type LancePrimitiveValue,
  type LanceRepDefLayer,
  type LancePackedStructField,
  type LanceLegacyListPageRanges,
  isVariableWidthType,
  lancePageLogicalRowCount,
} from '../file/primitive-reader.js';
import { primitiveByteWidth } from '../file/primitive-reader.js';
import { readExact, type RandomAccessFile } from '../io/random-access-file.js';
import {
  parseLanceArrowDeletionVector,
  parseLanceRoaringDeletionVector,
  type LanceDeletionVector,
} from './deletion-vector.js';
import {
  assertScalarPredicate,
  lanceScalarPredicateExpressionLeaves,
  matchesLanceScalarPredicate,
  matchesLanceScalarPredicateExpression,
  type LanceScalarPredicateExpression,
  type LanceScalarPredicate,
  type LanceScalarPredicateExpressionLeaf,
} from './scalar-predicate.js';
import {
  readLanceZoneMapCandidateIntervals,
  type LanceCandidateInterval,
} from './zone-map-query.js';
import { readLanceBTreeCandidateIntervals } from './btree-query.js';
import { readLanceBitmapCandidateIntervals } from './bitmap-query.js';
import { readLanceBloomFilterCandidateIntervals } from './bloomfilter-query.js';
import { readFiniteVector } from './vector-math.js';
import {
  LanceVectorTopK,
  lanceVectorDistance,
  readLanceIvfFlatCandidates,
  type LanceVectorCandidate,
  type LanceVectorMetric,
  type LanceVectorQuery,
  type LanceVectorSearchOptions,
} from './vector-index-search.js';
import {
  isLanceInvertedIndexDetails,
  readLanceFtsIndex,
  type LanceFtsQuery,
  type LanceFtsSearchOptions,
  type LanceFtsSearchPage,
  type LanceFtsSearchPageOptions,
} from './fts-index-search.js';
import {
  compareLanceFtsSearchOrder,
  decodeLanceFtsSearchAfter,
  encodeLanceFtsSearchAfter,
  fingerprintLanceFtsSearch,
} from './fts-search-after.js';
import { tokenizeLanceBaseText, type LanceFtsTokenizerOptions } from './fts-tokenizer.js';
import { MAX_NESTED_REPEATED_FIELD_DEPTH } from '../structure-limits.js';

export const DEFAULT_MAX_DELETION_FILE_BYTES = 256 * 1024 * 1024;

export interface OpenLanceDatasetOptions extends ReadLanceManifestOptions {
  readonly version?: bigint;
  readonly branch?: string;
  readonly tag?: string;
  readonly externalManifestStore?: LanceExternalManifestStore;
  readonly maxDeletionFileBytes?: number;
  readonly maxMaterializedPageRows?: number;
  /** Maximum decompressed size of one buffer. Defaults to 512 MiB. */
  readonly maxDecompressedBufferBytes?: number;
  readonly compressionCodecs?: LanceCompressionCodecs;
  readonly enableUnstableDataOverlayFiles?: boolean;
  readonly enableUnstableFragmentTrees?: boolean;
  readonly resolveFragmentTreeLeafSchema?: LanceV1FragmentTreeLeafSchemaResolver;
  readonly enableUnstableFileVersion23?: boolean;
}

export interface ScanPrimitiveColumnOptions {
  readonly signal?: AbortSignal;
  readonly jsonOutput?: 'text' | 'large_text' | 'binary';
}

type LanceJsonOutput = NonNullable<ScanPrimitiveColumnOptions['jsonOutput']>;

function resolveJsonOutput(value: unknown): LanceJsonOutput {
  if (value === undefined) return 'text';
  if (value === 'text' || value === 'large_text' || value === 'binary') return value;
  throw new LanceError('INVALID_ARGUMENT', 'JSON scan output must be text, large_text, or binary');
}

export interface ScanBatchesOptions extends ScanPrimitiveColumnOptions {
  readonly batchSize?: number;
  /** Approximate target size, in bytes, for each output Arrow batch. */
  readonly batchSizeBytes?: number;
  readonly predicate?: LanceScalarPredicate;
  readonly filter?: LanceScalarPredicateExpression;
}

export interface LanceScanBatchWithRowIndices {
  readonly batch: RecordBatch;
  readonly rowIndices: readonly bigint[];
}

export interface LanceScanList extends ReadonlyArray<LanceScanValue> {}

export interface LanceScanStruct {
  readonly [name: string]: LanceScanValue;
}

export type LanceScanValue = LancePrimitiveValue | LanceScanList | LanceScanStruct;

interface LanceSelectedStructRows {
  readonly values: Map<bigint, LanceScanValue>;
  readonly validities: Map<number, Map<bigint, boolean>>;
}

interface LanceLegacySelectedListRowRange {
  readonly start: bigint;
  readonly end: bigint;
  readonly isNull: boolean;
}

const EMPTY_DELETION_VECTOR: LanceDeletionVector = Object.freeze({
  cardinality: 0n,
  has: () => false,
  values: () => [],
});

const ROW_LINEAGE_FIELDS = new Map<number, LanceFieldDescriptor>([
  [-3, {
    id: -3,
    parentId: -1,
    name: '_rowid',
    logicalType: 'uint64',
    nullable: false,
    kind: 'leaf',
    metadata: new Map(),
  }],
  [-4, {
    id: -4,
    parentId: -1,
    name: '_row_created_at_version',
    logicalType: 'uint64',
    nullable: false,
    kind: 'leaf',
    metadata: new Map(),
  }],
  [-5, {
    id: -5,
    parentId: -1,
    name: '_row_last_updated_at_version',
    logicalType: 'uint64',
    nullable: false,
    kind: 'leaf',
    metadata: new Map(),
  }],
]);

function scanField(
  fields: readonly LanceFieldDescriptor[],
  fieldId: number,
): LanceFieldDescriptor | undefined {
  return fields.find((field) => field.id === fieldId) ?? ROW_LINEAGE_FIELDS.get(fieldId);
}

function rowLineageUint64(value: LancePrimitiveValue): bigint {
  if (typeof value === 'bigint' && value >= 0n && value <= 0xffff_ffff_ffff_ffffn) return value;
  if (typeof value === 'number' && Number.isSafeInteger(value) && value >= 0) return BigInt(value);
  throw new LanceError('CORRUPT_FILE', 'Lance row-lineage column contains a null or invalid uint64 value');
}

function listChildField(
  field: LanceManifest['fields'][number],
  fields: readonly LanceManifest['fields'][number][],
): LanceManifest['fields'][number] {
  const children = fields.filter((candidate) => candidate.parentId === field.id);
  if (children.length !== 1 || (children[0]!.kind !== 'leaf' && children[0]!.kind !== 'repeated' &&
      !(children[0]!.kind === 'parent' && children[0]!.logicalType === 'struct'))) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'List scans require one primitive, nested-list, or Struct child at each level');
  }
  return children[0]!;
}

function isListLogicalType(logicalType: string): boolean {
  return logicalType === 'list' || logicalType === 'large_list' ||
    logicalType === 'list.struct' || logicalType === 'large_list.struct';
}

function isLargeListLogicalType(logicalType: string): boolean {
  return logicalType === 'large_list' || logicalType === 'large_list.struct';
}

interface FixedSizeListType {
  readonly itemType: string;
  readonly dimension: number;
}

function fixedSizeListType(logicalType: string): FixedSizeListType | undefined {
  const match = /^fixed_size_list:(.+):(\d+)$/u.exec(logicalType);
  if (match === null) return undefined;
  const dimension = Number(match[2]);
  if (!Number.isSafeInteger(dimension) || dimension < 1) {
    throw new LanceError('CORRUPT_FILE', 'FixedSizeList dimension must be a positive safe integer');
  }
  return { itemType: match[1]!, dimension };
}

// Save exactly the coordinates we validated before a scan can yield to its caller.
function vectorQueryValues(query: LanceVectorQuery, dimension?: number): readonly number[] {
  if ((!Array.isArray(query) && !(query instanceof Float32Array) && !(query instanceof Float64Array)) ||
      (dimension !== undefined && query.length !== dimension)) {
    throw new LanceError('INVALID_ARGUMENT', dimension === undefined
      ? 'Vector query must be an array of finite numbers'
      : `Each vector query must contain ${dimension} finite numbers`);
  }
  const values: number[] = [];
  const length = query.length;
  for (let i = 0; i < length; i++) {
    const value = query[i];
    if (typeof value !== 'number' || !Number.isFinite(value)) {
      throw new LanceError('INVALID_ARGUMENT', `Vector query requires a finite number at position ${i}`);
    }
    values.push(value);
  }
  return values;
}

function vectorCandidateLimit(k: number, factor: number | undefined): number {
  if (factor === undefined) return k;
  const limit = k * factor;
  if (!Number.isSafeInteger(factor) || factor < 1 || !Number.isSafeInteger(limit) || limit > 1_000_000) {
    throw new LanceError('INVALID_ARGUMENT', 'Vector search refineFactor must be a positive integer with k * refineFactor at most 1000000');
  }
  return limit;
}

function isSupportedRecursiveMapValueLeafType(logicalType: string): boolean {
  let itemType = logicalType;
  let isFixedSizeList = false;
  while (fixedSizeListType(itemType) !== undefined) {
    isFixedSizeList = true;
    itemType = fixedSizeListType(itemType)!.itemType;
  }
  if (itemType === 'null') return !isFixedSizeList;
  if (isVariableWidthType(itemType)) return !isFixedSizeList;
  try {
    primitiveByteWidth(itemType);
    return true;
  } catch {
    return false;
  }
}

const PACKED_STRUCT_METADATA_KEY = 'lance-encoding:packed';
const BLOB_EXTENSION_METADATA_KEY = 'ARROW:extension:name';
const BLOB_EXTENSION_NAME = 'lance.blob.v2';
const BLOB_DESCRIPTOR_METADATA_KEY = 'lance-encoding:blob';

function fieldMetadataText(
  field: LanceManifest['fields'][number],
  key: string,
): string | undefined {
  const value = field.metadata.get(key);
  return value === undefined ? undefined : new TextDecoder().decode(value);
}

function isBlobField(field: LanceManifest['fields'][number]): boolean {
  return field.kind === 'parent' && field.logicalType === 'struct' &&
    fieldMetadataText(field, BLOB_EXTENSION_METADATA_KEY) === BLOB_EXTENSION_NAME;
}

function isPackedStructRootField(field: LanceManifest['fields'][number]): boolean {
  return field.kind === 'parent' && field.logicalType === 'struct' && field.parentId === -1 &&
    field.metadata.has(PACKED_STRUCT_METADATA_KEY);
}

function isPackedStructChild(
  field: LanceManifest['fields'][number],
  fields: readonly LanceManifest['fields'][number][],
  fileMinorVersion: number,
  depth = 0,
): boolean {
  if (depth > 32) {
    return false;
  }
  if (field.kind === 'parent' && field.logicalType === 'struct') {
    if (fileMinorVersion < 2 && !isPackedStructRootField(field)) return false;
    const children = structChildFields(field, fields);
    return children.length > 0 && children.every((child) =>
      isPackedStructChild(child, fields, fileMinorVersion, depth + 1));
  }
  if (field.kind !== 'leaf' || fields.some((candidate) => candidate.parentId === field.id)) return false;
  if (fixedSizeListType(field.logicalType) !== undefined) {
    if (fileMinorVersion === 1) return false;
    let itemType = field.logicalType;
    while (fixedSizeListType(itemType) !== undefined) {
      itemType = fixedSizeListType(itemType)!.itemType;
    }
    if (itemType === 'null' || itemType === 'string' || itemType === 'large_string' ||
        itemType === 'binary' || itemType === 'large_binary' || itemType === 'json') {
      return false;
    }
    try {
      primitiveByteWidth(itemType);
      return true;
    } catch {
      return false;
    }
  }
  if (field.logicalType === 'string' || field.logicalType === 'large_string' ||
    field.logicalType === 'binary' || field.logicalType === 'large_binary' || field.logicalType === 'json') {
    return fileMinorVersion >= 2;
  }
  try {
    primitiveByteWidth(field.logicalType);
    return true;
  } catch {
    return false;
  }
}

function structChildFields(
  field: LanceManifest['fields'][number],
  fields: readonly LanceManifest['fields'][number][],
): readonly LanceManifest['fields'][number][] {
  if (field.kind !== 'parent' || field.logicalType !== 'struct') {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Struct scans require struct parent fields');
  }
  return fields.filter((candidate) => candidate.parentId === field.id);
}

function mapEntriesField(
  field: LanceManifest['fields'][number],
  fields: readonly LanceManifest['fields'][number][],
): LanceManifest['fields'][number] {
  const children = fields.filter((candidate) => candidate.parentId === field.id);
  const entries = children[0];
  if (field.kind !== 'repeated' || field.logicalType !== 'map' || children.length !== 1 ||
      entries?.kind !== 'parent' || entries.logicalType !== 'struct' || entries.nullable) {
    throw new LanceError('CORRUPT_FILE', 'Map field must contain one non-nullable entries Struct');
  }
  return entries;
}

function dataFileForField(
  fragment: LanceManifestFragment,
  field: LanceManifest['fields'][number],
  fields: readonly LanceManifest['fields'][number][],
): LanceManifestDataFile | undefined {
  const direct = fragment.files.find((file) => file.fieldIds.includes(field.id));
  if (direct !== undefined) return direct;
  const packedRoot = packedStructFieldPath(field, fields)?.[0];
  if (packedRoot !== undefined && packedRoot.id !== field.id) {
    return fragment.files.find((file) => file.fieldIds.includes(packedRoot.id));
  }
  if (field.kind === 'leaf') return undefined;

  // Lance 2.1+ files can list only physical leaves in their field mappings.
  const fieldsById = new Map(fields.map((candidate) => [candidate.id, candidate]));
  return fragment.files.find((file) => file.fileMajorVersion === 2 && file.fileMinorVersion >= 1 &&
    file.fieldIds.some((id) => {
      let current = fieldsById.get(id);
      while (current !== undefined && current.parentId !== -1) {
        if (current.parentId === field.id) return true;
        current = fieldsById.get(current.parentId);
      }
      return false;
    }));
}

function nonLeafColumnIndex(file: LanceManifestDataFile, fieldId: number): number | undefined {
  const index = file.fieldIds.indexOf(fieldId);
  if (index >= 0) return file.columnIndices[index];
  return file.fileMajorVersion === 2 && file.fileMinorVersion >= 1 ? -1 : undefined;
}

function missingMapValueFields(
  file: LanceManifestDataFile,
  storedFields: ReadonlyMap<number, LanceManifest['fields'][number]>,
  expectedFields: readonly LanceManifest['fields'][number][],
  valueField: LanceManifest['fields'][number],
): ReadonlySet<number> {
  // A missing nullable subtree is supplied as null when reading an older file.
  const expectedById = new Map(expectedFields.map((field) => [field.id, field]));
  const missing = new Set<number>();
  for (const expected of expectedFields) {
    const stored = storedFields.get(expected.id);
    if (stored !== undefined) {
      if (stored.kind !== expected.kind || stored.parentId !== expected.parentId ||
          stored.logicalType !== expected.logicalType || stored.nullable !== expected.nullable ||
          !fixedSizeListItemNullabilityMatches(expected, stored) ||
          (expectedById.has(expected.parentId) && !storedFields.has(expected.parentId))) {
        throw new LanceError('CORRUPT_FILE', 'Data file schema does not match its Map fields');
      }
      continue;
    }
    let ancestor = expectedById.get(expected.parentId);
    const visited = new Set<number>();
    while (ancestor !== undefined && ancestor.id !== valueField.id && !visited.has(ancestor.id)) {
      visited.add(ancestor.id);
      ancestor = expectedById.get(ancestor.parentId);
    }
    if (ancestor?.id !== valueField.id || (storedFields.has(expected.parentId) && !expected.nullable) ||
        file.fieldIds.includes(expected.id)) {
      throw new LanceError('CORRUPT_FILE', 'Data file schema does not match its Map fields');
    }
    missing.add(expected.id);
  }
  return missing;
}

function evolvedValueCompletion(
  root: LanceManifest['fields'][number],
  fields: readonly LanceManifest['fields'][number][],
  missing: ReadonlySet<number>,
): (value: LanceScanValue) => LanceScanValue {
  if (missing.size === 0) return (value) => value;
  const byId = new Map(fields.map((field) => [field.id, field]));
  const affected = new Set([...missing, root.id]);
  for (const id of missing) {
    let parent = byId.get(byId.get(id)!.parentId);
    while (parent !== undefined && parent.id !== root.id) {
      affected.add(parent.id);
      parent = byId.get(parent.parentId);
    }
  }
  const childrenByParent = new Map<number, LanceManifest['fields'][number][]>();
  for (const field of fields) {
    if (!affected.has(field.id) || field.id === root.id) continue;
    const children = childrenByParent.get(field.parentId) ?? [];
    children.push(field);
    childrenByParent.set(field.parentId, children);
  }
  const complete = (field: LanceManifest['fields'][number], value: LanceScanValue): LanceScanValue => {
    if (missing.has(field.id)) return null;
    if (value === null || !affected.has(field.id)) return value;
    const children = childrenByParent.get(field.id) ?? [];
    if (field.kind === 'repeated') {
      if (!Array.isArray(value) || children.length !== 1) {
        throw new LanceError('CORRUPT_FILE', 'Value does not match its evolved schema');
      }
      return value.map((item) => complete(children[0]!, item));
    }
    if (field.kind !== 'parent' || typeof value !== 'object' || Array.isArray(value) || value instanceof Uint8Array) {
      throw new LanceError('CORRUPT_FILE', 'Value does not match its evolved schema');
    }
    const result: Record<string, LanceScanValue> = { ...(value as LanceScanStruct) };
    for (const child of children) {
      const childValue = result[child.name];
      if (!missing.has(child.id) && childValue === undefined) {
        throw new LanceError('CORRUPT_FILE', 'Value is missing an existing Struct field');
      }
      result[child.name] = complete(child, childValue ?? null);
    }
    return result;
  };
  return (value) => complete(root, value);
}

function fieldColumnIndex(
  file: LanceManifestDataFile,
  field: LanceManifest['fields'][number],
  fields: readonly LanceManifest['fields'][number][],
): number | undefined {
  const index = file.fieldIds.indexOf(field.id);
  if (index >= 0) {
    // V1 files identify columns by field ID and do not store column indices.
    return file.columnIndices[index] ?? (file.fileMajorVersion === 0 ? index : undefined);
  }
  const root = packedStructFieldPath(field, fields)?.[0];
  if (root !== undefined && root.id !== field.id) {
    const rootIndex = file.fieldIds.indexOf(root.id);
    const rootColumn = rootIndex < 0 ? undefined : file.columnIndices[rootIndex];
    if (rootColumn !== undefined && rootColumn >= 0) return -1;
  }
  return field.kind === 'leaf' ? undefined : nonLeafColumnIndex(file, field.id);
}

function packedStructMappingsMatch(
  file: LanceManifestDataFile,
  fields: readonly LanceManifest['fields'][number][],
  rootColumn: number,
): boolean {
  return fields.every((field, index) => {
    const mappingIndex = file.fieldIds.indexOf(field.id);
    if (mappingIndex < 0) return index !== 0;
    return file.columnIndices[mappingIndex] === (index === 0 ? rootColumn : -1);
  });
}

function validateBlobLogicalSchema(
  field: LanceManifest['fields'][number],
  fields: readonly LanceManifest['fields'][number][],
): void {
  if (!isBlobField(field)) {
    throw new LanceError('INVALID_ARGUMENT', `Field ${field.name} is not a Blob v2 field`);
  }
  const children = structChildFields(field, fields);
  const minimal = children.length === 2;
  const complete = children.length === 4;
  if (!minimal && !complete) {
    throw new LanceError('CORRUPT_FILE', `Blob v2 field ${field.name} has an invalid child schema`);
  }
  const expected = complete
    ? [
      ['data', 'large_binary', true],
      ['uri', 'string', true],
      ['position', 'uint64', undefined],
      ['size', 'uint64', undefined],
    ] as const
    : [
      ['data', 'large_binary', true],
      ['uri', 'string', true],
    ] as const;
  for (let index = 0; index < expected.length; index += 1) {
    const child = children[index]!;
    const [name, logicalType, nullable] = expected[index]!;
    if (child.kind !== 'leaf' || child.name !== name || child.logicalType !== logicalType ||
        (nullable !== undefined && child.nullable !== nullable)) {
      throw new LanceError('CORRUPT_FILE', `Blob v2 field ${field.name} has an invalid child schema`);
    }
  }
}

function blobDescriptorFields(
  root: LanceManifest['fields'][number],
  fileFields: readonly LanceManifest['fields'][number][],
): LancePackedStructField[] {
  if (root.kind !== 'parent' || root.logicalType !== 'struct' ||
      fieldMetadataText(root, BLOB_DESCRIPTOR_METADATA_KEY) !== 'true' ||
      fieldMetadataText(root, PACKED_STRUCT_METADATA_KEY) !== 'true') {
    throw new LanceError('CORRUPT_FILE', 'Blob data-file field is not a packed Blob descriptor');
  }
  const children = fileFields.filter((field) => field.parentId === root.id);
  const expected = [
    ['kind', 'uint8'],
    ['position', 'uint64'],
    ['size', 'uint64'],
    ['blob_id', 'uint32'],
    ['blob_uri', 'string'],
  ] as const;
  if (children.length !== expected.length) {
    throw new LanceError('CORRUPT_FILE', 'Blob descriptor must contain exactly five children');
  }
  return children.map((child, index) => {
    const [name, logicalType] = expected[index]!;
    if (child.kind !== 'leaf' || child.name !== name || child.logicalType !== logicalType) {
      throw new LanceError('CORRUPT_FILE', 'Blob descriptor children do not match the required schema');
    }
    return { name, logicalType, nullable: child.nullable };
  });
}

function validateBlobRelativeUri(uri: string, label: string): string {
  if (uri.length === 0 || uri.includes('://') || uri.includes('\\') || uri.startsWith('/') ||
      uri.endsWith('/') || uri.split('/').some((segment) =>
        segment.length === 0 || segment === '.' || segment === '..')) {
    throw new LanceError('CORRUPT_FILE', `${label} must be a canonical relative POSIX path`);
  }
  return uri;
}

function blobSidecarName(blobId: number): string {
  if (!Number.isInteger(blobId) || blobId <= 0 || blobId > 0xffff_ffff) {
    throw new LanceError('CORRUPT_FILE', 'Blob sidecar id must be a non-zero uint32');
  }
  const encodedId = Array.from({ length: 32 }, (_, bit) =>
    ((BigInt(blobId) >> BigInt(bit)) & 1n).toString()).join('');
  return `${encodedId}.blob`;
}

const MAX_BLOB_UINT64 = (1n << 64n) - 1n;

function blobUnsigned(value: LanceScanValue | undefined, label: string, maximum = MAX_BLOB_UINT64): bigint {
  const parsed = typeof value === 'bigint'
    ? value
    : typeof value === 'number' && Number.isSafeInteger(value)
      ? BigInt(value)
      : undefined;
  if (parsed === undefined || parsed < 0n || parsed > maximum) {
    throw new LanceError('CORRUPT_FILE', `Blob ${label} must be an unsigned integer in range`);
  }
  return parsed;
}

function safeBlobReadLength(value: bigint): number {
  if (value > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Blob payload is too large for this runtime');
  }
  return Number(value);
}

function packedStructReaderFields(
  field: LanceManifest['fields'][number],
  fields: readonly LanceManifest['fields'][number][],
  depth = 0,
): LancePackedStructField[] {
  if (depth > 32) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Packed Struct nesting exceeds the supported depth');
  }
  const children = field.kind === 'parent' && field.logicalType === 'struct'
    ? structChildFields(field, fields)
    : [];
  return children.map((child) => ({
    name: child.name,
    logicalType: child.logicalType,
    nullable: child.nullable,
    ...(child.logicalType.startsWith('fixed_size_list:')
      ? { fixedSizeListItemNullability: fixedSizeListItemNullability(child.logicalType, child.metadata) }
      : {}),
    ...(child.kind === 'parent' && child.logicalType === 'struct'
      ? { children: packedStructReaderFields(child, fields, depth + 1) }
      : {}),
  }));
}

function packedStructFieldPath(
  field: LanceManifest['fields'][number],
  fields: readonly LanceManifest['fields'][number][],
): readonly LanceManifest['fields'][number][] | undefined {
  const path = [field];
  let current = field;
  while (current.parentId !== -1) {
    const parent = fields.find((candidate) => candidate.id === current.parentId);
    if (parent === undefined) return undefined;
    path.unshift(parent);
    current = parent;
  }
  return isPackedStructRootField(path[0]!) ? path : undefined;
}

function packedStructSchemaFields(
  field: LanceManifest['fields'][number],
  fields: readonly LanceManifest['fields'][number][],
  depth = 0,
): LanceManifest['fields'][number][] {
  if (depth > 32) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Packed Struct nesting exceeds the supported depth');
  }
  const result = [field];
  if (field.kind === 'parent' && field.logicalType === 'struct') {
    for (const child of structChildFields(field, fields)) {
      result.push(...packedStructSchemaFields(child, fields, depth + 1));
    }
  }
  return result;
}

interface LanceMapStructLeafPath {
  readonly field: LanceManifest['fields'][number];
  /** Struct fields ordered from the leaf's immediate parent out to the Map value. */
  readonly ancestors: readonly LanceManifest['fields'][number][];
}

interface LanceMapStructNestedLeafPath extends LanceMapStructLeafPath {
  /** Struct, List, and Map containers ordered from the Map through the leaf parent. */
  readonly containers: readonly LanceManifest['fields'][number][];
}

interface LanceListStructBlobPath extends LanceMapStructLeafPath {
  /** Struct and List containers ordered from the containing Struct to the Blob parent. */
  readonly containers: readonly LanceManifest['fields'][number][];
}

interface LanceRecursiveMapNode {
  readonly field: LanceManifest['fields'][number];
  readonly entries: LanceManifest['fields'][number];
  readonly key: LanceManifest['fields'][number];
  readonly value: LanceManifest['fields'][number];
  readonly path: readonly LanceManifest['fields'][number][];
  readonly repeatedPath: readonly LanceManifest['fields'][number][];
  readonly valueListFields?: readonly LanceManifest['fields'][number][];
  readonly childMapListFields?: readonly LanceManifest['fields'][number][];
  readonly valueLeaf?: LanceManifest['fields'][number];
  readonly valueStructLeaves?: readonly LanceMapStructLeafPath[];
  readonly valueStructNestedLeaves?: readonly LanceListStructPrimitivePath[];
  readonly childMap?: LanceRecursiveMapNode;
}

interface LanceRecursiveMapLeafPath {
  readonly field: LanceManifest['fields'][number];
  readonly mapFields: readonly LanceManifest['fields'][number][];
  readonly listFields: readonly LanceManifest['fields'][number][];
  readonly repeatedFields: readonly LanceManifest['fields'][number][];
  readonly structFields: readonly LanceManifest['fields'][number][];
  readonly interleavedContainers?: readonly LanceManifest['fields'][number][];
}

interface LanceListMapEntryLayer {
  readonly mapField: LanceManifest['fields'][number];
  readonly entries: LanceManifest['fields'][number];
  readonly key: LanceManifest['fields'][number];
  readonly value: LanceManifest['fields'][number];
  readonly role: 'key' | 'value';
}

interface LanceListMapEntryPath {
  readonly mapFields: readonly LanceListMapEntryLayer[];
}

function recursiveMapNode(
  field: LanceManifest['fields'][number],
  fields: readonly LanceManifest['fields'][number][],
  parentPath: readonly LanceManifest['fields'][number][] = [],
  allowMapsInValueLists = false,
  parentRepeatedPath: readonly LanceManifest['fields'][number][] = [],
  parentContainers: readonly LanceManifest['fields'][number][] = [],
): LanceRecursiveMapNode {
  if (field.kind !== 'repeated' || field.logicalType !== 'map') {
    throw new LanceError('CORRUPT_FILE', 'Recursive Map values require nested Map fields');
  }
  const mapFields = fields.filter((candidate) => candidate.parentId === field.id);
  const entries = mapFields[0];
  if (mapFields.length !== 1 || entries?.kind !== 'parent' ||
      entries.logicalType !== 'struct' || entries.nullable) {
    throw new LanceError('CORRUPT_FILE', 'Map field must contain one non-nullable entries Struct');
  }
  const entryFields = fields.filter((candidate) => candidate.parentId === entries.id);
  const key = entryFields[0];
  const value = entryFields[1];
  if (entryFields.length !== 2 || key?.kind !== 'leaf' || key.name !== 'key' || key.nullable ||
      value === undefined || value.name !== 'value' || fixedSizeListType(key.logicalType) !== undefined ||
      key.logicalType === 'null') {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Recursive Map scans require primitive non-nullable keys and one value field');
  }
  if (key.logicalType !== 'null' && !isVariableWidthType(key.logicalType)) {
    try {
      primitiveByteWidth(key.logicalType);
    } catch {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Recursive Map scans require supported primitive keys and values');
    }
  }
  const path = [...parentPath, field];
  const repeatedPath = [...parentRepeatedPath, field];
  const containers = [...parentContainers, field, entries];
  let childMap: LanceRecursiveMapNode | undefined;
  let childMapListFields: LanceManifest['fields'][number][] | undefined;
  let valueListFields: LanceManifest['fields'][number][] | undefined;
  let valueLeaf: LanceManifest['fields'][number] | undefined;
  let valueStructLeaves: readonly LanceMapStructLeafPath[] | undefined;
  let valueStructNestedLeaves: readonly LanceListStructPrimitivePath[] | undefined;
  if (value.kind === 'repeated' && value.logicalType === 'map') {
    if (repeatedPath.length >= MAX_NESTED_REPEATED_FIELD_DEPTH) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Recursive Map nesting exceeds the supported depth');
    }
    childMap = recursiveMapNode(value, fields, path, allowMapsInValueLists, repeatedPath, containers);
  } else if (value.kind === 'parent' && value.logicalType === 'struct') {
    if (isBlobField(value)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Recursive Map Blob values require a packed Blob scan path');
    }
    valueStructLeaves = mapStructLeafPaths(value, fields, {
      skipBlobFields: true,
      allowFixedSizeListLeaves: true,
    });
    const directLeafIds = new Set(valueStructLeaves.map((path) => path.field.id));
    valueStructNestedLeaves = listStructPrimitiveLeafPaths(value, fields, containers, {
      allowFixedSizeListLeaves: true,
      allowNestedMaps: true,
    }).filter((path) => !directLeafIds.has(path.field.id));
    if (valueStructLeaves.length === 0 && valueStructNestedLeaves.length === 0) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Recursive Map Struct values require primitive leaves');
    }
    if (valueStructLeaves.length === 0) valueStructLeaves = undefined;
  } else if (value.kind === 'leaf') {
    if (!isSupportedRecursiveMapValueLeafType(value.logicalType)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Recursive Map values require supported primitive or FixedSizeList leaves');
    }
    valueLeaf = value;
  } else if (value.kind === 'repeated') {
    valueListFields = [];
    let current = value;
    for (let depth = 0; depth < MAX_NESTED_REPEATED_FIELD_DEPTH; depth += 1) {
      if (current.kind !== 'repeated' ||
          !isListLogicalType(current.logicalType)) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Recursive Map scan paths exceed the supported nesting depth');
      }
      valueListFields.push(current);
      const listChildren = fields.filter((candidate) => candidate.parentId === current.id);
      if (listChildren.length !== 1) {
        throw new LanceError('CORRUPT_FILE', `Recursive Map value List ${current.id} must have one child`);
      }
      const listChild = listChildren[0]!;
      if (listChild.kind === 'leaf') {
        if (!isSupportedRecursiveMapValueLeafType(listChild.logicalType)) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'Recursive Map List values require supported primitive or FixedSizeList leaves');
        }
        valueLeaf = listChild;
        break;
      }
      if (listChild.kind === 'parent' && listChild.logicalType === 'struct') {
        valueStructNestedLeaves = listStructPrimitiveLeafPaths(
          listChild, fields, [...containers, ...valueListFields],
          { allowFixedSizeListLeaves: true, allowNestedMaps: true, includeMapLeaves: true },
        );
        if (valueStructNestedLeaves.length === 0) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'Recursive Map List Struct values require primitive leaves');
        }
        valueListFields = undefined;
        break;
      }
      if (listChild.kind === 'repeated' && listChild.logicalType === 'map') {
        if (!allowMapsInValueLists) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'Maps nested in List values are not supported in this context');
        }
        childMapListFields = valueListFields;
        childMap = recursiveMapNode(
          listChild,
          fields,
          path,
          allowMapsInValueLists,
          [...repeatedPath, ...valueListFields],
          [...containers, ...valueListFields],
        );
        valueListFields = undefined;
        break;
      }
      if (listChild.kind !== 'repeated' || depth === MAX_NESTED_REPEATED_FIELD_DEPTH - 1) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Recursive Map scan paths exceed the supported nesting depth');
      }
      current = listChild;
    }
    if (valueLeaf === undefined && childMap === undefined && valueStructNestedLeaves === undefined) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Recursive Map values require a primitive List leaf');
    }
  } else {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Recursive Map values require nested Maps or primitive Lists');
  }
  if (repeatedPath.length + (valueListFields?.length ?? 0) > MAX_NESTED_REPEATED_FIELD_DEPTH) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Recursive Map paths exceed the supported nesting depth');
  }
  return {
    field,
    entries,
    key,
    value,
    path,
    repeatedPath,
    ...(valueListFields === undefined ? {} : { valueListFields }),
    ...(childMapListFields === undefined ? {} : { childMapListFields }),
    ...(valueLeaf === undefined ? {} : { valueLeaf }),
    ...(valueStructLeaves === undefined ? {} : { valueStructLeaves }),
    ...(valueStructNestedLeaves === undefined || valueStructNestedLeaves.length === 0
      ? {} : { valueStructNestedLeaves }),
    ...(childMap === undefined ? {} : { childMap }),
  };
}

function recursiveMapLeafPaths(node: LanceRecursiveMapNode): LanceRecursiveMapLeafPath[] {
  const leaves: LanceRecursiveMapLeafPath[] = [{
    field: node.key,
    mapFields: node.path,
    listFields: [],
    repeatedFields: node.repeatedPath,
    structFields: [],
  }];
  if (node.childMap !== undefined) {
    leaves.push(...recursiveMapLeafPaths(node.childMap));
  } else if (node.valueStructLeaves !== undefined || node.valueStructNestedLeaves !== undefined) {
    for (const path of node.valueStructLeaves ?? []) {
      leaves.push({
        field: path.field,
        mapFields: node.path,
        listFields: [],
        repeatedFields: node.repeatedPath,
        structFields: path.ancestors,
      });
    }
    for (const path of node.valueStructNestedLeaves ?? []) {
      leaves.push({
        field: path.field,
        mapFields: node.path,
        listFields: path.containers.filter((container) => container.kind === 'repeated'),
        repeatedFields: node.repeatedPath,
        structFields: [],
        interleavedContainers: path.containers,
      });
    }
  } else {
    leaves.push({
      field: node.valueLeaf ?? node.value,
      mapFields: node.path,
      listFields: node.valueListFields ?? [],
      repeatedFields: [...node.repeatedPath, ...(node.valueListFields ?? [])],
      structFields: [],
    });
  }
  return leaves;
}

function recursiveMapEntryLayers(
  node: LanceRecursiveMapNode,
  leaf: LanceManifest['fields'][number],
): readonly LanceListMapEntryLayer[] {
  const layers: LanceListMapEntryLayer[] = [];
  let current = node;
  for (let depth = 0; depth < 64; depth += 1) {
    const role = leaf.id === current.key.id ? 'key' : 'value';
    layers.push({
      mapField: current.field,
      entries: current.entries,
      key: current.key,
      value: current.value,
      role,
    });
    if (role === 'key' || current.childMap === undefined) {
      const matchesValueLeaf = (current.valueStructLeaves?.some((path) => path.field.id === leaf.id) ?? false) ||
        (current.valueStructNestedLeaves?.some((path) => path.field.id === leaf.id) ?? false) ||
        leaf.id === (current.valueLeaf ?? current.value).id;
      if (role === 'value' && !matchesValueLeaf) {
        throw new LanceError('CORRUPT_FILE', 'Recursive Map leaf does not match its schema path');
      }
      return layers;
    }
    current = current.childMap;
  }
  throw new LanceError('UNSUPPORTED_FEATURE', 'Nested Map depth exceeds the supported limit');
}

function recursiveMapSchemaFields(node: LanceRecursiveMapNode): LanceManifest['fields'][number][] {
  return [
    node.field,
    node.entries,
    node.key,
    ...(node.childMap === undefined
      ? node.valueStructLeaves === undefined
        ? node.valueStructNestedLeaves === undefined
          ? node.valueListFields === undefined
            ? [node.value]
            : [...node.valueListFields, node.valueLeaf!]
          : [node.value, ...node.valueStructNestedLeaves.flatMap((path) => [...path.containers, path.field])]
        : [
          node.value,
          ...node.valueStructLeaves.flatMap((path) => [...path.ancestors, path.field]),
          ...(node.valueStructNestedLeaves?.flatMap((path) => [...path.containers, path.field]) ?? []),
        ]
      : [
        ...(node.childMapListFields ?? []),
        ...recursiveMapSchemaFields(node.childMap),
      ]),
  ];
}

function normalizeRecursiveMapNestedLeafRow(
  row: LanceScanValue,
  path: LanceRecursiveMapLeafPath,
  fields: readonly LanceManifest['fields'][number][],
  preserveRecursiveMapValues = false,
  containersOverride?: readonly LanceManifest['fields'][number][],
): LanceScanValue {
  const containers = containersOverride ?? path.interleavedContainers;
  if (containers === undefined) return row;
  const recursiveMapIds = new Set(path.mapFields.map((candidate) => candidate.id));
  const childrenByParent = new Map<number, LanceManifest['fields'][number][]>();
  for (const field of fields) {
    if (field.parentId === undefined) continue;
    const children = childrenByParent.get(field.parentId) ?? [];
    children.push(field);
    childrenByParent.set(field.parentId, children);
  }
  const asStruct = (value: LanceScanValue, fieldId: number): LanceScanStruct => {
    if (value === null || typeof value !== 'object' || Array.isArray(value) || value instanceof Uint8Array) {
      throw new LanceError('CORRUPT_FILE', `Nested Map field ${fieldId} does not decode as a Struct`);
    }
    return value as LanceScanStruct;
  };
  const walk = (value: LanceScanValue, containerIndex: number): LanceScanValue => {
    if (value === null) return null;
    if (containerIndex === containers.length) return value;
    const container = containers[containerIndex]!;
    const child = containers[containerIndex + 1] ?? path.field;
    if (container.kind === 'repeated') {
      if (container.logicalType === 'map') {
        if (!Array.isArray(value)) {
          throw new LanceError('CORRUPT_FILE', `Nested Map field ${container.id} does not decode as entries`);
        }
        const entries = childrenByParent.get(container.id)?.[0];
        const entryChildren = entries === undefined ? [] : childrenByParent.get(entries.id) ?? [];
        const mapValue = entryChildren[1];
        if (entries === undefined || mapValue === undefined || mapValue.name !== 'value') {
          throw new LanceError('CORRUPT_FILE', `Nested Map field ${container.id} has invalid entries metadata`);
        }
        if (recursiveMapIds.has(container.id)) {
          return value.map((entry) => {
            const entryRecord = asStruct(entry, entries.id);
            const entriesValue = Object.prototype.hasOwnProperty.call(entryRecord, entries.name)
              ? entryRecord[entries.name]!
              : entry;
            const entriesRecord = asStruct(entriesValue, entries.id);
            const mapValueRecord = entriesRecord[mapValue.name];
            if (mapValueRecord === undefined) {
              throw new LanceError('CORRUPT_FILE', `Nested Map entry ${entries.id} is missing its value`);
            }
            const nestedValue = walk(mapValueRecord, containerIndex + 2);
            return preserveRecursiveMapValues ? { [mapValue.name]: nestedValue } : nestedValue;
          });
        }
        return value.map((entry) => {
          const entryRecord = asStruct(entry, entries.id);
          const entriesValue = Object.prototype.hasOwnProperty.call(entryRecord, entries.name)
            ? entryRecord[entries.name]!
            : entry;
          const entriesRecord = asStruct(entriesValue, entries.id);
          const mapChild = containers[containerIndex + 2] ?? path.field;
          const mapChildValue = entriesRecord[mapChild.name];
          if (mapChildValue === undefined) {
            throw new LanceError('CORRUPT_FILE', `Nested Map entry ${entries.id} is missing child ${mapChild.name}`);
          }
          return { [mapChild.name]: walk(mapChildValue, containerIndex + 2) };
        });
      }
      if (!isListLogicalType(container.logicalType)) {
        throw new LanceError('CORRUPT_FILE', `Repeated field ${container.id} is not a List or Map`);
      }
      if (!Array.isArray(value)) {
        throw new LanceError('CORRUPT_FILE', `List field ${container.id} does not decode as an array`);
      }
      return value.map((item) => walk(item, containerIndex + 1));
    }
    const record = asStruct(value, container.id);
    const childValue = record[child.name];
    if (childValue === undefined) {
      throw new LanceError('CORRUPT_FILE', `Struct field ${container.id} is missing child ${child.name}`);
    }
    return { [child.name]: walk(childValue, containerIndex + 1) };
  };
  return walk(row, 0);
}

function recursiveMapPathValue(
  value: LanceScanValue | undefined,
  entryIndices: readonly number[],
): LanceScanValue {
  let current = value;
  for (const entryIndex of entryIndices) {
    if (current === null) return null;
    if (!Array.isArray(current) || entryIndex < 0 || entryIndex >= current.length) {
      throw new LanceError('CORRUPT_FILE', 'Nested Map leaf paths do not match their entry domains');
    }
    current = current[entryIndex];
  }
  if (current === undefined) {
    throw new LanceError('CORRUPT_FILE', 'Nested Map leaf column is missing a row value');
  }
  return current;
}

function assembleRecursiveMapListValue(
  node: LanceRecursiveMapNode,
  listFields: readonly LanceManifest['fields'][number][],
  repeatedIndices: readonly number[],
  leafValues: ReadonlyMap<number, LanceScanValue>,
  depth = 0,
): LanceScanValue {
  if (depth === listFields.length) {
    return assembleRecursiveMapValue(node, repeatedIndices, leafValues);
  }
  const listField = listFields[depth]!;
  const keyValues = recursiveMapLeafPaths(node).find((path) => path.field.id === node.key.id)!;
  const listValue = recursiveMapPathValue(leafValues.get(keyValues.field.id), repeatedIndices);
  if (listValue === null) {
    if (!listField.nullable) {
      throw new LanceError('CORRUPT_FILE', 'A non-nullable Map value List is null');
    }
    for (const path of recursiveMapLeafPaths(node)) {
      if (recursiveMapPathValue(leafValues.get(path.field.id), repeatedIndices) !== null) {
        throw new LanceError('CORRUPT_FILE', 'Nested Map columns disagree on a null List value');
      }
    }
    return null;
  }
  if (!Array.isArray(listValue)) {
    throw new LanceError('CORRUPT_FILE', 'Nested Map value List must decode as an array');
  }
  for (const path of recursiveMapLeafPaths(node)) {
    const child = recursiveMapPathValue(leafValues.get(path.field.id), repeatedIndices);
    if (!Array.isArray(child) || child.length !== listValue.length) {
      throw new LanceError('CORRUPT_FILE', 'Nested Map List columns have different item counts');
    }
  }
  return listValue.map((_value, index) => assembleRecursiveMapListValue(
    node,
    listFields,
    [...repeatedIndices, index],
    leafValues,
    depth + 1,
  ));
}

function assembleRecursiveMapValue(
  node: LanceRecursiveMapNode,
  entryIndices: readonly number[],
  leafValues: ReadonlyMap<number, LanceScanValue>,
): LanceScanValue {
  const keyRow = recursiveMapPathValue(leafValues.get(node.key.id), entryIndices);
  if (keyRow === null) {
    if (!node.field.nullable) {
      throw new LanceError('CORRUPT_FILE', 'A non-nullable Map value is null');
    }
    for (const path of recursiveMapLeafPaths(node)) {
      if (recursiveMapPathValue(leafValues.get(path.field.id), entryIndices) !== null) {
        throw new LanceError('CORRUPT_FILE', 'Nested Map columns disagree on a null Map value');
      }
    }
    return null;
  }
  if (!Array.isArray(keyRow)) {
    throw new LanceError('CORRUPT_FILE', 'Nested Map key column must decode as an entry array');
  }
  for (const path of recursiveMapLeafPaths(node)) {
    const valueRow = recursiveMapPathValue(leafValues.get(path.field.id), entryIndices);
    if (!Array.isArray(valueRow) || valueRow.length !== keyRow.length) {
      throw new LanceError('CORRUPT_FILE', 'Nested Map leaf columns have different entry counts');
    }
  }
  let valueRow: LanceScanValue | undefined;
  let structValueRows: LanceScanValue[] | undefined;
  if (node.childMap === undefined) {
    const structPaths = [
      ...(node.valueStructLeaves ?? []),
      ...(node.valueStructNestedLeaves ?? []),
    ];
    if (structPaths.length > 0) {
      structValueRows = structPaths.map((path) =>
        recursiveMapPathValue(leafValues.get(path.field.id), entryIndices));
      if (structValueRows.some((row) => !Array.isArray(row) || row.length !== keyRow.length)) {
        throw new LanceError('CORRUPT_FILE', 'Nested Map key and Struct value columns have different entry counts');
      }
    } else {
      valueRow = recursiveMapPathValue(leafValues.get((node.valueLeaf ?? node.value).id), entryIndices);
      if (!Array.isArray(valueRow) || valueRow.length !== keyRow.length) {
        throw new LanceError('CORRUPT_FILE', 'Nested Map key and value columns have different entry counts');
      }
    }
  }
  const entries: LanceScanValue[] = [];
  for (let index = 0; index < keyRow.length; index += 1) {
    const key = keyRow[index]!;
    if (key === null) {
      throw new LanceError('CORRUPT_FILE', 'Nested Map key column contains a null key');
    }
    const value = node.childMap === undefined
      ? structValueRows === undefined
        ? (valueRow as readonly LanceScanValue[])[index]!
        : structValueRows.slice(1).reduce<LanceScanValue>(
          (merged, row) => mergeListLeafValues(merged, (row as readonly LanceScanValue[])[index]!),
          (structValueRows[0] as readonly LanceScanValue[])[index]!,
        )
      : node.childMapListFields === undefined
        ? assembleRecursiveMapValue(node.childMap, [...entryIndices, index], leafValues)
        : assembleRecursiveMapListValue(
          node.childMap,
          node.childMapListFields,
          [...entryIndices, index],
          leafValues,
        );
    if (value === null && node.childMap === undefined && !node.value.nullable) {
      throw new LanceError('CORRUPT_FILE', 'Nested Map value column contains null for a non-nullable field');
    }
    entries.push({ [node.key.name]: key, [node.value.name]: value });
  }
  return entries;
}

interface LanceDecodedMapStructLeafValue {
  readonly value: LanceScanValue;
  readonly validityByFieldId: ReadonlyMap<number, boolean>;
}

function mapStructLeafPaths(
  field: LanceManifest['fields'][number],
  fields: readonly LanceManifest['fields'][number][],
  options: {
    readonly skipBlobFields?: boolean;
    readonly allowFixedSizeListLeaves?: boolean;
  } = {},
): readonly LanceMapStructLeafPath[] {
  const paths: LanceMapStructLeafPath[] = [];
  const visit = (
    parent: LanceManifest['fields'][number],
    ancestors: readonly LanceManifest['fields'][number][],
    depth: number,
  ): void => {
    if (depth >= 64) throw new LanceError('UNSUPPORTED_FEATURE', 'Nested Map Struct depth exceeds the supported limit');
    const currentAncestors = [parent, ...ancestors];
    const children = structChildFields(parent, fields);
    if (children.length === 0) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Map Struct values require at least one primitive leaf');
    }
    for (const child of children) {
      if (child.kind === 'leaf') {
        const fixedSizeList = fixedSizeListType(child.logicalType);
        let scalarType = child.logicalType;
        while (fixedSizeListType(scalarType) !== undefined) {
          scalarType = fixedSizeListType(scalarType)!.itemType;
        }
        if ((fixedSizeList !== undefined && !options.allowFixedSizeListLeaves) ||
            (fixedSizeList !== undefined && isVariableWidthType(scalarType))) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'Map Struct values require supported primitive leaves');
        }
        if (scalarType !== 'null' && !isVariableWidthType(scalarType)) {
          try {
            primitiveByteWidth(scalarType);
          } catch {
            throw new LanceError('UNSUPPORTED_FEATURE', 'Map Struct values require supported primitive leaves');
          }
        }
        paths.push({ field: child, ancestors: currentAncestors });
      } else if (child.kind === 'parent' && child.logicalType === 'struct') {
        if (options.skipBlobFields && isBlobField(child)) continue;
        visit(child, currentAncestors, depth + 1);
      } else if (child.kind === 'repeated' &&
          (isListLogicalType(child.logicalType) || child.logicalType === 'map')) {
        continue;
      } else {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Map Struct values support nested Structs with primitive leaves');
      }
    }
  };
  visit(field, [], 0);
  return paths;
}

function listStructBlobLeafPaths(
  field: LanceManifest['fields'][number],
  fields: readonly LanceManifest['fields'][number][],
): readonly LanceListStructBlobPath[] {
  const paths: LanceListStructBlobPath[] = [];
  const visit = (
    parent: LanceManifest['fields'][number],
    ancestors: readonly LanceManifest['fields'][number][],
    containers: readonly LanceManifest['fields'][number][],
    depth: number,
  ): void => {
    if (depth > 64) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Nested List Struct Blob paths exceed the supported depth');
    }
    const currentAncestors = parent.kind === 'parent' ? [parent, ...ancestors] : ancestors;
    const currentContainers = [...containers, parent];
    for (const child of fields.filter((candidate) => candidate.parentId === parent.id)) {
      if (isBlobField(child)) {
        paths.push({ field: child, ancestors: currentAncestors, containers: currentContainers });
      } else if (child.kind === 'parent' && child.logicalType === 'struct') {
        visit(child, currentAncestors, currentContainers, depth + 1);
      } else if (child.kind === 'repeated' && isListLogicalType(child.logicalType)) {
        visit(child, currentAncestors, currentContainers, depth + 1);
      }
    }
  };
  visit(field, [], [], 0);
  return paths;
}

interface LanceListStructPrimitivePath {
  readonly field: LanceManifest['fields'][number];
  readonly ancestors: readonly LanceManifest['fields'][number][];
  readonly containers: readonly LanceManifest['fields'][number][];
}

function listStructPrimitiveLeafPaths(
  field: LanceManifest['fields'][number],
  fields: readonly LanceManifest['fields'][number][],
  outerLists: readonly LanceManifest['fields'][number][],
  options: {
    readonly allowFixedSizeListLeaves?: boolean;
    readonly allowNestedMaps?: boolean;
    readonly includeMapLeaves?: boolean;
  } = {},
): readonly LanceListStructPrimitivePath[] {
  const paths: LanceListStructPrimitivePath[] = [];
  const visit = (
    parent: LanceManifest['fields'][number],
    ancestors: readonly LanceManifest['fields'][number][],
    containers: readonly LanceManifest['fields'][number][],
    depth: number,
  ): void => {
    if (depth > 64) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Nested List primitive paths exceed the supported depth');
    }
    if (parent.kind === 'repeated' &&
        (fields.filter((candidate) => candidate.parentId === parent.id).length !== 1)) {
      throw new LanceError('CORRUPT_FILE', `List field ${parent.id} must have exactly one child`);
    }
    const currentAncestors = parent.kind === 'parent' ? [parent, ...ancestors] : ancestors;
    const currentContainers = [...containers, parent];
    for (const child of fields.filter((candidate) => candidate.parentId === parent.id)) {
      if (isBlobField(child)) {
        if (currentContainers.filter((container) =>
          container.kind === 'repeated' && container.logicalType === 'map').length > 1) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'Nested Map Blob values are not supported in this path');
        }
        continue;
      }
      if (child.kind === 'leaf') {
        let seenList = false;
        let seenStructAfterList = false;
        const interleaved = currentContainers.some((container) => {
          if (container.kind === 'repeated') {
            const matched = seenStructAfterList;
            seenList = true;
            return matched;
          }
          if (seenList && container.kind === 'parent' && container.logicalType === 'struct') {
            seenStructAfterList = true;
          }
          return false;
        });
        const fixedSizeList = fixedSizeListType(child.logicalType);
        let scalarType = child.logicalType;
        while (fixedSizeListType(scalarType) !== undefined) {
          scalarType = fixedSizeListType(scalarType)!.itemType;
        }
        if (fixedSizeList !== undefined && options.allowFixedSizeListLeaves &&
            isVariableWidthType(scalarType)) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'Interleaved Map/List FixedSizeList leaves require fixed-width primitive items');
        }
        if (scalarType === 'null' || fixedSizeList !== undefined) {
          if (interleaved && fixedSizeList !== undefined && !options.allowFixedSizeListLeaves) {
            throw new LanceError('UNSUPPORTED_FEATURE', 'Nested Map values require supported primitive leaves');
          }
          if (fixedSizeList !== undefined && options.allowFixedSizeListLeaves &&
              !isVariableWidthType(scalarType)) {
            if (scalarType !== 'null') {
              try {
                primitiveByteWidth(scalarType);
              } catch {
                throw new LanceError('UNSUPPORTED_FEATURE', 'Interleaved Map/List paths require supported primitive leaves');
              }
            }
          }
          if (((fixedSizeList !== undefined && options.allowFixedSizeListLeaves) ||
              (fixedSizeList === undefined && scalarType === 'null')) &&
              (interleaved || options.includeMapLeaves)) {
            if (currentContainers.filter((container) => container.kind === 'repeated').length > MAX_NESTED_REPEATED_FIELD_DEPTH) {
              throw new LanceError('UNSUPPORTED_FEATURE', 'Interleaved Map/List paths exceed the supported nesting depth');
            }
            paths.push({ field: child, ancestors: currentAncestors, containers: currentContainers });
          }
          continue;
        }
        if (!isVariableWidthType(scalarType)) {
          try {
            primitiveByteWidth(child.logicalType);
          } catch {
            throw new LanceError('UNSUPPORTED_FEATURE', 'Interleaved Map/List paths require supported primitive leaves');
          }
        }
        if (interleaved || options.includeMapLeaves) {
          if (currentContainers.filter((container) => container.kind === 'repeated').length > MAX_NESTED_REPEATED_FIELD_DEPTH) {
            throw new LanceError('UNSUPPORTED_FEATURE', 'Interleaved Map/List paths exceed the supported nesting depth');
          }
          paths.push({ field: child, ancestors: currentAncestors, containers: currentContainers });
        }
      } else if ((child.kind === 'parent' && child.logicalType === 'struct') ||
          (child.kind === 'repeated' && isListLogicalType(child.logicalType))) {
        visit(child, currentAncestors, currentContainers, depth + 1);
      } else if (child.kind === 'repeated' && child.logicalType === 'map') {
        const mapChildren = fields.filter((candidate) => candidate.parentId === child.id);
        const entries = mapChildren[0];
        const entryChildren = entries === undefined
          ? []
          : fields.filter((candidate) => candidate.parentId === entries.id);
        const key = entryChildren[0];
        const value = entryChildren[1];
        if (mapChildren.length !== 1 || entries?.kind !== 'parent' ||
            entries.logicalType !== 'struct' || entries.nullable || entryChildren.length !== 2 ||
            key?.kind !== 'leaf' || key.name !== 'key' || key.nullable ||
            fields.some((candidate) => candidate.parentId === key.id) ||
            key.logicalType === 'null' || fixedSizeListType(key.logicalType) !== undefined ||
            value === undefined || value.name !== 'value') {
          throw new LanceError('CORRUPT_FILE', 'Nested Map fields require a non-nullable key and one value field');
        }
        if (value.kind === 'parent' && value.logicalType === 'struct' &&
            fields.every((candidate) => candidate.parentId !== value.id)) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'Nested Map Struct values require at least one primitive leaf');
        }
        if (!isVariableWidthType(key.logicalType)) {
          try {
            primitiveByteWidth(key.logicalType);
          } catch {
            throw new LanceError('UNSUPPORTED_FEATURE', 'Nested Map fields require supported primitive keys');
          }
        }
        if (options.allowNestedMaps) {
          visit(entries, currentAncestors, [...currentContainers, child], depth + 1);
        }
      }
    }
  };
  visit(field, [], outerLists, 0);
  return paths;
}

function mapStructValueFromLeaves(
  valueField: LanceManifest['fields'][number],
  paths: readonly LanceMapStructLeafPath[],
  leaves: readonly LanceDecodedMapStructLeafValue[],
): LanceScanValue {
  if (paths.length !== leaves.length || paths.length === 0) {
    throw new LanceError('CORRUPT_FILE', 'Map Struct leaf values do not match their schema paths');
  }
  const validityByFieldId = new Map<number, boolean>();
  for (let pathIndex = 0; pathIndex < paths.length; pathIndex += 1) {
    const path = paths[pathIndex]!;
    const leaf = leaves[pathIndex]!;
    for (const ancestor of path.ancestors) {
      const validity = leaf.validityByFieldId.get(ancestor.id);
      if (validity === undefined) {
        throw new LanceError('CORRUPT_FILE', 'Map Struct page is missing a parent validity level');
      }
      const previous = validityByFieldId.get(ancestor.id);
      if (previous !== undefined && previous !== validity) {
        throw new LanceError('CORRUPT_FILE', 'Map Struct leaves disagree on a parent validity level');
      }
      validityByFieldId.set(ancestor.id, validity);
    }
  }

  const valueValid = validityByFieldId.get(valueField.id);
  if (valueValid === undefined) {
    throw new LanceError('CORRUPT_FILE', 'Map Struct value is missing its root validity level');
  }
  if (!valueValid) {
    if (!valueField.nullable) {
      throw new LanceError('CORRUPT_FILE', 'Map Struct value is null but its schema is non-nullable');
    }
    return null;
  }

  const value: Record<string, LanceScanValue> = {};
  for (let pathIndex = 0; pathIndex < paths.length; pathIndex += 1) {
    const path = paths[pathIndex]!;
    const leaf = leaves[pathIndex]!;
    let current = value;
    let leafVisible = true;
    for (const ancestor of [...path.ancestors].reverse()) {
      const valid = leaf.validityByFieldId.get(ancestor.id);
      if (valid === undefined) {
        throw new LanceError('CORRUPT_FILE', 'Map Struct page is missing a parent validity level');
      }
      if (ancestor.id === valueField.id) {
        if (!valid) leafVisible = false;
        continue;
      }
      if (!valid) {
        if (!ancestor.nullable) {
          throw new LanceError('CORRUPT_FILE', 'Map Struct contains null for a non-nullable field');
        }
        current[ancestor.name] = null;
        leafVisible = false;
        break;
      }
      const existing = current[ancestor.name];
      if (existing === undefined) {
        const nested: Record<string, LanceScanValue> = {};
        current[ancestor.name] = nested;
        current = nested;
      } else if (existing !== null && typeof existing === 'object' &&
          !Array.isArray(existing) && !(existing instanceof Uint8Array)) {
        current = existing as Record<string, LanceScanValue>;
      } else {
        throw new LanceError('CORRUPT_FILE', 'Map Struct leaves disagree on a nested Struct value');
      }
    }
    if (leafVisible) {
      if (leaf.value === null && !path.field.nullable) {
        throw new LanceError('CORRUPT_FILE', 'Map Struct contains null for a non-nullable leaf');
      }
      if (Object.prototype.hasOwnProperty.call(current, path.field.name)) {
        throw new LanceError('CORRUPT_FILE', 'Map Struct schema has duplicate primitive field names');
      }
      current[path.field.name] = leaf.value;
    }
  }
  return value;
}

function mapStructNestedLeafRow(
  row: LanceScanValue,
  entries: LanceManifest['fields'][number],
  value: LanceManifest['fields'][number],
): LanceScanValue {
  if (row === null) return null;
  if (!Array.isArray(row)) {
    throw new LanceError('CORRUPT_FILE', 'Nested Map Struct values do not decode as entry arrays');
  }
  return row.map((entry) => {
    if (entry === null || typeof entry !== 'object' || Array.isArray(entry) || entry instanceof Uint8Array) {
      throw new LanceError('CORRUPT_FILE', 'Nested Map Struct entry is not a Struct value');
    }
    const entryRecord = entry as Record<string, LanceScanValue>;
    const valueRecord = Object.prototype.hasOwnProperty.call(entryRecord, entries.name)
      ? entryRecord[entries.name]
      : entryRecord;
    if (valueRecord === null || typeof valueRecord !== 'object' || Array.isArray(valueRecord) ||
        valueRecord instanceof Uint8Array) {
      throw new LanceError('CORRUPT_FILE', 'Nested Map entry does not contain its entries Struct');
    }
    const mapValue = (valueRecord as Record<string, LanceScanValue>)[value.name];
    if (mapValue === undefined) {
      throw new LanceError('CORRUPT_FILE', 'Nested Map entry is missing its Struct value');
    }
    return mapValue;
  });
}

function listContainsMapField(
  field: LanceManifest['fields'][number],
  fields: readonly LanceManifest['fields'][number][],
  depth = 0,
): boolean {
  if (depth > MAX_NESTED_REPEATED_FIELD_DEPTH) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Map value List nesting exceeds the supported depth');
  }
  if (field.kind !== 'repeated') return false;
  if (field.logicalType === 'map') return true;
  if (!isListLogicalType(field.logicalType)) return false;
  return fields
    .filter((candidate) => candidate.parentId === field.id)
    .some((child) => listContainsMapField(child, fields, depth + 1));
}

function mapEntryFields(
  field: LanceManifest['fields'][number],
  fields: readonly LanceManifest['fields'][number][],
): {
  readonly entries: LanceManifest['fields'][number];
  readonly key: LanceManifest['fields'][number];
  readonly value: LanceManifest['fields'][number];
  readonly valueListFields: readonly LanceManifest['fields'][number][];
  readonly outerStructFields: readonly LanceManifest['fields'][number][];
  readonly valueLeaf?: LanceManifest['fields'][number];
  readonly valueStructLeaves?: readonly LanceMapStructLeafPath[];
  readonly valueStructNestedLeaves?: readonly LanceMapStructNestedLeafPath[];
  readonly valueListStructLeaves?: readonly LanceListLeafPath[];
  readonly recursiveMapPlan?: LanceRecursiveMapNode;
} {
  if (field.kind !== 'repeated' || field.logicalType !== 'map') {
    throw new LanceError('CORRUPT_FILE', 'Map scans require repeated Map fields');
  }
  const entries = fields.filter((candidate) => candidate.parentId === field.id);
  if (entries.length !== 1 || entries[0]!.kind !== 'parent' ||
      entries[0]!.logicalType !== 'struct' || entries[0]!.nullable) {
    throw new LanceError('CORRUPT_FILE', 'Map field must contain one non-nullable entries Struct');
  }
  const children = fields.filter((candidate) => candidate.parentId === entries[0]!.id);
  const key = children[0];
  const value = children[1];
  if (children.length !== 2 || key?.kind !== 'leaf' || key.name !== 'key' ||
      value === undefined || value.name !== 'value' || key.nullable ||
      fixedSizeListType(key.logicalType) !== undefined) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Map scans require a non-nullable primitive key and one value field');
  }
  let valueLeaf: LanceManifest['fields'][number] | undefined;
  let valueListFields: readonly LanceManifest['fields'][number][] = [];
  let valueStructLeaves: readonly LanceMapStructLeafPath[] | undefined;
  let valueStructNestedLeaves: readonly LanceMapStructNestedLeafPath[] | undefined;
  let valueListStructLeaves: readonly LanceListLeafPath[] | undefined;
  let recursiveMapPlan: LanceRecursiveMapNode | undefined;
  if (value.kind === 'leaf') {
    valueLeaf = value;
  } else if (value.kind === 'parent' && value.logicalType === 'struct') {
    const directLeaves = mapStructLeafPaths(value, fields, { allowFixedSizeListLeaves: true });
    if (directLeaves.length > 0) valueStructLeaves = directLeaves;
    const nestedLeaves = listStructPrimitiveLeafPaths(value, fields, [field, entries[0]!], {
      allowFixedSizeListLeaves: true,
      allowNestedMaps: true,
    });
    if (nestedLeaves.some((path) => path.containers.some((container) =>
      container.id !== field.id && container.kind === 'repeated' && container.logicalType === 'map'))) {
      recursiveMapPlan = recursiveMapNode(field, fields, [], true);
      valueStructLeaves = undefined;
    } else if (nestedLeaves.length > 0) {
      valueStructNestedLeaves = nestedLeaves;
    }
    if (valueStructLeaves === undefined && valueStructNestedLeaves === undefined && recursiveMapPlan === undefined) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Map Struct values require at least one primitive leaf');
    }
  } else if (value.kind === 'repeated' && value.logicalType === 'map') {
    recursiveMapPlan = recursiveMapNode(field, fields, [], true);
  } else if (value.kind === 'repeated') {
    if (listContainsMapField(value, fields)) {
      recursiveMapPlan = recursiveMapNode(field, fields, [], true);
    } else {
      const path = listLeafPaths(value, fields, { allowMapStructFixedSizeListLeaves: true });
      if (path.leaves.some((leaf) => leaf.mapEntry !== undefined)) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Map List values require a recursive Map scan path');
      }
      if (path.lists.length > MAX_NESTED_REPEATED_FIELD_DEPTH) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Map scan paths exceed the supported nesting depth');
      }
      valueListFields = path.lists;
      const nestedLeaves = path.leaves.filter((leaf) => leaf.interleavedContainers !== undefined);
      if (nestedLeaves.length > 0) {
        valueStructNestedLeaves = nestedLeaves.map((leaf) => ({
          field: leaf.field,
          ancestors: leaf.structFields,
          containers: [field, entries[0]!, ...leaf.interleavedContainers!],
        }));
      }
      const directLeaves = path.leaves.filter((leaf) => leaf.interleavedContainers === undefined);
      if (directLeaves.some((leaf) => leaf.structFields.length > 0)) {
        valueListStructLeaves = directLeaves;
      } else if (nestedLeaves.length > 0 && directLeaves.length === 0) {
        valueListStructLeaves = undefined;
      } else {
        valueLeaf = directLeaves[0]!.field;
      }
    }
  } else {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Map scans support primitive scalars or nested primitive lists');
  }
  const valueLeafFields = valueLeaf === undefined
    ? [
      ...(valueStructLeaves?.map((path) => path.field) ?? []),
      ...(valueStructNestedLeaves?.map((path) => path.field) ?? []),
      ...(valueListStructLeaves?.map((path) => path.field) ?? []),
    ]
    : [valueLeaf];
  for (const child of [key, ...valueLeafFields]) {
    let scalarType = child.logicalType;
    while (fixedSizeListType(scalarType) !== undefined) {
      scalarType = fixedSizeListType(scalarType)!.itemType;
    }
    if (scalarType !== 'null' && !isVariableWidthType(scalarType)) {
      try {
        primitiveByteWidth(scalarType);
      } catch {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Map scans support primitive scalars or nested primitive lists');
      }
    }
  }
  if (key.logicalType === 'null') {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Map keys require supported primitive types');
  }
  const outerStructFields: LanceManifest['fields'][number][] = [];
  let parentId = field.parentId;
  while (parentId !== -1) {
    const parent = fields.find((candidate) => candidate.id === parentId);
    if (parent === undefined || parent.kind !== 'parent' || parent.logicalType !== 'struct') {
      throw new LanceError(
        'UNSUPPORTED_FEATURE',
        'Map fields nested in Lists currently require a recursive structural scan path',
      );
    }
    outerStructFields.push(parent);
    parentId = parent.parentId;
  }
  return {
    entries: entries[0]!,
    key,
    value,
    valueListFields,
    outerStructFields,
    ...(valueLeaf === undefined ? {} : { valueLeaf }),
    ...(valueStructLeaves === undefined ? {} : { valueStructLeaves }),
    ...(valueStructNestedLeaves === undefined ? {} : { valueStructNestedLeaves }),
    ...(valueListStructLeaves === undefined ? {} : { valueListStructLeaves }),
    ...(recursiveMapPlan === undefined ? {} : { recursiveMapPlan }),
  };
}

function structLeafFields(
  field: LanceManifest['fields'][number],
  fields: readonly LanceManifest['fields'][number][],
): readonly LanceManifest['fields'][number][] {
  const leaves: LanceManifest['fields'][number][] = [];
  const visit = (parent: LanceManifest['fields'][number], depth: number): void => {
    if (depth >= 64) throw new LanceError('UNSUPPORTED_FEATURE', 'Nested struct depth exceeds the supported limit');
    const children = structChildFields(parent, fields);
    if (children.length === 0) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Struct scans require at least one primitive leaf');
    }
    for (const child of children) {
      if (child.kind === 'leaf') {
        let scalarType = child.logicalType;
        while (fixedSizeListType(scalarType) !== undefined) {
          scalarType = fixedSizeListType(scalarType)!.itemType;
        }
        if (scalarType !== 'null' && !isVariableWidthType(scalarType)) {
          try {
            primitiveByteWidth(scalarType);
          } catch {
            throw new LanceError('UNSUPPORTED_FEATURE', 'Struct scans require primitive scalar or FixedSizeList leaves');
          }
        }
        leaves.push(child);
      } else if (child.kind === 'parent' && child.logicalType === 'struct') {
        visit(child, depth + 1);
      } else if (child.kind === 'repeated' && child.logicalType === 'map') {
        leaves.push(mapKeyField(child, fields));
      } else if (child.kind === 'repeated' && isListLogicalType(child.logicalType)) {
        leaves.push(...listLeafPaths(child, fields).leaves.map((path) => path.field));
      } else {
        throw new LanceError(
          'UNSUPPORTED_FEATURE',
          'Struct scans support nested Structs with primitive leaves',
        );
      }
    }
  };
  visit(field, 0);
  return leaves;
}

function mapAncestorField(
  field: LanceManifest['fields'][number],
  fields: readonly LanceManifest['fields'][number][],
): LanceManifest['fields'][number] | undefined {
  let parentId = field.parentId;
  while (parentId !== -1) {
    const parent = fields.find((candidate) => candidate.id === parentId);
    if (parent === undefined) return undefined;
    if (parent.kind === 'repeated' && parent.logicalType === 'map') return parent;
    parentId = parent.parentId;
  }
  return undefined;
}

function mapKeyField(
  field: LanceManifest['fields'][number],
  fields: readonly LanceManifest['fields'][number][],
): LanceManifest['fields'][number] {
  if (field.kind !== 'repeated' || field.logicalType !== 'map') {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Struct validity paths require a Map field');
  }
  const entries = fields.filter((candidate) => candidate.parentId === field.id);
  const entry = entries[0];
  if (entries.length !== 1 || entry?.kind !== 'parent' || entry.logicalType !== 'struct' || entry.nullable) {
    throw new LanceError('CORRUPT_FILE', 'Map field must contain one non-nullable entries Struct');
  }
  const children = fields.filter((candidate) => candidate.parentId === entry.id);
  const key = children[0];
  if (children.length !== 2 || key?.kind !== 'leaf' || key.name !== 'key' || key.nullable ||
      key.logicalType === 'null' || fixedSizeListType(key.logicalType) !== undefined) {
    throw new LanceError('CORRUPT_FILE', 'Map field must contain a non-nullable primitive key');
  }
  return key;
}

function structColumnPath(
  leaf: LanceManifest['fields'][number],
  fields: readonly LanceManifest['fields'][number][],
): readonly LanceManifest['fields'][number][] {
  if (leaf.kind !== 'leaf') {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Struct RepDef paths must end at primitive leaves');
  }
  const path = [leaf];
  let parentId = leaf.parentId;
  while (parentId !== -1) {
    const parent = fields.find((candidate) => candidate.id === parentId);
    if (parent === undefined) {
      throw new LanceError('CORRUPT_FILE', 'Struct leaf references a missing parent field');
    }
    if (parent.kind !== 'parent' || parent.logicalType !== 'struct') {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Struct RepDef paths cannot pass through list fields');
    }
    path.push(parent);
    parentId = parent.parentId;
  }
  return path;
}

function hasNullableStructAncestor(
  field: LanceManifest['fields'][number],
  fields: readonly LanceManifest['fields'][number][],
): boolean {
  let parentId = field.parentId;
  while (parentId !== -1) {
    const parent = fields.find((candidate) => candidate.id === parentId);
    if (parent === undefined) return false;
    if (parent.kind === 'parent' && parent.logicalType === 'struct' && parent.nullable) return true;
    parentId = parent.parentId;
  }
  return false;
}

function nullableStructAncestorCount(
  field: LanceManifest['fields'][number],
  fields: readonly LanceManifest['fields'][number][],
): number {
  return structColumnPath(field, fields).slice(1).reduce(
    (count, ancestor) => count + Number(ancestor.nullable),
    0,
  );
}

function hasRepeatedAncestor(
  field: LanceManifest['fields'][number],
  fields: readonly LanceManifest['fields'][number][],
): boolean {
  let parentId = field.parentId;
  while (parentId !== -1) {
    const parent = fields.find((candidate) => candidate.id === parentId);
    if (parent === undefined) return false;
    if (parent.kind === 'repeated') return true;
    parentId = parent.parentId;
  }
  return false;
}

const sparseStructPages = new WeakMap<
  LancePrimitiveLevelPage,
  Map<number, NonNullable<LancePrimitiveLevelPage['sparseStructure']>>
>();

function structFieldIsValid(
  page: LancePrimitiveLevelPage,
  item: LancePrimitiveLevelItem | undefined,
  field: LanceManifest['fields'][number],
  leaf: LanceManifest['fields'][number],
  fields: readonly LanceManifest['fields'][number][],
  itemIndex: number,
): boolean {
  const path = structColumnPath(leaf, fields);
  const fieldLayer = path.findIndex((candidate) => candidate.id === field.id);
  if (fieldLayer < 1) {
    throw new LanceError('CORRUPT_FILE', 'Struct field is missing from its primitive child path');
  }
  if (page.sparseStructure !== undefined) {
    let structures = sparseStructPages.get(page);
    if (structures === undefined) {
      structures = new Map();
      sparseStructPages.set(page, structures);
    }
    let structure = structures.get(leaf.id);
    if (structure === undefined) {
      structure = normalizeSparseListLayers(page.sparseStructure, [], leaf, path.slice(1), []);
      structures.set(leaf.id, structure);
    }
    const fixedSizeListLeaf = fixedSizeListType(leaf.logicalType) !== undefined;
    if (structure.layers.some((layer) => layer.kind === 'list')) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Sparse Struct validity cannot be read through List layers');
    }
    const sparseFields = [...(fixedSizeListLeaf ? path.slice(1) : path)]
      .reverse()
      .filter((candidate) => candidate.nullable);
    if ((!fixedSizeListLeaf && structure.layers.length !== sparseFields.length) ||
      (fixedSizeListLeaf && structure.layers.length < sparseFields.length) ||
      structure.outerDomainSize !== Number(page.numRows) ||
      structure.terminalDomainSize !== page.items.length ||
      itemIndex < 0 || itemIndex >= structure.outerDomainSize) {
      throw new LanceError('CORRUPT_FILE', 'Sparse Struct validity layers do not match the schema path');
    }
    const validByField = new Map<number, boolean>();
    for (let layerIndex = 0; layerIndex < sparseFields.length; layerIndex += 1) {
      const layer = structure.layers[layerIndex]!;
      if (layer.kind !== 'validity' ||
        layer.parentDomainSize !== structure.outerDomainSize ||
        layer.childDomainSize !== structure.outerDomainSize ||
        layer.valid.length !== structure.outerDomainSize) {
        throw new LanceError('CORRUPT_FILE', 'Sparse Struct validity layer has an invalid row domain');
      }
      validByField.set(sparseFields[layerIndex]!.id, layer.valid[itemIndex]!);
    }
    if (fixedSizeListLeaf) {
      let terminalValiditySeen = false;
      for (const layer of structure.layers.slice(sparseFields.length)) {
        if (layer.kind === 'fixed_size_list' && !terminalValiditySeen) continue;
        if (layer.kind === 'validity' && !terminalValiditySeen &&
            layer.parentDomainSize === structure.terminalDomainSize &&
            layer.childDomainSize === structure.terminalDomainSize &&
            layer.valid.length === structure.terminalDomainSize) {
          terminalValiditySeen = true;
          continue;
        }
        throw new LanceError('CORRUPT_FILE', 'Sparse FixedSizeList Struct path has unexpected layers');
      }
    }
    return path.slice(fieldLayer).every((candidate) =>
      candidate.kind !== 'parent' || !candidate.nullable || validByField.get(candidate.id) === true);
  }
  if (page.layers.some((layer) => [2, 4, 5, 6].includes(layer))) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Struct validity cannot be read through list child layers');
  }
  if (item === undefined) {
    throw new LanceError('CORRUPT_FILE', 'Struct child page has no row item for its validity level');
  }
  if (page.layers.length !== path.length) {
    throw new LanceError('CORRUPT_FILE', 'Struct child page layers do not match its schema path');
  }
  let maximumDefinitionBeforeField = 0;
  let maximumDefinition = 0;
  for (let layerIndex = 0; layerIndex < page.layers.length; layerIndex += 1) {
    const layer = page.layers[layerIndex]!;
    if (layer !== 1 && layer !== 3) {
      throw new LanceError('CORRUPT_FILE', 'Struct child page has an invalid item layer');
    }
    if (layer === 3) {
      maximumDefinition += 1;
      if (layerIndex < fieldLayer) maximumDefinitionBeforeField += 1;
    }
  }
  // A nullable ancestor can give a non-nullable child a physical validity layer.
  // Check nulls from the outermost field inward so masked children are skipped.
  for (let layerIndex = path.length - 1; layerIndex >= 0; layerIndex -= 1) {
    if (page.layers[layerIndex] !== 3) continue;
    maximumDefinition -= 1;
    if (item.definitionLevel > maximumDefinition) {
      if (!path[layerIndex]!.nullable) {
        throw new LanceError('CORRUPT_FILE', 'Struct child page contains null for a non-nullable field');
      }
      break;
    }
  }
  return item.definitionLevel <= maximumDefinitionBeforeField;
}

function mapStructFieldIsValid(
  page: LancePrimitiveLevelPage,
  item: LancePrimitiveLevelItem,
  field: LanceManifest['fields'][number],
  leaf: LanceManifest['fields'][number],
  ancestors: readonly LanceManifest['fields'][number][],
  outerStructFields: readonly LanceManifest['fields'][number][] = [],
  itemIndex = 0,
): boolean {
  const ancestorIndex = ancestors.findIndex((candidate) => candidate.id === field.id);
  if (page.sparseStructure !== undefined) {
    const structure = page.sparseStructure;
    const outerNullableFields = [...outerStructFields].reverse().filter((candidate) => candidate.nullable);
    const valueNullableFields = [...ancestors].reverse().filter((candidate) => candidate.nullable);
    const mapLayerIndex = outerNullableFields.length;
    const mapLayer = structure.layers[mapLayerIndex];
    const fixedSizeListLayers = structure.layers.filter((layer) => layer.kind === 'fixed_size_list');
    const leafValidityIndex = mapLayerIndex + 1 + valueNullableFields.length;
    if (leaf.nullable && (fixedSizeListType(leaf.logicalType) === undefined ||
      structure.layers[leafValidityIndex]?.kind === 'validity')) valueNullableFields.push(leaf);
    const terminalValidity = fixedSizeListLayers.length > 0 && structure.layers.at(-1)?.kind === 'validity';
    const valueDomainSize = fixedSizeListLayers[0]?.parentDomainSize ?? structure.terminalDomainSize;
    if (ancestorIndex < 0 || mapLayer?.kind !== 'list' ||
      structure.layers.length !== outerNullableFields.length + valueNullableFields.length +
        fixedSizeListLayers.length + 1 + Number(terminalValidity) ||
      structure.outerDomainSize !== Number(page.numRows) ||
      structure.terminalDomainSize !== page.items.length ||
      itemIndex < 0 || itemIndex >= valueDomainSize ||
      mapLayer.parentDomainSize !== structure.outerDomainSize ||
      mapLayer.offsets.length !== mapLayer.parentDomainSize + 1 ||
      mapLayer.childDomainSize !== valueDomainSize ||
      structure.layers.slice(0, outerNullableFields.length).some((layer) =>
        layer.kind !== 'validity' || layer.parentDomainSize !== structure.outerDomainSize ||
        layer.childDomainSize !== structure.outerDomainSize || layer.valid.length !== structure.outerDomainSize)) {
      throw new LanceError('CORRUPT_FILE', 'Sparse Map Struct layers do not match the value schema path');
    }
    for (let layerIndex = 0; layerIndex < valueNullableFields.length; layerIndex += 1) {
      const layer = structure.layers[mapLayerIndex + layerIndex + 1]!;
      if (layer.kind !== 'validity' ||
        layer.parentDomainSize !== valueDomainSize ||
        layer.childDomainSize !== valueDomainSize ||
        layer.valid.length !== valueDomainSize) {
        throw new LanceError('CORRUPT_FILE', 'Sparse Map Struct validity layer has an invalid entry domain');
      }
    }
    const fieldIndex = valueNullableFields.findIndex((candidate) => candidate.id === field.id);
    return fieldIndex < 0 || structure.layers[mapLayerIndex + fieldIndex + 1]!.kind !== 'validity'
      ? true
      : structure.layers[mapLayerIndex + fieldIndex + 1]!.valid[itemIndex]!;
  }
  if (ancestorIndex < 0 || page.layers.length !== ancestors.length + 3 + outerStructFields.length) {
    throw new LanceError('CORRUPT_FILE', 'Map Struct page layers do not match the value schema path');
  }
  const entriesLayerIndex = ancestors.length + 1;
  const mapLayer = page.layers[entriesLayerIndex + 1]!;
  if (page.layers[entriesLayerIndex] !== 1 || ![2, 4, 5, 6].includes(mapLayer)) {
    throw new LanceError('CORRUPT_FILE', 'Map Struct page is missing its entries or Map layer');
  }
  outerStructFields.forEach((_outerField, index) => {
    const layer = page.layers[entriesLayerIndex + 2 + index];
    if (layer !== 1 && layer !== 3) {
      throw new LanceError('CORRUPT_FILE', 'Map Struct page has an invalid outer Struct layer');
    }
  });
  const fieldLayerIndex = ancestorIndex + 1;
  let maximumDefinitionBeforeField = 0;
  for (let layerIndex = 0; layerIndex <= ancestors.length; layerIndex += 1) {
    const layer = page.layers[layerIndex]!;
    if (layer !== 1 && layer !== 3) {
      throw new LanceError('CORRUPT_FILE', 'Map Struct value has an invalid item layer');
    }
    if (layerIndex < fieldLayerIndex && layer === 3) maximumDefinitionBeforeField += 1;
  }
  return item.definitionLevel <= maximumDefinitionBeforeField;
}

function listStructFieldIsValid(
  page: LancePrimitiveLevelPage,
  item: LancePrimitiveLevelItem,
  field: LanceManifest['fields'][number],
  structFields: readonly LanceManifest['fields'][number][],
): boolean {
  const structIndex = structFields.findIndex((candidate) => candidate.id === field.id);
  if (structIndex < 0 || page.layers.length < structFields.length + 1) {
    throw new LanceError('CORRUPT_FILE', 'List Struct page layers do not match their schema path');
  }
  const leafLayer = page.layers[0]!;
  if (leafLayer !== 1 && leafLayer !== 3) {
    throw new LanceError('CORRUPT_FILE', 'List Struct leaf nullability does not match its structural layer');
  }
  let maximumDefinitionBeforeField = leafLayer === 3 ? 1 : 0;
  for (let index = 0; index < structFields.length; index += 1) {
    const structLayer = page.layers[index + 1]!;
    if (structLayer !== 1 && structLayer !== 3) {
      throw new LanceError('CORRUPT_FILE', 'List Struct field nullability does not match its structural layer');
    }
    if (index < structIndex && structLayer === 3) maximumDefinitionBeforeField += 1;
  }
  return item.definitionLevel <= maximumDefinitionBeforeField;
}

function decodeListStructValue(
  page: LancePrimitiveLevelPage,
  item: LancePrimitiveLevelItem,
  leaf: LanceManifest['fields'][number],
  structFields: readonly LanceManifest['fields'][number][],
): LanceScanValue {
  const validities = new Map(structFields.map((field) => [
    field.id,
    listStructFieldIsValid(page, item, field, structFields),
  ]));
  const root = structFields[structFields.length - 1]!;
  if (!validities.get(root.id) && !root.nullable) {
    throw new LanceError('CORRUPT_FILE', 'List Struct contains null for a non-nullable field');
  }
  if (!validities.get(root.id)) return null;
  const value: Record<string, LanceScanValue> = {};
  let current = value;
  for (let index = structFields.length - 1; index >= 0; index -= 1) {
    const field = structFields[index]!;
    if (!validities.get(field.id)) {
      if (!field.nullable) {
        throw new LanceError('CORRUPT_FILE', 'List Struct contains null for a non-nullable field');
      }
      if (index === structFields.length - 1) return null;
      current[field.name] = null;
      return value;
    }
    if (index === structFields.length - 1) continue;
    const nested: Record<string, LanceScanValue> = {};
    current[field.name] = nested;
    current = nested;
  }
  if (item.value === undefined) {
    throw new LanceError('CORRUPT_FILE', 'Valid List Struct item has no primitive leaf value');
  }
  if (item.value === null && !leaf.nullable) {
    throw new LanceError('CORRUPT_FILE', 'List Struct contains null for a non-nullable leaf');
  }
  current[leaf.name] = item.value;
  return value;
}

function structFieldNeedsValidity(
  field: LanceManifest['fields'][number],
  fields: readonly LanceManifest['fields'][number][],
): boolean {
  return (field.kind === 'parent' && field.nullable) || hasNullableStructAncestor(field, fields);
}

interface LanceListLeafPath {
  readonly field: LanceManifest['fields'][number];
  readonly structFields: readonly LanceManifest['fields'][number][];
  readonly mapEntry?: LanceListMapEntryPath;
  readonly recursiveMapNested?: {
    readonly plan: LanceRecursiveMapNode;
    readonly path: LanceRecursiveMapLeafPath;
  };
  readonly listFields?: readonly LanceManifest['fields'][number][];
  readonly interleavedContainers?: readonly LanceManifest['fields'][number][];
  readonly sparseStructuralContainers?: readonly LanceManifest['fields'][number][];
  readonly decodeStructItems?: boolean;
}

interface LanceRepeatedLeafPath {
  readonly field: LanceManifest['fields'][number];
  readonly containers: readonly LanceManifest['fields'][number][];
  readonly interleaved: boolean;
  readonly listFields: readonly LanceManifest['fields'][number][];
  readonly structFields: readonly LanceManifest['fields'][number][];
  readonly outerStructFields: readonly LanceManifest['fields'][number][];
  readonly nullableLayers: readonly boolean[];
  readonly structuralLayers: readonly LanceRepDefLayer[];
}

function repeatedLeafPath(
  field: LanceManifest['fields'][number],
  fields: readonly LanceManifest['fields'][number][],
): LanceRepeatedLeafPath {
  const reverseContainers: LanceManifest['fields'][number][] = [];
  let ancestorId = field.parentId;
  while (ancestorId !== -1) {
    const ancestor = fields.find((candidate) => candidate.id === ancestorId);
    if (ancestor === undefined) {
      throw new LanceError('CORRUPT_FILE', 'Blob field has a missing schema ancestor');
    }
    if (ancestor.kind === 'repeated') {
      if (!isListLogicalType(ancestor.logicalType) &&
          ancestor.logicalType !== 'map') {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Blob scans require List, LargeList, or Map repeated ancestors');
      }
      reverseContainers.push(ancestor);
    } else if (ancestor.kind === 'parent' && ancestor.logicalType === 'struct') {
      reverseContainers.push(ancestor);
    } else {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Blob scans require Struct, List, LargeList, or Map ancestors');
    }
    ancestorId = ancestor.parentId;
  }
  const containers = reverseContainers.reverse();
  const listFields = containers.filter((candidate) => candidate.kind === 'repeated');
  const mapEntryStructIds = new Set(containers
    .filter((candidate) => candidate.kind === 'repeated' && candidate.logicalType === 'map')
    .map((candidate) => fields.find((child) => child.parentId === candidate.id)?.id)
    .filter((id): id is number => id !== undefined));
  const isMapEntryStruct = (candidate: LanceManifest['fields'][number]): boolean =>
    candidate.kind === 'parent' && candidate.logicalType === 'struct' && mapEntryStructIds.has(candidate.id);
  const firstListIndex = containers.findIndex((candidate) => candidate.kind === 'repeated');
  const lastListIndex = containers.findLastIndex((candidate) => candidate.kind === 'repeated');
  let seenList = false;
  let seenStructAfterList = false;
  const interleaved = containers.some((container) => {
    if (container.kind === 'repeated') {
      const matched = seenStructAfterList;
      seenList = true;
      return matched;
    }
    if (seenList && container.kind === 'parent' && container.logicalType === 'struct') {
      seenStructAfterList = true;
    }
    return false;
  });
  const structFields = (lastListIndex < 0
    ? containers.slice().reverse()
    : containers.slice(lastListIndex + 1).reverse()).filter((candidate) => !isMapEntryStruct(candidate));
  const outerStructFields = firstListIndex < 0
    ? []
    : containers.slice(0, firstListIndex).reverse();
  const nullableLayers = [field, ...containers.slice().reverse()
    .filter((candidate) => candidate.kind === 'parent')]
    .map((candidate) => candidate.nullable);
  const repeatedStructuralLayers: LanceRepDefLayer[] = [];
  for (const repeated of listFields.slice().reverse()) {
    if (repeated.logicalType === 'map') repeatedStructuralLayers.push(1);
    repeatedStructuralLayers.push(repeated.nullable ? 4 : 2);
  }
  const structuralLayers: LanceRepDefLayer[] = interleaved
    ? [field.nullable ? 3 : 1, ...containers.slice().reverse().map((candidate): LanceRepDefLayer =>
      candidate.kind === 'repeated'
        ? candidate.nullable ? 4 : 2
        : candidate.nullable ? 3 : 1)]
    : [
      ...[field, ...structFields].map((candidate) => candidate.nullable ? 3 : 1),
      ...repeatedStructuralLayers,
      ...outerStructFields.map((candidate) => candidate.nullable ? 3 : 1),
    ];
  return {
    field,
    containers,
    interleaved,
    listFields,
    structFields,
    outerStructFields,
    nullableLayers,
    structuralLayers,
  };
}

function interleavedLeafPath(
  field: LanceManifest['fields'][number],
  containers: readonly LanceManifest['fields'][number][],
): LanceRepeatedLeafPath {
  const listFields = containers.filter((candidate) => candidate.kind === 'repeated');
  if (listFields.length < 1) {
    throw new LanceError('CORRUPT_FILE', 'Structured leaf path must contain a List ancestor');
  }
  let seenList = false;
  let seenStructAfterList = false;
  let mapNestedInList = false;
  let seenSequence = false;
  const interleaved = containers.some((container) => {
    if (container.kind === 'repeated') {
      if (container.logicalType === 'map' && seenSequence) mapNestedInList = true;
      if (isListLogicalType(container.logicalType)) seenSequence = true;
      const matched = seenStructAfterList;
      seenList = true;
      return matched;
    }
    if (seenList && container.kind === 'parent' && container.logicalType === 'struct') {
      seenStructAfterList = true;
    }
    return false;
  });
  const nullableLayers = [field, ...containers.slice().reverse()
    .filter((candidate) => candidate.kind === 'parent')]
    .map((candidate) => candidate.nullable);
  const structuralLayers: LanceRepDefLayer[] = [
    field.nullable ? 3 : 1,
    ...containers.slice().reverse().map((candidate): LanceRepDefLayer => candidate.kind === 'repeated'
      ? candidate.nullable ? 4 : 2
      : candidate.nullable ? 3 : 1),
  ];
  const firstListIndex = containers.findIndex((candidate) => candidate.kind === 'repeated');
  const lastListIndex = containers.findLastIndex((candidate) => candidate.kind === 'repeated');
  return {
    field,
    containers,
    interleaved: interleaved || mapNestedInList,
    listFields,
    structFields: containers.slice(lastListIndex + 1).reverse(),
    outerStructFields: containers.slice(0, firstListIndex).reverse(),
    nullableLayers,
    structuralLayers,
  };
}

function sparseStructuredLeafPath(
  path: LanceListLeafPath,
  outerStructFields: readonly LanceManifest['fields'][number][],
): LanceRepeatedLeafPath | undefined {
  const structuralContainers = path.interleavedContainers ?? path.sparseStructuralContainers;
  if (structuralContainers === undefined) return undefined;
  return interleavedLeafPath(
    path.field,
    [...outerStructFields].reverse().concat(structuralContainers),
  );
}

function listLeafPaths(
  field: LanceManifest['fields'][number],
  fields: readonly LanceManifest['fields'][number][],
  options: { readonly allowMapStructFixedSizeListLeaves?: boolean } = {},
): {
  readonly lists: readonly LanceManifest['fields'][number][];
  readonly leaves: readonly LanceListLeafPath[];
} {
  const lists: LanceManifest['fields'][number][] = [];
  let current = field;
  for (let depth = 0; depth < 64; depth += 1) {
    if (current.kind !== 'repeated' || !isListLogicalType(current.logicalType)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Nested list scans require list or large-list fields');
    }
    lists.push(current);
    const child = listChildField(current, fields);
    if (child.kind === 'leaf') return { lists, leaves: [{ field: child, structFields: [] }] };
    if (isBlobField(child)) {
      return { lists, leaves: [{ field: child, structFields: [] }] };
    }
    if (child.kind === 'parent' && child.logicalType === 'struct') {
      const fixedSizeListOptions = {
        allowFixedSizeListLeaves: options.allowMapStructFixedSizeListLeaves ?? true,
      };
      const primitiveLeaves = mapStructLeafPaths(child, fields, {
        skipBlobFields: true,
        ...fixedSizeListOptions,
      });
      const blobLeaves = listStructBlobLeafPaths(child, fields);
      const nestedPrimitiveLeaves = listStructPrimitiveLeafPaths(
        child,
        fields,
        lists,
        { ...fixedSizeListOptions, allowNestedMaps: true },
      );
      const leaves: LanceListLeafPath[] = [
        ...primitiveLeaves.map((path) => ({
          field: path.field,
          structFields: path.ancestors,
          ...(path.ancestors.length === 0 ? {} : {
            sparseStructuralContainers: [...lists, ...path.ancestors.slice().reverse()],
          }),
        })),
        ...nestedPrimitiveLeaves.map((path) => ({
          field: path.field,
          structFields: path.ancestors,
          interleavedContainers: path.containers,
        })),
        ...blobLeaves.map((path) => ({
          field: path.field,
          structFields: path.ancestors,
          ...(path.containers.some((container) => container.kind === 'repeated')
            ? { interleavedContainers: [...lists, ...path.containers] }
            : { sparseStructuralContainers: [...lists, ...path.containers] }),
        })),
      ];
      if (leaves.length === 0) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'List Struct items require at least one readable field');
      }
      return { lists, leaves };
    }
    if (child.kind === 'repeated' && child.logicalType === 'map') {
      const mapChildren = fields.filter((candidate) => candidate.parentId === child.id);
      const entries = mapChildren[0];
      const entryChildren = entries === undefined
        ? []
        : fields.filter((candidate) => candidate.parentId === entries.id);
      const key = entryChildren[0];
      const value = entryChildren[1];
      if (mapChildren.length !== 1 || entries?.kind !== 'parent' ||
          entries.logicalType !== 'struct' || entries.nullable || entryChildren.length !== 2 ||
          key?.kind !== 'leaf' || key.name !== 'key' || key.nullable ||
          value === undefined || value.name !== 'value' || key.logicalType === 'null' ||
          fixedSizeListType(key.logicalType) !== undefined) {
        throw new LanceError(
          'UNSUPPORTED_FEATURE',
          'List scans support Maps with primitive scalar keys',
        );
      }
      if (!isVariableWidthType(key.logicalType)) {
        try {
          primitiveByteWidth(key.logicalType);
        } catch {
          throw new LanceError('UNSUPPORTED_FEATURE', 'List scans support Maps with primitive scalar keys');
        }
      }
      const hasRepeatedStructValue = value.kind === 'parent' && value.logicalType === 'struct' &&
        listStructPrimitiveLeafPaths(value, fields, [child, entries], {
          allowFixedSizeListLeaves: true,
          allowNestedMaps: true,
        }).length > 0;
      const hasInterleavedListValue = value.kind === 'repeated' && isListLogicalType(value.logicalType) &&
        listStructPrimitiveLeafPaths(value, fields, [], {
          allowFixedSizeListLeaves: true,
          allowNestedMaps: true,
        }).length > 0;
      if (hasInterleavedListValue) {
        const nestedPaths = listStructPrimitiveLeafPaths(entries, fields, [...lists, child], {
          allowFixedSizeListLeaves: true,
          allowNestedMaps: true,
          includeMapLeaves: true,
        });
        return {
          lists,
          leaves: nestedPaths.map((path) => ({
            field: path.field,
            structFields: [],
            interleavedContainers: path.containers,
          })),
        };
      }
      if (hasRepeatedStructValue || (value.kind === 'repeated' &&
          (value.logicalType === 'map' || listContainsMapField(value, fields)))) {
        const mapPlan = recursiveMapNode(child, fields, [], true);
        const mapLeafPaths = recursiveMapLeafPaths(mapPlan);
        const outerListFields = [...lists];
        const deepestRepeatedPath = mapLeafPaths.reduce(
          (deepest, path) => {
            const repeated = path.interleavedContainers === undefined
              ? path.repeatedFields
              : path.interleavedContainers.filter((container) => container.kind === 'repeated');
            return repeated.length > deepest.length ? repeated : deepest;
          },
          [] as readonly LanceManifest['fields'][number][],
        );
        const repeatedDepth = mapLeafPaths.reduce(
          (deepest, path) => Math.max(
            deepest,
            path.interleavedContainers?.filter((container) => container.kind === 'repeated').length ??
              path.repeatedFields.length,
          ),
          0,
        );
        if (outerListFields.length + repeatedDepth > MAX_NESTED_REPEATED_FIELD_DEPTH) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'List Map paths exceed the supported nesting depth');
        }
        lists.push(...deepestRepeatedPath);
        return {
          lists,
          leaves: mapLeafPaths.map((leafPath) => {
            if (leafPath.interleavedContainers !== undefined) {
              const interleavedContainers = [...outerListFields, ...leafPath.interleavedContainers];
              return {
                field: leafPath.field,
                structFields: [],
                listFields: interleavedContainers.filter((container) => container.kind === 'repeated'),
                interleavedContainers,
                recursiveMapNested: { plan: mapPlan, path: leafPath },
              };
            }
            const mapFields = recursiveMapEntryLayers(mapPlan, leafPath.field);
            return {
              field: leafPath.field,
              structFields: leafPath.structFields,
              listFields: [...outerListFields, ...leafPath.repeatedFields],
              ...(leafPath.structFields.length === 0 ? {} : { decodeStructItems: true }),
              mapEntry: { mapFields },
            };
          }),
        };
      }
      const valueListFields: LanceManifest['fields'][number][] = [];
      let valueLeaf: LanceManifest['fields'][number] | undefined;
      let valueStructLeaves: readonly LanceMapStructLeafPath[] | undefined;
      if (value.kind === 'leaf') {
        valueLeaf = value;
      } else if (value.kind === 'parent' && value.logicalType === 'struct') {
        valueStructLeaves = mapStructLeafPaths(value, fields, { allowFixedSizeListLeaves: true });
      } else if (value.kind === 'repeated') {
        let currentValue = value;
        let foundValuePath = false;
        for (let valueDepth = 0; valueDepth < MAX_NESTED_REPEATED_FIELD_DEPTH; valueDepth += 1) {
          if (currentValue.kind !== 'repeated' ||
              !isListLogicalType(currentValue.logicalType)) {
            throw new LanceError('UNSUPPORTED_FEATURE', 'List Map values support nested primitive Lists');
          }
          valueListFields.push(currentValue);
          const valueChildren = fields.filter((candidate) => candidate.parentId === currentValue.id);
          if (valueChildren.length !== 1) {
            throw new LanceError('CORRUPT_FILE', `List Map value field ${currentValue.id} must have one child`);
          }
          const valueChild = valueChildren[0]!;
          if (valueChild.kind === 'leaf') {
            valueLeaf = valueChild;
            foundValuePath = true;
            break;
          }
          if (valueChild.kind === 'parent' && valueChild.logicalType === 'struct') {
            valueStructLeaves = mapStructLeafPaths(valueChild, fields, { allowFixedSizeListLeaves: true });
            foundValuePath = true;
            break;
          }
          if (valueChild.kind !== 'repeated' || valueDepth === MAX_NESTED_REPEATED_FIELD_DEPTH - 1) {
            throw new LanceError('UNSUPPORTED_FEATURE', 'List Map values exceed the supported nesting depth');
          }
          currentValue = valueChild;
        }
        if (!foundValuePath) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'List Map values exceed the supported nesting depth');
        }
      } else {
        throw new LanceError('UNSUPPORTED_FEATURE', 'List Map values require primitive scalars, Lists, or Structs');
      }
      if (valueLeaf === undefined && valueStructLeaves === undefined) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'List Map values require a primitive scalar leaf');
      }
      if (lists.length + 1 + valueListFields.length > MAX_NESTED_REPEATED_FIELD_DEPTH) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'List Map paths exceed the supported nesting depth');
      }
      for (const leaf of [
        key,
        ...(valueStructLeaves?.map((path) => path.field) ?? []),
        ...(valueLeaf === undefined ? [] : [valueLeaf]),
      ]) {
        if (fixedSizeListType(leaf.logicalType) !== undefined) continue;
        if (leaf.logicalType !== 'null' && !isVariableWidthType(leaf.logicalType)) {
          try {
            primitiveByteWidth(leaf.logicalType);
          } catch {
            throw new LanceError(
              'UNSUPPORTED_FEATURE',
              'List Map values require primitive scalar leaves',
            );
          }
        }
      }
      const outerListFields = [...lists];
      lists.push(child);
      lists.push(...valueListFields);
      const path = (
        leaf: LanceManifest['fields'][number],
        role: 'key' | 'value',
        pathLists: readonly LanceManifest['fields'][number][],
        structFields: readonly LanceManifest['fields'][number][] = [],
        decodeStructItems = false,
      ): LanceListLeafPath => ({
        field: leaf,
        structFields,
        listFields: pathLists,
        ...(decodeStructItems ? { decodeStructItems: true } : {}),
        mapEntry: {
          mapFields: [{ mapField: child, entries, key, value, role }],
        },
      });
      const mapLists = [...outerListFields, child];
      return {
        lists,
        leaves: [
          path(key, 'key', mapLists),
          ...(valueStructLeaves === undefined
            ? [path(valueLeaf!, 'value', [...mapLists, ...valueListFields])]
            : valueStructLeaves.map((valuePath) => path(
              valuePath.field,
              'value',
              [...mapLists, ...valueListFields],
              valuePath.ancestors,
              true,
            ))),
        ],
      };
    }
    current = child;
  }
  throw new LanceError('UNSUPPORTED_FEATURE', 'Nested list depth exceeds the supported limit');
}

function listLeafSchemaPath(
  lists: readonly LanceManifest['fields'][number][],
  path: LanceListLeafPath,
): LanceManifest['fields'][number][] {
  if (path.interleavedContainers !== undefined) return [...path.interleavedContainers, path.field];
  const pathLists = path.listFields ?? lists;
  const mapEntries = new Map(path.mapEntry?.mapFields.map((map) => [map.mapField.id, map.entries]) ?? []);
  const fields = pathLists.flatMap((field) => {
    const entries = mapEntries.get(field.id);
    return entries === undefined ? [field] : [field, entries];
  });
  return fields.concat([...path.structFields].reverse(), path.field);
}

function missingListFields(
  lists: readonly LanceManifest['fields'][number][],
  leaves: readonly LanceListLeafPath[],
  hasLeaf: (field: LanceManifest['fields'][number]) => boolean,
): ReadonlySet<number> {
  const present = leaves.filter((path) => hasLeaf(path.field));
  const missingFields = new Set<number>();
  if (present.length === 0 || present.length === leaves.length) return missingFields;
  const presentFields = new Set(present.flatMap((path) => listLeafSchemaPath(lists, path).map((field) => field.id)));
  for (const path of leaves) {
    if (hasLeaf(path.field)) continue;
    const absent = listLeafSchemaPath(lists, path).filter((field) => !presentFields.has(field.id));
    const missing = absent[0];
    if (missing !== undefined && !missing.nullable) {
      throw new LanceError('CORRUPT_FILE', 'List data is missing a non-nullable field');
    }
    for (const field of absent) missingFields.add(field.id);
  }
  return missingFields;
}

function wrapListMapLeafValue(value: LanceScanValue, path: LanceListLeafPath): LanceScanValue {
  const mapEntry = path.mapEntry;
  if (mapEntry === undefined) return value;
  const repeatedFields = path.listFields ?? [];
  const mapsById = new Map(mapEntry.mapFields.map((layer) => [layer.mapField.id, layer]));
  const wrap = (item: LanceScanValue, fieldIndex: number): LanceScanValue => {
    if (item === null || fieldIndex >= repeatedFields.length) return item;
    const repeatedField = repeatedFields[fieldIndex]!;
    if (!Array.isArray(item)) {
      throw new LanceError('CORRUPT_FILE', 'List Map values do not match their repeated schema path');
    }
    if (repeatedField.logicalType !== 'map') {
      if (!isListLogicalType(repeatedField.logicalType)) {
        throw new LanceError('CORRUPT_FILE', 'List Map path contains an unsupported repeated field');
      }
      return item.map((child) => wrap(child, fieldIndex + 1));
    }
    const layer = mapsById.get(repeatedField.id);
    if (layer === undefined) {
      throw new LanceError('CORRUPT_FILE', 'List Map path has no entry metadata for a Map field');
    }
    return item.map((entry) => {
      if (entry === null && layer.role === 'key') {
        throw new LanceError('CORRUPT_FILE', 'Map key column contains a null key');
      }
      const childValue = wrap(entry, fieldIndex + 1);
      const field = layer.role === 'key' ? layer.key : layer.value;
      if (childValue === null && !field.nullable) {
        throw new LanceError('CORRUPT_FILE', 'Map child column contains null for a non-nullable field');
      }
      return { [field.name]: childValue };
    });
  };
  return wrap(value, 0);
}

function normalizeListLeafRow(
  value: LanceScanValue,
  path: LanceListLeafPath,
  fields: readonly LanceManifest['fields'][number][],
): LanceScanValue {
  if (path.recursiveMapNested !== undefined) {
    return normalizeRecursiveMapNestedLeafRow(
      value,
      path.recursiveMapNested.path,
      fields,
      true,
      path.interleavedContainers,
    );
  }
  return wrapListMapLeafValue(value, path);
}

function mergeListLeafValues(left: LanceScanValue, right: LanceScanValue): LanceScanValue {
  if (left === null || right === null) {
    if (left !== right) {
      throw new LanceError('CORRUPT_FILE', 'List Struct columns disagree on a nullable Struct value');
    }
    return null;
  }
  if (Array.isArray(left) || Array.isArray(right)) {
    if (!Array.isArray(left) || !Array.isArray(right) || left.length !== right.length) {
      throw new LanceError('CORRUPT_FILE', 'List Struct columns have different list shapes');
    }
    return left.map((value, index) => mergeListLeafValues(value, right[index]!));
  }
  if (typeof left !== 'object' || left instanceof Uint8Array ||
      typeof right !== 'object' || right instanceof Uint8Array) {
    throw new LanceError('CORRUPT_FILE', 'List Struct columns do not contain matching Struct paths');
  }
  const merged: Record<string, LanceScanValue> = { ...(left as LanceScanStruct) };
  for (const [name, value] of Object.entries(right as LanceScanStruct)) {
    if (Object.prototype.hasOwnProperty.call(merged, name)) {
      merged[name] = mergeListLeafValues(merged[name]!, value);
    } else {
      merged[name] = value;
    }
  }
  return merged;
}

async function* streamDecodedListLeafRows(
  reader: LanceFileReader,
  columnIndex: number,
  lists: readonly LanceManifest['fields'][number][],
  path: LanceListLeafPath,
  outerStructFields: readonly LanceManifest['fields'][number][],
): AsyncIterable<LanceScanValue> {
  const pathLists = path.listFields ?? lists;
  let pages: AsyncIterable<LancePrimitiveLevelPage>;
  const sparsePath = sparseStructuredLeafPath(path, outerStructFields);
  const interleavedPath = path.interleavedContainers === undefined
    ? undefined
    : interleavedLeafPath(path.field, [...outerStructFields].reverse().concat(path.interleavedContainers));
  let decodePathPage: ((page: LancePrimitiveLevelPage) => readonly LanceScanValue[]) | undefined;
  if (isBlobField(path.field)) {
    const storedRoot = reader.schema.fields.find((candidate) => candidate.id === path.field.id);
    if (storedRoot === undefined || storedRoot.parentId !== path.field.parentId ||
        storedRoot.nullable !== path.field.nullable) {
      throw new LanceError('CORRUPT_FILE', 'Blob List descriptor does not match the manifest field');
    }
    const descriptorFields = blobDescriptorFields(storedRoot, reader.schema.fields);
    const nullableLayers = interleavedPath?.nullableLayers ?? [path.field, ...path.structFields, ...outerStructFields]
      .map((field) => field.nullable);
    const structuralLayers: readonly LanceRepDefLayer[] = interleavedPath?.structuralLayers ?? [
      ...[path.field, ...path.structFields].map((field) => field.nullable ? 3 : 1),
      ...pathLists.slice().reverse().map((field) => field.nullable ? 4 : 2),
      ...outerStructFields.map((field) => field.nullable ? 3 : 1),
    ];
    decodePathPage = (page: LancePrimitiveLevelPage): readonly LanceScanValue[] => interleavedPath === undefined
      ? decodeListPage(page, pathLists, path.field, {
        ...(path.mapEntry === undefined ? {} : { mapEntriesStruct: true }),
        ...(path.decodeStructItems ? { decodeStructItems: true } : {}),
        structFields: path.structFields,
        outerStructFields,
      })
      : decodeInterleavedLeafPage(page, interleavedPath);
    pages = reader.streamPackedStructColumnLevels(
      columnIndex,
      descriptorFields,
      nullableLayers.some(Boolean),
      nullableLayers,
      structuralLayers,
    );
  } else {
    pages = reader.streamPrimitiveColumnLevels(columnIndex, path.field.logicalType);
  }
  for await (const page of pages) {
    const rows = page.sparseStructure !== undefined && sparsePath !== undefined
      ? decodeInterleavedSparseLeafPage(page, sparsePath)
      : interleavedPath !== undefined
        ? decodeInterleavedLeafPage(page, interleavedPath)
        : isBlobField(path.field)
          ? decodePathPage!(page)
          : decodeListPage(page, pathLists, path.field, {
        ...(path.mapEntry === undefined ? {} : { mapEntriesStruct: true }),
        ...(path.decodeStructItems ? { decodeStructItems: true } : {}),
        structFields: path.structFields,
        outerStructFields,
      });
    if (BigInt(rows.length) !== page.numRows) {
      throw new LanceError('CORRUPT_FILE', 'List child levels do not match the page row count');
    }
    yield* rows.map((row) => normalizeListLeafRow(row, path, reader.schema.fields));
  }
}

async function decodeSelectedListLeafRows(
  reader: LanceFileReader,
  columnIndex: number,
  lists: readonly LanceManifest['fields'][number][],
  path: LanceListLeafPath,
  outerStructFields: readonly LanceManifest['fields'][number][],
  selectedRows: ReadonlyMap<bigint, readonly number[]>,
  expectedRows: bigint,
  decodeOptions: { readonly mapEntriesStruct?: boolean; readonly decodeStructItems?: boolean } = {},
  signal?: AbortSignal,
): Promise<LanceSelectedStructRows> {
  const column = await reader.readColumn(columnIndex);
  const values = new Map<bigint, LanceScanValue>();
  const validities = new Map<number, Map<bigint, boolean>>();
  let pageStart = 0n;
  for (let pageIndex = 0; pageIndex < column.pages.length; pageIndex += 1) {
    signal?.throwIfAborted();
    const page = column.pages[pageIndex]!;
    const logicalRows = lancePageLogicalRowCount(page);
    const pageEnd = pageStart + logicalRows;
    const hasSelectedRows = [...selectedRows.keys()].some((row) => row >= pageStart && row < pageEnd);
    if (hasSelectedRows) {
      if (logicalRows > BigInt(Number.MAX_SAFE_INTEGER)) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Selected Lance List page is too large for this runtime');
      }
      const options = {
        ...(path.mapEntry === undefined ? {} : { mapEntriesStruct: true }),
        ...(path.decodeStructItems ? { decodeStructItems: true } : {}),
        structFields: path.structFields,
        outerStructFields,
        ...decodeOptions,
      };
      const pathLists = path.listFields ?? lists;
      const sparsePath = sparseStructuredLeafPath(path, outerStructFields);
      let decoded: LancePrimitiveLevelPage;
      if (isBlobField(path.field)) {
        const storedRoot = reader.schema.fields.find((candidate) => candidate.id === path.field.id);
        if (storedRoot === undefined || storedRoot.parentId !== path.field.parentId ||
            storedRoot.nullable !== path.field.nullable) {
          throw new LanceError('CORRUPT_FILE', 'Blob List descriptor does not match the manifest field');
        }
        const descriptorFields = blobDescriptorFields(storedRoot, reader.schema.fields);
        const interleavedPath = path.interleavedContainers === undefined
          ? undefined
          : interleavedLeafPath(path.field, [...outerStructFields].reverse().concat(path.interleavedContainers));
        const nullableLayers = interleavedPath?.nullableLayers ?? [path.field, ...path.structFields, ...outerStructFields]
          .map((field) => field.nullable);
        const structuralLayers: readonly LanceRepDefLayer[] = interleavedPath?.structuralLayers ?? [
          ...[path.field, ...path.structFields].map((field) => field.nullable ? 3 : 1),
          ...pathLists.slice().reverse().map((field) => field.nullable ? 4 : 2),
          ...outerStructFields.map((field) => field.nullable ? 3 : 1),
        ];
        decoded = await reader.decodePackedStructColumnLevelsPage(
          columnIndex,
          pageIndex,
          page,
          descriptorFields,
          nullableLayers.some(Boolean),
          nullableLayers,
          structuralLayers,
        );
      } else {
        decoded = await reader.decodePrimitiveColumnLevelsPage(
          columnIndex,
          pageIndex,
          page,
          path.field.logicalType,
        );
      }
      const interleavedPath = path.interleavedContainers !== undefined
        ? interleavedLeafPath(path.field, [...outerStructFields].reverse().concat(path.interleavedContainers))
        : undefined;
      const rows = decoded.sparseStructure !== undefined && sparsePath !== undefined
        ? decodeInterleavedSparseLeafPage(decoded, sparsePath)
        : interleavedPath === undefined
          ? decodeListPage(decoded, pathLists, path.field, options)
          : decodeInterleavedLeafPage(decoded, interleavedPath);
      const outerStructPath = decoded.sparseStructure !== undefined && sparsePath !== undefined
        ? sparsePath
        : interleavedPath;
      const outerStructValidities = outerStructPath === undefined
        ? decodeListPageWithOuterStructValidities(decoded, pathLists, options, rows.length)
        : decodeInterleavedLeafOuterStructValidities(decoded, outerStructPath, rows.length);
      if (BigInt(rows.length) !== logicalRows || decoded.numRows !== logicalRows) {
        throw new LanceError('CORRUPT_FILE', 'List child levels do not match the page row count');
      }
      for (const row of selectedRows.keys()) {
        if (row < pageStart || row >= pageEnd) continue;
        const localOffset = Number(row - pageStart);
        values.set(row, normalizeListLeafRow(rows[localOffset]!, path, reader.schema.fields));
        for (const [fieldId, rowValidities] of outerStructValidities) {
          let fieldValues = validities.get(fieldId);
          if (fieldValues === undefined) {
            fieldValues = new Map();
            validities.set(fieldId, fieldValues);
          }
          fieldValues.set(row, rowValidities[localOffset]!);
        }
      }
    }
    pageStart = pageEnd;
  }
  if (pageStart !== expectedRows) {
    throw new LanceError('CORRUPT_FILE', 'List child pages do not cover the fragment row count');
  }
  if ([...selectedRows.keys()].some((row) => !values.has(row))) {
    throw new LanceError('CORRUPT_FILE', 'List child pages do not cover every selected row');
  }
  return { values, validities };
}

async function* mergeDecodedListLeafRows(
  streams: readonly AsyncIterable<LanceScanValue>[],
): AsyncIterable<LanceScanValue> {
  const iterators = streams.map((stream) => stream[Symbol.asyncIterator]());
  try {
    while (true) {
      const next = await Promise.all(iterators.map((iterator) => iterator.next()));
      if (next.every((result) => result.done)) return;
      if (next.some((result) => result.done)) {
        throw new LanceError('CORRUPT_FILE', 'List Struct columns have different row counts');
      }
      let merged = next[0]!.value;
      for (let index = 1; index < next.length; index += 1) {
        merged = mergeListLeafValues(merged, next[index]!.value);
      }
      yield merged;
    }
  } finally {
    await Promise.all(iterators.map(async (iterator) => { await iterator.return?.(); }));
  }
}

function structAncestorFields(
  field: LanceManifest['fields'][number],
  fields: readonly LanceManifest['fields'][number][],
  options: { readonly allowNullableStructs?: boolean } = {},
): readonly LanceManifest['fields'][number][] {
  const ancestors: LanceManifest['fields'][number][] = [];
  let parentId = field.parentId;
  for (let depth = 0; parentId !== -1 && depth < 64; depth += 1) {
    const parent = fields.find((candidate) => candidate.id === parentId);
    if (parent === undefined) {
      throw new LanceError('CORRUPT_FILE', 'Repeated field references a missing parent field');
    }
    if (parent.kind !== 'parent' || parent.logicalType !== 'struct') {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Repeated fields nested in Lists or Maps require a recursive structural scan path');
    }
    if (parent.nullable && options.allowNullableStructs !== true) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Repeated fields nested in Structs currently require non-nullable Struct ancestors');
    }
    ancestors.push(parent);
    parentId = parent.parentId;
  }
  if (parentId !== -1) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Nested Struct depth exceeds the supported limit');
  }
  return ancestors;
}

function dictionaryValueType(logicalType: string): string {
  const dictionary = /^dict:(.+):(?:int8|int16|int32|int64|uint8|uint16|uint32|uint64):(?:true|false)$/u.exec(logicalType);
  return dictionary?.[1] ?? logicalType;
}

function arrowPrimitiveType(logicalType: string): ArrowDataType {
  logicalType = dictionaryValueType(logicalType);
  if (logicalType === 'null') return 'null';
  if (logicalType === 'bool') return 'bool';
  if (logicalType === 'int8') return 'int8';
  if (logicalType === 'int16') return 'int16';
  if (logicalType === 'int32' || logicalType === 'date32:day' || logicalType === 'time32:s' || logicalType === 'time32:ms') {
    if (logicalType === 'date32:day') return 'date32';
    if (logicalType === 'time32:s') return { kind: 'time', unit: 's' };
    if (logicalType === 'time32:ms') return { kind: 'time', unit: 'ms' };
    return 'int32';
  }
  if (logicalType === 'int64') return 'int64';
  if (logicalType === 'uint8') return 'uint8';
  if (logicalType === 'uint16') return 'uint16';
  if (logicalType === 'uint32') return 'uint32';
  if (logicalType === 'uint64') return 'uint64';
  if (logicalType === 'halffloat') return 'float16';
  if (logicalType === 'float') return 'float32';
  if (logicalType === 'double') return 'float64';
  if (logicalType === 'lance.bfloat16') return { kind: 'fixedSizeBinary', byteWidth: 2 };
  if (logicalType === 'string') return 'utf8';
  if (logicalType === 'large_string') return 'largeUtf8';
  if (logicalType === 'binary') return 'binary';
  if (logicalType === 'large_binary' || logicalType === 'json') return 'largeBinary';
  if (logicalType === 'date64:ms') return 'date64';
  if (logicalType === 'time64:us') return { kind: 'time', unit: 'us' };
  if (logicalType === 'time64:ns') return { kind: 'time', unit: 'ns' };
  if (logicalType === 'duration:s') return { kind: 'duration', unit: 's' };
  if (logicalType === 'duration:ms') return { kind: 'duration', unit: 'ms' };
  if (logicalType === 'duration:us') return { kind: 'duration', unit: 'us' };
  if (logicalType === 'duration:ns') return { kind: 'duration', unit: 'ns' };
  const timestamp = /^timestamp:(s|ms|us|ns)(?::(.*))?$/u.exec(logicalType);
  if (timestamp !== null) {
    const timezone = timestamp[2] === '-' ? undefined : timestamp[2] || undefined;
    if (timestamp[1] === 's') return makeTimestamp('s', timezone);
    if (timestamp[1] === 'ms') return makeTimestamp('ms', timezone);
    if (timestamp[1] === 'us') return makeTimestamp('us', timezone);
    return makeTimestamp('ns', timezone);
  }
  const decimal = parseLanceDecimalType(logicalType);
  if (decimal !== undefined) return makeDecimal(decimal.precision, decimal.scale, decimal.bitWidth);
  const fixedBinary = /^fixed_size_binary:(\d+)$/u.exec(logicalType);
  if (fixedBinary !== null) return { kind: 'fixedSizeBinary', byteWidth: Number(fixedBinary[1]) };
  throw new LanceError('UNSUPPORTED_FEATURE', `Arrow projection does not support Lance type ${logicalType}`);
}

function arrowLogicalType(
  logicalType: string,
  depth = 0,
  itemNullability: readonly boolean[] = [],
): ArrowDataType {
  if (depth >= 64) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Nested Arrow FixedSizeList depth exceeds the supported limit');
  }
  const fixedSizeList = fixedSizeListType(logicalType);
  if (fixedSizeList === undefined) return arrowPrimitiveType(logicalType);
  const childMetadata = fixedSizeList.itemType === 'lance.bfloat16'
    ? { 'ARROW:extension:name': 'lance.bfloat16' }
    : undefined;
  return {
    kind: 'fixedSizeList',
    size: fixedSizeList.dimension,
    child: makeField(
      'item',
      arrowLogicalType(fixedSizeList.itemType, depth + 1, itemNullability),
      itemNullability[depth] ?? true,
      childMetadata,
    ),
  };
}

function arrowFieldMetadata(field: LanceManifest['fields'][number]): Record<string, string> {
  const decoder = new TextDecoder();
  return Object.fromEntries([...field.metadata].map(([key, value]) => [key, decoder.decode(value)]));
}

function fixedSizeListItemNullabilityMatches(
  expected: LanceManifest['fields'][number],
  actual: LanceManifest['fields'][number],
): boolean {
  if (fixedSizeListType(expected.logicalType) === undefined) return true;
  const expectedNullability = fixedSizeListItemNullability(expected.logicalType, expected.metadata);
  const actualNullability = fixedSizeListItemNullability(actual.logicalType, actual.metadata);
  return expectedNullability.length === actualNullability.length &&
    expectedNullability.every((nullable, index) => nullable === actualNullability[index]);
}

export function arrowFieldType(
  field: LanceManifest['fields'][number],
  fields: readonly LanceManifest['fields'][number][],
  depth = 0,
): ArrowDataType {
  return arrowFieldTypeForJsonOutput(field, fields, 'binary', depth);
}

function arrowFieldOutputMetadata(
  field: LanceManifest['fields'][number],
  jsonOutput: LanceJsonOutput,
): Record<string, string> {
  const metadata = arrowFieldMetadata(field);
  if (field.logicalType === 'json' && jsonOutput !== 'binary') {
    metadata['ARROW:extension:name'] = 'arrow.json';
  }
  return metadata;
}

function arrowFieldTypeForJsonOutput(
  field: LanceManifest['fields'][number],
  fields: readonly LanceManifest['fields'][number][],
  jsonOutput: LanceJsonOutput,
  depth = 0,
): ArrowDataType {
  if (isBlobField(field)) return 'largeBinary';
  if (field.kind === 'leaf') {
    if (field.logicalType === 'json' && jsonOutput !== 'binary') {
      return jsonOutput === 'large_text' ? 'largeUtf8' : 'utf8';
    }
    const fixedSizeList = fixedSizeListType(field.logicalType);
    if (fixedSizeList === undefined) return arrowPrimitiveType(field.logicalType);
    return arrowLogicalType(
      field.logicalType,
      0,
      fixedSizeListItemNullability(field.logicalType, field.metadata),
    );
  }
  if (field.kind === 'parent') {
    const children = structChildFields(field, fields);
    if (depth >= 64) throw new LanceError('UNSUPPORTED_FEATURE', 'Nested struct depth exceeds the supported limit');
    return struct(children.map((child) =>
      makeField(
        child.name,
        arrowFieldTypeForJsonOutput(child, fields, jsonOutput, depth + 1),
        child.nullable,
        arrowFieldOutputMetadata(child, jsonOutput),
      )));
  }
  if (field.kind === 'repeated' && field.logicalType === 'map') {
    const entries = mapEntriesField(field, fields);
    const pair = structChildFields(entries, fields);
    if (pair.length !== 2 || pair[0]!.nullable) {
      throw new LanceError('CORRUPT_FILE', 'Map entries require a non-nullable key and a value');
    }
    return { kind: 'map', child: makeField(
      entries.name,
      arrowFieldTypeForJsonOutput(entries, fields, jsonOutput, depth + 1),
      entries.nullable,
      arrowFieldOutputMetadata(entries, jsonOutput),
    ), keysSorted: false };
  }
  if (field.kind !== 'repeated' || !isListLogicalType(field.logicalType)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Arrow batches currently require primitive or list fields');
  }
  if (depth >= 64) throw new LanceError('UNSUPPORTED_FEATURE', 'Nested list depth exceeds the supported limit');
  const child = listChildField(field, fields);
  const valueField = makeField(
    child.name,
    arrowFieldTypeForJsonOutput(child, fields, jsonOutput, depth + 1),
    child.nullable,
    arrowFieldOutputMetadata(child, jsonOutput),
  );
  return { kind: isLargeListLogicalType(field.logicalType) ? 'largeList' : 'list', child: valueField };
}

function arrowValidity(values: readonly unknown[]): { readonly nullCount: number; readonly nullBitmap?: Uint8Array } {
  let nullCount = 0;
  const nullBitmap = new Uint8Array(Math.ceil(values.length / 8));
  for (let index = 0; index < values.length; index += 1) {
    if (values[index] === null || values[index] === undefined) {
      nullCount += 1;
    } else {
      nullBitmap[Math.floor(index / 8)]! |= 1 << (index % 8);
    }
  }
  return {
    nullCount,
    ...(nullCount === 0 ? {} : { nullBitmap }),
  };
}

function bfloat16BytesToNumber(value: unknown): number | undefined {
  if (!(value instanceof Uint8Array) || value.byteLength !== 2) return undefined;
  const bits = new DataView(value.buffer, value.byteOffset, 2).getUint16(0, true);
  const view = new DataView(new ArrayBuffer(4));
  view.setUint32(0, bits << 16, true);
  return view.getFloat32(0, true);
}

export function makeArrowPrimitiveVector(
  values: readonly LancePrimitiveValue[],
  logicalType: string,
): ArrowVector<ArrowDataType> {
  logicalType = dictionaryValueType(logicalType);
  const type = arrowPrimitiveType(logicalType);
  const validity = arrowValidity(values);
  const props: VectorBuffers = {
    length: values.length,
    nullCount: validity.nullCount,
    ...(validity.nullBitmap === undefined ? {} : { nullBitmap: validity.nullBitmap }),
  };
  const getNumber = (value: LancePrimitiveValue | undefined): number =>
    typeof value === 'number' ? value : 0;
  const getBigInt = (value: LancePrimitiveValue | undefined): bigint =>
    typeof value === 'bigint' ? value : 0n;

  if (logicalType === 'null') {
    return vectorFromBuffers(type, props);
  }
  if (logicalType === 'bool') {
    const data = new Uint8Array(Math.ceil(values.length / 8));
    for (let index = 0; index < values.length; index += 1) {
      if (values[index] === true) data[Math.floor(index / 8)]! |= 1 << (index % 8);
    }
    props.data = data;
  } else if (logicalType === 'int8') {
    props.data = Int8Array.from(values, (value) => getNumber(value));
  } else if (logicalType === 'uint8') {
    props.data = Uint8Array.from(values, (value) => getNumber(value));
  } else if (logicalType === 'int16') {
    props.data = Int16Array.from(values, (value) => getNumber(value));
  } else if (logicalType === 'uint16') {
    props.data = Uint16Array.from(values, (value) => getNumber(value));
  } else if (logicalType === 'int32' || logicalType === 'date32:day' || logicalType === 'time32:s' || logicalType === 'time32:ms') {
    props.data = Int32Array.from(values, (value) => getNumber(value));
  } else if (logicalType === 'uint32') {
    props.data = Uint32Array.from(values, (value) => getNumber(value));
  } else if (logicalType === 'int64' || logicalType === 'date64:ms' || logicalType.startsWith('timestamp:') ||
      logicalType.startsWith('duration:') || logicalType === 'time64:us' || logicalType === 'time64:ns') {
    props.data = BigInt64Array.from(values, (value) => getBigInt(value));
  } else if (logicalType === 'uint64') {
    props.data = BigUint64Array.from(values, (value) => getBigInt(value));
  } else if (logicalType === 'halffloat') {
    props.data = Uint16Array.from(values, (value) => value === null ? 0 : encodeFloat16(getNumber(value)));
  } else if (logicalType === 'float') {
    props.data = Float32Array.from(values, (value) => getNumber(value));
  } else if (logicalType === 'double') {
    props.data = Float64Array.from(values, (value) => getNumber(value));
  } else if (logicalType === 'string' || logicalType === 'large_string' || logicalType === 'binary' ||
      logicalType === 'large_binary' || logicalType === 'json') {
    const encoder = logicalType === 'string' || logicalType === 'large_string' ? new TextEncoder() : undefined;
    const encoded = values.map((value) => value === null
      ? new Uint8Array(0)
      : typeof value === 'string'
        ? encoder!.encode(value)
        : value as Uint8Array);
    const totalBytes = encoded.reduce((total, bytes) => total + bytes.byteLength, 0);
    if (!Number.isSafeInteger(totalBytes)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Arrow variable-width values exceed the runtime limit');
    }
    const usesLargeOffsets = logicalType === 'large_string' || logicalType === 'large_binary' || logicalType === 'json';
    if (!usesLargeOffsets && totalBytes > 0x7fff_ffff) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Arrow variable-width values exceed the 32-bit offset range');
    }
    const bytes = new Uint8Array(totalBytes);
    const offsets = usesLargeOffsets
      ? new BigInt64Array(values.length + 1)
      : new Int32Array(values.length + 1);
    let byteOffset = 0;
    for (let index = 0; index < values.length; index += 1) {
      bytes.set(encoded[index]!, byteOffset);
      byteOffset += encoded[index]!.byteLength;
      if (offsets instanceof BigInt64Array) offsets[index + 1] = BigInt(byteOffset);
      else offsets[index + 1] = byteOffset;
    }
    props.valueOffsets = offsets;
    props.data = bytes;
  } else if (logicalType.startsWith('decimal:')) {
    const decimalType = parseLanceDecimalType(logicalType);
    if (decimalType === undefined) throw new LanceError('CORRUPT_FILE', 'Decimal field has an invalid type descriptor');
    const bitWidth = decimalType.bitWidth;
    const wordsPerValue = bitWidth / 32;
    const data = new Uint32Array(values.length * wordsPerValue);
    for (let index = 0; index < values.length; index += 1) {
      let value = BigInt.asUintN(bitWidth, getBigInt(values[index]));
      for (let word = 0; word < wordsPerValue; word += 1) {
        data[index * wordsPerValue + word] = Number(value & 0xffff_ffffn);
        value >>= 32n;
      }
    }
    props.data = data;
  } else if (logicalType === 'lance.bfloat16' || logicalType.startsWith('fixed_size_binary:')) {
    const width = primitiveByteWidth(logicalType);
    const data = new Uint8Array(values.length * width);
    for (let index = 0; index < values.length; index += 1) {
      const value = values[index];
      if (value instanceof Uint8Array) data.set(value, index * width);
    }
    props.data = data;
  } else {
    throw new LanceError('UNSUPPORTED_FEATURE', `Arrow vector construction does not support Lance type ${logicalType}`);
  }

  return vectorFromBuffers(type, props);
}

function makeArrowFieldVector(
  values: readonly LanceScanValue[],
  field: LanceManifest['fields'][number],
  fields: readonly LanceManifest['fields'][number][],
  jsonOutput: LanceJsonOutput = 'text',
): ArrowVector<ArrowDataType> {
  if (isBlobField(field)) {
    return makeArrowPrimitiveVector(values as readonly LancePrimitiveValue[], 'large_binary');
  }
  if (field.kind === 'leaf') {
    if (field.logicalType === 'json' && jsonOutput !== 'binary') {
      const textValues = values.map((value): LancePrimitiveValue => {
        if (value === null) return null;
        if (!(value instanceof Uint8Array)) {
          throw new LanceError('CORRUPT_FILE', 'Lance JSON scan value is not a byte array');
        }
        return decodeLanceJsonText(value);
      });
      return makeArrowPrimitiveVector(textValues, jsonOutput === 'large_text' ? 'large_string' : 'string');
    }
    const fixedSizeList = fixedSizeListType(field.logicalType);
    if (fixedSizeList !== undefined) {
      return makeArrowFixedSizeListVector(
        values,
        field.logicalType,
        fixedSizeListItemNullability(field.logicalType, field.metadata),
      );
    }
    return makeArrowPrimitiveVector(values as readonly LancePrimitiveValue[], field.logicalType);
  }
  if (field.kind === 'parent') {
    const children = structChildFields(field, fields);
    const validity = arrowValidity(values);
    const childVectors = children.map((child) => {
      const childValues = values.map((value) => {
        if (value === null) return null;
        const item = (value as Readonly<Record<string, LanceScanValue>>)[child.name] ?? null;
        if (item === null && !child.nullable) {
          throw new LanceError('CORRUPT_FILE', `Missing values in required field ${field.name}.${child.name}`);
        }
        return item;
      });
      return makeArrowFieldVector(childValues, child, fields, jsonOutput);
    });
    return vectorFromBuffers(arrowFieldTypeForJsonOutput(field, fields, jsonOutput), {
      length: values.length,
      nullCount: validity.nullCount,
      ...(validity.nullBitmap === undefined ? {} : { nullBitmap: validity.nullBitmap }),
      children: childVectors,
    });
  }
  if (field.kind === 'repeated' && field.logicalType === 'map') {
    const entries = mapEntriesField(field, fields);
    const offsets = new Int32Array(values.length + 1);
    const validity = arrowValidity(values);
    const entryValues: LanceScanValue[] = [];
    for (let index = 0; index < values.length; index += 1) {
      const row = values[index];
      if (row !== null) {
        if (!Array.isArray(row)) {
          throw new LanceError('CORRUPT_FILE', 'Map scan row is not an entry array');
        }
        for (const entry of row as readonly LanceScanValue[]) entryValues.push(entry);
      }
      if (entryValues.length > 0x7fff_ffff) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Arrow Map entries exceed the 32-bit offset range');
      }
      offsets[index + 1] = entryValues.length;
    }
    const entriesVector = makeArrowFieldVector(entryValues, entries, fields, jsonOutput);
    return vectorFromBuffers(arrowFieldTypeForJsonOutput(field, fields, jsonOutput), {
      length: values.length,
      nullCount: validity.nullCount,
      ...(validity.nullBitmap === undefined ? {} : { nullBitmap: validity.nullBitmap }),
      valueOffsets: offsets,
      children: [entriesVector],
    });
  }
  if (field.kind !== 'repeated' || !isListLogicalType(field.logicalType)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Arrow vector construction requires a primitive field or list');
  }
  const child = listChildField(field, fields);
  const listType = arrowFieldTypeForJsonOutput(field, fields, jsonOutput);
  const listOffsets = isLargeListLogicalType(field.logicalType)
    ? new BigInt64Array(values.length + 1)
    : new Int32Array(values.length + 1);
  const validity = arrowValidity(values);
  const childValues: LanceScanValue[] = [];
  for (let index = 0; index < values.length; index += 1) {
    const row = values[index];
    if (Array.isArray(row)) {
      for (const child of row as readonly LanceScanValue[]) childValues.push(child);
    }
    if (listOffsets instanceof BigInt64Array) listOffsets[index + 1] = BigInt(childValues.length);
    else {
      if (childValues.length > 0x7fff_ffff) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Arrow list values exceed the 32-bit offset range');
      }
      listOffsets[index + 1] = childValues.length;
    }
  }
  const childVector = makeArrowFieldVector(childValues, child, fields, jsonOutput);
  return vectorFromBuffers(listType, {
    length: values.length,
    nullCount: validity.nullCount,
    ...(validity.nullBitmap === undefined ? {} : { nullBitmap: validity.nullBitmap }),
    valueOffsets: listOffsets,
    children: [childVector],
  });
}

function makeArrowFixedSizeListVector(
  values: readonly LanceScanValue[],
  logicalType: string,
  itemNullability: readonly boolean[] = [],
  depth = 0,
): ArrowVector<ArrowDataType> {
  if (depth >= 64) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Nested Arrow FixedSizeList depth exceeds the supported limit');
  }
  const fixedSizeList = fixedSizeListType(logicalType);
  if (fixedSizeList === undefined) {
    throw new LanceError('INTERNAL_ERROR', 'Arrow FixedSizeList vector requires a FixedSizeList type');
  }
  const childValues: LanceScanValue[] = [];
  for (const value of values) {
    if (value === null) {
      for (let index = 0; index < fixedSizeList.dimension; index += 1) childValues.push(null);
      continue;
    }
    if (!Array.isArray(value) || value.length !== fixedSizeList.dimension) {
      throw new LanceError('CORRUPT_FILE', 'FixedSizeList row does not match its declared dimension');
    }
    for (const child of value as readonly LanceScanValue[]) childValues.push(child);
  }
  const childVector = fixedSizeListType(fixedSizeList.itemType) === undefined
    ? makeArrowPrimitiveVector(childValues as readonly LancePrimitiveValue[], fixedSizeList.itemType)
    : makeArrowFixedSizeListVector(childValues, fixedSizeList.itemType, itemNullability, depth + 1);
  const validity = arrowValidity(values);
  return vectorFromBuffers(arrowLogicalType(logicalType, depth, itemNullability), {
    length: values.length,
    nullCount: validity.nullCount,
    ...(validity.nullBitmap === undefined ? {} : { nullBitmap: validity.nullBitmap }),
    children: [childVector],
  });
}

function normalizeSparseListLayers(
  structure: NonNullable<LancePrimitiveLevelPage['sparseStructure']>,
  listFields: readonly LanceManifest['fields'][number][],
  leafField: LanceManifest['fields'][number],
  structFields: readonly LanceManifest['fields'][number][],
  outerStructFields: readonly LanceManifest['fields'][number][],
): NonNullable<LancePrimitiveLevelPage['sparseStructure']> {
  type Slot = { readonly kind: 'list' } | { readonly kind: 'validity'; readonly nullable: boolean };
  const slots: Slot[] = [];
  const addStruct = (field: LanceManifest['fields'][number]) =>
    slots.push({ kind: 'validity', nullable: field.nullable });
  for (const field of [...outerStructFields].reverse()) addStruct(field);
  for (const field of listFields) {
    slots.push({ kind: 'list' });
    if (field.logicalType === 'map') slots.push({ kind: 'validity', nullable: false });
  }
  for (const field of [...structFields].reverse()) addStruct(field);
  // A structural FixedSizeList carries its own validity. Dense tensor values
  // instead use a separate validity layer at the leaf domain.
  if (fixedSizeListType(leafField.logicalType) === undefined ||
      !structure.layers.some((layer) => layer.kind === 'fixed_size_list')) {
    addStruct(leafField);
  }

  const layers: typeof structure.layers[number][] = [];
  let sourceIndex = 0;
  let visible = new Uint8Array(structure.outerDomainSize).fill(1);
  for (let slotIndex = 0; slotIndex < slots.length; slotIndex += 1) {
    const slot = slots[slotIndex]!;
    if (slot.kind === 'list') {
      const layer = structure.layers[sourceIndex];
      if (layer?.kind !== 'list') return structure;
      if (layer.parentDomainSize !== visible.length || layer.valid.length !== visible.length ||
          layer.offsets.length !== visible.length + 1) return structure;
      const children = new Uint8Array(layer.childDomainSize);
      for (let parent = 0; parent < visible.length; parent += 1) {
        const start = layer.offsets[parent]!;
        const end = layer.offsets[parent + 1]!;
        if (start < 0 || end < start || end > children.length) return structure;
        children.fill(visible[parent] && layer.valid[parent] ? 1 : 0, start, end);
      }
      visible = children;
      layers.push(layer);
      sourceIndex += 1;
      continue;
    }
    const layer = structure.layers[sourceIndex];
    if (layer?.kind !== 'validity') continue;
    if (layer.parentDomainSize !== visible.length || layer.childDomainSize !== visible.length ||
        layer.valid.length !== visible.length) return structure;
    if (!slot.nullable) {
      let followingNullable = 0;
      for (let index = slotIndex + 1; index < slots.length; index += 1) {
        const following = slots[index]!;
        if (following.kind === 'list') break;
        if (following.nullable) followingNullable += 1;
      }
      let available = 0;
      while (structure.layers[sourceIndex + available]?.kind === 'validity') available += 1;
      if (available <= followingNullable) continue;
      // Writers may retain validity for non-nullable children masked by a null parent.
      if (layer.valid.some((valid, index) => visible[index] && !valid)) {
        throw new LanceError('CORRUPT_FILE', 'Sparse Struct contains a null for a non-nullable field');
      }
      sourceIndex += 1;
    } else {
      layers.push(layer);
      sourceIndex += 1;
    }
    visible = visible.map((active, index) => active && layer.valid[index] ? 1 : 0);
  }
  layers.push(...structure.layers.slice(sourceIndex));
  return { ...structure, layers };
}

function decodeSparseListPage(
  page: LancePrimitiveLevelPage & {
    readonly sparseStructure: NonNullable<LancePrimitiveLevelPage['sparseStructure']>;
    readonly valueFixedSizeListDimensions?: readonly number[];
  },
  listFields: readonly LanceManifest['fields'][number][],
  leafField: LanceManifest['fields'][number],
  options: {
    readonly mapEntriesStruct?: boolean;
    readonly decodeStructItems?: boolean;
    readonly structFields?: readonly LanceManifest['fields'][number][];
    readonly outerStructFields?: readonly LanceManifest['fields'][number][];
  },
): readonly LanceScanValue[] {
  const structFields = options.structFields ?? [];
  const outerStructFields = options.outerStructFields ?? [];
  const outerNullableStructFields = [...outerStructFields].reverse().filter((field) => field.nullable);
  const sparseMapStruct = options.mapEntriesStruct === true && structFields.length > 0;
  if (listFields.length === 0 || listFields.length > MAX_NESTED_REPEATED_FIELD_DEPTH ||
    (structFields.length > 0 && !sparseMapStruct) ||
    (sparseMapStruct && !listFields.some((field) => field.logicalType === 'map'))) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Sparse planar List and Map scans require primitive leaves or Map Struct values');
  }
  const structure = normalizeSparseListLayers(
    page.sparseStructure,
    listFields,
    leafField,
    structFields,
    outerStructFields,
  );
  if (structure.outerDomainSize !== Number(page.numRows) ||
    page.items.length !== structure.terminalDomainSize) {
    throw new LanceError('CORRUPT_FILE', 'Sparse planar List domains do not match the decoded page');
  }
  const listLayers = structure.layers.filter((layer) => layer.kind === 'list');
  const fixedSizeListLayers = structure.layers.filter((layer) => layer.kind === 'fixed_size_list');
  if (listLayers.length !== listFields.length) {
    throw new LanceError('CORRUPT_FILE', 'Sparse planar List layers do not match the schema path');
  }
  for (let index = 0; index < listLayers.length; index += 1) {
    const layer = listLayers[index]!;
    const field = listFields[index]!;
    if (layer.valid.length !== layer.parentDomainSize ||
      layer.offsets.length !== layer.parentDomainSize + 1 ||
      layer.offsets[0] !== 0 || layer.offsets[layer.offsets.length - 1] !== layer.childDomainSize) {
      throw new LanceError('CORRUPT_FILE', 'Sparse planar List offsets do not match their domains');
    }
    if (!field.nullable && layer.valid.some((valid) => !valid)) {
      throw new LanceError('CORRUPT_FILE', 'Sparse planar List contains a null for a non-nullable field');
    }
  }

  const expectedDimensions: number[] = [];
  let itemType = leafField.logicalType;
  while (fixedSizeListType(itemType) !== undefined) {
    const fixed = fixedSizeListType(itemType)!;
    expectedDimensions.push(fixed.dimension);
    itemType = fixed.itemType;
  }
  const fixedSizeListItemValidities = fixedSizeListItemNullability(
    leafField.logicalType,
    leafField.metadata,
  );
  const actualDimensions = [
    ...fixedSizeListLayers.map((layer) => layer.dimension),
    ...(page.valueFixedSizeListDimensions ?? []),
  ];
  if (actualDimensions.length !== expectedDimensions.length ||
    actualDimensions.some((dimension, index) => dimension !== expectedDimensions[index])) {
    throw new LanceError('CORRUPT_FILE', 'Sparse planar FixedSizeList layers do not match the leaf schema');
  }
  for (let index = 0; index < fixedSizeListLayers.length; index += 1) {
    const nullable = index === 0
      ? leafField.nullable
      : fixedSizeListItemValidities[index - 1] ?? true;
    if (!nullable && fixedSizeListLayers[index]!.valid.some((valid) => !valid)) {
      throw new LanceError('CORRUPT_FILE', 'Sparse planar FixedSizeList contains nulls for a non-nullable item field');
    }
  }

  const structValidityFields = [...structFields].reverse().filter((field) => field.nullable);
  const leafValidityIndex = outerNullableStructFields.length + listFields.length + structValidityFields.length;
  if (leafField.nullable && (fixedSizeListType(leafField.logicalType) === undefined ||
      structure.layers[leafValidityIndex]?.kind === 'validity')) {
    structValidityFields.push(leafField);
  }

  if (sparseMapStruct) {
    const expectedValidityFields = structValidityFields;
    const outerLayerCount = outerNullableStructFields.length;
    const listLayerStart = outerLayerCount;
    const validityLayerStart = listLayerStart + listFields.length;
    const fixedSizeListLayerStart = validityLayerStart + expectedValidityFields.length;
    const terminalValidity = fixedSizeListLayers.length > 0
      ? structure.layers[fixedSizeListLayerStart + fixedSizeListLayers.length]
      : undefined;
    const hasTerminalValidity = terminalValidity?.kind === 'validity';
    if (structure.layers.length !== fixedSizeListLayerStart + fixedSizeListLayers.length + Number(hasTerminalValidity) ||
      structure.layers.slice(0, outerLayerCount).some((layer) => layer.kind !== 'validity' ||
        layer.parentDomainSize !== structure.outerDomainSize ||
        layer.childDomainSize !== structure.outerDomainSize ||
        layer.valid.length !== structure.outerDomainSize)) {
      throw new LanceError('CORRUPT_FILE', 'Sparse Map Struct layers do not match the value schema path');
    }
    let listDomainSize = structure.outerDomainSize;
    for (let index = 0; index < listFields.length; index += 1) {
      const layer = structure.layers[listLayerStart + index];
      if (layer?.kind !== 'list' || layer.parentDomainSize !== listDomainSize ||
        layer.offsets.length !== layer.parentDomainSize + 1 ||
        layer.childDomainSize !== layer.offsets[layer.offsets.length - 1]) {
        throw new LanceError('CORRUPT_FILE', 'Sparse Map Struct list layers do not match their schema path');
      }
      listDomainSize = layer.childDomainSize;
    }
    const valueDomainSize = fixedSizeListLayers[0]?.parentDomainSize ?? structure.terminalDomainSize;
    if (valueDomainSize !== listDomainSize) {
      throw new LanceError('CORRUPT_FILE', 'Sparse Map Struct entries do not match their FixedSizeList value domain');
    }
    for (let index = 0; index < expectedValidityFields.length; index += 1) {
      const layer = structure.layers[validityLayerStart + index]!;
      if (layer.kind !== 'validity' ||
        layer.parentDomainSize !== valueDomainSize ||
        layer.childDomainSize !== valueDomainSize ||
        layer.valid.length !== valueDomainSize) {
        throw new LanceError('CORRUPT_FILE', 'Sparse Map Struct validity layers do not match their entry domain');
      }
    }
    if (structure.layers.slice(fixedSizeListLayerStart, fixedSizeListLayerStart + fixedSizeListLayers.length)
      .some((layer) => layer.kind !== 'fixed_size_list')) {
      throw new LanceError('CORRUPT_FILE', 'Sparse Map Struct FixedSizeList layers do not match their value schema');
    }
    if (hasTerminalValidity && (terminalValidity.parentDomainSize !== structure.terminalDomainSize ||
      terminalValidity.childDomainSize !== structure.terminalDomainSize ||
      terminalValidity.valid.length !== structure.terminalDomainSize ||
      (!(fixedSizeListItemValidities.at(-1) ?? true) && terminalValidity.valid.some((valid) => !valid)))) {
      throw new LanceError('CORRUPT_FILE', 'Sparse Map Struct terminal validity does not match its value schema');
    }
  } else {
    const leadingValidityLayers = structure.layers.slice(0, outerNullableStructFields.length);
    if (leadingValidityLayers.length !== outerNullableStructFields.length ||
      leadingValidityLayers.some((layer) => layer.kind !== 'validity' ||
        layer.parentDomainSize !== structure.outerDomainSize ||
        layer.childDomainSize !== structure.outerDomainSize ||
        layer.valid.length !== structure.outerDomainSize)) {
      throw new LanceError('CORRUPT_FILE', 'Sparse List Struct validity layers do not match their schema path');
    }
    const trailingLayers = structure.layers.slice(outerNullableStructFields.length);
    const standaloneValidity = trailingLayers.filter((layer) => layer.kind === 'validity');
    if (standaloneValidity.length > 1) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Sparse planar List scans support one terminal leaf validity layer');
    }
    if (standaloneValidity.length === 1) {
      const validity = standaloneValidity[0]!;
      const lastLayer = trailingLayers[trailingLayers.length - 1];
      if (lastLayer !== validity || validity.parentDomainSize !== structure.terminalDomainSize) {
        throw new LanceError('CORRUPT_FILE', 'Sparse List leaf validity layer is outside its terminal domain');
      }
      const terminalNullable = (page.valueFixedSizeListDimensions?.length ?? 0) > 0
        ? fixedSizeListLayers.length === 0
          ? leafField.nullable
          : fixedSizeListItemValidities[fixedSizeListLayers.length - 1] ?? true
        : expectedDimensions.length === 0
          ? leafField.nullable
          : fixedSizeListItemValidities.at(-1) ?? true;
      if (!terminalNullable &&
        validity.valid.some((valid) => !valid)) {
        throw new LanceError('CORRUPT_FILE', 'Sparse planar List leaf contains nulls for a non-nullable item field');
      }
    }
  }

  let values: LanceScanValue[] = page.items.map((item) => item.value === undefined
    ? null
    : item.value as LanceScanValue);
  const decodeStructItems = sparseMapStruct && options.decodeStructItems === true;
  const structValidityStart = outerNullableStructFields.length + listFields.length;
  for (let index = structure.layers.length - 1; index >= 0; index -= 1) {
    const layer = structure.layers[index]!;
    if (decodeStructItems && index >= structValidityStart &&
        index < structValidityStart + structValidityFields.length) continue;
    if (decodeStructItems && index === structValidityStart - 1) {
      const validityById = new Map<number, readonly boolean[]>();
      for (let offset = 0; offset < structValidityFields.length; offset += 1) {
        const validity = structure.layers[structValidityStart + offset]!;
        if (validity.kind !== 'validity' || validity.valid.length !== values.length) {
          throw new LanceError('CORRUPT_FILE', 'Sparse Struct validity does not match its value domain');
        }
        validityById.set(structValidityFields[offset]!.id, validity.valid);
      }
      const leafValidity = validityById.get(leafField.id);
      if (leafValidity !== undefined) {
        values = values.map((value, position) => leafValidity[position] ? value : null);
      }
      let child = leafField;
      for (const field of structFields) {
        const validity = validityById.get(field.id);
        const childName = child.name;
        values = values.map((value, position) => validity?.[position] === false
          ? null : { [childName]: value });
        child = field;
      }
    }
    if (layer.parentDomainSize > Number.MAX_SAFE_INTEGER || layer.childDomainSize > Number.MAX_SAFE_INTEGER ||
      values.length !== layer.childDomainSize) {
      throw new LanceError('CORRUPT_FILE', 'Sparse planar structural domains do not join');
    }
    if (layer.kind === 'validity') {
      if (layer.parentDomainSize !== layer.childDomainSize || layer.valid.length !== values.length) {
        throw new LanceError('CORRUPT_FILE', 'Sparse planar validity layer changes its domain');
      }
      values = values.map((value, position) => layer.valid[position] ? value : null);
    } else if (layer.kind === 'list') {
      const parents: LanceScanValue[] = new Array(layer.parentDomainSize);
      for (let parent = 0; parent < layer.parentDomainSize; parent += 1) {
        const start = layer.offsets[parent]!;
        const end = layer.offsets[parent + 1]!;
        if (start < 0 || end < start || end > values.length) {
          throw new LanceError('CORRUPT_FILE', 'Sparse planar List child range is invalid');
        }
        parents[parent] = layer.valid[parent] ? values.slice(start, end) : null;
      }
      values = parents;
    } else {
      const parents: LanceScanValue[] = new Array(layer.parentDomainSize);
      for (let parent = 0; parent < layer.parentDomainSize; parent += 1) {
        const start = parent * layer.dimension;
        const end = start + layer.dimension;
        if (end > values.length) {
          throw new LanceError('CORRUPT_FILE', 'Sparse planar FixedSizeList child range is invalid');
        }
        parents[parent] = layer.valid[parent] ? values.slice(start, end) : null;
      }
      values = parents;
    }
  }
  if (values.length !== structure.outerDomainSize) {
    throw new LanceError('CORRUPT_FILE', 'Sparse planar List values do not cover the outer row domain');
  }
  return values;
}

export function decodeListPage(
  page: LancePrimitiveLevelPage,
  listFields: readonly LanceManifest['fields'][number][],
  leafField: LanceManifest['fields'][number],
  options: {
    readonly mapEntriesStruct?: boolean;
    readonly decodeStructItems?: boolean;
    readonly structFields?: readonly LanceManifest['fields'][number][];
    readonly outerStructFields?: readonly LanceManifest['fields'][number][];
  } = {},
): readonly LanceScanValue[] {
  const sparseStructure = page.sparseStructure;
  if (sparseStructure !== undefined) {
    return decodeSparseListPage({
      numRows: page.numRows,
      layers: page.layers,
      items: page.items,
      sparseStructure,
      ...(page.valueFixedSizeListDimensions === undefined
        ? {}
        : { valueFixedSizeListDimensions: page.valueFixedSizeListDimensions }),
    }, listFields, leafField, options);
  }
  const depth = listFields.length;
  const structLayerCount = options.structFields?.length ?? 0;
  const mapEntryLayerCount = listFields.filter((field) => field.logicalType === 'map').length;
  const outerStructLayerCount = options.outerStructFields?.length ?? 0;
  const listLayerIndices = new Array<number>(depth);
  const mapEntryLayerIndices: number[] = [];
  let outerStructLayerIndex = 1 + structLayerCount;
  for (let listIndex = depth - 1; listIndex >= 0; listIndex -= 1) {
    if (listFields[listIndex]!.logicalType === 'map') {
      mapEntryLayerIndices.push(outerStructLayerIndex);
      outerStructLayerIndex += 1;
    }
    listLayerIndices[listIndex] = outerStructLayerIndex;
    outerStructLayerIndex += 1;
  }
  if (depth === 0 || depth > MAX_NESTED_REPEATED_FIELD_DEPTH ||
      (options.mapEntriesStruct && mapEntryLayerCount === 0) ||
      page.layers.length !== outerStructLayerIndex + outerStructLayerCount) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Nested list scan depth does not match its structural layers');
  }
  const leafLayer = page.layers[0]!;
  if (leafLayer !== 1 && leafLayer !== 3) {
    throw new LanceError('CORRUPT_FILE', 'Primitive list child nullability does not match its structural layer');
  }

  for (const layerIndex of mapEntryLayerIndices) {
    if (page.layers[layerIndex] !== 1) {
      throw new LanceError('CORRUPT_FILE', 'Map entry Struct does not match its all-valid structural layer');
    }
  }
  options.outerStructFields?.forEach((field, index) => {
    const layer = page.layers[outerStructLayerIndex + index];
    if (field.kind !== 'parent' || field.logicalType !== 'struct' || (layer !== 1 && layer !== 3)) {
      throw new LanceError('CORRUPT_FILE', 'Outer Struct nullability does not match its structural layer');
    }
  });
  if (options.structFields !== undefined) {
    options.structFields.forEach((_field, index) => {
      const layer = page.layers[index + 1]!;
      if (layer !== 1 && layer !== 3) {
        throw new LanceError('CORRUPT_FILE', 'List Struct field nullability does not match its structural layer');
      }
    });
  }
  const listLayers = listFields.map((_field, index) => page.layers[listLayerIndices[index]!]!);
  const childDefinitionLevels = leafLayer === 3 ? 1 : 0;
  const nullDefinitions = new Array<number | undefined>(depth);
  const emptyDefinitions = new Array<number | undefined>(depth);
  let childMaxDefinitionLevel = childDefinitionLevels +
    (options.structFields?.reduce((total, _field, index) =>
      total + (page.layers[index + 1] === 3 ? 1 : 0), 0) ?? 0);
  for (let listIndex = depth - 1; listIndex >= 0; listIndex -= 1) {
    const listLayer = listLayers[listIndex]!;
    if (![2, 4, 5, 6].includes(listLayer)) {
      throw new LanceError('CORRUPT_FILE', 'Nested list has an unknown structural layer');
    }
    if (listLayer === 4) nullDefinitions[listIndex] = childMaxDefinitionLevel + 1;
    else if (listLayer === 5) emptyDefinitions[listIndex] = childMaxDefinitionLevel + 1;
    else if (listLayer === 6) {
      nullDefinitions[listIndex] = childMaxDefinitionLevel + 1;
      emptyDefinitions[listIndex] = childMaxDefinitionLevel + 2;
    }
    childMaxDefinitionLevel += listLayer === 6 ? 2 : (listLayer === 4 || listLayer === 5 ? 1 : 0);
  }
  const outerStructDefinitionLevels = options.outerStructFields?.map((_field, index) =>
    page.layers[outerStructLayerIndex + index] === 3 ? 1 : 0) ?? [];
  const maximumDefinitionLevel = childMaxDefinitionLevel +
    outerStructDefinitionLevels.reduce<number>((total, level) => total + level, 0);
  const rows: LanceScanValue[] = [];
  const currentLists: (LanceScanValue[] | undefined)[] = new Array(depth);

  for (const item of page.items) {
    if (item.repetitionLevel < 0 || item.repetitionLevel > depth) {
      throw new LanceError('CORRUPT_FILE', 'List item has an invalid repetition level');
    }
    if (item.definitionLevel < 0 || item.definitionLevel > maximumDefinitionLevel) {
      throw new LanceError('CORRUPT_FILE', 'List item has an invalid definition level');
    }
    let markerDepth = -1;
    let markerValue: null | readonly LanceScanValue[] | undefined;
    for (let listIndex = depth - 1; listIndex >= 0; listIndex -= 1) {
      if (item.definitionLevel === nullDefinitions[listIndex]) {
        markerDepth = listIndex;
        markerValue = null;
        break;
      }
      if (item.definitionLevel === emptyDefinitions[listIndex]) {
        markerDepth = listIndex;
        markerValue = [];
        break;
      }
    }

    const structHidden = options.structFields?.some((field) =>
      !listStructFieldIsValid(page, item, field, options.structFields!)) ?? false;
    let maximumDefinitionBeforeOuterStruct = childMaxDefinitionLevel;
    let outerStructHidden = false;
    for (let index = 0; index < (options.outerStructFields?.length ?? 0); index += 1) {
      const layer = page.layers[outerStructLayerIndex + index]!;
      if (layer === 3 && item.definitionLevel > maximumDefinitionBeforeOuterStruct) {
        outerStructHidden = true;
      }
      if (layer === 3) maximumDefinitionBeforeOuterStruct += 1;
    }
    if ((markerDepth >= 0 && item.value !== undefined) ||
        (markerDepth < 0 && item.value === undefined && !structHidden && !outerStructHidden) ||
        (outerStructHidden && markerDepth >= 0)) {
      throw new LanceError('CORRUPT_FILE', 'List definition level does not identify a value or container marker');
    }

    const beginsRow = item.repetitionLevel === depth;
    if (outerStructHidden) {
      if (!beginsRow) {
        throw new LanceError('CORRUPT_FILE', 'Null outer Struct row does not begin a List row');
      }
      currentLists.fill(undefined);
      rows.push(null);
      continue;
    }
    if (markerDepth >= 0 && markerValue === null && !listFields[markerDepth]!.nullable) {
      throw new LanceError('CORRUPT_FILE', 'Null list value is not allowed by the schema');
    }
    if (beginsRow) {
      currentLists.fill(undefined);
      if (markerDepth === 0) {
        rows.push(markerValue!);
        continue;
      }
      const root: LanceScanValue[] = [];
      rows.push(root);
      currentLists[0] = root;
    } else if (rows.length === 0 || !Array.isArray(rows[rows.length - 1])) {
      throw new LanceError('CORRUPT_FILE', 'Nested list continuation has no parent row');
    }

    if (markerDepth === 0) {
      if (!beginsRow) throw new LanceError('CORRUPT_FILE', 'Outer list marker does not begin a row');
      continue;
    }

    for (let listIndex = 1; listIndex < depth; listIndex += 1) {
      const startsList = item.repetitionLevel >= depth - listIndex;
      if (markerDepth === listIndex) {
        if (!startsList) throw new LanceError('CORRUPT_FILE', 'Nested list marker does not begin a list value');
        const parent = currentLists[listIndex - 1];
        if (parent === undefined) throw new LanceError('CORRUPT_FILE', 'Nested list marker has no parent list');
        parent.push(markerValue!);
        currentLists.fill(undefined, listIndex);
        break;
      }
      if (startsList) {
        const parent = currentLists[listIndex - 1];
        if (parent === undefined) throw new LanceError('CORRUPT_FILE', 'Nested list value has no parent list');
        const nested: LanceScanValue[] = [];
        parent.push(nested);
        currentLists[listIndex] = nested;
        currentLists.fill(undefined, listIndex + 1);
      } else if (currentLists[listIndex] === undefined) {
        throw new LanceError('CORRUPT_FILE', 'List repetition level has no existing nested list');
      }
    }

    if (markerDepth > 0) continue;
    const leafList = currentLists[depth - 1];
    if (leafList === undefined || (item.value === undefined && !structHidden)) {
      throw new LanceError('CORRUPT_FILE', 'Primitive list item has no leaf list or value');
    }
    if (structLayerCount === 0 && item.value === null && !leafField.nullable) {
      throw new LanceError('CORRUPT_FILE', 'List contains null for a non-nullable leaf');
    }
    leafList.push(structLayerCount > 0 && (!options.mapEntriesStruct || options.decodeStructItems)
      ? decodeListStructValue(page, item, leafField, options.structFields!)
      : item.value ?? null);
  }
  if (BigInt(rows.length) !== page.numRows) {
    throw new LanceError('CORRUPT_FILE', 'Decoded list count does not match the page row count');
  }
  return rows;
}

function decodeInterleavedSparseLeafPage(
  page: LancePrimitiveLevelPage,
  path: LanceRepeatedLeafPath,
): readonly LanceScanValue[] {
  const structure = page.sparseStructure;
  if (structure === undefined || page.numRows > BigInt(Number.MAX_SAFE_INTEGER) ||
      structure.outerDomainSize !== Number(page.numRows) ||
      structure.terminalDomainSize !== page.items.length) {
    throw new LanceError('CORRUPT_FILE', 'Sparse interleaved leaf domains do not match the page rows');
  }
  const containers = path.containers;
  const firstListIndex = containers.findIndex((field) => field.kind === 'repeated');
  const depth = path.listFields.length;
  if (firstListIndex < 0 || depth < 1 || depth > MAX_NESTED_REPEATED_FIELD_DEPTH) {
    throw new LanceError('CORRUPT_FILE', 'Sparse interleaved leaf page does not match its schema path');
  }

  type SparseLayer = NonNullable<LancePrimitiveLevelPage['sparseStructure']>['layers'][number];
  const structLayers = new Map<number, Extract<SparseLayer, { readonly kind: 'validity' }>>();
  const listLayers = new Map<number, Extract<SparseLayer, { readonly kind: 'list' }>>();
  const fixedSizeListLayers: Extract<SparseLayer, { readonly kind: 'fixed_size_list' }>[] = [];
  let layerIndex = 0;
  let domainSize = structure.outerDomainSize;
  for (const [containerIndex, container] of containers.entries()) {
    if (container.kind === 'parent' && container.logicalType === 'struct') {
      if (!container.nullable) {
        // Older files can omit all-valid Struct layers. Consume an extra
        // all-valid layer when it is present, keeping the nullable layers
        // that follow it in the same slot domain.
        let required = 0;
        let reachesLeaf = true;
        for (const following of containers.slice(containerIndex + 1)) {
          if (following.kind === 'repeated') {
            reachesLeaf = false;
            break;
          }
          if (following.nullable) required += 1;
        }
        if (reachesLeaf && path.field.nullable && fixedSizeListType(path.field.logicalType) === undefined) {
          required += 1;
        }
        let available = 0;
        while (structure.layers[layerIndex + available]?.kind === 'validity') available += 1;
        if (available <= required) continue;
      }
      const layer = structure.layers[layerIndex++];
      if (layer?.kind !== 'validity' || layer.parentDomainSize !== domainSize ||
          layer.childDomainSize !== domainSize || layer.valid.length !== domainSize) {
        throw new LanceError('CORRUPT_FILE', 'Sparse Struct validity does not match the interleaved schema path');
      }
      structLayers.set(container.id, layer);
      continue;
    }
    if (container.kind !== 'repeated' ||
        (!isListLogicalType(container.logicalType) &&
          container.logicalType !== 'map')) {
      throw new LanceError('CORRUPT_FILE', 'Sparse interleaved paths require Struct, List, and Map containers');
    }
    const layer = structure.layers[layerIndex++];
    if (layer?.kind !== 'list' || layer.parentDomainSize !== domainSize ||
        layer.offsets.length !== domainSize + 1 || layer.valid.length !== domainSize ||
        layer.offsets[0] !== 0 || layer.offsets[layer.offsets.length - 1] !== layer.childDomainSize) {
      throw new LanceError('CORRUPT_FILE', 'Sparse List structure does not match the interleaved schema path');
    }
    listLayers.set(container.id, layer);
    domainSize = layer.childDomainSize;
  }

  let expectedDimensionIndex = 0;
  let expectedDimensions: number[] = [];
  let itemType = path.field.logicalType;
  while (fixedSizeListType(itemType) !== undefined) {
    const fixed = fixedSizeListType(itemType)!;
    expectedDimensions.push(fixed.dimension);
    itemType = fixed.itemType;
  }
  const itemNullabilities = fixedSizeListItemNullability(path.field.logicalType, path.field.metadata);
  while (structure.layers[layerIndex]?.kind === 'fixed_size_list') {
    const layer = structure.layers[layerIndex++] as Extract<SparseLayer, { readonly kind: 'fixed_size_list' }>;
    if (layer.parentDomainSize !== domainSize || layer.valid.length !== domainSize ||
      layer.dimension !== expectedDimensions[expectedDimensionIndex]) {
      throw new LanceError('CORRUPT_FILE', 'Sparse FixedSizeList layer does not match the interleaved leaf schema');
    }
    const expectedChildDomain = domainSize * layer.dimension;
    if (!Number.isSafeInteger(expectedChildDomain) || layer.childDomainSize !== expectedChildDomain) {
      throw new LanceError('CORRUPT_FILE', 'Sparse FixedSizeList child domain does not match its dimension');
    }
    fixedSizeListLayers.push(layer);
    domainSize = layer.childDomainSize;
    expectedDimensionIndex += 1;
  }
  const valueFixedSizeListDimensions = page.valueFixedSizeListDimensions ?? [];
  const actualDimensions = [
    ...fixedSizeListLayers.map((layer) => layer.dimension),
    ...valueFixedSizeListDimensions,
  ];
  if (actualDimensions.length !== expectedDimensions.length ||
    actualDimensions.some((dimension, index) => dimension !== expectedDimensions[index])) {
    throw new LanceError('CORRUPT_FILE', 'Sparse FixedSizeList dimensions do not match the interleaved leaf schema');
  }

  let leafValidity: Extract<SparseLayer, { readonly kind: 'validity' }> | undefined;
  let valueDomainNullable = true;
  if (layerIndex < structure.layers.length) {
    const layer = structure.layers[layerIndex++];
    valueDomainNullable = valueFixedSizeListDimensions.length > 0
      ? fixedSizeListLayers.length === 0
        ? path.field.nullable
        : itemNullabilities[fixedSizeListLayers.length - 1] ?? true
      : expectedDimensions.length === 0
        ? path.field.nullable
        : itemNullabilities.at(-1) ?? true;
    if (layer?.kind !== 'validity' || layer.parentDomainSize !== domainSize ||
        layer.childDomainSize !== domainSize || layer.valid.length !== domainSize) {
      throw new LanceError('CORRUPT_FILE', 'Sparse primitive validity does not match the interleaved leaf');
    }
    leafValidity = layer;
  }
  if (layerIndex !== structure.layers.length || domainSize !== structure.terminalDomainSize) {
    throw new LanceError('CORRUPT_FILE', 'Sparse structural layers do not cover the interleaved leaf path');
  }

  const terminalMaterialized = new Array<boolean>(structure.outerDomainSize).fill(true);
  let materialized = terminalMaterialized;
  for (const container of containers) {
    if (container.kind === 'parent') {
      const validity = structLayers.get(container.id)?.valid;
      if (validity !== undefined) {
        if (!container.nullable && validity.some((valid, index) => materialized[index] && !valid)) {
          throw new LanceError('CORRUPT_FILE', 'Sparse Struct contains nulls for a non-nullable value');
        }
        materialized = materialized.map((active, index) => active && validity[index]!);
      }
      continue;
    }
    const layer = listLayers.get(container.id)!;
    if (!container.nullable && layer.valid.some((valid, index) => materialized[index] && !valid)) {
      throw new LanceError('CORRUPT_FILE', 'Sparse List contains nulls for a non-nullable value');
    }
    const childMaterialized = new Array<boolean>(layer.childDomainSize);
    for (let parent = 0; parent < layer.parentDomainSize; parent += 1) {
      const parentMaterialized = materialized[parent]! && layer.valid[parent]!;
      for (let child = layer.offsets[parent]!; child < layer.offsets[parent + 1]!; child += 1) {
        childMaterialized[child] = parentMaterialized;
      }
    }
    materialized = childMaterialized;
  }
  for (const [index, layer] of fixedSizeListLayers.entries()) {
    const nullable = index === 0 ? path.field.nullable : itemNullabilities[index - 1] ?? true;
    if (!nullable && layer.valid.some((valid, position) => materialized[position] && !valid)) {
      throw new LanceError('CORRUPT_FILE', 'Sparse FixedSizeList contains nulls for a non-nullable value');
    }
    const childMaterialized = new Array<boolean>(layer.childDomainSize);
    for (let parent = 0; parent < layer.parentDomainSize; parent += 1) {
      const childIsMaterialized = materialized[parent]! && layer.valid[parent]!;
      const start = parent * layer.dimension;
      for (let child = 0; child < layer.dimension; child += 1) {
        childMaterialized[start + child] = childIsMaterialized;
      }
    }
    materialized = childMaterialized;
  }
  const materializedBeforeLeaf = materialized;
  if (leafValidity !== undefined) {
    if (!valueDomainNullable && leafValidity.valid.some((valid, index) => materialized[index] && !valid)) {
      throw new LanceError('CORRUPT_FILE', 'Sparse primitive validity does not match the interleaved leaf');
    }
    materialized = materialized.map((active, index) => active && leafValidity!.valid[index]!);
  }
  if (materialized.length !== page.items.length) {
    throw new LanceError('CORRUPT_FILE', 'Sparse interleaved leaf materialization does not match its terminal domain');
  }
  for (let index = 0; index < page.items.length; index += 1) {
    const value = page.items[index]!.value;
    if (materializedBeforeLeaf[index]) {
      if (leafValidity?.valid[index] === false) continue;
      if (value === undefined) {
        throw new LanceError('CORRUPT_FILE', 'Sparse interleaved leaf has no value at a materialized position');
      }
      if (value === null) {
        const nullableValueList = valueFixedSizeListDimensions.length > 0 &&
          (fixedSizeListLayers.length === 0
            ? path.field.nullable
            : itemNullabilities[fixedSizeListLayers.length - 1] ?? true);
        if (!nullableValueList) {
          throw new LanceError('CORRUPT_FILE', 'Sparse interleaved leaf has a null value for a non-nullable field');
        }
      }
    }
  }

  let values: LanceScanValue[] = page.items.map((item) =>
    item.value === undefined ? null : item.value as LanceScanValue);
  if (leafValidity !== undefined) {
    values = values.map((value, index) => leafValidity!.valid[index] ? value : null);
  }
  for (let index = fixedSizeListLayers.length - 1; index >= 0; index -= 1) {
    const layer = fixedSizeListLayers[index]!;
    if (layer.parentDomainSize > Number.MAX_SAFE_INTEGER ||
      layer.childDomainSize > Number.MAX_SAFE_INTEGER || values.length !== layer.childDomainSize) {
      throw new LanceError('CORRUPT_FILE', 'Sparse interleaved FixedSizeList domains do not join');
    }
    const parents: LanceScanValue[] = new Array(layer.parentDomainSize);
    for (let parent = 0; parent < layer.parentDomainSize; parent += 1) {
      const start = parent * layer.dimension;
      const end = start + layer.dimension;
      if (end > values.length) {
        throw new LanceError('CORRUPT_FILE', 'Sparse interleaved FixedSizeList child range is invalid');
      }
      parents[parent] = layer.valid[parent] ? values.slice(start, end) : null;
    }
    values = parents;
  }
  for (let index = containers.length - 1; index >= 0; index -= 1) {
    const container = containers[index]!;
    if (container.kind === 'repeated') {
      const layer = listLayers.get(container.id)!;
      const parents: LanceScanValue[] = new Array(layer.parentDomainSize);
      for (let parent = 0; parent < layer.parentDomainSize; parent += 1) {
        const start = layer.offsets[parent]!;
        const end = layer.offsets[parent + 1]!;
        if (start < 0 || end < start || end > values.length) {
          throw new LanceError('CORRUPT_FILE', 'Sparse interleaved List child range is invalid');
        }
        parents[parent] = layer.valid[parent] ? values.slice(start, end) : null;
      }
      values = parents;
      continue;
    }
    const validity = structLayers.get(container.id)?.valid;
    const isOuterStruct = index < firstListIndex;
    const child = containers[index + 1] ?? path.field;
    values = values.map((value, position) => {
      if (validity?.[position] === false) return null;
      return isOuterStruct ? value : { [child.name]: value };
    });
  }
  if (values.length !== Number(page.numRows)) {
    throw new LanceError('CORRUPT_FILE', 'Sparse interleaved leaf rows do not match the page row count');
  }
  return values;
}

function decodeInterleavedLeafPage(
  page: LancePrimitiveLevelPage,
  path: LanceRepeatedLeafPath,
): readonly LanceScanValue[] {
  if (page.sparseStructure !== undefined) {
    return decodeInterleavedSparseLeafPage(page, path);
  }
  const containers = path.containers;
  const listFields = path.listFields;
  const depth = listFields.length;
  const firstListIndex = containers.findIndex((field) => field.kind === 'repeated');
  if (!path.interleaved || firstListIndex < 0 || depth < 2 || depth > MAX_NESTED_REPEATED_FIELD_DEPTH ||
      page.layers.length !== containers.length + 1 || page.numRows > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new LanceError('CORRUPT_FILE', 'Interleaved leaf page does not match its schema path');
  }
  const leafLayer = page.layers[0]!;
  if (leafLayer !== 1 && leafLayer !== 3) {
    throw new LanceError('CORRUPT_FILE', 'Interleaved leaf nullability does not match its schema');
  }
  for (let index = 0; index < containers.length; index += 1) {
    const field = containers[index]!;
    const layer = page.layers[containers.length - index]!;
    if (field.kind === 'repeated') {
      if (![2, 4, 5, 6].includes(layer)) {
        throw new LanceError('CORRUPT_FILE', 'Interleaved List nullability does not match its schema');
      }
    } else if (layer !== 1 && layer !== 3) {
      throw new LanceError('CORRUPT_FILE', 'Interleaved Struct nullability does not match its schema');
    }
  }

  const layerIndexByContainer = new Map(containers.map((container, index) => [
    container.id,
    1 + containers.length - index - 1,
  ]));
  const listOrdinalById = new Map(listFields.map((field, index) => [field.id, index]));
  const layerWidth = (layer: LanceRepDefLayer): number => layer === 6 ? 2
    : layer === 3 || layer === 4 || layer === 5 ? 1 : 0;
  const definitionThrough = (layerIndex: number): number => page.layers
    .slice(0, layerIndex + 1)
    .reduce((total, layer) => total + layerWidth(layer), 0);
  const listMarker = (definition: number): { readonly index: number; readonly value: LanceScanValue } | undefined => {
    for (const field of listFields) {
      const layerIndex = layerIndexByContainer.get(field.id)!;
      const layer = page.layers[layerIndex]!;
      const base = definitionThrough(layerIndex - 1);
      if ((layer === 4 && definition === base + 1) ||
          (layer === 6 && definition === base + 1)) {
        if (!field.nullable) {
          throw new LanceError('CORRUPT_FILE', 'Interleaved leaf contains null for a non-nullable List');
        }
        return { index: containers.findIndex((candidate) => candidate.id === field.id), value: null };
      }
      if ((layer === 5 && definition === base + 1) ||
          (layer === 6 && definition === base + 2)) {
        return { index: containers.findIndex((candidate) => candidate.id === field.id), value: [] };
      }
    }
    return undefined;
  };
  const structMarker = (definition: number): number | undefined => {
    for (const field of containers) {
      if (field.kind !== 'parent') continue;
      const layerIndex = layerIndexByContainer.get(field.id)!;
      if (page.layers[layerIndex] === 3 && definition === definitionThrough(layerIndex)) {
        if (!field.nullable) {
          throw new LanceError('CORRUPT_FILE', 'Interleaved leaf contains null for a non-nullable Struct');
        }
        return containers.findIndex((candidate) => candidate.id === field.id);
      }
    }
    return undefined;
  };
  const startsContainer = (containerIndex: number, repetition: number): boolean => {
    if (repetition === depth) return true;
    const container = containers[containerIndex]!;
    if (container.kind === 'repeated') {
      const ordinal = listOrdinalById.get(container.id)!;
      return repetition >= depth - ordinal;
    }
    let precedingListOrdinal = -1;
    for (let index = containerIndex - 1; index >= firstListIndex; index -= 1) {
      const preceding = containers[index]!;
      if (preceding.kind === 'repeated') {
        precedingListOrdinal = listOrdinalById.get(preceding.id)!;
        break;
      }
    }
    return precedingListOrdinal >= 0 && repetition >= depth - precedingListOrdinal - 1;
  };
  const attach = (
    parent: LanceScanValue | undefined,
    field: LanceManifest['fields'][number],
    child: LanceScanValue,
  ): void => {
    if (parent === undefined || parent === null || parent instanceof Uint8Array || typeof parent !== 'object') {
      throw new LanceError('CORRUPT_FILE', 'Interleaved leaf path has no parent container');
    }
    if (Array.isArray(parent)) {
      parent.push(child);
      return;
    }
    (parent as Record<string, LanceScanValue>)[field.name] = child;
  };
  const clearActive = (active: Map<number, LanceScanValue>, fromIndex: number): void => {
    for (const index of active.keys()) {
      if (index >= fromIndex) active.delete(index);
    }
  };
  const rows: LanceScanValue[] = [];
  let currentRow: LanceScanValue | undefined;
  let currentActive = new Map<number, LanceScanValue>();
  let rowTerminal = false;
  for (const item of page.items) {
    const repetition = item.repetitionLevel;
    const definition = item.definitionLevel;
    if (repetition < 0 || repetition > depth || definition < 0 ||
        definition > page.layers.reduce((total, layer) => total + layerWidth(layer), 0)) {
      throw new LanceError('CORRUPT_FILE', 'Interleaved leaf item has an invalid repetition or definition level');
    }
    if (repetition === depth) {
      if (currentRow !== undefined) rows.push(currentRow);
      currentRow = undefined;
      currentActive = new Map<number, LanceScanValue>();
      rowTerminal = false;
    } else if (currentRow === undefined) {
      throw new LanceError('CORRUPT_FILE', 'Interleaved leaf continuation has no top-level row');
    }
    if (rowTerminal) {
      throw new LanceError('CORRUPT_FILE', 'Interleaved leaf marker row contains continuation values');
    }

    let markerIndex: number | undefined;
    let markerValue: LanceScanValue | undefined;
    let leafValue: LanceScanValue | undefined;
    // Physical nullable layers can contain placeholder values for a null ancestor.
    if (definition === 1 && page.layers[0] === 3 && item.value === null) {
      if (!path.field.nullable) {
        throw new LanceError('CORRUPT_FILE', 'Interleaved leaf contains null for a non-nullable field');
      }
      leafValue = null;
    } else if (definition === 0 && item.value !== undefined) {
      const invalidValue = fixedSizeListType(path.field.logicalType) !== undefined
        ? item.value !== null && !Array.isArray(item.value)
        : isBlobField(path.field)
          ? typeof item.value !== 'object' || item.value === null || Array.isArray(item.value) ||
            item.value instanceof Uint8Array
          : Array.isArray(item.value) || (typeof item.value === 'object' &&
            item.value !== null && !(item.value instanceof Uint8Array));
      if (invalidValue || (item.value === null && !path.field.nullable)) {
        throw new LanceError('CORRUPT_FILE', 'Interleaved leaf has a value at an invalid definition level');
      }
      leafValue = item.value as LanceScanValue;
    } else {
      const repeatedMarker = listMarker(definition);
      if (repeatedMarker !== undefined) {
        markerIndex = repeatedMarker.index;
        markerValue = repeatedMarker.value;
      } else {
        markerIndex = structMarker(definition);
        if (markerIndex !== undefined) markerValue = null;
      }
      if (markerIndex === undefined) {
        throw new LanceError('CORRUPT_FILE', 'Interleaved leaf definition level does not identify a value or marker');
      }
    }

    if (markerIndex !== undefined && markerIndex < firstListIndex) {
      if (repetition !== depth || currentRow !== undefined) {
        throw new LanceError('CORRUPT_FILE', 'Null outer Struct does not begin an interleaved leaf row');
      }
      currentRow = markerValue!;
      rowTerminal = true;
      continue;
    }
    if (markerIndex === firstListIndex) {
      if (repetition !== depth || currentRow !== undefined) {
        throw new LanceError('CORRUPT_FILE', 'Outer List marker does not begin an interleaved leaf row');
      }
      currentRow = markerValue!;
      rowTerminal = true;
      continue;
    }
    if (currentRow === undefined) {
      const rootList: LanceScanValue[] = [];
      currentRow = rootList;
      currentActive.set(firstListIndex, rootList);
    }

    const targetIndex = markerIndex ?? containers.length;
    let terminated = false;
    for (let containerIndex = firstListIndex + 1; containerIndex < targetIndex; containerIndex += 1) {
      const container = containers[containerIndex]!;
      const parent = currentActive.get(containerIndex - 1);
      if (startsContainer(containerIndex, repetition)) {
        clearActive(currentActive, containerIndex);
        const child: LanceScanValue = container.kind === 'repeated' ? [] : {};
        attach(parent, container, child);
        currentActive.set(containerIndex, child);
      } else {
        const active = currentActive.get(containerIndex);
        if (active === undefined || active === null || Array.isArray(active) !== (container.kind === 'repeated')) {
          throw new LanceError('CORRUPT_FILE', 'Interleaved leaf repetition level has no active parent value');
        }
      }
    }
    if (markerIndex !== undefined) {
      const container = containers[markerIndex]!;
      if (!startsContainer(markerIndex, repetition)) {
        throw new LanceError('CORRUPT_FILE', 'Interleaved leaf marker does not begin a container value');
      }
      const parent = currentActive.get(markerIndex - 1);
      attach(parent, container, markerValue!);
      clearActive(currentActive, markerIndex);
      terminated = true;
    }
    if (terminated) continue;
    const parent = currentActive.get(containers.length - 1);
    if (leafValue === undefined) {
      throw new LanceError('CORRUPT_FILE', 'Interleaved leaf row has no value');
    }
    attach(parent, path.field, leafValue);
  }
  if (currentRow !== undefined) rows.push(currentRow);
  if (BigInt(rows.length) !== page.numRows) {
    throw new LanceError('CORRUPT_FILE', 'Interleaved leaf rows do not match the page row count');
  }
  return rows;
}

function maskOuterStructValidities(
  fields: readonly LanceManifest['fields'][number][],
  validities: Map<number, readonly boolean[]>,
): Map<number, readonly boolean[]> {
  let ancestor: readonly boolean[] | undefined;
  for (const field of [...fields].reverse()) {
    const validity = validities.get(field.id);
    if (validity === undefined) {
      throw new LanceError('CORRUPT_FILE', 'A Struct validity layer is missing');
    }
    const masked = ancestor === undefined ? validity : validity.map((valid, index) => valid && ancestor![index]!);
    validities.set(field.id, masked);
    ancestor = masked;
  }
  return validities;
}

function decodeInterleavedLeafOuterStructValidities(
  page: LancePrimitiveLevelPage,
  path: LanceRepeatedLeafPath,
  rowCount: number,
): Map<number, readonly boolean[]> {
  const depth = path.listFields.length;
  const sparseStructure = page.sparseStructure;
  if (sparseStructure !== undefined) {
    if (sparseStructure.outerDomainSize !== rowCount) {
      throw new LanceError('CORRUPT_FILE', 'Sparse interleaved outer Struct rows do not match the page');
    }
    const firstListIndex = path.containers.findIndex((field) => field.kind === 'repeated');
    const validities = new Map<number, readonly boolean[]>();
    let layerIndex = 0;
    const outerFields = path.containers.slice(0, firstListIndex);
    for (const [fieldIndex, field] of outerFields.entries()) {
      if (field.kind !== 'parent' || field.logicalType !== 'struct') {
        throw new LanceError('CORRUPT_FILE', 'Sparse interleaved outer Struct path is invalid');
      }
      if (field.nullable) {
        const layer = sparseStructure.layers[layerIndex++];
        if (layer?.kind !== 'validity' || layer.parentDomainSize !== rowCount ||
            layer.childDomainSize !== rowCount || layer.valid.length !== rowCount) {
          throw new LanceError('CORRUPT_FILE', 'Sparse outer Struct validity does not match its schema');
        }
        validities.set(field.id, layer.valid);
      } else {
        const layer = sparseStructure.layers[layerIndex];
        const remainingNullable = outerFields.slice(fieldIndex + 1).filter((candidate) => candidate.nullable).length;
        let available = 0;
        while (sparseStructure.layers[layerIndex + available]?.kind === 'validity') available += 1;
        if (available > remainingNullable && layer?.kind === 'validity' && layer.valid.every(Boolean)) {
          layerIndex += 1;
        }
        validities.set(field.id, new Array<boolean>(rowCount).fill(true));
      }
    }
    return maskOuterStructValidities(path.outerStructFields, validities);
  }
  const layerIndexByContainer = new Map(path.containers.map((container, index) => [
    container.id,
    1 + path.containers.length - index - 1,
  ]));
  const layerWidth = (layer: LanceRepDefLayer): number => layer === 6 ? 2
    : layer === 3 || layer === 4 || layer === 5 ? 1 : 0;
  const fields = path.outerStructFields;
  const validities = new Map(fields.map((field) => [field.id, new Array<boolean>(rowCount)]));
  let rowIndex = 0;
  for (const item of page.items) {
    if (item.repetitionLevel !== depth) continue;
    if (rowIndex >= rowCount) {
      throw new LanceError('CORRUPT_FILE', 'Interleaved leaf levels contain more rows than their page metadata');
    }
    let hiddenByAncestor = false;
    for (const field of [...fields].reverse()) {
      const layerIndex = layerIndexByContainer.get(field.id);
      const layer = layerIndex === undefined ? undefined : page.layers[layerIndex];
      if (field.kind !== 'parent' || layerIndex === undefined || (layer !== 1 && layer !== 3)) {
        throw new LanceError('CORRUPT_FILE', 'Interleaved leaf outer Struct layer does not match its schema');
      }
      const definitionBeforeField = page.layers
        .slice(0, layerIndex)
        .reduce((total, current) => total + layerWidth(current), 0);
      const valid = layer === 1 || item.definitionLevel <= definitionBeforeField;
      if (!hiddenByAncestor && !valid && !field.nullable) {
        throw new LanceError('CORRUPT_FILE', 'Interleaved leaf page contains null for a non-nullable Struct');
      }
      validities.get(field.id)![rowIndex] = valid;
      hiddenByAncestor ||= !valid;
    }
    rowIndex += 1;
  }
  if (rowIndex !== rowCount) {
    throw new LanceError('CORRUPT_FILE', 'Interleaved leaf levels do not cover outer Struct validity rows');
  }
  return maskOuterStructValidities(path.outerStructFields, validities);
}

function decodeListPageWithOuterStructValidities(
  page: LancePrimitiveLevelPage,
  listFields: readonly LanceManifest['fields'][number][],
  options: {
    readonly mapEntriesStruct?: boolean;
    readonly decodeStructItems?: boolean;
    readonly structFields?: readonly LanceManifest['fields'][number][];
    readonly outerStructFields?: readonly LanceManifest['fields'][number][];
  },
  rowCount: number,
): Map<number, readonly boolean[]> {
  const outerStructFields = options.outerStructFields ?? [];
  const validities = new Map<number, readonly boolean[]>();
  if (outerStructFields.length === 0) return validities;

  const sparseStructure = page.sparseStructure;
  if (sparseStructure !== undefined) {
    const outerFields = [...outerStructFields].reverse();
    let layerIndex = 0;
    for (const [fieldIndex, field] of outerFields.entries()) {
      if (!field.nullable) {
        const layer = sparseStructure.layers[layerIndex];
        const remainingNullable = outerFields.slice(fieldIndex + 1).filter((candidate) => candidate.nullable).length;
        let available = 0;
        while (sparseStructure.layers[layerIndex + available]?.kind === 'validity') available += 1;
        if (available > remainingNullable && layer?.kind === 'validity' && layer.valid.every(Boolean)) {
          layerIndex += 1;
        }
        validities.set(field.id, new Array<boolean>(rowCount).fill(true));
        continue;
      }
      const layer = sparseStructure.layers[layerIndex++];
      if (layer?.kind !== 'validity' ||
          layer.parentDomainSize !== rowCount || layer.childDomainSize !== rowCount ||
          layer.valid.length !== rowCount) {
        throw new LanceError('CORRUPT_FILE', 'Sparse List page is missing outer Struct validity');
      }
      validities.set(field.id, layer.valid);
    }
    return maskOuterStructValidities(outerStructFields, validities);
  }

  const depth = listFields.length;
  const structFields = options.structFields ?? [];
  const listLayerIndices = new Array<number>(depth);
  let outerStructLayerIndex = 1 + structFields.length;
  for (let listIndex = depth - 1; listIndex >= 0; listIndex -= 1) {
    if (listFields[listIndex]!.logicalType === 'map') outerStructLayerIndex += 1;
    listLayerIndices[listIndex] = outerStructLayerIndex;
    outerStructLayerIndex += 1;
  }
  const fieldsById = new Map<number, boolean[]>();
  for (const field of outerStructFields) fieldsById.set(field.id, new Array<boolean>(rowCount));

  const leafLayer = page.layers[0]!;
  let maximumDefinitionBeforeOuterStruct = leafLayer === 3 ? 1 : 0;
  for (let index = 0; index < structFields.length; index += 1) {
    if (page.layers[index + 1] === 3) maximumDefinitionBeforeOuterStruct += 1;
  }
  for (let listIndex = depth - 1; listIndex >= 0; listIndex -= 1) {
    const layer = page.layers[listLayerIndices[listIndex]!]!;
    maximumDefinitionBeforeOuterStruct += layer === 6 ? 2 : (layer === 4 || layer === 5 ? 1 : 0);
  }

  let rowIndex = 0;
  for (const item of page.items) {
    if (item.repetitionLevel !== depth) continue;
    if (rowIndex >= rowCount) {
      throw new LanceError('CORRUPT_FILE', 'List levels contain more rows than their page metadata');
    }
    let maximumDefinition = maximumDefinitionBeforeOuterStruct;
    for (let index = 0; index < outerStructFields.length; index += 1) {
      const field = outerStructFields[index]!;
      const layer = page.layers[outerStructLayerIndex + index];
      if (layer !== 1 && layer !== 3) {
        throw new LanceError('CORRUPT_FILE', 'Outer Struct has an invalid definition layer');
      }
      fieldsById.get(field.id)![rowIndex] = layer === 1 || item.definitionLevel <= maximumDefinition;
      if (layer === 3) maximumDefinition += 1;
    }
    rowIndex += 1;
  }
  if (rowIndex !== rowCount) {
    throw new LanceError('CORRUPT_FILE', 'List levels do not cover outer Struct validity rows');
  }
  for (const [fieldId, fieldValidities] of fieldsById) validities.set(fieldId, fieldValidities);
  return maskOuterStructValidities(outerStructFields, validities);
}

function safeLegacyCursorCount(count: bigint): number {
  if (count < 0n || count > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Legacy list range is too large for this runtime');
  }
  return Number(count);
}

interface LegacyValueCursor {
  readonly rowsRead: bigint;
  read(count: bigint): Promise<LanceScanValue[]>;
  finish(): Promise<void>;
}

class LegacyNullValueCursor implements LegacyValueCursor {
  rowsRead = 0n;

  async read(count: bigint): Promise<LanceScanValue[]> {
    const length = safeLegacyCursorCount(count);
    this.rowsRead += count;
    return Array.from({ length }, () => null);
  }

  async finish(): Promise<void> {}
}

class LegacyPrimitiveValueCursor implements LegacyValueCursor {
  readonly totalRows: bigint;
  private readonly values: AsyncIterator<LancePrimitiveValue>;
  private consumedRows = 0n;

  private constructor(
    totalRows: bigint,
    values: AsyncIterator<LancePrimitiveValue>,
  ) {
    this.totalRows = totalRows;
    this.values = values;
  }

  static async create(
    reader: LanceFileReader,
    columnIndex: number,
    logicalType: string,
  ): Promise<LegacyPrimitiveValueCursor> {
    const column = await reader.readColumn(columnIndex);
    const totalRows = column.pages.reduce((total, page) => total + page.numRows, 0n);
    return new LegacyPrimitiveValueCursor(
      totalRows,
      reader.streamPrimitiveColumn(columnIndex, logicalType)[Symbol.asyncIterator](),
    );
  }

  get rowsRead(): bigint {
    return this.consumedRows;
  }

  async read(count: bigint): Promise<LanceScanValue[]> {
    const length = safeLegacyCursorCount(count);
    const values: LanceScanValue[] = [];
    for (let index = 0; index < length; index += 1) {
      const next = await this.values.next();
      if (next.done) {
        throw new LanceError('CORRUPT_FILE', 'Legacy List references more child rows than the data column contains');
      }
      values.push(next.value);
    }
    this.consumedRows += count;
    return values;
  }

  async finish(): Promise<void> {
    if (this.consumedRows !== this.totalRows) {
      throw new LanceError('CORRUPT_FILE', 'Legacy List item count does not match its child data column');
    }
    if (!(await this.values.next()).done) {
      throw new LanceError('CORRUPT_FILE', 'Legacy List child data column contains unreferenced rows');
    }
  }
}

class LegacyFixedSizeListValueCursor implements LegacyValueCursor {
  readonly totalRows: bigint;
  private readonly values: AsyncIterator<LanceScanValue>;
  private consumedRows = 0n;

  private constructor(
    totalRows: bigint,
    values: AsyncIterator<LanceScanValue>,
  ) {
    this.totalRows = totalRows;
    this.values = values;
  }

  static async create(
    reader: LanceFileReader,
    columnIndex: number,
    logicalType: string,
  ): Promise<LegacyFixedSizeListValueCursor> {
    const column = await reader.readColumn(columnIndex);
    const totalRows = column.pages.reduce((total, page) => total + page.numRows, 0n);
    return new LegacyFixedSizeListValueCursor(
      totalRows,
      reader.streamFixedSizeListColumn(columnIndex, logicalType)[Symbol.asyncIterator](),
    );
  }

  get rowsRead(): bigint {
    return this.consumedRows;
  }

  async read(count: bigint): Promise<LanceScanValue[]> {
    const length = safeLegacyCursorCount(count);
    const values: LanceScanValue[] = [];
    for (let index = 0; index < length; index += 1) {
      const next = await this.values.next();
      if (next.done) {
        throw new LanceError('CORRUPT_FILE', 'Legacy List references more child rows than the FixedSizeList data column contains');
      }
      values.push(next.value);
    }
    this.consumedRows += count;
    return values;
  }

  async finish(): Promise<void> {
    if (this.consumedRows !== this.totalRows) {
      throw new LanceError('CORRUPT_FILE', 'Legacy List item count does not match its FixedSizeList child data');
    }
    if (!(await this.values.next()).done) {
      throw new LanceError('CORRUPT_FILE', 'Legacy FixedSizeList child data contains unreferenced rows');
    }
  }
}

class LegacyListValueCursor implements LegacyValueCursor {
  readonly totalRows: bigint;
  rowsRead = 0n;
  private pageIndex = 0;
  private pageRowsRead = 0n;
  private pageItemsRead = 0n;
  private pageRanges: LanceLegacyListPageRanges | undefined;

  private constructor(
    private readonly reader: LanceFileReader,
    private readonly columnIndex: number,
    private readonly field: LanceManifest['fields'][number],
    private readonly child: LegacyValueCursor,
    private readonly pages: readonly LancePageMetadata[],
  ) {
    this.totalRows = pages.reduce((total, page) => total + page.numRows, 0n);
  }

  static async create(
    reader: LanceFileReader,
    columnIndex: number,
    field: LanceManifest['fields'][number],
    child: LegacyValueCursor,
  ): Promise<LegacyListValueCursor> {
    const column = await reader.readColumn(columnIndex);
    return new LegacyListValueCursor(reader, columnIndex, field, child, column.pages);
  }

  private async loadPage(): Promise<boolean> {
    if (this.pageRanges !== undefined) return true;
    const page = this.pages[this.pageIndex];
    if (page === undefined) return false;
    const ranges = await decodeLegacyListPageRanges(
      this.reader, this.columnIndex, this.pageIndex, page,
    );
    if (!this.field.nullable && ranges.rows.some((row) => row.isNull)) {
      throw new LanceError('CORRUPT_FILE', 'Non-nullable legacy List contains a null row');
    }
    this.pageRanges = ranges;
    return true;
  }

  private advancePage(): void {
    this.pageItemsRead += this.pageRanges!.numItems;
    this.pageIndex += 1;
    this.pageRowsRead = 0n;
    this.pageRanges = undefined;
  }

  async read(count: bigint): Promise<LanceScanValue[]> {
    let remaining = count;
    safeLegacyCursorCount(remaining);
    const values: LanceScanValue[] = [];
    while (remaining > 0n) {
      if (!(await this.loadPage())) {
        throw new LanceError('CORRUPT_FILE', 'Legacy List references more rows than its offsets column contains');
      }
      const page = this.pageRanges!;
      const available = page.numRows - this.pageRowsRead;
      if (available === 0n) {
        this.advancePage();
        continue;
      }
      const take = remaining < available ? remaining : available;
      const startIndex = safeLegacyCursorCount(this.pageRowsRead);
      const endIndex = startIndex + safeLegacyCursorCount(take);
      const rows = page.rows.slice(startIndex, endIndex);
      const first = rows[0];
      const last = rows[rows.length - 1];
      if (first === undefined || last === undefined) {
        throw new LanceError('CORRUPT_FILE', 'Legacy List page has no offsets for a requested row');
      }
      const itemStart = this.pageItemsRead + first.start;
      const itemEnd = this.pageItemsRead + last.end;
      if (this.child.rowsRead !== itemStart) {
        throw new LanceError('CORRUPT_FILE', 'Legacy List child range is not contiguous with its offsets');
      }
      const childValues = await this.child.read(itemEnd - itemStart);
      for (const row of rows) {
        if (row.isNull) {
          values.push(null);
        } else {
          const start = safeLegacyCursorCount(row.start - first.start);
          const end = safeLegacyCursorCount(row.end - first.start);
          values.push(childValues.slice(start, end));
        }
      }
      this.pageRowsRead += take;
      this.rowsRead += take;
      remaining -= take;
      if (this.pageRowsRead === page.numRows) this.advancePage();
    }
    return values;
  }

  async readNextPage(): Promise<LanceScanValue[] | undefined> {
    if (!(await this.loadPage())) return undefined;
    if (this.pageRowsRead !== 0n) {
      throw new LanceError('INTERNAL_ERROR', 'Legacy List page cursor is partway through a page');
    }
    const rowCount = this.pageRanges!.numRows;
    if (rowCount === 0n) {
      this.advancePage();
      return [];
    }
    return this.read(rowCount);
  }

  async finish(): Promise<void> {
    if (this.rowsRead !== this.totalRows) {
      throw new LanceError('CORRUPT_FILE', 'Legacy List row count does not match its offsets column');
    }
    while (await this.loadPage()) {
      if (this.pageRowsRead !== this.pageRanges!.numRows || this.pageRanges!.numItems !== 0n) {
        throw new LanceError('CORRUPT_FILE', 'Legacy List has unconsumed rows or child items');
      }
      this.advancePage();
    }
    if (this.pageItemsRead !== this.child.rowsRead) {
      throw new LanceError('CORRUPT_FILE', 'Legacy List page item counts do not match its child rows');
    }
    await this.child.finish();
  }
}

class LegacyStructValueCursor implements LegacyValueCursor {
  private consumedRows = 0n;

  constructor(
    private readonly reader: LanceFileReader,
    private readonly columnIndex: number,
    private readonly children: readonly {
      readonly name: string;
      readonly cursor: LegacyValueCursor;
    }[],
  ) {}

  get rowsRead(): bigint {
    return this.consumedRows;
  }

  async read(count: bigint): Promise<LanceScanValue[]> {
    const length = safeLegacyCursorCount(count);
    const children = await Promise.all(this.children.map(async ({ name, cursor }) => ({
      name,
      values: await cursor.read(count),
    })));
    if (children.some((child) => child.values.length !== length)) {
      throw new LanceError('CORRUPT_FILE', 'Legacy Struct children have different row counts');
    }
    const rows = Array.from({ length }, (_, rowIndex) => {
      const value: Record<string, LanceScanValue> = {};
      for (const child of children) value[child.name] = child.values[rowIndex]!;
      return value;
    });
    this.consumedRows += count;
    return rows;
  }

  async finish(): Promise<void> {
    if (this.children.some(({ cursor }) => cursor.rowsRead !== this.consumedRows)) {
      throw new LanceError('CORRUPT_FILE', 'Legacy Struct child columns do not cover its rows');
    }
    await validateLegacySimpleStructColumn(this.reader, this.columnIndex, this.consumedRows);
    await Promise.all(this.children.map(({ cursor }) => cursor.finish()));
  }
}

class LegacyV1PrimitiveValueCursor implements LegacyValueCursor {
  readonly totalRows: bigint;
  private consumedRows = 0n;

  private constructor(
    totalRows: bigint,
    private readonly values: AsyncIterator<LancePrimitiveValue>,
  ) {
    this.totalRows = totalRows;
  }

  static create(reader: LanceV1FileReader, fieldId: number): LegacyV1PrimitiveValueCursor {
    return new LegacyV1PrimitiveValueCursor(
      reader.fieldValueCount(fieldId),
      reader.streamPrimitiveColumn(fieldId, { allowRepeatedAncestors: true })[Symbol.asyncIterator](),
    );
  }

  get rowsRead(): bigint {
    return this.consumedRows;
  }

  async read(count: bigint): Promise<LanceScanValue[]> {
    const length = safeLegacyCursorCount(count);
    const values: LanceScanValue[] = [];
    for (let index = 0; index < length; index += 1) {
      const next = await this.values.next();
      if (next.done) {
        throw new LanceError('CORRUPT_FILE', 'Legacy List references more child rows than the data column contains');
      }
      values.push(next.value);
    }
    this.consumedRows += count;
    return values;
  }

  async finish(): Promise<void> {
    if (this.consumedRows !== this.totalRows) {
      throw new LanceError('CORRUPT_FILE', 'Legacy List item count does not match its child data column');
    }
    if (!(await this.values.next()).done) {
      throw new LanceError('CORRUPT_FILE', 'Legacy List child data column contains unreferenced rows');
    }
  }
}

class LegacyV1FixedSizeListValueCursor implements LegacyValueCursor {
  readonly totalRows: bigint;
  private consumedRows = 0n;

  private constructor(
    totalRows: bigint,
    private readonly values: AsyncIterator<LanceScanValue>,
  ) {
    this.totalRows = totalRows;
  }

  static create(reader: LanceV1FileReader, fieldId: number): LegacyV1FixedSizeListValueCursor {
    return new LegacyV1FixedSizeListValueCursor(
      reader.fieldValueCount(fieldId),
      reader.streamFixedSizeListColumn(fieldId, { allowRepeatedAncestors: true })[Symbol.asyncIterator](),
    );
  }

  get rowsRead(): bigint {
    return this.consumedRows;
  }

  async read(count: bigint): Promise<LanceScanValue[]> {
    const length = safeLegacyCursorCount(count);
    const values: LanceScanValue[] = [];
    for (let index = 0; index < length; index += 1) {
      const next = await this.values.next();
      if (next.done) {
        throw new LanceError('CORRUPT_FILE', 'Legacy List references more child rows than the FixedSizeList data contains');
      }
      values.push(next.value);
    }
    this.consumedRows += count;
    return values;
  }

  async finish(): Promise<void> {
    if (this.consumedRows !== this.totalRows) {
      throw new LanceError('CORRUPT_FILE', 'Legacy List item count does not match its FixedSizeList child data');
    }
    if (!(await this.values.next()).done) {
      throw new LanceError('CORRUPT_FILE', 'Legacy FixedSizeList child data contains unreferenced rows');
    }
  }
}

class LegacyV1StructValueCursor implements LegacyValueCursor {
  private consumedRows = 0n;

  constructor(
    private readonly children: readonly {
      readonly name: string;
      readonly cursor: LegacyValueCursor;
    }[],
  ) {}

  get rowsRead(): bigint {
    return this.consumedRows;
  }

  async read(count: bigint): Promise<LanceScanValue[]> {
    const length = safeLegacyCursorCount(count);
    const children = await Promise.all(this.children.map(async ({ name, cursor }) => ({
      name,
      values: await cursor.read(count),
    })));
    if (children.some((child) => child.values.length !== length)) {
      throw new LanceError('CORRUPT_FILE', 'Legacy Struct children have different row counts');
    }
    const rows = Array.from({ length }, (_, rowIndex) => {
      const value: Record<string, LanceScanValue> = {};
      for (const child of children) value[child.name] = child.values[rowIndex]!;
      return value;
    });
    this.consumedRows += count;
    return rows;
  }

  async finish(): Promise<void> {
    await Promise.all(this.children.map(({ cursor }) => cursor.finish()));
  }
}

class LegacyV1ListValueCursor implements LegacyValueCursor {
  readonly totalRows: bigint;
  rowsRead = 0n;
  private pageIndex = 0;
  private pageRowsRead = 0n;
  private pageItemsRead = 0n;
  private pageRanges: LanceLegacyListPageRanges | undefined;

  private constructor(
    private readonly reader: LanceV1FileReader,
    private readonly fieldId: number,
    private readonly child: LegacyValueCursor,
    private readonly expectedBatchRows?: readonly bigint[],
  ) {
    this.totalRows = reader.listRowCount(fieldId);
  }

  static create(
    reader: LanceV1FileReader,
    fieldId: number,
    child: LegacyValueCursor,
    expectedBatchRows?: readonly bigint[],
  ): LegacyV1ListValueCursor {
    return new LegacyV1ListValueCursor(reader, fieldId, child, expectedBatchRows);
  }

  private async loadPage(): Promise<boolean> {
    if (this.pageRanges !== undefined) return true;
    if (this.pageIndex >= this.reader.numBatches) return false;
    this.pageRanges = await this.reader.readListPageRanges(
      this.fieldId,
      this.pageIndex,
      this.expectedBatchRows?.[this.pageIndex],
    );
    return true;
  }

  private advancePage(): void {
    this.pageItemsRead += this.pageRanges!.numItems;
    this.pageIndex += 1;
    this.pageRowsRead = 0n;
    this.pageRanges = undefined;
  }

  async read(count: bigint): Promise<LanceScanValue[]> {
    let remaining = count;
    safeLegacyCursorCount(remaining);
    const values: LanceScanValue[] = [];
    while (remaining > 0n) {
      if (!(await this.loadPage())) {
        throw new LanceError('CORRUPT_FILE', 'Legacy List references more rows than its offsets contain');
      }
      const page = this.pageRanges!;
      const available = page.numRows - this.pageRowsRead;
      if (available === 0n) {
        this.advancePage();
        continue;
      }
      const take = remaining < available ? remaining : available;
      const startIndex = safeLegacyCursorCount(this.pageRowsRead);
      const endIndex = startIndex + safeLegacyCursorCount(take);
      const rows = page.rows.slice(startIndex, endIndex);
      const first = rows[0];
      const last = rows[rows.length - 1];
      if (first === undefined || last === undefined) {
        throw new LanceError('CORRUPT_FILE', 'Legacy List page has no offsets for a requested row');
      }
      const itemStart = this.pageItemsRead + first.start;
      const itemEnd = this.pageItemsRead + last.end;
      if (this.child.rowsRead !== itemStart) {
        throw new LanceError('CORRUPT_FILE', 'Legacy List child range is not contiguous with its offsets');
      }
      const childValues = await this.child.read(itemEnd - itemStart);
      for (const row of rows) {
        const start = safeLegacyCursorCount(row.start - first.start);
        const end = safeLegacyCursorCount(row.end - first.start);
        values.push(childValues.slice(start, end));
      }
      this.pageRowsRead += take;
      this.rowsRead += take;
      remaining -= take;
      if (this.pageRowsRead === page.numRows) this.advancePage();
    }
    return values;
  }

  async readNextPage(): Promise<LanceScanValue[] | undefined> {
    if (!(await this.loadPage())) return undefined;
    const page = this.pageRanges!;
    if (this.pageRowsRead !== 0n) {
      throw new LanceError('INTERNAL_ERROR', 'Legacy List page cursor is partway through a page');
    }
    if (page.numRows === 0n) {
      this.advancePage();
      return [];
    }
    return this.read(page.numRows);
  }

  async finish(): Promise<void> {
    if (this.rowsRead !== this.totalRows) {
      throw new LanceError('CORRUPT_FILE', 'Legacy List row count does not match its offsets');
    }
    while (await this.loadPage()) {
      const page = this.pageRanges!;
      if (this.pageRowsRead !== page.numRows || page.numItems !== 0n) {
        throw new LanceError('CORRUPT_FILE', 'Legacy List has unconsumed rows or child items');
      }
      this.advancePage();
    }
    if (this.pageItemsRead !== this.child.rowsRead) {
      throw new LanceError('CORRUPT_FILE', 'Legacy List page item counts do not match their child rows');
    }
    await this.child.finish();
  }
}

function makeArrowRecordBatches(
  schema: ArrowSchema,
  vectors: readonly ArrowVector[],
  numRows: number,
): readonly RecordBatch[] {
  return numRows === 0 ? [] : [makeArrowRecordBatch(schema, vectors, numRows)];
}

const ARROW_VALIDITY_BYTES_PER_ROW = 1 / 8;
const ARROW_BATCH_SIZE_TEXT_ENCODER = new TextEncoder();

function estimateArrowPrimitiveValueBytes(
  value: LanceScanValue,
  logicalType: string,
  jsonOutput: LanceJsonOutput,
): number {
  if (logicalType === 'null') return 0;
  if (logicalType === 'bool') return 1 / 8;
  if (logicalType === 'json') {
    if (jsonOutput === 'binary') {
      return 8 + (value instanceof Uint8Array ? value.byteLength : 0);
    }
    const text = value instanceof Uint8Array
      ? decodeLanceJsonText(value)
      : typeof value === 'string' ? value : '';
    return (jsonOutput === 'large_text' ? 8 : 4) + ARROW_BATCH_SIZE_TEXT_ENCODER.encode(text).byteLength;
  }
  if (logicalType === 'string' || logicalType === 'large_string' ||
      logicalType === 'binary' || logicalType === 'large_binary') {
    const offsetBytes = logicalType === 'string' || logicalType === 'binary' ? 4 : 8;
    const valueBytes = typeof value === 'string'
      ? ARROW_BATCH_SIZE_TEXT_ENCODER.encode(value).byteLength
      : value instanceof Uint8Array ? value.byteLength : 0;
    return offsetBytes + valueBytes;
  }
  try {
    return primitiveByteWidth(logicalType);
  } catch {
    return 0;
  }
}

function estimateFixedSizeListValueBytes(
  value: LanceScanValue,
  logicalType: string,
  itemNullability: readonly boolean[],
  depth = 0,
): number {
  const fixedSizeList = fixedSizeListType(logicalType);
  if (fixedSizeList === undefined) {
    return estimateArrowPrimitiveValueBytes(value, logicalType, 'binary');
  }
  const values = Array.isArray(value)
    ? value as readonly LanceScanValue[]
    : Array.from({ length: fixedSizeList.dimension }, () => null);
  let bytes = 0;
  for (let index = 0; index < fixedSizeList.dimension; index += 1) {
    const childValue = values[index] ?? null;
    if (itemNullability[depth] ?? true) bytes += ARROW_VALIDITY_BYTES_PER_ROW;
    bytes += estimateFixedSizeListValueBytes(childValue, fixedSizeList.itemType, itemNullability, depth + 1);
  }
  return bytes;
}

function estimateArrowFieldValueBytes(
  value: LanceScanValue,
  field: LanceManifest['fields'][number],
  fields: readonly LanceManifest['fields'][number][],
  jsonOutput: LanceJsonOutput,
): number {
  const validityBytes = field.nullable ? ARROW_VALIDITY_BYTES_PER_ROW : 0;
  if (isBlobField(field)) {
    return 8 + validityBytes + (value instanceof Uint8Array ? value.byteLength : 0);
  }
  if (field.kind === 'leaf') {
    const fixedSizeList = fixedSizeListType(field.logicalType);
    if (fixedSizeList !== undefined) {
      return validityBytes + estimateFixedSizeListValueBytes(
        value,
        field.logicalType,
        fixedSizeListItemNullability(field.logicalType, field.metadata),
      );
    }
    return validityBytes + estimateArrowPrimitiveValueBytes(value, field.logicalType, jsonOutput);
  }
  if (field.kind === 'parent') {
    const record = value !== null && typeof value === 'object' && !Array.isArray(value)
      ? value as Readonly<Record<string, LanceScanValue>>
      : undefined;
    return validityBytes + structChildFields(field, fields).reduce(
      (bytes, child) => bytes + estimateArrowFieldValueBytes(record?.[child.name] ?? null, child, fields, jsonOutput),
      0,
    );
  }
  if (field.logicalType === 'map') {
    const entries = mapEntriesField(field, fields);
    const rows = Array.isArray(value) ? value as readonly LanceScanValue[] : [];
    return validityBytes + 4 + rows.reduce<number>(
      (bytes, entry) => bytes + estimateArrowFieldValueBytes(entry, entries, fields, jsonOutput),
      0,
    );
  }
  const child = listChildField(field, fields);
  const rows = Array.isArray(value) ? value as readonly LanceScanValue[] : [];
  const offsetBytes = isLargeListLogicalType(field.logicalType) ? 8 : 4;
  return validityBytes + offsetBytes + rows.reduce<number>(
    (bytes, item) => bytes + estimateArrowFieldValueBytes(item, child, fields, jsonOutput),
    0,
  );
}

function estimateArrowRowBytes(
  values: readonly LanceScanValue[],
  fields: readonly LanceManifest['fields'][number][],
  manifestFields: readonly LanceManifest['fields'][number][],
  jsonOutput: LanceJsonOutput,
): number {
  return values.reduce<number>(
    (bytes, value, index) => bytes + estimateArrowFieldValueBytes(value, fields[index]!, manifestFields, jsonOutput),
    0,
  );
}

function estimateArrowBatchRanges(
  columns: readonly (readonly LanceScanValue[])[],
  fields: readonly LanceManifest['fields'][number][],
  manifestFields: readonly LanceManifest['fields'][number][],
  jsonOutput: LanceJsonOutput,
  batchSizeBytes: number | undefined,
): readonly { readonly start: number; readonly end: number }[] {
  const numRows = columns[0]?.length ?? 0;
  if (numRows === 0) return [];
  if (batchSizeBytes === undefined) return [{ start: 0, end: numRows }];
  const ranges: { start: number; end: number }[] = [];
  let start = 0;
  let estimatedBytes = 0;
  for (let row = 0; row < numRows; row += 1) {
    for (let column = 0; column < fields.length; column += 1) {
      estimatedBytes += estimateArrowFieldValueBytes(
        columns[column]![row]!,
        fields[column]!,
        manifestFields,
        jsonOutput,
      );
    }
    if (estimatedBytes >= batchSizeBytes) {
      ranges.push({ start, end: row + 1 });
      start = row + 1;
      estimatedBytes = 0;
    }
  }
  if (start < numRows) ranges.push({ start, end: numRows });
  return ranges;
}

function makeArrowRecordBatch(
  schema: ArrowSchema,
  vectors: readonly ArrowVector[],
  numRows: number,
): RecordBatch {
  for (const [index, vector] of vectors.entries()) {
    const field = schema.fields[index]!;
    if (!field.nullable && vector.nullCount) {
      throw new LanceError('CORRUPT_FILE', `Missing values in required field ${field.name}`);
    }
  }
  return new RecordBatch(schema, vectors, numRows);
}

function validateRelativeDataPath(path: string): string {
  if (
    path.length === 0 || path.includes('\\') || path.startsWith('/') ||
    path.split('/').some((segment) => segment.length === 0 || segment === '.' || segment === '..')
  ) {
    throw new LanceError('CORRUPT_FILE', 'Data file path is not a normalized relative POSIX path');
  }
  return path;
}

export class LanceDataset {
  readonly storage: LanceStorage;
  readonly manifestPath: string;
  readonly manifest: LanceManifest;
  readonly indices: readonly LanceIndexMetadata[];
  readonly manifestFooterVersion: { readonly major: number; readonly minor: number };
  readonly maxDeletionFileBytes: number;
  readonly maxMaterializedPageRows: number;
  readonly maxDecompressedBufferBytes: number;
  private readonly compressionCodecs: LanceCompressionCodecs | undefined;
  private readonly enableUnstableFileVersion23: boolean;
  private vectorRowAddresses?: WeakMap<LanceIndexMetadata, (rowId: bigint) => bigint | undefined>;
  private readonly dataFileMappings = new WeakMap<RandomAccessFile, LanceManifestDataFile>();

  private constructor(
    storage: LanceStorage,
    manifestPath: string,
    manifest: LanceManifest,
    indices: readonly LanceIndexMetadata[],
    footerVersion: { readonly major: number; readonly minor: number },
    maxDeletionFileBytes: number,
    compressionCodecs?: LanceCompressionCodecs,
    enableUnstableFileVersion23 = false,
    maxMaterializedPageRows = DEFAULT_MAX_MATERIALIZED_PAGE_ROWS,
    maxDecompressedBufferBytes = DEFAULT_MAX_DECOMPRESSED_BUFFER_BYTES,
  ) {
    this.storage = storage;
    this.manifestPath = manifestPath;
    this.manifest = manifest;
    this.indices = indices;
    this.manifestFooterVersion = footerVersion;
    this.maxDeletionFileBytes = maxDeletionFileBytes;
    this.maxMaterializedPageRows = maxMaterializedPageRows;
    this.maxDecompressedBufferBytes = maxDecompressedBufferBytes;
    this.compressionCodecs = compressionCodecs;
    this.enableUnstableFileVersion23 = enableUnstableFileVersion23;
  }

  /** @internal */
  static createWriterView(dataset: LanceDataset, manifest: LanceManifest): LanceDataset {
    return new LanceDataset(
      dataset.storage,
      dataset.manifestPath,
      manifest,
      dataset.indices,
      dataset.manifestFooterVersion,
      dataset.maxDeletionFileBytes,
      dataset.compressionCodecs,
      dataset.enableUnstableFileVersion23,
      dataset.maxMaterializedPageRows,
      dataset.maxDecompressedBufferBytes,
    );
  }

  static async open(
    storage: LanceStorage,
    options: OpenLanceDatasetOptions = {},
  ): Promise<LanceDataset> {
    if (options.enableUnstableDataOverlayFiles !== undefined &&
      typeof options.enableUnstableDataOverlayFiles !== 'boolean') {
      throw new LanceError('INVALID_ARGUMENT', 'The unstable data-overlay option must be a boolean');
    }
    if (options.enableUnstableFragmentTrees !== undefined &&
      typeof options.enableUnstableFragmentTrees !== 'boolean') {
      throw new LanceError('INVALID_ARGUMENT', 'The unstable fragment-tree option must be a boolean');
    }
    if (options.resolveFragmentTreeLeafSchema !== undefined &&
      typeof options.resolveFragmentTreeLeafSchema !== 'function') {
      throw new LanceError('INVALID_ARGUMENT', 'The fragment-tree leaf schema resolver must be a function');
    }
    if (options.enableUnstableFileVersion23 !== undefined &&
      typeof options.enableUnstableFileVersion23 !== 'boolean') {
      throw new LanceError('INVALID_ARGUMENT', 'The unstable Lance 2.3 file option must be a boolean');
    }
    const maxDeletionFileBytes = options.maxDeletionFileBytes ?? DEFAULT_MAX_DELETION_FILE_BYTES;
    if (!Number.isSafeInteger(maxDeletionFileBytes) || maxDeletionFileBytes < 0) {
      throw new LanceError('INVALID_ARGUMENT', 'Maximum deletion file size must be a non-negative safe integer');
    }
    const maxMaterializedPageRows = options.maxMaterializedPageRows ?? DEFAULT_MAX_MATERIALIZED_PAGE_ROWS;
    if (!Number.isSafeInteger(maxMaterializedPageRows) || maxMaterializedPageRows < 1) {
      throw new LanceError('INVALID_ARGUMENT', 'Maximum materialized page rows must be a positive safe integer');
    }
    const maxDecompressedBufferBytes =
      options.maxDecompressedBufferBytes ?? DEFAULT_MAX_DECOMPRESSED_BUFFER_BYTES;
    if (!Number.isSafeInteger(maxDecompressedBufferBytes) || maxDecompressedBufferBytes < 1) {
      throw new LanceError('INVALID_ARGUMENT', 'Maximum decompressed buffer size must be a positive safe integer');
    }
    const reference = await resolveLanceDatasetReference(storage, options);
    storage = readableStorageForLanceBranch(storage, reference.branch);
    let selected: LanceManifestPath | undefined;
    let selectedManifestSize: bigint | undefined;
    if (options.externalManifestStore !== undefined) {
      const versionRecord = reference.version === undefined
        ? await options.externalManifestStore.getLatestVersion(reference.branch)
        : await options.externalManifestStore.getVersion(reference.version, reference.branch);
      if (versionRecord !== undefined) {
        const path = resolveExternalManifestPath(storage, versionRecord.manifestPath);
        const parsedVersion = parseLanceExternalManifestPath(path);
        if (parsedVersion === undefined || parsedVersion.version !== versionRecord.version) {
          throw new LanceError('CORRUPT_FILE', 'External manifest path does not match its recorded version');
        }
        selected = parsedVersion;
        selectedManifestSize = versionRecord.manifestSize;
      }
    } else {
      const paths = await storage.list(reference.manifestPrefix);
      const parsed = paths
        .map((path) => ({ path, version: findLatestLanceManifest([path]) }))
        .filter((entry): entry is { path: string; version: LanceManifestPath } =>
          entry.version !== undefined);
      selected = reference.version === undefined
        ? findLatestLanceManifest(parsed.map((entry) => entry.path))
        : parsed.find((entry) => entry.version.version === reference.version)?.version;
    }
    if (selected === undefined) {
      const message = reference.version === undefined
        ? `Lance branch ${reference.branch} has no readable manifest versions`
        : reference.tag === undefined
          ? `Lance branch ${reference.branch} has no manifest version ${reference.version}`
          : `Lance tag ${reference.tag} has no manifest version ${reference.version} on branch ${reference.branch}`;
      throw new LanceError('NOT_FOUND', message);
    }
    const file = await storage.open(selected.path);
    try {
      if (selectedManifestSize !== undefined && file.size !== selectedManifestSize) {
        throw new LanceError('CORRUPT_FILE', 'External manifest size does not match its version record');
      }
      const opened = await readLanceManifestFile(file, options);
      if (opened.manifest.version !== selected.version) {
        throw new LanceError('CORRUPT_FILE', 'Manifest version does not match its path');
      }
      let manifest = opened.manifest;
      if (manifest.fragmentTreePresent) {
        if (options.enableUnstableFragmentTrees !== true) {
          throw new LanceError(
            'UNSUPPORTED_FEATURE',
            'Lance fragment trees are experimental; set enableUnstableFragmentTrees to read this dataset',
          );
        }
        manifest = {
          ...manifest,
          fragments: await readLanceFragmentTreeFragments(
            storage,
            manifest,
            options.signal,
            options.compressionCodecs,
            options.enableUnstableFileVersion23 === true,
            options.resolveFragmentTreeLeafSchema,
          ),
        };
        copyEncodedLanceManifestFields(manifest, opened.manifest);
      }
      validateLanceInlineDeletionMetadata(
        manifest.readerFeatureFlags,
        manifest.writerFeatureFlags,
        manifest.fragments,
      );
      validateLanceRowLineageMetadata(
        manifest.readerFeatureFlags,
        manifest.writerFeatureFlags,
        manifest.fragments,
        manifest.nextRowId,
      );
      if ((manifest.readerFeatureFlags & (1n << 6n)) !== 0n &&
        options.enableUnstableDataOverlayFiles !== true) {
        throw new LanceError(
          'UNSUPPORTED_FEATURE',
          'Lance data overlays are unstable; set enableUnstableDataOverlayFiles to read this dataset',
        );
      }
      const indices = manifest.indexSectionPosition === undefined
        ? []
        : (await readLanceIndexSection(
          file,
          manifest.indexSectionPosition,
          {
            ...(options.signal === undefined ? {} : { signal: options.signal }),
            ...(options.maxManifestBytes === undefined
              ? {}
              : { maxBytes: options.maxManifestBytes }),
          },
        )).indices;
      validateLanceIndexAliases(indices, manifest.readerFeatureFlags, manifest.writerFeatureFlags);
      validateLanceIndexFeatures(indices, manifest.readerFeatureFlags, manifest.writerFeatureFlags);
      return new LanceDataset(
        storage,
        selected.path,
        manifest,
        indices,
        {
          major: opened.footer.majorVersion,
          minor: opened.footer.minorVersion,
        },
        maxDeletionFileBytes,
        options.compressionCodecs,
        options.enableUnstableFileVersion23 === true,
        maxMaterializedPageRows,
        maxDecompressedBufferBytes,
      );
    } finally {
      await file.close?.();
    }
  }

  get version(): bigint {
    return this.manifest.version;
  }

  get schema(): LanceManifest['fields'] {
    return this.manifest.fields;
  }

  get numRows(): bigint {
    return countManifestRows(this.manifest);
  }

  async countRows(options: { readonly signal?: AbortSignal } = {}): Promise<bigint> {
    let total = 0n;
    for (const fragment of this.manifest.fragments) {
      options.signal?.throwIfAborted();
      const deletedRows = fragment.deletionFile === undefined
        ? 0n
        : fragment.deletionFile.numDeletedRows ??
          (await this.readDeletionVector(fragment, options.signal)).cardinality;
      total += fragment.physicalRows - deletedRows;
    }
    return total;
  }

  get numFragments(): number {
    return this.manifest.fragments.length;
  }

  get numIndices(): number {
    return this.indices.length;
  }

  private openDataFile(dataFile: LanceManifestDataFile): Promise<RandomAccessFile> {
    if (dataFile.fileMajorVersion === 2) {
      const physicalColumns = new Set<number>();
      const duplicateColumns = new Set<number>();
      for (const column of dataFile.columnIndices) {
        if (column < 0) continue;
        if (physicalColumns.has(column)) duplicateColumns.add(column);
        physicalColumns.add(column);
      }
      if (duplicateColumns.size > 0) {
        if (dataFile.fileMinorVersion === 0 && dataFile.fieldIds.some((id, index) =>
          duplicateColumns.has(dataFile.columnIndices[index]!) && this.manifest.fields.some((field) =>
            field.id === id && field.kind === 'parent' && field.logicalType === 'struct'))) {
          throw new LanceError('CORRUPT_FILE', 'Lance 2.0 SimpleStruct has an invalid field-to-column mapping');
        }
        throw new LanceError('CORRUPT_FILE', 'Data file has invalid field-to-column mappings');
      }
    }
    const relativePath = validateRelativeDataPath(dataFile.path);
    let opened: Promise<RandomAccessFile>;
    if (dataFile.baseId === undefined) {
      opened = this.storage.open(`data/${relativePath}`);
    } else {
      const basePath = this.manifest.basePaths.find((base) => base.id === dataFile.baseId);
      if (basePath === undefined) {
        throw new LanceError('CORRUPT_FILE', `Data file references missing base path ${dataFile.baseId}`);
      }
      if (this.storage.openBasePath === undefined) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Storage adapter does not support external Lance base paths');
      }
      const path = basePath.isDatasetRoot ? `data/${relativePath}` : relativePath;
      opened = this.storage.openBasePath(basePath.path, path);
    }
    return opened.then((file) => {
      this.dataFileMappings.set(file, dataFile);
      return file;
    });
  }

  private async openDataFileReader(file: RandomAccessFile, signal?: AbortSignal): Promise<LanceFileReader> {
    const reader = await LanceFileReader.open(file, {
      ...(signal === undefined ? {} : { signal }),
      ...(this.compressionCodecs === undefined ? {} : { compressionCodecs: this.compressionCodecs }),
      maxMaterializedPageRows: this.maxMaterializedPageRows,
      maxDecompressedBufferBytes: this.maxDecompressedBufferBytes,
      ...(this.enableUnstableFileVersion23 ? { enableUnstableFileVersion23: true } : {}),
    });
    const dataFile = this.dataFileMappings.get(file);
    if (dataFile?.fileMajorVersion === 2 &&
        dataFile.columnIndices.some((column) => column >= reader.footer.numColumns)) {
      throw new LanceError('CORRUPT_FILE', 'Data file has invalid field-to-column mappings');
    }
    return reader;
  }

  private openBlobSidecar(
    dataFile: LanceManifestDataFile,
    blobId: number,
  ): Promise<RandomAccessFile> {
    const relativePath = validateRelativeDataPath(dataFile.path);
    const fileName = relativePath.split('/').at(-1)!;
    if (!fileName.endsWith('.lance')) {
      throw new LanceError('CORRUPT_FILE', 'Blob sidecar owner path must end in .lance');
    }
    const dataFileKey = fileName.slice(0, -'.lance'.length);
    const directory = relativePath.slice(0, relativePath.length - fileName.length);
    const sidecarPath = `${directory}${dataFileKey}/${blobSidecarName(blobId)}`;
    if (dataFile.baseId === undefined) {
      return this.storage.open(`data/${sidecarPath}`);
    }
    const basePath = this.manifest.basePaths.find((candidate) => candidate.id === dataFile.baseId);
    if (basePath === undefined) {
      throw new LanceError('CORRUPT_FILE', `Blob data file references missing base path ${dataFile.baseId}`);
    }
    if (this.storage.openBasePath === undefined) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Storage adapter does not support external Lance base paths');
    }
    return this.storage.openBasePath(
      basePath.path,
      basePath.isDatasetRoot ? `data/${sidecarPath}` : sidecarPath,
    );
  }

  private async readBlobPayload(
    descriptor: LanceScanStruct,
    dataFile: LanceManifestDataFile,
    ownerFile: RandomAccessFile,
    openPayload: (key: string, open: () => Promise<RandomAccessFile>) => Promise<RandomAccessFile>,
    signal?: AbortSignal,
  ): Promise<Uint8Array> {
    const kindValue = descriptor.kind;
    const kind = Number(blobUnsigned(kindValue, 'kind', 0xffn));
    const position = blobUnsigned(descriptor.position, 'position');
    const size = blobUnsigned(descriptor.size, 'size');
    if (position + size > MAX_BLOB_UINT64) {
      throw new LanceError('CORRUPT_FILE', 'Blob byte range overflows uint64');
    }
    let openFile: (() => Promise<RandomAccessFile>) | undefined;
    let payloadKey = '';
    let externalSentinel = false;

    if (kind === 0) {
      if (size === 0n) {
        if (position > ownerFile.size) {
          throw new LanceError('CORRUPT_FILE', 'Inline Blob position extends past its data file');
        }
        return new Uint8Array(0);
      }
      return readExact(ownerFile, position, safeBlobReadLength(size), signal);
    }

    if (kind === 1 || kind === 2) {
      const blobId = Number(blobUnsigned(descriptor.blob_id, 'sidecar id', 0xffff_ffffn));
      if (blobId === 0) {
        throw new LanceError('CORRUPT_FILE', 'Packed and Dedicated Blob descriptors need a non-zero sidecar id');
      }
      if (kind === 2 && position !== 0n) {
        throw new LanceError('CORRUPT_FILE', 'Dedicated Blob descriptors must start at offset zero');
      }
      payloadKey = `sidecar:${dataFile.baseId ?? 'root'}:${dataFile.path}:${blobId}`;
      openFile = () => this.openBlobSidecar(dataFile, blobId);
    } else if (kind === 3) {
      const blobId = Number(blobUnsigned(descriptor.blob_id, 'external base id', 0xffff_ffffn));
      if (typeof descriptor.blob_uri !== 'string' || descriptor.blob_uri.length === 0) {
        throw new LanceError('CORRUPT_FILE', 'External Blob descriptor has no URI');
      }
      if (blobId === 0) {
        try {
          new URL(descriptor.blob_uri);
        } catch (error) {
          throw new LanceError('CORRUPT_FILE', 'External Blob URI must be absolute', { cause: error });
        }
        if (this.storage.openExternalBlob === undefined) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'Storage adapter cannot open absolute Blob URIs');
        }
        payloadKey = `external:${descriptor.blob_uri}`;
        openFile = () => this.storage.openExternalBlob!(descriptor.blob_uri as string);
      } else {
        const uri = validateBlobRelativeUri(descriptor.blob_uri, 'External Blob URI');
        const basePath = this.manifest.basePaths.find((candidate) => candidate.id === blobId);
        if (basePath === undefined) {
          throw new LanceError('CORRUPT_FILE', `External Blob references missing base path ${blobId}`);
        }
        if (this.storage.openBasePath === undefined) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'Storage adapter does not support external Lance base paths');
        }
        payloadKey = `external-base:${blobId}:${uri}`;
        openFile = () => this.storage.openBasePath!(basePath.path, uri);
      }
      externalSentinel = size === 0n;
    } else if (kind === 4) {
      if (typeof descriptor.blob_uri !== 'string') {
        throw new LanceError('CORRUPT_FILE', 'Managed Blob descriptor has no URI');
      }
      const uri = validateBlobRelativeUri(descriptor.blob_uri, 'Managed Blob URI');
      if (dataFile.baseId === undefined) {
        payloadKey = `managed-root:${uri}`;
        openFile = () => this.storage.open(uri);
      } else {
        const basePath = this.manifest.basePaths.find((candidate) => candidate.id === dataFile.baseId);
        if (basePath === undefined) {
          throw new LanceError('CORRUPT_FILE', `Managed Blob references missing data-file base ${dataFile.baseId}`);
        }
        if (this.storage.openBasePath === undefined) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'Storage adapter does not support external Lance base paths');
        }
        payloadKey = `managed-file-base:${dataFile.baseId}:${uri}`;
        openFile = () => this.storage.openBasePath!(basePath.path, uri);
      }
    } else if (kind === 5) {
      const blobId = Number(blobUnsigned(descriptor.blob_id, 'managed base id', 0xffff_ffffn));
      if (typeof descriptor.blob_uri !== 'string') {
        throw new LanceError('CORRUPT_FILE', 'Managed Blob descriptor has no URI');
      }
      const uri = validateBlobRelativeUri(descriptor.blob_uri, 'Managed Blob URI');
      const basePath = this.manifest.basePaths.find((candidate) => candidate.id === blobId);
      if (basePath === undefined) {
        throw new LanceError('CORRUPT_FILE', `Managed Blob references missing base path ${blobId}`);
      }
      if (this.storage.openBasePath === undefined) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Storage adapter does not support external Lance base paths');
      }
      payloadKey = `managed-base:${blobId}:${uri}`;
      openFile = () => this.storage.openBasePath!(basePath.path, uri);
    } else {
      throw new LanceError('CORRUPT_FILE', `Unknown Blob descriptor kind ${kind}`);
    }

    if ((kind === 4 || kind === 5) && size === 0n) return new Uint8Array(0);
    const payloadFile = await openPayload(payloadKey, openFile!);
    const readLength = externalSentinel ? payloadFile.size : size;
    if (position + readLength > MAX_BLOB_UINT64) {
      throw new LanceError('CORRUPT_FILE', 'Blob byte range overflows uint64');
    }
    return readExact(payloadFile, position, safeBlobReadLength(readLength), signal);
  }

  private createBlobMaterializer(dataFile: LanceManifestDataFile, ownerFile: RandomAccessFile, signal?: AbortSignal) {
    const files = new Map<string, Promise<RandomAccessFile>>();
    const openPayload = (key: string, open: () => Promise<RandomAccessFile>): Promise<RandomAccessFile> => {
      let file = files.get(key);
      if (file === undefined) {
        file = open();
        files.set(key, file);
      }
      return file;
    };
    const materialize = async (value: LanceScanValue): Promise<LanceScanValue> => {
      if (value === null || value instanceof Uint8Array || typeof value !== 'object') return value;
      if (Array.isArray(value)) return Promise.all(value.map(materialize));
      const record = value as LanceScanStruct;
      if (Object.hasOwn(record, 'kind') && Object.hasOwn(record, 'position') && Object.hasOwn(record, 'size') &&
          Object.hasOwn(record, 'blob_id') && Object.hasOwn(record, 'blob_uri')) {
        return record.kind === null ? null : this.readBlobPayload(record, dataFile, ownerFile, openPayload, signal);
      }
      const result: Record<string, LanceScanValue> = {};
      for (const [name, child] of Object.entries(record)) result[name] = await materialize(child);
      return result;
    };
    const close = async (): Promise<void> => {
      await Promise.allSettled([...files.values()].map(async (pending) => (await pending).close?.()));
    };
    return { materialize, close };
  }

  private async *materializeBlobLeafRows(
    rows: AsyncIterable<LanceScanValue>,
    dataFile: LanceManifestDataFile,
    ownerFile: RandomAccessFile,
    signal?: AbortSignal,
  ): AsyncIterable<LanceScanValue> {
    const materializer = this.createBlobMaterializer(dataFile, ownerFile, signal);
    try {
      for await (const row of rows) yield await materializer.materialize(row);
    } finally {
      await materializer.close();
    }
  }

  private openDeletionFile(
    fragmentId: bigint,
    deletionFile: NonNullable<LanceManifestFragment['deletionFile']>,
  ): Promise<RandomAccessFile> {
    const extension = deletionFile.fileType === 0 ? 'arrow' : 'bin';
    const path = deletionFile.path ??
      `_deletions/${fragmentId}-${deletionFile.readVersion}-${deletionFile.id}.${extension}`;
    if (
      path.length === 0 || path.includes('\\') || path.startsWith('/') ||
      !path.startsWith('_deletions/') || !path.endsWith(`.${extension}`) ||
      path.split('/').some((segment) => segment.length === 0 || segment === '.' || segment === '..')
    ) {
      throw new LanceError('CORRUPT_FILE', 'Deletion file path is not normalized under _deletions');
    }
    if (deletionFile.baseId === undefined) return this.storage.open(path);
    const basePath = this.manifest.basePaths.find((base) => base.id === deletionFile.baseId);
    if (basePath === undefined) {
      throw new LanceError('CORRUPT_FILE', `Deletion file references missing base path ${deletionFile.baseId}`);
    }
    if (this.storage.openBasePath === undefined) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Storage adapter does not support external Lance base paths');
    }
    return this.storage.openBasePath(basePath.path, path);
  }

  async getFragmentDeletionVector(
    fragmentId: bigint,
    options: { readonly signal?: AbortSignal } = {},
  ): Promise<LanceDeletionVector> {
    const fragment = this.manifest.fragments.find((candidate) => candidate.id === fragmentId);
    if (fragment === undefined) {
      throw new LanceError('INVALID_ARGUMENT', 'Lance dataset has no fragment id ' + fragmentId);
    }
    return this.readDeletionVector(fragment, options.signal);
  }

  private async readDeletionVector(
    fragment: LanceManifestFragment,
    signal?: AbortSignal,
  ): Promise<LanceDeletionVector> {
    signal?.throwIfAborted();
    const deletion = fragment.deletionFile;
    if (deletion === undefined) {
      return EMPTY_DELETION_VECTOR;
    }
    let bytes: Uint8Array;
    if (deletion.inline !== undefined) {
      bytes = deletion.inline;
    } else {
      const file = await this.openDeletionFile(fragment.id, deletion);
      try {
        if (file.size > BigInt(this.maxDeletionFileBytes)) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'Lance deletion file exceeds the configured read limit');
        }
        if (file.size > BigInt(Number.MAX_SAFE_INTEGER)) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'Lance deletion file is too large for this runtime');
        }
        bytes = await readExact(file, 0n, Number(file.size), signal);
      } finally {
        await file.close?.();
      }
    }
    signal?.throwIfAborted();
    const vector = deletion.inline === undefined && deletion.fileType === 0
      ? await parseLanceArrowDeletionVector(
        bytes, fragment.physicalRows, this.compressionCodecs, this.maxDecompressedBufferBytes,
      )
      : parseLanceRoaringDeletionVector(bytes, fragment.physicalRows);
    signal?.throwIfAborted();
    if (deletion.numDeletedRows !== undefined && vector.cardinality !== deletion.numDeletedRows) {
      throw new LanceError('CORRUPT_FILE', 'Deletion vector count does not match its manifest metadata');
    }
    return vector;
  }

  private async readOverlayColumnValues(
    fragment: LanceManifestFragment,
    overlay: LanceManifestDataOverlay,
    field: LanceManifest['fields'][number],
    expectedRows: bigint,
    signal?: AbortSignal,
  ): Promise<LanceScanValue[]> {
    const dataFile = overlay.dataFile;
    const fieldIndex = dataFile.fieldIds.indexOf(field.id);
    if (fieldIndex < 0) {
      throw new LanceError('INTERNAL_ERROR', 'Overlay value reader was given a field it does not contain');
    }

    if (field.kind === 'repeated' && dataFile.fileMajorVersion === 2 && dataFile.fileMinorVersion === 0) {
      const overlayFragment: LanceManifestFragment = {
        ...fragment,
        files: [dataFile],
        physicalRows: expectedRows,
        overlays: [],
      };
      const values: LanceScanValue[] = [];
      for await (const value of this.scanLegacyListColumnFragment(
        overlayFragment,
        field,
        EMPTY_DELETION_VECTOR,
        signal,
        false,
      )) {
        values.push(value);
      }
      return values;
    }

    const file = await this.openDataFile(dataFile);
    try {
      const reader = await this.openDataFileReader(file, signal);
      if (field.kind === 'leaf') {
        const columnIndex = dataFile.columnIndices[fieldIndex];
        if (columnIndex === undefined || columnIndex < 0) {
          throw new LanceError('CORRUPT_FILE', 'Overlay leaf field has no physical data column');
        }
        const stored = reader.schema.fields.find((candidate) => candidate.id === field.id);
        if (stored === undefined || stored.kind !== field.kind ||
          stored.parentId !== field.parentId || stored.logicalType !== field.logicalType ||
          stored.nullable !== field.nullable) {
          throw new LanceError('CORRUPT_FILE', 'Overlay file schema does not match its manifest field');
        }
        const values: LanceScanValue[] = [];
        if (fixedSizeListType(field.logicalType) !== undefined) {
          for await (const value of reader.streamFixedSizeListColumn(columnIndex, field.logicalType)) {
            if (value === null && !field.nullable) {
              throw new LanceError('CORRUPT_FILE', 'Non-nullable overlay FixedSizeList contains a null row');
            }
            values.push(value);
          }
        } else {
          for await (const value of reader.streamPrimitiveColumn(columnIndex, field.logicalType)) {
            if (value === null && !field.nullable) {
              throw new LanceError('CORRUPT_FILE', 'Non-nullable overlay field contains a null value');
            }
            values.push(value);
          }
        }
        if (BigInt(values.length) !== expectedRows) {
          throw new LanceError('CORRUPT_FILE', 'Overlay value count does not match its coverage bitmap');
        }
        return values;
      }

      if (field.kind !== 'repeated' ||
        !isListLogicalType(field.logicalType)) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Overlays on Struct parent fields are not supported');
      }
      const { lists, leaves } = listLeafPaths(field, this.manifest.fields);
      const outerStructFields = structAncestorFields(field, this.manifest.fields, { allowNullableStructs: true });
      const storedFields = new Map(reader.schema.fields.map((candidate) => [candidate.id, candidate]));
      const streams: AsyncIterable<LanceScanValue>[] = [];
      for (const path of leaves) {
        const leafIndex = dataFile.fieldIds.indexOf(path.field.id);
        if (leafIndex < 0) continue;
        const columnIndex = dataFile.columnIndices[leafIndex];
        if (columnIndex === undefined || columnIndex < 0) {
          throw new LanceError('CORRUPT_FILE', 'Overlay List child has no physical data column');
        }
        const expectedPath = [...outerStructFields].reverse().concat(listLeafSchemaPath(lists, path));
        const schemaMatches = expectedPath.every((expected, index) => {
          const stored = storedFields.get(expected.id);
          const expectedParent = index === 0 ? expected.parentId : expectedPath[index - 1]!.id;
          return stored?.kind === expected.kind && stored.logicalType === expected.logicalType &&
            stored.parentId === expectedParent && stored.nullable === expected.nullable;
        });
        if (!schemaMatches) {
          throw new LanceError('CORRUPT_FILE', 'Overlay file schema does not match its manifest List field');
        }
        streams.push(streamDecodedListLeafRows(reader, columnIndex, lists, path, outerStructFields));
      }
      const values: LanceScanValue[] = [];
      let rowCount = 0n;
      if (streams.length === 0) {
        const count = safeLegacyCursorCount(expectedRows);
        return Array.from({ length: count }, () => null);
      }
      for await (const row of mergeDecodedListLeafRows(streams)) {
        values.push(row);
        rowCount += 1n;
      }
      if (rowCount !== expectedRows) {
        throw new LanceError('CORRUPT_FILE', 'Overlay List row count does not match its coverage bitmap');
      }
      return values;
    } finally {
      await file.close?.();
    }
  }

  private async readOverlayValues(
    fragment: LanceManifestFragment,
    field: LanceManifest['fields'][number],
    signal?: AbortSignal,
  ): Promise<Map<bigint, LanceScanValue>> {
    const selected: {
      readonly overlay: LanceManifestDataOverlay;
      readonly fieldIndex: number;
      readonly position: number;
    }[] = [];
    const overlays = getLanceManifestFragmentOverlays(fragment);
    for (let position = 0; position < overlays.length; position += 1) {
      const overlay = overlays[position]!;
      const fieldIndex = overlay.dataFile.fieldIds.indexOf(field.id);
      if (fieldIndex >= 0) selected.push({ overlay, fieldIndex, position });
    }
    selected.sort((left, right) => {
      if (left.overlay.committedVersion < right.overlay.committedVersion) return -1;
      if (left.overlay.committedVersion > right.overlay.committedVersion) return 1;
      return left.position - right.position;
    });

    const valuesByRow = new Map<bigint, LanceScanValue>();
    for (const { overlay, fieldIndex } of selected) {
      signal?.throwIfAborted();
      const coverage = getLanceManifestOverlayCoverage(overlay, fieldIndex);
      if (coverage.cardinality === 0n) continue;
      const offsets = coverage.values()[Symbol.iterator]();
      const fieldValues = await this.readOverlayColumnValues(
        fragment,
        overlay,
        field,
        coverage.cardinality,
        signal,
      );
      if (BigInt(fieldValues.length) !== coverage.cardinality) {
        throw new LanceError('CORRUPT_FILE', 'Overlay value count does not match its coverage bitmap');
      }
      for (const value of fieldValues) {
        const nextOffset = offsets.next();
        if (nextOffset.done) {
          throw new LanceError('CORRUPT_FILE', 'Overlay coverage values do not match its cardinality');
        }
        valuesByRow.set(nextOffset.value, value);
      }
      if (!offsets.next().done) {
        throw new LanceError('CORRUPT_FILE', 'Overlay coverage values do not match its cardinality');
      }
    }
    return valuesByRow;
  }

  private assertNoStructOverlays(
    fragment: LanceManifestFragment,
    field: LanceManifest['fields'][number],
  ): void {
    for (const overlay of getLanceManifestFragmentOverlays(fragment)) {
      const fieldIndex = overlay.dataFile.fieldIds.indexOf(field.id);
      if (fieldIndex >= 0 && getLanceManifestOverlayCoverage(overlay, fieldIndex).cardinality > 0n) {
        throw new LanceError(
          'UNSUPPORTED_FEATURE',
          'Struct overlays must be stored on the struct’s atomic child fields',
        );
      }
    }
  }

  private get usesStableRowIds(): boolean {
    return (this.manifest.readerFeatureFlags & (1n << 1n)) !== 0n;
  }

  private async *scanRowLineageColumn(
    fieldId: number,
    options: ScanPrimitiveColumnOptions,
  ): AsyncIterable<LancePrimitiveValue> {
    const stableRowIds = this.usesStableRowIds;
    if (!stableRowIds && fieldId !== -3) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Row-version columns require stable row IDs');
    }
    for (const fragment of this.manifest.fragments) {
      options.signal?.throwIfAborted();
      const deletedRows = await this.readDeletionVector(fragment, options.signal);
      if (!stableRowIds && fieldId === -3) {
        if (fragment.id > 0xffff_ffffn || fragment.physicalRows > 0x1_0000_0000n) {
          throw new LanceError('CORRUPT_FILE', 'Lance row address exceeds its fragment or offset range');
        }
        const addressPrefix = fragment.id << 32n;
        for (let offset = 0n; offset < fragment.physicalRows; offset += 1n) {
          if (!deletedRows.has(offset)) yield addressPrefix | offset;
        }
        continue;
      }

      const sequenceMetadata = fieldId === -3
        ? fragment.rowIdSequence
        : fieldId === -4
          ? fragment.createdAtVersionSequence
          : fragment.lastUpdatedAtVersionSequence;
      if (sequenceMetadata === undefined) {
        // Legacy rows without version tracking use version 1.
        if (fieldId === -4 || fieldId === -5) {
          for (let offset = 0n; offset < fragment.physicalRows; offset += 1n) {
            if (!deletedRows.has(offset)) yield 1n;
          }
          continue;
        }
        throw new LanceError('UNSUPPORTED_FEATURE', 'Lance fragment has no requested row-lineage sequence');
      }
      if (sequenceMetadata.kind === 'inline') {
        const sequence = fieldId === -3
          ? parseLanceRowIdSequence(sequenceMetadata.bytes)
          : parseLanceRowDatasetVersionSequence(sequenceMetadata.bytes, fragment.physicalRows);
        if (sequence.length !== fragment.physicalRows) {
          throw new LanceError('CORRUPT_FILE', 'Lance row-lineage sequence length does not match fragment physical rows');
        }
        for (let offset = 0n; offset < fragment.physicalRows; offset += 1n) {
          const value = sequence.valueAt(offset);
          if (fieldId === -3 && value >= (this.manifest.nextRowId ?? 0n)) {
            throw new LanceError('CORRUPT_FILE', 'Lance row ID exceeds the next row ID allocator value');
          }
          if (!deletedRows.has(offset)) yield value;
        }
        continue;
      }

      const dataFile = fragment.files.find((candidate) => candidate.fieldIds.includes(fieldId));
      if (dataFile === undefined || dataFile.fileMajorVersion !== 2) {
        throw new LanceError('CORRUPT_FILE', 'Spilled row-lineage column has no Lance v2 data file');
      }
      const mappingIndex = dataFile.fieldIds.indexOf(fieldId);
      const columnIndex = dataFile.columnIndices[mappingIndex];
      if (mappingIndex < 0 || columnIndex === undefined || columnIndex < 0) {
        throw new LanceError('CORRUPT_FILE', 'Spilled row-lineage column has no physical column mapping');
      }
      const file = await this.openDataFile(dataFile);
      try {
        const reader = await this.openDataFileReader(file, options.signal);
        const storedField = reader.schema.fields.find((candidate) => candidate.id === fieldId);
        if (reader.numRows !== fragment.physicalRows || storedField === undefined ||
            storedField.kind !== 'leaf' || storedField.logicalType !== 'uint64' ||
            storedField.nullable || storedField.parentId !== -1) {
          throw new LanceError('CORRUPT_FILE', 'Spilled row-lineage column schema does not match the table format');
        }
        let offset = 0n;
        for await (const value of reader.streamPrimitiveColumn(columnIndex, 'uint64')) {
          if (offset >= fragment.physicalRows) {
            throw new LanceError('CORRUPT_FILE', 'Spilled row-lineage column has excess values');
          }
          const decoded = rowLineageUint64(value);
          if (fieldId === -3 && decoded >= (this.manifest.nextRowId ?? 0n)) {
            throw new LanceError('CORRUPT_FILE', 'Lance row ID exceeds the next row ID allocator value');
          }
          if (!deletedRows.has(offset)) yield decoded;
          offset += 1n;
        }
        if (offset !== fragment.physicalRows) {
          throw new LanceError('CORRUPT_FILE', 'Spilled row-lineage column length does not match fragment physical rows');
        }
      } finally {
        await file.close?.();
      }
    }
  }

  async *scanPrimitiveColumn(
    fieldId: number,
    options: ScanPrimitiveColumnOptions = {},
  ): AsyncIterable<LancePrimitiveValue> {
    if (ROW_LINEAGE_FIELDS.has(fieldId)) {
      yield* this.scanRowLineageColumn(fieldId, options);
      return;
    }
    const field = this.manifest.fields.find((candidate) => candidate.id === fieldId);
    if (field === undefined) {
      throw new LanceError('INVALID_ARGUMENT', `Lance dataset has no field id ${fieldId}`);
    }
    if (field.kind !== 'leaf') {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Primitive scans require a leaf field');
    }
    if (fixedSizeListType(field.logicalType) !== undefined) {
      throw new LanceError('INVALID_ARGUMENT', 'Primitive scans do not accept FixedSizeList fields');
    }
    for (const fragment of this.manifest.fragments) {
      options.signal?.throwIfAborted();
      const deletedRows = await this.readDeletionVector(fragment, options.signal);
      const overlayValues = await this.readOverlayValues(fragment, field, options.signal);
      const dataFile = dataFileForField(fragment, field, this.manifest.fields);
      if (dataFile === undefined) {
        const nullableStructChild = hasNullableStructAncestor(field, this.manifest.fields);
        for (let row = 0n; row < fragment.physicalRows; row += 1n) {
          if (!deletedRows.has(row)) {
            yield nullableStructChild
              ? null
              : overlayValues.has(row) ? overlayValues.get(row)! as LancePrimitiveValue : null;
          }
        }
        continue;
      }
      const columnIndex = fieldColumnIndex(dataFile, field, this.manifest.fields);
      if (columnIndex === undefined) {
        throw new LanceError('CORRUPT_FILE', 'Leaf field has no field-to-column mapping');
      }
      const file = await this.openDataFile(dataFile);
      try {
        if (dataFile.fileMajorVersion === 0) {
          const reader = await LanceV1FileReader.open(
            file,
            this.manifest.fields,
            dataFile.fieldIds,
            options.signal === undefined ? {} : { signal: options.signal },
          );
          if (reader.numRows !== fragment.physicalRows) {
            throw new LanceError('CORRUPT_FILE', 'Data file row count does not match its fragment');
          }
          let rowOffset = 0n;
          for await (const value of reader.streamPrimitiveColumn(fieldId)) {
            if (!deletedRows.has(rowOffset)) {
              yield overlayValues.has(rowOffset)
                ? overlayValues.get(rowOffset)! as LancePrimitiveValue
                : value;
            }
            rowOffset += 1n;
          }
          if (rowOffset !== fragment.physicalRows) {
            throw new LanceError('CORRUPT_FILE', 'Data file scan row count does not match its fragment');
          }
          continue;
        }
        const reader = await this.openDataFileReader(file, options.signal);
        if (reader.numRows !== fragment.physicalRows) {
          throw new LanceError('CORRUPT_FILE', 'Data file row count does not match its fragment');
        }
        const storedField = reader.schema.fields.find((candidate) => candidate.id === fieldId);
        if (storedField === undefined || storedField.kind !== field.kind ||
          storedField.parentId !== field.parentId || storedField.logicalType !== field.logicalType ||
          storedField.nullable !== field.nullable) {
          throw new LanceError('CORRUPT_FILE', 'Data file schema does not match its manifest field');
        }
        let rowOffset = 0n;
        let values: AsyncIterable<{ readonly value: LancePrimitiveValue; readonly parentNull: boolean }>;
        if (columnIndex === -1) {
          const path = packedStructFieldPath(field, this.manifest.fields);
          const root = path?.[0];
          const rootMappingIndex = root === undefined ? -1 : dataFile.fieldIds.indexOf(root.id);
          const rootColumnIndex = rootMappingIndex < 0 ? undefined : dataFile.columnIndices[rootMappingIndex];
          const packedFields = root === undefined ? [] : packedStructSchemaFields(root, this.manifest.fields);
          if (path === undefined || root === undefined || rootColumnIndex === undefined || rootColumnIndex < 0 ||
              !packedStructMappingsMatch(dataFile, packedFields, rootColumnIndex) ||
              !isPackedStructChild(root, this.manifest.fields, dataFile.fileMinorVersion)) {
            throw new LanceError('UNSUPPORTED_FEATURE', 'Leaf field has no readable primitive or packed data column');
          }
          const schemaFields = this.manifest.fields;
          const storedFields = new Map(reader.schema.fields.map((candidate) => [candidate.id, candidate]));
          for (const expected of packedFields) {
            const stored = storedFields.get(expected.id);
            if (stored === undefined || stored.kind !== expected.kind ||
                stored.parentId !== expected.parentId || stored.logicalType !== expected.logicalType ||
                stored.nullable !== expected.nullable) {
              throw new LanceError('CORRUPT_FILE', 'Packed Struct schema or field mapping does not match its manifest');
            }
          }
          values = (async function* () {
            for await (const packed of reader.streamPackedStructColumn(
              rootColumnIndex,
              packedStructReaderFields(root, schemaFields),
              root.nullable,
            )) {
              let current: LanceScanValue = packed;
              let parentNull = false;
              for (const pathField of path.slice(1)) {
                if (current === null) {
                  parentNull = true;
                  break;
                }
                if (typeof current !== 'object' || Array.isArray(current) || current instanceof Uint8Array) {
                  throw new LanceError('CORRUPT_FILE', 'Packed Struct path has a non-Struct intermediate value');
                }
                const next: LanceScanValue | undefined = (current as LanceScanStruct)[pathField.name];
                if (next === undefined) {
                  throw new LanceError('CORRUPT_FILE', `Packed Struct has no value for field ${pathField.name}`);
                }
                current = next;
              }
              if (current !== null && typeof current === 'object' && !(current instanceof Uint8Array)) {
                throw new LanceError('CORRUPT_FILE', 'Packed Struct leaf path resolves to a nested value');
              }
              yield { value: current as LancePrimitiveValue, parentNull };
            }
          })();
        } else if (columnIndex < 0) {
          throw new LanceError('CORRUPT_FILE', 'Leaf field has no physical data column');
        } else {
          const schemaFields = this.manifest.fields;
          const structAncestors = hasNullableStructAncestor(field, this.manifest.fields)
            ? structColumnPath(field, this.manifest.fields).slice(1)
            : [];
          if (dataFile.fileMinorVersion !== 0 &&
              structAncestors.some((ancestor) => ancestor.kind === 'parent' && ancestor.nullable)) {
            values = (async function* () {
              for await (const page of reader.streamPrimitiveColumnLevels(columnIndex, field.logicalType)) {
                for (let itemIndex = 0; itemIndex < page.items.length; itemIndex += 1) {
                  const item = page.items[itemIndex]!;
                  const parentNull = structAncestors.some((ancestor) =>
                    !structFieldIsValid(page, item, ancestor, field, schemaFields, itemIndex));
                  yield {
                    value: item.value === undefined ? null : item.value as LancePrimitiveValue,
                    parentNull,
                  };
                }
              }
            })();
          } else {
            values = (async function* () {
              for await (const value of reader.streamPrimitiveColumn(columnIndex, field.logicalType)) {
                yield { value, parentNull: false };
              }
            })();
          }
        }
        for await (const entry of values) {
          if (!deletedRows.has(rowOffset)) {
            yield entry.parentNull
              ? null
              : overlayValues.has(rowOffset) ? overlayValues.get(rowOffset)! as LancePrimitiveValue : entry.value;
          }
          rowOffset += 1n;
        }
        if (rowOffset !== fragment.physicalRows) {
          throw new LanceError('CORRUPT_FILE', 'Data file scan row count does not match its fragment');
        }
      } finally {
        await file.close?.();
      }
    }
  }

  private async *scanBlobFieldValues(
    field: LanceManifest['fields'][number],
    materialize: boolean,
    options: ScanPrimitiveColumnOptions,
  ): AsyncIterable<LanceScanValue> {
    validateBlobLogicalSchema(field, this.manifest.fields);
    const blobPath = repeatedLeafPath(field, this.manifest.fields);
    const nullableLayers = blobPath.nullableLayers;

    for (const fragment of this.manifest.fragments) {
      options.signal?.throwIfAborted();
      const deletedRows = await this.readDeletionVector(fragment, options.signal);
      for (const overlay of getLanceManifestFragmentOverlays(fragment)) {
        const overlayFieldIndex = overlay.dataFile.fieldIds.indexOf(field.id);
        if (overlayFieldIndex >= 0 &&
            getLanceManifestOverlayCoverage(overlay, overlayFieldIndex).cardinality > 0n) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'Blob data overlays are not supported');
        }
      }

      const dataFile = fragment.files.find((candidate) => candidate.fieldIds.includes(field.id));
      if (dataFile === undefined) {
        if (!field.nullable) {
          throw new LanceError('CORRUPT_FILE', 'A non-nullable Blob field has no data file');
        }
        for (let row = 0n; row < fragment.physicalRows; row += 1n) {
          if (!deletedRows.has(row)) yield null;
        }
        continue;
      }
      if (dataFile.fileMajorVersion !== 2 || dataFile.fileMinorVersion < 2) {
        throw new LanceError('UNSUPPORTED_VERSION', 'Blob v2 descriptors require Lance file version 2.2 or later');
      }
      const mappingIndex = dataFile.fieldIds.indexOf(field.id);
      const columnIndex = dataFile.columnIndices[mappingIndex];
      if (mappingIndex < 0 || columnIndex === undefined || columnIndex < 0) {
        throw new LanceError('CORRUPT_FILE', 'Blob field has no physical descriptor column');
      }

      const file = await this.openDataFile(dataFile);
      const payloadFiles = new Map<string, Promise<RandomAccessFile>>();
      const openPayload = (key: string, open: () => Promise<RandomAccessFile>): Promise<RandomAccessFile> => {
        let opened = payloadFiles.get(key);
        if (opened === undefined) {
          opened = open();
          payloadFiles.set(key, opened);
        }
        return opened;
      };
      try {
        const reader = await this.openDataFileReader(file, options.signal);
        if (reader.numRows !== fragment.physicalRows) {
          throw new LanceError('CORRUPT_FILE', 'Data file row count does not match its fragment');
        }
        const storedRoot = reader.schema.fields.find((candidate) => candidate.id === field.id);
        if (storedRoot === undefined || storedRoot.parentId !== field.parentId ||
            storedRoot.nullable !== field.nullable) {
          throw new LanceError('CORRUPT_FILE', 'Blob descriptor root does not match the manifest field');
        }
        const descriptorFields = blobDescriptorFields(storedRoot, reader.schema.fields);
        let rowOffset = 0n;
        if (blobPath.listFields.length > 0) {
          const materializeValue = async (value: LanceScanValue): Promise<LanceScanValue> => {
            if (value === null || value instanceof Uint8Array || typeof value !== 'object') return value;
            if (Array.isArray(value)) return Promise.all(value.map((child) => materializeValue(child)));
            const record = value as LanceScanStruct;
            if (Object.hasOwn(record, 'kind') && Object.hasOwn(record, 'position') &&
                Object.hasOwn(record, 'size') && Object.hasOwn(record, 'blob_id') &&
                Object.hasOwn(record, 'blob_uri')) {
              if (record.kind === null) return null;
              return this.readBlobPayload(record, dataFile, file, openPayload, options.signal);
            }
            const nested: Record<string, LanceScanValue> = {};
            for (const [name, child] of Object.entries(record)) {
              nested[name] = await materializeValue(child);
              }
            return nested;
          };
          for await (const page of reader.streamPackedStructColumnLevels(
            columnIndex,
            descriptorFields,
            nullableLayers.some(Boolean),
            nullableLayers,
            blobPath.structuralLayers,
          )) {
            const rows = page.sparseStructure !== undefined
              ? decodeInterleavedSparseLeafPage(page, blobPath)
              : blobPath.interleaved
                ? decodeInterleavedLeafPage(page, blobPath)
                : decodeListPage(page, blobPath.listFields, field, {
                ...(blobPath.listFields.some((candidate) => candidate.logicalType === 'map')
                  ? { mapEntriesStruct: true }
                  : {}),
                structFields: blobPath.structFields,
                outerStructFields: blobPath.outerStructFields,
              });
            if (BigInt(rows.length) !== page.numRows || rowOffset + page.numRows > fragment.physicalRows) {
              throw new LanceError('CORRUPT_FILE', 'Blob List descriptor page does not match its fragment rows');
            }
            for (let rowIndex = 0; rowIndex < rows.length; rowIndex += 1) {
              if (!deletedRows.has(rowOffset)) {
                const rowValue = rows[rowIndex]!;
                yield materialize ? await materializeValue(rowValue) : rowValue;
              }
              rowOffset += 1n;
            }
          }
        } else {
          for await (const descriptorValue of reader.streamPackedStructColumn(
            columnIndex,
            descriptorFields,
            nullableLayers.some(Boolean),
            nullableLayers,
          )) {
            if (rowOffset >= fragment.physicalRows) {
              throw new LanceError('CORRUPT_FILE', 'Blob descriptor scan has more rows than its fragment');
            }
            if (!deletedRows.has(rowOffset)) {
              if (descriptorValue === null) {
                if (!field.nullable && !nullableLayers.slice(1).some(Boolean)) {
                  throw new LanceError('CORRUPT_FILE', 'Non-nullable Blob field contains a null descriptor');
                }
                yield null;
              } else {
                const descriptor = descriptorValue as unknown as LanceScanStruct;
                if (descriptor.kind === null) {
                  if (!field.nullable) {
                    throw new LanceError('CORRUPT_FILE', 'Non-nullable Blob field contains a null kind');
                  }
                  yield materialize ? null : descriptor;
                } else if (materialize) {
                  yield await this.readBlobPayload(
                    descriptor,
                    dataFile,
                    file,
                    openPayload,
                    options.signal,
                  );
                } else {
                  yield descriptor;
                }
              }
            }
            rowOffset += 1n;
          }
        }
        if (rowOffset !== fragment.physicalRows) {
          throw new LanceError('CORRUPT_FILE', 'Blob descriptor scan row count does not match its fragment');
        }
      } finally {
        await Promise.allSettled([
          (async () => file.close?.())(),
          ...[...payloadFiles.values()].map(async (pending) => {
            const payloadFile = await pending;
            await payloadFile.close?.();
          }),
        ]);
      }
    }
  }

  /** Streams the stored five-field descriptors for a Blob v2 field. */
  async *scanBlobDescriptors(
    fieldId: number,
    options: ScanPrimitiveColumnOptions = {},
  ): AsyncIterable<LanceScanValue> {
    const field = this.manifest.fields.find((candidate) => candidate.id === fieldId);
    if (field === undefined) {
      throw new LanceError('INVALID_ARGUMENT', `Lance dataset has no field id ${fieldId}`);
    }
    if (!isBlobField(field)) {
      throw new LanceError('INVALID_ARGUMENT', `Field ${field.name} is not a Blob v2 field`);
    }
    yield* this.scanBlobFieldValues(field, false, options);
  }

  /** Reads the payload bytes for a Blob v2 field, returning null for null blobs. */
  async *scanBlobColumn(
    fieldId: number,
    options: ScanPrimitiveColumnOptions = {},
  ): AsyncIterable<LanceScanValue> {
    const field = this.manifest.fields.find((candidate) => candidate.id === fieldId);
    if (field === undefined) {
      throw new LanceError('INVALID_ARGUMENT', `Lance dataset has no field id ${fieldId}`);
    }
    if (!isBlobField(field)) {
      throw new LanceError('INVALID_ARGUMENT', `Field ${field.name} is not a Blob v2 field`);
    }
    yield* this.scanBlobFieldValues(field, true, options);
  }

  /** @internal */
  async *scanFixedSizeListColumn(
    fieldId: number,
    options: ScanPrimitiveColumnOptions,
    fragments: readonly LanceManifestFragment[] = this.manifest.fragments,
  ): AsyncIterable<LanceScanValue> {
    const field = this.manifest.fields.find((candidate) => candidate.id === fieldId);
    if (field === undefined || field.kind !== 'leaf') {
      throw new LanceError('INVALID_ARGUMENT', `Lance dataset has no FixedSizeList field id ${fieldId}`);
    }
    if (fixedSizeListType(field.logicalType) === undefined) {
      throw new LanceError('INVALID_ARGUMENT', `Lance field ${fieldId} is not a FixedSizeList`);
    }
    for (const fragment of fragments) {
      options.signal?.throwIfAborted();
      const deletedRows = await this.readDeletionVector(fragment, options.signal);
      const overlayValues = await this.readOverlayValues(fragment, field, options.signal);
      let rowOffset = 0n;
      for await (const page of this.readFixedSizeListPages(field, fragment, options.signal)) {
        for (let row = 0; row < page.length; row += 1, rowOffset += 1n) {
          if (deletedRows.has(rowOffset)) continue;
          if (overlayValues.has(rowOffset)) yield overlayValues.get(rowOffset)!;
          else yield page instanceof DenseFloatPage ? page.row(row) : page[row]!;
        }
      }
    }
  }

  /** Physical rows, before applying deletions and overlays. */
  private async *readFixedSizeListPages(
    field: LanceManifest['fields'][number],
    fragment: LanceManifestFragment,
    signal?: AbortSignal,
  ): AsyncIterable<DenseFloatPage | readonly LanceScanValue[]> {
    const dataFile = dataFileForField(fragment, field, this.manifest.fields);
    if (dataFile === undefined) {
      for (let remaining = fragment.physicalRows; remaining > 0n; remaining -= 1024n) {
        yield new Array<null>(Number(remaining > 1024n ? 1024n : remaining)).fill(null);
      }
      return;
    }
    if (dataFile.fileMajorVersion === 0) {
      const file = await this.openDataFile(dataFile);
      try {
        const reader = await LanceV1FileReader.open(
          file,
          this.manifest.fields,
          dataFile.fieldIds,
          signal === undefined ? {} : { signal },
        );
        if (reader.numRows !== fragment.physicalRows) {
          throw new LanceError('CORRUPT_FILE', 'Data file row count does not match its fragment');
        }
        let rowOffset = 0n;
        for await (const value of reader.streamFixedSizeListColumn(field.id)) {
          if (value === null && !field.nullable) {
            throw new LanceError('CORRUPT_FILE', 'Non-nullable legacy FixedSizeList contains a null row');
          }
          yield [value];
          rowOffset += 1n;
        }
        if (rowOffset !== fragment.physicalRows) {
          throw new LanceError('CORRUPT_FILE', 'Legacy FixedSizeList scan row count does not match its fragment');
        }
      } finally {
        await file.close?.();
      }
      return;
    }
    const columnIndex = fieldColumnIndex(dataFile, field, this.manifest.fields);
    if (columnIndex === undefined || columnIndex < -1) {
      throw new LanceError('CORRUPT_FILE', 'FixedSizeList field has an invalid field-to-column mapping');
    }
    const packedPath = columnIndex === -1 ? packedStructFieldPath(field, this.manifest.fields) : undefined;
    if (columnIndex === -1 && packedPath === undefined) {
      throw new LanceError('CORRUPT_FILE', 'FixedSizeList field has no packed or direct data column');
    }
    const file = await this.openDataFile(dataFile);
    try {
      const reader = await this.openDataFileReader(file, signal);
      if (reader.numRows !== fragment.physicalRows) {
        throw new LanceError('CORRUPT_FILE', 'Data file row count does not match its fragment');
      }
      let rowOffset = 0n;
      if (packedPath !== undefined) {
        const packedRoot = packedPath[0]!;
        if (dataFile.fileMajorVersion !== 2 || dataFile.fileMinorVersion > 3 ||
            (dataFile.fileMinorVersion > 0 && dataFile.fileMinorVersion < 2)) {
          throw new LanceError('UNSUPPORTED_VERSION', 'Packed FixedSizeList children require Lance 2.0 or 2.2 through 2.3');
        }
        if (!isPackedStructRootField(packedRoot) ||
            !isPackedStructChild(packedRoot, this.manifest.fields, dataFile.fileMinorVersion)) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'Packed Struct does not support this FixedSizeList child');
        }
        const rootIndex = dataFile.fieldIds.indexOf(packedRoot.id);
        const rootColumn = rootIndex < 0 ? undefined : dataFile.columnIndices[rootIndex];
        const packedFields = packedStructSchemaFields(packedRoot, this.manifest.fields);
        if (rootColumn === undefined || rootColumn < 0 ||
            !packedStructMappingsMatch(dataFile, packedFields, rootColumn)) {
          throw new LanceError('CORRUPT_FILE', 'Packed FixedSizeList field has no encoded Struct root');
        }
        const storedFields = new Map(reader.schema.fields.map((candidate) => [candidate.id, candidate]));
        for (const expected of packedFields) {
          const stored = storedFields.get(expected.id);
          if (stored === undefined || stored.kind !== expected.kind ||
              stored.parentId !== expected.parentId || stored.logicalType !== expected.logicalType ||
              stored.nullable !== expected.nullable ||
              !fixedSizeListItemNullabilityMatches(expected, stored)) {
            throw new LanceError('CORRUPT_FILE', 'Packed Struct schema or field mapping does not match its manifest');
          }
        }
        for await (const packedValue of reader.streamPackedStructColumn(
          rootColumn,
          packedStructReaderFields(packedRoot, this.manifest.fields),
          packedRoot.nullable,
        )) {
          if (rowOffset >= fragment.physicalRows) {
            throw new LanceError('CORRUPT_FILE', 'Packed FixedSizeList scan has more rows than its fragment');
          }
          let value: LanceScanValue = packedValue;
          for (const pathField of packedPath.slice(1)) {
            if (value === null) break;
            if (typeof value !== 'object' || Array.isArray(value) || value instanceof Uint8Array) {
              throw new LanceError('CORRUPT_FILE', 'Packed FixedSizeList path has a non-Struct intermediate value');
            }
            const childValue: LanceScanValue | undefined = (value as LanceScanStruct)[pathField.name];
            if (childValue === undefined) {
              throw new LanceError('CORRUPT_FILE', `Packed Struct has no value for field ${pathField.name}`);
            }
            value = childValue;
          }
          if (value === null && !field.nullable &&
              !hasNullableStructAncestor(field, this.manifest.fields)) {
            throw new LanceError('CORRUPT_FILE', 'Non-nullable FixedSizeList contains a null row');
          }
          yield [value];
          rowOffset += 1n;
        }
      } else {
        const stored = reader.schema.fields.find((candidate) => candidate.id === field.id);
        if (stored === undefined || stored.kind !== field.kind ||
            stored.parentId !== field.parentId || stored.logicalType !== field.logicalType ||
            stored.nullable !== field.nullable || !fixedSizeListItemNullabilityMatches(field, stored)) {
          throw new LanceError('CORRUPT_FILE', 'Data file schema does not match its manifest FixedSizeList field');
        }
        const column = await reader.readColumn(columnIndex);
        const outerValidityLayerCount = nullableStructAncestorCount(field, this.manifest.fields);
        for (const [pageIndex, page] of column.pages.entries()) {
          signal?.throwIfAborted();
          const values = await readFixedSizeListPage(reader, columnIndex, pageIndex, page, field.logicalType, {
            outerValidityLayerCount,
          });
          if (!(values instanceof DenseFloatPage) && !field.nullable &&
              !hasNullableStructAncestor(field, this.manifest.fields) && values.includes(null)) {
            throw new LanceError('CORRUPT_FILE', 'Non-nullable FixedSizeList contains a null row');
          }
          rowOffset += BigInt(values.length);
          if (rowOffset > fragment.physicalRows) {
            throw new LanceError('CORRUPT_FILE', 'FixedSizeList scan has more rows than its fragment');
          }
          yield values;
        }
      }
      if (rowOffset !== fragment.physicalRows) {
        throw new LanceError('CORRUPT_FILE', 'FixedSizeList scan row count does not match its fragment');
      }
    } finally {
      await file.close?.();
    }
  }

  private async validateStructFieldLayout(
    field: LanceManifest['fields'][number],
    signal?: AbortSignal,
  ): Promise<void> {
    if (structFieldNeedsValidity(field, this.manifest.fields)) {
      const children = structChildFields(field, this.manifest.fields);
      if (children.length === 0) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Struct scans require at least one primitive leaf');
      }
      structLeafFields(field, this.manifest.fields);
    }
    for (const fragment of this.manifest.fragments) {
      signal?.throwIfAborted();
      this.assertNoStructOverlays(fragment, field);
      const dataFile = dataFileForField(fragment, field, this.manifest.fields);
      if (dataFile === undefined) continue;
      if (dataFile.fileMajorVersion === 0) {
        const file = await this.openDataFile(dataFile);
        try {
          const reader = await LanceV1FileReader.open(
            file,
            this.manifest.fields,
            dataFile.fieldIds,
            signal === undefined ? {} : { signal },
          );
          if (reader.numRows !== fragment.physicalRows) {
            throw new LanceError('CORRUPT_FILE', 'Data file row count does not match its fragment');
          }
        } finally {
          await file.close?.();
        }
        continue;
      }
      const columnIndex = nonLeafColumnIndex(dataFile, field.id);
      if (columnIndex === undefined) {
        throw new LanceError('CORRUPT_FILE', 'Struct field has no field-to-column mapping');
      }
      if (dataFile.fileMajorVersion === 2 && dataFile.fileMinorVersion === 0) {
        if (columnIndex < 0) {
          throw new LanceError('CORRUPT_FILE', 'Lance 2.0 Struct field has no physical marker column');
        }
        if (isPackedStructRootField(field)) {
          const children = structChildFields(field, this.manifest.fields);
          const packedFields = packedStructSchemaFields(field, this.manifest.fields);
          if (children.length === 0 ||
              !isPackedStructChild(field, this.manifest.fields, dataFile.fileMinorVersion) ||
              !packedStructMappingsMatch(dataFile, packedFields, columnIndex)) {
            throw new LanceError(
              'UNSUPPORTED_FEATURE',
              'Packed Struct scans require a root Struct with supported descendants',
            );
          }
          const file = await this.openDataFile(dataFile);
          try {
            const reader = await this.openDataFileReader(file, signal);
            if (reader.numRows !== fragment.physicalRows) {
              throw new LanceError('CORRUPT_FILE', 'Data file row count does not match its fragment');
            }
            const storedFields = new Map(reader.schema.fields.map((candidate) => [candidate.id, candidate]));
            for (const expected of packedFields) {
              const stored = storedFields.get(expected.id);
              if (stored === undefined || stored.kind !== expected.kind ||
                  stored.parentId !== expected.parentId || stored.logicalType !== expected.logicalType ||
                  stored.nullable !== expected.nullable) {
                throw new LanceError('CORRUPT_FILE', 'Packed Struct file schema does not match its manifest fields');
              }
            }
            let decodedRows = 0n;
            for await (const _value of reader.streamPackedStructColumn(
              columnIndex,
              packedStructReaderFields(field, this.manifest.fields),
              field.nullable,
            )) {
              decodedRows += 1n;
            }
            if (decodedRows !== fragment.physicalRows) {
              throw new LanceError('CORRUPT_FILE', 'Packed Struct row count does not match its fragment');
            }
          } finally {
            await file.close?.();
          }
          continue;
        }
        const file = await this.openDataFile(dataFile);
        try {
          const reader = await this.openDataFileReader(file, signal);
          if (reader.numRows !== fragment.physicalRows) {
            throw new LanceError('CORRUPT_FILE', 'Data file row count does not match its fragment');
          }
          const stored = reader.schema.fields.find((candidate) => candidate.id === field.id);
          if (stored === undefined || stored.kind !== field.kind ||
            stored.parentId !== field.parentId || stored.logicalType !== field.logicalType ||
            stored.nullable !== field.nullable) {
            throw new LanceError('CORRUPT_FILE', 'Data file schema does not match its manifest Struct field');
          }
          await validateLegacySimpleStructColumn(reader, columnIndex, fragment.physicalRows);
        } finally {
          await file.close?.();
        }
        continue;
      }
      if (dataFile.fileMajorVersion !== 2 || dataFile.fileMinorVersion < 1) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Struct scans require Lance 2.0 or later');
      }
      if (columnIndex < -1) {
        throw new LanceError('CORRUPT_FILE', 'Struct field has an invalid physical column mapping');
      }
      if (columnIndex >= 0) {
        const children = structChildFields(field, this.manifest.fields);
        const packedFields = packedStructSchemaFields(field, this.manifest.fields);
        if (!isPackedStructRootField(field) || children.length === 0 ||
            !isPackedStructChild(field, this.manifest.fields, dataFile.fileMinorVersion) ||
            !packedStructMappingsMatch(dataFile, packedFields, columnIndex)) {
          throw new LanceError(
            'UNSUPPORTED_FEATURE',
            'Packed Struct scans require a root Struct with supported descendants',
          );
        }
        const file = await this.openDataFile(dataFile);
        try {
          const reader = await this.openDataFileReader(file, signal);
          if (reader.numRows !== fragment.physicalRows) {
            throw new LanceError('CORRUPT_FILE', 'Data file row count does not match its fragment');
          }
          const storedFields = new Map(reader.schema.fields.map((candidate) => [candidate.id, candidate]));
          for (const expected of packedFields) {
            const stored = storedFields.get(expected.id);
            if (stored === undefined || stored.kind !== expected.kind ||
              stored.parentId !== expected.parentId || stored.logicalType !== expected.logicalType ||
              stored.nullable !== expected.nullable) {
              throw new LanceError('CORRUPT_FILE', 'Packed Struct file schema does not match its manifest fields');
            }
          }
        } finally {
          await file.close?.();
        }
        continue;
      }
    }
  }

  private async *scanStructParentValidity(
    field: LanceManifest['fields'][number],
    leaf: LanceManifest['fields'][number],
    options: ScanPrimitiveColumnOptions,
  ): AsyncIterable<boolean> {
    for (const fragment of this.manifest.fragments) {
      options.signal?.throwIfAborted();
      // A newly added child may be absent from an older fragment. Its siblings
      // can still carry the validity of the enclosing Struct.
      const source = dataFileForField(fragment, leaf, this.manifest.fields) !== undefined
        ? leaf
        : structLeafFields(field, this.manifest.fields).find((candidate) =>
          dataFileForField(fragment, candidate, this.manifest.fields) !== undefined) ?? leaf;
      yield* this.scanStructParentValidityForFragment(field, source, fragment, options);
    }
  }

  private async *scanStructParentValidityForFragment(
    field: LanceManifest['fields'][number],
    leaf: LanceManifest['fields'][number],
    fragment: LanceManifestFragment,
    options: ScanPrimitiveColumnOptions,
  ): AsyncIterable<boolean> {
    let blobField: LanceManifest['fields'][number] | undefined = isBlobField(leaf) ? leaf : undefined;
    let ancestorId = leaf.parentId;
    while (blobField === undefined && ancestorId !== -1) {
      const ancestor = this.manifest.fields.find((candidate) => candidate.id === ancestorId);
      if (ancestor === undefined) break;
      if (isBlobField(ancestor)) {
        blobField = ancestor;
        break;
      }
      ancestorId = ancestor.parentId;
    }
    if (blobField !== undefined) {
      const repeatedPath = hasRepeatedAncestor(blobField, this.manifest.fields)
        ? repeatedLeafPath(blobField, this.manifest.fields)
        : undefined;
      if (repeatedPath !== undefined && !repeatedPath.outerStructFields.some((ancestor) => ancestor.id === field.id)) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Blob validity requires an outer Struct ancestor');
      }
      const blobPath: LanceManifest['fields'][number][] = [blobField];
      let blobParentId = repeatedPath === undefined ? blobField.parentId : -1;
      while (blobParentId !== -1) {
        const parent = this.manifest.fields.find((candidate) => candidate.id === blobParentId);
        if (parent === undefined) {
          throw new LanceError('CORRUPT_FILE', 'Blob field references a missing Struct ancestor');
        }
        if (parent.kind !== 'parent' || parent.logicalType !== 'struct') {
          throw new LanceError('UNSUPPORTED_FEATURE', 'Blob validity cannot pass through repeated parents');
        }
        blobPath.push(parent);
        blobParentId = parent.parentId;
      }
      const fieldLayer = blobPath.findIndex((candidate) => candidate.id === field.id);
      if (repeatedPath === undefined && fieldLayer < 1) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Blob validity requires a Struct ancestor path');
      }
      const nullableLayers = repeatedPath?.nullableLayers ?? blobPath.map((candidate) => candidate.nullable);
      options.signal?.throwIfAborted();
      const deletedRows = await this.readDeletionVector(fragment, options.signal);
      const dataFile = fragment.files.find((candidate) => candidate.fieldIds.includes(blobField!.id));
      if (dataFile === undefined) {
        for (let row = 0n; row < fragment.physicalRows; row += 1n) {
          if (!deletedRows.has(row)) yield false;
        }
        return;
      }
      const mappingIndex = dataFile.fieldIds.indexOf(blobField.id);
      const columnIndex = dataFile.columnIndices[mappingIndex];
      if (mappingIndex < 0 || columnIndex === undefined || columnIndex < 0) {
        throw new LanceError('CORRUPT_FILE', 'Blob validity has no physical descriptor column');
      }
      const file = await this.openDataFile(dataFile);
      try {
        const reader = await this.openDataFileReader(file, options.signal);
        if (reader.numRows !== fragment.physicalRows) {
          throw new LanceError('CORRUPT_FILE', 'Data file row count does not match its fragment');
        }
        const storedRoot = reader.schema.fields.find((candidate) => candidate.id === blobField!.id);
        if (storedRoot === undefined || storedRoot.parentId !== blobField.parentId ||
            storedRoot.nullable !== blobField.nullable) {
          throw new LanceError('CORRUPT_FILE', 'Blob validity descriptor does not match the manifest field');
        }
        const descriptorFields = blobDescriptorFields(storedRoot, reader.schema.fields);
        let rowOffset = 0n;
        for await (const page of reader.streamPackedStructColumnLevels(
          columnIndex,
          descriptorFields,
          nullableLayers.some(Boolean),
          nullableLayers,
          repeatedPath?.structuralLayers,
        )) {
          if (repeatedPath !== undefined) {
            if (page.numRows > BigInt(Number.MAX_SAFE_INTEGER)) {
              throw new LanceError('UNSUPPORTED_FEATURE', 'Blob validity page exceeds the supported row count');
            }
            const rowCount = Number(page.numRows);
            const validities = page.sparseStructure !== undefined || repeatedPath.interleaved
              ? decodeInterleavedLeafOuterStructValidities(page, repeatedPath, rowCount)
              : decodeListPageWithOuterStructValidities(page, repeatedPath.listFields, {
                structFields: repeatedPath.structFields,
                outerStructFields: repeatedPath.outerStructFields,
              }, rowCount);
            const fieldValidities = validities.get(field.id);
            if (fieldValidities === undefined || fieldValidities.length !== rowCount) {
              throw new LanceError('CORRUPT_FILE', 'Blob pages do not cover nullable Struct validity rows');
            }
            for (const valid of fieldValidities) {
              if (!deletedRows.has(rowOffset)) yield valid;
              rowOffset += 1n;
            }
            continue;
          }
          if (page.numRows > BigInt(Number.MAX_SAFE_INTEGER) ||
              page.items.length !== Number(page.numRows) || page.layers.length !== blobPath.length) {
            throw new LanceError('CORRUPT_FILE', 'Blob validity page does not match its Struct path');
          }
          let maximumDefinitionBeforeField = 0;
          for (let layer = 0; layer < fieldLayer; layer += 1) {
            if (blobPath[layer]!.nullable) maximumDefinitionBeforeField += 1;
            if (page.layers[layer] !== (blobPath[layer]!.nullable ? 3 : 1)) {
              throw new LanceError('CORRUPT_FILE', 'Blob validity layers do not match their schema fields');
            }
          }
          for (let itemIndex = 0; itemIndex < page.items.length; itemIndex += 1) {
            const rowOffsetAtItem = rowOffset + BigInt(itemIndex);
            if (!deletedRows.has(rowOffsetAtItem)) {
              const item = page.items[itemIndex]!;
              if (item.definitionLevel > maximumDefinitionBeforeField) {
                yield false;
              } else {
                yield true;
              }
            }
          }
          if (page.layers.at(-1) !== (blobPath.at(-1)!.nullable ? 3 : 1)) {
            throw new LanceError('CORRUPT_FILE', 'Blob validity layers do not match their outer Struct field');
          }
          rowOffset += BigInt(page.items.length);
        }
        if (rowOffset !== fragment.physicalRows) {
          throw new LanceError('CORRUPT_FILE', 'Blob validity rows do not cover the fragment');
        }
      } finally {
        await file.close?.();
      }
      return;
    }
    if (leaf.kind !== 'leaf') {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Struct validity scans require a primitive leaf');
    }
    const mapField = mapAncestorField(leaf, this.manifest.fields);
    // A Map below a repeated field needs the complete path to recover outer Struct validity.
    const nestedMap = mapField !== undefined && hasRepeatedAncestor(mapField, this.manifest.fields);
    const mapPlan = mapField === undefined || nestedMap ? undefined : mapEntryFields(mapField, this.manifest.fields);
    const listPath = mapPlan === undefined && hasRepeatedAncestor(leaf, this.manifest.fields)
      ? repeatedLeafPath(leaf, this.manifest.fields)
      : undefined;
    if (mapPlan !== undefined && !mapPlan.outerStructFields.some((ancestor) => ancestor.id === field.id)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Map Struct validity requires an ancestor Struct field');
    }
    if (listPath !== undefined && !listPath.outerStructFields.some((ancestor) => ancestor.id === field.id)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Struct validity requires an outer Struct ancestor');
    }
    options.signal?.throwIfAborted();
    const deletedRows = await this.readDeletionVector(fragment, options.signal);
    const dataFile = dataFileForField(fragment, leaf, this.manifest.fields) ??
      dataFileForField(fragment, field, this.manifest.fields);
    if (dataFile === undefined) {
      for (let row = 0n; row < fragment.physicalRows; row += 1n) {
        if (!deletedRows.has(row)) yield false;
      }
      return;
    }
    if (dataFile.fileMajorVersion === 0) {
      const file = await this.openDataFile(dataFile);
      try {
        const reader = await LanceV1FileReader.open(
          file,
          this.manifest.fields,
          dataFile.fieldIds,
          options.signal === undefined ? {} : { signal: options.signal },
        );
        if (reader.numRows !== fragment.physicalRows) {
          throw new LanceError('CORRUPT_FILE', 'Data file row count does not match its fragment');
        }
        let rowOffset = 0n;
        while (rowOffset < fragment.physicalRows) {
          options.signal?.throwIfAborted();
          if (!deletedRows.has(rowOffset)) yield true;
          rowOffset += 1n;
        }
      } finally {
        await file.close?.();
      }
      return;
    }
    const markerFile = dataFileForField(fragment, field, this.manifest.fields);
    if (markerFile?.fileMajorVersion === 2 && markerFile.fileMinorVersion === 0 &&
        packedStructFieldPath(field, this.manifest.fields) === undefined) {
      const markerColumn = nonLeafColumnIndex(markerFile, field.id);
      if (markerColumn === undefined || markerColumn < 0) {
        throw new LanceError('CORRUPT_FILE', 'Lance 2.0 Struct field has no physical marker column');
      }
      const file = await this.openDataFile(markerFile);
      try {
        const reader = await this.openDataFileReader(file, options.signal);
        if (reader.numRows !== fragment.physicalRows) {
          throw new LanceError('CORRUPT_FILE', 'Data file row count does not match its fragment');
        }
        const stored = reader.schema.fields.find((candidate) => candidate.id === field.id);
        if (stored === undefined || stored.kind !== field.kind || stored.parentId !== field.parentId ||
            stored.logicalType !== field.logicalType || stored.nullable !== field.nullable) {
          throw new LanceError('CORRUPT_FILE', 'Data file schema does not match its manifest Struct field');
        }
        await validateLegacySimpleStructColumn(reader, markerColumn, fragment.physicalRows);
      } finally {
        await file.close?.();
      }
      // SimpleStruct pages in Lance 2.0 represent all-valid Structs.
      for (let row = 0n; row < fragment.physicalRows; row += 1n) {
        if (!deletedRows.has(row)) yield true;
      }
      return;
    }
    const parentColumn = nonLeafColumnIndex(dataFile, field.id);
    if (parentColumn === undefined || parentColumn < -1) {
      throw new LanceError('CORRUPT_FILE', 'Struct field has an invalid field-to-column mapping');
    }
    const packedPath = packedStructFieldPath(field, this.manifest.fields);
    if (packedPath !== undefined) {
      const packedRoot = packedPath[0]!;
      if (!isPackedStructRootField(packedRoot)) {
        throw new LanceError('CORRUPT_FILE', 'Packed Struct path does not start at its encoded root');
      }
      const packedRootIndex = dataFile.fieldIds.indexOf(packedRoot.id);
      const packedRootColumn = packedRootIndex < 0 ? undefined : dataFile.columnIndices[packedRootIndex];
      const packedFields = packedStructSchemaFields(packedRoot, this.manifest.fields);
      if (packedRootColumn === undefined || packedRootColumn < 0 ||
          !packedStructMappingsMatch(dataFile, packedFields, packedRootColumn)) {
        throw new LanceError('CORRUPT_FILE', 'Packed Struct validity has no encoded root column');
      }
      const file = await this.openDataFile(dataFile);
      try {
        const reader = await this.openDataFileReader(file, options.signal);
        if (reader.numRows !== fragment.physicalRows) {
          throw new LanceError('CORRUPT_FILE', 'Data file row count does not match its fragment');
        }
        const storedFields = new Map(reader.schema.fields.map((candidate) => [candidate.id, candidate]));
        for (const expected of packedFields) {
          const stored = storedFields.get(expected.id);
          if (stored === undefined || stored.kind !== expected.kind ||
              stored.parentId !== expected.parentId || stored.logicalType !== expected.logicalType ||
              stored.nullable !== expected.nullable) {
            throw new LanceError('CORRUPT_FILE', 'Packed Struct schema or field mapping does not match its manifest');
          }
        }
        let rowOffset = 0n;
        for await (const packed of reader.streamPackedStructColumn(
          packedRootColumn,
          packedStructReaderFields(packedRoot, this.manifest.fields),
          packedRoot.nullable,
        )) {
          let current: LanceScanValue = packed;
          for (const pathField of packedPath.slice(1)) {
            if (current === null) break;
            if (typeof current !== 'object' || Array.isArray(current) || current instanceof Uint8Array) {
              throw new LanceError('CORRUPT_FILE', 'Packed Struct validity path has a non-Struct value');
            }
            const next: LanceScanValue | undefined = (current as LanceScanStruct)[pathField.name];
            if (next === undefined) {
              throw new LanceError('CORRUPT_FILE', `Packed Struct has no value for field ${pathField.name}`);
            }
            current = next;
          }
          if (!deletedRows.has(rowOffset)) yield current !== null;
          rowOffset += 1n;
        }
        if (rowOffset !== fragment.physicalRows) {
          throw new LanceError('CORRUPT_FILE', 'Packed Struct validity rows do not cover the fragment');
        }
      } finally {
        await file.close?.();
      }
      return;
    }
    if (parentColumn >= 0) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Struct parent validity cannot read this physical column layout');
    }
    const childIndex = dataFile.fieldIds.indexOf(leaf.id);
    const childColumn = dataFile.columnIndices[childIndex];
    if (childIndex < 0 || childColumn === undefined || childColumn < 0) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Nullable Struct has no physical primitive child column');
    }
    const file = await this.openDataFile(dataFile);
    try {
      const reader = await this.openDataFileReader(file, options.signal);
      if (reader.numRows !== fragment.physicalRows) {
        throw new LanceError('CORRUPT_FILE', 'Data file row count does not match its fragment');
      }
      const storedFields = new Map(reader.schema.fields.map((candidate) => [candidate.id, candidate]));
      const storedParent = storedFields.get(field.id);
      const storedLeaf = storedFields.get(leaf.id);
      if (storedParent === undefined || storedParent.kind !== field.kind ||
        storedParent.parentId !== field.parentId || storedParent.logicalType !== field.logicalType ||
        storedParent.nullable !== field.nullable || storedLeaf === undefined ||
        storedLeaf.kind !== leaf.kind || storedLeaf.parentId !== leaf.parentId ||
        storedLeaf.logicalType !== leaf.logicalType || storedLeaf.nullable !== leaf.nullable) {
        throw new LanceError('CORRUPT_FILE', 'Data file schema does not match its nullable Struct fields');
      }
      let rowOffset = 0n;
      for await (const page of reader.streamPrimitiveColumnLevels(childColumn, leaf.logicalType)) {
        if (page.numRows > BigInt(Number.MAX_SAFE_INTEGER)) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'Struct child page exceeds the supported row count');
        }
        const pageRowCount = Number(page.numRows);
        if (listPath !== undefined) {
          const validities = listPath.interleaved
            ? decodeInterleavedLeafOuterStructValidities(page, listPath, pageRowCount)
            : decodeListPageWithOuterStructValidities(page, listPath.listFields, {
              structFields: listPath.structFields,
              outerStructFields: listPath.outerStructFields,
            }, pageRowCount);
          const fieldValidities = validities.get(field.id);
          if (fieldValidities === undefined || fieldValidities.length !== pageRowCount) {
            throw new LanceError('CORRUPT_FILE', 'List pages do not cover nullable Struct validity rows');
          }
          for (let itemIndex = 0; itemIndex < pageRowCount; itemIndex += 1) {
            if (!deletedRows.has(rowOffset)) yield fieldValidities[itemIndex]!;
            rowOffset += 1n;
          }
        } else if (mapPlan !== undefined && mapField !== undefined) {
          const validities = decodeListPageWithOuterStructValidities(
            page,
            [mapField],
            { mapEntriesStruct: true, outerStructFields: mapPlan.outerStructFields },
            pageRowCount,
          );
          const fieldValidities = validities.get(field.id);
          if (fieldValidities === undefined || fieldValidities.length !== pageRowCount) {
            throw new LanceError('CORRUPT_FILE', 'Map pages do not cover nullable Struct validity rows');
          }
          for (let itemIndex = 0; itemIndex < pageRowCount; itemIndex += 1) {
            if (!deletedRows.has(rowOffset)) yield fieldValidities[itemIndex]!;
            rowOffset += 1n;
          }
        } else {
          if (page.sparseStructure === undefined) {
            if (page.numRows !== BigInt(page.items.length)) {
              throw new LanceError('CORRUPT_FILE', 'Struct child levels do not match the page row count');
            }
          } else if (page.sparseStructure.outerDomainSize !== pageRowCount ||
              page.sparseStructure.terminalDomainSize !== page.items.length) {
            throw new LanceError('CORRUPT_FILE', 'Sparse Struct child domains do not match the page');
          }
          for (let itemIndex = 0; itemIndex < pageRowCount; itemIndex += 1) {
            const item = page.items[itemIndex];
            if (!deletedRows.has(rowOffset)) {
              yield structFieldIsValid(page, item, field, leaf, this.manifest.fields, itemIndex);
            }
            rowOffset += 1n;
          }
        }
      }
      if (rowOffset !== fragment.physicalRows) {
        throw new LanceError('CORRUPT_FILE', 'Struct child levels do not cover the fragment row count');
      }
    } finally {
      await file.close?.();
    }
  }

  private async *scanStructFieldValues(
    field: LanceManifest['fields'][number],
    options: ScanPrimitiveColumnOptions,
  ): AsyncIterable<LanceScanValue> {
    const children = structChildFields(field, this.manifest.fields);
    await this.validateStructFieldLayout(field, options.signal);
    if (children.length === 0) {
      for (const fragment of this.manifest.fragments) {
        options.signal?.throwIfAborted();
        const deletedRows = await this.readDeletionVector(fragment, options.signal);
        for (let row = 0n; row < fragment.physicalRows; row += 1n) {
          if (!deletedRows.has(row)) yield {};
        }
      }
      return;
    }

    const iterators = children.map((child) =>
      this.scanFieldValues(child, options)[Symbol.asyncIterator]());
    const parentValidities = structFieldNeedsValidity(field, this.manifest.fields)
      ? children.map((child) => {
        const leaf = child.kind === 'leaf'
          ? child
          : child.kind === 'repeated' && child.logicalType === 'map'
            ? mapKeyField(child, this.manifest.fields)
            : child.kind === 'repeated' && isListLogicalType(child.logicalType)
              ? listLeafPaths(child, this.manifest.fields).leaves[0]!.field
              : structLeafFields(child, this.manifest.fields)[0]!;
        return this.scanStructParentValidity(field, leaf, options)[Symbol.asyncIterator]();
      })
      : [];
    try {
      while (true) {
        options.signal?.throwIfAborted();
        const [next, parentValiditiesNext] = await Promise.all([
          Promise.all(iterators.map((iterator) => iterator.next())),
          Promise.all(parentValidities.map((iterator) => iterator.next())),
        ]);
        if (next.every((result) => result.done)) {
          if (parentValiditiesNext.some((result) => !result.done)) {
            throw new LanceError('CORRUPT_FILE', 'Struct parent validity has more rows than its children');
          }
          return;
        }
        if (next.some((result) => result.done)) {
          throw new LanceError('CORRUPT_FILE', 'Struct child columns have different row counts');
        }
        if (parentValiditiesNext.some((result) => result.done)) {
          throw new LanceError('CORRUPT_FILE', 'Struct parent validity has fewer rows than its children');
        }
        const parentValid = parentValiditiesNext[0]?.value;
        if (parentValiditiesNext.some((result) => result.value !== parentValid)) {
          throw new LanceError('CORRUPT_FILE', 'Struct child columns have different parent validity levels');
        }
        if (parentValid === false) {
          yield null;
          continue;
        }
        const value: Record<string, LanceScanValue> = {};
        for (let index = 0; index < children.length; index += 1) {
          const child = children[index]!;
          const childValue = next[index]!.value;
          if (child.kind === 'leaf' && fixedSizeListType(child.logicalType) !== undefined &&
              !child.nullable && childValue === null) {
            throw new LanceError('CORRUPT_FILE', 'Non-nullable FixedSizeList child is null in a valid Struct row');
          }
          value[child.name] = childValue;
        }
        yield value;
      }
    } finally {
      await Promise.all([
        ...iterators.map(async (iterator) => { await iterator.return?.(); }),
        ...parentValidities.map(async (iterator) => { await iterator.return?.(); }),
      ]);
    }
  }

  private async *scanLegacyListColumnFragment(
    fragment: LanceManifestFragment,
    rootField: LanceManifest['fields'][number],
    deletedRows: LanceDeletionVector,
    signal?: AbortSignal,
    checkReaderNumRows = true,
    overlayValues: ReadonlyMap<bigint, LanceScanValue> = new Map(),
  ): AsyncIterable<LanceScanValue> {
    const openedFiles = new Map<LanceManifestDataFile, {
      readonly file: RandomAccessFile;
      readonly reader: LanceFileReader;
    }>();
    const openReader = async (dataFile: LanceManifestDataFile): Promise<LanceFileReader> => {
      const opened = openedFiles.get(dataFile);
      if (opened !== undefined) return opened.reader;
      const file = await this.openDataFile(dataFile);
      try {
        const reader = await this.openDataFileReader(file, signal);
        if (checkReaderNumRows && reader.numRows !== fragment.physicalRows) {
          throw new LanceError('CORRUPT_FILE', 'Data file row count does not match its fragment');
        }
        openedFiles.set(dataFile, { file, reader });
        return reader;
      } catch (error) {
        await file.close?.();
        throw error;
      }
    };

    const buildCursor = async (
      field: LanceManifest['fields'][number],
      depth = 0,
    ): Promise<LegacyValueCursor> => {
      if (depth >= 64) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Legacy List nesting exceeds the supported depth');
      }
      const dataFile = fragment.files.find((candidate) => candidate.fieldIds.includes(field.id));
      if (dataFile === undefined) return new LegacyNullValueCursor();
      const mappingIndex = dataFile.fieldIds.indexOf(field.id);
      const columnIndex = dataFile.columnIndices[mappingIndex];
      if (mappingIndex < 0 || columnIndex === undefined || columnIndex < 0) {
        throw new LanceError('CORRUPT_FILE', `Field ${field.id} has no physical data column`);
      }
      const reader = await openReader(dataFile);
      const stored = reader.schema.fields.find((candidate) => candidate.id === field.id);
      if (stored === undefined || stored.kind !== field.kind ||
        stored.parentId !== field.parentId || stored.logicalType !== field.logicalType ||
        stored.nullable !== field.nullable || !fixedSizeListItemNullabilityMatches(field, stored)) {
        throw new LanceError('CORRUPT_FILE', 'Data file schema does not match its manifest list field');
      }
      if (field.kind === 'leaf') {
        return fixedSizeListType(field.logicalType) === undefined
          ? LegacyPrimitiveValueCursor.create(reader, columnIndex, field.logicalType)
          : LegacyFixedSizeListValueCursor.create(reader, columnIndex, field.logicalType);
      }
      if (field.kind === 'parent' && field.logicalType === 'struct') {
        if (reader.version.major !== 2 || reader.version.minor !== 0) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'Legacy List Struct markers require Lance 2.0 pages');
        }
        const children = [];
        for (const childField of structChildFields(field, this.manifest.fields)) {
          children.push({
            name: childField.name,
            cursor: await buildCursor(childField, depth + 1),
          });
        }
        return new LegacyStructValueCursor(reader, columnIndex, children);
      }
      if (field.kind !== 'repeated' ||
        !isListLogicalType(field.logicalType)) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Legacy List scans require primitive, Struct, or nested-list children');
      }
      if (reader.version.major !== 2 || reader.version.minor !== 0) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Legacy multi-column List offsets require Lance 2.0 pages');
      }
      const childField = listChildField(field, this.manifest.fields);
      const child = await buildCursor(childField, depth + 1);
      return LegacyListValueCursor.create(reader, columnIndex, field, child);
    };

    try {
      const cursor = await buildCursor(rootField);
      if (!(cursor instanceof LegacyListValueCursor)) {
        throw new LanceError('CORRUPT_FILE', 'Legacy List field has no offsets column');
      }
      if (cursor.totalRows !== fragment.physicalRows) {
        throw new LanceError('CORRUPT_FILE', 'Legacy List offsets do not cover the fragment row count');
      }
      let rowOffset = 0n;
      for (;;) {
        signal?.throwIfAborted();
        const rows = await cursor.readNextPage();
        if (rows === undefined) break;
        for (let rowIndex = 0; rowIndex < rows.length; rowIndex += 1) {
          const currentOffset = rowOffset + BigInt(rowIndex);
          if (!deletedRows.has(currentOffset)) {
            yield overlayValues.has(currentOffset) ? overlayValues.get(currentOffset)! : rows[rowIndex]!;
          }
        }
        rowOffset += BigInt(rows.length);
      }
      if (rowOffset !== fragment.physicalRows) {
        throw new LanceError('CORRUPT_FILE', 'Legacy List scan row count does not match its fragment');
      }
      await cursor.finish();
    } finally {
      await Promise.all([...openedFiles.values()].map(({ file }) => file.close?.()));
    }
  }

  private async *scanV1ListColumnFragment(
    fragment: LanceManifestFragment,
    rootField: LanceManifest['fields'][number],
    deletedRows: LanceDeletionVector,
    signal?: AbortSignal,
    overlayValues: ReadonlyMap<bigint, LanceScanValue> = new Map(),
  ): AsyncIterable<LanceScanValue> {
    const openedFiles = new Map<LanceManifestDataFile, {
      readonly file: RandomAccessFile;
      readonly reader: LanceV1FileReader;
    }>();
    const openReader = async (dataFile: LanceManifestDataFile): Promise<LanceV1FileReader> => {
      const opened = openedFiles.get(dataFile);
      if (opened !== undefined) return opened.reader;
      if (dataFile.fileMajorVersion !== 0) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Legacy List scans require V1 files for each field');
      }
      const file = await this.openDataFile(dataFile);
      try {
        const reader = await LanceV1FileReader.open(
          file,
          this.manifest.fields,
          dataFile.fieldIds,
          signal === undefined ? {} : { signal },
        );
        if (reader.numRows !== fragment.physicalRows) {
          throw new LanceError('CORRUPT_FILE', 'Data file row count does not match its fragment');
        }
        openedFiles.set(dataFile, { file, reader });
        return reader;
      } catch (error) {
        await file.close?.();
        throw error;
      }
    };

    const buildCursor = async (
      field: LanceManifest['fields'][number],
      isRoot = false,
    ): Promise<LegacyValueCursor> => {
      const dataFile = fragment.files.find((candidate) => candidate.fieldIds.includes(field.id));
      if (dataFile === undefined) return new LegacyNullValueCursor();
      const mappingIndex = dataFile.fieldIds.indexOf(field.id);
      if (mappingIndex < 0) {
        throw new LanceError('CORRUPT_FILE', `Legacy file has no mapping for field ${field.id}`);
      }
      const reader = await openReader(dataFile);
      if (field.kind === 'leaf') {
        return fixedSizeListType(field.logicalType) === undefined
          ? LegacyV1PrimitiveValueCursor.create(reader, field.id)
          : LegacyV1FixedSizeListValueCursor.create(reader, field.id);
      }
      if (field.kind === 'parent' && field.logicalType === 'struct') {
        const children = [];
        for (const childField of structChildFields(field, this.manifest.fields)) {
          children.push({ name: childField.name, cursor: await buildCursor(childField) });
        }
        return new LegacyV1StructValueCursor(children);
      }
      if (field.kind !== 'repeated' || !isListLogicalType(field.logicalType)) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Legacy List scans require primitive, Struct, or nested List children');
      }
      const childField = listChildField(field, this.manifest.fields);
      const child = await buildCursor(childField);
      return LegacyV1ListValueCursor.create(
        reader,
        field.id,
        child,
        isRoot ? reader.batchRowCounts : undefined,
      );
    };

    try {
      const cursor = await buildCursor(rootField, true);
      if (!(cursor instanceof LegacyV1ListValueCursor)) {
        throw new LanceError('CORRUPT_FILE', 'Legacy List field has no offsets column');
      }
      if (cursor.totalRows !== fragment.physicalRows) {
        throw new LanceError('CORRUPT_FILE', 'Legacy List offsets do not cover the fragment row count');
      }
      let rowOffset = 0n;
      for (;;) {
        signal?.throwIfAborted();
        const rows = await cursor.readNextPage();
        if (rows === undefined) break;
        for (let rowIndex = 0; rowIndex < rows.length; rowIndex += 1) {
          const currentOffset = rowOffset + BigInt(rowIndex);
          if (!deletedRows.has(currentOffset)) {
            yield overlayValues.has(currentOffset) ? overlayValues.get(currentOffset)! : rows[rowIndex]!;
          }
        }
        rowOffset += BigInt(rows.length);
      }
      if (rowOffset !== fragment.physicalRows) {
        throw new LanceError('CORRUPT_FILE', 'Legacy List scan row count does not match its fragment');
      }
      await cursor.finish();
    } finally {
      await Promise.all([...openedFiles.values()].map(({ file }) => file.close?.()));
    }
  }

  async *scanListColumn(
    fieldId: number,
    options: ScanPrimitiveColumnOptions = {},
  ): AsyncIterable<LanceScanValue> {
    const field = this.manifest.fields.find((candidate) => candidate.id === fieldId);
    if (field === undefined) {
      throw new LanceError('INVALID_ARGUMENT', `Lance dataset has no field id ${fieldId}`);
    }
    if (field.kind !== 'repeated') {
      throw new LanceError('UNSUPPORTED_FEATURE', 'List scans require a repeated field');
    }
    const { lists, leaves } = listLeafPaths(field, this.manifest.fields);
    const outerStructFields = structAncestorFields(field, this.manifest.fields, { allowNullableStructs: true });
    for (const fragment of this.manifest.fragments) {
      options.signal?.throwIfAborted();
      const deletedRows = await this.readDeletionVector(fragment, options.signal);
      const rootDataFile = dataFileForField(fragment, field, this.manifest.fields);
      if (leaves.some((path) => path.mapEntry !== undefined) && rootDataFile !== undefined &&
          (rootDataFile.fileMajorVersion !== 2 || rootDataFile.fileMinorVersion < 2)) {
        throw new LanceError('UNSUPPORTED_VERSION', 'List Map scans require Lance data files at version 2.2 or later');
      }
      const overlayValues = await this.readOverlayValues(fragment, field, options.signal);
      if (rootDataFile?.fileMajorVersion === 0) {
        yield* this.scanV1ListColumnFragment(
          fragment, field, deletedRows, options.signal, overlayValues,
        );
        continue;
      }
      if (rootDataFile?.fileMajorVersion === 2 && rootDataFile.fileMinorVersion === 0) {
        yield* this.scanLegacyListColumnFragment(
          fragment, field, deletedRows, options.signal, true, overlayValues,
        );
        continue;
      }
      const pathFiles = leaves.map((path) => ({
        path,
        dataFile: fragment.files.find((candidate) => candidate.fieldIds.includes(path.field.id)),
      }));
      const missing = missingListFields(lists, leaves, (leaf) =>
        pathFiles.some((entry) => entry.path.field.id === leaf.id && entry.dataFile !== undefined));
      const complete = evolvedValueCompletion(field, this.manifest.fields, missing);
      if (pathFiles.some(({ path, dataFile }) => path.mapEntry !== undefined && dataFile !== undefined &&
          (dataFile.fileMajorVersion !== 2 || dataFile.fileMinorVersion < 2))) {
        throw new LanceError('UNSUPPORTED_VERSION', 'List Map scans require Lance data files at version 2.2 or later');
      }
      if (pathFiles.every(({ dataFile }) => dataFile === undefined)) {
        for (let row = 0n; row < fragment.physicalRows; row += 1n) {
          if (!deletedRows.has(row)) {
            yield overlayValues.has(row) ? overlayValues.get(row)! : null;
          }
        }
        continue;
      }
      const openedFiles = new Map<LanceManifestDataFile, {
        readonly file: RandomAccessFile;
        readonly reader: LanceFileReader;
      }>();
      const openReader = async (dataFile: LanceManifestDataFile): Promise<LanceFileReader> => {
        const opened = openedFiles.get(dataFile);
        if (opened !== undefined) return opened.reader;
        const file = await this.openDataFile(dataFile);
        try {
          const reader = await this.openDataFileReader(file, options.signal);
          if (reader.numRows !== fragment.physicalRows) {
            throw new LanceError('CORRUPT_FILE', 'Data file row count does not match its fragment');
          }
          openedFiles.set(dataFile, { file, reader });
          return reader;
        } catch (error) {
          await file.close?.();
          throw error;
        }
      };
      try {
        const streams: AsyncIterable<LanceScanValue>[] = [];
        for (const { path, dataFile } of pathFiles) {
          if (dataFile === undefined) continue;
          const mappingIndex = dataFile.fieldIds.indexOf(path.field.id);
          const columnIndex = dataFile.columnIndices[mappingIndex];
          if (mappingIndex < 0 || columnIndex === undefined || columnIndex < 0) {
            throw new LanceError('CORRUPT_FILE', 'List child has no physical data column');
          }
          const reader = await openReader(dataFile);
          const storedFields = new Map(reader.schema.fields.map((candidate) => [candidate.id, candidate]));
          const expectedPath = [...outerStructFields].reverse().concat(listLeafSchemaPath(lists, path));
          const schemaMatches = expectedPath.every((expected, index) => {
            const stored = storedFields.get(expected.id);
            const expectedParent = index === 0 ? expected.parentId : expectedPath[index - 1]!.id;
            return stored?.kind === expected.kind && stored.logicalType === expected.logicalType &&
              stored.parentId === expectedParent && stored.nullable === expected.nullable;
          });
          if (!schemaMatches) {
            throw new LanceError('CORRUPT_FILE', 'Data file schema does not match its manifest List path');
          }
          const rows = streamDecodedListLeafRows(reader, columnIndex, lists, path, outerStructFields);
          streams.push(isBlobField(path.field)
            ? this.materializeBlobLeafRows(rows, dataFile, reader.file, options.signal)
            : rows);
        }
        let rowOffset = 0n;
        for await (const row of mergeDecodedListLeafRows(streams)) {
          if (!deletedRows.has(rowOffset)) {
            yield overlayValues.has(rowOffset) ? overlayValues.get(rowOffset)! : complete(row);
          }
          rowOffset += 1n;
        }
        if (rowOffset !== fragment.physicalRows) {
          throw new LanceError('CORRUPT_FILE', 'Data file list scan row count does not match its fragment');
        }
      } finally {
        await Promise.all([...openedFiles.values()].map(async ({ file }) => { await file.close?.(); }));
      }
    }
  }

  private async *scanRecursiveMapColumn(
    field: LanceManifest['fields'][number],
    plan: LanceRecursiveMapNode,
    outerStructFields: readonly LanceManifest['fields'][number][],
    options: ScanPrimitiveColumnOptions,
  ): AsyncIterable<LanceScanValue> {
    const expectedFields = [...new Map([
      ...recursiveMapSchemaFields(plan),
      ...outerStructFields,
    ].map((candidate) => [candidate.id, candidate])).values()];
    for (const fragment of this.manifest.fragments) {
      options.signal?.throwIfAborted();
      const deletedRows = await this.readDeletionVector(fragment, options.signal);
      for (const overlay of getLanceManifestFragmentOverlays(fragment)) {
        for (const expected of expectedFields) {
          const fieldIndex = overlay.dataFile.fieldIds.indexOf(expected.id);
          if (fieldIndex >= 0 && getLanceManifestOverlayCoverage(overlay, fieldIndex).cardinality > 0n) {
            throw new LanceError('UNSUPPORTED_FEATURE', 'Recursive Map scans require values to come from data files');
          }
        }
      }
      const dataFile = dataFileForField(fragment, field, this.manifest.fields);
      if (dataFile === undefined) {
        for (let row = 0n; row < fragment.physicalRows; row += 1n) {
          if (!deletedRows.has(row)) yield null;
        }
        continue;
      }
      if (dataFile.fileMajorVersion !== 2 || dataFile.fileMinorVersion < 2) {
        throw new LanceError('UNSUPPORTED_VERSION', 'Map fields require Lance data files at version 2.2 or later');
      }
      const nonLeafColumns = expectedFields
        .filter((candidate) => candidate.kind !== 'leaf')
        .map((candidate) => nonLeafColumnIndex(dataFile, candidate.id));
      if (nonLeafColumns.some((column) => column !== -1)) {
        throw new LanceError('CORRUPT_FILE', 'Recursive Map fields have invalid field-to-column mappings');
      }

      const file = await this.openDataFile(dataFile);
      try {
        const reader = await this.openDataFileReader(file, options.signal);
        if (reader.numRows !== fragment.physicalRows) {
          throw new LanceError('CORRUPT_FILE', 'Data file row count does not match its fragment');
        }
        const storedFields = new Map(reader.schema.fields.map((candidate) => [candidate.id, candidate]));
        const missing = missingMapValueFields(dataFile, storedFields, expectedFields, plan.value);
        const physicalPlan = missing.size === 0 ? plan : recursiveMapNode(
          field, this.manifest.fields.filter((candidate) => !missing.has(candidate.id)), [], true,
        );
        const physicalPaths = recursiveMapLeafPaths(physicalPlan);
        const complete = evolvedValueCompletion(field, this.manifest.fields, missing);
        const leafColumns = physicalPaths.map((path) => {
          const index = dataFile.fieldIds.indexOf(path.field.id);
          return index < 0 ? undefined : dataFile.columnIndices[index];
        });
        if (leafColumns.some((column) => column === undefined || column < 0) ||
            new Set(leafColumns).size !== leafColumns.length) {
          throw new LanceError('CORRUPT_FILE', 'Recursive Map fields have invalid field-to-column mappings');
        }

        const manifestFields = this.manifest.fields;
        const streamRows = (
          columnIndex: number,
          path: LanceRecursiveMapLeafPath,
        ) =>
          (async function* (): AsyncIterable<LanceScanValue> {
            for await (const page of reader.streamPrimitiveColumnLevels(columnIndex, path.field.logicalType)) {
              const rows = path.interleavedContainers === undefined
                ? decodeListPage(page, path.repeatedFields, path.field, {
                  mapEntriesStruct: true,
                  structFields: path.structFields,
                  ...(path.structFields.length === 0 ? {} : { decodeStructItems: true }),
                  outerStructFields,
                })
                : decodeInterleavedLeafPage(
                  page,
                  interleavedLeafPath(
                    path.field,
                    [...outerStructFields].reverse().concat(path.interleavedContainers),
                  ),
                );
              if (BigInt(rows.length) !== page.numRows) {
                throw new LanceError('CORRUPT_FILE', 'Recursive Map levels do not match the page row count');
              }
              yield* path.interleavedContainers === undefined
                ? rows
                : rows.map((row) => normalizeRecursiveMapNestedLeafRow(row, path, manifestFields));
            }
          })();
        const iterators = physicalPaths.map((path, index) =>
          streamRows(leafColumns[index]!, path)[Symbol.asyncIterator]());
        let rowOffset = 0n;
        try {
          while (true) {
            options.signal?.throwIfAborted();
            const next = await Promise.all(iterators.map((iterator) => iterator.next()));
            if (next.every((result) => result.done)) break;
            if (next.some((result) => result.done)) {
              throw new LanceError('CORRUPT_FILE', 'Recursive Map leaf columns have different row counts');
            }
            const leafValues = new Map<number, LanceScanValue>();
            for (let index = 0; index < physicalPaths.length; index += 1) {
              leafValues.set(physicalPaths[index]!.field.id, next[index]!.value!);
            }
            const value = complete(assembleRecursiveMapValue(physicalPlan, [], leafValues));
            if (!deletedRows.has(rowOffset)) yield value;
            rowOffset += 1n;
          }
          if (rowOffset !== fragment.physicalRows) {
            throw new LanceError('CORRUPT_FILE', 'Recursive Map scan row count does not match its fragment');
          }
        } finally {
          await Promise.all(iterators.map(async (iterator) => { await iterator.return?.(); }));
        }
      } finally {
        await file.close?.();
      }
    }
  }

  async *scanMapColumn(
    fieldId: number,
    options: ScanPrimitiveColumnOptions = {},
  ): AsyncIterable<LanceScanValue> {
    const field = this.manifest.fields.find((candidate) => candidate.id === fieldId);
    if (field === undefined || field.kind !== 'repeated' || field.logicalType !== 'map') {
      throw new LanceError('INVALID_ARGUMENT', `Lance dataset has no Map field id ${fieldId}`);
    }
    const mapFields = mapEntryFields(field, this.manifest.fields);
    const {
      entries,
      key,
      value,
      valueListFields,
      outerStructFields,
      valueLeaf,
      valueStructLeaves,
      valueStructNestedLeaves,
      valueListStructLeaves,
    } = mapFields;
    const recursiveMap = mapFields.recursiveMapPlan;
    if (recursiveMap !== undefined) {
      yield* this.scanRecursiveMapColumn(field, recursiveMap, outerStructFields, options);
      return;
    }
    const structValue = valueStructLeaves !== undefined;
    const nestedStructValue = valueStructNestedLeaves !== undefined;
    const listStructValue = valueListStructLeaves !== undefined;
    const valueLeafFields = [
      ...(valueStructLeaves?.map((path) => path.field) ?? []),
      ...(valueStructNestedLeaves?.map((path) => path.field) ?? []),
      ...(valueListStructLeaves?.map((path) => path.field) ?? []),
      ...(valueStructLeaves === undefined && valueStructNestedLeaves === undefined &&
        valueListStructLeaves === undefined ? [valueLeaf!] : []),
    ];
    const valueStructParents = [
      ...(structValue ? valueStructLeaves.flatMap((path) => path.ancestors) : []),
      ...(nestedStructValue ? valueStructNestedLeaves.flatMap((path) => path.containers
        .filter((container) => container.kind === 'parent')) : []),
      ...(listStructValue ? valueListStructLeaves.flatMap((path) => path.structFields) : []),
    ];
    const expectedFields = [...new Map([
      field,
      entries,
      key,
      value,
      ...valueListFields,
      ...(valueStructNestedLeaves?.flatMap((path) => [...path.containers, path.field]) ?? []),
      ...(valueListStructLeaves?.flatMap((path) => [...path.structFields, path.field]) ?? []),
      ...valueStructParents,
      ...valueLeafFields,
      ...outerStructFields,
    ].map((candidate) => [candidate.id, candidate])).values()];

    for (const fragment of this.manifest.fragments) {
      options.signal?.throwIfAborted();
      const deletedRows = await this.readDeletionVector(fragment, options.signal);
      const pathIds = expectedFields.map((candidate) => candidate.id);
      for (const overlay of getLanceManifestFragmentOverlays(fragment)) {
        for (const pathId of pathIds) {
          const fieldIndex = overlay.dataFile.fieldIds.indexOf(pathId);
          if (fieldIndex >= 0 && getLanceManifestOverlayCoverage(overlay, fieldIndex).cardinality > 0n) {
            throw new LanceError('UNSUPPORTED_FEATURE', 'Map scans require Map values to come from data files');
          }
        }
      }
      const dataFile = dataFileForField(fragment, field, this.manifest.fields);
      if (dataFile === undefined) {
        for (let row = 0n; row < fragment.physicalRows; row += 1n) {
          if (!deletedRows.has(row)) yield null;
        }
        continue;
      }
      if (dataFile.fileMajorVersion !== 2 || dataFile.fileMinorVersion < 2) {
        throw new LanceError('UNSUPPORTED_VERSION', 'Map fields require Lance data files at version 2.2 or later');
      }
      const keyIndex = dataFile.fieldIds.indexOf(key.id);
      const mapColumn = nonLeafColumnIndex(dataFile, field.id);
      const entriesColumn = nonLeafColumnIndex(dataFile, entries.id);
      const keyColumn = dataFile.columnIndices[keyIndex];
      const nestedListColumns = valueListFields.map((list) => nonLeafColumnIndex(dataFile, list.id));
      const nonLeafColumns = [field, entries, ...valueListFields, ...valueStructParents, ...outerStructFields]
        .map((candidate) => nonLeafColumnIndex(dataFile, candidate.id));
      if (keyIndex < 0 ||
          mapColumn !== -1 || entriesColumn !== -1 || keyColumn === undefined || keyColumn < 0 ||
          nonLeafColumns.some((column) => column !== -1) ||
          nestedListColumns.some((column) => column !== -1)) {
        throw new LanceError('CORRUPT_FILE', 'Map fields have invalid field-to-column mappings');
      }

      const file = await this.openDataFile(dataFile);
      try {
        const reader = await this.openDataFileReader(file, options.signal);
        if (reader.numRows !== fragment.physicalRows) {
          throw new LanceError('CORRUPT_FILE', 'Data file row count does not match its fragment');
        }
        const storedFields = new Map(reader.schema.fields.map((candidate) => [candidate.id, candidate]));
        const missing = missingMapValueFields(dataFile, storedFields, expectedFields, value);
        const complete = evolvedValueCompletion(value, this.manifest.fields, missing);
        const activeStructLeaves = valueStructLeaves?.filter((path) => !missing.has(path.field.id));
        const activeNestedLeaves = valueStructNestedLeaves?.filter((path) => !missing.has(path.field.id));
        const activeListLeaves = valueListStructLeaves?.filter((path) => !missing.has(path.field.id));
        const presentLeaves = valueLeafFields.filter((leaf) => !missing.has(leaf.id));
        const valueColumns = presentLeaves.map((leaf) => {
          const index = dataFile.fieldIds.indexOf(leaf.id);
          return index < 0 ? undefined : dataFile.columnIndices[index];
        });
        if (valueColumns.length === 0 ||
            valueColumns.some((column) => column === undefined || column < 0 || column === keyColumn) ||
            new Set(valueColumns).size !== valueColumns.length) {
          throw new LanceError('CORRUPT_FILE', 'Map fields have invalid field-to-column mappings');
        }

        const streamRows = (
          columnIndex: number,
          leaf: LanceManifest['fields'][number],
          lists: readonly LanceManifest['fields'][number][],
        ) =>
          (async function* (): AsyncIterable<LanceScanValue> {
            for await (const page of reader.streamPrimitiveColumnLevels(columnIndex, leaf.logicalType)) {
              const rows = decodeListPage(page, [field, ...lists], leaf, {
                mapEntriesStruct: true,
                outerStructFields,
              });
              if (BigInt(rows.length) !== page.numRows) {
                throw new LanceError('CORRUPT_FILE', 'Map child levels do not match the page row count');
              }
              yield* rows;
            }
          })();
        const streamStructRows = (
          columnIndex: number,
          path: LanceMapStructLeafPath,
        ) =>
          (async function* (): AsyncIterable<LanceScanValue> {
            for await (const rawPage of reader.streamPrimitiveColumnLevels(columnIndex, path.field.logicalType)) {
              const page = rawPage.sparseStructure === undefined ? rawPage : {
                ...rawPage,
                sparseStructure: normalizeSparseListLayers(
                  rawPage.sparseStructure, [field], path.field, path.ancestors, outerStructFields,
                ),
              };
              const rows = decodeListPage(page, [field], path.field, {
                mapEntriesStruct: true,
                structFields: path.ancestors,
                outerStructFields,
              });
              const entryItems: Array<Array<{ readonly item: LancePrimitiveLevelItem; readonly index: number }>> = [];
              if (page.sparseStructure !== undefined) {
                const outerNullableLayerCount = outerStructFields.filter((candidate) => candidate.nullable).length;
                const mapLayer = page.sparseStructure.layers[outerNullableLayerCount];
                const fixedSizeListLayers = page.sparseStructure.layers.filter((layer) =>
                  layer.kind === 'fixed_size_list');
                const fixedSizeListValueWidth = fixedSizeListLayers.reduce(
                  (width, layer) => width * layer.dimension,
                  1,
                );
                if (mapLayer?.kind !== 'list' || mapLayer.parentDomainSize !== rows.length ||
                    mapLayer.childDomainSize * fixedSizeListValueWidth !== page.items.length ||
                    mapLayer.offsets.length !== rows.length + 1) {
                  throw new LanceError('CORRUPT_FILE', 'Sparse Map Struct offsets do not match the decoded rows');
                }
                for (let rowIndex = 0; rowIndex < rows.length; rowIndex += 1) {
                  const start = mapLayer.offsets[rowIndex]!;
                  const end = mapLayer.offsets[rowIndex + 1]!;
                  if (start < 0 || end < start || end > page.items.length) {
                    throw new LanceError('CORRUPT_FILE', 'Sparse Map Struct entry range is invalid');
                  }
                  const rowItems: Array<{ readonly item: LancePrimitiveLevelItem; readonly index: number }> = [];
                  for (let entryIndex = start; entryIndex < end; entryIndex += 1) {
                    const itemIndex = entryIndex * fixedSizeListValueWidth;
                    rowItems.push({ item: page.items[itemIndex]!, index: entryIndex });
                  }
                  entryItems.push(rowItems);
                }
              } else {
                // A null Struct entry can have a physical placeholder value.
                // Only List markers fall beyond the inner definition levels.
                const maxEntryDefinition = page.layers.slice(0, path.ancestors.length + 2)
                  .reduce((total, layer) => total + Number(layer === 3), 0);
                for (let itemIndex = 0; itemIndex < page.items.length; itemIndex += 1) {
                  const item = page.items[itemIndex]!;
                  if (item.repetitionLevel === 1) entryItems.push([]);
                  else if (entryItems.length === 0) {
                    throw new LanceError('CORRUPT_FILE', 'Map Struct continuation has no parent row');
                  }
                  if (item.definitionLevel <= maxEntryDefinition) {
                    entryItems[entryItems.length - 1]!.push({ item, index: itemIndex });
                  }
                }
              }
              if (BigInt(rows.length) !== page.numRows || entryItems.length !== rows.length) {
                throw new LanceError('CORRUPT_FILE', 'Map Struct levels do not match the page row count');
              }
              for (let rowIndex = 0; rowIndex < rows.length; rowIndex += 1) {
                const row = rows[rowIndex]!;
                const rowItems = entryItems[rowIndex]!;
                if (row === null) {
                  if (rowItems.length !== 0) {
                    throw new LanceError('CORRUPT_FILE', 'Null Map row contains Struct value items');
                  }
                  yield null;
                  continue;
                }
                if (!Array.isArray(row) || row.length !== rowItems.length) {
                  throw new LanceError('CORRUPT_FILE', 'Map Struct values do not match their entry levels');
                }
                const decoded = row.map((leafValue, entryIndex) => {
                  const entryItem = rowItems[entryIndex]!;
                  const validityByFieldId = new Map(path.ancestors.map((ancestor) => [
                    ancestor.id,
                    mapStructFieldIsValid(
                      page,
                      entryItem.item,
                      ancestor,
                      path.field,
                      path.ancestors,
                      outerStructFields,
                      entryItem.index,
                    ),
                  ]));
                  const result: LanceDecodedMapStructLeafValue = { value: leafValue, validityByFieldId };
                  return result as unknown as LanceScanValue;
                });
                yield decoded;
              }
            }
          })();
        const streamNestedStructRows = (
          columnIndex: number,
          path: LanceMapStructNestedLeafPath,
        ) =>
          (async function* (): AsyncIterable<LanceScanValue> {
            const repeatedPath = interleavedLeafPath(
              path.field,
              [...outerStructFields].reverse().concat(path.containers),
            );
            for await (const page of reader.streamPrimitiveColumnLevels(columnIndex, path.field.logicalType)) {
              const rows = page.sparseStructure === undefined
                ? decodeInterleavedLeafPage(page, repeatedPath)
                : decodeInterleavedSparseLeafPage(page, repeatedPath);
              if (BigInt(rows.length) !== page.numRows) {
                throw new LanceError('CORRUPT_FILE', 'Nested Map Struct levels do not match the page row count');
              }
              yield* rows.map((row) => mapStructNestedLeafRow(row, entries, value));
            }
          })();
        const streamListStructRows = (
          columnIndex: number,
          path: LanceListLeafPath,
        ) =>
          (async function* (): AsyncIterable<LanceScanValue> {
            for await (const page of reader.streamPrimitiveColumnLevels(columnIndex, path.field.logicalType)) {
              const rows = decodeListPage(page, [field, ...valueListFields], path.field, {
                mapEntriesStruct: true,
                structFields: path.structFields,
                decodeStructItems: true,
                outerStructFields,
              });
              if (BigInt(rows.length) !== page.numRows) {
                throw new LanceError('CORRUPT_FILE', 'Map List Struct levels do not match the page row count');
              }
              yield* rows;
            }
          })();
        const keyIterator = streamRows(keyColumn, key, [])[Symbol.asyncIterator]();
        const valueIterators = [
          ...(activeStructLeaves ?? []).map((path, index) =>
            streamStructRows(valueColumns[index]!, path)[Symbol.asyncIterator]()),
          ...(activeNestedLeaves ?? []).map((path, index) =>
            streamNestedStructRows(valueColumns[(activeStructLeaves?.length ?? 0) + index]!, path)[Symbol.asyncIterator]()),
          ...(activeListLeaves ?? []).map((path, index) =>
            streamListStructRows(
              valueColumns[(activeStructLeaves?.length ?? 0) + (activeNestedLeaves?.length ?? 0) + index]!,
              path,
            )[Symbol.asyncIterator]()),
          ...(valueStructLeaves === undefined && valueStructNestedLeaves === undefined &&
            valueListStructLeaves === undefined
            ? [streamRows(valueColumns[0]!, valueLeaf!, valueListFields)[Symbol.asyncIterator]()]
            : []),
        ];
        let rowOffset = 0n;
        try {
          while (true) {
            options.signal?.throwIfAborted();
            const [keyRow, ...valueRows] = await Promise.all([
              keyIterator.next(),
              ...valueIterators.map((iterator) => iterator.next()),
            ]);
            if (keyRow!.done && valueRows.every((result) => result.done)) break;
            if (keyRow!.done || valueRows.some((result) => result.done)) {
              throw new LanceError('CORRUPT_FILE', 'Map key and value columns have different row counts');
            }
            const decodedValueRows = valueRows.map((result) => result.value!);
            if (decodedValueRows.some((row) => (row === null) !== (decodedValueRows[0] === null)) ||
                (keyRow!.value === null) !== (decodedValueRows[0] === null)) {
              throw new LanceError('CORRUPT_FILE', 'Map key and value columns have different null or empty rows');
            }
            let mapValue: LanceScanValue;
            if (keyRow!.value === null) {
              mapValue = null;
            } else {
              if (!Array.isArray(keyRow!.value) || decodedValueRows.some((row) => !Array.isArray(row))) {
                throw new LanceError('CORRUPT_FILE', 'Map child columns must decode as entry arrays');
              }
              const keyValues = keyRow!.value as readonly LanceScanValue[];
              const valueEntryRows = decodedValueRows as readonly (readonly LanceScanValue[])[];
              if (valueEntryRows.some((row) => row.length !== keyValues.length)) {
                throw new LanceError('CORRUPT_FILE', 'Map key and value columns have different entry counts');
              }
              const directRows = valueEntryRows.slice(0, activeStructLeaves?.length ?? 0);
              const nestedStart = directRows.length;
              const nestedRows = valueEntryRows.slice(
                nestedStart,
                nestedStart + (activeNestedLeaves?.length ?? 0),
              );
              const listStructStart = nestedStart + nestedRows.length;
              const listStructRows = valueEntryRows.slice(
                listStructStart,
                listStructStart + (activeListLeaves?.length ?? 0),
              );
              const entriesValue: LanceScanValue[] = [];
              for (let index = 0; index < keyValues.length; index += 1) {
                const keyValue = keyValues[index]!;
                if (keyValue === null) {
                  throw new LanceError('CORRUPT_FILE', 'Map key column contains a null key');
                }
                let valueValue: LanceScanValue | undefined;
                if (activeStructLeaves !== undefined && activeStructLeaves.length > 0) {
                  valueValue = mapStructValueFromLeaves(
                    value,
                    activeStructLeaves,
                    directRows.map((row) => {
                      const candidate = row[index];
                      if (candidate === null || typeof candidate !== 'object' || Array.isArray(candidate) ||
                          candidate instanceof Uint8Array || !('validityByFieldId' in candidate) || !('value' in candidate)) {
                        throw new LanceError('CORRUPT_FILE', 'Map Struct leaf row has an invalid decoded value');
                      }
                      return candidate as unknown as LanceDecodedMapStructLeafValue;
                    }),
                  );
                }
                if (activeNestedLeaves !== undefined && activeNestedLeaves.length > 0) {
                  const nestedValue = nestedRows.slice(1).reduce<LanceScanValue>(
                    (merged, row) => mergeListLeafValues(merged, row[index]!),
                    nestedRows[0]![index]!,
                  );
                  valueValue = valueValue === undefined
                    ? nestedValue
                    : mergeListLeafValues(valueValue, nestedValue);
                }
                if (activeListLeaves !== undefined && activeListLeaves.length > 0) {
                  const listValue = listStructRows.slice(1).reduce<LanceScanValue>(
                    (merged, row) => mergeListLeafValues(merged, row[index]!),
                    listStructRows[0]![index]!,
                  );
                  valueValue = valueValue === undefined
                    ? listValue
                    : mergeListLeafValues(valueValue, listValue);
                }
                if (valueValue === undefined) valueValue = valueEntryRows[0]![index]!;
                entriesValue.push({
                  [key.name]: keyValue,
                  [value.name]: complete(valueValue),
                });
              }
              mapValue = entriesValue;
            }
            if (!deletedRows.has(rowOffset)) yield mapValue;
            rowOffset += 1n;
          }
          if (rowOffset !== fragment.physicalRows) {
            throw new LanceError('CORRUPT_FILE', 'Map scan row count does not match its fragment');
          }
        } finally {
          await Promise.all([
            keyIterator.return?.(),
            ...valueIterators.map((iterator) => iterator.return?.()),
          ]);
        }
      } finally {
        await file.close?.();
      }
    }
  }

  private scanFieldValues(
    field: LanceManifest['fields'][number],
    options: ScanPrimitiveColumnOptions,
  ): AsyncIterable<LanceScanValue> {
    if (isBlobField(field)) return this.scanBlobColumn(field.id, options);
    if (field.kind === 'leaf') {
      if (fixedSizeListType(field.logicalType) !== undefined) {
        return this.scanFixedSizeListColumn(field.id, options);
      }
      return this.scanPrimitiveColumn(field.id, options);
    }
    if (field.kind === 'repeated') {
      if (field.logicalType === 'map') return this.scanMapColumn(field.id, options);
      return this.scanListColumn(field.id, options);
    }
    if (field.kind === 'parent') {
      return this.scanStructFieldValues(field, options);
    }
    throw new LanceError('UNSUPPORTED_FEATURE', 'Arrow batches require primitive, list, or struct fields');
  }

  async *scanBatches(
    fieldIds: readonly number[],
    options: ScanBatchesOptions = {},
  ): AsyncIterable<RecordBatch> {
    for await (const result of this.scanBatchesInternal(fieldIds, options, false)) {
      yield result.batch;
    }
  }

  /** Read one fragment of this snapshot, applying its deletions and overlays. */
  async *scanFragmentBatches(
    fragmentId: bigint,
    fieldIds: readonly number[],
    options: ScanBatchesOptions = {},
  ): AsyncIterable<RecordBatch> {
    options.signal?.throwIfAborted();
    const fragment = this.manifest.fragments.find(candidate => candidate.id === fragmentId);
    if (!fragment) {
      throw new LanceError('INVALID_ARGUMENT', 'Lance dataset has no fragment id ' + fragmentId);
    }
    const view = LanceDataset.createWriterView(this, { ...this.manifest, fragments: [fragment] });
    yield* view.scanBatches(fieldIds, options);
  }

  /** Scans Arrow batches with each row's zero-based visible table index. */
  async *scanBatchesWithRowIndices(
    fieldIds: readonly number[],
    options: ScanBatchesOptions = {},
  ): AsyncIterable<LanceScanBatchWithRowIndices> {
    yield* this.scanBatchesInternal(fieldIds, options, true);
  }

  private canScanFlatPrimitivePages(fields: readonly LanceManifest['fields'][number][]): boolean {
    return fields.every((field) =>
      field.id >= 0 && field.parentId === -1 && field.kind === 'leaf' &&
      fixedSizeListType(field.logicalType) === undefined) && this.manifest.fragments.every((fragment) =>
      fragment.deletionFile === undefined && getLanceManifestFragmentOverlays(fragment).length === 0 &&
      fields.every((field) => {
        const file = dataFileForField(fragment, field, this.manifest.fields);
        const index = file === undefined ? undefined : fieldColumnIndex(file, field, this.manifest.fields);
        return file?.fileMajorVersion === 2 && (file.fileMinorVersion === 1 || file.fileMinorVersion === 2) &&
          index !== undefined && index >= 0;
      }));
  }

  private async *scanFlatPrimitivePages(
    field: LanceManifest['fields'][number],
    signal?: AbortSignal,
  ): AsyncIterable<readonly LancePrimitiveValue[]> {
    for (const fragment of this.manifest.fragments) {
      signal?.throwIfAborted();
      const dataFile = dataFileForField(fragment, field, this.manifest.fields)!;
      const columnIndex = fieldColumnIndex(dataFile, field, this.manifest.fields)!;
      const file = await this.openDataFile(dataFile);
      try {
        const reader = await this.openDataFileReader(file, signal);
        if (reader.numRows !== fragment.physicalRows) {
          throw new LanceError('CORRUPT_FILE', 'Data file row count does not match its fragment');
        }
        const stored = reader.schema.fields.find((candidate) => candidate.id === field.id);
        if (stored === undefined || stored.kind !== field.kind || stored.parentId !== field.parentId ||
            stored.logicalType !== field.logicalType || stored.nullable !== field.nullable) {
          throw new LanceError('CORRUPT_FILE', 'Data file schema does not match its manifest field');
        }
        const column = await reader.readColumn(columnIndex);
        let rows = 0n;
        for (const [pageIndex, page] of column.pages.entries()) {
          signal?.throwIfAborted();
          const decoded = await reader.decodePrimitiveColumnLevelsPage(columnIndex, pageIndex, page, field.logicalType);
          if (decoded.layers.some((layer) => layer === 2 || layer === 4 || layer === 5 || layer === 6) ||
              BigInt(decoded.items.length) !== page.numRows) {
            throw new LanceError('CORRUPT_FILE', 'Primitive page has invalid structural levels');
          }
          const values = decoded.items.map((item) => {
            if (item.value === undefined || Array.isArray(item.value)) {
              throw new LanceError('CORRUPT_FILE', 'Primitive page has an invalid value');
            }
            return item.value as LancePrimitiveValue;
          });
          rows += page.numRows;
          if (values.length > 0) yield values;
        }
        if (rows !== fragment.physicalRows) {
          throw new LanceError('CORRUPT_FILE', 'Data file scan row count does not match its fragment');
        }
      } finally {
        await file.close?.();
      }
    }
  }

  private async *scanFlatPrimitiveBatches(
    fields: readonly LanceManifest['fields'][number][],
    schema: ArrowSchema,
    batchSize: number,
    jsonOutput: ReturnType<typeof resolveJsonOutput>,
    includeRowIndices: boolean,
    signal?: AbortSignal,
    readFields = fields,
    matches?: (read: (index: number) => LancePrimitiveValue) => boolean,
  ): AsyncIterable<LanceScanBatchWithRowIndices> {
    const iterators = readFields.map((field) => this.scanFlatPrimitivePages(field, signal)[Symbol.asyncIterator]());
    const pages: Array<readonly LancePrimitiveValue[] | undefined> = readFields.map(() => undefined);
    const offsets = readFields.map(() => 0);
    let rowIndex = 0n;
    let rowsSinceYield = 0;
    let columns: LancePrimitiveValue[][] = fields.map(() => []);
    let rowIndices: bigint[] = [];
    try {
      while (true) {
        signal?.throwIfAborted();
        const needed = pages.map((page, index) => page === undefined || offsets[index] === page.length);
        const next = await Promise.all(iterators.map(async (iterator, index) =>
          needed[index] ? iterator.next() : undefined));
        for (let index = 0; index < next.length; index += 1) {
          const result = next[index];
          if (result === undefined) continue;
          pages[index] = result.done ? undefined : result.value;
          offsets[index] = 0;
        }
        const exhausted = pages.every((page) => page === undefined);
        if (!exhausted && pages.some((page) => page === undefined)) {
          throw new LanceError('CORRUPT_FILE', 'Selected Lance columns have different row counts');
        }
        if (!exhausted) {
          let count = 8192 - rowsSinceYield;
          if (!matches) count = Math.min(batchSize - columns[0]!.length, count);
          for (let index = 0; index < pages.length; index += 1) {
            count = Math.min(count, pages[index]!.length - offsets[index]!);
          }
          if (matches) {
            // Predicate-only columns follow the requested projection. Each page
            // can end on a different row, so advance every input by the same span.
            let row = 0;
            const read = (index: number) => pages[index]![offsets[index]! + row]!;
            for (; row < count; row += 1) {
              if (!matches(read)) continue;
              for (let index = 0; index < columns.length; index += 1) columns[index]!.push(read(index));
              if (includeRowIndices) rowIndices.push(rowIndex + BigInt(row));
              if (columns[0]!.length === batchSize) {
                count = row + 1;
                break;
              }
            }
          } else {
            for (let index = 0; index < pages.length; index += 1) {
              const start = offsets[index]!;
              const page = pages[index]!;
              for (let row = start; row < start + count; row += 1) columns[index]!.push(page[row]!);
            }
            if (includeRowIndices) {
              for (let row = 0; row < count; row += 1) rowIndices.push(rowIndex + BigInt(row));
            }
          }
          for (let index = 0; index < offsets.length; index += 1) offsets[index]! += count;
          rowIndex += BigInt(count);
          rowsSinceYield += count;
        }
        if (exhausted || columns[0]!.length === batchSize) {
          const count = columns[0]!.length;
          if (count > 0) {
            const vectors = columns.map((values, index) =>
              makeArrowFieldVector(values, fields[index]!, this.manifest.fields, jsonOutput));
            let offset = 0;
            for (const batch of makeArrowRecordBatches(schema, vectors, count)) {
              yield { batch, rowIndices: includeRowIndices ? rowIndices.slice(offset, offset + batch.numRows) : [] };
              offset += batch.numRows;
            }
            columns = fields.map(() => []);
            rowIndices = [];
          }
          if (exhausted) return;
        }
        if (rowsSinceYield >= 8192) {
          rowsSinceYield = 0;
          await new Promise<void>((resolve) => setTimeout(resolve, 0));
        }
      }
    } finally {
      await Promise.all(iterators.map(async (iterator) => { await iterator.return?.(); }));
    }
  }

  private async *scanBatchesInternal(
    fieldIds: readonly number[],
    options: ScanBatchesOptions,
    includeRowIndices: boolean,
  ): AsyncIterable<LanceScanBatchWithRowIndices> {
    if (fieldIds.length === 0) {
      throw new LanceError('INVALID_ARGUMENT', 'Arrow batch scans require at least one field id');
    }
    const batchSize = options.batchSize ?? 1024;
    if (!Number.isSafeInteger(batchSize) || batchSize < 1) {
      throw new LanceError('INVALID_ARGUMENT', 'Arrow batch size must be a positive safe integer');
    }
    const batchSizeBytes = options.batchSizeBytes;
    if (batchSizeBytes !== undefined && (!Number.isSafeInteger(batchSizeBytes) || batchSizeBytes < 1)) {
      throw new LanceError('INVALID_ARGUMENT', 'Arrow batch byte size must be a positive safe integer');
    }
    const jsonOutput = resolveJsonOutput(options.jsonOutput);
    const ids = new Set<number>();
    const fields = fieldIds.map((id) => {
      if (ids.has(id)) throw new LanceError('INVALID_ARGUMENT', `Duplicate field id ${id} in Arrow batch scan`);
      ids.add(id);
      const field = scanField(this.manifest.fields, id);
      if (field === undefined) throw new LanceError('INVALID_ARGUMENT', `Lance dataset has no field id ${id}`);
      return field;
    });
    const arrowFields = fields.map((field) =>
      makeField(
        field.name,
        arrowFieldTypeForJsonOutput(field, this.manifest.fields, jsonOutput),
        field.nullable || hasNullableStructAncestor(field, this.manifest.fields),
        arrowFieldOutputMetadata(field, jsonOutput),
      ));
    const schema = makeSchema(arrowFields);
    if (options.predicate !== undefined && options.filter !== undefined) {
      throw new LanceError('INVALID_ARGUMENT', 'Arrow batch scans accept either a predicate or a filter expression');
    }
    if (options.predicate !== undefined || options.filter !== undefined) {
      yield* this.scanBatchesWithPredicate(fieldIds, fields, options, batchSize, includeRowIndices);
      return;
    }
    if (batchSizeBytes === undefined && this.canScanFlatPrimitivePages(fields)) {
      yield* this.scanFlatPrimitiveBatches(fields, schema, batchSize, jsonOutput,
        includeRowIndices, options.signal);
      return;
    }
    const iterators = fields.map((field) => this.scanFieldValues(field, options)[Symbol.asyncIterator]());

    try {
      let visibleRowIndex = 0n;
      let rowsSinceYield = 0;
      while (true) {
        options.signal?.throwIfAborted();
        const columns: LanceScanValue[][] = fields.map(() => []);
        const rowIndices: bigint[] = [];
        let rows = 0;
        let estimatedBytes = 0;
        let exhausted = false;
        while (rows < batchSize && (batchSizeBytes === undefined || rows === 0 || estimatedBytes < batchSizeBytes)) {
          if (rowsSinceYield++ === 8192) {
            rowsSinceYield = 0;
            await new Promise<void>((resolve) => setTimeout(resolve, 0));
          }
          options.signal?.throwIfAborted();
          const next = await Promise.all(iterators.map((iterator) => iterator.next()));
          if (next.every((result) => result.done)) {
            exhausted = true;
            break;
          }
          if (next.some((result) => result.done)) {
            throw new LanceError('CORRUPT_FILE', 'Selected Lance columns have different row counts');
          }
          const rowValues = next.map((result) => result.value);
          if (batchSizeBytes !== undefined) {
            estimatedBytes += estimateArrowRowBytes(rowValues, fields, this.manifest.fields, jsonOutput);
          }
          for (let column = 0; column < columns.length; column += 1) {
            columns[column]!.push(rowValues[column]!);
          }
          if (includeRowIndices) rowIndices.push(visibleRowIndex);
          visibleRowIndex += 1n;
          rows += 1;
        }

        if (rows > 0) {
          const vectors: ArrowVector<ArrowDataType>[] = columns.map((values, index) =>
            makeArrowFieldVector(values, fields[index]!, this.manifest.fields, jsonOutput));
          let rowOffset = 0;
          for (const batch of makeArrowRecordBatches(schema, vectors, rows)) {
            const batchRowIndices = includeRowIndices
              ? rowIndices.slice(rowOffset, rowOffset + batch.numRows)
              : [];
            yield { batch, rowIndices: batchRowIndices };
            rowOffset += batch.numRows;
          }
        }
        if (exhausted) return;
      }
    } finally {
      await Promise.all(iterators.map(async (iterator) => {
        await iterator.return?.();
      }));
    }
  }

  private async *scanBatchesWithPredicate(
    fieldIds: readonly number[],
    fields: readonly LanceManifest['fields'][number][],
    options: ScanBatchesOptions,
    batchSize: number,
    includeRowIndices: boolean,
  ): AsyncIterable<LanceScanBatchWithRowIndices> {
    const filter = options.filter ?? { kind: 'predicate' as const, predicate: options.predicate! };
    const leaves = lanceScalarPredicateExpressionLeaves(filter);
    const membershipCache = new Map<LanceScalarPredicate, ReadonlySet<Exclude<LancePrimitiveValue, null>>>();
    const predicateFields = new Map<number, LanceManifest['fields'][number]>();
    for (const leaf of leaves) {
      const predicate = leaf.predicate;
      const predicateField = scanField(this.manifest.fields, predicate.fieldId);
      if (predicateField === undefined) {
        throw new LanceError('INVALID_ARGUMENT', `Lance dataset has no field id ${predicate.fieldId}`);
      }
      if (predicateField.parentId !== -1 || predicateField.kind !== 'leaf' ||
          fixedSizeListType(predicateField.logicalType) !== undefined) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Scalar predicates require a top-level primitive field');
      }
      assertScalarPredicate(predicate, predicateField.logicalType);
      predicateFields.set(predicate.fieldId, predicateField);
    }

    const predicateFieldIds = new Set(leaves.map((leaf) => leaf.predicate.fieldId));
    const readFieldIds = [...new Set([...fieldIds, ...predicateFieldIds])];
    const readFields = readFieldIds.map((id) => scanField(this.manifest.fields, id)!);
    const readColumnByFieldId = new Map(readFieldIds.map((id, index) => [id, index]));
    const jsonOutput = resolveJsonOutput(options.jsonOutput);
    const arrowFields = fields.map((field) =>
      makeField(
        field.name,
        arrowFieldTypeForJsonOutput(field, this.manifest.fields, jsonOutput),
        field.nullable || hasNullableStructAncestor(field, this.manifest.fields),
        arrowFieldOutputMetadata(field, jsonOutput),
      ));
    const schema = makeSchema(arrowFields);
    const rowCount = await this.countRows(options);
    const canReadCandidatesByPage = this.canTakeFieldsByPage(readFields);
    const manifestFragmentIds = new Set(this.manifest.fragments.map((fragment) => fragment.id));
    const candidateIntervalsByLeaf = new Map<
      LanceScalarPredicateExpressionLeaf,
      ReadonlyMap<bigint, readonly LanceCandidateInterval[]>
    >();
    for (const leaf of leaves) {
      const predicate = leaf.predicate;
      const predicateField = predicateFields.get(predicate.fieldId)!;
      const [zoneMap, btree, bitmap, bloomFilter] = await Promise.all([
        readLanceZoneMapCandidateIntervals(this, predicate, predicateField.logicalType, options.signal),
        readLanceBTreeCandidateIntervals(this, predicate, predicateField.logicalType, options.signal),
        readLanceBitmapCandidateIntervals(this, predicate, predicateField.logicalType, options.signal),
        readLanceBloomFilterCandidateIntervals(this, predicate, predicateField.logicalType, options.signal),
      ]);
      const best = new Map<bigint, readonly LanceCandidateInterval[]>();
      for (const source of [zoneMap, btree, bitmap, bloomFilter]) {
        for (const [fragmentId, intervals] of source) {
          if (!manifestFragmentIds.has(fragmentId)) continue;
          const current = best.get(fragmentId);
          const candidateSize = intervals.reduce((size, interval) => size + interval.end - interval.start, 0n);
          const currentSize = current?.reduce((size, interval) => size + interval.end - interval.start, 0n);
          if (currentSize === undefined || candidateSize < currentSize ||
              (candidateSize === currentSize && current !== undefined && intervals.length < current.length)) {
            best.set(fragmentId, intervals);
          }
        }
      }
      candidateIntervalsByLeaf.set(leaf, best);
    }

    const mergeIntervals = (intervals: readonly LanceCandidateInterval[]): LanceCandidateInterval[] => {
      const sorted = intervals.filter((interval) => interval.start < interval.end)
        .sort((left, right) => left.start < right.start ? -1 : left.start > right.start ? 1 : 0);
      const merged: LanceCandidateInterval[] = [];
      for (const interval of sorted) {
        const previous = merged.at(-1);
        if (previous === undefined || interval.start > previous.end) merged.push(interval);
        else if (interval.end > previous.end) {
          merged[merged.length - 1] = { start: previous.start, end: interval.end };
        }
      }
      return merged;
    };
    const intersectIntervals = (
      left: readonly LanceCandidateInterval[],
      right: readonly LanceCandidateInterval[],
    ): LanceCandidateInterval[] => {
      const leftMerged = mergeIntervals(left);
      const rightMerged = mergeIntervals(right);
      const intersection: LanceCandidateInterval[] = [];
      let leftIndex = 0;
      let rightIndex = 0;
      while (leftIndex < leftMerged.length && rightIndex < rightMerged.length) {
        const leftInterval = leftMerged[leftIndex]!;
        const rightInterval = rightMerged[rightIndex]!;
        const start = leftInterval.start > rightInterval.start ? leftInterval.start : rightInterval.start;
        const end = leftInterval.end < rightInterval.end ? leftInterval.end : rightInterval.end;
        if (start < end) intersection.push({ start, end });
        if (leftInterval.end <= rightInterval.end) leftIndex += 1;
        if (rightInterval.end <= leftInterval.end) rightIndex += 1;
      }
      return intersection;
    };
    const candidatesFor = (
      expression: LanceScalarPredicateExpression,
      fragmentId: bigint,
      memo: Map<LanceScalarPredicateExpression, readonly LanceCandidateInterval[] | undefined>,
    ): readonly LanceCandidateInterval[] | undefined => {
      if (memo.has(expression)) return memo.get(expression);
      let candidates: readonly LanceCandidateInterval[] | undefined;
      if (expression.kind === 'predicate') {
        candidates = candidateIntervalsByLeaf.get(expression)?.get(fragmentId);
      } else if (expression.kind === 'not') {
        candidates = undefined;
      } else if (expression.kind === 'and') {
        for (const child of expression.children) {
          const childCandidates = candidatesFor(child, fragmentId, memo);
          if (childCandidates !== undefined) {
            candidates = candidates === undefined
              ? childCandidates
              : intersectIntervals(candidates, childCandidates);
          }
        }
      } else {
        const childCandidates = expression.children.map((child) => candidatesFor(child, fragmentId, memo));
        candidates = childCandidates.some((child) => child === undefined)
          ? undefined
          : mergeIntervals(childCandidates.flatMap((child) => [...child!]));
      }
      memo.set(expression, candidates);
      return candidates;
    };
    const candidateIntervals = new Map<bigint, readonly LanceCandidateInterval[]>();
    let candidateRowsSinceYield = 0;
    for (const fragment of this.manifest.fragments) {
      const candidates = candidatesFor(filter, fragment.id, new Map());
      if (candidates !== undefined) candidateIntervals.set(fragment.id, candidates);
    }
    const candidateRows: {
      readonly rowIndex: bigint;
      readonly fragmentIndex: number;
      readonly physicalOffset: bigint;
    }[] = [];
    const outputFieldIndices = fieldIds.map((id) => readFieldIds.indexOf(id));

    const makeOutputBatches = (
      outputColumns: readonly LanceScanValue[][],
      outputRowIndices: readonly bigint[],
    ): LanceScanBatchWithRowIndices[] => {
      const outputCount = outputColumns[0]?.length ?? 0;
      if (outputCount === 0) return [];
      const batches: LanceScanBatchWithRowIndices[] = [];
      for (const range of estimateArrowBatchRanges(
        outputColumns, fields, this.manifest.fields, jsonOutput, options.batchSizeBytes,
      )) {
        const numRows = range.end - range.start;
        const vectors = outputColumns.map((values, index) => {
          const segmentValues = range.start === 0 && range.end === values.length
            ? values
            : values.slice(range.start, range.end);
          return makeArrowFieldVector(segmentValues, fields[index]!, this.manifest.fields, jsonOutput);
        });
        let rowOffset = 0;
        for (const batch of makeArrowRecordBatches(schema, vectors, numRows)) {
          const start = range.start + rowOffset;
          const rowIndices = includeRowIndices ? outputRowIndices.slice(start, start + batch.numRows) : [];
          batches.push({ batch, rowIndices });
          rowOffset += batch.numRows;
        }
      }
      return batches;
    };

    const flushCandidates = async (): Promise<readonly LanceScanBatchWithRowIndices[]> => {
      if (candidateRows.length === 0) return [];
      const selectedRows = readFields.map(() => new Array<LanceScanValue>(candidateRows.length));
      if (canReadCandidatesByPage) {
        const selectedByFragment = new Map<number, Map<bigint, readonly number[]>>();
        for (let row = 0; row < candidateRows.length; row += 1) {
          const candidate = candidateRows[row]!;
          const selected = selectedByFragment.get(candidate.fragmentIndex) ?? new Map<bigint, readonly number[]>();
          selected.set(candidate.physicalOffset, [row]);
          selectedByFragment.set(candidate.fragmentIndex, selected);
        }
        await this.fillTakeColumnsByPage(readFields, new Map(), selectedRows, options, selectedByFragment);
      } else {
        const scannedRows = await this.readSelectedRowsByVisibleIndices(
          candidateRows.map((candidate) => candidate.rowIndex),
          readFields,
          options,
          rowCount,
          false,
        );
        for (let column = 0; column < scannedRows.length; column += 1) {
          selectedRows[column] = scannedRows[column]!;
        }
      }
      const outputColumns: LanceScanValue[][] = fields.map(() => []);
      const outputRowIndices: bigint[] = [];
      for (let row = 0; row < candidateRows.length; row += 1) {
        options.signal?.throwIfAborted();
        if (!matchesLanceScalarPredicateExpression(
          filter,
          (fieldId) => selectedRows[readColumnByFieldId.get(fieldId)!]![row] as LancePrimitiveValue,
          (fieldId) => predicateFields.get(fieldId)!.logicalType,
          membershipCache,
        )) continue;
        for (let column = 0; column < outputColumns.length; column += 1) {
          outputColumns[column]!.push(selectedRows[outputFieldIndices[column]!]![row]!);
        }
        if (includeRowIndices) outputRowIndices.push(candidateRows[row]!.rowIndex);
      }
      candidateRows.length = 0;
      return makeOutputBatches(outputColumns, outputRowIndices);
    };

    // A single primitive column can be evaluated directly from each decoded page.
    // Other scans retain the general path for overlays, deletions and projections.
    const fragment = this.manifest.fragments.length === 1 ? this.manifest.fragments[0] : undefined;
    const directField = readFields.length === 1 ? readFields[0] : undefined;
    const directFile = fragment === undefined || directField === undefined ||
      fragment.deletionFile !== undefined || fragment.overlays.length !== 0
      ? undefined : dataFileForField(fragment, directField, this.manifest.fields);
    const directColumn = directFile === undefined || directField === undefined
      ? undefined : fieldColumnIndex(directFile, directField, this.manifest.fields);
    if (candidateIntervals.size === 0 && fragment !== undefined && directField !== undefined &&
        directFile?.fileMajorVersion === 2 && directFile.fileMinorVersion >= 1 &&
        directColumn !== undefined && directColumn >= 0) {
      const file = await this.openDataFile(directFile);
      try {
        const reader = await this.openDataFileReader(file, options.signal);
        const storedField = reader.schema.fields.find((field) => field.id === directField.id);
        if (reader.numRows !== fragment.physicalRows || storedField === undefined ||
            storedField.kind !== directField.kind || storedField.parentId !== directField.parentId ||
            storedField.logicalType !== directField.logicalType || storedField.nullable !== directField.nullable) {
          throw new LanceError('CORRUPT_FILE', 'Data file schema or row count does not match its fragment');
        }
        const column = await reader.readColumn(directColumn);
        if (column.pages.every((page) => (page.encoding.layout === 'mini-block' ||
            page.encoding.layout === 'planar') && page.numRows <= BigInt(reader.maxMaterializedPageRows))) {
          const matches = filter.kind === 'predicate' && filter.predicate.operator !== 'in'
            ? (value: LancePrimitiveValue) => matchesLanceScalarPredicate(value, filter.predicate, directField.logicalType)
            : (value: LancePrimitiveValue) => matchesLanceScalarPredicateExpression(
              filter, () => value, () => directField.logicalType, membershipCache,
            );
          let rowIndex = 0n;
          let values: LanceScanValue[] = [];
          let indices: bigint[] = [];
          for (let pageIndex = 0; pageIndex < column.pages.length; pageIndex += 1) {
            options.signal?.throwIfAborted();
            const page = column.pages[pageIndex]!;
            const decoded = await reader.decodePrimitiveColumnLevelsPage(directColumn, pageIndex, page, directField.logicalType);
            if (decoded.layers.some((layer) => layer === 2 || layer === 4 || layer === 5 || layer === 6) ||
                BigInt(decoded.items.length) !== page.numRows) {
              throw new LanceError('CORRUPT_FILE', 'Primitive page levels do not match its row count');
            }
            for (const item of decoded.items) {
              if (rowIndex > 0n && rowIndex % 8192n === 0n) await new Promise<void>((resolve) => setTimeout(resolve, 0));
              options.signal?.throwIfAborted();
              if (item.repetitionLevel !== 0 || Array.isArray(item.value) ||
                  (item.value !== null && typeof item.value === 'object' && !(item.value instanceof Uint8Array))) {
                throw new LanceError('CORRUPT_FILE', 'Primitive page contains a nested value');
              }
              if (item.value === undefined && page.encoding.layout !== 'planar') {
                throw new LanceError('CORRUPT_FILE', 'Primitive page has an invisible item without a list layer');
              }
              const value = item.value ?? null;
              if (matches(value as LancePrimitiveValue)) {
                values.push(value as LancePrimitiveValue);
                if (includeRowIndices) indices.push(rowIndex);
                if (values.length >= batchSize) {
                  yield* makeOutputBatches([values], indices);
                  values = [];
                  indices = [];
                }
              }
              rowIndex += 1n;
            }
          }
          if (rowIndex !== fragment.physicalRows) {
            throw new LanceError('CORRUPT_FILE', 'Data file scan row count does not match its fragment');
          }
          yield* makeOutputBatches([values], indices);
          return;
        }
      } finally {
        await file.close?.();
      }
    }

    if (candidateIntervals.size === 0 && options.batchSizeBytes === undefined &&
        readFields.length > 1 && this.canScanFlatPrimitivePages(readFields)) {
      yield* this.scanFlatPrimitiveBatches(fields, schema, batchSize, jsonOutput, includeRowIndices, options.signal,
        readFields, (read) => matchesLanceScalarPredicateExpression(
          filter,
          (fieldId) => read(readColumnByFieldId.get(fieldId)!),
          (fieldId) => predicateFields.get(fieldId)!.logicalType,
          membershipCache,
        ));
      return;
    }

    if (candidateIntervals.size === 0) {
      const iterators = readFields.map((field) => this.scanFieldValues(field, options)[Symbol.asyncIterator]());
      let rowIndex = 0n;
      let outputColumns: LanceScanValue[][] = fields.map(() => []);
      let outputRowIndices: bigint[] = [];
      try {
        while (true) {
          if (rowIndex > 0n && rowIndex % 8192n === 0n) await new Promise<void>((resolve) => setTimeout(resolve, 0));
          options.signal?.throwIfAborted();
          const next = await Promise.all(iterators.map((iterator) => iterator.next()));
          if (next.every((result) => result.done)) break;
          if (next.some((result) => result.done)) {
            throw new LanceError('CORRUPT_FILE', 'Selected Lance columns have different row counts');
          }
          if (matchesLanceScalarPredicateExpression(
            filter,
            (fieldId) => next[readColumnByFieldId.get(fieldId)!]!.value as LancePrimitiveValue,
            (fieldId) => predicateFields.get(fieldId)!.logicalType,
            membershipCache,
          )) {
            for (let column = 0; column < outputColumns.length; column += 1) {
              outputColumns[column]!.push(next[outputFieldIndices[column]!]!.value as LanceScanValue);
            }
            if (includeRowIndices) outputRowIndices.push(rowIndex);
            if (outputColumns[0]!.length >= batchSize) {
              yield* makeOutputBatches(outputColumns, outputRowIndices);
              outputColumns = fields.map(() => []);
              outputRowIndices = [];
            }
          }
          rowIndex += 1n;
        }
        yield* makeOutputBatches(outputColumns, outputRowIndices);
      } finally {
        await Promise.all(iterators.map(async (iterator) => { await iterator.return?.(); }));
      }
      return;
    }

    let visibleBase = 0n;
    for (let fragmentIndex = 0; fragmentIndex < this.manifest.fragments.length; fragmentIndex += 1) {
      options.signal?.throwIfAborted();
      const fragment = this.manifest.fragments[fragmentIndex]!;
      const deletedRows = await this.readDeletionVector(fragment, options.signal);
      const visibleRows = fragment.physicalRows - deletedRows.cardinality;
      if (visibleRows < 0n) {
        throw new LanceError('CORRUPT_FILE', 'Fragment deletion count exceeds its physical rows');
      }
      const intervals = candidateIntervals.get(fragment.id);
      visibleBase += visibleRows;
      let scanIntervals: readonly LanceCandidateInterval[] = intervals ?? [
        { start: 0n, end: fragment.physicalRows },
      ];
      if (intervals !== undefined && fragment.overlays.length > 0) {
        const touchedRows = collectLanceOverlayTouchedOffsets(fragment, predicateFieldIds, options.signal);
        if (touchedRows.size > 0) {
          const combined = [
            ...intervals,
            ...[...touchedRows].map((start) => ({ start, end: start + 1n })),
          ].sort((left, right) => left.start < right.start ? -1 : left.start > right.start ? 1 : 0);
          const merged: LanceCandidateInterval[] = [];
          for (const interval of combined) {
            const previous = merged.at(-1);
            if (previous === undefined || interval.start > previous.end) {
              merged.push(interval);
            } else if (interval.end > previous.end) {
              merged[merged.length - 1] = { start: previous.start, end: interval.end };
            }
          }
          scanIntervals = merged;
        }
      }
      if (scanIntervals.length === 0) continue;
      const deletedOffsets = [...deletedRows.values()].sort((left, right) =>
        left < right ? -1 : left > right ? 1 : 0);
      let deletedIndex = 0;
      for (const interval of scanIntervals) {
        while (deletedIndex < deletedOffsets.length && deletedOffsets[deletedIndex]! < interval.start) {
          deletedIndex += 1;
        }
        for (let physicalOffset = interval.start; physicalOffset < interval.end; physicalOffset += 1n) {
          if (candidateRowsSinceYield++ === 8192) {
            candidateRowsSinceYield = 0;
            await new Promise<void>((resolve) => setTimeout(resolve, 0));
          }
          options.signal?.throwIfAborted();
          if (deletedOffsets[deletedIndex] === physicalOffset) {
            deletedIndex += 1;
            continue;
          }
          candidateRows.push({
            rowIndex: visibleBase - visibleRows + physicalOffset - BigInt(deletedIndex),
            fragmentIndex,
            physicalOffset,
          });
          if (candidateRows.length >= batchSize) {
            yield* await flushCandidates();
          }
        }
      }
    }
    yield* await flushCandidates();
  }

  private canTakeStructFieldByPage(field: LanceManifest['fields'][number]): boolean {
    if (field.kind !== 'parent' || field.logicalType !== 'struct' ||
        hasRepeatedAncestor(field, this.manifest.fields)) return false;
    const children = structChildFields(field, this.manifest.fields);
    if (children.length === 0) return !field.nullable && !hasNullableStructAncestor(field, this.manifest.fields);
    const parents = new Map<number, LanceManifest['fields'][number]>();
    const leaves = new Map<number, LanceManifest['fields'][number]>();
    const listFields = new Map<number, LanceManifest['fields'][number]>();
    const listRootByPathField = new Map<number, LanceManifest['fields'][number]>();
    const mapFields = new Map<number, LanceManifest['fields'][number]>();
    const listLeafIds = new Set<number>();
    const supportsScalarLeaf = (leaf: LanceManifest['fields'][number]): boolean => {
      if (fixedSizeListType(leaf.logicalType) !== undefined) return false;
      if (leaf.logicalType === 'null' || isVariableWidthType(leaf.logicalType)) return true;
      try {
        primitiveByteWidth(leaf.logicalType);
        return true;
      } catch {
        return false;
      }
    };
    const collectStruct = (parent: LanceManifest['fields'][number], depth: number): boolean => {
      if (depth >= 64) return false;
      parents.set(parent.id, parent);
      const childFields = structChildFields(parent, this.manifest.fields);
      if (childFields.length === 0) return false;
      for (const child of childFields) {
        if (child.kind === 'leaf') {
          if (!supportsScalarLeaf(child)) return false;
          leaves.set(child.id, child);
          continue;
        }
        if (child.kind === 'parent' && child.logicalType === 'struct') {
          if (!collectStruct(child, depth + 1)) return false;
          continue;
        }
        if (child.kind === 'repeated' && child.logicalType === 'map') {
          try {
            mapEntryFields(child, this.manifest.fields);
          } catch {
            return false;
          }
          mapFields.set(child.id, child);
          continue;
        }
        if (child.kind !== 'repeated' ||
            !isListLogicalType(child.logicalType)) return false;
        let path: ReturnType<typeof listLeafPaths>;
        try {
          path = listLeafPaths(child, this.manifest.fields);
        } catch {
          return false;
        }
        if (path.leaves.length === 0 || path.leaves.some(({ field: leaf }) => !supportsScalarLeaf(leaf))) {
          return false;
        }
        for (const listField of path.lists) {
          listFields.set(listField.id, listField);
          listRootByPathField.set(listField.id, child);
        }
        for (const listLeaf of path.leaves) {
          leaves.set(listLeaf.field.id, listLeaf.field);
          listLeafIds.add(listLeaf.field.id);
          listRootByPathField.set(listLeaf.field.id, child);
          if (listLeaf.mapEntry !== undefined) {
            for (const map of listLeaf.mapEntry.mapFields) {
              parents.set(map.entries.id, map.entries);
              listRootByPathField.set(map.entries.id, child);
            }
          }
          for (const structField of listLeaf.structFields) {
            parents.set(structField.id, structField);
            listRootByPathField.set(structField.id, child);
          }
        }
      }
      return true;
    };
    if (!collectStruct(field, 0)) return false;
    if ((listFields.size > 0 || mapFields.size > 0) &&
        [...parents.values()].some((parent) => isPackedStructRootField(parent))) {
      return false;
    }

    for (const fragment of this.manifest.fragments) {
      for (const parent of parents.values()) {
        const dataFile = fragment.files.find((candidate) => candidate.fieldIds.includes(parent.id));
        if (dataFile === undefined) continue;
        if (dataFile.fileMajorVersion !== 2) return false;
        const mappingIndex = dataFile.fieldIds.indexOf(parent.id);
        const columnIndex = dataFile.columnIndices[mappingIndex];
        if (mappingIndex < 0 || columnIndex === undefined || columnIndex < -1) return false;
        if (dataFile.fileMinorVersion === 0 ? columnIndex < 0 :
            (columnIndex >= 0 && !isPackedStructRootField(parent))) return false;
      }
      for (const listField of listFields.values()) {
        const dataFile = fragment.files.find((candidate) => candidate.fieldIds.includes(listField.id));
        if (dataFile === undefined) continue;
        const legacyRoot = listRootByPathField.get(listField.id);
        const legacyList = dataFile.fileMajorVersion === 2 && dataFile.fileMinorVersion === 0 &&
          legacyRoot !== undefined && this.canTakeLegacyListByPage(legacyRoot, fragment);
        if (dataFile.fileMajorVersion !== 2 ||
            (dataFile.fileMinorVersion < 1 && !legacyList)) return false;
        for (const overlay of getLanceManifestFragmentOverlays(fragment)) {
          const overlayIndex = overlay.dataFile.fieldIds.indexOf(listField.id);
          if (overlayIndex >= 0 && getLanceManifestOverlayCoverage(overlay, overlayIndex).cardinality > 0n) {
            return false;
          }
        }
        const mappingIndex = dataFile.fieldIds.indexOf(listField.id);
        const columnIndex = dataFile.columnIndices[mappingIndex];
        if (mappingIndex < 0 || columnIndex === undefined ||
            (legacyList ? columnIndex < 0 : columnIndex !== -1)) return false;
      }
      for (const mapField of mapFields.values()) {
        const dataFile = fragment.files.find((candidate) => candidate.fieldIds.includes(mapField.id));
        if (dataFile === undefined) continue;
        if (dataFile.fileMajorVersion !== 2 || dataFile.fileMinorVersion < 2) return false;
        if (dataFile.fileMinorVersion > 2) {
          try {
            const map = mapEntryFields(mapField, this.manifest.fields);
            if (map.valueStructLeaves !== undefined || map.valueListStructLeaves !== undefined) return false;
          } catch {
            return false;
          }
        }
        const mappingIndex = dataFile.fieldIds.indexOf(mapField.id);
        if (mappingIndex < 0 || dataFile.columnIndices[mappingIndex] !== -1) return false;
      }
      for (const leaf of leaves.values()) {
        const dataFile = fragment.files.find((candidate) => candidate.fieldIds.includes(leaf.id));
        if (dataFile === undefined) continue;
        const legacyRoot = listRootByPathField.get(leaf.id);
        const legacyList = listLeafIds.has(leaf.id) && dataFile.fileMajorVersion === 2 &&
          dataFile.fileMinorVersion === 0 && legacyRoot !== undefined &&
          this.canTakeLegacyListByPage(legacyRoot, fragment);
        const legacyScalar = !listLeafIds.has(leaf.id) && dataFile.fileMajorVersion === 2 &&
          dataFile.fileMinorVersion === 0;
        if (legacyScalar && hasNullableStructAncestor(leaf, this.manifest.fields) &&
            structColumnPath(leaf, this.manifest.fields).slice(1).some((parent) => {
              const marker = fragment.files.find((file) => file.fieldIds.includes(parent.id));
              return marker?.fileMajorVersion !== 2 || marker.fileMinorVersion !== 0 ||
                packedStructFieldPath(parent, this.manifest.fields) !== undefined;
            })) return false;
        if (dataFile.fileMajorVersion !== 2 ||
            (dataFile.fileMinorVersion < 1 && !legacyList && !legacyScalar)) return false;
        const mappingIndex = dataFile.fieldIds.indexOf(leaf.id);
        const columnIndex = dataFile.columnIndices[mappingIndex];
        if (mappingIndex < 0 || columnIndex === undefined || columnIndex < -1) return false;
        if (listLeafIds.has(leaf.id) && columnIndex < 0) return false;
        if (legacyScalar && columnIndex < 0) return false;
        if (columnIndex === -1 && packedStructFieldPath(leaf, this.manifest.fields) === undefined) return false;
      }
    }
    return true;
  }

  private canTakeLegacyListByPage(
    field: LanceManifest['fields'][number],
    fragment: LanceManifestFragment,
  ): boolean {
    if (field.kind !== 'repeated' ||
        !isListLogicalType(field.logicalType)) return false;
    let path: ReturnType<typeof listLeafPaths>;
    let outerStructFields: readonly LanceManifest['fields'][number][];
    try {
      path = listLeafPaths(field, this.manifest.fields);
      outerStructFields = structAncestorFields(field, this.manifest.fields, { allowNullableStructs: true });
    } catch {
      return false;
    }
    if (path.leaves.length === 0 || path.leaves.some((leaf) =>
      leaf.interleavedContainers !== undefined)) return false;
    const itemStructFields = [...new Map(path.leaves.flatMap((leaf) => leaf.structFields)
      .map((parent) => [parent.id, parent])).values()];
    const itemStructFieldIds = new Set(itemStructFields.map((parent) => parent.id));
    const candidates = [...new Map([
      ...outerStructFields,
      ...path.lists,
      ...itemStructFields,
      ...path.leaves.map((leaf) => leaf.field),
    ].map((candidate) => [candidate.id, candidate])).values()];
    for (const candidate of candidates) {
      const dataFile = fragment.files.find((entry) => entry.fieldIds.includes(candidate.id));
      if (dataFile === undefined) {
        if (itemStructFieldIds.has(candidate.id) || (candidate.kind === 'parent' && candidate.nullable)) return false;
        continue;
      }
      if (dataFile.fileMajorVersion !== 2 || dataFile.fileMinorVersion !== 0) return false;
      const mappingIndex = dataFile.fieldIds.indexOf(candidate.id);
      const columnIndex = dataFile.columnIndices[mappingIndex];
      if (mappingIndex < 0 || columnIndex === undefined || columnIndex < 0) return false;
    }
    return true;
  }

  private canTakeFieldsByPage(
    fields: readonly LanceManifest['fields'][number][],
  ): boolean {
    for (const field of fields) {
      if (ROW_LINEAGE_FIELDS.has(field.id)) return false;
      if (field.kind === 'parent') {
        if (!this.canTakeStructFieldByPage(field)) return false;
        continue;
      }
      const nestedList = field.kind === 'repeated' &&
        isListLogicalType(field.logicalType) &&
        !hasRepeatedAncestor(field, this.manifest.fields);
      if ((hasNullableStructAncestor(field, this.manifest.fields) && !nestedList) ||
          hasRepeatedAncestor(field, this.manifest.fields)) return false;
      if (field.kind === 'repeated' && field.logicalType === 'map') {
        try {
          mapEntryFields(field, this.manifest.fields);
        } catch {
          return false;
        }
      } else if (field.kind !== 'leaf' &&
          !(field.kind === 'repeated' &&
            isListLogicalType(field.logicalType))) {
        return false;
      }
    }
    for (const fragment of this.manifest.fragments) {
      for (const field of fields) {
        const dataFile = dataFileForField(fragment, field, this.manifest.fields);
        if (dataFile?.fileMajorVersion === 0) return false;
        if (field.kind === 'repeated' &&
            isListLogicalType(field.logicalType)) {
          try {
            const path = listLeafPaths(field, this.manifest.fields);
            const pathFields = [
              ...path.lists,
              ...path.leaves.flatMap((leaf) => [
                ...(leaf.mapEntry?.mapFields.map((map) => map.entries) ?? []),
                leaf.field,
              ]),
            ];
            const hasLegacyPath = pathFields.some((candidate) => {
              const pathDataFile = fragment.files.find((entry) => entry.fieldIds.includes(candidate.id));
              return pathDataFile?.fileMajorVersion === 2 && pathDataFile.fileMinorVersion === 0;
            });
            if (hasLegacyPath && !this.canTakeLegacyListByPage(field, fragment)) return false;
          } catch {
            return false;
          }
        }
        if (dataFile === undefined) continue;
        const nestedList = field.kind === 'repeated' &&
          isListLogicalType(field.logicalType) &&
          !hasRepeatedAncestor(field, this.manifest.fields);
        const legacyListFragment = field.kind === 'repeated' &&
          isListLogicalType(field.logicalType) &&
          dataFile.fileMajorVersion === 2 && dataFile.fileMinorVersion === 0 &&
          this.canTakeLegacyListByPage(field, fragment);
        if (field.kind === 'repeated' && dataFile.fileMajorVersion === 2 &&
            dataFile.fileMinorVersion === 0 && !legacyListFragment) return false;
        if (nestedList && (dataFile.fileMajorVersion !== 2 || dataFile.fileMinorVersion < 1) &&
            !legacyListFragment) {
          try {
            if (structAncestorFields(field, this.manifest.fields, { allowNullableStructs: true }).length > 0) {
              return false;
            }
          } catch {
            return false;
          }
        }
        if (field.kind === 'repeated' && field.logicalType === 'map' &&
            (dataFile.fileMajorVersion !== 2 || dataFile.fileMinorVersion < 2)) return false;
        if (field.kind === 'repeated' && field.logicalType === 'map' && dataFile.fileMinorVersion > 2) {
          try {
            const map = mapEntryFields(field, this.manifest.fields);
            if (map.valueStructLeaves !== undefined || map.valueListStructLeaves !== undefined) return false;
          } catch {
            return false;
          }
        }
        const columnIndex = fieldColumnIndex(dataFile, field, this.manifest.fields);
        if (columnIndex === undefined) {
          throw new LanceError('CORRUPT_FILE', 'Primitive field has no field-to-column mapping');
        }
        if (columnIndex < -1) {
          throw new LanceError('CORRUPT_FILE', 'Primitive field has an invalid physical data column');
        }
        if (field.kind === 'leaf' && columnIndex === -1) return false;
        if (field.kind === 'repeated' &&
            (legacyListFragment ? columnIndex < 0 : columnIndex !== -1)) return false;
        if (field.kind === 'parent' && columnIndex >= 0 && !isPackedStructRootField(field) &&
            !(dataFile.fileMajorVersion === 2 && dataFile.fileMinorVersion === 0)) return false;
      }
    }
    return true;
  }

  private async takeLegacyListRowsByPage(
    field: LanceManifest['fields'][number],
    fragment: LanceManifestFragment,
    selectedRows: ReadonlyMap<bigint, readonly number[]>,
    signal?: AbortSignal,
  ): Promise<LanceSelectedStructRows> {
    const { lists, leaves } = listLeafPaths(field, this.manifest.fields);
    const outerStructFields = structAncestorFields(
      field,
      this.manifest.fields,
      { allowNullableStructs: true },
    );
    if (leaves.length === 0) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Lance 2.0 selected List reads require primitive leaves');
    }

    const values = new Map<bigint, LanceScanValue>();
    const validities = new Map<number, Map<bigint, boolean>>();
    for (const parent of outerStructFields) {
      validities.set(parent.id, new Map([...selectedRows.keys()].map((row) => [row, true])));
    }

    const openedFiles = new Map<LanceManifestDataFile, {
      readonly file: RandomAccessFile;
      readonly reader: LanceFileReader;
    }>();
    const openReader = async (dataFile: LanceManifestDataFile): Promise<LanceFileReader> => {
      const opened = openedFiles.get(dataFile);
      if (opened !== undefined) return opened.reader;
      const file = await this.openDataFile(dataFile);
      try {
        const reader = await this.openDataFileReader(file, signal);
        if (reader.numRows !== fragment.physicalRows) {
          throw new LanceError('CORRUPT_FILE', 'Data file row count does not match its fragment');
        }
        if (reader.version.major !== 2 || reader.version.minor !== 0) {
          throw new LanceError('CORRUPT_FILE', 'Data file version does not match its Lance 2.0 manifest metadata');
        }
        openedFiles.set(dataFile, { file, reader });
        return reader;
      } catch (error) {
        await file.close?.();
        throw error;
      }
    };
    const columnIndexFor = (
      dataFile: LanceManifestDataFile,
      target: LanceManifest['fields'][number],
    ): number => {
      const mappingIndex = dataFile.fieldIds.indexOf(target.id);
      const columnIndex = dataFile.columnIndices[mappingIndex];
      if (mappingIndex < 0 || columnIndex === undefined || columnIndex < 0) {
        throw new LanceError('CORRUPT_FILE', `Lance 2.0 field ${target.id} has no direct data column`);
      }
      return columnIndex;
    };
    const validateSchemaPath = (
      reader: LanceFileReader,
      expectedPath: readonly LanceManifest['fields'][number][],
      description: string,
    ): void => {
      const storedFields = new Map(reader.schema.fields.map((candidate) => [candidate.id, candidate]));
      const matches = expectedPath.every((expected, index) => {
        const stored = storedFields.get(expected.id);
        const expectedParent = index === 0 ? expected.parentId : expectedPath[index - 1]!.id;
        return stored?.kind === expected.kind && stored.logicalType === expected.logicalType &&
          stored.parentId === expectedParent && stored.nullable === expected.nullable &&
          fixedSizeListItemNullabilityMatches(expected, stored);
      });
      if (!matches) {
        throw new LanceError('CORRUPT_FILE', `Data file schema does not match its manifest ${description} path`);
      }
    };

    try {
      for (let index = 0; index < outerStructFields.length; index += 1) {
        signal?.throwIfAborted();
        const parent = outerStructFields[index]!;
        const dataFile = fragment.files.find((candidate) => candidate.fieldIds.includes(parent.id));
        if (dataFile === undefined) continue;
        if (dataFile.fileMajorVersion !== 2 || dataFile.fileMinorVersion !== 0) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'Lance 2.0 List ancestry must use Lance 2.0 Struct markers');
        }
        const columnIndex = columnIndexFor(dataFile, parent);
        const reader = await openReader(dataFile);
        validateSchemaPath(reader, outerStructFields.slice(index).reverse(), 'Struct');
        await validateLegacySimpleStructColumn(reader, columnIndex, fragment.physicalRows);
      }

      const rangesByLayer: (Map<bigint, LanceLegacySelectedListRowRange> | undefined)[] =
        new Array(lists.length);
      let selectedLayerRows = new Set(selectedRows.keys());
      let selectedLeafRows = new Set<bigint>();
      let expectedLayerRows = fragment.physicalRows;
      let expectedLeafRows = 0n;
      let reachedLeaf = true;
      for (let layerIndex = 0; layerIndex < lists.length; layerIndex += 1) {
        signal?.throwIfAborted();
        const listField = lists[layerIndex]!;
        const dataFile = fragment.files.find((candidate) => candidate.fieldIds.includes(listField.id));
        const layerRanges = new Map<bigint, LanceLegacySelectedListRowRange>();
        rangesByLayer[layerIndex] = layerRanges;
        if (dataFile === undefined) {
          for (const row of selectedLayerRows) {
            layerRanges.set(row, { start: 0n, end: 0n, isNull: true });
          }
          reachedLeaf = false;
          break;
        }
        if (dataFile.fileMajorVersion !== 2 || dataFile.fileMinorVersion !== 0) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'Nested Lance 2.0 List paths require Lance 2.0 offset columns');
        }
        const columnIndex = columnIndexFor(dataFile, listField);
        const reader = await openReader(dataFile);
        validateSchemaPath(
          reader,
          [...outerStructFields].reverse().concat(lists.slice(0, layerIndex + 1)),
          'List',
        );
        const column = await reader.readColumn(columnIndex);
        let pageStart = 0n;
        let itemStart = 0n;
        for (let pageIndex = 0; pageIndex < column.pages.length; pageIndex += 1) {
          signal?.throwIfAborted();
          const page = column.pages[pageIndex]!;
          const pageEnd = pageStart + page.numRows;
          const pageItemCount = legacyListPageItemCount(page);
          const selectedInPage = [...selectedLayerRows].filter((row) => row >= pageStart && row < pageEnd);
          if (selectedInPage.length > 0) {
            const pageRanges = await decodeLegacyListPageRanges(reader, columnIndex, pageIndex, page);
            if (pageRanges.numRows !== page.numRows) {
              throw new LanceError('CORRUPT_FILE', 'Legacy List offsets do not match their page row count');
            }
            if (!listField.nullable && pageRanges.rows.some((row) => row.isNull)) {
              throw new LanceError('CORRUPT_FILE', 'Non-nullable legacy List contains a null row');
            }
            for (const row of selectedInPage) {
              const range = pageRanges.rows[Number(row - pageStart)];
              if (range === undefined) {
                throw new LanceError('CORRUPT_FILE', 'Legacy List page does not contain a selected row');
              }
              layerRanges.set(row, {
                start: itemStart + range.start,
                end: itemStart + range.end,
                isNull: range.isNull,
              });
            }
          }
          pageStart = pageEnd;
          itemStart += pageItemCount;
        }
        if (pageStart !== expectedLayerRows) {
          throw new LanceError('CORRUPT_FILE', 'Legacy List pages do not cover their parent item rows');
        }
        if ([...selectedLayerRows].some((row) => !layerRanges.has(row))) {
          throw new LanceError('CORRUPT_FILE', 'Legacy List pages do not cover every selected row');
        }
        expectedLeafRows = itemStart;
        const nextLayerRows = new Set<bigint>();
        for (const range of layerRanges.values()) {
          if (range.isNull) continue;
          const itemCount = safeLegacyCursorCount(range.end - range.start);
          for (let itemIndex = 0; itemIndex < itemCount; itemIndex += 1) {
            nextLayerRows.add(range.start + BigInt(itemIndex));
          }
        }
        if (layerIndex + 1 < lists.length) {
          selectedLayerRows = nextLayerRows;
          expectedLayerRows = itemStart;
        } else {
          selectedLeafRows = nextLayerRows;
        }
      }

      if (reachedLeaf) {
        const validatedStructFields = new Set<number>();
        for (const path of leaves) {
          for (let structIndex = 0; structIndex < path.structFields.length; structIndex += 1) {
            signal?.throwIfAborted();
            const structField = path.structFields[structIndex]!;
            if (validatedStructFields.has(structField.id)) continue;
            const dataFile = fragment.files.find((candidate) => candidate.fieldIds.includes(structField.id));
            if (dataFile === undefined || dataFile.fileMajorVersion !== 2 || dataFile.fileMinorVersion !== 0) {
              throw new LanceError('UNSUPPORTED_FEATURE', 'Lance 2.0 selected List Struct items require Lance 2.0 marker columns');
            }
            const columnIndex = columnIndexFor(dataFile, structField);
            const reader = await openReader(dataFile);
            validateSchemaPath(
              reader,
              [...outerStructFields].reverse().concat(
                lists,
                path.structFields.slice(structIndex).reverse(),
              ),
              'List Struct',
            );
            await validateLegacySimpleStructColumn(reader, columnIndex, expectedLeafRows);
            validatedStructFields.add(structField.id);
          }
        }
      }

      const childValuesByLeaf = new Map<number, Map<bigint, LanceScanValue>>();
      if (reachedLeaf) {
        for (const path of leaves) {
          signal?.throwIfAborted();
          const leaf = path.field;
          const childValues = new Map<bigint, LanceScanValue>();
          const dataFile = fragment.files.find((candidate) => candidate.fieldIds.includes(leaf.id));
          if (dataFile === undefined) {
            for (const row of selectedLeafRows) childValues.set(row, null);
            childValuesByLeaf.set(leaf.id, childValues);
            continue;
          }
          if (dataFile.fileMajorVersion !== 2 || dataFile.fileMinorVersion !== 0) {
            throw new LanceError('UNSUPPORTED_FEATURE', 'Lance 2.0 List items require Lance 2.0 child columns');
          }
          const columnIndex = columnIndexFor(dataFile, leaf);
          const reader = await openReader(dataFile);
          validateSchemaPath(
            reader,
            [...outerStructFields].reverse().concat(listLeafSchemaPath(lists, path)),
            'List child',
          );
          const column = await reader.readColumn(columnIndex);
          const totalRows = column.pages.reduce((total, page) => total + page.numRows, 0n);
          if (totalRows !== expectedLeafRows) {
            throw new LanceError('CORRUPT_FILE', 'Legacy List item count does not match its child data column');
          }
          for (let pageIndex = 0, pageStart = 0n; pageIndex < column.pages.length; pageIndex += 1) {
            signal?.throwIfAborted();
            const page = column.pages[pageIndex]!;
            const pageEnd = pageStart + page.numRows;
            const selectedInPage = [...selectedLeafRows].filter((row) => row >= pageStart && row < pageEnd);
            if (selectedInPage.length > 0) {
              if (page.numRows > BigInt(Number.MAX_SAFE_INTEGER)) {
                throw new LanceError('UNSUPPORTED_FEATURE', 'Selected Lance 2.0 child page is too large for this runtime');
              }
              const decoded = fixedSizeListType(leaf.logicalType) === undefined
                ? await reader.decodePrimitivePage(columnIndex, pageIndex, page, leaf.logicalType)
                : await reader.decodeFixedSizeListPage(columnIndex, pageIndex, page, leaf.logicalType);
              if (BigInt(decoded.length) !== page.numRows) {
                throw new LanceError('CORRUPT_FILE', 'Decoded Lance 2.0 child page row count does not match its metadata');
              }
              for (const row of selectedInPage) {
                const value = decoded[Number(row - pageStart)];
                if (value === undefined) {
                  throw new LanceError('CORRUPT_FILE', 'Selected child row is outside its decoded page');
                }
                if (value === null && !leaf.nullable) {
                  throw new LanceError('CORRUPT_FILE', 'Non-nullable List child contains a null value');
                }
                childValues.set(row, value as LanceScanValue);
              }
            }
            pageStart = pageEnd;
          }
          if ([...selectedLeafRows].some((row) => !childValues.has(row))) {
            throw new LanceError('CORRUPT_FILE', 'Legacy List child pages do not cover every selected item');
          }
          childValuesByLeaf.set(leaf.id, childValues);
        }
      }

      let layerValues = new Map<bigint, LanceScanValue>();
      if (reachedLeaf) {
        for (const row of selectedLeafRows) {
          let mergedValue: LanceScanValue | undefined;
          for (const path of leaves) {
            const childValues = childValuesByLeaf.get(path.field.id);
            const value = childValues?.get(row);
            if (value === undefined && !childValues?.has(row)) {
              throw new LanceError('CORRUPT_FILE', 'Legacy List Struct columns do not cover every selected item');
            }
            let pathValue: LanceScanValue = path.structFields.length === 0
              ? value!
              : { [path.field.name]: value! };
            for (let index = 0; index + 1 < path.structFields.length; index += 1) {
              pathValue = { [path.structFields[index]!.name]: pathValue };
            }
            mergedValue = mergedValue === undefined
              ? pathValue
              : mergeListLeafValues(mergedValue, pathValue);
          }
          if (mergedValue === undefined) {
            throw new LanceError('CORRUPT_FILE', 'Legacy List Struct selection has no primitive leaf paths');
          }
          layerValues.set(row, mergedValue);
        }
      }
      for (let layerIndex = lists.length - 1; layerIndex >= 0; layerIndex -= 1) {
        const ranges = rangesByLayer[layerIndex];
        if (ranges === undefined) continue;
        const currentValues = new Map<bigint, LanceScanValue>();
        for (const [row, range] of ranges) {
          if (range.isNull) {
            currentValues.set(row, null);
            continue;
          }
          const count = safeLegacyCursorCount(range.end - range.start);
          const children: LanceScanValue[] = [];
          for (let itemIndex = 0; itemIndex < count; itemIndex += 1) {
            const child = layerValues.get(range.start + BigInt(itemIndex));
            children.push(child === undefined ? null : child);
          }
          currentValues.set(row, children);
        }
        layerValues = currentValues;
      }
      for (const row of selectedRows.keys()) {
        const value = layerValues.get(row);
        if (value === undefined) {
          throw new LanceError('CORRUPT_FILE', 'Legacy List selection did not produce a requested row');
        }
        values.set(row, value);
      }
      return { values, validities };
    } finally {
      await Promise.all([...openedFiles.values()].map(async ({ file }) => { await file.close?.(); }));
    }
  }

  private async takeListRowsByPage(
    field: LanceManifest['fields'][number],
    fragment: LanceManifestFragment,
    selectedRows: ReadonlyMap<bigint, readonly number[]>,
    signal?: AbortSignal,
  ): Promise<LanceSelectedStructRows> {
    if (field.kind !== 'repeated' ||
        !isListLogicalType(field.logicalType)) {
      throw new LanceError('INVALID_ARGUMENT', 'Page-directed List selection requires a List field');
    }
    const { lists, leaves } = listLeafPaths(field, this.manifest.fields);
    const outerStructFields = structAncestorFields(field, this.manifest.fields, { allowNullableStructs: true });
    const missing = missingListFields(lists, leaves, (leaf) =>
      fragment.files.some((file) => file.fieldIds.includes(leaf.id)));
    const complete = evolvedValueCompletion(field, this.manifest.fields, missing);
    if (leaves.some((path) => path.mapEntry !== undefined) &&
        leaves.some((path) => {
          const dataFile = fragment.files.find((entry) => entry.fieldIds.includes(path.field.id));
          return dataFile !== undefined && (dataFile.fileMajorVersion !== 2 || dataFile.fileMinorVersion < 2);
        })) {
      throw new LanceError('UNSUPPORTED_VERSION', 'Selected List Map reads require Lance data files at version 2.2 or later');
    }
    const legacyPathFields = [...lists, ...leaves.map((leaf) => leaf.field)];
    const hasLegacyPath = legacyPathFields.some((candidate) => {
      const dataFile = fragment.files.find((entry) => entry.fieldIds.includes(candidate.id));
      return dataFile?.fileMajorVersion === 2 && dataFile.fileMinorVersion === 0;
    });
    if (hasLegacyPath) {
      if (!this.canTakeLegacyListByPage(field, fragment)) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Lance 2.0 selected List reads require supported primitive or all-valid Struct paths');
      }
      return this.takeLegacyListRowsByPage(field, fragment, selectedRows, signal);
    }
    const values = new Map<bigint, LanceScanValue>();
    const validities = new Map<number, Map<bigint, boolean>>();
    const openedFiles = new Map<LanceManifestDataFile, {
      readonly file: RandomAccessFile;
      readonly reader: LanceFileReader;
    }>();
    const openReader = async (dataFile: LanceManifestDataFile): Promise<LanceFileReader> => {
      const opened = openedFiles.get(dataFile);
      if (opened !== undefined) return opened.reader;
      const file = await this.openDataFile(dataFile);
      try {
        const reader = await this.openDataFileReader(file, signal);
        if (reader.numRows !== fragment.physicalRows) {
          throw new LanceError('CORRUPT_FILE', 'Data file row count does not match its fragment');
        }
        openedFiles.set(dataFile, { file, reader });
        return reader;
      } catch (error) {
        await file.close?.();
        throw error;
      }
    };

    try {
      let hasStoredLeaf = false;
      for (const path of leaves) {
        signal?.throwIfAborted();
        const dataFile = fragment.files.find((candidate) => candidate.fieldIds.includes(path.field.id));
        if (dataFile === undefined) continue;
        hasStoredLeaf = true;
        const mappingIndex = dataFile.fieldIds.indexOf(path.field.id);
        const columnIndex = dataFile.columnIndices[mappingIndex];
        if (mappingIndex < 0 || columnIndex === undefined || columnIndex < 0) {
          throw new LanceError('CORRUPT_FILE', 'List child has no physical data column');
        }
        const reader = await openReader(dataFile);
        const storedFields = new Map(reader.schema.fields.map((candidate) => [candidate.id, candidate]));
        const expectedPath = [...outerStructFields].reverse().concat(listLeafSchemaPath(lists, path));
        const schemaMatches = expectedPath.every((expected, index) => {
          const stored = storedFields.get(expected.id);
          const expectedParent = index === 0 ? expected.parentId : expectedPath[index - 1]!.id;
          return stored?.kind === expected.kind && stored.logicalType === expected.logicalType &&
            stored.parentId === expectedParent && stored.nullable === expected.nullable;
        });
        if (!schemaMatches) {
          throw new LanceError('CORRUPT_FILE', 'Data file schema does not match its manifest List path');
        }
        const leafRows = await decodeSelectedListLeafRows(
          reader,
          columnIndex,
          lists,
          path,
          outerStructFields,
          selectedRows,
          fragment.physicalRows,
          {},
          signal,
        );
        const materializer = isBlobField(path.field)
          ? this.createBlobMaterializer(dataFile, reader.file, signal)
          : undefined;
        try {
          for (const [row, storedValue] of leafRows.values) {
            const value = materializer === undefined ? storedValue : await materializer.materialize(storedValue);
            values.set(row, values.has(row) ? mergeListLeafValues(values.get(row)!, value) : value);
          }
        } finally {
          await materializer?.close();
        }
        for (const [fieldId, rows] of leafRows.validities) {
          let fieldValues = validities.get(fieldId);
          if (fieldValues === undefined) {
            fieldValues = new Map();
            validities.set(fieldId, fieldValues);
          }
          for (const [row, isValid] of rows) {
            const existing = fieldValues.get(row);
            if (existing !== undefined && existing !== isValid) {
              throw new LanceError('CORRUPT_FILE', 'List child columns have different outer Struct validity');
            }
            fieldValues.set(row, isValid);
          }
        }
      }
      if (!hasStoredLeaf) {
        for (const row of selectedRows.keys()) {
          values.set(row, null);
          for (const parent of outerStructFields) {
            if (dataFileForField(fragment, parent, this.manifest.fields) !== undefined) continue;
            let fieldValues = validities.get(parent.id);
            if (fieldValues === undefined) {
              fieldValues = new Map();
              validities.set(parent.id, fieldValues);
            }
            fieldValues.set(row, !parent.nullable);
          }
        }
      } else if ([...selectedRows.keys()].some((row) => !values.has(row))) {
        throw new LanceError('CORRUPT_FILE', 'List fields did not produce every selected row');
      }
      if (missing.size > 0) {
        for (const [row, value] of values) values.set(row, complete(value));
      }
      return { values, validities };
    } finally {
      await Promise.all([...openedFiles.values()].map(async ({ file }) => { await file.close?.(); }));
    }
  }

  private async takeMapRowsByPage(
    field: LanceManifest['fields'][number],
    fragment: LanceManifestFragment,
    selectedRows: ReadonlyMap<bigint, readonly number[]>,
    signal?: AbortSignal,
  ): Promise<LanceSelectedStructRows> {
    if (field.kind !== 'repeated' || field.logicalType !== 'map') {
      throw new LanceError('INVALID_ARGUMENT', 'Page-directed Map selection requires a Map field');
    }
    const mapPlan = mapEntryFields(field, this.manifest.fields);
    const {
      entries,
      key,
      value,
      valueListFields,
      outerStructFields,
      valueLeaf,
      valueStructLeaves,
      valueStructNestedLeaves,
      valueListStructLeaves,
      recursiveMapPlan,
    } = mapPlan;
    const recursivePaths = recursiveMapPlan === undefined
      ? []
      : recursiveMapLeafPaths(recursiveMapPlan);
    const structValue = recursiveMapPlan === undefined && valueStructLeaves !== undefined;
    const listStructValue = recursiveMapPlan === undefined && valueListStructLeaves !== undefined;
    const valuePaths: LanceListLeafPath[] = recursiveMapPlan !== undefined
      ? recursivePaths.map((path) => ({
        field: path.field,
        structFields: path.structFields,
        listFields: path.repeatedFields,
        decodeStructItems: path.structFields.length > 0,
      }))
      : [
        ...(valueStructLeaves?.map((path) => ({ field: path.field, structFields: path.ancestors })) ?? []),
        ...(valueStructNestedLeaves?.map((path) => ({
          field: path.field,
          structFields: path.ancestors,
          listFields: [] as readonly LanceManifest['fields'][number][],
          interleavedContainers: path.containers,
        })) ?? []),
        ...(valueListStructLeaves?.map((path) => ({ field: path.field, structFields: path.structFields })) ?? []),
        ...(valueStructLeaves === undefined && valueStructNestedLeaves === undefined &&
          valueListStructLeaves === undefined && valueLeaf !== undefined
          ? [{ field: valueLeaf, structFields: [] }]
          : []),
      ];
    if (valuePaths.length === 0) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Page-directed Map selection requires supported primitive value paths');
    }
    const selectedLeafPaths: {
      readonly field: LanceManifest['fields'][number];
      readonly lists: readonly LanceManifest['fields'][number][];
      readonly structFields: readonly LanceManifest['fields'][number][];
      readonly decodeStructItems: boolean;
      readonly interleavedContainers?: readonly LanceManifest['fields'][number][];
      readonly nestedMapStruct?: boolean;
    }[] = recursiveMapPlan !== undefined
      ? recursivePaths.map((path) => ({
        field: path.field,
        lists: path.repeatedFields,
        structFields: path.structFields,
        decodeStructItems: path.structFields.length > 0,
        ...(path.interleavedContainers === undefined
          ? {} : { interleavedContainers: path.interleavedContainers }),
      }))
      : [
        { field: key, lists: [field], structFields: [], decodeStructItems: false },
        ...valuePaths.map((path) => ({
          field: path.field,
          lists: path.interleavedContainers === undefined ? [field, ...valueListFields] : [],
          structFields: path.structFields,
          decodeStructItems: structValue || listStructValue,
          ...(path.interleavedContainers === undefined ? {} : {
            interleavedContainers: path.interleavedContainers,
            nestedMapStruct: true,
          }),
        })),
      ];
    const values = new Map<bigint, LanceScanValue>();
    const expectedFields = [...new Map((recursiveMapPlan !== undefined
      ? [...recursiveMapSchemaFields(recursiveMapPlan), ...outerStructFields]
      : [
        field,
        entries,
        key,
        value,
        ...valueListFields,
        ...(valueStructNestedLeaves?.flatMap((path) => [...path.containers, path.field]) ?? []),
        ...(valueListStructLeaves?.flatMap((path) => [...path.structFields, path.field]) ?? []),
        ...(valueStructLeaves?.flatMap((path) => path.ancestors) ?? []),
        ...valuePaths.map((path) => path.field),
        ...outerStructFields,
      ]).map((candidate) => [candidate.id, candidate])).values()];
    const pathIds = expectedFields.map((candidate) => candidate.id);
    for (const overlay of getLanceManifestFragmentOverlays(fragment)) {
      for (const pathId of pathIds) {
        const fieldIndex = overlay.dataFile.fieldIds.indexOf(pathId);
        if (fieldIndex >= 0 && getLanceManifestOverlayCoverage(overlay, fieldIndex).cardinality > 0n) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'Map scans require Map values to come from data files');
        }
      }
    }
    const dataFile = dataFileForField(fragment, field, this.manifest.fields);
    if (dataFile === undefined) {
      const validities = new Map<number, Map<bigint, boolean>>();
      for (const row of selectedRows.keys()) values.set(row, null);
      for (const ancestor of outerStructFields) {
        if (fragment.files.some((candidate) => candidate.fieldIds.includes(ancestor.id))) continue;
        validities.set(ancestor.id, new Map([...selectedRows.keys()].map((row) => [row, !ancestor.nullable])));
      }
      return { values, validities };
    }
    if (dataFile.fileMajorVersion !== 2 || dataFile.fileMinorVersion < 2) {
      throw new LanceError('UNSUPPORTED_VERSION', 'Map fields require Lance data files at version 2.2 or later');
    }
    const nonLeafColumns = expectedFields.filter((candidate) => candidate.kind !== 'leaf')
      .map((candidate) => nonLeafColumnIndex(dataFile, candidate.id));
    if (nonLeafColumns.some((column) => column !== -1)) {
      throw new LanceError('CORRUPT_FILE', 'Map fields have invalid field-to-column mappings');
    }

    const file = await this.openDataFile(dataFile);
    try {
      const reader = await this.openDataFileReader(file, signal);
      if (reader.numRows !== fragment.physicalRows) {
        throw new LanceError('CORRUPT_FILE', 'Data file row count does not match its fragment');
      }
      const storedFields = new Map(reader.schema.fields.map((candidate) => [candidate.id, candidate]));
      const missing = missingMapValueFields(dataFile, storedFields, expectedFields, value);
      const physicalRecursivePlan = recursiveMapPlan === undefined || missing.size === 0 ? recursiveMapPlan : recursiveMapNode(
        field, this.manifest.fields.filter((candidate) => !missing.has(candidate.id)), [], true,
      );
      const complete = evolvedValueCompletion(recursiveMapPlan === undefined ? value : field, this.manifest.fields, missing);
      const leafColumns = selectedLeafPaths.map((path) => {
        const index = dataFile.fieldIds.indexOf(path.field.id);
        return index < 0 ? undefined : dataFile.columnIndices[index];
      });
      const presentColumns = leafColumns.filter((_column, index) => !missing.has(selectedLeafPaths[index]!.field.id));
      if (presentColumns.some((column) => column === undefined || column < 0) ||
          new Set(presentColumns).size !== presentColumns.length) {
        throw new LanceError('CORRUPT_FILE', 'Map fields have invalid field-to-column mappings');
      }
      const rowsByLeaf = new Map<number, LanceSelectedStructRows>();
      for (let pathIndex = 0; pathIndex < selectedLeafPaths.length; pathIndex += 1) {
        signal?.throwIfAborted();
        const path = selectedLeafPaths[pathIndex]!;
        if (missing.has(path.field.id)) continue;
        const columnIndex = leafColumns[pathIndex]!;
        const decoded = await decodeSelectedListLeafRows(
          reader,
          columnIndex,
          path.lists,
          {
            field: path.field,
            structFields: path.structFields,
            ...(path.interleavedContainers === undefined
              ? {}
              : { interleavedContainers: path.interleavedContainers }),
          },
          outerStructFields,
          selectedRows,
          fragment.physicalRows,
          {
            mapEntriesStruct: true,
            ...(path.decodeStructItems ? { decodeStructItems: true } : {}),
          },
          signal,
        );
        const recursivePath = recursiveMapPlan === undefined ? undefined : recursivePaths[pathIndex];
        rowsByLeaf.set(path.field.id, recursivePath?.interleavedContainers !== undefined
          ? {
            values: new Map([...decoded.values].map(([row, rowValue]) => [
              row,
              normalizeRecursiveMapNestedLeafRow(rowValue, recursivePath, this.manifest.fields),
            ])),
            validities: decoded.validities,
          }
          : path.nestedMapStruct
          ? {
            values: new Map([...decoded.values].map(([row, rowValue]) => [
              row,
              mapStructNestedLeafRow(rowValue, entries, value),
            ])),
            validities: decoded.validities,
          }
          : decoded);
      }
      const combinedOuterValidities = new Map<number, Map<bigint, boolean>>();
      for (const decoded of rowsByLeaf.values()) {
        for (const [structId, rows] of decoded.validities) {
          let combined = combinedOuterValidities.get(structId);
          if (combined === undefined) {
            combined = new Map();
            combinedOuterValidities.set(structId, combined);
          }
          for (const [row, isValid] of rows) {
            const previous = combined.get(row);
            if (previous !== undefined && previous !== isValid) {
              throw new LanceError('CORRUPT_FILE', 'Map child columns have different outer Struct validity');
            }
            combined.set(row, isValid);
          }
        }
      }
      for (const row of selectedRows.keys()) {
        if (physicalRecursivePlan !== undefined) {
          const leafValues = new Map<number, LanceScanValue>();
          for (const path of recursivePaths) {
            if (missing.has(path.field.id)) continue;
            const leafValue = rowsByLeaf.get(path.field.id)?.values.get(row);
            if (leafValue === undefined) {
              throw new LanceError('CORRUPT_FILE', 'Recursive Map pages did not produce every selected row');
            }
            leafValues.set(path.field.id, leafValue);
          }
          values.set(row, complete(assembleRecursiveMapValue(physicalRecursivePlan, [], leafValues)));
          continue;
        }

        const keyRow = rowsByLeaf.get(key.id)?.values.get(row);
        const decodedValueRows = valuePaths.filter((path) => !missing.has(path.field.id))
          .map((path) => rowsByLeaf.get(path.field.id)?.values.get(row));
        if (keyRow === undefined || decodedValueRows.some((valueRow) => valueRow === undefined)) {
          throw new LanceError('CORRUPT_FILE', 'Map pages did not produce every selected row');
        }
        if ((keyRow === null) !== (decodedValueRows[0] === null) ||
            decodedValueRows.some((valueRow) => (valueRow === null) !== (decodedValueRows[0] === null))) {
          throw new LanceError('CORRUPT_FILE', 'Map key and value columns have different null or empty rows');
        }
        if (keyRow === null) {
          values.set(row, null);
          continue;
        }
        if (!Array.isArray(keyRow) || decodedValueRows.some((valueRow) => !Array.isArray(valueRow))) {
          throw new LanceError('CORRUPT_FILE', 'Map child columns must decode as entry arrays');
        }
        const keyValues = keyRow as readonly LanceScanValue[];
        const valueEntryRows = decodedValueRows as readonly (readonly LanceScanValue[])[];
        if (valueEntryRows.some((valueRow) => valueRow.length !== keyValues.length)) {
          throw new LanceError('CORRUPT_FILE', 'Map key and value columns have different entry counts');
        }
        const mapValue: LanceScanValue[] = [];
        for (let entryIndex = 0; entryIndex < keyValues.length; entryIndex += 1) {
          const keyValue = keyValues[entryIndex]!;
          if (keyValue === null) {
            throw new LanceError('CORRUPT_FILE', 'Map key column contains a null key');
          }
          let mapEntryValue: LanceScanValue = valueEntryRows[0]![entryIndex]!;
          for (let valuePathIndex = 1; valuePathIndex < valueEntryRows.length; valuePathIndex += 1) {
            mapEntryValue = mergeListLeafValues(mapEntryValue, valueEntryRows[valuePathIndex]![entryIndex]!);
          }
          mapValue.push({
            [key.name]: keyValue,
            [value.name]: complete(mapEntryValue),
          });
        }
        values.set(row, mapValue);
      }
      return { values, validities: combinedOuterValidities };
    } finally {
      await file.close?.();
    }
  }

  private async takeStructLeafRowsByPage(
    field: LanceManifest['fields'][number],
    fragment: LanceManifestFragment,
    selectedRows: ReadonlyMap<bigint, readonly number[]>,
    signal?: AbortSignal,
  ): Promise<LanceSelectedStructRows> {
    if (field.kind !== 'leaf' || fixedSizeListType(field.logicalType) !== undefined) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Page-directed Struct selection requires primitive scalar leaves');
    }
    const values = new Map<bigint, LanceScanValue>();
    const validities = new Map<number, Map<bigint, boolean>>();
    const structPath = structColumnPath(field, this.manifest.fields);
    const structParents = structPath.slice(1);
    const needsValidity = structParents.some((parent) => parent.nullable);
    const overlayValues = await this.readOverlayValues(fragment, field, signal);
    for (const [row, value] of overlayValues) {
      if (selectedRows.has(row)) values.set(row, value);
    }
    const dataFile = dataFileForField(fragment, field, this.manifest.fields);
    if (dataFile === undefined) {
      for (const row of selectedRows.keys()) {
        if (!values.has(row)) values.set(row, null);
        for (const parent of structParents) {
          // A present parent gets its validity from the physical sibling columns.
          if (dataFileForField(fragment, parent, this.manifest.fields) !== undefined) continue;
          let parentValues = validities.get(parent.id);
          if (parentValues === undefined) {
            parentValues = new Map();
            validities.set(parent.id, parentValues);
          }
          parentValues.set(row, !parent.nullable);
        }
      }
      return { values, validities };
    }

    const columnIndex = fieldColumnIndex(dataFile, field, this.manifest.fields);
    if (columnIndex === undefined || columnIndex < -1) {
      throw new LanceError('CORRUPT_FILE', 'Struct leaf has an invalid field-to-column mapping');
    }
    const file = await this.openDataFile(dataFile);
    try {
      const reader = await this.openDataFileReader(file, signal);
      if (reader.numRows !== fragment.physicalRows) {
        throw new LanceError('CORRUPT_FILE', 'Data file row count does not match its fragment');
      }
      const storedFields = new Map(reader.schema.fields.map((candidate) => [candidate.id, candidate]));
      const schemaPath = [...structPath].reverse();
      const schemaMatches = schemaPath.every((expected, index) => {
        const stored = storedFields.get(expected.id);
        const expectedParent = index === 0 ? expected.parentId : schemaPath[index - 1]!.id;
        return stored?.kind === expected.kind && stored.logicalType === expected.logicalType &&
          stored.parentId === expectedParent && stored.nullable === expected.nullable;
      });
      if (!schemaMatches) {
        throw new LanceError('CORRUPT_FILE', 'Data file schema does not match its manifest Struct path');
      }

      const packedPath = columnIndex === -1 ? packedStructFieldPath(field, this.manifest.fields) : undefined;
      if (columnIndex === -1 && packedPath === undefined) {
        throw new LanceError('CORRUPT_FILE', 'Struct leaf has no packed or direct data column');
      }
      let physicalColumn = columnIndex;
      let packedRoot: LanceManifest['fields'][number] | undefined;
      let packedFields: LanceManifest['fields'][number][] = [];
      if (packedPath !== undefined) {
        packedRoot = packedPath[0]!;
        if (!isPackedStructRootField(packedRoot)) {
          throw new LanceError('CORRUPT_FILE', 'Packed Struct path does not start at its encoded root');
        }
        const rootIndex = dataFile.fieldIds.indexOf(packedRoot.id);
        const rootColumn = rootIndex < 0 ? undefined : dataFile.columnIndices[rootIndex];
        packedFields = packedStructSchemaFields(packedRoot, this.manifest.fields);
        if (rootColumn === undefined || rootColumn < 0 ||
            !packedStructMappingsMatch(dataFile, packedFields, rootColumn)) {
          throw new LanceError('CORRUPT_FILE', 'Packed Struct leaf has no encoded root column');
        }
        for (const expected of packedFields) {
          const stored = storedFields.get(expected.id);
          if (stored === undefined || stored.kind !== expected.kind ||
              stored.parentId !== expected.parentId || stored.logicalType !== expected.logicalType ||
              stored.nullable !== expected.nullable) {
            throw new LanceError('CORRUPT_FILE', 'Packed Struct schema or field mapping does not match its manifest');
          }
        }
        physicalColumn = rootColumn;
      }

      const legacySimpleStructs = dataFile.fileMajorVersion === 2 && dataFile.fileMinorVersion === 0 &&
        packedPath === undefined && needsValidity;
      if (legacySimpleStructs) {
        for (const parent of structParents) {
          const marker = fragment.files.find((candidate) => candidate.fieldIds.includes(parent.id));
          const markerIndex = marker?.fieldIds.indexOf(parent.id) ?? -1;
          const markerColumn = markerIndex < 0 ? undefined : marker?.columnIndices[markerIndex];
          if (marker?.fileMajorVersion !== 2 || marker.fileMinorVersion !== 0 ||
              markerColumn === undefined || markerColumn < 0) {
            throw new LanceError('CORRUPT_FILE', 'Lance 2.0 Struct field has no physical marker column');
          }
          const validateMarker = async (markerReader: LanceFileReader): Promise<void> => {
            const stored = markerReader.schema.fields.find((candidate) => candidate.id === parent.id);
            if (markerReader.numRows !== fragment.physicalRows || stored === undefined ||
                stored.kind !== parent.kind || stored.parentId !== parent.parentId ||
                stored.logicalType !== parent.logicalType || stored.nullable !== parent.nullable) {
              throw new LanceError('CORRUPT_FILE', 'Data file schema does not match its manifest Struct field');
            }
            await validateLegacySimpleStructColumn(markerReader, markerColumn, fragment.physicalRows);
          };
          if (marker === dataFile) {
            await validateMarker(reader);
          } else {
            const markerFile = await this.openDataFile(marker);
            try {
              await validateMarker(await this.openDataFileReader(markerFile, signal));
            } finally {
              await markerFile.close?.();
            }
          }
          validities.set(parent.id, new Map([...selectedRows.keys()].map((row) => [row, true])));
        }
      }

      const column = await reader.readColumn(physicalColumn);
      let pageStart = 0n;
      for (let pageIndex = 0; pageIndex < column.pages.length; pageIndex += 1) {
        signal?.throwIfAborted();
        const page = column.pages[pageIndex]!;
        const logicalRows = lancePageLogicalRowCount(page);
        const pageEnd = pageStart + logicalRows;
        const selectedInPage = [...selectedRows.keys()].filter((row) => row >= pageStart && row < pageEnd);
        const rowsToDecode = selectedInPage.filter((row) => needsValidity || !overlayValues.has(row));
        if (rowsToDecode.length > 0) {
          if (logicalRows > BigInt(Number.MAX_SAFE_INTEGER)) {
            throw new LanceError('UNSUPPORTED_FEATURE', 'Selected Struct page is too large for this runtime');
          }
          if (packedPath !== undefined && packedRoot !== undefined) {
            const rootValues = await reader.decodePackedStructPage(
              physicalColumn,
              pageIndex,
              page,
              packedStructReaderFields(packedRoot, this.manifest.fields),
              packedRoot.nullable,
            );
            if (BigInt(rootValues.length) !== logicalRows) {
              throw new LanceError('CORRUPT_FILE', 'Packed Struct page row count does not match its metadata');
            }
            for (const row of rowsToDecode) {
              const localOffset = Number(row - pageStart);
              let current: LanceScanValue = rootValues[localOffset]!;
              const valuesByFieldId = new Map<number, LanceScanValue>([[packedRoot.id, current]]);
              for (const pathField of packedPath.slice(1)) {
                if (current === null) {
                  valuesByFieldId.set(pathField.id, null);
                  continue;
                }
                if (typeof current !== 'object' || Array.isArray(current) || current instanceof Uint8Array) {
                  throw new LanceError('CORRUPT_FILE', 'Packed Struct path has a non-Struct intermediate value');
                }
                const next: LanceScanValue | undefined = (current as LanceScanStruct)[pathField.name];
                if (next === undefined) {
                  throw new LanceError('CORRUPT_FILE', `Packed Struct has no value for field ${pathField.name}`);
                }
                current = next;
                valuesByFieldId.set(pathField.id, current);
              }
              for (const parent of structParents) {
                let parentValues = validities.get(parent.id);
                if (parentValues === undefined) {
                  parentValues = new Map();
                  validities.set(parent.id, parentValues);
                }
                const parentValue = valuesByFieldId.get(parent.id);
                if (parentValue === undefined) {
                  throw new LanceError('CORRUPT_FILE', 'Packed Struct page is missing a parent value');
                }
                parentValues.set(row, parentValue !== null);
              }
              if (!overlayValues.has(row)) {
                if (current !== null && typeof current === 'object' && !Array.isArray(current) &&
                    !(current instanceof Uint8Array)) {
                  throw new LanceError('CORRUPT_FILE', 'Packed Struct leaf path resolves to a nested value');
                }
                values.set(row, current);
              }
            }
          } else if (needsValidity && !legacySimpleStructs) {
            const levelPage = await reader.decodePrimitiveColumnLevelsPage(
              physicalColumn,
              pageIndex,
              page,
              field.logicalType,
            );
            if (BigInt(levelPage.items.length) !== logicalRows) {
              throw new LanceError('CORRUPT_FILE', 'Struct child levels do not match the page row count');
            }
            for (const row of rowsToDecode) {
              const itemIndex = Number(row - pageStart);
              const item = levelPage.items[itemIndex]!;
              for (const parent of structParents) {
                let parentValues = validities.get(parent.id);
                if (parentValues === undefined) {
                  parentValues = new Map();
                  validities.set(parent.id, parentValues);
                }
                parentValues.set(row, structFieldIsValid(
                  levelPage,
                  item,
                  parent,
                  field,
                  this.manifest.fields,
                  itemIndex,
                ));
              }
              if (!overlayValues.has(row)) {
                values.set(row, item.value === undefined ? null : item.value as LanceScanValue);
              }
            }
          } else {
            const decoded = await reader.decodePrimitivePage(
              physicalColumn,
              pageIndex,
              page,
              field.logicalType,
            );
            if (BigInt(decoded.length) !== logicalRows) {
              throw new LanceError('CORRUPT_FILE', 'Decoded Struct child page row count does not match its metadata');
            }
            for (const row of rowsToDecode) {
              values.set(row, decoded[Number(row - pageStart)]!);
            }
          }
        }
        pageStart = pageEnd;
      }
      if (pageStart !== fragment.physicalRows) {
        throw new LanceError('CORRUPT_FILE', 'Struct child pages do not cover the fragment row count');
      }
      for (const row of selectedRows.keys()) {
        if (!values.has(row)) values.set(row, null);
        if (needsValidity && [...structParents].some((parent) => !validities.get(parent.id)?.has(row))) {
          throw new LanceError('CORRUPT_FILE', 'Struct child pages do not cover parent validity for a selected row');
        }
      }
      return { values, validities };
    } finally {
      await file.close?.();
    }
  }

  private async takeStructRowsByPage(
    field: LanceManifest['fields'][number],
    fragment: LanceManifestFragment,
    selectedRows: ReadonlyMap<bigint, readonly number[]>,
    signal?: AbortSignal,
  ): Promise<LanceSelectedStructRows> {
    if (field.kind !== 'parent' || field.logicalType !== 'struct') {
      throw new LanceError('INVALID_ARGUMENT', 'Page-directed Struct selection requires a Struct field');
    }
    this.assertNoStructOverlays(fragment, field);
    const markerDataFile = fragment.files.find((candidate) => candidate.fieldIds.includes(field.id));
    if (markerDataFile?.fileMajorVersion === 2 && markerDataFile.fileMinorVersion === 0) {
      const mappingIndex = markerDataFile.fieldIds.indexOf(field.id);
      const columnIndex = markerDataFile.columnIndices[mappingIndex];
      if (mappingIndex < 0 || columnIndex === undefined || columnIndex < 0) {
        throw new LanceError('CORRUPT_FILE', 'Lance 2.0 Struct field has no physical marker column');
      }
      const file = await this.openDataFile(markerDataFile);
      try {
        const reader = await this.openDataFileReader(file, signal);
        if (reader.numRows !== fragment.physicalRows) {
          throw new LanceError('CORRUPT_FILE', 'Data file row count does not match its fragment');
        }
        const structAncestors = structAncestorFields(field, this.manifest.fields, { allowNullableStructs: true });
        const expectedPath = [...structAncestors].reverse().concat(field);
        const storedFields = new Map(reader.schema.fields.map((candidate) => [candidate.id, candidate]));
        const schemaMatches = expectedPath.every((expected, index) => {
          const stored = storedFields.get(expected.id);
          const expectedParent = index === 0 ? expected.parentId : expectedPath[index - 1]!.id;
          return stored?.kind === expected.kind && stored.logicalType === expected.logicalType &&
            stored.parentId === expectedParent && stored.nullable === expected.nullable;
        });
        if (!schemaMatches) {
          throw new LanceError('CORRUPT_FILE', 'Data file schema does not match its manifest Struct path');
        }
        if (!isPackedStructRootField(field)) {
          await validateLegacySimpleStructColumn(reader, columnIndex, fragment.physicalRows);
        }
      } finally {
        await file.close?.();
      }
    }
    const children = structChildFields(field, this.manifest.fields);
    if (children.length === 0) {
      return {
        values: new Map([...selectedRows.keys()].map((row) => [row, {}])),
        validities: new Map(),
      };
    }
    const childRows = new Map<number, LanceSelectedStructRows>();
    for (const child of children) {
      signal?.throwIfAborted();
      if (child.kind === 'leaf') {
        childRows.set(child.id, await this.takeStructLeafRowsByPage(child, fragment, selectedRows, signal));
      } else if (child.kind === 'parent' && child.logicalType === 'struct') {
        childRows.set(child.id, await this.takeStructRowsByPage(child, fragment, selectedRows, signal));
      } else if (child.kind === 'repeated' &&
          isListLogicalType(child.logicalType)) {
        childRows.set(child.id, await this.takeListRowsByPage(child, fragment, selectedRows, signal));
      } else if (child.kind === 'repeated' && child.logicalType === 'map') {
        childRows.set(child.id, await this.takeMapRowsByPage(child, fragment, selectedRows, signal));
      } else {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Page-directed Struct selection requires scalar, Struct, List, or Map fields');
      }
    }

    const validities = new Map<number, Map<bigint, boolean>>();
    for (const childResult of childRows.values()) {
      for (const [structId, childValidity] of childResult.validities) {
        let combined = validities.get(structId);
        if (combined === undefined) {
          combined = new Map();
          validities.set(structId, combined);
        }
        for (const [row, isValid] of childValidity) {
          const existing = combined.get(row);
          if (existing !== undefined && existing !== isValid) {
            throw new LanceError('CORRUPT_FILE', 'Struct child columns have different parent validity levels');
          }
          combined.set(row, isValid);
        }
      }
    }

    const values = new Map<bigint, LanceScanValue>();
    for (const row of selectedRows.keys()) {
      const parentValid = validities.get(field.id)?.get(row);
      if (structFieldNeedsValidity(field, this.manifest.fields) && parentValid === undefined) {
        throw new LanceError('CORRUPT_FILE', 'Struct selection is missing parent validity for a selected row');
      }
      if (parentValid === false) {
        values.set(row, null);
        continue;
      }
      const structValue: Record<string, LanceScanValue> = {};
      for (const child of children) {
        const childValue = childRows.get(child.id)?.values.get(row);
        if (childValue === undefined) {
          throw new LanceError('CORRUPT_FILE', 'Struct selection did not produce every selected child value');
        }
        structValue[child.name] = childValue;
      }
      values.set(row, structValue);
    }
    return { values, validities };
  }

  private async fillTakeColumnsByPage(
    fields: readonly LanceManifest['fields'][number][],
    slotsByIndex: ReadonlyMap<bigint, readonly number[]>,
    columns: LanceScanValue[][],
    options: ScanPrimitiveColumnOptions,
    preselectedByFragment?: ReadonlyMap<number, ReadonlyMap<bigint, readonly number[]>>,
  ): Promise<void> {
    let selectedByFragment = preselectedByFragment;
    if (selectedByFragment === undefined) {
      const requested = [...slotsByIndex.entries()].sort(([left], [right]) =>
        left < right ? -1 : left > right ? 1 : 0);
      const mapped = new Map<number, Map<bigint, readonly number[]>>();
      let requestIndex = 0;
      let visibleOffset = 0n;

      for (let fragmentIndex = 0; fragmentIndex < this.manifest.fragments.length; fragmentIndex += 1) {
        options.signal?.throwIfAborted();
        const fragment = this.manifest.fragments[fragmentIndex]!;
        const deletedRows = await this.readDeletionVector(fragment, options.signal);
        const fragmentVisibleRows = fragment.physicalRows - deletedRows.cardinality;
        if (fragmentVisibleRows < 0n) {
          throw new LanceError('CORRUPT_FILE', 'Fragment deletion count exceeds its physical rows');
        }
        const fragmentEnd = visibleOffset + fragmentVisibleRows;
        const selected = new Map<bigint, readonly number[]>();
        let physicalOffset = 0n;
        let localVisibleOffset = 0n;
        while (requestIndex < requested.length && requested[requestIndex]![0] < fragmentEnd) {
          const [rowIndex, slots] = requested[requestIndex]!;
          if (rowIndex < visibleOffset) {
            throw new LanceError('CORRUPT_FILE', 'Visible row selection crossed fragment boundaries');
          }
          const targetOffset = rowIndex - visibleOffset;
          if (deletedRows.cardinality === 0n) {
            selected.set(targetOffset, slots);
            requestIndex += 1;
            continue;
          }
          while (physicalOffset < fragment.physicalRows) {
            if (!deletedRows.has(physicalOffset)) {
              if (localVisibleOffset === targetOffset) break;
              localVisibleOffset += 1n;
            }
            physicalOffset += 1n;
          }
          if (physicalOffset >= fragment.physicalRows || deletedRows.has(physicalOffset)) {
            throw new LanceError('CORRUPT_FILE', 'Visible row selection has no physical row address');
          }
          selected.set(physicalOffset, slots);
          physicalOffset += 1n;
          localVisibleOffset += 1n;
          requestIndex += 1;
        }
        if (selected.size > 0) mapped.set(fragmentIndex, selected);
        visibleOffset = fragmentEnd;
      }
      if (requestIndex !== requested.length) {
        throw new LanceError('CORRUPT_FILE', 'Visible row selection exceeds the fragment row counts');
      }
      selectedByFragment = mapped;
    }

    for (const [fragmentIndex, selected] of selectedByFragment) {
      options.signal?.throwIfAborted();
      const fragment = this.manifest.fragments[fragmentIndex]!;
      for (let fieldIndex = 0; fieldIndex < fields.length; fieldIndex += 1) {
        options.signal?.throwIfAborted();
        const field = fields[fieldIndex]!;
        const output = columns[fieldIndex]!;
        if (field.kind === 'parent') {
          const selectedValues = await this.takeStructRowsByPage(
            field,
            fragment,
            selected,
            options.signal,
          );
          for (const [rowOffset, slots] of selected) {
            const value = selectedValues.values.get(rowOffset);
            if (value === undefined) {
              throw new LanceError('CORRUPT_FILE', 'Struct selection did not produce a requested row');
            }
            for (const slot of slots) output[slot] = value;
          }
          continue;
        }
        const overlayValues = await this.readOverlayValues(fragment, field, options.signal);
        const needsPageRead = new Map<bigint, readonly number[]>();
        for (const [rowOffset, slots] of selected) {
          if (overlayValues.has(rowOffset)) {
            const value = overlayValues.get(rowOffset)! as LanceScanValue;
            for (const slot of slots) output[slot] = value;
          } else {
            needsPageRead.set(rowOffset, slots);
          }
        }
        if (needsPageRead.size === 0) continue;

        if (field.kind === 'repeated') {
          const selectedValues = field.logicalType === 'map'
            ? (await this.takeMapRowsByPage(field, fragment, needsPageRead, options.signal)).values
            : (await this.takeListRowsByPage(field, fragment, needsPageRead, options.signal)).values;
          for (const [rowOffset, slots] of needsPageRead) {
            const value = selectedValues.get(rowOffset);
            if (value === undefined) {
              throw new LanceError('CORRUPT_FILE', 'List selection did not produce a requested row');
            }
            for (const slot of slots) output[slot] = value;
          }
          continue;
        }

        const dataFile = fragment.files.find((candidate) => candidate.fieldIds.includes(field.id));
        if (dataFile === undefined) {
          for (const slots of needsPageRead.values()) {
            for (const slot of slots) output[slot] = null;
          }
          continue;
        }
        const mappingIndex = dataFile.fieldIds.indexOf(field.id);
        const columnIndex = dataFile.columnIndices[mappingIndex];
        if (mappingIndex < 0 || columnIndex === undefined || columnIndex < 0) {
          throw new LanceError('CORRUPT_FILE', 'Primitive field has no direct data column');
        }
        const file = await this.openDataFile(dataFile);
        try {
          const reader = await this.openDataFileReader(file, options.signal);
          if (reader.numRows !== fragment.physicalRows) {
            throw new LanceError('CORRUPT_FILE', 'Data file row count does not match its fragment');
          }
          const storedField = reader.schema.fields.find((candidate) => candidate.id === field.id);
          if (storedField === undefined || storedField.kind !== field.kind ||
            storedField.parentId !== field.parentId || storedField.logicalType !== field.logicalType ||
            storedField.nullable !== field.nullable || !fixedSizeListItemNullabilityMatches(field, storedField)) {
            throw new LanceError('CORRUPT_FILE', 'Data file schema does not match its manifest field');
          }
          const column = await reader.readColumn(columnIndex);
          let pageStart = 0n;
          for (let pageIndex = 0; pageIndex < column.pages.length; pageIndex += 1) {
            options.signal?.throwIfAborted();
            const page = column.pages[pageIndex]!;
            const logicalRows = lancePageLogicalRowCount(page);
            const pageEnd = pageStart + logicalRows;
            const selectedRows = [...needsPageRead.entries()].filter(([rowOffset]) =>
              rowOffset >= pageStart && rowOffset < pageEnd);
            if (selectedRows.length > 0) {
              if (logicalRows > BigInt(Number.MAX_SAFE_INTEGER)) {
                throw new LanceError('UNSUPPORTED_FEATURE', 'Selected Lance page is too large for this runtime');
              }
              const values = fixedSizeListType(field.logicalType) === undefined
                ? await reader.decodePrimitivePage(
                  columnIndex,
                  pageIndex,
                  page,
                  field.logicalType,
                )
                : await readFixedSizeListPage(reader, columnIndex, pageIndex, page, field.logicalType);
              if (BigInt(values.length) !== logicalRows) {
                throw new LanceError('CORRUPT_FILE', 'Decoded page row count does not match its metadata');
              }
              for (const [rowOffset, slots] of selectedRows) {
                const localOffset = Number(rowOffset - pageStart);
                const value = values instanceof DenseFloatPage ? values.row(localOffset) : values[localOffset];
                if (value === undefined) {
                  throw new LanceError('CORRUPT_FILE', 'Selected row is outside its decoded page');
                }
                for (const slot of slots) output[slot] = value;
              }
            }
            pageStart = pageEnd;
          }
          if (pageStart !== fragment.physicalRows) {
            throw new LanceError('CORRUPT_FILE', 'Data file page rows do not match its fragment');
          }
        } finally {
          await file.close?.();
        }
      }
    }
  }

  private async readSelectedRowsByVisibleIndices(
    rowIndices: readonly bigint[],
    fields: readonly LanceManifest['fields'][number][],
    options: ScanPrimitiveColumnOptions,
    knownRowCount?: bigint,
    canTakeByPage?: boolean,
  ): Promise<LanceScanValue[][]> {
    const columns = fields.map(() => new Array<LanceScanValue>(rowIndices.length));
    if (rowIndices.length === 0) return columns;
    const rowCount = knownRowCount ?? await this.countRows(options);
    const slotsByIndex = new Map<bigint, number[]>();
    let lastIndex = -1n;
    for (let slot = 0; slot < rowIndices.length; slot += 1) {
      const rowIndex = rowIndices[slot]!;
      if (rowIndex < 0n) {
        throw new LanceError('INVALID_ARGUMENT', 'Lance row indices must be non-negative');
      }
      if (rowIndex >= rowCount) {
        throw new LanceError('INVALID_ARGUMENT', `Lance row index ${rowIndex} exceeds the visible row count`);
      }
      const slots = slotsByIndex.get(rowIndex) ?? [];
      slots.push(slot);
      slotsByIndex.set(rowIndex, slots);
      if (rowIndex > lastIndex) lastIndex = rowIndex;
    }

    if (canTakeByPage ?? this.canTakeFieldsByPage(fields)) {
      await this.fillTakeColumnsByPage(fields, slotsByIndex, columns, options);
    } else {
      const iterators = fields.map((field) => this.scanFieldValues(field, options)[Symbol.asyncIterator]());
      try {
        for (let rowIndex = 0n; rowIndex <= lastIndex; rowIndex += 1n) {
          options.signal?.throwIfAborted();
          const next = await Promise.all(iterators.map((iterator) => iterator.next()));
          if (next.every((result) => result.done)) {
            throw new LanceError('CORRUPT_FILE', 'Lance row scans ended before a requested row index');
          }
          if (next.some((result) => result.done)) {
            throw new LanceError('CORRUPT_FILE', 'Selected Lance columns have different row counts');
          }
          const slots = slotsByIndex.get(rowIndex);
          if (slots !== undefined) {
            for (let column = 0; column < columns.length; column += 1) {
              for (const slot of slots) columns[column]![slot] = next[column]!.value;
            }
          }
        }
      } finally {
        await Promise.all(iterators.map(async (iterator) => {
          await iterator.return?.();
        }));
      }
    }
    if (columns.some((column) => column.some((value) => value === undefined))) {
      throw new LanceError('CORRUPT_FILE', 'Lance row selection did not produce every requested value');
    }
    return columns;
  }

  /** Reads rows by their zero-based visible table indices in request order. */
  async take(
    rowIndices: readonly (bigint | number)[],
    fieldIds: readonly number[],
    options: ScanPrimitiveColumnOptions = {},
  ): Promise<RecordBatch> {
    if (fieldIds.length === 0) {
      throw new LanceError('INVALID_ARGUMENT', 'Arrow row selection requires at least one field id');
    }
    const ids = new Set<number>();
    const fields = fieldIds.map((id) => {
      if (ids.has(id)) throw new LanceError('INVALID_ARGUMENT', `Duplicate field id ${id} in Arrow row selection`);
      ids.add(id);
      const field = scanField(this.manifest.fields, id);
      if (field === undefined) throw new LanceError('INVALID_ARGUMENT', `Lance dataset has no field id ${id}`);
      return field;
    });
    const jsonOutput = resolveJsonOutput(options.jsonOutput);
    const arrowFields = fields.map((field) =>
      makeField(
        field.name,
        arrowFieldTypeForJsonOutput(field, this.manifest.fields, jsonOutput),
        field.nullable || hasNullableStructAncestor(field, this.manifest.fields),
        arrowFieldOutputMetadata(field, jsonOutput),
      ));
    const schema = makeSchema(arrowFields);
    const normalizedIndices = rowIndices.map((value) => {
      if (typeof value === 'bigint') {
        if (value < 0n) throw new LanceError('INVALID_ARGUMENT', 'Lance row indices must be non-negative');
        return value;
      }
      if (!Number.isSafeInteger(value) || value < 0) {
        throw new LanceError('INVALID_ARGUMENT', 'Lance row indices must be non-negative safe integers or bigint values');
      }
      return BigInt(value);
    });
    const columns = await this.readSelectedRowsByVisibleIndices(normalizedIndices, fields, options);
    const vectors = columns.map((values, index) =>
      makeArrowFieldVector(values, fields[index]!, this.manifest.fields, jsonOutput));
    return makeArrowRecordBatch(schema, vectors, normalizedIndices.length);
  }

  private async searchFilterAddresses(options: {
    readonly predicate?: LanceScalarPredicate;
    readonly filter?: LanceScalarPredicateExpression;
    readonly signal?: AbortSignal;
  }): Promise<ReadonlySet<bigint> | undefined> {
    if (options.predicate !== undefined && options.filter !== undefined) {
      throw new LanceError('INVALID_ARGUMENT', 'Search accepts either a predicate or a filter expression');
    }
    if (options.predicate === undefined && options.filter === undefined) return undefined;
    const expression = options.filter ?? { kind: 'predicate' as const, predicate: options.predicate! };
    const fieldId = lanceScalarPredicateExpressionLeaves(expression)[0]!.predicate.fieldId;
    const addresses = new Set<bigint>();
    let fragmentIndex = 0;
    let fragment: LanceManifestFragment | undefined;
    let visibleStart = 0n;
    let visibleEnd = 0n;
    let deleted: bigint[] = [];
    let deletedBefore = 0;
    const scanOptions: ScanBatchesOptions = {
      filter: expression,
      ...(options.signal === undefined ? {} : { signal: options.signal }),
    };
    for await (const { rowIndices } of this.scanBatchesWithRowIndices([fieldId], scanOptions)) {
      for (const rowIndex of rowIndices) {
        while (fragment === undefined || rowIndex >= visibleEnd) {
          visibleStart = visibleEnd;
          fragment = this.manifest.fragments[fragmentIndex++];
          if (fragment === undefined || fragment.id > 0xffff_ffffn || fragment.physicalRows > 0x1_0000_0000n) {
            throw new LanceError('CORRUPT_FILE', 'Search filter returned an invalid row index');
          }
          const vector = await this.getFragmentDeletionVector(fragment.id, scanOptions);
          deleted = [...vector.values()].sort((left, right) => left < right ? -1 : left > right ? 1 : 0);
          deletedBefore = 0;
          visibleEnd = visibleStart + fragment.physicalRows - vector.cardinality;
        }
        let offset = rowIndex - visibleStart + BigInt(deletedBefore);
        while (deletedBefore < deleted.length && deleted[deletedBefore]! <= offset) {
          deletedBefore += 1;
          offset += 1n;
        }
        if (offset >= fragment.physicalRows) {
          throw new LanceError('CORRUPT_FILE', 'Search filter returned an invalid row offset');
        }
        addresses.add((fragment.id << 32n) | offset);
      }
    }
    return addresses;
  }

  /** Rank the union of filtered text and vector candidates using reciprocal rank fusion. */
  async searchHybrid(
    query: LanceHybridQuery,
    options: LanceHybridSearchOptions = {},
  ): Promise<RecordBatch> {
    if (query?.text == null || query.vector == null || !Number.isSafeInteger(query.text.fieldId) ||
        !Number.isSafeInteger(query.vector.fieldId) || options === null || typeof options !== 'object') {
      throw new LanceError('INVALID_ARGUMENT', 'Hybrid search requires text and vector queries with field ids');
    }
    options.signal?.throwIfAborted();
    const { k = 10, candidateLimit = k, rrfK = 60 } = options;
    if (!Number.isSafeInteger(k) || k < 1 || k > 1_000_000 ||
        !Number.isSafeInteger(candidateLimit) || candidateLimit < k || candidateLimit > 1_000_000) {
      throw new LanceError('INVALID_ARGUMENT', 'Hybrid search requires 1 <= k <= candidateLimit <= 1000000');
    }
    if (!Number.isSafeInteger(rrfK) || rrfK < 0 || rrfK > 1_000_000) {
      throw new LanceError('INVALID_ARGUMENT', 'Hybrid search rrfK must be an integer from 0 through 1000000');
    }
    const fieldIds = options.fieldIds === undefined
      ? this.manifest.fields.filter((field) => field.parentId === -1).map((field) => field.id)
      : options.fieldIds;
    if (!Array.isArray(fieldIds) || fieldIds.length === 0 || new Set(fieldIds).size !== fieldIds.length) {
      throw new LanceError('INVALID_ARGUMENT', 'Hybrid search requires distinct output field ids');
    }
    for (const id of fieldIds) {
      const field = scanField(this.manifest.fields, id);
      if (field === undefined || ['_score', '_distance', '_relevance_score'].includes(field.name)) {
        throw new LanceError('INVALID_ARGUMENT', 'Hybrid search requires valid, non-reserved output fields');
      }
    }
    const values = vectorQueryValues(query.vector.query);
    const addresses = await this.searchFilterAddresses(options);
    const io = options.signal === undefined ? {} : { signal: options.signal };
    const text = await this.searchFtsCandidates(query.text.fieldId, query.text.query,
      { ...io, k: candidateLimit, fieldIds }, addresses);
    const vectors = await this.searchVectorCandidates(query.vector.fieldId, values,
      { ...options, k: candidateLimit, fieldIds }, true, addresses);
    options.signal?.throwIfAborted();
    const hits = fuseLanceRanks(text.pageCandidates, vectors.candidates, vectors.selectedIndices, k, rrfK);
    const rows = await this.take(hits.map((hit) => hit.rowIndex), fieldIds, io);
    const fields = [...rows.schema.fields, makeField('_score', 'float32', true),
      makeField('_distance', 'float32', true), makeField('_relevance_score', 'float64', false)];
    const columns: ArrowVector[] = rows.schema.fields.map((_, index) => rows.getChildAt(index)!);
    columns.push(
      vectorFromArray(hits.map((hit) => hit.score), 'float32'),
      vectorFromArray(hits.map((hit) => hit.distance), 'float32'),
      vectorFromArray(hits.map((hit) => hit.relevance), 'float64'),
    );
    return makeArrowRecordBatch(makeSchema(fields), columns, hits.length);
  }

  /** Searches a text field and returns the highest-scoring projected rows. */
  async searchFts(
    fieldId: number,
    query: LanceFtsQuery,
    options: LanceFtsSearchOptions = {},
  ): Promise<RecordBatch> {
    const page = await this.searchFtsPage(fieldId, query, options);
    return page.batch;
  }

  /** Searches a text field and returns one page with an opaque continuation cursor. */
  async searchFtsPage(
    fieldId: number,
    query: LanceFtsQuery,
    options: LanceFtsSearchPageOptions = {},
  ): Promise<LanceFtsSearchPage> {
    const { pageCandidates, fieldIds, nextCursor } = await this.searchFtsCandidates(fieldId, query, options);
    const selectedRows = await this.take(
      pageCandidates.map((candidate) => candidate.rowIndex),
      fieldIds,
      options.signal === undefined ? {} : { signal: options.signal },
    );
    const scoreField = makeField('_score', 'float32', false);
    const arrowFields = [...selectedRows.schema.fields, scoreField];
    const arrowSchema = makeSchema(arrowFields);
    const vectors: ArrowVector<ArrowDataType>[] = [];
    for (let index = 0; index < selectedRows.numCols; index += 1) {
      const vector = selectedRows.getChildAt(index);
      if (vector === null) throw new LanceError('INTERNAL_ERROR', 'Selected FTS result is missing an output column');
      vectors.push(vector as ArrowVector<ArrowDataType>);
    }
    vectors.push(vectorFromArray(pageCandidates.map((candidate) => candidate.score), 'float32') as ArrowVector<ArrowDataType>);
    return {
      batch: makeArrowRecordBatch(arrowSchema, vectors, pageCandidates.length),
      ...(nextCursor === undefined ? {} : { nextCursor }),
    };
  }

  private async searchFtsCandidates(
    fieldId: number,
    query: LanceFtsQuery,
    options: LanceFtsSearchPageOptions,
    preparedFilterAddresses?: ReadonlySet<bigint>,
  ) {
    const field = this.manifest.fields.find((candidate) => candidate.id === fieldId);
    if (field === undefined || field.kind !== 'leaf' || field.parentId !== -1 ||
        (field.logicalType !== 'string' && field.logicalType !== 'large_string')) {
      throw new LanceError('INVALID_ARGUMENT', `Lance field ${fieldId} is not a top-level text field`);
    }
    if (this.manifest.fragmentTreePresent) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'FTS search currently requires a flat manifest');
    }
    type ParsedFtsQuery =
      | { readonly kind: 'match'; readonly terms: string; readonly operator: 'and' | 'or'; readonly boost: number }
      | { readonly kind: 'phrase'; readonly terms: string; readonly slop: number }
      | {
        readonly kind: 'boolean';
        readonly must: readonly ParsedFtsQuery[];
        readonly should: readonly ParsedFtsQuery[];
        readonly mustNot: readonly ParsedFtsQuery[];
      }
      | {
        readonly kind: 'boost';
        readonly positive: ParsedFtsQuery;
        readonly negative: ParsedFtsQuery;
        readonly negativeBoost: number;
      };
    let queryNodeCount = 0;
    const queryTexts: string[] = [];
    const invalidQuery = (message: string): never => {
      throw new LanceError('INVALID_ARGUMENT', message);
    };
    const queryObject = (value: unknown, label: string): Record<string, unknown> => {
      if (value === null || typeof value !== 'object' || Array.isArray(value)) {
        return invalidQuery(`FTS ${label} must be an object`);
      }
      return value as Record<string, unknown>;
    };
    const onlyKeys = (value: Record<string, unknown>, keys: readonly string[], label: string): void => {
      if (Object.keys(value).some((key) => !keys.includes(key))) {
        invalidQuery(`FTS ${label} contains an unsupported property`);
      }
    };
    const parseQuery = (value: unknown, depth = 0): ParsedFtsQuery => {
      queryNodeCount += 1;
      if (depth > 64 || queryNodeCount > 1024) {
        return invalidQuery('FTS query exceeds the maximum nesting depth or clause count');
      }
      const root = queryObject(value, 'query');
      const variants = ['match', 'phrase', 'boolean', 'boost'].filter((key) =>
        Object.prototype.hasOwnProperty.call(root, key));
      if (variants.length !== 1 || Object.keys(root).length !== 1) {
        return invalidQuery('FTS query must contain exactly one supported query clause');
      }
      const variant = variants[0]!;
      if (variant === 'match') {
        const match = queryObject(root.match, 'match query');
        onlyKeys(match, ['terms', 'operator', 'boost'], 'match query');
        if (typeof match.terms !== 'string') return invalidQuery('FTS match terms must be a string');
        if (match.operator !== undefined && typeof match.operator !== 'string') {
          return invalidQuery('FTS match operator must be and or or');
        }
        const operator = (match.operator ?? 'or' as string).toLowerCase();
        if (operator !== 'and' && operator !== 'or') {
          return invalidQuery('FTS match operator must be and or or');
        }
        const boost = match.boost ?? 1;
        if (typeof boost !== 'number' || !Number.isFinite(boost) || boost < 0) {
          return invalidQuery('FTS match boost must be a finite non-negative number');
        }
        queryTexts.push(match.terms);
        return { kind: 'match', terms: match.terms, operator, boost };
      }
      if (variant === 'phrase') {
        const phrase = queryObject(root.phrase, 'phrase query');
        onlyKeys(phrase, ['terms', 'slop'], 'phrase query');
        if (typeof phrase.terms !== 'string') return invalidQuery('FTS phrase terms must be a string');
        const slop = phrase.slop ?? 0;
        if (typeof slop !== 'number' || !Number.isSafeInteger(slop) || slop < 0 || slop > 0xffff_ffff) {
          return invalidQuery('FTS phrase slop must be a uint32');
        }
        queryTexts.push(phrase.terms);
        return { kind: 'phrase', terms: phrase.terms, slop };
      }
      if (variant === 'boolean') {
        const clause = queryObject(root.boolean, 'boolean query');
        onlyKeys(clause, ['must', 'should', 'mustNot'], 'boolean query');
        const parseList = (value: unknown, label: string): ParsedFtsQuery[] => {
          if (!Array.isArray(value)) return invalidQuery(`FTS boolean ${label} must be an array`);
          return value.map((item) => parseQuery(item, depth + 1));
        };
        const must = parseList(clause.must, 'must');
        const should = parseList(clause.should, 'should');
        const mustNot = parseList(clause.mustNot, 'mustNot');
        if (must.length === 0 && should.length === 0) {
          return invalidQuery('FTS boolean queries require at least one must or should clause');
        }
        return { kind: 'boolean', must, should, mustNot };
      }
      const clause = queryObject(root.boost, 'boost query');
      onlyKeys(clause, ['positive', 'negative', 'negativeBoost'], 'boost query');
      const negativeBoost = clause.negativeBoost ?? 0.5;
      if (typeof negativeBoost !== 'number' || !Number.isFinite(negativeBoost) || negativeBoost < 0) {
        return invalidQuery('FTS negative boost must be a finite non-negative number');
      }
      return {
        kind: 'boost',
        positive: parseQuery(clause.positive, depth + 1),
        negative: parseQuery(clause.negative, depth + 1),
        negativeBoost,
      };
    };
    const parsedQuery = parseQuery(query);
    const queryHasPhrase = (node: ParsedFtsQuery): boolean => {
      if (node.kind === 'phrase') return true;
      if (node.kind === 'boolean') {
        return [...node.must, ...node.should, ...node.mustNot].some(queryHasPhrase);
      }
      if (node.kind === 'boost') return queryHasPhrase(node.positive) || queryHasPhrase(node.negative);
      return false;
    };
    const includesPhrase = queryHasPhrase(parsedQuery);
    const k = options.k ?? 10;
    if (!Number.isSafeInteger(k) || k < 1 || k > 1_000_000) {
      throw new LanceError('INVALID_ARGUMENT', 'FTS search k must be a positive integer no greater than 1000000');
    }
    const fieldIds = options.fieldIds ?? this.manifest.fields
      .filter((candidate) => candidate.parentId === -1)
      .map((candidate) => candidate.id);
    if (fieldIds.length === 0) throw new LanceError('INVALID_ARGUMENT', 'FTS search requires at least one output field id');
    const seenFieldIds = new Set<number>();
    for (const outputFieldId of fieldIds) {
      if (seenFieldIds.has(outputFieldId)) {
        throw new LanceError('INVALID_ARGUMENT', `Duplicate field id ${outputFieldId} in FTS search output`);
      }
      seenFieldIds.add(outputFieldId);
      if (this.manifest.fields.find((candidate) => candidate.id === outputFieldId)?.name === '_score') {
        throw new LanceError('INVALID_ARGUMENT', 'FTS search output cannot include a field named _score');
      }
    }
    const fingerprint = await fingerprintLanceFtsSearch({
      manifestPath: this.manifestPath,
      datasetVersion: this.version,
      fieldId,
      query: parsedQuery,
      fieldIds,
      filter: options.filter ?? (options.predicate === undefined ? undefined : { kind: 'predicate', predicate: options.predicate }),
    });
    const searchAfter = decodeLanceFtsSearchAfter(options.searchAfter, fingerprint);
    const filterAddresses = preparedFilterAddresses ?? await this.searchFilterAddresses(options);

    const indexMetadata = [...this.indices]
      .filter((metadata) => metadata.datasetVersion <= this.version && metadata.fields.includes(fieldId) &&
        isLanceInvertedIndexDetails(metadata.details?.typeUrl))
      .sort((left, right) => left.datasetVersion > right.datasetVersion ? -1 :
        left.datasetVersion < right.datasetVersion ? 1 : 0)[0];
    const indexSnapshotMatches = indexMetadata !== undefined;
    const indexData = indexMetadata === undefined
      ? undefined
      : await readLanceFtsIndex(this.storage, this.manifest, indexMetadata, queryTexts, {
        ...(options.signal === undefined ? {} : { signal: options.signal }),
        ...(this.compressionCodecs === undefined ? {} : { compressionCodecs: this.compressionCodecs }),
        enableUnstableFileVersion23: this.enableUnstableFileVersion23,
        includePositions: includesPhrase,
      });
    const tokenizer: LanceFtsTokenizerOptions & { readonly baseTokenizer: 'simple' } = {
      baseTokenizer: 'simple',
      language: 'English',
      stem: true,
      removeStopWords: true,
      maxTokenLength: 40,
      lowerCase: true,
      asciiFolding: true,
    };
    const activeTokenizer = indexData?.tokenizer ?? tokenizer;
    type PreparedFtsQuery =
      | { readonly kind: 'match'; readonly terms: readonly string[]; readonly operator: 'and' | 'or'; readonly boost: number }
      | {
        readonly kind: 'phrase';
        readonly terms: readonly { readonly text: string; readonly position: number }[];
        readonly slop: number;
      }
      | {
        readonly kind: 'boolean';
        readonly must: readonly PreparedFtsQuery[];
        readonly should: readonly PreparedFtsQuery[];
        readonly mustNot: readonly PreparedFtsQuery[];
      }
      | {
        readonly kind: 'boost';
        readonly positive: PreparedFtsQuery;
        readonly negative: PreparedFtsQuery;
        readonly negativeBoost: number;
      };
    const prepareQuery = (node: ParsedFtsQuery): PreparedFtsQuery => {
      if (node.kind === 'match') {
        return {
          kind: 'match',
          terms: tokenizeLanceBaseText(node.terms, activeTokenizer).map((token) => token.text),
          operator: node.operator,
          boost: node.boost,
        };
      }
      if (node.kind === 'phrase') {
        return {
          kind: 'phrase',
          terms: tokenizeLanceBaseText(node.terms, activeTokenizer)
            .map((token) => ({ text: token.text, position: token.position })),
          slop: node.slop,
        };
      }
      if (node.kind === 'boolean') {
        return {
          kind: 'boolean',
          must: node.must.map(prepareQuery),
          should: node.should.map(prepareQuery),
          mustNot: node.mustNot.map(prepareQuery),
        };
      }
      return {
        kind: 'boost',
        positive: prepareQuery(node.positive),
        negative: prepareQuery(node.negative),
        negativeBoost: node.negativeBoost,
      };
    };
    const preparedQuery = prepareQuery(parsedQuery);
    const collectQueryTerms = (node: PreparedFtsQuery, terms: Set<string>): void => {
      if (node.kind === 'match') {
        for (const term of node.terms) terms.add(term);
      } else if (node.kind === 'phrase') {
        for (const term of node.terms) terms.add(term.text);
      } else if (node.kind === 'boolean') {
        for (const child of [...node.must, ...node.should, ...node.mustNot]) collectQueryTerms(child, terms);
      } else {
        collectQueryTerms(node.positive, terms);
        collectQueryTerms(node.negative, terms);
      }
    };
    const queryTermSet = new Set<string>();
    collectQueryTerms(preparedQuery, queryTermSet);
    const queryTerms = indexData?.queryTerms ?? [...queryTermSet];
    const documentFrequencies = new Map<string, bigint>(queryTerms.map((term) => [term, 0n]));
    const candidates: {
      readonly rowIndex: bigint;
      readonly rowAddress: bigint;
      readonly documentLength: number;
      readonly termFrequencies: ReadonlyMap<string, number>;
      readonly positionsByToken: ReadonlyMap<string, readonly number[]>;
    }[] = [];
    const flatRows: { readonly rowIndex: bigint; readonly rowAddress: bigint }[] = [];
    let documentCount = 0n;
    let totalTokens = 0n;
    const matchesPhrase = (
      terms: readonly { readonly text: string; readonly position: number }[],
      positionsByToken: ReadonlyMap<string, readonly number[]>,
      slop: number,
    ): boolean => {
      if (terms.length === 0) return false;
      const positions = terms.map((term) => positionsByToken.get(term.text) ?? []);
      if (positions.some((values) => values.length === 0)) return false;
      const countsByToken = new Map<string, Map<number, number>>();
      for (let index = 0; index < terms.length; index += 1) {
        const token = terms[index]!.text;
        if (countsByToken.has(token)) continue;
        const counts = new Map<number, number>();
        for (const position of positionsByToken.get(token) ?? []) {
          counts.set(position, (counts.get(position) ?? 0) + 1);
        }
        countsByToken.set(token, counts);
      }
      if (slop === 0) {
        const offsets = new Set(positions[0]!.map((position) => position - terms[0]!.position));
        for (const offset of offsets) {
          const required = new Map<string, Map<number, number>>();
          for (const term of terms) {
            const target = term.position + offset;
            const byPosition = required.get(term.text) ?? new Map<number, number>();
            byPosition.set(target, (byPosition.get(target) ?? 0) + 1);
            required.set(term.text, byPosition);
          }
          if ([...required].every(([token, byPosition]) => [...byPosition].every(([position, count]) =>
            (countsByToken.get(token)?.get(position) ?? 0) >= count))) return true;
        }
        return false;
      }

      const cursors = terms.map((term, index) => ({
        queryPosition: term.position, positions: positions[index]!, index: 0,
      })).sort((left, right) => left.queryPosition - right.queryPosition);
      const relative = (index: number): number | undefined => {
        const cursor = cursors[index]!;
        const position = cursor.positions[cursor.index];
        return position === undefined ? undefined : position - cursor.queryPosition;
      };
      const advance = (index: number, target: number): void => {
        const cursor = cursors[index]!;
        let low = cursor.index + 1;
        let high = cursor.positions.length;
        while (low < high) {
          const middle = Math.floor((low + high) / 2);
          if (cursor.positions[middle]! - cursor.queryPosition < target) low = middle + 1;
          else high = middle;
        }
        cursor.index = low;
      };
      let index = 0;
      while (index + 1 < cursors.length) {
        const left = relative(index);
        const right = relative(index + 1);
        if (left === undefined || right === undefined) return false;
        if (right < left) advance(index + 1, left);
        else if (right > left + slop) {
          advance(index, right - slop);
          index = Math.max(0, index - 1);
        } else index += 1;
      }
      return true;
    };
    const matchesQuery = (
      node: PreparedFtsQuery,
      termFrequencies: ReadonlyMap<string, number>,
      positionsByToken: ReadonlyMap<string, readonly number[]>,
    ): boolean => {
      if (node.kind === 'match') {
        const matchedTerms = node.terms.filter((term) => termFrequencies.has(term)).length;
        return node.terms.length > 0 && (node.operator === 'and'
          ? matchedTerms === node.terms.length
          : matchedTerms > 0);
      }
      if (node.kind === 'phrase') return matchesPhrase(node.terms, positionsByToken, node.slop);
      if (node.kind === 'boost') return matchesQuery(node.positive, termFrequencies, positionsByToken);
      if (node.must.some((child) => !matchesQuery(child, termFrequencies, positionsByToken)) ||
          node.mustNot.some((child) => matchesQuery(child, termFrequencies, positionsByToken))) return false;
      return node.must.length > 0 || node.should.some((child) =>
        matchesQuery(child, termFrequencies, positionsByToken));
    };
    const noPositions = new Map<string, readonly number[]>();
    const recordDocument = (
      rowIndex: bigint,
      rowAddress: bigint,
      documentLength: number,
      termFrequencies: Map<string, number>,
      positionsByToken: ReadonlyMap<string, readonly number[]> = noPositions,
    ): void => {
      if (documentLength === 0) return;
      documentCount += 1n;
      totalTokens += BigInt(documentLength);
      for (const term of termFrequencies.keys()) {
        documentFrequencies.set(term, documentFrequencies.get(term)! + 1n);
      }
      if ((filterAddresses === undefined || filterAddresses.has(rowAddress)) &&
          matchesQuery(preparedQuery, termFrequencies, positionsByToken)) {
        candidates.push({ rowIndex, rowAddress, documentLength, termFrequencies, positionsByToken });
      }
    };
    const processFlatRows = async (): Promise<void> => {
      if (flatRows.length === 0) return;
      const batch = await this.take(
        flatRows.map((row) => row.rowIndex),
        [fieldId],
        options.signal === undefined ? {} : { signal: options.signal },
      );
      const column = batch.getChildAt(0);
      if (column === null) throw new LanceError('INTERNAL_ERROR', 'FTS fallback scan returned no text column');
      for (let index = 0; index < flatRows.length; index += 1) {
        const value = column.get(index);
        if (value !== null && typeof value !== 'string') {
          throw new LanceError('CORRUPT_FILE', 'FTS fallback scan returned a non-string value');
        }
        const tokens = value === null ? [] : tokenizeLanceBaseText(value, activeTokenizer);
        const termFrequencies = new Map<string, number>();
        const positionsByToken = includesPhrase ? new Map<string, number[]>() : undefined;
        for (const token of tokens) {
          if (queryTermSet.has(token.text)) {
            termFrequencies.set(token.text, (termFrequencies.get(token.text) ?? 0) + 1);
            if (positionsByToken === undefined) {
              continue;
            }
            const positions = positionsByToken.get(token.text) ?? [];
            positions.push(token.position);
            positionsByToken.set(token.text, positions);
          }
        }
        const row = flatRows[index]!;
        recordDocument(row.rowIndex, row.rowAddress, tokens.length, termFrequencies, positionsByToken);
      }
      flatRows.length = 0;
    };
    const indexedTerms = indexData === undefined ? [] : queryTerms.map((term) => ({
      term,
      postings: indexData.postingsByToken.get(term),
      positions: includesPhrase ? indexData.positionsByToken.get(term) : undefined,
    }));
    const recordIndexedRow = (
      rowIndex: bigint, rowAddress: bigint, rowId: bigint, documentLength: number,
    ): void => {
      const termFrequencies = new Map<string, number>();
      const positionsByToken = includesPhrase ? new Map<string, readonly number[]>() : undefined;
      for (const { term, postings, positions } of indexedTerms) {
        const frequency = postings?.get(rowId);
        if (frequency === undefined) {
          continue;
        }
        termFrequencies.set(term, frequency);
        const offsets = positions?.get(rowId);
        if (offsets !== undefined) {
          positionsByToken?.set(term, offsets);
        }
      }
      recordDocument(rowIndex, rowAddress, documentLength, termFrequencies, positionsByToken);
    };
    // Without stable IDs the row identity is the physical address already computed below.
    const identityIterator = this.usesStableRowIds
      ? this.scanPrimitiveColumn(-3, options.signal === undefined ? {} : { signal: options.signal })[Symbol.asyncIterator]()
      : undefined;
    const seenRowIds = new Set<bigint>();
    let visibleRowIndex = 0n;
    try {
      for (const fragment of this.manifest.fragments) {
        options.signal?.throwIfAborted();
        if (fragment.id > 0xffff_ffffn || fragment.physicalRows > 0x1_0000_0000n) {
          throw new LanceError('CORRUPT_FILE', 'Lance row address exceeds its fragment or offset range');
        }
        const deletedRows = await this.getFragmentDeletionVector(fragment.id, options.signal === undefined
          ? {}
          : { signal: options.signal });
        const updatedRows = collectLanceOverlayTouchedOffsets(fragment, [fieldId], options.signal);
        const addressPrefix = fragment.id << 32n;

        for (let rowOffset = 0n; rowOffset < fragment.physicalRows; rowOffset += 1n) {
          if (deletedRows.has(rowOffset)) continue;
          options.signal?.throwIfAborted();
          const rowAddress = addressPrefix | rowOffset;
          const identity = identityIterator === undefined ? undefined : await identityIterator.next();
          const rowId: unknown = identity === undefined ? rowAddress : identity.value;
          if (identity?.done || typeof rowId !== 'bigint' || rowId < 0n) {
            throw new LanceError('CORRUPT_FILE', 'FTS scan returned an invalid row identity');
          }
          if (seenRowIds.has(rowId)) throw new LanceError('CORRUPT_FILE', 'FTS scan contains duplicate visible row identities');
          seenRowIds.add(rowId);
          const isIndexed = indexData !== undefined && indexSnapshotMatches &&
            indexData.coveredFragments.has(fragment.id) &&
            !updatedRows.has(rowOffset) && indexData.documentLengths.has(rowId) &&
            (!includesPhrase || indexData.positionsAvailable);
          if (isIndexed) {
            recordIndexedRow(visibleRowIndex, rowAddress, rowId, indexData.documentLengths.get(rowId)!);
          } else {
            flatRows.push({ rowIndex: visibleRowIndex, rowAddress });
            if (flatRows.length === 512) await processFlatRows();
          }
          visibleRowIndex += 1n;
        }
      }
      await processFlatRows();
      if (identityIterator !== undefined && !(await identityIterator.next()).done) {
        throw new LanceError('CORRUPT_FILE', 'FTS identity scan contains rows beyond the manifest fragments');
      }
    } finally {
      await identityIterator?.return?.();
    }

    const float32 = Math.fround;
    const numDocs = float32(Number(documentCount));
    const avgDocumentLength = numDocs === 0 ? 0 : float32(float32(Number(totalTokens)) / numDocs);
    const scoreQuery = (
      node: PreparedFtsQuery,
      termFrequencies: ReadonlyMap<string, number>,
      termScores: ReadonlyMap<string, number>,
      positionsByToken: ReadonlyMap<string, readonly number[]>,
    ): number => {
      if (node.kind === 'match') {
        let score = 0;
        for (const term of node.terms) score = float32(score + (termScores.get(term) ?? 0));
        return float32(score * float32(node.boost));
      }
      if (node.kind === 'phrase') {
        let score = 0;
        for (const term of node.terms) score = float32(score + (termScores.get(term.text) ?? 0));
        return score;
      }
      if (node.kind === 'boost') {
        let score = scoreQuery(node.positive, termFrequencies, termScores, positionsByToken);
        if (matchesQuery(node.negative, termFrequencies, positionsByToken)) {
          const penalty = float32(float32(node.negativeBoost) *
            scoreQuery(node.negative, termFrequencies, termScores, positionsByToken));
          score = float32(score - penalty);
        }
        return score;
      }
      let score = 0;
      for (const child of node.must) {
        score = float32(score + scoreQuery(child, termFrequencies, termScores, positionsByToken));
      }
      for (const child of node.should) {
        if (matchesQuery(child, termFrequencies, positionsByToken)) {
          score = float32(score + scoreQuery(child, termFrequencies, termScores, positionsByToken));
        }
      }
      return score;
    };
    const idfByTerm = new Map<string, number>();
    for (const [term, count] of documentFrequencies) {
      const tokenDocs = float32(Number(count));
      const numerator = float32(float32(numDocs - tokenDocs) + 0.5);
      const denominator = float32(tokenDocs + 0.5);
      idfByTerm.set(term, float32(Math.log(float32(float32(numerator / denominator) + 1))));
    }
    // Keep one extra hit to distinguish a full last page from a page with a successor.
    type Hit = { readonly rowAddress: bigint; readonly rowIndex: bigint; readonly score: number };
    const top = new TopK<Hit>(k + 1, (left, right) =>
      compareLanceFtsSearchOrder(left.score, left.rowAddress, right.score, right.rowAddress));
    for (const candidate of candidates) {
      const termScores = new Map<string, number>();
      const lengthRatio = float32(float32(0.75 * float32(candidate.documentLength)) / avgDocumentLength);
      const documentNorm = float32(1.2 * float32(float32(0.25) + lengthRatio));
      for (const [term, frequency] of candidate.termFrequencies) {
        const tokenFrequency = float32(frequency);
        const documentWeight = float32(float32(float32(2.2 * tokenFrequency) /
          float32(tokenFrequency + documentNorm)));
        termScores.set(term, float32(idfByTerm.get(term)! * documentWeight));
      }
      const score = scoreQuery(preparedQuery, candidate.termFrequencies, termScores, candidate.positionsByToken);
      const { rowIndex, rowAddress } = candidate;
      if (searchAfter !== undefined &&
          compareLanceFtsSearchOrder(score, rowAddress, searchAfter.score, searchAfter.rowAddress) <= 0) {
        continue;
      }
      top.add({ score, rowAddress, rowIndex });
    }
    const scored = top.values();
    const hasMore = scored.length > k;
    const pageCandidates = scored.slice(0, k);
    const nextCursor = hasMore && pageCandidates.length > 0
      ? encodeLanceFtsSearchAfter(pageCandidates[pageCandidates.length - 1]!, fingerprint)
      : undefined;
    return { pageCandidates, fieldIds, nextCursor };
  }

  /** Searches a FixedSizeList vector field and returns the nearest projected rows. */
  async searchVector(
    fieldId: number,
    query: LanceVectorQuery,
    options: LanceVectorSearchOptions = {},
  ): Promise<RecordBatch> {
    const values = vectorQueryValues(query);
    return this.searchVectorInternal(fieldId, values, options, true);
  }

  private vectorIndexCandidates(fieldId: number): LanceIndexMetadata[] {
    return this.indices.filter((metadata) => metadata.indexVersion >= 1 && metadata.indexVersion <= 4 &&
      metadata.datasetVersion <= this.version &&
      metadata.indexFeatureFlags === 0n && metadata.fields.includes(fieldId));
  }

  private async stableVectorRowAddresses(
    metadata: LanceIndexMetadata,
    covered: ReadonlySet<bigint>,
    deletions: ReadonlyMap<bigint, LanceDeletionVector>,
    signal?: AbortSignal,
  ): Promise<(rowId: bigint) => bigint | undefined> {
    const cached = this.vectorRowAddresses?.get(metadata);
    if (cached !== undefined) return cached;

    // Appends only need one range per fragment. Updates can move a stable ID
    // to another fragment, so only live offsets belong in the reverse lookup.
    const ranges: { start: bigint; end: bigint; delta: bigint }[] = [];
    const add = (start: bigint, end: bigint, address: bigint): void => {
      if (start === end) return;
      const delta = address - start;
      const last = ranges.at(-1);
      if (last !== undefined && last.end === start && last.delta === delta) last.end = end;
      else ranges.push({ start, end, delta });
    };
    for (const fragment of this.manifest.fragments) {
      signal?.throwIfAborted();
      if (!covered.has(fragment.id)) continue;
      if (fragment.id > 0xffff_ffffn || fragment.physicalRows > 0x1_0000_0000n) {
        throw new LanceError('CORRUPT_FILE', 'Lance row address exceeds its fragment or offset range');
      }
      const prefix = fragment.id << 32n;
      const deleted = deletions.get(fragment.id)!;
      if (deleted.cardinality === fragment.physicalRows) continue;
      const sequence = fragment.rowIdSequence;
      if (sequence?.kind === 'inline') {
        const ids = parseLanceRowIdSequence(sequence.bytes);
        if (ids.length !== fragment.physicalRows) {
          throw new LanceError('CORRUPT_FILE', 'Lance row-lineage sequence length does not match fragment physical rows');
        }
        if (ids.contiguousStart !== undefined) {
          const first = ids.contiguousStart;
          let start = 0n;
          for (const offset of [...deleted.values()].sort((a, b) => a < b ? -1 : a > b ? 1 : 0)) {
            add(first + start, first + offset, prefix + start);
            start = offset + 1n;
          }
          add(first + start, first + ids.length, prefix + start);
        } else {
          for (let offset = 0n; offset < ids.length; offset += 1n) {
            if (offset > 0n && offset % 8192n === 0n) {
              await new Promise<void>((resolve) => setTimeout(resolve, 0));
              signal?.throwIfAborted();
            }
            if (deleted.has(offset)) continue;
            const id = ids.valueAt(offset);
            add(id, id + 1n, prefix + offset);
          }
        }
      } else {
        const view = LanceDataset.createWriterView(this, { ...this.manifest, fragments: [fragment] });
        let offset = 0n;
        for await (const id of view.scanPrimitiveColumn(-3, signal === undefined ? {} : { signal })) {
          while (deleted.has(offset)) offset += 1n;
          const rowId = rowLineageUint64(id);
          add(rowId, rowId + 1n, prefix + offset);
          offset += 1n;
        }
      }
    }
    ranges.sort((a, b) => a.start < b.start ? -1 : a.start > b.start ? 1 : 0);
    for (let index = 1; index < ranges.length; index += 1) {
      if (ranges[index]!.start < ranges[index - 1]!.end) {
        throw new LanceError('CORRUPT_FILE', 'Vector index coverage contains duplicate live row IDs');
      }
    }
    const resolve = (rowId: bigint): bigint | undefined => {
      let low = 0;
      let high = ranges.length;
      while (low < high) {
        const middle = Math.floor((low + high) / 2);
        const range = ranges[middle]!;
        if (rowId < range.start) high = middle;
        else if (rowId >= range.end) low = middle + 1;
        else return rowId + range.delta;
      }
      return undefined;
    };
    (this.vectorRowAddresses ??= new WeakMap()).set(metadata, resolve);
    return resolve;
  }

  private async scanVectorFragment(
    field: LanceManifest['fields'][number],
    vectorType: FixedSizeListType,
    fragment: LanceManifestFragment,
    deletion: LanceDeletionVector,
    filterAddresses: ReadonlySet<bigint> | undefined,
    signal: AbortSignal | undefined,
    visit: (rowAddress: bigint, vector: readonly number[], visibleOffset: bigint) => void,
  ): Promise<void> {
    const scannedVector = (value: LanceScanValue): readonly number[] | undefined => {
      if (!Array.isArray(value) || value.length !== vectorType.dimension) return undefined;
      if (vectorType.itemType === 'lance.bfloat16') {
        const vector: number[] = [];
        for (const item of value) {
          const number = bfloat16BytesToNumber(item);
          if (number === undefined || !Number.isFinite(number)) return undefined;
          vector.push(number);
        }
        return vector;
      }
      for (const item of value) if (typeof item !== 'number' || !Number.isFinite(item)) return undefined;
      return value as readonly number[];
    };
    if (fragment.id > 0xffff_ffffn || fragment.physicalRows > 0x1_0000_0000n) {
      throw new LanceError('CORRUPT_FILE', 'Lance row address exceeds its fragment or offset range');
    }
    signal?.throwIfAborted();
    const overlay = await this.readOverlayValues(fragment, field, signal);
    const base = fragment.id << 32n;
    let rowOffset = 0n;
    let visibleOffset = 0n;
    const scratch = new Array<number>(vectorType.dimension);
    for await (const page of this.readFixedSizeListPages(field, fragment, signal)) {
      for (let row = 0; row < page.length; row += 1, rowOffset += 1n) {
        if (deletion.has(rowOffset)) continue;
        const rowAddress = base | rowOffset;
        if (filterAddresses === undefined || filterAddresses.has(rowAddress)) {
          const replacement = overlay.get(rowOffset);
          const vector = replacement !== undefined ? scannedVector(replacement)
            : page instanceof DenseFloatPage ? readFiniteVector(page, row, scratch)
            : scannedVector(page[row]!);
          if (vector !== undefined) visit(rowAddress, vector, visibleOffset);
        }
        visibleOffset += 1n;
      }
    }
    if (rowOffset !== fragment.physicalRows) {
      throw new LanceError('CORRUPT_FILE', 'Vector scan row count does not match its fragment');
    }
  }

  private async searchVectorInternal(
    fieldId: number,
    query: readonly number[],
    options: LanceVectorSearchOptions,
    useIndex: boolean,
    preparedFilterAddresses?: ReadonlySet<bigint>,
  ): Promise<RecordBatch> {
    const { selectedIndices, fieldIds, candidates } = await this.searchVectorCandidates(
      fieldId, query, options, useIndex, preparedFilterAddresses,
    );
    return this.takeVectorResults(selectedIndices, fieldIds, candidates, options.signal);
  }

  private async searchVectorCandidates(
    fieldId: number,
    query: readonly number[],
    options: LanceVectorSearchOptions,
    useIndex: boolean,
    preparedFilterAddresses?: ReadonlySet<bigint>,
  ): Promise<{
    selectedIndices: readonly bigint[];
    fieldIds: readonly number[];
    candidates: readonly LanceVectorCandidate[];
  }> {
    const field = this.manifest.fields.find((candidate) => candidate.id === fieldId);
    if (field === undefined || field.kind !== 'leaf') {
      throw new LanceError('INVALID_ARGUMENT', `Lance dataset has no vector field id ${fieldId}`);
    }
    const vectorType = fixedSizeListType(field.logicalType);
    if (vectorType === undefined || ![
      'lance.bfloat16', 'float16', 'float32', 'float64',
      'halffloat', 'float', 'double',
    ].includes(vectorType.itemType)) {
      throw new LanceError('INVALID_ARGUMENT', `Lance field ${fieldId} is not a floating-point FixedSizeList vector`);
    }
    if (query.length !== vectorType.dimension) {
      throw new LanceError('INVALID_ARGUMENT', `Vector query must contain ${vectorType.dimension} finite numbers`);
    }
    const k = options.k ?? 10;
    const requestedNprobes = options.nprobes ?? 20;
    if (!Number.isSafeInteger(k) || k < 1 || k > 1_000_000) {
      throw new LanceError('INVALID_ARGUMENT', 'Vector search k must be a positive integer no greater than 1000000');
    }
    const candidateLimit = vectorCandidateLimit(k, options.refineFactor);
    if (!Number.isSafeInteger(requestedNprobes) || requestedNprobes < 1) {
      throw new LanceError('INVALID_ARGUMENT', 'Vector search nprobes must be a positive safe integer');
    }
    if (options.ef !== undefined && (!Number.isSafeInteger(options.ef) ||
        options.ef < candidateLimit || options.ef > 1_000_000)) {
      throw new LanceError('INVALID_ARGUMENT', 'Vector search ef must be an integer from the candidate limit through 1000000');
    }
    if (options.metric !== undefined && options.metric !== 'l2' && options.metric !== 'cosine' && options.metric !== 'dot') {
      throw new LanceError('INVALID_ARGUMENT', 'Vector search metric must be l2, cosine, or dot');
    }

    const fieldIds = options.fieldIds ?? this.manifest.fields
      .filter((candidate) => candidate.parentId === -1)
      .map((candidate) => candidate.id);
    if (fieldIds.length === 0) throw new LanceError('INVALID_ARGUMENT', 'Vector search requires at least one output field id');
    if (fieldIds.some((id) => this.manifest.fields.find((candidate) => candidate.id === id)?.name === '_distance')) {
      throw new LanceError('INVALID_ARGUMENT', 'Vector search output cannot include a field named _distance');
    }

    const filterAddresses = preparedFilterAddresses ?? await this.searchFilterAddresses(options);
    if (filterAddresses?.size === 0) return { selectedIndices: [], fieldIds, candidates: [] };
    const topK = new LanceVectorTopK(candidateLimit);
    const fragmentsById = new Map(this.manifest.fragments.map((fragment) => [fragment.id, fragment]));
    const deletionVectors = new Map<bigint, LanceDeletionVector>();
    const deletionOffsets = new Map<bigint, readonly bigint[]>();
    let indexedMetric: LanceVectorMetric | undefined;
    let fallbackMetric: LanceVectorMetric | undefined;
    let recheckCosine = false;
    let refineQuantized = false;
    let coveredFragments = new Set<bigint>();

    const indexCandidates = (useIndex ? this.vectorIndexCandidates(fieldId) : [])
      .sort((left, right) => left.datasetVersion > right.datasetVersion ? -1 :
        left.datasetVersion < right.datasetVersion ? 1 : 0);
    const overlayRowsByFragment = new Map<bigint, ReadonlySet<bigint>>();
    if (indexCandidates.length > 0) {
      for (const fragment of this.manifest.fragments) {
        options.signal?.throwIfAborted();
        if (fragment.overlays.length === 0) continue;
        const touchedRows = collectLanceOverlayTouchedOffsets(fragment, [fieldId], options.signal);
        if (touchedRows.size > 0) overlayRowsByFragment.set(fragment.id, touchedRows);
      }
    }
    for (const metadata of indexCandidates) {
      options.signal?.throwIfAborted();
      const indexed = new Set(
        parseLanceRoaringDeletionVector(metadata.fragmentBitmap, 0x1_0000_0000n).values(),
      );
      if (indexed.size === 0) continue;
      const seenAddresses = new Set<bigint>();
      const includeRowAddress = (rowAddress: bigint): boolean => {
        const fragmentId = rowAddress >> 32n;
        const rowOffset = rowAddress & 0xffff_ffffn;
        const fragment = fragmentsById.get(fragmentId);
        const deletion = deletionVectors.get(fragmentId);
        if (!indexed.has(fragmentId) || fragment === undefined || rowOffset >= fragment.physicalRows ||
            deletion === undefined || deletion.has(rowOffset) ||
            (filterAddresses !== undefined && !filterAddresses.has(rowAddress)) ||
            overlayRowsByFragment.get(fragmentId)?.has(rowOffset) === true || seenAddresses.has(rowAddress)) return false;
        seenAddresses.add(rowAddress);
        return true;
      };
      for (const fragmentId of indexed) {
        const fragment = fragmentsById.get(fragmentId);
        if (fragment === undefined || deletionVectors.has(fragmentId)) continue;
        deletionVectors.set(fragmentId, await this.getFragmentDeletionVector(fragmentId, options));
      }
      let indexedSearch: Awaited<ReturnType<typeof readLanceIvfFlatCandidates>>;
      const indexTopK = new LanceVectorTopK(candidateLimit);
      try {
        indexedSearch = await readLanceIvfFlatCandidates(
          this.storage,
          this.manifest,
          metadata,
          fieldId,
          query,
          requestedNprobes,
          indexTopK,
          {
            ...(options.signal === undefined ? {} : { signal: options.signal }),
            ...(this.compressionCodecs === undefined ? {} : { compressionCodecs: this.compressionCodecs }),
            enableUnstableFileVersion23: this.enableUnstableFileVersion23,
            ...((this.manifest.readerFeatureFlags & 2n) === 0n ? {} : {
              stableRowAddresses: () => this.stableVectorRowAddresses(metadata, indexed, deletionVectors, options.signal),
            }),
            ...(metadata.localFragmentAliases.size === 0 ? {} : {
              resolveRowAddress: (rowAddress: bigint) => translateLanceIndexRowAddress(metadata.localFragmentAliases, rowAddress),
            }),
            includeRowAddress,
            ...(options.ef === undefined ? {} : { ef: options.ef }),
          },
        );
      } catch (error) {
        if (!(error instanceof LanceError) ||
            (error.lanceCode !== 'UNSUPPORTED_FEATURE' && error.lanceCode !== 'UNSUPPORTED_VERSION')) throw error;
        continue;
      }
      if (indexedSearch === undefined) continue;
      if (options.metric !== undefined && options.metric !== indexedSearch.metric) {
        continue;
      }
      if (fallbackMetric !== undefined && fallbackMetric !== indexedSearch.metric) continue;
      fallbackMetric ??= indexedSearch.metric;
      // Deleted or replaced graph nodes can exhaust the search budget. Scan the
      // data when the index cannot supply k visible rows.
      if (indexedSearch.candidates.length < k &&
          ([...deletionVectors.values()].some((vector) => vector.cardinality > 0n) ||
            overlayRowsByFragment.size > 0 || filterAddresses !== undefined)) continue;
      indexedMetric = indexedSearch.metric;
      recheckCosine = indexedSearch.quantized && indexedMetric === 'cosine';
      refineQuantized = indexedSearch.quantized && options.refineFactor !== undefined;
      for (const candidate of indexedSearch.candidates) topK.add(candidate);
      coveredFragments = new Set([...indexedSearch.coveredFragments].filter((id) => fragmentsById.has(id)));
      break;
    }

    const metric = indexedMetric ?? options.metric ?? fallbackMetric ?? 'l2';
    const vectorAt = (column: ArrowVector<ArrowDataType>, index: number): readonly number[] | undefined => {
      const row = column.get(index) as readonly unknown[] | null;
      if (row === null) return undefined;
      const vector: number[] = [];
      for (let dimension = 0; dimension < vectorType.dimension; dimension += 1) {
        const rawValue = row[dimension];
        const value = vectorType.itemType === 'lance.bfloat16' ? bfloat16BytesToNumber(rawValue) : rawValue;
        if (typeof value !== 'number' || !Number.isFinite(value)) return undefined;
        vector.push(value);
      }
      return vector;
    };
    const readMissingRows = async (
      rowIndices: bigint[],
      rowAddresses: bigint[],
    ): Promise<void> => {
      if (rowIndices.length === 0) return;
      const batch = await this.take(rowIndices, [fieldId], options.signal === undefined ? {} : { signal: options.signal });
      const vectorColumn = batch.getChildAt(0);
      if (vectorColumn === null) throw new LanceError('INTERNAL_ERROR', 'Vector row selection returned no vector column');
      for (let index = 0; index < rowIndices.length; index += 1) {
        const vector = vectorAt(vectorColumn, index);
        if (vector !== undefined) topK.add({
          rowAddress: rowAddresses[index]!,
          distance: lanceVectorDistance(query, vector, metric),
        });
      }
      rowIndices.length = 0;
      rowAddresses.length = 0;
    };

    const uncoveredFragments = this.manifest.fragments.some((fragment) => !coveredFragments.has(fragment.id));
    const coveredOverlayRows = this.manifest.fragments.some((fragment) =>
      coveredFragments.has(fragment.id) && (overlayRowsByFragment.get(fragment.id)?.size ?? 0) > 0);
    if (uncoveredFragments || coveredOverlayRows) {
      let visibleStart = 0n;
      const pendingRows: bigint[] = [];
      const pendingAddresses: bigint[] = [];
      for (const fragment of this.manifest.fragments) {
        options.signal?.throwIfAborted();
        let deletion = deletionVectors.get(fragment.id);
        if (deletion === undefined) {
          deletion = await this.getFragmentDeletionVector(fragment.id, options);
          deletionVectors.set(fragment.id, deletion);
        }
        if (!coveredFragments.has(fragment.id)) {
          await this.scanVectorFragment(field, vectorType, fragment, deletion, filterAddresses, options.signal,
            (rowAddress, vector) => topK.add({ rowAddress, distance: lanceVectorDistance(query, vector, metric) }));
        } else {
          const overlayRows = overlayRowsByFragment.get(fragment.id);
          if (overlayRows !== undefined && overlayRows.size > 0) {
            if (fragment.id > 0xffff_ffffn || fragment.physicalRows > 0x1_0000_0000n) {
              throw new LanceError('CORRUPT_FILE', 'Lance row address exceeds its fragment or offset range');
            }
            let deletedRows = deletionOffsets.get(fragment.id);
            if (deletedRows === undefined) {
              deletedRows = [...deletion.values()].sort((left, right) => left < right ? -1 : left > right ? 1 : 0);
              deletionOffsets.set(fragment.id, deletedRows);
            }
            const sortedOverlayRows = [...overlayRows].sort((left, right) => left < right ? -1 : left > right ? 1 : 0);
            let deletedBefore = 0;
            for (const rowOffset of sortedOverlayRows) {
              options.signal?.throwIfAborted();
              while (deletedBefore < deletedRows.length && deletedRows[deletedBefore]! < rowOffset) {
                deletedBefore += 1;
              }
              if (deletedRows[deletedBefore] === rowOffset) continue;
              const rowAddress = (fragment.id << 32n) | rowOffset;
              if (filterAddresses !== undefined && !filterAddresses.has(rowAddress)) continue;
              pendingRows.push(visibleStart + rowOffset - BigInt(deletedBefore));
              pendingAddresses.push(rowAddress);
              if (pendingRows.length === 512) await readMissingRows(pendingRows, pendingAddresses);
            }
          }
        }
        visibleStart += fragment.physicalRows - deletion.cardinality;
      }
      await readMissingRows(pendingRows, pendingAddresses);
    }

    let candidates = refineQuantized ? topK.values() : topK.values().slice(0, k);
    const addressesByFragment = new Map<bigint, { readonly rowOffset: bigint; readonly candidate: LanceVectorCandidate }[]>();
    for (const candidate of candidates) {
      const fragmentId = candidate.rowAddress >> 32n;
      const rows = addressesByFragment.get(fragmentId) ?? [];
      rows.push({ rowOffset: candidate.rowAddress & 0xffff_ffffn, candidate });
      addressesByFragment.set(fragmentId, rows);
    }
    const tableIndices = new Map<bigint, bigint>();
    let visibleStart = 0n;
    for (const fragment of this.manifest.fragments) {
      const rows = addressesByFragment.get(fragment.id);
      if (rows !== undefined) {
        let deletion = deletionVectors.get(fragment.id);
        if (deletion === undefined) {
          deletion = await this.getFragmentDeletionVector(fragment.id, options);
          deletionVectors.set(fragment.id, deletion);
        }
        let deletedOffsets = deletionOffsets.get(fragment.id);
        if (deletedOffsets === undefined) {
          deletedOffsets = [...deletion.values()].sort((left, right) => left < right ? -1 : left > right ? 1 : 0);
          deletionOffsets.set(fragment.id, deletedOffsets);
        }
        rows.sort((left, right) => left.rowOffset < right.rowOffset ? -1 : left.rowOffset > right.rowOffset ? 1 : 0);
        let deletedBefore = 0;
        for (const row of rows) {
          while (deletedBefore < deletedOffsets.length && deletedOffsets[deletedBefore]! < row.rowOffset) deletedBefore += 1;
          if (deletion.has(row.rowOffset)) continue;
          tableIndices.set(row.candidate.rowAddress, visibleStart + row.rowOffset - BigInt(deletedBefore));
        }
      }
      const deletion = deletionVectors.get(fragment.id) ?? await this.getFragmentDeletionVector(fragment.id, options);
      deletionVectors.set(fragment.id, deletion);
      visibleStart += fragment.physicalRows - deletion.cardinality;
    }
    let selectedIndices = candidates.map((candidate) => {
      const rowIndex = tableIndices.get(candidate.rowAddress);
      if (rowIndex === undefined) throw new LanceError('CORRUPT_FILE', 'Vector result row address is not visible in the dataset');
      return rowIndex;
    });
    if (refineQuantized) {
      const refined = new LanceVectorTopK(k);
      for (let start = 0; start < selectedIndices.length; start += 512) {
        options.signal?.throwIfAborted();
        const batch = await this.take(selectedIndices.slice(start, start + 512), [fieldId],
          options.signal === undefined ? {} : { signal: options.signal });
        const column = batch.getChildAt(0);
        if (column === null) throw new LanceError('INTERNAL_ERROR', 'Vector row selection returned no vector column');
        for (let index = 0; index < batch.numRows; index += 1) {
          const vector = vectorAt(column, index);
          const distance = vector === undefined ? NaN : lanceVectorDistance(query, vector, metric);
          if (!Number.isFinite(distance)) {
            if (recheckCosine) return this.searchVectorCandidates(fieldId, query, { ...options, metric: 'cosine' }, false, filterAddresses);
            continue;
          }
          refined.add({ rowAddress: candidates[start + index]!.rowAddress, distance });
        }
      }
      candidates = refined.values();
      selectedIndices = candidates.map((candidate) => tableIndices.get(candidate.rowAddress)!);
    } else if (recheckCosine) {
      for (let start = 0; start < selectedIndices.length; start += 512) {
        const batch = await this.take(selectedIndices.slice(start, start + 512), [fieldId],
          options.signal === undefined ? {} : { signal: options.signal });
        const column = batch.getChildAt(0);
        if (column === null) throw new LanceError('INTERNAL_ERROR', 'Vector row selection returned no vector column');
        for (let index = 0; index < batch.numRows; index += 1) {
          const vector = vectorAt(column, index);
          if (vector === undefined || !Number.isFinite(lanceVectorDistance(query, vector, 'cosine'))) {
            return this.searchVectorCandidates(fieldId, query, { ...options, metric: 'cosine' }, false, filterAddresses);
          }
        }
      }
    }
    return { selectedIndices, fieldIds, candidates };
  }

  private async takeVectorResults(
    selectedIndices: readonly bigint[],
    fieldIds: readonly number[],
    candidates: readonly LanceVectorCandidate[],
    signal: AbortSignal | undefined,
  ): Promise<RecordBatch> {
    const selectedRows = await this.take(selectedIndices, fieldIds, signal === undefined ? {} : { signal });
    const distanceField = makeField('_distance', 'float32', false);
    const arrowFields = [...selectedRows.schema.fields, distanceField];
    const arrowSchema = makeSchema(arrowFields);
    const vectors: ArrowVector<ArrowDataType>[] = [];
    for (let index = 0; index < selectedRows.numCols; index += 1) {
      const vector = selectedRows.getChildAt(index);
      if (vector === null) throw new LanceError('INTERNAL_ERROR', 'Selected vector result is missing an output column');
      vectors.push(vector as ArrowVector<ArrowDataType>);
    }
    vectors.push(vectorFromArray(candidates.map((candidate) => candidate.distance), 'float32') as ArrowVector<ArrowDataType>);
    return makeArrowRecordBatch(arrowSchema, vectors, candidates.length);
  }

  private async searchExactVectorGroup(
    field: LanceManifest['fields'][number],
    vectorType: FixedSizeListType,
    queries: readonly (readonly number[])[],
    fieldIds: readonly number[],
    filterAddresses: ReadonlySet<bigint> | undefined,
    options: LanceVectorSearchOptions,
  ): Promise<RecordBatch[]> {
    if (filterAddresses?.size === 0) {
      const empty = await this.takeVectorResults([], fieldIds, [], options.signal);
      return queries.map(() => empty);
    }
    const metric = options.metric ?? 'l2';
    const searches = queries.map((query) => ({
      query,
      topK: new LanceVectorTopK<LanceVectorCandidate & { rowIndex: bigint }>(options.k ?? 10),
    }));
    let visibleStart = 0n;
    for (const fragment of this.manifest.fragments) {
      const deletion = await this.readDeletionVector(fragment, options.signal);
      await this.scanVectorFragment(field, vectorType, fragment, deletion, filterAddresses, options.signal,
        (rowAddress, vector, visibleOffset) => {
          // Physical addresses break distance ties. take() uses visible row indices.
          const rowIndex = visibleStart + visibleOffset;
          for (const { query, topK } of searches) {
            topK.add({ rowAddress, rowIndex, distance: lanceVectorDistance(query, vector, metric) });
          }
        });
      visibleStart += fragment.physicalRows - deletion.cardinality;
    }

    const groups = searches.map(({ topK }) => topK.values());
    const candidates = groups.flat();
    const rows = await this.takeVectorResults(candidates.map((candidate) => candidate.rowIndex),
      fieldIds, candidates, options.signal);
    let offset = 0;
    return groups.map((group) => {
      const start = offset;
      offset += group.length;
      return rows.slice(start, offset);
    });
  }

  /** Searches a batch of vectors and groups nearest rows by input query index. */
  async searchVectorBatch(
    fieldId: number,
    queries: readonly LanceVectorQuery[],
    options: LanceVectorSearchOptions = {},
  ): Promise<ArrowTable> {
    if (!Array.isArray(queries)) {
      throw new LanceError('INVALID_ARGUMENT', 'Vector queries must be an array of vectors');
    }
    if (queries.length > 0x8000_0000) {
      throw new LanceError('INVALID_ARGUMENT', 'Vector query batches cannot exceed the int32 query_index range');
    }

    const field = this.manifest.fields.find((candidate) => candidate.id === fieldId);
    if (field === undefined || field.kind !== 'leaf') {
      throw new LanceError('INVALID_ARGUMENT', `Lance dataset has no vector field id ${fieldId}`);
    }
    const vectorType = fixedSizeListType(field.logicalType);
    if (vectorType === undefined || ![
      'lance.bfloat16', 'float16', 'float32', 'float64',
      'halffloat', 'float', 'double',
    ].includes(vectorType.itemType)) {
      throw new LanceError('INVALID_ARGUMENT', `Lance field ${fieldId} is not a floating-point FixedSizeList vector`);
    }
    options.signal?.throwIfAborted();
    const snapshots: (readonly number[])[] = [];
    for (const query of queries) snapshots.push(vectorQueryValues(query, vectorType.dimension));

    const k = options.k ?? 10;
    const requestedNprobes = options.nprobes ?? 20;
    if (!Number.isSafeInteger(k) || k < 1 || k > 1_000_000) {
      throw new LanceError('INVALID_ARGUMENT', 'Vector search k must be a positive integer no greater than 1000000');
    }
    const candidateLimit = vectorCandidateLimit(k, options.refineFactor);
    if (!Number.isSafeInteger(requestedNprobes) || requestedNprobes < 1) {
      throw new LanceError('INVALID_ARGUMENT', 'Vector search nprobes must be a positive safe integer');
    }
    if (options.ef !== undefined && (!Number.isSafeInteger(options.ef) ||
        options.ef < candidateLimit || options.ef > 1_000_000)) {
      throw new LanceError('INVALID_ARGUMENT', 'Vector search ef must be an integer from the candidate limit through 1000000');
    }
    if (options.metric !== undefined && options.metric !== 'l2' && options.metric !== 'cosine' && options.metric !== 'dot') {
      throw new LanceError('INVALID_ARGUMENT', 'Vector search metric must be l2, cosine, or dot');
    }

    const fieldIds = options.fieldIds ?? this.manifest.fields
      .filter((candidate) => candidate.parentId === -1)
      .map((candidate) => candidate.id);
    if (fieldIds.length === 0) {
      throw new LanceError('INVALID_ARGUMENT', 'Vector search requires at least one output field id');
    }
    if (fieldIds.some((id) => {
      const name = this.manifest.fields.find((candidate) => candidate.id === id)?.name;
      return name === '_distance' || name === 'query_index';
    })) {
      throw new LanceError('INVALID_ARGUMENT', 'Vector search output cannot include fields named _distance or query_index');
    }
    options.signal?.throwIfAborted();
    const filterAddresses = await this.searchFilterAddresses(options);

    const queryIndexField = makeField('query_index', 'int32', false);
    if (snapshots.length === 0) {
      const emptyRows = await this.take(
        [],
        fieldIds,
        options.signal === undefined ? {} : { signal: options.signal },
      );
      const fields = [
        ...emptyRows.schema.fields,
        makeField('_distance', 'float32', false),
        queryIndexField,
      ];
      return new ArrowTable(makeSchema(fields), []);
    }

    let resultSchema: ArrowSchema | undefined;
    const resultBatches: RecordBatch[] = [];
    const addResult = (result: RecordBatch): void => {
      const queryIndex = resultBatches.length;
      const fields = [...result.schema.fields, queryIndexField];
      const schema = makeSchema(fields);
      const vectors: ArrowVector<ArrowDataType>[] = [];
      for (let index = 0; index < result.numCols; index += 1) {
        const vector = result.getChildAt(index);
        if (vector === null) {
          throw new LanceError('INTERNAL_ERROR', 'Vector batch result is missing an output column');
        }
        vectors.push(vector as ArrowVector<ArrowDataType>);
      }
      vectors.push(vectorFromArray(
        new Array(result.numRows).fill(queryIndex),
        'int32',
      ) as ArrowVector<ArrowDataType>);
      resultBatches.push(makeArrowRecordBatch(schema, vectors, result.numRows));
      resultSchema ??= schema;
    };

    // Indexed queries can probe different partitions or inherit the index metric.
    // For exact scans, bound the heaps and projected vector values.
    const valuesPerQuery = vectorType.dimension * (fieldIds.includes(fieldId) ? k + 1 : 1);
    const groupSize = this.vectorIndexCandidates(fieldId).length > 0 ? 1 : Math.max(1, Math.min(
      64, Math.floor(65_536 / k), Math.floor(1_048_576 / valuesPerQuery),
    ));
    for (let start = 0; start < snapshots.length; start += groupSize) {
      options.signal?.throwIfAborted();
      if (groupSize === 1 || start + 1 === snapshots.length) {
        addResult(await this.searchVectorInternal(fieldId, snapshots[start]!, options, true, filterAddresses));
      } else {
        const group = await this.searchExactVectorGroup(field, vectorType, snapshots.slice(start, start + groupSize),
          fieldIds, filterAddresses, options);
        for (const result of group) addResult(result);
      }
    }

    if (resultSchema === undefined) {
      throw new LanceError('INTERNAL_ERROR', 'Vector batch search produced no result schema');
    }
    return new ArrowTable(resultSchema, resultBatches);
  }
}
