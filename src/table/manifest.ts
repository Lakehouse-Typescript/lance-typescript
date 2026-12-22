import { LanceError } from '../errors.js';
import {
  parseLanceRoaringBitmap,
  type LanceDeletionVector,
} from './deletion-vector.js';
import {
  parseLanceFieldDescriptor,
  validateLanceFieldParentGraph,
  type LanceFieldDescriptor,
} from '../file/descriptor.js';
import { lanceLogicalTypeUsesDecimal32Or64 } from '../file/decimal.js';
import { concatBytes, encodeProtoBytes, encodeProtoInt32, encodeProtoString, encodeProtoUint } from '../protobuf/writer.js';
import {
  asBytes,
  asInteger,
  asString,
  readPackedVarints,
  readProtoFields,
  type ProtoField,
} from '../protobuf/wire.js';
import {
  parseLanceRowDatasetVersionSequence,
  parseLanceRowIdSequence,
} from './row-lineage.js';

export interface LanceManifestDataFormat {
  readonly fileFormat: string;
  readonly version: string;
}

export interface LanceManifestBasePath {
  readonly id: number;
  readonly name?: string;
  readonly isDatasetRoot: boolean;
  readonly path: string;
}

export interface LanceManifestDataFile {
  readonly path: string;
  readonly fieldIds: readonly number[];
  readonly columnIndices: readonly number[];
  readonly fileMajorVersion: number;
  readonly fileMinorVersion: number;
  readonly fileSizeBytes: bigint;
  readonly fileMetadataSizeBytes: bigint;
  readonly baseId?: number;
}

export interface LanceManifestDeletionFile {
  readonly fileType: number;
  readonly readVersion: bigint;
  readonly id: bigint;
  readonly numDeletedRows?: bigint;
  readonly path?: string;
  readonly baseId?: number;
  readonly inline?: Uint8Array;
}

export type LanceManifestRowLineageSequence =
  | { readonly kind: 'inline'; readonly bytes: Uint8Array }
  | { readonly kind: 'column' };

export interface LanceManifestFragment {
  readonly id: bigint;
  readonly files: readonly LanceManifestDataFile[];
  readonly physicalRows: bigint;
  readonly deletionFile?: LanceManifestDeletionFile;
  readonly overlays: readonly Uint8Array[];
  readonly metadata: ReadonlyMap<string, string>;
  readonly rowIdSequence?: LanceManifestRowLineageSequence;
  readonly createdAtVersionSequence?: LanceManifestRowLineageSequence;
  readonly lastUpdatedAtVersionSequence?: LanceManifestRowLineageSequence;
}

export interface LanceManifestDataOverlay {
  readonly dataFile: LanceManifestDataFile;
  readonly committedVersion: bigint;
  readonly coverage:
    | { readonly kind: 'shared'; readonly offsets: LanceDeletionVector }
    | { readonly kind: 'fields'; readonly offsets: readonly LanceDeletionVector[] };
}

export interface LanceFragmentTreeChild {
  readonly path: string;
  readonly baseId?: number;
  readonly minKey: bigint;
  readonly numKeys: bigint;
  readonly height: number;
  readonly numChildren: number;
  readonly totalRows: bigint;
  readonly objectSize: bigint;
  readonly materializedThroughActionSequence: bigint;
  readonly visibleRows: bigint;
}

export interface LanceFragmentTreeRoot {
  readonly children: readonly LanceFragmentTreeChild[];
  readonly buffer: readonly LanceFragmentTreeMutation[];
  readonly nextActionSequence: bigint;
}

export type LanceFragmentTreeAction =
  | { readonly kind: 'upsert_fragment'; readonly fragment: LanceManifestFragment }
  | { readonly kind: 'remove_fragment'; readonly fragmentId: bigint }
  | { readonly kind: 'add_data_file'; readonly fragmentId: bigint; readonly file: LanceManifestDataFile }
  | { readonly kind: 'remove_data_file'; readonly fragmentId: bigint; readonly path: string }
  | { readonly kind: 'add_deletion_file'; readonly fragmentId: bigint; readonly deletionFile: LanceManifestDeletionFile }
  | { readonly kind: 'clear_deletion_file'; readonly fragmentId: bigint }
  | {
    readonly kind: 'replace_data_file';
    readonly fragmentId: bigint;
    readonly expectedPath: string;
    readonly path: string;
    readonly fileSizeBytes: bigint;
    readonly baseId?: number;
  };

export interface LanceFragmentTreeMutation {
  readonly actionSequence: bigint;
  readonly action: LanceFragmentTreeAction;
  readonly fragmentCountDelta: bigint;
  readonly totalRowsDelta: bigint;
  readonly visibleRowsDelta: bigint;
}

export interface LanceManifestFragmentTree {
  readonly root:
    | { readonly kind: 'inline'; readonly value: LanceFragmentTreeRoot }
    | { readonly kind: 'external'; readonly uuid: Uint8Array };
  readonly mutationsSinceRoot: readonly LanceFragmentTreeMutation[];
  readonly nextActionSequence: bigint;
}

export interface LanceManifest {
  readonly version: bigint;
  readonly timestamp?: { readonly seconds: bigint; readonly nanos: number };
  readonly writerVersion?: { readonly library: string; readonly version: string };
  readonly branch?: string;
  readonly fields: readonly LanceFieldDescriptor[];
  readonly schemaMetadata: ReadonlyMap<string, Uint8Array>;
  readonly fragments: readonly LanceManifestFragment[];
  readonly dataFormat?: LanceManifestDataFormat;
  readonly readerFeatureFlags: bigint;
  readonly writerFeatureFlags: bigint;
  readonly config: ReadonlyMap<string, string>;
  readonly tableMetadata: ReadonlyMap<string, string>;
  readonly basePaths: readonly LanceManifestBasePath[];
  readonly fragmentTree?: LanceManifestFragmentTree;
  readonly indexSectionPosition?: bigint;
  readonly maxFragmentId?: number;
  readonly maxAllocatedFieldId?: number;
  readonly transactionFile?: string;
  readonly transactionSectionPosition?: bigint;
  readonly fragmentTreePresent: boolean;
  readonly nextRowId?: bigint;
}

const encodedManifestFields = new WeakMap<
  LanceManifest,
  readonly { readonly number: number; readonly encoded: Uint8Array }[]
>();
const encodedFragmentFields = new WeakMap<
  LanceManifestFragment,
  readonly { readonly number: number; readonly encoded: Uint8Array }[]
>();
const encodedDataFileFields = new WeakMap<
  LanceManifestDataFile,
  readonly { readonly number: number; readonly encoded: Uint8Array }[]
>();
const parsedFragmentOverlays = new WeakMap<
  LanceManifestFragment,
  readonly LanceManifestDataOverlay[]
>();

function corrupt(message: string): never {
  throw new LanceError('CORRUPT_FILE', message);
}

const KNOWN_READER_FEATURE_FLAGS = [
  0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 16, 19, 20, 23, 24,
].reduce((flags, bit) => flags | (1n << BigInt(bit)), 0n);
const UNSUPPORTED_READER_FEATURE_FLAGS = 1n << 9n;
const KNOWN_WRITER_FEATURE_FLAGS = KNOWN_READER_FEATURE_FLAGS |
  (1n << 15n) | (1n << 17n) | (1n << 25n) | (1n << 26n);

export function assertLanceWritableManifest(manifest: Pick<LanceManifest, 'writerFeatureFlags'>): void {
  const unsupported = manifest.writerFeatureFlags & (~KNOWN_WRITER_FEATURE_FLAGS | UNSUPPORTED_READER_FEATURE_FLAGS);
  if (unsupported !== 0n) {
    throw new LanceError('UNSUPPORTED_FEATURE', `Lance manifest requires unsupported writer feature flags 0x${unsupported.toString(16)}`);
  }
}

function validateReaderFeatureFlags(flags: bigint): void {
  const unknown = flags & ~KNOWN_READER_FEATURE_FLAGS;
  if (unknown !== 0n) {
    throw new LanceError(
      'UNSUPPORTED_FEATURE',
      `Lance manifest requires unknown reader feature flags 0x${unknown.toString(16)}`,
    );
  }
  const unsupported = flags & UNSUPPORTED_READER_FEATURE_FLAGS;
  if (unsupported !== 0n) {
    throw new LanceError(
      'UNSUPPORTED_FEATURE',
      `Lance manifest requires unsupported reader feature flags 0x${unsupported.toString(16)}`,
    );
  }
}

export function getEncodedLanceManifestDataFileFields(
  file: LanceManifestDataFile,
): readonly { readonly number: number; readonly encoded: Uint8Array }[] | undefined {
  return encodedDataFileFields.get(file);
}

export function getEncodedLanceManifestFragmentFields(
  fragment: LanceManifestFragment,
): readonly { readonly number: number; readonly encoded: Uint8Array }[] | undefined {
  return encodedFragmentFields.get(fragment);
}

export function getEncodedLanceManifestFields(
  manifest: LanceManifest,
): readonly { readonly number: number; readonly encoded: Uint8Array }[] | undefined {
  return encodedManifestFields.get(manifest);
}

export function copyEncodedLanceManifestFields(target: LanceManifest, source: LanceManifest): void {
  const fields = encodedManifestFields.get(source);
  if (fields !== undefined) encodedManifestFields.set(target, fields);
}

function readStringBytesMapEntry(bytes: Uint8Array): [string, Uint8Array] {
  let key = '';
  let value: Uint8Array<ArrayBufferLike> = new Uint8Array(0);
  for (const field of readProtoFields(bytes)) {
    if (field.number === 1) key = asString(field, 'map key');
    else if (field.number === 2) value = asBytes(field, 'map value');
  }
  return [key, value];
}

function readStringMapEntry(bytes: Uint8Array): [string, string] {
  let key = '';
  let value = '';
  for (const field of readProtoFields(bytes)) {
    if (field.number === 1) key = asString(field, 'map key');
    else if (field.number === 2) value = asString(field, 'map value');
  }
  return [key, value];
}

function readBytesMap(fields: readonly ProtoField[], number: number): Map<string, Uint8Array> {
  const entries = new Map<string, Uint8Array>();
  for (const field of fields) {
    if (field.number === number) {
      const [key, value] = readStringBytesMapEntry(asBytes(field, 'metadata entry'));
      entries.set(key, value);
    }
  }
  return entries;
}

function readStringMap(fields: readonly ProtoField[], number: number): Map<string, string> {
  const entries = new Map<string, string>();
  for (const field of fields) {
    if (field.number === number) {
      const [key, value] = readStringMapEntry(asBytes(field, 'string map entry'));
      entries.set(key, value);
    }
  }
  return entries;
}

function readRepeatedInt32(fields: readonly ProtoField[], number: number): number[] {
  const values: number[] = [];
  for (const field of fields) {
    if (field.number !== number) continue;
    const encoded = field.wireType === 0
      ? [asInteger(field, 'repeated int32')]
      : field.wireType === 2
        ? readPackedVarints(asBytes(field, 'packed int32 values'))
        : undefined;
    if (encoded === undefined) {
      throw new LanceError('CORRUPT_FILE', 'Repeated int32 field has an invalid wire type');
    }
    for (const value of encoded) values.push(Number(BigInt.asIntN(32, value)));
  }
  return values;
}

function singleField(
  fields: readonly ProtoField[],
  number: number,
  name: string,
): ProtoField | undefined {
  const matches = fields.filter((field) => field.number === number);
  if (matches.length > 1) {
    throw new LanceError('CORRUPT_FILE', `Lance ${name} is repeated`);
  }
  return matches[0];
}

function assertKnownFields(
  fields: readonly ProtoField[],
  known: readonly number[],
  name: string,
): void {
  const supported = new Set(known);
  if (fields.some((field) => !supported.has(field.number))) {
    throw new LanceError('UNSUPPORTED_FEATURE', `Fragment-tree ${name} contains an unknown field`);
  }
}

function readUint32(field: ProtoField, name: string): number {
  const value = asInteger(field, name);
  if (value > 0xffff_ffffn) {
    throw new LanceError('CORRUPT_FILE', `Lance ${name} exceeds uint32`);
  }
  return Number(value);
}

function readSint64(field: ProtoField, name: string): bigint {
  const encoded = asInteger(field, name);
  return BigInt.asIntN(64, (encoded >> 1n) ^ (-(encoded & 1n)));
}

function readDataFile(bytes: Uint8Array): LanceManifestDataFile {
  const fields = readProtoFields(bytes);
  let path = '';
  let major = 0;
  let minor = 0;
  let fileSizeBytes = 0n;
  let metadataSizeBytes = 0n;
  let baseId: number | undefined;
  for (const field of fields) {
    if (field.number === 1) path = asString(field, 'data file path');
    else if (field.number === 4) major = Number(asInteger(field, 'file major version'));
    else if (field.number === 5) minor = Number(asInteger(field, 'file minor version'));
    else if (field.number === 6) fileSizeBytes = asInteger(field, 'file size');
    else if (field.number === 7) baseId = Number(asInteger(field, 'data file base id'));
    else if (field.number === 8) metadataSizeBytes = asInteger(field, 'file metadata size');
  }
  const dataFile: LanceManifestDataFile = {
    path,
    fieldIds: readRepeatedInt32(fields, 2),
    columnIndices: readRepeatedInt32(fields, 3),
    fileMajorVersion: major,
    fileMinorVersion: minor,
    fileSizeBytes,
    fileMetadataSizeBytes: metadataSizeBytes,
    ...(baseId === undefined ? {} : { baseId }),
  };
  encodedDataFileFields.set(dataFile, fields.map(({ number, encoded }) => ({ number, encoded })));
  return dataFile;
}

function readFieldCoverage(
  bytes: Uint8Array,
  dataFile: LanceManifestDataFile,
  physicalRows: bigint,
): readonly LanceDeletionVector[] {
  const offsets: Uint8Array[] = [];
  for (const field of readProtoFields(bytes)) {
    if (field.number === 1) offsets.push(asBytes(field, 'field coverage bitmap'));
  }
  if (offsets.length !== dataFile.fieldIds.length) {
    throw new LanceError('CORRUPT_FILE', 'Overlay field coverage count does not match its data-file fields');
  }
  return offsets.map((bitmap) => parseLanceRoaringBitmap(bitmap, physicalRows));
}

export function parseLanceManifestDataOverlay(
  bytes: Uint8Array,
  physicalRows: bigint,
  siblingDataFile?: LanceManifestDataFile,
): LanceManifestDataOverlay {
  let dataFile: LanceManifestDataFile | undefined;
  let committedVersion = 0n;
  let sharedBitmap: Uint8Array | undefined;
  let sparseCoverage: Uint8Array | undefined;
  let coverageCount = 0;
  for (const field of readProtoFields(bytes)) {
    if (field.number === 1) {
      if (dataFile !== undefined || siblingDataFile !== undefined) {
        throw new LanceError('CORRUPT_FILE', 'Data overlay contains more than one data file');
      }
      dataFile = readDataFile(asBytes(field, 'overlay data file'));
    } else if (field.number === 2) {
      coverageCount += 1;
      sharedBitmap = asBytes(field, 'shared overlay coverage');
    } else if (field.number === 3) {
      committedVersion = asInteger(field, 'overlay committed version');
    } else if (field.number === 4) {
      coverageCount += 1;
      sparseCoverage = asBytes(field, 'sparse overlay coverage');
    }
  }
  dataFile ??= siblingDataFile;
  if (dataFile === undefined || dataFile.fieldIds.length === 0) {
    throw new LanceError('CORRUPT_FILE', 'Data overlay has no mapped data fields');
  }
  if (dataFile.columnIndices.length !== dataFile.fieldIds.length) {
    throw new LanceError('CORRUPT_FILE', 'Overlay data-file field and column mappings have different lengths');
  }
  if (new Set(dataFile.fieldIds).size !== dataFile.fieldIds.length) {
    throw new LanceError('CORRUPT_FILE', 'Overlay data file contains duplicate field mappings');
  }
  if (coverageCount !== 1) {
    throw new LanceError('CORRUPT_FILE', 'Data overlay must set exactly one coverage variant');
  }
  if (sharedBitmap !== undefined) {
    const offsets = parseLanceRoaringBitmap(sharedBitmap, physicalRows);
    return { dataFile, committedVersion, coverage: { kind: 'shared', offsets } };
  }
  if (sparseCoverage !== undefined) {
    return {
      dataFile,
      committedVersion,
      coverage: {
        kind: 'fields',
        offsets: readFieldCoverage(sparseCoverage, dataFile, physicalRows),
      },
    };
  }
  throw new LanceError('CORRUPT_FILE', 'Data overlay has no coverage variant');
}

export function getLanceManifestFragmentOverlays(
  fragment: LanceManifestFragment,
): readonly LanceManifestDataOverlay[] {
  return parsedFragmentOverlays.get(fragment) ??
    fragment.overlays.map((bytes) => parseLanceManifestDataOverlay(bytes, fragment.physicalRows));
}

export function copyLanceManifestFragmentOverlays(
  target: LanceManifestFragment,
  source: LanceManifestFragment,
): void {
  const overlays = parsedFragmentOverlays.get(source);
  if (overlays !== undefined) parsedFragmentOverlays.set(target, overlays);
}

export function getLanceManifestOverlayCoverage(
  overlay: LanceManifestDataOverlay,
  fieldIndex: number,
): LanceDeletionVector {
  if (overlay.coverage.kind === 'shared') return overlay.coverage.offsets;
  const coverage = overlay.coverage.offsets[fieldIndex];
  if (coverage === undefined) {
    throw new LanceError('CORRUPT_FILE', 'Overlay field coverage is missing a data-file field');
  }
  return coverage;
}

function readDeletionFile(bytes: Uint8Array): LanceManifestDeletionFile {
  const fields = readProtoFields(bytes);
  let fileType = 0;
  let readVersion = 0n;
  let id = 0n;
  let encodedDeletedRows = 0n;
  let path: string | undefined;
  let baseId: number | undefined;
  let inline: Uint8Array | undefined;
  for (const field of fields) {
    if (field.number === 1) fileType = Number(asInteger(field, 'deletion file type'));
    else if (field.number === 2) readVersion = asInteger(field, 'deletion read version');
    else if (field.number === 3) id = asInteger(field, 'deletion file id');
    else if (field.number === 4) encodedDeletedRows = asInteger(field, 'deleted row count');
    else if (field.number === 5) path = asString(field, 'deletion file path');
    else if (field.number === 7) baseId = Number(asInteger(field, 'deletion base id'));
    else if (field.number === 8) inline = asBytes(field, 'inline deletion bitmap');
  }
  if (fileType !== 0 && fileType !== 1) {
    throw new LanceError('UNSUPPORTED_FEATURE', `Unknown Lance deletion file type ${fileType}`);
  }
  if (path !== undefined && inline !== undefined) {
    throw new LanceError('CORRUPT_FILE', 'Deletion file cannot set both path and inline bitmap');
  }
  if (path !== undefined) {
    const expectedSuffix = fileType === 0 ? '.arrow' : '.bin';
    if (
      !path.startsWith('_deletions/') || !path.endsWith(expectedSuffix) ||
      path.includes('\\') || path.startsWith('/') ||
      path.split('/').some((segment) => segment.length === 0 || segment === '.' || segment === '..')
    ) {
      throw new LanceError('CORRUPT_FILE', 'Deletion file path is not normalized under _deletions with the expected extension');
    }
  }
  return {
    fileType,
    readVersion,
    id,
    ...(encodedDeletedRows === 0n ? {} : { numDeletedRows: encodedDeletedRows }),
    ...(path === undefined ? {} : { path }),
    ...(baseId === undefined ? {} : { baseId }),
    ...(inline === undefined ? {} : { inline }),
  };
}

function readRowLineageSequence(
  fields: readonly ProtoField[],
  inlineField: number,
  columnField: number,
  name: string,
): LanceManifestRowLineageSequence | undefined {
  const sequences = fields.filter((field) => field.number === inlineField || field.number === columnField);
  if (sequences.length > 1) corrupt(`Lance fragment ${name} sequence has multiple oneof arms`);
  const field = sequences[0];
  if (field === undefined) return undefined;
  if (field.number === inlineField) {
    return { kind: 'inline', bytes: asBytes(field, `${name} sequence`) };
  }
  if (readProtoFields(asBytes(field, `${name} column marker`)).length !== 0) {
    corrupt(`Lance fragment ${name} column marker must be empty`);
  }
  return { kind: 'column' };
}

function validateFragmentLineageFileReferences(fragment: LanceManifestFragment): void {
  const sequences = [
    { sequence: fragment.rowIdSequence, fieldId: -3, name: 'row ID' },
    { sequence: fragment.createdAtVersionSequence, fieldId: -4, name: 'created-at version' },
    { sequence: fragment.lastUpdatedAtVersionSequence, fieldId: -5, name: 'last-updated-at version' },
  ];
  for (const { sequence, fieldId, name } of sequences) {
    if (sequence?.kind !== 'column') continue;
    const references = fragment.files.flatMap((file, fileIndex) =>
      file.fieldIds.flatMap((candidate, mappingIndex) => candidate === fieldId
        ? [{ file, fileIndex, mappingIndex }]
        : []));
    if (references.length !== 1) {
      corrupt(`Lance fragment ${name} column marker must have exactly one matching data file`);
    }
    const reference = references[0]!;
    if (reference.file.fileMajorVersion !== 2 ||
        reference.file.columnIndices[reference.mappingIndex] === undefined ||
        reference.file.columnIndices[reference.mappingIndex]! < 0) {
      corrupt(`Lance fragment ${name} column must map to a Lance v2 physical column`);
    }
  }
}

export function validateLanceInlineDeletionMetadata(
  readerFeatureFlags: bigint,
  writerFeatureFlags: bigint,
  fragments: readonly LanceManifestFragment[],
): void {
  const inlineDeletionsFlag = 1n << 19n;
  const readerHasInlineDeletions = (readerFeatureFlags & inlineDeletionsFlag) !== 0n;
  const writerHasInlineDeletions = (writerFeatureFlags & inlineDeletionsFlag) !== 0n;
  if (readerHasInlineDeletions !== writerHasInlineDeletions) {
    corrupt('Lance inline-deletion reader and writer feature flags must be paired');
  }
  if (!readerHasInlineDeletions && fragments.some((fragment) => fragment.deletionFile?.inline !== undefined)) {
    corrupt('Lance inline deletion vectors require both feature flags');
  }
}

export function validateLanceRowLineageMetadata(
  readerFeatureFlags: bigint,
  writerFeatureFlags: bigint,
  fragments: readonly LanceManifestFragment[],
  nextRowId?: bigint,
): void {
  const stableRowIdsFlag = 1n << 1n;
  const spilledLineageFlag = 1n << 11n;
  const readerHasStableRowIds = (readerFeatureFlags & stableRowIdsFlag) !== 0n;
  const writerHasStableRowIds = (writerFeatureFlags & stableRowIdsFlag) !== 0n;
  if (readerHasStableRowIds !== writerHasStableRowIds) {
    corrupt('Lance stable-row-ID reader and writer feature flags must be paired');
  }
  const hasStableRowIds = readerHasStableRowIds;
  const readerHasSpilledLineage = (readerFeatureFlags & spilledLineageFlag) !== 0n;
  const writerHasSpilledLineage = (writerFeatureFlags & spilledLineageFlag) !== 0n;
  if (readerHasSpilledLineage !== writerHasSpilledLineage) {
    corrupt('Lance spilled row-lineage reader and writer feature flags must be paired');
  }
  for (const fragment of fragments) {
    const sequences = [
      fragment.rowIdSequence,
      fragment.createdAtVersionSequence,
      fragment.lastUpdatedAtVersionSequence,
    ];
    if (!hasStableRowIds && sequences.some((sequence) => sequence !== undefined)) {
      corrupt('Lance row-lineage metadata requires stable row IDs');
    }
    if (hasStableRowIds && fragment.rowIdSequence === undefined) {
      corrupt('Stable-row-ID Lance fragment has no row ID sequence');
    }
    if (hasStableRowIds && nextRowId !== undefined && fragment.rowIdSequence?.kind === 'inline') {
      const rowIds = parseLanceRowIdSequence(fragment.rowIdSequence.bytes);
      if (rowIds.maxValue !== undefined && rowIds.maxValue >= nextRowId) {
        corrupt('Lance next row id does not exceed every inline row ID');
      }
    }
    if (sequences.some((sequence) => sequence?.kind === 'column') && !readerHasSpilledLineage) {
      corrupt('Lance spilled row-lineage columns require both feature flags');
    }
    validateFragmentLineageFileReferences(fragment);
  }
}

function readFragment(bytes: Uint8Array): LanceManifestFragment {
  const fields = readProtoFields(bytes);
  let id = 0n;
  let physicalRows = 0n;
  let deletionFile: LanceManifestDeletionFile | undefined;
  const files: LanceManifestDataFile[] = [];
  const overlays: Uint8Array[] = [];
  for (const field of fields) {
    if (field.number === 6 || field.number === 8 || field.number === 10) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Reserved external row-lineage references are not supported');
    }
  }
  const rowIdSequence = readRowLineageSequence(fields, 5, 12, 'row ID');
  const lastUpdatedAtVersionSequence = readRowLineageSequence(fields, 7, 13, 'last-updated-at version');
  const createdAtVersionSequence = readRowLineageSequence(fields, 9, 14, 'created-at version');
  for (const field of fields) {
    if (field.number === 1) id = asInteger(field, 'fragment id');
    else if (field.number === 2) files.push(readDataFile(asBytes(field, 'data file')));
    else if (field.number === 3) deletionFile = readDeletionFile(asBytes(field, 'deletion file'));
    else if (field.number === 4) physicalRows = asInteger(field, 'fragment physical rows');
    else if (field.number === 11) overlays.push(asBytes(field, 'data overlay'));
  }
  if (deletionFile?.numDeletedRows !== undefined && deletionFile.numDeletedRows > physicalRows) {
    throw new LanceError('CORRUPT_FILE', 'Fragment deleted row count exceeds physical rows');
  }
  const fragment: LanceManifestFragment = {
    id,
    files,
    physicalRows,
    ...(deletionFile === undefined ? {} : { deletionFile }),
    overlays,
    metadata: readStringMap(fields, 16),
    ...(rowIdSequence === undefined ? {} : { rowIdSequence }),
    ...(createdAtVersionSequence === undefined ? {} : { createdAtVersionSequence }),
    ...(lastUpdatedAtVersionSequence === undefined ? {} : { lastUpdatedAtVersionSequence }),
  };
  if (rowIdSequence?.kind === 'inline' && parseLanceRowIdSequence(rowIdSequence.bytes).length !== physicalRows) {
    corrupt('Lance row ID sequence length does not match fragment physical rows');
  }
  if (createdAtVersionSequence?.kind === 'inline') {
    parseLanceRowDatasetVersionSequence(createdAtVersionSequence.bytes, physicalRows);
  }
  if (lastUpdatedAtVersionSequence?.kind === 'inline') {
    parseLanceRowDatasetVersionSequence(lastUpdatedAtVersionSequence.bytes, physicalRows);
  }
  parsedFragmentOverlays.set(
    fragment,
    overlays.map((overlay) => parseLanceManifestDataOverlay(overlay, physicalRows)),
  );
  encodedFragmentFields.set(fragment, fields.map(({ number, encoded }) => ({ number, encoded })));
  return fragment;
}

function encodeTreeDataFile(file: LanceManifestDataFile): Uint8Array {
  const bytes = concatBytes([
    encodeProtoString(1, file.path),
    ...file.fieldIds.map((value) => encodeProtoInt32(2, value)),
    ...file.columnIndices.map((value) => encodeProtoInt32(3, value)),
    encodeProtoUint(4, BigInt(file.fileMajorVersion)),
    encodeProtoUint(5, BigInt(file.fileMinorVersion)),
    encodeProtoUint(6, file.fileSizeBytes),
    ...(file.baseId === undefined ? [] : [encodeProtoUint(7, BigInt(file.baseId))]),
    ...(file.fileMetadataSizeBytes === 0n ? [] : [encodeProtoUint(8, file.fileMetadataSizeBytes)]),
  ]);
  encodedDataFileFields.set(file, readProtoFields(bytes).map(({ number, encoded }) => ({ number, encoded })));
  return bytes;
}

export function parseLanceManifestTreeFragment(
  id: bigint,
  metadataBytes: Uint8Array,
  files: readonly LanceManifestDataFile[],
  overlays: readonly {
    readonly dataFile: LanceManifestDataFile;
    readonly metadataBytes: Uint8Array;
  }[],
): LanceManifestFragment {
  const encodedMetadataFields = readProtoFields(metadataBytes);
  const encodedIds = encodedMetadataFields.filter((field) => field.number === 1);
  if (encodedIds.length !== 1 || asInteger(encodedIds[0]!, 'fragment-tree metadata id') !== 0n) {
    throw new LanceError('CORRUPT_FILE', 'Fragment-tree fragment metadata must encode id 0');
  }
  const metadata = readFragment(metadataBytes);
  if (metadata.id !== 0n || metadata.files.length !== 0 || metadata.overlays.length !== 0) {
    throw new LanceError('CORRUPT_FILE', 'Fragment-tree fragment metadata must omit id, files, and overlays');
  }
  if (metadata.deletionFile !== undefined && metadata.deletionFile.numDeletedRows === undefined) {
    throw new LanceError('CORRUPT_FILE', 'Fragment-tree deletion files must include a deleted-row count');
  }
  const parsedOverlays = overlays.map((overlay) =>
    parseLanceManifestDataOverlay(overlay.metadataBytes, metadata.physicalRows, overlay.dataFile));
  const encodedOverlays = overlays.map((overlay) => concatBytes([
    encodeProtoBytes(1, encodeTreeDataFile(overlay.dataFile)),
    overlay.metadataBytes,
  ]));
  const fragment: LanceManifestFragment = {
    ...metadata,
    id,
    files,
    overlays: encodedOverlays,
  };
  const encodedFields: { readonly number: number; readonly encoded: Uint8Array }[] = [
    { number: 1, encoded: encodeProtoUint(1, id) },
  ];
  for (const file of files) {
    encodedFields.push({ number: 2, encoded: encodeProtoBytes(2, encodeTreeDataFile(file)) });
  }
  encodedFields.push(...encodedMetadataFields.filter((field) => field.number !== 1));
  for (const overlay of encodedOverlays) encodedFields.push({ number: 11, encoded: encodeProtoBytes(11, overlay) });
  encodedFragmentFields.set(fragment, encodedFields);
  validateFragmentLineageFileReferences(fragment);
  parsedFragmentOverlays.set(fragment, parsedOverlays);
  return fragment;
}

function readFragmentTreeChild(bytes: Uint8Array): LanceFragmentTreeChild {
  const fields = readProtoFields(bytes);
  assertKnownFields(fields, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 'child');
  const path = singleField(fields, 1, 'fragment-tree child path');
  const baseId = singleField(fields, 2, 'fragment-tree child base id');
  const child: LanceFragmentTreeChild = {
    path: path === undefined ? '' : asString(path, 'fragment-tree child path'),
    minKey: singleField(fields, 3, 'fragment-tree child minimum key') === undefined
      ? 0n
      : asInteger(singleField(fields, 3, 'fragment-tree child minimum key')!, 'fragment-tree child minimum key'),
    numKeys: singleField(fields, 4, 'fragment-tree child key count') === undefined
      ? 0n
      : asInteger(singleField(fields, 4, 'fragment-tree child key count')!, 'fragment-tree child key count'),
    height: singleField(fields, 5, 'fragment-tree child height') === undefined
      ? 0
      : readUint32(singleField(fields, 5, 'fragment-tree child height')!, 'fragment-tree child height'),
    numChildren: singleField(fields, 6, 'fragment-tree child count') === undefined
      ? 0
      : readUint32(singleField(fields, 6, 'fragment-tree child count')!, 'fragment-tree child count'),
    totalRows: singleField(fields, 7, 'fragment-tree child total rows') === undefined
      ? 0n
      : asInteger(singleField(fields, 7, 'fragment-tree child total rows')!, 'fragment-tree child total rows'),
    objectSize: singleField(fields, 8, 'fragment-tree child object size') === undefined
      ? 0n
      : asInteger(singleField(fields, 8, 'fragment-tree child object size')!, 'fragment-tree child object size'),
    materializedThroughActionSequence:
      singleField(fields, 9, 'fragment-tree child materialization watermark') === undefined
        ? 0n
        : asInteger(singleField(fields, 9, 'fragment-tree child materialization watermark')!, 'fragment-tree child materialization watermark'),
    visibleRows: singleField(fields, 10, 'fragment-tree child visible rows') === undefined
      ? 0n
      : asInteger(singleField(fields, 10, 'fragment-tree child visible rows')!, 'fragment-tree child visible rows'),
    ...(baseId === undefined ? {} : { baseId: readUint32(baseId, 'fragment-tree child base id') }),
  };
  if (child.path.length === 0) {
    throw new LanceError('CORRUPT_FILE', 'Fragment-tree child path is empty');
  }
  if (child.minKey > 0xffff_ffffn || child.visibleRows > child.totalRows) {
    throw new LanceError('CORRUPT_FILE', 'Fragment-tree child summary is out of range');
  }
  return child;
}

export function parseLanceFragmentTreeRoot(bytes: Uint8Array): LanceFragmentTreeRoot {
  const fields = readProtoFields(bytes);
  assertKnownFields(fields, [1, 2, 3], 'root');
  const sequence = singleField(fields, 3, 'fragment-tree root next action sequence');
  const root: LanceFragmentTreeRoot = {
    children: fields.filter((field) => field.number === 1)
      .map((field) => readFragmentTreeChild(asBytes(field, 'fragment-tree child'))),
    buffer: fields.filter((field) => field.number === 2)
      .map((field) => readFragmentTreeMutation(asBytes(field, 'fragment-tree root mutation'))),
    nextActionSequence: sequence === undefined ? 0n : asInteger(sequence, 'fragment-tree root next action sequence'),
  };
  if (root.nextActionSequence < 1n) {
    throw new LanceError('CORRUPT_FILE', 'Fragment-tree root next action sequence must be at least 1');
  }
  return root;
}

export function parseLanceFragmentTreeNode(bytes: Uint8Array): {
  readonly children: readonly LanceFragmentTreeChild[];
  readonly buffer: readonly LanceFragmentTreeMutation[];
} {
  const fields = readProtoFields(bytes);
  assertKnownFields(fields, [1, 2], 'node');
  return {
    children: fields.filter((field) => field.number === 1)
      .map((field) => readFragmentTreeChild(asBytes(field, 'fragment-tree child'))),
    buffer: fields.filter((field) => field.number === 2)
      .map((field) => readFragmentTreeMutation(asBytes(field, 'fragment-tree node mutation'))),
  };
}

function requiredInteger(fields: readonly ProtoField[], number: number, name: string): bigint {
  const field = singleField(fields, number, name);
  if (field === undefined) throw new LanceError('CORRUPT_FILE', `Lance ${name} is missing`);
  return asInteger(field, name);
}

function readFragmentTreeAction(bytes: Uint8Array): LanceFragmentTreeAction {
  const fields = readProtoFields(bytes);
  assertKnownFields(fields, [1, 2, 3, 4, 5, 6, 7], 'action');
  const actionFields = fields.filter((field) => field.number >= 1 && field.number <= 7);
  if (actionFields.length !== 1) {
    throw new LanceError('CORRUPT_FILE', 'Fragment-tree mutation must contain exactly one action');
  }
  const variant = actionFields[0]!;
  if (variant.number === 1) {
    return { kind: 'upsert_fragment', fragment: readFragment(asBytes(variant, 'upserted fragment')) };
  }
  if (variant.number === 2) {
    return { kind: 'remove_fragment', fragmentId: asInteger(variant, 'removed fragment id') };
  }
  const message = readProtoFields(asBytes(variant, 'fragment-tree action'));
  if (variant.number === 3) {
    assertKnownFields(message, [1, 2], 'AddDataFile action');
    const file = singleField(message, 2, 'added data file');
    if (file === undefined) throw new LanceError('CORRUPT_FILE', 'AddDataFile has no data file');
    return {
      kind: 'add_data_file',
      fragmentId: requiredInteger(message, 1, 'AddDataFile fragment id'),
      file: readDataFile(asBytes(file, 'added data file')),
    };
  }
  if (variant.number === 4) {
    assertKnownFields(message, [1, 2], 'RemoveDataFile action');
    const path = singleField(message, 2, 'removed data-file path');
    if (path === undefined) throw new LanceError('CORRUPT_FILE', 'RemoveDataFile has no path');
    return {
      kind: 'remove_data_file',
      fragmentId: requiredInteger(message, 1, 'RemoveDataFile fragment id'),
      path: asString(path, 'removed data-file path'),
    };
  }
  if (variant.number === 5) {
    assertKnownFields(message, [1, 2], 'AddDeletionFile action');
    const deletion = singleField(message, 2, 'added deletion file');
    if (deletion === undefined) throw new LanceError('CORRUPT_FILE', 'AddDeletionFile has no deletion file');
    return {
      kind: 'add_deletion_file',
      fragmentId: requiredInteger(message, 1, 'AddDeletionFile fragment id'),
      deletionFile: readDeletionFile(asBytes(deletion, 'added deletion file')),
    };
  }
  if (variant.number === 6) {
    assertKnownFields(message, [1], 'ClearDeletionFile action');
    return {
      kind: 'clear_deletion_file',
      fragmentId: requiredInteger(message, 1, 'ClearDeletionFile fragment id'),
    };
  }
  assertKnownFields(message, [1, 2, 3, 4, 5], 'ReplaceDataFile action');
  const expectedPath = singleField(message, 2, 'replacement expected path');
  const path = singleField(message, 3, 'replacement path');
  const baseId = singleField(message, 5, 'replacement base id');
  if (expectedPath === undefined || path === undefined) {
    throw new LanceError('CORRUPT_FILE', 'ReplaceDataFile is missing a path');
  }
  return {
    kind: 'replace_data_file',
    fragmentId: requiredInteger(message, 1, 'ReplaceDataFile fragment id'),
    expectedPath: asString(expectedPath, 'replacement expected path'),
    path: asString(path, 'replacement path'),
    fileSizeBytes: requiredInteger(message, 4, 'replacement file size'),
    ...(baseId === undefined ? {} : { baseId: readUint32(baseId, 'replacement base id') }),
  };
}

function readFragmentTreeMutation(bytes: Uint8Array): LanceFragmentTreeMutation {
  const fields = readProtoFields(bytes);
  assertKnownFields(fields, [1, 2, 3, 4, 5], 'mutation');
  const action = singleField(fields, 2, 'fragment-tree mutation action');
  if (action === undefined) throw new LanceError('CORRUPT_FILE', 'Fragment-tree mutation has no action');
  const sequence = requiredInteger(fields, 1, 'fragment-tree action sequence');
  if (sequence === 0n) {
    throw new LanceError('CORRUPT_FILE', 'Fragment-tree action sequence must be nonzero');
  }
  const countDelta = singleField(fields, 3, 'fragment-count delta');
  const rowsDelta = singleField(fields, 4, 'physical-row delta');
  const visibleDelta = singleField(fields, 5, 'visible-row delta');
  return {
    actionSequence: sequence,
    action: readFragmentTreeAction(asBytes(action, 'fragment-tree mutation action')),
    fragmentCountDelta: countDelta === undefined ? 0n : readSint64(countDelta, 'fragment-count delta'),
    totalRowsDelta: rowsDelta === undefined ? 0n : readSint64(rowsDelta, 'physical-row delta'),
    visibleRowsDelta: visibleDelta === undefined ? 0n : readSint64(visibleDelta, 'visible-row delta'),
  };
}

function readFragmentTree(bytes: Uint8Array): LanceManifestFragmentTree {
  const fields = readProtoFields(bytes);
  assertKnownFields(fields, [1, 2, 3, 4], 'metadata');
  const rootFields = fields.filter((field) => field.number === 1 || field.number === 2);
  if (rootFields.length !== 1) {
    throw new LanceError('CORRUPT_FILE', 'Fragment tree must contain exactly one root representation');
  }
  const rootField = rootFields[0]!;
  const mutationsSinceRoot = fields.filter((field) => field.number === 3)
    .map((field) => readFragmentTreeMutation(asBytes(field, 'fragment-tree manifest mutation')));
  const nextSequenceField = singleField(fields, 4, 'fragment-tree next action sequence');
  const nextActionSequence = nextSequenceField === undefined
    ? 0n
    : asInteger(nextSequenceField, 'fragment-tree next action sequence');
  if (nextActionSequence < 1n) {
    throw new LanceError('CORRUPT_FILE', 'Fragment-tree next action sequence must be at least 1');
  }
  let root: LanceManifestFragmentTree['root'];
  if (rootField.number === 1) {
    if (mutationsSinceRoot.length !== 0) {
      throw new LanceError('CORRUPT_FILE', 'Inline fragment-tree roots cannot have mutations_since_root');
    }
    root = { kind: 'inline', value: parseLanceFragmentTreeRoot(asBytes(rootField, 'inline fragment-tree root')) };
  } else {
    const uuid = asBytes(rootField, 'fragment-tree root UUID');
    if (uuid.byteLength !== 16) {
      throw new LanceError('CORRUPT_FILE', 'Fragment-tree root UUID must contain exactly 16 bytes');
    }
    root = { kind: 'external', uuid };
  }
  return { root, mutationsSinceRoot, nextActionSequence };
}

function readFragmentTreeMetadata(bytes: Uint8Array): LanceManifestFragmentTree {
  const fields = readProtoFields(bytes);
  assertKnownFields(fields, [1], 'layout');
  const treeField = singleField(fields, 1, 'fragment-tree layout');
  if (treeField === undefined) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Lance manifest uses an unknown fragment-tree layout');
  }
  return readFragmentTree(asBytes(treeField, 'fragment-tree layout'));
}

function readDataFormat(bytes: Uint8Array): LanceManifestDataFormat {
  let fileFormat = '';
  let version = '';
  for (const field of readProtoFields(bytes)) {
    if (field.number === 1) fileFormat = asString(field, 'data format');
    else if (field.number === 2) version = asString(field, 'data format version');
  }
  return { fileFormat, version };
}

function hasDataStorageVersion23OrLater(version: string | undefined): boolean {
  const match = /^(\d+)\.(\d+)$/u.exec(version ?? '');
  if (match === null) return false;
  const major = Number(match[1]);
  const minor = Number(match[2]);
  return Number.isSafeInteger(major) && Number.isSafeInteger(minor) &&
    (major > 2 || (major === 2 && minor >= 3));
}

function readBasePath(bytes: Uint8Array): LanceManifestBasePath {
  const fields = readProtoFields(bytes);
  let id = 0;
  let name: string | undefined;
  let isDatasetRoot = false;
  let path = '';
  for (const field of fields) {
    if (field.number === 1) id = readUint32(field, 'base path id');
    else if (field.number === 2) name = asString(field, 'base path name');
    else if (field.number === 3) isDatasetRoot = asInteger(field, 'base path kind') !== 0n;
    else if (field.number === 4) path = asString(field, 'base path');
  }
  return { id, ...(name === undefined ? {} : { name }), isDatasetRoot, path };
}

export function parseLanceManifest(bytes: Uint8Array): LanceManifest {
  const fields = readProtoFields(bytes);
  let version: bigint | undefined;
  let dataFormat: LanceManifestDataFormat | undefined;
  let readerFeatureFlags = 0n;
  let writerFeatureFlags = 0n;
  let indexSectionPosition: bigint | undefined;
  let maxFragmentId: number | undefined;
  const nextRowIdField = singleField(fields, 14, 'next row id');
  const nextRowId = nextRowIdField === undefined
    ? 0n
    : asInteger(nextRowIdField, 'next row id');
  let maxAllocatedFieldId: number | undefined;
  let transactionFile: string | undefined;
  let transactionSectionPosition: bigint | undefined;
  const timestampField = singleField(fields, 7, 'manifest timestamp');
  let timestamp: LanceManifest['timestamp'];
  if (timestampField !== undefined) {
    const parts = readProtoFields(asBytes(timestampField, 'manifest timestamp'));
    const seconds = singleField(parts, 1, 'timestamp seconds');
    const nanos = singleField(parts, 2, 'timestamp nanos');
    const nanoseconds = nanos === undefined ? 0n : asInteger(nanos, 'timestamp nanos');
    if (nanoseconds >= 1_000_000_000n) corrupt('Lance manifest timestamp nanos are out of range');
    timestamp = {
      seconds: seconds === undefined ? 0n : BigInt.asIntN(64, asInteger(seconds, 'timestamp seconds')),
      nanos: Number(nanoseconds),
    };
  }
  const writerField = singleField(fields, 13, 'manifest writer version');
  let writerVersion: LanceManifest['writerVersion'];
  if (writerField !== undefined) {
    const parts = readProtoFields(asBytes(writerField, 'manifest writer version'));
    const library = singleField(parts, 1, 'writer library');
    const version = singleField(parts, 2, 'writer version');
    writerVersion = {
      library: library === undefined ? '' : asString(library, 'writer library'),
      version: version === undefined ? '' : asString(version, 'writer version'),
    };
  }
  const branchField = singleField(fields, 20, 'manifest branch');
  const branch = branchField === undefined ? undefined : asString(branchField, 'manifest branch');
  const schemaFields: LanceFieldDescriptor[] = [];
  const fragments: LanceManifestFragment[] = [];
  const basePaths: LanceManifestBasePath[] = [];
  const fragmentTreeField = singleField(fields, 22, 'manifest fragment tree');
  const fragmentTree = fragmentTreeField === undefined
    ? undefined
    : readFragmentTreeMetadata(asBytes(fragmentTreeField, 'manifest fragment tree'));
  for (const field of fields) {
    if (field.number === 1) schemaFields.push(parseLanceFieldDescriptor(asBytes(field, 'manifest field')));
    else if (field.number === 2) fragments.push(readFragment(asBytes(field, 'manifest fragment')));
    else if (field.number === 3) version = asInteger(field, 'manifest version');
    else if (field.number === 6) indexSectionPosition = asInteger(field, 'index section position');
    else if (field.number === 9) readerFeatureFlags = asInteger(field, 'reader feature flags');
    else if (field.number === 10) writerFeatureFlags = asInteger(field, 'writer feature flags');
    else if (field.number === 11) {
      const value = asInteger(field, 'maximum fragment id');
      if (value > 0xffff_ffffn) throw new LanceError('CORRUPT_FILE', 'Maximum fragment id is outside uint32');
      maxFragmentId = Number(value);
    }
    else if (field.number === 12) transactionFile = asString(field, 'transaction file path');
    else if (field.number === 15) dataFormat = readDataFormat(asBytes(field, 'data format'));
    else if (field.number === 18) basePaths.push(readBasePath(asBytes(field, 'base path')));
    else if (field.number === 23) transactionSectionPosition = asInteger(field, 'transaction section position');
    else if (field.number === 24) {
      maxAllocatedFieldId = Number(BigInt.asIntN(32, asInteger(field, 'maximum allocated field id')));
    }
  }
  if (version === undefined) {
    throw new LanceError('CORRUPT_FILE', 'Lance manifest has no version');
  }
  validateReaderFeatureFlags(readerFeatureFlags);
  validateLanceInlineDeletionMetadata(readerFeatureFlags, writerFeatureFlags, fragments);
  const zoneWriteSeedsFlag = 1n << 16n;
  if (((readerFeatureFlags & zoneWriteSeedsFlag) !== 0n) !==
      ((writerFeatureFlags & zoneWriteSeedsFlag) !== 0n)) {
    corrupt('Lance zone-write-seed reader and writer feature flags must be paired');
  }
  if (new Set(schemaFields.map((field) => field.id)).size !== schemaFields.length) {
    throw new LanceError('CORRUPT_FILE', 'Lance manifest has duplicate field ids');
  }
  if (schemaFields.some((field) => field.id < 0)) {
    throw new LanceError('CORRUPT_FILE', 'Lance manifest schema uses a reserved negative field id');
  }
  validateLanceFieldParentGraph(schemaFields);
  const overlayFeatureFlag = 1n << 6n;
  const readerHasOverlayFlag = (readerFeatureFlags & overlayFeatureFlag) !== 0n;
  const writerHasOverlayFlag = (writerFeatureFlags & overlayFeatureFlag) !== 0n;
  if (readerHasOverlayFlag !== writerHasOverlayFlag) {
    throw new LanceError('CORRUPT_FILE', 'Lance data-overlay reader and writer feature flags must be paired');
  }
  const fragmentTreeFlag = 1n << 12n;
  const readerHasFragmentTreeFlag = (readerFeatureFlags & fragmentTreeFlag) !== 0n;
  const writerHasFragmentTreeFlag = (writerFeatureFlags & fragmentTreeFlag) !== 0n;
  if (readerHasFragmentTreeFlag !== writerHasFragmentTreeFlag) {
    throw new LanceError('CORRUPT_FILE', 'Lance fragment-tree reader and writer feature flags must be paired');
  }
  const managedBlobsFlag = 1n << 14n;
  const readerHasManagedBlobsFlag = (readerFeatureFlags & managedBlobsFlag) !== 0n;
  const writerHasManagedBlobsFlag = (writerFeatureFlags & managedBlobsFlag) !== 0n;
  if (readerHasManagedBlobsFlag !== writerHasManagedBlobsFlag) {
    throw new LanceError('CORRUPT_FILE', 'Lance managed-Blob reader and writer feature flags must be paired');
  }
  const decimal32And64Flag = 1n << 23n;
  const readerHasDecimal32And64Flag = (readerFeatureFlags & decimal32And64Flag) !== 0n;
  const writerHasDecimal32And64Flag = (writerFeatureFlags & decimal32And64Flag) !== 0n;
  if (readerHasDecimal32And64Flag !== writerHasDecimal32And64Flag) {
    throw new LanceError('CORRUPT_FILE', 'Lance Decimal32/64 reader and writer feature flags must be paired');
  }
  const schemaUsesDecimal32Or64 = schemaFields.some((field) =>
    lanceLogicalTypeUsesDecimal32Or64(field.logicalType));
  if (schemaUsesDecimal32Or64 && !readerHasDecimal32And64Flag) {
    throw new LanceError('CORRUPT_FILE', 'Lance Decimal32/64 schema requires both feature flags');
  }
  if (schemaUsesDecimal32Or64 && !hasDataStorageVersion23OrLater(dataFormat?.version)) {
    throw new LanceError('CORRUPT_FILE', 'Lance Decimal32/64 schema requires data storage version 2.3 or later');
  }
  const schemaMetadata = readBytesMap(fields, 5);
  const managedBlobsMetadata = schemaMetadata.get('lance.blob.managed');
  if (managedBlobsMetadata !== undefined) {
    const value = new TextDecoder().decode(managedBlobsMetadata);
    if (value !== 'true' && value !== 'false') {
      throw new LanceError('CORRUPT_FILE', 'Lance managed-Blob metadata must be true or false');
    }
    if (value === 'true' && !readerHasManagedBlobsFlag) {
      throw new LanceError('CORRUPT_FILE', 'Managed Blob metadata requires both managed-Blob feature flags');
    }
  }
  if (readerHasFragmentTreeFlag !== (fragmentTree !== undefined)) {
    throw new LanceError('CORRUPT_FILE', 'Lance fragment-tree metadata and feature flags do not match');
  }
  if (((readerFeatureFlags | writerFeatureFlags) & (1n << 1n)) === 0n && nextRowId !== 0n) {
    throw new LanceError('CORRUPT_FILE', 'Lance next row id requires stable row IDs');
  }
  if (fragmentTree !== undefined && fragments.length !== 0) {
    throw new LanceError('CORRUPT_FILE', 'Fragment-tree manifest also contains inline fragments');
  }
  if (fragmentTree === undefined) {
    validateLanceRowLineageMetadata(readerFeatureFlags, writerFeatureFlags, fragments, nextRowId);
  }
  if (fragmentTree !== undefined) {
    if (fragmentTree.root.kind === 'inline' &&
      fragmentTree.nextActionSequence < fragmentTree.root.value.nextActionSequence) {
      throw new LanceError('CORRUPT_FILE', 'Fragment-tree next action sequence precedes its inline root');
    }
  }
  if (new Set(basePaths.map((basePath) => basePath.id)).size !== basePaths.length) {
    throw new LanceError('CORRUPT_FILE', 'Lance manifest has duplicate base-path ids');
  }
  if (!readerHasOverlayFlag && fragments.some((fragment) => fragment.overlays.length > 0)) {
    throw new LanceError('CORRUPT_FILE', 'Lance fragment overlays require the data-overlay feature flag');
  }
  for (const fragment of fragments) {
    if (getLanceManifestFragmentOverlays(fragment).some((overlay) => overlay.committedVersion > version)) {
      throw new LanceError('CORRUPT_FILE', 'Data overlay committed version exceeds the manifest version');
    }
  }
  const usesNonReusableFieldIds = (writerFeatureFlags & (1n << 15n)) !== 0n;
  if (usesNonReusableFieldIds !== (maxAllocatedFieldId !== undefined)) {
    throw new LanceError('CORRUPT_FILE', 'Lance field-ID allocator metadata and writer feature flag do not match');
  }
  if (maxAllocatedFieldId !== undefined) {
    if (maxAllocatedFieldId < -1) {
      throw new LanceError('CORRUPT_FILE', 'Maximum allocated field id must be -1 or a non-negative int32');
    }
    for (const fieldId of [
      ...schemaFields.map((field) => field.id),
      ...fragments.flatMap((fragment) => fragment.files.flatMap((file) => file.fieldIds)),
      ...fragments.flatMap((fragment) =>
        getLanceManifestFragmentOverlays(fragment).flatMap((overlay) => overlay.dataFile.fieldIds)),
    ]) {
      if (fieldId >= 0 && fieldId > maxAllocatedFieldId) {
        throw new LanceError('CORRUPT_FILE', 'Lance field id exceeds its allocator high-water mark');
      }
    }
  }
  const fragmentTreePresent = fragmentTree !== undefined;
  const manifest: LanceManifest = {
    version,
    ...(timestamp === undefined ? {} : { timestamp }),
    ...(writerVersion === undefined ? {} : { writerVersion }),
    ...(branch === undefined ? {} : { branch }),
    fields: schemaFields,
    schemaMetadata,
    fragments,
    ...(dataFormat === undefined ? {} : { dataFormat }),
    readerFeatureFlags,
    writerFeatureFlags,
    config: readStringMap(fields, 16),
    tableMetadata: readStringMap(fields, 19),
    basePaths,
    ...(fragmentTree === undefined ? {} : { fragmentTree }),
    ...(indexSectionPosition === undefined ? {} : { indexSectionPosition }),
    ...(maxFragmentId === undefined ? {} : { maxFragmentId }),
    nextRowId,
    ...(maxAllocatedFieldId === undefined ? {} : { maxAllocatedFieldId }),
    ...(transactionFile === undefined || transactionFile.length === 0 ? {} : { transactionFile }),
    ...(transactionSectionPosition === undefined ? {} : { transactionSectionPosition }),
    fragmentTreePresent,
  };
  encodedManifestFields.set(manifest, fields.map(({ number, encoded }) => ({ number, encoded })));
  return manifest;
}

export function countManifestRows(manifest: LanceManifest): bigint {
  return manifest.fragments.reduce((total, fragment) => {
    const deleted = fragment.deletionFile?.numDeletedRows ?? 0n;
    return total + fragment.physicalRows - deleted;
  }, 0n);
}
