import { LanceError } from '../errors.js';
import { uuidV4 } from '../uuid.js';
import { readExact } from '../io/random-access-file.js';
import type { LanceWritableStorage } from '../io/storage.js';
import { asBytes, asInteger, asString, readProtoFields } from '../protobuf/wire.js';
import {
  concatBytes,
  encodeProtoBytes,
  encodeProtoString,
  encodeProtoUint,
} from '../protobuf/writer.js';
import { LanceDataset } from './dataset.js';
import {
  listLanceBranches,
  listLanceTags,
  readLanceBranchSnapshot,
  validateLanceBranchName,
} from './references.js';
import { readLanceManifestFile } from './manifest-file.js';
import { writeLanceManifestFile } from './manifest-writer.js';
import { formatLanceManifestPath, parseLanceManifestPath } from './version-path.js';
import type { LanceManifest, LanceManifestDataFile, LanceManifestFragment } from './manifest.js';

const MAX_BASE_ID = 0xffff_ffff;

export interface CreateLanceBranchOptions {
  /** Source branch. Defaults to `main`. */
  readonly fromBranch?: string;
  /** Source version. Defaults to the latest source branch version. */
  readonly version?: bigint;
  readonly metadata?: Readonly<Record<string, string>>;
  /** Dataset root URI for storage adapters that cannot report it themselves. */
  readonly datasetRootUri?: string;
  /** Opt in when the source contains experimental data overlays. */
  readonly enableUnstableDataOverlayFiles?: boolean;
  /** Opt in when the source uses Lance file version 2.3. */
  readonly enableUnstableFileVersion23?: boolean;
}

export interface DeleteLanceBranchOptions {
  /** Remove leftover files when branch metadata is already absent. */
  readonly force?: boolean;
}

export interface LanceBranchReservation {
  readonly branch: string;
  readonly sourceBranch: string;
  readonly sourceVersion: bigint;
  readonly referenceBytes: Uint8Array;
  readonly datasetRootUri?: string;
  readonly enableUnstableDataOverlayFiles?: boolean;
  readonly enableUnstableFileVersion23?: boolean;
}

type BranchReadOptions = Pick<CreateLanceBranchOptions,
  'enableUnstableDataOverlayFiles' | 'enableUnstableFileVersion23'>;

function branchReadOptions(options: BranchReadOptions): BranchReadOptions {
  return {
    ...(options.enableUnstableDataOverlayFiles === undefined ? {} : {
      enableUnstableDataOverlayFiles: options.enableUnstableDataOverlayFiles,
    }),
    ...(options.enableUnstableFileVersion23 === undefined ? {} : {
      enableUnstableFileVersion23: options.enableUnstableFileVersion23,
    }),
  };
}

function invalid(message: string): never {
  throw new LanceError('INVALID_ARGUMENT', message);
}

function conflict(message: string): never {
  throw new LanceError('CONFLICT', message);
}

function isNotFound(error: unknown): boolean {
  if (error instanceof LanceError) return error.lanceCode === 'NOT_FOUND';
  return typeof error === 'object' && error !== null && 'code' in error &&
    (error.code === 'ENOENT' || error.code === 'NotFound' || error.code === 'NOT_FOUND');
}

function equalBytes(left: Uint8Array, right: Uint8Array): boolean {
  if (left.byteLength !== right.byteLength) return false;
  for (let index = 0; index < left.byteLength; index += 1) {
    if (left[index] !== right[index]) return false;
  }
  return true;
}

function copyMetadata(metadata: Readonly<Record<string, string>> | undefined): Readonly<Record<string, string>> {
  if (metadata === undefined) return {};
  if (metadata === null || typeof metadata !== 'object' || Array.isArray(metadata)) {
    invalid('Lance branch metadata must be a string map');
  }
  const entries = Object.entries(metadata);
  if (entries.some(([, value]) => typeof value !== 'string')) {
    invalid('Lance branch metadata values must be strings');
  }
  return Object.fromEntries(entries);
}

function assertCreatableBranchName(name: string): string {
  const branch = validateLanceBranchName(name);
  if (branch === 'main' || branch.split('/').some((segment) => segment === '.')) {
    invalid(`Lance branch name ${JSON.stringify(name)} is reserved`);
  }
  const reserved = new Set([
    'data', '_blobs', '_deletions', '_indices', '_transactions', '_versions', '_refs', 'tree',
  ]);
  if (branch.split('/').slice(1).some((segment) => reserved.has(segment))) {
    invalid(`Lance branch name ${JSON.stringify(name)} contains a reserved dataset directory`);
  }
  return branch;
}

function absoluteRootUri(value: string): string {
  let uri: URL;
  try {
    uri = new URL(value);
  } catch (error) {
    throw new LanceError('INVALID_ARGUMENT', 'Lance dataset root URI must be absolute', { cause: error });
  }
  if (uri.search.length > 0 || uri.hash.length > 0) {
    invalid('Lance dataset root URI cannot contain a query or fragment');
  }
  if (!uri.pathname.endsWith('/')) uri.pathname += '/';
  return uri.href;
}

function configuredRootUri(storage: LanceWritableStorage, explicit: string | undefined): string {
  const value = explicit ?? storage.getRootUri?.();
  if (value === undefined) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Storage adapter must provide a dataset root URI for shallow branches');
  }
  return absoluteRootUri(value);
}

function uriAtRoot(rootUri: string, path: string): string {
  return new URL(path, rootUri).href;
}

function branchRootUri(rootUri: string, branch: string): string {
  return branch === 'main' ? rootUri : uriAtRoot(rootUri, `tree/${branch}/`);
}

function encodeBranchMetadata(
  sourceBranch: string,
  sourceVersion: bigint,
  createdAt: number,
  manifestSize: number,
  metadata: Readonly<Record<string, string>>,
): Uint8Array {
  const json = JSON.stringify({
    parentBranch: sourceBranch === 'main' ? null : sourceBranch,
    parentVersion: '__LANCE_VERSION__',
    createAt: createdAt,
    manifestSize,
    metadata,
  });
  return new TextEncoder().encode(
    json.replace('"parentVersion":"__LANCE_VERSION__"', `"parentVersion":${sourceVersion}`),
  );
}

function allocateBranchBaseIds(manifest: LanceManifest): {
  readonly sourceRoot: number;
  readonly targetRoot: number;
} {
  const used = new Set<number>();
  for (const base of manifest.basePaths) {
    if (used.has(base.id)) throw new LanceError('CORRUPT_FILE', 'Lance manifest contains duplicate base-path identifiers');
    used.add(base.id);
  }
  const allocated: number[] = [];
  for (let candidate = 0; candidate <= MAX_BASE_ID && allocated.length < 2; candidate += 1) {
    if (!used.has(candidate)) allocated.push(candidate);
  }
  if (allocated.length !== 2) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'No base-path identifiers are available for a shallow branch');
  }
  return { sourceRoot: allocated[0]!, targetRoot: allocated[1]! };
}

function remapDataFile(file: LanceManifestDataFile, sourceRootBaseId: number): LanceManifestDataFile {
  if (file.baseId !== undefined) return file;
  return { ...file, baseId: sourceRootBaseId };
}

function remapDataFileBytes(bytes: Uint8Array, sourceRootBaseId: number): Uint8Array {
  const fields = readProtoFields(bytes);
  let baseIdFound = false;
  const chunks = fields.map((field) => {
    if (field.number !== 7) return field.encoded;
    baseIdFound = true;
    asInteger(field, 'data file base id');
    return field.encoded;
  });
  if (!baseIdFound) chunks.push(encodeProtoUint(7, BigInt(sourceRootBaseId)));
  return concatBytes(chunks);
}

function remapOverlay(bytes: Uint8Array, sourceRootBaseId: number): Uint8Array {
  const chunks = readProtoFields(bytes).map((field) => {
    if (field.number !== 1) return field.encoded;
    return encodeProtoBytes(1, remapDataFileBytes(asBytes(field, 'overlay data file'), sourceRootBaseId));
  });
  return concatBytes(chunks);
}

function remapFragment(fragment: LanceManifestFragment, sourceRootBaseId: number): LanceManifestFragment {
  const deletionFile = fragment.deletionFile;
  return {
    ...fragment,
    files: fragment.files.map((file) => remapDataFile(file, sourceRootBaseId)),
    ...(deletionFile === undefined ? {} : {
      deletionFile: deletionFile.inline === undefined && deletionFile.baseId === undefined
        ? { ...deletionFile, baseId: sourceRootBaseId }
        : deletionFile,
    }),
    overlays: fragment.overlays.map((overlay) => remapOverlay(overlay, sourceRootBaseId)),
  };
}

function remapIndexMetadata(bytes: Uint8Array, sourceRootBaseId: number): Uint8Array {
  const fields = readProtoFields(bytes);
  let baseIdFound = false;
  const chunks = fields.map((field) => {
    if (field.number !== 9) return field.encoded;
    baseIdFound = true;
    asInteger(field, 'index base id');
    return field.encoded;
  });
  if (!baseIdFound) chunks.push(encodeProtoUint(9, BigInt(sourceRootBaseId)));
  return concatBytes(chunks);
}

function remapIndexSection(bytes: Uint8Array, sourceRootBaseId: number): Uint8Array {
  if (bytes.byteLength < 4) throw new LanceError('CORRUPT_FILE', 'Lance index section is truncated');
  const length = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength).getUint32(0, true);
  if (length !== bytes.byteLength - 4) {
    throw new LanceError('CORRUPT_FILE', 'Lance index section length does not match its manifest');
  }
  const body = bytes.subarray(4);
  const chunks = readProtoFields(body).map((field) => field.number === 1
    ? encodeProtoBytes(1, remapIndexMetadata(asBytes(field, 'index metadata'), sourceRootBaseId))
    : field.encoded);
  const rewritten = concatBytes(chunks);
  if (rewritten.byteLength > 0xffff_ffff) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Lance index section exceeds its length prefix');
  }
  const result = new Uint8Array(rewritten.byteLength + 4);
  new DataView(result.buffer).setUint32(0, rewritten.byteLength, true);
  result.set(rewritten, 4);
  return result;
}

function encodeCloneTransaction(
  sourceBranch: string,
  sourceVersion: bigint,
  sourceRootUri: string,
  targetBranch: string,
  uuid: string,
): Uint8Array {
  const clone = concatBytes([
    encodeProtoUint(1, 1n),
    ...(sourceBranch === 'main' ? [] : [encodeProtoString(2, sourceBranch)]),
    encodeProtoUint(3, sourceVersion),
    encodeProtoString(4, sourceRootUri),
    encodeProtoString(5, targetBranch),
  ]);
  return concatBytes([
    encodeProtoUint(1, sourceVersion),
    encodeProtoString(2, uuid),
    encodeProtoBytes(113, clone),
  ]);
}

function parseCloneTransaction(bytes: Uint8Array): {
  readonly sourceVersion?: bigint;
  readonly sourcePath?: string;
  readonly targetBranch?: string;
  readonly shallow?: boolean;
} {
  let cloneBytes: Uint8Array | undefined;
  for (const field of readProtoFields(bytes)) {
    if (field.number === 113) cloneBytes = asBytes(field, 'clone transaction operation');
  }
  if (cloneBytes === undefined) return {};
  let sourceVersion: bigint | undefined;
  let sourcePath: string | undefined;
  let targetBranch: string | undefined;
  let shallow: boolean | undefined;
  for (const field of readProtoFields(cloneBytes)) {
    if (field.number === 1) shallow = asInteger(field, 'clone shallow flag') !== 0n;
    else if (field.number === 3) sourceVersion = asInteger(field, 'clone source version');
    else if (field.number === 4) sourcePath = asString(field, 'clone source path');
    else if (field.number === 5) targetBranch = asString(field, 'clone target branch');
  }
  return {
    ...(sourceVersion === undefined ? {} : { sourceVersion }),
    ...(sourcePath === undefined ? {} : { sourcePath }),
    ...(targetBranch === undefined ? {} : { targetBranch }),
    ...(shallow === undefined ? {} : { shallow }),
  };
}

async function readFileBytes(storage: LanceWritableStorage, path: string): Promise<Uint8Array> {
  const file = await storage.open(path);
  try {
    if (file.size > BigInt(Number.MAX_SAFE_INTEGER)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Lance branch metadata file is too large to compare');
    }
    return await readExact(file, 0n, Number(file.size));
  } finally {
    await file.close?.();
  }
}

async function ensureImmutableFile(storage: LanceWritableStorage, path: string, bytes: Uint8Array): Promise<void> {
  if (await storage.writeIfAbsent(path, bytes)) return;
  let current: Uint8Array;
  try {
    current = await readFileBytes(storage, path);
  } catch (error) {
    if (isNotFound(error)) conflict(`Lance branch path ${path} changed during creation`);
    throw error;
  }
  if (!equalBytes(current, bytes)) conflict(`Lance branch path ${path} already contains different data`);
}

function cloneManifest(
  source: LanceManifest,
  branch: string,
  targetRoot: string,
  sourceRoot: string,
  sourceRootBaseId: number,
  targetRootBaseId: number,
): LanceManifest {
  if (source.fragmentTreePresent) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Shallow branch creation requires the fragment-tree manifest writer');
  }
  if (source.dataFormat === undefined) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Shallow branch creation requires a Lance data format declaration');
  }
  return {
    ...source,
    version: 1n,
    branch,
    fragments: source.fragments.map((fragment) => remapFragment(fragment, sourceRootBaseId)),
    basePaths: [
      { id: sourceRootBaseId, isDatasetRoot: true, path: sourceRoot },
      ...source.basePaths,
      { id: targetRootBaseId, isDatasetRoot: true, path: targetRoot },
    ],
  };
}

async function readIndexSection(
  storage: LanceWritableStorage,
  manifestPath: string,
  manifest: LanceManifest,
  sourceRootBaseId: number,
): Promise<Uint8Array | undefined> {
  if (manifest.indexSectionPosition === undefined) return undefined;
  const file = await storage.open(manifestPath);
  try {
    const opened = await readLanceManifestFile(file);
    const end = opened.footer.manifestPosition;
    const length = end - manifest.indexSectionPosition;
    if (length < 4n || length > BigInt(Number.MAX_SAFE_INTEGER)) {
      throw new LanceError('CORRUPT_FILE', 'Lance index section has an invalid size');
    }
    return remapIndexSection(
      await readExact(file, manifest.indexSectionPosition, Number(length)),
      sourceRootBaseId,
    );
  } finally {
    await file.close?.();
  }
}

function encodeBranchRefPath(branch: string): string {
  return `_refs/branches/${branch.replaceAll('/', '%2F')}.json`;
}

export async function reserveLanceBranch(
  storage: LanceWritableStorage,
  name: string,
  options: CreateLanceBranchOptions = {},
): Promise<LanceBranchReservation> {
  const branch = assertCreatableBranchName(name);
  const sourceBranch = options.fromBranch === undefined
    ? 'main'
    : validateLanceBranchName(options.fromBranch);
  const metadata = copyMetadata(options.metadata);
  const source = await LanceDataset.open(storage, {
    branch: sourceBranch,
    ...(options.version === undefined ? {} : { version: options.version }),
    ...branchReadOptions(options),
  });
  if (source.manifest.fragmentTreePresent) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Shallow branch creation requires the fragment-tree manifest writer');
  }
  if (source.manifest.dataFormat === undefined) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Shallow branch creation requires a Lance data format declaration');
  }
  const targetPrefix = `tree/${branch}`;
  const existingVersions = await storage.list(`${targetPrefix}/_versions`);
  if (existingVersions.length > 0) conflict(`Lance branch destination ${branch} already contains versions`);
  const sourceManifest = await storage.open(source.manifestPath);
  let manifestSize: number;
  try {
    if (sourceManifest.size > BigInt(Number.MAX_SAFE_INTEGER)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Source manifest size cannot be represented in branch metadata');
    }
    manifestSize = Number(sourceManifest.size);
  } finally {
    await sourceManifest.close?.();
  }
  if (options.datasetRootUri !== undefined) absoluteRootUri(options.datasetRootUri);
  const sourceMetadataBytes = encodeBranchMetadata(
    sourceBranch,
    source.version,
    Math.floor(Date.now() / 1000),
    manifestSize,
    metadata,
  );
  if (sourceMetadataBytes.byteLength > 1024 * 1024) {
    invalid('Lance branch metadata exceeds the supported size');
  }
  if (!await storage.writeIfAbsent(encodeBranchRefPath(branch), sourceMetadataBytes)) {
    conflict(`Lance branch ${branch} already exists`);
  }
  return {
    branch,
    sourceBranch,
    sourceVersion: source.version,
    referenceBytes: sourceMetadataBytes,
    ...(options.datasetRootUri === undefined ? {} : { datasetRootUri: options.datasetRootUri }),
    ...branchReadOptions(options),
  };
}

export async function completeLanceBranch(
  storage: LanceWritableStorage,
  reservation: LanceBranchReservation,
  options: Pick<CreateLanceBranchOptions, 'datasetRootUri'> & BranchReadOptions = {},
): Promise<LanceDataset> {
  const branch = assertCreatableBranchName(reservation.branch);
  const sourceBranch = validateLanceBranchName(reservation.sourceBranch);
  const snapshot = await readLanceBranchSnapshot(storage, branch);
  if (!equalBytes(snapshot.bytes, reservation.referenceBytes) ||
      snapshot.metadata.parentVersion !== reservation.sourceVersion ||
      (snapshot.metadata.parentBranch ?? 'main') !== sourceBranch) {
    conflict(`Lance branch ${branch} reservation changed before completion`);
  }
  const readOptions = { ...branchReadOptions(reservation), ...branchReadOptions(options) };
  const source = await LanceDataset.open(storage, {
    branch: sourceBranch,
    version: reservation.sourceVersion,
    ...readOptions,
  });
  const rootUri = configuredRootUri(storage, options.datasetRootUri ?? reservation.datasetRootUri);
  const sourceUri = branchRootUri(rootUri, sourceBranch);
  const targetUri = branchRootUri(rootUri, branch);
  if (storage.openBasePath === undefined) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Storage adapter must support external base paths for shallow branches');
  }
  if (storage.mutateIfUnchanged === undefined) {
    throw new LanceError(
      'UNSUPPORTED_FEATURE',
      'Branch completion requires conditional mutation to clean up failed publication safely',
    );
  }
  const baseIds = allocateBranchBaseIds(source.manifest);
  const targetManifestPath = `tree/${branch}/${formatLanceManifestPath(
    1n,
    parseLanceManifestPath(source.manifestPath)?.naming ?? 'inverted',
  )}`;
  const existingVersions = await storage.list(`tree/${branch}/_versions`);
  const hasVersionOne = existingVersions.some((path) => parseLanceManifestPath(path)?.version === 1n);
  if (hasVersionOne) {
    const existing = await LanceDataset.open(storage, { branch, version: 1n, ...readOptions });
    const transactionFile = existing.manifest.transactionFile;
    if (transactionFile !== undefined) {
      const transaction = await readFileBytes(storage, `tree/${branch}/_transactions/${transactionFile}`);
      const clone = parseCloneTransaction(transaction);
      if (clone.shallow === true && clone.sourceVersion === reservation.sourceVersion &&
          clone.sourcePath === sourceUri && clone.targetBranch === branch) return existing;
    }
    conflict(`Lance branch ${branch} already contains a different version 1 manifest`);
  }
  if (existingVersions.length > 0) {
    conflict(`Lance branch destination ${branch} contains version data without its version 1 clone`);
  }
  if (source.manifest.fragmentTreePresent) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Shallow branch creation requires the fragment-tree manifest writer');
  }
  const cloned = cloneManifest(
    source.manifest,
    branch,
    targetUri,
    sourceUri,
    baseIds.sourceRoot,
    baseIds.targetRoot,
  );
  const transactionUuid = uuidV4().text;
  const transactionFile = `0-${transactionUuid}.txn`;
  const transaction = encodeCloneTransaction(
    sourceBranch,
    reservation.sourceVersion,
    sourceUri,
    branch,
    transactionUuid,
  );
  const indexSection = await readIndexSection(
    storage,
    source.manifestPath,
    source.manifest,
    baseIds.sourceRoot,
  );
  const updatedFragments = source.manifest.fragments.map((original, index) => ({
    fragment: cloned.fragments[index]!,
    preserveFrom: original,
    updatedFiles: original.files.map((file, fileIndex) => ({
      index: fileIndex,
      file: cloned.fragments[index]!.files[fileIndex]!,
      preserveFrom: file,
    })),
    replaceOverlays: true,
  }));
  const manifestBytes = writeLanceManifestFile(cloned, {
    transactionFile,
    inlineTransaction: transaction,
    ...(indexSection === undefined ? {} : { indexSection }),
    preserveExistingManifest: source.manifest,
    replaceBasePaths: true,
    updatedFragments,
  });
  const transactionPath = `tree/${branch}/_transactions/${transactionFile}`;
  try {
    await ensureImmutableFile(storage, transactionPath, transaction);
    await ensureImmutableFile(storage, targetManifestPath, manifestBytes);
    return await LanceDataset.open(storage, { branch, version: 1n, ...readOptions });
  } catch (error) {
    const cleanupErrors: unknown[] = [];
    for (const [path, bytes] of [[targetManifestPath, manifestBytes], [transactionPath, transaction]] as const) {
      try {
        await storage.mutateIfUnchanged(path, bytes);
      } catch (cleanupError) {
        cleanupErrors.push(cleanupError);
      }
    }
    if (cleanupErrors.length > 0) {
      throw new AggregateError(
        [error, ...cleanupErrors],
        'Branch publication failed and its partial files could not be cleaned up',
        { cause: error },
      );
    }
    throw error;
  }
}

export async function createLanceBranch(
  storage: LanceWritableStorage,
  name: string,
  options: CreateLanceBranchOptions = {},
): Promise<LanceDataset> {
  configuredRootUri(storage, options.datasetRootUri);
  if (storage.openBasePath === undefined) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Storage adapter must support external base paths for shallow branches');
  }
  if (storage.mutateIfUnchanged === undefined) {
    throw new LanceError(
      'UNSUPPORTED_FEATURE',
      'Branch creation requires conditional mutation to clean up a failed reservation safely',
    );
  }
  const reservation = await reserveLanceBranch(storage, name, options);
  try {
    return await completeLanceBranch(storage, reservation, options);
  } catch (error) {
    try {
      await storage.mutateIfUnchanged(encodeBranchRefPath(reservation.branch), reservation.referenceBytes);
    } catch (cleanupError) {
      throw new AggregateError(
        [error, cleanupError],
        `Branch creation failed and its reservation could not be cleared`,
        { cause: error },
      );
    }
    throw error;
  }
}

function branchOwnsPath(branch: string, path: string): boolean {
  return path.startsWith(`tree/${branch}/`);
}

function isDescendantBranch(branch: string, candidate: string): boolean {
  return candidate.startsWith(`${branch}/`);
}

export async function deleteLanceBranch(
  storage: LanceWritableStorage,
  name: string,
  options: DeleteLanceBranchOptions = {},
): Promise<void> {
  const branch = assertCreatableBranchName(name);
  if (storage.listRecursive === undefined) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Storage adapter must support recursive listing to remove branch files');
  }
  if (storage.mutateIfUnchanged === undefined && storage.deleteIfExists === undefined) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Storage adapter cannot remove Lance branch metadata');
  }
  const snapshot = await readLanceBranchSnapshot(storage, branch).catch((error: unknown) => {
    if (options.force === true && isNotFound(error)) return undefined;
    throw error;
  });
  const [branches, tags] = await Promise.all([listLanceBranches(storage), listLanceTags(storage)]);
  const branchByName = new Map(branches.map((candidate) => [candidate.name, candidate]));
  for (const candidate of branches) {
    if (candidate.name === branch) continue;
    let parent = candidate.parentBranch;
    const visited = new Set<string>();
    while (parent !== undefined && !visited.has(parent)) {
      if (parent === branch) {
        conflict(`Lance branch ${branch} is a parent of ${candidate.name}`);
      }
      visited.add(parent);
      parent = branchByName.get(parent)?.parentBranch;
    }
  }
  const referencingTags = tags.filter((tag) => tag.branch === branch);
  if (referencingTags.length > 0) {
    conflict(`Lance branch ${branch} is referenced by tags ${referencingTags.map((tag) => tag.name).join(', ')}`);
  }

  const filesBeforeDelete = await storage.listRecursive(`tree/${branch}`);
  if (filesBeforeDelete.length > 0 && storage.deleteIfExists === undefined) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Storage adapter cannot remove Lance branch files');
  }
  const referencePath = encodeBranchRefPath(branch);
  if (snapshot !== undefined) {
    if (storage.mutateIfUnchanged !== undefined) {
      if (!await storage.mutateIfUnchanged(referencePath, snapshot.bytes)) {
        conflict(`Lance branch ${branch} changed while it was being deleted`);
      }
    } else if (!await storage.deleteIfExists!(referencePath)) {
      throw new LanceError('NOT_FOUND', `Lance branch ${branch} was not found`);
    }
  }

  const stillExists = await readLanceBranchSnapshot(storage, branch).then(() => true).catch((error: unknown) => {
    if (isNotFound(error)) return false;
    throw error;
  });
  if (stillExists) conflict(`Lance branch ${branch} was recreated during deletion`);

  const remaining = await listLanceBranches(storage);
  const files = await storage.listRecursive(`tree/${branch}`);
  const remove = files.filter((path) => {
    if (!branchOwnsPath(branch, path)) return false;
    return !remaining.some((candidate) =>
      isDescendantBranch(branch, candidate.name) && branchOwnsPath(candidate.name, path));
  });
  if (storage.deleteIfExists === undefined && remove.length > 0) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Storage adapter cannot remove Lance branch files');
  }
  for (let offset = 0; offset < remove.length; offset += 32) {
    const batch = remove.slice(offset, offset + 32);
    const raced = await readLanceBranchSnapshot(storage, branch).then(() => true).catch((error: unknown) => {
      if (isNotFound(error)) return false;
      throw error;
    });
    if (raced) conflict(`Lance branch ${branch} was recreated during cleanup`);
    await Promise.all(batch.map((path) => storage.deleteIfExists!(path)));
  }
}
