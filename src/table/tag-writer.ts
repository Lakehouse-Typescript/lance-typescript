import { LanceError } from '../errors.js';
import type { LanceWritableStorage } from '../io/storage.js';
import { writeVerifiedLanceFile } from '../io/immutable-file.js';
import { LanceDataset } from './dataset.js';
import type { LanceTag } from './references.js';
import { readLanceTagSnapshot, validateLanceTagName } from './references.js';

export interface CreateLanceTagOptions {
  readonly branch?: string;
  readonly version?: bigint;
  readonly metadata?: Readonly<Record<string, string>>;
}

export interface UpdateLanceTagOptions {
  readonly branch?: string;
  readonly version?: bigint;
}

function copyMetadata(metadata: Readonly<Record<string, string>> | undefined): Readonly<Record<string, string>> {
  if (metadata === undefined) return {};
  if (metadata === null || typeof metadata !== 'object' || Array.isArray(metadata)) {
    throw new LanceError('INVALID_ARGUMENT', 'Lance tag metadata must be a string map');
  }
  const entries = Object.entries(metadata);
  if (entries.some(([, value]) => typeof value !== 'string')) {
    throw new LanceError('INVALID_ARGUMENT', 'Lance tag metadata values must be strings');
  }
  return Object.fromEntries(entries);
}

function encodeTagMetadata(tag: Omit<LanceTag, 'name'>): Uint8Array {
  const { version, ...jsonFields } = tag;
  const json = JSON.stringify(jsonFields);
  return new TextEncoder().encode(`${json.slice(0, -1)},"version":${version}}`);
}

async function manifestSize(
  storage: LanceWritableStorage,
  manifestPath: string,
): Promise<number> {
  const file = await storage.open(manifestPath);
  try {
    if (file.size < 0n || file.size > BigInt(Number.MAX_SAFE_INTEGER)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Manifest size cannot be represented in tag metadata');
    }
    return Number(file.size);
  } finally {
    await file.close?.();
  }
}

/** Create a tag for a committed version on the selected branch. */
export async function createLanceTag(
  storage: LanceWritableStorage,
  name: string,
  options: CreateLanceTagOptions = {},
): Promise<LanceTag> {
  validateLanceTagName(name);
  const metadata = copyMetadata(options.metadata);
  const dataset = await LanceDataset.open(storage, {
    ...(options.branch === undefined ? {} : { branch: options.branch }),
    ...(options.version === undefined ? {} : { version: options.version }),
  });
  const size = await manifestSize(storage, dataset.manifestPath);
  const createdAt = new Date().toISOString();
  const branch = options.branch === undefined || options.branch === 'main'
    ? undefined
    : options.branch;
  const tag: LanceTag = {
    name,
    ...(branch === undefined ? {} : { branch }),
    version: dataset.version,
    createdAt,
    updatedAt: createdAt,
    manifestSize: size,
    metadata,
  };
  const path = `_refs/tags/${name}.json`;
  if (!await writeVerifiedLanceFile(storage, path, encodeTagMetadata(tag))) {
    throw new LanceError('CONFLICT', `Lance tag ${name} already exists`);
  }
  return tag;
}

/** Remove a tag while preserving its referenced version. */
export async function deleteLanceTag(
  storage: LanceWritableStorage,
  name: string,
): Promise<void> {
  validateLanceTagName(name);
  const path = `_refs/tags/${name}.json`;
  if (storage.mutateIfUnchanged !== undefined) {
    const snapshot = await readLanceTagSnapshot(storage, name);
    if (!await storage.mutateIfUnchanged(path, snapshot.bytes)) {
      throw new LanceError('CONFLICT', `Lance tag ${name} changed while it was being deleted`);
    }
    return;
  }
  if (storage.deleteIfExists === undefined) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Storage adapter cannot delete Lance tag metadata');
  }
  if (!await storage.deleteIfExists(path)) {
    throw new LanceError('NOT_FOUND', `Lance tag ${name} was not found`);
  }
}

/** Promote a tag to a committed version while retaining its creation metadata. */
export async function updateLanceTag(
  storage: LanceWritableStorage,
  name: string,
  options: UpdateLanceTagOptions = {},
): Promise<LanceTag> {
  validateLanceTagName(name);
  if (storage.mutateIfUnchanged === undefined) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Storage adapter cannot conditionally update Lance tag metadata');
  }
  const path = `_refs/tags/${name}.json`;
  const snapshot = await readLanceTagSnapshot(storage, name);
  const current = snapshot.metadata;
  const branchName = options.branch ?? current.branch ?? 'main';
  const dataset = await LanceDataset.open(storage, {
    branch: branchName,
    ...(options.version === undefined ? {} : { version: options.version }),
  });
  const updatedAt = new Date().toISOString();
  const branch = branchName === 'main' ? undefined : branchName;
  const tag: LanceTag = {
    name,
    ...(branch === undefined ? {} : { branch }),
    version: dataset.version,
    ...(current.createdAt === undefined ? {} : { createdAt: current.createdAt }),
    updatedAt,
    manifestSize: await manifestSize(storage, dataset.manifestPath),
    metadata: current.metadata,
  };
  if (!await storage.mutateIfUnchanged(path, snapshot.bytes, encodeTagMetadata(tag))) {
    throw new LanceError('CONFLICT', `Lance tag ${name} changed while it was being promoted`);
  }
  return tag;
}
