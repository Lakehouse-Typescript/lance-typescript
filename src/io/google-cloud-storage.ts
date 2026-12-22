import { LanceError } from '../errors.js';
import { immediateDirectoryPaths } from './list-directories.js';
import { ObjectStoreLanceStorage, type ObjectStoreLanceLocation } from './object-store-storage.js';
import type { LanceStorageStreamProducer, LanceWritableStorage } from './storage.js';
import type { Writable } from 'node:stream';

/** Minimal client surface implemented by the Google Cloud Storage SDK. */
export interface GoogleCloudStorageClientLike {
  bucket(name: string): unknown;
}

/** Google Cloud Storage metadata used by the adapter. */
export interface GoogleCloudStorageObjectMetadata {
  readonly size?: string | number;
  readonly generation?: string | number;
}

interface GoogleCloudStoragePreconditionOptions {
  readonly ifGenerationMatch: number | string;
}

interface GoogleCloudStorageFileOptions {
  readonly generation?: string;
  readonly preconditionOpts?: GoogleCloudStoragePreconditionOptions;
}

interface GoogleCloudStorageWriteStreamOptions extends GoogleCloudStorageFileOptions {
  readonly resumable?: boolean;
  readonly validation?: false;
}

interface GoogleCloudStorageReadStream extends AsyncIterable<Uint8Array> {
  destroy(error?: Error): unknown;
}

interface GoogleCloudStorageFileLike {
  getMetadata(): Promise<readonly [GoogleCloudStorageObjectMetadata, ...unknown[]]>;
  createReadStream(options?: {
    readonly start?: number;
    readonly end?: number;
    readonly validation?: false;
    readonly decompress?: false;
  }): GoogleCloudStorageReadStream;
  save(
    contents: Uint8Array,
    options?: { readonly resumable?: boolean; readonly validation?: false },
  ): Promise<unknown>;
  createWriteStream(options?: GoogleCloudStorageWriteStreamOptions): Writable;
  delete(): Promise<unknown>;
}

interface GoogleCloudStorageBucketLike {
  getFiles(options?: {
    readonly prefix?: string;
    readonly delimiter?: string;
    readonly autoPaginate?: boolean;
    readonly pageToken?: string;
  }): Promise<readonly [readonly GoogleCloudStorageFileLike[], ...unknown[]]>;
  file(name: string, options?: GoogleCloudStorageFileOptions): GoogleCloudStorageFileLike;
}

export interface GoogleCloudStorageLanceStorageOptions {
  /** Google Cloud Storage SDK client. */
  readonly client: GoogleCloudStorageClientLike;
  /** Bucket that contains the table. */
  readonly bucket: string;
  /** Optional object-key prefix for the table root. */
  readonly prefix?: string;
}

interface GoogleCloudStorageObjectReference {
  readonly bucket: string;
  readonly key: string;
  readonly generation?: string;
}

function normalizeObjectPath(path: string, allowEmpty = false): string {
  if (allowEmpty && path === '') return '';
  if (typeof path !== 'string' || path.length === 0 || path.startsWith('/') || path.includes('\\') ||
      path.split('/').some((segment) => segment.length === 0 || segment === '.' || segment === '..')) {
    throw new LanceError('INVALID_ARGUMENT', 'Google Cloud Storage Lance paths must be normalized relative POSIX paths');
  }
  return path;
}

function normalizePrefix(prefix: string | undefined): string {
  if (prefix === undefined || prefix === '') return '';
  if (prefix.startsWith('/')) {
    throw new LanceError('INVALID_ARGUMENT', 'Google Cloud Storage Lance prefixes must be relative POSIX paths');
  }
  const normalized = prefix.endsWith('/') ? prefix.slice(0, -1) : prefix;
  return normalizeObjectPath(normalized);
}

function encodeObjectPath(path: string): string {
  return path.split('/').map(encodeURIComponent).join('/');
}

function googleCloudStorageRootUri(bucket: string, prefix: string): string {
  if (typeof bucket !== 'string' ||
      !/^[a-z0-9][a-z0-9._-]{1,61}[a-z0-9]$/u.test(bucket) ||
      bucket.includes('..') || /^\d{1,3}(?:\.\d{1,3}){3}$/u.test(bucket)) {
    throw new LanceError('INVALID_ARGUMENT', 'Google Cloud Storage bucket must be a valid bucket name');
  }
  return `gs://${bucket}/${prefix === '' ? '' : encodeObjectPath(prefix) + '/'}`;
}

function parseGoogleCloudStorageUri(uri: string): GoogleCloudStorageObjectReference {
  let parsed: URL;
  try {
    parsed = new URL(uri);
  } catch (error) {
    throw new LanceError('INVALID_ARGUMENT', 'Google Cloud Storage locations must be absolute gs:// URIs', { cause: error });
  }
  if (parsed.protocol !== 'gs:' || parsed.hostname.length === 0 || parsed.username !== '' ||
      parsed.password !== '' || parsed.port !== '' || parsed.hash !== '') {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Google Cloud Storage resolves gs:// object locations');
  }
  const generation = parsed.searchParams.get('generation') ?? undefined;
  if (generation !== undefined && !/^[1-9]\d*$/u.test(generation)) {
    throw new LanceError('INVALID_ARGUMENT', 'Google Cloud Storage generation must be a positive integer');
  }
  if ([...parsed.searchParams.keys()].some((key) => key !== 'generation')) {
    throw new LanceError('INVALID_ARGUMENT', 'Google Cloud Storage object URIs support only the generation query parameter');
  }
  let key: string;
  try {
    key = decodeURIComponent(parsed.pathname.replace(/^\//u, ''));
  } catch (error) {
    throw new LanceError('INVALID_ARGUMENT', 'Google Cloud Storage URI contains an invalid path escape', { cause: error });
  }
  return { bucket: parsed.hostname, key, ...(generation === undefined ? {} : { generation }) };
}

function joinObjectKey(prefix: string, path: string): string {
  return prefix === '' ? path : `${prefix.replace(/\/+$/u, '')}/${path}`;
}

function referenceForLocation(location: ObjectStoreLanceLocation): GoogleCloudStorageObjectReference {
  if (location.kind === 'root') {
    const root = parseGoogleCloudStorageUri(location.rootUri);
    return { ...root, key: joinObjectKey(root.key, location.path) };
  }
  if (location.kind === 'basePath') {
    const base = parseGoogleCloudStorageUri(location.basePath);
    return { ...base, key: joinObjectKey(base.key, location.path) };
  }
  return parseGoogleCloudStorageUri(location.uri);
}

function googleCloudStorageStatus(error: unknown): number | undefined {
  if (typeof error !== 'object' || error === null) return undefined;
  const record = error as Record<string, unknown>;
  for (const key of ['code', 'statusCode'] as const) {
    const value = record[key];
    if (typeof value === 'number') return value;
    if (typeof value === 'string' && /^\d{3}$/u.test(value)) return Number(value);
  }
  if ('$metadata' in error) {
    const metadata = error.$metadata;
    if (typeof metadata === 'object' && metadata !== null && 'httpStatusCode' in metadata &&
        typeof metadata.httpStatusCode === 'number') return metadata.httpStatusCode;
  }
  if ('response' in error) {
    const response = error.response;
    if (typeof response === 'object' && response !== null && 'status' in response &&
        typeof response.status === 'number') return response.status;
  }
  return undefined;
}

function isMissingObject(error: unknown): boolean {
  const status = googleCloudStorageStatus(error);
  if (status === 404) return true;
  if (typeof error !== 'object' || error === null || !('message' in error) || typeof error.message !== 'string') return false;
  return /(?:no such object|not found)/iu.test(error.message);
}

function isGenerationMismatch(error: unknown): boolean {
  return googleCloudStorageStatus(error) === 412;
}

function equalBytes(left: Uint8Array, right: Uint8Array): boolean {
  if (left.byteLength !== right.byteLength) return false;
  for (let index = 0; index < left.byteLength; index += 1) {
    if (left[index] !== right[index]) return false;
  }
  return true;
}

function ioFailure(message: string, cause: unknown): LanceError {
  return new LanceError('IO_FAILURE', message, { cause });
}

function metadataGeneration(metadata: GoogleCloudStorageObjectMetadata): string {
  const generation = metadata.generation;
  if (typeof generation === 'number' && (!Number.isSafeInteger(generation) || generation < 1)) {
    throw new LanceError('IO_FAILURE', 'Google Cloud Storage metadata returned an invalid object generation');
  }
  const normalized = typeof generation === 'number' ? String(generation) : generation;
  if (normalized === undefined || !/^[1-9]\d*$/u.test(normalized)) {
    throw new LanceError('IO_FAILURE', 'Google Cloud Storage metadata returned an invalid object generation');
  }
  return normalized;
}

function metadataSize(metadata: GoogleCloudStorageObjectMetadata): bigint {
  const size = metadata.size;
  if (typeof size === 'number' && (!Number.isSafeInteger(size) || size < 0)) {
    throw new LanceError('IO_FAILURE', 'Google Cloud Storage metadata returned an invalid object size');
  }
  const normalized = typeof size === 'number' ? String(size) : size;
  if (normalized === undefined || !/^\d+$/u.test(normalized)) {
    throw new LanceError('IO_FAILURE', 'Google Cloud Storage metadata returned an invalid object size');
  }
  return BigInt(normalized);
}

/** Google Cloud Storage SDK adapter for Lance random-access and write operations. */
export class GoogleCloudStorageLanceStorage implements LanceWritableStorage {
  private readonly client: GoogleCloudStorageClientLike;
  private readonly bucketName: string;
  private readonly bucket: GoogleCloudStorageBucketLike;
  private readonly storage: ObjectStoreLanceStorage;

  constructor(options: GoogleCloudStorageLanceStorageOptions) {
    if (options === null || typeof options !== 'object' ||
        options.client === null || typeof options.client !== 'object' ||
        typeof options.client.bucket !== 'function') {
      throw new LanceError('INVALID_ARGUMENT', 'Google Cloud Storage requires an SDK client with bucket access');
    }
    const prefix = normalizePrefix(options.prefix);
    const rootUri = googleCloudStorageRootUri(options.bucket, prefix);
    const bucket = options.client.bucket(options.bucket);
    if (typeof bucket !== 'object' || bucket === null ||
        !('file' in bucket) || typeof bucket.file !== 'function' ||
        !('getFiles' in bucket) || typeof bucket.getFiles !== 'function') {
      throw new LanceError('INVALID_ARGUMENT', 'Google Cloud Storage client returned an invalid bucket');
    }
    this.client = options.client;
    this.bucketName = options.bucket;
    this.bucket = bucket as GoogleCloudStorageBucketLike;
    this.storage = new ObjectStoreLanceStorage({
      rootUri,
      list: (uri, path) => this.listObjects(uri, path, false),
      listDirectories: (uri, path) => this.listDirectoryPaths(uri, path),
      listRecursive: (uri, path) => this.listObjects(uri, path, true),
      getSize: (location) => this.getObjectSize(location),
      readRange: (location, offset, length, requestOptions) =>
        this.readObjectRange(location, offset, length, requestOptions?.signal),
      writeIfAbsent: (uri, path, contents) => this.createObject(uri, path, contents),
      writeIfAbsentStream: (uri, path, produce) => this.createObjectStream(uri, path, produce),
      mutateIfUnchanged: (uri, path, expected, replacement) =>
        this.mutateObject(uri, path, expected, replacement),
      deleteIfExists: (uri, path) => this.deleteObject(uri, path),
    });
  }

  getRootUri(): string {
    return this.storage.getRootUri();
  }

  list(prefix: string): Promise<readonly string[]> {
    return this.storage.list(prefix);
  }

  listDirectories(prefix: string): Promise<readonly string[]> {
    return this.storage.listDirectories!(prefix);
  }

  listRecursive(prefix: string): Promise<readonly string[]> {
    return this.storage.listRecursive!(prefix);
  }

  open(path: string) {
    return this.storage.open(path);
  }

  openBasePath(basePath: string, path: string) {
    return this.storage.openBasePath(basePath, path);
  }

  openExternalBlob(uri: string) {
    return this.storage.openExternalBlob(uri);
  }

  writeIfAbsent(path: string, contents: Uint8Array): Promise<boolean> {
    return this.storage.writeIfAbsent(path, contents);
  }

  writeIfAbsentStream(path: string, produce: LanceStorageStreamProducer): Promise<boolean> {
    return this.storage.writeIfAbsentStream!(path, produce);
  }

  mutateIfUnchanged(
    path: string,
    expectedContents: Uint8Array,
    replacementContents?: Uint8Array,
  ): Promise<boolean> {
    return this.storage.mutateIfUnchanged!(path, expectedContents, replacementContents);
  }

  deleteIfExists(path: string): Promise<boolean> {
    return this.storage.deleteIfExists!(path);
  }

  private file(reference: GoogleCloudStorageObjectReference): GoogleCloudStorageFileLike {
    return this.bucketFor(reference.bucket).file(
      reference.key,
      reference.generation === undefined ? undefined : { generation: reference.generation },
    );
  }

  private bucketFor(bucket: string): GoogleCloudStorageBucketLike {
    if (bucket === this.bucketName) return this.bucket;
    const result = this.client.bucket(bucket);
    if (typeof result !== 'object' || result === null ||
        !('file' in result) || typeof result.file !== 'function' ||
        !('getFiles' in result) || typeof result.getFiles !== 'function') {
      throw new LanceError('INVALID_ARGUMENT', 'Google Cloud Storage client returned an invalid bucket');
    }
    return result as GoogleCloudStorageBucketLike;
  }

  private async listDirectoryPaths(rootUri: string, path: string): Promise<readonly string[]> {
    const root = parseGoogleCloudStorageUri(rootUri);
    const rootPrefix = root.key.replace(/\/+$/u, '');
    const normalized = normalizeObjectPath(path, true);
    const requestedKey = normalized === '' ? rootPrefix : joinObjectKey(rootPrefix, normalized);
    const prefix = requestedKey === '' ? '' : requestedKey + '/';
    const keys: string[] = [];
    let pageToken: string | undefined;
    try {
      do {
        const [files, , response] = await this.bucketFor(root.bucket).getFiles({
          prefix, delimiter: '/', autoPaginate: false, ...(pageToken === undefined ? {} : { pageToken }),
        });
        if (response === undefined) {
          const all = await this.listObjects(rootUri, path, true);
          return immediateDirectoryPaths(all, normalized);
        }
        const page = response as { prefixes?: readonly string[]; nextPageToken?: string };
        for (const key of [...(page.prefixes ?? []), ...files.map((file) => (file as unknown as { name?: string }).name)]) {
          if (typeof key === 'string' && key.startsWith(prefix)) {
            keys.push(rootPrefix === '' ? key : key.slice(rootPrefix.length + 1));
          }
        }
        if (pageToken !== undefined && pageToken === page.nextPageToken) {
          throw new LanceError('IO_FAILURE', 'Google Cloud Storage repeated a directory listing page token');
        }
        pageToken = page.nextPageToken;
      } while (pageToken !== undefined);
    } catch (error) {
      if (error instanceof LanceError) throw error;
      throw ioFailure('Cannot list Google Cloud Storage Lance directories', error);
    }
    return immediateDirectoryPaths(keys, normalized);
  }

  private async listObjects(rootUri: string, path: string, recursive: boolean): Promise<readonly string[]> {
    const root = parseGoogleCloudStorageUri(rootUri);
    const rootPrefix = root.key.replace(/\/+$/u, '');
    const normalizedPrefix = normalizeObjectPath(path, true);
    const requestedKey = normalizedPrefix === '' ? rootPrefix : joinObjectKey(rootPrefix, normalizedPrefix);
    const requestPrefix = requestedKey === '' ? '' : `${requestedKey.replace(/\/+$/u, '')}/`;
    let files: readonly GoogleCloudStorageFileLike[];
    try {
      const [result] = await this.bucketFor(root.bucket).getFiles({
        prefix: requestPrefix,
        autoPaginate: true,
        ...(recursive ? {} : { delimiter: '/' }),
      });
      files = result;
    } catch (error) {
      throw ioFailure('Cannot list Google Cloud Storage Lance objects', error);
    }
    const objects: string[] = [];
    for (const file of files) {
      const key = (file as unknown as { name?: unknown }).name;
      if (typeof key !== 'string' || !key.startsWith(requestPrefix)) continue;
      const relativeToRoot = rootPrefix === '' ? key : key.slice(rootPrefix.length + 1);
      if (relativeToRoot.length === 0 || relativeToRoot.endsWith('/')) continue;
      const afterPrefix = normalizedPrefix === ''
        ? relativeToRoot
        : relativeToRoot.slice(normalizedPrefix.length + 1);
      if (afterPrefix.length === 0) continue;
      if (recursive || !afterPrefix.includes('/')) objects.push(relativeToRoot);
    }
    return objects.sort();
  }

  private async getObjectSize(location: ObjectStoreLanceLocation): Promise<bigint> {
    const reference = referenceForLocation(location);
    try {
      const [metadata] = await this.file(reference).getMetadata();
      return metadataSize(metadata);
    } catch (error) {
      if (error instanceof LanceError) throw error;
      if (isMissingObject(error)) {
        throw new LanceError('NOT_FOUND', 'Google Cloud Storage Lance object was not found', { cause: error });
      }
      throw ioFailure('Cannot read Google Cloud Storage Lance object metadata', error);
    }
  }

  private async readObjectRange(
    location: ObjectStoreLanceLocation,
    offset: bigint,
    length: number,
    signal?: AbortSignal,
  ): Promise<Uint8Array> {
    const reference = referenceForLocation(location);
    if (offset > BigInt(Number.MAX_SAFE_INTEGER) || offset + BigInt(length) - 1n > BigInt(Number.MAX_SAFE_INTEGER)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Google Cloud Storage SDK byte ranges must fit within JavaScript safe integers');
    }
    const stream = this.file(reference).createReadStream({
      start: Number(offset),
      end: Number(offset + BigInt(length) - 1n),
      validation: false,
      decompress: false,
    });
    const abortStream = () => stream.destroy(signal?.reason instanceof Error ? signal.reason : undefined);
    if (signal?.aborted) {
      abortStream();
      signal.throwIfAborted();
    }
    signal?.addEventListener('abort', abortStream, { once: true });
    const chunks: Uint8Array[] = [];
    let byteLength = 0;
    try {
      for await (const chunk of stream) {
        if (!(chunk instanceof Uint8Array)) {
          throw new LanceError('IO_FAILURE', 'Google Cloud Storage range stream returned a non-byte chunk');
        }
        chunks.push(chunk);
        byteLength += chunk.byteLength;
      }
      signal?.throwIfAborted();
    } catch (error) {
      if (signal?.aborted) throw error;
      if (error instanceof LanceError) throw error;
      if (isMissingObject(error)) throw new LanceError('NOT_FOUND', 'Google Cloud Storage Lance object was not found', { cause: error });
      throw ioFailure('Cannot read a Google Cloud Storage Lance object range', error);
    } finally {
      signal?.removeEventListener('abort', abortStream);
    }
    const bytes = new Uint8Array(byteLength);
    let cursor = 0;
    for (const chunk of chunks) {
      bytes.set(chunk, cursor);
      cursor += chunk.byteLength;
    }
    return bytes;
  }

  private async createObject(rootUri: string, path: string, contents: Uint8Array): Promise<boolean> {
    const root = parseGoogleCloudStorageUri(rootUri);
    const reference = { ...root, key: joinObjectKey(root.key, normalizeObjectPath(path)) };
    try {
      await this.bucketFor(reference.bucket).file(reference.key, {
        preconditionOpts: { ifGenerationMatch: 0 },
      }).save(contents, { resumable: false, validation: false });
      return true;
    } catch (error) {
      if (isGenerationMismatch(error)) return false;
      throw ioFailure('Cannot create a Google Cloud Storage Lance object', error);
    }
  }

  private async createObjectStream(
    rootUri: string,
    path: string,
    produce: LanceStorageStreamProducer,
  ): Promise<boolean> {
    const root = parseGoogleCloudStorageUri(rootUri);
    const reference = { ...root, key: joinObjectKey(root.key, normalizeObjectPath(path)) };
    const stream = this.bucketFor(reference.bucket).file(reference.key, {
      preconditionOpts: { ifGenerationMatch: 0 },
    }).createWriteStream({ resumable: true, validation: false });
    const completed = new Promise<void>((resolve, reject) => {
      stream.once('finish', resolve);
      stream.once('error', reject);
      stream.once('close', () => {
        if (!stream.writableFinished) reject(new Error('Google Cloud Storage upload stream closed before finishing'));
      });
    });
    try {
      let bytesWritten = 0n;
      const production = Promise.resolve().then(() => produce(async (chunk) => {
        if (!(chunk instanceof Uint8Array)) {
          throw new LanceError('INVALID_ARGUMENT', 'Lance stream chunks must be Uint8Array values');
        }
        await new Promise<void>((resolve, reject) => {
          stream.write(chunk, (error) => error == null ? resolve() : reject(error));
        });
        bytesWritten += BigInt(chunk.byteLength);
      }));
      const uploadFailure = completed.then(() => new Promise<never>(() => {}));
      const reportedSize = await Promise.race([production, uploadFailure]);
      if (reportedSize !== bytesWritten) {
        throw new LanceError('INTERNAL_ERROR', 'Lance stream size does not match bytes written');
      }
      stream.end();
      await completed;
      return true;
    } catch (error) {
      stream.destroy(error instanceof Error ? error : new Error('Lance stream producer failed', { cause: error }));
      await completed.catch(() => undefined);
      if (isGenerationMismatch(error)) return false;
      throw ioFailure('Cannot stream-create a Google Cloud Storage Lance object', error);
    }
  }

  private async readGeneration(
    reference: GoogleCloudStorageObjectReference,
    expectedByteLength: number,
  ): Promise<{ readonly generation: string; readonly contents: Uint8Array } | undefined> {
    let metadata: GoogleCloudStorageObjectMetadata;
    try {
      [metadata] = await this.file(reference).getMetadata();
    } catch (error) {
      if (isMissingObject(error)) return undefined;
      throw ioFailure('Cannot read Google Cloud Storage Lance object before conditional mutation', error);
    }
    if (metadataSize(metadata) !== BigInt(expectedByteLength)) return undefined;
    const generation = metadataGeneration(metadata);
    const exactVersion = this.file({ ...reference, generation });
    const chunks: Uint8Array[] = [];
    let size = 0;
    try {
      for await (const chunk of exactVersion.createReadStream({ validation: false, decompress: false })) {
        if (!(chunk instanceof Uint8Array)) {
          throw new LanceError('IO_FAILURE', 'Google Cloud Storage object stream returned a non-byte chunk');
        }
        chunks.push(chunk);
        size += chunk.byteLength;
      }
    } catch (error) {
      if (error instanceof LanceError) throw error;
      if (isMissingObject(error)) return undefined;
      throw ioFailure('Cannot read Google Cloud Storage Lance object for conditional mutation', error);
    }
    const contents = new Uint8Array(size);
    let cursor = 0;
    for (const chunk of chunks) {
      contents.set(chunk, cursor);
      cursor += chunk.byteLength;
    }
    return { generation, contents };
  }

  private async mutateObject(
    rootUri: string,
    path: string,
    expectedContents: Uint8Array,
    replacementContents?: Uint8Array,
  ): Promise<boolean> {
    const root = parseGoogleCloudStorageUri(rootUri);
    const reference = { ...root, key: joinObjectKey(root.key, normalizeObjectPath(path)) };
    const snapshot = await this.readGeneration(reference, expectedContents.byteLength);
    if (snapshot === undefined || !equalBytes(snapshot.contents, expectedContents)) return false;
    const conditionalFile = this.bucketFor(reference.bucket).file(reference.key, {
      preconditionOpts: { ifGenerationMatch: snapshot.generation },
    });
    try {
      if (replacementContents === undefined) {
        await conditionalFile.delete();
      } else {
        await conditionalFile.save(replacementContents, { resumable: false, validation: false });
      }
      return true;
    } catch (error) {
      if (isGenerationMismatch(error) || isMissingObject(error)) return false;
      throw ioFailure('Cannot conditionally mutate a Google Cloud Storage Lance object', error);
    }
  }

  private async deleteObject(rootUri: string, path: string): Promise<boolean> {
    const root = parseGoogleCloudStorageUri(rootUri);
    const reference = { ...root, key: joinObjectKey(root.key, normalizeObjectPath(path)) };
    let metadata: GoogleCloudStorageObjectMetadata;
    try {
      [metadata] = await this.file(reference).getMetadata();
    } catch (error) {
      if (isMissingObject(error)) return false;
      throw ioFailure('Cannot read Google Cloud Storage Lance object before removal', error);
    }
    const generation = metadataGeneration(metadata);
    try {
      await this.bucketFor(reference.bucket).file(reference.key, {
        preconditionOpts: { ifGenerationMatch: generation },
      }).delete();
      return true;
    } catch (error) {
      if (isGenerationMismatch(error) || isMissingObject(error)) return false;
      throw ioFailure('Cannot remove a Google Cloud Storage Lance object', error);
    }
  }
}
