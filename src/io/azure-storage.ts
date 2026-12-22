import { PassThrough } from 'node:stream';
import { LanceError } from '../errors.js';
import { immediateDirectoryPaths } from './list-directories.js';
import { ObjectStoreLanceStorage, type ObjectStoreLanceLocation } from './object-store-storage.js';
import type { LanceStorageStreamProducer, LanceWritableStorage } from './storage.js';

/** Minimal client surface implemented by the Azure Blob Storage SDK. */
export interface AzureBlobServiceClientLike {
  readonly url: string;
  getContainerClient(containerName: string): unknown;
}

/** Azure Blob Storage client adapter options. */
export interface AzureBlobLanceStorageOptions {
  /** A configured Azure SDK `BlobServiceClient`. */
  readonly client: AzureBlobServiceClientLike;
  /** Container that contains the table. */
  readonly container: string;
  /** Optional blob-name prefix for the table root. */
  readonly prefix?: string;
  /** Block size for streamed file creation. Defaults to 8 MiB. */
  readonly streamBlockSize?: number;
  /** Maximum concurrent block uploads. Defaults to 4. */
  readonly streamConcurrency?: number;
}

interface AzureBlobConditions {
  readonly ifMatch?: string;
  readonly ifNoneMatch?: string;
}

interface AzureBlobProperties {
  readonly contentLength?: number;
  readonly etag?: string;
}

interface AzureBlobClientLike {
  getProperties(): Promise<AzureBlobProperties>;
  download(
    offset?: number,
    count?: number,
    options?: { readonly abortSignal?: AbortSignal; readonly conditions?: AzureBlobConditions },
  ): Promise<{ readonly readableStreamBody?: unknown }>;
  deleteIfExists(options?: { readonly conditions?: AzureBlobConditions }): Promise<{ readonly succeeded: boolean }>;
}

interface AzureBlockBlobClientLike extends AzureBlobClientLike {
  uploadData(
    contents: Uint8Array,
    options?: { readonly conditions?: AzureBlobConditions },
  ): Promise<unknown>;
  uploadStream(
    stream: NodeJS.ReadableStream,
    bufferSize?: number,
    maxConcurrency?: number,
    options?: { readonly conditions?: AzureBlobConditions },
  ): Promise<unknown>;
}

interface AzureBlobItemLike {
  readonly name?: string;
  readonly kind?: string;
}

interface AzureBlobContainerClientLike {
  listBlobsFlat(options?: { readonly prefix?: string }): AsyncIterable<AzureBlobItemLike>;
  listBlobsByHierarchy?(delimiter: string, options?: { readonly prefix?: string }): AsyncIterable<AzureBlobItemLike>;
  getBlobClient(blobName: string): AzureBlobClientLike;
  getBlockBlobClient(blobName: string): AzureBlockBlobClientLike;
}

interface AzureObjectReference {
  readonly container: string;
  readonly key: string;
}

const DEFAULT_STREAM_BLOCK_SIZE = 8 * 1024 * 1024;
const DEFAULT_STREAM_CONCURRENCY = 4;

function normalizeObjectPath(path: string, allowEmpty = false): string {
  if (allowEmpty && path === '') return '';
  if (typeof path !== 'string' || path.length === 0 || path.startsWith('/') || path.includes('\\') ||
      path.split('/').some((segment) => segment.length === 0 || segment === '.' || segment === '..')) {
    throw new LanceError('INVALID_ARGUMENT', 'Azure Blob Lance paths must be normalized relative POSIX paths');
  }
  return path;
}

function normalizePrefix(prefix: string | undefined): string {
  if (prefix === undefined || prefix === '') return '';
  if (prefix.startsWith('/')) {
    throw new LanceError('INVALID_ARGUMENT', 'Azure Blob Lance prefixes must be relative POSIX paths');
  }
  return normalizeObjectPath(prefix.endsWith('/') ? prefix.slice(0, -1) : prefix);
}

function validateContainerName(container: string): string {
  if (typeof container !== 'string' || container.length < 3 || container.length > 63 ||
      !/^[a-z0-9](?:[a-z0-9-]*[a-z0-9])$/u.test(container) || container.includes('--')) {
    throw new LanceError('INVALID_ARGUMENT', 'Azure Blob container must be a valid container name');
  }
  return container;
}

function encodeObjectPath(path: string): string {
  return path.split('/').map(encodeURIComponent).join('/');
}

function joinObjectKey(prefix: string, path: string): string {
  return prefix === '' ? path : `${prefix.replace(/\/+$/u, '')}/${path}`;
}

function azureInternalRootUri(container: string, prefix: string): string {
  return `az://${container}/${prefix === '' ? '' : `${encodeObjectPath(prefix)}/`}`;
}

function azureRootUri(container: string, endpoint: URL, prefix: string): string {
  const hostname = endpoint.hostname.toLowerCase();
  const hasAccountQualifiedHost = endpoint.port === '' &&
    (hostname.endsWith('.blob.core.windows.net') || hostname.endsWith('.dfs.core.windows.net'));
  const authority = hasAccountQualifiedHost
    ? `${encodeURIComponent(container)}@${endpoint.host}`
    : encodeURIComponent(container);
  return `az://${authority}/${prefix === '' ? '' : `${encodeObjectPath(prefix)}/`}`;
}

function sameAzureAccountHost(left: string, right: string): boolean {
  const normalize = (host: string) => host.toLowerCase()
    .replace(/\.dfs\.core\.windows\.net$/u, '.blob.core.windows.net');
  return normalize(left) === normalize(right);
}

function parseAzureUri(uri: string, endpoint: URL, allowEmptyKey = false): AzureObjectReference {
  let parsed: URL;
  try {
    parsed = new URL(uri);
  } catch (error) {
    throw new LanceError('INVALID_ARGUMENT', 'Azure Blob locations must be absolute az:// URIs', { cause: error });
  }
  if (parsed.protocol !== 'az:' || parsed.password !== '' || parsed.port !== '' || parsed.hash !== '' || parsed.search !== '') {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Azure Blob storage resolves az:// object locations without URI credentials');
  }

  let container: string;
  if (parsed.username !== '') {
    try {
      container = decodeURIComponent(parsed.username);
    } catch (error) {
      throw new LanceError('INVALID_ARGUMENT', 'Azure Blob URI contains an invalid container escape', { cause: error });
    }
    if (!sameAzureAccountHost(parsed.host, endpoint.host)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Azure Blob URI belongs to a different storage endpoint');
    }
  } else {
    container = parsed.hostname;
  }
  validateContainerName(container);

  let key: string;
  try {
    key = decodeURIComponent(parsed.pathname.replace(/^\//u, ''));
  } catch (error) {
    throw new LanceError('INVALID_ARGUMENT', 'Azure Blob URI contains an invalid path escape', { cause: error });
  }
  if (allowEmptyKey) key = key.replace(/\/+$/u, '');
  return { container, key: normalizeObjectPath(key, allowEmptyKey) };
}

function azureReferenceForLocation(
  location: ObjectStoreLanceLocation,
  endpoint: URL,
): AzureObjectReference {
  if (location.kind === 'root') {
    const root = parseAzureUri(location.rootUri, endpoint, true);
    return { ...root, key: joinObjectKey(root.key, normalizeObjectPath(location.path)) };
  }
  if (location.kind === 'basePath') {
    const base = parseAzureUri(location.basePath, endpoint, true);
    return { ...base, key: joinObjectKey(base.key, normalizeObjectPath(location.path)) };
  }
  return parseAzureUri(location.uri, endpoint);
}

function internalAzureUri(uri: string, endpoint: URL, allowEmptyKey: boolean): string {
  const reference = parseAzureUri(uri, endpoint, allowEmptyKey);
  return `az://${encodeURIComponent(reference.container)}/${reference.key === '' ? '' : encodeObjectPath(reference.key)}`;
}

function azureStatusCode(error: unknown): number | undefined {
  if (typeof error !== 'object' || error === null) return undefined;
  const record = error as Record<string, unknown>;
  for (const key of ['statusCode', 'status'] as const) {
    const value = record[key];
    if (typeof value === 'number') return value;
    if (typeof value === 'string' && /^\d{3}$/u.test(value)) return Number(value);
  }
  if ('$metadata' in record) {
    const metadata = record.$metadata;
    if (typeof metadata === 'object' && metadata !== null &&
        'httpStatusCode' in metadata && typeof metadata.httpStatusCode === 'number') {
      return metadata.httpStatusCode;
    }
  }
  return undefined;
}

function azureErrorCode(error: unknown): string | undefined {
  if (typeof error !== 'object' || error === null) return undefined;
  const record = error as Record<string, unknown>;
  for (const key of ['code', 'name'] as const) {
    if (typeof record[key] === 'string') return record[key] as string;
  }
  return undefined;
}

function isMissingAzureBlob(error: unknown): boolean {
  const code = azureErrorCode(error);
  return azureStatusCode(error) === 404 || code === 'BlobNotFound' || code === 'ContainerNotFound' ||
    code === 'ResourceNotFound';
}

function isAzurePreconditionFailure(error: unknown): boolean {
  return azureStatusCode(error) === 412 || azureErrorCode(error) === 'ConditionNotMet';
}

function ioFailure(message: string, cause: unknown): LanceError {
  return new LanceError('IO_FAILURE', message, { cause });
}

function blobSize(properties: AzureBlobProperties): bigint {
  const size = properties.contentLength;
  if (typeof size !== 'number' || !Number.isSafeInteger(size) || size < 0) {
    throw new LanceError('IO_FAILURE', 'Azure Blob metadata returned an invalid object size');
  }
  return BigInt(size);
}

function isAsyncIterable(value: unknown): value is AsyncIterable<unknown> {
  return typeof value === 'object' && value !== null && Symbol.asyncIterator in value &&
    typeof (value as { readonly [Symbol.asyncIterator]?: unknown })[Symbol.asyncIterator] === 'function';
}

function equalBytes(left: Uint8Array, right: Uint8Array): boolean {
  if (left.byteLength !== right.byteLength) return false;
  for (let index = 0; index < left.byteLength; index += 1) {
    if (left[index] !== right[index]) return false;
  }
  return true;
}

/** Azure Blob Storage SDK adapter for Lance random-access and write operations. */
export class AzureBlobLanceStorage implements LanceWritableStorage {
  private readonly client: AzureBlobServiceClientLike;
  private readonly endpoint: URL;
  private readonly rootUri: string;
  private readonly storage: ObjectStoreLanceStorage;
  private readonly streamBlockSize: number;
  private readonly streamConcurrency: number;

  constructor(options: AzureBlobLanceStorageOptions) {
    if (options === null || typeof options !== 'object' || options.client === null ||
        typeof options.client !== 'object' || typeof options.client.url !== 'string' ||
        typeof options.client.getContainerClient !== 'function') {
      throw new LanceError('INVALID_ARGUMENT', 'Azure Blob storage requires a configured BlobServiceClient');
    }
    let endpoint: URL;
    try {
      endpoint = new URL(options.client.url);
    } catch (error) {
      throw new LanceError('INVALID_ARGUMENT', 'Azure Blob client URL must be absolute', { cause: error });
    }
    if ((endpoint.protocol !== 'https:' && endpoint.protocol !== 'http:') ||
        endpoint.username !== '' || endpoint.password !== '') {
      throw new LanceError('INVALID_ARGUMENT', 'Azure Blob client URL must be an HTTP endpoint without embedded credentials');
    }

    const containerName = validateContainerName(options.container);
    const prefix = normalizePrefix(options.prefix);
    const streamBlockSize = options.streamBlockSize ?? DEFAULT_STREAM_BLOCK_SIZE;
    const streamConcurrency = options.streamConcurrency ?? DEFAULT_STREAM_CONCURRENCY;
    if (!Number.isSafeInteger(streamBlockSize) || streamBlockSize < 1 ||
        !Number.isSafeInteger(streamConcurrency) || streamConcurrency < 1) {
      throw new LanceError('INVALID_ARGUMENT', 'Azure Blob stream block size and concurrency must be positive safe integers');
    }

    this.client = options.client;
    this.endpoint = endpoint;
    this.rootUri = azureRootUri(containerName, endpoint, prefix);
    this.streamBlockSize = streamBlockSize;
    this.streamConcurrency = streamConcurrency;
    this.containerFor(containerName);
    this.storage = new ObjectStoreLanceStorage({
      rootUri: azureInternalRootUri(containerName, prefix),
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
    return this.rootUri;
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

  async openBasePath(basePath: string, path: string) {
    let normalizedBasePath = basePath;
    if (basePath.startsWith('az://')) {
      normalizedBasePath = internalAzureUri(basePath, this.endpoint, true);
    }
    return this.storage.openBasePath(normalizedBasePath, path);
  }

  async openExternalBlob(uri: string) {
    return this.storage.openExternalBlob(internalAzureUri(uri, this.endpoint, false));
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

  private containerFor(name: string): AzureBlobContainerClientLike {
    const container = this.client.getContainerClient(name);
    if (typeof container !== 'object' || container === null ||
        !('listBlobsFlat' in container) || typeof container.listBlobsFlat !== 'function' ||
        !('getBlobClient' in container) || typeof container.getBlobClient !== 'function' ||
        !('getBlockBlobClient' in container) || typeof container.getBlockBlobClient !== 'function') {
      throw new LanceError('INVALID_ARGUMENT', 'Azure Blob service client returned an invalid container client');
    }
    return container as AzureBlobContainerClientLike;
  }

  private blobFor(reference: AzureObjectReference): AzureBlobClientLike {
    return this.containerFor(reference.container).getBlobClient(reference.key);
  }

  private blockBlobFor(reference: AzureObjectReference): AzureBlockBlobClientLike {
    return this.containerFor(reference.container).getBlockBlobClient(reference.key);
  }

  private async listDirectoryPaths(rootUri: string, path: string): Promise<readonly string[]> {
    const root = parseAzureUri(rootUri, this.endpoint, true);
    const rootPrefix = root.key.replace(/\/+$/u, '');
    const normalized = normalizeObjectPath(path, true);
    const requestedKey = normalized === '' ? rootPrefix : joinObjectKey(rootPrefix, normalized);
    const prefix = requestedKey === '' ? '' : requestedKey + '/';
    const container = this.containerFor(root.container);
    if (container.listBlobsByHierarchy === undefined) {
      return immediateDirectoryPaths(await this.listObjects(rootUri, path, true), normalized);
    }
    const keys: string[] = [];
    try {
      for await (const item of container.listBlobsByHierarchy('/', { prefix })) {
        if (typeof item.name === 'string' && item.name.startsWith(prefix)) {
          keys.push(rootPrefix === '' ? item.name : item.name.slice(rootPrefix.length + 1));
        }
      }
    } catch (error) {
      throw ioFailure('Cannot list Azure Blob Lance directories', error);
    }
    return immediateDirectoryPaths(keys, normalized);
  }

  private async listObjects(
    rootUri: string,
    path: string,
    recursive: boolean,
  ): Promise<readonly string[]> {
    const root = parseAzureUri(rootUri, this.endpoint, true);
    const rootPrefix = root.key.replace(/\/+$/u, '');
    const normalizedPrefix = normalizeObjectPath(path, true);
    const requestedKey = normalizedPrefix === '' ? rootPrefix : joinObjectKey(rootPrefix, normalizedPrefix);
    const requestPrefix = requestedKey === '' ? '' : `${requestedKey.replace(/\/+$/u, '')}/`;
    const objects: string[] = [];
    try {
      const container = this.containerFor(root.container);
      const listing = !recursive && container.listBlobsByHierarchy !== undefined
        ? container.listBlobsByHierarchy('/', { prefix: requestPrefix })
        : container.listBlobsFlat({ prefix: requestPrefix });
      for await (const blob of listing) {
        if (blob.kind === 'prefix') continue;
        const key = blob.name;
        if (typeof key !== 'string' || !key.startsWith(requestPrefix)) continue;
        const relativeToRoot = rootPrefix === '' ? key : key.slice(rootPrefix.length + 1);
        if (relativeToRoot.length === 0 || relativeToRoot.endsWith('/')) continue;
        const afterPrefix = normalizedPrefix === ''
          ? relativeToRoot
          : relativeToRoot.slice(normalizedPrefix.length + 1);
        if (afterPrefix.length === 0) continue;
        if (recursive || !afterPrefix.includes('/')) objects.push(relativeToRoot);
      }
    } catch (error) {
      throw ioFailure('Cannot list Azure Blob Lance objects', error);
    }
    return objects.sort();
  }

  private async getObjectSize(location: ObjectStoreLanceLocation): Promise<bigint> {
    const reference = azureReferenceForLocation(location, this.endpoint);
    try {
      return blobSize(await this.blobFor(reference).getProperties());
    } catch (error) {
      if (error instanceof LanceError) throw error;
      if (isMissingAzureBlob(error)) {
        throw new LanceError('NOT_FOUND', 'Azure Blob Lance object was not found', { cause: error });
      }
      throw ioFailure('Cannot read Azure Blob Lance object metadata', error);
    }
  }

  private async readObjectRange(
    location: ObjectStoreLanceLocation,
    offset: bigint,
    length: number,
    signal?: AbortSignal,
  ): Promise<Uint8Array> {
    if (offset > BigInt(Number.MAX_SAFE_INTEGER) || offset + BigInt(length) > BigInt(Number.MAX_SAFE_INTEGER)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Azure Blob SDK byte ranges must fit within JavaScript safe integers');
    }
    signal?.throwIfAborted();
    const reference = azureReferenceForLocation(location, this.endpoint);
    try {
      const response = await this.blobFor(reference).download(
        Number(offset),
        length,
        signal === undefined ? undefined : { abortSignal: signal },
      );
      const body = response.readableStreamBody;
      if (body === undefined || body === null) {
        throw new LanceError('IO_FAILURE', 'Azure Blob range read returned no response body');
      }
      if (!isAsyncIterable(body)) {
        throw new LanceError('IO_FAILURE', 'Azure Blob range read returned a non-stream body');
      }
      const chunks: Uint8Array[] = [];
      let byteLength = 0;
      for await (const chunk of body) {
        if (!(chunk instanceof Uint8Array)) {
          throw new LanceError('IO_FAILURE', 'Azure Blob range stream returned a non-byte chunk');
        }
        chunks.push(chunk);
        byteLength += chunk.byteLength;
      }
      signal?.throwIfAborted();
      const result = new Uint8Array(byteLength);
      let cursor = 0;
      for (const chunk of chunks) {
        result.set(chunk, cursor);
        cursor += chunk.byteLength;
      }
      return result;
    } catch (error) {
      if (signal?.aborted || error instanceof LanceError) throw error;
      if (isMissingAzureBlob(error)) {
        throw new LanceError('NOT_FOUND', 'Azure Blob Lance object was not found', { cause: error });
      }
      throw ioFailure('Cannot read an Azure Blob Lance object range', error);
    }
  }

  private async createObject(rootUri: string, path: string, contents: Uint8Array): Promise<boolean> {
    const root = parseAzureUri(rootUri, this.endpoint, true);
    const reference = { ...root, key: joinObjectKey(root.key, normalizeObjectPath(path)) };
    try {
      await this.blockBlobFor(reference).uploadData(contents, { conditions: { ifNoneMatch: '*' } });
      return true;
    } catch (error) {
      if (isAzurePreconditionFailure(error)) return false;
      if (azureStatusCode(error) === 409 && azureErrorCode(error) === 'BlobAlreadyExists') return false;
      throw ioFailure('Cannot create an Azure Blob Lance object', error);
    }
  }

  private async createObjectStream(
    rootUri: string,
    path: string,
    produce: LanceStorageStreamProducer,
  ): Promise<boolean> {
    const root = parseAzureUri(rootUri, this.endpoint, true);
    const reference = { ...root, key: joinObjectKey(root.key, normalizeObjectPath(path)) };
    const stream = new PassThrough({ highWaterMark: this.streamBlockSize });
    const blockBlob = this.blockBlobFor(reference);
    const streamFailure = new Promise<never>((_, reject) => {
      stream.once('error', reject);
      stream.once('close', () => {
        if (!stream.writableFinished || !stream.readableEnded) {
          reject(new Error('Azure Blob upload stream closed before finishing'));
        }
      });
    });
    let uploadFailure: unknown;
    const upload = Promise.resolve().then(() => blockBlob.uploadStream(
      stream,
      this.streamBlockSize,
      this.streamConcurrency,
      { conditions: { ifNoneMatch: '*' } },
    ));
    void upload.catch((error: unknown) => {
      uploadFailure = error;
      stream.destroy(error instanceof Error ? error : undefined);
    });

    let bytesWritten = 0n;
    try {
      const production = Promise.resolve().then(() => produce(async (chunk) => {
        if (!(chunk instanceof Uint8Array)) {
          throw new LanceError('INVALID_ARGUMENT', 'Lance stream chunks must be Uint8Array values');
        }
        await new Promise<void>((resolve, reject) => {
          stream.write(chunk, (error) => error == null ? resolve() : reject(error));
        });
        bytesWritten += BigInt(chunk.byteLength);
      }));
      const uploadFailed = upload.then(() => new Promise<never>(() => {}));
      const reportedSize = await Promise.race([production, uploadFailed, streamFailure]);
      if (reportedSize !== bytesWritten) {
        throw new LanceError('INTERNAL_ERROR', 'Lance stream size does not match bytes written');
      }
      stream.end();
      await Promise.race([upload, streamFailure]);
      return true;
    } catch (error) {
      stream.destroy(error instanceof Error ? error : undefined);
      const cause = uploadFailure ?? error;
      if (isAzurePreconditionFailure(cause)) return false;
      if (azureStatusCode(cause) === 409 && azureErrorCode(cause) === 'BlobAlreadyExists') return false;
      throw ioFailure('Cannot stream-create an Azure Blob Lance object', cause);
    }
  }

  private async readCurrentObject(
    reference: AzureObjectReference,
    etag: string,
    expectedSize: number,
  ): Promise<Uint8Array> {
    if (expectedSize === 0) return new Uint8Array(0);
    const response = await this.blobFor(reference).download(0, expectedSize, {
      conditions: { ifMatch: etag },
    });
    const body = response.readableStreamBody;
    if (!isAsyncIterable(body)) {
      if (expectedSize === 0 && (body === undefined || body === null)) return new Uint8Array(0);
      throw new LanceError('IO_FAILURE', 'Azure Blob object read returned no response stream');
    }
    const chunks: Uint8Array[] = [];
    let byteLength = 0;
    for await (const chunk of body) {
      if (!(chunk instanceof Uint8Array)) {
        throw new LanceError('IO_FAILURE', 'Azure Blob object stream returned a non-byte chunk');
      }
      chunks.push(chunk);
      byteLength += chunk.byteLength;
    }
    const result = new Uint8Array(byteLength);
    let cursor = 0;
    for (const chunk of chunks) {
      result.set(chunk, cursor);
      cursor += chunk.byteLength;
    }
    return result;
  }

  private async mutateObject(
    rootUri: string,
    path: string,
    expectedContents: Uint8Array,
    replacementContents?: Uint8Array,
  ): Promise<boolean> {
    const root = parseAzureUri(rootUri, this.endpoint, true);
    const reference = { ...root, key: joinObjectKey(root.key, normalizeObjectPath(path)) };
    let properties: AzureBlobProperties;
    try {
      properties = await this.blobFor(reference).getProperties();
    } catch (error) {
      if (isMissingAzureBlob(error)) return false;
      throw ioFailure('Cannot read Azure Blob Lance object before conditional mutation', error);
    }
    if (blobSize(properties) !== BigInt(expectedContents.byteLength)) return false;
    const etag = properties.etag;
    if (typeof etag !== 'string' || etag.length === 0) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Azure Blob conditional mutation requires object ETags');
    }

    let current: Uint8Array;
    try {
      current = await this.readCurrentObject(reference, etag, expectedContents.byteLength);
    } catch (error) {
      if (isMissingAzureBlob(error) || isAzurePreconditionFailure(error)) return false;
      if (error instanceof LanceError) throw error;
      throw ioFailure('Cannot read Azure Blob Lance object for conditional mutation', error);
    }
    if (!equalBytes(current, expectedContents)) return false;

    try {
      if (replacementContents === undefined) {
        const result = await this.blobFor(reference).deleteIfExists({ conditions: { ifMatch: etag } });
        return result.succeeded;
      }
      await this.blockBlobFor(reference).uploadData(replacementContents, { conditions: { ifMatch: etag } });
      return true;
    } catch (error) {
      if (isMissingAzureBlob(error) || isAzurePreconditionFailure(error)) return false;
      throw ioFailure('Cannot conditionally mutate an Azure Blob Lance object', error);
    }
  }

  private async deleteObject(rootUri: string, path: string): Promise<boolean> {
    const root = parseAzureUri(rootUri, this.endpoint, true);
    const reference = { ...root, key: joinObjectKey(root.key, normalizeObjectPath(path)) };
    try {
      const result = await this.blobFor(reference).deleteIfExists({ conditions: { ifMatch: '*' } });
      return result.succeeded;
    } catch (error) {
      if (isMissingAzureBlob(error) || isAzurePreconditionFailure(error)) return false;
      throw ioFailure('Cannot remove an Azure Blob Lance object', error);
    }
  }
}
