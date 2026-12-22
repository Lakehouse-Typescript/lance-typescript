import {
  AbortMultipartUploadCommand,
  CompleteMultipartUploadCommand,
  CreateMultipartUploadCommand,
  DeleteObjectCommand,
  GetObjectCommand,
  HeadObjectCommand,
  ListObjectsV2Command,
  PutObjectCommand,
  S3Client,
  UploadPartCommand,
} from '@aws-sdk/client-s3';
import { LanceError } from '../errors.js';
import { ObjectStoreLanceStorage, type ObjectStoreLanceLocation } from './object-store-storage.js';
import type { LanceStorageStreamProducer, LanceWritableStorage } from './storage.js';

export interface S3LanceStorageOptions {
  /** AWS SDK v3 client configured for AWS S3 or an S3-compatible endpoint. */
  readonly client: S3Client;
  /** Bucket that contains the table. */
  readonly bucket: string;
  /** Optional object-key prefix for the table root. */
  readonly prefix?: string;
  /** Account ID expected for AWS S3 requests. */
  readonly expectedBucketOwner?: string;
}

interface S3ObjectReference {
  readonly bucket: string;
  readonly key: string;
  readonly versionId?: string;
}

function normalizeObjectPath(path: string, allowEmpty = false): string {
  if (allowEmpty && path === '') return '';
  if (typeof path !== 'string' || path.length === 0 || path.startsWith('/') || path.includes('\\') ||
      path.split('/').some((segment) => segment.length === 0 || segment === '.' || segment === '..')) {
    throw new LanceError('INVALID_ARGUMENT', 'S3 Lance paths must be normalized relative POSIX paths');
  }
  return path;
}

function normalizePrefix(prefix: string | undefined): string {
  if (prefix === undefined || prefix === '') return '';
  if (prefix.startsWith('/')) {
    throw new LanceError('INVALID_ARGUMENT', 'S3 Lance prefixes must be relative POSIX paths');
  }
  const normalized = prefix.endsWith('/') ? prefix.slice(0, -1) : prefix;
  return normalizeObjectPath(normalized);
}

function encodeS3Path(path: string): string {
  return path.split('/').map(encodeURIComponent).join('/');
}

function s3RootUri(bucket: string, prefix: string): string {
  if (typeof bucket !== 'string' ||
      !/^[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]$/u.test(bucket) ||
      bucket.includes('..') || /^\d{1,3}(?:\.\d{1,3}){3}$/u.test(bucket)) {
    throw new LanceError('INVALID_ARGUMENT', 'S3 bucket must be a non-empty bucket name');
  }
  return `s3://${bucket}/${prefix === '' ? '' : encodeS3Path(prefix) + '/'}`;
}

function parseS3Uri(uri: string): S3ObjectReference {
  let parsed: URL;
  try {
    parsed = new URL(uri);
  } catch (error) {
    throw new LanceError('INVALID_ARGUMENT', 'S3 object locations must be absolute s3:// URIs', { cause: error });
  }
  if (parsed.protocol !== 's3:' || parsed.hostname.length === 0 || parsed.username !== '' ||
      parsed.password !== '' || parsed.port !== '' || parsed.hash !== '') {
    throw new LanceError('UNSUPPORTED_FEATURE', 'S3 storage resolves s3:// object locations');
  }
  const versionId = parsed.searchParams.get('versionId') ?? undefined;
  if ([...parsed.searchParams.keys()].some((key) => key !== 'versionId')) {
    throw new LanceError('INVALID_ARGUMENT', 'S3 object URIs support only the versionId query parameter');
  }
  let key: string;
  try {
    key = decodeURIComponent(parsed.pathname.replace(/^\//u, ''));
  } catch (error) {
    throw new LanceError('INVALID_ARGUMENT', 'S3 object URI contains an invalid path escape', { cause: error });
  }
  return {
    bucket: parsed.hostname,
    key,
    ...(versionId === undefined ? {} : { versionId }),
  };
}

function joinS3Key(prefix: string, path: string): string {
  return prefix === '' ? path : `${prefix.replace(/\/+$/u, '')}/${path}`;
}

function referenceForLocation(location: ObjectStoreLanceLocation): S3ObjectReference {
  if (location.kind === 'root') {
    const root = parseS3Uri(location.rootUri);
    return { ...root, key: joinS3Key(root.key, location.path) };
  }
  if (location.kind === 'basePath') {
    const base = parseS3Uri(location.basePath);
    return { ...base, key: joinS3Key(base.key, location.path) };
  }
  return parseS3Uri(location.uri);
}

function s3StatusCode(error: unknown): number | undefined {
  if (typeof error !== 'object' || error === null || !('$metadata' in error)) return undefined;
  const metadata = error.$metadata;
  return typeof metadata === 'object' && metadata !== null && 'httpStatusCode' in metadata &&
    typeof metadata.httpStatusCode === 'number'
    ? metadata.httpStatusCode
    : undefined;
}

function s3ErrorName(error: unknown): string | undefined {
  if (typeof error !== 'object' || error === null) return undefined;
  if ('name' in error && typeof error.name === 'string') return error.name;
  if ('Code' in error && typeof error.Code === 'string') return error.Code;
  return undefined;
}

function isMissingS3Object(error: unknown): boolean {
  const name = s3ErrorName(error);
  return s3StatusCode(error) === 404 || name === 'NotFound' || name === 'NoSuchKey';
}

function isS3PreconditionFailure(error: unknown): boolean {
  const name = s3ErrorName(error);
  return s3StatusCode(error) === 412 || name === 'PreconditionFailed';
}

function isS3ConditionalConflict(error: unknown): boolean {
  const name = s3ErrorName(error);
  return s3StatusCode(error) === 409 || name === 'ConditionalRequestConflict';
}

function equalBytes(left: Uint8Array, right: Uint8Array): boolean {
  if (left.byteLength !== right.byteLength) return false;
  for (let index = 0; index < left.byteLength; index += 1) {
    if (left[index] !== right[index]) return false;
  }
  return true;
}

const S3_STREAM_PART_SIZE = 64 * 1024 * 1024;
const S3_MAX_MULTIPART_PARTS = 10_000;

function ioFailure(message: string, cause: unknown): LanceError {
  return new LanceError('IO_FAILURE', message, { cause });
}

/** AWS SDK v3 storage for AWS S3 and S3-compatible endpoints. */
export class S3LanceStorage implements LanceWritableStorage {
  private readonly client: S3Client;
  private readonly expectedBucketOwner?: string;
  private readonly storage: ObjectStoreLanceStorage;

  constructor(options: S3LanceStorageOptions) {
    if (options === null || typeof options !== 'object' || !(options.client instanceof S3Client)) {
      throw new LanceError('INVALID_ARGUMENT', 'S3 storage requires an AWS SDK v3 S3Client');
    }
    const prefix = normalizePrefix(options.prefix);
    const rootUri = s3RootUri(options.bucket, prefix);
    this.client = options.client;
    if (options.expectedBucketOwner !== undefined) this.expectedBucketOwner = options.expectedBucketOwner;
    this.storage = new ObjectStoreLanceStorage({
      rootUri,
      list: (uri, path) => this.listObjects(uri, path, false),
      listDirectories: (uri, path) => this.listObjects(uri, path, false, true),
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

  private sendOptions(signal?: AbortSignal) {
    return signal === undefined ? undefined : { abortSignal: signal };
  }

  private async listObjects(
    rootUri: string,
    path: string,
    recursive: boolean,
    directories = false,
  ): Promise<readonly string[]> {
    const root = parseS3Uri(rootUri);
    const rootPrefix = root.key.replace(/\/+$/u, '');
    const normalizedPrefix = normalizeObjectPath(path, true);
    const requestedKey = normalizedPrefix === '' ? rootPrefix : joinS3Key(rootPrefix, normalizedPrefix);
    const requestPrefix = requestedKey === '' ? '' : `${requestedKey.replace(/\/+$/u, '')}/`;
    const objects: string[] = [];
    let continuationToken: string | undefined;
    do {
      let page;
      try {
        page = await this.client.send(new ListObjectsV2Command({
          Bucket: root.bucket,
          Prefix: requestPrefix,
          ...(recursive ? {} : { Delimiter: '/' }),
          ...(continuationToken === undefined ? {} : { ContinuationToken: continuationToken }),
          ...(this.expectedBucketOwner === undefined ? {} : { ExpectedBucketOwner: this.expectedBucketOwner }),
        }));
      } catch (error) {
        throw ioFailure('Cannot list S3 Lance objects', error);
      }
      const keys = directories
        ? [...(page.CommonPrefixes ?? []).map((entry) => entry.Prefix), ...(page.Contents ?? []).map((entry) => entry.Key)]
        : (page.Contents ?? []).map((entry) => entry.Key);
      for (const key of keys) {
        if (key === undefined || !key.startsWith(requestPrefix)) continue;
        const relativeToRoot = rootPrefix === '' ? key : key.slice(rootPrefix.length + 1);
        const afterPrefix = normalizedPrefix === ''
          ? relativeToRoot
          : relativeToRoot.slice(normalizedPrefix.length + 1);
        if (afterPrefix.length === 0) continue;
        if (directories) {
          const separator = afterPrefix.indexOf('/');
          if (separator > 0) objects.push((normalizedPrefix === '' ? '' : normalizedPrefix + '/') + afterPrefix.slice(0, separator));
          continue;
        }
        if (relativeToRoot.endsWith('/')) continue;
        if (recursive || !afterPrefix.includes('/')) objects.push(relativeToRoot);
      }
      continuationToken = page.IsTruncated ? page.NextContinuationToken : undefined;
      if (page.IsTruncated && continuationToken === undefined) {
        throw new LanceError('IO_FAILURE', 'S3 object listing omitted its continuation token');
      }
    } while (continuationToken !== undefined);
    return [...new Set(objects)].sort();
  }

  private async getObjectSize(location: ObjectStoreLanceLocation): Promise<bigint> {
    const reference = referenceForLocation(location);
    try {
      const result = await this.client.send(new HeadObjectCommand({
        Bucket: reference.bucket,
        Key: reference.key,
        ...(reference.versionId === undefined ? {} : { VersionId: reference.versionId }),
        ...(this.expectedBucketOwner === undefined ? {} : { ExpectedBucketOwner: this.expectedBucketOwner }),
      }));
      if (!Number.isSafeInteger(result.ContentLength) || result.ContentLength! < 0) {
        throw new LanceError('IO_FAILURE', 'S3 object metadata returned an invalid object size');
      }
      return BigInt(result.ContentLength!);
    } catch (error) {
      if (error instanceof LanceError) throw error;
      if (isMissingS3Object(error)) {
        throw new LanceError('NOT_FOUND', 'S3 Lance object was not found', { cause: error });
      }
      throw ioFailure('Cannot read S3 Lance object metadata', error);
    }
  }

  private async readObjectRange(
    location: ObjectStoreLanceLocation,
    offset: bigint,
    length: number,
    signal?: AbortSignal,
  ): Promise<Uint8Array> {
    const reference = referenceForLocation(location);
    const end = offset + BigInt(length) - 1n;
    try {
      const result = await this.client.send(new GetObjectCommand({
        Bucket: reference.bucket,
        Key: reference.key,
        Range: `bytes=${offset}-${end}`,
        ...(reference.versionId === undefined ? {} : { VersionId: reference.versionId }),
        ...(this.expectedBucketOwner === undefined ? {} : { ExpectedBucketOwner: this.expectedBucketOwner }),
      }), this.sendOptions(signal));
      if (result.Body === undefined) throw new LanceError('IO_FAILURE', 'S3 range read returned no object body');
      return await result.Body.transformToByteArray();
    } catch (error) {
      if (signal?.aborted || error instanceof LanceError) throw error;
      if (isMissingS3Object(error)) throw new LanceError('NOT_FOUND', 'S3 Lance object was not found', { cause: error });
      throw ioFailure('Cannot read an S3 Lance object range', error);
    }
  }

  private async headObject(reference: S3ObjectReference) {
    return this.client.send(new HeadObjectCommand({
      Bucket: reference.bucket,
      Key: reference.key,
      ...(reference.versionId === undefined ? {} : { VersionId: reference.versionId }),
      ...(this.expectedBucketOwner === undefined ? {} : { ExpectedBucketOwner: this.expectedBucketOwner }),
    }));
  }

  private async getObjectBytes(reference: S3ObjectReference, etag?: string): Promise<Uint8Array> {
    const result = await this.client.send(new GetObjectCommand({
      Bucket: reference.bucket,
      Key: reference.key,
      ...(reference.versionId === undefined ? {} : { VersionId: reference.versionId }),
      ...(etag === undefined ? {} : { IfMatch: etag }),
      ...(this.expectedBucketOwner === undefined ? {} : { ExpectedBucketOwner: this.expectedBucketOwner }),
    }));
    if (result.Body === undefined) {
      if (result.ContentLength === 0) return new Uint8Array(0);
      throw new LanceError('IO_FAILURE', 'S3 object read returned no object body');
    }
    return result.Body.transformToByteArray();
  }

  private async createObject(rootUri: string, path: string, contents: Uint8Array): Promise<boolean> {
    const root = parseS3Uri(rootUri);
    const reference = { ...root, key: joinS3Key(root.key, normalizeObjectPath(path)) };
    for (let attempt = 0; attempt < 3; attempt += 1) {
      try {
        await this.client.send(new PutObjectCommand({
          Bucket: reference.bucket,
          Key: reference.key,
          Body: contents,
          IfNoneMatch: '*',
          ...(this.expectedBucketOwner === undefined ? {} : { ExpectedBucketOwner: this.expectedBucketOwner }),
        }));
        return true;
      } catch (error) {
        if (isS3PreconditionFailure(error)) return false;
        if (isS3ConditionalConflict(error) && attempt < 2) continue;
        if (isS3ConditionalConflict(error)) {
          throw new LanceError('CONFLICT', 'S3 object creation conflicted with another writer', { cause: error });
        }
        throw ioFailure('Cannot create an S3 Lance object', error);
      }
    }
    throw new LanceError('CONFLICT', 'S3 object creation conflicted with another writer');
  }

  private async createObjectStream(
    rootUri: string,
    path: string,
    produce: LanceStorageStreamProducer,
  ): Promise<boolean> {
    const root = parseS3Uri(rootUri);
    const reference = { ...root, key: joinS3Key(root.key, normalizeObjectPath(path)) };
    for (let attempt = 0; attempt < 3; attempt += 1) {
      let uploadId: string | undefined;
      try {
        const parts: { readonly ETag: string; readonly PartNumber: number }[] = [];
        const smallChunks: Uint8Array[] = [];
        let smallBytes = 0;
        let partNumber = 1;
        let partBytes = 0;
        let partChunks: Uint8Array[] = [];
        let totalBytes = 0n;
        const startMultipartUpload = async () => {
          if (uploadId !== undefined) return;
          const started = await this.client.send(new CreateMultipartUploadCommand({
            Bucket: reference.bucket,
            Key: reference.key,
            ...(this.expectedBucketOwner === undefined ? {} : { ExpectedBucketOwner: this.expectedBucketOwner }),
          }));
          if (typeof started.UploadId !== 'string' || started.UploadId.length === 0) {
            throw new LanceError('IO_FAILURE', 'S3 did not return a multipart upload ID');
          }
          uploadId = started.UploadId;
        };
        const uploadPart = async () => {
          if (partChunks.length === 0) return;
          if (partNumber > S3_MAX_MULTIPART_PARTS) {
            throw new LanceError('UNSUPPORTED_FEATURE', 'S3 multipart upload exceeds 10000 parts');
          }
          const body = new Uint8Array(partBytes);
          let cursor = 0;
          for (const chunk of partChunks) {
            body.set(chunk, cursor);
            cursor += chunk.byteLength;
          }
          const result = await this.client.send(new UploadPartCommand({
            Bucket: reference.bucket,
            Key: reference.key,
            UploadId: uploadId,
            PartNumber: partNumber,
            Body: body,
            ...(this.expectedBucketOwner === undefined ? {} : { ExpectedBucketOwner: this.expectedBucketOwner }),
          }));
          if (typeof result.ETag !== 'string' || result.ETag.length === 0) {
            throw new LanceError('IO_FAILURE', `S3 did not return an ETag for multipart part ${partNumber}`);
          }
          parts.push({ ETag: result.ETag, PartNumber: partNumber });
          partNumber += 1;
          partBytes = 0;
          partChunks = [];
        };
        const queueMultipartChunk = async (chunk: Uint8Array) => {
          let chunkOffset = 0;
          while (chunkOffset < chunk.byteLength) {
            if (partNumber > S3_MAX_MULTIPART_PARTS) {
              throw new LanceError('UNSUPPORTED_FEATURE', 'S3 multipart upload exceeds 10000 parts');
            }
            const amount = Math.min(S3_STREAM_PART_SIZE - partBytes, chunk.byteLength - chunkOffset);
            partChunks.push(chunk.subarray(chunkOffset, chunkOffset + amount));
            partBytes += amount;
            chunkOffset += amount;
            if (partBytes === S3_STREAM_PART_SIZE) await uploadPart();
          }
        };
        const reportedSize = await produce(async (chunk) => {
          if (!(chunk instanceof Uint8Array)) {
            throw new LanceError('INVALID_ARGUMENT', 'Lance stream chunks must be Uint8Array values');
          }
          totalBytes += BigInt(chunk.byteLength);
          if (uploadId === undefined && smallBytes + chunk.byteLength <= S3_STREAM_PART_SIZE) {
            smallChunks.push(chunk);
            smallBytes += chunk.byteLength;
            return;
          }
          await startMultipartUpload();
          if (smallChunks.length > 0) {
            for (const bufferedChunk of smallChunks) await queueMultipartChunk(bufferedChunk);
            smallChunks.length = 0;
            smallBytes = 0;
          }
          await queueMultipartChunk(chunk);
        });
        if (reportedSize !== totalBytes) {
          throw new LanceError('INTERNAL_ERROR', 'Lance stream size does not match bytes uploaded');
        }
        if (uploadId === undefined) {
          const body = new Uint8Array(smallBytes);
          let cursor = 0;
          for (const chunk of smallChunks) {
            body.set(chunk, cursor);
            cursor += chunk.byteLength;
          }
          return this.createObject(rootUri, path, body);
        }
        await uploadPart();
        await this.client.send(new CompleteMultipartUploadCommand({
          Bucket: reference.bucket,
          Key: reference.key,
          UploadId: uploadId,
          MultipartUpload: { Parts: parts },
          IfNoneMatch: '*',
          ...(this.expectedBucketOwner === undefined ? {} : { ExpectedBucketOwner: this.expectedBucketOwner }),
        }));
        return true;
      } catch (error) {
        if (uploadId !== undefined) {
          await this.client.send(new AbortMultipartUploadCommand({
            Bucket: reference.bucket,
            Key: reference.key,
            UploadId: uploadId,
            ...(this.expectedBucketOwner === undefined ? {} : { ExpectedBucketOwner: this.expectedBucketOwner }),
          })).catch(() => undefined);
        }
        if (isS3PreconditionFailure(error)) return false;
        if (isS3ConditionalConflict(error) && attempt < 2) continue;
        if (isS3ConditionalConflict(error)) {
          throw new LanceError('CONFLICT', 'S3 multipart creation conflicted with another writer', { cause: error });
        }
        if (error instanceof LanceError) throw error;
        throw ioFailure('Cannot stream-create an S3 Lance object', error);
      }
    }
    throw new LanceError('CONFLICT', 'S3 multipart creation conflicted with another writer');
  }

  private async mutateObject(
    rootUri: string,
    path: string,
    expectedContents: Uint8Array,
    replacementContents?: Uint8Array,
  ): Promise<boolean> {
    const root = parseS3Uri(rootUri);
    const reference = { ...root, key: joinS3Key(root.key, normalizeObjectPath(path)) };
    let head;
    try {
      head = await this.headObject(reference);
    } catch (error) {
      if (isMissingS3Object(error)) return false;
      throw ioFailure('Cannot read S3 Lance object before conditional mutation', error);
    }
    if (head.ETag === undefined) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'S3 conditional mutation requires object ETags');
    }
    if (head.ContentLength !== expectedContents.byteLength) return false;
    let current: Uint8Array;
    try {
      current = await this.getObjectBytes(reference, head.ETag);
    } catch (error) {
      if (isMissingS3Object(error) || isS3PreconditionFailure(error) || isS3ConditionalConflict(error)) return false;
      throw ioFailure('Cannot read S3 Lance object for conditional mutation', error);
    }
    if (!equalBytes(current, expectedContents)) return false;

    try {
      if (replacementContents === undefined) {
        await this.client.send(new DeleteObjectCommand({
          Bucket: reference.bucket,
          Key: reference.key,
          IfMatch: head.ETag,
          ...(this.expectedBucketOwner === undefined ? {} : { ExpectedBucketOwner: this.expectedBucketOwner }),
        }));
      } else {
        await this.client.send(new PutObjectCommand({
          Bucket: reference.bucket,
          Key: reference.key,
          Body: replacementContents,
          IfMatch: head.ETag,
          ...(this.expectedBucketOwner === undefined ? {} : { ExpectedBucketOwner: this.expectedBucketOwner }),
        }));
      }
      return true;
    } catch (error) {
      if (isMissingS3Object(error) || isS3PreconditionFailure(error) || isS3ConditionalConflict(error)) return false;
      throw ioFailure('Cannot conditionally mutate an S3 Lance object', error);
    }
  }

  private async deleteObject(rootUri: string, path: string): Promise<boolean> {
    const root = parseS3Uri(rootUri);
    const reference = { ...root, key: joinS3Key(root.key, normalizeObjectPath(path)) };
    try {
      await this.client.send(new DeleteObjectCommand({
        Bucket: reference.bucket,
        Key: reference.key,
        IfMatch: '*',
        ...(this.expectedBucketOwner === undefined ? {} : { ExpectedBucketOwner: this.expectedBucketOwner }),
      }));
      return true;
    } catch (error) {
      if (isMissingS3Object(error) || isS3PreconditionFailure(error)) return false;
      throw ioFailure('Cannot remove an S3 Lance object', error);
    }
  }
}
