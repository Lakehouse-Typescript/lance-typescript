import { LanceError } from '../errors.js';
import type { RandomAccessFile } from './random-access-file.js';
import type {
  LanceStorage,
  LanceStorageStreamProducer,
  LanceWritableStorage,
} from './storage.js';

export type ObjectStoreLanceLocation =
  | { readonly kind: 'root'; readonly rootUri: string; readonly path: string }
  | { readonly kind: 'basePath'; readonly basePath: string; readonly path: string }
  | { readonly kind: 'uri'; readonly uri: string };

export type ObjectStoreLanceList = (rootUri: string, prefix: string) => Promise<readonly string[]>;
export type ObjectStoreLanceSize = (
  location: ObjectStoreLanceLocation,
) => Promise<bigint | number>;
export type ObjectStoreLanceReadRange = (
  location: ObjectStoreLanceLocation,
  offset: bigint,
  length: number,
  options?: { readonly signal?: AbortSignal },
) => Promise<Uint8Array>;

export interface ObjectStoreLanceStorageOptions {
  /** Absolute URI that identifies the object-store table root. */
  readonly rootUri: string;
  /** Lists object keys relative to the root, including the supplied prefix. */
  readonly list: ObjectStoreLanceList;
  /** Lists immediate directory prefixes relative to the root. */
  readonly listDirectories?: ObjectStoreLanceList;
  /** Lists object keys recursively when the backing service provides that operation. */
  readonly listRecursive?: ObjectStoreLanceList;
  /** Reads an object's size for the supplied root, base-path, or absolute-URI location. */
  readonly getSize: ObjectStoreLanceSize;
  /** Reads exactly the requested bytes from an object's range. */
  readonly readRange: ObjectStoreLanceReadRange;
  /** Atomically creates an object only when the key is absent. */
  readonly writeIfAbsent: (rootUri: string, path: string, contents: Uint8Array) => Promise<boolean>;
  /** Atomically creates an object from sequential chunks when the key is absent. */
  readonly writeIfAbsentStream?: (
    rootUri: string,
    path: string,
    produce: LanceStorageStreamProducer,
  ) => Promise<boolean>;
  /** Atomically replaces or removes an object while its bytes match the snapshot. */
  readonly mutateIfUnchanged?: (
    rootUri: string,
    path: string,
    expectedContents: Uint8Array,
    replacementContents?: Uint8Array,
  ) => Promise<boolean>;
  /** Removes an object when present and reports whether it was removed. */
  readonly deleteIfExists?: (rootUri: string, path: string) => Promise<boolean>;
}

function relativeObjectPath(path: string, allowEmpty = false): string {
  if (allowEmpty && path === '') return '';
  if (typeof path !== 'string' || path.length === 0 || path.startsWith('/') || path.includes('\\') ||
      path.split('/').some((part) => part.length === 0 || part === '.' || part === '..')) {
    throw new LanceError('INVALID_ARGUMENT', 'Object-store keys must be normalized relative POSIX paths');
  }
  return path;
}

function absoluteObjectUri(value: string, label: string, base?: string): string {
  let uri: URL;
  try {
    uri = base === undefined ? new URL(value) : new URL(value, base);
  } catch (error) {
    throw new LanceError('INVALID_ARGUMENT', `${label} must be an absolute URI or root-relative path`, { cause: error });
  }
  if (uri.username !== '' || uri.password !== '') {
    throw new LanceError('INVALID_ARGUMENT', `${label} must not contain URL credentials`);
  }
  uri.hash = '';
  return uri.href;
}

function objectStoreRootUri(value: string): string {
  const uri = new URL(absoluteObjectUri(value, 'Object-store root URI'));
  if (!uri.pathname.endsWith('/')) uri.pathname += '/';
  return uri.href;
}

function ioFailure(message: string, cause?: unknown): LanceError {
  return new LanceError('IO_FAILURE', message, cause === undefined ? {} : { cause });
}

async function runObjectStoreOperation<T>(message: string, operation: () => Promise<T>): Promise<T> {
  try {
    return await operation();
  } catch (error) {
    if (error instanceof LanceError) throw error;
    throw ioFailure(message, error);
  }
}

function normalizeSize(value: bigint | number): bigint {
  if (typeof value === 'bigint' && value >= 0n) return value;
  if (typeof value === 'number' && Number.isSafeInteger(value) && value >= 0) return BigInt(value);
  throw new LanceError('IO_FAILURE', 'Object-store metadata returned an invalid object size');
}

/** Adapts cloud object-store clients to Lance's random-access storage contract. */
export class ObjectStoreLanceStorage implements LanceWritableStorage {
  private readonly rootUri: string;
  private readonly listObjects: ObjectStoreLanceList;
  private readonly getObjectSize: ObjectStoreLanceSize;
  private readonly readObjectRange: ObjectStoreLanceReadRange;
  private readonly createObjectIfAbsent: ObjectStoreLanceStorageOptions['writeIfAbsent'];
  readonly listRecursive?: NonNullable<LanceStorage['listRecursive']>;
  readonly listDirectories?: NonNullable<LanceStorage['listDirectories']>;
  readonly writeIfAbsentStream?: NonNullable<LanceWritableStorage['writeIfAbsentStream']>;
  readonly mutateIfUnchanged?: NonNullable<LanceWritableStorage['mutateIfUnchanged']>;
  readonly deleteIfExists?: NonNullable<LanceWritableStorage['deleteIfExists']>;

  constructor(options: ObjectStoreLanceStorageOptions) {
    if (options === null || typeof options !== 'object') {
      throw new LanceError('INVALID_ARGUMENT', 'Object-store storage options are required');
    }
    if (typeof options.list !== 'function' || typeof options.getSize !== 'function' ||
        typeof options.readRange !== 'function' || typeof options.writeIfAbsent !== 'function') {
      throw new LanceError('INVALID_ARGUMENT', 'Object-store storage requires list, size, range-read, and conditional-create operations');
    }
    this.rootUri = objectStoreRootUri(options.rootUri);
    this.listObjects = options.list;
    this.getObjectSize = options.getSize;
    this.readObjectRange = options.readRange;
    this.createObjectIfAbsent = options.writeIfAbsent;
    if (options.listDirectories !== undefined) {
      this.listDirectories = async (prefix) => {
        const normalized = relativeObjectPath(prefix, true);
        return runObjectStoreOperation('Cannot list object-store Lance directories', async () =>
          this.validateListedObjects(await options.listDirectories!(this.rootUri, normalized), normalized));
      };
    }
    if (options.writeIfAbsentStream !== undefined) {
      this.writeIfAbsentStream = async (path, produce) =>
        runObjectStoreOperation('Cannot stream-create an object-store Lance path', () =>
          options.writeIfAbsentStream!(this.rootUri, relativeObjectPath(path), produce));
    }
    if (options.listRecursive !== undefined) {
      this.listRecursive = async (prefix) => {
        const normalizedPrefix = relativeObjectPath(prefix, true);
        return runObjectStoreOperation('Cannot list object-store Lance paths', async () =>
          this.validateListedObjects(
            await options.listRecursive!(this.rootUri, normalizedPrefix),
            normalizedPrefix,
          ),
        );
      };
    }
    if (options.mutateIfUnchanged !== undefined) {
      this.mutateIfUnchanged = async (path, expectedContents, replacementContents) =>
        runObjectStoreOperation('Cannot conditionally mutate an object-store Lance path', () =>
          options.mutateIfUnchanged!(this.rootUri, relativeObjectPath(path), expectedContents, replacementContents));
    }
    if (options.deleteIfExists !== undefined) {
      this.deleteIfExists = async (path) =>
        runObjectStoreOperation('Cannot remove an object-store Lance path', () =>
          options.deleteIfExists!(this.rootUri, relativeObjectPath(path)));
    }
  }

  getRootUri(): string {
    return this.rootUri;
  }

  async list(prefix: string): Promise<readonly string[]> {
    const normalizedPrefix = relativeObjectPath(prefix, true);
    return runObjectStoreOperation('Cannot list object-store Lance paths', async () =>
      this.validateListedObjects(await this.listObjects(this.rootUri, normalizedPrefix), normalizedPrefix));
  }

  async open(path: string): Promise<RandomAccessFile> {
    return this.openLocation({ kind: 'root', rootUri: this.rootUri, path: relativeObjectPath(path) });
  }

  async openBasePath(basePath: string, path: string): Promise<RandomAccessFile> {
    return this.openLocation({
      kind: 'basePath',
      basePath: absoluteObjectUri(basePath, 'Object-store base path', this.rootUri),
      path: relativeObjectPath(path),
    });
  }

  async openExternalBlob(uri: string): Promise<RandomAccessFile> {
    return this.openLocation({ kind: 'uri', uri: absoluteObjectUri(uri, 'External Blob URI') });
  }

  async writeIfAbsent(path: string, contents: Uint8Array): Promise<boolean> {
    return runObjectStoreOperation('Cannot create an object-store Lance path', () =>
      this.createObjectIfAbsent(this.rootUri, relativeObjectPath(path), contents));
  }

  private validateListedObjects(paths: readonly string[], prefix: string): readonly string[] {
    if (!Array.isArray(paths)) {
      throw new LanceError('IO_FAILURE', 'Object-store list operation must return an array of keys');
    }
    return paths.map((path) => {
      if (typeof path !== 'string') {
        throw new LanceError('IO_FAILURE', 'Object-store list operation returned a non-string key');
      }
      const normalized = relativeObjectPath(path);
      if (prefix !== '' && normalized !== prefix && !normalized.startsWith(prefix + '/')) {
        throw new LanceError('IO_FAILURE', 'Object-store list operation returned a key outside its prefix');
      }
      return normalized;
    });
  }

  private async openLocation(location: ObjectStoreLanceLocation): Promise<RandomAccessFile> {
    let size: bigint;
    try {
      size = normalizeSize(await this.getObjectSize(location));
    } catch (error) {
      if (error instanceof LanceError) throw error;
      throw ioFailure('Cannot read object-store Lance file metadata', error);
    }
    return {
      size,
      read: async (offset, length, options) => {
        options?.signal?.throwIfAborted();
        if (offset < 0n || !Number.isSafeInteger(length) || length < 0) {
          throw new LanceError('INVALID_ARGUMENT', 'Invalid object-store byte range');
        }
        if (length === 0 || offset >= size) return new Uint8Array(0);
        const byteCount = Number(BigInt(length) < size - offset ? BigInt(length) : size - offset);
        let bytes: Uint8Array;
        try {
          bytes = await this.readObjectRange(location, offset, byteCount, options);
        } catch (error) {
          if (options?.signal?.aborted || error instanceof LanceError) throw error;
          throw ioFailure('Object-store range read failed', error);
        }
        if (!(bytes instanceof Uint8Array) || bytes.byteLength !== byteCount) {
          throw new LanceError('IO_FAILURE', 'Object-store range read returned an incomplete byte range');
        }
        return bytes;
      },
    };
  }
}
