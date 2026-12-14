import { LanceError } from '../errors.js';
import type { RandomAccessFile } from './random-access-file.js';
import type { LanceStorage } from './storage.js';

export type FetchLanceStorageList = (prefix: string) => Promise<readonly string[]>;

export interface FetchLanceStorageOptions {
  /** Lists paths relative to the storage root, including the supplied prefix. */
  readonly list: FetchLanceStorageList;
  /** Lists paths recursively when the backing service provides that operation. */
  readonly listRecursive?: FetchLanceStorageList;
  /** Supplies a fetch implementation for the current runtime or service. */
  readonly fetch?: typeof globalThis.fetch;
  /** Additional absolute HTTP base paths that manifests and Blob URIs may reference. */
  readonly allowedExternalBasePaths?: readonly string[];
}

function relativePath(path: string, allowEmpty = false): string {
  if (allowEmpty && path === '') return '';
  if (path.length === 0 || path.startsWith('/') || path.includes('\\') ||
      path.split('/').some((part) => part.length === 0 || part === '.' || part === '..')) {
    throw new LanceError('INVALID_ARGUMENT', 'HTTP storage paths must be normalized relative POSIX paths');
  }
  return path;
}

function pathUrl(base: URL, path: string): URL {
  const normalized = relativePath(path);
  const url = new URL(base.href);
  const suffix = normalized.split('/').map(encodeURIComponent).join('/');
  url.pathname = `${url.pathname.replace(/\/+$/u, '')}/${suffix}`;
  url.hash = '';
  return url;
}

function httpUrl(value: string, label: string): URL {
  let url: URL;
  try {
    url = new URL(value);
  } catch (error) {
    throw new LanceError('INVALID_ARGUMENT', `${label} must be an absolute HTTP URL`, { cause: error });
  }
  if (url.protocol !== 'http:' && url.protocol !== 'https:') {
    throw new LanceError('UNSUPPORTED_FEATURE', `${label} must use HTTP or HTTPS`);
  }
  if (url.username !== '' || url.password !== '') {
    throw new LanceError('INVALID_ARGUMENT', `${label} must not contain URL credentials`);
  }
  url.hash = '';
  if (!url.pathname.endsWith('/')) url.pathname += '/';
  return url;
}

function contentLength(response: Response): bigint | undefined {
  const value = response.headers.get('content-length');
  if (value === null || !/^(0|[1-9]\d*)$/u.test(value)) return undefined;
  return BigInt(value);
}

function ioFailure(message: string, cause?: unknown): LanceError {
  return new LanceError('IO_FAILURE', message, cause === undefined ? {} : { cause });
}

/** Read-only HTTP storage that fetches Lance files through byte-range requests. */
export class FetchLanceStorage implements LanceStorage {
  private readonly root: URL;
  private readonly fetcher: typeof globalThis.fetch;
  private readonly listFiles: FetchLanceStorageList;
  private readonly allowedExternalBasePaths: readonly URL[];
  readonly listRecursive?: FetchLanceStorageList;

  constructor(rootUrl: string, options: FetchLanceStorageOptions) {
    if (typeof options?.list !== 'function') {
      throw new LanceError('INVALID_ARGUMENT', 'HTTP storage requires a file-list callback');
    }
    const fetcher = options.fetch ?? globalThis.fetch;
    if (typeof fetcher !== 'function') {
      throw new LanceError('UNSUPPORTED_FEATURE', 'This runtime does not provide fetch; pass a fetch implementation');
    }
    this.root = httpUrl(rootUrl, 'HTTP storage root');
    this.fetcher = fetcher;
    this.listFiles = options.list;
    const allowedExternalBasePaths = options.allowedExternalBasePaths ?? [];
    if (!Array.isArray(allowedExternalBasePaths)) {
      throw new LanceError('INVALID_ARGUMENT', 'Allowed external HTTP base paths must be an array');
    }
    this.allowedExternalBasePaths = allowedExternalBasePaths.map((path) => {
      const allowed = httpUrl(path, 'Allowed external HTTP base path');
      if (allowed.search !== '') {
        throw new LanceError('INVALID_ARGUMENT', 'Allowed external HTTP base paths must not contain a query');
      }
      return allowed;
    });
    if (options.listRecursive !== undefined) {
      this.listRecursive = async (prefix) => {
        const normalizedPrefix = relativePath(prefix, true);
        return this.validateListedPaths(await options.listRecursive!(normalizedPrefix), normalizedPrefix);
      };
    }
  }

  getRootUri(): string {
    return this.root.href;
  }

  async list(prefix: string): Promise<readonly string[]> {
    const normalizedPrefix = relativePath(prefix, true);
    return this.validateListedPaths(await this.listFiles(normalizedPrefix), normalizedPrefix);
  }

  async open(path: string): Promise<RandomAccessFile> {
    return this.openUrl(pathUrl(this.root, path));
  }

  async openBasePath(basePath: string, path: string): Promise<RandomAccessFile> {
    let base: URL;
    try {
      base = new URL(basePath);
    } catch {
      base = new URL(basePath, this.root);
    }
    base = this.normalizeBasePath(base, 'HTTP base path');
    if (!this.isAllowedExternalUrl(base)) {
      throw new LanceError(
        'UNSUPPORTED_FEATURE',
        'HTTP base path is outside the storage root; configure allowedExternalBasePaths to open it',
      );
    }
    return this.openUrl(pathUrl(base, path));
  }

  private normalizeBasePath(url: URL, label: string): URL {
    if (url.protocol !== 'http:' && url.protocol !== 'https:') {
      throw new LanceError('UNSUPPORTED_FEATURE', `${label} must use HTTP or HTTPS`);
    }
    if (url.username !== '' || url.password !== '') {
      throw new LanceError('INVALID_ARGUMENT', `${label} must not contain URL credentials`);
    }
    if (url.search !== '') {
      throw new LanceError('INVALID_ARGUMENT', `${label} must not contain a query`);
    }
    url.hash = '';
    if (!url.pathname.endsWith('/')) url.pathname += '/';
    return url;
  }

  private isAllowedExternalUrl(url: URL): boolean {
    const within = (root: URL): boolean => url.origin === root.origin && url.pathname.startsWith(root.pathname);
    return within(this.root) || this.allowedExternalBasePaths.some(within);
  }

  async openExternalBlob(uri: string): Promise<RandomAccessFile> {
    let url: URL;
    try {
      url = new URL(uri);
    } catch (error) {
      throw new LanceError('INVALID_ARGUMENT', 'Blob URI must be an absolute HTTP URL', { cause: error });
    }
    if (url.protocol !== 'http:' && url.protocol !== 'https:') {
      throw new LanceError('UNSUPPORTED_FEATURE', 'HTTP storage can open external Blob URIs only over HTTP or HTTPS');
    }
    if (url.username !== '' || url.password !== '') {
      throw new LanceError('INVALID_ARGUMENT', 'HTTP Blob URIs must not contain URL credentials');
    }
    if (!this.isAllowedExternalUrl(url)) {
      throw new LanceError(
        'UNSUPPORTED_FEATURE',
        'HTTP Blob URI is outside the storage root; configure allowedExternalBasePaths to open it',
      );
    }
    url.hash = '';
    return this.openUrl(url);
  }

  private validateListedPaths(
    paths: readonly string[],
    prefix: string,
  ): readonly string[] {
    if (!Array.isArray(paths)) {
      throw new LanceError('IO_FAILURE', 'HTTP file-list callback must return an array of paths');
    }
    return paths.map((path) => {
      if (typeof path !== 'string') {
        throw new LanceError('IO_FAILURE', 'HTTP file-list callback returned a non-string path');
      }
      const normalized = relativePath(path);
      if (prefix !== '' && normalized !== prefix && !normalized.startsWith(prefix + '/')) {
        throw new LanceError('IO_FAILURE', 'HTTP file-list callback returned a path outside its prefix');
      }
      return normalized;
    });
  }

  private async request(url: URL, init: RequestInit): Promise<Response> {
    try {
      return await this.fetcher(url.href, { ...init, redirect: 'error' });
    } catch (error) {
      if (init.signal?.aborted) throw error;
      throw ioFailure(`HTTP request failed for ${url.pathname}`, error);
    }
  }

  private async fileSize(url: URL): Promise<bigint> {
    const head = await this.request(url, { method: 'HEAD' });
    if (head.ok) {
      const size = contentLength(head);
      if (size !== undefined) return size;
    } else if (head.status !== 405 && head.status !== 501) {
      throw ioFailure(`Cannot read HTTP Lance file metadata (status ${head.status})`);
    }

    const probe = await this.request(url, {
      method: 'GET',
      headers: { Range: 'bytes=0-0' },
    });
    const contentRange = probe.headers.get('content-range');
    if (probe.status === 206 && contentRange !== null) {
      const match = /^bytes 0-0\/(0|[1-9]\d*)$/u.exec(contentRange);
      const body = new Uint8Array(await probe.arrayBuffer());
      if (match?.[1] === undefined || body.byteLength !== 1) {
        throw new LanceError('CORRUPT_FILE', 'HTTP range probe returned an invalid byte range');
      }
      return BigInt(match[1]);
    }
    if (probe.status === 416 && contentRange === 'bytes */0') return 0n;
    if (probe.status === 200) {
      await probe.body?.cancel();
      throw new LanceError('UNSUPPORTED_FEATURE', 'HTTP server must support byte-range requests for Lance files');
    }
    await probe.body?.cancel();
    throw ioFailure(`Cannot determine HTTP Lance file size (status ${probe.status})`);
  }

  private async openUrl(url: URL): Promise<RandomAccessFile> {
    const size = await this.fileSize(url);
    return {
      size,
      read: async (offset, length, options) => {
        options?.signal?.throwIfAborted();
        if (offset < 0n || !Number.isSafeInteger(length) || length < 0) {
          throw new LanceError('INVALID_ARGUMENT', 'Invalid HTTP byte range');
        }
        if (length === 0 || offset >= size) return new Uint8Array(0);
        const byteCount = Number(
          BigInt(length) < size - offset ? BigInt(length) : size - offset,
        );
        const end = offset + BigInt(byteCount) - 1n;
        const response = await this.request(url, {
          method: 'GET',
          headers: { Range: `bytes=${offset}-${end}` },
          ...(options?.signal === undefined ? {} : { signal: options.signal }),
        });
        if (response.status !== 206) {
          if (response.status === 200) {
            throw new LanceError('UNSUPPORTED_FEATURE', 'HTTP server ignored the Lance byte-range request');
          }
          throw ioFailure(`HTTP byte-range request failed (status ${response.status})`);
        }
        const contentRange = response.headers.get('content-range');
        const match = contentRange === null
          ? undefined
          : /^bytes (\d+)-(\d+)\/(\d+|\*)$/u.exec(contentRange);
        if (match?.[1] !== offset.toString() || match[2] !== end.toString() ||
            (match[3] !== '*' && match[3] !== size.toString())) {
          throw new LanceError('CORRUPT_FILE', 'HTTP byte-range response does not match the requested range');
        }
        const bytes = new Uint8Array(await response.arrayBuffer());
        if (bytes.byteLength !== byteCount) {
          throw ioFailure('HTTP byte-range response has an incomplete body');
        }
        return bytes;
      },
    };
  }
}
