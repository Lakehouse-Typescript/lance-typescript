import { link, lstat, mkdir, open, readFile, readdir, realpath, rename, stat, unlink } from 'node:fs/promises';
import { basename, dirname, isAbsolute, relative, resolve, sep } from 'node:path';
import { randomUUID } from 'node:crypto';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { hostname } from 'node:os';
import { setTimeout as delay } from 'node:timers/promises';
import { LanceError } from '../errors.js';
import type { LanceStorageStreamProducer, LanceWritableStorage } from './storage.js';
import type { RandomAccessFile } from './random-access-file.js';

function nodeErrorCode(error: unknown): string | undefined {
  return typeof error === 'object' && error !== null && 'code' in error &&
    typeof error.code === 'string'
    ? error.code
    : undefined;
}

function equalBytes(left: Uint8Array, right: Uint8Array): boolean {
  if (left.byteLength !== right.byteLength) return false;
  for (let index = 0; index < left.byteLength; index += 1) {
    if (left[index] !== right[index]) return false;
  }
  return true;
}

function localBasePathRoot(basePath: string): string {
  if (basePath.startsWith('file:')) {
    try {
      return resolve(fileURLToPath(basePath));
    } catch (error) {
      throw new LanceError('INVALID_ARGUMENT', 'Invalid file URL in allowed Lance base paths', { cause: error });
    }
  }
  if (!isAbsolute(basePath)) {
    throw new LanceError('INVALID_ARGUMENT', 'Allowed Lance base paths must be absolute local paths or file URLs');
  }
  return resolve(basePath);
}

function isWithinPath(root: string, candidate: string): boolean {
  const rel = relative(root, candidate);
  return rel === '' || (rel !== '..' && !rel.startsWith('..' + sep) && !isAbsolute(rel));
}

async function syncDirectory(directory: string): Promise<void> {
  let handle: Awaited<ReturnType<typeof open>> | undefined;
  try {
    handle = await open(directory, 'r');
    await handle.sync();
  } catch (error) {
    if (process.platform !== 'win32' || !['EACCES', 'EINVAL', 'EISDIR', 'EPERM', 'ENOTSUP'].includes(nodeErrorCode(error) ?? '')) {
      throw error;
    }
  } finally {
    await handle?.close();
  }
}

export interface NodeLanceStorageOptions {
  /** Additional local roots that manifest base paths may open. The storage root is always allowed. */
  readonly allowedExternalBasePaths?: readonly string[];
}

const activeMutationLocks = new Map<string, string>();
const MUTATION_LOCK_LEASE_MS = 120_000;

async function pathExists(path: string): Promise<boolean> {
  try {
    await stat(path);
    return true;
  } catch (error) {
    if (nodeErrorCode(error) === 'ENOENT') return false;
    throw error;
  }
}

async function clearStaleMutationLock(path: string): Promise<boolean> {
  const recoveryPath = `${path}.recovery`;
  let recovery: Awaited<ReturnType<typeof open>>;
  try {
    recovery = await open(recoveryPath, 'wx');
  } catch (error) {
    if (nodeErrorCode(error) !== 'EEXIST') throw error;
    const info = await stat(recoveryPath).catch(() => undefined);
    if (info !== undefined && Date.now() - info.mtimeMs > MUTATION_LOCK_LEASE_MS) {
      await unlink(recoveryPath).catch(() => undefined);
    }
    return false;
  }
  try {
    return await clearStaleMutationLockUnderRecovery(path);
  } finally {
    await recovery.close();
    await unlink(recoveryPath).catch(() => undefined);
  }
}

async function clearStaleMutationLockUnderRecovery(path: string): Promise<boolean> {
  let contents: string;
  try {
    contents = await readFile(path, 'utf8');
  } catch (error) {
    if (nodeErrorCode(error) === 'ENOENT') return true;
    throw error;
  }
  let owner: { pid?: unknown; host?: unknown } | undefined;
  try {
    const parsed: unknown = JSON.parse(contents);
    owner = typeof parsed === 'object' && parsed !== null ? parsed : undefined;
  } catch {
    owner = undefined;
  }
  const info = await stat(path).catch((error: unknown) => {
    if (nodeErrorCode(error) === 'ENOENT') return undefined;
    throw error;
  });
  if (info === undefined) return true;
  const expired = Date.now() - info.mtimeMs > MUTATION_LOCK_LEASE_MS;
  if (activeMutationLocks.has(path)) return false;
  if (owner !== undefined && Number.isSafeInteger(owner.pid) && (owner.pid as number) > 0 &&
      typeof owner.host === 'string') {
    if (!expired) {
      if (owner.host !== hostname()) return false;
      try {
        process.kill(owner.pid as number, 0);
        return false;
      } catch (error) {
        if (nodeErrorCode(error) !== 'ESRCH') return false;
      }
    }
  } else {
    if (Date.now() - info.mtimeMs < 1000) return false;
  }
  const current = await readFile(path, 'utf8').catch(() => undefined);
  if (current !== contents) return current === undefined;
  await unlink(path).catch((error: unknown) => {
    if (nodeErrorCode(error) !== 'ENOENT') throw error;
  });
  return true;
}

export class NodeLanceStorage implements LanceWritableStorage {
  private readonly root: string;
  private readonly allowedExternalBasePaths: readonly string[];

  constructor(root: string, options: NodeLanceStorageOptions = {}) {
    this.root = resolve(root);
    const allowed = options.allowedExternalBasePaths ?? [];
    if (!Array.isArray(allowed)) {
      throw new LanceError('INVALID_ARGUMENT', 'Allowed external base paths must be an array');
    }
    this.allowedExternalBasePaths = allowed.map((path) => {
      if (typeof path !== 'string' || path.length === 0) {
        throw new LanceError('INVALID_ARGUMENT', 'Allowed external base paths must be non-empty strings');
      }
      return localBasePathRoot(path);
    });
  }

  getRootUri(): string {
    return pathToFileURL(this.root.endsWith('/') ? this.root : this.root + '/').href;
  }

  private resolvePath(path: string): string {
    if (path.split('/').some((part) => part === '..')) {
      throw new LanceError('INVALID_ARGUMENT', 'Storage path escapes its root');
    }
    if (path.length === 0 || path.includes('\\') || isAbsolute(path) ||
        path.split('/').some((part) => part.length === 0 || part === '.')) {
      throw new LanceError('INVALID_ARGUMENT', 'Storage paths must be relative POSIX paths');
    }
    const resolved = resolve(this.root, ...path.split('/'));
    const rel = relative(this.root, resolved);
    if (rel === '..' || rel.startsWith('..' + sep) || isAbsolute(rel)) {
      throw new LanceError('INVALID_ARGUMENT', 'Storage path escapes its root');
    }
    return resolved;
  }

  private async checkedDirectory(directory: string, create: boolean): Promise<string | undefined> {
    if (!isWithinPath(this.root, directory)) {
      throw new LanceError('INVALID_ARGUMENT', 'Storage directory escapes its root');
    }
    if (create) await mkdir(this.root, { recursive: true });
    let root: string;
    try {
      root = await realpath(this.root);
    } catch (error) {
      if (!create && nodeErrorCode(error) === 'ENOENT') return undefined;
      throw error;
    }
    const parts = relative(this.root, directory).split(sep).filter(Boolean);
    let current = root;
    for (const part of parts) {
      current = resolve(current, part);
      try {
        if (create) await mkdir(current).catch((error: unknown) => {
          if (nodeErrorCode(error) !== 'EEXIST') throw error;
        });
        const info = await lstat(current);
        if (info.isSymbolicLink()) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'Storage directories cannot be symbolic links');
        }
        const canonical = await realpath(current);
        if (!isWithinPath(root, canonical)) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'Storage directory is outside the storage root');
        }
        current = canonical;
      } catch (error) {
        if (!create && nodeErrorCode(error) === 'ENOENT') return undefined;
        throw error;
      }
    }
    return current;
  }

  private async writableTarget(path: string, create: boolean): Promise<string | undefined> {
    const target = this.resolvePath(path);
    const directory = await this.checkedDirectory(dirname(target), create);
    return directory === undefined ? undefined : resolve(directory, basename(target));
  }

  private isAllowedBasePath(candidate: string): boolean {
    return isWithinPath(this.root, candidate) ||
      this.allowedExternalBasePaths.some((allowedRoot) => isWithinPath(allowedRoot, candidate));
  }

  private async isAllowedRealPath(candidate: string): Promise<boolean> {
    for (const root of [this.root, ...this.allowedExternalBasePaths]) {
      let resolvedRoot: string;
      try {
        resolvedRoot = await realpath(root);
      } catch (error) {
        if (nodeErrorCode(error) === 'ENOENT') continue;
        throw error;
      }
      if (isWithinPath(resolvedRoot, candidate)) return true;
    }
    return false;
  }

  private async withMutationLock<T>(target: string, operation: () => Promise<T>): Promise<T> {
    const lockPath = `${target}.lock`;
    const owner = JSON.stringify({ pid: process.pid, host: hostname(), token: randomUUID() });
    const deadline = Date.now() + 30_000;
    let handle: Awaited<ReturnType<typeof open>> | undefined;
    while (handle === undefined) {
      try {
        if (await pathExists(`${lockPath}.recovery`)) {
          await clearStaleMutationLock(lockPath);
          if (Date.now() >= deadline) throw new LanceError('CONFLICT', `Lance metadata lock is busy: ${lockPath}`);
          await delay(10);
          continue;
        }
        handle = await open(lockPath, 'wx');
        activeMutationLocks.set(lockPath, owner);
        await handle.writeFile(owner);
        await handle.sync();
        if (await pathExists(`${lockPath}.recovery`)) {
          activeMutationLocks.delete(lockPath);
          await handle.close();
          handle = undefined;
          await unlink(lockPath).catch(() => undefined);
          await delay(10);
        }
      } catch (error) {
        if (error instanceof LanceError) throw error;
        if (handle !== undefined) {
          activeMutationLocks.delete(lockPath);
          await handle.close().catch(() => undefined);
          await unlink(lockPath).catch(() => undefined);
          handle = undefined;
        }
        if (nodeErrorCode(error) !== 'EEXIST') {
          throw new LanceError('IO_FAILURE', 'Cannot acquire Lance metadata mutation lock', { cause: error });
        }
        if (await clearStaleMutationLock(lockPath)) continue;
        if (Date.now() >= deadline) {
          throw new LanceError('CONFLICT', `Lance metadata lock is busy: ${lockPath}`);
        }
        await delay(10);
      }
    }
    const heartbeat = setInterval(() => {
      const now = new Date();
      void handle.utimes(now, now).catch(() => undefined);
    }, MUTATION_LOCK_LEASE_MS / 4);
    heartbeat.unref();
    try {
      return await operation();
    } finally {
      clearInterval(heartbeat);
      try {
        await handle.close();
      } finally {
        activeMutationLocks.delete(lockPath);
        const currentOwner = await readFile(lockPath, 'utf8').catch((error: unknown) => {
          if (nodeErrorCode(error) === 'ENOENT') return undefined;
          throw error;
        });
        if (currentOwner === owner) {
          await unlink(lockPath).catch((error: unknown) => {
            if (nodeErrorCode(error) !== 'ENOENT') throw error;
          });
        }
      }
    }
  }

  private async openFile(path: string): Promise<RandomAccessFile> {
    const canonicalPath = await realpath(path);
    if (!(await this.isAllowedRealPath(canonicalPath))) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Resolved file is outside the storage root and allowed external roots');
    }
    const expectedInfo = await stat(canonicalPath, { bigint: true });
    const handle = await open(canonicalPath, 'r');
    try {
      const info = await handle.stat({ bigint: true });
      const currentPath = await realpath(path);
      if (info.dev !== expectedInfo.dev || info.ino !== expectedInfo.ino ||
          currentPath !== canonicalPath || !(await this.isAllowedRealPath(currentPath))) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'File target changed while opening a storage path');
      }
      return {
        size: info.size,
        async read(offset, length, options) {
          options?.signal?.throwIfAborted();
          const output = new Uint8Array(length);
          let bytesRead = 0;
          while (bytesRead < length) {
            const result = await handle.read(
              output,
              bytesRead,
              length - bytesRead,
              offset + BigInt(bytesRead),
            );
            if (result.bytesRead === 0) break;
            bytesRead += result.bytesRead;
          }
          return output.subarray(0, bytesRead);
        },
        async close() {
          await handle.close();
        },
      };
    } catch (error) {
      await handle.close();
      throw error;
    }
  }

  private resolveBasePath(basePath: string, path: string): string {
    if (
      path.length === 0 || path.includes('\\') || path.startsWith('/') ||
      path.split('/').some((segment) => segment.length === 0 || segment === '.' || segment === '..')
    ) {
      throw new LanceError('INVALID_ARGUMENT', 'Base path file must be a normalized relative POSIX path');
    }
    let root: string;
    if (basePath.startsWith('file:')) {
      try {
        root = fileURLToPath(basePath);
      } catch (error) {
        throw new LanceError('INVALID_ARGUMENT', 'Invalid file URL in Lance base path', { cause: error });
      }
    } else if (isAbsolute(basePath)) {
      root = basePath;
    } else {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Node storage can open only local external Lance base paths');
    }
    const resolvedRoot = resolve(root);
    if (!this.isAllowedBasePath(resolvedRoot)) {
      throw new LanceError(
        'UNSUPPORTED_FEATURE',
        'Manifest base path is outside the storage root; configure allowedExternalBasePaths to open it',
      );
    }
    const resolved = resolve(resolvedRoot, ...path.split('/'));
    const rel = relative(resolvedRoot, resolved);
    if (rel === '..' || rel.startsWith('..' + sep) || isAbsolute(rel)) {
      throw new LanceError('INVALID_ARGUMENT', 'Base path file escapes its storage root');
    }
    return resolved;
  }

  async listDirectories(prefix: string): Promise<readonly string[]> {
    const directoryPrefix = prefix.replace(/\/$/u, '');
    const requested = directoryPrefix.length === 0 ? this.root : this.resolvePath(directoryPrefix);
    const directory = await this.checkedDirectory(requested, false);
    if (directory === undefined) return [];
    try {
      const entries = await readdir(directory, { withFileTypes: true });
      return entries.filter((entry) => entry.isDirectory())
        .map((entry) => directoryPrefix.length === 0 ? entry.name : directoryPrefix + '/' + entry.name).sort();
    } catch (error) {
      if (nodeErrorCode(error) === 'ENOENT') return [];
      throw new LanceError('IO_FAILURE', `Cannot list Lance storage directories ${prefix}`, { cause: error });
    }
  }

  async list(prefix: string): Promise<readonly string[]> {
    const directoryPrefix = prefix.replace(/\/$/u, '');
    const requested = directoryPrefix.length === 0 ? this.root : this.resolvePath(directoryPrefix);
    let entries;
    try {
      const directory = await this.checkedDirectory(requested, false);
      if (directory === undefined) return [];
      entries = await readdir(directory, { withFileTypes: true });
    } catch (error) {
      if (error instanceof LanceError) throw error;
      if (nodeErrorCode(error) === 'ENOENT') return [];
      throw new LanceError('IO_FAILURE', `Cannot list Lance storage path ${prefix}`, { cause: error });
    }
    return entries
      .filter((entry) => entry.isFile())
      .map((entry) => directoryPrefix.length === 0 ? entry.name : directoryPrefix + '/' + entry.name);
  }

  async listRecursive(prefix: string): Promise<readonly string[]> {
    const directoryPrefix = prefix.replace(/\/$/u, '');
    const requested = directoryPrefix.length === 0 ? this.root : this.resolvePath(directoryPrefix);
    const directory = await this.checkedDirectory(requested, false);
    if (directory === undefined) return [];
    const root = await realpath(this.root);
    const paths: string[] = [];
    const visit = async (current: string): Promise<void> => {
      let entries;
      try {
        entries = await readdir(current, { withFileTypes: true });
      } catch (error) {
        if (nodeErrorCode(error) === 'ENOENT') return;
        throw new LanceError(
          'IO_FAILURE',
          'Cannot recursively list Lance storage path ' + prefix,
          { cause: error },
        );
      }
      for (const entry of entries) {
        const entryPath = resolve(current, entry.name);
        if (entry.isFile()) {
          paths.push(relative(root, entryPath).split('\\').join('/'));
        } else if (entry.isDirectory()) {
          await visit(entryPath);
        }
      }
    };
    await visit(directory);
    return paths.sort();
  }

  async open(path: string): Promise<RandomAccessFile> {
    try {
      return await this.openFile(this.resolvePath(path));
    } catch (error) {
      if (error instanceof LanceError) throw error;
      const code = nodeErrorCode(error) === 'ENOENT' ? 'NOT_FOUND' : 'IO_FAILURE';
      throw new LanceError(code, `Cannot open Lance storage path ${path}`, { cause: error });
    }
  }

  async deleteIfExists(path: string): Promise<boolean> {
    try {
      const target = await this.writableTarget(path, false);
      if (target === undefined) return false;
      await unlink(target);
      await syncDirectory(dirname(target));
      return true;
    } catch (error) {
      if (error instanceof LanceError) throw error;
      if (nodeErrorCode(error) === 'ENOENT') return false;
      throw new LanceError('IO_FAILURE', 'Cannot remove Lance storage path ' + path, { cause: error });
    }
  }

  async mutateIfUnchanged(
    path: string,
    expectedContents: Uint8Array,
    replacementContents?: Uint8Array,
  ): Promise<boolean> {
    try {
      const target = await this.writableTarget(path, false);
      if (target === undefined) return false;
      const directory = dirname(target);
      return await this.withMutationLock(target, async () => {
        let current: Uint8Array;
        try {
          if ((await lstat(target)).isSymbolicLink()) {
            throw new LanceError('UNSUPPORTED_FEATURE', 'Cannot mutate a symbolic link');
          }
          current = await readFile(target);
        } catch (error) {
          if (nodeErrorCode(error) === 'ENOENT') return false;
          throw error;
        }
        if (!equalBytes(current, expectedContents)) return false;
        if (replacementContents === undefined) {
          await unlink(target);
          await syncDirectory(directory);
          return true;
        }

        const temporary = resolve(directory, `.${basename(target)}.${randomUUID()}.tmp`);
        try {
          const handle = await open(temporary, 'wx');
          try {
            await handle.writeFile(replacementContents);
            await handle.sync();
          } finally {
            await handle.close();
          }
          await rename(temporary, target);
          await syncDirectory(directory);
          return true;
        } finally {
          await unlink(temporary).catch(() => undefined);
        }
      });
    } catch (error) {
      if (error instanceof LanceError) throw error;
      throw new LanceError('IO_FAILURE', `Cannot conditionally mutate Lance storage path ${path}`, { cause: error });
    }
  }

  async openBasePath(basePath: string, path: string): Promise<RandomAccessFile> {
    try {
      return await this.openFile(this.resolveBasePath(basePath, path));
    } catch (error) {
      if (error instanceof LanceError) throw error;
      const code = nodeErrorCode(error) === 'ENOENT' ? 'NOT_FOUND' : 'IO_FAILURE';
      throw new LanceError(code, 'Cannot open Lance base path', { cause: error });
    }
  }

  async openExternalBlob(uri: string): Promise<RandomAccessFile> {
    let parsed: URL;
    try {
      parsed = new URL(uri);
    } catch (error) {
      throw new LanceError('INVALID_ARGUMENT', 'Blob URI must be an absolute URI', { cause: error });
    }
    if (parsed.protocol !== 'file:') {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Node storage opens absolute Blob URIs with the file scheme');
    }
    try {
      const path = resolve(fileURLToPath(parsed));
      if (!this.isAllowedBasePath(path)) {
        throw new LanceError(
          'UNSUPPORTED_FEATURE',
          'External Blob URI is outside the storage root; configure allowedExternalBasePaths to open it',
        );
      }
      return await this.openFile(path);
    } catch (error) {
      if (error instanceof LanceError) throw error;
      throw new LanceError('IO_FAILURE', 'Cannot open external Blob URI', { cause: error });
    }
  }

  async writeIfAbsent(path: string, contents: Uint8Array): Promise<boolean> {
    let temporary: string | undefined;
    try {
      const target = (await this.writableTarget(path, true))!;
      const directory = dirname(target);
      temporary = resolve(directory, `.${basename(target)}.${randomUUID()}.tmp`);
      const handle = await open(temporary, 'wx');
      try {
        await handle.writeFile(contents);
        await handle.sync();
      } finally {
        await handle.close();
      }
      try {
        await link(temporary, target);
        await syncDirectory(directory);
        return true;
      } catch (error) {
        if (nodeErrorCode(error) === 'EEXIST') return false;
        throw error;
      }
    } catch (error) {
      if (error instanceof LanceError) throw error;
      throw new LanceError('IO_FAILURE', `Cannot atomically write Lance storage path ${path}`, { cause: error });
    } finally {
      if (temporary !== undefined) await unlink(temporary).catch(() => undefined);
    }
  }

  async writeIfAbsentStream(path: string, produce: LanceStorageStreamProducer): Promise<boolean> {
    let temporary: string | undefined;
    try {
      const target = (await this.writableTarget(path, true))!;
      const directory = dirname(target);
      temporary = resolve(directory, `.${basename(target)}.${randomUUID()}.tmp`);
      const handle = await open(temporary, 'wx');
      try {
        let bytesWritten = 0n;
        const reportedSize = await produce(async (chunk) => {
          if (!(chunk instanceof Uint8Array)) {
            throw new LanceError('INVALID_ARGUMENT', 'Lance stream chunks must be Uint8Array values');
          }
          let chunkOffset = 0;
          while (chunkOffset < chunk.byteLength) {
            const result = await handle.write(chunk, chunkOffset, chunk.byteLength - chunkOffset, null);
            if (result.bytesWritten <= 0) {
              throw new LanceError('IO_FAILURE', 'Lance stream write made no forward progress');
            }
            chunkOffset += result.bytesWritten;
            bytesWritten += BigInt(result.bytesWritten);
          }
        });
        if (reportedSize !== bytesWritten) {
          throw new LanceError('INTERNAL_ERROR', 'Lance stream size does not match bytes written');
        }
        await handle.sync();
      } finally {
        await handle.close();
      }
      try {
        await link(temporary, target);
        await syncDirectory(directory);
        return true;
      } catch (error) {
        if (nodeErrorCode(error) === 'EEXIST') return false;
        throw error;
      }
    } catch (error) {
      if (error instanceof LanceError) throw error;
      throw new LanceError('IO_FAILURE', `Cannot atomically stream Lance storage path ${path}`, { cause: error });
    } finally {
      if (temporary !== undefined) await unlink(temporary).catch(() => undefined);
    }
  }
}
