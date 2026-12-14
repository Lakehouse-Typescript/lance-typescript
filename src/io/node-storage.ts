import { link, mkdir, open, readFile, readdir, rename, stat, unlink } from 'node:fs/promises';
import { basename, dirname, isAbsolute, relative, resolve } from 'node:path';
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

const activeMutationLocks = new Map<string, string>();

async function clearStaleMutationLock(path: string): Promise<boolean> {
  let contents: string;
  try {
    contents = await readFile(path, 'utf8');
  } catch (error) {
    if (nodeErrorCode(error) === 'ENOENT') return true;
    throw error;
  }
  let owner: { pid?: unknown; host?: unknown } | undefined;
  try {
    owner = JSON.parse(contents) as { pid?: unknown; host?: unknown };
  } catch {
    owner = undefined;
  }
  if (owner !== undefined && Number.isSafeInteger(owner.pid) && (owner.pid as number) > 0 &&
      typeof owner.host === 'string') {
    if (owner.host !== hostname() || activeMutationLocks.has(path)) return false;
    try {
      process.kill(owner.pid as number, 0);
      return false;
    } catch (error) {
      if (nodeErrorCode(error) !== 'ESRCH') return false;
    }
  } else {
    const info = await stat(path).catch((error: unknown) => {
      if (nodeErrorCode(error) === 'ENOENT') return undefined;
      throw error;
    });
    if (info === undefined) return true;
    if (Date.now() - info.mtimeMs < 1000) return false;
  }
  await unlink(path).catch((error: unknown) => {
    if (nodeErrorCode(error) !== 'ENOENT') throw error;
  });
  return true;
}

export class NodeLanceStorage implements LanceWritableStorage {
  private readonly root: string;

  constructor(root: string) {
    this.root = resolve(root);
  }

  getRootUri(): string {
    return pathToFileURL(this.root.endsWith('/') ? this.root : this.root + '/').href;
  }

  private resolvePath(path: string): string {
    if (path.length === 0 || path.includes('\\') || isAbsolute(path)) {
      throw new LanceError('INVALID_ARGUMENT', 'Storage paths must be relative POSIX paths');
    }
    const resolved = resolve(this.root, ...path.split('/'));
    const rel = relative(this.root, resolved);
    if (rel === '..' || rel.startsWith('..' + '/')) {
      throw new LanceError('INVALID_ARGUMENT', 'Storage path escapes its root');
    }
    return resolved;
  }

  private async withMutationLock<T>(target: string, operation: () => Promise<T>): Promise<T> {
    const lockPath = `${target}.lock`;
    const owner = JSON.stringify({ pid: process.pid, host: hostname(), token: randomUUID() });
    const deadline = Date.now() + 30_000;
    await mkdir(dirname(target), { recursive: true });
    let handle: Awaited<ReturnType<typeof open>> | undefined;
    while (handle === undefined) {
      try {
        handle = await open(lockPath, 'wx');
        activeMutationLocks.set(lockPath, owner);
        await handle.writeFile(owner);
        await handle.sync();
      } catch (error) {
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
          throw new LanceError('CONFLICT', 'Lance metadata is being changed by another writer');
        }
        await delay(10);
      }
    }
    try {
      return await operation();
    } finally {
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
    const handle = await open(path, 'r');
    try {
      const info = await handle.stat({ bigint: true });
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
    const resolved = resolve(resolvedRoot, ...path.split('/'));
    const rel = relative(resolvedRoot, resolved);
    if (rel === '..' || rel.startsWith('..' + '/') || isAbsolute(rel)) {
      throw new LanceError('INVALID_ARGUMENT', 'Base path file escapes its storage root');
    }
    return resolved;
  }

  async list(prefix: string): Promise<readonly string[]> {
    const directory = this.resolvePath(prefix);
    let entries;
    try {
      entries = await readdir(directory, { withFileTypes: true });
    } catch (error) {
      if (nodeErrorCode(error) === 'ENOENT') return [];
      throw new LanceError('IO_FAILURE', `Cannot list Lance storage path ${prefix}`, { cause: error });
    }
    return entries
      .filter((entry) => entry.isFile())
      .map((entry) => prefix + '/' + entry.name);
  }

  async listRecursive(prefix: string): Promise<readonly string[]> {
    const directory = prefix.length === 0 ? this.root : this.resolvePath(prefix);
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
          paths.push(relative(this.root, entryPath).split('\\').join('/'));
        } else if (entry.isDirectory()) {
          await visit(entryPath);
        }
      }
    };
    await visit(directory);
    return paths.sort();
  }

  async open(path: string): Promise<RandomAccessFile> {
    return this.openFile(this.resolvePath(path));
  }

  async deleteIfExists(path: string): Promise<boolean> {
    const target = this.resolvePath(path);
    try {
      await unlink(target);
      return true;
    } catch (error) {
      if (nodeErrorCode(error) === 'ENOENT') return false;
      throw new LanceError('IO_FAILURE', 'Cannot remove Lance storage path ' + path, { cause: error });
    }
  }

  async mutateIfUnchanged(
    path: string,
    expectedContents: Uint8Array,
    replacementContents?: Uint8Array,
  ): Promise<boolean> {
    const target = this.resolvePath(path);
    const directory = dirname(target);
    try {
      return await this.withMutationLock(target, async () => {
        let current: Uint8Array;
        try {
          current = await readFile(target);
        } catch (error) {
          if (nodeErrorCode(error) === 'ENOENT') return false;
          throw error;
        }
        if (!equalBytes(current, expectedContents)) return false;
        if (replacementContents === undefined) {
          await unlink(target);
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
    return this.openFile(this.resolveBasePath(basePath, path));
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
      return this.openFile(fileURLToPath(parsed));
    } catch (error) {
      if (error instanceof LanceError) throw error;
      throw new LanceError('IO_FAILURE', 'Cannot open external Blob URI', { cause: error });
    }
  }

  async writeIfAbsent(path: string, contents: Uint8Array): Promise<boolean> {
    const target = this.resolvePath(path);
    const directory = dirname(target);
    const temporary = resolve(directory, `.${basename(target)}.${randomUUID()}.tmp`);
    try {
      await mkdir(directory, { recursive: true });
      const handle = await open(temporary, 'wx');
      try {
        await handle.writeFile(contents);
        await handle.sync();
      } finally {
        await handle.close();
      }
      try {
        await link(temporary, target);
        return true;
      } catch (error) {
        if (nodeErrorCode(error) === 'EEXIST') return false;
        throw error;
      }
    } catch (error) {
      throw new LanceError('IO_FAILURE', `Cannot atomically write Lance storage path ${path}`, { cause: error });
    } finally {
      await unlink(temporary).catch(() => undefined);
    }
  }

  async writeIfAbsentStream(path: string, produce: LanceStorageStreamProducer): Promise<boolean> {
    const target = this.resolvePath(path);
    const directory = dirname(target);
    const temporary = resolve(directory, `.${basename(target)}.${randomUUID()}.tmp`);
    try {
      await mkdir(directory, { recursive: true });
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
        return true;
      } catch (error) {
        if (nodeErrorCode(error) === 'EEXIST') return false;
        throw error;
      }
    } catch (error) {
      throw new LanceError('IO_FAILURE', `Cannot atomically stream Lance storage path ${path}`, { cause: error });
    } finally {
      await unlink(temporary).catch(() => undefined);
    }
  }
}
