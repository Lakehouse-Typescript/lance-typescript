import { LanceError } from '../errors.js';
import type { LanceWritableStorage } from '../io/storage.js';

export function scopedDirectoryCatalogStorage(
  storage: LanceWritableStorage,
  prefix: string,
): LanceWritableStorage {
  const root = prefix.replace(/\/+$/u, '');
  const toRootPath = (path: string): string => path.length === 0 ? root : `${root}/${path}`;
  const fromRootPath = (path: string): string => {
    const scopedPrefix = root + '/';
    return path.startsWith(scopedPrefix) ? path.slice(scopedPrefix.length) : path;
  };
  return {
    ...(storage.getRootUri === undefined ? {} : {
      getRootUri: () => {
        const uri = storage.getRootUri!();
        return (uri.endsWith('/') ? uri : uri + '/') + root + '/';
      },
    }),
    async list(path) {
      return (await storage.list(toRootPath(path))).map(fromRootPath);
    },
    ...(storage.listDirectories === undefined ? {} : {
      async listDirectories(path: string) {
        return (await storage.listDirectories!(toRootPath(path))).map(fromRootPath);
      },
    }),
    ...(storage.listRecursive === undefined ? {} : {
      async listRecursive(path: string) {
        return (await storage.listRecursive!(toRootPath(path))).map(fromRootPath);
      },
    }),
    open(path) {
      return storage.open(toRootPath(path));
    },
    ...(storage.openBasePath === undefined ? {} : {
      openBasePath(basePath: string, path: string) {
        return storage.openBasePath!(basePath, path);
      },
    }),
    ...(storage.openExternalBlob === undefined ? {} : {
      openExternalBlob(uri: string) {
        return storage.openExternalBlob!(uri);
      },
    }),
    async writeIfAbsent(path, contents) {
      return storage.writeIfAbsent(toRootPath(path), contents);
    },
    ...(storage.mutateIfUnchanged === undefined ? {} : {
      mutateIfUnchanged(path: string, expectedContents: Uint8Array, replacementContents?: Uint8Array) {
        return storage.mutateIfUnchanged!(toRootPath(path), expectedContents, replacementContents);
      },
    }),
    ...(storage.deleteIfExists === undefined ? {} : {
      deleteIfExists(path: string) {
        return storage.deleteIfExists!(toRootPath(path));
      },
    }),
  };
}

export function directoryCatalogTableUri(storage: LanceWritableStorage, location: string): string {
  const rootUri = storage.getRootUri?.();
  if (rootUri === undefined) {
    throw new LanceError(
      'UNSUPPORTED_FEATURE',
      'The storage adapter does not provide an absolute root URI for table locations',
    );
  }
  try {
    new URL(rootUri);
    const baseUri = rootUri.endsWith('/') ? rootUri : rootUri + '/';
    return baseUri + location.split('/').map(encodeURIComponent).join('/');
  } catch (error) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'The storage adapter root URI is invalid', { cause: error });
  }
}
