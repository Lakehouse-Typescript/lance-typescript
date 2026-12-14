import type { LanceStorage, LanceStorageStreamProducer, LanceWritableStorage } from './storage.js';
import { validateLanceBranchName } from '../table/references.js';

const scopedBranches = new WeakMap<object, string>();

function branchPathMapper(branch: string): (path: string) => string {
  const branchPrefix = `tree/${branch}/`;
  return (path: string): string => {
    if (path.length === 0) return branchPrefix;
    if (path.startsWith('_refs/') || path.startsWith('tree/')) return path;
    return branchPrefix + path;
  };
}

/** Scopes reads to a named branch while keeping refs at table root. */
export function readableStorageForLanceBranch(
  storage: LanceStorage,
  branch: string | undefined,
): LanceStorage {
  if (branch === undefined || validateLanceBranchName(branch) === 'main') return storage;
  if (scopedBranches.get(storage) === branch) return storage;
  const mapPath = branchPathMapper(branch);
  const scoped: LanceStorage = {
    ...(storage.getRootUri === undefined ? {} : { getRootUri: () => storage.getRootUri!() }),
    list: (prefix) => storage.list(mapPath(prefix)),
    ...(storage.listRecursive === undefined
      ? {}
      : { listRecursive: (prefix: string) => storage.listRecursive!(mapPath(prefix)) }),
    open: (path) => storage.open(mapPath(path)),
    ...(storage.openBasePath === undefined
      ? {}
      : { openBasePath: (basePath: string, path: string) => storage.openBasePath!(basePath, path) }),
    ...(storage.openExternalBlob === undefined
      ? {}
      : { openExternalBlob: (uri: string) => storage.openExternalBlob!(uri) }),
  };
  scopedBranches.set(scoped, branch);
  return scoped;
}

/** Scope ordinary dataset paths to a named branch while keeping refs at table root. */
export function storageForLanceBranch(
  storage: LanceWritableStorage,
  branch: string | undefined,
): LanceWritableStorage {
  if (branch === undefined || validateLanceBranchName(branch) === 'main') return storage;
  if (scopedBranches.get(storage) === branch) return storage;
  const mapPath = branchPathMapper(branch);
  const scoped: LanceWritableStorage = {
    ...(storage.getRootUri === undefined ? {} : { getRootUri: () => storage.getRootUri!() }),
    list: (prefix) => storage.list(mapPath(prefix)),
    ...(storage.listRecursive === undefined
      ? {}
      : { listRecursive: (prefix: string) => storage.listRecursive!(mapPath(prefix)) }),
    open: (path) => storage.open(mapPath(path)),
    ...(storage.openBasePath === undefined
      ? {}
      : { openBasePath: (basePath: string, path: string) => storage.openBasePath!(basePath, path) }),
    ...(storage.openExternalBlob === undefined
      ? {}
      : { openExternalBlob: (uri: string) => storage.openExternalBlob!(uri) }),
    writeIfAbsent: (path, contents) => storage.writeIfAbsent(mapPath(path), contents),
    ...(storage.writeIfAbsentStream === undefined
      ? {}
      : {
        writeIfAbsentStream: (path: string, produce: LanceStorageStreamProducer) =>
          storage.writeIfAbsentStream!(mapPath(path), produce),
      }),
    ...(storage.mutateIfUnchanged === undefined
      ? {}
      : {
        mutateIfUnchanged: (
          path: string,
          expectedContents: Uint8Array,
          replacementContents?: Uint8Array,
        ) => storage.mutateIfUnchanged!(mapPath(path), expectedContents, replacementContents),
      }),
    ...(storage.deleteIfExists === undefined
      ? {}
      : { deleteIfExists: (path: string) => storage.deleteIfExists!(mapPath(path)) }),
  };
  scopedBranches.set(scoped, branch);
  return scoped;
}
