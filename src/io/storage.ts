import type { RandomAccessFile } from './random-access-file.js';

export interface LanceStorage {
  /** Returns an absolute URI for the storage root when it can be referenced externally. */
  getRootUri?(): string;
  /** Lists file paths relative to the storage root, under the supplied prefix. */
  list(prefix: string): Promise<readonly string[]>;
  /** Lists immediate directories under a prefix without traversing their contents. */
  listDirectories?(prefix: string): Promise<readonly string[]>;
  /** Lists file paths recursively under a prefix; an empty prefix lists the root. */
  listRecursive?(prefix: string): Promise<readonly string[]>;
  /** Opens a path relative to the storage root for random byte-range reads. */
  open(path: string): Promise<RandomAccessFile>;
  /** Opens a path relative to an external manifest base path when supported. */
  openBasePath?(basePath: string, path: string): Promise<RandomAccessFile>;
  /** Opens an absolute Blob v2 URI through the adapter's object-store registry. */
  openExternalBlob?(uri: string): Promise<RandomAccessFile>;
}

export type LanceStorageChunkWriter = (chunk: Uint8Array) => void | Promise<void>;
export type LanceStorageStreamProducer = (writeChunk: LanceStorageChunkWriter) => Promise<bigint>;

/** Storage operations needed to publish immutable Lance files. */
export interface LanceWritableStorage extends LanceStorage {
  /**
   * Atomically creates a file only when the path is absent. Returns false when
   * another writer or an existing object already owns the path.
   */
  writeIfAbsent(path: string, contents: Uint8Array): Promise<boolean>;
  /** Atomically creates a file from sequential chunks when the path is absent. */
  writeIfAbsentStream?(path: string, produce: LanceStorageStreamProducer): Promise<boolean>;
  /**
   * Atomically replaces or removes a file only while its bytes still match the
   * supplied snapshot. An omitted replacement removes the file. Returns false
   * when the file is absent or has changed.
   */
  mutateIfUnchanged?(
    path: string,
    expectedContents: Uint8Array,
    replacementContents?: Uint8Array,
  ): Promise<boolean>;
  /** Removes a file when present and reports whether a file was removed. */
  deleteIfExists?(path: string): Promise<boolean>;
}
