import { LanceError } from '../errors.js';

export interface RandomAccessFile {
  readonly size: bigint;
  read(
    offset: bigint,
    length: number,
    options?: { signal?: AbortSignal },
  ): Promise<Uint8Array>;
  close?(): Promise<void>;
}

export type LanceFileInput = Uint8Array | RandomAccessFile;

export function asRandomAccessFile(input: LanceFileInput): RandomAccessFile {
  if (input instanceof Uint8Array) {
    return {
      size: BigInt(input.byteLength),
      async read(offset, length) {
        const start = Number(offset);
        return input.subarray(start, start + length);
      },
    };
  }
  return input;
}

export async function readExact(
  file: RandomAccessFile,
  offset: bigint,
  length: number,
  signal?: AbortSignal,
): Promise<Uint8Array> {
  signal?.throwIfAborted();
  if (offset < 0n || !Number.isSafeInteger(length) || length < 0) {
    throw new LanceError('INVALID_ARGUMENT', 'Invalid byte range');
  }
  if (offset + BigInt(length) > file.size) {
    throw new LanceError('CORRUPT_FILE', 'Byte range extends past the file');
  }
  const result = await file.read(
    offset,
    length,
    signal === undefined ? undefined : { signal },
  );
  signal?.throwIfAborted();
  if (!(result instanceof Uint8Array) || result.byteLength !== length) {
    throw new LanceError('IO_FAILURE', 'Random-access read returned an incomplete range');
  }
  return result;
}
