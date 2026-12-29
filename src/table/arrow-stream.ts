import { createIPCMessageReader, schemaEquals, Table, type RecordBatch, type Schema } from 'arrow-typescript';
import { invalidArgument, LanceError } from '../errors.js';

export type ArrowStreamInput =
  | AsyncIterable<RecordBatch>
  | AsyncIterable<Uint8Array>
  | ReadableStream<Uint8Array>;

type Part = RecordBatch | Uint8Array;

export function isArrowStream(input: object): input is ArrowStreamInput {
  return Symbol.asyncIterator in input || 'getReader' in input;
}

// A producer may be blocked waiting for network input. Reject the pending pull
// on cancellation even if its own return() has to wait for that input.
async function pull<T>(next: () => Promise<T>, signal?: AbortSignal): Promise<T> {
  if (!signal) return next();
  signal.throwIfAborted();
  const cancelled = Promise.withResolvers<never>();
  const abort = () => cancelled.reject(signal.reason);
  signal.addEventListener('abort', abort, { once: true });
  try {
    return await Promise.race([next(), cancelled.promise]);
  } finally {
    signal.removeEventListener('abort', abort);
  }
}

async function* parts(input: ArrowStreamInput, signal?: AbortSignal): AsyncGenerator<Part> {
  signal?.throwIfAborted();
  const reader = 'getReader' in input ? input.getReader() : undefined;
  const iterator = 'getReader' in input ? undefined : input[Symbol.asyncIterator]();
  const next = async () => reader ? reader.read() : iterator!.next();
  let done = false;
  try {
    while (true) {
      const part = await pull(next, signal);
      signal?.throwIfAborted();
      if (part.done) {
        done = true;
        return;
      }
      yield part.value;
    }
  } finally {
    try {
      if (!done) {
        const close = reader ? reader.cancel(signal?.reason) : iterator?.return?.();
        if (signal?.aborted) void close?.catch(() => {});
        else await close;
      }
    } finally {
      reader?.releaseLock();
    }
  }
}

function invalidIPC(cause?: unknown): never {
  throw new LanceError('INVALID_ARGUMENT', 'Expected a complete Arrow IPC stream', { cause });
}

// IPC framing needs only Message.bodyLength (field 3 in the Message FlatBuffer).
// The public message reader decodes the schema, dictionaries and record batches.
function bodyLength(header: Uint8Array): number {
  const view = new DataView(header.buffer, header.byteOffset, header.byteLength);
  const root = view.getUint32(0, true);
  const vtable = root - view.getInt32(root, true);
  if (view.getUint16(vtable, true) < 12) return 0;
  const offset = view.getUint16(vtable + 10, true);
  return offset === 0 ? 0 : Number(view.getBigInt64(root + offset, true));
}

async function* ipcBatches(
  source: AsyncIterator<Part>,
  pending: Uint8Array,
): AsyncGenerator<RecordBatch | Table> {
  const maxMetadataBytes = 64 * 1024 ** 2;
  const maxBodyBytes = 2 ** 31;
  const reader = createIPCMessageReader({ maxMetadataBytes, maxBodyBytes });

  async function available(): Promise<boolean> {
    while (!pending.length) {
      const chunk = await source.next();
      if (chunk.done) return false;
      if (!(chunk.value instanceof Uint8Array)) invalidArgument('Expected Arrow IPC byte chunks');
      pending = chunk.value;
    }
    return true;
  }

  // Copy before pulling the next chunk. Network producers can reuse their
  // buffers, and an Arrow dictionary may remain live across many batches.
  async function take(length: number): Promise<Uint8Array> {
    let bytes = new Uint8Array();
    let offset = 0;
    while (offset < length) {
      if (!await available()) invalidIPC();
      const count = Math.min(length - offset, pending.length);
      if (offset + count > bytes.length) {
        // Allocate in proportion to bytes received, even for a truncated frame.
        const next = new Uint8Array(Math.min(length, Math.max(4096, offset + count, 2 * bytes.length)));
        next.set(bytes);
        bytes = next;
      }
      bytes.set(pending.subarray(0, count), offset);
      pending = pending.subarray(count);
      offset += count;
    }
    return bytes;
  }

  async function prefix(): Promise<number> {
    const bytes = await take(4);
    return new DataView(bytes.buffer, bytes.byteOffset, 4).getInt32(0, true);
  }

  let sawBatch = false;
  while (await available()) {
    let size = await prefix();
    if (size === -1) size = await prefix();
    if (size === 0) {
      // Consume EOF to observe transport errors and reject concatenated streams.
      if (await available()) invalidArgument('Trailing bytes after Arrow IPC stream');
      break;
    }
    if (size < 0 || size > maxMetadataBytes) invalidIPC();
    const header = await take(size);
    let length: number;
    try {
      length = bodyLength(header);
    } catch (cause) {
      invalidIPC(cause);
    }
    if (length < 0 || length > maxBodyBytes) invalidIPC();
    const body = await take(length);
    let batch: RecordBatch | undefined;
    try {
      batch = reader.read(header, body);
    } catch (cause) {
      invalidIPC(cause);
    }
    if (batch) {
      sawBatch = true;
      yield batch;
    }
  }
  if (!reader.schema) invalidIPC();
  if (!sawBatch) yield new Table(reader.schema, []);
}

export async function* readArrowStream(
  input: ArrowStreamInput,
  signal?: AbortSignal,
): AsyncGenerator<RecordBatch | Table> {
  const source = parts(input, signal);
  try {
    let schema: Schema | undefined;
    while (true) {
      const part = await source.next();
      if (part.done) return;
      if (!schema && part.value instanceof Uint8Array) {
        yield* ipcBatches(source, part.value);
        return;
      }
      const batch = part.value;
      if (!batch || typeof batch !== 'object' || !('getChildAt' in batch) || 'batches' in batch) {
        invalidArgument('Expected an Arrow RecordBatch stream');
      }
      if (schema && !schemaEquals(schema, batch.schema)) {
        invalidArgument('Arrow RecordBatches in a stream must have matching schemas');
      }
      schema ??= batch.schema;
      yield batch;
    }
  } finally {
    await source.return(undefined);
  }
}
