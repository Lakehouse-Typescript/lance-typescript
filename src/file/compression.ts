import { LanceError } from '../errors.js';
import { asInteger, readProtoFields } from '../protobuf/wire.js';

export type LanceBufferCompression = 'lz4' | 'zstd';

export const DEFAULT_MAX_DECOMPRESSED_BUFFER_BYTES = 512 * 1024 * 1024;

export interface LanceCompressionEncoders {
  /** Encode one raw LZ4 block. The writer adds Lance's four-byte output-length prefix. */
  readonly lz4?: (input: Uint8Array, level?: number) => Uint8Array;
  /** Encode one Zstandard frame. The writer adds Lance's eight-byte output-length prefix. */
  readonly zstd?: (input: Uint8Array, level?: number) => Uint8Array;
}

export interface LanceCompressionCodecs {
  /** Decode one raw LZ4 block after the reader removes Lance's four-byte prefix; respect maxOutputLength before allocating. */
  readonly lz4?: (
    compressedBlock: Uint8Array,
    expectedOutputLength: number,
    maxOutputLength?: number,
  ) => Uint8Array | Promise<Uint8Array>;
  /** Decode an Arrow IPC LZ4 frame, respecting the expected size and output limit. */
  readonly lz4Frame?: (
    compressedFrame: Uint8Array,
    expectedOutputLength: number,
    maxOutputLength?: number,
  ) => Uint8Array | Promise<Uint8Array>;
  /** Decode one raw Zstandard frame after the reader removes Lance's optional eight-byte prefix; respect maxOutputLength before allocating. */
  readonly zstd?: (
    compressedFrame: Uint8Array,
    expectedOutputLength?: number,
    maxOutputLength?: number,
  ) => Uint8Array | Promise<Uint8Array>;
}

export function compressLanceBuffer(
  encoders: LanceCompressionEncoders | undefined,
  scheme: LanceBufferCompression,
  input: Uint8Array,
  level?: number,
): Uint8Array {
  const encode = scheme === 'lz4' ? encoders?.lz4 : encoders?.zstd;
  if (encode === undefined) {
    throw new LanceError('UNSUPPORTED_FEATURE', `A ${scheme} encoder must be supplied to write this Lance page`);
  }
  const compressed = encode(input.slice(), level);
  if (!(compressed instanceof Uint8Array)) {
    throw new LanceError('INTERNAL_ERROR', `${scheme} encoder must return a Uint8Array`);
  }
  const prefixBytes = scheme === 'lz4' ? 4 : 8;
  if (scheme === 'lz4' && input.byteLength > 0xffff_ffff) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'LZ4 input exceeds the 32-bit Lance buffer limit');
  }
  const framed = new Uint8Array(prefixBytes + compressed.byteLength);
  const view = new DataView(framed.buffer);
  if (scheme === 'lz4') view.setUint32(0, input.byteLength, true);
  else view.setBigUint64(0, BigInt(input.byteLength), true);
  framed.set(compressed, prefixBytes);
  return framed;
}

function outputLength(
  value: bigint,
  scheme: LanceBufferCompression,
  maxOutputLength: number,
): number {
  if (value > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new LanceError('UNSUPPORTED_FEATURE', `${scheme} output is too large for this runtime`);
  }
  const length = Number(value);
  if (length > maxOutputLength) {
    throw new LanceError(
      'UNSUPPORTED_FEATURE',
      `${scheme} output exceeds the configured ${maxOutputLength}-byte decompression limit`,
    );
  }
  return length;
}

function zstdFrame(bytes: Uint8Array): boolean {
  if (bytes.byteLength < 5) return false;
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (view.getUint32(0, true) !== 0xfd2f_b528) return false;
  return (bytes[4]! & 0x10) === 0;
}

let nodeZlib: Promise<typeof import('node:zlib')> | undefined;

async function nativeZstd(
  input: Uint8Array,
  _expected: number | undefined,
  maxOutputLength: number,
): Promise<Uint8Array> {
  if (typeof process === 'undefined' || !process.versions?.node) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'A zstd decompressor must be supplied in this runtime');
  }
  // Keep the Node built-in out of browser bundles.
  const moduleName = 'node:zlib';
  const zlib = await (nodeZlib ??= import(moduleName));
  if (typeof zlib.zstdDecompressSync !== 'function') {
    throw new LanceError('UNSUPPORTED_FEATURE', 'This Node.js version does not provide Zstandard decompression');
  }
  try {
    return zlib.zstdDecompressSync(input, { maxOutputLength });
  } catch (error) {
    if (typeof error === 'object' && error !== null && 'code' in error && error.code === 'ERR_BUFFER_TOO_LARGE') {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Zstandard output exceeds the configured decompression limit', { cause: error });
    }
    throw error;
  }
}

export async function runLanceDecompressor(
  scheme: LanceBufferCompression | 'lz4 frame',
  decode: () => Uint8Array | Promise<Uint8Array>,
): Promise<Uint8Array> {
  try {
    return await decode();
  } catch (error) {
    if (error instanceof LanceError) throw error;
    throw new LanceError('CORRUPT_FILE', `Unable to decompress ${scheme} buffer`, { cause: error });
  }
}

/** Decode an LZ4 block into the size declared by the Lance page. */
export function decompressLz4Block(input: Uint8Array, expectedLength: number): Uint8Array {
  if (!Number.isSafeInteger(expectedLength) || expectedLength < 0) {
    throw new LanceError('INVALID_ARGUMENT', 'LZ4 output length must be a non-negative safe integer');
  }
  const output = new Uint8Array(expectedLength);
  let source = 0;
  let destination = 0;
  const readLength = (initial: number): number => {
    let length = initial;
    if (initial === 15) {
      let next: number;
      do {
        if (source >= input.length) throw new LanceError('CORRUPT_FILE', 'Truncated LZ4 length');
        next = input[source++]!;
        length += next;
        if (length > expectedLength) throw new LanceError('CORRUPT_FILE', 'LZ4 length exceeds the output size');
      } while (next === 255);
    }
    return length;
  };
  while (source < input.length) {
    const token = input[source++]!;
    const literals = readLength(token >>> 4);
    if (literals > input.length - source || literals > expectedLength - destination) {
      throw new LanceError('CORRUPT_FILE', 'LZ4 literals exceed the input or output size');
    }
    output.set(input.subarray(source, source + literals), destination);
    source += literals;
    destination += literals;
    if (source === input.length) break;
    if (source + 2 > input.length) throw new LanceError('CORRUPT_FILE', 'Truncated LZ4 match offset');
    const offset = input[source]! | (input[source + 1]! << 8);
    source += 2;
    if (offset === 0 || offset > destination) throw new LanceError('CORRUPT_FILE', 'Invalid LZ4 match offset');
    const match = readLength(token & 15) + 4;
    if (match > expectedLength - destination) throw new LanceError('CORRUPT_FILE', 'LZ4 match exceeds the output size');
    const first = Math.min(offset, match);
    output.set(output.subarray(destination - offset, destination - offset + first), destination);
    let copied = first;
    while (copied < match) {
      const count = Math.min(copied, match - copied);
      output.copyWithin(destination + copied, destination, destination + count);
      copied += count;
    }
    destination += match;
  }
  if (destination !== expectedLength) throw new LanceError('CORRUPT_FILE', 'LZ4 output has an unexpected length');
  return output;
}

export async function decompressLanceBuffer(
  codecs: LanceCompressionCodecs | undefined,
  scheme: LanceBufferCompression,
  encoded: Uint8Array,
  expectedOutputLength?: number,
  maxOutputLength = DEFAULT_MAX_DECOMPRESSED_BUFFER_BYTES,
): Promise<Uint8Array> {
  if (!Number.isSafeInteger(maxOutputLength) || maxOutputLength < 1) {
    throw new LanceError('INVALID_ARGUMENT', 'Maximum decompressed buffer size must be a positive safe integer');
  }
  if (expectedOutputLength !== undefined &&
      (!Number.isSafeInteger(expectedOutputLength) || expectedOutputLength < 0)) {
    throw new LanceError('INVALID_ARGUMENT', 'Expected decompressed buffer size must be a non-negative safe integer');
  }
  if (expectedOutputLength !== undefined && expectedOutputLength > maxOutputLength) {
    throw new LanceError(
      'UNSUPPORTED_FEATURE',
      `Decompressed buffer exceeds the configured ${maxOutputLength}-byte limit`,
    );
  }
  let payload: Uint8Array;
  let declaredLength = expectedOutputLength;
  if (scheme === 'lz4') {
    if (encoded.byteLength < 4) {
      throw new LanceError('CORRUPT_FILE', 'LZ4 buffer is missing its output-length prefix');
    }
    const declared = new DataView(encoded.buffer, encoded.byteOffset, encoded.byteLength).getUint32(0, true);
    declaredLength = declared;
    payload = encoded.subarray(4);
    if (declared > encoded.byteLength * 255) {
      throw new LanceError('CORRUPT_FILE', 'LZ4 output-length prefix exceeds its encoded block size');
    }
  } else if (zstdFrame(encoded)) {
    payload = encoded;
  } else {
    if (encoded.byteLength < 8) {
      throw new LanceError('CORRUPT_FILE', 'Zstandard buffer is missing its output-length prefix');
    }
    const declared = new DataView(encoded.buffer, encoded.byteOffset, encoded.byteLength).getBigUint64(0, true);
    declaredLength = outputLength(declared, scheme, maxOutputLength);
    payload = encoded.subarray(8);
  }

  if (declaredLength !== undefined && declaredLength > maxOutputLength) {
    throw new LanceError(
      'UNSUPPORTED_FEATURE',
      `${scheme} output exceeds the configured ${maxOutputLength}-byte decompression limit`,
    );
  }
  if (expectedOutputLength !== undefined && declaredLength !== expectedOutputLength) {
    throw new LanceError('CORRUPT_FILE', `${scheme} output length does not match its encoding`);
  }
  let decoded: Uint8Array;
  if (scheme === 'lz4') {
    const decode = codecs?.lz4 ?? decompressLz4Block;
    decoded = await runLanceDecompressor(scheme, () => decode(payload.slice(), declaredLength!, maxOutputLength));
  } else {
    const decode = codecs?.zstd ?? nativeZstd;
    decoded = await runLanceDecompressor(scheme, () => decode(payload.slice(), declaredLength, maxOutputLength));
  }
  if (!(decoded instanceof Uint8Array)) {
    throw new LanceError('INTERNAL_ERROR', `${scheme} decompressor must return a Uint8Array`);
  }
  if (decoded.byteLength > maxOutputLength) {
    throw new LanceError(
      'UNSUPPORTED_FEATURE',
      `${scheme} decompressor returned more than the configured ${maxOutputLength}-byte limit`,
    );
  }
  if (declaredLength !== undefined && decoded.byteLength !== declaredLength) {
    throw new LanceError('CORRUPT_FILE', `${scheme} decompressor returned ${decoded.byteLength} bytes, expected ${declaredLength}`);
  }
  return new Uint8Array(decoded.buffer, decoded.byteOffset, decoded.byteLength);
}

export function parseLanceBufferCompression(bytes: Uint8Array, label: string): LanceBufferCompression {
  let scheme: bigint | undefined;
  for (const field of readProtoFields(bytes)) {
    if (field.number === 1) scheme = asInteger(field, `${label} scheme`);
  }
  if (scheme === 1n) return 'lz4';
  if (scheme === 2n) return 'zstd';
  throw new LanceError('UNSUPPORTED_FEATURE', `${label} uses an unsupported buffer compression scheme`);
}
