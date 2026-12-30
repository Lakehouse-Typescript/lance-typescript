import { LanceError } from '../../../errors.js';
import type { LanceFileReader } from '../../reader.js';
import { asBytes, asInteger, asString, readProtoFields } from '../../../protobuf/wire.js';
import type { LanceBufferCompression } from '../../compression.js';

export function legacyArrayVariant(bytes: Uint8Array): { readonly number: number; readonly value: Uint8Array } {
  const variants = readProtoFields(bytes).filter((field) => field.number >= 1 && field.number <= 21);
  if (variants.length !== 1) {
    throw new LanceError('CORRUPT_FILE', 'Legacy array encoding must contain exactly one variant');
  }
  return { number: variants[0]!.number, value: asBytes(variants[0]!, 'legacy array encoding') };
}

export function legacyRowCount(count: bigint): number {
  if (count < 0n || count > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Legacy array page is too large for this runtime');
  }
  return Number(count);
}

export async function legacyBuffer(
  reader: LanceFileReader,
  columnIndex: number,
  pageIndex: number,
  bufferEncoding: Uint8Array,
): Promise<Uint8Array> {
  let index = 0n;
  let type = 0n;
  for (const field of readProtoFields(bufferEncoding)) {
    if (field.number === 1) index = asInteger(field, 'legacy buffer index');
    else if (field.number === 2) type = asInteger(field, 'legacy buffer type');
  }
  if (index < 0n || index > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Legacy buffer index is too large for this runtime');
  }
  const bufferIndex = Number(index);
  let buffers: readonly Uint8Array[];
  if (type === 0n) buffers = await reader.readPageBuffers(columnIndex, pageIndex);
  else if (type === 1n) buffers = await reader.readColumnBuffers(columnIndex);
  else if (type === 2n) return reader.readGlobalBuffer(bufferIndex);
  else throw new LanceError('CORRUPT_FILE', 'Legacy buffer has an unknown storage type');
  const buffer = buffers[bufferIndex];
  if (buffer === undefined) {
    throw new LanceError('CORRUPT_FILE', 'Legacy encoding references a missing buffer');
  }
  return buffer;
}

export async function legacyImplicitPageBuffers(
  reader: LanceFileReader,
  columnIndex: number,
  pageIndex: number,
  bufferIndex: number,
  bufferCount: number,
  encodingName: string,
): Promise<readonly Uint8Array[]> {
  if (!Number.isSafeInteger(bufferIndex) || bufferIndex < 0 ||
    !Number.isSafeInteger(bufferCount) || bufferCount < 1 ||
    !Number.isSafeInteger(bufferIndex + bufferCount)) {
    throw new LanceError('CORRUPT_FILE', `${encodingName} page buffer range is invalid`);
  }
  const buffers = await reader.readPageBuffers(columnIndex, pageIndex);
  if (buffers.length !== bufferIndex + bufferCount ||
    buffers.slice(bufferIndex, bufferIndex + bufferCount).some((buffer) => buffer === undefined)) {
    throw new LanceError('CORRUPT_FILE', `${encodingName} page buffers do not match its encoding tree`);
  }
  return buffers.slice(bufferIndex, bufferIndex + bufferCount);
}

export async function legacyImplicitPageBuffer(
  reader: LanceFileReader,
  columnIndex: number,
  pageIndex: number,
  bufferIndex: number,
  encodingName: string,
): Promise<Uint8Array> {
  const [buffer] = await legacyImplicitPageBuffers(
    reader, columnIndex, pageIndex, bufferIndex, 1, encodingName,
  );
  return buffer!;
}

export function legacyFlatLayout(bytes: Uint8Array): {
  readonly bitsPerValue: bigint;
  readonly bufferEncoding: Uint8Array;
  readonly compression: LanceBufferCompression | undefined;
} {
  let bitsPerValue: bigint | undefined;
  let bufferEncoding: Uint8Array | undefined;
  let compression: LanceBufferCompression | undefined;
  for (const field of readProtoFields(bytes)) {
    if (field.number === 1) bitsPerValue = asInteger(field, 'legacy flat value width');
    else if (field.number === 2) bufferEncoding = asBytes(field, 'legacy flat buffer');
    else if (field.number === 3) {
      let scheme: string | undefined;
      for (const compressionField of readProtoFields(asBytes(field, 'legacy flat compression'))) {
        if (compressionField.number === 1) scheme = asString(compressionField, 'legacy compression scheme');
      }
      if (scheme === 'none') compression = undefined;
      else if (scheme === 'lz4' || scheme === 'zstd') compression = scheme;
      else throw new LanceError('UNSUPPORTED_FEATURE', `Legacy flat compression ${scheme ?? '(unspecified)'} is not supported`);
    }
  }
  if (bitsPerValue === undefined || bufferEncoding === undefined) {
    throw new LanceError('CORRUPT_FILE', 'Legacy flat encoding is missing its width or value buffer');
  }
  return { bitsPerValue, bufferEncoding, compression };
}

export function legacyFlatByteLength(numValues: bigint, bitsPerValue: bigint): number {
  const byteLength = (numValues * bitsPerValue + 7n) / 8n;
  if (byteLength > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Legacy flat buffer is too large for this runtime');
  }
  return Number(byteLength);
}

export async function decodeLegacyFlatBuffer(
  reader: LanceFileReader,
  columnIndex: number,
  pageIndex: number,
  encoding: Uint8Array,
  expectedBitsPerValue: bigint,
  expectedByteLength?: number,
): Promise<Uint8Array> {
  const flat = legacyFlatLayout(encoding);
  if (flat.bitsPerValue !== expectedBitsPerValue) {
    throw new LanceError('CORRUPT_FILE', 'Legacy flat value width does not match the field type');
  }
  let valueBytes = await legacyBuffer(reader, columnIndex, pageIndex, flat.bufferEncoding);
  if (flat.compression !== undefined) {
    valueBytes = await reader.decompressBuffer(flat.compression, valueBytes, expectedByteLength);
  }
  if (expectedByteLength !== undefined && valueBytes.byteLength !== expectedByteLength) {
    throw new LanceError('CORRUPT_FILE', 'Legacy flat buffer length does not match its row count');
  }
  return valueBytes;
}
