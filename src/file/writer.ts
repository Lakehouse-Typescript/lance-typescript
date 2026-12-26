import { bufferChecksums, bufferChecksumsField } from './buffer-checksum.js';
import { LanceError } from '../errors.js';
import { lanceLogicalTypeUsesDecimal32Or64 } from './decimal.js';
import type {
  LanceFieldDescriptor,
  LanceSchemaDescriptor,
} from './descriptor.js';
import { getEncodedLanceFieldDescriptorFields } from './descriptor.js';
import type { LanceFileVersion } from './footer.js';
import {
  concatBytes,
  encodePackedUint64,
  encodeProtoBytes,
  encodeProtoInt32,
  encodeProtoString,
  encodeProtoUint,
} from '../protobuf/writer.js';

export interface LancePageWriteInput {
  readonly numRows: bigint;
  readonly priority: bigint;
  readonly typeUrl: string;
  readonly encoding: Uint8Array;
  readonly buffers: readonly Uint8Array[];
}

export interface LanceColumnWriteInput {
  readonly pages: readonly LancePageWriteInput[];
  readonly buffers?: readonly Uint8Array[];
  readonly pagesFromBuffers?: (
    columnBuffers: readonly LanceBufferRange[],
  ) => readonly LancePageWriteInput[];
  readonly typeUrl?: string;
  readonly encoding?: Uint8Array;
}

export interface LanceBufferRange {
  readonly offset: bigint;
  readonly length: bigint;
}

export interface WriteLanceFileInput {
  readonly schema: LanceSchemaDescriptor;
  readonly numRows: bigint;
  readonly columns: readonly LanceColumnWriteInput[];
  readonly globalBuffers?: readonly Uint8Array[];
  /** Include CRC-32 for every page and column buffer. Enabled for dataset writes. */
  readonly bufferChecksums?: boolean;
  readonly version?: LanceFileVersion;
}

export type LanceFileChunkWriter = (chunk: Uint8Array) => void | Promise<void>;

interface Range {
  readonly offset: bigint;
  readonly length: bigint;
}

function ensureUint64(value: bigint, label: string): void {
  if (value < 0n || value > 0xffff_ffff_ffff_ffffn) {
    throw new LanceError('INVALID_ARGUMENT', `${label} must fit in uint64`);
  }
}

function encodeMapEntry(key: string, value: Uint8Array): Uint8Array {
  return concatBytes([
    encodeProtoString(1, key),
    encodeProtoBytes(2, value),
  ]);
}

export function encodeLanceFieldDescriptor(field: LanceFieldDescriptor): Uint8Array {
  const preserved = getEncodedLanceFieldDescriptorFields(field);
  if (preserved !== undefined) {
    const metadataChanged = field.metadata.size !== preserved.metadata.size ||
      [...field.metadata].some(([key, value]) => {
        const previous = preserved.metadata.get(key);
        return previous === undefined || value.byteLength !== previous.byteLength ||
          !value.every((byte, index) => byte === previous[index]);
      });
    const nameChanged = field.name !== preserved.name;
    if (!metadataChanged && !nameChanged) {
      return concatBytes(preserved.fields.map((encodedField) => encodedField.encoded));
    }
    const chunks: Uint8Array[] = [];
    let wroteName = false;
    let wroteMetadata = false;
    for (const encodedField of preserved.fields) {
      if (encodedField.number === 2 && nameChanged) {
        if (!wroteName && field.name.length > 0) chunks.push(encodeProtoString(2, field.name));
        wroteName = true;
      } else if (encodedField.number === 10 && metadataChanged) {
        if (!wroteMetadata) {
          for (const [key, value] of field.metadata) {
            chunks.push(encodeProtoBytes(10, encodeMapEntry(key, value)));
          }
        }
        wroteMetadata = true;
      } else {
        chunks.push(encodedField.encoded);
      }
    }
    if (!wroteName && nameChanged && field.name.length > 0) chunks.push(encodeProtoString(2, field.name));
    if (!wroteMetadata && metadataChanged) {
      for (const [key, value] of field.metadata) {
        chunks.push(encodeProtoBytes(10, encodeMapEntry(key, value)));
      }
    }
    return concatBytes(chunks);
  }
  const kind = { parent: 0, repeated: 1, leaf: 2 }[field.kind];
  const chunks: Uint8Array[] = [];
  if (kind !== 0) chunks.push(encodeProtoUint(1, BigInt(kind)));
  if (field.name.length > 0) chunks.push(encodeProtoString(2, field.name));
  if (field.id !== 0) chunks.push(encodeProtoInt32(3, field.id));
  chunks.push(encodeProtoInt32(4, field.parentId));
  if (field.logicalType.length > 0) chunks.push(encodeProtoString(5, field.logicalType));
  if (field.nullable) chunks.push(encodeProtoUint(6, 1n));
  for (const [key, value] of field.metadata) {
    chunks.push(encodeProtoBytes(10, encodeMapEntry(key, value)));
  }
  return concatBytes(chunks);
}

export function encodeLanceSchemaDescriptor(schema: LanceSchemaDescriptor): Uint8Array {
  const chunks = schema.fields.map((field) => encodeProtoBytes(1, encodeLanceFieldDescriptor(field)));
  for (const [key, value] of schema.metadata) {
    chunks.push(encodeProtoBytes(5, encodeMapEntry(key, value)));
  }
  return concatBytes(chunks);
}

function encodeFileDescriptor(schema: LanceSchemaDescriptor, numRows: bigint): Uint8Array {
  return concatBytes([
    encodeProtoBytes(1, encodeLanceSchemaDescriptor(schema)),
    numRows === 0n ? new Uint8Array(0) : encodeProtoUint(2, numRows),
  ]);
}

function encodeAny(typeUrl: string, value: Uint8Array): Uint8Array {
  return concatBytes([
    encodeProtoString(1, typeUrl),
    encodeProtoBytes(2, value),
  ]);
}

function encodeDirect(typeUrl: string, value: Uint8Array): Uint8Array {
  const any = encodeAny(typeUrl, value);
  const direct = encodeProtoBytes(1, any);
  return encodeProtoBytes(2, direct);
}

function encodePage(page: LancePageWriteInput, buffers: readonly Range[], checksums: boolean): Uint8Array {
  if (buffers.length !== page.buffers.length) {
    throw new LanceError('INTERNAL_ERROR', 'Page buffer range count changed');
  }
  ensureUint64(page.numRows, 'Page row count');
  ensureUint64(page.priority, 'Page priority');
  const offsets = buffers.map((range) => range.offset);
  const sizes = buffers.map((range) => range.length);
  return concatBytes([
    encodePackedUint64(1, offsets),
    encodePackedUint64(2, sizes),
    checksums ? encodeProtoBytes(bufferChecksumsField, bufferChecksums(page.buffers)) : new Uint8Array(0),
    page.numRows === 0n ? new Uint8Array(0) : encodeProtoUint(3, page.numRows),
    encodeProtoBytes(4, encodeDirect(page.typeUrl, page.encoding)),
    page.priority === 0n ? new Uint8Array(0) : encodeProtoUint(5, page.priority),
  ]);
}

function encodeColumn(
  column: LanceColumnWriteInput,
  columnRanges: readonly Range[],
  pageRanges: readonly (readonly Range[])[],
  checksums: boolean,
): Uint8Array {
  const chunks: Uint8Array[] = [];
  if (column.typeUrl !== undefined && column.encoding !== undefined) {
    chunks.push(encodeProtoBytes(1, encodeDirect(column.typeUrl, column.encoding)));
  } else if (column.typeUrl !== undefined || column.encoding !== undefined) {
    throw new LanceError('INVALID_ARGUMENT', 'Column encoding needs both typeUrl and encoding');
  } else {
    chunks.push(encodeProtoBytes(1, encodeDirect(
      '/lance.encodings.ColumnEncoding',
      encodeProtoBytes(2, new Uint8Array(0)),
    )));
  }
  for (let index = 0; index < column.pages.length; index += 1) {
    chunks.push(encodeProtoBytes(2, encodePage(column.pages[index]!, pageRanges[index]!, checksums)));
  }
  chunks.push(encodePackedUint64(3, columnRanges.map((range) => range.offset)));
  chunks.push(encodePackedUint64(4, columnRanges.map((range) => range.length)));
  if (checksums && column.buffers?.length) chunks.push(encodeProtoBytes(bufferChecksumsField, bufferChecksums(column.buffers)));
  return concatBytes(chunks);
}

function encodeOffsetRange(range: Range): Uint8Array {
  const bytes = new Uint8Array(16);
  const view = new DataView(bytes.buffer);
  view.setBigUint64(0, range.offset, true);
  view.setBigUint64(8, range.length, true);
  return bytes;
}

function writeFooter(
  columnMetadataStart: bigint,
  columnOffsetsStart: bigint,
  globalOffsetsStart: bigint,
  numGlobalBuffers: number,
  numColumns: number,
  version: LanceFileVersion,
): Uint8Array {
  const bytes = new Uint8Array(40);
  const view = new DataView(bytes.buffer);
  view.setBigUint64(0, columnMetadataStart, true);
  view.setBigUint64(8, columnOffsetsStart, true);
  view.setBigUint64(16, globalOffsetsStart, true);
  view.setUint32(24, numGlobalBuffers, true);
  view.setUint32(28, numColumns, true);
  view.setUint16(32, version.major, true);
  view.setUint16(34, version.minor, true);
  bytes.set([0x4c, 0x41, 0x4e, 0x43], 36);
  return bytes;
}

function validateVersion(version: LanceFileVersion): void {
  if (
    version.major !== 2 ||
    version.minor < 0 ||
    version.minor > 3 ||
    !Number.isInteger(version.minor)
  ) {
    throw new LanceError('UNSUPPORTED_VERSION', 'Writer supports Lance file versions 2.0 through 2.3');
  }
}

/** Emits a Lance file as aligned chunks without collecting the complete output in memory. */
export function* writeLanceFileChunks(input: WriteLanceFileInput): Generator<Uint8Array, void, void> {
  ensureUint64(input.numRows, 'Row count');
  const version = input.version ?? { major: 2, minor: 2 };
  validateVersion(version);
  if (input.schema.fields.some((field) =>
    lanceLogicalTypeUsesDecimal32Or64(field.logicalType, 'INVALID_ARGUMENT')) &&
      (version.major !== 2 || version.minor < 3)) {
    throw new LanceError(
      'UNSUPPORTED_VERSION',
      'Lance Decimal32 and Decimal64 fields require file version 2.3 or later',
    );
  }
  const globalBuffers = [encodeFileDescriptor(input.schema, input.numRows), ...(input.globalBuffers ?? [])];
  if (input.columns.length > 0xffff_ffff || globalBuffers.length > 0xffff_ffff) {
    throw new LanceError('INVALID_ARGUMENT', 'Lance file has too many columns or global buffers');
  }

  let offset = 0n;
  const append = function* (bytes: Uint8Array, aligned = false): Generator<Uint8Array, Range, void> {
    if (aligned) {
      const padding = Number((64n - offset % 64n) % 64n);
      if (padding > 0) {
        offset += BigInt(padding);
        ensureUint64(offset, 'File size');
        yield new Uint8Array(padding);
      }
    }
    const range = { offset, length: BigInt(bytes.byteLength) };
    ensureUint64(range.offset, 'Buffer offset');
    ensureUint64(range.length, 'Buffer length');
    offset += range.length;
    ensureUint64(offset, 'File size');
    yield bytes;
    return range;
  };
  const globalRanges: Range[] = [];
  const columnBufferRanges: Range[][] = [];
  const pageBufferRanges: Range[][][] = [];
  const columnPages: LancePageWriteInput[][] = [];

  for (const column of input.columns) {
    const columnRanges: Range[] = [];
    for (const buffer of column.buffers ?? []) {
      columnRanges.push(yield* append(buffer, true));
    }
    columnBufferRanges.push(columnRanges);
    const pages = column.pagesFromBuffers?.(columnRanges) ?? column.pages;
    columnPages.push([...pages]);
    const perPage: Range[][] = [];
    for (const page of pages) {
      const ranges: Range[] = [];
      for (const buffer of page.buffers) {
        ranges.push(yield* append(buffer, true));
      }
      perPage.push(ranges);
    }
    pageBufferRanges.push(perPage);
  }
  for (const buffer of globalBuffers) {
    globalRanges.push(yield* append(buffer, true));
  }

  const metadataRanges: Range[] = [];
  let columnMetadataStart = offset;
  for (let index = 0; index < input.columns.length; index += 1) {
    const padding = Number((64n - offset % 64n) % 64n);
    if (padding > 0) {
      offset += BigInt(padding);
      ensureUint64(offset, 'File size');
      yield new Uint8Array(padding);
    }
    if (index === 0) columnMetadataStart = offset;
    const metadata = encodeColumn(
      { ...input.columns[index]!, pages: columnPages[index]! },
      columnBufferRanges[index]!,
      pageBufferRanges[index]!,
      input.bufferChecksums === true,
    );
    metadataRanges.push(yield* append(metadata));
  }
  const offsetTablePadding = Number((64n - offset % 64n) % 64n);
  if (offsetTablePadding > 0) {
    offset += BigInt(offsetTablePadding);
    ensureUint64(offset, 'File size');
    yield new Uint8Array(offsetTablePadding);
  }
  const columnOffsetsStart = offset;
  for (const range of metadataRanges) yield* append(encodeOffsetRange(range));
  const globalOffsetsStart = offset;
  for (const range of globalRanges) yield* append(encodeOffsetRange(range));
  yield* append(writeFooter(
    columnMetadataStart,
    columnOffsetsStart,
    globalOffsetsStart,
    globalRanges.length,
    input.columns.length,
    version,
  ));
}

/** Writes chunks sequentially and returns the exact byte count after the sink accepts each chunk. */
export async function writeLanceFileToSink(
  input: WriteLanceFileInput,
  writeChunk: LanceFileChunkWriter,
): Promise<bigint> {
  if (typeof writeChunk !== 'function') {
    throw new LanceError('INVALID_ARGUMENT', 'Lance file chunk writer must be a function');
  }
  let bytesWritten = 0n;
  for (const chunk of writeLanceFileChunks(input)) {
    await writeChunk(chunk);
    bytesWritten += BigInt(chunk.byteLength);
  }
  return bytesWritten;
}

/** Writes a Lance file into a single in-memory byte array. */
export function writeLanceFile(input: WriteLanceFileInput): Uint8Array {
  const chunks: Uint8Array[] = [];
  let byteLength = 0;
  for (const chunk of writeLanceFileChunks(input)) {
    byteLength += chunk.byteLength;
    if (!Number.isSafeInteger(byteLength) || byteLength > 0xffff_ffff) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'In-memory Lance output exceeds 4 GiB');
    }
    chunks.push(chunk);
  }
  return concatBytes(chunks);
}
