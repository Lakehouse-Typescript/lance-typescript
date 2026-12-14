import { LanceError } from '../errors.js';
import { lanceLogicalTypeUsesDecimal32Or64 } from './decimal.js';
import {
  isSupportedStableFileVersion,
  LANCE_FOOTER_SIZE,
  parseLanceFileFooter,
  type LanceFileFooter,
} from './footer.js';
import {
  parseLanceFileDescriptor,
  type LanceFileDescriptor,
} from './descriptor.js';
import {
  parseLanceColumnMetadata,
  type LanceColumnMetadata,
} from './column-metadata.js';
import {
  decodeFixedSizeListPage as decodeFixedSizeListPageValues,
  decodePackedStructPage as decodePackedStructPageValues,
  decodePackedStructColumnLevelsPage as decodePackedStructColumnLevelsPageValues,
  decodePrimitivePage as decodePrimitivePageValues,
  decodePrimitiveColumnLevelsPage as decodePrimitiveColumnLevelsPageValues,
  streamFixedSizeListColumn as streamFixedSizeListValues,
  streamPackedStructColumn as streamPackedStructValues,
  streamPackedStructColumnLevels as streamPackedStructValueLevels,
  streamPrimitiveColumn as streamPrimitiveColumnValues,
  streamPrimitiveColumnLevels as streamPrimitiveColumnLevelPages,
  type LancePrimitiveLevelPage,
  type LanceRepDefLayer,
  type LanceFixedSizeListDecodeOptions,
  type LanceFixedSizeListValue,
  type LancePackedStructField,
  type LancePackedStructValue,
  type LancePrimitiveValue,
} from './primitive-reader.js';
import type { LancePageMetadata } from './column-metadata.js';
import {
  asRandomAccessFile,
  readExact,
  type LanceFileInput,
  type RandomAccessFile,
} from '../io/random-access-file.js';
import {
  decompressLanceBuffer,
  type LanceBufferCompression,
  type LanceCompressionCodecs,
} from './compression.js';

export interface OpenLanceFileOptions {
  readonly signal?: AbortSignal;
  readonly compressionCodecs?: LanceCompressionCodecs;
  readonly enableUnstableFileVersion23?: boolean;
}

interface OffsetRange {
  readonly offset: bigint;
  readonly length: bigint;
}

async function readOffsetRange(
  file: RandomAccessFile,
  tableOffset: bigint,
  index: number,
  count: number,
  sectionStart: bigint,
  sectionEnd: bigint,
  label: string,
  signal?: AbortSignal,
): Promise<OffsetRange> {
  if (!Number.isInteger(index) || index < 0 || index >= count) {
    throw new LanceError('INVALID_ARGUMENT', `${label} index is out of range`);
  }
  const bytes = await readExact(file, tableOffset + BigInt(index) * 16n, 16, signal);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const offset = view.getBigUint64(0, true);
  const length = view.getBigUint64(8, true);
  if (offset < sectionStart || offset + length > sectionEnd) {
    throw new LanceError('CORRUPT_FILE', `${label} range is outside its section`);
  }
  return { offset, length };
}

function safeReadLength(length: bigint, label: string): number {
  if (length > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new LanceError('UNSUPPORTED_FEATURE', `${label} is too large for this runtime`);
  }
  return Number(length);
}

export class LanceFileReader {
  readonly file: RandomAccessFile;
  readonly footer: LanceFileFooter;
  readonly descriptor: LanceFileDescriptor;
  private readonly signal: AbortSignal | undefined;
  private readonly compressionCodecs: LanceCompressionCodecs | undefined;

  private constructor(
    file: RandomAccessFile,
    footer: LanceFileFooter,
    descriptor: LanceFileDescriptor,
    signal?: AbortSignal,
    compressionCodecs?: LanceCompressionCodecs,
  ) {
    this.file = file;
    this.footer = footer;
    this.descriptor = descriptor;
    this.signal = signal;
    this.compressionCodecs = compressionCodecs;
  }

  static async open(
    input: LanceFileInput,
    options: OpenLanceFileOptions = {},
  ): Promise<LanceFileReader> {
    if (options.enableUnstableFileVersion23 !== undefined &&
      typeof options.enableUnstableFileVersion23 !== 'boolean') {
      throw new LanceError('INVALID_ARGUMENT', 'The unstable Lance 2.3 file option must be a boolean');
    }
    const file = asRandomAccessFile(input);
    if (file.size < BigInt(LANCE_FOOTER_SIZE)) {
      throw new LanceError('CORRUPT_FILE', 'File is too short to contain a Lance footer');
    }
    const footerBytes = await readExact(
      file,
      file.size - BigInt(LANCE_FOOTER_SIZE),
      LANCE_FOOTER_SIZE,
      options.signal,
    );
    const footer = parseLanceFileFooter(footerBytes, file.size);
    const isUnstable23 = footer.version.major === 2 && footer.version.minor === 3;
    if (!isSupportedStableFileVersion(footer.version) &&
      !(isUnstable23 && options.enableUnstableFileVersion23 === true)) {
      throw new LanceError(
        'UNSUPPORTED_VERSION',
        `Stable Lance file versions through 2.2 are supported, with unstable 2.3 available by opt-in; found ${footer.version.major}.${footer.version.minor}`,
      );
    }
    if (footer.numGlobalBuffers < 1) {
      throw new LanceError('CORRUPT_FILE', 'Lance file has no schema global buffer');
    }
    const schemaRange = await readOffsetRange(
      file,
      footer.globalBufferOffsetsStart,
      0,
      footer.numGlobalBuffers,
      0n,
      footer.columnMetadataStart,
      'Global buffer',
      options.signal,
    );
    const schemaBytes = await readExact(
      file,
      schemaRange.offset,
      safeReadLength(schemaRange.length, 'Schema buffer'),
      options.signal,
    );
    const descriptor = parseLanceFileDescriptor(schemaBytes);
    if (descriptor.schema.fields.some((field) =>
      lanceLogicalTypeUsesDecimal32Or64(field.logicalType)) &&
        (footer.version.major !== 2 || footer.version.minor < 3)) {
      throw new LanceError(
        'CORRUPT_FILE',
        'Lance Decimal32 and Decimal64 fields require file version 2.3 or later',
      );
    }
    return new LanceFileReader(file, footer, descriptor, options.signal, options.compressionCodecs);
  }

  get version(): LanceFileFooter['version'] {
    return this.footer.version;
  }

  get numRows(): bigint {
    return this.descriptor.length;
  }

  get schema(): LanceFileDescriptor['schema'] {
    return this.descriptor.schema;
  }

  decompressBuffer(
    scheme: LanceBufferCompression,
    encoded: Uint8Array,
    expectedOutputLength?: number,
  ): Promise<Uint8Array> {
    return decompressLanceBuffer(
      this.compressionCodecs,
      scheme,
      encoded,
      expectedOutputLength,
    );
  }

  async readColumnMetadata(index: number): Promise<Uint8Array> {
    const range = await readOffsetRange(
      this.file,
      this.footer.columnMetadataOffsetsStart,
      index,
      this.footer.numColumns,
      this.footer.columnMetadataStart,
      this.footer.columnMetadataOffsetsStart,
      'Column metadata',
      this.signal,
    );
    return readExact(
      this.file,
      range.offset,
      safeReadLength(range.length, 'Column metadata'),
      this.signal,
    );
  }

  async readColumn(index: number): Promise<LanceColumnMetadata> {
    return parseLanceColumnMetadata(await this.readColumnMetadata(index));
  }

  decodePrimitivePage(
    columnIndex: number,
    pageIndex: number,
    page: LancePageMetadata,
    logicalType: string,
  ): Promise<readonly LancePrimitiveValue[]> {
    return decodePrimitivePageValues(this, columnIndex, pageIndex, page, logicalType);
  }

  decodeFixedSizeListPage(
    columnIndex: number,
    pageIndex: number,
    page: LancePageMetadata,
    logicalType: string,
    options: LanceFixedSizeListDecodeOptions = {},
  ): Promise<readonly LanceFixedSizeListValue[]> {
    return decodeFixedSizeListPageValues(this, columnIndex, pageIndex, page, logicalType, options);
  }

  decodePackedStructPage(
    columnIndex: number,
    pageIndex: number,
    page: LancePageMetadata,
    fields: readonly LancePackedStructField[],
    nullableRoot = false,
  ): Promise<readonly (LancePackedStructValue | null)[]> {
    return decodePackedStructPageValues(this, columnIndex, pageIndex, page, fields, nullableRoot);
  }

  decodePackedStructColumnLevelsPage(
    columnIndex: number,
    pageIndex: number,
    page: LancePageMetadata,
    fields: readonly LancePackedStructField[],
    nullableRoot: boolean,
    nullableLayers: readonly boolean[],
    expectedStructuralLayers?: readonly LanceRepDefLayer[],
  ): Promise<LancePrimitiveLevelPage> {
    return decodePackedStructColumnLevelsPageValues(
      this,
      columnIndex,
      pageIndex,
      page,
      fields,
      nullableRoot,
      nullableLayers,
      expectedStructuralLayers,
    );
  }

  decodePrimitiveColumnLevelsPage(
    columnIndex: number,
    pageIndex: number,
    page: LancePageMetadata,
    logicalType: string,
  ): Promise<LancePrimitiveLevelPage> {
    return decodePrimitiveColumnLevelsPageValues(this, columnIndex, pageIndex, page, logicalType);
  }

  async readPageBuffers(
    columnIndex: number,
    pageIndex: number,
  ): Promise<readonly Uint8Array[]> {
    const column = await this.readColumn(columnIndex);
    const page = column.pages[pageIndex];
    if (page === undefined) {
      throw new LanceError('INVALID_ARGUMENT', 'Page index is out of range');
    }
    const buffers = await Promise.all(page.buffers.map((range) => {
      if (range.offset + range.length > this.footer.columnMetadataStart) {
        throw new LanceError('CORRUPT_FILE', 'Page buffer extends into file metadata');
      }
      return readExact(
        this.file,
        range.offset,
        safeReadLength(range.length, 'Page buffer'),
        this.signal,
      );
    }));
    return buffers;
  }

  async readColumnBuffers(columnIndex: number): Promise<readonly Uint8Array[]> {
    const column = await this.readColumn(columnIndex);
    return Promise.all(column.buffers.map((range) => {
      if (range.offset + range.length > this.footer.columnMetadataStart) {
        throw new LanceError('CORRUPT_FILE', 'Column buffer extends into file metadata');
      }
      return readExact(
        this.file,
        range.offset,
        safeReadLength(range.length, 'Column buffer'),
        this.signal,
      );
    }));
  }

  streamPrimitiveColumn(
    columnIndex: number,
    logicalType: string,
  ): AsyncIterable<LancePrimitiveValue> {
    return streamPrimitiveColumnValues(this, columnIndex, logicalType);
  }

  streamFixedSizeListColumn(
    columnIndex: number,
    logicalType: string,
    options: LanceFixedSizeListDecodeOptions = {},
  ): AsyncIterable<LanceFixedSizeListValue> {
    return streamFixedSizeListValues(this, columnIndex, logicalType, options);
  }

  streamPackedStructColumn(
    columnIndex: number,
    fields: readonly LancePackedStructField[],
    nullableRoot = false,
    nullableLayers?: readonly boolean[],
  ): AsyncIterable<LancePackedStructValue | null> {
    return streamPackedStructValues(this, columnIndex, fields, nullableRoot, nullableLayers);
  }

  streamPackedStructColumnLevels(
    columnIndex: number,
    fields: readonly LancePackedStructField[],
    nullableRoot: boolean,
    nullableLayers: readonly boolean[],
    expectedStructuralLayers?: readonly LanceRepDefLayer[],
  ): AsyncIterable<LancePrimitiveLevelPage> {
    return streamPackedStructValueLevels(
      this,
      columnIndex,
      fields,
      nullableRoot,
      nullableLayers,
      expectedStructuralLayers,
    );
  }

  streamPrimitiveColumnLevels(
    columnIndex: number,
    logicalType: string,
  ): AsyncIterable<LancePrimitiveLevelPage> {
    return streamPrimitiveColumnLevelPages(this, columnIndex, logicalType);
  }

  async readGlobalBuffer(index: number): Promise<Uint8Array> {
    const range = await readOffsetRange(
      this.file,
      this.footer.globalBufferOffsetsStart,
      index,
      this.footer.numGlobalBuffers,
      0n,
      this.footer.columnMetadataStart,
      'Global buffer',
      this.signal,
    );
    return readExact(
      this.file,
      range.offset,
      safeReadLength(range.length, 'Global buffer'),
      this.signal,
    );
  }
}

export function openLanceFile(
  input: LanceFileInput,
  options: OpenLanceFileOptions = {},
): Promise<LanceFileReader> {
  return LanceFileReader.open(input, options);
}
