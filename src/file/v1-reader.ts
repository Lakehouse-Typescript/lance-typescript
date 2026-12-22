import { LanceError } from '../errors.js';
import { asBytes, asInteger, readPackedVarints, readProtoFields } from '../protobuf/wire.js';
import {
  asRandomAccessFile,
  readExact,
  type LanceFileInput,
  type RandomAccessFile,
} from '../io/random-access-file.js';
import {
  parseLanceFileDescriptor,
  parseLanceSchema,
  type LanceFieldDescriptor,
  type LanceSchemaDescriptor,
} from './descriptor.js';
import {
  decodeScalar,
  isVariableWidthType,
  primitiveByteWidth,
  type LanceFixedSizeListValue,
  type LanceLegacyListPageRanges,
  type LanceLegacyListRowRange,
  type LancePrimitiveValue,
} from './primitive-reader.js';

interface V1PageInfo {
  readonly position: bigint;
  readonly length: bigint;
}

interface V1FileMetadata {
  readonly manifestPosition: bigint;
  readonly batchOffsets: readonly bigint[];
  readonly pageTablePosition: bigint;
}

interface V1FileVersion {
  readonly major: number;
  readonly minor: number;
}

interface OpenV1FileOptions {
  readonly signal?: AbortSignal;
}

export interface LanceV1FileSchema {
  readonly schemaFields: readonly LanceFieldDescriptor[];
  readonly fileFieldIds: readonly number[];
}

export type LanceV1ExternalSchemaResolver = (
  file: RandomAccessFile,
) => Promise<LanceV1FileSchema | undefined>;

export interface OpenLanceV1FileOptions extends OpenV1FileOptions {
  readonly schemaFields?: readonly LanceFieldDescriptor[];
  readonly fileFieldIds?: readonly number[];
  readonly resolveExternalSchema?: LanceV1ExternalSchemaResolver;
}

const V1_FILE_VERSION_MAX_MINOR = 2;
const V1_FOOTER_SIZE = 8n;
const V1_FOOTER_AND_METADATA_OFFSET_SIZE = 16n;
const V1_MAGIC = 'LANC';

function safeLength(value: bigint, label: string): number {
  if (value < 0n || value > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new LanceError('UNSUPPORTED_FEATURE', `${label} is too large for this runtime`);
  }
  return Number(value);
}

function signedInt32(value: bigint): bigint {
  return BigInt.asIntN(32, value);
}

function parseMetadata(bytes: Uint8Array): V1FileMetadata {
  let manifestPosition = 0n;
  let pageTablePosition: bigint | undefined;
  const batchOffsets: bigint[] = [];
  for (const field of readProtoFields(bytes)) {
    if (field.number === 1) {
      manifestPosition = asInteger(field, 'legacy manifest position');
    } else if (field.number === 2) {
      const encoded = field.wireType === 0
        ? [asInteger(field, 'legacy batch offset')]
        : field.wireType === 2
          ? readPackedVarints(asBytes(field, 'legacy batch offsets'))
          : undefined;
      if (encoded === undefined) {
        throw new LanceError('CORRUPT_FILE', 'Legacy batch offsets have an invalid protobuf wire type');
      }
      for (const value of encoded) batchOffsets.push(signedInt32(value));
    } else if (field.number === 3) {
      if (pageTablePosition !== undefined) {
        throw new LanceError('CORRUPT_FILE', 'Legacy page table position is repeated');
      }
      pageTablePosition = asInteger(field, 'legacy page table position');
    }
  }
  if (pageTablePosition === undefined) {
    throw new LanceError('CORRUPT_FILE', 'Legacy file metadata has no page table position');
  }
  if (batchOffsets.length === 0) batchOffsets.push(0n);
  if (batchOffsets[0] !== 0n || batchOffsets.some((offset, index) =>
    offset < 0n || (index > 0 && offset < batchOffsets[index - 1]!))) {
    throw new LanceError('CORRUPT_FILE', 'Legacy batch offsets are invalid');
  }
  return { manifestPosition, batchOffsets, pageTablePosition };
}

async function readEmbeddedSchema(
  file: RandomAccessFile,
  manifestPosition: bigint,
  metadataPosition: bigint,
  signal?: AbortSignal,
): Promise<{ readonly schema: LanceSchemaDescriptor; readonly rowCount?: bigint } | undefined> {
  if (manifestPosition === 0n) return undefined;
  if (manifestPosition + 4n > metadataPosition) {
    throw new LanceError('CORRUPT_FILE', 'Legacy schema manifest extends into file metadata');
  }
  const lengthBytes = await readExact(file, manifestPosition, 4, signal);
  const length = BigInt(new DataView(lengthBytes.buffer, lengthBytes.byteOffset, 4).getUint32(0, true));
  if (manifestPosition + 4n + length > metadataPosition) {
    throw new LanceError('CORRUPT_FILE', 'Legacy schema manifest extends into file metadata');
  }
  const bytes = await readExact(file, manifestPosition + 4n, safeLength(length, 'Legacy schema manifest'), signal);
  const firstField = readProtoFields(bytes).find((field) => field.number === 1);
  const nestedFields = firstField === undefined ? [] : readProtoFields(asBytes(firstField, 'Legacy schema field'));
  if (nestedFields.some((field) => field.number === 1 && field.wireType === 2)) {
    const descriptor = parseLanceFileDescriptor(bytes);
    return { schema: descriptor.schema, rowCount: descriptor.length };
  }
  return { schema: parseLanceSchema(bytes) };
}

function parseV1Footer(bytes: Uint8Array): V1FileVersion {
  if (bytes.byteLength !== Number(V1_FOOTER_AND_METADATA_OFFSET_SIZE)) {
    throw new LanceError('CORRUPT_FILE', 'Legacy Lance footer must contain 16 bytes with its metadata offset');
  }
  const magic = String.fromCharCode(...bytes.subarray(12, 16));
  if (magic !== V1_MAGIC) {
    throw new LanceError('CORRUPT_FILE', 'Lance footer magic is missing');
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const version = { major: view.getUint16(8, true), minor: view.getUint16(10, true) };
  if (version.major !== 0 || version.minor > V1_FILE_VERSION_MAX_MINOR) {
    throw new LanceError(
      'UNSUPPORTED_VERSION',
      `Legacy Lance file versions through 0.${V1_FILE_VERSION_MAX_MINOR} are supported; found ${version.major}.${version.minor}`,
    );
  }
  return version;
}

function safeArrayLength(count: bigint, label: string): number {
  return safeLength(count, label);
}

function isLegacyListType(logicalType: string): boolean {
  return logicalType === 'list' || logicalType === 'large_list' ||
    logicalType === 'list.struct' || logicalType === 'large_list.struct';
}

function legacyFieldKind(logicalType: string): LanceFieldDescriptor['kind'] {
  if (logicalType === 'struct') return 'parent';
  if (isLegacyListType(logicalType)) return 'repeated';
  return 'leaf';
}

function fixedSizeListItemType(logicalType: string): {
  readonly itemType: string;
  readonly dimension: number;
} | undefined {
  const match = /^fixed_size_list:(.+):(\d+)$/u.exec(logicalType);
  if (match?.[1] === undefined || match[2] === undefined) return undefined;
  const dimension = Number(match[2]);
  if (!Number.isSafeInteger(dimension) || dimension < 1) {
    throw new LanceError('CORRUPT_FILE', 'Legacy FixedSizeList dimension is invalid');
  }
  return { itemType: match[1], dimension };
}

function fixedSizeListLayout(logicalType: string): {
  readonly dimensions: readonly number[];
  readonly itemType: string;
} | undefined {
  const dimensions: number[] = [];
  let itemType = logicalType;
  for (;;) {
    const item = fixedSizeListItemType(itemType);
    if (item === undefined) break;
    dimensions.push(item.dimension);
    itemType = item.itemType;
  }
  if (dimensions.length === 0) return undefined;
  if (isVariableWidthType(itemType) || itemType === 'null') {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Legacy FixedSizeList items must have a fixed stride');
  }
  primitiveByteWidth(itemType);
  return { dimensions, itemType };
}

function decodeFixedSizeListRows(
  values: readonly LancePrimitiveValue[],
  dimensions: readonly number[],
): readonly LanceFixedSizeListValue[] {
  const itemsPerRow = dimensions.reduce((total, dimension) => total * dimension, 1);
  if (!Number.isSafeInteger(itemsPerRow) || itemsPerRow < 1 || values.length % itemsPerRow !== 0) {
    throw new LanceError('CORRUPT_FILE', 'Legacy FixedSizeList values do not match their dimensions');
  }
  const buildList = (depth: number, start: number): LanceFixedSizeListValue => {
    const dimension = dimensions[depth]!;
    if (depth === dimensions.length - 1) {
      return values.slice(start, start + dimension);
    }
    const childSize = dimensions.slice(depth + 1).reduce((total, childDimension) =>
      total * childDimension, 1);
    return Array.from({ length: dimension }, (_, index) =>
      buildList(depth + 1, start + index * childSize));
  };
  const rowCount = values.length / itemsPerRow;
  return Array.from({ length: rowCount }, (_, row) => buildList(0, row * itemsPerRow));
}

function expectedEncoding(field: LanceFieldDescriptor): number | undefined {
  if (field.logicalType === 'null') return 0;
  if (/^dict:.+:(?:int8|int16|int32|int64|uint8|uint16|uint32|uint64):(?:true|false)$/u.test(field.logicalType)) {
    return 3;
  }
  if (isVariableWidthType(field.logicalType)) return 2;
  if (fixedSizeListLayout(field.logicalType) !== undefined) return 1;
  try {
    primitiveByteWidth(field.logicalType);
    return 1;
  } catch (error) {
    if (error instanceof LanceError && error.lanceCode === 'UNSUPPORTED_FEATURE') return undefined;
    throw error;
  }
}

function assertFieldEncoding(field: LanceFieldDescriptor): void {
  if (field.legacyEncoding !== undefined && ![0, 1, 2, 3, 4].includes(field.legacyEncoding)) {
    throw new LanceError('UNSUPPORTED_FEATURE', `Legacy field encoding ${field.legacyEncoding} is not supported`);
  }
  const expected = expectedEncoding(field);
  if (expected === undefined) {
    throw new LanceError('UNSUPPORTED_FEATURE', `Legacy field type ${field.logicalType} is not supported`);
  }
  if (field.legacyEncoding !== undefined && field.legacyEncoding !== 0 &&
      field.legacyEncoding !== expected) {
    if (field.legacyEncoding === 4) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Legacy run-length encoded fields are not supported');
    }
    throw new LanceError('CORRUPT_FILE', 'Legacy field encoding does not match its logical type');
  }
}

function dictionaryTypes(logicalType: string): { valueType: string; indexType: string } {
  const match = /^dict:(.+):(int8|int16|int32|int64|uint8|uint16|uint32|uint64):(?:true|false)$/u.exec(logicalType);
  if (match?.[1] === undefined || match[2] === undefined) {
    throw new LanceError('UNSUPPORTED_FEATURE', `Legacy dictionary type ${logicalType} is not supported`);
  }
  return { valueType: match[1], indexType: match[2] };
}

function pageDataLength(count: bigint, logicalType: string): bigint {
  if (logicalType === 'bool') return (count + 7n) / 8n;
  return count * BigInt(primitiveByteWidth(logicalType));
}

export class LanceV1FileReader {
  readonly version: V1FileVersion;
  readonly numRows: bigint;
  readonly schemaFields: readonly LanceFieldDescriptor[];
  private readonly batchOffsets: readonly bigint[];
  private readonly pages: ReadonlyMap<number, readonly V1PageInfo[]>;
  private readonly fields: ReadonlyMap<number, LanceFieldDescriptor>;
  private readonly fileFieldIds: ReadonlySet<number>;
  private readonly signal: AbortSignal | undefined;
  private readonly dictionaryValues = new Map<number, readonly LancePrimitiveValue[]>();

  private constructor(
    private readonly file: RandomAccessFile,
    version: V1FileVersion,
    metadata: V1FileMetadata,
    pages: ReadonlyMap<number, readonly V1PageInfo[]>,
    schemaFields: readonly LanceFieldDescriptor[],
    fileFieldIds: readonly number[],
    private readonly pageTablePosition: bigint,
    private readonly dictionaryEndPosition: bigint,
    signal?: AbortSignal,
  ) {
    this.version = version;
    this.batchOffsets = metadata.batchOffsets;
    this.numRows = metadata.batchOffsets.at(-1) ?? 0n;
    this.schemaFields = schemaFields;
    this.pages = pages;
    this.fields = new Map(schemaFields.map((field) => [field.id, field]));
    this.fileFieldIds = new Set(fileFieldIds);
    this.signal = signal;
  }

  get numBatches(): number {
    return this.batchOffsets.length - 1;
  }

  get batchRowCounts(): readonly bigint[] {
    return this.batchOffsets.slice(1).map((offset, index) => offset - this.batchOffsets[index]!);
  }

  fieldValueCount(fieldId: number): bigint {
    const fieldPages = this.pages.get(fieldId);
    if (fieldPages === undefined || !this.fileFieldIds.has(fieldId)) {
      throw new LanceError('CORRUPT_FILE', `Legacy page table has no entry for field ${fieldId}`);
    }
    return fieldPages.reduce((count, page) => count + page.length, 0n);
  }

  listRowCount(fieldId: number): bigint {
    let rows = 0n;
    for (let batchIndex = 0; batchIndex < this.numBatches; batchIndex += 1) {
      rows += this.listPageRowCount(fieldId, batchIndex);
    }
    return rows;
  }

  listPageRowCount(fieldId: number, batchIndex: number): bigint {
    const field = this.fields.get(fieldId);
    if (field === undefined || field.kind !== 'repeated' ||
        !isLegacyListType(field.logicalType)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Legacy List pages require List or LargeList fields');
    }
    if (!this.fileFieldIds.has(fieldId)) {
      throw new LanceError('CORRUPT_FILE', `Legacy file does not contain List field ${fieldId}`);
    }
    const page = this.pages.get(fieldId)?.[batchIndex];
    if (page === undefined || page.length < 1n) {
      throw new LanceError('CORRUPT_FILE', 'Legacy List page has no starting offset');
    }
    return page.length - 1n;
  }

  static async open(
    file: RandomAccessFile,
    schemaFields: readonly LanceFieldDescriptor[],
    fileFieldIds: readonly number[],
    options: OpenV1FileOptions = {},
  ): Promise<LanceV1FileReader> {
    if (file.size < V1_FOOTER_AND_METADATA_OFFSET_SIZE) {
      throw new LanceError('CORRUPT_FILE', 'Legacy Lance file is too short to contain its footer');
    }
    const footerBytes = await readExact(
      file,
      file.size - V1_FOOTER_AND_METADATA_OFFSET_SIZE,
      Number(V1_FOOTER_AND_METADATA_OFFSET_SIZE),
      options.signal,
    );
    const version = parseV1Footer(footerBytes);
    const footerView = new DataView(footerBytes.buffer, footerBytes.byteOffset, footerBytes.byteLength);
    const metadataPosition = footerView.getBigUint64(0, true);
    const footerPosition = file.size - V1_FOOTER_SIZE;
    if (metadataPosition + 4n > footerPosition) {
      throw new LanceError('CORRUPT_FILE', 'Legacy metadata offset extends into its footer');
    }
    const lengthBytes = await readExact(file, metadataPosition, 4, options.signal);
    const metadataLength = BigInt(new DataView(lengthBytes.buffer, lengthBytes.byteOffset, 4).getUint32(0, true));
    const metadataEnd = metadataPosition + 4n + metadataLength;
    if (metadataEnd > footerPosition) {
      throw new LanceError('CORRUPT_FILE', 'Legacy metadata extends past its footer');
    }
    const metadataBytes = await readExact(
      file,
      metadataPosition + 4n,
      safeLength(metadataLength, 'Legacy metadata'),
      options.signal,
    );
    const metadata = parseMetadata(metadataBytes);
    if (metadata.pageTablePosition > metadataPosition) {
      throw new LanceError('CORRUPT_FILE', 'Legacy page table position extends into metadata');
    }

    const fieldIds = [...fileFieldIds];
    if (new Set(fieldIds).size !== fieldIds.length ||
        fieldIds.some((fieldId) => !Number.isInteger(fieldId) || fieldId < 0 || fieldId > 0x7fff_ffff)) {
      throw new LanceError('CORRUPT_FILE', 'Legacy file field ids are invalid');
    }
    if (fieldIds.length === 0) {
      throw new LanceError('CORRUPT_FILE', 'Legacy file has no mapped fields');
    }
    let minFieldId = fieldIds[0]!;
    let maxFieldId = fieldIds[0]!;
    for (const fieldId of fieldIds.slice(1)) {
      minFieldId = Math.min(minFieldId, fieldId);
      maxFieldId = Math.max(maxFieldId, fieldId);
    }
    const numFieldSlots = BigInt(maxFieldId - minFieldId + 1);
    const numBatches = BigInt(metadata.batchOffsets.length - 1);
    const pageTableByteLength = numFieldSlots * numBatches * 16n;
    if (metadata.pageTablePosition + pageTableByteLength > metadataPosition) {
      throw new LanceError('CORRUPT_FILE', 'Legacy page table extends into metadata');
    }
    const pageTableBytes = await readExact(
      file,
      metadata.pageTablePosition,
      safeLength(pageTableByteLength, 'Legacy page table'),
      options.signal,
    );
    const pageView = new DataView(pageTableBytes.buffer, pageTableBytes.byteOffset, pageTableBytes.byteLength);
    const pages = new Map<number, V1PageInfo[]>();
    for (let fieldIndex = 0; fieldIndex < maxFieldId - minFieldId + 1; fieldIndex += 1) {
      const fieldId = minFieldId + fieldIndex;
      const fieldPages: V1PageInfo[] = [];
      for (let batchIndex = 0; batchIndex < metadata.batchOffsets.length - 1; batchIndex += 1) {
        const entryIndex = (fieldIndex * (metadata.batchOffsets.length - 1) + batchIndex) * 16;
        const position = pageView.getBigInt64(entryIndex, true);
        const length = pageView.getBigInt64(entryIndex + 8, true);
        if (position < 0n || length < 0n) {
          throw new LanceError('CORRUPT_FILE', 'Legacy page table contains a negative page range');
        }
        fieldPages.push({ position, length });
      }
      pages.set(fieldId, fieldPages);
    }
    let effectiveSchemaFields = schemaFields;
    if (schemaFields.some((field) => fieldIds.includes(field.id) && field.logicalType.startsWith('dict:'))) {
      const embedded = await readEmbeddedSchema(file, metadata.manifestPosition, metadataPosition, options.signal);
      if (embedded !== undefined) {
        const embeddedFields = new Map(embedded.schema.fields.map((field) => [field.id, field]));
        effectiveSchemaFields = schemaFields.map((field) => {
          if (!field.logicalType.startsWith('dict:') || !fieldIds.includes(field.id)) return field;
          const stored = embeddedFields.get(field.id);
          if (stored === undefined || stored.logicalType !== field.logicalType || stored.legacyDictionary === undefined) {
            throw new LanceError('CORRUPT_FILE', 'Legacy file dictionary does not match its schema');
          }
          return { ...field, legacyDictionary: stored.legacyDictionary };
        });
      }
    }
    return new LanceV1FileReader(
      file,
      version,
      metadata,
      pages,
      effectiveSchemaFields,
      fieldIds,
      metadata.pageTablePosition,
      metadata.manifestPosition === 0n ? metadataPosition : metadata.manifestPosition,
      options.signal,
    );
  }

  static async openFromFile(
    file: RandomAccessFile,
    options: OpenLanceV1FileOptions = {},
  ): Promise<LanceV1FileReader | undefined> {
    if ((options.schemaFields === undefined) !== (options.fileFieldIds === undefined)) {
      throw new LanceError(
        'INVALID_ARGUMENT',
        'Legacy external schemas require both schemaFields and fileFieldIds',
      );
    }
    if (options.resolveExternalSchema !== undefined &&
      typeof options.resolveExternalSchema !== 'function') {
      throw new LanceError('INVALID_ARGUMENT', 'The legacy schema resolver must be a function');
    }
    if (options.resolveExternalSchema !== undefined && options.schemaFields !== undefined) {
      throw new LanceError(
        'INVALID_ARGUMENT',
        'Choose either an external schema resolver or fixed schema fields',
      );
    }
    if (file.size < V1_FOOTER_AND_METADATA_OFFSET_SIZE) return undefined;
    const footerBytes = await readExact(
      file,
      file.size - V1_FOOTER_AND_METADATA_OFFSET_SIZE,
      Number(V1_FOOTER_AND_METADATA_OFFSET_SIZE),
      options.signal,
    );
    if (String.fromCharCode(...footerBytes.subarray(12, 16)) !== V1_MAGIC) return undefined;
    const footerView = new DataView(footerBytes.buffer, footerBytes.byteOffset, footerBytes.byteLength);
    if (footerView.getUint16(8, true) !== 0) return undefined;
    // The 0.3 footer identifies the Lance 2.0 column format.
    if (footerView.getUint16(10, true) === 3) return undefined;
    parseV1Footer(footerBytes);

    const metadataPosition = footerView.getBigUint64(0, true);
    const footerPosition = file.size - V1_FOOTER_SIZE;
    if (metadataPosition + 4n > footerPosition) {
      throw new LanceError('CORRUPT_FILE', 'Legacy metadata offset extends into its footer');
    }
    const metadataLengthBytes = await readExact(file, metadataPosition, 4, options.signal);
    const metadataLength = BigInt(new DataView(
      metadataLengthBytes.buffer,
      metadataLengthBytes.byteOffset,
      metadataLengthBytes.byteLength,
    ).getUint32(0, true));
    const metadataEnd = metadataPosition + 4n + metadataLength;
    if (metadataEnd > footerPosition) {
      throw new LanceError('CORRUPT_FILE', 'Legacy metadata extends past its footer');
    }
    const metadata = parseMetadata(await readExact(
      file,
      metadataPosition + 4n,
      safeLength(metadataLength, 'Legacy metadata'),
      options.signal,
    ));
    const embedded = await readEmbeddedSchema(file, metadata.manifestPosition, metadataPosition, options.signal);
    const embeddedSchema = embedded?.schema;
    const descriptorRowCount = embedded?.rowCount;
    const externalSchema = embeddedSchema === undefined
      ? options.schemaFields !== undefined && options.fileFieldIds !== undefined
        ? { schemaFields: options.schemaFields, fileFieldIds: options.fileFieldIds }
        : await options.resolveExternalSchema?.(file)
      : undefined;
    const sourceSchemaFields = embeddedSchema?.fields ?? externalSchema?.schemaFields;
    const fileFieldIds = embeddedSchema?.fields.map((field) => field.id) ?? externalSchema?.fileFieldIds;
    if (sourceSchemaFields === undefined || fileFieldIds === undefined) {
      throw new LanceError(
        'UNSUPPORTED_FEATURE',
        'Legacy Lance files with an external schema require schemaFields/fileFieldIds or a schema resolver',
      );
    }
    if (sourceSchemaFields.length === 0) {
      throw new LanceError('CORRUPT_FILE', 'Legacy file schema has no fields');
    }
    const schemaFields = sourceSchemaFields.map((field) => ({
      ...field,
      kind: legacyFieldKind(field.logicalType),
    }));
    const reader = await LanceV1FileReader.open(
      file,
      schemaFields,
      fileFieldIds,
      options,
    );
    if (descriptorRowCount !== undefined && reader.numRows !== descriptorRowCount) {
      throw new LanceError('CORRUPT_FILE', 'Legacy file row count does not match its schema manifest');
    }
    return reader;
  }

  async *streamPrimitiveColumn(
    fieldId: number,
    options: { readonly allowRepeatedAncestors?: boolean } = {},
  ): AsyncIterable<LancePrimitiveValue> {
    const field = this.fields.get(fieldId);
    if (field === undefined || field.kind !== 'leaf') {
      throw new LanceError('INVALID_ARGUMENT', `Legacy schema has no primitive leaf field ${fieldId}`);
    }
    if (fixedSizeListLayout(field.logicalType) !== undefined) {
      throw new LanceError('INVALID_ARGUMENT', `Legacy field ${fieldId} is a FixedSizeList, not a primitive`);
    }
    let parentId = field.parentId;
    while (parentId !== -1) {
      const parent = this.fields.get(parentId);
      if (parent === undefined) {
        throw new LanceError('CORRUPT_FILE', 'Legacy primitive field references a missing parent');
      }
      if (parent.kind === 'repeated') {
        if (options.allowRepeatedAncestors !== true) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'Legacy nested primitive fields require a repeated-field scan');
        }
      } else if (parent.kind !== 'parent' || parent.logicalType !== 'struct') {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Legacy primitive fields require List or Struct ancestors');
      }
      parentId = parent.parentId;
    }
    if (!this.fileFieldIds.has(fieldId)) {
      throw new LanceError('CORRUPT_FILE', `Legacy file does not contain field ${fieldId}`);
    }
    assertFieldEncoding(field);
    const fieldPages = this.pages.get(fieldId);
    if (fieldPages === undefined) {
      throw new LanceError('CORRUPT_FILE', `Legacy page table has no entry for field ${fieldId}`);
    }
    for (let batchIndex = 0; batchIndex < this.batchOffsets.length - 1; batchIndex += 1) {
      this.signal?.throwIfAborted();
      const rowCount = this.batchOffsets[batchIndex + 1]! - this.batchOffsets[batchIndex]!;
      const page = fieldPages[batchIndex];
      if (page === undefined ||
          (options.allowRepeatedAncestors !== true && page.length !== rowCount)) {
        throw new LanceError('CORRUPT_FILE', 'Legacy scalar page length does not match its record batch');
      }
      const values = await this.decodeFieldPage(field, page);
      if (BigInt(values.length) !== page.length) {
        throw new LanceError('CORRUPT_FILE', 'Legacy scalar page decoded to the wrong value count');
      }
      yield* values;
    }
  }

  async *streamFixedSizeListColumn(
    fieldId: number,
    options: { readonly allowRepeatedAncestors?: boolean } = {},
  ): AsyncIterable<LanceFixedSizeListValue> {
    const field = this.fields.get(fieldId);
    if (field === undefined || field.kind !== 'leaf') {
      throw new LanceError('INVALID_ARGUMENT', `Legacy schema has no FixedSizeList leaf field ${fieldId}`);
    }
    const layout = fixedSizeListLayout(field.logicalType);
    if (layout === undefined) {
      throw new LanceError('INVALID_ARGUMENT', `Legacy field ${fieldId} is not a FixedSizeList`);
    }
    let itemsPerRow = 1n;
    for (const dimension of layout.dimensions) itemsPerRow *= BigInt(dimension);
    if (itemsPerRow > BigInt(Number.MAX_SAFE_INTEGER)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Legacy FixedSizeList dimensions exceed the runtime limit');
    }
    let parentId = field.parentId;
    while (parentId !== -1) {
      const parent = this.fields.get(parentId);
      if (parent === undefined) {
        throw new LanceError('CORRUPT_FILE', 'Legacy FixedSizeList field references a missing parent');
      }
      if (parent.kind === 'repeated') {
        if (options.allowRepeatedAncestors !== true) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'Legacy nested FixedSizeList fields require a repeated-field scan');
        }
      } else if (parent.kind !== 'parent' || parent.logicalType !== 'struct') {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Legacy FixedSizeList fields require List or Struct ancestors');
      }
      parentId = parent.parentId;
    }
    if (!this.fileFieldIds.has(fieldId)) {
      throw new LanceError('CORRUPT_FILE', `Legacy file does not contain field ${fieldId}`);
    }
    assertFieldEncoding(field);
    const fieldPages = this.pages.get(fieldId);
    if (fieldPages === undefined) {
      throw new LanceError('CORRUPT_FILE', `Legacy page table has no entry for field ${fieldId}`);
    }
    for (let batchIndex = 0; batchIndex < this.batchOffsets.length - 1; batchIndex += 1) {
      this.signal?.throwIfAborted();
      const rowCount = this.batchOffsets[batchIndex + 1]! - this.batchOffsets[batchIndex]!;
      const page = fieldPages[batchIndex];
      if (page === undefined ||
          (options.allowRepeatedAncestors !== true && page.length !== rowCount)) {
        throw new LanceError('CORRUPT_FILE', 'Legacy FixedSizeList page length does not match its record batch');
      }
      const itemCount = page.length * itemsPerRow;
      const flatValues = await this.readFixedValues(page.position, itemCount, layout.itemType);
      const values = decodeFixedSizeListRows(flatValues, layout.dimensions);
      if (BigInt(values.length) !== page.length) {
        throw new LanceError('CORRUPT_FILE', 'Legacy FixedSizeList page decoded to the wrong row count');
      }
      yield* values;
    }
  }

  async readListPageRanges(
    fieldId: number,
    batchIndex: number,
    expectedRows?: bigint,
  ): Promise<LanceLegacyListPageRanges> {
    const field = this.fields.get(fieldId);
    if (field === undefined || field.kind !== 'repeated' ||
        !isLegacyListType(field.logicalType)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Legacy List pages require List or LargeList fields');
    }
    if (field.legacyEncoding === 4) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Legacy run-length encoded List offsets are not supported');
    }
    if (field.legacyEncoding !== undefined && field.legacyEncoding !== 0 && field.legacyEncoding !== 1) {
      throw new LanceError('CORRUPT_FILE', 'Legacy List offsets are not plain encoded');
    }
    if (!this.fileFieldIds.has(fieldId)) {
      throw new LanceError('CORRUPT_FILE', `Legacy file does not contain List field ${fieldId}`);
    }
    const page = this.pages.get(fieldId)?.[batchIndex];
    if (page === undefined || page.length < 1n) {
      throw new LanceError('CORRUPT_FILE', 'Legacy List page has no starting offset');
    }
    const numRows = page.length - 1n;
    if (expectedRows !== undefined && numRows !== expectedRows) {
      throw new LanceError('CORRUPT_FILE', 'Legacy List offsets do not match their record batch');
    }
    const offsetType = field.logicalType === 'large_list' || field.logicalType === 'large_list.struct'
      ? 'int64'
      : 'int32';
    const decoded = await this.readFixedValues(page.position, page.length, offsetType);
    const offsets = decoded.map((value) => BigInt(value as number | bigint));
    if (offsets[0] !== 0n || offsets.some((offset, index) =>
      offset < 0n || (index > 0 && offset < offsets[index - 1]!))) {
      throw new LanceError('CORRUPT_FILE', 'Legacy List offsets are invalid');
    }
    const rows: LanceLegacyListRowRange[] = [];
    for (let index = 0; index < offsets.length - 1; index += 1) {
      rows.push({ start: offsets[index]!, end: offsets[index + 1]!, isNull: false });
    }
    return { numRows, numItems: offsets.at(-1) ?? 0n, rows };
  }

  private async decodeFieldPage(
    field: LanceFieldDescriptor,
    page: V1PageInfo,
  ): Promise<readonly LancePrimitiveValue[]> {
    const count = safeArrayLength(page.length, 'Legacy scalar page');
    if (field.logicalType === 'null') return Array.from({ length: count }, () => null);
    if (count === 0) return [];
    const dictionary = /^dict:/u.test(field.logicalType);
    if (dictionary) return this.decodeDictionaryPage(field, page, count);
    if (isVariableWidthType(field.logicalType)) {
      return this.readVariableValues(page.position, page.length, field.logicalType, field.nullable);
    }
    return this.readFixedValues(page.position, page.length, field.logicalType);
  }

  private async readFixedValues(
    position: bigint,
    rowCount: bigint,
    logicalType: string,
    endPosition = this.pageTablePosition,
  ): Promise<readonly LancePrimitiveValue[]> {
    const count = safeArrayLength(rowCount, 'Legacy fixed-width page');
    const byteLength = pageDataLength(rowCount, logicalType);
    if (position + byteLength > endPosition) {
      throw new LanceError('CORRUPT_FILE', 'Legacy fixed-width values extend into the page table');
    }
    const bytes = await readExact(
      this.file,
      position,
      safeLength(byteLength, 'Legacy fixed-width page'),
      this.signal,
    );
    if (logicalType === 'bool') {
      return Array.from({ length: count }, (_, index) =>
        ((bytes[index >> 3]! >> (index & 7)) & 1) !== 0);
    }
    const width = primitiveByteWidth(logicalType);
    return Array.from({ length: count }, (_, index) => decodeScalar(bytes, index * width, logicalType));
  }

  private async readVariableValues(
    position: bigint,
    rowCount: bigint,
    logicalType: string,
    nullable: boolean,
    endPosition = this.pageTablePosition,
  ): Promise<readonly LancePrimitiveValue[]> {
    const count = safeArrayLength(rowCount, 'Legacy variable-width page');
    const offsetCount = rowCount + 1n;
    const offsetBytesLength = offsetCount * 8n;
    if (position + offsetBytesLength > endPosition) {
      throw new LanceError('CORRUPT_FILE', 'Legacy variable-width offsets extend into the page table');
    }
    const offsetBytes = await readExact(
      this.file,
      position,
      safeLength(offsetBytesLength, 'Legacy variable-width offsets'),
      this.signal,
    );
    const offsetView = new DataView(offsetBytes.buffer, offsetBytes.byteOffset, offsetBytes.byteLength);
    const offsets: bigint[] = [];
    for (let index = 0; index <= count; index += 1) {
      const offset = offsetView.getBigInt64(index * 8, true);
      if (offset < 0n || (index > 0 && offset < offsets[index - 1]!)) {
        throw new LanceError('CORRUPT_FILE', 'Legacy variable-width offsets are invalid');
      }
      offsets.push(offset);
    }
    const valuesStart = offsets[0] ?? 0n;
    const valuesEnd = offsets.at(-1) ?? valuesStart;
    if (valuesEnd > position) {
      throw new LanceError('CORRUPT_FILE', 'Legacy variable-width values overlap their offset table');
    }
    if (valuesEnd > endPosition) {
      throw new LanceError('CORRUPT_FILE', 'Legacy variable-width values extend into the page table');
    }
    const data = await readExact(
      this.file,
      valuesStart,
      safeLength(valuesEnd - valuesStart, 'Legacy variable-width values'),
      this.signal,
    );
    const isText = logicalType === 'string' || logicalType === 'large_string';
    const decoder = isText ? new TextDecoder('utf-8', { fatal: true, ignoreBOM: true }) : undefined;
    const values: LancePrimitiveValue[] = [];
    for (let index = 0; index < count; index += 1) {
      const start = offsets[index]!;
      const end = offsets[index + 1]!;
      if (nullable && start === end) {
        values.push(null);
        continue;
      }
      const startIndex = safeLength(start - valuesStart, 'Legacy variable-width value offset');
      const endIndex = safeLength(end - valuesStart, 'Legacy variable-width value offset');
      const valueBytes = data.subarray(startIndex, endIndex);
      if (decoder !== undefined) {
        try {
          values.push(decoder.decode(valueBytes));
        } catch {
          throw new LanceError('CORRUPT_FILE', 'Legacy string value contains invalid UTF-8');
        }
      } else {
        values.push(valueBytes.slice());
      }
    }
    return values;
  }

  private async decodeDictionaryPage(
    field: LanceFieldDescriptor,
    page: V1PageInfo,
    count: number,
  ): Promise<readonly LancePrimitiveValue[]> {
    let values = this.dictionaryValues.get(field.id);
    if (values === undefined) {
      const dictionary = field.legacyDictionary;
      if (dictionary === undefined || dictionary.offset < 0n || dictionary.length < 0n) {
        throw new LanceError('CORRUPT_FILE', 'Legacy dictionary field has invalid dictionary metadata');
      }
      const { valueType } = dictionaryTypes(field.logicalType);
      if (isVariableWidthType(valueType)) {
        values = await this.readVariableValues(dictionary.offset, dictionary.length, valueType, true, this.dictionaryEndPosition);
      } else {
        values = await this.readFixedValues(dictionary.offset, dictionary.length, valueType, this.dictionaryEndPosition);
      }
      this.dictionaryValues.set(field.id, values);
    }
    const { indexType } = dictionaryTypes(field.logicalType);
    const keys = await this.readFixedValues(page.position, page.length, indexType);
    if (keys.length !== count) {
      throw new LanceError('CORRUPT_FILE', 'Legacy dictionary index page has the wrong length');
    }
    return keys.map((key) => {
      if (typeof key !== 'number' && typeof key !== 'bigint') {
        throw new LanceError('CORRUPT_FILE', 'Legacy dictionary index is not an integer');
      }
      const index = BigInt(key);
      if (index < 0n || index >= BigInt(values!.length)) {
        throw new LanceError('CORRUPT_FILE', 'Legacy dictionary index is out of range');
      }
      return values![Number(index)]!;
    });
  }
}

export async function openLanceV1File(
  input: LanceFileInput,
  options: OpenLanceV1FileOptions = {},
): Promise<LanceV1FileReader> {
  const reader = await LanceV1FileReader.openFromFile(asRandomAccessFile(input), options);
  if (reader === undefined) {
    throw new LanceError('UNSUPPORTED_VERSION', 'The input is not a legacy Lance 0.x file');
  }
  return reader;
}
