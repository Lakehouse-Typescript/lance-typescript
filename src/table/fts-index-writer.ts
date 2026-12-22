import { LanceError } from '../errors.js';
import type { LanceFieldDescriptor, LanceSchemaDescriptor } from '../file/descriptor.js';
import { writePrimitiveLanceFile } from '../file/primitive-writer.js';
import { writeLanceRoaringDeletionVector } from './deletion-vector.js';
import type { LanceFtsBaseTokenizer, LanceFtsTokenizerOptions } from './fts-tokenizer.js';
import { resolveLanceFtsTokenizerOptions, tokenizeLanceBaseText } from './fts-tokenizer.js';
import { encodeLanceFtsPostingList, type LanceFtsPostingFormatVersion } from './fts-postings.js';
import {
  concatBytes,
  encodeProtoBytes,
  encodeProtoInt32,
  encodeProtoString,
  encodeProtoUint,
} from '../protobuf/writer.js';

export interface LanceFtsIndexDocument {
  readonly rowId: bigint;
  readonly text: string | null;
}

export interface BuildLanceFtsIndexSegmentInput {
  readonly uuid: Uint8Array;
  readonly name: string;
  readonly field: LanceFieldDescriptor;
  readonly datasetVersion: bigint;
  readonly fragmentBitmap: Uint8Array;
  readonly documents: readonly LanceFtsIndexDocument[];
  readonly targetPartitionBytes?: number;
  readonly tokenizer: LanceFtsTokenizerOptions & { readonly baseTokenizer: LanceFtsBaseTokenizer };
  readonly withPosition?: boolean;
}

export interface LanceFtsIndexSegment {
  readonly files: readonly { readonly path: string; readonly contents: Uint8Array }[];
  readonly metadata: Uint8Array;
}

export const DEFAULT_LANCE_FTS_TARGET_PARTITION_BYTES = 256 * 1024 * 1024;

const MAX_FLOAT32 = 3.402823466e38;
const ENCODER = new TextEncoder();

function metadataField(
  id: number,
  name: string,
  logicalType: string,
  kind: LanceFieldDescriptor['kind'] = 'leaf',
): LanceFieldDescriptor {
  return { id, parentId: -1, name, logicalType, nullable: false, kind, metadata: new Map() };
}

function schemaMetadata(values: Readonly<Record<string, string>>): ReadonlyMap<string, Uint8Array> {
  return new Map(Object.entries(values).map(([key, value]) => [key, ENCODER.encode(value)]));
}

function compareUtf8(left: string, right: string): number {
  const leftBytes = ENCODER.encode(left);
  const rightBytes = ENCODER.encode(right);
  const length = Math.min(leftBytes.byteLength, rightBytes.byteLength);
  for (let index = 0; index < length; index += 1) {
    if (leftBytes[index] !== rightBytes[index]) return leftBytes[index]! < rightBytes[index]! ? -1 : 1;
  }
  return leftBytes.byteLength === rightBytes.byteLength
    ? 0
    : leftBytes.byteLength < rightBytes.byteLength ? -1 : 1;
}

function encodeIndexFile(path: string, size: number): Uint8Array {
  return concatBytes([
    encodeProtoString(1, path),
    encodeProtoUint(2, BigInt(size)),
    encodeProtoUint(3, 0n),
  ]);
}

function encodeIndexDetails(
  tokenizer: BuildLanceFtsIndexSegmentInput['tokenizer'],
  withPosition: boolean,
  formatVersion: LanceFtsPostingFormatVersion,
  blockSize: number,
): Uint8Array {
  const codeConfig = tokenizer.baseTokenizer === 'code'
    ? concatBytes([
      encodeProtoUint(1, tokenizer.splitIdentifiers === true ? 1n : 0n),
      encodeProtoUint(2, tokenizer.splitOnNumerics === false ? 0n : 1n),
      encodeProtoUint(3, tokenizer.preserveOriginal === false ? 0n : 1n),
      encodeProtoUint(4, tokenizer.indexOperators === true ? 1n : 0n),
    ])
    : undefined;
  const fields = [
    encodeProtoString(1, tokenizer.baseTokenizer),
    encodeProtoString(2, JSON.stringify(tokenizer.language ?? 'English')),
    ...(withPosition ? [encodeProtoUint(3, 1n)] : []),
    ...(tokenizer.maxTokenLength === null || tokenizer.maxTokenLength === undefined
      ? []
      : [encodeProtoUint(4, BigInt(tokenizer.maxTokenLength))]),
    ...((tokenizer.lowerCase ?? true) ? [encodeProtoUint(5, 1n)] : []),
    ...((tokenizer.stem ?? (tokenizer.baseTokenizer !== 'code' && tokenizer.baseTokenizer !== 'ngram'))
      ? [encodeProtoUint(6, 1n)] : []),
    ...((tokenizer.removeStopWords ?? (tokenizer.baseTokenizer !== 'code' && tokenizer.baseTokenizer !== 'ngram'))
      ? [encodeProtoUint(7, 1n)] : []),
    ...((tokenizer.asciiFolding ?? true) ? [encodeProtoUint(8, 1n)] : []),
    ...(tokenizer.baseTokenizer === 'ngram'
      ? [
        encodeProtoUint(9, BigInt(tokenizer.minNgramLength ?? 3)),
        encodeProtoUint(10, BigInt(tokenizer.maxNgramLength ?? 3)),
        ...(tokenizer.prefixOnly === true ? [encodeProtoUint(11, 1n)] : []),
      ]
      : []),
    encodeProtoUint(12, BigInt(blockSize)),
    ...(codeConfig === undefined ? [] : [encodeProtoBytes(13, codeConfig)]),
    encodeProtoUint(15, BigInt(formatVersion)),
  ];
  return concatBytes([
    encodeProtoString(1, '/lance.table.InvertedIndexDetails'),
    encodeProtoBytes(2, concatBytes(fields)),
  ]);
}

function encodeManifestIndexMetadata(input: {
  readonly uuid: Uint8Array;
  readonly fieldId: number;
  readonly name: string;
  readonly datasetVersion: bigint;
  readonly fragmentBitmap: Uint8Array;
  readonly files: readonly { readonly path: string; readonly size: number }[];
  readonly tokenizer: BuildLanceFtsIndexSegmentInput['tokenizer'];
  readonly withPosition: boolean;
  readonly formatVersion: LanceFtsPostingFormatVersion;
  readonly blockSize: number;
}): Uint8Array {
  return concatBytes([
    encodeProtoBytes(1, encodeProtoBytes(1, input.uuid)),
    encodeProtoInt32(2, input.fieldId),
    encodeProtoString(3, input.name),
    encodeProtoUint(4, input.datasetVersion),
    encodeProtoBytes(5, input.fragmentBitmap),
    encodeProtoBytes(6, encodeIndexDetails(
      input.tokenizer,
      input.withPosition,
      input.formatVersion,
      input.blockSize,
    )),
    encodeProtoUint(7, input.formatVersion === 3 ? 3n : 0n),
    encodeProtoUint(8, BigInt(Date.now())),
    ...input.files.map((file) => encodeProtoBytes(10, encodeIndexFile(file.path, file.size))),
  ]);
}

function ftsParams(
  tokenizer: BuildLanceFtsIndexSegmentInput['tokenizer'],
  withPosition: boolean,
  blockSize: number,
): string {
  return JSON.stringify({
    lance_tokenizer: 'text',
    base_tokenizer: tokenizer.baseTokenizer,
    language: tokenizer.language ?? 'English',
    with_position: withPosition,
    max_token_length: tokenizer.maxTokenLength === undefined ? 40 : tokenizer.maxTokenLength,
    lower_case: tokenizer.lowerCase ?? true,
    stem: tokenizer.stem ?? (tokenizer.baseTokenizer !== 'code' && tokenizer.baseTokenizer !== 'ngram'),
    remove_stop_words: tokenizer.removeStopWords ??
      (tokenizer.baseTokenizer !== 'code' && tokenizer.baseTokenizer !== 'ngram'),
    ...(tokenizer.customStopWords === undefined ? {} : { custom_stop_words: tokenizer.customStopWords }),
    ascii_folding: tokenizer.asciiFolding ?? true,
    min_ngram_length: tokenizer.minNgramLength ?? 3,
    max_ngram_length: tokenizer.maxNgramLength ?? 3,
    prefix_only: tokenizer.prefixOnly ?? false,
    ...(tokenizer.baseTokenizer === 'code' ? {
      split_identifiers: tokenizer.splitIdentifiers ?? false,
      split_on_numerics: tokenizer.splitOnNumerics ?? true,
      preserve_original: tokenizer.preserveOriginal ?? true,
      index_operators: tokenizer.indexOperators ?? false,
    } : {}),
    block_size: blockSize,
  });
}

function buildSinglePartitionLanceFtsIndexSegment(
  input: BuildLanceFtsIndexSegmentInput,
): LanceFtsIndexSegment {
  if (input.uuid.byteLength !== 16) {
    throw new LanceError('INVALID_ARGUMENT', 'FTS index UUID must contain 16 bytes');
  }
  if (input.documents.length > 0xffff_ffff) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'FTS partitions cannot contain more than uint32 documents');
  }
  if (input.withPosition !== undefined && typeof input.withPosition !== 'boolean') {
    throw new LanceError('INVALID_ARGUMENT', 'FTS withPosition must be a boolean');
  }
  const tokenizer = resolveLanceFtsTokenizerOptions(input.tokenizer);
  tokenizeLanceBaseText('', tokenizer);
  const withPosition = input.withPosition ?? false;
  const formatVersion: LanceFtsPostingFormatVersion = tokenizer.baseTokenizer === 'code' ? 3 : 2;
  const postingBlockSize = 128;

  const allDocuments = input.documents.map((document) => {
    if (document.rowId < 0n || document.rowId > 0xffff_ffff_ffff_ffffn) {
      throw new LanceError('CORRUPT_FILE', 'FTS document row IDs must fit in uint64');
    }
    if (document.text !== null && typeof document.text !== 'string') {
      throw new LanceError('CORRUPT_FILE', 'FTS text field scan returned a non-string value');
    }
    const tokens = document.text === null ? [] : tokenizeLanceBaseText(document.text, tokenizer);
    if (tokens.length > 0xffff_ffff) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'An FTS document contains more than uint32 tokens');
    }
    return { rowId: document.rowId, tokens };
  }).sort((left, right) => left.rowId < right.rowId ? -1 : left.rowId > right.rowId ? 1 : 0);
  for (let index = 1; index < allDocuments.length; index += 1) {
    if (allDocuments[index - 1]!.rowId === allDocuments[index]!.rowId) {
      throw new LanceError('CORRUPT_FILE', 'FTS document row IDs must be unique');
    }
  }
  const documents = allDocuments.filter((document) => document.tokens.length > 0);

  let totalTokens = 0n;
  const tokenPostings = new Map<string, {
    readonly documentIds: number[];
    readonly frequencies: number[];
    readonly positions: number[][];
  }>();
  for (let documentIndex = 0; documentIndex < documents.length; documentIndex += 1) {
    const document = documents[documentIndex]!;
    if (documentIndex > 0 && documents[documentIndex - 1]!.rowId === document.rowId) {
      throw new LanceError('CORRUPT_FILE', 'FTS document row IDs must be unique');
    }
    totalTokens += BigInt(document.tokens.length);
    const positionsByToken = new Map<string, number[]>();
    for (const token of document.tokens) {
      if (!Number.isSafeInteger(token.position) || token.position < 0 || token.position > 0x7fff_ffff) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'FTS token positions must fit non-negative int32 values');
      }
      const positions = positionsByToken.get(token.text) ?? [];
      positions.push(token.position);
      positionsByToken.set(token.text, positions);
    }
    for (const [token, positions] of positionsByToken) {
      const frequency = positions.length;
      if (frequency > 0xffff_ffff) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'An FTS token frequency exceeds uint32');
      }
      let posting = tokenPostings.get(token);
      if (posting === undefined) {
        posting = { documentIds: [], frequencies: [], positions: [] };
        tokenPostings.set(token, posting);
      }
      posting.documentIds.push(documentIndex);
      posting.frequencies.push(frequency);
      if (withPosition) posting.positions.push(positions);
    }
  }

  const tokens = [...tokenPostings.keys()].sort(compareUtf8);
  if (tokens.length > 0xffff_ffff) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'An FTS partition cannot contain more than uint32 tokens');
  }
  const postingBlocks: Uint8Array[][] = [];
  const postingLengths: number[] = [];
  const compressedPositions: Uint8Array[] = [];
  const positionBlockOffsets: number[][] = [];
  const maxScores: number[] = [];
  for (const token of tokens) {
    const posting = tokenPostings.get(token)!;
    const entries = posting.documentIds.map((documentId, index) => ({
      documentId,
      frequency: posting.frequencies[index]!,
      ...(withPosition ? { positions: posting.positions[index]! } : {}),
    }));
    const encoded = encodeLanceFtsPostingList(entries, formatVersion, 128, withPosition);
    postingBlocks.push([...encoded.blocks]);
    postingLengths.push(entries.length);
    if (withPosition) {
      compressedPositions.push(encoded.positions!);
      positionBlockOffsets.push([...encoded.positionBlockOffsets!]);
    }
    maxScores.push(MAX_FLOAT32);
  }

  const tokenSchema: LanceSchemaDescriptor = {
    fields: [metadataField(0, '_token', 'string'), metadataField(1, '_token_id', 'uint32')],
    metadata: new Map(),
  };
  const tokenFile = writePrimitiveLanceFile({
    schema: tokenSchema,
    columns: [
      { fieldId: 0, values: tokens },
      { fieldId: 1, values: tokens.map((_, index) => index) },
    ],
    version: { major: 2, minor: 2 },
  });

  const docsSchema: LanceSchemaDescriptor = {
    fields: [metadataField(0, '_rowid', 'uint64'), metadataField(1, '_num_tokens', 'uint32')],
    metadata: schemaMetadata({ total_tokens: totalTokens.toString() }),
  };
  const docsFile = writePrimitiveLanceFile({
    schema: docsSchema,
    columns: [
      { fieldId: 0, values: documents.map((document) => document.rowId) },
      { fieldId: 1, values: documents.map((document) => document.tokens.length) },
    ],
    version: { major: 2, minor: 2 },
  });

  const postingMetadata: Record<string, string> = {
    posting_tail_codec: 'varint_delta_v1',
    format_version: String(formatVersion),
    posting_block_size: String(postingBlockSize),
  };
  if (withPosition) {
    postingMetadata.positions_layout = 'shared_stream_v2';
    postingMetadata.positions_codec = 'varint_doc_delta_v2';
  }
  const postingSchema: LanceSchemaDescriptor = {
    fields: [
      metadataField(0, '_posting', 'list', 'repeated'),
      { ...metadataField(1, 'item', 'large_binary'), parentId: 0, nullable: true },
      metadataField(2, '_max_score', 'float'),
      metadataField(3, '_length', 'uint32'),
      ...(withPosition ? [
        metadataField(4, '_compressed_position', 'large_binary'),
        metadataField(5, '_position_block_offset', 'list', 'repeated'),
        { ...metadataField(6, 'item', 'uint32'), parentId: 5, nullable: true },
      ] : []),
    ],
    metadata: schemaMetadata(postingMetadata),
  };
  const postingFile = writePrimitiveLanceFile({
    schema: postingSchema,
    columns: [
      { fieldId: 0, values: postingBlocks },
      { fieldId: 2, values: maxScores },
      { fieldId: 3, values: postingLengths },
      ...(withPosition ? [
        { fieldId: 4, values: compressedPositions },
        { fieldId: 5, values: positionBlockOffsets },
      ] : []),
    ],
    version: { major: 2, minor: 2 },
  });

  const metadataSchema: LanceSchemaDescriptor = {
    fields: [metadataField(0, 'deleted_fragments', 'binary')],
    metadata: schemaMetadata({
      partitions: '[0]',
      params: ftsParams(tokenizer, withPosition, postingBlockSize),
      token_set_format: 'arrow',
      posting_tail_codec: 'varint_delta_v1',
      format_version: String(formatVersion),
      posting_block_size: String(postingBlockSize),
      ...(withPosition ? {
        positions_layout: 'shared_stream_v2',
        positions_codec: 'varint_doc_delta_v2',
      } : {}),
    }),
  };
  const metadataFile = writePrimitiveLanceFile({
    schema: metadataSchema,
    columns: [{ fieldId: 0, values: [writeLanceRoaringDeletionVector([])] }],
    version: { major: 2, minor: 2 },
  });

  const files = [
    { path: 'part_0_tokens.lance', contents: tokenFile },
    { path: 'part_0_docs.lance', contents: docsFile },
    { path: 'part_0_invert.lance', contents: postingFile },
    { path: 'metadata.lance', contents: metadataFile },
  ];
  const metadata = encodeManifestIndexMetadata({
    uuid: input.uuid,
    fieldId: input.field.id,
    name: input.name,
    datasetVersion: input.datasetVersion,
    fragmentBitmap: input.fragmentBitmap,
    files: files.map((file) => ({ path: file.path, size: file.contents.byteLength })),
    tokenizer,
    withPosition,
    formatVersion,
    blockSize: postingBlockSize,
  });
  return { files, metadata };
}

export type BuildLanceFtsIndexSegmentOptions = Omit<BuildLanceFtsIndexSegmentInput, 'documents'>;

export class LanceFtsIndexSegmentBuilder {
  private readonly input: BuildLanceFtsIndexSegmentOptions;
  private readonly tokenizer: LanceFtsTokenizerOptions & { readonly baseTokenizer: LanceFtsBaseTokenizer };
  private readonly withPosition: boolean;
  private readonly formatVersion: LanceFtsPostingFormatVersion;
  private readonly blockSize = 128;
  private readonly targetPartitionBytes: number;
  private readonly seenRowIds = new Set<bigint>();
  private readonly pendingFiles: Array<{ readonly path: string; readonly contents: Uint8Array }> = [];
  private readonly fileMetadata: Array<{ readonly path: string; readonly size: number }> = [];
  private readonly partitions: number[] = [];
  private partitionDocuments: LanceFtsIndexDocument[] = [];
  private partitionBytes = 0;
  private finished = false;

  constructor(input: BuildLanceFtsIndexSegmentOptions) {
    if (input.uuid.byteLength !== 16) {
      throw new LanceError('INVALID_ARGUMENT', 'FTS index UUID must contain 16 bytes');
    }
    this.targetPartitionBytes = input.targetPartitionBytes ?? DEFAULT_LANCE_FTS_TARGET_PARTITION_BYTES;
    if (!Number.isSafeInteger(this.targetPartitionBytes) || this.targetPartitionBytes < 1) {
      throw new LanceError('INVALID_ARGUMENT', 'FTS targetPartitionBytes must be a positive safe integer');
    }
    if (input.withPosition !== undefined && typeof input.withPosition !== 'boolean') {
      throw new LanceError('INVALID_ARGUMENT', 'FTS withPosition must be a boolean');
    }
    this.tokenizer = resolveLanceFtsTokenizerOptions(input.tokenizer);
    tokenizeLanceBaseText('', this.tokenizer);
    this.withPosition = input.withPosition ?? false;
    this.formatVersion = this.tokenizer.baseTokenizer === 'code' ? 3 : 2;
    this.input = { ...input, tokenizer: this.tokenizer };
  }

  addDocument(document: LanceFtsIndexDocument): void {
    if (this.finished) throw new LanceError('INVALID_ARGUMENT', 'FTS segment builder is already finished');
    if (typeof document.rowId !== 'bigint' || document.rowId < 0n || document.rowId > 0xffff_ffff_ffff_ffffn) {
      throw new LanceError('CORRUPT_FILE', 'FTS document row IDs must fit in uint64');
    }
    if (document.text !== null && typeof document.text !== 'string') {
      throw new LanceError('CORRUPT_FILE', 'FTS text field scan returned a non-string value');
    }
    if (this.seenRowIds.has(document.rowId)) {
      throw new LanceError('CORRUPT_FILE', 'FTS document row IDs must be unique');
    }
    this.seenRowIds.add(document.rowId);

    const textBytes = document.text === null ? 0 : ENCODER.encode(document.text).byteLength;
    const estimatedBytes = 128 + textBytes * 16;
    if (this.partitionDocuments.length > 0 &&
        (this.partitionBytes + estimatedBytes > this.targetPartitionBytes ||
         this.partitionDocuments.length >= 0xffff_ffff)) {
      this.flushPartition();
    }
    this.partitionDocuments.push(document);
    this.partitionBytes += estimatedBytes;
  }

  takeCompletedFiles(): readonly { readonly path: string; readonly contents: Uint8Array }[] {
    if (this.finished) throw new LanceError('INVALID_ARGUMENT', 'FTS segment builder is already finished');
    return this.pendingFiles.splice(0);
  }

  finish(): LanceFtsIndexSegment {
    if (this.finished) throw new LanceError('INVALID_ARGUMENT', 'FTS segment builder is already finished');
    if (this.partitionDocuments.length > 0 || this.partitions.length === 0) this.flushPartition();
    const metadataSchema: LanceSchemaDescriptor = {
      fields: [metadataField(0, 'deleted_fragments', 'binary')],
      metadata: schemaMetadata({
        partitions: JSON.stringify(this.partitions),
        params: ftsParams(this.tokenizer, this.withPosition, this.blockSize),
        token_set_format: 'arrow',
        posting_tail_codec: 'varint_delta_v1',
        format_version: String(this.formatVersion),
        posting_block_size: String(this.blockSize),
        ...(this.withPosition ? {
          positions_layout: 'shared_stream_v2',
          positions_codec: 'varint_doc_delta_v2',
        } : {}),
      }),
    };
    const metadataFile = writePrimitiveLanceFile({
      schema: metadataSchema,
      columns: [{ fieldId: 0, values: [writeLanceRoaringDeletionVector([])] }],
      version: { major: 2, minor: 2 },
    });
    this.pendingFiles.push({ path: 'metadata.lance', contents: metadataFile });
    this.fileMetadata.push({ path: 'metadata.lance', size: metadataFile.byteLength });
    const metadata = encodeManifestIndexMetadata({
      uuid: this.input.uuid,
      fieldId: this.input.field.id,
      name: this.input.name,
      datasetVersion: this.input.datasetVersion,
      fragmentBitmap: this.input.fragmentBitmap,
      files: this.fileMetadata,
      tokenizer: this.tokenizer,
      withPosition: this.withPosition,
      formatVersion: this.formatVersion,
      blockSize: this.blockSize,
    });
    const files = this.pendingFiles.splice(0);
    this.finished = true;
    return { files, metadata };
  }

  private flushPartition(): void {
    const partitionId = this.partitions.length;
    const segment = buildSinglePartitionLanceFtsIndexSegment({
      ...this.input,
      documents: this.partitionDocuments,
    });
    for (const file of segment.files) {
      if (file.path === 'metadata.lance') continue;
      const path = file.path.replace(/^part_0_/, `part_${partitionId}_`);
      this.pendingFiles.push({ path, contents: file.contents });
      this.fileMetadata.push({ path, size: file.contents.byteLength });
    }
    this.partitions.push(partitionId);
    this.partitionDocuments = [];
    this.partitionBytes = 0;
  }
}

export function buildLanceFtsIndexSegment(
  input: BuildLanceFtsIndexSegmentInput,
): LanceFtsIndexSegment {
  const { documents, ...options } = input;
  const builder = new LanceFtsIndexSegmentBuilder(options);
  const orderedDocuments = [...documents].sort((left, right) =>
    left.rowId < right.rowId ? -1 : left.rowId > right.rowId ? 1 : 0);
  const files: Array<{ readonly path: string; readonly contents: Uint8Array }> = [];
  for (const document of orderedDocuments) {
    builder.addDocument(document);
    files.push(...builder.takeCompletedFiles());
  }
  const segment = builder.finish();
  files.push(...segment.files);
  return { files, metadata: segment.metadata };
}
