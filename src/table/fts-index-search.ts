import { LanceError } from '../errors.js';
import type { RecordBatch } from 'arrow-typescript';
import { LanceFileReader } from '../file/reader.js';
import type { LanceCompressionCodecs } from '../file/compression.js';
import { primitivePhysicalColumnFields } from '../file/primitive-writer.js';
import type { LanceManifest } from './manifest.js';
import { translateLanceIndexRowAddress, type LanceIndexMetadata } from './index-section.js';
import type { LanceStorage } from '../io/storage.js';
import { parseLanceRoaringDeletionVector } from './deletion-vector.js';
import { lookupLanceFtsToken } from './fts-fst.js';
import {
  decodeLanceFtsPositionBlocks,
  decodeLanceFtsPostingList,
  type LanceFtsPostingFormatVersion,
} from './fts-postings.js';
import {
  isLanceFtsLanguage,
  resolveLanceFtsTokenizerOptions,
  tokenizeLanceBaseText,
  type LanceFtsBaseTokenizer,
  type LanceFtsTokenizerOptions,
} from './fts-tokenizer.js';
import type { LanceScalarPredicate, LanceScalarPredicateExpression } from './scalar-predicate.js';

export interface LanceFtsMatchQuery {
  readonly terms: string;
  readonly operator?: 'and' | 'or' | 'And' | 'Or' | 'AND' | 'OR';
  readonly boost?: number;
}

export interface LanceFtsBooleanQuery {
  readonly must: readonly LanceFtsQuery[];
  readonly should: readonly LanceFtsQuery[];
  readonly mustNot: readonly LanceFtsQuery[];
}

export interface LanceFtsBoostQuery {
  readonly positive: LanceFtsQuery;
  readonly negative: LanceFtsQuery;
  readonly negativeBoost?: number;
}

export type LanceFtsQuery =
  | { readonly match: LanceFtsMatchQuery }
  | { readonly phrase: LanceFtsPhraseQuery }
  | { readonly boolean: LanceFtsBooleanQuery }
  | { readonly boost: LanceFtsBoostQuery };

export interface LanceFtsPhraseQuery {
  readonly terms: string;
  readonly slop?: number;
}

export interface LanceFtsSearchOptions {
  readonly k?: number;
  readonly fieldIds?: readonly number[];
  readonly predicate?: LanceScalarPredicate;
  readonly filter?: LanceScalarPredicateExpression;
  readonly signal?: AbortSignal;
}

export interface LanceFtsSearchPageOptions extends LanceFtsSearchOptions {
  readonly searchAfter?: string;
}

export interface LanceFtsSearchPage {
  readonly batch: RecordBatch;
  readonly nextCursor?: string;
}

export interface LanceFtsIndexSearchData {
  readonly tokenizer: LanceFtsTokenizerOptions & { readonly baseTokenizer: LanceFtsBaseTokenizer };
  readonly queryTerms: readonly string[];
  readonly coveredFragments: ReadonlySet<bigint>;
  readonly documentLengths: ReadonlyMap<bigint, number>;
  readonly postingsByToken: ReadonlyMap<string, ReadonlyMap<bigint, number>>;
  readonly positionsAvailable: boolean;
  readonly positionsByToken: ReadonlyMap<string, ReadonlyMap<bigint, readonly number[]>>;
}

interface ReadFtsIndexOptions {
  readonly signal?: AbortSignal;
  readonly compressionCodecs?: LanceCompressionCodecs;
  readonly enableUnstableFileVersion23?: boolean;
  readonly includePositions?: boolean;
}

interface PostingRange {
  readonly start: bigint;
  readonly end: bigint;
  readonly token: string;
}

const DECODER = new TextDecoder('utf-8', { fatal: true });
const UINT32_MAX = 0xffff_ffffn;

export function isLanceInvertedIndexDetails(typeUrl: string | undefined): boolean {
  return typeUrl !== undefined && (typeUrl.endsWith('lance.table.InvertedIndexDetails') ||
    typeUrl.endsWith('lance.index.pb.InvertedIndexDetails'));
}

function uuidPath(uuid: Uint8Array): string {
  if (uuid.byteLength !== 16) throw new LanceError('CORRUPT_FILE', 'FTS index UUID must contain 16 bytes');
  const hex = Array.from(uuid, (value) => value.toString(16).padStart(2, '0')).join('');
  return `${hex.slice(0, 8)}-${hex.slice(8, 12)}-${hex.slice(12, 16)}-${hex.slice(16, 20)}-${hex.slice(20)}`;
}

function validRelativePath(path: string): boolean {
  return path.length > 0 && !path.startsWith('/') && !path.includes('\\') &&
    path.split('/').every((part) => part.length > 0 && part !== '.' && part !== '..');
}

async function openIndexFile(
  storage: LanceStorage,
  manifest: LanceManifest,
  metadata: LanceIndexMetadata,
  path: string,
) {
  if (!validRelativePath(path)) throw new LanceError('CORRUPT_FILE', 'FTS index file path is invalid');
  const uuid = uuidPath(metadata.uuid);
  if (metadata.baseId === undefined) return storage.open(`_indices/${uuid}/${path}`);
  const base = manifest.basePaths.find((candidate) => candidate.id === metadata.baseId);
  if (base === undefined || storage.openBasePath === undefined) {
    throw new LanceError('CORRUPT_FILE', 'FTS index base path is unavailable');
  }
  return storage.openBasePath(
    base.path,
    base.isDatasetRoot ? `_indices/${uuid}/${path}` : `${uuid}/${path}`,
  );
}

function schemaText(metadata: ReadonlyMap<string, Uint8Array>, key: string): string | undefined {
  const value = metadata.get(key);
  if (value === undefined) return undefined;
  try {
    return DECODER.decode(value);
  } catch (error) {
    throw new LanceError('CORRUPT_FILE', `FTS metadata ${key} is not valid UTF-8`, { cause: error });
  }
}

function requiredSchemaText(metadata: ReadonlyMap<string, Uint8Array>, key: string): string {
  const value = schemaText(metadata, key);
  if (value === undefined) throw new LanceError('CORRUPT_FILE', `FTS metadata is missing ${key}`);
  return value;
}

function parseJsonObject(value: string, label: string): Record<string, unknown> {
  let parsed: unknown;
  try {
    parsed = JSON.parse(value);
  } catch (error) {
    throw new LanceError('CORRUPT_FILE', `${label} is not valid JSON`, { cause: error });
  }
  if (parsed === null || typeof parsed !== 'object' || Array.isArray(parsed)) {
    throw new LanceError('CORRUPT_FILE', `${label} must be a JSON object`);
  }
  return parsed as Record<string, unknown>;
}

function parseTokenizer(value: string): LanceFtsIndexSearchData['tokenizer'] {
  const params = parseJsonObject(value, 'FTS tokenizer parameters');
  if (params.lance_tokenizer !== undefined && params.lance_tokenizer !== 'text') {
    throw new LanceError('UNSUPPORTED_FEATURE', 'FTS search currently supports text documents');
  }
  for (const key of ['stem', 'remove_stop_words']) {
    if (params[key] !== undefined && typeof params[key] !== 'boolean') {
      throw new LanceError('CORRUPT_FILE', `FTS tokenizer parameter ${key} must be a boolean`);
    }
  }
  const baseTokenizer = params.base_tokenizer ?? 'simple';
  if (baseTokenizer !== 'simple' && baseTokenizer !== 'whitespace' && baseTokenizer !== 'raw' &&
      baseTokenizer !== 'code' && baseTokenizer !== 'ngram') {
    throw new LanceError('UNSUPPORTED_FEATURE', `FTS base tokenizer ${String(baseTokenizer)} is not supported`);
  }
  const maxTokenLength = params.max_token_length;
  const minNgramLength = params.min_ngram_length;
  const maxNgramLength = params.max_ngram_length;
  const booleanParam = (key: string, fallback: boolean): boolean => {
    const value = params[key];
    if (value === undefined) return fallback;
    if (typeof value !== 'boolean') throw new LanceError('CORRUPT_FILE', `FTS tokenizer parameter ${key} must be a boolean`);
    return value;
  };
  for (const key of ['split_identifiers', 'split_on_numerics', 'preserve_original', 'index_operators']) {
    if (params[key] !== undefined) booleanParam(key, false);
  }
  const uintParam = (value: unknown, label: string): number | undefined => {
    if (value === undefined) return undefined;
    if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < 0 || value > 0xffff_ffff) {
      throw new LanceError('CORRUPT_FILE', `FTS tokenizer parameter ${label} must be a uint32`);
    }
    return value;
  };
  const parsedMinNgramLength = uintParam(minNgramLength, 'min_ngram_length');
  const parsedMaxNgramLength = uintParam(maxNgramLength, 'max_ngram_length');
  const parsedPrefixOnly = params.prefix_only === undefined
    ? undefined
    : booleanParam('prefix_only', false);
  if (maxTokenLength !== null && maxTokenLength !== undefined) uintParam(maxTokenLength, 'max_token_length');
  const codeOption = (key: string, fallback: boolean): boolean | undefined => {
    if (params[key] === undefined) return undefined;
    return booleanParam(key, fallback);
  };
  const language = params.language ?? 'English';
  if (!isLanceFtsLanguage(language)) {
    throw new LanceError('CORRUPT_FILE', `FTS tokenizer language ${String(language)} is not supported`);
  }
  const customStopWords = params.custom_stop_words;
  if (customStopWords !== undefined && customStopWords !== null &&
      (!Array.isArray(customStopWords) || customStopWords.some((word) => typeof word !== 'string'))) {
    throw new LanceError('CORRUPT_FILE', 'FTS tokenizer custom_stop_words must be an array of strings');
  }
  return resolveLanceFtsTokenizerOptions({
    baseTokenizer,
    language,
    ...(params.stem === undefined ? {} : { stem: booleanParam('stem', false) }),
    ...(params.remove_stop_words === undefined ? {} : { removeStopWords: booleanParam('remove_stop_words', false) }),
    ...(customStopWords === undefined || customStopWords === null ? {} : { customStopWords: customStopWords as string[] }),
    ...(maxTokenLength === null ? { maxTokenLength: null } :
      maxTokenLength === undefined ? {} : { maxTokenLength: maxTokenLength as number }),
    lowerCase: booleanParam('lower_case', true),
    asciiFolding: booleanParam('ascii_folding', true),
    ...(baseTokenizer !== 'ngram' || parsedMinNgramLength === undefined ? {} : {
      minNgramLength: parsedMinNgramLength,
    }),
    ...(baseTokenizer !== 'ngram' || parsedMaxNgramLength === undefined ? {} : {
      maxNgramLength: parsedMaxNgramLength,
    }),
    ...(baseTokenizer !== 'ngram' || parsedPrefixOnly === undefined ? {} : {
      prefixOnly: parsedPrefixOnly,
    }),
    ...(baseTokenizer !== 'code' || params.split_identifiers === undefined ? {} : { splitIdentifiers: booleanParam('split_identifiers', false) }),
    ...(baseTokenizer !== 'code' || codeOption('split_on_numerics', true) === undefined ? {} : {
      splitOnNumerics: codeOption('split_on_numerics', true)!,
    }),
    ...(baseTokenizer !== 'code' || codeOption('preserve_original', true) === undefined ? {} : {
      preserveOriginal: codeOption('preserve_original', true)!,
    }),
    ...(baseTokenizer !== 'code' || params.index_operators === undefined ? {} : { indexOperators: booleanParam('index_operators', false) }),
  });
}

function parsePartitions(value: string): number[] {
  let parsed: unknown;
  try {
    parsed = JSON.parse(value);
  } catch (error) {
    throw new LanceError('CORRUPT_FILE', 'FTS partition list is not valid JSON', { cause: error });
  }
  if (!Array.isArray(parsed) || parsed.some((partition) =>
    typeof partition !== 'number' || !Number.isSafeInteger(partition) || partition < 0 || partition > 0xffff_ffff)) {
    throw new LanceError('CORRUPT_FILE', 'FTS partition list must contain non-negative safe integers');
  }
  if (new Set(parsed).size !== parsed.length) throw new LanceError('CORRUPT_FILE', 'FTS partition list contains duplicates');
  return parsed as number[];
}

function requiredIndexFile(metadata: LanceIndexMetadata, path: string): string {
  const file = metadata.files.find((candidate) => candidate.path === path);
  if (file === undefined) throw new LanceError('CORRUPT_FILE', `FTS index is missing ${path}`);
  return file.path;
}

async function withReader<T>(
  storage: LanceStorage,
  manifest: LanceManifest,
  metadata: LanceIndexMetadata,
  path: string,
  options: ReadFtsIndexOptions,
  read: (reader: LanceFileReader) => Promise<T>,
): Promise<T> {
  const file = await openIndexFile(storage, manifest, metadata, path);
  try {
    const reader = await LanceFileReader.open(file, {
      ...(options.signal === undefined ? {} : { signal: options.signal }),
      ...(options.compressionCodecs === undefined ? {} : { compressionCodecs: options.compressionCodecs }),
      ...(options.enableUnstableFileVersion23 === undefined
        ? {} : { enableUnstableFileVersion23: options.enableUnstableFileVersion23 }),
    });
    return await read(reader);
  } finally {
    await file.close?.();
  }
}

function primitiveFieldIndex(reader: LanceFileReader, name: string, logicalType: string): number {
  const matches = reader.schema.fields.filter((field) => field.name === name);
  if (matches.length !== 1 || matches[0]!.kind !== 'leaf' ||
      matches[0]!.logicalType !== logicalType || matches[0]!.nullable) {
    throw new LanceError('CORRUPT_FILE', `FTS column ${name} does not match the expected ${logicalType} schema`);
  }
  return physicalFieldIndex(reader, matches[0]!.id);
}

function physicalFieldIndex(reader: LanceFileReader, fieldId: number): number {
  const index = primitivePhysicalColumnFields(reader.schema).findIndex((field) => field.id === fieldId);
  if (index < 0) throw new LanceError('CORRUPT_FILE', `FTS field ${fieldId} has no physical column`);
  return index;
}

async function readPrimitiveColumn(
  reader: LanceFileReader,
  name: string,
  logicalType: string,
): Promise<unknown[]> {
  if (reader.numRows > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new LanceError('UNSUPPORTED_FEATURE', `FTS column ${name} is too large for this runtime`);
  }
  const fieldIndex = primitiveFieldIndex(reader, name, logicalType);
  const values: unknown[] = [];
  for await (const value of reader.streamPrimitiveColumn(fieldIndex, logicalType)) values.push(value);
  if (BigInt(values.length) !== reader.numRows) {
    throw new LanceError('CORRUPT_FILE', `FTS column ${name} row count does not match its file`);
  }
  return values;
}

function primitiveListFieldIndex(reader: LanceFileReader, name: string, itemType: string): number {
  const matches = reader.schema.fields
    .map((field, index) => ({ field, index }))
    .filter(({ field }) => field.name === name);
  if (matches.length !== 1) throw new LanceError('CORRUPT_FILE', `FTS column ${name} is missing or duplicated`);
  const { field } = matches[0]!;
  const children = reader.schema.fields.filter((candidate) => candidate.parentId === field.id);
  if (field.kind !== 'repeated' ||
      (field.logicalType !== 'list' && field.logicalType !== 'large_list') || field.nullable ||
      children.length !== 1 || children[0]!.kind !== 'leaf' || children[0]!.logicalType !== itemType) {
    throw new LanceError('CORRUPT_FILE', `FTS column ${name} does not match the expected List<${itemType}> schema`);
  }
  return physicalFieldIndex(reader, children[0]!.id);
}

async function readInt32Lists(
  reader: LanceFileReader,
  fieldIndex: number,
  name: string,
  ranges: readonly PostingRange[],
): Promise<Map<bigint, number[]>> {
  if (reader.numRows > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new LanceError('UNSUPPORTED_FEATURE', `FTS position column ${name} is too large for this runtime`);
  }
  const selectedRows = new Map<bigint, number[]>();
  let rowIndex = -1n;
  let activeRange = 0;
  let currentPositions: number[] | undefined;
  let currentRowHasValues = false;
  const storeCurrentRow = (): void => {
    if (rowIndex >= 0n && currentPositions !== undefined) {
      if (currentPositions.length === 0) {
        throw new LanceError('CORRUPT_FILE', `FTS position column ${name} contains an empty posting`);
      }
      selectedRows.set(rowIndex, currentPositions);
    }
  };
  for await (const page of reader.streamPrimitiveColumnLevels(fieldIndex, 'int32')) {
    const depth = page.layers.filter((layer) => layer === 2 || layer === 4 || layer === 5 || layer === 6).length;
    if (depth !== 1) throw new LanceError('CORRUPT_FILE', `FTS position column ${name} must contain one List layer`);
    for (const item of page.items) {
      if (item.repetitionLevel === depth) {
        if (rowIndex >= 0n && !currentRowHasValues) {
          throw new LanceError('CORRUPT_FILE', `FTS position column ${name} contains an empty posting`);
        }
        storeCurrentRow();
        rowIndex += 1n;
        while (activeRange < ranges.length && rowIndex >= ranges[activeRange]!.end) activeRange += 1;
        const range = ranges[activeRange];
        currentPositions = range !== undefined && rowIndex >= range.start ? [] : undefined;
        currentRowHasValues = false;
      } else if (item.repetitionLevel !== 0 || rowIndex < 0n) {
        throw new LanceError('CORRUPT_FILE', `FTS position column ${name} has invalid repetition levels`);
      }
      if (typeof item.value !== 'number' || !Number.isInteger(item.value) ||
          item.value < 0 || item.value > 0x7fff_ffff) {
        throw new LanceError('CORRUPT_FILE', `FTS position column ${name} contains an invalid position`);
      }
      currentPositions?.push(item.value);
      currentRowHasValues = true;
    }
  }
  storeCurrentRow();
  if (rowIndex + 1n !== reader.numRows || (rowIndex >= 0n && !currentRowHasValues)) {
    throw new LanceError('CORRUPT_FILE', `FTS position column ${name} row count does not match its file`);
  }
  return selectedRows;
}

async function readLargeBinaryLists(
  reader: LanceFileReader,
  fieldIndex: number,
  name: string,
): Promise<Uint8Array[][]> {
  if (reader.numRows > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new LanceError('UNSUPPORTED_FEATURE', `FTS list column ${name} is too large for this runtime`);
  }
  const rows: Uint8Array[][] = [];
  let rowIndex = -1n;
  let currentRow: Uint8Array[] | undefined;
  let currentRowHasValues = false;
  const storeCurrentRow = (): void => {
    if (rowIndex >= 0n && currentRow !== undefined) {
      if (!currentRowHasValues) throw new LanceError('CORRUPT_FILE', `FTS list column ${name} contains an empty posting`);
      rows.push(currentRow);
    }
  };
  for await (const page of reader.streamPrimitiveColumnLevels(fieldIndex, 'large_binary')) {
    const depth = page.layers.filter((layer) => layer === 2 || layer === 4 || layer === 5 || layer === 6).length;
    if (depth !== 1) throw new LanceError('CORRUPT_FILE', `FTS list column ${name} must contain one List layer`);
    for (const item of page.items) {
      if (item.repetitionLevel === depth) {
        if (rowIndex >= 0n && !currentRowHasValues) {
          throw new LanceError('CORRUPT_FILE', `FTS list column ${name} contains an empty posting`);
        }
        storeCurrentRow();
        rowIndex += 1n;
        currentRow = [];
        currentRowHasValues = false;
      } else if (item.repetitionLevel !== 0 || currentRow === undefined) {
        throw new LanceError('CORRUPT_FILE', `FTS list column ${name} has invalid repetition levels`);
      }
      if (!(item.value instanceof Uint8Array)) {
        throw new LanceError('CORRUPT_FILE', `FTS list column ${name} contains a non-binary block`);
      }
      currentRow!.push(item.value);
      currentRowHasValues = true;
    }
  }
  storeCurrentRow();
  if (BigInt(rows.length) !== reader.numRows || (rowIndex >= 0n && !currentRowHasValues)) {
    throw new LanceError('CORRUPT_FILE', `FTS list column ${name} row count does not match its file`);
  }
  return rows;
}

async function readUint32Lists(
  reader: LanceFileReader,
  fieldIndex: number,
  name: string,
): Promise<number[][]> {
  if (reader.numRows > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new LanceError('UNSUPPORTED_FEATURE', `FTS list column ${name} is too large for this runtime`);
  }
  const rows: number[][] = [];
  let rowIndex = -1n;
  let currentRow: number[] | undefined;
  let currentRowHasValues = false;
  const storeCurrentRow = (): void => {
    if (rowIndex >= 0n && currentRow !== undefined) {
      if (!currentRowHasValues) throw new LanceError('CORRUPT_FILE', `FTS list column ${name} contains an empty posting`);
      rows.push(currentRow);
    }
  };
  for await (const page of reader.streamPrimitiveColumnLevels(fieldIndex, 'uint32')) {
    const depth = page.layers.filter((layer) => layer === 2 || layer === 4 || layer === 5 || layer === 6).length;
    if (depth !== 1) throw new LanceError('CORRUPT_FILE', `FTS list column ${name} must contain one List layer`);
    for (const item of page.items) {
      if (item.repetitionLevel === depth) {
        if (rowIndex >= 0n && !currentRowHasValues) {
          throw new LanceError('CORRUPT_FILE', `FTS list column ${name} contains an empty posting`);
        }
        storeCurrentRow();
        rowIndex += 1n;
        currentRow = [];
        currentRowHasValues = false;
      } else if (item.repetitionLevel !== 0 || currentRow === undefined) {
        throw new LanceError('CORRUPT_FILE', `FTS list column ${name} has invalid repetition levels`);
      }
      currentRow!.push(uint32Value(item.value, `FTS list column ${name}`));
      currentRowHasValues = true;
    }
  }
  storeCurrentRow();
  if (BigInt(rows.length) !== reader.numRows || (rowIndex >= 0n && !currentRowHasValues)) {
    throw new LanceError('CORRUPT_FILE', `FTS list column ${name} row count does not match its file`);
  }
  return rows;
}

function uint64Value(value: unknown, label: string): bigint {
  if (typeof value === 'bigint' && value >= 0n && value <= 0xffff_ffff_ffff_ffffn) return value;
  if (typeof value === 'number' && Number.isSafeInteger(value) && value >= 0) return BigInt(value);
  throw new LanceError('CORRUPT_FILE', `${label} contains an invalid uint64 value`);
}

function uint32Value(value: unknown, label: string): number {
  if (typeof value === 'number' && Number.isSafeInteger(value) && value >= 0 && value <= 0xffff_ffff) return value;
  if (typeof value === 'bigint' && value >= 0n && value <= UINT32_MAX) return Number(value);
  throw new LanceError('CORRUPT_FILE', `${label} contains an invalid uint32 value`);
}

function translateFtsIndexRows(
  data: Omit<LanceFtsIndexSearchData, 'tokenizer' | 'queryTerms' | 'coveredFragments' | 'positionsAvailable'>,
  aliases: ReadonlyMap<number, number>,
  coveredFragments: ReadonlySet<bigint>,
): typeof data {
  const remapRows = <T>(rows: ReadonlyMap<bigint, T>): Map<bigint, T> => {
    const remapped = new Map<bigint, T>();
    for (const [storedRowId, value] of rows) {
      const committedRowId = translateLanceIndexRowAddress(aliases, storedRowId);
      if (!coveredFragments.has(committedRowId >> 32n)) continue;
      if (remapped.has(committedRowId)) {
        throw new LanceError('CORRUPT_FILE', 'Local index aliases map multiple FTS rows to one row address');
      }
      remapped.set(committedRowId, value);
    }
    return remapped;
  };
  return {
    documentLengths: remapRows(data.documentLengths),
    postingsByToken: new Map([...data.postingsByToken].map(([token, rows]) => [token, remapRows(rows)])),
    positionsByToken: new Map([...data.positionsByToken].map(([token, rows]) => [token, remapRows(rows)])),
  };
}

function parseOffsets(metadata: ReadonlyMap<string, Uint8Array>, tokenCount: number, postingRows: bigint): bigint[] {
  const raw = requiredSchemaText(metadata, 'offsets');
  let parsed: unknown;
  try {
    parsed = JSON.parse(raw);
  } catch (error) {
    throw new LanceError('CORRUPT_FILE', 'FTS posting offsets are not valid JSON', { cause: error });
  }
  if (!Array.isArray(parsed) || parsed.length !== tokenCount) {
    throw new LanceError('CORRUPT_FILE', 'FTS posting offsets do not match the token dictionary');
  }
  const offsets = parsed.map((value) => {
    if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < 0) {
      throw new LanceError('CORRUPT_FILE', 'FTS posting offsets must be non-negative safe integers');
    }
    return BigInt(value);
  });
  if (offsets.length === 0 && postingRows !== 0n) {
    throw new LanceError('CORRUPT_FILE', 'FTS posting rows have no token dictionary entries');
  }
  let previous = 0n;
  for (const offset of offsets) {
    if (offset < previous || offset > postingRows) throw new LanceError('CORRUPT_FILE', 'FTS posting offsets are out of order');
    previous = offset;
  }
  if (offsets.length > 0 && offsets[0] !== 0n) throw new LanceError('CORRUPT_FILE', 'FTS first posting offset must be zero');
  return offsets;
}

async function readPartition(
  storage: LanceStorage,
  manifest: LanceManifest,
  metadata: LanceIndexMetadata,
  partition: number,
  queryTerms: ReadonlySet<string>,
  withPosition: boolean,
  includePositions: boolean,
  options: ReadFtsIndexOptions,
): Promise<{
  readonly documentLengths: Map<bigint, number>;
  readonly postingsByToken: Map<string, Map<bigint, number>>;
  readonly positionsByToken: Map<string, Map<bigint, readonly number[]>>;
}> {
  const prefix = `part_${partition}`;
  const tokenPath = requiredIndexFile(metadata, `${prefix}_tokens.lance`);
  const docsPath = requiredIndexFile(metadata, `${prefix}_docs.lance`);
  const invertPath = requiredIndexFile(metadata, `${prefix}_invert.lance`);
  const tokenData = await withReader(storage, manifest, metadata, tokenPath, options, async (reader) => {
    const tokens = await readPrimitiveColumn(reader, '_token', 'string');
    const tokenIds = await readPrimitiveColumn(reader, '_token_id', 'uint32');
    if (tokens.length !== tokenIds.length || tokens.length > 0xffff_ffff) {
      throw new LanceError('CORRUPT_FILE', 'FTS token dictionary columns have different lengths');
    }
    const idByToken = new Map<string, number>();
    const tokenById = new Map<number, string>();
    for (let index = 0; index < tokens.length; index += 1) {
      const token = tokens[index];
      if (typeof token !== 'string') throw new LanceError('CORRUPT_FILE', 'FTS token dictionary contains a non-string token');
      const tokenId = uint32Value(tokenIds[index], 'FTS token ID');
      if (tokenId >= tokens.length || idByToken.has(token) || tokenById.has(tokenId)) {
        throw new LanceError('CORRUPT_FILE', 'FTS token dictionary contains duplicate tokens or IDs');
      }
      idByToken.set(token, tokenId);
      tokenById.set(tokenId, token);
    }
    for (let tokenId = 0; tokenId < tokens.length; tokenId += 1) {
      if (!tokenById.has(tokenId)) throw new LanceError('CORRUPT_FILE', 'FTS token IDs are not contiguous');
    }
    return { idByToken, tokenById };
  });

  const docs = await withReader(storage, manifest, metadata, docsPath, options, async (reader) => {
    if (reader.numRows > BigInt(Number.MAX_SAFE_INTEGER)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'FTS document partition is too large for this runtime');
    }
    const rowIds = await readPrimitiveColumn(reader, '_rowid', 'uint64');
    const tokenCounts = await readPrimitiveColumn(reader, '_num_tokens', 'uint32');
    const documentLengths = new Map<bigint, number>();
    let totalTokens = 0n;
    for (let index = 0; index < rowIds.length; index += 1) {
      const rowId = uint64Value(rowIds[index], 'FTS document row ID');
      const tokenCount = uint32Value(tokenCounts[index], 'FTS document token count');
      if (documentLengths.has(rowId)) throw new LanceError('CORRUPT_FILE', 'FTS document row IDs are not unique');
      documentLengths.set(rowId, tokenCount);
      totalTokens += BigInt(tokenCount);
    }
    const storedTotal = schemaText(reader.schema.metadata, 'total_tokens');
    if (storedTotal !== undefined) {
      if (!/^(0|[1-9][0-9]*)$/.test(storedTotal) || BigInt(storedTotal) !== totalTokens) {
        throw new LanceError('CORRUPT_FILE', 'FTS document total_tokens metadata does not match its token counts');
      }
    }
    return documentLengths;
  });

  const postingsByToken = new Map<string, Map<bigint, number>>();
  const positionsByToken = new Map<string, Map<bigint, readonly number[]>>();
  if (queryTerms.size === 0) return { documentLengths: docs, postingsByToken, positionsByToken };
  await withReader(storage, manifest, metadata, invertPath, options, async (reader) => {
    const rowIdIndex = primitiveFieldIndex(reader, '_rowid', 'uint64');
    const frequencyIndex = primitiveFieldIndex(reader, '_frequency', 'float');
    const offsets = parseOffsets(reader.schema.metadata, tokenData.tokenById.size, reader.numRows);
    const ranges: PostingRange[] = [];
    for (const token of queryTerms) {
      const tokenId = tokenData.idByToken.get(token);
      if (tokenId === undefined) continue;
      if (tokenId >= offsets.length) throw new LanceError('CORRUPT_FILE', 'FTS token ID is outside the posting offset table');
      const start = offsets[tokenId]!;
      const end = tokenId + 1 < offsets.length ? offsets[tokenId + 1]! : reader.numRows;
      if (end > start) ranges.push({ start, end, token });
    }
    ranges.sort((left, right) => left.start < right.start ? -1 : left.start > right.start ? 1 : 0);
    if (ranges.length === 0) return;
    const positionRows = withPosition && includePositions
      ? await readInt32Lists(reader, primitiveListFieldIndex(reader, '_position', 'int32'), '_position', ranges)
      : undefined;
    const rowIds = reader.streamPrimitiveColumn(rowIdIndex, 'uint64')[Symbol.asyncIterator]();
    const frequencies = reader.streamPrimitiveColumn(frequencyIndex, 'float')[Symbol.asyncIterator]();
    let activeRange = 0;
    try {
      for (let rowIndex = 0n; rowIndex < reader.numRows; rowIndex += 1n) {
        options.signal?.throwIfAborted();
        while (activeRange < ranges.length && rowIndex >= ranges[activeRange]!.end) activeRange += 1;
        const rowIdValue = await rowIds.next();
        const frequencyValue = await frequencies.next();
        if (rowIdValue.done || frequencyValue.done) {
          throw new LanceError('CORRUPT_FILE', 'FTS posting columns ended before their declared row count');
        }
        const range = ranges[activeRange];
        if (range === undefined || rowIndex < range.start) continue;
        const rowId = uint64Value(rowIdValue.value, 'FTS posting row ID');
        const frequency = frequencyValue.value;
        if (typeof frequency !== 'number' || !Number.isInteger(frequency) || frequency < 1 || frequency > 0x0100_0000) {
          throw new LanceError('CORRUPT_FILE', 'FTS posting frequency is not an exact positive Float32 integer');
        }
        if (!docs.has(rowId)) throw new LanceError('CORRUPT_FILE', 'FTS posting references a missing document');
        const posting = postingsByToken.get(range.token) ?? new Map<bigint, number>();
        if (posting.has(rowId)) throw new LanceError('CORRUPT_FILE', 'FTS posting list contains duplicate row IDs');
        posting.set(rowId, frequency);
        postingsByToken.set(range.token, posting);
        if (positionRows !== undefined) {
          const positions = positionRows.get(rowIndex);
          if (positions === undefined || positions.length !== frequency ||
              positions.some((position, index) => index > 0 && position < positions[index - 1]!)) {
            throw new LanceError('CORRUPT_FILE', 'FTS posting positions do not match their frequency or order');
          }
          const tokenPositions = positionsByToken.get(range.token) ?? new Map<bigint, readonly number[]>();
          tokenPositions.set(rowId, positions);
          positionsByToken.set(range.token, tokenPositions);
        }
      }
      const nextRows = await Promise.all([rowIds.next(), frequencies.next()]);
      if (!nextRows[0].done || !nextRows[1].done) {
        throw new LanceError('CORRUPT_FILE', 'FTS posting columns contain excess rows');
      }
    } finally {
      await Promise.all([rowIds.return?.(), frequencies.return?.()]);
    }
  });

  return { documentLengths: docs, postingsByToken, positionsByToken };
}

async function readModernPartition(
  storage: LanceStorage,
  manifest: LanceManifest,
  metadata: LanceIndexMetadata,
  partition: number,
  queryTerms: ReadonlySet<string>,
  withPosition: boolean,
  includePositions: boolean,
  formatVersion: LanceFtsPostingFormatVersion,
  blockSize: 128 | 256,
  tokenSetFormat: 'arrow' | 'fst',
  positionsCodec: 'varint_doc_delta_v2' | 'packed_delta_v1',
  options: ReadFtsIndexOptions,
): Promise<{
  readonly documentLengths: Map<bigint, number>;
  readonly postingsByToken: Map<string, Map<bigint, number>>;
  readonly positionsByToken: Map<string, Map<bigint, readonly number[]>>;
}> {
  const prefix = `part_${partition}`;
  const tokenPath = requiredIndexFile(metadata, `${prefix}_tokens.lance`);
  const docsPath = requiredIndexFile(metadata, `${prefix}_docs.lance`);
  const invertPath = requiredIndexFile(metadata, `${prefix}_invert.lance`);
  const tokenData = await withReader(storage, manifest, metadata, tokenPath, options, async (reader) => {
    if (tokenSetFormat === 'fst') {
      if (reader.numRows !== 1n) throw new LanceError('CORRUPT_FILE', 'FTS finite state dictionary must contain one row');
      const payload = (await readPrimitiveColumn(reader, '_token_fst_bytes', 'large_binary'))[0];
      const tokenCount = uint32Value((await readPrimitiveColumn(reader, '_token_next_id', 'uint32'))[0], 'FTS token count');
      if (!(payload instanceof Uint8Array)) throw new LanceError('CORRUPT_FILE', 'FTS finite state dictionary is not binary');
      const idByToken = new Map<string, number>();
      for (const token of queryTerms) {
        const id = lookupLanceFtsToken(payload, token);
        if (id === undefined) continue;
        if (id >= tokenCount) throw new LanceError('CORRUPT_FILE', 'FTS token ID exceeds the dictionary size');
        idByToken.set(token, id);
      }
      return { idByToken, tokenCount };
    }
    const tokens = await readPrimitiveColumn(reader, '_token', 'string');
    const tokenIds = await readPrimitiveColumn(reader, '_token_id', 'uint32');
    if (tokens.length !== tokenIds.length || tokens.length > UINT32_MAX) {
      throw new LanceError('CORRUPT_FILE', 'FTS token dictionary columns have different lengths');
    }
    const idByToken = new Map<string, number>();
    const tokenById = new Map<number, string>();
    for (let index = 0; index < tokens.length; index += 1) {
      const token = tokens[index];
      if (typeof token !== 'string') throw new LanceError('CORRUPT_FILE', 'FTS token dictionary contains a non-string token');
      const tokenId = uint32Value(tokenIds[index], 'FTS token ID');
      if (tokenId >= tokens.length || idByToken.has(token) || tokenById.has(tokenId)) {
        throw new LanceError('CORRUPT_FILE', 'FTS token dictionary contains duplicate tokens or IDs');
      }
      idByToken.set(token, tokenId);
      tokenById.set(tokenId, token);
    }
    for (let tokenId = 0; tokenId < tokens.length; tokenId += 1) {
      if (!tokenById.has(tokenId)) throw new LanceError('CORRUPT_FILE', 'FTS token IDs are not contiguous');
    }
    return { idByToken, tokenCount: tokenById.size };
  });

  const docs = await withReader(storage, manifest, metadata, docsPath, options, async (reader) => {
    if (reader.numRows > BigInt(Number.MAX_SAFE_INTEGER)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'FTS document partition is too large for this runtime');
    }
    const rowIds = await readPrimitiveColumn(reader, '_rowid', 'uint64');
    const tokenCounts = await readPrimitiveColumn(reader, '_num_tokens', 'uint32');
    if (rowIds.length !== tokenCounts.length) {
      throw new LanceError('CORRUPT_FILE', 'FTS document columns have different lengths');
    }
    const rowIdByDocumentId: bigint[] = [];
    const documentLengths = new Map<bigint, number>();
    let totalTokens = 0n;
    for (let index = 0; index < rowIds.length; index += 1) {
      const rowId = uint64Value(rowIds[index], 'FTS document row ID');
      const tokenCount = uint32Value(tokenCounts[index], 'FTS document token count');
      if (documentLengths.has(rowId)) throw new LanceError('CORRUPT_FILE', 'FTS document row IDs are not unique');
      rowIdByDocumentId.push(rowId);
      documentLengths.set(rowId, tokenCount);
      totalTokens += BigInt(tokenCount);
    }
    const storedTotal = schemaText(reader.schema.metadata, 'total_tokens');
    if (storedTotal !== undefined &&
        (!/^(0|[1-9][0-9]*)$/.test(storedTotal) || BigInt(storedTotal) !== totalTokens)) {
      throw new LanceError('CORRUPT_FILE', 'FTS document total_tokens metadata does not match its token counts');
    }
    return { documentLengths, rowIdByDocumentId };
  });

  const postingsByToken = new Map<string, Map<bigint, number>>();
  const positionsByToken = new Map<string, Map<bigint, readonly number[]>>();
  if (queryTerms.size === 0) {
    return { documentLengths: docs.documentLengths, postingsByToken, positionsByToken };
  }

  await withReader(storage, manifest, metadata, invertPath, options, async (reader) => {
    if (reader.numRows !== BigInt(tokenData.tokenCount)) {
      throw new LanceError('CORRUPT_FILE', 'FTS posting rows do not match the token dictionary');
    }
    const storedFormatVersion = requiredSchemaText(reader.schema.metadata, 'format_version');
    const storedTailCodec = requiredSchemaText(reader.schema.metadata, 'posting_tail_codec');
    const storedBlockSize = requiredSchemaText(reader.schema.metadata, 'posting_block_size');
    if (storedFormatVersion !== String(formatVersion) || storedTailCodec !== 'varint_delta_v1' ||
        storedBlockSize !== String(blockSize)) {
      throw new LanceError('CORRUPT_FILE', 'FTS posting schema metadata does not match its index metadata');
    }
    if (withPosition && (requiredSchemaText(reader.schema.metadata, 'positions_layout') !== 'shared_stream_v2' ||
        requiredSchemaText(reader.schema.metadata, 'positions_codec') !== positionsCodec)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'FTS shared positions use an unsupported layout or codec');
    }
    const postingLists = await readLargeBinaryLists(
      reader,
      primitiveListFieldIndex(reader, '_posting', 'large_binary'),
      '_posting',
    );
    const lengths = await readPrimitiveColumn(reader, '_length', 'uint32');
    const maxScores = await readPrimitiveColumn(reader, '_max_score', 'float');
    if (postingLists.length !== lengths.length || postingLists.length !== maxScores.length) {
      throw new LanceError('CORRUPT_FILE', 'FTS posting columns have different lengths');
    }
    if (maxScores.some((score) => typeof score !== 'number' || Number.isNaN(score) || score < 0)) {
      throw new LanceError('CORRUPT_FILE', 'FTS posting maximum scores contain an invalid value');
    }
    const encodedPositions = withPosition && includePositions
      ? await readPrimitiveColumn(reader, '_compressed_position', 'large_binary')
      : undefined;
    const positionOffsets = withPosition && includePositions
      ? await readUint32Lists(
        reader,
        primitiveListFieldIndex(reader, '_position_block_offset', 'uint32'),
        '_position_block_offset',
      )
      : undefined;
    if (encodedPositions !== undefined && encodedPositions.length !== postingLists.length) {
      throw new LanceError('CORRUPT_FILE', 'FTS compressed position rows do not match the posting file');
    }
    if (positionOffsets !== undefined && positionOffsets.length !== postingLists.length) {
      throw new LanceError('CORRUPT_FILE', 'FTS position offset rows do not match the posting file');
    }

    for (const token of queryTerms) {
      const tokenId = tokenData.idByToken.get(token);
      if (tokenId === undefined) continue;
      const length = uint32Value(lengths[tokenId], 'FTS posting length');
      const decoded = decodeLanceFtsPostingList(postingLists[tokenId]!, length, formatVersion, blockSize);
      const tokenPostings = new Map<bigint, number>();
      for (const posting of decoded) {
        if (posting.documentId >= docs.rowIdByDocumentId.length) {
          throw new LanceError('CORRUPT_FILE', 'FTS posting references a missing document ordinal');
        }
        const rowId = docs.rowIdByDocumentId[posting.documentId]!;
        if (tokenPostings.has(rowId)) throw new LanceError('CORRUPT_FILE', 'FTS posting list contains duplicate row IDs');
        tokenPostings.set(rowId, posting.frequency);
      }
      postingsByToken.set(token, tokenPostings);

      if (encodedPositions !== undefined && positionOffsets !== undefined) {
        const encoded = encodedPositions[tokenId];
        if (!(encoded instanceof Uint8Array)) {
          throw new LanceError('CORRUPT_FILE', 'FTS compressed position column contains a non-binary value');
        }
        const decodedPositions = decodeLanceFtsPositionBlocks(
          encoded,
          positionOffsets[tokenId]!,
          decoded.map((posting) => posting.frequency),
          blockSize,
          positionsCodec,
        );
        const tokenPositions = new Map<bigint, readonly number[]>();
        for (let index = 0; index < decoded.length; index += 1) {
          const rowId = docs.rowIdByDocumentId[decoded[index]!.documentId]!;
          const tokenPositionsForRow = decodedPositions[index]!;
          if (tokenPositionsForRow.length !== decoded[index]!.frequency) {
            throw new LanceError('CORRUPT_FILE', 'FTS posting positions do not match their frequency');
          }
          tokenPositions.set(rowId, tokenPositionsForRow);
        }
        positionsByToken.set(token, tokenPositions);
      }
    }
  });
  return { documentLengths: docs.documentLengths, postingsByToken, positionsByToken };
}

/** Loads the legacy Arrow-token, plain-posting FTS layout used by format V1. */
export async function readLanceFtsV1Index(
  storage: LanceStorage,
  manifest: LanceManifest,
  indexMetadata: LanceIndexMetadata,
  queryTexts: readonly string[],
  options: ReadFtsIndexOptions = {},
): Promise<LanceFtsIndexSearchData> {
  if (!isLanceInvertedIndexDetails(indexMetadata.details?.typeUrl)) {
    throw new LanceError('INVALID_ARGUMENT', 'Index metadata is not a Lance inverted index');
  }
  if (indexMetadata.indexVersion !== 0 || indexMetadata.indexFeatureFlags !== 0n) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'This FTS index layout is not supported by the V1 reader');
  }
  const metadataPath = requiredIndexFile(indexMetadata, 'metadata.lance');
  const fileMetadata = await withReader(storage, manifest, indexMetadata, metadataPath, options, async (reader) => ({
    values: reader.schema.metadata,
    numRows: reader.numRows,
  }));
  if (fileMetadata.numRows !== 1n) throw new LanceError('CORRUPT_FILE', 'FTS metadata file must contain one row');
  if (requiredSchemaText(fileMetadata.values, 'token_set_format') !== 'arrow' ||
      requiredSchemaText(fileMetadata.values, 'posting_tail_codec') !== 'fixed32_v1' ||
      requiredSchemaText(fileMetadata.values, 'format_version') !== '1') {
    throw new LanceError('UNSUPPORTED_FEATURE', 'This FTS index does not use the supported V1 posting layout');
  }
  const paramsText = requiredSchemaText(fileMetadata.values, 'params');
  const params = parseJsonObject(paramsText, 'FTS tokenizer parameters');
  const withPosition = params.with_position ?? false;
  if (typeof withPosition !== 'boolean') {
    throw new LanceError('CORRUPT_FILE', 'FTS tokenizer parameter with_position must be a boolean');
  }
  const tokenizer = parseTokenizer(paramsText);
  const queryTerms = [...new Set(queryTexts.flatMap((queryText) =>
    tokenizeLanceBaseText(queryText, tokenizer).map((token) => token.text)))];
  const partitions = parsePartitions(requiredSchemaText(fileMetadata.values, 'partitions'));
  const queryTermSet = new Set(queryTerms);
  const documentLengths = new Map<bigint, number>();
  const postingsByToken = new Map<string, Map<bigint, number>>();
  const positionsByToken = new Map<string, Map<bigint, readonly number[]>>();
  for (const partition of partitions) {
    options.signal?.throwIfAborted();
    const data = await readPartition(
      storage,
      manifest,
      indexMetadata,
      partition,
      queryTermSet,
      withPosition,
      options.includePositions ?? false,
      options,
    );
    for (const [rowId, length] of data.documentLengths) {
      if (documentLengths.has(rowId)) throw new LanceError('CORRUPT_FILE', 'FTS partitions contain duplicate document row IDs');
      documentLengths.set(rowId, length);
    }
    for (const [token, values] of data.postingsByToken) {
      const posting = postingsByToken.get(token) ?? new Map<bigint, number>();
      for (const [rowId, frequency] of values) {
        if (posting.has(rowId)) throw new LanceError('CORRUPT_FILE', 'FTS partitions contain duplicate token postings');
        posting.set(rowId, frequency);
      }
      postingsByToken.set(token, posting);
    }
    for (const [token, values] of data.positionsByToken) {
      const positions = positionsByToken.get(token) ?? new Map<bigint, readonly number[]>();
      for (const [rowId, tokenPositions] of values) {
        if (positions.has(rowId)) throw new LanceError('CORRUPT_FILE', 'FTS partitions contain duplicate token positions');
        positions.set(rowId, tokenPositions);
      }
      positionsByToken.set(token, positions);
    }
  }
  const coveredFragments = new Set(
    parseLanceRoaringDeletionVector(indexMetadata.fragmentBitmap, 0x1_0000_0000n).values(),
  );
  const indexRows = translateFtsIndexRows(
    { documentLengths, postingsByToken, positionsByToken },
    indexMetadata.localFragmentAliases,
    coveredFragments,
  );
  return {
    tokenizer,
    queryTerms,
    coveredFragments,
    documentLengths: indexRows.documentLengths,
    postingsByToken: indexRows.postingsByToken,
    positionsAvailable: withPosition,
    positionsByToken: indexRows.positionsByToken,
  };
}

/** Loads Lance FTS posting formats 1 through 3. */
export async function readLanceFtsIndex(
  storage: LanceStorage,
  manifest: LanceManifest,
  indexMetadata: LanceIndexMetadata,
  queryTexts: readonly string[],
  options: ReadFtsIndexOptions = {},
): Promise<LanceFtsIndexSearchData> {
  if (!isLanceInvertedIndexDetails(indexMetadata.details?.typeUrl)) {
    throw new LanceError('INVALID_ARGUMENT', 'Index metadata is not a Lance inverted index');
  }
  if (indexMetadata.indexFeatureFlags !== 0n) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'This FTS index uses unsupported index metadata versions or features');
  }
  const metadataPath = requiredIndexFile(indexMetadata, 'metadata.lance');
  const fileMetadata = await withReader(storage, manifest, indexMetadata, metadataPath, options, async (reader) => ({
    values: reader.schema.metadata,
    numRows: reader.numRows,
  }));
  if (fileMetadata.numRows !== 1n) throw new LanceError('CORRUPT_FILE', 'FTS metadata file must contain one row');
  const formatText = requiredSchemaText(fileMetadata.values, 'format_version');
  if (formatText === '1') return readLanceFtsV1Index(storage, manifest, indexMetadata, queryTexts, options);
  if (formatText !== '2' && formatText !== '3') {
    throw new LanceError('UNSUPPORTED_FEATURE', `FTS posting format version ${formatText} is not supported`);
  }
  const validIndexVersions = formatText === '3' ? [3] : [0, 2];
  if (!validIndexVersions.includes(indexMetadata.indexVersion)) {
    throw new LanceError('CORRUPT_FILE', 'FTS index version does not match its posting format version');
  }
  const tokenSetFormat = requiredSchemaText(fileMetadata.values, 'token_set_format');
  if ((tokenSetFormat !== 'arrow' && tokenSetFormat !== 'fst') ||
      requiredSchemaText(fileMetadata.values, 'posting_tail_codec') !== 'varint_delta_v1') {
    throw new LanceError('UNSUPPORTED_FEATURE', 'This FTS index does not use a supported token or posting format');
  }
  const formatVersion = Number(formatText) as LanceFtsPostingFormatVersion;
  const blockSizeText = requiredSchemaText(fileMetadata.values, 'posting_block_size');
  const blockSizeValue = Number(blockSizeText);
  if ((blockSizeValue !== 128 && blockSizeValue !== 256) ||
      (formatVersion === 2 && blockSizeValue !== 128)) {
    throw new LanceError('CORRUPT_FILE', 'FTS posting block size is incompatible with its format version');
  }
  const blockSize = blockSizeValue as 128 | 256;
  const paramsText = requiredSchemaText(fileMetadata.values, 'params');
  const params = parseJsonObject(paramsText, 'FTS tokenizer parameters');
  const withPosition = params.with_position ?? false;
  if (typeof withPosition !== 'boolean') {
    throw new LanceError('CORRUPT_FILE', 'FTS tokenizer parameter with_position must be a boolean');
  }
  if (withPosition && requiredSchemaText(fileMetadata.values, 'positions_layout') !== 'shared_stream_v2') {
    throw new LanceError('UNSUPPORTED_FEATURE', 'FTS shared positions use an unsupported layout or codec');
  }
  const positionsCodec = withPosition ? requiredSchemaText(fileMetadata.values, 'positions_codec') : 'varint_doc_delta_v2';
  if (positionsCodec !== 'varint_doc_delta_v2' && positionsCodec !== 'packed_delta_v1') {
    throw new LanceError('UNSUPPORTED_FEATURE', 'FTS shared positions use an unsupported layout or codec');
  }
  const tokenizer = parseTokenizer(paramsText);
  const queryTerms = [...new Set(queryTexts.flatMap((queryText) =>
    tokenizeLanceBaseText(queryText, tokenizer).map((token) => token.text)))];
  const partitions = parsePartitions(requiredSchemaText(fileMetadata.values, 'partitions'));
  const queryTermSet = new Set(queryTerms);
  const documentLengths = new Map<bigint, number>();
  const postingsByToken = new Map<string, Map<bigint, number>>();
  const positionsByToken = new Map<string, Map<bigint, readonly number[]>>();
  for (const partition of partitions) {
    options.signal?.throwIfAborted();
    const data = await readModernPartition(
      storage,
      manifest,
      indexMetadata,
      partition,
      queryTermSet,
      withPosition,
      options.includePositions ?? false,
      formatVersion,
      blockSize,
      tokenSetFormat,
      positionsCodec,
      options,
    );
    for (const [rowId, length] of data.documentLengths) {
      if (documentLengths.has(rowId)) throw new LanceError('CORRUPT_FILE', 'FTS partitions contain duplicate document row IDs');
      documentLengths.set(rowId, length);
    }
    for (const [token, values] of data.postingsByToken) {
      const posting = postingsByToken.get(token) ?? new Map<bigint, number>();
      for (const [rowId, frequency] of values) {
        if (posting.has(rowId)) throw new LanceError('CORRUPT_FILE', 'FTS partitions contain duplicate token postings');
        posting.set(rowId, frequency);
      }
      postingsByToken.set(token, posting);
    }
    for (const [token, values] of data.positionsByToken) {
      const positions = positionsByToken.get(token) ?? new Map<bigint, readonly number[]>();
      for (const [rowId, tokenPositions] of values) {
        if (positions.has(rowId)) throw new LanceError('CORRUPT_FILE', 'FTS partitions contain duplicate token positions');
        positions.set(rowId, tokenPositions);
      }
      positionsByToken.set(token, positions);
    }
  }
  const coveredFragments = new Set(
    parseLanceRoaringDeletionVector(indexMetadata.fragmentBitmap, 0x1_0000_0000n).values(),
  );
  const indexRows = translateFtsIndexRows(
    { documentLengths, postingsByToken, positionsByToken },
    indexMetadata.localFragmentAliases,
    coveredFragments,
  );
  return {
    tokenizer,
    queryTerms,
    coveredFragments,
    documentLengths: indexRows.documentLengths,
    postingsByToken: indexRows.postingsByToken,
    positionsAvailable: withPosition,
    positionsByToken: indexRows.positionsByToken,
  };
}
