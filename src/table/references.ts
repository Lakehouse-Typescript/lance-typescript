import { LanceError } from '../errors.js';
import type { LanceStorage } from '../io/storage.js';
import type { LanceExternalManifestStore } from './external-manifest-store.js';
import { readExact } from '../io/random-access-file.js';

const MAX_REFERENCE_METADATA_BYTES = 1024 * 1024;
const MAX_VERSION = 0xffff_ffff_ffff_ffffn;

export interface LanceResolvedDatasetReference {
  readonly branch: string;
  readonly manifestPrefix: string;
  readonly version?: bigint;
  readonly tag?: string;
}

export interface LanceTagMetadata {
  readonly branch?: string;
  readonly version: bigint;
  readonly createdAt?: string;
  readonly updatedAt?: string;
  readonly manifestSize: number;
  readonly metadata: Readonly<Record<string, string>>;
}

export interface LanceTag extends LanceTagMetadata {
  readonly name: string;
}

export interface LanceBranchMetadata {
  readonly parentBranch?: string;
  readonly parentVersion: bigint;
  readonly createAt: number;
  readonly manifestSize: number;
  readonly metadata: Readonly<Record<string, string>>;
}

export interface LanceBranch extends LanceBranchMetadata {
  readonly name: string;
}

interface DatasetReferenceOptions {
  readonly branch?: string;
  readonly tag?: string;
  readonly version?: bigint;
  readonly externalManifestStore?: LanceExternalManifestStore;
}

function invalidReference(message: string): never {
  throw new LanceError('INVALID_ARGUMENT', message);
}

function corruptReference(message: string, cause?: unknown): never {
  throw new LanceError('CORRUPT_FILE', message, cause === undefined ? undefined : { cause });
}

export function validateLanceBranchName(name: string): string {
  if (typeof name !== 'string') invalidReference('Lance branch name must be a string');
  if (name === 'main') return name;
  if (name.length === 0 || name.startsWith('/') || name.endsWith('/') || name.includes('//') ||
      name.includes('..') || name.includes('\\') || name.endsWith('.lock') ||
      name.split('/').some((segment) => !/^[A-Za-z0-9._-]+$/u.test(segment))) {
    invalidReference(`Invalid Lance branch name ${JSON.stringify(name)}`);
  }
  return name;
}

export function validateLanceTagName(name: string): string {
  if (typeof name !== 'string') invalidReference('Lance tag name must be a string');
  if (name.length === 0 || !/^[A-Za-z0-9._-]+$/u.test(name) || name.startsWith('.') ||
      name.endsWith('.') || name.includes('..') || name.endsWith('.lock')) {
    invalidReference(`Invalid Lance tag name ${JSON.stringify(name)}`);
  }
  return name;
}

function isNotFound(error: unknown): boolean {
  if (error instanceof LanceError) return error.lanceCode === 'NOT_FOUND';
  return typeof error === 'object' && error !== null && 'code' in error &&
    (error.code === 'ENOENT' || error.code === 'NotFound' || error.code === 'NOT_FOUND');
}

function objectRecord(value: unknown, path: string): Record<string, unknown> {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) {
    corruptReference(`Lance reference metadata ${path} must contain a JSON object`);
  }
  return value as Record<string, unknown>;
}

function skipWhitespace(source: string, start: number): number {
  let index = start;
  while (index < source.length && /\s/u.test(source[index]!)) index += 1;
  return index;
}

function endOfJsonString(source: string, start: number): number {
  let index = start + 1;
  while (index < source.length) {
    if (source[index] === '\\') {
      index += 2;
    } else if (source[index] === '"') {
      return index + 1;
    } else {
      index += 1;
    }
  }
  return source.length;
}

function endOfJsonValue(source: string, start: number): number {
  let depth = 0;
  let inString = false;
  for (let index = start; index < source.length; index += 1) {
    const character = source[index]!;
    if (inString) {
      if (character === '\\') index += 1;
      else if (character === '"') inString = false;
    } else if (character === '"') {
      inString = true;
    } else if (character === '{' || character === '[') {
      depth += 1;
    } else if (character === '}' || character === ']') {
      if (depth === 0) return index;
      depth -= 1;
    } else if (character === ',' && depth === 0) {
      return index;
    }
  }
  return source.length;
}

function topLevelJsonValue(source: string, property: string): string | undefined {
  let index = skipWhitespace(source, 0);
  if (source[index] !== '{') return undefined;
  index += 1;
  let found: string | undefined;
  while (index < source.length) {
    index = skipWhitespace(source, index);
    if (source[index] === '}') break;
    if (source[index] !== '"') return undefined;
    const keyEnd = endOfJsonString(source, index);
    let key: unknown;
    try {
      key = JSON.parse(source.slice(index, keyEnd));
    } catch {
      return undefined;
    }
    index = skipWhitespace(source, keyEnd);
    if (source[index] !== ':') return undefined;
    const valueStart = skipWhitespace(source, index + 1);
    const valueEnd = endOfJsonValue(source, valueStart);
    if (key === property) {
      if (found !== undefined) corruptReference(`Lance reference metadata repeats ${property}`);
      found = source.slice(valueStart, valueEnd).trim();
    }
    index = skipWhitespace(source, valueEnd);
    if (source[index] === ',') index += 1;
    else if (source[index] !== '}') return undefined;
  }
  return found;
}

function parseUint64Property(source: string, property: string, path: string): bigint {
  const raw = topLevelJsonValue(source, property);
  if (raw === undefined || !/^(?:0|[1-9][0-9]*)$/u.test(raw)) {
    corruptReference(`Lance reference metadata ${path} requires an integer ${property}`);
  }
  const value = BigInt(raw);
  if (value < 1n || value > MAX_VERSION) {
    corruptReference(`Lance reference metadata ${path} has an out-of-range ${property}`);
  }
  return value;
}

function optionalString(record: Record<string, unknown>, key: string, path: string): string | undefined {
  const value = record[key];
  if (value === undefined) return undefined;
  if (typeof value !== 'string') corruptReference(`Lance reference metadata ${path} has an invalid ${key}`);
  return value;
}

function requiredNonNegativeSafeInteger(record: Record<string, unknown>, key: string, path: string): number {
  const value = record[key];
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < 0) {
    corruptReference(`Lance reference metadata ${path} requires a non-negative integer ${key}`);
  }
  return value;
}

function parseMetadataMap(value: unknown, path: string): Readonly<Record<string, string>> {
  if (value === undefined) return {};
  if (typeof value !== 'object' || value === null || Array.isArray(value) ||
      Object.values(value).some((entry) => typeof entry !== 'string')) {
    corruptReference(`Lance reference metadata ${path} has an invalid metadata map`);
  }
  return Object.fromEntries(Object.entries(value));
}

function isRfc3339Timestamp(value: string): boolean {
  const match = /^(\d{4})-(\d{2})-(\d{2})[Tt](\d{2}):(\d{2}):(\d{2})(?:\.\d+)?(?:[Zz]|([+-])(\d{2}):(\d{2}))$/u.exec(value);
  if (match === null) return false;
  const year = Number(match[1]);
  const month = Number(match[2]);
  const day = Number(match[3]);
  const hour = Number(match[4]);
  const minute = Number(match[5]);
  const second = Number(match[6]);
  const offsetHour = match[8] === undefined ? 0 : Number(match[8]);
  const offsetMinute = match[9] === undefined ? 0 : Number(match[9]);
  const leapYear = year % 4 === 0 && (year % 100 !== 0 || year % 400 === 0);
  const daysInMonth = [31, leapYear ? 29 : 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31][month - 1];
  return month >= 1 && month <= 12 && daysInMonth !== undefined && day >= 1 && day <= daysInMonth &&
    hour <= 23 && minute <= 59 && second <= 60 && offsetHour <= 23 && offsetMinute <= 59;
}

async function readReferenceObject(
  storage: LanceStorage,
  path: string,
): Promise<{ text: string; record: Record<string, unknown>; bytes: Uint8Array }> {
  let file;
  try {
    file = await storage.open(path);
  } catch (error) {
    if (isNotFound(error)) {
      throw new LanceError('NOT_FOUND', `Lance reference metadata ${path} was not found`, { cause: error });
    }
    throw error;
  }
  try {
    if (file.size < 0n || file.size > BigInt(MAX_REFERENCE_METADATA_BYTES)) {
      corruptReference(`Lance reference metadata ${path} exceeds the supported size`);
    }
    let text: string;
    let value: unknown;
    let bytes: Uint8Array;
    try {
      bytes = await readExact(file, 0n, Number(file.size));
      text = new TextDecoder('utf-8', { fatal: true }).decode(bytes);
      value = JSON.parse(text);
    } catch (error) {
      if (error instanceof LanceError) throw error;
      corruptReference(`Lance reference metadata ${path} is not valid UTF-8 JSON`, error);
    }
    return { text, record: objectRecord(value, path), bytes };
  } finally {
    await file.close?.();
  }
}

export async function readLanceBranchSnapshot(
  storage: LanceStorage,
  branch: string,
): Promise<{ readonly metadata: LanceBranchMetadata; readonly bytes: Uint8Array }> {
  validateLanceBranchName(branch);
  const path = `_refs/branches/${branch.replaceAll('/', '%2F')}.json`;
  const { text, record, bytes } = await readReferenceObject(storage, path);
  const parentBranch = record.parentBranch;
  let parsedParentBranch: string | undefined;
  if (parentBranch !== undefined && parentBranch !== null) {
    if (typeof parentBranch !== 'string') corruptReference(`Lance branch metadata ${path} has an invalid parentBranch`);
    parsedParentBranch = validateLanceBranchName(parentBranch);
  }
  return {
    metadata: {
      ...(parsedParentBranch === undefined || parsedParentBranch === 'main'
        ? {} : { parentBranch: parsedParentBranch }),
      parentVersion: parseUint64Property(text, 'parentVersion', path),
      createAt: requiredNonNegativeSafeInteger(record, 'createAt', path),
      manifestSize: requiredNonNegativeSafeInteger(record, 'manifestSize', path),
      metadata: parseMetadataMap(record.metadata, path),
    },
    bytes,
  };
}

export async function readLanceBranchMetadata(
  storage: LanceStorage,
  branch: string,
): Promise<LanceBranchMetadata> {
  return (await readLanceBranchSnapshot(storage, branch)).metadata;
}

export async function readLanceBranch(storage: LanceStorage, branch: string): Promise<LanceBranch> {
  return { name: validateLanceBranchName(branch), ...(await readLanceBranchMetadata(storage, branch)) };
}

export async function listLanceBranches(storage: LanceStorage): Promise<readonly LanceBranch[]> {
  const prefix = '_refs/branches/';
  const paths = await storage.list('_refs/branches');
  const names = paths
    .filter((path) => path.startsWith(prefix))
    .map((path) => path.slice(prefix.length))
    .filter((filename) => filename.endsWith('.json') && !filename.includes('/'))
    .map((filename) => {
      const encoded = filename.slice(0, -'.json'.length);
      try {
        return validateLanceBranchName(decodeURIComponent(encoded));
      } catch (error) {
        corruptReference(`Lance branch metadata has an invalid filename ${JSON.stringify(filename)}`, error);
      }
    });
  if (new Set(names).size !== names.length) {
    corruptReference('Lance branch metadata contains duplicate encoded names');
  }
  const branches = await Promise.all(names.map(async (name) => {
    try {
      return await readLanceBranch(storage, name);
    } catch (error) {
      if (isNotFound(error)) return undefined;
      throw error;
    }
  }));
  return branches.filter((branch): branch is LanceBranch => branch !== undefined)
    .sort((left, right) => left.name.localeCompare(right.name));
}

export async function readLanceTagSnapshot(
  storage: LanceStorage,
  tag: string,
): Promise<{ readonly metadata: LanceTagMetadata; readonly bytes: Uint8Array }> {
  validateLanceTagName(tag);
  const path = `_refs/tags/${tag}.json`;
  const { text, record, bytes } = await readReferenceObject(storage, path);
  const rawBranch = record.branch;
  let branch: string | undefined;
  if (rawBranch !== undefined && rawBranch !== null) {
    if (typeof rawBranch !== 'string') corruptReference(`Lance tag metadata ${path} has an invalid branch`);
    branch = validateLanceBranchName(rawBranch);
  }
  const createdAt = optionalString(record, 'createdAt', path);
  const updatedAt = optionalString(record, 'updatedAt', path);
  if ((createdAt !== undefined && !isRfc3339Timestamp(createdAt)) ||
      (updatedAt !== undefined && !isRfc3339Timestamp(updatedAt))) {
    corruptReference(`Lance tag metadata ${path} has an invalid timestamp`);
  }
  const manifestSize = requiredNonNegativeSafeInteger(record, 'manifestSize', path);
  const metadata = parseMetadataMap(record.metadata, path);
  return {
    metadata: {
      ...(branch === undefined ? {} : { branch }),
      version: parseUint64Property(text, 'version', path),
      ...(createdAt === undefined ? {} : { createdAt }),
      ...(updatedAt === undefined ? {} : { updatedAt }),
      manifestSize,
      metadata,
    },
    bytes,
  };
}

export async function readLanceTagMetadata(
  storage: LanceStorage,
  tag: string,
): Promise<LanceTagMetadata> {
  return (await readLanceTagSnapshot(storage, tag)).metadata;
}

export async function readLanceTag(storage: LanceStorage, tag: string): Promise<LanceTag> {
  const snapshot = await readLanceTagSnapshot(storage, tag);
  return { name: validateLanceTagName(tag), ...snapshot.metadata };
}

export async function listLanceTags(storage: LanceStorage): Promise<readonly LanceTag[]> {
  const prefix = '_refs/tags/';
  const paths = await storage.list('_refs/tags');
  const names = paths
    .filter((path) => path.startsWith(prefix))
    .map((path) => path.slice(prefix.length))
    .filter((name) => name.endsWith('.json') && !name.includes('/'))
    .map((name) => name.slice(0, -'.json'.length));
  for (const name of names) {
    try {
      validateLanceTagName(name);
    } catch (error) {
      corruptReference(`Lance tag metadata has an invalid filename ${JSON.stringify(name)}`, error);
    }
  }
  const tags = await Promise.all(names.map((name) => readLanceTag(storage, name)));
  return tags.sort((left, right) => left.name.localeCompare(right.name));
}

export async function resolveLanceDatasetReference(
  storage: LanceStorage,
  options: DatasetReferenceOptions,
): Promise<LanceResolvedDatasetReference> {
  if (options.tag !== undefined && (options.branch !== undefined || options.version !== undefined)) {
    invalidReference('A Lance tag cannot be combined with branch or version selection');
  }
  if (options.version !== undefined && (typeof options.version !== 'bigint' ||
      options.version < 1n || options.version > MAX_VERSION)) {
    invalidReference('Lance version must fit in uint64 and be positive');
  }

  const tag = options.tag === undefined ? undefined : validateLanceTagName(options.tag);
  let branch = options.branch === undefined ? 'main' : validateLanceBranchName(options.branch);
  let version = options.version;
  if (tag !== undefined) {
    const metadata = options.externalManifestStore?.getTagVersion === undefined
      ? await readLanceTagMetadata(storage, tag)
      : await options.externalManifestStore.getTagVersion(tag);
    branch = metadata.branch ?? 'main';
    version = metadata.version;
  }
  if (branch !== 'main' && options.externalManifestStore === undefined) {
    await readLanceBranchMetadata(storage, branch);
  }

  return {
    branch,
    manifestPrefix: branch === 'main' ? '_versions' : `tree/${branch}/_versions`,
    ...(version === undefined ? {} : { version }),
    ...(tag === undefined ? {} : { tag }),
  };
}
