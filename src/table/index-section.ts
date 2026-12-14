import { LanceError } from '../errors.js';
import {
  asBytes,
  asInteger,
  asString,
  readPackedVarints,
  readProtoFields,
  type ProtoField,
} from '../protobuf/wire.js';
import { readExact, type RandomAccessFile } from '../io/random-access-file.js';

export interface LanceIndexFile {
  readonly path: string;
  readonly sizeBytes: bigint;
  readonly fileMetadataSizeBytes: bigint;
}

export interface LanceIndexDetails {
  readonly typeUrl: string;
  readonly value: Uint8Array;
}

export interface LanceIndexMetadata {
  readonly uuid: Uint8Array;
  readonly fields: readonly number[];
  readonly name: string;
  readonly datasetVersion: bigint;
  readonly fragmentBitmap: Uint8Array;
  readonly details?: LanceIndexDetails;
  readonly indexVersion: number;
  readonly createdAt?: bigint;
  readonly baseId?: number;
  readonly localFragmentAliases: ReadonlyMap<number, number>;
  readonly files: readonly LanceIndexFile[];
  readonly coveringFields: readonly number[];
  readonly indexFeatureFlags: bigint;
  readonly metadata: ReadonlyMap<string, string>;
}

export interface LanceIndexSection {
  readonly indices: readonly LanceIndexMetadata[];
}

function readRepeatedInt32(fields: readonly ProtoField[], number: number): number[] {
  const values: number[] = [];
  for (const field of fields) {
    if (field.number !== number) continue;
    if (field.wireType === 0) {
      values.push(Number(BigInt.asIntN(32, asInteger(field, 'index field id'))));
    } else if (field.wireType === 2) {
      values.push(...readPackedVarints(asBytes(field, 'packed index field ids'))
        .map((value) => Number(BigInt.asIntN(32, value))));
    } else {
      throw new LanceError('CORRUPT_FILE', 'Index field list has an invalid wire type');
    }
  }
  return values;
}

function readStringMapEntry(bytes: Uint8Array): [string, string] {
  let key = '';
  let value = '';
  for (const field of readProtoFields(bytes)) {
    if (field.number === 1) key = asString(field, 'index metadata key');
    else if (field.number === 2) value = asString(field, 'index metadata value');
  }
  return [key, value];
}

function readStringMap(fields: readonly ProtoField[], number: number): Map<string, string> {
  const result = new Map<string, string>();
  for (const field of fields) {
    if (field.number === number) {
      const [key, value] = readStringMapEntry(asBytes(field, 'index metadata entry'));
      result.set(key, value);
    }
  }
  return result;
}

function readIndexFile(bytes: Uint8Array): LanceIndexFile {
  let path = '';
  let sizeBytes = 0n;
  let fileMetadataSizeBytes = 0n;
  for (const field of readProtoFields(bytes)) {
    if (field.number === 1) path = asString(field, 'index file path');
    else if (field.number === 2) sizeBytes = asInteger(field, 'index file size');
    else if (field.number === 3) {
      fileMetadataSizeBytes = asInteger(field, 'index file metadata size');
    }
  }
  return { path, sizeBytes, fileMetadataSizeBytes };
}

function readLocalFragmentAlias(bytes: Uint8Array): [number, number] {
  let localFragmentId = 0n;
  let committedFragmentId = 0n;
  for (const field of readProtoFields(bytes)) {
    if (field.number === 1) localFragmentId = asInteger(field, 'local index fragment id');
    else if (field.number === 2) committedFragmentId = asInteger(field, 'committed index fragment id');
  }
  const maximum = 0xffff_ffffn;
  if (localFragmentId >= maximum || committedFragmentId >= maximum) {
    throw new LanceError('CORRUPT_FILE', 'Local index fragment aliases must be below the reserved uint32 maximum');
  }
  return [Number(localFragmentId), Number(committedFragmentId)];
}

function readLocalFragmentAliases(fields: readonly ProtoField[]): ReadonlyMap<number, number> {
  const aliases = new Map<number, number>();
  for (const field of fields) {
    if (field.number === 14) {
      const [localFragmentId, committedFragmentId] = readLocalFragmentAlias(
        asBytes(field, 'local index fragment alias'),
      );
      aliases.set(localFragmentId, committedFragmentId);
    }
  }
  const committedFragmentIds = new Set<number>();
  for (const committedFragmentId of aliases.values()) {
    if (committedFragmentIds.has(committedFragmentId)) {
      throw new LanceError('CORRUPT_FILE', 'Local index fragment aliases resolve to duplicate committed fragments');
    }
    committedFragmentIds.add(committedFragmentId);
  }
  return aliases;
}

function readAny(bytes: Uint8Array): LanceIndexDetails {
  let typeUrl = '';
  let value: Uint8Array<ArrayBufferLike> = new Uint8Array(0);
  for (const field of readProtoFields(bytes)) {
    if (field.number === 1) typeUrl = asString(field, 'index details type URL');
    else if (field.number === 2) value = asBytes(field, 'index details value');
  }
  if (typeUrl.length === 0) {
    throw new LanceError('CORRUPT_FILE', 'Index details have no type URL');
  }
  return { typeUrl, value };
}

function readUuid(bytes: Uint8Array): Uint8Array {
  for (const field of readProtoFields(bytes)) {
    if (field.number === 1) {
      const value = asBytes(field, 'index UUID');
      if (value.byteLength !== 16) {
        throw new LanceError('CORRUPT_FILE', 'Index UUID must contain 16 bytes');
      }
      return value;
    }
  }
  throw new LanceError('CORRUPT_FILE', 'Index metadata has no UUID');
}

function readIndexMetadata(bytes: Uint8Array): LanceIndexMetadata {
  const fields = readProtoFields(bytes);
  let uuid: Uint8Array | undefined;
  let name = '';
  let datasetVersion = 0n;
  let fragmentBitmap: Uint8Array<ArrayBufferLike> = new Uint8Array(0);
  let details: LanceIndexDetails | undefined;
  let indexVersion = 0;
  let createdAt: bigint | undefined;
  let baseId: number | undefined;
  let indexFeatureFlags = 0n;
  const files: LanceIndexFile[] = [];
  for (const field of fields) {
    if (field.number === 1) uuid = readUuid(asBytes(field, 'index UUID message'));
    else if (field.number === 3) name = asString(field, 'index name');
    else if (field.number === 4) datasetVersion = asInteger(field, 'index dataset version');
    else if (field.number === 5) fragmentBitmap = asBytes(field, 'index fragment bitmap');
    else if (field.number === 6) details = readAny(asBytes(field, 'index details'));
    else if (field.number === 7) indexVersion = Number(BigInt.asIntN(32, asInteger(field, 'index version')));
    else if (field.number === 8) createdAt = asInteger(field, 'index creation time');
    else if (field.number === 9) baseId = Number(asInteger(field, 'index base id'));
    else if (field.number === 10) files.push(readIndexFile(asBytes(field, 'index file')));
    else if (field.number === 15) indexFeatureFlags = asInteger(field, 'index feature flags');
  }
  if (uuid === undefined) {
    throw new LanceError('CORRUPT_FILE', 'Index metadata has no UUID');
  }
  return {
    uuid,
    fields: readRepeatedInt32(fields, 2),
    name,
    datasetVersion,
    fragmentBitmap,
    ...(details === undefined ? {} : { details }),
    indexVersion,
    ...(createdAt === undefined ? {} : { createdAt }),
    ...(baseId === undefined ? {} : { baseId }),
    localFragmentAliases: readLocalFragmentAliases(fields),
    files,
    coveringFields: readRepeatedInt32(fields, 11),
    indexFeatureFlags,
    metadata: readStringMap(fields, 13),
  };
}

export function translateLanceIndexFragmentId(
  aliases: ReadonlyMap<number, number>,
  fragmentId: bigint,
): bigint {
  if (fragmentId < 0n || fragmentId >= 0xffff_ffffn) return fragmentId;
  return BigInt(aliases.get(Number(fragmentId)) ?? Number(fragmentId));
}

export function translateLanceIndexRowAddress(
  aliases: ReadonlyMap<number, number>,
  rowAddress: bigint,
): bigint {
  const fragmentId = rowAddress >> 32n;
  const rowOffset = rowAddress & 0xffff_ffffn;
  return (translateLanceIndexFragmentId(aliases, fragmentId) << 32n) | rowOffset;
}

export function validateLanceIndexAliases(
  indices: readonly LanceIndexMetadata[],
  readerFeatureFlags: bigint,
  writerFeatureFlags: bigint,
): void {
  const aliasFlag = 1n << 20n;
  for (const metadata of indices) {
    if (metadata.localFragmentAliases.size === 0) continue;
    if ((readerFeatureFlags & aliasFlag) === 0n || (writerFeatureFlags & aliasFlag) === 0n) {
      throw new LanceError('CORRUPT_FILE', 'Local index fragment aliases require matching reader and writer feature flags');
    }
  }
}

export function validateLanceIndexFeatures(
  indices: readonly LanceIndexMetadata[],
  readerFeatureFlags: bigint,
  writerFeatureFlags: bigint,
): void {
  const coveringColumnsFlag = 1n << 7n;
  const independentCoveringFieldsFlag = 1n << 13n;
  const indexFeatureFlagsFlag = 1n << 24n;
  const hasIndependentCoveringFields = (readerFeatureFlags & independentCoveringFieldsFlag) !== 0n ||
    (writerFeatureFlags & independentCoveringFieldsFlag) !== 0n;
  if (hasIndependentCoveringFields &&
      ((readerFeatureFlags & coveringColumnsFlag) === 0n ||
        (writerFeatureFlags & coveringColumnsFlag) === 0n)) {
    throw new LanceError('CORRUPT_FILE', 'Independent index covering fields require paired covering-column flags');
  }

  const coveringIndex = indices.find((metadata) => metadata.coveringFields.length > 0);
  if (coveringIndex !== undefined) {
    if ((readerFeatureFlags & coveringColumnsFlag) === 0n ||
        (writerFeatureFlags & coveringColumnsFlag) === 0n) {
      throw new LanceError('CORRUPT_FILE', 'Index covering fields require paired covering-column flags');
    }
    throw new LanceError('UNSUPPORTED_FEATURE', 'Lance index covering columns are not supported');
  }

  const indexWithFeatures = indices.find((metadata) => metadata.indexFeatureFlags !== 0n);
  if (indexWithFeatures !== undefined) {
    if ((readerFeatureFlags & indexFeatureFlagsFlag) === 0n ||
        (writerFeatureFlags & indexFeatureFlagsFlag) === 0n) {
      throw new LanceError('CORRUPT_FILE', 'Index feature flags require paired manifest feature flags');
    }
    throw new LanceError(
      'UNSUPPORTED_FEATURE',
      `Lance index requires unsupported feature flags 0x${indexWithFeatures.indexFeatureFlags.toString(16)}`,
    );
  }
}

export function parseLanceIndexSection(bytes: Uint8Array): LanceIndexSection {
  const indices: LanceIndexMetadata[] = [];
  for (const field of readProtoFields(bytes)) {
    if (field.number === 1) indices.push(readIndexMetadata(asBytes(field, 'index metadata')));
  }
  return { indices };
}

export async function readLanceIndexSection(
  file: RandomAccessFile,
  position: bigint,
  options: { readonly signal?: AbortSignal; readonly maxBytes?: number } = {},
): Promise<LanceIndexSection> {
  if (position < 0n || position + 4n > file.size) {
    throw new LanceError('CORRUPT_FILE', 'Index section position is outside the manifest file');
  }
  const prefix = await readExact(file, position, 4, options.signal);
  const length = new DataView(prefix.buffer, prefix.byteOffset, prefix.byteLength).getUint32(0, true);
  const maximum = options.maxBytes ?? 512 * 1024 * 1024;
  if (!Number.isSafeInteger(maximum) || maximum < 0 || length > maximum) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Index section exceeds the configured read limit');
  }
  if (position + 4n + BigInt(length) > file.size) {
    throw new LanceError('CORRUPT_FILE', 'Index section extends past the manifest file');
  }
  const bytes = await readExact(file, position + 4n, length, options.signal);
  return parseLanceIndexSection(bytes);
}
