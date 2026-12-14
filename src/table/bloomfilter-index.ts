import { LanceError } from '../errors.js';
import type { LanceCompressionCodecs } from '../file/compression.js';
import type { LanceFieldDescriptor, LanceSchemaDescriptor } from '../file/descriptor.js';
import { LanceFileReader } from '../file/reader.js';
import { writePrimitiveLanceFile, type LancePrimitiveColumnValue } from '../file/primitive-writer.js';
import type { LanceStorage } from '../io/storage.js';
import { concatBytes, encodeProtoBytes, encodeProtoInt32, encodeProtoString, encodeProtoUint } from '../protobuf/writer.js';
import { LanceDataset } from './dataset.js';
import { writeLanceRoaringDeletionVector } from './deletion-vector.js';
import type { LanceManifestDataFile } from './manifest.js';
import type { LanceIndexMetadata } from './index-section.js';
import {
  getLanceScalarIndexColumnMapping,
  openLanceScalarIndexColumnReader,
} from './scalar-index-reader.js';
import { LanceSplitBlockBloomFilter, lanceBloomHashValue } from './bloomfilter.js';

export interface LanceBloomFilterIndexSegment {
  readonly filePath: string;
  readonly fileContents: Uint8Array;
  readonly metadata: Uint8Array;
}

export interface BuildLanceBloomFilterIndexOptions {
  readonly compressionCodecs?: LanceCompressionCodecs;
  readonly enableUnstableFileVersion23?: boolean;
  readonly signal?: AbortSignal;
}

export interface LanceBloomFilterParameters {
  readonly numberOfItems: number;
  readonly probability: number;
}

export interface ReadLanceBloomFilterParametersOptions {
  readonly compressionCodecs?: LanceCompressionCodecs;
  readonly enableUnstableFileVersion23?: boolean;
  readonly signal?: AbortSignal;
}

interface BloomFilterZone {
  readonly fragmentId: bigint;
  readonly start: bigint;
  readonly length: bigint;
  readonly hasNull: boolean;
  readonly filter: Uint8Array;
}

const SUPPORTED_BLOOM_FILTER_TYPES = new Set([
  'int8', 'int16', 'int32', 'int64', 'uint8', 'uint16', 'uint32', 'uint64',
  'float', 'double', 'string', 'large_string', 'binary', 'large_binary',
  'date32:day', 'date64:ms', 'time32:s', 'time32:ms', 'time64:us', 'time64:ns',
]);

function normalizedDataPath(path: string): string {
  if (path.length === 0 || path.includes('\\') || path.startsWith('/') ||
      path.split('/').some((segment) => segment.length === 0 || segment === '.' || segment === '..')) {
    throw new LanceError('CORRUPT_FILE', 'Data file path is not a normalized relative POSIX path');
  }
  return path;
}

function indexUuidPath(uuid: Uint8Array): string {
  if (uuid.byteLength !== 16) throw new LanceError('CORRUPT_FILE', 'Index UUID must contain 16 bytes');
  const hex = Array.from(uuid, (value) => value.toString(16).padStart(2, '0')).join('');
  return `${hex.slice(0, 8)}-${hex.slice(8, 12)}-${hex.slice(12, 16)}-${hex.slice(16, 20)}-${hex.slice(20)}`;
}

function normalizedIndexPath(path: string): boolean {
  return path.length > 0 && !path.startsWith('/') && !path.includes('\\') &&
    path.split('/').every((segment) => segment.length > 0 && segment !== '.' && segment !== '..');
}

/** Reads Bloom Filter build settings stored in a v0 segment's Lance file footer. */
export async function readLanceBloomFilterParameters(
  dataset: LanceDataset,
  metadata: LanceIndexMetadata,
  options: ReadLanceBloomFilterParametersOptions = {},
): Promise<LanceBloomFilterParameters> {
  const entry = metadata.files.find((file) => file.path.endsWith('bloomfilter.lance'));
  if (entry === undefined || !normalizedIndexPath(entry.path)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Bloom Filter file is unavailable for rebuilding');
  }
  const uuid = indexUuidPath(metadata.uuid);
  let file;
  if (metadata.baseId === undefined) {
    file = await dataset.storage.open(`_indices/${uuid}/${entry.path}`);
  } else {
    const base = dataset.manifest.basePaths.find((candidate) => candidate.id === metadata.baseId);
    if (base === undefined || dataset.storage.openBasePath === undefined) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Bloom Filter base path is unavailable for rebuilding');
    }
    file = await dataset.storage.openBasePath(
      base.path,
      base.isDatasetRoot ? `_indices/${uuid}/${entry.path}` : `${uuid}/${entry.path}`,
    );
  }
  try {
    const reader = await LanceFileReader.open(file, {
      ...(options.signal === undefined ? {} : { signal: options.signal }),
      ...(options.compressionCodecs === undefined ? {} : { compressionCodecs: options.compressionCodecs }),
      ...(options.enableUnstableFileVersion23 === undefined
        ? {}
        : { enableUnstableFileVersion23: options.enableUnstableFileVersion23 }),
    });
    const decode = (key: string): string | undefined => {
      const value = reader.schema.metadata.get(key);
      return value === undefined ? undefined : new TextDecoder().decode(value);
    };
    const rawNumberOfItems = Number(decode('bloomfilter_item'));
    const rawProbability = Number(decode('bloomfilter_probability'));
    return {
      numberOfItems: Number.isSafeInteger(rawNumberOfItems) && rawNumberOfItems > 0
        ? rawNumberOfItems
        : 8192,
      probability: Number.isFinite(rawProbability) && rawProbability > 0 && rawProbability < 1
        ? rawProbability
        : 0.00057,
    };
  } finally {
    await file.close?.();
  }
}

function openDataFile(storage: LanceStorage, dataset: LanceDataset, dataFile: LanceManifestDataFile) {
  const path = normalizedDataPath(dataFile.path);
  if (dataFile.baseId === undefined) return storage.open(`data/${path}`);
  const base = dataset.manifest.basePaths.find((candidate) => candidate.id === dataFile.baseId);
  if (base === undefined) {
    throw new LanceError('CORRUPT_FILE', `Data file references missing base path ${dataFile.baseId}`);
  }
  if (storage.openBasePath === undefined) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Storage adapter does not support external Lance base paths');
  }
  return storage.openBasePath(base.path, base.isDatasetRoot ? `data/${path}` : path);
}

function metadataField(id: number, name: string, logicalType: string): LanceFieldDescriptor {
  return {
    id,
    parentId: -1,
    name,
    logicalType,
    nullable: false,
    kind: 'leaf',
    metadata: new Map(),
  };
}

function bloomFilterSchema(parameters: LanceBloomFilterParameters): LanceSchemaDescriptor {
  const encode = new TextEncoder();
  return {
    fields: [
      metadataField(0, 'fragment_id', 'uint64'),
      metadataField(1, 'zone_start', 'uint64'),
      metadataField(2, 'zone_length', 'uint64'),
      metadataField(3, 'has_null', 'bool'),
      metadataField(4, 'bloom_filter_data', 'binary'),
    ],
    metadata: new Map([
      ['bloomfilter_item', encode.encode(String(parameters.numberOfItems))],
      ['bloomfilter_probability', encode.encode(String(parameters.probability))],
    ]),
  };
}

function encodeIndexFile(path: string, sizeBytes: bigint): Uint8Array {
  return concatBytes([encodeProtoString(1, path), encodeProtoUint(2, sizeBytes), encodeProtoUint(3, 0n)]);
}

function encodeBloomFilterMetadata(input: {
  readonly uuid: Uint8Array;
  readonly fieldId: number;
  readonly name: string;
  readonly datasetVersion: bigint;
  readonly fragmentBitmap: Uint8Array;
  readonly fileSizeBytes: bigint;
}): Uint8Array {
  const details = concatBytes([
    encodeProtoString(1, 'type.googleapis.com/lance.index.pb.BloomFilterIndexDetails'),
    encodeProtoBytes(2, new Uint8Array(0)),
  ]);
  return concatBytes([
    encodeProtoBytes(1, encodeProtoBytes(1, input.uuid)),
    encodeProtoInt32(2, input.fieldId),
    encodeProtoString(3, input.name),
    encodeProtoUint(4, input.datasetVersion),
    encodeProtoBytes(5, input.fragmentBitmap),
    encodeProtoBytes(6, details),
    encodeProtoUint(7, 0n),
    encodeProtoUint(8, BigInt(Date.now())),
    encodeProtoBytes(10, encodeIndexFile('bloomfilter.lance', input.fileSizeBytes)),
  ]);
}

function supportedBloomFilterType(logicalType: string): boolean {
  return SUPPORTED_BLOOM_FILTER_TYPES.has(logicalType) || logicalType.startsWith('timestamp:');
}

export function lanceBloomFilterIndexName(field: LanceFieldDescriptor): string {
  return `${field.name}_idx`;
}

export async function buildLanceBloomFilterIndexSegment(
  storage: LanceStorage,
  dataset: LanceDataset,
  field: LanceFieldDescriptor,
  input: {
    readonly uuid: { readonly text: string; readonly bytes: Uint8Array };
    readonly name: string;
  } & LanceBloomFilterParameters,
  options: BuildLanceBloomFilterIndexOptions,
): Promise<LanceBloomFilterIndexSegment> {
  if (!supportedBloomFilterType(field.logicalType)) {
    throw new LanceError('UNSUPPORTED_FEATURE', `Bloom Filter creation does not support field type ${field.logicalType}`);
  }
  const zones: BloomFilterZone[] = [];
  const coveredFragments: bigint[] = [];
  const zoneSize = BigInt(input.numberOfItems);

  for (const fragment of dataset.manifest.fragments) {
    options.signal?.throwIfAborted();
    if (fragment.id > 0xffff_ffffn || fragment.physicalRows > 0x1_0000_0000n) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Bloom Filter row addresses require uint32 fragment and row offsets');
    }
    if (fragment.overlays.length > 0) continue;
    const matchingFiles = fragment.files.filter((dataFile) => dataFile.fieldIds.includes(field.id));
    if (matchingFiles.length > 1) {
      throw new LanceError('CORRUPT_FILE', `Fragment ${fragment.id} maps field ${field.id} more than once`);
    }
    const dataFile = matchingFiles[0];
    if (dataFile === undefined) {
      if (!field.nullable) {
        throw new LanceError('CORRUPT_FILE', `Fragment ${fragment.id} has no data for required field ${field.id}`);
      }
      let start = 0n;
      while (start < fragment.physicalRows) {
        const length = fragment.physicalRows - start > zoneSize ? zoneSize : fragment.physicalRows - start;
        zones.push({
          fragmentId: fragment.id,
          start,
          length,
          hasNull: true,
          filter: LanceSplitBlockBloomFilter.create(input.numberOfItems, input.probability).toBytes(),
        });
        start += length;
      }
      coveredFragments.push(fragment.id);
      continue;
    }

    const mapping = getLanceScalarIndexColumnMapping(dataFile, field.id);
    if (mapping === undefined) continue;
    const file = await openDataFile(storage, dataset, dataFile);
    try {
      const column = await openLanceScalarIndexColumnReader(
        file,
        dataFile,
        mapping,
        dataset.manifest.fields,
        field,
        options,
      );
      let rowOffset = 0n;
      let zoneStart = 0n;
      let zoneLength = 0n;
      let hasNull = false;
      let filter = LanceSplitBlockBloomFilter.create(input.numberOfItems, input.probability);
      const finishZone = (): void => {
        if (zoneLength === 0n) return;
        zones.push({
          fragmentId: fragment.id,
          start: zoneStart,
          length: zoneLength,
          hasNull,
          filter: filter.toBytes(),
        });
        zoneStart += zoneLength;
        zoneLength = 0n;
        hasNull = false;
        filter = LanceSplitBlockBloomFilter.create(input.numberOfItems, input.probability);
      };

      for await (const value of column.values) {
        options.signal?.throwIfAborted();
        if (rowOffset >= fragment.physicalRows) {
          throw new LanceError('CORRUPT_FILE', `Field ${field.id} has more values than fragment ${fragment.id}`);
        }
        if (value === null) {
          if (!field.nullable) throw new LanceError('CORRUPT_FILE', `Required field ${field.id} contains a null value`);
          hasNull = true;
        } else {
          filter.addHash(lanceBloomHashValue(value, field.logicalType));
        }
        rowOffset += 1n;
        zoneLength += 1n;
        if (zoneLength === zoneSize) finishZone();
      }
      if (rowOffset !== fragment.physicalRows) {
        throw new LanceError('CORRUPT_FILE', `Field ${field.id} value count does not match fragment ${fragment.id}`);
      }
      finishZone();
      coveredFragments.push(fragment.id);
    } finally {
      await file.close?.();
    }
  }

  const columns: LancePrimitiveColumnValue[][] = [[], [], [], [], []];
  for (const zone of zones) {
    columns[0]!.push(zone.fragmentId);
    columns[1]!.push(zone.start);
    columns[2]!.push(zone.length);
    columns[3]!.push(zone.hasNull);
    columns[4]!.push(zone.filter);
  }
  const fileContents = writePrimitiveLanceFile({
    schema: bloomFilterSchema(input),
    columns: columns.map((values, fieldId) => ({ fieldId, values })),
    version: { major: 2, minor: 2 },
  });
  const filePath = `_indices/${input.uuid.text}/bloomfilter.lance`;
  const metadata = encodeBloomFilterMetadata({
    uuid: input.uuid.bytes,
    fieldId: field.id,
    name: input.name,
    datasetVersion: dataset.version,
    fragmentBitmap: writeLanceRoaringDeletionVector(coveredFragments),
    fileSizeBytes: BigInt(fileContents.byteLength),
  });
  return { filePath, fileContents, metadata };
}
