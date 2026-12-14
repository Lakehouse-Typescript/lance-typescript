import { LanceError } from '../errors.js';
import { LanceFileReader } from '../file/reader.js';
import type { LanceCompressionCodecs } from '../file/compression.js';
import type { LanceFieldDescriptor, LanceSchemaDescriptor } from '../file/descriptor.js';
import { writePrimitiveLanceFile, type LancePrimitiveColumnValue } from '../file/primitive-writer.js';
import type { LanceStorage } from '../io/storage.js';
import { concatBytes, encodeProtoBytes, encodeProtoInt32, encodeProtoString, encodeProtoUint } from '../protobuf/writer.js';
import { LanceDataset } from './dataset.js';
import { LanceRoaringDeletionVectorBuilder, writeLanceRoaringDeletionVector } from './deletion-vector.js';
import { writeLanceRowAddrTreeMapFromBitmaps } from './row-addr-tree-map.js';
import { readLanceZoneWriteSeedNullBitmap, readLanceZoneWriteSeeds } from './zone-write-seeds.js';
import type { LanceManifestDataFile, LanceManifestFragment } from './manifest.js';

export interface LanceZoneMapSegment {
  readonly filePath: string;
  readonly fileContents: Uint8Array;
  readonly metadata: Uint8Array;
}

export interface BuildLanceZoneMapSegmentOptions {
  readonly compressionCodecs?: LanceCompressionCodecs;
  readonly enableUnstableFileVersion23?: boolean;
  readonly signal?: AbortSignal;
}

interface ZoneValues {
  readonly min: LancePrimitiveColumnValue[];
  readonly max: LancePrimitiveColumnValue[];
  readonly nullCount: LancePrimitiveColumnValue[];
  readonly nanCount: LancePrimitiveColumnValue[];
  readonly negativeNanCount: LancePrimitiveColumnValue[];
  readonly fragmentId: LancePrimitiveColumnValue[];
  readonly zoneStart: LancePrimitiveColumnValue[];
  readonly zoneLength: LancePrimitiveColumnValue[];
}

function normalizedDataPath(path: string): string {
  if (
    path.length === 0 || path.includes('\\') || path.startsWith('/') ||
    path.split('/').some((segment) => segment.length === 0 || segment === '.' || segment === '..')
  ) {
    throw new LanceError('CORRUPT_FILE', 'Data file path is not a normalized relative POSIX path');
  }
  return path;
}

function openDataFile(
  storage: LanceStorage,
  dataset: LanceDataset,
  dataFile: LanceManifestDataFile,
) {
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

function isFloatType(logicalType: string): boolean {
  return logicalType === 'halffloat' || logicalType === 'float' || logicalType === 'double';
}

function floatOrderKey(value: number): bigint {
  const bytes = new ArrayBuffer(8);
  const view = new DataView(bytes);
  view.setFloat64(0, value, false);
  const bits = view.getBigUint64(0, false);
  const sign = 1n << 63n;
  const mask = (1n << 64n) - 1n;
  return (bits & sign) !== 0n ? (~bits & mask) : (bits | sign);
}

function compareBytes(left: Uint8Array, right: Uint8Array): number {
  const length = Math.min(left.byteLength, right.byteLength);
  for (let index = 0; index < length; index += 1) {
    if (left[index] !== right[index]) return left[index]! < right[index]! ? -1 : 1;
  }
  return left.byteLength === right.byteLength ? 0 : left.byteLength < right.byteLength ? -1 : 1;
}

function compareStrings(left: string, right: string): number {
  let leftOffset = 0;
  let rightOffset = 0;
  while (leftOffset < left.length && rightOffset < right.length) {
    const leftPoint = left.codePointAt(leftOffset)!;
    const rightPoint = right.codePointAt(rightOffset)!;
    if (leftPoint !== rightPoint) return leftPoint < rightPoint ? -1 : 1;
    leftOffset += leftPoint > 0xffff ? 2 : 1;
    rightOffset += rightPoint > 0xffff ? 2 : 1;
  }
  return leftOffset === left.length
    ? rightOffset === right.length ? 0 : -1
    : 1;
}

function compareValues(
  left: LancePrimitiveColumnValue,
  right: LancePrimitiveColumnValue,
  logicalType: string,
): number {
  if (typeof left === 'number' && typeof right === 'number') {
    if (isFloatType(logicalType)) {
      const leftKey = floatOrderKey(left);
      const rightKey = floatOrderKey(right);
      return leftKey === rightKey ? 0 : leftKey < rightKey ? -1 : 1;
    }
    return left === right ? 0 : left < right ? -1 : 1;
  }
  if (typeof left === 'bigint' && typeof right === 'bigint') {
    return left === right ? 0 : left < right ? -1 : 1;
  }
  if (typeof left === 'boolean' && typeof right === 'boolean') {
    return left === right ? 0 : left ? 1 : -1;
  }
  if (typeof left === 'string' && typeof right === 'string') {
    return compareStrings(left, right);
  }
  if (left instanceof Uint8Array && right instanceof Uint8Array) {
    return compareBytes(left, right);
  }
  throw new LanceError('CORRUPT_FILE', `Zone Map values do not match logical type ${logicalType}`);
}

function metadataField(id: number, name: string, logicalType: string, nullable: boolean): LanceFieldDescriptor {
  return {
    id,
    parentId: -1,
    name,
    logicalType,
    nullable,
    kind: 'leaf',
    metadata: new Map(),
  };
}

function zoneMapSchema(
  field: LanceFieldDescriptor,
  rowsPerZone: number,
  storeNullBitmap: boolean,
): LanceSchemaDescriptor {
  const metadata = new Map([['rows_per_zone', new TextEncoder().encode(String(rowsPerZone))]]);
  if (storeNullBitmap) metadata.set('null_bitmap', new TextEncoder().encode('1'));
  else metadata.set('store_null_bitmap', new TextEncoder().encode('false'));
  return {
    fields: [
      metadataField(0, 'min', field.logicalType, true),
      metadataField(1, 'max', field.logicalType, true),
      metadataField(2, 'null_count', 'uint32', false),
      metadataField(3, 'nan_count', 'uint32', false),
      metadataField(4, 'negative_nan_count', 'uint32', false),
      metadataField(5, 'fragment_id', 'uint64', false),
      metadataField(6, 'zone_start', 'uint64', false),
      metadataField(7, 'zone_length', 'uint64', false),
    ],
    metadata,
  };
}

function defaultZoneMapUseSeeds(logicalType: string): boolean {
  if (logicalType === 'string' || logicalType === 'large_string' ||
      logicalType === 'binary' || logicalType === 'large_binary' || logicalType === 'json') return true;
  if (/^decimal(?:128|256):/u.test(logicalType)) return true;
  const fixedBinary = /^fixed_size_binary:(\d+)$/u.exec(logicalType);
  return fixedBinary !== null && Number(fixedBinary[1]) > 8;
}

function encodeIndexFile(path: string, sizeBytes: bigint): Uint8Array {
  return concatBytes([
    encodeProtoString(1, path),
    encodeProtoUint(2, sizeBytes),
    encodeProtoUint(3, 0n),
  ]);
}

function encodeZoneMapMetadata(input: {
  readonly uuid: Uint8Array;
  readonly fieldId: number;
  readonly name: string;
  readonly datasetVersion: bigint;
  readonly fragmentBitmap: Uint8Array;
  readonly rowsPerZone: number;
  readonly useSeeds: boolean;
  readonly hasNullBitmap: boolean;
  readonly fileSizeBytes: bigint;
}): Uint8Array {
  const detailsValue = concatBytes([
    encodeProtoUint(1, BigInt(input.rowsPerZone)),
    encodeProtoUint(2, input.useSeeds ? 1n : 0n),
    encodeProtoUint(3, input.hasNullBitmap ? 1n : 0n),
  ]);
  const details = concatBytes([
    encodeProtoString(1, 'type.googleapis.com/lance.table.ZoneMapIndexDetails'),
    encodeProtoBytes(2, detailsValue),
  ]);
  return concatBytes([
    encodeProtoBytes(1, encodeProtoBytes(1, input.uuid)),
    encodeProtoInt32(2, input.fieldId),
    encodeProtoString(3, input.name),
    encodeProtoUint(4, input.datasetVersion),
    encodeProtoBytes(5, input.fragmentBitmap),
    encodeProtoBytes(6, details),
    encodeProtoUint(7, 1n),
    encodeProtoUint(8, BigInt(Date.now())),
    encodeProtoBytes(10, encodeIndexFile('zonemap.lance', input.fileSizeBytes)),
  ]);
}

function truncateZones(rows: ZoneValues, length: number): void {
  rows.min.length = length;
  rows.max.length = length;
  rows.nullCount.length = length;
  rows.nanCount.length = length;
  rows.negativeNanCount.length = length;
  rows.fragmentId.length = length;
  rows.zoneStart.length = length;
  rows.zoneLength.length = length;
}

function pushNullRows(
  fragment: LanceManifestFragment,
  rowsPerZone: number,
  rows: ZoneValues,
  coveredFragments: bigint[],
  pushValue: (fragmentId: bigint, zoneStart: bigint, zoneLength: number, nullCount: number,
    nanCount: number, negativeNanCount: number, min: LancePrimitiveColumnValue | null,
    max: LancePrimitiveColumnValue | null) => void,
): void {
  let row = 0n;
  while (row < fragment.physicalRows) {
    const zoneLength = Number(fragment.physicalRows - row > BigInt(rowsPerZone)
      ? BigInt(rowsPerZone)
      : fragment.physicalRows - row);
    pushValue(fragment.id, row, zoneLength, zoneLength, 0, 0, null, null);
    row += BigInt(zoneLength);
    if (rows.min.length > 0xffff_fffe) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Zone Map segment contains too many zones for this runtime');
    }
  }
  coveredFragments.push(fragment.id);
}

async function readNullBitmapFromColumn(
  reader: LanceFileReader,
  columnIndex: number,
  logicalType: string,
  expectedRows: bigint,
  expectedNullCount?: bigint,
  signal?: AbortSignal,
): Promise<Uint8Array | undefined> {
  const bitmap = new LanceRoaringDeletionVectorBuilder();
  let rowCount = 0n;
  let nullCount = 0n;
  let leadingNullCount = 0n;
  let nullRunStart: bigint | undefined;
  let sawNonNull = false;
  for await (const value of reader.streamPrimitiveColumn(columnIndex, logicalType)) {
    signal?.throwIfAborted();
    if (rowCount >= expectedRows) {
      throw new LanceError('CORRUPT_FILE', 'Column has more values than its fragment row count');
    }
    if (value === null) {
      nullCount += 1n;
      if (sawNonNull) nullRunStart ??= rowCount;
      else leadingNullCount += 1n;
    } else {
      if (!sawNonNull) {
        sawNonNull = true;
        if (leadingNullCount > 0n) bitmap.addRange(0n, leadingNullCount);
        leadingNullCount = 0n;
      }
      if (nullRunStart !== undefined) {
        bitmap.addRange(nullRunStart, rowCount);
        nullRunStart = undefined;
      }
    }
    rowCount += 1n;
  }
  if (rowCount !== expectedRows) {
    throw new LanceError('CORRUPT_FILE', 'Column row count does not match its fragment');
  }
  if (expectedNullCount !== undefined && nullCount !== expectedNullCount) {
    throw new LanceError('CORRUPT_FILE', 'Seed null count does not match its data column');
  }
  if (nullCount === 0n) return undefined;
  if (!sawNonNull) return new Uint8Array(0);
  if (nullRunStart !== undefined) bitmap.addRange(nullRunStart, rowCount);
  return bitmap.finish();
}

export async function buildLanceZoneMapSegment(
  storage: LanceStorage,
  dataset: LanceDataset,
  field: LanceFieldDescriptor,
  input: {
    readonly uuid: { readonly text: string; readonly bytes: Uint8Array };
    readonly name: string;
    readonly rowsPerZone: number;
    readonly useSeeds?: boolean;
    readonly storeNullBitmap?: boolean;
  },
  options: BuildLanceZoneMapSegmentOptions,
): Promise<LanceZoneMapSegment> {
  const rowsPerZone = input.rowsPerZone;
  const useSeeds = input.useSeeds ?? defaultZoneMapUseSeeds(field.logicalType);
  const storeNullBitmap = input.storeNullBitmap ?? true;
  const nullBitmaps = new Map<bigint, Uint8Array>();
  const rows: ZoneValues = {
    min: [],
    max: [],
    nullCount: [],
    nanCount: [],
    negativeNanCount: [],
    fragmentId: [],
    zoneStart: [],
    zoneLength: [],
  };
  const coveredFragments: bigint[] = [];
  const pushValue = (
    fragmentId: bigint,
    zoneStart: bigint,
    zoneLength: number,
    nullCount: number,
    nanCount: number,
    negativeNanCount: number,
    min: LancePrimitiveColumnValue | null,
    max: LancePrimitiveColumnValue | null,
  ) => {
    if (rows.min.length >= 0xffff_fffe) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Zone Map segment contains too many zones for this runtime');
    }
    rows.min.push(min);
    rows.max.push(max);
    rows.nullCount.push(nullCount);
    rows.nanCount.push(nanCount);
    rows.negativeNanCount.push(negativeNanCount);
    rows.fragmentId.push(fragmentId);
    rows.zoneStart.push(zoneStart);
    rows.zoneLength.push(BigInt(zoneLength));
  };

  for (const fragment of dataset.manifest.fragments) {
    options.signal?.throwIfAborted();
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
      pushNullRows(fragment, rowsPerZone, rows, coveredFragments, pushValue);
      if (storeNullBitmap && fragment.physicalRows > 0n) nullBitmaps.set(fragment.id, new Uint8Array(0));
      continue;
    }
    const fieldIndex = dataFile.fieldIds.indexOf(field.id);
    const columnIndex = dataFile.columnIndices[fieldIndex];
    if (columnIndex === undefined || columnIndex < 0) continue;
    if (dataFile.fileMajorVersion !== 2) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Zone Map creation currently reads Lance 2.x data files');
    }
    const file = await openDataFile(storage, dataset, dataFile);
    try {
      const reader = await LanceFileReader.open(file, {
        ...(options.signal === undefined ? {} : { signal: options.signal }),
        ...(options.compressionCodecs === undefined ? {} : { compressionCodecs: options.compressionCodecs }),
        ...(options.enableUnstableFileVersion23 ? { enableUnstableFileVersion23: true } : {}),
      });
      const storedField = reader.schema.fields.find((candidate) => candidate.id === field.id);
      if (storedField === undefined || storedField.kind !== 'leaf' || storedField.parentId !== -1 ||
          storedField.logicalType !== field.logicalType) {
        throw new LanceError('CORRUPT_FILE', `Field ${field.id} does not match its stored Lance data column`);
      }
      if (useSeeds) {
        const seeds = await readLanceZoneWriteSeeds(reader, storedField, rowsPerZone, options.signal);
        if (seeds !== undefined) {
          let seedRow = 0n;
          for (const seed of seeds) {
            pushValue(
              fragment.id,
              seedRow,
              Number(seed.zoneLength),
              seed.nullCount,
              seed.nanCount,
              seed.negativeNanCount,
              seed.min,
              seed.max,
            );
            seedRow += seed.zoneLength;
          }
          if (seedRow !== fragment.physicalRows) {
            throw new LanceError('CORRUPT_FILE', `Zone write seed row count does not match fragment ${fragment.id}`);
          }
          if (storeNullBitmap) {
            const totalNullCount = seeds.reduce((total, seed) => total + BigInt(seed.nullCount), 0n);
            if (totalNullCount === fragment.physicalRows && fragment.physicalRows > 0n) {
              nullBitmaps.set(fragment.id, new Uint8Array(0));
            } else if (totalNullCount > 0n) {
              const seedBitmap = await readLanceZoneWriteSeedNullBitmap(
                reader,
                storedField,
                totalNullCount,
                options.signal,
              );
              const bitmap = seedBitmap ?? await readNullBitmapFromColumn(
                reader,
                columnIndex,
                field.logicalType,
                fragment.physicalRows,
                totalNullCount,
                options.signal,
              );
              if (bitmap !== undefined) nullBitmaps.set(fragment.id, bitmap);
            }
          }
          coveredFragments.push(fragment.id);
          continue;
        }
      }
      let rowCount = 0n;
      let zoneStart = 0n;
      let zoneLength = 0;
      let nullCount = 0;
      let nanCount = 0;
      let negativeNanCount = 0;
      let fragmentHasNaN = false;
      const nullBitmapBuilder = storeNullBitmap ? new LanceRoaringDeletionVectorBuilder() : undefined;
      let totalNullCount = 0n;
      let leadingNullCount = 0n;
      let nullRunStart: bigint | undefined;
      let sawNonNullValue = false;
      const fragmentStart = rows.min.length;
      let min: LancePrimitiveColumnValue | null = null;
      let max: LancePrimitiveColumnValue | null = null;
      for await (const value of reader.streamPrimitiveColumn(columnIndex, field.logicalType)) {
        options.signal?.throwIfAborted();
        if (rowCount >= fragment.physicalRows) {
          throw new LanceError('CORRUPT_FILE', `Field ${field.id} has more values than fragment ${fragment.id}`);
        }
        if (value === null) {
          if (!field.nullable) {
            throw new LanceError('CORRUPT_FILE', `Required field ${field.id} contains a null value`);
          }
          nullCount += 1;
          totalNullCount += 1n;
          if (nullBitmapBuilder !== undefined) {
            if (sawNonNullValue) nullRunStart ??= rowCount;
            else leadingNullCount += 1n;
          }
        } else if (typeof value === 'number' && Number.isNaN(value) && isFloatType(field.logicalType)) {
          nanCount += 1;
          fragmentHasNaN = true;
          if (nullBitmapBuilder !== undefined) {
            if (!sawNonNullValue) {
              sawNonNullValue = true;
              if (leadingNullCount > 0n) nullBitmapBuilder.addRange(0n, leadingNullCount);
              leadingNullCount = 0n;
            }
            if (nullRunStart !== undefined) {
              nullBitmapBuilder.addRange(nullRunStart, rowCount);
              nullRunStart = undefined;
            }
          }
        } else {
          if (typeof value === 'number' && Number.isNaN(value)) {
            throw new LanceError('CORRUPT_FILE', `Non-float field ${field.id} contains a NaN value`);
          }
          if (min === null || compareValues(value, min, field.logicalType) < 0) min = value;
          if (max === null || compareValues(value, max, field.logicalType) > 0) max = value;
          if (nullBitmapBuilder !== undefined) {
            if (!sawNonNullValue) {
              sawNonNullValue = true;
              if (leadingNullCount > 0n) nullBitmapBuilder.addRange(0n, leadingNullCount);
              leadingNullCount = 0n;
            }
            if (nullRunStart !== undefined) {
              nullBitmapBuilder.addRange(nullRunStart, rowCount);
              nullRunStart = undefined;
            }
          }
        }
        rowCount += 1n;
        zoneLength += 1;
        if (zoneLength === rowsPerZone) {
          pushValue(fragment.id, zoneStart, zoneLength, nullCount, nanCount, negativeNanCount, min, max);
          zoneStart += BigInt(zoneLength);
          zoneLength = 0;
          nullCount = 0;
          nanCount = 0;
          negativeNanCount = 0;
          min = null;
          max = null;
        }
      }
      if (rowCount !== fragment.physicalRows) {
        throw new LanceError('CORRUPT_FILE', `Field ${field.id} value count does not match fragment ${fragment.id}`);
      }
      if (zoneLength > 0) {
        pushValue(fragment.id, zoneStart, zoneLength, nullCount, nanCount, negativeNanCount, min, max);
      }
      if (fragmentHasNaN) {
        truncateZones(rows, fragmentStart);
        continue;
      }
      if (nullBitmapBuilder !== undefined && totalNullCount > 0n) {
        if (!sawNonNullValue) nullBitmaps.set(fragment.id, new Uint8Array(0));
        else {
          if (nullRunStart !== undefined) nullBitmapBuilder.addRange(nullRunStart, rowCount);
          nullBitmaps.set(fragment.id, nullBitmapBuilder.finish());
        }
      }
      coveredFragments.push(fragment.id);
    } finally {
      await file.close?.();
    }
  }

  const schema = zoneMapSchema(field, rowsPerZone, storeNullBitmap);
  const fileContents = writePrimitiveLanceFile({
    schema,
    ...(storeNullBitmap ? { globalBuffers: [writeLanceRowAddrTreeMapFromBitmaps(nullBitmaps)] } : {}),
    columns: [
      { fieldId: 0, values: rows.min },
      { fieldId: 1, values: rows.max },
      { fieldId: 2, values: rows.nullCount },
      { fieldId: 3, values: rows.nanCount },
      { fieldId: 4, values: rows.negativeNanCount },
      { fieldId: 5, values: rows.fragmentId },
      { fieldId: 6, values: rows.zoneStart },
      { fieldId: 7, values: rows.zoneLength },
    ],
    version: { major: 2, minor: 2 },
  });
  const filePath = `_indices/${input.uuid.text}/zonemap.lance`;
  const metadata = encodeZoneMapMetadata({
    uuid: input.uuid.bytes,
    fieldId: field.id,
    name: input.name,
    datasetVersion: dataset.version,
    fragmentBitmap: writeLanceRoaringDeletionVector(coveredFragments),
    rowsPerZone,
    useSeeds,
    hasNullBitmap: storeNullBitmap,
    fileSizeBytes: BigInt(fileContents.byteLength),
  });
  return { filePath, fileContents, metadata };
}

export function zoneMapIndexName(field: LanceFieldDescriptor): string {
  return `${field.name}_zonemap_idx`;
}
