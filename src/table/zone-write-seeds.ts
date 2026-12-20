import {
  Field as ArrowField,
  Schema as ArrowSchema,
  Table as ArrowTable,
  Uint32,
  Uint64,
  tableFromIPC,
  tableToIPC,
  vectorFromArray,
  type DataType as ArrowDataType,
  type Vector as ArrowVector,
} from 'apache-arrow';
import { LanceError } from '../errors.js';
import type { LancePrimitiveValue } from '../file/primitive-reader.js';
import { arrowFieldType, makeArrowPrimitiveVector } from './dataset.js';
import { writeLanceRoaringDeletionVector, parseLanceRoaringDeletionVector } from './deletion-vector.js';
import type { LanceFieldDescriptor, LanceSchemaDescriptor } from '../file/descriptor.js';
import type { LanceFileReader } from '../file/reader.js';
import type { LancePrimitiveColumnInput, LancePrimitiveColumnValue } from '../file/primitive-writer.js';

export interface LanceZoneWriteSeedSettings {
  readonly rowsPerZone: number;
  readonly storeNullBitmap: boolean;
}

export interface LanceZoneWriteSeedZone {
  readonly min: LancePrimitiveValue;
  readonly max: LancePrimitiveValue;
  readonly nullCount: number;
  readonly nanCount: number;
  readonly negativeNanCount: number;
  readonly zoneLength: bigint;
}

export interface LanceZoneWriteSeedOutput {
  readonly schema: LanceSchemaDescriptor;
  readonly globalBuffers: readonly Uint8Array[];
}

function isPrimitiveValue(value: LancePrimitiveColumnValue): value is LancePrimitiveValue {
  return value === null || typeof value === 'boolean' || typeof value === 'number' ||
    typeof value === 'bigint' || typeof value === 'string' || value instanceof Uint8Array;
}

function isFloatType(logicalType: string): boolean {
  return logicalType === 'halffloat' || logicalType === 'float' || logicalType === 'double';
}

function isSeedType(logicalType: string): boolean {
  return logicalType === 'null' || logicalType === 'bool' ||
    /^(?:u?int(?:8|16|32|64)|float|double|halffloat)$/u.test(logicalType) ||
    logicalType === 'string' || logicalType === 'large_string' ||
    logicalType === 'binary' || logicalType === 'large_binary' || logicalType === 'json' ||
    logicalType === 'date32:day' || logicalType === 'date64:ms' ||
    /^time(?:32:(?:s|ms)|64:(?:us|ns))$/u.test(logicalType) ||
    /^timestamp:(?:s|ms|us|ns)(?::.*)?$/u.test(logicalType) ||
    /^duration:(?:s|ms|us|ns)$/u.test(logicalType) ||
    /^decimal:(?:32|64|128|256):/u.test(logicalType) ||
    /^fixed_size_binary:\d+$/u.test(logicalType);
}

function compareSeedValues(
  left: LancePrimitiveValue,
  right: LancePrimitiveValue,
  logicalType: string,
): number {
  if (typeof left === 'number' && typeof right === 'number') {
    if (isFloatType(logicalType)) {
      const leftBuffer = new ArrayBuffer(8);
      const rightBuffer = new ArrayBuffer(8);
      const leftView = new DataView(leftBuffer);
      const rightView = new DataView(rightBuffer);
      leftView.setFloat64(0, left, false);
      rightView.setFloat64(0, right, false);
      const leftBits = leftView.getBigUint64(0, false);
      const rightBits = rightView.getBigUint64(0, false);
      const sign = 1n << 63n;
      const mask = 0xffff_ffff_ffff_ffffn;
      const leftKey = (leftBits & sign) !== 0n ? ~leftBits & mask : leftBits | sign;
      const rightKey = (rightBits & sign) !== 0n ? ~rightBits & mask : rightBits | sign;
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
  if (left instanceof Uint8Array && right instanceof Uint8Array) {
    const length = Math.min(left.byteLength, right.byteLength);
    for (let index = 0; index < length; index += 1) {
      if (left[index] !== right[index]) return left[index]! < right[index]! ? -1 : 1;
    }
    return left.byteLength === right.byteLength ? 0 : left.byteLength < right.byteLength ? -1 : 1;
  }
  throw new LanceError('UNSUPPORTED_FEATURE', 'Zone write seeds do not support this value type');
}

function arrowFieldTypeForSeed(
  field: LanceFieldDescriptor,
  fields: readonly LanceFieldDescriptor[],
): ArrowDataType {
  try {
    return arrowFieldType(field, fields);
  } catch (error) {
    throw new LanceError('UNSUPPORTED_FEATURE', `Zone write seeds do not support field ${field.name}`, { cause: error });
  }
}

function hexEncode(bytes: Uint8Array): string {
  return Array.from(bytes, (byte) => byte.toString(16).padStart(2, '0')).join('');
}

function buildSeedFile(
  field: LanceFieldDescriptor,
  fields: readonly LanceFieldDescriptor[],
  values: readonly LancePrimitiveColumnValue[],
  settings: LanceZoneWriteSeedSettings,
  formatVersion: 0 | 1,
): Uint8Array | undefined {
  if (!isSeedType(field.logicalType)) return undefined;
  const typedValues: LancePrimitiveValue[] = [];
  for (const value of values) {
    if (!isPrimitiveValue(value)) return undefined;
    typedValues.push(value);
  }
  if (formatVersion === 0 && isFloatType(field.logicalType) && typedValues.some((value) =>
    typeof value === 'number' && Number.isNaN(value))) return undefined;
  const mins: LancePrimitiveValue[] = [];
  const maxs: LancePrimitiveValue[] = [];
  const nullCounts: number[] = [];
  const nanCounts: number[] = [];
  const negativeNanCounts: number[] = [];
  const zoneLengths: bigint[] = [];
  const nullOffsets: bigint[] = [];
  for (let start = 0; start < typedValues.length; start += settings.rowsPerZone) {
    const end = Math.min(typedValues.length, start + settings.rowsPerZone);
    let min: LancePrimitiveValue = null;
    let max: LancePrimitiveValue = null;
    let nullCount = 0;
    let nanCount = 0;
    let negativeNanCount = 0;
    for (let offset = start; offset < end; offset += 1) {
      const value = typedValues[offset]!;
      if (value === null) {
        nullCount += 1;
        nullOffsets.push(BigInt(offset));
        continue;
      }
      if (typeof value === 'number' && Number.isNaN(value)) {
        if (!isFloatType(field.logicalType)) return undefined;
        nanCount += 1;
        const bits = new DataView(new ArrayBuffer(8));
        bits.setFloat64(0, value);
        if ((bits.getUint8(0) & 0x80) !== 0) negativeNanCount += 1;
        continue;
      }
      if (min === null || compareSeedValues(value, min, field.logicalType) < 0) min = value;
      if (max === null || compareSeedValues(value, max, field.logicalType) > 0) max = value;
    }
    mins.push(min);
    maxs.push(max);
    nullCounts.push(nullCount);
    nanCounts.push(nanCount);
    negativeNanCounts.push(negativeNanCount);
    zoneLengths.push(BigInt(end - start));
  }

  const valueType = arrowFieldTypeForSeed(field, fields);
  const metadata = new Map<string, string>();
  if (formatVersion === 1) metadata.set('version', '1');
  if (settings.storeNullBitmap && nullOffsets.length > 0) {
    metadata.set('seed_null_bitmap', hexEncode(writeLanceRoaringDeletionVector(nullOffsets)));
  }
  const arrowFields = [
    new ArrowField('min', valueType, true),
    new ArrowField('max', valueType, true),
    new ArrowField('null_count', new Uint32(), false),
    new ArrowField('nan_count', new Uint32(), false),
    ...(formatVersion === 1 ? [new ArrowField('negative_nan_count', new Uint32(), false)] : []),
    new ArrowField('zone_length', new Uint64(), false),
  ];
  const arrowSchema = new ArrowSchema(arrowFields, metadata);
  const columns: Record<string, ArrowVector> = {
    min: makeArrowPrimitiveVector(mins, field.logicalType),
    max: makeArrowPrimitiveVector(maxs, field.logicalType),
    null_count: vectorFromArray(nullCounts, new Uint32()),
    nan_count: vectorFromArray(nanCounts, new Uint32()),
  };
  if (formatVersion === 1) {
    columns.negative_nan_count = vectorFromArray(negativeNanCounts, new Uint32());
  }
  columns.zone_length = vectorFromArray(zoneLengths, new Uint64());
  const table = new ArrowTable(arrowSchema, columns);
  return tableToIPC(table, 'file');
}

/** Adds seed IPC files and their locators to a data file schema. */
export function prepareLanceZoneWriteSeeds(
  schema: LanceSchemaDescriptor,
  columns: readonly LancePrimitiveColumnInput[],
  globalBuffers: readonly Uint8Array[],
  settings: ReadonlyMap<number, LanceZoneWriteSeedSettings>,
  formatVersion: 0 | 1,
): LanceZoneWriteSeedOutput {
  const encoder = new TextEncoder();
  const metadata = new Map(schema.metadata);
  let schemaMetadataChanged = false;
  for (const key of metadata.keys()) {
    if (key.startsWith('lance.seed.')) {
      metadata.delete(key);
      schemaMetadataChanged = true;
    }
  }
  const buffers = [...globalBuffers];
  for (const field of schema.fields) {
    if (field.parentId !== -1 || field.kind !== 'leaf') continue;
    const fieldSettings = settings.get(field.id);
    if (fieldSettings === undefined) continue;
    if (!Number.isSafeInteger(fieldSettings.rowsPerZone) ||
        fieldSettings.rowsPerZone < 1 || fieldSettings.rowsPerZone > 0xffff_ffff ||
        typeof fieldSettings.storeNullBitmap !== 'boolean') {
      throw new LanceError('INVALID_ARGUMENT', `Zone write seed settings for ${field.name} are invalid`);
    }
    const column = columns.find((candidate) => candidate.fieldId === field.id);
    if (column === undefined) continue;
    const seed = buildSeedFile(field, schema.fields, column.values, fieldSettings, formatVersion);
    if (seed === undefined) continue;
    const bufferIndex = 1 + buffers.length;
    buffers.push(seed);
    metadata.set(`lance.seed.${field.name}`, encoder.encode(`${bufferIndex}:${fieldSettings.rowsPerZone}`));
  }
  if (buffers.length === globalBuffers.length) {
    return schemaMetadataChanged ? { schema: { ...schema, metadata }, globalBuffers } : { schema, globalBuffers };
  }
  return { schema: { ...schema, metadata }, globalBuffers: buffers };
}

function seedMetadataValue(metadata: ReadonlyMap<string, Uint8Array>, key: string): string | undefined {
  const bytes = metadata.get(key);
  return bytes === undefined ? undefined : new TextDecoder().decode(bytes);
}

function parseSeedNullBitmap(value: string): Uint8Array {
  if (value.length % 2 !== 0 || !/^(?:[0-9a-f]{2})*$/iu.test(value)) {
    throw new LanceError('CORRUPT_FILE', 'Zone write seed null bitmap is not valid hexadecimal');
  }
  const bytes = new Uint8Array(value.length / 2);
  for (let index = 0; index < bytes.length; index += 1) {
    bytes[index] = Number.parseInt(value.slice(index * 2, index * 2 + 2), 16);
  }
  return bytes;
}

function seedSchemaVersion(metadata: ReadonlyMap<string, string>): 0 | 1 {
  const version = metadata.get('version');
  if (version === undefined) return 0;
  if (version === '1') return 1;
  throw new LanceError('UNSUPPORTED_FEATURE', `Unsupported zone write seed version ${version}`);
}

function readSeedValue(vector: ArrowVector, index: number, logicalType: string, label: string): LancePrimitiveValue {
  if (!vector.isValid(index)) return null;
  if (logicalType === 'date32:day' || logicalType === 'date64:ms' ||
      logicalType.startsWith('timestamp:') || logicalType.startsWith('decimal:')) {
    let offset = index;
    for (const chunk of vector.data) {
      if (offset >= chunk.length) {
        offset -= chunk.length;
        continue;
      }
      if (logicalType.startsWith('decimal:')) {
        const words = chunk.values as Uint32Array;
        let value = 0n;
        for (let word = chunk.stride - 1; word >= 0; word -= 1) {
          value = (value << 32n) | BigInt(words[offset * chunk.stride + word]!);
        }
        return BigInt.asIntN(chunk.stride * 32, value);
      }
      return (chunk.values as Int32Array | BigInt64Array)[offset]!;
    }
    throw new LanceError('CORRUPT_FILE', `Zone write seed ${label} is outside its array`);
  }
  const value: unknown = vector.get(index);
  if (value === null || typeof value === 'boolean' || typeof value === 'number' ||
      typeof value === 'bigint' || typeof value === 'string' || value instanceof Uint8Array) {
    return value;
  }
  throw new LanceError('CORRUPT_FILE', `Zone write seed ${label} has an unsupported value`);
}

/** Reads and validates one seed buffer for an index build. */
export async function readLanceZoneWriteSeeds(
  reader: LanceFileReader,
  field: LanceFieldDescriptor,
  rowsPerZone: number,
  signal?: AbortSignal,
): Promise<readonly LanceZoneWriteSeedZone[] | undefined> {
  const locator = seedMetadataValue(reader.schema.metadata, `lance.seed.${field.name}`);
  if (locator === undefined) return undefined;
  const match = /^(\d+):(\d+)$/u.exec(locator);
  if (match === null) throw new LanceError('CORRUPT_FILE', `Zone write seed locator for ${field.name} is invalid`);
  const bufferIndex = Number(match[1]);
  const seedRowsPerZone = Number(match[2]);
  if (!Number.isSafeInteger(bufferIndex) || bufferIndex < 1 || bufferIndex >= reader.footer.numGlobalBuffers ||
      !Number.isSafeInteger(seedRowsPerZone) || seedRowsPerZone < 1 || seedRowsPerZone > 0xffff_ffff) {
    throw new LanceError('CORRUPT_FILE', `Zone write seed locator for ${field.name} is out of range`);
  }
  if (seedRowsPerZone !== rowsPerZone) return undefined;
  if (reader.numRows > BigInt(Number.MAX_SAFE_INTEGER)) return undefined;
  signal?.throwIfAborted();
  let table;
  try {
    table = tableFromIPC(await reader.readGlobalBuffer(bufferIndex));
  } catch (error) {
    throw new LanceError('CORRUPT_FILE', `Zone write seed buffer for ${field.name} is invalid`, { cause: error });
  }
  const seedVersion = seedSchemaVersion(table.schema.metadata ?? new Map());
  const expectedNames = seedVersion === 1
    ? ['min', 'max', 'null_count', 'nan_count', 'negative_nan_count', 'zone_length']
    : ['min', 'max', 'null_count', 'nan_count', 'zone_length'];
  if (table.numCols !== expectedNames.length ||
      table.schema.fields.some((candidate, index) => candidate.name !== expectedNames[index])) {
    throw new LanceError('CORRUPT_FILE', `Zone write seed schema for ${field.name} is invalid`);
  }
  const expectedValueType = arrowFieldType(field, reader.schema.fields);
  const typeNames = seedVersion === 1
    ? [expectedValueType.toString(), expectedValueType.toString(), 'Uint32', 'Uint32', 'Uint32', 'Uint64']
    : [expectedValueType.toString(), expectedValueType.toString(), 'Uint32', 'Uint32', 'Uint64'];
  if (table.schema.fields.some((candidate, index) => candidate.type.toString() !== typeNames[index] ||
      candidate.nullable !== (index < 2))) {
    throw new LanceError('CORRUPT_FILE', `Zone write seed field types for ${field.name} are invalid`);
  }
  const columns = expectedNames.map((_, index) => table.getChildAt(index));
  if (columns.some((column) => column === null)) {
    throw new LanceError('CORRUPT_FILE', `Zone write seed values for ${field.name} are incomplete`);
  }
  const mins = columns[0]!;
  const maxs = columns[1]!;
  const nullCounts = columns[2]!;
  const nanCounts = columns[3]!;
  const negativeNanCounts = seedVersion === 1 ? columns[4]! : undefined;
  const zoneLengths = columns[seedVersion === 1 ? 5 : 4]!;
  const zones: LanceZoneWriteSeedZone[] = [];
  let coveredRows = 0n;
  let totalNullCount = 0n;
  const zoneNullCounts: number[] = [];
  for (let index = 0; index < table.numRows; index += 1) {
    const min = readSeedValue(mins, index, field.logicalType, 'minimum');
    const max = readSeedValue(maxs, index, field.logicalType, 'maximum');
    const nullCount = nullCounts.get(index);
    const nanCount = nanCounts.get(index);
    const negativeNanCount = negativeNanCounts?.get(index) ?? 0;
    const zoneLength = zoneLengths.get(index);
    if (typeof nullCount !== 'number' || !Number.isInteger(nullCount) || nullCount < 0 || nullCount > 0xffff_ffff ||
        typeof nanCount !== 'number' || !Number.isInteger(nanCount) || nanCount < 0 || nanCount > 0xffff_ffff ||
        typeof negativeNanCount !== 'number' || !Number.isInteger(negativeNanCount) ||
        negativeNanCount < 0 || negativeNanCount > nanCount ||
        typeof zoneLength !== 'bigint' || zoneLength < 1n || zoneLength > BigInt(seedRowsPerZone) ||
        BigInt(nullCount) + BigInt(nanCount) > zoneLength) {
      throw new LanceError('CORRUPT_FILE', `Zone write seed counts for ${field.name} are invalid`);
    }
    if (seedVersion === 1 && ((typeof min === 'number' && Number.isNaN(min)) ||
        (typeof max === 'number' && Number.isNaN(max)))) {
      throw new LanceError('CORRUPT_FILE', `Version 1 zone write seed bounds for ${field.name} contain NaN`);
    }
    if (seedVersion === 0 && nanCount > 0) return undefined;
    if (!isFloatType(field.logicalType) && (nanCount !== 0 || negativeNanCount !== 0)) {
      throw new LanceError('CORRUPT_FILE', `Non-float zone write seed ${field.name} has NaN counts`);
    }
    if (min !== null && max !== null && !(typeof min === 'number' && Number.isNaN(min)) &&
        !(typeof max === 'number' && Number.isNaN(max)) &&
        compareSeedValues(min, max, field.logicalType) > 0) {
      throw new LanceError('CORRUPT_FILE', `Zone write seed bounds for ${field.name} are reversed`);
    }
    if (index + 1 < table.numRows && zoneLength !== BigInt(seedRowsPerZone)) {
      throw new LanceError('CORRUPT_FILE', `Zone write seed coverage for ${field.name} has a short non-final zone`);
    }
    zones.push({ min, max, nullCount, nanCount, negativeNanCount, zoneLength });
    coveredRows += zoneLength;
    totalNullCount += BigInt(nullCount);
    zoneNullCounts.push(nullCount);
  }
  if (coveredRows !== reader.numRows || (reader.numRows > 0n && zones.length === 0)) {
    throw new LanceError('CORRUPT_FILE', `Zone write seed coverage for ${field.name} does not match its data file`);
  }
  const nullBitmap = table.schema.metadata?.get('seed_null_bitmap');
  if (nullBitmap !== undefined) {
    const bitmapBytes = parseSeedNullBitmap(nullBitmap);
    if (bitmapBytes.byteLength === 0) {
      if (totalNullCount !== 0n) {
        throw new LanceError('CORRUPT_FILE', `Zone write seed null bitmap for ${field.name} disagrees with its counts`);
      }
    } else {
      const offsets = parseLanceRoaringDeletionVector(bitmapBytes, reader.numRows);
      if (offsets.cardinality !== totalNullCount) {
        throw new LanceError('CORRUPT_FILE', `Zone write seed null bitmap for ${field.name} disagrees with its counts`);
      }
      const counts = new Array<number>(zones.length).fill(0);
      for (const offset of offsets.values()) {
        let zoneIndex = Number(offset / BigInt(seedRowsPerZone));
        if (zoneIndex >= counts.length) {
          throw new LanceError('CORRUPT_FILE', `Zone write seed null bitmap for ${field.name} is outside its zones`);
        }
        counts[zoneIndex] = (counts[zoneIndex] ?? 0) + 1;
      }
      if (counts.some((count, index) => count !== zoneNullCounts[index])) {
        throw new LanceError('CORRUPT_FILE', `Zone write seed null bitmap for ${field.name} disagrees with its zones`);
      }
    }
  }
  return zones;
}

/** Returns a seed's exact null bitmap, an empty bitmap when its statistics prove there are no nulls, or undefined when null positions are unavailable. */
export async function readLanceZoneWriteSeedNullBitmap(
  reader: LanceFileReader,
  field: LanceFieldDescriptor,
  totalNullCount: bigint,
  signal?: AbortSignal,
): Promise<Uint8Array | undefined> {
  const locator = seedMetadataValue(reader.schema.metadata, `lance.seed.${field.name}`);
  if (locator === undefined) return totalNullCount === 0n ? new Uint8Array(0) : undefined;
  const match = /^(\d+):(\d+)$/u.exec(locator);
  if (match === null) throw new LanceError('CORRUPT_FILE', `Zone write seed locator for ${field.name} is invalid`);
  const bufferIndex = Number(match[1]);
  if (!Number.isSafeInteger(bufferIndex) || bufferIndex < 1 || bufferIndex >= reader.footer.numGlobalBuffers) {
    throw new LanceError('CORRUPT_FILE', `Zone write seed locator for ${field.name} is out of range`);
  }
  signal?.throwIfAborted();
  let table;
  try {
    table = tableFromIPC(await reader.readGlobalBuffer(bufferIndex));
  } catch (error) {
    throw new LanceError('CORRUPT_FILE', `Zone write seed buffer for ${field.name} is invalid`, { cause: error });
  }
  const encoded = table.schema.metadata?.get('seed_null_bitmap');
  if (encoded === undefined) return totalNullCount === 0n ? new Uint8Array(0) : undefined;
  const bitmapBytes = parseSeedNullBitmap(encoded);
  const bitmap = bitmapBytes.byteLength === 0
    ? { cardinality: 0n }
    : parseLanceRoaringDeletionVector(bitmapBytes, reader.numRows);
  if (bitmap.cardinality !== totalNullCount) {
    throw new LanceError('CORRUPT_FILE', `Zone write seed null bitmap for ${field.name} disagrees with its counts`);
  }
  return bitmap.cardinality === 0n ? new Uint8Array(0) : bitmapBytes;
}
