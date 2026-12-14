import {
  DataType,
  DateUnit,
  Field,
  Schema,
  TimeUnit,
  Type,
  type DataType as ArrowDataType,
} from 'apache-arrow';
import { LanceError } from '../errors.js';
import { LanceDataset, arrowFieldType } from '../table/dataset.js';

export interface LanceJsonArrowDataType {
  readonly type: string;
  readonly fields?: readonly LanceJsonArrowField[];
  readonly length?: number;
}

export interface LanceJsonArrowField {
  readonly name: string;
  readonly nullable: boolean;
  readonly type: LanceJsonArrowDataType;
  readonly metadata?: Readonly<Record<string, string>>;
}

export interface LanceJsonArrowSchema {
  readonly fields: readonly LanceJsonArrowField[];
  readonly metadata?: Readonly<Record<string, string>>;
}

function arrowFieldMetadata(field: Field): Readonly<Record<string, string>> | undefined {
  if (field.metadata === null || field.metadata.size === 0) return undefined;
  return Object.fromEntries(field.metadata);
}

function jsonArrowField(field: Field): LanceJsonArrowField {
  const metadata = arrowFieldMetadata(field);
  return {
    name: field.name,
    nullable: field.nullable,
    type: jsonArrowType(field.type),
    ...(metadata === undefined ? {} : { metadata }),
  };
}

function timeUnitName(unit: TimeUnit): string {
  switch (unit) {
    case TimeUnit.SECOND: return 's';
    case TimeUnit.MILLISECOND: return 'ms';
    case TimeUnit.MICROSECOND: return 'us';
    case TimeUnit.NANOSECOND: return 'ns';
    default: throw new LanceError('UNSUPPORTED_FEATURE', `Unsupported Arrow time unit ${unit}`);
  }
}

function jsonArrowType(type: ArrowDataType): LanceJsonArrowDataType {
  switch (type.typeId) {
    case Type.Null: return { type: 'null' };
    case Type.Int: return { type: type.toString().toLowerCase() };
    case Type.Float: return { type: type.toString().toLowerCase() };
    case Type.Binary: return { type: 'binary' };
    case Type.Utf8: return { type: 'utf8' };
    case Type.Bool: return { type: 'bool' };
    case Type.Decimal: {
      const decimal = type as DataType & { readonly bitWidth: number; readonly precision: number; readonly scale: number };
      const width = decimal.bitWidth;
      if (width !== 32 && width !== 64 && width !== 128 && width !== 256) {
        throw new LanceError('UNSUPPORTED_FEATURE', `Unsupported Arrow decimal width ${width}`);
      }
      return { type: `decimal${width}`, length: decimal.precision * 1000 + decimal.scale };
    }
    case Type.Date: {
      const date = type as DataType & { readonly unit: number };
      return { type: date.unit === DateUnit.DAY ? 'date32' : 'date64' };
    }
    case Type.Time: {
      const time = type as DataType & { readonly bitWidth: number };
      return { type: time.bitWidth === 32 ? 'time32' : 'time64' };
    }
    case Type.Timestamp: {
      const timestamp = type as DataType & { readonly unit: TimeUnit; readonly timezone?: string | null };
      const unit = timeUnitName(timestamp.unit);
      const timezone = timestamp.timezone;
      if (unit === 'us' && (timezone === undefined || timezone === null)) return { type: 'timestamp' };
      return { type: `timestamp:${unit}${timezone ? `:${timezone}` : ''}` };
    }
    case Type.Interval: return { type: 'interval' };
    case Type.List:
    case Type.LargeList: {
      const [child] = type.children;
      if (child === undefined) throw new LanceError('CORRUPT_FILE', 'Arrow list type has no value field');
      return {
        type: type.typeId === Type.List ? 'list' : 'large_list',
        fields: [jsonArrowField(child)],
      };
    }
    case Type.Struct:
      return { type: 'struct', fields: type.children.map(jsonArrowField) };
    case Type.Union: return { type: 'union' };
    case Type.FixedSizeBinary: {
      const binary = type as DataType & { readonly byteWidth: number };
      return { type: 'fixed_size_binary', length: binary.byteWidth };
    }
    case Type.FixedSizeList: {
      const [child] = type.children;
      if (child === undefined) throw new LanceError('CORRUPT_FILE', 'Arrow fixed-size list type has no value field');
      const fixedList = type as DataType & { readonly listSize: number };
      return {
        type: 'fixed_size_list',
        fields: [jsonArrowField(child)],
        length: fixedList.listSize,
      };
    }
    case Type.Map: {
      const map = type as DataType & { readonly keysSorted?: boolean };
      if (map.keysSorted === true) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Arrow maps with sorted keys cannot be represented in namespace JSON');
      }
      const [entries] = type.children;
      if (entries === undefined) throw new LanceError('CORRUPT_FILE', 'Arrow map type has no entries field');
      return { type: 'map', fields: [jsonArrowField(entries)] };
    }
    case Type.Duration: {
      const duration = type as DataType & { readonly unit: TimeUnit };
      const unit = timeUnitName(duration.unit);
      return { type: unit === 'us' ? 'duration' : `duration:${unit}` };
    }
    case Type.LargeBinary: return { type: 'large_binary' };
    case Type.LargeUtf8: return { type: 'large_utf8' };
    case Type.Dictionary: {
      const dictionary = type as DataType & { readonly dictionary: ArrowDataType };
      return jsonArrowType(dictionary.dictionary);
    }
    default:
      throw new LanceError('UNSUPPORTED_FEATURE', `Arrow type ${type.toString()} cannot be represented in namespace JSON`);
  }
}

function metadataMap(metadata: ReadonlyMap<string, Uint8Array>): Map<string, string> | undefined {
  if (metadata.size === 0) return undefined;
  const decoder = new TextDecoder();
  return new Map([...metadata].map(([key, value]) => [key, decoder.decode(value)]));
}

export function lanceDatasetJsonArrowSchema(dataset: LanceDataset): LanceJsonArrowSchema {
  const fields = dataset.schema
    .filter((field) => field.parentId === -1)
    .map((field) => new Field(
      field.name,
      arrowFieldType(field, dataset.schema),
      field.nullable,
      metadataMap(field.metadata),
    ));
  const schema = new Schema(fields, metadataMap(dataset.manifest.schemaMetadata));
  const metadata = schema.metadata === null || schema.metadata.size === 0
    ? undefined
    : Object.fromEntries(schema.metadata);
  return {
    fields: schema.fields.map(jsonArrowField),
    ...(metadata === undefined ? {} : { metadata }),
  };
}

export async function lanceDatasetBasicStats(
  dataset: LanceDataset,
): Promise<{ readonly numDeletedRows: number; readonly numFragments: number }> {
  const physicalRows = dataset.manifest.fragments.reduce(
    (total, fragment) => total + fragment.physicalRows,
    0n,
  );
  const visibleRows = await dataset.countRows();
  const deletedRows = physicalRows - visibleRows;
  if (deletedRows < 0n) {
    throw new LanceError('CORRUPT_FILE', 'Lance table visible row count exceeds its physical row count');
  }
  if (deletedRows > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Lance table deleted-row count exceeds the JSON integer range');
  }
  return { numDeletedRows: Number(deletedRows), numFragments: dataset.numFragments };
}
