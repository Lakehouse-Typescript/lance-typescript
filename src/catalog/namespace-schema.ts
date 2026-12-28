import {
  type Field, type DataType as ArrowDataType, field as makeField,
} from 'arrow-typescript';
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
  return Object.keys(field.metadata).length ? field.metadata : undefined;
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

function jsonArrowType(type: ArrowDataType): LanceJsonArrowDataType {
  if (typeof type === 'string') {
    return { type: type === 'largeBinary' ? 'large_binary' : type === 'largeUtf8' ? 'large_utf8' : type };
  }
  const kind = type.kind;
  switch (kind) {
    case 'decimal': return { type: `decimal${type.bitWidth}`, length: type.precision * 1000 + type.scale };
    case 'time': return { type: type.unit === 's' || type.unit === 'ms' ? 'time32' : 'time64' };
    case 'timestamp':
      if (type.unit === 'us' && !type.timezone) return { type: 'timestamp' };
      return { type: `timestamp:${type.unit}${type.timezone ? ':' + type.timezone : ''}` };
    case 'list': case 'largeList':
      return { type: type.kind === 'list' ? 'list' : 'large_list', fields: [jsonArrowField(type.child)] };
    case 'struct': return { type: 'struct', fields: type.fields.map(jsonArrowField) };
    case 'denseUnion': case 'sparseUnion': return { type: 'union' };
    case 'fixedSizeBinary': return { type: 'fixed_size_binary', length: type.byteWidth };
    case 'fixedSizeList': return { type: 'fixed_size_list', fields: [jsonArrowField(type.child)], length: type.size };
    case 'map':
      if (type.keysSorted) throw new LanceError('UNSUPPORTED_FEATURE', 'Arrow maps with sorted keys cannot be represented in namespace JSON');
      return { type: 'map', fields: [jsonArrowField(type.child)] };
    case 'duration': return { type: type.unit === 'us' ? 'duration' : `duration:${type.unit}` };
  }
  throw new LanceError('UNSUPPORTED_FEATURE', `Arrow type ${kind} has no Lance namespace JSON representation`);
}

function metadataMap(metadata: ReadonlyMap<string, Uint8Array>): Record<string, string> | undefined {
  if (metadata.size === 0) return undefined;
  const decoder = new TextDecoder();
  return Object.fromEntries([...metadata].map(([key, value]) => [key, decoder.decode(value)]));
}

export function lanceDatasetJsonArrowSchema(dataset: LanceDataset): LanceJsonArrowSchema {
  const fields = dataset.schema
    .filter((field) => field.parentId === -1)
    .map((field) => makeField(
      field.name,
      arrowFieldType(field, dataset.schema),
      field.nullable,
      metadataMap(field.metadata),
    ));
  const metadata = metadataMap(dataset.manifest.schemaMetadata);
  return {
    fields: fields.map(jsonArrowField),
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
