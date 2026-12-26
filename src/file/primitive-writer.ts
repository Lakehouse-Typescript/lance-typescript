import { appendValues } from '../append-values.js';
import { LanceError } from '../errors.js';
import { parseLanceDecimalType } from './decimal.js';
import { encodeFloat16 } from './float16.js';
import { createFsstEncoder, type FsstEncoder } from './fsst.js';
import {
  concatBytes,
  encodePackedUint64,
  encodeProtoBytes,
  encodeProtoString,
  encodeProtoUint,
} from '../protobuf/writer.js';
import { readProtoFields } from '../protobuf/wire.js';
import type { LanceFieldDescriptor, LanceSchemaDescriptor } from './descriptor.js';
import { compressLanceBuffer, type LanceBufferCompression, type LanceCompressionEncoders } from './compression.js';
import { fixedSizeListItemNullability } from './fixed-size-list.js';
import type { LanceFileVersion } from './footer.js';
import { encodePcoFloatFile } from './pco-writer.js';
import { DEFAULT_MAX_MATERIALIZED_PAGE_ROWS } from './reader.js';
import {
  isVariableWidthType,
  primitiveBitWidth,
  primitiveByteWidth,
  variableOffsetBits,
  type LanceRepDefLayer,
  type LancePrimitiveValue,
} from './primitive-reader.js';
import {
  writeLanceFile,
  writeLanceFileChunks,
  writeLanceFileToSink,
  type LanceBufferRange,
  type LanceFileChunkWriter,
  type LancePageWriteInput,
  type WriteLanceFileInput,
} from './writer.js';
import { MAX_NESTED_REPEATED_FIELD_DEPTH } from '../structure-limits.js';

const PAGE_LAYOUT_TYPE = 'type.googleapis.com/lance.encodings21.PageLayout';
const PLANAR_LAYOUT_TYPE = 'type.googleapis.com/lance.encodings23.PlanarLayout';
const MAX_MINI_BLOCK_BYTES = 32_768;
const MAX_MINI_BLOCK_ITEMS = 1 << 15;
const MAX_PLANAR_SPARSE_DOMAIN_SIZE = 0xffff_fffe;

export interface LancePrimitiveColumnInput {
  readonly fieldId: number;
  readonly values: readonly LancePrimitiveColumnValue[];
  readonly inlineBlobPayloads?: Uint8Array;
  readonly inlineBlobPayloadsByFieldPath?: ReadonlyMap<string, Uint8Array>;
}

export type LancePrimitiveColumnValue =
  | LancePrimitiveValue
  | readonly LancePrimitiveColumnValue[]
  | LancePrimitiveColumnObject;

export interface LancePrimitiveColumnObject {
  readonly [key: string]: LancePrimitiveColumnValue;
}

export interface WritePrimitiveLanceFileInput {
  readonly schema: LanceSchemaDescriptor;
  readonly columns: readonly LancePrimitiveColumnInput[];
  readonly globalBuffers?: readonly Uint8Array[];
  /** Include CRC-32 for every page and column buffer. Enabled for dataset writes. */
  readonly bufferChecksums?: boolean;
  readonly version?: LanceFileVersion;
  readonly compressionEncoders?: LanceCompressionEncoders;
}

function alignEight(value: number): number {
  return Math.ceil(value / 8) * 8;
}

function fsstCompressiveEncoding(fsst: FsstEncoder, values: Uint8Array): Uint8Array {
  return encodeProtoBytes(6, concatBytes([
    encodeProtoBytes(1, fsst.symbolTable),
    encodeProtoBytes(2, values),
  ]));
}

function isNullType(logicalType: string): boolean {
  return logicalType === 'null';
}

function isStructRecord(value: unknown): value is Readonly<Record<string, unknown>> {
  return value !== null && typeof value === 'object' &&
    !Array.isArray(value) && !(value instanceof Uint8Array);
}

function recursiveMapLeafPaths(node: WritableRecursiveMapNode): WritableRecursiveMapLeaf[] {
  const leaves: WritableRecursiveMapLeaf[] = [{
    field: node.key,
    mapFields: node.path,
    listFields: [],
    repeatedFields: node.repeatedPath,
    structFields: [],
  }];
  if (node.childMap !== undefined) {
    leaves.push(...recursiveMapLeafPaths(node.childMap));
  } else if (node.valueStructLeaves !== undefined || node.valueStructNestedPrimitives !== undefined) {
    for (const path of node.valueStructLeaves ?? []) {
      leaves.push({
        field: path.field,
        mapFields: node.path,
        listFields: [],
        repeatedFields: node.repeatedPath,
        structFields: path.ancestors,
      });
    }
    for (const path of node.valueStructNestedPrimitives ?? []) {
      leaves.push({
        field: path.field,
        mapFields: node.path,
        listFields: path.containers.filter((container) => container.kind === 'repeated'),
        repeatedFields: node.repeatedPath,
        structFields: [],
        interleavedContainers: path.containers,
      });
    }
  } else {
    leaves.push({
      field: node.valueBlob ?? node.valueLeaf ?? node.value,
      mapFields: node.path,
      listFields: node.valueListFields ?? [],
      repeatedFields: [...node.repeatedPath, ...(node.valueListFields ?? [])],
      structFields: [],
    });
  }
  return leaves;
}

function recursiveMapRepeatedDepth(node: WritableRecursiveMapNode): number {
  const nestedPrimitiveDepth = (node.valueStructNestedPrimitives ?? []).reduce(
    (depth, path) => Math.max(
      depth,
      path.containers.filter((container) => container.kind === 'repeated').length,
    ),
    0,
  );
  const valueDepth = node.childMap === undefined
    ? node.repeatedPath.length + (node.valueListFields?.length ?? 0)
    : recursiveMapRepeatedDepth(node.childMap);
  return Math.max(valueDepth, nestedPrimitiveDepth);
}

function recursiveMapEntryValues(
  entry: unknown,
  node: WritableRecursiveMapNode,
): { readonly key: unknown; readonly value: unknown } {
  if (Array.isArray(entry)) {
    if (entry.length !== 2) {
      throw new LanceError('INVALID_ARGUMENT', `Map field ${node.field.id} entries must contain key and value`);
    }
    return { key: entry[0], value: entry[1] };
  }
  if (isStructRecord(entry) && Object.prototype.hasOwnProperty.call(entry, node.key.name) &&
      Object.prototype.hasOwnProperty.call(entry, node.value.name)) {
    return { key: entry[node.key.name], value: entry[node.value.name] };
  }
  throw new LanceError('INVALID_ARGUMENT', `Map field ${node.field.id} entries must be key/value pairs`);
}

function projectFixedSizeListMapValue(
  value: unknown,
  field: LanceFieldDescriptor,
): LancePrimitiveColumnValue {
  if (value !== null && !Array.isArray(value)) {
    throw new LanceError(
      'INVALID_ARGUMENT',
      'FixedSizeList field ' + field.id + ' values must be arrays or null',
    );
  }
  if (value === null && !field.nullable) {
    throw new LanceError('INVALID_ARGUMENT', 'FixedSizeList field ' + field.id + ' is not nullable');
  }
  return value as LancePrimitiveColumnValue;
}

function projectBlobDescriptorValue(
  value: unknown,
  field: LanceFieldDescriptor,
): LancePrimitiveColumnValue {
  if (value === null) {
    if (!field.nullable) {
      throw new LanceError('INVALID_ARGUMENT', `Blob field ${field.id} is not nullable`);
    }
    return null;
  }
  if (!isStructRecord(value)) {
    throw new LanceError('INVALID_ARGUMENT', `Blob field ${field.id} values must be descriptor objects or null`);
  }
  return value as LancePrimitiveColumnValue;
}

function projectListBlobValue(
  value: unknown,
  listFields: readonly LanceFieldDescriptor[],
  blobField: LanceFieldDescriptor,
  depth = 0,
): LancePrimitiveColumnValue {
  if (depth === listFields.length) return projectBlobDescriptorValue(value, blobField);
  const listField = listFields[depth]!;
  if (value === null) {
    if (!listField.nullable) {
      throw new LanceError('INVALID_ARGUMENT', `List field ${listField.id} is not nullable`);
    }
    return null;
  }
  if (!Array.isArray(value)) {
    throw new LanceError('INVALID_ARGUMENT', `List field ${listField.id} values must be arrays or null`);
  }
  return value.map((child) => projectListBlobValue(child, listFields, blobField, depth + 1));
}

function projectRecursiveMapLeaf(
  node: WritableRecursiveMapNode,
  value: unknown,
  leaf: LanceFieldDescriptor,
): LancePrimitiveColumnValue {
  if (value === null) {
    if (!node.field.nullable) {
      throw new LanceError('INVALID_ARGUMENT', `Map field ${node.field.id} is not nullable`);
    }
    return null;
  }
  if (!Array.isArray(value)) {
    throw new LanceError('INVALID_ARGUMENT', `Map field ${node.field.id} values must be entry arrays or null`);
  }
  const projected: LancePrimitiveColumnValue[] = [];
  for (const entry of value) {
    const parts = recursiveMapEntryValues(entry, node);
    const key = parts.key;
    if (key === null || (typeof key !== 'string' && typeof key !== 'number' &&
        typeof key !== 'bigint' && typeof key !== 'boolean' && !(key instanceof Uint8Array))) {
      throw new LanceError('INVALID_ARGUMENT', `Map field ${node.field.id} keys must be non-null primitive values`);
    }
    if (node.key.id === leaf.id) {
      projected.push(key as LancePrimitiveValue);
      continue;
    }
    if (node.childMap !== undefined) {
      projected.push(node.childMapListFields === undefined
        ? projectRecursiveMapLeaf(node.childMap, parts.value, leaf)
        : projectListRecursiveMapLeaf(
          parts.value,
          node.childMapListFields,
          node.childMap,
          leaf,
        ));
      continue;
    }
    const childValue = parts.value;
    if (node.valueBlob !== undefined && node.valueBlob.id === leaf.id) {
      projected.push(node.valueListFields === undefined
        ? projectBlobDescriptorValue(childValue, node.valueBlob)
        : projectListBlobValue(childValue, node.valueListFields, node.valueBlob));
      continue;
    }
    if (node.valueStructLeaves?.some((path) => path.field.id === leaf.id)) {
      projected.push(childValue as LancePrimitiveColumnValue);
      continue;
    }
    if ((node.valueLeaf ?? node.value).id !== leaf.id) {
      throw new LanceError('INTERNAL_ERROR', `Map field ${node.field.id} does not contain leaf ${leaf.id}`);
    }
    if (node.valueListFields !== undefined) {
      projected.push(projectListMapValue(childValue, node.valueListFields, node.valueLeaf!));
      continue;
    }
    if (fixedSizeListType(leaf.logicalType) !== undefined) {
      projected.push(projectFixedSizeListMapValue(childValue, node.value));
      continue;
    }
    if (childValue !== null && (typeof childValue !== 'string' && typeof childValue !== 'number' &&
        typeof childValue !== 'bigint' && typeof childValue !== 'boolean' &&
        !(childValue instanceof Uint8Array))) {
      throw new LanceError('INVALID_ARGUMENT', `Map value field ${node.value.id} must contain primitive values or null`);
    }
    if (childValue === null && !node.value.nullable) {
      throw new LanceError('INVALID_ARGUMENT', `Map value field ${node.value.id} is not nullable`);
    }
    projected.push(childValue as LancePrimitiveValue);
  }
  return projected;
}

function projectListMapLeaf(
  value: unknown,
  listFields: readonly LanceFieldDescriptor[],
  mapField: LanceFieldDescriptor,
  entries: LanceFieldDescriptor,
  key: LanceFieldDescriptor,
  mapValue: LanceFieldDescriptor,
  valueListFields: readonly LanceFieldDescriptor[],
  valueLeaf: LanceFieldDescriptor | undefined,
  leaf: LanceFieldDescriptor,
  depth = 0,
): LancePrimitiveColumnValue {
  if (depth < listFields.length) {
    const listField = listFields[depth]!;
    if (value === null) {
      if (!listField.nullable) {
        throw new LanceError('INVALID_ARGUMENT', `List field ${listField.id} is not nullable`);
      }
      return null;
    }
    if (!Array.isArray(value)) {
      throw new LanceError('INVALID_ARGUMENT', `List field ${listField.id} values must be arrays or null`);
    }
    return value.map((child) => projectListMapLeaf(
      child,
      listFields,
      mapField,
      entries,
      key,
      mapValue,
      valueListFields,
      valueLeaf,
      leaf,
      depth + 1,
    ));
  }

  if (value === null) {
    if (!mapField.nullable) {
      throw new LanceError('INVALID_ARGUMENT', `Map field ${mapField.id} is not nullable`);
    }
    return null;
  }
  if (!Array.isArray(value)) {
    throw new LanceError('INVALID_ARGUMENT', `Map field ${mapField.id} values must be entry arrays or null`);
  }
  return value.map((entry) => {
    let keyValue: unknown;
    let childValue: unknown;
    if (Array.isArray(entry)) {
      if (entry.length !== 2) {
        throw new LanceError('INVALID_ARGUMENT', `Map field ${mapField.id} entries must contain key and value`);
      }
      [keyValue, childValue] = entry;
    } else if (isStructRecord(entry) && Object.prototype.hasOwnProperty.call(entry, key.name) &&
        Object.prototype.hasOwnProperty.call(entry, mapValue.name)) {
      keyValue = entry[key.name];
      childValue = entry[mapValue.name];
    } else {
      throw new LanceError('INVALID_ARGUMENT', `Map field ${mapField.id} entries must be key/value pairs`);
    }
    if (keyValue === null || (typeof keyValue !== 'string' && typeof keyValue !== 'number' &&
        typeof keyValue !== 'bigint' && typeof keyValue !== 'boolean' && !(keyValue instanceof Uint8Array))) {
      throw new LanceError('INVALID_ARGUMENT', `Map field ${mapField.id} keys must be non-null primitive values`);
    }
    if (leaf.id === key.id) return keyValue as LancePrimitiveValue;
    if (valueLeaf !== undefined && leaf.id === valueLeaf.id) {
      if (valueListFields.length > 0) {
        return projectListMapValue(childValue, valueListFields, valueLeaf);
      }
      if (fixedSizeListType(valueLeaf.logicalType) !== undefined) {
        return projectFixedSizeListMapValue(childValue, valueLeaf);
      }
      if (childValue !== null && typeof childValue !== 'string' && typeof childValue !== 'number' &&
          typeof childValue !== 'bigint' && typeof childValue !== 'boolean' &&
          !(childValue instanceof Uint8Array)) {
        throw new LanceError('INVALID_ARGUMENT', `Map value field ${mapValue.id} must contain primitive values or null`);
      }
      if (childValue === null && !mapValue.nullable) {
        throw new LanceError('INVALID_ARGUMENT', `Map value field ${mapValue.id} is not nullable`);
      }
      return childValue as LancePrimitiveValue;
    }
    throw new LanceError('INTERNAL_ERROR', `Map field ${mapField.id} does not contain leaf ${leaf.id} beneath entries ${entries.id}`);
  });
}

function projectListMapBlobValue(
  value: unknown,
  listFields: readonly LanceFieldDescriptor[],
  mapField: LanceFieldDescriptor,
  key: LanceFieldDescriptor,
  blobField: LanceFieldDescriptor,
  depth = 0,
): LancePrimitiveColumnValue {
  if (depth < listFields.length) {
    const listField = listFields[depth]!;
    if (value === null) {
      if (!listField.nullable) {
        throw new LanceError('INVALID_ARGUMENT', `List field ${listField.id} is not nullable`);
      }
      return null;
    }
    if (!Array.isArray(value)) {
      throw new LanceError('INVALID_ARGUMENT', `List field ${listField.id} values must be arrays or null`);
    }
    return value.map((child) => projectListMapBlobValue(
      child,
      listFields,
      mapField,
      key,
      blobField,
      depth + 1,
    ));
  }

  if (value === null) {
    if (!mapField.nullable) {
      throw new LanceError('INVALID_ARGUMENT', `Map field ${mapField.id} is not nullable`);
    }
    return null;
  }
  if (!Array.isArray(value)) {
    throw new LanceError('INVALID_ARGUMENT', `Map field ${mapField.id} values must be entry arrays or null`);
  }
  return value.map((entry) => {
    let keyValue: unknown;
    let blobValue: unknown;
    if (Array.isArray(entry)) {
      if (entry.length !== 2) {
        throw new LanceError('INVALID_ARGUMENT', `Map field ${mapField.id} entries must contain key and value`);
      }
      [keyValue, blobValue] = entry;
    } else if (isStructRecord(entry) &&
        Object.prototype.hasOwnProperty.call(entry, key.name) &&
        Object.prototype.hasOwnProperty.call(entry, blobField.name)) {
      keyValue = entry[key.name];
      blobValue = entry[blobField.name];
    } else {
      throw new LanceError('INVALID_ARGUMENT', `Map field ${mapField.id} entries must be key/value pairs`);
    }
    if (keyValue === null || (typeof keyValue !== 'string' && typeof keyValue !== 'number' &&
        typeof keyValue !== 'bigint' && typeof keyValue !== 'boolean' &&
        !(keyValue instanceof Uint8Array))) {
      throw new LanceError('INVALID_ARGUMENT', `Map field ${mapField.id} keys must be non-null primitive values`);
    }
    if (blobValue !== null && !isStructRecord(blobValue)) {
      throw new LanceError('INVALID_ARGUMENT', `Map Blob value ${blobField.id} must be a descriptor or null`);
    }
    if (blobValue === null && !blobField.nullable) {
      throw new LanceError('INVALID_ARGUMENT', `Map Blob value ${blobField.id} is not nullable`);
    }
    return blobValue as LancePrimitiveColumnValue;
  });
}

function projectListMapListBlobValue(
  value: unknown,
  outerListFields: readonly LanceFieldDescriptor[],
  mapField: LanceFieldDescriptor,
  key: LanceFieldDescriptor,
  mapValue: LanceFieldDescriptor,
  valueListFields: readonly LanceFieldDescriptor[],
  blobField: LanceFieldDescriptor,
  depth = 0,
): LancePrimitiveColumnValue {
  if (depth < outerListFields.length) {
    const listField = outerListFields[depth]!;
    if (value === null) {
      if (!listField.nullable) {
        throw new LanceError('INVALID_ARGUMENT', `List field ${listField.id} is not nullable`);
      }
      return null;
    }
    if (!Array.isArray(value)) {
      throw new LanceError('INVALID_ARGUMENT', `List field ${listField.id} values must be arrays or null`);
    }
    return value.map((child) => projectListMapListBlobValue(
      child,
      outerListFields,
      mapField,
      key,
      mapValue,
      valueListFields,
      blobField,
      depth + 1,
    ));
  }
  if (value === null) {
    if (!mapField.nullable) {
      throw new LanceError('INVALID_ARGUMENT', `Map field ${mapField.id} is not nullable`);
    }
    return null;
  }
  if (!Array.isArray(value)) {
    throw new LanceError('INVALID_ARGUMENT', `Map field ${mapField.id} values must be entry arrays or null`);
  }
  return value.map((entry) => {
    let keyValue: unknown;
    let listValue: unknown;
    if (Array.isArray(entry)) {
      if (entry.length !== 2) {
        throw new LanceError('INVALID_ARGUMENT', `Map field ${mapField.id} entries must contain key and value`);
      }
      [keyValue, listValue] = entry;
    } else if (isStructRecord(entry) && Object.prototype.hasOwnProperty.call(entry, key.name) &&
        Object.prototype.hasOwnProperty.call(entry, mapValue.name)) {
      keyValue = entry[key.name];
      listValue = entry[mapValue.name];
    } else {
      throw new LanceError('INVALID_ARGUMENT', `Map field ${mapField.id} entries must be key/value pairs`);
    }
    if (keyValue === null || (typeof keyValue !== 'string' && typeof keyValue !== 'number' &&
        typeof keyValue !== 'bigint' && typeof keyValue !== 'boolean' && !(keyValue instanceof Uint8Array))) {
      throw new LanceError('INVALID_ARGUMENT', `Map field ${mapField.id} keys must be non-null primitive values`);
    }
    return projectListBlobValue(listValue, valueListFields, blobField);
  });
}

function projectListMapValue(
  value: unknown,
  listFields: readonly LanceFieldDescriptor[],
  leaf: LanceFieldDescriptor,
  depth = 0,
): LancePrimitiveColumnValue {
  if (depth < listFields.length) {
    const listField = listFields[depth]!;
    if (value === null) {
      if (!listField.nullable) {
        throw new LanceError('INVALID_ARGUMENT', `List field ${listField.id} is not nullable`);
      }
      return null;
    }
    if (!Array.isArray(value)) {
      throw new LanceError('INVALID_ARGUMENT', `List field ${listField.id} values must be arrays or null`);
    }
    return value.map((child) => projectListMapValue(child, listFields, leaf, depth + 1));
  }
  if (fixedSizeListType(leaf.logicalType) !== undefined) {
    return projectFixedSizeListMapValue(value, leaf);
  }
  if (value !== null && typeof value !== 'string' && typeof value !== 'number' &&
      typeof value !== 'bigint' && typeof value !== 'boolean' && !(value instanceof Uint8Array)) {
    throw new LanceError('INVALID_ARGUMENT', `List child ${leaf.id} must contain primitive values or null`);
  }
  if (value === null && !leaf.nullable) {
    throw new LanceError('INVALID_ARGUMENT', `List child ${leaf.id} is not nullable`);
  }
  return value as LancePrimitiveValue;
}

function projectListMapValues(
  value: unknown,
  listFields: readonly LanceFieldDescriptor[],
  mapField: LanceFieldDescriptor,
  key: LanceFieldDescriptor,
  mapValue: LanceFieldDescriptor,
  depth = 0,
): LancePrimitiveColumnValue {
  if (depth < listFields.length) {
    const listField = listFields[depth]!;
    if (value === null) {
      if (!listField.nullable) {
        throw new LanceError('INVALID_ARGUMENT', `List field ${listField.id} is not nullable`);
      }
      return null;
    }
    if (!Array.isArray(value)) {
      throw new LanceError('INVALID_ARGUMENT', `List field ${listField.id} values must be arrays or null`);
    }
    return value.map((child) => projectListMapValues(
      child,
      listFields,
      mapField,
      key,
      mapValue,
      depth + 1,
    ));
  }
  if (value === null) {
    if (!mapField.nullable) {
      throw new LanceError('INVALID_ARGUMENT', `Map field ${mapField.id} is not nullable`);
    }
    return null;
  }
  if (!Array.isArray(value)) {
    throw new LanceError('INVALID_ARGUMENT', `Map field ${mapField.id} values must be entry arrays or null`);
  }
  return value.map((entry) => {
    let keyValue: unknown;
    let childValue: unknown;
    if (Array.isArray(entry)) {
      if (entry.length !== 2) {
        throw new LanceError('INVALID_ARGUMENT', `Map field ${mapField.id} entries must contain key and value`);
      }
      [keyValue, childValue] = entry;
    } else if (isStructRecord(entry) && Object.prototype.hasOwnProperty.call(entry, key.name) &&
        Object.prototype.hasOwnProperty.call(entry, mapValue.name)) {
      keyValue = entry[key.name];
      childValue = entry[mapValue.name];
    } else {
      throw new LanceError('INVALID_ARGUMENT', `Map field ${mapField.id} entries must be key/value pairs`);
    }
    if (keyValue === null || (typeof keyValue !== 'string' && typeof keyValue !== 'number' &&
        typeof keyValue !== 'bigint' && typeof keyValue !== 'boolean' && !(keyValue instanceof Uint8Array))) {
      throw new LanceError('INVALID_ARGUMENT', `Map field ${mapField.id} keys must be non-null primitive values`);
    }
    if (childValue === null) {
      if (!mapValue.nullable) {
        throw new LanceError('INVALID_ARGUMENT', `Map value field ${mapValue.id} is not nullable`);
      }
      return null;
    }
    return childValue as LancePrimitiveColumnValue;
  });
}

function projectListRecursiveMapLeaf(
  value: unknown,
  listFields: readonly LanceFieldDescriptor[],
  map: WritableRecursiveMapNode,
  leaf: LanceFieldDescriptor,
  depth = 0,
): LancePrimitiveColumnValue {
  if (depth < listFields.length) {
    const listField = listFields[depth]!;
    if (value === null) {
      if (!listField.nullable) {
        throw new LanceError('INVALID_ARGUMENT', `List field ${listField.id} is not nullable`);
      }
      return null;
    }
    if (!Array.isArray(value)) {
      throw new LanceError('INVALID_ARGUMENT', `List field ${listField.id} values must be arrays or null`);
    }
    return value.map((child) => projectListRecursiveMapLeaf(
      child,
      listFields,
      map,
      leaf,
      depth + 1,
    ));
  }
  return projectRecursiveMapLeaf(map, value, leaf);
}

function extractListStructLeaf(
  value: LancePrimitiveColumnValue,
  listFields: readonly LanceFieldDescriptor[],
  structFields: readonly LanceFieldDescriptor[],
  leaf: LanceFieldDescriptor,
): {
  readonly value: LancePrimitiveColumnValue;
  readonly validityLayers: readonly (readonly (boolean | undefined)[])[];
} {
  if (structFields.length === 0) return { value, validityLayers: [] };
  const validityLayers = Array.from(
    { length: structFields.length + 1 },
    () => [] as (boolean | undefined)[],
  );
  const outerToInner = [...structFields].reverse();
  const visitStruct = (item: unknown): LancePrimitiveColumnValue => {
    const validities = new Array<boolean | undefined>(structFields.length);
    const rootStruct = structFields[structFields.length - 1]!;
    if (item === null) {
      if (!rootStruct.nullable) {
        throw new LanceError('INVALID_ARGUMENT', `List Struct field ${rootStruct.id} is not nullable`);
      }
      validities[structFields.length - 1] = false;
      validityLayers[0]!.push(undefined);
      for (let index = 0; index < validities.length; index += 1) {
        validityLayers[index + 1]!.push(validities[index]);
      }
      return null;
    }
    if (!isStructRecord(item)) {
      throw new LanceError('INVALID_ARGUMENT', `List Struct field ${rootStruct.id} values must be records or null`);
    }
    validities[structFields.length - 1] = true;
    let current: Readonly<Record<string, unknown>> | undefined = item;
    for (const ancestor of outerToInner.slice(1)) {
      if (current === undefined) continue;
      if (!Object.prototype.hasOwnProperty.call(current, ancestor.name)) {
        throw new LanceError('INVALID_ARGUMENT', `List Struct field ${ancestor.parentId} is missing child ${ancestor.name}`);
      }
      const nested: unknown = current[ancestor.name];
      const index = structFields.findIndex((candidate) => candidate.id === ancestor.id);
      if (nested === null) {
        if (!ancestor.nullable) {
          throw new LanceError('INVALID_ARGUMENT', `List Struct field ${ancestor.id} is not nullable`);
        }
        validities[index] = false;
        current = undefined;
      } else if (!isStructRecord(nested)) {
        throw new LanceError('INVALID_ARGUMENT', `List Struct field ${ancestor.id} values must be records or null`);
      } else {
        validities[index] = true;
        current = nested;
      }
    }

    let primitive: LancePrimitiveColumnValue = null;
    if (current !== undefined) {
      if (!Object.prototype.hasOwnProperty.call(current, leaf.name)) {
        throw new LanceError('INVALID_ARGUMENT', `List Struct field ${leaf.parentId} is missing child ${leaf.name}`);
      }
      const leafValue = current[leaf.name];
      if (isBlobDescriptorField(leaf)) {
        if (leafValue !== null && !isStructRecord(leafValue)) {
          throw new LanceError('INVALID_ARGUMENT', `List Struct Blob child ${leaf.id} must contain descriptors or null`);
        }
      } else if (fixedSizeListType(leaf.logicalType) !== undefined) {
        if (leafValue !== null && !Array.isArray(leafValue)) {
          throw new LanceError('INVALID_ARGUMENT', `List Struct FixedSizeList child ${leaf.id} must contain arrays or null`);
        }
      } else if (leafValue !== null && typeof leafValue !== 'string' && typeof leafValue !== 'number' &&
          typeof leafValue !== 'bigint' && typeof leafValue !== 'boolean' &&
          !(leafValue instanceof Uint8Array)) {
        throw new LanceError('INVALID_ARGUMENT', `List Struct child ${leaf.id} must contain primitive values`);
      }
      primitive = leafValue as LancePrimitiveColumnValue;
    }
    validityLayers[0]!.push(current === undefined ? undefined : primitive !== null);
    for (let index = 0; index < validities.length; index += 1) {
      validityLayers[index + 1]!.push(validities[index]);
    }
    return primitive;
  };
  const visitList = (listValue: unknown, listIndex: number): LancePrimitiveColumnValue => {
    const listField = listFields[listIndex]!;
    if (listValue === null) {
      if (!listField.nullable) {
        throw new LanceError('INVALID_ARGUMENT', `List field ${listField.id} is not nullable`);
      }
      return null;
    }
    if (!Array.isArray(listValue)) {
      throw new LanceError('INVALID_ARGUMENT', `List field ${listField.id} values must be arrays or null`);
    }
    return listValue.map((child) => listIndex + 1 < listFields.length
      ? visitList(child, listIndex + 1)
      : visitStruct(child));
  };
  if (listFields.length === 0) {
    throw new LanceError('INTERNAL_ERROR', 'List Struct paths require at least one List field');
  }
  return { value: visitList(value, 0), validityLayers };
}

function listStructDefinitionLevel(
  childLayer: 1 | 3,
  structLayers: readonly (1 | 3)[],
  validityLayers: readonly (readonly (boolean | undefined)[])[] | undefined,
  index: number,
  leafValid: boolean | undefined,
): number {
  if (leafValid === false) return Number(childLayer === 3);
  let definition = Number(childLayer === 3);
  for (let layer = 0; layer < structLayers.length; layer += 1) {
    if (structLayers[layer] === 3) definition += 1;
    if (validityLayers?.[layer + 1]?.[index] === false) return definition;
  }
  return 0;
}

function makeRecursiveMapStructLeafPage(
  value: LancePrimitiveColumnValue,
  repeatedFields: readonly LanceFieldDescriptor[],
  path: WritableRecursiveMapLeaf,
  version: LanceFileVersion,
): ReturnType<typeof makeConstantPage> {
  const extracted = extractListStructLeaf(value, repeatedFields, path.structFields, path.field);
  return makeListMiniBlockPage(
    extracted.value,
    repeatedFields,
    path.field,
    version,
    {
      mapEntriesStruct: true,
      structFields: path.structFields,
      structValidityLayers: extracted.validityLayers,
    },
  );
}

interface WritablePrimitiveRoot {
  readonly field: LanceFieldDescriptor;
  readonly leaf: LanceFieldDescriptor;
  readonly repeated: boolean;
  readonly packedStructFields?: readonly LanceFieldDescriptor[];
  readonly listFields?: readonly LanceFieldDescriptor[];
  readonly listMapFields?: {
    readonly mapField: LanceFieldDescriptor;
    readonly entries: LanceFieldDescriptor;
    readonly key: LanceFieldDescriptor;
    readonly value: LanceFieldDescriptor;
    readonly valueListFields: readonly LanceFieldDescriptor[];
    readonly valueBlob?: LanceFieldDescriptor;
    readonly valueListBlob?: LanceFieldDescriptor;
    readonly valueLeaf?: LanceFieldDescriptor;
    readonly valueStructLeaves?: readonly WritableStructLeaf[];
    readonly recursiveMap?: WritableRecursiveMapNode;
  };
  readonly mapFields?: {
    readonly entries: LanceFieldDescriptor;
    readonly key: LanceFieldDescriptor;
    readonly value: LanceFieldDescriptor;
    readonly recursiveMap?: WritableRecursiveMapNode;
    readonly valueBlob?: LanceFieldDescriptor;
    readonly valueListBlob?: LanceFieldDescriptor;
    readonly valueLeaf?: LanceFieldDescriptor;
    readonly valueListFields?: readonly LanceFieldDescriptor[];
    readonly valueStructLeaves?: readonly WritableStructLeaf[];
    readonly valueListStructLeaves?: readonly WritableListStructLeaf[];
    readonly valueStructNestedPrimitives?: readonly WritableNestedPrimitivePath[];
  };
  readonly structLeaves?: readonly WritableStructLeaf[];
  readonly structBlobs?: readonly WritableStructBlob[];
  readonly structMaps?: readonly WritableStructMap[];
  readonly structLists?: readonly WritableStructList[];
  readonly listStructLeaves?: readonly WritableListStructLeaf[];
  readonly listBlobs?: readonly WritableListBlob[];
  readonly nestedBlobs?: readonly WritableNestedBlobPath[];
  readonly nestedPrimitives?: readonly WritableNestedPrimitivePath[];
  readonly fixedSizeList?: { readonly itemType: string; readonly dimensions: readonly number[] };
}

interface WritableStructLeaf {
  readonly field: LanceFieldDescriptor;
  /** Struct ancestors ordered from the leaf's immediate parent out to the root. */
  readonly ancestors: readonly LanceFieldDescriptor[];
}

interface WritableStructBlob {
  readonly field: LanceFieldDescriptor;
  /** Struct ancestors ordered from the Blob field's immediate parent out to the root. */
  readonly ancestors: readonly LanceFieldDescriptor[];
}

interface WritableStructMap {
  readonly field: LanceFieldDescriptor;
  readonly entries: LanceFieldDescriptor;
  readonly key: LanceFieldDescriptor;
  readonly value: LanceFieldDescriptor;
  readonly valueLeaf?: LanceFieldDescriptor;
  readonly valueListFields?: readonly LanceFieldDescriptor[];
  readonly valueStructLeaves?: readonly WritableStructLeaf[];
  readonly nestedValue?: boolean;
  /** Struct ancestors ordered from the Map's immediate parent out to the root. */
  readonly ancestors: readonly LanceFieldDescriptor[];
}

interface WritableRecursiveMapNode {
  readonly field: LanceFieldDescriptor;
  readonly entries: LanceFieldDescriptor;
  readonly key: LanceFieldDescriptor;
  readonly value: LanceFieldDescriptor;
  readonly path: readonly LanceFieldDescriptor[];
  readonly repeatedPath: readonly LanceFieldDescriptor[];
  readonly valueListFields?: readonly LanceFieldDescriptor[];
  readonly childMapListFields?: readonly LanceFieldDescriptor[];
  readonly valueLeaf?: LanceFieldDescriptor;
  readonly valueStructLeaves?: readonly WritableStructLeaf[];
  readonly valueStructNestedPrimitives?: readonly WritableNestedPrimitivePath[];
  readonly valueBlob?: LanceFieldDescriptor;
  readonly childMap?: WritableRecursiveMapNode;
}

interface WritableRecursiveMapLeaf {
  readonly field: LanceFieldDescriptor;
  readonly mapFields: readonly LanceFieldDescriptor[];
  readonly listFields: readonly LanceFieldDescriptor[];
  readonly repeatedFields: readonly LanceFieldDescriptor[];
  readonly structFields: readonly LanceFieldDescriptor[];
  readonly interleavedContainers?: readonly LanceFieldDescriptor[];
}

interface WritableStructList {
  readonly field: LanceFieldDescriptor;
  readonly listFields: readonly LanceFieldDescriptor[];
  readonly leaf: LanceFieldDescriptor;
  readonly structFields: readonly LanceFieldDescriptor[];
  /** Struct ancestors ordered from the List's immediate parent out to the root. */
  readonly ancestors: readonly LanceFieldDescriptor[];
}

interface WritableListStructLeaf {
  readonly listFields: readonly LanceFieldDescriptor[];
  readonly field: LanceFieldDescriptor;
  /** Struct fields ordered from the leaf's immediate parent out to the List item. */
  readonly structFields: readonly LanceFieldDescriptor[];
}

interface WritableListBlob {
  readonly listFields: readonly LanceFieldDescriptor[];
  readonly field: LanceFieldDescriptor;
  /** Struct fields between the innermost List item and the Blob field. */
  readonly structFields: readonly LanceFieldDescriptor[];
}

interface WritableNestedBlobPath {
  readonly field: LanceFieldDescriptor;
  /** Struct and List containers ordered from the top-level root to the Blob parent. */
  readonly containers: readonly LanceFieldDescriptor[];
}

interface WritableNestedPrimitivePath {
  readonly field: LanceFieldDescriptor;
  /** Struct, List, and Map containers ordered from the top-level root to the primitive field. */
  readonly containers: readonly LanceFieldDescriptor[];
}

function fixedSizeListType(logicalType: string): { readonly itemType: string; readonly dimension: number } | undefined {
  const match = /^fixed_size_list:(.+):(\d+)$/u.exec(logicalType);
  if (match === null) return undefined;
  const dimension = Number(match[2]);
  if (!Number.isSafeInteger(dimension) || dimension < 1) {
    throw new LanceError('INVALID_ARGUMENT', 'FixedSizeList dimension must be a positive safe integer');
  }
  return { itemType: match[1]!, dimension };
}

function fixedSizeListShape(logicalType: string): {
  readonly dimensions: readonly number[];
  readonly itemType: string;
} {
  const dimensions: number[] = [];
  let itemType = logicalType;
  while (fixedSizeListType(itemType) !== undefined) {
    const layer = fixedSizeListType(itemType)!;
    dimensions.push(layer.dimension);
    itemType = layer.itemType;
    if (dimensions.length > 64) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'FixedSizeList nesting exceeds the supported limit');
    }
  }
  if (dimensions.length === 0) {
    throw new LanceError('INVALID_ARGUMENT', `Field type ${logicalType} is not a FixedSizeList`);
  }
  return { dimensions, itemType };
}

function assertSparseFixedSizeListField(field: LanceFieldDescriptor, version: LanceFileVersion): void {
  if (version.major !== 2 || version.minor < 2) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Nested FixedSizeList writing is supported from Lance 2.2');
  }
  const itemType = fixedSizeListShape(field.logicalType).itemType;
  if (isVariableWidthType(itemType)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'FixedSizeList Map values require fixed-width primitive items');
  }
  if (!isNullType(itemType)) primitiveByteWidth(itemType);
}

function assertPrimitiveType(field: LanceFieldDescriptor): void {
  if (!isNullType(field.logicalType) && !isVariableWidthType(field.logicalType)) {
    primitiveByteWidth(field.logicalType);
  }
}

function assertSchema(
  schema: LanceSchemaDescriptor,
  version: LanceFileVersion,
  compressionEncoders?: LanceCompressionEncoders,
): readonly WritablePrimitiveRoot[] {
  const fieldIds = new Set<number>();
  const children = new Map<number, LanceFieldDescriptor[]>();
  for (const field of schema.fields) {
    if (fixedSizeListType(field.logicalType) !== undefined) {
      fixedSizeListItemNullability(field.logicalType, field.metadata, 'INVALID_ARGUMENT');
    }
    if (fieldIds.has(field.id)) {
      throw new LanceError('INVALID_ARGUMENT', `Duplicate schema field id ${field.id}`);
    }
    fieldIds.add(field.id);
    if (field.parentId !== -1) {
      const siblings = children.get(field.parentId) ?? [];
      siblings.push(field);
      children.set(field.parentId, siblings);
    }
  }
  const roots = schema.fields.filter((field) => field.parentId === -1);
  const rootFieldIds = new Set(roots.map((field) => field.id));
  for (const field of schema.fields) {
    if (field.parentId !== -1 && !fieldIds.has(field.parentId)) {
      throw new LanceError('INVALID_ARGUMENT', `Field ${field.id} references missing parent ${field.parentId}`);
    }
    if (field.metadata.has(PLANAR_CODECS_METADATA_KEY)) {
      if (version.major !== 2 || version.minor !== 3 || field.kind !== 'leaf') {
        throw new LanceError('UNSUPPORTED_VERSION', 'Planar codec selection requires a Lance 2.3 leaf field');
      }
      planarUsesCurrentCodecs(field);
    }
    const compressionMode = fieldMetadataText(field, PLANAR_GENERAL_COMPRESSION_METADATA_KEY);
    if (compressionMode === 'fsst') {
      if (version.major !== 2 || version.minor < 1) {
        throw new LanceError('UNSUPPORTED_VERSION', 'FSST writing requires stable Lance file version 2.1 or later');
      }
      if (field.kind !== 'leaf' || !isVariableWidthType(field.logicalType)) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'FSST compression requires a variable-width leaf field');
      }
      if (fieldMetadataText(field, PLANAR_GENERAL_COMPRESSION_LEVEL_METADATA_KEY) !== undefined) {
        throw new LanceError(
          'INVALID_ARGUMENT',
          'Field metadata lance-encoding:compression-level requires lz4 or zstd compression',
        );
      }
    }
    if (fieldMetadataText(field, PLANAR_GENERAL_COMPRESSION_METADATA_KEY) === 'pcodec') {
      if (version.major !== 2 || version.minor !== 3) {
        throw new LanceError('UNSUPPORTED_VERSION', 'Pcodec writing requires opt-in Lance file version 2.3');
      }
      if (field.kind !== 'leaf') {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Pcodec requires a float scalar or FixedSizeList leaf');
      }
      planarPcodecSettings(field, planarFixedSizeListScalarType(field.logicalType));
    }
    if (field.metadata.has(PLANAR_BYTE_STREAM_SPLIT_MODE_METADATA_KEY)) {
      if (version.major !== 2 || version.minor < 1) {
        throw new LanceError('UNSUPPORTED_VERSION', 'ByteStreamSplit mode metadata requires Lance file version 2.1 or later');
      }
      if (field.kind !== 'leaf') {
        throw new LanceError('INVALID_ARGUMENT', 'ByteStreamSplit mode metadata requires a leaf field');
      }
      const bssMode = planarByteStreamSplitMode(field);
      if (version.minor < 3 && bssMode === 'on' &&
          (fixedSizeListType(field.logicalType) !== undefined || isVariableWidthType(field.logicalType) ||
            isNullType(field.logicalType) || ![32, 64].includes(primitiveBitWidth(field.logicalType)))) {
        throw new LanceError(
          'UNSUPPORTED_FEATURE',
          'Stable ByteStreamSplit mode requires a fixed-width scalar with 32- or 64-bit values',
        );
      }
    }
    if (field.metadata.has(PLANAR_AXIS_DELTA_MODE_METADATA_KEY)) {
      if (version.major !== 2 || version.minor !== 3) {
        throw new LanceError('UNSUPPORTED_VERSION', 'AxisDelta writing requires opt-in Lance file version 2.3');
      }
      if (!rootFieldIds.has(field.id) || field.kind !== 'leaf' ||
          fixedSizeListType(field.logicalType) === undefined) {
        throw new LanceError(
          'INVALID_ARGUMENT',
          `Field metadata lance-encoding:axis-delta on field ${field.id} requires a top-level FixedSizeList tensor`,
        );
      }
      const dimensions: number[] = [];
      let scalarType = field.logicalType;
      while (fixedSizeListType(scalarType) !== undefined) {
        const fixed = fixedSizeListType(scalarType)!;
        dimensions.push(fixed.dimension);
        scalarType = fixed.itemType;
      }
      const mode = planarAxisDeltaMode(field);
      if (mode.kind !== 'off' && mode.axis !== undefined && mode.axis >= dimensions.length) {
        throw new LanceError('INVALID_ARGUMENT', 'AxisDelta axis is outside the tensor dimensions');
      }
      if (mode.kind === 'on' && !isPlanarAxisDeltaIntegerType(scalarType)) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'AxisDelta requires an integer FixedSizeList tensor');
      }
    }
    if (version.major === 2 && version.minor === 3 && field.kind === 'leaf') {
      const usesPcodec = fieldMetadataText(field, PLANAR_GENERAL_COMPRESSION_METADATA_KEY) === 'pcodec';
      const usesFsst = fieldMetadataText(field, PLANAR_GENERAL_COMPRESSION_METADATA_KEY) === 'fsst';
      const generalCompression = usesPcodec || usesFsst ? undefined : planarGeneralCompressionSettings(field);
      if (generalCompression !== undefined) {
        const hasEncoder = generalCompression.scheme === 'lz4'
          ? compressionEncoders?.lz4 !== undefined
          : compressionEncoders?.zstd !== undefined;
        if (!hasEncoder) {
          throw new LanceError(
            'UNSUPPORTED_FEATURE',
            `Writing ${generalCompression.scheme} Planar values requires a compression encoder`,
          );
        }
      }
    }
    if (version.major === 2 && version.minor === 3 && field.kind === 'leaf') {
      planarDictionaryValuesCompressionSettings(field);
    }
    if (hasPackedStructEncodingMetadata(field) && !isPackedStructField(field) &&
        !isBlobDescriptorField(field)) {
      throw new LanceError(
        'INVALID_ARGUMENT',
        `Packed Struct encoding metadata on field ${field.id} requires a root Struct field`,
      );
    }
    if (isPackedStructField(field) && !isBlobDescriptorField(field) &&
        (version.major !== 2 || version.minor < 1)) {
      throw new LanceError('UNSUPPORTED_VERSION', 'Packed Struct writing requires stable Lance file version 2.1 or later');
    }
    if (isBlobDescriptorField(field) && (version.major !== 2 || version.minor < 2)) {
      throw new LanceError('UNSUPPORTED_VERSION', 'Blob v2 descriptors require Lance file version 2.2 or later');
    }
  }

  const validatePackedStructChildren = (parent: LanceFieldDescriptor, depth = 0): void => {
    if (depth > 32) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Packed Struct nesting exceeds the supported depth');
    }
    const nestedFields = children.get(parent.id) ?? [];
    if (nestedFields.length === 0) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Packed Struct writing requires at least one child field');
    }
    const childNames = new Set<string>();
    for (const child of nestedFields) {
      if (childNames.has(child.name)) {
        throw new LanceError('INVALID_ARGUMENT', `Packed Struct field ${parent.id} has duplicate child name ${child.name}`);
      }
      childNames.add(child.name);
      if (child.nullable) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Packed Struct children must be non-nullable');
      }
      if (child.kind === 'leaf') {
        if (fixedSizeListType(child.logicalType) !== undefined) {
          if (version.major !== 2 || (version.minor !== 2 && version.minor !== 3)) {
            throw new LanceError(
              'UNSUPPORTED_FEATURE',
              'Packed Struct FixedSizeList children require Lance 2.2 FullZip or Lance 2.3 Planar pages',
            );
          }
          const { itemType } = fixedSizeListShape(child.logicalType);
          if (isVariableWidthType(itemType)) {
            throw new LanceError(
              'UNSUPPORTED_FEATURE',
              'Packed Struct FixedSizeList children require fixed-width primitive items',
            );
          }
          if (!isNullType(itemType)) primitiveByteWidth(itemType);
          if (version.major === 2 && version.minor === 3 &&
              fieldMetadataText(child, PLANAR_GENERAL_COMPRESSION_METADATA_KEY) === 'pcodec') {
            throw new LanceError(
              'UNSUPPORTED_FEATURE',
              'Pcodec cannot encode a Packed Struct FixedSizeList child per value',
            );
          }
          if (version.major === 2 && (version.minor === 2 || version.minor === 3)) {
            const generalCompression = planarGeneralCompressionSettings(child);
            if (generalCompression !== undefined) {
              const hasEncoder = generalCompression.scheme === 'lz4'
                ? compressionEncoders?.lz4 !== undefined
                : compressionEncoders?.zstd !== undefined;
              if (!hasEncoder) {
                throw new LanceError(
                  'UNSUPPORTED_FEATURE',
                  `Writing ${generalCompression.scheme} PackedStruct FixedSizeList values requires a compression encoder`,
                );
              }
            }
          }
          continue;
        }
        if ((children.get(child.id)?.length ?? 0) > 0 || isNullType(child.logicalType)) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'Packed Struct leaves must be supported primitive fields');
        }
        assertPrimitiveType(child);
        if (version.major === 2 && version.minor === 1 && isVariableWidthType(child.logicalType)) {
          throw new LanceError(
            'UNSUPPORTED_FEATURE',
            'Lance 2.1 Packed Struct pages require fixed-width primitive children',
          );
        }
        if (version.major === 2 && version.minor === 3) {
          const generalCompression = planarGeneralCompressionSettings(child);
          if (generalCompression !== undefined) {
            const hasEncoder = generalCompression.scheme === 'lz4'
              ? compressionEncoders?.lz4 !== undefined
              : compressionEncoders?.zstd !== undefined;
            if (!hasEncoder) {
              throw new LanceError(
                'UNSUPPORTED_FEATURE',
                `Writing ${generalCompression.scheme} PackedStruct child values requires a compression encoder`,
              );
            }
          }
        } else if (version.major === 2 && version.minor === 2 && isVariableWidthType(child.logicalType)) {
          const generalCompression = planarGeneralCompressionSettings(child);
          if (generalCompression !== undefined) {
            const hasEncoder = generalCompression.scheme === 'lz4'
              ? compressionEncoders?.lz4 !== undefined
              : compressionEncoders?.zstd !== undefined;
            if (!hasEncoder) {
              throw new LanceError(
                'UNSUPPORTED_FEATURE',
                `Writing ${generalCompression.scheme} PackedStruct child values requires a compression encoder`,
              );
            }
          }
        }
      } else if (child.kind === 'parent' && child.logicalType === 'struct') {
        if (version.major === 2 && version.minor === 1) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'Nested Packed Struct children require Lance 2.2 FullZip pages');
        }
        validatePackedStructChildren(child, depth + 1);
      } else {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Packed Struct children must be primitive leaves or nested Structs');
      }
    }
  };

  const collectStructBlobs = (
    parent: LanceFieldDescriptor,
    ancestors: readonly LanceFieldDescriptor[],
  ): WritableStructBlob[] => {
    const currentAncestors = [parent, ...ancestors];
    const nestedFields = children.get(parent.id) ?? [];
    const blobs: WritableStructBlob[] = [];
    for (const child of nestedFields) {
      if (isBlobDescriptorField(child)) {
        validatePackedStructChildren(child);
        blobs.push({ field: child, ancestors: currentAncestors });
      } else if (child.kind === 'parent' && child.logicalType === 'struct') {
        blobs.push(...collectStructBlobs(child, currentAncestors));
      }
    }
    return blobs;
  };

  const collectNestedBlobPaths = (root: LanceFieldDescriptor): WritableNestedBlobPath[] => {
    const paths: WritableNestedBlobPath[] = [];
    const visit = (
      field: LanceFieldDescriptor,
      containers: readonly LanceFieldDescriptor[],
      depth: number,
    ): void => {
      if (depth > 64) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Nested Blob paths exceed the supported schema depth');
      }
      if (isBlobDescriptorField(field)) {
        let seenList = false;
        let seenStructAfterList = false;
        const interleaved = containers.some((container) => {
          if (container.kind === 'repeated') {
            const matched = seenStructAfterList;
            seenList = true;
            return matched;
          }
          if (seenList && container.kind === 'parent' && container.logicalType === 'struct') {
            seenStructAfterList = true;
          }
          return false;
        });
        if (interleaved) paths.push({ field, containers });
        return;
      }
      if ((field.kind !== 'parent' || field.logicalType !== 'struct') &&
          (field.kind !== 'repeated' ||
            (field.logicalType !== 'list' && field.logicalType !== 'large_list'))) {
        return;
      }
      if (field.kind === 'repeated' && (children.get(field.id)?.length ?? 0) !== 1) {
        throw new LanceError('INVALID_ARGUMENT', `List field ${field.id} must have exactly one child`);
      }
      const nextContainers = [...containers, field];
      for (const child of children.get(field.id) ?? []) {
        visit(child, nextContainers, depth + 1);
      }
    };
    visit(root, [], 0);
    return paths;
  };

  const collectNestedPrimitivePaths = (
    root: LanceFieldDescriptor,
    initialContainers: readonly LanceFieldDescriptor[] = [],
    allowFixedSizeListLeaves = false,
  ): WritableNestedPrimitivePath[] => {
    const paths: WritableNestedPrimitivePath[] = [];
    const visit = (
      field: LanceFieldDescriptor,
      containers: readonly LanceFieldDescriptor[],
      depth: number,
    ): void => {
      if (depth > 64) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Nested primitive paths exceed the supported schema depth');
      }
      if (isBlobDescriptorField(field)) {
        if (containers.filter((container) =>
          container.kind === 'repeated' && container.logicalType === 'map').length > 1) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'Nested Map Blob values are not supported in this path');
        }
        return;
      }
      if (field.kind === 'leaf') {
        let seenList = false;
        let seenStructAfterList = false;
        const interleaved = containers.some((container) => {
          if (container.kind === 'repeated') {
            const matched = seenStructAfterList;
            seenList = true;
            return matched;
          }
          if (seenList && container.kind === 'parent' && container.logicalType === 'struct') {
            seenStructAfterList = true;
          }
          return false;
        });
        let seenListBeforeMap = false;
        let mapNestedInList = false;
        for (const container of containers) {
          if (container.kind !== 'repeated') continue;
          if (container.logicalType === 'list' || container.logicalType === 'large_list') {
            seenListBeforeMap = true;
          } else if (container.logicalType === 'map' && seenListBeforeMap) {
            mapNestedInList = true;
          }
        }
        const nestedPath = interleaved || mapNestedInList;
        const fixedSizeList = fixedSizeListType(field.logicalType);
        if (fixedSizeList !== undefined || isNullType(field.logicalType)) {
          if (nestedPath && fixedSizeList !== undefined && !allowFixedSizeListLeaves) {
            throw new LanceError('UNSUPPORTED_FEATURE', 'Nested Map values require supported primitive leaves');
          }
          if (fixedSizeList !== undefined && allowFixedSizeListLeaves) {
            assertSparseFixedSizeListField(field, version);
            if (nestedPath) paths.push({ field, containers });
          } else if (isNullType(field.logicalType) && nestedPath) {
            paths.push({ field, containers });
          }
          return;
        }
        assertPrimitiveType(field);
        if (nestedPath) {
          if (containers.filter((container) => container.kind === 'repeated').length > MAX_NESTED_REPEATED_FIELD_DEPTH) {
            throw new LanceError('UNSUPPORTED_FEATURE', 'Interleaved primitive paths exceed the supported nesting depth');
          }
          paths.push({ field, containers });
        }
        return;
      }
      if (field.kind === 'repeated' && field.logicalType === 'map') {
        if (version.major !== 2 || version.minor < 2) {
          throw new LanceError('UNSUPPORTED_VERSION', 'Map fields require stable Lance file version 2.2');
        }
        const entries = (children.get(field.id) ?? [])[0];
        const entryChildren = entries === undefined ? [] : children.get(entries.id) ?? [];
        const key = entryChildren[0];
        const value = entryChildren[1];
        if ((children.get(field.id)?.length ?? 0) !== 1 ||
            entries?.kind !== 'parent' || entries.logicalType !== 'struct' ||
            entries.nullable || entryChildren.length !== 2 ||
            key?.kind !== 'leaf' || key.name !== 'key' || key.nullable ||
            (children.get(key.id)?.length ?? 0) > 0 ||
            key.logicalType === 'null' || fixedSizeListType(key.logicalType) !== undefined ||
            value?.name !== 'value') {
          throw new LanceError('INVALID_ARGUMENT', `Map field ${field.id} must contain one non-nullable key/value Struct`);
        }
        assertPrimitiveType(key);
        visit(key, [...containers, field, entries], depth + 1);
        visit(value, [...containers, field, entries], depth + 1);
        return;
      }
      if ((field.kind !== 'parent' || field.logicalType !== 'struct') &&
          (field.kind !== 'repeated' ||
            (field.logicalType !== 'list' && field.logicalType !== 'large_list'))) {
        return;
      }
      if (field.kind === 'repeated' && (children.get(field.id)?.length ?? 0) !== 1) {
        throw new LanceError('INVALID_ARGUMENT', `List field ${field.id} must have exactly one child`);
      }
      const nextContainers = [...containers, field];
      for (const child of children.get(field.id) ?? []) {
        visit(child, nextContainers, depth + 1);
      }
    };
    visit(root, initialContainers, 0);
    return paths;
  };

  const hasValueThroughNestedList = (
    root: LanceFieldDescriptor,
    throughList = false,
  ): boolean => {
    const visit = (field: LanceFieldDescriptor, throughList: boolean, depth: number): boolean => {
      if (depth > 64) return false;
      if (isBlobDescriptorField(field) || field.kind === 'leaf') return throughList;
      if (field.kind === 'repeated' && field.logicalType === 'map') return throughList;
      if ((field.kind !== 'parent' || field.logicalType !== 'struct') &&
          (field.kind !== 'repeated' ||
            (field.logicalType !== 'list' && field.logicalType !== 'large_list'))) {
        return false;
      }
      const nextThroughList = throughList || field.kind === 'repeated';
      return (children.get(field.id) ?? []).some((child) => visit(child, nextThroughList, depth + 1));
    };
    return (children.get(root.id) ?? []).some((child) => visit(child, throughList, 1));
  };
  const assertNestedBlobVersion = (paths: readonly WritableNestedBlobPath[]): void => {
    if (paths.length === 0) return;
    if (version.major !== 2 || version.minor < 2) {
      throw new LanceError('UNSUPPORTED_VERSION', 'Nested Blob paths require Lance file version 2.2 or later');
    }
  };
  const assertNestedPrimitiveVersion = (paths: readonly WritableNestedPrimitivePath[]): void => {
    if (paths.length === 0) return;
    if (version.major !== 2 || version.minor < 1) {
      throw new LanceError('UNSUPPORTED_VERSION', 'Interleaved primitive paths require Lance file version 2.1 or later');
    }
  };

  const collectStructLeaves = (
    parent: LanceFieldDescriptor,
    ancestors: readonly LanceFieldDescriptor[],
  ): WritableStructLeaf[] => {
    const currentAncestors = [parent, ...ancestors];
    const nestedFields = children.get(parent.id) ?? [];
    if (nestedFields.length === 0) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Empty Struct fields are not supported by this writer');
    }
    const leaves: WritableStructLeaf[] = [];
    for (const child of nestedFields) {
      if (isBlobDescriptorField(child)) continue;
      if (child.kind === 'leaf') {
        if ((children.get(child.id)?.length ?? 0) > 0) {
          throw new LanceError('INVALID_ARGUMENT', `Primitive Struct child ${child.id} cannot have children`);
        }
        const fixedSizeList = fixedSizeListType(child.logicalType);
        if (fixedSizeList === undefined) {
          assertPrimitiveType(child);
        } else {
          const scalarType = fixedSizeListShape(child.logicalType).itemType;
          if (version.minor < 3 && isVariableWidthType(scalarType)) {
            throw new LanceError('UNSUPPORTED_FEATURE', 'FixedSizeList Struct children require supported primitive items');
          }
          if (!isNullType(scalarType) && !isVariableWidthType(scalarType)) primitiveByteWidth(scalarType);
        }
        leaves.push({ field: child, ancestors: currentAncestors });
      } else if (child.kind === 'parent' && child.logicalType === 'struct') {
        leaves.push(...collectStructLeaves(child, currentAncestors));
      } else if (child.kind === 'repeated' &&
          (child.logicalType === 'map' || child.logicalType === 'list' || child.logicalType === 'large_list')) {
        continue;
      } else {
        throw new LanceError(
          'UNSUPPORTED_FEATURE',
          'Struct writing supports nested Structs with primitive leaves',
        );
      }
    }
    return leaves;
  };

  const collectStructMaps = (
    parent: LanceFieldDescriptor,
    ancestors: readonly LanceFieldDescriptor[],
  ): WritableStructMap[] => {
    const currentAncestors = [parent, ...ancestors];
    const nestedFields = children.get(parent.id) ?? [];
    const maps: WritableStructMap[] = [];
    for (const child of nestedFields) {
      if (isBlobDescriptorField(child)) continue;
      if (child.kind === 'parent' && child.logicalType === 'struct') {
        maps.push(...collectStructMaps(child, currentAncestors));
        continue;
      }
      if (child.kind !== 'repeated' || child.logicalType !== 'map') {
        if (child.kind === 'leaf' || child.kind === 'repeated' &&
            (child.logicalType === 'list' || child.logicalType === 'large_list')) continue;
        throw new LanceError(
          'UNSUPPORTED_FEATURE',
          'Struct Map fields require primitive scalar or nested primitive List values',
        );
      }
      if (version.major !== 2 || version.minor < 2) {
        throw new LanceError('UNSUPPORTED_VERSION', 'Map fields require stable Lance file version 2.2');
      }
      const entries = children.get(child.id)?.[0];
      const entryChildren = entries === undefined ? [] : children.get(entries.id) ?? [];
      const key = entryChildren[0];
      const value = entryChildren[1];
      if (children.get(child.id)?.length !== 1 || entries?.kind !== 'parent' ||
          entries.logicalType !== 'struct' || entries.nullable || entryChildren.length !== 2 ||
          key?.kind !== 'leaf' || key.name !== 'key' || key.nullable ||
          value === undefined || value.name !== 'value' ||
          (children.get(key.id)?.length ?? 0) !== 0 || key.logicalType === 'null' ||
          fixedSizeListType(key.logicalType) !== undefined) {
        throw new LanceError(
          'UNSUPPORTED_FEATURE',
          'Map fields nested in Structs require primitive scalar keys and supported values',
        );
      }
      assertPrimitiveType(key);
      let valueLeaf: LanceFieldDescriptor | undefined;
      let valueListFields: LanceFieldDescriptor[] | undefined;
      let valueStructLeaves: WritableStructLeaf[] | undefined;
      let nestedValue = value.kind === 'repeated' && value.logicalType === 'map';
      if (value.kind === 'repeated' && !nestedValue) {
        let item = value;
        for (let depth = 0; depth < MAX_NESTED_REPEATED_FIELD_DEPTH; depth += 1) {
          const items = children.get(item.id) ?? [];
          if (items.length !== 1) break;
          const child = items[0]!;
          if (child.kind === 'parent' && child.logicalType === 'struct' ||
              child.kind === 'repeated' && child.logicalType === 'map') {
            nestedValue = true;
            break;
          }
          if (child.kind !== 'repeated') break;
          item = child;
        }
      }
      if (nestedValue) {
        if (collectNestedPrimitivePaths(value, [child, entries], true).length === 0) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'Nested Map values require primitive leaves');
        }
      } else if (value.kind === 'leaf') {
        if ((children.get(value.id)?.length ?? 0) !== 0) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'Map values in Structs require supported primitive values');
        }
        if (fixedSizeListType(value.logicalType) !== undefined) assertSparseFixedSizeListField(value, version);
        else assertPrimitiveType(value);
        valueLeaf = value;
      } else if (value.kind === 'repeated') {
        valueListFields = [];
        let current = value;
        for (let depth = 0; depth < MAX_NESTED_REPEATED_FIELD_DEPTH; depth += 1) {
          if (current.kind !== 'repeated' ||
              (current.logicalType !== 'list' && current.logicalType !== 'large_list')) {
            throw new LanceError('UNSUPPORTED_FEATURE', 'Map values in Structs support nested primitive Lists');
          }
          valueListFields.push(current);
          const listChildren = children.get(current.id) ?? [];
          if (listChildren.length !== 1) {
            throw new LanceError('UNSUPPORTED_FEATURE', `List field ${current.id} must have exactly one child`);
          }
          const listChild = listChildren[0]!;
          if (listChild.kind === 'leaf') {
            if ((children.get(listChild.id)?.length ?? 0) !== 0) {
              throw new LanceError('UNSUPPORTED_FEATURE', 'Map List values in Structs require primitive leaves');
            }
            if (fixedSizeListType(listChild.logicalType) !== undefined) assertSparseFixedSizeListField(listChild, version);
            else assertPrimitiveType(listChild);
            valueLeaf = listChild;
            break;
          }
          if (listChild.kind !== 'repeated' || depth === MAX_NESTED_REPEATED_FIELD_DEPTH - 1) {
            throw new LanceError('UNSUPPORTED_FEATURE', 'Map values in Structs exceed the supported nesting depth');
          }
          current = listChild;
        }
        if (valueLeaf === undefined) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'Map values in Structs require a primitive scalar List leaf');
        }
      } else if (value.kind === 'parent' && value.logicalType === 'struct') {
        if (isBlobDescriptorField(value)) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'Map Struct values in Structs require primitive leaves');
        }
        valueStructLeaves = collectStructLeaves(value, []);
        const nestedPrimitivePaths = collectNestedPrimitivePaths(value, [child, entries], true);
        if (valueStructLeaves.length === 0 && nestedPrimitivePaths.length === 0) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'Map Struct values require at least one primitive leaf');
        }
        for (const path of valueStructLeaves) {
          if (fixedSizeListType(path.field.logicalType) !== undefined) {
            assertSparseFixedSizeListField(path.field, version);
          } else {
            assertPrimitiveType(path.field);
          }
        }
      } else {
        throw new LanceError(
          'UNSUPPORTED_FEATURE',
          'Map fields nested in Structs require primitive scalar, List, or Struct values',
        );
      }
      if (valueLeaf === undefined && valueStructLeaves === undefined && !nestedValue) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Map fields in Structs require a supported primitive value leaf');
      }
      maps.push({
        field: child,
        entries,
        key,
        value,
        ...(valueLeaf === undefined ? {} : { valueLeaf }),
        ...(valueListFields === undefined ? {} : { valueListFields }),
        ...(valueStructLeaves === undefined || valueStructLeaves.length === 0 ? {} : { valueStructLeaves }),
        ...(nestedValue ? { nestedValue } : {}),
        ancestors: currentAncestors,
      });
    }
    return maps;
  };

  const collectRecursiveMap = (
    mapField: LanceFieldDescriptor,
    parentPath: readonly LanceFieldDescriptor[],
    allowMapsInValueLists = false,
    parentRepeatedPath: readonly LanceFieldDescriptor[] = [],
    parentContainers: readonly LanceFieldDescriptor[] = [],
  ): WritableRecursiveMapNode => {
    if (mapField.kind !== 'repeated' || mapField.logicalType !== 'map') {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Recursive Map values require nested Map fields');
    }
    if (version.major !== 2 || version.minor < 2) {
      throw new LanceError('UNSUPPORTED_VERSION', 'Map fields require stable Lance file version 2.2');
    }
    const mapChildren = children.get(mapField.id) ?? [];
    const entries = mapChildren[0];
    if (mapChildren.length !== 1 || entries?.kind !== 'parent' ||
        entries.logicalType !== 'struct' || entries.nullable) {
      throw new LanceError('INVALID_ARGUMENT', `Map field ${mapField.id} requires one non-nullable entries Struct`);
    }
    const entryChildren = children.get(entries.id) ?? [];
    const key = entryChildren[0];
    const value = entryChildren[1];
    if (entryChildren.length !== 2 || key?.kind !== 'leaf' || key.name !== 'key' ||
        value === undefined || value.name !== 'value' || key.nullable ||
        (children.get(key.id)?.length ?? 0) > 0) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Recursive Maps require a non-nullable primitive key and one value field');
    }
    if (isNullType(key.logicalType)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Recursive Map keys require supported scalar types');
    }
    assertPrimitiveType(key);
    const path = [...parentPath, mapField];
    const repeatedPath = [...parentRepeatedPath, mapField];
    const containers = [...parentContainers, mapField, entries];
    if (repeatedPath.length > MAX_NESTED_REPEATED_FIELD_DEPTH) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Recursive Map nesting exceeds the supported depth');
    }
    let childMap: WritableRecursiveMapNode | undefined;
    let childMapListFields: LanceFieldDescriptor[] | undefined;
    let valueListFields: LanceFieldDescriptor[] | undefined;
    let valueLeaf: LanceFieldDescriptor | undefined;
    let valueBlob: LanceFieldDescriptor | undefined;
    let valueStructLeaves: WritableStructLeaf[] | undefined;
    let valueStructNestedPrimitives: WritableNestedPrimitivePath[] | undefined;
    if (value.kind === 'repeated' && value.logicalType === 'map') {
      childMap = collectRecursiveMap(value, path, allowMapsInValueLists, repeatedPath, containers);
    } else if (value.kind === 'parent' && value.logicalType === 'struct' && isBlobDescriptorField(value)) {
      validatePackedStructChildren(value);
      valueBlob = value;
    } else if (value.kind === 'parent' && value.logicalType === 'struct') {
      valueStructLeaves = collectStructLeaves(value, []);
      const directLeafIds = new Set(valueStructLeaves.map((path) => path.field.id));
      valueStructNestedPrimitives = collectNestedPrimitivePaths(value, containers, true)
        .filter((path) => !directLeafIds.has(path.field.id));
      if (valueStructLeaves.length === 0 && valueStructNestedPrimitives.length === 0) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Recursive Map Struct values require primitive leaves');
      }
    } else if (value.kind === 'leaf') {
        if ((children.get(value.id)?.length ?? 0) > 0) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Recursive Map values require supported primitive leaves');
      }
      if (fixedSizeListType(value.logicalType) !== undefined) assertSparseFixedSizeListField(value, version);
      else assertPrimitiveType(value);
      valueLeaf = value;
    } else if (value.kind === 'repeated') {
      valueListFields = [];
      let current = value;
      for (let depth = 0; depth < MAX_NESTED_REPEATED_FIELD_DEPTH; depth += 1) {
        if (current.kind !== 'repeated' ||
            (current.logicalType !== 'list' && current.logicalType !== 'large_list')) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'Recursive Map value path uses an unsupported repeated field');
        }
        valueListFields.push(current);
        const currentChildren = children.get(current.id) ?? [];
        if (currentChildren.length !== 1) {
          throw new LanceError('UNSUPPORTED_FEATURE', `Recursive Map value List ${current.id} must have one child`);
        }
        const child = currentChildren[0]!;
        if (child.kind === 'leaf') {
          if ((children.get(child.id)?.length ?? 0) > 0) {
            throw new LanceError('UNSUPPORTED_FEATURE', 'Recursive Map List values require supported primitive leaves');
          }
          if (fixedSizeListType(child.logicalType) !== undefined) assertSparseFixedSizeListField(child, version);
          else assertPrimitiveType(child);
          valueLeaf = child;
          break;
        }
        if (child.kind === 'parent' && child.logicalType === 'struct' && isBlobDescriptorField(child)) {
          validatePackedStructChildren(child);
          valueBlob = child;
          break;
        }
        if (child.kind === 'parent' && child.logicalType === 'struct') {
          valueStructNestedPrimitives = collectNestedPrimitivePaths(
            child, [...containers, ...valueListFields], true,
          );
          if (valueStructNestedPrimitives.length === 0) {
            throw new LanceError('UNSUPPORTED_FEATURE', 'Recursive Map List Struct values require primitive leaves');
          }
          valueListFields = undefined;
          break;
        }
        if (child.kind === 'repeated' && child.logicalType === 'map') {
          if (!allowMapsInValueLists) {
            throw new LanceError('UNSUPPORTED_FEATURE', 'Maps nested in List values are not supported in this context');
          }
          childMapListFields = valueListFields;
          childMap = collectRecursiveMap(
            child,
            path,
            allowMapsInValueLists,
            [...repeatedPath, ...valueListFields],
            [...containers, ...valueListFields],
          );
          valueListFields = undefined;
          break;
        }
        if (child.kind !== 'repeated' || depth === MAX_NESTED_REPEATED_FIELD_DEPTH - 1) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'Recursive Map values exceed the supported nesting depth');
        }
        current = child;
      }
      if (valueLeaf === undefined && valueBlob === undefined && childMap === undefined &&
          valueStructNestedPrimitives === undefined) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Recursive Map values require a primitive or Blob List leaf');
      }
    } else {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Recursive Map values require nested Maps or primitive Lists');
    }
    if (repeatedPath.length + (valueListFields?.length ?? 0) > MAX_NESTED_REPEATED_FIELD_DEPTH) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Recursive Map paths exceed the supported nesting depth');
    }
    return {
      field: mapField,
      entries,
      key,
      value,
      path,
      repeatedPath,
      ...(valueListFields === undefined ? {} : { valueListFields }),
      ...(childMapListFields === undefined ? {} : { childMapListFields }),
      ...(valueLeaf === undefined ? {} : { valueLeaf }),
      ...(valueStructLeaves === undefined ? {} : { valueStructLeaves }),
      ...(valueStructNestedPrimitives === undefined || valueStructNestedPrimitives.length === 0
        ? {} : { valueStructNestedPrimitives }),
      ...(valueBlob === undefined ? {} : { valueBlob }),
      ...(childMap === undefined ? {} : { childMap }),
    };
  };

  const collectStructLists = (
    parent: LanceFieldDescriptor,
    ancestors: readonly LanceFieldDescriptor[],
  ): WritableStructList[] => {
    const currentAncestors = [parent, ...ancestors];
    const nestedFields = children.get(parent.id) ?? [];
    const lists: WritableStructList[] = [];
    for (const child of nestedFields) {
      if (isBlobDescriptorField(child)) continue;
      if (child.kind === 'parent' && child.logicalType === 'struct') {
        lists.push(...collectStructLists(child, currentAncestors));
        continue;
      }
      if (child.kind !== 'repeated' ||
          (child.logicalType !== 'list' && child.logicalType !== 'large_list')) {
        if (child.kind === 'leaf' || child.kind === 'repeated' && child.logicalType === 'map') continue;
        throw new LanceError('UNSUPPORTED_FEATURE', 'Struct Lists require nested List fields with supported primitive items');
      }
      if (version.major !== 2 || version.minor < 1) {
        throw new LanceError('UNSUPPORTED_VERSION', 'Lists nested in Structs require stable Lance file version 2.1 or later');
      }
      const listFields: LanceFieldDescriptor[] = [];
      let current = child;
      let leaf: LanceFieldDescriptor | undefined;
      let itemStruct: LanceFieldDescriptor | undefined;
      let nestedMapPath = false;
      for (let depth = 0; depth < 5; depth += 1) {
        if (current.kind !== 'repeated' ||
            (current.logicalType !== 'list' && current.logicalType !== 'large_list')) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'Struct Lists require nested List fields with primitive items');
        }
        listFields.push(current);
        const currentChildren = children.get(current.id) ?? [];
        if (currentChildren.length !== 1) {
          throw new LanceError('UNSUPPORTED_FEATURE', `List field ${current.id} must have exactly one child`);
        }
        const listChild = currentChildren[0]!;
        if (listChild.kind === 'leaf') {
          if ((children.get(listChild.id)?.length ?? 0) > 0) {
            throw new LanceError('UNSUPPORTED_FEATURE', 'Struct Lists require supported primitive items');
          }
          if (fixedSizeListType(listChild.logicalType) !== undefined) {
            assertSparseFixedSizeListField(listChild, version);
          } else {
            assertPrimitiveType(listChild);
          }
          leaf = listChild;
          break;
        }
        if (listChild.kind === 'parent' && listChild.logicalType === 'struct') {
          itemStruct = listChild;
          break;
        }
        if (listChild.kind === 'repeated' && listChild.logicalType === 'map') {
          nestedMapPath = true;
          break;
        }
        if (listChild.kind !== 'repeated' || depth === 4) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'Struct Lists support nested Lists through five levels');
        }
        current = listChild;
      }
      if (nestedMapPath) continue;
      if (itemStruct !== undefined) {
        if (isBlobDescriptorField(itemStruct)) {
          lists.push({
            field: child,
            listFields,
            leaf: itemStruct,
            structFields: [],
            ancestors: currentAncestors,
          });
          continue;
        }
        const structLeaves = collectStructLeaves(itemStruct, []);
        const structBlobs = collectStructBlobs(itemStruct, []);
        if (structLeaves.length === 0 && structBlobs.length === 0 &&
            hasValueThroughNestedList(itemStruct, true)) {
          continue;
        }
        if (structLeaves.length === 0 && structBlobs.length === 0) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'Struct List items require supported primitive leaves or Blob descriptors');
        }
        for (const path of structLeaves) {
          lists.push({
            field: child,
            listFields,
            leaf: path.field,
            structFields: path.ancestors,
            ancestors: currentAncestors,
          });
        }
        for (const path of structBlobs) {
          lists.push({
            field: child,
            listFields,
            leaf: path.field,
            structFields: path.ancestors,
            ancestors: currentAncestors,
          });
        }
        continue;
      }
      if (leaf === undefined) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Struct Lists require a primitive or Struct item within five List levels');
      }
      lists.push({ field: child, listFields, leaf, structFields: [], ancestors: currentAncestors });
    }
    return lists;
  };

  const writableRoots = roots.map((field): WritablePrimitiveRoot => {
    const childFields = children.get(field.id) ?? [];
    if (field.kind === 'leaf') {
      if (childFields.length > 0) {
        throw new LanceError('INVALID_ARGUMENT', `Primitive field ${field.id} cannot have children`);
      }
      const fixedSizeList = fixedSizeListType(field.logicalType);
      if (fixedSizeList !== undefined) {
        const shape = fixedSizeListShape(field.logicalType);
        const scalarType = shape.itemType;
        if (version.minor < 3 && isVariableWidthType(scalarType)) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'FixedSizeList writer requires supported primitive items');
        }
        if (!isNullType(scalarType) && !isVariableWidthType(scalarType)) primitiveByteWidth(scalarType);
        return { field, leaf: field, repeated: false, fixedSizeList: shape };
      }
      assertPrimitiveType(field);
      return { field, leaf: field, repeated: false };
    }
    if (field.kind === 'parent' && field.logicalType === 'struct') {
      if (isPackedStructField(field)) {
        validatePackedStructChildren(field);
        return { field, leaf: field, repeated: false, packedStructFields: childFields };
      }
      const structBlobs = collectStructBlobs(field, []);
      const nestedBlobs = collectNestedBlobPaths(field);
      const nestedPrimitives = collectNestedPrimitivePaths(field, [], version.minor === 3);
      assertNestedBlobVersion(nestedBlobs);
      assertNestedPrimitiveVersion(nestedPrimitives);
      return {
        field,
        leaf: field,
        repeated: false,
        structLeaves: collectStructLeaves(field, []),
        ...(structBlobs.length === 0 ? {} : { structBlobs }),
        ...(nestedBlobs.length === 0 ? {} : { nestedBlobs }),
        ...(nestedPrimitives.length === 0 ? {} : { nestedPrimitives }),
        structMaps: collectStructMaps(field, []),
        structLists: collectStructLists(field, []),
      };
    }
    if (field.kind !== 'repeated') {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Primitive writer requires leaf, struct, list, or Map root fields');
    }
    if (field.logicalType === 'map') {
      if (version.major !== 2 || version.minor < 2) {
        throw new LanceError('UNSUPPORTED_VERSION', 'Map fields require stable Lance file version 2.2');
      }
      const entries = childFields[0];
      if (childFields.length !== 1 || entries?.kind !== 'parent' ||
          entries.logicalType !== 'struct' || entries.nullable) {
        throw new LanceError('INVALID_ARGUMENT', `Map field ${field.id} requires one non-nullable entries Struct`);
      }
      const entryChildren = children.get(entries.id) ?? [];
      const key = entryChildren[0];
      const value = entryChildren[1];
      if (entryChildren.length !== 2 || key?.kind !== 'leaf' || key.name !== 'key' ||
          value === undefined || value.name !== 'value' || key.nullable ||
          (children.get(key.id)?.length ?? 0) > 0) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Map fields require a non-nullable primitive key and one value field');
      }
      if (key.logicalType === 'null') {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Map keys require a supported scalar type');
      }
      assertPrimitiveType(key);
      let valueLeaf: LanceFieldDescriptor | undefined;
      let valueListFields: LanceFieldDescriptor[] | undefined;
      let valueStructLeaves: WritableStructLeaf[] | undefined;
      let valueListStructLeaves: WritableListStructLeaf[] | undefined;
      let valueListBlob: LanceFieldDescriptor | undefined;
      let valueStructNestedPrimitives: WritableNestedPrimitivePath[] | undefined;
      let recursiveMap: WritableRecursiveMapNode | undefined;
      let valueBlob: LanceFieldDescriptor | undefined;
      if (value.kind === 'repeated' && value.logicalType === 'map') {
        recursiveMap = collectRecursiveMap(field, [], true);
      } else if (value.kind === 'leaf') {
        if ((children.get(value.id)?.length ?? 0) > 0) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'Map values require supported scalar or nested-list types');
        }
        if (fixedSizeListType(value.logicalType) !== undefined) assertSparseFixedSizeListField(value, version);
        else assertPrimitiveType(value);
        valueLeaf = value;
      } else if (value.kind === 'parent' && value.logicalType === 'struct') {
        if (isBlobDescriptorField(value)) {
          validatePackedStructChildren(value);
          valueBlob = value;
        } else {
          valueStructLeaves = collectStructLeaves(value, []);
          valueStructNestedPrimitives = collectNestedPrimitivePaths(value, [field, entries], true);
          if (valueStructLeaves.length === 0 && valueStructNestedPrimitives.length === 0) {
            throw new LanceError('UNSUPPORTED_FEATURE', 'Map Struct values require at least one primitive leaf');
          }
          for (const path of valueStructLeaves) {
            if (fixedSizeListType(path.field.logicalType) !== undefined) {
              assertSparseFixedSizeListField(path.field, version);
            } else {
              assertPrimitiveType(path.field);
            }
          }
        }
      } else if (value.kind === 'repeated') {
        valueListFields = [];
        let current = value;
        for (let depth = 0; depth < MAX_NESTED_REPEATED_FIELD_DEPTH; depth += 1) {
          if (current.kind !== 'repeated' ||
              (current.logicalType !== 'list' && current.logicalType !== 'large_list')) {
            throw new LanceError('UNSUPPORTED_FEATURE', 'Map values support nested primitive lists');
          }
          valueListFields.push(current);
          const currentChildren = children.get(current.id) ?? [];
          if (currentChildren.length !== 1) {
            throw new LanceError('UNSUPPORTED_FEATURE', `Map value list ${current.id} must have exactly one child`);
          }
          const child = currentChildren[0]!;
          if (child.kind === 'leaf') {
            if ((children.get(child.id)?.length ?? 0) > 0) {
              throw new LanceError('UNSUPPORTED_FEATURE', 'Map list values require supported primitive items');
            }
            if (fixedSizeListType(child.logicalType) !== undefined) assertSparseFixedSizeListField(child, version);
            else assertPrimitiveType(child);
            valueLeaf = child;
            break;
          }
          if (child.kind === 'parent' && child.logicalType === 'struct') {
            if (isBlobDescriptorField(child)) {
              validatePackedStructChildren(child);
              valueListBlob = child;
              break;
            }
            const structLeaves = collectStructLeaves(child, []);
            const directLeafIds = new Set(structLeaves.map((path) => path.field.id));
            valueStructNestedPrimitives = collectNestedPrimitivePaths(
              child, [field, entries, ...valueListFields], true,
            ).filter((path) => !directLeafIds.has(path.field.id));
            if (structLeaves.length === 0 && valueStructNestedPrimitives.length === 0) {
              throw new LanceError('UNSUPPORTED_FEATURE', 'Map List Struct values require supported primitive leaves');
            }
            for (const path of structLeaves) {
              if (fixedSizeListType(path.field.logicalType) !== undefined) {
                assertSparseFixedSizeListField(path.field, version);
              } else {
                assertPrimitiveType(path.field);
              }
            }
            valueListStructLeaves = structLeaves.map((path) => ({
              listFields: valueListFields!,
              field: path.field,
              structFields: path.ancestors,
            }));
            break;
          }
          if (child.kind === 'repeated' && child.logicalType === 'map') {
            recursiveMap = collectRecursiveMap(field, [], true);
            valueListFields = undefined;
            break;
          }
          if (child.kind !== 'repeated' || depth === MAX_NESTED_REPEATED_FIELD_DEPTH - 1) {
            throw new LanceError('UNSUPPORTED_FEATURE', 'Map values exceed the supported nesting depth');
          }
          current = child;
        }
        if (recursiveMap === undefined && valueLeaf === undefined &&
            valueListBlob === undefined && valueListStructLeaves === undefined) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'Map values require a primitive scalar or nested primitive lists');
        }
      } else {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Map values support primitive scalars or nested primitive lists');
      }
        if (recursiveMap === undefined && valueLeaf === undefined && valueBlob === undefined &&
            valueListBlob === undefined && valueStructLeaves === undefined && valueListStructLeaves === undefined) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Map values require a primitive scalar or nested primitive lists');
      }
      return {
        field,
        leaf: key,
        repeated: false,
        mapFields: {
          entries,
          key,
          value,
          ...(recursiveMap === undefined ? {} : { recursiveMap }),
          ...(valueBlob === undefined ? {} : { valueBlob }),
          ...(valueListBlob === undefined ? {} : { valueListBlob }),
          ...(valueLeaf === undefined ? {} : { valueLeaf }),
          ...(valueListFields === undefined ? {} : { valueListFields }),
          ...(valueStructLeaves === undefined ? {} : { valueStructLeaves }),
          ...(valueListStructLeaves === undefined ? {} : { valueListStructLeaves }),
          ...(valueStructNestedPrimitives === undefined ? {} : { valueStructNestedPrimitives }),
        },
      };
    }
    const listFields: LanceFieldDescriptor[] = [];
    let current = field;
    for (let depth = 0; depth < MAX_NESTED_REPEATED_FIELD_DEPTH; depth += 1) {
      if (current.kind !== 'repeated' ||
          (current.logicalType !== 'list' && current.logicalType !== 'large_list')) {
        throw new LanceError('UNSUPPORTED_FEATURE', `Field ${current.id} is not a supported list container`);
      }
      listFields.push(current);
      const currentChildren = children.get(current.id) ?? [];
      if (currentChildren.length !== 1) {
        throw new LanceError('UNSUPPORTED_FEATURE', `List field ${current.id} must have exactly one child`);
      }
      const child = currentChildren[0]!;
      if (child.kind === 'leaf') {
        if ((children.get(child.id)?.length ?? 0) > 0) {
          throw new LanceError('INVALID_ARGUMENT', `Primitive list child ${child.id} cannot have children`);
        }
        const childFixedSizeList = fixedSizeListType(child.logicalType);
        if (childFixedSizeList !== undefined) {
          let itemType = child.logicalType;
          while (fixedSizeListType(itemType) !== undefined) {
            itemType = fixedSizeListType(itemType)!.itemType;
          }
          if (!isNullType(itemType) && !isVariableWidthType(itemType)) primitiveByteWidth(itemType);
        } else if (!isNullType(child.logicalType)) {
          assertPrimitiveType(child);
        }
        return { field, leaf: child, repeated: true, listFields };
      }
      if (child.kind === 'parent' && child.logicalType === 'struct') {
        if (isBlobDescriptorField(child)) {
          if (version.major !== 2 || version.minor < 2) {
            throw new LanceError('UNSUPPORTED_VERSION', 'Blob v2 descriptors require Lance file version 2.2 or later');
          }
          validatePackedStructChildren(child);
          return {
            field,
            leaf: child,
            repeated: true,
            listFields,
            listBlobs: [{ listFields, field: child, structFields: [] }],
          };
        }
        if (version.major !== 2 || version.minor < 1) {
          throw new LanceError('UNSUPPORTED_VERSION', 'List fields with Struct items require stable Lance file version 2.1 or later');
        }
        const structLeaves = collectStructLeaves(child, []);
        const structBlobs = collectStructBlobs(child, []);
        const nestedPrimitives = collectNestedPrimitivePaths(field, [], version.minor === 3);
        assertNestedPrimitiveVersion(nestedPrimitives);
        if (structLeaves.length === 0 && structBlobs.length === 0) {
          const nestedBlobs = collectNestedBlobPaths(field);
          assertNestedBlobVersion(nestedBlobs);
          if (structLeaves.length !== 0 || structBlobs.length !== 0 ||
              nestedBlobs.length === 0 && nestedPrimitives.length === 0) {
            throw new LanceError('UNSUPPORTED_FEATURE', 'List Struct items require supported primitive leaves or Blob descriptors');
          }
          return {
            field,
            leaf: nestedBlobs[0]?.field ?? nestedPrimitives[0]!.field,
            repeated: true,
            listFields,
            ...(nestedBlobs.length === 0 ? {} : { nestedBlobs }),
            nestedPrimitives,
          };
        }
        const nestedBlobs = collectNestedBlobPaths(field);
        assertNestedBlobVersion(nestedBlobs);
        return {
          field,
          leaf: structLeaves[0]?.field ?? structBlobs[0]!.field,
          repeated: true,
          listFields,
          listStructLeaves: structLeaves.map((path) => ({
            listFields,
            field: path.field,
            structFields: path.ancestors,
          })),
          ...(structBlobs.length === 0 ? {} : {
            listBlobs: structBlobs.map((path) => ({
              listFields,
              field: path.field,
              structFields: path.ancestors,
            })),
          }),
          ...(nestedBlobs.length === 0 ? {} : { nestedBlobs }),
          ...(nestedPrimitives.length === 0 ? {} : { nestedPrimitives }),
        };
      }
      if (child.kind === 'repeated' && child.logicalType === 'map') {
        if (version.major !== 2 || version.minor < 2) {
          throw new LanceError('UNSUPPORTED_VERSION', 'Map fields require stable Lance file version 2.2');
        }
        const mapChildren = children.get(child.id) ?? [];
        const entries = mapChildren[0];
        const entryChildren = entries === undefined ? [] : children.get(entries.id) ?? [];
        const key = entryChildren[0];
        const value = entryChildren[1];
        if (mapChildren.length !== 1 || entries?.kind !== 'parent' ||
            entries.logicalType !== 'struct' || entries.nullable || entryChildren.length !== 2 ||
            key?.kind !== 'leaf' || key.name !== 'key' || key.nullable ||
            value === undefined || value.name !== 'value' ||
            (children.get(key.id)?.length ?? 0) !== 0 ||
            key.logicalType === 'null' || fixedSizeListType(key.logicalType) !== undefined) {
          throw new LanceError(
            'UNSUPPORTED_FEATURE',
            'Lists of Maps require primitive scalar keys in one non-nullable entries Struct',
          );
        }
        assertPrimitiveType(key);
        if ((value.kind === 'parent' && value.logicalType === 'struct' ||
            value.kind === 'repeated' &&
            (value.logicalType === 'list' || value.logicalType === 'large_list')) &&
            collectNestedPrimitivePaths(value, [child, entries], true).length > 0) {
          const nestedPrimitives = collectNestedPrimitivePaths(field, [], true);
          assertNestedPrimitiveVersion(nestedPrimitives);
          return { field, leaf: key, repeated: true, listFields, nestedPrimitives };
        }
        const valueListFields: LanceFieldDescriptor[] = [];
        let valueLeaf: LanceFieldDescriptor | undefined;
        let valueBlob: LanceFieldDescriptor | undefined;
        let valueListBlob: LanceFieldDescriptor | undefined;
        let valueStructLeaves: WritableStructLeaf[] | undefined;
        let recursiveMap: WritableRecursiveMapNode | undefined;
        if (value.kind === 'leaf') {
          if ((children.get(value.id)?.length ?? 0) !== 0) {
            throw new LanceError('UNSUPPORTED_FEATURE', 'List Map values require supported primitive values');
          }
          if (fixedSizeListType(value.logicalType) !== undefined) assertSparseFixedSizeListField(value, version);
          else assertPrimitiveType(value);
          valueLeaf = value;
        } else if (value.kind === 'parent' && value.logicalType === 'struct') {
          if (isBlobDescriptorField(value)) {
            validatePackedStructChildren(value);
            valueBlob = value;
          } else {
            const structLeaves = collectStructLeaves(value, []);
            if (structLeaves.length === 0) {
              throw new LanceError('UNSUPPORTED_FEATURE', 'List Map Struct values require primitive leaves');
            }
            for (const path of structLeaves) {
              if (fixedSizeListType(path.field.logicalType) !== undefined) {
                assertSparseFixedSizeListField(path.field, version);
              } else {
                assertPrimitiveType(path.field);
              }
            }
            valueStructLeaves = structLeaves;
          }
        } else if (value.kind === 'repeated' && value.logicalType === 'map') {
          recursiveMap = collectRecursiveMap(child, [], true);
        } else if (value.kind === 'repeated') {
          let currentValue = value;
          let foundValueLeaf = false;
          for (let valueDepth = 0; valueDepth < MAX_NESTED_REPEATED_FIELD_DEPTH; valueDepth += 1) {
            if (currentValue.kind !== 'repeated' ||
                (currentValue.logicalType !== 'list' && currentValue.logicalType !== 'large_list')) {
              throw new LanceError('UNSUPPORTED_FEATURE', 'List Map values support nested primitive Lists');
            }
            valueListFields.push(currentValue);
            const valueChildren = children.get(currentValue.id) ?? [];
            if (valueChildren.length !== 1) {
              throw new LanceError('UNSUPPORTED_FEATURE', `List Map value field ${currentValue.id} must have one child`);
            }
            const valueChild = valueChildren[0]!;
            if (valueChild.kind === 'leaf') {
              if ((children.get(valueChild.id)?.length ?? 0) !== 0) {
                throw new LanceError('UNSUPPORTED_FEATURE', 'List Map values require supported primitive leaves');
              }
              if (fixedSizeListType(valueChild.logicalType) !== undefined) {
                assertSparseFixedSizeListField(valueChild, version);
              } else {
                assertPrimitiveType(valueChild);
              }
              valueLeaf = valueChild;
              foundValueLeaf = true;
              break;
            }
            if (valueChild.kind === 'parent' && valueChild.logicalType === 'struct') {
              if (isBlobDescriptorField(valueChild)) {
                validatePackedStructChildren(valueChild);
                valueListBlob = valueChild;
                foundValueLeaf = true;
                break;
              }
              const structLeaves = collectStructLeaves(valueChild, []);
              if (structLeaves.length === 0) {
                throw new LanceError('UNSUPPORTED_FEATURE', 'List Map List Struct values require primitive leaves');
              }
              for (const path of structLeaves) {
                if (fixedSizeListType(path.field.logicalType) !== undefined) {
                  assertSparseFixedSizeListField(path.field, version);
                } else {
                  assertPrimitiveType(path.field);
                }
              }
              valueStructLeaves = structLeaves;
              foundValueLeaf = true;
              break;
            }
            if (valueChild.kind !== 'repeated' || valueDepth === MAX_NESTED_REPEATED_FIELD_DEPTH - 1) {
              throw new LanceError('UNSUPPORTED_FEATURE', 'List Map values exceed the supported nesting depth');
            }
            currentValue = valueChild;
          }
          if (!foundValueLeaf) {
            throw new LanceError('UNSUPPORTED_FEATURE', 'List Map values require a supported primitive or Struct leaf');
          }
        } else {
          throw new LanceError('UNSUPPORTED_FEATURE', 'List Map values require primitive scalars, Lists, or Structs');
        }
        if (valueLeaf === undefined && valueBlob === undefined && valueListBlob === undefined &&
            valueStructLeaves === undefined && recursiveMap === undefined) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'List Map values require a primitive scalar leaf');
        }
        const mapRepeatedDepth = recursiveMap === undefined
          ? 1 + valueListFields.length
          : recursiveMapRepeatedDepth(recursiveMap);
        if (listFields.length + mapRepeatedDepth > MAX_NESTED_REPEATED_FIELD_DEPTH) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'List Map paths exceed the supported nesting depth');
        }
        return {
          field,
          leaf: key,
          repeated: true,
          listFields,
          listMapFields: {
            mapField: child,
            entries,
            key,
            value,
            valueListFields,
            ...(valueBlob === undefined ? {} : { valueBlob }),
            ...(valueListBlob === undefined ? {} : { valueListBlob }),
            ...(valueLeaf === undefined ? {} : { valueLeaf }),
            ...(valueStructLeaves === undefined ? {} : { valueStructLeaves }),
            ...(recursiveMap === undefined ? {} : { recursiveMap }),
          },
        };
      }
      if (child.kind !== 'repeated') {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Nested list children must be Lists, primitives, or Structs');
      }
      current = child;
    }
    throw new LanceError(
      'UNSUPPORTED_FEATURE',
      `Stable list writing supports nesting through ${MAX_NESTED_REPEATED_FIELD_DEPTH} levels`,
    );
  });
  const representedFields = new Set<number>();
  const markBlobField = (field: LanceFieldDescriptor): void => {
    representedFields.add(field.id);
    for (const child of children.get(field.id) ?? []) markBlobField(child);
  };
  const markNestedBlobPaths = (paths: readonly WritableNestedBlobPath[]): void => {
    for (const path of paths) {
      for (const container of path.containers) representedFields.add(container.id);
      markBlobField(path.field);
    }
  };
  const markNestedPrimitivePaths = (paths: readonly WritableNestedPrimitivePath[]): void => {
    for (const path of paths) {
      for (const container of path.containers) representedFields.add(container.id);
      representedFields.add(path.field.id);
    }
  };
  for (const root of writableRoots) {
    if (root.mapFields !== undefined) {
      representedFields.add(root.field.id);
      representedFields.add(root.mapFields.entries.id);
      representedFields.add(root.mapFields.key.id);
      if (root.mapFields.recursiveMap !== undefined) {
        const markRecursiveMapFields = (node: WritableRecursiveMapNode): void => {
          representedFields.add(node.field.id);
          representedFields.add(node.entries.id);
          representedFields.add(node.key.id);
          for (const listField of node.childMapListFields ?? []) representedFields.add(listField.id);
          if (node.childMap === undefined) {
            representedFields.add(node.value.id);
            for (const listField of node.valueListFields ?? []) representedFields.add(listField.id);
            if (node.valueBlob !== undefined) markBlobField(node.valueBlob);
            else if (node.valueStructLeaves !== undefined) {
              for (const path of node.valueStructLeaves) {
                representedFields.add(path.field.id);
                for (const ancestor of path.ancestors) representedFields.add(ancestor.id);
              }
            } else representedFields.add((node.valueLeaf ?? node.value).id);
            markNestedPrimitivePaths(node.valueStructNestedPrimitives ?? []);
          } else {
            markRecursiveMapFields(node.childMap);
          }
        };
        markRecursiveMapFields(root.mapFields.recursiveMap);
      } else if (root.mapFields.valueStructLeaves !== undefined) {
        representedFields.add(root.mapFields.value.id);
        for (const path of root.mapFields.valueStructLeaves) {
          representedFields.add(path.field.id);
          for (const ancestor of path.ancestors) representedFields.add(ancestor.id);
        }
      } else if (root.mapFields.valueBlob !== undefined) {
        markNestedBlobPaths([{ field: root.mapFields.valueBlob, containers: [] }]);
      } else if (root.mapFields.valueListBlob !== undefined) {
        representedFields.add(root.mapFields.value.id);
        for (const listField of root.mapFields.valueListFields ?? []) representedFields.add(listField.id);
        markBlobField(root.mapFields.valueListBlob);
      } else if (root.mapFields.valueListStructLeaves !== undefined) {
        representedFields.add(root.mapFields.value.id);
        for (const listField of root.mapFields.valueListFields ?? []) representedFields.add(listField.id);
        for (const path of root.mapFields.valueListStructLeaves) {
          representedFields.add(path.field.id);
          for (const structField of path.structFields) representedFields.add(structField.id);
        }
      } else if (root.mapFields.valueListFields === undefined) {
        representedFields.add(root.mapFields.value.id);
      } else {
        for (const listField of root.mapFields.valueListFields) representedFields.add(listField.id);
        representedFields.add(root.mapFields.valueLeaf!.id);
      }
      markNestedPrimitivePaths(root.mapFields.valueStructNestedPrimitives ?? []);
    } else if (root.listMapFields !== undefined) {
      for (const listField of root.listFields ?? []) representedFields.add(listField.id);
      representedFields.add(root.listMapFields.mapField.id);
      representedFields.add(root.listMapFields.entries.id);
      representedFields.add(root.listMapFields.key.id);
      if (root.listMapFields.recursiveMap !== undefined) {
        const markRecursiveMapFields = (node: WritableRecursiveMapNode): void => {
          representedFields.add(node.field.id);
          representedFields.add(node.entries.id);
          representedFields.add(node.key.id);
          for (const listField of node.childMapListFields ?? []) representedFields.add(listField.id);
          if (node.childMap === undefined) {
            representedFields.add(node.value.id);
            for (const listField of node.valueListFields ?? []) representedFields.add(listField.id);
            if (node.valueBlob !== undefined) markBlobField(node.valueBlob);
            else if (node.valueStructLeaves !== undefined) {
              for (const path of node.valueStructLeaves) {
                representedFields.add(path.field.id);
                for (const ancestor of path.ancestors) representedFields.add(ancestor.id);
              }
            } else representedFields.add((node.valueLeaf ?? node.value).id);
            markNestedPrimitivePaths(node.valueStructNestedPrimitives ?? []);
          } else markRecursiveMapFields(node.childMap);
        };
        markRecursiveMapFields(root.listMapFields.recursiveMap);
      } else if (root.listMapFields.valueBlob !== undefined) {
        markNestedBlobPaths([{ field: root.listMapFields.valueBlob, containers: [] }]);
      } else if (root.listMapFields.valueListBlob !== undefined) {
        representedFields.add(root.listMapFields.value.id);
        for (const listField of root.listMapFields.valueListFields) representedFields.add(listField.id);
        markBlobField(root.listMapFields.valueListBlob);
      } else if (root.listMapFields.valueStructLeaves !== undefined) {
        representedFields.add(root.listMapFields.value.id);
        for (const listField of root.listMapFields.valueListFields) representedFields.add(listField.id);
        for (const path of root.listMapFields.valueStructLeaves) {
          representedFields.add(path.field.id);
          for (const ancestor of path.ancestors) representedFields.add(ancestor.id);
        }
      } else {
        for (const listField of root.listMapFields.valueListFields) representedFields.add(listField.id);
        representedFields.add(root.listMapFields.valueLeaf!.id);
      }
    } else if (root.listFields !== undefined) {
      for (const listField of root.listFields) representedFields.add(listField.id);
      if (root.listBlobs !== undefined) {
        const markBlobFields = (field: LanceFieldDescriptor): void => {
          representedFields.add(field.id);
          for (const child of children.get(field.id) ?? []) markBlobFields(child);
        };
        for (const blob of root.listBlobs) {
          for (const structField of blob.structFields) representedFields.add(structField.id);
          markBlobFields(blob.field);
        }
      }
      if (root.listStructLeaves === undefined && root.listBlobs === undefined) {
        representedFields.add(root.leaf.id);
      } else if (root.listStructLeaves !== undefined) {
        for (const path of root.listStructLeaves) {
          representedFields.add(path.field.id);
          for (const structField of path.structFields) representedFields.add(structField.id);
        }
      }
      markNestedBlobPaths(root.nestedBlobs ?? []);
      markNestedPrimitivePaths(root.nestedPrimitives ?? []);
    } else {
      representedFields.add(root.field.id);
      if (root.packedStructFields !== undefined) {
        const markPackedStructField = (field: LanceFieldDescriptor): void => {
          representedFields.add(field.id);
          if (field.kind === 'parent' && field.logicalType === 'struct') {
            for (const child of children.get(field.id) ?? []) markPackedStructField(child);
          }
        };
        for (const field of root.packedStructFields) markPackedStructField(field);
      } else if (root.structLeaves === undefined) representedFields.add(root.leaf.id);
      else {
        for (const leaf of root.structLeaves) {
          representedFields.add(leaf.field.id);
          for (const ancestor of leaf.ancestors) representedFields.add(ancestor.id);
        }
      }
      for (const map of root.structMaps ?? []) {
        representedFields.add(map.field.id);
        representedFields.add(map.entries.id);
        representedFields.add(map.key.id);
        representedFields.add(map.value.id);
        for (const listField of map.valueListFields ?? []) representedFields.add(listField.id);
        if (map.valueLeaf !== undefined) representedFields.add(map.valueLeaf.id);
        for (const path of map.valueStructLeaves ?? []) {
          representedFields.add(path.field.id);
          for (const ancestor of path.ancestors) representedFields.add(ancestor.id);
        }
        for (const ancestor of map.ancestors) representedFields.add(ancestor.id);
      }
      for (const list of root.structLists ?? []) {
        for (const ancestor of list.ancestors) representedFields.add(ancestor.id);
        for (const listField of list.listFields) representedFields.add(listField.id);
        representedFields.add(list.leaf.id);
        for (const structField of list.structFields) representedFields.add(structField.id);
        if (isBlobDescriptorField(list.leaf)) {
          const markBlobChildren = (field: LanceFieldDescriptor): void => {
            representedFields.add(field.id);
            for (const child of children.get(field.id) ?? []) markBlobChildren(child);
          };
          for (const child of children.get(list.leaf.id) ?? []) markBlobChildren(child);
        }
      }
      for (const blob of root.structBlobs ?? []) {
        representedFields.add(blob.field.id);
        for (const ancestor of blob.ancestors) representedFields.add(ancestor.id);
        const markBlobChildren = (field: LanceFieldDescriptor): void => {
          representedFields.add(field.id);
          for (const child of children.get(field.id) ?? []) markBlobChildren(child);
        };
        for (const child of children.get(blob.field.id) ?? []) markBlobChildren(child);
      }
      markNestedBlobPaths(root.nestedBlobs ?? []);
      markNestedPrimitivePaths(root.nestedPrimitives ?? []);
    }
  }
  if (representedFields.size !== schema.fields.length) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Primitive writer schema contains an unsupported nested field');
  }
  return writableRoots;
}

function bytesEqual(left: Uint8Array, right: Uint8Array): boolean {
  if (left.byteLength !== right.byteLength) return false;
  for (let index = 0; index < left.byteLength; index += 1) {
    if (left[index] !== right[index]) return false;
  }
  return true;
}

const PACKED_STRUCT_METADATA_KEY = 'lance-encoding:packed';
const BLOB_DESCRIPTOR_METADATA_KEY = 'lance-encoding:blob';

function isBlobDescriptorField(field: LanceFieldDescriptor): boolean {
  return field.kind === 'parent' && field.logicalType === 'struct' &&
    fieldMetadataText(field, BLOB_DESCRIPTOR_METADATA_KEY) === 'true';
}

function hasPackedStructEncodingMetadata(field: LanceFieldDescriptor): boolean {
  return field.metadata.has(PACKED_STRUCT_METADATA_KEY);
}

export function isPackedStructField(field: LanceFieldDescriptor): boolean {
  return hasPackedStructEncodingMetadata(field) && field.kind === 'parent' &&
    field.logicalType === 'struct' && field.parentId === -1;
}

export function primitivePhysicalColumnFields(
  schema: LanceSchemaDescriptor,
): readonly LanceFieldDescriptor[] {
  const packedRootIds = new Set(schema.fields.filter(isPackedStructField).map((field) => field.id));
  const blobDescriptorIds = new Set(schema.fields.filter(isBlobDescriptorField).map((field) => field.id));
  const fieldsById = new Map(schema.fields.map((field) => [field.id, field]));
  const hasPackedStructAncestor = (field: LanceFieldDescriptor): boolean => {
    let parentId = field.parentId;
    while (parentId !== -1) {
      if (packedRootIds.has(parentId) || blobDescriptorIds.has(parentId)) return true;
      const parent = fieldsById.get(parentId);
      if (parent === undefined) return false;
      parentId = parent.parentId;
    }
    return false;
  };
  return schema.fields.filter((field) => packedRootIds.has(field.id) || blobDescriptorIds.has(field.id) ||
    (field.kind === 'leaf' && !hasPackedStructAncestor(field)));
}

function fieldPathKey(
  field: LanceFieldDescriptor,
  fields: readonly LanceFieldDescriptor[],
): string {
  const parts: string[] = [];
  let current: LanceFieldDescriptor | undefined = field;
  for (let depth = 0; current !== undefined && depth < 64; depth += 1) {
    const siblings = fields.filter((candidate) => candidate.parentId === current!.parentId);
    const index = siblings.findIndex((candidate) => candidate.id === current!.id);
    if (index < 0) throw new LanceError('CORRUPT_FILE', `Field ${current.id} is missing from its parent schema`);
    parts.push(`${index}:${current.name}`);
    if (current.parentId === -1) return JSON.stringify(parts.reverse());
    current = fields.find((candidate) => candidate.id === current!.parentId);
  }
  throw new LanceError('UNSUPPORTED_FEATURE', 'Field path exceeds the supported depth');
}

function fieldContainers(
  field: LanceFieldDescriptor,
  fieldsById: ReadonlyMap<number, LanceFieldDescriptor>,
): LanceFieldDescriptor[] {
  const containers: LanceFieldDescriptor[] = [];
  let parentId = field.parentId;
  while (parentId !== -1 && containers.length < 64) {
    const parent = fieldsById.get(parentId);
    if (parent === undefined) {
      throw new LanceError('INVALID_ARGUMENT', `Field ${field.id} has a missing parent`);
    }
    containers.push(parent);
    parentId = parent.parentId;
  }
  if (parentId !== -1) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Field path exceeds the supported depth');
  }
  return containers.reverse();
}

function integerValue(value: LancePrimitiveValue, label: string): bigint {
  if (typeof value === 'bigint') return value;
  if (typeof value === 'number' && Number.isSafeInteger(value)) return BigInt(value);
  throw new LanceError('INVALID_ARGUMENT', `${label} must be a bigint or a safe integer number`);
}

function setSigned(view: DataView, offset: number, width: number, value: bigint, label: string): void {
  const bits = BigInt(width * 8);
  const minimum = -(1n << (bits - 1n));
  const maximum = (1n << (bits - 1n)) - 1n;
  if (value < minimum || value > maximum) {
    throw new LanceError('INVALID_ARGUMENT', `${label} is outside its signed integer range`);
  }
  if (width === 1) view.setInt8(offset, Number(value));
  else if (width === 2) view.setInt16(offset, Number(value), true);
  else if (width === 4) view.setInt32(offset, Number(value), true);
  else if (width === 8) view.setBigInt64(offset, value, true);
}

function setUnsigned(view: DataView, offset: number, width: number, value: bigint, label: string): void {
  const maximum = (1n << BigInt(width * 8)) - 1n;
  if (value < 0n || value > maximum) {
    throw new LanceError('INVALID_ARGUMENT', `${label} is outside its unsigned integer range`);
  }
  if (width === 1) view.setUint8(offset, Number(value));
  else if (width === 2) view.setUint16(offset, Number(value), true);
  else if (width === 4) view.setUint32(offset, Number(value), true);
  else if (width === 8) view.setBigUint64(offset, value, true);
}

function littleEndianBigInt(value: bigint, width: number): Uint8Array {
  const bytes = new Uint8Array(width);
  let remaining = BigInt.asUintN(width * 8, value);
  for (let index = 0; index < width; index += 1) {
    bytes[index] = Number(remaining & 0xffn);
    remaining >>= 8n;
  }
  return bytes;
}

function encodeScalar(value: LancePrimitiveValue, logicalType: string): Uint8Array {
  const width = primitiveByteWidth(logicalType);
  const bytes = new Uint8Array(width);
  const view = new DataView(bytes.buffer);
  if (logicalType === 'bool') {
    if (typeof value !== 'boolean') throw new LanceError('INVALID_ARGUMENT', 'Boolean fields require boolean values');
    bytes[0] = value ? 1 : 0;
    return bytes;
  }
  if (logicalType === 'int8' || logicalType === 'int16' || logicalType === 'int32' ||
      logicalType === 'date32:day' || logicalType === 'time32:s' || logicalType === 'time32:ms') {
    setSigned(view, 0, width, integerValue(value, logicalType), logicalType);
    return bytes;
  }
  if (logicalType === 'uint8' || logicalType === 'uint16' || logicalType === 'uint32' || logicalType === 'uint64') {
    setUnsigned(view, 0, width, integerValue(value, logicalType), logicalType);
    return bytes;
  }
  if (logicalType === 'int64' || logicalType === 'date64:ms' || logicalType.startsWith('timestamp:') ||
      logicalType.startsWith('duration:') || logicalType === 'time64:us' || logicalType === 'time64:ns') {
    setSigned(view, 0, width, integerValue(value, logicalType), logicalType);
    return bytes;
  }
  if (logicalType === 'halffloat' || logicalType === 'float' || logicalType === 'double') {
    if (typeof value !== 'number') throw new LanceError('INVALID_ARGUMENT', `${logicalType} fields require number values`);
    if (logicalType === 'halffloat') view.setUint16(0, encodeFloat16(value), true);
    else if (logicalType === 'float') view.setFloat32(0, value, true);
    else view.setFloat64(0, value, true);
    return bytes;
  }
  if (logicalType.startsWith('decimal:')) {
    if (typeof value !== 'bigint') throw new LanceError('INVALID_ARGUMENT', 'Decimal fields require bigint unscaled values');
    const decimal = parseLanceDecimalType(logicalType, 'INVALID_ARGUMENT')!;
    const precisionLimit = 10n ** BigInt(decimal.precision);
    if (value <= -precisionLimit || value >= precisionLimit) {
      throw new LanceError('INVALID_ARGUMENT', `${logicalType} value exceeds its declared precision`);
    }
    const bits = BigInt(width * 8);
    const minimum = -(1n << (bits - 1n));
    const maximum = (1n << (bits - 1n)) - 1n;
    if (value < minimum || value > maximum) {
      throw new LanceError('INVALID_ARGUMENT', `${logicalType} value is outside its signed integer range`);
    }
    return littleEndianBigInt(value, width);
  }
  if (logicalType === 'lance.bfloat16' || logicalType.startsWith('fixed_size_binary:')) {
    if (!(value instanceof Uint8Array) || value.byteLength !== width) {
      throw new LanceError('INVALID_ARGUMENT', `${logicalType} fields require a Uint8Array of ${width} bytes`);
    }
    return value.slice();
  }
  throw new LanceError('UNSUPPORTED_FEATURE', `Primitive type ${logicalType} is not supported`);
}

function encodeVariableScalar(value: LancePrimitiveValue, logicalType: string): Uint8Array {
  if (logicalType === 'string' || logicalType === 'large_string') {
    if (typeof value !== 'string') {
      throw new LanceError('INVALID_ARGUMENT', `${logicalType} fields require string values`);
    }
    return new TextEncoder().encode(value);
  }
  if (logicalType === 'binary' || logicalType === 'large_binary' || logicalType === 'json') {
    if (!(value instanceof Uint8Array)) {
      throw new LanceError('INVALID_ARGUMENT', `${logicalType} fields require Uint8Array values`);
    }
    return value.slice();
  }
  throw new LanceError('UNSUPPORTED_FEATURE', `Variable-width type ${logicalType} is not supported`);
}

function constantPage(value?: Uint8Array): Uint8Array {
  const constant = value === undefined
    ? encodeProtoUint(5, 3n)
    : concatBytes([encodeProtoUint(5, 1n), encodeProtoBytes(6, value)]);
  return encodeProtoBytes(2, constant);
}

function makeConstantPage(numRows: bigint, value?: Uint8Array): {
  readonly numRows: bigint;
  readonly priority: bigint;
  readonly typeUrl: string;
  readonly encoding: Uint8Array;
  readonly buffers: readonly Uint8Array[];
} {
  return {
    numRows,
    priority: 0n,
    typeUrl: PAGE_LAYOUT_TYPE,
    encoding: constantPage(value),
    buffers: [],
  };
}

function splitConstantPage(page: ReturnType<typeof makeConstantPage>): ReturnType<typeof makeConstantPage>[] {
  if (page.numRows <= BigInt(DEFAULT_MAX_MATERIALIZED_PAGE_ROWS)) return [page];
  if (page.buffers.length !== 0) {
    throw new LanceError('INTERNAL_ERROR', 'Only bufferless constant pages can be split without re-encoding');
  }
  const pages: ReturnType<typeof makeConstantPage>[] = [];
  let remainingRows = page.numRows;
  while (remainingRows > 0n) {
    const numRows = remainingRows > BigInt(DEFAULT_MAX_MATERIALIZED_PAGE_ROWS)
      ? BigInt(DEFAULT_MAX_MATERIALIZED_PAGE_ROWS)
      : remainingRows;
    pages.push({ ...page, numRows });
    remainingRows -= numRows;
  }
  return pages;
}

function makeConstantPageWithDefinitionLevels(
  numRows: bigint,
  layers: readonly number[],
  definitions: readonly number[],
  version: LanceFileVersion,
): ReturnType<typeof makeConstantPage> {
  if (BigInt(definitions.length) !== numRows) {
    throw new LanceError('INTERNAL_ERROR', 'Constant definition count does not match its rows');
  }
  const definitionValues = new Uint8Array(definitions.length * 2);
  const view = new DataView(definitionValues.buffer);
  for (let index = 0; index < definitions.length; index += 1) {
    const definition = definitions[index]!;
    if (!Number.isInteger(definition) || definition < 0 || definition > 0xffff) {
      throw new LanceError('INTERNAL_ERROR', 'Constant definition level is outside the supported range');
    }
    view.setUint16(index * 2, definition, true);
  }
  const definitionEncoding = encodeProtoBytes(1, encodeProtoUint(1, 16n));
  const constant = concatBytes([
    ...layers.map((layer) => encodeProtoUint(5, BigInt(layer))),
    // Lance 2.1 stores raw levels without a compression descriptor.
    ...(version.minor >= 2 ? [encodeProtoBytes(8, definitionEncoding), encodeProtoUint(10, numRows)] : []),
  ]);
  return {
    numRows,
    priority: 0n,
    typeUrl: PAGE_LAYOUT_TYPE,
    encoding: encodeProtoBytes(2, constant),
    // The scalar buffer is empty for Null values.
    buffers: [new Uint8Array(0), definitionValues],
  };
}

function makeConstantPagesWithDefinitionLevels(
  layers: readonly number[],
  definitions: readonly number[],
  version: LanceFileVersion,
): ReturnType<typeof makeConstantPage>[] {
  const pages: ReturnType<typeof makeConstantPage>[] = [];
  for (let start = 0; start < definitions.length; start += DEFAULT_MAX_MATERIALIZED_PAGE_ROWS) {
    const pageDefinitions = definitions.slice(start, start + DEFAULT_MAX_MATERIALIZED_PAGE_ROWS);
    pages.push(makeConstantPageWithDefinitionLevels(BigInt(pageDefinitions.length), layers, pageDefinitions, version));
  }
  return pages;
}

function maxChunkItems(bitWidth: number, hasDefinition: boolean): number {
  let count = 1;
  const definitionLimit = hasDefinition ? 1 << 14 : MAX_MINI_BLOCK_ITEMS;
  const chunkLength = (items: number): number => {
    const definitionSize = hasDefinition ? items * 2 : 0;
    const valueSize = bitWidth === 1 ? Math.ceil(items / 8) : items * bitWidth / 8;
    const headerSize = alignEight(hasDefinition ? 6 : 4);
    const valueStart = alignEight(headerSize + definitionSize);
    return alignEight(valueStart + valueSize);
  };
  if (chunkLength(count) > MAX_MINI_BLOCK_BYTES) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Fixed-size values larger than a mini-block are not supported');
  }
  while (count < definitionLimit) {
    const next = count * 2;
    if (chunkLength(next) > MAX_MINI_BLOCK_BYTES) break;
    count = next;
  }
  if (count === 1) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Fixed-size values of this width require a FullZip page');
  }
  return count;
}

interface MiniBlockFixedWidthValueCodec {
  readonly encoding: Uint8Array;
  readonly maxItemsPerChunk?: number;
  readonly encodeChunk: (startIndex: number, itemCount: number) => Uint8Array;
}

function encodeMiniBlockInlineBitpackedIndices(
  indices: Uint32Array,
  startIndex: number,
  itemCount: number,
  packedBits: number,
): Uint8Array {
  if (packedBits < 0 || packedBits > 32) {
    throw new LanceError('INTERNAL_ERROR', 'Mini-block dictionary index width is invalid');
  }
  const blocks: Uint8Array[] = [];
  for (let blockStart = 0; blockStart < itemCount; blockStart += 1024) {
    const block = Array.from({ length: 1024 }, () => 0n);
    const blockCount = Math.min(1024, itemCount - blockStart);
    for (let index = 0; index < blockCount; index += 1) {
      block[index] = BigInt(indices[startIndex + blockStart + index]!);
    }
    const header = new Uint8Array(4);
    new DataView(header.buffer).setUint32(0, packedBits, true);
    blocks.push(header, encodePlanarFastLanesBlock(block, 32, packedBits));
  }
  return concatBytes(blocks);
}

function encodeMiniBlockPage(
  values: readonly (Uint8Array | null)[],
  logicalType: string,
  version: LanceFileVersion,
  definitionLevels?: readonly number[],
  structuralLayers?: readonly number[],
  writeFixedWidthValue?: (view: DataView, byteOffset: number, valueIndex: number) => void,
  fixedWidthValueCodec?: MiniBlockFixedWidthValueCodec,
): {
  readonly encoding: Uint8Array;
  readonly buffers: readonly Uint8Array[];
} {
  const bitWidth = primitiveBitWidth(logicalType);
  const hasDefinition = definitionLevels === undefined
    ? values.some((value) => value === null)
    : definitionLevels.some((level) => level > 0);
  if (definitionLevels !== undefined && definitionLevels.length !== values.length) {
    throw new LanceError('INTERNAL_ERROR', 'Mini-block definition count does not match its values');
  }
  const itemLimit = Math.min(maxChunkItems(bitWidth, hasDefinition), fixedWidthValueCodec?.maxItemsPerChunk ?? Infinity);
  const hasLargeChunk = version.minor >= 2;
  const chunkWordBytes = hasLargeChunk ? 4 : 2;
  const chunks: Uint8Array[] = [];
  const metadata = new Uint8Array(Math.ceil(values.length / itemLimit) * chunkWordBytes);
  const metadataView = new DataView(metadata.buffer);
  let valueIndex = 0;
  let chunkIndex = 0;

  while (valueIndex < values.length) {
    const itemCount = Math.min(itemLimit, values.length - valueIndex);
    const chunkValues = values.slice(valueIndex, valueIndex + itemCount);
    const definitionSize = hasDefinition ? itemCount * 2 : 0;
    const encodedValueBytes = fixedWidthValueCodec?.encodeChunk(valueIndex, itemCount);
    const rawValueBytesLength = bitWidth === 1
      ? Math.ceil(itemCount / 8)
      : itemCount * (bitWidth / 8);
    const valueBytesLength = encodedValueBytes?.byteLength ?? rawValueBytesLength;
    const valueStart = alignEight(alignEight(hasDefinition ? 6 : 4) + definitionSize);
    const chunkLength = alignEight(valueStart + valueBytesLength);
    const chunk = new Uint8Array(chunkLength);
    const chunkView = new DataView(chunk.buffer);
    chunkView.setUint16(0, hasDefinition ? itemCount : 0, true);
    if (hasDefinition) chunkView.setUint16(2, definitionSize, true);
    if (hasLargeChunk) chunkView.setUint32(hasDefinition ? 4 : 2, valueBytesLength, true);
    else chunkView.setUint16(hasDefinition ? 4 : 2, valueBytesLength, true);
    if (hasDefinition) {
      for (let index = 0; index < itemCount; index += 1) {
        const definition = definitionLevels === undefined
          ? chunkValues[index] === null ? 1 : 0
          : definitionLevels[valueIndex + index]!;
        chunkView.setUint16(8 + index * 2, definition, true);
      }
    }
    if (encodedValueBytes !== undefined) {
      chunk.set(encodedValueBytes, valueStart);
    } else if (bitWidth === 1) {
      for (let index = 0; index < itemCount; index += 1) {
        if (chunkValues[index] !== null && chunkValues[index]![0] === 1) {
          chunk[valueStart + Math.floor(index / 8)]! |= 1 << (index % 8);
        }
      }
    } else {
      const width = bitWidth / 8;
      for (let index = 0; index < itemCount; index += 1) {
        const value = chunkValues[index];
        if (value !== null) {
          if (writeFixedWidthValue === undefined) {
            chunk.set(value!, valueStart + index * width);
          } else {
            writeFixedWidthValue(chunkView, valueStart + index * width, valueIndex + index);
          }
        }
      }
    }
    const isLastChunk = valueIndex + itemCount === values.length;
    const countCode = isLastChunk ? 0 : Math.log2(itemCount);
    if (!Number.isInteger(countCode) || countCode < 0 || countCode > 15) {
      throw new LanceError('INTERNAL_ERROR', 'Mini-block item count does not fit its metadata');
    }
    const word = (((chunkLength / 8) - 1) << 4) | countCode;
    if (hasLargeChunk) metadataView.setUint32(chunkIndex * 4, word, true);
    else metadataView.setUint16(chunkIndex * 2, word, true);
    chunks.push(chunk);
    valueIndex += itemCount;
    chunkIndex += 1;
  }

  const flatEncoding = encodeProtoUint(1, BigInt(bitWidth));
  const valueCompression = fixedWidthValueCodec?.encoding ?? encodeProtoBytes(1, flatEncoding);
  const definitionEncoding = encodeProtoBytes(1, encodeProtoUint(1, 16n));
  const layers = structuralLayers ?? [hasDefinition ? 3 : 1];
  const miniBlock = concatBytes([
    ...(hasDefinition ? [encodeProtoBytes(2, definitionEncoding)] : []),
    encodeProtoBytes(3, valueCompression),
    ...layers.map((layer) => encodeProtoUint(6, BigInt(layer))),
    encodeProtoUint(7, 1n),
    encodeProtoUint(9, BigInt(values.length)),
    ...(hasLargeChunk ? [encodeProtoUint(10, 1n)] : []),
  ]);
  return {
    encoding: encodeProtoBytes(1, miniBlock),
    buffers: [metadata, concatBytes(chunks)],
  };
}

function encodeMiniBlockRlePageCandidates(
  values: readonly (Uint8Array | null)[],
  logicalType: string,
  version: LanceFileVersion,
  definitionLevels?: readonly number[],
  structuralLayers?: readonly number[],
): readonly { readonly encoding: Uint8Array; readonly buffers: readonly Uint8Array[] }[] {
  const valueBits = primitiveBitWidth(logicalType);
  if (values.length === 0 || ![8, 16, 32, 64].includes(valueBits)) return [];
  if (definitionLevels !== undefined && definitionLevels.length !== values.length) {
    throw new LanceError('INTERNAL_ERROR', 'Mini-block RLE definition count does not match its values');
  }
  const valueWidth = valueBits / 8;
  const hasDefinition = definitionLevels === undefined
    ? values.some((value) => value === null)
    : definitionLevels.some((level) => level > 0);
  const itemLimit = maxChunkItems(valueBits, hasDefinition);
  const hasLargeChunk = version.minor >= 2;
  const sizeWidth = hasLargeChunk ? 4 : 2;
  const metadataWordBytes = hasLargeChunk ? 4 : 2;
  const candidates: { readonly encoding: Uint8Array; readonly buffers: readonly Uint8Array[] }[] = [];

  // The stable MiniBlock reader requires u8 run lengths. Long runs are split.
  for (const runLengthBits of [8] as readonly (8 | 16 | 32)[]) {
    const runLengthWidth = runLengthBits / 8;
    const maxRunLength = runLengthBits === 32 ? 0xffff_ffff : (2 ** runLengthBits) - 1;
    const chunks: Uint8Array[] = [];
    const chunkItems: number[] = [];
    let rowOffset = 0;
    let valid = true;
    while (rowOffset < values.length) {
      const itemCount = Math.min(itemLimit, values.length - rowOffset);
      const rawValues = new Uint8Array(itemCount * valueWidth);
      for (let index = 0; index < itemCount; index += 1) {
        const value = values[rowOffset + index];
        if (value !== null) {
          if (value === undefined || value.byteLength !== valueWidth) {
            throw new LanceError('INTERNAL_ERROR', 'Mini-block RLE input does not match its scalar width');
          }
          rawValues.set(value, index * valueWidth);
        }
      }
      const runValues: Uint8Array[] = [];
      const runLengths: number[] = [];
      for (let index = 0; index < itemCount; index += 1) {
        const value = rawValues.subarray(index * valueWidth, (index + 1) * valueWidth);
        const previousRun = runValues.length - 1;
        if (previousRun >= 0 && runLengths[previousRun]! < maxRunLength &&
            bytesEqual(runValues[previousRun]!, value)) {
          runLengths[previousRun] = runLengths[previousRun]! + 1;
        } else {
          runValues.push(value.slice());
          runLengths.push(1);
        }
      }
      const valueBuffer = concatBytes(runValues);
      const runLengthBuffer = new Uint8Array(runLengths.length * runLengthWidth);
      const runLengthView = new DataView(runLengthBuffer.buffer);
      for (let index = 0; index < runLengths.length; index += 1) {
        const runLength = runLengths[index]!;
        const offset = index * runLengthWidth;
        if (runLengthBits === 8) runLengthView.setUint8(offset, runLength);
        else if (runLengthBits === 16) runLengthView.setUint16(offset, runLength, true);
        else runLengthView.setUint32(offset, runLength, true);
      }

      const definitionBytes = hasDefinition ? new Uint8Array(itemCount * 2) : undefined;
      if (definitionBytes !== undefined) {
        const definitionView = new DataView(definitionBytes.buffer);
        for (let index = 0; index < itemCount; index += 1) {
          const definition = definitionLevels === undefined
            ? values[rowOffset + index] === null ? 1 : 0
            : definitionLevels[rowOffset + index]!;
          definitionView.setUint16(index * 2, definition, true);
        }
      }

      const headerSize = 2 + (hasDefinition ? 2 : 0) + 2 * sizeWidth;
      const valueStart = alignEight(alignEight(headerSize) + (definitionBytes?.byteLength ?? 0));
      const runLengthStart = alignEight(valueStart + valueBuffer.byteLength);
      const chunkLength = alignEight(runLengthStart + runLengthBuffer.byteLength);
      if (!Number.isSafeInteger(chunkLength) || chunkLength > 0x8000_0000 ||
          valueBuffer.byteLength > (hasLargeChunk ? 0xffff_ffff : 0xffff) ||
          runLengthBuffer.byteLength > (hasLargeChunk ? 0xffff_ffff : 0xffff) ||
          (!hasLargeChunk && chunkLength > MAX_MINI_BLOCK_BYTES)) {
        valid = false;
        break;
      }
      const chunk = new Uint8Array(chunkLength);
      const chunkView = new DataView(chunk.buffer);
      chunkView.setUint16(0, hasDefinition ? itemCount : 0, true);
      if (hasDefinition) chunkView.setUint16(2, definitionBytes!.byteLength, true);
      let sizeOffset = hasDefinition ? 4 : 2;
      if (hasLargeChunk) {
        chunkView.setUint32(sizeOffset, valueBuffer.byteLength, true);
        sizeOffset += 4;
        chunkView.setUint32(sizeOffset, runLengthBuffer.byteLength, true);
      } else {
        chunkView.setUint16(sizeOffset, valueBuffer.byteLength, true);
        sizeOffset += 2;
        chunkView.setUint16(sizeOffset, runLengthBuffer.byteLength, true);
      }
      if (definitionBytes !== undefined) chunk.set(definitionBytes, alignEight(headerSize));
      chunk.set(valueBuffer, valueStart);
      chunk.set(runLengthBuffer, runLengthStart);
      chunks.push(chunk);
      chunkItems.push(itemCount);
      rowOffset += itemCount;
    }
    if (!valid) continue;

    const metadata = new Uint8Array(chunks.length * metadataWordBytes);
    const metadataView = new DataView(metadata.buffer);
    let priorRows = 0;
    for (let index = 0; index < chunks.length; index += 1) {
      const finalChunk = index === chunks.length - 1;
      const countCode = finalChunk ? 0 : Math.log2(chunkItems[index]!);
      if (!Number.isInteger(countCode) || countCode < 0 || countCode > 15) {
        throw new LanceError('INTERNAL_ERROR', 'Mini-block RLE item count does not fit its metadata');
      }
      const word = (((chunks[index]!.byteLength / 8) - 1) * 16) + countCode;
      if (hasLargeChunk) metadataView.setUint32(index * 4, word, true);
      else metadataView.setUint16(index * 2, word, true);
      priorRows += chunkItems[index]!;
    }
    if (priorRows !== values.length) {
      throw new LanceError('INTERNAL_ERROR', 'Mini-block RLE chunks do not cover the page values');
    }

    const valueChild = encodeProtoBytes(1, encodeProtoUint(1, BigInt(valueBits)));
    const runLengthChild = encodeProtoBytes(1, encodeProtoUint(1, BigInt(runLengthBits)));
    const valueEncoding = encodeProtoBytes(8, concatBytes([
      encodeProtoBytes(1, valueChild),
      encodeProtoBytes(2, runLengthChild),
    ]));
    const definitionEncoding = encodeProtoBytes(1, encodeProtoUint(1, 16n));
    const layers = structuralLayers ?? [hasDefinition ? 3 : 1];
    const miniBlock = concatBytes([
      ...(hasDefinition ? [encodeProtoBytes(2, definitionEncoding)] : []),
      encodeProtoBytes(3, valueEncoding),
      ...layers.map((layer) => encodeProtoUint(6, BigInt(layer))),
      encodeProtoUint(7, 2n),
      encodeProtoUint(9, BigInt(values.length)),
      ...(hasLargeChunk ? [encodeProtoUint(10, 1n)] : []),
    ]);
    candidates.push({
      encoding: encodeProtoBytes(1, miniBlock),
      buffers: [metadata, concatBytes(chunks)],
    });
  }
  return candidates;
}

function encodeMiniBlockByteStreamSplitPage(
  values: readonly (Uint8Array | null)[],
  logicalType: string,
  version: LanceFileVersion,
  definitionLevels?: readonly number[],
  structuralLayers?: readonly number[],
): { readonly encoding: Uint8Array; readonly buffers: readonly Uint8Array[] } | undefined {
  const valueBits = primitiveBitWidth(logicalType);
  if ((valueBits !== 32 && valueBits !== 64) || values.length === 0) return undefined;
  const valueWidth = valueBits / 8;
  const flat = encodeMiniBlockPage(values, logicalType, version, definitionLevels, structuralLayers);
  const metadata = flat.buffers[0]!;
  const chunkData = flat.buffers[1]!.slice();
  const hasDefinition = definitionLevels === undefined
    ? values.some((value) => value === null)
    : definitionLevels.some((level) => level > 0);
  const itemLimit = maxChunkItems(valueBits, hasDefinition);
  const hasLargeChunk = version.minor >= 2;
  const metadataWordBytes = hasLargeChunk ? 4 : 2;
  const metadataView = new DataView(metadata.buffer, metadata.byteOffset, metadata.byteLength);
  let rowOffset = 0;
  let chunkOffset = 0;
  for (let chunkIndex = 0; chunkIndex < metadata.byteLength / metadataWordBytes; chunkIndex += 1) {
    const itemCount = Math.min(itemLimit, values.length - rowOffset);
    const word = hasLargeChunk
      ? metadataView.getUint32(chunkIndex * 4, true)
      : metadataView.getUint16(chunkIndex * 2, true);
    const chunkLength = ((word >>> 4) + 1) * 8;
    const chunk = chunkData.subarray(chunkOffset, chunkOffset + chunkLength);
    const chunkView = new DataView(chunk.buffer, chunk.byteOffset, chunk.byteLength);
    const definitionSize = hasDefinition ? chunkView.getUint16(2, true) : 0;
    const valueStart = alignEight(alignEight(hasDefinition ? 6 : 4) + definitionSize);
    const flatValues = chunk.subarray(valueStart, valueStart + itemCount * valueWidth);
    if (flatValues.byteLength !== itemCount * valueWidth) {
      throw new LanceError('INTERNAL_ERROR', 'Mini-block ByteStreamSplit input does not match its chunk width');
    }
    const splitValues = new Uint8Array(flatValues.byteLength);
    for (let byte = 0; byte < valueWidth; byte += 1) {
      for (let item = 0; item < itemCount; item += 1) {
        splitValues[byte * itemCount + item] = flatValues[item * valueWidth + byte]!;
      }
    }
    chunk.set(splitValues, valueStart);
    rowOffset += itemCount;
    chunkOffset += chunkLength;
  }
  if (rowOffset !== values.length || chunkOffset !== chunkData.byteLength) {
    throw new LanceError('INTERNAL_ERROR', 'Mini-block ByteStreamSplit chunks do not cover the page values');
  }
  const definitionEncoding = encodeProtoBytes(1, encodeProtoUint(1, 16n));
  const layers = structuralLayers ?? [hasDefinition ? 3 : 1];
  const miniBlock = concatBytes([
    ...(hasDefinition ? [encodeProtoBytes(2, definitionEncoding)] : []),
    encodeProtoBytes(3, planarByteStreamSplit(valueBits)),
    ...layers.map((layer) => encodeProtoUint(6, BigInt(layer))),
    encodeProtoUint(7, 1n),
    encodeProtoUint(9, BigInt(values.length)),
    ...(hasLargeChunk ? [encodeProtoUint(10, 1n)] : []),
  ]);
  return { encoding: encodeProtoBytes(1, miniBlock), buffers: [metadata, chunkData] };
}

function encodeMiniBlockRleValueBufferCandidates(
  flatValues: Uint8Array,
  logicalType: string,
): readonly {
  readonly valueEncoding: Uint8Array;
  readonly valueBuffers: readonly Uint8Array[];
}[] {
  const valueBits = primitiveBitWidth(logicalType);
  if (flatValues.length === 0 || ![8, 16, 32, 64].includes(valueBits)) return [];
  const valueWidth = valueBits / 8;
  const candidates: { readonly valueEncoding: Uint8Array; readonly valueBuffers: readonly Uint8Array[] }[] = [];
  for (const runLengthBits of [8] as readonly (8 | 16 | 32)[]) {
    const maxRunLength = runLengthBits === 32 ? 0xffff_ffff : (2 ** runLengthBits) - 1;
    const runValues: Uint8Array[] = [];
    const runLengths: number[] = [];
    for (let index = 0; index < flatValues.length / valueWidth; index += 1) {
      const scalar = flatValues.subarray(index * valueWidth, (index + 1) * valueWidth);
      const previousRun = runValues.length - 1;
      if (previousRun >= 0 && runLengths[previousRun]! < maxRunLength &&
          bytesEqual(runValues[previousRun]!, scalar)) {
        runLengths[previousRun] = runLengths[previousRun]! + 1;
      } else {
        runValues.push(scalar);
        runLengths.push(1);
      }
    }
    const runValuesBuffer = concatBytes(runValues);
    const runLengthWidth = runLengthBits / 8;
    const runLengthsBuffer = new Uint8Array(runLengths.length * runLengthWidth);
    const runLengthsView = new DataView(runLengthsBuffer.buffer);
    for (let index = 0; index < runLengths.length; index += 1) {
      const offset = index * runLengthWidth;
      if (runLengthBits === 8) runLengthsView.setUint8(offset, runLengths[index]!);
      else if (runLengthBits === 16) runLengthsView.setUint16(offset, runLengths[index]!, true);
      else runLengthsView.setUint32(offset, runLengths[index]!, true);
    }
    const valueChild = encodeProtoBytes(1, encodeProtoUint(1, BigInt(valueBits)));
    const runLengthChild = encodeProtoBytes(1, encodeProtoUint(1, BigInt(runLengthBits)));
    candidates.push({
      valueEncoding: encodeProtoBytes(8, concatBytes([
        encodeProtoBytes(1, valueChild),
        encodeProtoBytes(2, runLengthChild),
      ])),
      valueBuffers: [runValuesBuffer, runLengthsBuffer],
    });
  }
  return candidates;
}

function encodeStableMiniBlockDictionaryPage(
  values: readonly (Uint8Array | null)[],
  field: LanceFieldDescriptor,
  version: LanceFileVersion,
  rawPage: { readonly encoding: Uint8Array; readonly buffers: readonly Uint8Array[] },
  definitionLevels?: readonly number[],
  structuralLayers?: readonly number[],
  compressionEncoders?: LanceCompressionEncoders,
): { readonly encoding: Uint8Array; readonly buffers: readonly Uint8Array[] } | undefined {
  const logicalType = field.logicalType;
  if (isVariableWidthType(logicalType) || isNullType(logicalType) || values.length === 0 ||
      values.length * 4 > 0xffff_ffff) {
    return undefined;
  }

  const settings = lanceDictionarySettings(field);
  if (values.length < settings.minimumValues) return undefined;
  const maximumDictionaryItems = lanceDictionaryCardinalityLimit(values.length, settings);
  if (maximumDictionaryItems === 0) return undefined;

  const valueBits = primitiveBitWidth(logicalType);
  const valueWidth = primitiveByteWidth(logicalType);
  if ((valueBits !== 1 && valueBits !== valueWidth * 8) || valueWidth < 1) return undefined;

  const dictionaryIndex = new Map<string, number>();
  const dictionaryValues: Uint8Array[] = [];
  const indices = new Uint32Array(values.length);
  let dictionaryBytes = 0;
  const maxDictionaryBytes = 8 * 1024 * 1024;
  for (let row = 0; row < values.length; row += 1) {
    const value = values[row];
    if (value === null) continue;
    if (value === undefined || value.byteLength !== valueWidth ||
        (valueBits === 1 && value[0] !== 0 && value[0] !== 1)) {
      throw new LanceError('INTERNAL_ERROR', 'Mini-block dictionary value does not match its scalar width');
    }
    const key = miniBlockDictionaryKey(value);
    let index = dictionaryIndex.get(key);
    if (index === undefined) {
      if (dictionaryValues.length >= maximumDictionaryItems || dictionaryValues.length > 0xffff_ffff) {
        return undefined;
      }
      dictionaryBytes += valueWidth;
      if (!Number.isSafeInteger(dictionaryBytes) || dictionaryBytes > maxDictionaryBytes) return undefined;
      index = dictionaryValues.length;
      dictionaryIndex.set(key, index);
      dictionaryValues.push(value);
    }
    indices[row] = index;
  }

  if (dictionaryValues.length === 0 || dictionaryValues.length >= values.length) return undefined;

  const dictionaryBuffer = new Uint8Array(valueBits === 1
    ? Math.ceil(dictionaryValues.length / 8)
    : dictionaryValues.length * valueWidth);
  if (valueBits === 1) {
    for (let index = 0; index < dictionaryValues.length; index += 1) {
      if (dictionaryValues[index]![0] === 1) {
        dictionaryBuffer[Math.floor(index / 8)]! |= 1 << (index % 8);
      }
    }
  } else {
    for (let index = 0; index < dictionaryValues.length; index += 1) {
      dictionaryBuffer.set(dictionaryValues[index]!, index * valueWidth);
    }
  }

  const makeIndexPage = (valueCodec?: MiniBlockFixedWidthValueCodec) => encodeMiniBlockPage(
    values,
    'uint32',
    version,
    definitionLevels,
    structuralLayers,
    (view, byteOffset, valueIndex) => view.setUint32(byteOffset, indices[valueIndex]!, true),
    valueCodec,
  );
  const indexPages = [makeIndexPage()];
  const indexPackedBits = dictionaryValues.length <= 1
    ? 0
    : Math.ceil(Math.log2(dictionaryValues.length));
  if (indexPackedBits < 32) {
    indexPages.push(makeIndexPage({
      encoding: encodeProtoBytes(5, encodeProtoUint(1, 32n)),
      maxItemsPerChunk: 1024,
      encodeChunk: (startIndex, itemCount) => encodeMiniBlockInlineBitpackedIndices(
        indices,
        startIndex,
        itemCount,
        indexPackedBits,
      ),
    }));
  }
  const flatDictionaryEncoding = encodeProtoBytes(
    1,
    encodeProtoUint(1, BigInt(valueBits)),
  );
  const dictionaryCount = encodeProtoUint(5, BigInt(dictionaryValues.length));
  const makeCandidate = (
    indexPage: { readonly encoding: Uint8Array; readonly buffers: readonly Uint8Array[] },
    dictionaryEncoding: Uint8Array,
    dictionaryData: Uint8Array,
  ) => {
    const outerField = readProtoFields(indexPage.encoding).find((candidate) => candidate.number === 1);
    if (outerField?.wireType !== 2 || outerField.bytes === undefined) {
      throw new LanceError('INTERNAL_ERROR', 'Mini-block index page has no descriptor');
    }
    let insertedDictionaryFields = false;
    const descriptorFields: Uint8Array[] = [];
    for (const descriptorField of readProtoFields(outerField.bytes)) {
      descriptorFields.push(descriptorField.encoded);
      if (descriptorField.number === 3) {
        descriptorFields.push(encodeProtoBytes(4, dictionaryEncoding), dictionaryCount);
        insertedDictionaryFields = true;
      }
    }
    if (!insertedDictionaryFields) {
      throw new LanceError('INTERNAL_ERROR', 'Mini-block index page has no value descriptor');
    }
    return {
      encoding: encodeProtoBytes(1, concatBytes(descriptorFields)),
      buffers: [...indexPage.buffers, dictionaryData],
    };
  };

  const dictionaryItemCandidates: { readonly encoding: Uint8Array; readonly data: Uint8Array }[] = [
    { encoding: flatDictionaryEncoding, data: dictionaryBuffer },
  ];
  // Native bitpacking accepts 8-, 16-, 32-, and 64-bit words.
  if ([8, 16, 32, 64].includes(valueBits)) {
    let packedBits = 0;
    for (const value of dictionaryValues) {
      let word = 0n;
      for (let byte = value.byteLength - 1; byte >= 0; byte -= 1) {
        word = (word << 8n) | BigInt(value[byte]!);
      }
      packedBits = Math.max(packedBits, word === 0n ? 0 : word.toString(2).length);
    }
    if (packedBits < valueBits) {
      const widthBits = valueBits as 8 | 16 | 32 | 64;
      const bitpackedEncoding = encodeProtoBytes(4, concatBytes([
        encodeProtoUint(1, BigInt(valueBits)),
        encodeProtoBytes(3, encodeProtoBytes(1, encodeProtoUint(1, BigInt(packedBits)))),
      ]));
      const bitpackedBuffer = encodePlanarChunkedOutOfLineBuffer(
        dictionaryBuffer,
        dictionaryValues.length,
        widthBits,
        packedBits,
      );
      dictionaryItemCandidates.push({ encoding: bitpackedEncoding, data: bitpackedBuffer });
    }
  }
  let candidate: ReturnType<typeof makeCandidate> | undefined;
  let candidateSize: number | undefined;
  const dictionaryCompression = planarDictionaryValuesCompressionSettings(field);
  const encoder = dictionaryCompression === undefined || compressionEncoders === undefined
    ? undefined
    : dictionaryCompression.scheme === 'lz4'
      ? compressionEncoders.lz4
      : compressionEncoders.zstd;
  for (const indexPage of indexPages) {
    for (const dictionaryItem of dictionaryItemCandidates) {
      const pageCandidate = makeCandidate(indexPage, dictionaryItem.encoding, dictionaryItem.data);
      const pageSize = encodedMiniBlockPageSize(pageCandidate, values.length);
      if (candidateSize === undefined || pageSize < candidateSize) {
        candidate = pageCandidate;
        candidateSize = pageSize;
      }
      if (encoder !== undefined && dictionaryItem.data.byteLength > 0) {
        const compressedCandidate = makeCandidate(
          indexPage,
          planarGeneralCompressionEncoding(dictionaryCompression!.scheme, dictionaryItem.encoding),
          compressLanceBuffer(
            compressionEncoders,
            dictionaryCompression!.scheme,
            dictionaryItem.data,
            dictionaryCompression!.level,
          ),
        );
        const compressedSize = encodedMiniBlockPageSize(compressedCandidate, values.length);
        if (compressedSize < candidateSize!) {
          candidate = compressedCandidate;
          candidateSize = compressedSize;
        }
      }
    }
  }
  if (candidate === undefined) {
    throw new LanceError('INTERNAL_ERROR', 'Mini-block dictionary has no item encoding candidate');
  }
  const denominator = 1_000_000_000n;
  const ratioNumerator = BigInt(Math.floor(settings.sizeRatio * Number(denominator)));
  return BigInt(encodedMiniBlockPageSize(candidate, values.length)) * denominator <=
    BigInt(encodedMiniBlockPageSize(rawPage, values.length)) * ratioNumerator
    ? candidate
    : undefined;
}

function encodeStableMiniBlockPage(
  values: readonly (Uint8Array | null)[],
  field: LanceFieldDescriptor,
  version: LanceFileVersion,
  definitionLevels?: readonly number[],
  structuralLayers?: readonly number[],
  compressionEncoders?: LanceCompressionEncoders,
): { readonly encoding: Uint8Array; readonly buffers: readonly Uint8Array[] } {
  const plain = encodeMiniBlockPage(values, field.logicalType, version, definitionLevels, structuralLayers);
  let selected = plain;
  for (const candidate of encodeMiniBlockRlePageCandidates(
    values,
    field.logicalType,
    version,
    definitionLevels,
    structuralLayers,
  )) {
    if (encodedMiniBlockPageSize(candidate, values.length) < encodedMiniBlockPageSize(selected, values.length)) {
      selected = candidate;
    }
  }

  const valueBits = primitiveBitWidth(field.logicalType);
  if (values.length >= 1024 && isPlanarIntegerBitpackingType(field.logicalType) &&
      (valueBits === 8 || valueBits === 16 || valueBits === 32 || valueBits === 64)) {
    const width = valueBits as 8 | 16 | 32 | 64;
    let packedBits = 0;
    for (const value of values) {
      if (value === null) continue;
      for (let byte = value.byteLength - 1; byte >= 0; byte -= 1) {
        if (value[byte] === 0) continue;
        packedBits = Math.max(packedBits, byte * 8 + 32 - Math.clz32(value[byte]!));
        break;
      }
      if (packedBits === width) break;
    }
    if (packedBits > 0 && packedBits < width) {
      const zero = new Uint8Array(width / 8);
      const candidate = encodeMiniBlockPage(values, field.logicalType, version, definitionLevels, structuralLayers,
        undefined, {
          encoding: encodeProtoBytes(5, encodeProtoUint(1, BigInt(width))),
          maxItemsPerChunk: 1024,
          encodeChunk: (start, count) => encodePlanarDictionaryInlineBitpackingBuffer(
            values.slice(start, start + count).map((value) => value ?? zero), width, packedBits,
          ),
        });
      if (encodedMiniBlockPageSize(candidate, values.length) < encodedMiniBlockPageSize(selected, values.length)) {
        selected = candidate;
      }
    }
  }

  const dictionary = encodeStableMiniBlockDictionaryPage(
    values,
    field,
    version,
    plain,
    definitionLevels,
    structuralLayers,
    compressionEncoders,
  );
  if (dictionary !== undefined &&
      encodedMiniBlockPageSize(dictionary, values.length) < encodedMiniBlockPageSize(selected, values.length)) {
    selected = dictionary;
  }

  const bssMode = planarByteStreamSplitMode(field);
  if (bssMode === 'on' && valueBits !== 32 && valueBits !== 64) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Stable ByteStreamSplit writing requires 32- or 64-bit scalar values');
  }
  if (bssMode !== 'off' && planarByteStreamSplitShouldUse(field, values, primitiveBitWidth(field.logicalType))) {
    const candidate = encodeMiniBlockByteStreamSplitPage(
      values,
      field.logicalType,
      version,
      definitionLevels,
      structuralLayers,
    );
    if (candidate !== undefined && (bssMode === 'on' ||
        encodedMiniBlockPageSize(candidate, values.length) < encodedMiniBlockPageSize(selected, values.length))) {
      selected = candidate;
    }
  }
  return selected;
}

function makePackedStructMiniBlockPage(
  root: LanceFieldDescriptor,
  schemaFields: readonly LanceFieldDescriptor[],
  rows: readonly (LancePrimitiveColumnValue | undefined)[],
  version: LanceFileVersion,
): LanceColumnWriteInputShape {
  if (rows.length === 0) return { pages: [] };
  const fields = schemaFields.filter((field) => field.parentId === root.id);
  if (fields.length === 0 || fields.some((field) => field.kind !== 'leaf' || field.nullable ||
      isVariableWidthType(field.logicalType))) {
    throw new LanceError(
      'UNSUPPORTED_FEATURE',
      'Lance 2.1 PackedStruct pages require non-nullable fixed-width primitive children',
    );
  }
  const widths = fields.map((field) => field.logicalType === 'bool'
    ? 8
    : primitiveBitWidth(field.logicalType));
  const bitsPerRow = widths.reduce((total, bits) => total + bits, 0);
  if (!Number.isSafeInteger(bitsPerRow) || bitsPerRow <= 0 || bitsPerRow % 8 !== 0) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'PackedStruct row width must be a positive byte-aligned value');
  }
  const bytesPerRow = bitsPerRow / 8;
  const encodedRows = rows.map((row, rowIndex) => {
    if (row === undefined) {
      throw new LanceError('INVALID_ARGUMENT', `Packed Struct field ${root.id} row ${rowIndex} is missing`);
    }
    if (row === null) {
      if (!root.nullable) {
        throw new LanceError('INVALID_ARGUMENT', `Packed Struct field ${root.id} row ${rowIndex} is not nullable`);
      }
      return undefined;
    }
    if (!isStructRecord(row)) {
      throw new LanceError('INVALID_ARGUMENT', `Packed Struct field ${root.id} row ${rowIndex} must be a Struct`);
    }
    const parts: Uint8Array[] = [];
    for (const field of fields) {
      if (!Object.prototype.hasOwnProperty.call(row, field.name) || row[field.name] === undefined) {
        throw new LanceError('INVALID_ARGUMENT', `Packed Struct field ${root.id} row ${rowIndex} is missing child ${field.name}`);
      }
      const value = row[field.name];
      if (value === null) {
        throw new LanceError('INVALID_ARGUMENT', `Packed Struct child ${field.name} must be non-null`);
      }
      if (typeof value !== 'string' && typeof value !== 'number' && typeof value !== 'bigint' &&
          typeof value !== 'boolean' && !(value instanceof Uint8Array)) {
        throw new LanceError('INVALID_ARGUMENT', `Packed Struct child ${field.name} must be a primitive value`);
      }
      parts.push(encodeScalar(value as LancePrimitiveValue, field.logicalType));
    }
    const encoded = concatBytes(parts);
    if (encoded.byteLength !== bytesPerRow) {
      throw new LanceError('INTERNAL_ERROR', 'PackedStruct row width does not match its primitive fields');
    }
    return encoded;
  });

  const hasDefinition = encodedRows.some((row) => row === undefined);
  const itemLimit = maxChunkItems(bitsPerRow, hasDefinition);
  const chunkWordBytes = version.minor >= 2 ? 4 : 2;
  const metadata = new Uint8Array(Math.ceil(rows.length / itemLimit) * chunkWordBytes);
  const metadataView = new DataView(metadata.buffer);
  const chunks: Uint8Array[] = [];
  let rowOffset = 0;
  let chunkIndex = 0;
  while (rowOffset < rows.length) {
    const itemCount = Math.min(itemLimit, rows.length - rowOffset);
    const valueBytesLength = itemCount * bytesPerRow;
    const definitionBytesLength = hasDefinition ? itemCount * 2 : 0;
    const valueStart = alignEight(alignEight(hasDefinition ? 6 : 4) + definitionBytesLength);
    const chunkLength = alignEight(valueStart + valueBytesLength);
    const chunk = new Uint8Array(chunkLength);
    const chunkView = new DataView(chunk.buffer);
    chunkView.setUint16(0, hasDefinition ? itemCount : 0, true);
    if (hasDefinition) chunkView.setUint16(2, definitionBytesLength, true);
    if (chunkWordBytes === 4) chunkView.setUint32(hasDefinition ? 4 : 2, valueBytesLength, true);
    else chunkView.setUint16(hasDefinition ? 4 : 2, valueBytesLength, true);
    if (hasDefinition) {
      for (let index = 0; index < itemCount; index += 1) {
        chunkView.setUint16(8 + index * 2, encodedRows[rowOffset + index] === undefined ? 1 : 0, true);
      }
    }
    for (let index = 0; index < itemCount; index += 1) {
      const value = encodedRows[rowOffset + index];
      if (value !== undefined) chunk.set(value, valueStart + index * bytesPerRow);
    }
    const finalChunk = rowOffset + itemCount === rows.length;
    const countCode = finalChunk ? 0 : Math.log2(itemCount);
    if (!Number.isInteger(countCode) || countCode < 0 || countCode > 15) {
      throw new LanceError('INTERNAL_ERROR', 'PackedStruct mini-block item count does not fit its metadata');
    }
    const word = (((chunkLength / 8) - 1) << 4) | countCode;
    if (chunkWordBytes === 4) metadataView.setUint32(chunkIndex * 4, word, true);
    else metadataView.setUint16(chunkIndex * 2, word, true);
    chunks.push(chunk);
    rowOffset += itemCount;
    chunkIndex += 1;
  }

  const flatValues = encodeProtoBytes(1, encodeProtoUint(1, BigInt(bitsPerRow)));
  const packedStructValues = concatBytes([
    ...widths.map((bits) => encodeProtoUint(1, BigInt(bits))),
    encodeProtoBytes(2, flatValues),
  ]);
  const layers = [hasDefinition ? 3 : 1];
  const miniBlock = concatBytes([
    ...(hasDefinition ? [encodeProtoBytes(2, encodeProtoBytes(1, encodeProtoUint(1, 16n)))] : []),
    encodeProtoBytes(3, encodeProtoBytes(12, packedStructValues)),
    ...layers.map((layer) => encodeProtoUint(6, BigInt(layer))),
    encodeProtoUint(7, 1n),
    encodeProtoUint(9, BigInt(rows.length)),
    ...(chunkWordBytes === 4 ? [encodeProtoUint(10, 1n)] : []),
  ]);
  return {
    pages: [{
      numRows: BigInt(rows.length),
      priority: 0n,
      typeUrl: PAGE_LAYOUT_TYPE,
      encoding: encodeProtoBytes(1, miniBlock),
      buffers: [metadata, concatBytes(chunks)],
    }],
  };
}

interface VariableMiniBlockChunk {
  readonly numRows: number;
  readonly definition: Uint8Array | undefined;
  readonly values: Uint8Array;
  readonly length: number;
}

function variableBufferLength(
  values: readonly (Uint8Array | null)[],
  start: number,
  count: number,
  offsetWidth: number,
): number {
  let valueLength = 0;
  for (let index = start; index < start + count; index += 1) {
    const value = values[index];
    if (value !== null) {
      valueLength += value!.byteLength;
      if (!Number.isSafeInteger(valueLength)) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Variable-width mini-block values are too large');
      }
    }
  }
  const offsetLength = (count + 1) * offsetWidth;
  const total = offsetLength + valueLength;
  if (!Number.isSafeInteger(total)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Variable-width mini-block values are too large');
  }
  return alignEight(total);
}

function chooseVariableChunkRows(
  values: readonly (Uint8Array | null)[],
  start: number,
  offsetWidth: number,
): number {
  const remaining = values.length - start;
  const candidateLimit = Math.min(1 << 12, remaining);
  if (remaining <= (1 << 12) && variableBufferLength(values, start, remaining, offsetWidth) <= 4096) {
    return remaining;
  }
  let selected = 0;
  for (let count = 2; count <= candidateLimit; count *= 2) {
    if (variableBufferLength(values, start, count, offsetWidth) > 4096) break;
    selected = count;
  }
  if (selected > 0) return selected;
  return Math.min(2, remaining);
}

function encodeVariableMiniBlockPage(
  values: readonly (Uint8Array | null)[],
  logicalType: string,
  version: LanceFileVersion,
  definitionLevels?: readonly number[],
  structuralLayers?: readonly number[],
  fsst?: FsstEncoder,
): { readonly encoding: Uint8Array; readonly buffers: readonly Uint8Array[] } {
  const offsetBits = variableOffsetBits(logicalType);
  const offsetWidth = offsetBits / 8;
  const hasDefinition = definitionLevels === undefined
    ? values.some((value) => value === null)
    : definitionLevels.some((level) => level > 0);
  if (definitionLevels !== undefined && definitionLevels.length !== values.length) {
    throw new LanceError('INTERNAL_ERROR', 'Variable mini-block definition count does not match its values');
  }
  const storedValues = fsst === undefined
    ? values
    : values.map((value) => value === null ? null : fsst.encode(value));
  const chunks: VariableMiniBlockChunk[] = [];
  let rowOffset = 0;

  while (rowOffset < values.length) {
    const numRows = chooseVariableChunkRows(values, rowOffset, offsetWidth);
    const definition = hasDefinition ? new Uint8Array(numRows * 2) : undefined;
    let itemCount = 0;
    let dataLength = 0;
    for (let index = 0; index < numRows; index += 1) {
      const value = storedValues[rowOffset + index];
      if (value !== null) {
        dataLength += value!.byteLength;
      }
      itemCount += 1;
      if (!Number.isSafeInteger(dataLength)) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Variable-width mini-block values are too large');
      }
    }
    const offsetTableBytes = (itemCount + 1) * offsetWidth;
    const innerLength = alignEight(offsetTableBytes + dataLength);
    if (!Number.isSafeInteger(innerLength)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Variable-width mini-block chunk is too large');
    }
    const inner = new Uint8Array(innerLength);
    const offsetView = new DataView(inner.buffer);
    let valueOffset = offsetTableBytes;
    const writeOffset = (index: number, value: number): void => {
      if (offsetBits === 32) {
        if (value > 0x7fff_ffff) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'String or binary value exceeds the 32-bit offset range');
        }
        offsetView.setInt32(index * 4, value, true);
      } else {
        offsetView.setBigInt64(index * 8, BigInt(value), true);
      }
    };
    writeOffset(0, valueOffset);
    const definitionView = definition === undefined ? undefined : new DataView(definition.buffer);
    for (let index = 0; index < numRows; index += 1) {
      const value = storedValues[rowOffset + index];
      if (definitionView !== undefined) {
        definitionView.setUint16(index * 2, definitionLevels === undefined
          ? value === null ? 1 : 0
          : definitionLevels[rowOffset + index]!, true);
      }
      if (value !== null) {
        inner.set(value!, valueOffset);
        valueOffset += value!.byteLength;
      }
      writeOffset(index + 1, valueOffset);
    }
    const valueBufferStart = hasDefinition ? alignEight(8 + definition!.byteLength) : 8;
    const chunkLength = alignEight(valueBufferStart + inner.byteLength);
    chunks.push({ numRows, definition, values: inner, length: chunkLength });
    rowOffset += numRows;
  }

  const hasLargeChunk = version.minor >= 2 || chunks.some((chunk) => chunk.length > MAX_MINI_BLOCK_BYTES);
  if (hasLargeChunk && version.minor < 2) {
    throw new LanceError('UNSUPPORTED_VERSION', 'Large variable-width mini-blocks require Lance file version 2.2');
  }
  const wordBytes = hasLargeChunk ? 4 : 2;
  const metadata = new Uint8Array(chunks.length * wordBytes);
  const metadataView = new DataView(metadata.buffer);
  const chunkBytes: Uint8Array[] = [];
  for (let index = 0; index < chunks.length; index += 1) {
    const chunk = chunks[index]!;
    let dataOffset = alignEight(2 + (chunk.definition === undefined ? 0 : 2) + (hasLargeChunk ? 4 : 2));
    const definitionOffset = dataOffset;
    if (chunk.definition !== undefined) {
      dataOffset = alignEight(dataOffset + chunk.definition.byteLength);
    }
    const chunkLength = alignEight(dataOffset + chunk.values.byteLength);
    if (chunkLength > 0x8000_0000) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Variable-width mini-block chunk exceeds the Lance chunk size limit');
    }
    const isLast = index === chunks.length - 1;
    const countCode = isLast ? 0 : Math.log2(chunk.numRows);
    if (!Number.isInteger(countCode) || countCode < 0 || countCode > 15) {
      throw new LanceError('INTERNAL_ERROR', 'Variable-width mini-block row count does not fit its metadata');
    }
    const word = ((chunkLength / 8 - 1) * 16) + countCode;
    if (hasLargeChunk) metadataView.setUint32(index * 4, word, true);
    else metadataView.setUint16(index * 2, word, true);

    const encodedChunk = new Uint8Array(chunkLength);
    const view = new DataView(encodedChunk.buffer);
    view.setUint16(0, chunk.definition === undefined ? 0 : chunk.numRows, true);
    let sizeOffset = 2;
    if (chunk.definition !== undefined) {
      view.setUint16(sizeOffset, chunk.definition.byteLength, true);
      sizeOffset += 2;
    }
    if (hasLargeChunk) view.setUint32(sizeOffset, chunk.values.byteLength, true);
    else view.setUint16(sizeOffset, chunk.values.byteLength, true);
    if (chunk.definition !== undefined) {
      encodedChunk.set(chunk.definition, definitionOffset);
    }
    encodedChunk.set(chunk.values, dataOffset);
    chunkBytes.push(encodedChunk);
  }

  const offsetFlat = encodeProtoUint(1, BigInt(offsetBits));
  const variable = encodeProtoBytes(1, encodeProtoBytes(1, offsetFlat));
  const valueCompression = fsst === undefined
    ? encodeProtoBytes(2, variable)
    : fsstCompressiveEncoding(fsst, encodeProtoBytes(2, variable));
  const definitionEncoding = encodeProtoBytes(1, encodeProtoUint(1, 16n));
  const layers = structuralLayers ?? [hasDefinition ? 3 : 1];
  const miniBlock = concatBytes([
    ...(hasDefinition ? [encodeProtoBytes(2, definitionEncoding)] : []),
    encodeProtoBytes(3, valueCompression),
    ...layers.map((layer) => encodeProtoUint(6, BigInt(layer))),
    encodeProtoUint(7, 1n),
    encodeProtoUint(9, BigInt(values.length)),
    ...(hasLargeChunk ? [encodeProtoUint(10, 1n)] : []),
  ]);
  return {
    encoding: encodeProtoBytes(1, miniBlock),
    buffers: [metadata, concatBytes(chunkBytes)],
  };
}

function miniBlockDictionaryKey(bytes: Uint8Array): string {
  const chunks: string[] = [];
  const chunkSize = 16_384;
  for (let start = 0; start < bytes.byteLength; start += chunkSize) {
    chunks.push(String.fromCharCode(...bytes.subarray(start, start + chunkSize)));
  }
  return chunks.join('');
}

function encodedMiniBlockPageSize(page: {
  readonly encoding: Uint8Array;
  readonly buffers: readonly Uint8Array[];
}, numRows: number): number {
  let size = 0;
  for (const buffer of page.buffers) {
    size += Math.ceil(buffer.byteLength / 64) * 64;
    if (!Number.isSafeInteger(size)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Mini-block page is too large for this runtime');
    }
  }

  const maxOffset = 0xffff_ffff_ffff_ffffn;
  const offsets = encodePackedUint64(1, page.buffers.map(() => maxOffset));
  const sizes = encodePackedUint64(2, page.buffers.map((buffer) => BigInt(buffer.byteLength)));
  const any = concatBytes([
    encodeProtoString(1, PAGE_LAYOUT_TYPE),
    encodeProtoBytes(2, page.encoding),
  ]);
  const direct = encodeProtoBytes(1, any);
  const descriptor = encodeProtoBytes(4, encodeProtoBytes(2, direct));
  const rows = numRows === 0 ? new Uint8Array(0) : encodeProtoUint(3, BigInt(numRows));
  const pageMetadata = concatBytes([offsets, sizes, rows, descriptor]);
  return size + encodeProtoBytes(2, pageMetadata).byteLength;
}

function encodeVariableDictionaryMiniBlockPage(
  values: readonly (Uint8Array | null)[],
  field: LanceFieldDescriptor,
  version: LanceFileVersion,
  compressionEncoders?: LanceCompressionEncoders,
): { readonly encoding: Uint8Array; readonly buffers: readonly Uint8Array[] } | undefined {
  const logicalType = field.logicalType;
  const offsetBits = variableOffsetBits(logicalType);
  const offsetWidth = offsetBits / 8;
  const dictionaryIndex = new Map<string, number>();
  const dictionaryValues: Uint8Array[] = [];
  const indices = new Array<number>(values.length);
  let dictionaryBytes = 0;
  const settings = lanceDictionarySettings(field);
  const maxDictionaryItems = lanceDictionaryCardinalityLimit(values.length, settings);
  if (values.length < settings.minimumValues || maxDictionaryItems === 0) return undefined;
  const maxDictionaryBytes = 8 * 1024 * 1024;

  for (let row = 0; row < values.length; row += 1) {
    const value = values[row]!;
    if (value === null) {
      indices[row] = 0;
      continue;
    }
    const key = miniBlockDictionaryKey(value!);
    let index = dictionaryIndex.get(key);
    if (index === undefined) {
      if (dictionaryValues.length >= maxDictionaryItems) return undefined;
      dictionaryBytes += value!.byteLength;
      if (!Number.isSafeInteger(dictionaryBytes) || dictionaryBytes > maxDictionaryBytes) return undefined;
      index = dictionaryValues.length;
      dictionaryIndex.set(key, index);
      dictionaryValues.push(value!);
    }
    indices[row] = index;
  }

  if (dictionaryValues.length === 0 || dictionaryValues.length >= values.length) return undefined;
  if (offsetBits === 32 && dictionaryBytes > 0x7fff_ffff) return undefined;

  const supportsGenericOffsets = version.major === 2 && version.minor >= 3;
  const makeUnsignedBlockCandidates = (
    values: readonly number[],
    includeGeneric: boolean,
  ): { readonly encoding: Uint8Array; readonly bytes: Uint8Array }[] => {
    const valueBytes = values.map((value) => {
      const bytes = new Uint8Array(offsetWidth);
      writePlanarLittleEndianWord(bytes, 0, offsetWidth, BigInt(value));
      return bytes;
    });
    const flatBytes = concatBytes(valueBytes);
    const candidates: { readonly encoding: Uint8Array; readonly bytes: Uint8Array }[] = [{
      encoding: encodeProtoBytes(1, encodeProtoUint(1, BigInt(offsetBits))),
      bytes: flatBytes,
    }];
    if (!includeGeneric) return candidates;

    const allEqual = values.every((value) => value === values[0]);
    if (allEqual) {
      candidates.push({
        encoding: encodeProtoBytes(3, encodeProtoBytes(1, valueBytes[0]!)),
        bytes: new Uint8Array(0),
      });
    }
    if (values.length >= 2) {
      const rangeStart = values[0]!;
      const rangeStep = values[1]! - rangeStart;
      if (rangeStep > 0 && values.every((value, index) => value === rangeStart + rangeStep * index)) {
        candidates.push({
          encoding: encodeProtoBytes(14, concatBytes([
            encodeProtoUint(1, BigInt(offsetBits)),
            encodeProtoUint(2, BigInt(rangeStart)),
            encodeProtoUint(3, BigInt(rangeStep)),
          ])),
          bytes: new Uint8Array(0),
        });
      }
    }
    const packedBits = planarChunkedPackedBitWidth(valueBytes, offsetBits);
    if (packedBits !== undefined && packedBits > 0 && packedBits < offsetBits) {
      const bitpackingWidth = offsetBits as 32 | 64;
      candidates.push({
        encoding: encodeProtoBytes(5, encodeProtoUint(1, BigInt(offsetBits))),
        bytes: encodePlanarDictionaryInlineBitpackingBuffer(valueBytes, bitpackingWidth, packedBits),
      });
      candidates.push({
        encoding: encodeProtoBytes(4, concatBytes([
          encodeProtoUint(1, BigInt(offsetBits)),
          encodeProtoBytes(3, encodeProtoBytes(1, encodeProtoUint(1, BigInt(packedBits)))),
        ])),
        bytes: encodePlanarChunkedOutOfLineBuffer(
          flatBytes,
          values.length,
          bitpackingWidth,
          packedBits,
        ),
      });
    }
    return candidates;
  };
  const makeOffsetCandidates = (entries: readonly Uint8Array[]) => {
    const itemOffsets = [0];
    for (const value of entries) itemOffsets.push(itemOffsets.at(-1)! + value.byteLength);
    const candidates = makeUnsignedBlockCandidates(itemOffsets, supportsGenericOffsets);
    if (supportsGenericOffsets && entries.length >= 2) {
      const deltas = entries.map((value) => value.byteLength);
      for (const deltaCandidate of makeUnsignedBlockCandidates(deltas, true)) {
        candidates.push({
          encoding: encodeProtoBytes(15, concatBytes([
            encodeProtoUint(1, BigInt(offsetBits)),
            encodeProtoUint(2, 0n),
            encodeProtoBytes(3, deltaCandidate.encoding),
          ])),
          bytes: deltaCandidate.bytes,
        });
      }
    }
    return candidates;
  };

  const makeDictionaryBuffer = (
    entries: readonly Uint8Array[],
    encodedOffsets: Uint8Array,
  ): Uint8Array | undefined => {
    let encodedBytes = 0;
    for (const value of entries) {
      encodedBytes += value.byteLength;
      if (!Number.isSafeInteger(encodedBytes) ||
        (offsetBits === 32 && encodedBytes > 0x7fff_ffff)) {
        return undefined;
      }
    }
    const headerBytes = offsetWidth * 2;
    const bytesStart = headerBytes + encodedOffsets.byteLength;
    const bufferLength = bytesStart + encodedBytes;
    if (!Number.isSafeInteger(bufferLength) || bufferLength > 0xffff_ffff ||
      (offsetBits === 32 && bytesStart > 0xffff_ffff)) {
      return undefined;
    }
    const buffer = new Uint8Array(bufferLength);
    const view = new DataView(buffer.buffer);
    if (offsetBits === 32) {
      view.setUint32(0, offsetBits, true);
      view.setUint32(offsetWidth, bytesStart, true);
    } else {
      view.setBigUint64(0, BigInt(offsetBits), true);
      view.setBigUint64(offsetWidth, BigInt(bytesStart), true);
    }
    buffer.set(encodedOffsets, headerBytes);
    let valueBufferOffset = bytesStart;
    for (let item = 0; item < entries.length; item += 1) {
      const value = entries[item]!;
      buffer.set(value, valueBufferOffset);
      valueBufferOffset += value.byteLength;
    }
    return buffer;
  };

  const writeIndex = (view: DataView, offset: number, index: number): void => {
    view.setUint32(offset, indices[index]!, true);
  };
  let indexPage = encodeMiniBlockPage(values, 'uint32', version, undefined, undefined, writeIndex);
  const packedBits = dictionaryValues.length <= 1 ? 0 : Math.ceil(Math.log2(dictionaryValues.length));
  if (values.length >= 1024 && packedBits < 32) {
    const indexValues = Uint32Array.from(indices);
    const packed = encodeMiniBlockPage(values, 'uint32', version, undefined, undefined, writeIndex, {
      encoding: encodeProtoBytes(5, encodeProtoUint(1, 32n)),
      maxItemsPerChunk: 1024,
      encodeChunk: (start, count) => encodeMiniBlockInlineBitpackedIndices(indexValues, start, count, packedBits),
    });
    if (encodedMiniBlockPageSize(packed, values.length) < encodedMiniBlockPageSize(indexPage, values.length)) {
      indexPage = packed;
    }
  }
  const makePage = (valueEncoding: Uint8Array, valuesBuffer: Uint8Array) => {
    const layout = readProtoFields(indexPage.encoding)[0]!;
    if (layout.wireType !== 2 || layout.bytes === undefined) {
      throw new LanceError('INTERNAL_ERROR', 'Mini-block index page has no descriptor');
    }
    const fields: Uint8Array[] = [];
    for (const field of readProtoFields(layout.bytes)) {
      fields.push(field.encoded);
      if (field.number === 3) {
        fields.push(encodeProtoBytes(4, valueEncoding), encodeProtoUint(5, BigInt(dictionaryValues.length)));
      }
    }
    return { encoding: encodeProtoBytes(1, concatBytes(fields)), buffers: [...indexPage.buffers, valuesBuffer] };
  };

  const candidates: { readonly encoding: Uint8Array; readonly buffers: readonly Uint8Array[] }[] = [];
  const dictionaryCompression = version.major === 2 && version.minor >= 1 && version.minor <= 2
    ? planarDictionaryValuesCompressionSettings(field)
    : undefined;
  const dictionaryEncoder = dictionaryCompression === undefined || compressionEncoders === undefined
    ? undefined
    : dictionaryCompression.scheme === 'lz4'
      ? compressionEncoders.lz4
      : compressionEncoders.zstd;
  // Dictionary items are decoded as blocks, where FSST is unavailable in Lance 2.1 and 2.2.
  const addDictionaryCandidates = (entries: readonly Uint8Array[]): void => {
    for (const offsetCandidate of makeOffsetCandidates(entries)) {
      const dictionaryBuffer = makeDictionaryBuffer(entries, offsetCandidate.bytes);
      if (dictionaryBuffer === undefined) continue;
      const variableDictionary = encodeProtoBytes(2, encodeProtoBytes(1, offsetCandidate.encoding));
      const dictionaryEncoding = variableDictionary;
      candidates.push(makePage(dictionaryEncoding, dictionaryBuffer));
      if (dictionaryEncoder !== undefined && dictionaryBuffer.byteLength > 0) {
        candidates.push(makePage(
          planarGeneralCompressionEncoding(dictionaryCompression!.scheme, dictionaryEncoding),
          compressLanceBuffer(
            compressionEncoders,
            dictionaryCompression!.scheme,
            dictionaryBuffer,
            dictionaryCompression!.level,
          ),
        ));
      }
    }
  };
  addDictionaryCandidates(dictionaryValues);
  const best = candidates.reduce<typeof candidates[number] | undefined>((selected, candidate) =>
    selected === undefined || encodedMiniBlockPageSize(candidate, values.length) <
      encodedMiniBlockPageSize(selected, values.length)
      ? candidate
      : selected, undefined);
  const rawPage = encodeVariableMiniBlockPage(values, logicalType, version);
  return best !== undefined &&
    encodedMiniBlockPageSize(best, values.length) <=
      encodedMiniBlockPageSize(rawPage, values.length) * settings.sizeRatio
    ? best
    : undefined;
}

function fullZipRowIndexWidth(dataLength: number): 1 | 2 | 4 | 8 {
  if (dataLength <= 0xff) return 1;
  if (dataLength <= 0xffff) return 2;
  if (dataLength <= 0xffff_ffff) return 4;
  return 8;
}

function needsWideFixedBinaryFullZip(logicalType: string): boolean {
  return logicalType.startsWith('fixed_size_binary:') &&
    primitiveByteWidth(logicalType) >= MAX_MINI_BLOCK_BYTES / 2 - 16;
}

function makeFixedBinaryFullZipPage(
  values: readonly (Uint8Array | null)[],
  byteWidth: number,
  definitionLevels?: readonly number[],
  structuralLayers?: readonly number[],
): ReturnType<typeof makeConstantPage> {
  const definitions = definitionLevels ?? values.map((value) => value === null ? 1 : 0);
  const layers = structuralLayers ?? [definitions.some((level) => level > 0) ? 3 : 1];
  if (definitions.length !== values.length || layers.some((layer) => layer !== 1 && layer !== 3)) {
    throw new LanceError('INTERNAL_ERROR', 'Fixed-size binary definitions do not match their values');
  }
  const maxDefinition = layers.filter((layer) => layer === 3).length;
  const definitionBits = maxDefinition === 0 ? 0 : Math.ceil(Math.log2(maxDefinition + 1));
  const controlBytes = definitionBits === 0 ? 0 : definitionBits <= 8 ? 1 : definitionBits <= 16 ? 2 : 4;
  const rowWidth = byteWidth + controlBytes;
  const bufferLength = rowWidth * values.length;
  if (!Number.isSafeInteger(bufferLength) || bufferLength > 0xffff_ffff || byteWidth * 8 > 0xffff_ffff) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'FullZip fixed-size binary page exceeds the stable format limit');
  }
  const data = new Uint8Array(bufferLength);
  const view = new DataView(data.buffer);
  for (let row = 0; row < values.length; row += 1) {
    const definition = definitions[row]!;
    if (!Number.isInteger(definition) || definition < 0 || definition > maxDefinition) {
      throw new LanceError('INTERNAL_ERROR', 'Fixed-size binary definition is outside its structural layers');
    }
    const offset = row * rowWidth;
    if (controlBytes === 1) view.setUint8(offset, definition);
    else if (controlBytes === 2) view.setUint16(offset, definition, true);
    else if (controlBytes === 4) view.setUint32(offset, definition, true);
    if (definition === 0) {
      const value = values[row];
      if (value === null || value === undefined || value.byteLength !== byteWidth) {
        throw new LanceError('INTERNAL_ERROR', 'FullZip fixed-size binary value does not match its width');
      }
      data.set(value, offset + controlBytes);
    }
  }
  const flat = encodeProtoBytes(1, encodeProtoUint(1, BigInt(byteWidth * 8)));
  const layout = concatBytes([
    ...(definitionBits === 0 ? [] : [encodeProtoUint(2, BigInt(definitionBits))]),
    encodeProtoUint(3, BigInt(byteWidth * 8)),
    encodeProtoUint(5, BigInt(values.length)),
    encodeProtoUint(6, BigInt(values.length)),
    encodeProtoBytes(7, flat),
    ...layers.map((layer) => encodeProtoUint(8, BigInt(layer))),
  ]);
  return { numRows: BigInt(values.length), priority: 0n, typeUrl: PAGE_LAYOUT_TYPE,
    encoding: encodeProtoBytes(3, layout), buffers: [data] };
}

function makeVariableFullZipPage(
  values: readonly (Uint8Array | null)[],
  logicalType: string,
  definitionLevels?: readonly number[],
  structuralLayers?: readonly number[],
  fsst?: FsstEncoder,
): ReturnType<typeof makeConstantPage> {
  if (values.length > 0xffff_ffff) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'FullZip page row count exceeds the stable format limit');
  }
  const offsetBits = variableOffsetBits(logicalType);
  const prefixBytes = offsetBits / 8;
  const hasDefinition = definitionLevels === undefined
    ? values.some((value) => value === null)
    : definitionLevels.some((level) => level > 0);
  if (definitionLevels !== undefined && definitionLevels.length !== values.length) {
    throw new LanceError('INTERNAL_ERROR', 'FullZip definition count does not match its values');
  }
  const storedValues = fsst === undefined
    ? values
    : values.map((value) => value === null ? null : fsst.encode(value));
  const rowDefinitions = definitionLevels ?? values.map((value) => value === null ? 1 : 0);
  const maxDefinition = rowDefinitions.reduce((maximum, level) => Math.max(maximum, level), 0);
  const definitionBits = maxDefinition === 0 ? 0 : Math.ceil(Math.log2(maxDefinition + 1));
  const controlWordBytes = definitionBits === 0 ? 0 : definitionBits <= 8 ? 1 : definitionBits <= 16 ? 2 : 4;
  let dataLength = 0;
  for (let row = 0; row < values.length; row += 1) {
    const value = storedValues[row]!;
    const definition = rowDefinitions[row]!;
    if (!Number.isInteger(definition) || definition < 0 || definition > 0xffff) {
      throw new LanceError('INTERNAL_ERROR', 'FullZip definition level is outside the supported range');
    }
    if (definition > 0) {
      dataLength += controlWordBytes;
    } else {
      if (value === null || value === undefined) {
        throw new LanceError('INTERNAL_ERROR', 'FullZip valid rows cannot have null values');
      }
      if (offsetBits === 32 && value.byteLength > 0xffff_ffff) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Variable-width value exceeds the 32-bit FullZip limit');
      }
      dataLength += controlWordBytes + prefixBytes + value.byteLength;
    }
    if (!Number.isSafeInteger(dataLength) || dataLength > 0xffff_ffff) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'FullZip variable-width page exceeds the stable file size limit');
    }
  }

  const data = new Uint8Array(dataLength);
  const dataView = new DataView(data.buffer);
  const rowOffsets: number[] = [0];
  let dataOffset = 0;
  for (let row = 0; row < values.length; row += 1) {
    const value = storedValues[row]!;
    const definition = rowDefinitions[row]!;
    if (controlWordBytes === 1) dataView.setUint8(dataOffset, definition);
    else if (controlWordBytes === 2) dataView.setUint16(dataOffset, definition, true);
    else if (controlWordBytes === 4) dataView.setUint32(dataOffset, definition, true);
    dataOffset += controlWordBytes;
    if (definition === 0) {
      if (value === null || value === undefined) {
        throw new LanceError('INTERNAL_ERROR', 'FullZip valid rows cannot have null values');
      }
      if (offsetBits === 32) dataView.setUint32(dataOffset, value.byteLength, true);
      else dataView.setBigUint64(dataOffset, BigInt(value.byteLength), true);
      dataOffset += prefixBytes;
      data.set(value, dataOffset);
      dataOffset += value.byteLength;
    }
    rowOffsets.push(dataOffset);
  }

  const rowIndexWidth = fullZipRowIndexWidth(dataLength);
  const rowIndexLength = rowOffsets.length * rowIndexWidth;
  if (!Number.isSafeInteger(rowIndexLength) || rowIndexLength > 0xffff_ffff) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'FullZip row index exceeds the stable file size limit');
  }
  const rowIndex = new Uint8Array(rowIndexLength);
  const rowIndexView = new DataView(rowIndex.buffer);
  for (let index = 0; index < rowOffsets.length; index += 1) {
    const offset = rowOffsets[index]!;
    const byteOffset = index * rowIndexWidth;
    if (rowIndexWidth === 1) rowIndexView.setUint8(byteOffset, offset);
    else if (rowIndexWidth === 2) rowIndexView.setUint16(byteOffset, offset, true);
    else if (rowIndexWidth === 4) rowIndexView.setUint32(byteOffset, offset, true);
    else rowIndexView.setBigUint64(byteOffset, BigInt(offset), true);
  }

  const offsetFlat = encodeProtoUint(1, BigInt(offsetBits));
  const variable = encodeProtoBytes(1, encodeProtoBytes(1, offsetFlat));
  const valueCompression = fsst === undefined
    ? encodeProtoBytes(2, variable)
    : fsstCompressiveEncoding(fsst, encodeProtoBytes(2, variable));
  const fullZip = concatBytes([
    ...(definitionBits > 0 ? [encodeProtoUint(2, BigInt(definitionBits))] : []),
    encodeProtoUint(4, BigInt(offsetBits)),
    encodeProtoUint(5, BigInt(values.length)),
    encodeProtoUint(6, BigInt(values.length)),
    encodeProtoBytes(7, valueCompression),
    ...(structuralLayers === undefined
      ? hasDefinition ? [encodeProtoUint(8, 3n)] : []
      : structuralLayers.map((layer) => encodeProtoUint(8, BigInt(layer)))),
  ]);
  return {
    numRows: BigInt(values.length),
    priority: 0n,
    typeUrl: PAGE_LAYOUT_TYPE,
    encoding: encodeProtoBytes(3, fullZip),
    buffers: [data, rowIndex],
  };
}

interface ListMiniBlockEvent {
  readonly repetition: number;
  readonly definition: number;
}

function makeNullRepeatedPage(
  layers: readonly number[],
  events: readonly ListMiniBlockEvent[],
  numRows: bigint,
  version: LanceFileVersion,
): ReturnType<typeof makeConstantPage> {
  const repetitions = new Uint8Array(events.length * 2);
  const definitions = new Uint8Array(events.length * 2);
  const repetitionView = new DataView(repetitions.buffer);
  const definitionView = new DataView(definitions.buffer);
  for (let index = 0; index < events.length; index += 1) {
    const event = events[index]!;
    if (event.repetition > 0xffff || event.definition > 0xffff) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Null List levels exceed the stable format limit');
    }
    repetitionView.setUint16(index * 2, event.repetition, true);
    definitionView.setUint16(index * 2, event.definition, true);
  }
  const levelEncoding = encodeProtoBytes(1, encodeProtoUint(1, 16n));
  const constant = concatBytes([
    ...layers.map((layer) => encodeProtoUint(5, BigInt(layer))),
    ...(version.minor >= 2 ? [
      encodeProtoBytes(7, levelEncoding), encodeProtoBytes(8, levelEncoding),
      encodeProtoUint(9, BigInt(events.length)), encodeProtoUint(10, BigInt(events.length)),
    ] : []),
  ]);
  return { numRows, priority: 0n, typeUrl: PAGE_LAYOUT_TYPE,
    encoding: encodeProtoBytes(2, constant), buffers: [repetitions, definitions] };
}

function encodeListValueBuffer(
  values: readonly (LancePrimitiveValue | null)[],
  logicalType: string,
  fsst?: FsstEncoder,
): { readonly bytes: Uint8Array; readonly encoding: Uint8Array } {
  if (isNullType(logicalType)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'List children with the null logical type are not supported');
  }
  if (isVariableWidthType(logicalType)) {
    const offsetBits = variableOffsetBits(logicalType);
    const offsetWidth = offsetBits / 8;
    const tableLength = (values.length + 1) * offsetWidth;
    let payloadLength = 0;
    const encoded = values.map((value) => value === null ? null : encodeVariableScalar(value, logicalType));
    const storedValues = fsst === undefined
      ? encoded
      : encoded.map((value) => value === null ? null : fsst.encode(value));
    for (const value of storedValues) {
      if (value !== null) payloadLength += value.byteLength;
      if (!Number.isSafeInteger(payloadLength)) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Variable-width list values are too large');
      }
    }
    const valueLength = alignEight(tableLength + payloadLength);
    const bytes = new Uint8Array(valueLength);
    const view = new DataView(bytes.buffer);
    let offset = tableLength;
    const writeOffset = (index: number): void => {
      if (offsetBits === 32) {
        if (offset > 0x7fff_ffff) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'List values exceed the 32-bit offset range');
        }
        view.setInt32(index * offsetWidth, offset, true);
      } else {
        view.setBigInt64(index * offsetWidth, BigInt(offset), true);
      }
    };
    writeOffset(0);
    for (let index = 0; index < encoded.length; index += 1) {
      const value = storedValues[index];
      if (value !== null) {
        bytes.set(value!, offset);
        offset += value!.byteLength;
      }
      writeOffset(index + 1);
    }
    const flat = encodeProtoUint(1, BigInt(offsetBits));
    const variable = encodeProtoBytes(1, encodeProtoBytes(1, flat));
    const encoding = fsst === undefined
      ? encodeProtoBytes(2, variable)
      : fsstCompressiveEncoding(fsst, encodeProtoBytes(2, variable));
    return { bytes, encoding };
  }

  const bitWidth = primitiveBitWidth(logicalType);
  const byteLength = bitWidth === 1 ? Math.ceil(values.length / 8) : values.length * (bitWidth / 8);
  const bytes = new Uint8Array(byteLength);
  if (bitWidth === 1) {
    for (let index = 0; index < values.length; index += 1) {
      const value = values[index]!;
      if (value !== null && encodeScalar(value, logicalType)[0] === 1) {
        bytes[Math.floor(index / 8)]! |= 1 << (index % 8);
      }
    }
  } else {
    const width = bitWidth / 8;
    for (let index = 0; index < values.length; index += 1) {
      const value = values[index]!;
      if (value !== null) bytes.set(encodeScalar(value, logicalType), index * width);
    }
  }
  const flat = encodeProtoUint(1, BigInt(bitWidth));
  return { bytes, encoding: encodeProtoBytes(1, flat) };
}

function makeListMiniBlockPage(
  value: LancePrimitiveColumnValue,
  listFields: readonly LanceFieldDescriptor[],
  childField: LanceFieldDescriptor,
  version: LanceFileVersion,
  options: {
    readonly mapEntriesStruct?: boolean;
    readonly rows?: readonly LancePrimitiveColumnValue[];
    readonly structFields?: readonly LanceFieldDescriptor[];
    readonly structValidityLayers?: readonly (readonly (boolean | undefined)[])[];
    readonly outerStructFields?: readonly LanceFieldDescriptor[];
    readonly outerStructValidity?: readonly (boolean | undefined)[];
    readonly fsst?: FsstEncoder;
  } = {},
): {
  readonly numRows: bigint;
  readonly priority: bigint;
  readonly typeUrl: string;
  readonly encoding: Uint8Array;
  readonly buffers: readonly Uint8Array[];
} {
  const depth = listFields.length;
  if (depth === 0 || depth > MAX_NESTED_REPEATED_FIELD_DEPTH) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Stable list writing exceeds the supported nesting depth');
  }
  const rows = options.rows ?? [value];
  if (rows.length === 0 || (rows.length > 1 && options.outerStructFields?.length)) {
    throw new LanceError('INTERNAL_ERROR', 'List page rows do not match their Struct context');
  }
  const structFields = options.structFields ?? [];
  const fixedSizeListDimensions: number[] = [];
  let fixedSizeListItemType = childField.logicalType;
  while (fixedSizeListType(fixedSizeListItemType) !== undefined) {
    const layer = fixedSizeListType(fixedSizeListItemType)!;
    fixedSizeListDimensions.push(layer.dimension);
    fixedSizeListItemType = layer.itemType;
  }
  const hasFixedSizeListValues = fixedSizeListDimensions.length > 0;
  if (hasFixedSizeListValues && isVariableWidthType(fixedSizeListItemType)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Stable FixedSizeList List leaves require fixed-width primitive items');
  }
  if (hasFixedSizeListValues && fixedSizeListItemType !== 'bool' &&
      !isNullType(fixedSizeListItemType)) primitiveByteWidth(fixedSizeListItemType);
  const structValidityLayers = options.structValidityLayers;
  const outerStructFields = options.outerStructFields ?? [];
  const outerStructValidity = options.outerStructValidity ?? outerStructFields.map(() => true);
  if (outerStructFields.some((field) => field.kind !== 'parent' || field.logicalType !== 'struct') ||
      outerStructValidity.length !== outerStructFields.length) {
    throw new LanceError('INTERNAL_ERROR', 'Outer Struct page inputs do not match their schema path');
  }
  if (outerStructFields.some((field, index) =>
    outerStructValidity[index] === false && !field.nullable)) {
    throw new LanceError('INVALID_ARGUMENT', 'A non-nullable outer Struct contains a null value');
  }
  const outerStructHidden = outerStructValidity.some((validity) => validity === false);
  if (structFields.length > 0) {
    if (structValidityLayers === undefined || structValidityLayers.length !== structFields.length + 1) {
      throw new LanceError('INTERNAL_ERROR', 'Struct List page inputs do not match their schema path');
    }
  }
  const listStates = listFields.map(() => ({ hasNull: false, hasEmpty: false }));
  let hasChildNull = false;
  let inspectedStructItems = 0;
  const inspectList = (listValue: unknown, listIndex: number): void => {
    const listField = listFields[listIndex]!;
    if (listValue === null) {
      if (!listField.nullable) {
        throw new LanceError('INVALID_ARGUMENT', `List field ${listField.id} is not nullable`);
      }
      listStates[listIndex]!.hasNull = true;
      return;
    }
    if (!Array.isArray(listValue)) {
      throw new LanceError('INVALID_ARGUMENT', `List field ${listField.id} values must be arrays or null`);
    }
    if (listValue.length === 0) {
      listStates[listIndex]!.hasEmpty = true;
      return;
    }
    for (let itemIndex = 0; itemIndex < listValue.length; itemIndex += 1) {
      const item = listValue[itemIndex];
      if (listIndex + 1 < depth) {
        inspectList(item, listIndex + 1);
      } else if (item === null) {
        const validityIndex = inspectedStructItems++;
        const structValidity = structValidityLayers?.map((layer) => layer[validityIndex]);
        const hiddenByStruct = structValidity?.slice(1).some((validity) => validity === false) ?? false;
        if (!hiddenByStruct) {
          if (!childField.nullable) {
            throw new LanceError('INVALID_ARGUMENT', `List child field ${childField.id} is not nullable`);
          }
          hasChildNull = true;
        }
      } else if (isNullType(childField.logicalType)) {
        throw new LanceError('INVALID_ARGUMENT', `Null List child ${childField.id} can contain only null values`);
      } else if (!hasFixedSizeListValues && (Array.isArray(item) || isStructRecord(item))) {
        throw new LanceError('INVALID_ARGUMENT', `List child field ${childField.id} must contain primitive values`);
      } else if (structFields.length > 0) {
        inspectedStructItems += 1;
      }
    }
  };
  if (!outerStructHidden) for (const row of rows) inspectList(row, 0);
  if (structFields.length > 0 && structValidityLayers!.some((layer) => layer.length !== inspectedStructItems)) {
    throw new LanceError('INTERNAL_ERROR', 'Struct List validity layers do not match their primitive items');
  }
  const childLayer: 1 | 3 = hasChildNull || isNullType(childField.logicalType) ? 3 : 1;
  const structLayers = structFields.map((field, index): 1 | 3 => {
    const hasNull = structValidityLayers![index + 1]!.some((validity) => validity === false);
    if (hasNull && !field.nullable) {
      throw new LanceError('INVALID_ARGUMENT', `Struct field ${field.id} is not nullable`);
    }
    return hasNull ? 3 : 1;
  });
  const outerStructLayers = outerStructFields.map((field, index): 1 | 3 => {
    const hasNull = outerStructValidity[index] === false;
    if (hasNull && !field.nullable) {
      throw new LanceError('INVALID_ARGUMENT', `Struct field ${field.id} is not nullable`);
    }
    return hasNull ? 3 : 1;
  });
  const listLayers = listFields.map((field, index): 2 | 4 | 5 | 6 => {
    const state = listStates[index]!;
    if (state.hasNull && !field.nullable) {
      throw new LanceError('INVALID_ARGUMENT', `List field ${field.id} is not nullable`);
    }
    if (state.hasNull && state.hasEmpty) return 6;
    if (state.hasNull) return 4;
    if (state.hasEmpty) return 5;
    return 2;
  });
  const nestedListLayers: bigint[] = [];
  for (let listIndex = depth - 1; listIndex >= 0; listIndex -= 1) {
    if (listFields[listIndex]!.logicalType === 'map') nestedListLayers.push(1n);
    nestedListLayers.push(BigInt(listLayers[listIndex]!));
  }
  if (options.mapEntriesStruct && !listFields.some((field) => field.logicalType === 'map')) {
    throw new LanceError('INTERNAL_ERROR', 'Map entry Struct layers require a Map field in the repeated path');
  }
  const nullDefinitions = new Array<number | undefined>(depth);
  const emptyDefinitions = new Array<number | undefined>(depth);
  let childMaxDefinitionLevel = childLayer === 3 ? 1 : 0;
  childMaxDefinitionLevel += structLayers.filter((layer) => layer === 3).length;
  for (let listIndex = depth - 1; listIndex >= 0; listIndex -= 1) {
    const listLayer = listLayers[listIndex]!;
    if (listLayer === 4) nullDefinitions[listIndex] = childMaxDefinitionLevel + 1;
    else if (listLayer === 5) emptyDefinitions[listIndex] = childMaxDefinitionLevel + 1;
    else if (listLayer === 6) {
      nullDefinitions[listIndex] = childMaxDefinitionLevel + 1;
      emptyDefinitions[listIndex] = childMaxDefinitionLevel + 2;
    }
    childMaxDefinitionLevel += listLayer === 6 ? 2 : (listLayer === 4 || listLayer === 5 ? 1 : 0);
  }
  const events: ListMiniBlockEvent[] = [];
  const encodedValues: LancePrimitiveColumnValue[] = [];
  if (outerStructHidden) {
    let definition = childMaxDefinitionLevel;
    let foundNullAncestor = false;
    for (let index = 0; index < outerStructLayers.length; index += 1) {
      if (outerStructLayers[index] === 3) definition += 1;
      if (outerStructValidity[index] === false) {
        foundNullAncestor = true;
        break;
      }
    }
    if (!foundNullAncestor) {
      throw new LanceError('INTERNAL_ERROR', 'Missing outer Struct value has no definition level');
    }
    events.push({ repetition: depth, definition });
  }
  let emittedStructItems = 0;
  const emitList = (listValue: unknown, listIndex: number, startRepetition: number): void => {
    if (listValue === null) {
      const definition = nullDefinitions[listIndex];
      if (definition === undefined) {
        throw new LanceError('INTERNAL_ERROR', 'Null list value has no definition level');
      }
      events.push({ repetition: startRepetition, definition });
      return;
    }
    const list = listValue as readonly unknown[];
    if (list.length === 0) {
      const definition = emptyDefinitions[listIndex];
      if (definition === undefined) {
        throw new LanceError('INTERNAL_ERROR', 'Empty list value has no definition level');
      }
      events.push({ repetition: startRepetition, definition });
      return;
    }
    for (let itemIndex = 0; itemIndex < list.length; itemIndex += 1) {
      const item = list[itemIndex];
      if (listIndex + 1 < depth) {
        const childRepetition = itemIndex === 0 ? startRepetition : depth - listIndex - 1;
        emitList(item, listIndex + 1, childRepetition);
      } else {
        const primitive = item as LancePrimitiveColumnValue;
        const validityIndex = emittedStructItems++;
        let definition = primitive === null ? 1 : 0;
        if (structFields.length > 0) {
          const validityLayers = structValidityLayers!;
          definition = listStructDefinitionLevel(
            childLayer, structLayers, validityLayers, validityIndex, validityLayers[0]![validityIndex],
          );
          if (primitive === null && definition === 0) {
            throw new LanceError('INTERNAL_ERROR', 'Null Struct leaf has no nullable leaf layer');
          }
        }
        events.push({
          repetition: itemIndex === 0 ? startRepetition : 0,
          definition,
        });
        encodedValues.push(primitive);
      }
    }
  };
  if (!outerStructHidden) for (const row of rows) emitList(row, 0, depth);
  if (isNullType(childField.logicalType)) {
    return makeNullRepeatedPage(
      [childLayer, ...structLayers, ...nestedListLayers.map(Number), ...outerStructLayers], events, BigInt(rows.length), version,
    );
  }
  if (rows.length > 1 && events.length > 0x7fff) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'List batch exceeds the stable mini-block level limit');
  }
  const canUsePrimitiveFullZip = !hasFixedSizeListValues && !isNullType(childField.logicalType) &&
    structFields.length === 0 && outerStructFields.length === 0 && !options.mapEntriesStruct &&
    listFields.every((field) => field.logicalType === 'list' || field.logicalType === 'large_list');
  if (canUsePrimitiveFullZip) {
    const exceedsItemLimit = events.length > 0x7fff;
    const exceedsSmallChunk = version.minor < 2 && encodedValues.reduce<number>((size, item) => {
      if (item === null) return size;
      const primitive = item as LancePrimitiveValue;
      return size + (isVariableWidthType(childField.logicalType)
        ? encodeVariableScalar(primitive, childField.logicalType).byteLength
        : primitiveByteWidth(childField.logicalType));
    }, events.length * 4 + 16) > MAX_MINI_BLOCK_BYTES;
    if (exceedsItemLimit || exceedsSmallChunk) {
      if (rows.length > 1) throw new LanceError('UNSUPPORTED_FEATURE', 'List batch exceeds the stable mini-block size');
      return makeNestedPrimitiveFullZipPage(value, { field: childField, containers: listFields }, version);
    }
  }
  if (events.length > 0x7fff) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'A list row has too many items for one stable mini-block');
  }

  const fixedSizeListInputValues = hasFixedSizeListValues
    ? encodedValues.map((value, index) => value === null &&
      (structValidityLayers?.slice(1).some((layer) => layer[index] === false) ?? false)
      ? stableFixedSizeListPlaceholderValue(fixedSizeListDimensions, fixedSizeListItemType)
      : value)
    : encodedValues;
  const fixedSizeListData = hasFixedSizeListValues
    ? normalizeStableFixedSizeListValues(
      fixedSizeListInputValues,
      childField,
      fixedSizeListDimensions,
      fixedSizeListItemType,
    )
    : undefined;
  if (fixedSizeListData !== undefined && isNullType(fixedSizeListData.itemType)) {
    return makeNullFixedSizeListFullZipPage(
      fixedSizeListData,
      [childLayer, ...structLayers, ...nestedListLayers.map(Number), ...outerStructLayers],
      events,
      1n,
      true,
    );
  }
  const primitiveValueBuffer = fixedSizeListData === undefined
    ? encodeListValueBuffer(
      encodedValues as readonly (LancePrimitiveValue | null)[],
      childField.logicalType,
      options.fsst,
    )
    : undefined;
  const baseValueBuffers = fixedSizeListData === undefined
    ? [primitiveValueBuffer!.bytes]
    : encodeStableFixedSizeListValueBuffers(fixedSizeListData, 0, fixedSizeListData.rowCount);
  const allFixedSizeListItemsNull = fixedSizeListData !== undefined &&
    isNullType(fixedSizeListData.itemType) &&
    fixedSizeListData.values.length > 0 && fixedSizeListData.values.every((item) => item === null);
  const baseValueEncoding = fixedSizeListData === undefined
    ? primitiveValueBuffer!.encoding
    : stableFixedSizeListCompression(
      fixedSizeListData.dimensions,
      fixedSizeListData.hasValidityByLayer,
      allFixedSizeListItemsNull
        ? encodeProtoBytes(3, new Uint8Array(0))
        : encodeProtoBytes(1, encodeProtoUint(1, BigInt(primitiveBitWidth(fixedSizeListData.itemType)))),
    );
  const definitionBytes = events.some((event) => event.definition !== 0)
    ? new Uint8Array(events.length * 2)
    : undefined;
  const repetitionBytes = new Uint8Array(events.length * 2);
  const repetitionView = new DataView(repetitionBytes.buffer);
  const definitionView = definitionBytes === undefined ? undefined : new DataView(definitionBytes.buffer);
  for (let index = 0; index < events.length; index += 1) {
    repetitionView.setUint16(index * 2, events[index]!.repetition, true);
    definitionView?.setUint16(index * 2, events[index]!.definition, true);
  }

  if (repetitionBytes.byteLength > 0xffff || (definitionBytes?.byteLength ?? 0) > 0xffff || events.length > 0xffff) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'A list row exceeds the stable mini-block level size limit');
  }
  const buildPage = (
    candidateBuffers: readonly Uint8Array[],
    candidateEncoding: Uint8Array,
  ): ReturnType<typeof makeConstantPage> => {
    let valueSizeWidth = 2;
    const positions = (): {
      readonly repetitionStart: number;
      readonly definitionStart: number;
      readonly valueStarts: readonly number[];
      readonly chunkLength: number;
    } => {
      const headerSize = 2 + 2 + (definitionBytes === undefined ? 0 : 2) + candidateBuffers.length * valueSizeWidth;
      const repetitionStart = alignEight(headerSize);
      const definitionStart = definitionBytes === undefined
        ? 0
        : alignEight(repetitionStart + repetitionBytes.byteLength);
      let valueOffset = alignEight(
        definitionBytes === undefined
          ? repetitionStart + repetitionBytes.byteLength
          : definitionStart + definitionBytes.byteLength,
      );
      const valueStarts: number[] = [];
      for (const buffer of candidateBuffers) {
        valueStarts.push(valueOffset);
        valueOffset = alignEight(valueOffset + buffer.byteLength);
      }
      return {
        repetitionStart,
        definitionStart,
        valueStarts,
        chunkLength: valueOffset,
      };
    };
    let chunkLayout = positions();
    const hasLargeChunk = version.minor >= 2 ||
      chunkLayout.chunkLength > MAX_MINI_BLOCK_BYTES || candidateBuffers.some((buffer) => buffer.byteLength > 0xffff);
    if (hasLargeChunk) {
      if (version.minor < 2) {
        throw new LanceError('UNSUPPORTED_VERSION', 'Large list mini-blocks require Lance file version 2.2');
      }
      valueSizeWidth = 4;
      chunkLayout = positions();
    }
    if (chunkLayout.chunkLength > 0x8000_0000 || candidateBuffers.some((buffer) => buffer.byteLength > 0xffff_ffff)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'List mini-block chunk exceeds the stable 2.2 chunk size limit');
    }
    const { repetitionStart, definitionStart, valueStarts, chunkLength } = chunkLayout;
    if (repetitionBytes.byteLength > 0xffff || (definitionBytes?.byteLength ?? 0) > 0xffff ||
        (!hasLargeChunk && candidateBuffers.some((buffer) => buffer.byteLength > 0xffff)) || events.length > 0xffff) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'A list row exceeds the stable mini-block level or value size limit');
    }
    const chunk = new Uint8Array(chunkLength);
    const chunkView = new DataView(chunk.buffer);
    chunkView.setUint16(0, events.length, true);
    chunkView.setUint16(2, repetitionBytes.byteLength, true);
    let sizeOffset = 4;
    if (definitionBytes !== undefined) {
      chunkView.setUint16(sizeOffset, definitionBytes.byteLength, true);
      sizeOffset += 2;
    }
    for (const buffer of candidateBuffers) {
      if (hasLargeChunk) chunkView.setUint32(sizeOffset, buffer.byteLength, true);
      else chunkView.setUint16(sizeOffset, buffer.byteLength, true);
      sizeOffset += valueSizeWidth;
    }
    chunk.set(repetitionBytes, repetitionStart);
    if (definitionBytes !== undefined) chunk.set(definitionBytes, definitionStart);
    for (let index = 0; index < candidateBuffers.length; index += 1) {
      chunk.set(candidateBuffers[index]!, valueStarts[index]!);
    }

    const metadata = new Uint8Array(hasLargeChunk ? 4 : 2);
    const metadataView = new DataView(metadata.buffer);
    const sizeWord = ((chunkLength / 8) - 1) * 16;
    if (hasLargeChunk) metadataView.setUint32(0, sizeWord, true);
    else metadataView.setUint16(0, sizeWord, true);
    const repetitionEncoding = encodeProtoBytes(1, encodeProtoUint(1, 16n));
    const definitionEncoding = encodeProtoBytes(1, encodeProtoUint(1, 16n));
    const miniBlock = concatBytes([
      encodeProtoBytes(1, repetitionEncoding),
      ...(definitionBytes === undefined ? [] : [encodeProtoBytes(2, definitionEncoding)]),
      encodeProtoBytes(3, candidateEncoding),
      encodeProtoUint(6, BigInt(childLayer)),
      ...structLayers.map((layer) => encodeProtoUint(6, BigInt(layer))),
      ...nestedListLayers.map((layer) => encodeProtoUint(6, layer)),
      ...outerStructLayers.map((layer) => encodeProtoUint(6, BigInt(layer))),
      encodeProtoUint(7, BigInt(candidateBuffers.length)),
      encodeProtoUint(8, 1n),
      encodeProtoUint(9, BigInt(encodedValues.length)),
      ...(hasLargeChunk ? [encodeProtoUint(10, 1n)] : []),
    ]);
    const repetitionIndex = new Uint8Array(16);
    const repetitionIndexView = new DataView(repetitionIndex.buffer);
    repetitionIndexView.setBigUint64(0, BigInt(rows.length), true);
    repetitionIndexView.setBigUint64(8, 0n, true);

    return {
      numRows: BigInt(rows.length),
      priority: 0n,
      typeUrl: PAGE_LAYOUT_TYPE,
      encoding: encodeProtoBytes(1, miniBlock),
      buffers: [metadata, chunk, repetitionIndex],
    };
  };
  const pageCandidates: { readonly kind: 'plain' | 'rle' | 'bss'; readonly page: ReturnType<typeof makeConstantPage> }[] = [
    { kind: 'plain', page: buildPage(baseValueBuffers, baseValueEncoding) },
  ];
  const addCandidate = (
    kind: 'rle' | 'bss',
    candidateBuffers: readonly Uint8Array[],
    candidateEncoding: Uint8Array,
  ): void => {
    try {
      pageCandidates.push({ kind, page: buildPage(candidateBuffers, candidateEncoding) });
    } catch (error) {
      if (error instanceof LanceError &&
          (error.lanceCode === 'UNSUPPORTED_FEATURE' || error.lanceCode === 'UNSUPPORTED_VERSION')) return;
      throw error;
    }
  };

  if (fixedSizeListData === undefined && !isVariableWidthType(childField.logicalType)) {
    const scalarValues = encodedValues as readonly LancePrimitiveValue[];
    for (const candidate of encodeMiniBlockRleValueBufferCandidates(primitiveValueBuffer!.bytes, childField.logicalType)) {
      addCandidate('rle', candidate.valueBuffers, candidate.valueEncoding);
    }
    const bssMode = planarByteStreamSplitMode(childField);
    const valueBits = primitiveBitWidth(childField.logicalType);
    if (bssMode === 'on' && valueBits !== 32 && valueBits !== 64) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Stable ByteStreamSplit writing requires 32- or 64-bit scalar values');
    }
    const width = valueBits / 8;
    const scalarBytes = bssMode === 'off' ? [] : scalarValues.map((item, index) =>
      item === null ? null : primitiveValueBuffer!.bytes.subarray(index * width, (index + 1) * width));
    if (bssMode !== 'off' &&
        planarByteStreamSplitShouldUse(childField, scalarBytes, valueBits) && scalarBytes.length > 0) {
      const valueWidth = valueBits / 8;
      const splitValues = new Uint8Array(primitiveValueBuffer!.bytes.byteLength);
      for (let byte = 0; byte < valueWidth; byte += 1) {
        for (let item = 0; item < scalarBytes.length; item += 1) {
          splitValues[byte * scalarBytes.length + item] = primitiveValueBuffer!.bytes[item * valueWidth + byte]!;
        }
      }
      addCandidate('bss', [splitValues], planarByteStreamSplit(valueBits));
    }
  }

  let selectedPage = pageCandidates[0]!;
  const bssMode = fixedSizeListData === undefined
    ? planarByteStreamSplitMode(childField)
    : 'off';
  if (bssMode === 'on' && encodedValues.length > 0) {
    const bssPage = pageCandidates.find((candidate) => candidate.kind === 'bss');
    if (bssPage === undefined) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'ByteStreamSplit cannot encode an empty list value page');
    }
    selectedPage = bssPage;
  } else {
    for (const candidate of pageCandidates.slice(1)) {
      if (encodedMiniBlockPageSize(candidate.page, 1) < encodedMiniBlockPageSize(selectedPage.page, 1)) {
        selectedPage = candidate;
      }
    }
  }
  const page = selectedPage.page;
  if (fixedSizeListData === undefined && options.fsst === undefined && isVariableWidthType(childField.logicalType)) {
    const fsstValues = encodedValues
      .filter((item): item is string | Uint8Array => item !== null)
      .map((item) => encodeVariableScalar(item, childField.logicalType));
    const fsst = createFsstEncoder(fsstValues);
    if (fsst !== undefined) {
      const compressed = makeListMiniBlockPage(value, listFields, childField, version, { ...options, fsst });
      if (encodedMiniBlockPageSize(compressed, 1) < encodedMiniBlockPageSize(page, 1)) return compressed;
    }
  }
  return page;
}

function makeListMiniBlockPages(
  values: readonly LancePrimitiveColumnValue[],
  listFields: readonly LanceFieldDescriptor[],
  childField: LanceFieldDescriptor,
  version: LanceFileVersion,
  options: {
    readonly mapEntriesStruct?: boolean;
    readonly structFields?: readonly LanceFieldDescriptor[];
    readonly structValidityLayersByRow?: readonly (readonly (readonly (boolean | undefined)[])[])[];
  } = {},
): ReturnType<typeof makeConstantPage>[] {
  const pages: ReturnType<typeof makeConstantPage>[] = [];
  const append = (start: number, end: number): void => {
    const rows = values.slice(start, end);
    const rowValidities = options.structValidityLayersByRow?.slice(start, end);
    const structValidityLayers = rowValidities === undefined ? undefined :
      Array.from({ length: (options.structFields?.length ?? 0) + 1 }, (_, layer) => {
        const combined: (boolean | undefined)[] = [];
        for (const row of rowValidities) appendValues(combined, row[layer] ?? []);
        return combined;
      });
    try {
      pages.push(makeListMiniBlockPage(rows[0]!, listFields, childField, version, {
        rows,
        ...(options.mapEntriesStruct === undefined ? {} : { mapEntriesStruct: options.mapEntriesStruct }),
        ...(options.structFields === undefined ? {} : { structFields: options.structFields }),
        ...(structValidityLayers === undefined ? {} : { structValidityLayers }),
      }));
    } catch (error) {
      const split = error instanceof LanceError && (
        (error.lanceCode === 'UNSUPPORTED_FEATURE' && error.message.startsWith('List batch exceeds')) ||
        (error.lanceCode === 'UNSUPPORTED_VERSION' && error.message.startsWith('Large list mini-blocks'))
      );
      if (!split || end - start === 1) throw error;
      const middle = start + Math.floor((end - start) / 2);
      append(start, middle);
      append(middle, end);
    }
  };
  const batchSize = version.minor >= 3 || fixedSizeListType(childField.logicalType) !== undefined ? 1 : 256;
  for (let start = 0; start < values.length; start += batchSize) append(start, Math.min(start + batchSize, values.length));
  return pages;
}

function makeListBlobFullZipPage(
  value: LancePrimitiveColumnValue,
  listFields: readonly LanceFieldDescriptor[],
  blobField: LanceFieldDescriptor,
  schemaFields: readonly LanceFieldDescriptor[],
  options: {
    readonly structFields?: readonly LanceFieldDescriptor[];
    readonly structValidityLayers?: readonly (readonly (boolean | undefined)[])[];
    readonly outerStructFields?: readonly LanceFieldDescriptor[];
    readonly outerStructValidity?: readonly (boolean | undefined)[];
  } = {},
): ReturnType<typeof makeConstantPage> {
  const depth = listFields.length;
  if (depth === 0 || depth > MAX_NESTED_REPEATED_FIELD_DEPTH) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Blob List writing exceeds the supported repeated-field depth');
  }
  const structFields = options.structFields ?? [];
  const structValidityLayers = options.structValidityLayers;
  const outerStructFields = options.outerStructFields ?? [];
  const outerStructValidity = options.outerStructValidity ?? outerStructFields.map(() => true);
  if (structFields.length > 0 &&
      (structValidityLayers === undefined || structValidityLayers.length !== structFields.length + 1)) {
    throw new LanceError('INTERNAL_ERROR', 'Blob List Struct inputs do not match their schema path');
  }
  if (outerStructFields.length !== outerStructValidity.length || outerStructFields.some((field, index) =>
    outerStructValidity[index] === false && !field.nullable)) {
    throw new LanceError('INVALID_ARGUMENT', 'Blob List outer Struct validity does not match its schema path');
  }
  const outerStructHidden = outerStructValidity.some((validity) => validity === false);
  const listStates = listFields.map(() => ({ hasNull: false, hasEmpty: false }));
  let inspectedItems = 0;
  let hasBlobNull = false;
  const inspect = (listValue: unknown, listIndex: number): void => {
    const listField = listFields[listIndex]!;
    if (listValue === null) {
      if (!listField.nullable) {
        throw new LanceError('INVALID_ARGUMENT', `List field ${listField.id} is not nullable`);
      }
      listStates[listIndex]!.hasNull = true;
      return;
    }
    if (!Array.isArray(listValue)) {
      throw new LanceError('INVALID_ARGUMENT', `List field ${listField.id} values must be arrays or null`);
    }
    if (listValue.length === 0) {
      listStates[listIndex]!.hasEmpty = true;
      return;
    }
    for (const item of listValue) {
      if (listIndex + 1 < depth) {
        inspect(item, listIndex + 1);
      } else {
        const validityIndex = inspectedItems++;
        const leafValidity = structValidityLayers?.[0]?.[validityIndex];
        const hiddenByStruct = structValidityLayers?.slice(1).some((layer) =>
          layer[validityIndex] === false) ?? false;
        if (item === null && !hiddenByStruct) {
          if (!blobField.nullable) {
            throw new LanceError('INVALID_ARGUMENT', `Blob field ${blobField.id} is not nullable`);
          }
          hasBlobNull = true;
        } else if (item !== null && !isStructRecord(item)) {
          throw new LanceError('INVALID_ARGUMENT', `Blob field ${blobField.id} values must be descriptor objects or null`);
        }
        if (leafValidity === false && !blobField.nullable) {
          throw new LanceError('INVALID_ARGUMENT', `Blob field ${blobField.id} is not nullable`);
        }
      }
    }
  };
  if (!outerStructHidden) inspect(value, 0);
  if (structFields.length > 0 && structValidityLayers!.some((layer) => layer.length !== inspectedItems)) {
    throw new LanceError('INTERNAL_ERROR', 'Blob List Struct validity does not match its items');
  }

  const childLayer: 1 | 3 = hasBlobNull ? 3 : 1;
  const structLayers = structFields.map((field, index): 1 | 3 => {
    const hasNull = structValidityLayers![index + 1]!.some((validity) => validity === false);
    if (hasNull && !field.nullable) {
      throw new LanceError('INVALID_ARGUMENT', `Struct field ${field.id} is not nullable`);
    }
    return hasNull ? 3 : 1;
  });
  const listLayers = listFields.map((field, index): 2 | 4 | 5 | 6 => {
    const state = listStates[index]!;
    if (state.hasNull && !field.nullable) {
      throw new LanceError('INVALID_ARGUMENT', `List field ${field.id} is not nullable`);
    }
    if (state.hasNull && state.hasEmpty) return 6;
    if (state.hasNull) return 4;
    if (state.hasEmpty) return 5;
    return 2;
  });
  const outerStructLayers = outerStructFields.map((_field, index): 1 | 3 => {
    const hasNull = outerStructValidity[index] === false;
    return hasNull ? 3 : 1;
  });
  const repeatedLayers: LanceRepDefLayer[] = [];
  for (let listIndex = depth - 1; listIndex >= 0; listIndex -= 1) {
    if (listFields[listIndex]!.logicalType === 'map') repeatedLayers.push(1);
    repeatedLayers.push(listLayers[listIndex]!);
  }
  const layers: LanceRepDefLayer[] = [
    childLayer,
    ...structLayers,
    ...repeatedLayers,
    ...outerStructLayers,
  ];
  const nullDefinitions = new Array<number | undefined>(depth);
  const emptyDefinitions = new Array<number | undefined>(depth);
  let childMaxDefinition = Number(childLayer === 3) +
    structLayers.reduce((total, layer) => total + Number(layer === 3), 0);
  for (let listIndex = depth - 1; listIndex >= 0; listIndex -= 1) {
    const layer = listLayers[listIndex]!;
    if (layer === 4) nullDefinitions[listIndex] = childMaxDefinition + 1;
    else if (layer === 5) emptyDefinitions[listIndex] = childMaxDefinition + 1;
    else if (layer === 6) {
      nullDefinitions[listIndex] = childMaxDefinition + 1;
      emptyDefinitions[listIndex] = childMaxDefinition + 2;
    }
    childMaxDefinition += layer === 6 ? 2 : (layer === 4 || layer === 5 ? 1 : 0);
  }

  const definitionWidth = (layer: LanceRepDefLayer): number => layer === 6 ? 2
    : layer === 3 || layer === 4 || layer === 5 ? 1 : 0;
  const maxVisibleDefinition = [childLayer, ...structLayers]
    .reduce((total, layer) => total + definitionWidth(layer), 0);
  const events: Array<{
    readonly repetition: number;
    readonly definition: number;
    readonly value: LancePrimitiveColumnValue | undefined;
  }> = [];
  if (outerStructHidden) {
    let definition = childMaxDefinition;
    let foundNullAncestor = false;
    for (let index = 0; index < outerStructLayers.length; index += 1) {
      if (outerStructLayers[index] === 3) definition += 1;
      if (outerStructValidity[index] === false) {
        foundNullAncestor = true;
        break;
      }
    }
    if (!foundNullAncestor) {
      throw new LanceError('INTERNAL_ERROR', 'Missing outer Struct value has no definition level');
    }
    events.push({ repetition: depth, definition, value: undefined });
  }
  let emittedItems = 0;
  const emit = (listValue: unknown, listIndex: number, startRepetition: number): void => {
    if (listValue === null) {
      const definition = nullDefinitions[listIndex];
      if (definition === undefined) throw new LanceError('INTERNAL_ERROR', 'Null List value has no definition level');
      events.push({ repetition: startRepetition, definition, value: undefined });
      return;
    }
    const list = listValue as readonly unknown[];
    if (list.length === 0) {
      const definition = emptyDefinitions[listIndex];
      if (definition === undefined) throw new LanceError('INTERNAL_ERROR', 'Empty List value has no definition level');
      events.push({ repetition: startRepetition, definition, value: undefined });
      return;
    }
    for (let itemIndex = 0; itemIndex < list.length; itemIndex += 1) {
      const item = list[itemIndex];
      if (listIndex + 1 < depth) {
        const childRepetition = itemIndex === 0 ? startRepetition : depth - listIndex - 1;
        emit(item, listIndex + 1, childRepetition);
      } else {
        const validityIndex = emittedItems++;
        const leafValidity = structFields.length === 0
          ? item !== null
          : structValidityLayers?.[0]?.[validityIndex];
        const definition = listStructDefinitionLevel(
          childLayer, structLayers, structValidityLayers, validityIndex, leafValidity,
        );
        const hiddenByStruct = structValidityLayers?.slice(1).some((layer) => layer[validityIndex] === false) ?? false;
        let descriptor: LancePrimitiveColumnValue | undefined;
        if (leafValidity === false) descriptor = null;
        else if (hiddenByStruct) descriptor = definition <= maxVisibleDefinition ? null : undefined;
        else if (item === null) descriptor = null;
        else descriptor = item as LancePrimitiveColumnValue;
        events.push({
          repetition: itemIndex === 0 ? startRepetition : 0,
          definition,
          value: descriptor,
        });
      }
    }
  };
  if (!outerStructHidden) emit(value, 0, depth);

  return makeFullZipPackedStructPage(
    blobField,
    schemaFields,
    events.map((event) => event.value),
    {
      layers,
      definitions: events.map((event) => event.definition),
      repetitions: events.map((event) => event.repetition),
      numRows: 1n,
    },
  ).pages[0]!;
}

function makeNestedBlobFullZipPage(
  rootValue: LancePrimitiveColumnValue,
  path: WritableNestedBlobPath,
  schemaFields: readonly LanceFieldDescriptor[],
  inlineOffset?: bigint,
): ReturnType<typeof makeConstantPage> {
  const listFields = path.containers.filter((field) => field.kind === 'repeated');
  if (listFields.length < 2 || listFields.length > 5) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Interleaved Blob paths support two through five List levels');
  }
  const listOrdinal = new Map(listFields.map((field, index) => [field.id, index]));
  const listStates = new Map(listFields.map((field) => [
    field.id, { hasNull: false, hasMaskedNull: false, hasEmpty: false },
  ]));
  const structHasNull = new Map(path.containers
    .filter((field) => field.kind === 'parent')
    .map((field) => [field.id, false]));
  const events: Array<{
    readonly repetition: number;
    readonly marker?: { readonly type: 'list' | 'struct' | 'blob'; readonly fieldId: number; readonly empty?: boolean };
    readonly value?: LancePrimitiveColumnValue;
  }> = [];

  const visit = (containerIndex: number, value: unknown, repetition: number): void => {
    if (containerIndex === path.containers.length) {
      if (value === null) {
        if (!path.field.nullable) {
          throw new LanceError('INVALID_ARGUMENT', `Blob field ${path.field.id} is not nullable`);
        }
        events.push({ repetition, marker: { type: 'blob', fieldId: path.field.id }, value: null });
        return;
      }
      if (!isStructRecord(value)) {
        throw new LanceError('INVALID_ARGUMENT', `Blob field ${path.field.id} values must be descriptor objects or null`);
      }
      let descriptor = value as LancePrimitiveColumnValue;
      if (inlineOffset !== undefined) {
        const kind = integerValue(value.kind as LancePrimitiveValue, 'Blob descriptor kind');
        if (kind === 0n) {
          const position = integerValue(value.position as LancePrimitiveValue, 'Inline Blob position');
          descriptor = { ...value, position: position + inlineOffset } as LancePrimitiveColumnValue;
        }
      }
      events.push({ repetition, value: descriptor });
      return;
    }

    const container = path.containers[containerIndex]!;
    if (container.kind === 'parent' && container.logicalType === 'struct') {
      if (value === null) {
        if (!container.nullable) {
          throw new LanceError('INVALID_ARGUMENT', `Struct field ${container.id} is not nullable`);
        }
        structHasNull.set(container.id, true);
        // A null Struct still has a child List slot, even when that List is
        // non-nullable in the schema. Its definition layer must represent it.
        const childList = path.containers.slice(containerIndex + 1).find((field) => field.kind === 'repeated');
        if (childList !== undefined) listStates.get(childList.id)!.hasMaskedNull = true;
        events.push({ repetition, marker: { type: 'struct', fieldId: container.id } });
        return;
      }
      if (!isStructRecord(value)) {
        throw new LanceError('INVALID_ARGUMENT', `Struct field ${container.id} values must be objects or null`);
      }
      const child = containerIndex + 1 < path.containers.length
        ? path.containers[containerIndex + 1]!
        : path.field;
      if (!Object.prototype.hasOwnProperty.call(value, child.name) || value[child.name] === undefined) {
        throw new LanceError('INVALID_ARGUMENT', `Struct field ${container.id} is missing child ${child.name}`);
      }
      visit(containerIndex + 1, value[child.name], repetition);
      return;
    }
    if (container.kind === 'repeated' &&
        (container.logicalType === 'list' || container.logicalType === 'large_list')) {
      const state = listStates.get(container.id)!;
      if (value === null) {
        if (!container.nullable) {
          throw new LanceError('INVALID_ARGUMENT', `List field ${container.id} is not nullable`);
        }
        state.hasNull = true;
        events.push({ repetition, marker: { type: 'list', fieldId: container.id } });
        return;
      }
      if (!Array.isArray(value)) {
        throw new LanceError('INVALID_ARGUMENT', `List field ${container.id} values must be arrays or null`);
      }
      if (value.length === 0) {
        state.hasEmpty = true;
        events.push({ repetition, marker: { type: 'list', fieldId: container.id, empty: true } });
        return;
      }
      const ordinal = listOrdinal.get(container.id)!;
      for (let itemIndex = 0; itemIndex < value.length; itemIndex += 1) {
        const childRepetition = itemIndex === 0 ? repetition : listFields.length - ordinal - 1;
        visit(containerIndex + 1, value[itemIndex], childRepetition);
      }
      return;
    }
    throw new LanceError('UNSUPPORTED_FEATURE', 'Interleaved Blob paths require only Struct and List containers');
  };

  visit(0, rootValue, listFields.length);
  if (events.length === 0) {
    throw new LanceError('INTERNAL_ERROR', 'Interleaved Blob path did not produce a definition-level event');
  }

  const listLayers = new Map<number, LanceRepDefLayer>();
  for (const list of listFields) {
    const state = listStates.get(list.id)!;
    if (state.hasNull && !list.nullable) {
      throw new LanceError('INVALID_ARGUMENT', `List field ${list.id} is not nullable`);
    }
    const hasNull = state.hasNull || state.hasMaskedNull;
    listLayers.set(list.id, hasNull && state.hasEmpty ? 6
      : hasNull ? 4
        : state.hasEmpty ? 5
          : 2);
  }
  const layers: LanceRepDefLayer[] = [
    path.field.nullable && events.some((event) => event.marker?.type === 'blob') ? 3 : 1,
    ...path.containers.slice().reverse().map((container): LanceRepDefLayer => {
      if (container.kind === 'repeated') return listLayers.get(container.id)!;
      return structHasNull.get(container.id) ? 3 : 1;
    }),
  ];
  const containerLayerIndex = new Map(path.containers.map((container, index) => [
    container.id,
    1 + path.containers.length - index - 1,
  ]));
  const layerWidth = (layer: LanceRepDefLayer): number => layer === 6 ? 2
    : layer === 3 || layer === 4 || layer === 5 ? 1 : 0;
  const definitionThrough = (layerIndex: number): number => layers
    .slice(0, layerIndex + 1)
    .reduce((total, layer) => total + layerWidth(layer), 0);
  const firstListLayer = layers.findIndex((layer) => layer === 2 || layer === 4 || layer === 5 || layer === 6);
  const maxVisibleDefinition = layers
    .slice(0, firstListLayer)
    .reduce((total, layer) => total + layerWidth(layer), 0);
  const definitions: number[] = [];
  const repetitions: number[] = [];
  const rows: Array<LancePrimitiveColumnValue | undefined> = [];
  for (const event of events) {
    let definition = 0;
    if (event.marker?.type === 'blob') {
      definition = layerWidth(layers[0]!);
    } else if (event.marker?.type === 'struct') {
      const layerIndex = containerLayerIndex.get(event.marker.fieldId)!;
      if (layers[layerIndex] !== 3) {
        throw new LanceError('INTERNAL_ERROR', 'Null Struct event does not have a nullable structural layer');
      }
      definition = definitionThrough(layerIndex);
    } else if (event.marker?.type === 'list') {
      const layerIndex = containerLayerIndex.get(event.marker.fieldId)!;
      const layer = layers[layerIndex]!;
      const baseDefinition = definitionThrough(layerIndex - 1);
      if (layer === 6) definition = baseDefinition + (event.marker.empty ? 2 : 1);
      else if (layer === 4 || layer === 5) definition = baseDefinition + 1;
      else throw new LanceError('INTERNAL_ERROR', 'List marker event has no nullable or empty structural layer');
    }
    const value = event.marker === undefined
      ? event.value
      : event.marker.type === 'blob'
        ? null
        : definition <= maxVisibleDefinition ? null : undefined;
    definitions.push(definition);
    repetitions.push(event.repetition);
    rows.push(value);
  }

  return makeFullZipPackedStructPage(
    path.field,
    schemaFields,
    rows,
    { layers, definitions, repetitions, numRows: 1n },
  ).pages[0]!;
}

function makeNestedPrimitiveFullZipPage(
  rootValue: LancePrimitiveColumnValue,
  path: WritableNestedPrimitivePath,
  version: LanceFileVersion,
  compressionEncoders?: LanceCompressionEncoders,
): ReturnType<typeof makeConstantPage> {
  const listFields = path.containers.filter((field) => field.kind === 'repeated');
  if (listFields.length < 1 || listFields.length > MAX_NESTED_REPEATED_FIELD_DEPTH) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Interleaved primitive paths exceed the supported nesting depth');
  }
  const listOrdinal = new Map(listFields.map((field, index) => [field.id, index]));
  const listStates = new Map(listFields.map((field) => [
    field.id, { hasNull: false, hasMaskedNull: false, hasEmpty: false },
  ]));
  const structHasNull = new Map(path.containers
    .filter((field) => field.kind === 'parent')
    .map((field) => [field.id, false]));
  const events: Array<{
    readonly repetition: number;
    readonly marker?: { readonly type: 'list' | 'struct' | 'leaf'; readonly fieldId: number; readonly empty?: boolean };
    readonly value?: Uint8Array | null;
  }> = [];
  const nullType = isNullType(path.field.logicalType);
  const valueBits = nullType ? 0 : isVariableWidthType(path.field.logicalType)
    ? variableOffsetBits(path.field.logicalType)
    : path.field.logicalType === 'bool' ? 8 : primitiveBitWidth(path.field.logicalType);
  const variable = isVariableWidthType(path.field.logicalType);

  const visit = (containerIndex: number, value: unknown, repetition: number): void => {
    if (containerIndex === path.containers.length) {
      if (value === null) {
        if (!path.field.nullable) {
          throw new LanceError('INVALID_ARGUMENT', `Field ${path.field.id} is not nullable`);
        }
        events.push({ repetition, marker: { type: 'leaf', fieldId: path.field.id }, value: null });
        return;
      }
      if (nullType) {
        throw new LanceError('INVALID_ARGUMENT', `Null field ${path.field.id} can contain only null values`);
      }
      if (value === undefined || Array.isArray(value) ||
          typeof value === 'object' && !(value instanceof Uint8Array)) {
        throw new LanceError('INVALID_ARGUMENT', `Field ${path.field.id} values must be primitive values or null`);
      }
      const primitive = value as LancePrimitiveValue;
      const encoded = variable
        ? encodeVariableScalar(primitive, path.field.logicalType)
        : encodeScalar(primitive, path.field.logicalType);
      if (variable && valueBits === 32 && encoded.byteLength > 0xffff_ffff) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Variable-width primitive exceeds the 32-bit FullZip limit');
      }
      if (!variable && encoded.byteLength !== valueBits / 8) {
        throw new LanceError('INTERNAL_ERROR', 'FullZip primitive width does not match its encoded value');
      }
      events.push({ repetition, value: encoded });
      return;
    }

    const container = path.containers[containerIndex]!;
    if (container.kind === 'parent' && container.logicalType === 'struct') {
      if (value === null) {
        if (!container.nullable) {
          throw new LanceError('INVALID_ARGUMENT', `Struct field ${container.id} is not nullable`);
        }
        structHasNull.set(container.id, true);
        // A null Struct masks a slot in its next child List.
        const childList = path.containers.slice(containerIndex + 1).find((field) => field.kind === 'repeated');
        if (childList !== undefined) listStates.get(childList.id)!.hasMaskedNull = true;
        events.push({ repetition, marker: { type: 'struct', fieldId: container.id } });
        return;
      }
      const previous = path.containers[containerIndex - 1];
      const mapEntryTuple = previous?.kind === 'repeated' && previous.logicalType === 'map' &&
        previous.id === container.parentId && Array.isArray(value);
      if (!mapEntryTuple && !isStructRecord(value)) {
        throw new LanceError('INVALID_ARGUMENT', `Struct field ${container.id} values must be objects or null`);
      }
      const child = containerIndex + 1 < path.containers.length
        ? path.containers[containerIndex + 1]!
        : path.field;
      let childValue: unknown;
      if (mapEntryTuple) {
        const pair = value as readonly unknown[];
        const pairIndex = child.name === 'key' ? 0 : child.name === 'value' ? 1 : -1;
        if (pair.length !== 2 || pairIndex < 0) {
          throw new LanceError('INVALID_ARGUMENT', `Map field ${previous!.id} entries must contain key and value`);
        }
        childValue = pair[pairIndex];
      } else {
        const record = value as Readonly<Record<string, unknown>>;
        if (!Object.prototype.hasOwnProperty.call(record, child.name) || record[child.name] === undefined) {
          throw new LanceError('INVALID_ARGUMENT', `Struct field ${container.id} is missing child ${child.name}`);
        }
        childValue = record[child.name];
      }
      visit(containerIndex + 1, childValue, repetition);
      return;
    }
    if (container.kind === 'repeated' &&
        (container.logicalType === 'list' || container.logicalType === 'large_list' ||
          container.logicalType === 'map')) {
      const state = listStates.get(container.id)!;
      if (value === null) {
        if (!container.nullable) {
          throw new LanceError('INVALID_ARGUMENT', `List field ${container.id} is not nullable`);
        }
        state.hasNull = true;
        events.push({ repetition, marker: { type: 'list', fieldId: container.id } });
        return;
      }
      if (!Array.isArray(value)) {
        throw new LanceError('INVALID_ARGUMENT', `List field ${container.id} values must be arrays or null`);
      }
      if (value.length === 0) {
        state.hasEmpty = true;
        events.push({ repetition, marker: { type: 'list', fieldId: container.id, empty: true } });
        return;
      }
      const ordinal = listOrdinal.get(container.id)!;
      for (let itemIndex = 0; itemIndex < value.length; itemIndex += 1) {
        const childRepetition = itemIndex === 0 ? repetition : listFields.length - ordinal - 1;
        visit(containerIndex + 1, value[itemIndex], childRepetition);
      }
      return;
    }
    throw new LanceError('UNSUPPORTED_FEATURE', 'Interleaved primitive paths require only Struct, List, and Map containers');
  };

  visit(0, rootValue, listFields.length);
  if (events.length === 0) {
    throw new LanceError('INTERNAL_ERROR', 'Interleaved primitive path did not produce a definition-level event');
  }
  if (events.length > 0xffff_ffff) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Interleaved primitive page exceeds the stable item count limit');
  }

  const listLayers = new Map<number, LanceRepDefLayer>();
  for (const list of listFields) {
    const state = listStates.get(list.id)!;
    if (state.hasNull && !list.nullable) {
      throw new LanceError('INVALID_ARGUMENT', `List field ${list.id} is not nullable`);
    }
    const hasNull = state.hasNull || state.hasMaskedNull;
    listLayers.set(list.id, hasNull && state.hasEmpty ? 6
      : hasNull ? 4
        : state.hasEmpty ? 5
          : 2);
  }
  const layers: LanceRepDefLayer[] = [
    path.field.nullable ? 3 : 1,
    ...path.containers.slice().reverse().map((container): LanceRepDefLayer => {
      if (container.kind === 'repeated') return listLayers.get(container.id)!;
      return structHasNull.get(container.id) ? 3 : 1;
    }),
  ];
  const containerLayerIndex = new Map(path.containers.map((container, index) => [
    container.id,
    1 + path.containers.length - index - 1,
  ]));
  const layerWidth = (layer: LanceRepDefLayer): number => layer === 6 ? 2
    : layer === 3 || layer === 4 || layer === 5 ? 1 : 0;
  const definitionThrough = (layerIndex: number): number => layers
    .slice(0, layerIndex + 1)
    .reduce((total, layer) => total + layerWidth(layer), 0);
  const isListLayer = (layer: LanceRepDefLayer): boolean =>
    layer === 2 || layer === 4 || layer === 5 || layer === 6;
  const firstListLayer = layers.findIndex(isListLayer);
  const maxVisibleDefinition = layers
    .slice(0, firstListLayer)
    .reduce((total, layer) => total + layerWidth(layer), 0);
  const maxDefinition = layers.reduce((total, layer) => total + layerWidth(layer), 0);
  const maxRepetition = listFields.length;
  const definitionBits = maxDefinition === 0 ? 0 : Math.ceil(Math.log2(maxDefinition + 1));
  const repetitionBits = Math.ceil(Math.log2(maxRepetition + 1));
  const controlBits = definitionBits + repetitionBits;
  if (controlBits > 32) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Interleaved primitive levels exceed the FullZip control word width');
  }
  const controlWordBytes = controlBits === 0 ? 0 : controlBits <= 8 ? 1 : controlBits <= 16 ? 2 : 4;
  const eventDefinition = (event: (typeof events)[number]): number => {
    if (event.marker?.type === 'leaf') return layerWidth(layers[0]!);
    if (event.marker?.type === 'struct') return definitionThrough(containerLayerIndex.get(event.marker.fieldId)!);
    if (event.marker?.type === 'list') {
      const layerIndex = containerLayerIndex.get(event.marker.fieldId)!;
      const layer = layers[layerIndex]!;
      const base = definitionThrough(layerIndex - 1);
      return base + (layer === 6 && event.marker.empty ? 2 : 1);
    }
    return 0;
  };
  const eventDefinitions = events.map(eventDefinition);
  let visibleCount = 0;
  for (let index = 0; index < events.length; index += 1) {
    const event = events[index]!;
    const definition = eventDefinitions[index]!;
    if (event.marker?.type === 'struct' && layers[containerLayerIndex.get(event.marker.fieldId)!] !== 3) {
      throw new LanceError('INTERNAL_ERROR', 'Null Struct event does not have a nullable structural layer');
    }
    if (event.marker?.type === 'list' && ![4, 5, 6].includes(layers[containerLayerIndex.get(event.marker.fieldId)!]!)) {
      throw new LanceError('INTERNAL_ERROR', 'List marker event has no nullable or empty structural layer');
    }
    if (event.marker === undefined && event.value === undefined) {
      throw new LanceError('INTERNAL_ERROR', 'Interleaved primitive value event has no encoded value');
    }
    const isVisible = definition <= maxVisibleDefinition;
    if (isVisible) visibleCount += 1;
    if ((event.marker === undefined || event.marker.type === 'leaf') && !isVisible) {
      throw new LanceError('INTERNAL_ERROR', 'Interleaved primitive value is hidden by its definition level');
    }
  }

  if (nullType) {
    return makeNullRepeatedPage(layers, events.map((event, index) => ({
      repetition: event.repetition, definition: eventDefinitions[index]!,
    })), 1n, version);
  }

  const flatEncoding = encodeProtoBytes(1, encodeProtoUint(1, BigInt(valueBits)));
  const scalarEncoding = variable
    ? encodeProtoBytes(2, encodeProtoBytes(1, flatEncoding))
    : flatEncoding;
  const compressionMode = fieldMetadataText(path.field, PLANAR_GENERAL_COMPRESSION_METADATA_KEY);
  const compressionLevel = fieldMetadataText(path.field, PLANAR_GENERAL_COMPRESSION_LEVEL_METADATA_KEY);
  if (compressionMode === 'fsst' && compressionLevel !== undefined) {
    throw new LanceError(
      'INVALID_ARGUMENT',
      'Field metadata lance-encoding:compression-level requires lz4 or zstd compression',
    );
  }
  if (compressionMode === 'fsst' && !variable) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'FSST compression requires a variable-width field');
  }
  const rawValues = events.flatMap((event) => {
    if (event.marker !== undefined) return [];
    if (event.value === undefined || event.value === null) {
      throw new LanceError('INTERNAL_ERROR', 'Interleaved primitive value event has no encoded value');
    }
    return [event.value];
  });
  const fsst = variable && (compressionMode === undefined || compressionMode === 'fsst')
    ? createFsstEncoder(rawValues)
    : undefined;
  const generalCompressionCandidates = compressionMode === 'fsst'
    ? []
    : planarGeneralCompressionCandidates(path.field, rawValues, compressionEncoders);

  type NestedFullZipCodec =
    | { readonly kind: 'plain' }
    | { readonly kind: 'fsst'; readonly encoder: FsstEncoder }
    | { readonly kind: 'general'; readonly settings: PlanarGeneralCompressionSettings };
  const buildPage = (codec: NestedFullZipCodec): ReturnType<typeof makeConstantPage> | undefined => {
    const prefixBits = variable ? valueBits : codec.kind === 'general' ? 32 : 0;
    const prefixBytes = prefixBits / 8;
    const encodedValues: Array<Uint8Array | undefined> = [];
    let dataLength = 0;
    const fixedPlaceholder = !variable && codec.kind === 'plain' ? new Uint8Array(valueBits / 8) : undefined;
    for (let index = 0; index < events.length; index += 1) {
      const event = events[index]!;
      let encoded: Uint8Array | undefined;
      if (event.marker === undefined) {
        const rawValue = event.value;
        if (rawValue === undefined || rawValue === null) {
          throw new LanceError('INTERNAL_ERROR', 'Interleaved primitive value event has no encoded value');
        }
        encoded = codec.kind === 'fsst'
          ? codec.encoder.encode(rawValue)
          : codec.kind === 'general'
            ? compressLanceBuffer(
              compressionEncoders,
              codec.settings.scheme,
              rawValue,
              codec.settings.level,
            )
            : rawValue;
      }
      if (encoded === undefined && eventDefinitions[index]! <= maxVisibleDefinition) encoded = fixedPlaceholder;
      encodedValues.push(encoded);
      if (prefixBits === 32 && encoded !== undefined && encoded.byteLength > 0xffff_ffff) {
        if (codec.kind !== 'plain') return undefined;
        throw new LanceError('UNSUPPORTED_FEATURE', 'Variable-width primitive exceeds the 32-bit FullZip limit');
      }
      dataLength += controlWordBytes + (encoded === undefined ? 0 : prefixBytes + encoded.byteLength);
      if (!Number.isSafeInteger(dataLength) || dataLength > 0xffff_ffff) {
        if (codec.kind !== 'plain') return undefined;
        throw new LanceError('UNSUPPORTED_FEATURE', 'Interleaved primitive page exceeds the stable FullZip size limit');
      }
    }

    const data = new Uint8Array(dataLength);
    const dataView = new DataView(data.buffer);
    let dataOffset = 0;
    for (let index = 0; index < events.length; index += 1) {
      const event = events[index]!;
      const encoded = encodedValues[index];
      const definition = eventDefinitions[index]!;
      const controlWord = (BigInt(event.repetition) << BigInt(definitionBits)) | BigInt(definition);
      if (controlWordBytes === 1) dataView.setUint8(dataOffset, Number(controlWord));
      else if (controlWordBytes === 2) dataView.setUint16(dataOffset, Number(controlWord), true);
      else if (controlWordBytes === 4) dataView.setUint32(dataOffset, Number(controlWord), true);
      dataOffset += controlWordBytes;
      if (encoded !== undefined) {
        if (prefixBits === 32) dataView.setUint32(dataOffset, encoded.byteLength, true);
        else if (prefixBits === 64) dataView.setBigUint64(dataOffset, BigInt(encoded.byteLength), true);
        dataOffset += prefixBytes;
        data.set(encoded, dataOffset);
        dataOffset += encoded.byteLength;
      }
    }

    const rowIndexWidth = fullZipRowIndexWidth(dataLength);
    const rowIndex = new Uint8Array(2 * rowIndexWidth);
    const rowIndexView = new DataView(rowIndex.buffer);
    if (rowIndexWidth === 1) rowIndexView.setUint8(rowIndexWidth, dataLength);
    else if (rowIndexWidth === 2) rowIndexView.setUint16(rowIndexWidth, dataLength, true);
    else if (rowIndexWidth === 4) rowIndexView.setUint32(rowIndexWidth, dataLength, true);
    else rowIndexView.setBigUint64(rowIndexWidth, BigInt(dataLength), true);

    const valueCompression = codec.kind === 'fsst'
      ? fsstCompressiveEncoding(codec.encoder, scalarEncoding)
      : codec.kind === 'general'
        ? planarGeneralCompressionEncoding(codec.settings.scheme, scalarEncoding)
        : scalarEncoding;
    const fullZip = concatBytes([
      encodeProtoUint(1, BigInt(repetitionBits)),
      ...(definitionBits === 0 ? [] : [encodeProtoUint(2, BigInt(definitionBits))]),
      ...(prefixBits === 0
        ? [encodeProtoUint(3, BigInt(valueBits))]
        : [encodeProtoUint(4, BigInt(prefixBits))]),
      encodeProtoUint(5, BigInt(events.length)),
      encodeProtoUint(6, BigInt(visibleCount)),
      encodeProtoBytes(7, valueCompression),
      ...layers.map((layer) => encodeProtoUint(8, BigInt(layer))),
    ]);
    return {
      numRows: 1n,
      priority: 0n,
      typeUrl: PAGE_LAYOUT_TYPE,
      encoding: encodeProtoBytes(3, fullZip),
      buffers: [data, rowIndex],
    };
  };

  let bestPage = buildPage({ kind: 'plain' });
  if (bestPage === undefined) {
    throw new LanceError('INTERNAL_ERROR', 'Plain interleaved primitive page could not be encoded');
  }
  const considerPage = (candidate: ReturnType<typeof makeConstantPage> | undefined): void => {
    if (candidate !== undefined &&
        encodedMiniBlockPageSize(candidate, 1) < encodedMiniBlockPageSize(bestPage!, 1)) {
      bestPage = candidate;
    }
  };
  if (fsst !== undefined) considerPage(buildPage({ kind: 'fsst', encoder: fsst }));
  for (const settings of generalCompressionCandidates) {
    const encoder = settings.scheme === 'lz4' ? compressionEncoders?.lz4 : compressionEncoders?.zstd;
    if (encoder === undefined) {
      throw new LanceError(
        'UNSUPPORTED_FEATURE',
        `Writing ${settings.scheme} nested FullZip values requires a compression encoder`,
      );
    }
    considerPage(buildPage({ kind: 'general', settings }));
  }
  return bestPage;
}

function rebaseInlineBlobListValue(
  value: LancePrimitiveColumnValue,
  listFields: readonly LanceFieldDescriptor[],
  offset: bigint,
  listIndex = 0,
): LancePrimitiveColumnValue {
  if (value === null) return null;
  if (!Array.isArray(value)) {
    throw new LanceError('INVALID_ARGUMENT', `List field ${listFields[listIndex]!.id} values must be arrays or null`);
  }
  return value.map((item) => {
    if (listIndex + 1 < listFields.length) {
      return rebaseInlineBlobListValue(item as LancePrimitiveColumnValue, listFields, offset, listIndex + 1);
    }
    if (item === null) return null;
    if (!isStructRecord(item)) {
      throw new LanceError('INVALID_ARGUMENT', 'Blob list items must be descriptor objects or null');
    }
    const kind = integerValue(item.kind as LancePrimitiveValue, 'Blob descriptor kind');
    if (kind !== 0n) return item as LancePrimitiveColumnValue;
    const position = integerValue(item.position as LancePrimitiveValue, 'Inline Blob position');
    return { ...item, position: position + offset } as LancePrimitiveColumnValue;
  }) as LancePrimitiveColumnValue;
}

function makeListBlobColumnPages(
  values: readonly LancePrimitiveColumnValue[],
  blob: WritableListBlob,
  schemaFields: readonly LanceFieldDescriptor[],
  version: LanceFileVersion,
  compressionEncoders?: LanceCompressionEncoders,
  inlinePayloads?: Uint8Array,
): LanceColumnWriteInputShape {
  const makePages = (offset?: bigint): ReturnType<typeof makeConstantPage>[] => values.map((value) => {
    if (version.major === 2 && version.minor === 3) {
      return makePlanarSparseStructuredPage(
        [value],
        [],
        blob.field,
        [],
        [],
        compressionEncoders,
        [...blob.listFields, ...blob.structFields.slice().reverse()],
        schemaFields,
        offset,
      );
    }
    const extracted = extractListStructLeaf(value, blob.listFields, blob.structFields, blob.field);
    const projected = offset === undefined
      ? extracted.value
      : rebaseInlineBlobListValue(extracted.value, blob.listFields, offset);
    return makeListBlobFullZipPage(
      projected,
      blob.listFields,
      blob.field,
      schemaFields,
      {
        structFields: blob.structFields,
        structValidityLayers: extracted.validityLayers,
      },
    );
  });
  if (inlinePayloads === undefined) return { pages: makePages() };
  return {
    pages: [],
    buffers: [inlinePayloads],
    pagesFromBuffers: (buffers) => {
      const range = buffers[0];
      if (range === undefined) {
        throw new LanceError('INTERNAL_ERROR', 'Inline Blob payload buffer has no file range');
      }
      return makePages(range.offset);
    },
  };
}

function makeStructListBlobPage(
  rootValue: LancePrimitiveColumnValue,
  path: WritableStructList,
  schemaFields: readonly LanceFieldDescriptor[],
  inlineOffset?: bigint,
): ReturnType<typeof makeConstantPage> {
  const outerToInner = [...path.ancestors].reverse();
  const outerValidity = new Array<boolean | undefined>(path.ancestors.length);
  let current: unknown = rootValue;
  let hiddenByAncestor = false;
  for (let index = 0; index < outerToInner.length; index += 1) {
    const ancestor = outerToInner[index]!;
    const layerIndex = path.ancestors.findIndex((candidate) => candidate.id === ancestor.id);
    if (hiddenByAncestor) continue;
    if (current === null) {
      if (!ancestor.nullable) {
        throw new LanceError('INVALID_ARGUMENT', `Struct field ${ancestor.id} is not nullable`);
      }
      outerValidity[layerIndex] = false;
      hiddenByAncestor = true;
      continue;
    }
    if (!isStructRecord(current)) {
      throw new LanceError('INVALID_ARGUMENT', `Struct field ${ancestor.id} values containing Lists must be objects or null`);
    }
    outerValidity[layerIndex] = true;
    if (index + 1 < outerToInner.length) {
      const child = outerToInner[index + 1]!;
      if (!Object.prototype.hasOwnProperty.call(current, child.name)) {
        throw new LanceError('INVALID_ARGUMENT', `Struct field ${ancestor.id} is missing child ${child.name}`);
      }
      current = current[child.name];
    }
  }

  let listValue: LancePrimitiveColumnValue = null;
  if (!hiddenByAncestor) {
    if (!isStructRecord(current)) {
      throw new LanceError('INTERNAL_ERROR', 'Visible Struct List path has no parent record');
    }
    if (!Object.prototype.hasOwnProperty.call(current, path.field.name)) {
      throw new LanceError('INVALID_ARGUMENT', `Struct field ${path.field.parentId} is missing child ${path.field.name}`);
    }
    listValue = current[path.field.name] as LancePrimitiveColumnValue;
  }
  const extracted = hiddenByAncestor
    ? { value: null, validityLayers: Array.from({ length: path.structFields.length + 1 }, () => []) }
    : extractListStructLeaf(listValue, path.listFields, path.structFields, path.leaf);
  const projected = inlineOffset === undefined
    ? extracted.value
    : rebaseInlineBlobListValue(extracted.value, path.listFields, inlineOffset);
  return makeListBlobFullZipPage(
    projected,
    path.listFields,
    path.leaf,
    schemaFields,
    {
      structFields: path.structFields,
      structValidityLayers: extracted.validityLayers,
      outerStructFields: path.ancestors,
      outerStructValidity: outerValidity,
    },
  );
}

function sliceBitmap(bytes: Uint8Array, startBit: number, bitCount: number): Uint8Array {
  const result = new Uint8Array(Math.ceil(bitCount / 8));
  for (let bit = 0; bit < bitCount; bit += 1) {
    const sourceBit = startBit + bit;
    if ((bytes[Math.floor(sourceBit / 8)]! & (1 << (sourceBit % 8))) !== 0) {
      result[Math.floor(bit / 8)]! |= 1 << (bit % 8);
    }
  }
  return result;
}

interface StableFixedSizeListValues {
  readonly rowCount: number;
  readonly rootValidity: readonly boolean[];
  readonly dimensions: readonly number[];
  readonly itemType: string;
  readonly values: readonly LancePrimitiveValue[];
  readonly validityByLayer: readonly Uint8Array[];
  readonly hasValidityByLayer: readonly boolean[];
}

function normalizeStableFixedSizeListValues(
  inputValues: readonly LancePrimitiveColumnValue[],
  field: LanceFieldDescriptor,
  dimensions: readonly number[],
  itemType: string,
): StableFixedSizeListValues {
  let parents: LancePrimitiveColumnValue[] = [...inputValues];
  const itemNullability = fixedSizeListItemNullability(
    field.logicalType,
    field.metadata,
    'INVALID_ARGUMENT',
  );
  const validityByLayer: Uint8Array[] = [];
  const hasValidityByLayer: boolean[] = [];
  const rootValidity = inputValues.map((value) => value !== null);
  if (!field.nullable && rootValidity.some((valid) => !valid)) {
    throw new LanceError('INVALID_ARGUMENT', `FixedSizeList field ${field.id} is not nullable`);
  }
  for (let layerIndex = 0; layerIndex < dimensions.length; layerIndex += 1) {
    const dimension = dimensions[layerIndex]!;
    const childCount = parents.length * dimension;
    if (!Number.isSafeInteger(childCount)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'FixedSizeList child domain is too large for this runtime');
    }
    const validity = new Uint8Array(Math.ceil(childCount / 8));
    const children: LancePrimitiveColumnValue[] = [];
    let hasInvalid = false;
    for (const parent of parents) {
      if (parent === null) {
        hasInvalid = true;
        for (let index = 0; index < dimension; index += 1) children.push(null);
        continue;
      }
      if (!Array.isArray(parent)) {
        throw new LanceError('INVALID_ARGUMENT', `FixedSizeList field ${field.id} values must be arrays or null`);
      }
      if (parent.length !== dimension) {
        throw new LanceError('INVALID_ARGUMENT', `FixedSizeList field ${field.id} rows must contain ${dimension} items`);
      }
      for (const child of parent) {
        if (child === null) {
          if (!itemNullability[layerIndex]!) {
            throw new LanceError('INVALID_ARGUMENT', `FixedSizeList item field ${field.id} is not nullable`);
          }
          hasInvalid = true;
          children.push(null);
          continue;
        }
        if (child === undefined || (layerIndex + 1 < dimensions.length
          ? !Array.isArray(child)
          : Array.isArray(child) || (typeof child === 'object' && !(child instanceof Uint8Array)))) {
          throw new LanceError('INVALID_ARGUMENT', `FixedSizeList field ${field.id} contains a value with the wrong nested shape`);
        }
        const bit = children.length;
        validity[Math.floor(bit / 8)]! |= 1 << (bit % 8);
        children.push(child as LancePrimitiveColumnValue);
      }
    }
    validityByLayer.push(validity);
    hasValidityByLayer.push(hasInvalid);
    parents = children;
  }
  if (isVariableWidthType(itemType)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Stable FixedSizeList items require fixed-width primitive values');
  }
  if (isNullType(itemType) && parents.some((value) => value !== null)) {
    throw new LanceError('INVALID_ARGUMENT', 'FixedSizeList Null items must all be null');
  }
  return {
    rowCount: inputValues.length,
    rootValidity,
    dimensions,
    itemType,
    values: parents as LancePrimitiveValue[],
    validityByLayer,
    hasValidityByLayer,
  };
}

function stableFixedSizeListPlaceholderValue(
  dimensions: readonly number[],
  itemType: string,
): LancePrimitiveColumnValue {
  let value: LancePrimitiveColumnValue = isNullType(itemType)
    ? null
    : itemType === 'bool'
      ? false
      : itemType === 'halffloat' || itemType === 'float' || itemType === 'double'
        ? 0
        : itemType === 'lance.bfloat16' || itemType.startsWith('fixed_size_binary:')
          ? new Uint8Array(primitiveByteWidth(itemType))
          : 0n;
  for (let index = dimensions.length - 1; index >= 0; index -= 1) {
    value = Array.from({ length: dimensions[index]! }, () => value);
  }
  return value;
}

function stableFixedSizeListCompression(
  dimensions: readonly number[],
  hasValidityByLayer: readonly boolean[],
  leafEncoding: Uint8Array,
): Uint8Array {
  let childEncoding = leafEncoding;
  for (let index = dimensions.length - 1; index >= 0; index -= 1) {
    childEncoding = encodeProtoBytes(11, concatBytes([
      encodeProtoUint(1, BigInt(dimensions[index]!)),
      encodeProtoBytes(2, childEncoding),
      ...(hasValidityByLayer[index] ? [encodeProtoUint(3, 1n)] : []),
    ]));
  }
  return childEncoding;
}

function encodeStableFixedSizeListValues(
  data: StableFixedSizeListValues,
  itemOffset: number,
  itemCount: number,
): Uint8Array {
  if (isNullType(data.itemType)) return new Uint8Array(0);
  const bits = primitiveBitWidth(data.itemType);
  const width = bits === 1 ? 0 : primitiveByteWidth(data.itemType);
  const values = new Uint8Array(Math.ceil(itemCount * bits / 8));
  const view = data.itemType === 'float' || data.itemType === 'double' ? new DataView(values.buffer) : undefined;
  for (let index = 0; index < itemCount; index += 1) {
    const value = data.values[itemOffset + index]!;
    if (value === null) continue;
    if (view !== undefined) {
      if (typeof value !== 'number') {
        throw new LanceError('INVALID_ARGUMENT', `${data.itemType} fields require number values`);
      }
      if (data.itemType === 'float') view.setFloat32(index * width, value, true);
      else view.setFloat64(index * width, value, true);
      continue;
    }
    const encoded = encodeScalar(value, data.itemType);
    if (bits === 1) {
      if (encoded[0] === 1) values[Math.floor(index / 8)]! |= 1 << (index % 8);
    } else {
      values.set(encoded, index * width);
    }
  }
  return values;
}

function encodeStableFixedSizeListValueBuffers(
  data: StableFixedSizeListValues,
  rowOffset: number,
  rowCount: number,
): readonly Uint8Array[] {
  const totalDimension = data.dimensions.reduce((total, dimension) => total * dimension, 1);
  const itemOffset = rowOffset * totalDimension;
  const itemCount = rowCount * totalDimension;
  if (!Number.isSafeInteger(itemOffset) || !Number.isSafeInteger(itemCount) ||
      itemOffset + itemCount > data.values.length) {
    throw new LanceError('INTERNAL_ERROR', 'FixedSizeList chunk range does not match its values');
  }
  const values = encodeStableFixedSizeListValues(data, itemOffset, itemCount);

  const validityBuffers: Uint8Array[] = [];
  let cumulativeDimension = 1;
  for (let layer = 0; layer < data.dimensions.length; layer += 1) {
    cumulativeDimension *= data.dimensions[layer]!;
    if (data.hasValidityByLayer[layer]) {
      validityBuffers.push(sliceBitmap(
        data.validityByLayer[layer]!,
        rowOffset * cumulativeDimension,
        rowCount * cumulativeDimension,
      ));
    }
  }
  return [...validityBuffers, values];
}

function makeNullFixedSizeListFullZipPage(
  data: StableFixedSizeListValues,
  layers: readonly number[],
  events: readonly { readonly repetition: number; readonly definition: number }[],
  numRows: bigint,
  repeated: boolean,
): ReturnType<typeof makeConstantPage> {
  const validityLayers = data.hasValidityByLayer.map((valid, index) =>
    valid || index === data.dimensions.length - 1);
  let maxDefinition = 0;
  let maxVisibleDefinition = 0;
  let maxRepetition = 0;
  let inValues = true;
  for (const layer of layers) {
    const list = layer === 2 || layer === 4 || layer === 5 || layer === 6;
    const width = layer === 6 ? 2 : layer === 3 || layer === 4 || layer === 5 ? 1 : 0;
    if (list) {
      maxRepetition += 1;
      inValues = false;
    }
    maxDefinition += width;
    if (inValues) maxVisibleDefinition += width;
  }
  const repetitionBits = maxRepetition === 0 ? 0 : Math.ceil(Math.log2(maxRepetition + 1));
  const definitionBits = maxDefinition === 0 ? 0 : Math.ceil(Math.log2(maxDefinition + 1));
  const controlBits = repetitionBits + definitionBits;
  const controlBytes = controlBits === 0 ? 0 : controlBits <= 8 ? 1 : controlBits <= 16 ? 2 : 4;
  if (controlBits > 32) throw new LanceError('UNSUPPORTED_FEATURE', 'FixedSizeList control words exceed 32 bits');
  const chunks: Uint8Array[] = [];
  let valueIndex = 0;
  for (const event of events) {
    if (controlBytes > 0) {
      const control = new Uint8Array(controlBytes);
      const view = new DataView(control.buffer);
      const word = event.repetition * 2 ** definitionBits + event.definition;
      if (controlBytes === 1) view.setUint8(0, word);
      else if (controlBytes === 2) view.setUint16(0, word, true);
      else view.setUint32(0, word, true);
      chunks.push(control);
    }
    if (event.definition > maxVisibleDefinition) continue;
    let dimension = 1;
    for (let layer = 0; layer < data.dimensions.length; layer += 1) {
      dimension *= data.dimensions[layer]!;
      if (validityLayers[layer]) {
        chunks.push(sliceBitmap(data.validityByLayer[layer]!, valueIndex * dimension, dimension));
      }
    }
    valueIndex += 1;
  }
  if (valueIndex !== data.rowCount) throw new LanceError('INTERNAL_ERROR', 'FixedSizeList values do not match their levels');
  const values = concatBytes(chunks);
  const compression = stableFixedSizeListCompression(data.dimensions, validityLayers, encodeProtoBytes(3, new Uint8Array(0)));
  const rowBytes = data.dimensions.reduce((result, _size, index) => {
    const count = data.dimensions.slice(0, index + 1).reduce((total, dimension) => total * dimension, 1);
    return result + (validityLayers[index] ? Math.ceil(count / 8) : 0);
  }, 0);
  const layout = concatBytes([
    ...(repetitionBits === 0 ? [] : [encodeProtoUint(1, BigInt(repetitionBits))]),
    ...(definitionBits === 0 ? [] : [encodeProtoUint(2, BigInt(definitionBits))]),
    encodeProtoUint(3, BigInt(rowBytes * 8)),
    encodeProtoUint(5, BigInt(events.length)),
    encodeProtoUint(6, BigInt(valueIndex)),
    encodeProtoBytes(7, compression),
    ...layers.map((layer) => encodeProtoUint(8, BigInt(layer))),
  ]);
  const buffers = [values];
  if (repeated) {
    const offsets = new Uint8Array(8);
    new DataView(offsets.buffer).setUint32(4, values.byteLength, true);
    buffers.push(offsets);
  }
  return { numRows, priority: 0n, typeUrl: PAGE_LAYOUT_TYPE, encoding: encodeProtoBytes(3, layout), buffers };
}

function fixedSizeListChunkLength(
  numRows: number,
  dimensions: readonly number[],
  bitsPerItem: number,
  hasValidityByLayer: readonly boolean[],
  hasDefinition: boolean,
  hasValues: boolean,
  valueSizeWidth: 2 | 4,
): number {
  const numBuffers = hasValidityByLayer.filter(Boolean).length + 1;
  const headerSize = alignEight(2 + (hasDefinition ? 2 : 0) + numBuffers * valueSizeWidth);
  const totalDimension = dimensions.reduce((total, dimension) => total * dimension, 1);
  const numItems = numRows * totalDimension;
  let offset = headerSize;
  if (hasDefinition) offset = alignEight(offset + numRows * 2);
  let cumulativeDimension = 1;
  for (let layer = 0; layer < dimensions.length; layer += 1) {
    cumulativeDimension *= dimensions[layer]!;
    if (hasValidityByLayer[layer]) {
      offset = alignEight(offset + Math.ceil(numRows * cumulativeDimension / 8));
    }
  }
  const valueBytes = hasValues ? Math.ceil(numItems * bitsPerItem / 8) : 0;
  return alignEight(offset + valueBytes);
}

function chooseFixedSizeListChunkRows(
  remainingRows: number,
  dimensions: readonly number[],
  bitsPerItem: number,
  hasValidityByLayer: readonly boolean[],
  hasDefinition: boolean,
  hasValues: boolean,
  valueSizeWidth: 2 | 4,
): number {
  const maxRows = hasDefinition ? 1 << 14 : MAX_MINI_BLOCK_ITEMS;
  const rowDimension = dimensions.reduce((total, dimension) => total * dimension, 1);
  const rowBits = rowDimension * bitsPerItem;
  if (!Number.isSafeInteger(rowBits)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'FixedSizeList row width is too large for this runtime');
  }
  if (remainingRows <= maxRows && fixedSizeListChunkLength(
    remainingRows, dimensions, bitsPerItem, hasValidityByLayer, hasDefinition, hasValues, valueSizeWidth,
  ) <= MAX_MINI_BLOCK_BYTES) {
    return remainingRows;
  }

  let largest = 0;
  const limit = Math.min(remainingRows, maxRows);
  const minimumChunkRows = rowBits % 8 === 0 ? 2 : 8;
  for (let candidate = 1; candidate <= limit; candidate *= 2) {
    if (candidate < minimumChunkRows) continue;
    const length = fixedSizeListChunkLength(
      candidate, dimensions, bitsPerItem, hasValidityByLayer, hasDefinition, hasValues, valueSizeWidth,
    );
    if (length > MAX_MINI_BLOCK_BYTES) break;
    largest = candidate;
  }
  if (largest === 0) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'FixedSizeList row does not fit a stable mini-block chunk');
  }
  return largest;
}

function makeFixedSizeListMiniBlockPage(
  data: StableFixedSizeListValues,
  version: LanceFileVersion,
  definitionLevels?: readonly number[],
  structuralLayers?: readonly number[],
): ReturnType<typeof makeConstantPage> {
  if (data.rowCount === 0) {
    throw new LanceError('INTERNAL_ERROR', 'Cannot create a FixedSizeList page with no rows');
  }
  if (definitionLevels !== undefined && definitionLevels.length !== data.rowCount) {
    throw new LanceError('INTERNAL_ERROR', 'FixedSizeList definition count does not match its rows');
  }
  const totalDimension = data.dimensions.reduce((total, dimension) => total * dimension, 1);
  const expectedItemCount = data.rowCount * totalDimension;
  if (!Number.isSafeInteger(expectedItemCount) || expectedItemCount !== data.values.length) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'FixedSizeList page has too many items for this runtime');
  }
  const hasDefinition = definitionLevels === undefined
    ? data.rootValidity.some((valid) => !valid)
    : definitionLevels.some((level) => level > 0);
  const allItemsNull = isNullType(data.itemType) && data.values.length > 0;
  const bitsPerItem = isNullType(data.itemType) ? 0 : primitiveBitWidth(data.itemType);
  const width = data.itemType === 'bool' || isNullType(data.itemType) ? 0 : primitiveByteWidth(data.itemType);
  const valueByteLength = allItemsNull
    ? 0
    : bitsPerItem === 1
      ? Math.ceil(expectedItemCount / 8)
      : expectedItemCount * width;
  if (!Number.isSafeInteger(valueByteLength) || valueByteLength > 0xffff_ffff ||
      data.validityByLayer.some((bitmap, index) =>
        data.hasValidityByLayer[index] && bitmap.byteLength > 0xffff_ffff)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'FixedSizeList value buffer is too large for this runtime');
  }

  const values = encodeStableFixedSizeListValues(data, 0, expectedItemCount);

  const chunks: Uint8Array[] = [];
  const metadataWords: number[] = [];
  const hasLargeChunk = version.minor >= 2;
  const valueSizeWidth: 2 | 4 = hasLargeChunk ? 4 : 2;
  let rowOffset = 0;
  while (rowOffset < data.rowCount) {
    const numRows = chooseFixedSizeListChunkRows(
      data.rowCount - rowOffset,
      data.dimensions,
      bitsPerItem,
      data.hasValidityByLayer,
      hasDefinition,
      !allItemsNull,
      valueSizeWidth,
    );
    const itemOffset = rowOffset * totalDimension;
    const chunkItemCount = numRows * totalDimension;
    const definition = hasDefinition ? new Uint8Array(numRows * 2) : undefined;
    if (definition !== undefined) {
      const view = new DataView(definition.buffer);
      for (let index = 0; index < numRows; index += 1) {
        const level = definitionLevels === undefined
          ? data.rootValidity[rowOffset + index] ? 0 : 1
          : definitionLevels[rowOffset + index]!;
        if (!Number.isInteger(level) || level < 0 || level > 0xffff) {
          throw new LanceError('INVALID_ARGUMENT', 'FixedSizeList definition level is outside the supported range');
        }
        view.setUint16(index * 2, level, true);
      }
    }

    const validityChunks: Uint8Array[] = [];
    let cumulativeDimension = 1;
    for (let layer = 0; layer < data.dimensions.length; layer += 1) {
      cumulativeDimension *= data.dimensions[layer]!;
      if (data.hasValidityByLayer[layer]) {
        validityChunks.push(sliceBitmap(
          data.validityByLayer[layer]!,
          rowOffset * cumulativeDimension,
          numRows * cumulativeDimension,
        ));
      }
    }
    const valueChunk = allItemsNull
      ? new Uint8Array(0)
      : bitsPerItem === 1
        ? sliceBitmap(values, itemOffset, chunkItemCount)
        : values.slice(itemOffset * width, (itemOffset + chunkItemCount) * width);
    const valueBuffers = [...validityChunks, valueChunk];
    const headerSize = 2 + (definition === undefined ? 0 : 2) + valueBuffers.length * valueSizeWidth;
    let bufferOffset = alignEight(headerSize);
    if (definition !== undefined) bufferOffset = alignEight(bufferOffset + definition.byteLength);
    const bufferOffsets: number[] = [];
    for (const buffer of valueBuffers) {
      bufferOffsets.push(bufferOffset);
      bufferOffset = alignEight(bufferOffset + buffer.byteLength);
    }
    const chunk = new Uint8Array(bufferOffset);
    const chunkView = new DataView(chunk.buffer);
    chunkView.setUint16(0, definition === undefined ? 0 : numRows, true);
    let sizeOffset = 2;
    if (definition !== undefined) {
      chunkView.setUint16(sizeOffset, definition.byteLength, true);
      sizeOffset += 2;
    }
    for (const buffer of valueBuffers) {
      if (valueSizeWidth === 2 && buffer.byteLength > 0xffff) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'FixedSizeList mini-block buffer exceeds the stable 2.1 size limit');
      }
      if (valueSizeWidth === 4) chunkView.setUint32(sizeOffset, buffer.byteLength, true);
      else chunkView.setUint16(sizeOffset, buffer.byteLength, true);
      sizeOffset += valueSizeWidth;
    }
    if (definition !== undefined) chunk.set(definition, alignEight(headerSize));
    for (let index = 0; index < valueBuffers.length; index += 1) {
      chunk.set(valueBuffers[index]!, bufferOffsets[index]!);
    }
    chunks.push(chunk);
    const isLast = rowOffset + numRows === data.rowCount;
    const countCode = isLast ? 0 : Math.log2(numRows);
    if (!Number.isInteger(countCode) || countCode < 0 || countCode > 15) {
      throw new LanceError('INTERNAL_ERROR', 'FixedSizeList mini-block row count does not fit its metadata');
    }
    metadataWords.push(((chunk.byteLength / 8 - 1) << 4) | countCode);
    rowOffset += numRows;
  }

  const metadata = new Uint8Array(metadataWords.length * valueSizeWidth);
  const metadataView = new DataView(metadata.buffer);
  for (let index = 0; index < metadataWords.length; index += 1) {
    if (hasLargeChunk) metadataView.setUint32(index * 4, metadataWords[index]!, true);
    else metadataView.setUint16(index * 2, metadataWords[index]!, true);
  }
  const flatLeaf = encodeProtoBytes(1, encodeProtoUint(1, BigInt(bitsPerItem)));
  const leafEncoding = allItemsNull ? encodeProtoBytes(3, new Uint8Array(0)) : flatLeaf;
  const valueCompression = stableFixedSizeListCompression(
    data.dimensions,
    data.hasValidityByLayer,
    leafEncoding,
  );
  const definitionEncoding = encodeProtoBytes(1, encodeProtoUint(1, 16n));
  const layers = structuralLayers ?? [hasDefinition ? 3 : 1];
  const miniBlock = concatBytes([
    ...(hasDefinition ? [encodeProtoBytes(2, definitionEncoding)] : []),
    encodeProtoBytes(3, valueCompression),
    ...layers.map((layer) => encodeProtoUint(6, BigInt(layer))),
    encodeProtoUint(7, BigInt(data.hasValidityByLayer.filter(Boolean).length + 1)),
    encodeProtoUint(9, BigInt(data.rowCount)),
    ...(hasLargeChunk ? [encodeProtoUint(10, 1n)] : []),
  ]);
  return {
    numRows: BigInt(data.rowCount),
    priority: 0n,
    typeUrl: PAGE_LAYOUT_TYPE,
    encoding: encodeProtoBytes(1, miniBlock),
    buffers: [metadata, concatBytes(chunks)],
  };
}

function makeFullZipGeneralFixedSizeListPage(
  rows: readonly Uint8Array[],
  valueCompression: Uint8Array,
  scheme: LanceBufferCompression,
): ReturnType<typeof makeConstantPage> {
  const prefixBytes = 4;
  const rowOffsets: number[] = [0];
  let dataLength = 0;
  for (const row of rows) {
    dataLength += prefixBytes + row.byteLength;
    if (!Number.isSafeInteger(dataLength) || dataLength > 0xffff_ffff) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'FullZip General FixedSizeList data exceeds the stable file size limit');
    }
    rowOffsets.push(dataLength);
  }
  const data = new Uint8Array(dataLength);
  const dataView = new DataView(data.buffer);
  let dataOffset = 0;
  for (const row of rows) {
    dataView.setUint32(dataOffset, row.byteLength, true);
    dataOffset += prefixBytes;
    data.set(row, dataOffset);
    dataOffset += row.byteLength;
  }

  const rowIndexWidth = fullZipRowIndexWidth(dataLength);
  const rowIndexLength = rowOffsets.length * rowIndexWidth;
  if (!Number.isSafeInteger(rowIndexLength) || rowIndexLength > 0xffff_ffff) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'FullZip General FixedSizeList row index exceeds the stable file size limit');
  }
  const rowIndex = new Uint8Array(rowIndexLength);
  const rowIndexView = new DataView(rowIndex.buffer);
  for (let index = 0; index < rowOffsets.length; index += 1) {
    const offset = rowOffsets[index]!;
    const byteOffset = index * rowIndexWidth;
    if (rowIndexWidth === 1) rowIndexView.setUint8(byteOffset, offset);
    else if (rowIndexWidth === 2) rowIndexView.setUint16(byteOffset, offset, true);
    else if (rowIndexWidth === 4) rowIndexView.setUint32(byteOffset, offset, true);
    else rowIndexView.setBigUint64(byteOffset, BigInt(offset), true);
  }

  const fullZip = concatBytes([
    encodeProtoUint(4, 32n),
    encodeProtoUint(5, BigInt(rows.length)),
    encodeProtoUint(6, BigInt(rows.length)),
    encodeProtoBytes(7, planarGeneralCompressionEncoding(scheme, valueCompression)),
  ]);
  return {
    numRows: BigInt(rows.length),
    priority: 0n,
    typeUrl: PAGE_LAYOUT_TYPE,
    encoding: encodeProtoBytes(3, fullZip),
    buffers: [data, rowIndex],
  };
}

function makeFixedSizeListFullZipPage(
  data: StableFixedSizeListValues,
  field: LanceFieldDescriptor,
  compressionEncoders?: LanceCompressionEncoders,
  definitionLevels?: readonly number[],
  structuralLayers?: readonly number[],
): ReturnType<typeof makeConstantPage> {
  if (data.rowCount === 0 || data.rowCount > 0xffff_ffff) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'FullZip FixedSizeList page row count is outside the stable format range');
  }
  const itemsPerRow = data.dimensions.reduce((total, dimension) => total * dimension, 1);
  if (data.itemType === 'bool' && itemsPerRow % 8 !== 0) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'FullZip FixedSizeList boolean dimensions must be byte aligned');
  }
  const allItemsNull = isNullType(data.itemType) && data.values.length > 0;
  const bitsPerItem = isNullType(data.itemType) ? 0 : primitiveBitWidth(data.itemType);
  const width = data.itemType === 'bool' || isNullType(data.itemType) ? 0 : primitiveByteWidth(data.itemType);
  const validityBytesByLayer = data.dimensions.map((_, index) => {
    if (!data.hasValidityByLayer[index]) return 0;
    const childCount = data.dimensions.slice(0, index + 1)
      .reduce((total, layerDimension) => total * layerDimension, 1);
    return Math.ceil(childCount / 8);
  });
  const validityBytesPerRow = validityBytesByLayer.reduce((total, bytes) => total + bytes, 0);
  const valueBytesPerRow = allItemsNull
    ? 0
    : data.itemType === 'bool'
      ? itemsPerRow / 8
      : itemsPerRow * width;
  const bytesPerRow = validityBytesPerRow + valueBytesPerRow;
  const bitsPerValue = bytesPerRow * 8;
  const definitions = definitionLevels ?? data.rootValidity.map((valid) => valid ? 0 : 1);
  const layers = structuralLayers ?? (data.rootValidity.some((valid) => !valid) ? [3] : []);
  if (definitions.length !== data.rowCount || layers.some((layer) => layer !== 1 && layer !== 3)) {
    throw new LanceError('INTERNAL_ERROR', 'FullZip FixedSizeList definitions do not match their rows');
  }
  const maxDefinition = layers.filter((layer) => layer === 3).length;
  const definitionBits = maxDefinition === 0 ? 0 : Math.ceil(Math.log2(maxDefinition + 1));
  const controlBytes = definitionBits === 0 ? 0 : definitionBits <= 8 ? 1 : definitionBits <= 16 ? 2 : 4;
  const storedBytesPerRow = bytesPerRow + controlBytes;
  const bufferLength = data.rowCount * storedBytesPerRow;
  if (!Number.isSafeInteger(bitsPerValue) || bitsPerValue > 0xffff_ffff ||
      !Number.isSafeInteger(bufferLength) || bufferLength > 0xffff_ffff) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'FullZip FixedSizeList page is too large for the stable format');
  }

  const output = new Uint8Array(bufferLength);
  const floatView = data.itemType === 'float' || data.itemType === 'double'
    ? new DataView(output.buffer)
    : undefined;
  const outputView = new DataView(output.buffer);
  for (let row = 0; row < data.rowCount; row += 1) {
    const definition = definitions[row]!;
    if (!Number.isInteger(definition) || definition < 0 || definition > maxDefinition) {
      throw new LanceError('INTERNAL_ERROR', 'FullZip FixedSizeList definition is outside its structural layers');
    }
    const controlOffset = row * storedBytesPerRow;
    if (controlBytes === 1) outputView.setUint8(controlOffset, definition);
    else if (controlBytes === 2) outputView.setUint16(controlOffset, definition, true);
    else if (controlBytes === 4) outputView.setUint32(controlOffset, definition, true);
    const rowOffset = controlOffset + controlBytes;
    let validityOffset = 0;
    let cumulativeDimension = 1;
    for (let layer = 0; layer < data.dimensions.length; layer += 1) {
      cumulativeDimension *= data.dimensions[layer]!;
      if (!data.hasValidityByLayer[layer]) continue;
      const bitmap = sliceBitmap(
        data.validityByLayer[layer]!,
        row * cumulativeDimension,
        cumulativeDimension,
      );
      output.set(bitmap, rowOffset + validityOffset);
      validityOffset += bitmap.byteLength;
    }
    if (allItemsNull) continue;
    const valueOffset = rowOffset + validityBytesPerRow;
    const itemOffset = row * itemsPerRow;
    for (let item = 0; item < itemsPerRow; item += 1) {
      const value = data.values[itemOffset + item]!;
      if (value === null) continue;
      if (floatView !== undefined) {
        if (typeof value !== 'number') {
          throw new LanceError('INVALID_ARGUMENT', `${data.itemType} fields require number values`);
        }
        const offset = valueOffset + item * width;
        if (data.itemType === 'float') floatView.setFloat32(offset, value, true);
        else floatView.setFloat64(offset, value, true);
        continue;
      }
      const encoded = encodeScalar(value, data.itemType);
      if (bitsPerItem === 1) {
        if (encoded[0] === 1) output[valueOffset + Math.floor(item / 8)]! |= 1 << (item % 8);
      } else {
        output.set(encoded, valueOffset + item * width);
      }
    }
  }

  const flatLeaf = encodeProtoBytes(1, encodeProtoUint(1, BigInt(bitsPerItem)));
  const leafEncoding = allItemsNull ? encodeProtoBytes(3, new Uint8Array(0)) : flatLeaf;
  const valueCompression = stableFixedSizeListCompression(
    data.dimensions,
    data.hasValidityByLayer,
    leafEncoding,
  );
  const fullZip = concatBytes([
    ...(definitionBits === 0 ? [] : [encodeProtoUint(2, BigInt(definitionBits))]),
    encodeProtoUint(3, BigInt(bitsPerValue)),
    encodeProtoUint(5, BigInt(data.rowCount)),
    encodeProtoUint(6, BigInt(data.rowCount)),
    encodeProtoBytes(7, valueCompression),
    ...layers.map((layer) => encodeProtoUint(8, BigInt(layer))),
  ]);
  const directPage = {
    numRows: BigInt(data.rowCount),
    priority: 0n,
    typeUrl: PAGE_LAYOUT_TYPE,
    encoding: encodeProtoBytes(3, fullZip),
    buffers: [output],
  };

  const generalCompression = planarGeneralCompressionSettings(field);
  if (generalCompression === undefined || controlBytes > 0) return directPage;
  const encoder = generalCompression.scheme === 'lz4'
    ? compressionEncoders?.lz4
    : compressionEncoders?.zstd;
  if (encoder === undefined) {
    throw new LanceError(
      'UNSUPPORTED_FEATURE',
      `Writing ${generalCompression.scheme} FullZip FixedSizeList values requires a compression encoder`,
    );
  }
  const compressedRows = Array.from({ length: data.rowCount }, (_, row) => compressLanceBuffer(
    compressionEncoders,
    generalCompression.scheme,
    output.subarray(row * bytesPerRow, (row + 1) * bytesPerRow),
    generalCompression.level,
  ));
  const compressedPage = makeFullZipGeneralFixedSizeListPage(
    compressedRows,
    valueCompression,
    generalCompression.scheme,
  );
  return encodedMiniBlockPageSize(compressedPage, data.rowCount) <
      encodedMiniBlockPageSize(directPage, data.rowCount)
    ? compressedPage
    : directPage;
}

function makeFixedSizeListPage(
  inputValues: readonly LancePrimitiveColumnValue[],
  field: LanceFieldDescriptor,
  dimensions: readonly number[],
  itemType: string,
  version: LanceFileVersion,
  definitionLevels?: readonly number[],
  structuralLayers?: readonly number[],
  compressionEncoders?: LanceCompressionEncoders,
): ReturnType<typeof makeConstantPage> {
  const data = normalizeStableFixedSizeListValues(inputValues, field, dimensions, itemType);
  if (isNullType(itemType)) {
    const levels = structuralLayers ?? [data.rootValidity.some((valid) => !valid) ? 3 : 1];
    const events = data.rootValidity.map((valid, index) => ({
      repetition: 0,
      definition: definitionLevels?.[index] ?? (valid ? 0 : 1),
    }));
    return makeNullFixedSizeListFullZipPage(data, levels, events, BigInt(data.rowCount), false);
  }
  const itemsPerRow = dimensions.reduce((total, dimension) => total * dimension, 1);
  const hasNullRow = data.rootValidity.some((valid) => !valid);
  const allItemsNull = isNullType(itemType);
  const itemBytes = allItemsNull
    ? 0
    : itemType === 'bool'
      ? Math.ceil(itemsPerRow / 8)
      : itemsPerRow * primitiveByteWidth(itemType);
  const validityBytes = dimensions.reduce((total, _, index) => {
    if (!data.hasValidityByLayer[index]) return total;
    const childCount = dimensions.slice(0, index + 1)
      .reduce((count, layerDimension) => count * layerDimension, 1);
    return total + Math.ceil(childCount / 8);
  }, 0);
  const rowBytes = itemBytes + validityBytes;
  const needsWideFullZip = rowBytes >= MAX_MINI_BLOCK_BYTES / 2 - 16;
  const fullZipEligible = rowBytes > 256 &&
    ((!hasNullRow && definitionLevels === undefined && structuralLayers === undefined) || needsWideFullZip) &&
    (itemType !== 'bool' || itemsPerRow % 8 === 0);
  return fullZipEligible
    ? makeFixedSizeListFullZipPage(data, field, compressionEncoders, definitionLevels, structuralLayers)
    : makeFixedSizeListMiniBlockPage(
      data,
      version,
      definitionLevels,
      structuralLayers,
    );
}

function validateVersion(version: LanceFileVersion): void {
  if (version.major !== 2 || version.minor < 1 || version.minor > 3 || !Number.isInteger(version.minor)) {
    throw new LanceError('UNSUPPORTED_VERSION', 'Primitive writer supports stable Lance file versions 2.1 and 2.2 plus opt-in Lance 2.3');
  }
}

function makePlanarVariableBuffers(
  values: readonly (Uint8Array | null)[],
  logicalType: string,
  controlWordBytes: number,
  fsst?: FsstEncoder,
  generalCompression?: PlanarGeneralCompressionSettings,
  compressionEncoders?: LanceCompressionEncoders,
): readonly [Uint8Array, Uint8Array] {
  const offsetBits = variableOffsetBits(logicalType);
  const prefixBytes = offsetBits / 8;
  const maxValueBytes = offsetBits === 32 ? 0x7fff_ffffn : 0x7fff_ffff_ffff_ffffn;
  if (fsst !== undefined && generalCompression !== undefined) {
    throw new LanceError('INTERNAL_ERROR', 'Planar variable values cannot combine FSST and General in one frame');
  }
  const storedValues = values.map((value) => value === null
    ? null
    : fsst !== undefined
      ? fsst.encode(value)
      : generalCompression !== undefined
        ? compressLanceBuffer(
          compressionEncoders,
          generalCompression.scheme,
          value,
          generalCompression.level,
        )
        : value);
  let dataLength = 0;
  let totalValueBytes = 0n;
  for (let index = 0; index < storedValues.length; index += 1) {
    const value = storedValues[index]!;
    if (value === null) {
      dataLength += controlWordBytes;
    } else {
      const original = values[index]!;
      if (original === null) {
        throw new LanceError('INTERNAL_ERROR', 'Planar compressed value does not match its input row');
      }
      if (offsetBits === 32 && original.byteLength > 0x7fff_ffff) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Variable-width value exceeds the 32-bit Arrow offset limit');
      }
      totalValueBytes += BigInt(original.byteLength);
      if (totalValueBytes > maxValueBytes) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Variable-width values exceed the Arrow offset limit');
      }
      dataLength += controlWordBytes + prefixBytes + value.byteLength;
    }
    if (!Number.isSafeInteger(dataLength) || dataLength > 0xffff_ffff) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Lance 2.3 variable-width page exceeds the in-memory writer limit');
    }
  }

  const data = new Uint8Array(dataLength);
  const dataView = new DataView(data.buffer);
  const rowOffsets = new Array<number>(values.length + 1);
  let dataOffset = 0;
  rowOffsets[0] = 0;
  for (let row = 0; row < values.length; row += 1) {
    const value = storedValues[row]!;
    if (controlWordBytes === 1) dataView.setUint8(dataOffset, value === null ? 1 : 0);
    else if (controlWordBytes === 2) dataView.setUint16(dataOffset, value === null ? 1 : 0, true);
    else if (controlWordBytes === 4) dataView.setUint32(dataOffset, value === null ? 1 : 0, true);
    dataOffset += controlWordBytes;
    if (value !== null) {
      if (offsetBits === 32) dataView.setUint32(dataOffset, value.byteLength, true);
      else dataView.setBigUint64(dataOffset, BigInt(value.byteLength), true);
      dataOffset += prefixBytes;
      data.set(value, dataOffset);
      dataOffset += value.byteLength;
    }
    rowOffsets[row + 1] = dataOffset;
  }

  const indexWidth = fullZipRowIndexWidth(dataLength);
  const indexLength = rowOffsets.length * indexWidth;
  if (!Number.isSafeInteger(indexLength) || indexLength > 0xffff_ffff) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Lance 2.3 variable-width byte index exceeds the in-memory writer limit');
  }
  const index = new Uint8Array(indexLength);
  const indexView = new DataView(index.buffer);
  for (let entry = 0; entry < rowOffsets.length; entry += 1) {
    const offset = rowOffsets[entry]!;
    const byteOffset = entry * indexWidth;
    if (indexWidth === 1) indexView.setUint8(byteOffset, offset);
    else if (indexWidth === 2) indexView.setUint16(byteOffset, offset, true);
    else if (indexWidth === 4) indexView.setUint32(byteOffset, offset, true);
    else indexView.setBigUint64(byteOffset, BigInt(offset), true);
  }
  return [data, index];
}

function planarVariableConstantFits(
  logicalType: string,
  numItems: number,
  value: Uint8Array,
): boolean {
  const maxOffset = variableOffsetBits(logicalType) === 32
    ? 0x7fff_ffffn
    : 0x7fff_ffff_ffff_ffffn;
  return BigInt(numItems) * BigInt(value.byteLength) <= maxOffset;
}

function planarVariableValuesFit(
  logicalType: string,
  values: readonly Uint8Array[],
): boolean {
  const maxOffset = variableOffsetBits(logicalType) === 32
    ? 0x7fff_ffffn
    : 0x7fff_ffff_ffff_ffffn;
  let total = 0n;
  for (const value of values) {
    total += BigInt(value.byteLength);
    if (total > maxOffset) return false;
  }
  return true;
}

function planarVariableZippedDescriptor(
  numItems: number,
  logicalType: string,
  definitionBits = 0,
  fsst?: FsstEncoder,
  generalCompression?: PlanarGeneralCompressionSettings,
  dense = false,
): Uint8Array {
  const offsetBits = variableOffsetBits(logicalType);
  const offsets = encodeProtoUint(1, BigInt(offsetBits));
  const variable = encodeProtoBytes(2, encodeProtoBytes(1, encodeProtoBytes(1, offsets)));
  if (fsst !== undefined && generalCompression !== undefined) {
    throw new LanceError('INTERNAL_ERROR', 'Planar variable values cannot combine FSST and General in one frame');
  }
  const valueCompression = generalCompression !== undefined
    ? planarGeneralCompressionEncoding(generalCompression.scheme, variable)
    : fsst === undefined
      ? variable
      : fsstCompressiveEncoding(fsst, variable);
  const compression = valueCompression;
  const levels = planarZipLevels(definitionBits, dense);
  const zipped = concatBytes([
    encodeProtoBytes(1, compression),
    ...levels,
    encodeProtoUint(4, BigInt(offsetBits)),
    encodeProtoUint(5, BigInt(numItems)),
    encodeProtoUint(6, BigInt(numItems)),
  ]);
  return zipped;
}

function planarVariableZippedValuePlane(
  numItems: number,
  logicalType: string,
  definitionBits = 0,
  fsst?: FsstEncoder,
  generalCompression?: PlanarGeneralCompressionSettings,
  dense = false,
): Uint8Array {
  return encodeProtoBytes(2, planarVariableZippedDescriptor(
    numItems,
    logicalType,
    definitionBits,
    fsst,
    generalCompression,
    dense,
  ));
}

function planarZipLevels(definitionBits: number, dense: boolean): Uint8Array[] {
  if (!dense) return [];
  return [encodeProtoBytes(2, definitionBits === 0
    ? new Uint8Array(0)
    : encodeProtoUint(2, BigInt(definitionBits)))];
}

function planarFixedLengthVariableByteLength(
  logicalType: string,
  values: readonly Uint8Array[],
): number | undefined {
  if ((logicalType !== 'string' && logicalType !== 'large_string' &&
      logicalType !== 'binary' && logicalType !== 'large_binary') ||
    values.length === 0 || values[0]!.byteLength === 0 ||
    !values.every((value) => value.byteLength === values[0]!.byteLength) ||
    !planarVariableValuesFit(logicalType, values)) {
    return undefined;
  }
  const byteLength = values[0]!.byteLength;
  const bitsPerValue = BigInt(byteLength) * 8n;
  if (!Number.isSafeInteger(byteLength) || bitsPerValue > 0xffff_ffffn) return undefined;
  return byteLength;
}

function planarFixedLengthVariableEncoding(
  logicalType: string,
  itemByteLength: number,
): Uint8Array {
  const offsets = encodeProtoBytes(14, concatBytes([
    encodeProtoUint(1, BigInt(variableOffsetBits(logicalType))),
    encodeProtoUint(2, 0n),
    encodeProtoUint(3, BigInt(itemByteLength)),
  ]));
  const variable = encodeProtoBytes(1, offsets);
  return encodeProtoBytes(2, variable);
}

function planarFixedLengthVariableZippedDescriptor(
  numItems: number,
  logicalType: string,
  itemByteLength: number,
  definitionBits = 0,
  dense = false,
): Uint8Array {
  const variable = planarFixedLengthVariableEncoding(logicalType, itemByteLength);
  const compression = variable;
  const levels = planarZipLevels(definitionBits, dense);
  return concatBytes([
    encodeProtoBytes(1, compression),
    ...levels,
    encodeProtoUint(3, BigInt(itemByteLength) * 8n),
    encodeProtoUint(5, BigInt(numItems)),
    encodeProtoUint(6, BigInt(numItems)),
  ]);
}

function planarFixedLengthVariableGeneralZippedDescriptor(
  numItems: number,
  logicalType: string,
  itemByteLength: number,
  generalCompression: PlanarGeneralCompressionSettings,
  definitionBits = 0,
  dense = false,
): Uint8Array {
  const variable = planarFixedLengthVariableEncoding(logicalType, itemByteLength);
  const compression = encodeProtoBytes(1, planarGeneralCompressionEncoding(
    generalCompression.scheme,
    variable,
  ));
  const levels = planarZipLevels(definitionBits, dense);
  return concatBytes([
    encodeProtoBytes(1, compression),
    ...levels,
    encodeProtoUint(4, BigInt(variableOffsetBits(logicalType))),
    encodeProtoUint(5, BigInt(numItems)),
    encodeProtoUint(6, BigInt(numItems)),
  ]);
}

function planarFixedLengthVariableZippedValuePlane(
  numItems: number,
  logicalType: string,
  itemByteLength: number,
  definitionBits = 0,
  dense = false,
): Uint8Array {
  return encodeProtoBytes(2, planarFixedLengthVariableZippedDescriptor(
    numItems,
    logicalType,
    itemByteLength,
    definitionBits,
    dense,
  ));
}

function planarFixedLengthVariableGeneralZippedValuePlane(
  numItems: number,
  logicalType: string,
  itemByteLength: number,
  generalCompression: PlanarGeneralCompressionSettings,
  definitionBits = 0,
  dense = false,
): Uint8Array {
  return encodeProtoBytes(2, planarFixedLengthVariableGeneralZippedDescriptor(
    numItems,
    logicalType,
    itemByteLength,
    generalCompression,
    definitionBits,
    dense,
  ));
}

function planarIndexedValuePlane(
  indicesEncoding: Uint8Array,
  itemsEncoding: Uint8Array,
): Uint8Array {
  const indexed = concatBytes([
    encodeProtoBytes(1, indicesEncoding),
    encodeProtoBytes(2, itemsEncoding),
  ]);
  return encodeProtoBytes(5, indexed);
}

function planarOutOfLineBitpacking(valueBits: number, packedBits: number): Uint8Array {
  return encodeProtoBytes(4, concatBytes([
    encodeProtoUint(1, BigInt(valueBits)),
    encodeProtoBytes(3, encodeProtoBytes(1, encodeProtoUint(1, BigInt(packedBits)))),
  ]));
}

function planarByteStreamSplit(valueBits: number): Uint8Array {
  return encodeProtoBytes(9, encodeProtoBytes(1, encodeProtoBytes(1, encodeProtoUint(1, BigInt(valueBits)))));
}

function planarVariableConstantValuePlane(
  numItems: number,
  value: Uint8Array,
  definitionBits = 0,
  dense = false,
): Uint8Array {
  const constant = encodeProtoBytes(3, encodeProtoBytes(1, value));
  const levels = planarZipLevels(definitionBits, dense);
  const zipped = concatBytes([
    encodeProtoBytes(1, constant),
    ...levels,
    encodeProtoUint(3, 0n),
    encodeProtoUint(5, BigInt(numItems)),
    encodeProtoUint(6, BigInt(numItems)),
  ]);
  return encodeProtoBytes(2, zipped);
}

function planarChunkedValuePlane(
  compression: Uint8Array,
  numItems: number,
  hasDefinition: boolean,
  dictionary?: { readonly compression: Uint8Array; readonly numItems: number },
  numBuffers = 1,
  hasRepetition = false,
  dense = true,
): Uint8Array {
  const levelFields = [
    ...(hasRepetition
      ? [encodeProtoBytes(1, encodeProtoBytes(1, encodeProtoUint(1, 16n)))]
      : []),
    ...(hasDefinition
      ? [encodeProtoBytes(2, encodeProtoBytes(1, encodeProtoUint(1, 16n)))]
      : []),
  ];
  const chunked = concatBytes([
    encodeProtoBytes(1, compression),
    ...(dense ? [encodeProtoBytes(2, concatBytes(levelFields))] : []),
    ...(dictionary === undefined
      ? []
      : [encodeProtoBytes(3, dictionary.compression), encodeProtoUint(4, BigInt(dictionary.numItems))]),
    encodeProtoUint(5, BigInt(numBuffers)),
    encodeProtoUint(6, BigInt(numItems)),
  ]);
  return encodeProtoBytes(1, chunked);
}

function planarChunkedVariableBuffer(
  values: readonly (Uint8Array | null)[],
  offsetBits: 32 | 64,
): Uint8Array {
  const offsetWidth = offsetBits / 8;
  const offsetTableBytes = (values.length + 1) * offsetWidth;
  let valueBytes = 0;
  for (const value of values) {
    if (value !== null) valueBytes += value.byteLength;
    if (!Number.isSafeInteger(valueBytes)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Planar Chunked variable values are too large');
    }
  }
  const rawLength = offsetTableBytes + valueBytes;
  if (!Number.isSafeInteger(rawLength) || rawLength > 0x7fff_ffff) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Planar Chunked variable block exceeds the physical size limit');
  }
  const buffer = new Uint8Array(alignEight(rawLength));
  const view = new DataView(buffer.buffer);
  let valueOffset = offsetTableBytes;
  const writeOffset = (index: number): void => {
    if (offsetBits === 32) {
      if (valueOffset > 0x7fff_ffff) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Planar Chunked values exceed the 32-bit Arrow offset limit');
      }
      view.setInt32(index * offsetWidth, valueOffset, true);
    } else {
      if (valueOffset > Number.MAX_SAFE_INTEGER) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Planar Chunked values exceed the safe 64-bit offset range');
      }
      view.setBigInt64(index * offsetWidth, BigInt(valueOffset), true);
    }
  };
  writeOffset(0);
  for (let index = 0; index < values.length; index += 1) {
    const value = values[index];
    if (value !== null) {
      buffer.set(value!, valueOffset);
      valueOffset += value!.byteLength;
    }
    writeOffset(index + 1);
  }
  return buffer;
}

function planarChunkedValueBuffer(
  values: readonly (Uint8Array | null)[],
  logicalType: string,
): Uint8Array {
  if (isVariableWidthType(logicalType)) {
    return planarChunkedVariableBuffer(values, variableOffsetBits(logicalType));
  }
  const bitWidth = logicalType === 'bool' ? 1 : primitiveBitWidth(logicalType);
  const bufferLength = bitWidth === 1
    ? Math.ceil(values.length / 8)
    : values.length * (bitWidth / 8);
  if (!Number.isSafeInteger(bufferLength)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Planar Chunked fixed-width values are too large');
  }
  const buffer = new Uint8Array(bufferLength);
  if (bitWidth === 1) {
    for (let index = 0; index < values.length; index += 1) {
      const value = values[index];
      if (value !== null && value![0] === 1) buffer[Math.floor(index / 8)]! |= 1 << (index % 8);
    }
  } else {
    const width = bitWidth / 8;
    for (let index = 0; index < values.length; index += 1) {
      const value = values[index];
      if (value !== null) {
        if (value!.byteLength !== width) {
          throw new LanceError('INTERNAL_ERROR', 'Planar Chunked scalar width does not match the field type');
        }
        buffer.set(value!, index * width);
      }
    }
  }
  return buffer;
}

function planarChunkedPackedBitWidth(
  values: readonly (Uint8Array | null)[],
  widthBits: number,
): number | undefined {
  if (![8, 16, 32, 64, 128].includes(widthBits)) return undefined;
  let bitwiseOr = 0n;
  for (const value of values) {
    if (value === null) continue;
    let integer = 0n;
    for (let index = value.byteLength - 1; index >= 0; index -= 1) {
      integer = (integer << 8n) | BigInt(value[index]!);
    }
    bitwiseOr |= integer;
  }
  return bitwiseOr === 0n ? 0 : bitwiseOr.toString(2).length;
}

function writePlanarLittleEndianWord(
  bytes: Uint8Array,
  offset: number,
  widthBytes: number,
  value: bigint,
): void {
  for (let index = 0; index < widthBytes; index += 1) {
    bytes[offset + index] = Number((value >> BigInt(index * 8)) & 0xffn);
  }
}

function encodePlanarFastLanesBlock(
  values: readonly bigint[],
  widthBits: 8 | 16 | 32 | 64,
  packedBits: number,
): Uint8Array {
  if (values.length !== 1024 || packedBits < 0 || packedBits > widthBits) {
    throw new LanceError('INTERNAL_ERROR', 'Planar FastLanes block has an invalid shape');
  }
  if (packedBits === 0) return new Uint8Array(0);
  const lanes = 1024 / widthBits;
  const wordBytes = widthBits / 8;
  const wordMask = (1n << BigInt(widthBits)) - 1n;
  const valueMask = (1n << BigInt(packedBits)) - 1n;
  const words = Array.from({ length: packedBits * lanes }, () => 0n);
  const order = [0, 4, 2, 6, 1, 5, 3, 7] as const;
  for (let row = 0; row < widthBits; row += 1) {
    for (let lane = 0; lane < lanes; lane += 1) {
      const valueIndex = order[Math.floor(row / 8)]! * 16 + (row % 8) * 128 + lane;
      const value = values[valueIndex]! & valueMask;
      const bitOffset = row * packedBits;
      const wordIndex = Math.floor(bitOffset / widthBits);
      const offsetInWord = bitOffset % widthBits;
      const outputIndex = wordIndex * lanes + lane;
      words[outputIndex] = (words[outputIndex]! | (value << BigInt(offsetInWord))) & wordMask;
      if (offsetInWord + packedBits > widthBits) {
        const nextIndex = (wordIndex + 1) * lanes + lane;
        words[nextIndex] = (words[nextIndex]! | (value >> BigInt(widthBits - offsetInWord))) & wordMask;
      }
    }
  }
  const output = new Uint8Array(packedBits * 128);
  for (let index = 0; index < words.length; index += 1) {
    writePlanarLittleEndianWord(output, index * wordBytes, wordBytes, words[index]!);
  }
  return output;
}

function encodePlanarPackedBlock128(values: readonly bigint[], packedBits: number): Uint8Array {
  if (values.length !== 1024 || packedBits < 0 || packedBits > 128) {
    throw new LanceError('INTERNAL_ERROR', 'Planar 128-bit FastLanes block has an invalid shape');
  }
  if (packedBits === 0) return new Uint8Array(0);
  if (packedBits === 128) {
    const output = new Uint8Array(1024 * 16);
    for (let index = 0; index < values.length; index += 1) {
      writePlanarLittleEndianWord(output, index * 16, 16, values[index]!);
    }
    return output;
  }
  if (packedBits <= 64) {
    return encodePlanarFastLanesBlock(
      values,
      packedBits <= 32 ? 32 : 64,
      packedBits,
    );
  }
  const lows = new Uint8Array(1024 * 8);
  const highs = new Array<bigint>(1024);
  for (let index = 0; index < values.length; index += 1) {
    writePlanarLittleEndianWord(lows, index * 8, 8, values[index]!);
    highs[index] = values[index]! >> 64n;
  }
  return concatBytes([lows, encodePlanarFastLanesBlock(highs, 64, packedBits - 64)]);
}

function encodePlanarChunkedOutOfLineBuffer(
  bytes: Uint8Array,
  itemCount: number,
  widthBits: 8 | 16 | 32 | 64 | 128,
  packedBits: number,
): Uint8Array {
  const widthBytes = widthBits / 8;
  const expectedLength = itemCount * widthBytes;
  if (!Number.isSafeInteger(expectedLength) || bytes.byteLength !== expectedLength) {
    throw new LanceError('INTERNAL_ERROR', 'Planar OutOfLineBitpacking input has an invalid byte length');
  }
  const fullBlocks = Math.floor(itemCount / 1024);
  const tailCount = itemCount % 1024;
  const packedBlockBytes = packedBits * 128;
  const blocks: Uint8Array[] = [];
  const readBlock = (start: number, count: number): bigint[] => {
    const values = Array.from({ length: 1024 }, () => 0n);
    for (let index = 0; index < count; index += 1) {
      const offset = (start + index) * widthBytes;
      let value = 0n;
      for (let byte = widthBytes - 1; byte >= 0; byte -= 1) {
        value = (value << 8n) | BigInt(bytes[offset + byte]!);
      }
      values[index] = value;
    }
    return values;
  };
  const packBlock = (values: readonly bigint[]): Uint8Array => widthBits === 128
    ? encodePlanarPackedBlock128(values, packedBits)
    : encodePlanarFastLanesBlock(values, widthBits, packedBits);

  for (let block = 0; block < fullBlocks; block += 1) {
    blocks.push(packBlock(readBlock(block * 1024, 1024)));
  }
  if (tailCount > 0) {
    const rawTailLength = tailCount * widthBytes;
    if (rawTailLength <= packedBlockBytes) {
      blocks.push(bytes.subarray(fullBlocks * 1024 * widthBytes).slice());
    } else {
      blocks.push(packBlock(readBlock(fullBlocks * 1024, tailCount)));
    }
  }
  return concatBytes(blocks);
}

function encodePlanarDictionaryInlineBitpackingBuffer(
  values: readonly Uint8Array[],
  widthBits: 8 | 16 | 32 | 64 | 128,
  packedBits: number,
): Uint8Array {
  if (packedBits <= 0 || packedBits >= widthBits) {
    throw new LanceError('INTERNAL_ERROR', 'Generic InlineBitpacking width is invalid');
  }
  const widthBytes = widthBits / 8;
  const blocks: Uint8Array[] = [];
  for (let start = 0; start < values.length; start += 1024) {
    const block = Array.from({ length: 1024 }, () => 0n);
    const blockCount = Math.min(1024, values.length - start);
    for (let index = 0; index < blockCount; index += 1) {
      const value = values[start + index]!;
      if (value.byteLength !== widthBytes) {
        throw new LanceError('INTERNAL_ERROR', 'Generic InlineBitpacking value width is invalid');
      }
      let integer = 0n;
      for (let byte = widthBytes - 1; byte >= 0; byte -= 1) {
        integer = (integer << 8n) | BigInt(value[byte]!);
      }
      block[index] = integer;
    }
    const header = new Uint8Array(widthBytes);
    writePlanarLittleEndianWord(header, 0, widthBytes, BigInt(packedBits));
    blocks.push(header, widthBits === 128
      ? encodePlanarPackedBlock128(block, packedBits)
      : encodePlanarFastLanesBlock(block, widthBits, packedBits));
  }
  return concatBytes(blocks);
}

function encodePlanarByteStreamSplitDictionaryBuffer(
  values: readonly Uint8Array[],
  widthBits: 16 | 32 | 64,
): Uint8Array {
  const widthBytes = widthBits / 8;
  const byteLength = values.length * widthBytes;
  if (!Number.isSafeInteger(byteLength)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Planar ByteStreamSplit dictionary exceeds the in-memory limit');
  }
  const output = new Uint8Array(byteLength);
  for (let index = 0; index < values.length; index += 1) {
    const value = values[index]!;
    if (value.byteLength !== widthBytes) {
      throw new LanceError('INTERNAL_ERROR', 'Planar ByteStreamSplit dictionary item width is invalid');
    }
    for (let byte = 0; byte < widthBytes; byte += 1) {
      output[byte * values.length + index] = value[byte]!;
    }
  }
  return output;
}

function encodePlanarByteStreamSplitFrame(
  values: Uint8Array,
  widthBits: 16 | 32 | 64,
): Uint8Array {
  const widthBytes = widthBits / 8;
  if (values.byteLength % widthBytes !== 0) {
    throw new LanceError('INTERNAL_ERROR', 'Planar ByteStreamSplit frame does not match its scalar width');
  }
  const itemCount = values.byteLength / widthBytes;
  const output = new Uint8Array(values.byteLength);
  for (let byte = 0; byte < widthBytes; byte += 1) {
    for (let index = 0; index < itemCount; index += 1) {
      output[byte * itemCount + index] = values[index * widthBytes + byte]!;
    }
  }
  return output;
}

function planarChunkedChunkRows(
  values: readonly (Uint8Array | null)[],
  start: number,
  logicalType: string,
  hasDefinition: boolean,
): number {
  const remaining = values.length - start;
  const limit = Math.min(MAX_MINI_BLOCK_ITEMS, remaining);
  const chunkLength = (count: number): number => {
    const headerLength = 2 + (hasDefinition ? 2 : 0) + 4;
    const definitionLength = hasDefinition ? count * 2 : 0;
    let valueLength: number;
    if (isVariableWidthType(logicalType)) {
      let bytes = (count + 1) * (variableOffsetBits(logicalType) / 8);
      for (let index = start; index < start + count; index += 1) {
        const value = values[index];
        if (value !== null) bytes += value!.byteLength;
      }
      valueLength = alignEight(bytes);
    } else {
      const bitWidth = logicalType === 'bool' ? 1 : primitiveBitWidth(logicalType);
      valueLength = bitWidth === 1 ? Math.ceil(count / 8) : count * (bitWidth / 8);
    }
    const valueOffset = alignEight(alignEight(headerLength) + definitionLength);
    return alignEight(valueOffset + valueLength);
  };
  if (remaining <= MAX_MINI_BLOCK_ITEMS && chunkLength(remaining) <= MAX_MINI_BLOCK_BYTES) {
    return remaining;
  }
  let selected = 0;
  for (let count = 2; count <= limit; count *= 2) {
    if (chunkLength(count) > MAX_MINI_BLOCK_BYTES) break;
    selected = count;
  }
  return selected > 0 ? selected : Math.min(2, remaining);
}

function makePlanarChunkedPrimitivePage(
  field: LanceFieldDescriptor,
  values: readonly (Uint8Array | null)[],
  packedBits?: number,
  dictionary?: { readonly compression: Uint8Array; readonly numItems: number },
  sparseStructure?: Uint8Array,
  fsst?: FsstEncoder,
  generalCompression?: PlanarGeneralCompressionSettings,
  compressionEncoders?: LanceCompressionEncoders,
  byteStreamSplit = false,
): ReturnType<typeof makeConstantPage> {
  const variable = isVariableWidthType(field.logicalType);
  const hasDefinition = values.some((value) => value === null);
  if (sparseStructure !== undefined && hasDefinition) {
    throw new LanceError('INTERNAL_ERROR', 'Sparse Planar Chunked values cannot contain definition levels');
  }
  const widthBits = variable ? 0 : field.logicalType === 'bool' ? 1 : primitiveBitWidth(field.logicalType);
  if (byteStreamSplit && (variable || packedBits !== undefined ||
      (widthBits !== 16 && widthBits !== 32 && widthBits !== 64))) {
    throw new LanceError('INTERNAL_ERROR', 'Planar Chunked ByteStreamSplit input has an unsupported shape');
  }
  const variableEncoding = variable
    ? encodeProtoBytes(1, encodeProtoBytes(
      1,
      encodeProtoUint(1, BigInt(variableOffsetBits(field.logicalType))),
    ))
    : undefined;
  const valueCompression = variable
    ? fsst === undefined
      ? encodeProtoBytes(2, variableEncoding!)
      : fsstCompressiveEncoding(fsst, encodeProtoBytes(2, variableEncoding!))
    : byteStreamSplit
      ? planarByteStreamSplit(widthBits)
      : packedBits === undefined
        ? encodeProtoBytes(1, encodeProtoUint(1, BigInt(widthBits)))
        : encodeProtoBytes(5, encodeProtoUint(1, BigInt(widthBits)));
  const compression = generalCompression === undefined
    ? valueCompression
    : planarGeneralCompressionEncoding(generalCompression.scheme, valueCompression);
  const valuePlane = planarChunkedValuePlane(
    compression,
    sparseStructure === undefined ? values.length : 0,
    hasDefinition,
    dictionary,
    1,
    false,
    sparseStructure === undefined,
  );
  const denseStructure = encodeProtoUint(1, hasDefinition ? 3n : 1n);
  const structure = sparseStructure === undefined
    ? encodeProtoBytes(1, denseStructure)
    : encodeProtoBytes(2, sparseStructure);
  const metadata: Uint8Array[] = [];
  const chunks: Uint8Array[] = [];
  let rowOffset = 0;
  while (rowOffset < values.length) {
    const chunkRows = planarChunkedChunkRows(values, rowOffset, field.logicalType, hasDefinition);
    const chunkCount = packedBits === undefined ? chunkRows : Math.min(chunkRows, 1024);
    const chunkValues = values.slice(rowOffset, rowOffset + chunkCount);
    const definition = hasDefinition ? new Uint8Array(chunkCount * 2) : undefined;
    if (definition !== undefined) {
      const definitionView = new DataView(definition.buffer);
      for (let index = 0; index < chunkCount; index += 1) {
        definitionView.setUint16(index * 2, chunkValues[index] === null ? 1 : 0, true);
      }
    }
    const chunkStoredValues = fsst === undefined
      ? chunkValues
      : chunkValues.map((value) => value === null ? null : fsst.encode(value));
    const flatValueBuffer = planarChunkedValueBuffer(chunkStoredValues, field.logicalType);
    const valueBuffer = byteStreamSplit
      ? encodePlanarByteStreamSplitFrame(flatValueBuffer, widthBits as 16 | 32 | 64)
      : packedBits === undefined
        ? flatValueBuffer
        : encodePlanarTensorInlineBitpackedBuffer(
          flatValueBuffer,
          widthBits as 8 | 16 | 32 | 64,
          packedBits,
        );
    const storedValueBuffer = generalCompression === undefined
      ? valueBuffer
      : compressLanceBuffer(
        compressionEncoders,
        generalCompression.scheme,
        valueBuffer,
        generalCompression.level,
      );
    const headerLength = 2 + (definition === undefined ? 0 : 2) + 4;
    const valueOffset = alignEight(alignEight(headerLength) + (definition?.byteLength ?? 0));
    const chunkLength = alignEight(valueOffset + storedValueBuffer.byteLength);
    if (!Number.isSafeInteger(chunkLength) || chunkLength > 0x8000_0000 ||
      storedValueBuffer.byteLength > 0xffff_ffff || (definition?.byteLength ?? 0) > 0xffff) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Planar Chunked block exceeds its physical size limit');
    }
    const chunk = new Uint8Array(chunkLength);
    const chunkView = new DataView(chunk.buffer);
    chunkView.setUint16(0, definition === undefined ? 0 : chunkCount, true);
    let headerOffset = 2;
    if (definition !== undefined) {
      chunkView.setUint16(headerOffset, definition.byteLength, true);
      headerOffset += 2;
    }
    chunkView.setUint32(headerOffset, storedValueBuffer.byteLength, true);
    if (definition !== undefined) chunk.set(definition, alignEight(headerLength));
    chunk.set(storedValueBuffer, valueOffset);

    const isLast = rowOffset + chunkCount === values.length;
    const countCode = isLast ? 0 : Math.log2(chunkCount);
    if (!Number.isInteger(countCode) || countCode < 0 || countCode > 15) {
      throw new LanceError('INTERNAL_ERROR', 'Planar Chunked row count does not fit its metadata');
    }
    const word = (chunkLength / 8 - 1) * 16 + countCode;
    if (!Number.isSafeInteger(word) || word > 0xffff_ffff) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Planar Chunked metadata word exceeds its 32-bit range');
    }
    const metadataWord = new Uint8Array(4);
    new DataView(metadataWord.buffer).setUint32(0, word, true);
    metadata.push(metadataWord);
    chunks.push(chunk);
    rowOffset += chunkCount;
  }
  return {
    numRows: BigInt(values.length),
    priority: 0n,
    typeUrl: PLANAR_LAYOUT_TYPE,
    encoding: concatBytes([encodeProtoBytes(1, structure), encodeProtoBytes(2, valuePlane)]),
    buffers: [concatBytes(metadata), concatBytes(chunks)],
  };
}

function planarPcodecChunkRows(remaining: number, bytesPerRow: number): number | undefined {
  if (!Number.isSafeInteger(remaining) || remaining <= 0 ||
    !Number.isSafeInteger(bytesPerRow) || bytesPerRow <= 0) return undefined;
  const maxRows = Math.min(MAX_MINI_BLOCK_ITEMS, Math.floor(MAX_MINI_BLOCK_BYTES / bytesPerRow));
  if (remaining <= maxRows) return remaining;
  if (maxRows < 2) return undefined;
  let count = 1;
  while (count * 2 <= maxRows) count *= 2;
  return count;
}

function makePlanarChunkedPcodecPage(
  field: LanceFieldDescriptor,
  rows: readonly (Uint8Array | null)[],
  scalarType: string,
  widthBits: 16 | 32 | 64,
  compressionLevel: number = 8,
  dimensions: readonly number[] = [],
  sparseStructure?: Uint8Array,
): ReturnType<typeof makeConstantPage> | undefined {
  if (rows.length === 0) return undefined;
  let valueDimension = 1;
  for (const dimension of dimensions) {
    valueDimension *= dimension;
    if (!Number.isSafeInteger(valueDimension) || valueDimension <= 0) return undefined;
  }
  const bytesPerScalar = widthBits / 8;
  const bytesPerRow = valueDimension * bytesPerScalar;
  if (!Number.isSafeInteger(bytesPerRow) || bytesPerRow <= 0 || bytesPerRow > MAX_MINI_BLOCK_BYTES) {
    return undefined;
  }
  const hasDefinition = sparseStructure === undefined && rows.some((row) => row === null);
  if (hasDefinition && !field.nullable) {
    throw new LanceError('INVALID_ARGUMENT', `Field ${field.id} is not nullable`);
  }
  const valueEncoding = encodePlanarFixedSizeListCompression(dimensions, widthBits);
  const compression = encodeProtoBytes(18, encodeProtoBytes(1, valueEncoding));
  const valuePlane = planarChunkedValuePlane(
    compression,
    sparseStructure === undefined ? rows.length : 0,
    hasDefinition,
    undefined,
    1,
    false,
    sparseStructure === undefined,
  );
  const denseStructure = encodeProtoUint(1, hasDefinition ? 3n : 1n);
  const structure = sparseStructure === undefined
    ? encodeProtoBytes(1, denseStructure)
    : encodeProtoBytes(2, sparseStructure);

  const metadata: Uint8Array[] = [];
  const chunks: Uint8Array[] = [];
  let rowOffset = 0;
  while (rowOffset < rows.length) {
    const chunkCount = planarPcodecChunkRows(rows.length - rowOffset, bytesPerRow);
    if (chunkCount === undefined) return undefined;
    const chunkRows = rows.slice(rowOffset, rowOffset + chunkCount);
    const rawValues = new Uint8Array(chunkCount * bytesPerRow);
    const definition = hasDefinition ? new Uint8Array(chunkCount * 2) : undefined;
    const definitionView = definition === undefined ? undefined : new DataView(definition.buffer);
    for (let index = 0; index < chunkCount; index += 1) {
      const row = chunkRows[index];
      if (row === null) {
        definitionView?.setUint16(index * 2, 1, true);
        continue;
      }
      if (row === undefined || row.byteLength !== bytesPerRow) {
        throw new LanceError('INTERNAL_ERROR', `Pcodec ${scalarType} row does not match its value shape`);
      }
      definitionView?.setUint16(index * 2, 0, true);
      rawValues.set(row, index * bytesPerRow);
    }
    const valueBuffer = encodePcoFloatFile(
      rawValues,
      widthBits,
      chunkCount,
      valueDimension,
      compressionLevel,
    );
    const headerLength = 2 + (definition === undefined ? 0 : 2) + 4;
    const valueOffset = alignEight(alignEight(headerLength) + (definition?.byteLength ?? 0));
    const chunkLength = alignEight(valueOffset + valueBuffer.byteLength);
    if (!Number.isSafeInteger(chunkLength) || chunkLength > 0x8000_0000 ||
      valueBuffer.byteLength > 0xffff_ffff || (definition?.byteLength ?? 0) > 0xffff) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Planar Pcodec block exceeds its physical size limit');
    }
    const chunk = new Uint8Array(chunkLength);
    const chunkView = new DataView(chunk.buffer);
    chunkView.setUint16(0, definition === undefined ? 0 : chunkCount, true);
    let headerOffset = 2;
    if (definition !== undefined) {
      chunkView.setUint16(headerOffset, definition.byteLength, true);
      headerOffset += 2;
      chunk.set(definition, alignEight(headerLength));
    }
    chunkView.setUint32(headerOffset, valueBuffer.byteLength, true);
    chunk.set(valueBuffer, valueOffset);

    const isLast = rowOffset + chunkCount === rows.length;
    const countCode = isLast ? 0 : Math.log2(chunkCount);
    if (!Number.isInteger(countCode) || countCode < 0 || countCode > 15) {
      throw new LanceError('INTERNAL_ERROR', 'Planar Pcodec row count does not fit its metadata');
    }
    const word = (chunkLength / 8 - 1) * 16 + countCode;
    if (!Number.isSafeInteger(word) || word > 0xffff_ffff) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Planar Pcodec metadata word exceeds its 32-bit range');
    }
    const metadataWord = new Uint8Array(4);
    new DataView(metadataWord.buffer).setUint32(0, word, true);
    metadata.push(metadataWord);
    chunks.push(chunk);
    rowOffset += chunkCount;
  }

  return {
    numRows: BigInt(rows.length),
    priority: 0n,
    typeUrl: PLANAR_LAYOUT_TYPE,
    encoding: concatBytes([encodeProtoBytes(1, structure), encodeProtoBytes(2, valuePlane)]),
    buffers: [concatBytes(metadata), concatBytes(chunks)],
  };
}

function planarChunkedGeneralCompressionSettings(
  field: LanceFieldDescriptor,
  compressionEncoders: LanceCompressionEncoders | undefined,
): PlanarGeneralCompressionSettings | undefined {
  const settings = planarGeneralCompressionSettings(field);
  if (settings === undefined) return undefined;
  const encoder = settings.scheme === 'lz4' ? compressionEncoders?.lz4 : compressionEncoders?.zstd;
  if (encoder === undefined) {
    throw new LanceError(
      'UNSUPPORTED_FEATURE',
      `Writing ${settings.scheme} Planar Chunked values requires a compression encoder`,
    );
  }
  return settings;
}

function makePlanarChunkedPrimitiveCandidates(
  field: LanceFieldDescriptor,
  values: readonly (Uint8Array | null)[],
  packedBits: number | undefined,
  dictionary: { readonly compression: Uint8Array; readonly numItems: number } | undefined,
  sparseStructure: Uint8Array | undefined,
  fsst: FsstEncoder | undefined,
  compressionEncoders: LanceCompressionEncoders | undefined,
): ReturnType<typeof makeConstantPage>[] {
  if (packedBits !== undefined &&
      (field.logicalType === 'bool' || ![8, 16, 32, 64].includes(primitiveBitWidth(field.logicalType)) ||
        packedBits === 0 || packedBits >= primitiveBitWidth(field.logicalType))) {
    return [];
  }
  const candidates = [makePlanarChunkedPrimitivePage(
    field,
    values,
    packedBits,
    dictionary,
    sparseStructure,
    fsst,
  )];
  const generalCompression = planarChunkedGeneralCompressionSettings(field, compressionEncoders);
  if (generalCompression !== undefined) {
    candidates.push(makePlanarChunkedPrimitivePage(
      field,
      values,
      packedBits,
      dictionary,
      sparseStructure,
      fsst,
      generalCompression,
      compressionEncoders,
    ));
  }

  return candidates;
}

function makePlanarChunkedByteStreamSplitCandidates(
  field: LanceFieldDescriptor,
  values: readonly (Uint8Array | null)[],
  sparseStructure: Uint8Array | undefined,
  compressionEncoders: LanceCompressionEncoders | undefined,
): ReturnType<typeof makeConstantPage>[] {
  if (isVariableWidthType(field.logicalType) || field.logicalType === 'null') return [];
  const widthBits = field.logicalType === 'bool' ? 1 : primitiveBitWidth(field.logicalType);
  if (widthBits !== 16 && widthBits !== 32 && widthBits !== 64) return [];
  if (!planarByteStreamSplitShouldUse(field, values, widthBits)) return [];
  const generalCompression = planarChunkedGeneralCompressionSettings(field, compressionEncoders);
  if (generalCompression === undefined) return [];
  return [makePlanarChunkedPrimitivePage(
    field,
    values,
    undefined,
    undefined,
    sparseStructure,
    undefined,
    generalCompression,
    compressionEncoders,
    true,
  )];
}

function makePlanarChunkedRlePage(
  field: LanceFieldDescriptor,
  values: readonly (Uint8Array | null)[],
  sparseStructure?: Uint8Array,
  dictionary?: { readonly compression: Uint8Array; readonly numItems: number },
  generalCompression?: PlanarGeneralCompressionSettings,
  rleValuesGeneralCompression?: PlanarGeneralCompressionSettings,
  rleRunLengthsGeneralCompression?: PlanarGeneralCompressionSettings,
  compressionEncoders?: LanceCompressionEncoders,
  runLengthBits: 8 | 16 | 32 = 16,
): ReturnType<typeof makeConstantPage> | undefined {
  if (values.length === 0 || isVariableWidthType(field.logicalType)) return undefined;
  const widthBits = field.logicalType === 'bool' ? 1 : primitiveBitWidth(field.logicalType);
  const decimalType = parseLanceDecimalType(field.logicalType);
  if (![8, 16, 32, 64].includes(widthBits) &&
      decimalType?.bitWidth !== 128 && decimalType?.bitWidth !== 256) return undefined;

  const widthBytes = widthBits / 8;
  const flatValues = encodeProtoBytes(1, encodeProtoUint(1, BigInt(widthBits)));
  const flatRunLengths = encodeProtoBytes(1, encodeProtoUint(1, BigInt(runLengthBits)));
  const rle = encodeProtoBytes(8, concatBytes([
    encodeProtoBytes(1, rleValuesGeneralCompression === undefined
      ? flatValues
      : planarGeneralCompressionEncoding(rleValuesGeneralCompression.scheme, flatValues)),
    encodeProtoBytes(2, rleRunLengthsGeneralCompression === undefined
      ? flatRunLengths
      : planarGeneralCompressionEncoding(rleRunLengthsGeneralCompression.scheme, flatRunLengths)),
  ]));
  const compression = generalCompression === undefined
    ? rle
    : planarGeneralCompressionEncoding(generalCompression.scheme, rle);
  const hasDefinition = values.some((value) => value === null);
  if (sparseStructure !== undefined && hasDefinition) {
    throw new LanceError('INTERNAL_ERROR', 'Sparse Planar Chunked RLE values cannot contain definition levels');
  }
  const valuePlane = planarChunkedValuePlane(
    compression,
    sparseStructure === undefined ? values.length : 0,
    hasDefinition,
    dictionary,
    2,
    false,
    sparseStructure === undefined,
  );
  const denseStructure = encodeProtoUint(1, hasDefinition ? 3n : 1n);
  const structure = sparseStructure === undefined
    ? encodeProtoBytes(1, denseStructure)
    : encodeProtoBytes(2, sparseStructure);
  const metadata: Uint8Array[] = [];
  const chunks: Uint8Array[] = [];
  let rowOffset = 0;

  while (rowOffset < values.length) {
    const chunkCount = planarChunkedChunkRows(values, rowOffset, field.logicalType, hasDefinition);
    const chunkValues = values.slice(rowOffset, rowOffset + chunkCount);
    const definition = hasDefinition ? new Uint8Array(chunkCount * 2) : undefined;
    if (definition !== undefined) {
      const definitionView = new DataView(definition.buffer);
      for (let index = 0; index < chunkCount; index += 1) {
        definitionView.setUint16(index * 2, chunkValues[index] === null ? 1 : 0, true);
      }
    }

    const flatValueBuffer = planarChunkedValueBuffer(chunkValues, field.logicalType);
    const runValues: Uint8Array[] = [];
    const runLengths: number[] = [];
    const maxRunLength = runLengthBits === 32 ? 0xffff_ffff : (2 ** runLengthBits) - 1;
    for (let index = 0; index < chunkCount; index += 1) {
      const value = flatValueBuffer.subarray(index * widthBytes, (index + 1) * widthBytes);
      const previousRun = runValues.length - 1;
      if (previousRun >= 0 && runLengths[previousRun]! < maxRunLength &&
          bytesEqual(runValues[previousRun]!, value)) {
        runLengths[previousRun] = runLengths[previousRun]! + 1;
      } else {
        runValues.push(value.slice());
        runLengths.push(1);
      }
    }
    const valuesBuffer = concatBytes(runValues);
    const runLengthWidth = runLengthBits / 8;
    const runLengthsBuffer = new Uint8Array(runLengths.length * runLengthWidth);
    const runLengthsView = new DataView(runLengthsBuffer.buffer);
    for (let index = 0; index < runLengths.length; index += 1) {
      const runLength = runLengths[index]!;
      if (runLength <= 0 || runLength > maxRunLength) {
        throw new LanceError('INTERNAL_ERROR', 'Planar Chunked RLE run length does not fit its declared width');
      }
      const offset = index * runLengthWidth;
      if (runLengthBits === 8) runLengthsView.setUint8(offset, runLength);
      else if (runLengthBits === 16) runLengthsView.setUint16(offset, runLength, true);
      else runLengthsView.setUint32(offset, runLength, true);
    }
    const encodedValuesBuffer = rleValuesGeneralCompression === undefined
      ? valuesBuffer
      : compressLanceBuffer(
        compressionEncoders,
        rleValuesGeneralCompression.scheme,
        valuesBuffer,
        rleValuesGeneralCompression.level,
      );
    const encodedRunLengthsBuffer = rleRunLengthsGeneralCompression === undefined
      ? runLengthsBuffer
      : compressLanceBuffer(
        compressionEncoders,
        rleRunLengthsGeneralCompression.scheme,
        runLengthsBuffer,
        rleRunLengthsGeneralCompression.level,
      );
    const storedValuesBuffer = generalCompression === undefined
      ? encodedValuesBuffer
      : compressLanceBuffer(
        compressionEncoders,
        generalCompression.scheme,
        encodedValuesBuffer,
        generalCompression.level,
      );
    const encodedBuffers = [storedValuesBuffer, encodedRunLengthsBuffer];
    const headerLength = 2 + (definition === undefined ? 0 : 2) + encodedBuffers.length * 4;
    const headerEnd = alignEight(headerLength);
    const firstValueOffset = alignEight(headerEnd + (definition?.byteLength ?? 0));
    const bufferOffsets: number[] = [];
    let chunkLength = firstValueOffset;
    for (const buffer of encodedBuffers) {
      bufferOffsets.push(chunkLength);
      chunkLength = alignEight(chunkLength + buffer.byteLength);
    }
    if (!Number.isSafeInteger(chunkLength) || chunkLength > 0x8000_0000 ||
        encodedBuffers.some((buffer) => buffer.byteLength > 0xffff_ffff) ||
        (definition?.byteLength ?? 0) > 0xffff) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Planar Chunked RLE block exceeds its physical size limit');
    }

    const chunk = new Uint8Array(chunkLength);
    const chunkView = new DataView(chunk.buffer);
    chunkView.setUint16(0, definition === undefined ? 0 : chunkCount, true);
    let sizeOffset = 2;
    if (definition !== undefined) {
      chunkView.setUint16(sizeOffset, definition.byteLength, true);
      sizeOffset += 2;
    }
    for (const buffer of encodedBuffers) {
      chunkView.setUint32(sizeOffset, buffer.byteLength, true);
      sizeOffset += 4;
    }
    if (definition !== undefined) chunk.set(definition, headerEnd);
    for (let index = 0; index < encodedBuffers.length; index += 1) {
      chunk.set(encodedBuffers[index]!, bufferOffsets[index]!);
    }

    const isLast = rowOffset + chunkCount === values.length;
    const countCode = isLast ? 0 : Math.log2(chunkCount);
    if (!Number.isInteger(countCode) || countCode < 0 || countCode > 15) {
      throw new LanceError('INTERNAL_ERROR', 'Planar Chunked row count does not fit its metadata');
    }
    const word = (chunkLength / 8 - 1) * 16 + countCode;
    if (!Number.isSafeInteger(word) || word > 0xffff_ffff) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Planar Chunked metadata word exceeds its 32-bit range');
    }
    const metadataWord = new Uint8Array(4);
    new DataView(metadataWord.buffer).setUint32(0, word, true);
    metadata.push(metadataWord);
    chunks.push(chunk);
    rowOffset += chunkCount;
  }

  return {
    numRows: BigInt(values.length),
    priority: 0n,
    typeUrl: PLANAR_LAYOUT_TYPE,
    encoding: concatBytes([encodeProtoBytes(1, structure), encodeProtoBytes(2, valuePlane)]),
    buffers: [concatBytes(metadata), concatBytes(chunks)],
  };
}

function makePlanarChunkedRleCandidates(
  field: LanceFieldDescriptor,
  values: readonly (Uint8Array | null)[],
  sparseStructure: Uint8Array | undefined,
  dictionary: { readonly compression: Uint8Array; readonly numItems: number } | undefined,
  compressionEncoders: LanceCompressionEncoders | undefined,
): ReturnType<typeof makeConstantPage>[] {
  const generalCompression = planarChunkedGeneralCompressionSettings(field, compressionEncoders);
  const variants: Array<{
    readonly generalCompression?: PlanarGeneralCompressionSettings;
    readonly rleValuesGeneralCompression?: PlanarGeneralCompressionSettings;
    readonly rleRunLengthsGeneralCompression?: PlanarGeneralCompressionSettings;
  }> = generalCompression === undefined
    ? [{}]
    : [
      { generalCompression },
      { rleValuesGeneralCompression: generalCompression },
      { rleRunLengthsGeneralCompression: generalCompression },
      {
        rleValuesGeneralCompression: generalCompression,
        rleRunLengthsGeneralCompression: generalCompression,
      },
      {
        generalCompression,
        rleRunLengthsGeneralCompression: generalCompression,
      },
    ];
  const candidates: ReturnType<typeof makeConstantPage>[] = [];
  for (const runLengthBits of [8, 16, 32] as const) {
    for (const variant of variants) {
      const candidate = makePlanarChunkedRlePage(
        field,
        values,
        sparseStructure,
        dictionary,
        variant.generalCompression,
        variant.rleValuesGeneralCompression,
        variant.rleRunLengthsGeneralCompression,
        compressionEncoders,
        runLengthBits,
      );
      if (candidate !== undefined) candidates.push(candidate);
    }
  }
  return candidates;
}

interface PlanarAlpParameters {
  readonly e: number;
  readonly f: number;
  readonly divide: boolean;
}

type PlanarAlpBuffers = readonly [Uint8Array, Uint8Array, Uint8Array, Uint8Array];
type PlanarAlpMode = 'off' | 'on' | 'auto';
type PlanarByteStreamSplitMode = 'off' | 'on' | 'auto';
type PlanarAxisDeltaMode =
  | { readonly kind: 'off' }
  | { readonly kind: 'auto'; readonly axis?: number }
  | { readonly kind: 'on'; readonly axis: number };

interface PlanarGeneralCompressionSettings {
  readonly scheme: LanceBufferCompression;
  readonly level?: number;
}

interface PlanarDictionaryItemCandidate {
  readonly compression: Uint8Array;
  readonly buffer: Uint8Array;
  readonly generalCompressionAllowed?: boolean;
}

const PLANAR_ALP_MODE_METADATA_KEY = 'lance-encoding:alp';
const PLANAR_BYTE_STREAM_SPLIT_MODE_METADATA_KEY = 'lance-encoding:bss';
const PLANAR_AXIS_DELTA_MODE_METADATA_KEY = 'lance-encoding:axis-delta';
const PLANAR_CODECS_METADATA_KEY = 'lance-encoding:planar-codecs';
const PLANAR_GENERAL_COMPRESSION_METADATA_KEY = 'lance-encoding:compression';
const PLANAR_GENERAL_COMPRESSION_LEVEL_METADATA_KEY = 'lance-encoding:compression-level';
const PLANAR_DICTIONARY_VALUES_COMPRESSION_METADATA_KEY = 'lance-encoding:dict-values-compression';
const PLANAR_DICTIONARY_VALUES_COMPRESSION_LEVEL_METADATA_KEY = 'lance-encoding:dict-values-compression-level';
const PLANAR_DICTIONARY_DIVISOR_METADATA_KEY = 'lance-encoding:dict-divisor';
const PLANAR_DICTIONARY_SIZE_RATIO_METADATA_KEY = 'lance-encoding:dict-size-ratio';

interface LanceDictionarySettings {
  readonly minimumValues: number;
  readonly divisor: number;
  readonly maximumCardinality: number;
  readonly sizeRatio: number;
}

const PLANAR_ALP_F32_POWERS = [
  1, 10, 100, 1_000, 10_000, 100_000, 1_000_000, 10_000_000, 100_000_000, 1_000_000_000,
  10_000_000_000,
] as const;
const PLANAR_ALP_F32_INVERSE_POWERS = [
  1, 0.1, 0.01, 0.001, 0.0001, 0.00001, 0.000001, 0.0000001, 0.00000001, 0.000000001,
  0.0000000001,
] as const;
const PLANAR_ALP_F64_POWERS = [
  1, 10, 100, 1_000, 10_000, 100_000, 1_000_000, 10_000_000, 100_000_000, 1_000_000_000,
  10_000_000_000, 100_000_000_000, 1_000_000_000_000, 10_000_000_000_000,
  100_000_000_000_000, 1_000_000_000_000_000, 10_000_000_000_000_000,
  100_000_000_000_000_000, 1_000_000_000_000_000_000,
] as const;
const PLANAR_ALP_F64_INVERSE_POWERS = [
  1, 0.1, 0.01, 0.001, 0.0001, 0.00001, 0.000001, 0.0000001, 0.00000001, 0.000000001,
  0.0000000001, 0.00000000001, 0.000000000001, 0.0000000000001, 0.00000000000001,
  0.000000000000001, 0.0000000000000001, 0.00000000000000001, 0.000000000000000001,
] as const;

function planarAlpMode(field: LanceFieldDescriptor): PlanarAlpMode {
  const encodedMode = field.metadata.get(PLANAR_ALP_MODE_METADATA_KEY);
  if (encodedMode === undefined) return 'auto';
  let mode: string;
  try {
    mode = new TextDecoder('utf-8', { fatal: true }).decode(encodedMode);
  } catch {
    throw new LanceError('INVALID_ARGUMENT', 'Field metadata lance-encoding:alp must be valid UTF-8');
  }
  if (mode !== 'off' && mode !== 'on' && mode !== 'auto') {
    throw new LanceError('INVALID_ARGUMENT', 'Field metadata lance-encoding:alp must be off, on, or auto');
  }
  return mode;
}

function planarByteStreamSplitMode(field: LanceFieldDescriptor): PlanarByteStreamSplitMode {
  const value = fieldMetadataText(field, PLANAR_BYTE_STREAM_SPLIT_MODE_METADATA_KEY) ?? 'auto';
  if (value !== 'off' && value !== 'on' && value !== 'auto') {
    throw new LanceError('INVALID_ARGUMENT', 'Field metadata lance-encoding:bss must be off, on, or auto');
  }
  return value;
}

function planarBytePositionAverageEntropy(
  valueCount: number,
  valueBits: 16 | 32 | 64,
  byteAt: (valueIndex: number, bytePosition: number) => number | undefined,
): number | undefined {
  const bytesPerValue = valueBits / 8;
  const sampleCount = Math.min(64, valueCount);
  if (sampleCount === 0) return undefined;
  let entropySum = 0;
  for (let bytePosition = 0; bytePosition < bytesPerValue; bytePosition += 1) {
    const counts = new Uint32Array(256);
    for (let index = 0; index < sampleCount; index += 1) {
      const byte = byteAt(index, bytePosition) ?? 0;
      counts[byte] = counts[byte]! + 1;
    }
    let entropy = 0;
    for (const count of counts) {
      if (count === 0) continue;
      const probability = count / sampleCount;
      entropy -= probability * Math.log2(probability);
    }
    entropySum += entropy;
  }
  return entropySum / bytesPerValue;
}

function planarByteStreamSplitShouldUse(
  field: LanceFieldDescriptor,
  values: readonly (Uint8Array | null)[],
  valueBits: number,
): boolean {
  if (valueBits !== 16 && valueBits !== 32 && valueBits !== 64) return false;
  const mode = planarByteStreamSplitMode(field);
  if (mode === 'off') return false;
  const scalarType = planarFixedSizeListScalarType(field.logicalType);
  const isHalfFloat = scalarType === 'halffloat' || scalarType === 'lance.bfloat16';
  if (valueBits === 16 && !isHalfFloat) return false;
  if (mode === 'on') return values.length > 0;
  if (valueBits !== 16 && scalarType !== 'float' && scalarType !== 'double') return false;
  const bytesPerValue = valueBits / 8;
  const averageEntropy = planarBytePositionAverageEntropy(values.length, valueBits, (index, bytePosition) => {
    const value = values[index];
    if (value !== null && value !== undefined && value.byteLength !== bytesPerValue) {
      throw new LanceError('INTERNAL_ERROR', 'ByteStreamSplit input does not match its scalar width');
    }
    return value?.[bytePosition];
  });
  return averageEntropy !== undefined && averageEntropy < 4;
}

function planarAlpShouldScan(
  field: LanceFieldDescriptor,
  bytes: Uint8Array,
  valueBits: 32 | 64,
): boolean {
  const mode = planarAlpMode(field);
  if (mode === 'off') return false;
  if (mode === 'on') return true;

  const bytesPerValue = valueBits / 8;
  const valueCount = Math.floor(bytes.byteLength / bytesPerValue);
  const averageEntropy = planarBytePositionAverageEntropy(valueCount, valueBits, (index, bytePosition) =>
    bytes[index * bytesPerValue + bytePosition]);
  return averageEntropy !== undefined && averageEntropy < 4.6;
}

function fieldMetadataText(field: LanceFieldDescriptor, key: string): string | undefined {
  const encodedValue = field.metadata.get(key);
  if (encodedValue === undefined) return undefined;
  try {
    return new TextDecoder('utf-8', { fatal: true }).decode(encodedValue);
  } catch {
    throw new LanceError('INVALID_ARGUMENT', `Field metadata ${key} must be valid UTF-8`);
  }
}

function planarUsesCurrentCodecs(field: LanceFieldDescriptor): boolean {
  const mode = fieldMetadataText(field, PLANAR_CODECS_METADATA_KEY) ?? 'pylance-15';
  if (mode !== 'pylance-15' && mode !== 'current') {
    throw new LanceError('INVALID_ARGUMENT',
      `Field metadata ${PLANAR_CODECS_METADATA_KEY} must be pylance-15 or current`);
  }
  return mode === 'current';
}

function lanceDictionarySettings(field: LanceFieldDescriptor): LanceDictionarySettings {
  const runtime = globalThis as typeof globalThis & {
    readonly process?: {
      readonly env?: Readonly<Record<string, string | undefined>>;
    };
  };
  const environment = runtime.process?.env;
  const parseInteger = (value: string, label: string, minimum: number): number => {
    if (!/^(?:0|[1-9]\d*)$/u.test(value)) {
      throw new LanceError('INVALID_ARGUMENT', `${label} must be a non-negative integer`);
    }
    const parsed = Number(value);
    if (!Number.isSafeInteger(parsed) || parsed < minimum) {
      throw new LanceError('INVALID_ARGUMENT', `${label} must be at least ${minimum}`);
    }
    return parsed;
  };
  const minimumValues = parseInteger(
    environment?.LANCE_ENCODING_DICT_TOO_SMALL ?? '100',
    'LANCE_ENCODING_DICT_TOO_SMALL',
    0,
  );
  const divisorText = fieldMetadataText(field, PLANAR_DICTIONARY_DIVISOR_METADATA_KEY) ??
    environment?.LANCE_ENCODING_DICT_DIVISOR ?? '2';
  const divisor = parseInteger(divisorText, PLANAR_DICTIONARY_DIVISOR_METADATA_KEY, 2);
  const maximumCardinality = parseInteger(
    environment?.LANCE_ENCODING_DICT_MAX_CARDINALITY ?? '100000',
    'LANCE_ENCODING_DICT_MAX_CARDINALITY',
    0,
  );
  const ratioText = fieldMetadataText(field, PLANAR_DICTIONARY_SIZE_RATIO_METADATA_KEY) ??
    environment?.LANCE_ENCODING_DICT_SIZE_RATIO ?? '0.8';
  const sizeRatio = Number(ratioText);
  if (ratioText.trim().length === 0 || !Number.isFinite(sizeRatio) || sizeRatio < 0 || sizeRatio > 1) {
    throw new LanceError('INVALID_ARGUMENT', 'Dictionary size ratio must be between 0 and 1');
  }
  return { minimumValues, divisor, maximumCardinality, sizeRatio };
}

function lanceDictionaryCardinalityLimit(
  valueCount: number,
  settings: LanceDictionarySettings,
): number {
  return Math.min(settings.maximumCardinality, Math.floor(valueCount / settings.divisor));
}

function planarDictionaryMeetsSizeRatio(
  candidate: ReturnType<typeof makeConstantPage>,
  rawPage: ReturnType<typeof makeConstantPage>,
  sizeRatio: number,
): boolean {
  const denominator = 1_000_000_000n;
  const numerator = BigInt(Math.floor(sizeRatio * Number(denominator)));
  return serializedPlanarPageSize(candidate) * denominator <=
    serializedPlanarPageSize(rawPage) * numerator;
}

function planarFixedSizeListScalarType(logicalType: string): string {
  let scalarType = logicalType;
  let fixed = fixedSizeListType(scalarType);
  while (fixed !== undefined) {
    scalarType = fixed.itemType;
    fixed = fixedSizeListType(scalarType);
  }
  return scalarType;
}

function planarPcodecSettings(
  field: LanceFieldDescriptor,
  scalarType: string,
): { readonly width: 16 | 32 | 64; readonly compressionLevel: number } | undefined {
  if (fieldMetadataText(field, PLANAR_GENERAL_COMPRESSION_METADATA_KEY) !== 'pcodec') return undefined;
  const width = scalarType === 'halffloat' ? 16 : scalarType === 'float' ? 32 : scalarType === 'double' ? 64 : undefined;
  if (width === undefined) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Pcodec requires a float16, float32, or float64 field');
  }
  const encodedLevel = fieldMetadataText(field, PLANAR_GENERAL_COMPRESSION_LEVEL_METADATA_KEY);
  let compressionLevel = 8;
  if (encodedLevel !== undefined) {
    if (!/^-?\d+$/u.test(encodedLevel)) {
      throw new LanceError('INVALID_ARGUMENT', 'Pcodec compression level must be an integer');
    }
    const level = Number(encodedLevel);
    if (!Number.isSafeInteger(level) || level < 0 || level > 12) {
      throw new LanceError('INVALID_ARGUMENT', 'Pcodec compression level must be between 0 and 12');
    }
    compressionLevel = level;
  }
  return { width, compressionLevel };
}

function planarAxisDeltaMode(field: LanceFieldDescriptor): PlanarAxisDeltaMode {
  const value = fieldMetadataText(field, PLANAR_AXIS_DELTA_MODE_METADATA_KEY) ?? 'auto';
  if (value === 'off') return { kind: 'off' };
  if (value === 'auto') return { kind: 'auto' };
  const match = /^(auto|on):(0|[1-9]\d*)$/u.exec(value);
  if (match === null) {
    throw new LanceError(
      'INVALID_ARGUMENT',
      'Field metadata lance-encoding:axis-delta must be off, auto, auto:<axis>, or on:<axis>',
    );
  }
  const axis = Number(match[2]);
  if (!Number.isSafeInteger(axis)) {
    throw new LanceError('INVALID_ARGUMENT', 'AxisDelta axis must be a non-negative safe integer');
  }
  return match[1] === 'on' ? { kind: 'on', axis } : { kind: 'auto', axis };
}

function planarGeneralCompressionSettings(
  field: LanceFieldDescriptor,
): PlanarGeneralCompressionSettings | undefined {
  const value = fieldMetadataText(field, PLANAR_GENERAL_COMPRESSION_METADATA_KEY);
  const encodedLevel = fieldMetadataText(field, PLANAR_GENERAL_COMPRESSION_LEVEL_METADATA_KEY);
  if (value === 'fsst') {
    if (encodedLevel !== undefined) {
      throw new LanceError(
        'INVALID_ARGUMENT',
        'Field metadata lance-encoding:compression-level requires lz4 or zstd compression',
      );
    }
    return undefined;
  }
  if (value === undefined || value === 'none') {
    if (encodedLevel !== undefined) {
      throw new LanceError(
        'INVALID_ARGUMENT',
        'Field metadata lance-encoding:compression-level requires lz4 or zstd compression',
      );
    }
    return undefined;
  }
  if (value !== 'lz4' && value !== 'zstd') {
    throw new LanceError(
      'UNSUPPORTED_FEATURE',
      'General compression supports lz4 and zstd',
    );
  }
  if (encodedLevel === undefined) return { scheme: value };
  if (!/^-?\d+$/u.test(encodedLevel)) {
    throw new LanceError('INVALID_ARGUMENT', 'Compression level must be an integer');
  }
  const level = Number(encodedLevel);
  if (!Number.isSafeInteger(level)) {
    throw new LanceError('INVALID_ARGUMENT', 'Compression level must fit a safe integer');
  }
  if (value === 'lz4') {
    throw new LanceError('INVALID_ARGUMENT', 'LZ4 does not support compression levels');
  }
  if (level < -131_072 || level > 22) {
    throw new LanceError('INVALID_ARGUMENT', 'Zstandard compression level must be between -131072 and 22');
  }
  return { scheme: value, level };
}

function planarGeneralCompressionCandidates(
  field: LanceFieldDescriptor,
  values: readonly Uint8Array[],
  compressionEncoders: LanceCompressionEncoders | undefined,
): readonly PlanarGeneralCompressionSettings[] {
  const metadataValue = fieldMetadataText(field, PLANAR_GENERAL_COMPRESSION_METADATA_KEY);
  const configured = planarGeneralCompressionSettings(field);
  if (configured !== undefined) return [configured];
  if (metadataValue !== undefined || compressionEncoders === undefined ||
      !values.some((value) => value.byteLength >= MIN_FULL_ZIP_GENERAL_COMPRESSION_BYTES)) {
    return [];
  }
  return [
    ...(compressionEncoders.lz4 === undefined ? [] : [{ scheme: 'lz4' as const }]),
    ...(compressionEncoders.zstd === undefined ? [] : [{ scheme: 'zstd' as const }]),
  ];
}

function planarDictionaryValuesCompressionSettings(
  field: LanceFieldDescriptor,
): PlanarGeneralCompressionSettings | undefined {
  const runtime = globalThis as typeof globalThis & {
    readonly process?: {
      readonly env?: Readonly<Record<string, string | undefined>>;
    };
  };
  const value = fieldMetadataText(field, PLANAR_DICTIONARY_VALUES_COMPRESSION_METADATA_KEY) ??
    runtime.process?.env?.LANCE_ENCODING_DICT_VALUES_COMPRESSION ?? 'lz4';
  const encodedLevel = fieldMetadataText(field, PLANAR_DICTIONARY_VALUES_COMPRESSION_LEVEL_METADATA_KEY) ??
    runtime.process?.env?.LANCE_ENCODING_DICT_VALUES_COMPRESSION_LEVEL;
  if (value === 'none') {
    if (encodedLevel !== undefined) {
      throw new LanceError(
        'INVALID_ARGUMENT',
        'Dictionary value compression level requires lz4 or zstd compression',
      );
    }
    return undefined;
  }
  if (value !== 'lz4' && value !== 'zstd') {
    throw new LanceError(
      'INVALID_ARGUMENT',
      'Dictionary value compression must be lz4, zstd, or none',
    );
  }
  if (encodedLevel === undefined) return { scheme: value };
  if (!/^-?\d+$/u.test(encodedLevel)) {
    throw new LanceError('INVALID_ARGUMENT', 'Dictionary value compression level must be an integer');
  }
  const level = Number(encodedLevel);
  if (!Number.isSafeInteger(level)) {
    throw new LanceError('INVALID_ARGUMENT', 'Dictionary value compression level must fit a safe integer');
  }
  if (value === 'lz4') {
    throw new LanceError('INVALID_ARGUMENT', 'LZ4 dictionary value compression does not support a level');
  }
  if (level < -131_072 || level > 22) {
    throw new LanceError('INVALID_ARGUMENT', 'Zstandard dictionary value compression level must be between -131072 and 22');
  }
  return { scheme: value, level };
}

function planarAlpValues(bytes: Uint8Array, valueBits: 32 | 64): { readonly values: number[]; readonly words: bigint[] } {
  const widthBytes = valueBits / 8;
  if (bytes.byteLength % widthBytes !== 0) {
    throw new LanceError('INTERNAL_ERROR', 'Planar ALP input does not match its float width');
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const values: number[] = [];
  const words: bigint[] = [];
  for (let offset = 0; offset < bytes.byteLength; offset += widthBytes) {
    if (valueBits === 32) {
      values.push(view.getFloat32(offset, true));
      words.push(BigInt(view.getUint32(offset, true)));
    } else {
      values.push(view.getFloat64(offset, true));
      words.push(view.getBigUint64(offset, true));
    }
  }
  return { values, words };
}

function planarAlpRoundTiesEven(value: number): number {
  const truncated = Math.trunc(value);
  const fraction = Math.abs(value - truncated);
  if (fraction < 0.5) return truncated;
  const direction = value < 0 ? -1 : 1;
  if (fraction > 0.5 || Math.abs(truncated) % 2 === 1) return truncated + direction;
  return truncated;
}

function planarAlpTryEncode(
  value: number,
  valueBits: 32 | 64,
  parameters: PlanarAlpParameters,
): bigint | undefined {
  if (!Number.isFinite(value) || Object.is(value, -0)) return undefined;
  const powers = valueBits === 32 ? PLANAR_ALP_F32_POWERS : PLANAR_ALP_F64_POWERS;
  const inversePowers = valueBits === 32 ? PLANAR_ALP_F32_INVERSE_POWERS : PLANAR_ALP_F64_INVERSE_POWERS;
  const round = valueBits === 32 ? Math.fround : (number: number) => number;
  const factorE = round(powers[parameters.e]!);
  const factorF = round(inversePowers[parameters.f]!);
  const scaled = parameters.divide
    ? round(value * factorE)
    : round(round(value * factorE) * factorF);
  if (!Number.isFinite(scaled)) return undefined;
  const encodedNumber = planarAlpRoundTiesEven(scaled);
  const limit = 2 ** (valueBits - 1);
  if (!Number.isInteger(encodedNumber) || encodedNumber < -limit || encodedNumber >= limit) return undefined;
  const encoded = BigInt(encodedNumber);
  const restored = parameters.divide
    ? round(encodedNumber / factorE)
    : round(round(encodedNumber * round(powers[parameters.f]!)) * round(inversePowers[parameters.e]!));
  return Object.is(restored, value) ? encoded : undefined;
}

function planarAlpPackedBytes(valueCount: number, packedBits: number, valueBits: 32 | 64): number {
  if (valueCount === 0) return 0;
  const fullBlocks = Math.floor(valueCount / 1024);
  const tailCount = valueCount % 1024;
  const fullBytes = fullBlocks * packedBits * 128;
  if (tailCount === 0) return fullBytes;
  return fullBytes + Math.min(tailCount * (valueBits / 8), packedBits * 128);
}

function planarAlpBitWidth(value: bigint): number {
  let bits = 0;
  for (let remaining = value; remaining > 0n; remaining >>= 1n) bits += 1;
  return bits;
}

function planarAlpCandidateParameters(maxExponent: number): PlanarAlpParameters[] {
  const candidates: PlanarAlpParameters[] = [];
  for (let e = 1; e <= maxExponent; e += 1) {
    for (let f = 0; f < e; f += 1) candidates.push({ e, f, divide: false });
  }
  for (let e = 1; e <= maxExponent; e += 1) candidates.push({ e, f: 0, divide: true });
  return candidates;
}

function planarAlpSampleIndices(valueCount: number): number[] {
  const sampleCount = Math.min(32, valueCount);
  return Array.from({ length: sampleCount }, (_, index) => Math.floor(index * valueCount / sampleCount));
}

function planarAlpSelectParameters(
  values: readonly number[],
  valueBits: 32 | 64,
): PlanarAlpParameters | undefined {
  const sampleIndices = planarAlpSampleIndices(values.length);
  const wordBytes = valueBits / 8;
  let best: PlanarAlpParameters | undefined;
  let bestCost = Number.POSITIVE_INFINITY;
  for (const parameters of planarAlpCandidateParameters(valueBits === 32 ? 10 : 18)) {
    const encoded: bigint[] = [];
    let exceptions = 0;
    for (const index of sampleIndices) {
      const result = planarAlpTryEncode(values[index]!, valueBits, parameters);
      if (result === undefined) exceptions += 1;
      else encoded.push(result);
    }
    if (encoded.length === 0) continue;
    const min = encoded.reduce((left, right) => left < right ? left : right);
    const max = encoded.reduce((left, right) => left > right ? left : right);
    const forBits = Math.max(1, planarAlpBitWidth(max - min));
    let cost = forBits < valueBits
      ? planarAlpPackedBytes(encoded.length, forBits, valueBits) + 4 + wordBytes
      : Number.POSITIVE_INFINITY;
    if (encoded.length > 1) {
      let minDelta: bigint | undefined;
      let maxDelta: bigint | undefined;
      for (let index = 1; index < encoded.length; index += 1) {
        const delta = encoded[index]! - encoded[index - 1]!;
        minDelta = minDelta === undefined || delta < minDelta ? delta : minDelta;
        maxDelta = maxDelta === undefined || delta > maxDelta ? delta : maxDelta;
      }
      const deltaBits = Math.max(1, planarAlpBitWidth(maxDelta! - minDelta!));
      if (deltaBits < valueBits) {
        cost = Math.min(cost,
          planarAlpPackedBytes(encoded.length - 1, deltaBits, valueBits) + 4 + wordBytes * 2);
      }
    }
    cost += exceptions * (wordBytes + 2);
    if (cost < bestCost) {
      best = parameters;
      bestCost = cost;
    }
  }
  return best;
}

function planarAlpIntegerBytes(values: readonly bigint[], valueBits: 32 | 64): Uint8Array {
  const widthBytes = valueBits / 8;
  const bytes = new Uint8Array(values.length * widthBytes);
  for (let index = 0; index < values.length; index += 1) {
    writePlanarLittleEndianWord(bytes, index * widthBytes, widthBytes, values[index]!);
  }
  return bytes;
}

function planarAlpPack(
  values: readonly bigint[],
  packedBits: number,
  valueBits: 32 | 64,
): Uint8Array {
  return encodePlanarChunkedOutOfLineBuffer(
    planarAlpIntegerBytes(values, valueBits),
    values.length,
    valueBits,
    packedBits,
  );
}

function planarAlpDecimalChunk(
  bytes: Uint8Array,
  valueBits: 32 | 64,
): PlanarAlpBuffers {
  const { values } = planarAlpValues(bytes, valueBits);
  const parameters = planarAlpSelectParameters(values, valueBits) ?? { e: 1, f: 0, divide: true };
  const encoded = new Array<bigint>(values.length).fill(0n);
  const exceptionPositions: number[] = [];
  let firstEncodable: bigint | undefined;
  for (let index = 0; index < values.length; index += 1) {
    const value = planarAlpTryEncode(values[index]!, valueBits, parameters);
    if (value === undefined) exceptionPositions.push(index);
    else {
      encoded[index] = value;
      if (firstEncodable === undefined) firstEncodable = value;
    }
  }
  let running = firstEncodable ?? 0n;
  let exceptionIndex = 0;
  for (let index = 0; index < encoded.length; index += 1) {
    if (exceptionPositions[exceptionIndex] === index) {
      encoded[index] = running;
      exceptionIndex += 1;
    } else {
      running = encoded[index]!;
    }
  }

  const widthBytes = valueBits / 8;
  const min = encoded.reduce((left, right) => left < right ? left : right);
  const max = encoded.reduce((left, right) => left > right ? left : right);
  const forBits = Math.max(1, planarAlpBitWidth(max - min));
  const candidates: Array<{ readonly cost: number; readonly packed: Uint8Array; readonly header: Uint8Array }> = [];
  if (forBits < valueBits) {
    const offsets = encoded.map((value) => value - min);
    const header = new Uint8Array(4 + widthBytes);
    header[0] = parameters.divide ? 0x02 : 0;
    header[1] = parameters.e;
    header[2] = parameters.divide ? 0 : parameters.f;
    header[3] = forBits;
    const headerView = new DataView(header.buffer);
    if (valueBits === 32) headerView.setInt32(4, Number(min), true);
    else headerView.setBigInt64(4, min, true);
    const packed = planarAlpPack(offsets, forBits, valueBits);
    candidates.push({ cost: packed.byteLength + header.byteLength, packed, header });
  }

  if (encoded.length > 1) {
    const deltas = encoded.slice(1).map((value, index) => value - encoded[index]!);
    const minDelta = deltas.reduce((left, right) => left < right ? left : right);
    const maxDelta = deltas.reduce((left, right) => left > right ? left : right);
    const deltaBits = Math.max(1, planarAlpBitWidth(maxDelta - minDelta));
    if (deltaBits < valueBits) {
      const offsets = deltas.map((value) => value - minDelta);
      const header = new Uint8Array(4 + widthBytes * 2);
      header[0] = 0x01 | (parameters.divide ? 0x02 : 0);
      header[1] = parameters.e;
      header[2] = parameters.divide ? 0 : parameters.f;
      header[3] = deltaBits;
      const headerView = new DataView(header.buffer);
      if (valueBits === 32) {
        headerView.setInt32(4, Number(encoded[0]!), true);
        headerView.setInt32(4 + widthBytes, Number(minDelta), true);
      } else {
        headerView.setBigInt64(4, encoded[0]!, true);
        headerView.setBigInt64(4 + widthBytes, minDelta, true);
      }
      const packed = planarAlpPack(offsets, deltaBits, valueBits);
      candidates.push({ cost: packed.byteLength + header.byteLength, packed, header });
    }
  }

  let best = candidates[0];
  for (const candidate of candidates.slice(1)) {
    if (best === undefined || candidate.cost < best.cost) best = candidate;
  }
  if (best === undefined) {
    throw new LanceError('INTERNAL_ERROR', 'Planar ALP could not pack its signed integer stream');
  }
  const exceptionPositionBuffer = new Uint8Array(exceptionPositions.length * 2);
  const positionsView = new DataView(exceptionPositionBuffer.buffer);
  for (let index = 0; index < exceptionPositions.length; index += 1) {
    positionsView.setUint16(index * 2, exceptionPositions[index]!, true);
  }
  const rawExceptionValues = exceptionPositions.map((position) =>
    bytes.subarray(position * widthBytes, (position + 1) * widthBytes));
  return [best.packed, best.header, exceptionPositionBuffer, concatBytes(rawExceptionValues)];
}

function planarAlpRdChunk(bytes: Uint8Array): PlanarAlpBuffers | undefined {
  const { words } = planarAlpValues(bytes, 64);
  if (words.length === 0) return undefined;
  const rawBytes = words.length * 8;
  let best: { readonly cost: number; readonly buffers: PlanarAlpBuffers } | undefined;
  for (let rightBits = 8; rightBits <= 56; rightBits += 8) {
    const mask = (1n << BigInt(rightBits)) - 1n;
    const dictionary = [...new Set(words.map((word) => (word >> BigInt(rightBits)) << BigInt(rightBits)))]
      .sort((left, right) => left < right ? -1 : left > right ? 1 : 0);
    const dictionaryIndex = new Map(dictionary.map((word, index) => [word, index]));
    const rightParts = words.map((word) => word & mask);
    const indexBits = planarAlpBitWidth(BigInt(dictionary.length - 1));
    const indices = indexBits === 0
      ? []
      : words.map((word) => BigInt(dictionaryIndex.get((word >> BigInt(rightBits)) << BigInt(rightBits))!));
    const rightBuffer = planarAlpPack(rightParts, rightBits, 64);
    const indexBuffer = indexBits === 0 ? new Uint8Array(0) : planarAlpPack(indices, indexBits, 64);
    const dictionaryBuffer = planarAlpIntegerBytes(dictionary, 64);
    const header = new Uint8Array(8);
    header[0] = 0x04;
    header[1] = rightBits;
    header[2] = indexBits;
    new DataView(header.buffer).setUint32(4, dictionary.length, true);
    const cost = rightBuffer.byteLength + header.byteLength + dictionaryBuffer.byteLength + indexBuffer.byteLength;
    if (cost < rawBytes && cost <= MAX_MINI_BLOCK_BYTES && (best === undefined || cost < best.cost)) {
      best = { cost, buffers: [rightBuffer, header, dictionaryBuffer, indexBuffer] };
    }
  }
  return best?.buffers;
}

function planarAlpChunk(bytes: Uint8Array, valueBits: 32 | 64): PlanarAlpBuffers {
  const decimal = planarAlpDecimalChunk(bytes, valueBits);
  if (valueBits === 32) return decimal;
  const rd = planarAlpRdChunk(bytes);
  const decimalSize = decimal.reduce((size, buffer) => size + buffer.byteLength, 0);
  const rdSize = rd?.reduce((size, buffer) => size + buffer.byteLength, 0);
  return rd !== undefined && rdSize! < decimalSize ? rd : decimal;
}

function makePlanarChunkedAlpValueBuffers(
  logicalType: string,
  values: readonly (Uint8Array | null)[],
  valueBits: 32 | 64,
  hasDefinition: boolean,
  generalCompression?: PlanarGeneralCompressionSettings,
  compressionEncoders?: LanceCompressionEncoders,
): readonly [Uint8Array, Uint8Array] {
  const metadata: Uint8Array[] = [];
  const chunks: Uint8Array[] = [];
  let rowOffset = 0;

  while (rowOffset < values.length) {
    const chunkCount = Math.min(1024, values.length - rowOffset);
    const chunkValues = values.slice(rowOffset, rowOffset + chunkCount);
    const definition = hasDefinition ? new Uint8Array(chunkCount * 2) : undefined;
    if (definition !== undefined) {
      const definitionView = new DataView(definition.buffer);
      for (let index = 0; index < chunkCount; index += 1) {
        definitionView.setUint16(index * 2, chunkValues[index] === null ? 1 : 0, true);
      }
    }

    const flatValueBuffer = planarChunkedValueBuffer(chunkValues, logicalType);
    const encodedBuffers = planarAlpChunk(flatValueBuffer, valueBits);
    const storedBuffers: PlanarAlpBuffers = generalCompression === undefined
      ? encodedBuffers
      : [
        compressLanceBuffer(
          compressionEncoders,
          generalCompression.scheme,
          encodedBuffers[0],
          generalCompression.level,
        ),
        encodedBuffers[1],
        encodedBuffers[2],
        encodedBuffers[3],
      ];
    const headerLength = 2 + (definition === undefined ? 0 : 2) + storedBuffers.length * 4;
    const headerEnd = alignEight(headerLength);
    const bufferOffsets: number[] = [];
    let chunkLength = alignEight(headerEnd + (definition?.byteLength ?? 0));
    for (const buffer of storedBuffers) {
      bufferOffsets.push(chunkLength);
      chunkLength = alignEight(chunkLength + buffer.byteLength);
    }
    if (!Number.isSafeInteger(chunkLength) || chunkLength > 0x8000_0000 ||
      storedBuffers.some((buffer) => buffer.byteLength > 0xffff_ffff) ||
      (definition?.byteLength ?? 0) > 0xffff) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Planar ALP block exceeds its physical size limit');
    }

    const chunk = new Uint8Array(chunkLength);
    chunk.fill(0xfe);
    const chunkView = new DataView(chunk.buffer);
    chunkView.setUint16(0, definition === undefined ? 0 : chunkCount, true);
    let sizeOffset = 2;
    if (definition !== undefined) {
      chunkView.setUint16(sizeOffset, definition.byteLength, true);
      sizeOffset += 2;
    }
    for (const buffer of storedBuffers) {
      chunkView.setUint32(sizeOffset, buffer.byteLength, true);
      sizeOffset += 4;
    }
    if (definition !== undefined) chunk.set(definition, headerEnd);
    for (let index = 0; index < storedBuffers.length; index += 1) {
      chunk.set(storedBuffers[index]!, bufferOffsets[index]!);
    }

    const isLast = rowOffset + chunkCount === values.length;
    const countCode = isLast ? 0 : Math.log2(chunkCount);
    const word = (chunkLength / 8 - 1) * 16 + countCode;
    if (!Number.isSafeInteger(word) || word > 0xffff_ffff) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Planar ALP metadata word exceeds its 32-bit range');
    }
    const metadataWord = new Uint8Array(4);
    new DataView(metadataWord.buffer).setUint32(0, word, true);
    metadata.push(metadataWord);
    chunks.push(chunk);
    rowOffset += chunkCount;
  }

  return [concatBytes(metadata), concatBytes(chunks)];
}

function makePlanarChunkedAlpPage(
  field: LanceFieldDescriptor,
  values: readonly (Uint8Array | null)[],
  generalCompression?: PlanarGeneralCompressionSettings,
  compressionEncoders?: LanceCompressionEncoders,
): ReturnType<typeof makeConstantPage> | undefined {
  const valueBits = field.logicalType === 'float' ? 32 : field.logicalType === 'double' ? 64 : undefined;
  if (values.length === 0 || valueBits === undefined) return undefined;
  if (!planarAlpShouldScan(field, planarChunkedValueBuffer(values, field.logicalType), valueBits)) return undefined;

  const valueCompression = encodeProtoBytes(17, encodeProtoUint(1, BigInt(valueBits)));
  const compression = generalCompression === undefined
    ? valueCompression
    : planarGeneralCompressionEncoding(generalCompression.scheme, valueCompression);
  const hasDefinition = values.some((value) => value === null);
  const valuePlane = planarChunkedValuePlane(compression, values.length, hasDefinition, undefined, 4);
  const denseStructure = encodeProtoUint(1, hasDefinition ? 3n : 1n);
  const structure = encodeProtoBytes(1, denseStructure);
  const [metadata, chunkData] = makePlanarChunkedAlpValueBuffers(
    field.logicalType,
    values,
    valueBits,
    hasDefinition,
    generalCompression,
    compressionEncoders,
  );

  return {
    numRows: BigInt(values.length),
    priority: 0n,
    typeUrl: PLANAR_LAYOUT_TYPE,
    encoding: concatBytes([encodeProtoBytes(1, structure), encodeProtoBytes(2, valuePlane)]),
    buffers: [metadata, chunkData],
  };
}

function makePlanarChunkedAlpCandidates(
  field: LanceFieldDescriptor,
  values: readonly (Uint8Array | null)[],
  compressionEncoders: LanceCompressionEncoders | undefined,
): ReturnType<typeof makeConstantPage>[] {
  const direct = makePlanarChunkedAlpPage(field, values);
  if (direct === undefined) return [];
  const candidates = [direct];
  const generalCompression = planarChunkedGeneralCompressionSettings(field, compressionEncoders);
  if (generalCompression !== undefined) {
    const candidate = makePlanarChunkedAlpPage(field, values, generalCompression, compressionEncoders);
    if (candidate !== undefined) candidates.push(candidate);
  }
  return candidates;
}

function isPlanarIntegerBitpackingType(logicalType: string): boolean {
  return logicalType === 'int8' || logicalType === 'int16' || logicalType === 'int32' || logicalType === 'int64' ||
    logicalType === 'uint8' || logicalType === 'uint16' || logicalType === 'uint32' || logicalType === 'uint64' ||
    logicalType === 'date32:day' || logicalType === 'date64:ms' ||
    logicalType === 'time32:s' || logicalType === 'time32:ms' ||
    logicalType === 'time64:us' || logicalType === 'time64:ns' ||
    logicalType.startsWith('timestamp:') || logicalType.startsWith('duration:');
}

function encodePlanarDenseBitpackedValues(
  values: readonly bigint[],
  packedBits: number,
): Uint8Array {
  const byteLength = Math.ceil(values.length * packedBits / 8);
  if (!Number.isSafeInteger(byteLength)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Planar dense bitpacked values exceed the in-memory writer limit');
  }
  const output = new Uint8Array(byteLength);
  for (let index = 0; index < values.length; index += 1) {
    const value = values[index]!;
    const bitOffset = index * packedBits;
    for (let bit = 0; bit < packedBits; bit += 1) {
      if ((value & (1n << BigInt(bit))) !== 0n) {
        const destinationBit = bitOffset + bit;
        output[Math.floor(destinationBit / 8)]! |= 1 << (destinationBit % 8);
      }
    }
  }
  return output;
}

function encodePlanarIntegerBitpackingBuffer(
  bytes: Uint8Array,
  itemCount: number,
  widthBits: 8 | 16 | 32 | 64,
): Uint8Array | undefined {
  if (itemCount < 1 || itemCount > 1024 || bytes.byteLength !== itemCount * (widthBits / 8)) {
    throw new LanceError('INTERNAL_ERROR', 'Planar IntegerBitpacking input has an invalid shape');
  }
  const widthBytes = widthBits / 8;
  const wordMask = (1n << BigInt(widthBits)) - 1n;
  const words = new Array<bigint>(itemCount);
  for (let index = 0; index < itemCount; index += 1) {
    let word = 0n;
    const offset = index * widthBytes;
    for (let byte = widthBytes - 1; byte >= 0; byte -= 1) {
      word = (word << 8n) | BigInt(bytes[offset + byte]!);
    }
    words[index] = word;
  }

  const frameReference = (referenceValues: readonly bigint[]): bigint => {
    const ordered = [...referenceValues].sort((left, right) => left < right ? -1 : left > right ? 1 : 0);
    const modulus = wordMask + 1n;
    let largestGap = -1n;
    let reference = ordered[0]!;
    for (let index = 0; index < ordered.length; index += 1) {
      const current = ordered[index]!;
      const next = index + 1 < ordered.length ? ordered[index + 1]! : ordered[0]! + modulus;
      const gap = next - current;
      if (gap > largestGap) {
        largestGap = gap;
        reference = next & wordMask;
      }
    }
    return reference;
  };

  let best: Uint8Array | undefined;
  const consider = (mode: 0 | 1, base: bigint, referenceDelta: bigint): void => {
    const residuals: bigint[] = [];
    if (mode === 0) {
      for (const word of words) residuals.push((word - base) & wordMask);
    } else {
      for (let index = 1; index < words.length; index += 1) {
        const delta = (words[index]! - words[index - 1]!) & wordMask;
        residuals.push((delta - referenceDelta) & wordMask);
      }
      if (itemCount === 1024) residuals.push(0n);
    }

    let packedBits = 0;
    for (const residual of residuals) {
      const bits = residual === 0n ? 0 : residual.toString(2).length;
      if (bits > packedBits) packedBits = bits;
    }
    const payload = itemCount === 1024
      ? encodePlanarFastLanesBlock(residuals, widthBits, packedBits)
      : encodePlanarDenseBitpackedValues(residuals, packedBits);
    const referenceCount = mode === 0 ? 1 : 2;
    const buffer = new Uint8Array(widthBytes * (1 + referenceCount) + payload.byteLength);
    writePlanarLittleEndianWord(buffer, 0, widthBytes, (BigInt(packedBits) << 2n) | BigInt(mode));
    writePlanarLittleEndianWord(buffer, widthBytes, widthBytes, base);
    if (mode === 1) writePlanarLittleEndianWord(buffer, widthBytes * 2, widthBytes, referenceDelta);
    buffer.set(payload, widthBytes * (1 + referenceCount));
    if (buffer.byteLength > 8186) return;
    if (best === undefined || buffer.byteLength < best.byteLength) best = buffer;
  };

  consider(0, frameReference(words), 0n);
  if (itemCount > 1) {
    const deltas = new Array<bigint>(itemCount - 1);
    for (let index = 1; index < itemCount; index += 1) {
      deltas[index - 1] = (words[index]! - words[index - 1]!) & wordMask;
    }
    consider(1, words[0]!, frameReference(deltas));
  }
  return best;
}

function makePlanarChunkedIntegerBitpackingPage(
  field: LanceFieldDescriptor,
  values: readonly (Uint8Array | null)[],
  sparseStructure?: Uint8Array,
): ReturnType<typeof makeConstantPage> | undefined {
  if (!planarUsesCurrentCodecs(field) || values.length === 0 ||
      !isPlanarIntegerBitpackingType(field.logicalType)) return undefined;
  const widthBits = primitiveBitWidth(field.logicalType);
  if (![8, 16, 32, 64].includes(widthBits)) return undefined;
  const typedWidth = widthBits as 8 | 16 | 32 | 64;
  const compression = encodeProtoBytes(19, encodeProtoUint(1, BigInt(widthBits)));
  const hasDefinition = values.some((value) => value === null);
  if (sparseStructure !== undefined && hasDefinition) {
    throw new LanceError('INTERNAL_ERROR', 'Sparse Planar IntegerBitpacking values cannot contain definition levels');
  }
  const valuePlane = planarChunkedValuePlane(
    compression,
    sparseStructure === undefined ? values.length : 0,
    hasDefinition,
    undefined,
    1,
    false,
    sparseStructure === undefined,
  );
  const denseStructure = encodeProtoUint(1, hasDefinition ? 3n : 1n);
  const structure = sparseStructure === undefined
    ? encodeProtoBytes(1, denseStructure)
    : encodeProtoBytes(2, sparseStructure);
  const metadata: Uint8Array[] = [];
  const chunks: Uint8Array[] = [];
  let rowOffset = 0;

  while (rowOffset < values.length) {
    const chunkCount = Math.min(1024, values.length - rowOffset);
    const chunkValues = values.slice(rowOffset, rowOffset + chunkCount);
    const definition = hasDefinition ? new Uint8Array(chunkCount * 2) : undefined;
    if (definition !== undefined) {
      const definitionView = new DataView(definition.buffer);
      for (let index = 0; index < chunkCount; index += 1) {
        definitionView.setUint16(index * 2, chunkValues[index] === null ? 1 : 0, true);
      }
    }

    const flatValueBuffer = planarChunkedValueBuffer(chunkValues, field.logicalType);
    const valueBuffer = encodePlanarIntegerBitpackingBuffer(flatValueBuffer, chunkCount, typedWidth);
    if (valueBuffer === undefined) return undefined;
    const headerLength = 2 + (definition === undefined ? 0 : 2) + 4;
    const valueOffset = alignEight(alignEight(headerLength) + (definition?.byteLength ?? 0));
    const chunkLength = alignEight(valueOffset + valueBuffer.byteLength);
    if (!Number.isSafeInteger(chunkLength) || chunkLength > 0x8000_0000 ||
        (definition?.byteLength ?? 0) > 0xffff) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Planar IntegerBitpacking block exceeds its physical size limit');
    }

    const chunk = new Uint8Array(chunkLength);
    const chunkView = new DataView(chunk.buffer);
    chunkView.setUint16(0, definition === undefined ? 0 : chunkCount, true);
    let headerOffset = 2;
    if (definition !== undefined) {
      chunkView.setUint16(headerOffset, definition.byteLength, true);
      headerOffset += 2;
    }
    chunkView.setUint32(headerOffset, valueBuffer.byteLength, true);
    if (definition !== undefined) chunk.set(definition, alignEight(headerLength));
    chunk.set(valueBuffer, valueOffset);

    const isLast = rowOffset + chunkCount === values.length;
    const countCode = isLast ? 0 : Math.log2(chunkCount);
    const word = (chunkLength / 8 - 1) * 16 + countCode;
    if (!Number.isSafeInteger(word) || word > 0xffff_ffff) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Planar Chunked metadata word exceeds its 32-bit range');
    }
    const metadataWord = new Uint8Array(4);
    new DataView(metadataWord.buffer).setUint32(0, word, true);
    metadata.push(metadataWord);
    chunks.push(chunk);
    rowOffset += chunkCount;
  }

  return {
    numRows: BigInt(values.length),
    priority: 0n,
    typeUrl: PLANAR_LAYOUT_TYPE,
    encoding: concatBytes([encodeProtoBytes(1, structure), encodeProtoBytes(2, valuePlane)]),
    buffers: [concatBytes(metadata), concatBytes(chunks)],
  };
}

interface PlanarVariableDictionaryOffsetCandidate {
  readonly compression: Uint8Array;
  readonly buffer: Uint8Array;
}

function makePlanarVariableDictionaryOffsetCandidates(
  values: readonly Uint8Array[],
  offsetBits: 32 | 64,
): PlanarVariableDictionaryOffsetCandidate[] {
  const width = offsetBits / 8;
  const byteLength = (values.length + 1) * width;
  if (!Number.isSafeInteger(byteLength) || byteLength > 0xffff_ffff) return [];
  const offsets = new Uint8Array(byteLength);
  const view = new DataView(offsets.buffer);
  const maxOffset = offsetBits === 32 ? 0x7fff_ffff : Number.MAX_SAFE_INTEGER;
  let offset = 0;
  for (let index = 0; index < values.length; index += 1) {
    offset += values[index]!.byteLength;
    if (!Number.isSafeInteger(offset) || offset > maxOffset) return [];
    if (offsetBits === 32) view.setUint32((index + 1) * width, offset, true);
    else view.setBigUint64((index + 1) * width, BigInt(offset), true);
  }
  // Dictionary values are buffer-backed and require flat offsets.
  return [{ compression: encodeProtoBytes(1, encodeProtoUint(1, BigInt(offsetBits))), buffer: offsets }];
}

function makePlanarVariableDictionaryBuffer(
  values: readonly Uint8Array[],
  offsetBits: 32 | 64,
  encodedOffsets: Uint8Array,
): Uint8Array | undefined {
  const offsetWidth = offsetBits / 8;
  const headerBytes = offsetWidth * 2;
  const bytesStart = headerBytes + encodedOffsets.byteLength;
  let dataLength = 0;
  for (const value of values) {
    dataLength += value.byteLength;
    if (!Number.isSafeInteger(dataLength)) return undefined;
  }
  const bufferLength = bytesStart + dataLength;
  if (!Number.isSafeInteger(bufferLength) || bufferLength > 0xffff_ffff || bytesStart > 0xffff_ffff ||
      (offsetBits === 32 && (bytesStart > 0x7fff_ffff || dataLength > 0x7fff_ffff))) {
    return undefined;
  }

  const buffer = new Uint8Array(bufferLength);
  const view = new DataView(buffer.buffer);
  if (offsetBits === 32) {
    view.setUint32(0, offsetBits, true);
    view.setUint32(offsetWidth, bytesStart, true);
  } else {
    view.setBigUint64(0, BigInt(offsetBits), true);
    view.setBigUint64(offsetWidth, BigInt(bytesStart), true);
  }
  buffer.set(encodedOffsets, headerBytes);
  let dataOffset = bytesStart;
  for (const value of values) {
    buffer.set(value, dataOffset);
    dataOffset += value.byteLength;
  }
  return buffer;
}

type PlanarDictionaryOrderKey = string | bigint;

function planarDictionaryUnsignedWord(value: Uint8Array, widthBits: number): bigint {
  if (![8, 16, 32, 64, 128].includes(widthBits) || value.byteLength !== widthBits / 8) {
    throw new LanceError('INTERNAL_ERROR', 'Chunked dictionary value width does not match its type');
  }
  let integer = 0n;
  for (let byte = value.byteLength - 1; byte >= 0; byte -= 1) {
    integer = (integer << 8n) | BigInt(value[byte]!);
  }
  return integer;
}

function planarDictionaryOrderKey(
  field: LanceFieldDescriptor,
  value: Uint8Array,
): PlanarDictionaryOrderKey | undefined {
  if (isVariableWidthType(field.logicalType)) return miniBlockDictionaryKey(value);
  if (field.logicalType === 'bool') {
    if (value.byteLength !== 1 || value[0]! > 1) {
      throw new LanceError('INTERNAL_ERROR', 'Chunked dictionary boolean value is not normalized');
    }
    return BigInt(value[0]!);
  }
  const valueBits = primitiveBitWidth(field.logicalType);
  if (![8, 16, 32, 64, 128].includes(valueBits)) return undefined;
  return planarDictionaryUnsignedWord(value, valueBits);
}

function comparePlanarDictionaryOrderKeys(
  left: PlanarDictionaryOrderKey,
  right: PlanarDictionaryOrderKey,
): number {
  if (typeof left === 'string' && typeof right === 'string') {
    return left < right ? -1 : left > right ? 1 : 0;
  }
  if (typeof left !== 'bigint' || typeof right !== 'bigint') {
    throw new LanceError('INTERNAL_ERROR', 'Chunked dictionary order keys use different scalar types');
  }
  return left < right ? -1 : left > right ? 1 : 0;
}

function makePlanarChunkedDictionaryItemCandidates(
  field: LanceFieldDescriptor,
  dictionaryValues: readonly Uint8Array[],
): PlanarDictionaryItemCandidate[] {
  const dictionaryCandidates: PlanarDictionaryItemCandidate[] = [];
  if (isVariableWidthType(field.logicalType)) {
    const offsetBits = variableOffsetBits(field.logicalType);
    for (const offsets of makePlanarVariableDictionaryOffsetCandidates(dictionaryValues, offsetBits)) {
      const dictionaryBuffer = makePlanarVariableDictionaryBuffer(dictionaryValues, offsetBits, offsets.buffer);
      if (dictionaryBuffer === undefined) continue;
      dictionaryCandidates.push({
        compression: encodeProtoBytes(2, encodeProtoBytes(1, offsets.compression)),
        buffer: dictionaryBuffer,
      });
    }
    if (dictionaryValues.length === 1) {
      dictionaryCandidates.push({
        compression: encodeProtoBytes(3, encodeProtoBytes(1, dictionaryValues[0]!)),
        buffer: new Uint8Array(0),
      });
    }
    return dictionaryCandidates;
  }

  const valueBits = field.logicalType === 'bool' ? 1 : primitiveBitWidth(field.logicalType);
  const dictionaryBuffer = planarChunkedValueBuffer(dictionaryValues, field.logicalType);
  dictionaryCandidates.push({
    compression: encodeProtoBytes(1, encodeProtoUint(1, BigInt(valueBits))),
    buffer: dictionaryBuffer,
  });

  if (dictionaryValues.length === 1) {
    dictionaryCandidates.push({
      compression: encodeProtoBytes(3, encodeProtoBytes(1, dictionaryValues[0]!)),
      buffer: new Uint8Array(0),
    });
  }

  if ((valueBits === 16 || valueBits === 32 || valueBits === 64) &&
      planarByteStreamSplitShouldUse(field, dictionaryValues, valueBits)) {
    dictionaryCandidates.push({
      compression: planarByteStreamSplit(valueBits),
      buffer: encodePlanarByteStreamSplitDictionaryBuffer(
        dictionaryValues,
        valueBits as 16 | 32 | 64,
      ),
    });
  }

  // Lance's bitpacking codecs accept words up to 64 bits. Wider decimals use
  // the flat dictionary representation for compatibility with native readers.
  if (valueBits === 8 || valueBits === 16 || valueBits === 32 || valueBits === 64) {
    const packedBits = planarChunkedPackedBitWidth(dictionaryValues, valueBits);
    if (packedBits !== undefined && packedBits > 0 && packedBits < valueBits) {
      dictionaryCandidates.push({
        compression: encodeProtoBytes(5, encodeProtoUint(1, BigInt(valueBits))),
        buffer: encodePlanarDictionaryInlineBitpackingBuffer(dictionaryValues, valueBits, packedBits),
      });
      dictionaryCandidates.push({
        compression: planarOutOfLineBitpacking(valueBits, packedBits),
        buffer: encodePlanarChunkedOutOfLineBuffer(
          dictionaryBuffer,
          dictionaryValues.length,
          valueBits,
          packedBits,
        ),
      });
    }
  }
  return dictionaryCandidates;
}

function makePlanarChunkedDictionaryPageForOrder(
  field: LanceFieldDescriptor,
  dictionaryValues: readonly Uint8Array[],
  indexValues: readonly (Uint8Array | null)[],
  sparseStructure: Uint8Array | undefined,
  compressionEncoders: LanceCompressionEncoders | undefined,
): ReturnType<typeof makeConstantPage> | undefined {
  const dictionaryCandidates = makePlanarChunkedDictionaryItemCandidates(field, dictionaryValues);
  const dictionaryCompression = planarDictionaryValuesCompressionSettings(field);
  if (dictionaryCompression !== undefined && compressionEncoders !== undefined) {
    const encoder = dictionaryCompression.scheme === 'lz4'
      ? compressionEncoders.lz4
      : compressionEncoders.zstd;
    if (encoder !== undefined) {
      for (const candidate of [...dictionaryCandidates]) {
        if (candidate.generalCompressionAllowed === false || candidate.buffer.byteLength === 0) continue;
        dictionaryCandidates.push({
          compression: planarGeneralCompressionEncoding(dictionaryCompression.scheme, candidate.compression),
          buffer: compressLanceBuffer(
            compressionEncoders,
            dictionaryCompression.scheme,
            candidate.buffer,
            dictionaryCompression.level,
          ),
        });
      }
    }
  }

  const indexField: LanceFieldDescriptor = { ...field, logicalType: 'uint32' };
  const packedBits = planarChunkedPackedBitWidth(indexValues, 32);
  let bestPage: ReturnType<typeof makeConstantPage> | undefined;
  for (const itemCandidate of dictionaryCandidates) {
    const dictionary = { compression: itemCandidate.compression, numItems: dictionaryValues.length };
    const indexPages = makePlanarChunkedPrimitiveCandidates(
      indexField,
      indexValues,
      undefined,
      dictionary,
      sparseStructure,
      undefined,
      compressionEncoders,
    );
    if (packedBits !== undefined) {
      indexPages.push(...makePlanarChunkedPrimitiveCandidates(
        indexField,
        indexValues,
        packedBits,
        dictionary,
        sparseStructure,
        undefined,
        compressionEncoders,
      ));
    }
    for (const indexPage of indexPages) {
      const candidate = {
        ...indexPage,
        buffers: [...indexPage.buffers, itemCandidate.buffer],
      };
      bestPage = bestPage === undefined ? candidate : choosePlanarPage(bestPage, candidate);
    }
    for (const rleIndexPage of makePlanarChunkedRleCandidates(
      indexField,
      indexValues,
      sparseStructure,
      dictionary,
      compressionEncoders,
    )) {
      const candidate = {
        ...rleIndexPage,
        buffers: [...rleIndexPage.buffers, itemCandidate.buffer],
      };
      bestPage = bestPage === undefined ? candidate : choosePlanarPage(bestPage, candidate);
    }
  }
  return bestPage;
}

function makePlanarChunkedDictionaryPage(
  field: LanceFieldDescriptor,
  values: readonly (Uint8Array | null)[],
  sparseStructure?: Uint8Array,
  compressionEncoders?: LanceCompressionEncoders,
): ReturnType<typeof makeConstantPage> | undefined {
  if (planarPcodecSettings(field, field.logicalType) !== undefined) return undefined;
  const settings = lanceDictionarySettings(field);
  const maxDictionaryItems = lanceDictionaryCardinalityLimit(values.length, settings);
  if (values.length < settings.minimumValues || maxDictionaryItems === 0) return undefined;

  const dictionaryValues: Uint8Array[] = [];
  const dictionaryIndices = new Map<string, number>();
  const rowDictionaryIndices = new Array<number | null>(values.length).fill(null);
  let dictionaryByteLength = 0;
  const maxDictionaryBytes = 8 * 1024 * 1024;

  for (let row = 0; row < values.length; row += 1) {
    const value = values[row]!;
    if (value === null) continue;
    const key = miniBlockDictionaryKey(value);
    let index = dictionaryIndices.get(key);
    if (index === undefined) {
      if (dictionaryValues.length >= maxDictionaryItems) return undefined;
      dictionaryByteLength += value.byteLength;
      if (!Number.isSafeInteger(dictionaryByteLength) || dictionaryByteLength > maxDictionaryBytes) {
        return undefined;
      }
      index = dictionaryValues.length;
      dictionaryIndices.set(key, index);
      dictionaryValues.push(value);
    }
    rowDictionaryIndices[row] = index;
  }

  if (dictionaryValues.length === 0 || dictionaryValues.length >= values.length) return undefined;
  const rawPage = makePlanarChunkedPrimitivePage(
    field,
    values,
    undefined,
    undefined,
    sparseStructure,
  );

  const dictionaryOrders: Array<{
    readonly values: readonly Uint8Array[];
    readonly originalToOrderedIndex: readonly number[];
  }> = [{
    values: dictionaryValues,
    originalToOrderedIndex: dictionaryValues.map((_, index) => index),
  }];
  const sortedEntries = dictionaryValues.map((value, originalIndex) => ({
    value,
    originalIndex,
    sortKey: planarDictionaryOrderKey(field, value),
  }));
  if (sortedEntries.every((entry) => entry.sortKey !== undefined)) {
    const sortableEntries = sortedEntries as Array<{
      readonly value: Uint8Array;
      readonly originalIndex: number;
      readonly sortKey: PlanarDictionaryOrderKey;
    }>;
    sortableEntries.sort((left, right) =>
      comparePlanarDictionaryOrderKeys(left.sortKey, right.sortKey) ||
      left.originalIndex - right.originalIndex);
    if (sortableEntries.some((entry, index) => entry.originalIndex !== index)) {
      const originalToOrderedIndex = new Array<number>(dictionaryValues.length);
      sortableEntries.forEach((entry, index) => {
        originalToOrderedIndex[entry.originalIndex] = index;
      });
      dictionaryOrders.push({
        values: sortableEntries.map((entry) => entry.value),
        originalToOrderedIndex,
      });
    }
  }

  let bestPage: ReturnType<typeof makeConstantPage> | undefined;
  for (const order of dictionaryOrders) {
    const indexValues = rowDictionaryIndices.map((originalIndex) => {
      if (originalIndex === null && sparseStructure === undefined) return null;
      const encodedIndex = new Uint8Array(4);
      new DataView(encodedIndex.buffer).setUint32(
        0,
        originalIndex === null ? 0 : order.originalToOrderedIndex[originalIndex]!,
        true,
      );
      return encodedIndex;
    });
    const candidate = makePlanarChunkedDictionaryPageForOrder(
      field,
      order.values,
      indexValues,
      sparseStructure,
      compressionEncoders,
    );
    if (candidate !== undefined &&
        !planarDictionaryMeetsSizeRatio(candidate, rawPage, settings.sizeRatio)) continue;
    bestPage = bestPage === undefined
      ? candidate
      : choosePlanarPage(bestPage, candidate);
  }
  return bestPage;
}

function alignSixtyFour(value: bigint): bigint {
  return ((value + 63n) / 64n) * 64n;
}

function serializedPlanarPageSize(page: ReturnType<typeof makeConstantPage>): bigint {
  const offsets: bigint[] = [];
  const sizes: bigint[] = [];
  let dataEnd = 0n;
  for (const buffer of page.buffers) {
    dataEnd = alignSixtyFour(dataEnd);
    offsets.push(dataEnd);
    sizes.push(BigInt(buffer.byteLength));
    dataEnd += BigInt(buffer.byteLength);
  }
  const any = concatBytes([
    encodeProtoString(1, page.typeUrl),
    encodeProtoBytes(2, page.encoding),
  ]);
  const direct = encodeProtoBytes(1, any);
  const location = encodeProtoBytes(2, direct);
  const metadata = concatBytes([
    encodePackedUint64(1, offsets),
    encodePackedUint64(2, sizes),
    page.numRows === 0n ? new Uint8Array(0) : encodeProtoUint(3, page.numRows),
    encodeProtoBytes(4, location),
  ]);
  return alignSixtyFour(dataEnd) + BigInt(metadata.byteLength);
}

function choosePlanarPage(
  existing: ReturnType<typeof makeConstantPage>,
  chunked: ReturnType<typeof makeConstantPage> | undefined,
): ReturnType<typeof makeConstantPage> {
  if (chunked !== undefined && serializedPlanarPageSize(chunked) < serializedPlanarPageSize(existing)) {
    return chunked;
  }
  return existing;
}

function makePlanarFlatColumnPages(
  field: LanceFieldDescriptor,
  values: readonly LancePrimitiveValue[],
  compressionEncoders?: LanceCompressionEncoders,
): LanceColumnWriteInputShape {
  if (values.length === 0) return { pages: [] };
  if (isNullType(field.logicalType)) {
    if (values.some((value) => value !== null)) {
      throw new LanceError('INVALID_ARGUMENT', 'Null fields can contain only null values');
    }
    const structure = encodeProtoBytes(1, encodeProtoBytes(1, new Uint8Array(0)));
    const valuePlane = encodeProtoBytes(2, encodeProtoBytes(4, new Uint8Array(0)));
    return {
      pages: splitConstantPage({
        numRows: BigInt(values.length),
        priority: 0n,
        typeUrl: PLANAR_LAYOUT_TYPE,
        encoding: concatBytes([structure, valuePlane]),
        buffers: [],
      }),
    };
  }
  const hasNullValue = values.some((value) => value === null);
  if (hasNullValue && !field.nullable) {
    throw new LanceError('INVALID_ARGUMENT', `Field ${field.id} is not nullable`);
  }

  const variable = isVariableWidthType(field.logicalType);
  const encoded = values.map((value) => value === null
    ? null
    : variable ? encodeVariableScalar(value, field.logicalType) : encodeScalar(value, field.logicalType));
  const generalCompressionCandidates = variable
    ? planarGeneralCompressionCandidates(
      field,
      encoded.filter((value): value is Uint8Array => value !== null),
      compressionEncoders,
    )
    : [];
  const rows = BigInt(values.length);
  const hasNull = encoded.some((value) => value === null);
  const pcodecSettings = planarPcodecSettings(field, field.logicalType);
  if (pcodecSettings !== undefined) {
    const denseStructure = encodeProtoUint(1, hasNull ? 3n : 1n);
    const structure = encodeProtoBytes(1, denseStructure);
    const first = encoded[0]!;
    if (!hasNull && first !== null && first.byteLength <= 32 &&
      encoded.every((value) => value !== null && bytesEqual(value, first))) {
      const valuePlane = encodeProtoBytes(3, encodeProtoBytes(1, first));
      return {
        pages: splitConstantPage({
          numRows: rows,
          priority: 0n,
          typeUrl: PLANAR_LAYOUT_TYPE,
          encoding: concatBytes([encodeProtoBytes(1, structure), encodeProtoBytes(2, valuePlane)]),
          buffers: [],
        }),
      };
    }
    const flatChunked = makePlanarChunkedPrimitivePage(field, encoded);
    const pcodec = makePlanarChunkedPcodecPage(
      field,
      encoded,
      field.logicalType,
      pcodecSettings.width,
      pcodecSettings.compressionLevel,
    );
    const selected = pcodec === undefined ? flatChunked : choosePlanarPage(flatChunked, pcodec);
    return { pages: [selected] };
  }
  const fsst = variable
    ? createFsstEncoder(encoded.filter((value): value is Uint8Array => value !== null))
    : undefined;
  let sparseCandidate: ReturnType<typeof makeConstantPage> | undefined;
  let denseChunkedCandidate: ReturnType<typeof makeConstantPage> | undefined;
  const bestChunkedCandidate = (): ReturnType<typeof makeConstantPage> => {
    if (denseChunkedCandidate !== undefined) return denseChunkedCandidate;
    for (const candidate of makePlanarChunkedPrimitiveCandidates(
      field,
      encoded,
      undefined,
      undefined,
      undefined,
      undefined,
      compressionEncoders,
    )) {
      denseChunkedCandidate = denseChunkedCandidate === undefined
        ? candidate
        : choosePlanarPage(denseChunkedCandidate, candidate);
    }
    for (const candidate of makePlanarChunkedByteStreamSplitCandidates(
      field,
      encoded,
      undefined,
      compressionEncoders,
    )) {
      denseChunkedCandidate = choosePlanarPage(denseChunkedCandidate!, candidate);
    }
    if (fsst !== undefined) {
      for (const candidate of makePlanarChunkedPrimitiveCandidates(
        field,
        encoded,
        undefined,
        undefined,
        undefined,
        fsst,
        compressionEncoders,
      )) {
        denseChunkedCandidate = choosePlanarPage(denseChunkedCandidate!, candidate);
      }
    }
    const widthBits = variable || field.logicalType === 'bool'
      ? undefined
      : primitiveBitWidth(field.logicalType);
    if (widthBits !== undefined) {
      const packedBits = planarChunkedPackedBitWidth(encoded, widthBits);
      if (packedBits !== undefined) {
        for (const candidate of makePlanarChunkedPrimitiveCandidates(
          field,
          encoded,
          packedBits,
          undefined,
          undefined,
          undefined,
          compressionEncoders,
        )) {
          denseChunkedCandidate = choosePlanarPage(denseChunkedCandidate!, candidate);
        }
      }
    }
    const dictionaryCandidate = makePlanarChunkedDictionaryPage(
      field,
      encoded,
      undefined,
      compressionEncoders,
    );
    if (dictionaryCandidate !== undefined) {
      denseChunkedCandidate = choosePlanarPage(denseChunkedCandidate!, dictionaryCandidate);
    }
    for (const rleCandidate of makePlanarChunkedRleCandidates(
      field,
      encoded,
      undefined,
      undefined,
      compressionEncoders,
    )) {
      denseChunkedCandidate = choosePlanarPage(denseChunkedCandidate!, rleCandidate);
    }
    const integerBitpackingCandidate = makePlanarChunkedIntegerBitpackingPage(field, encoded);
    if (integerBitpackingCandidate !== undefined) {
      denseChunkedCandidate = choosePlanarPage(denseChunkedCandidate!, integerBitpackingCandidate);
    }
    for (const alpCandidate of makePlanarChunkedAlpCandidates(field, encoded, compressionEncoders)) {
      denseChunkedCandidate = choosePlanarPage(denseChunkedCandidate!, alpCandidate);
    }
    return denseChunkedCandidate!;
  };
  if (hasNull) {
    sparseCandidate = makeSparsePlanarPrimitivePage(
      field,
      encoded,
      generalCompressionCandidates,
      compressionEncoders,
    );
    if (sparseCandidate !== undefined && generalCompressionCandidates.length === 0 && !variable) {
      return { pages: [choosePlanarPage(sparseCandidate, bestChunkedCandidate())] };
    }
  }
  const layers = [hasNull ? 3n : 1n];
  const denseStructure = concatBytes(layers.map((layer) => encodeProtoUint(1, layer)));
  const structure = encodeProtoBytes(1, denseStructure);
  const first = encoded[0]!;
  const nonNullEncoded = encoded.filter((value): value is Uint8Array => value !== null);
  if (!variable && !hasNull && first !== null && first.byteLength <= 32 &&
    encoded.every((value) => value !== null && bytesEqual(value, first))) {
    const constant = encodeProtoBytes(1, first);
    const valuePlane = encodeProtoBytes(3, constant);
    return {
      pages: splitConstantPage({
        numRows: rows,
        priority: 0n,
        typeUrl: PLANAR_LAYOUT_TYPE,
        encoding: concatBytes([encodeProtoBytes(1, structure), encodeProtoBytes(2, valuePlane)]),
        buffers: [],
      }),
    };
  }

  const repeatedVariableScalar = variable && nonNullEncoded.length > 0 &&
    nonNullEncoded.every((value) => bytesEqual(value, nonNullEncoded[0]!)) &&
    planarVariableConstantFits(field.logicalType, nonNullEncoded.length, nonNullEncoded[0]!);
  if (repeatedVariableScalar) {
    const controlWordBytes = hasNull ? 1 : 0;
    const controls = new Uint8Array(values.length * controlWordBytes);
    if (hasNull) {
      for (let row = 0; row < values.length; row += 1) {
        controls[row] = encoded[row] === null ? 1 : 0;
      }
    }
    const valuePlane = planarVariableConstantValuePlane(
      values.length,
      nonNullEncoded[0]!,
      hasNull ? 1 : 0,
      true,
    );
    return {
      pages: [{
        numRows: rows,
        priority: 0n,
        typeUrl: PLANAR_LAYOUT_TYPE,
        encoding: concatBytes([encodeProtoBytes(1, structure), encodeProtoBytes(2, valuePlane)]),
        buffers: [controls],
      }],
    };
  }

  const chunkedCandidate = bestChunkedCandidate();

  if (variable) {
    const [data, index] = makePlanarVariableBuffers(encoded, field.logicalType, hasNull ? 1 : 0);
    const valuePlane = planarVariableZippedValuePlane(values.length, field.logicalType, hasNull ? 1 : 0, undefined, undefined, true);
    const zippedPage = {
        numRows: rows,
        priority: 0n,
        typeUrl: PLANAR_LAYOUT_TYPE,
        encoding: concatBytes([encodeProtoBytes(1, structure), encodeProtoBytes(2, valuePlane)]),
        buffers: [data, index],
      };
    let selected = choosePlanarPage(zippedPage, chunkedCandidate);
    if (fsst !== undefined) {
      const [compressedData, compressedIndex] = makePlanarVariableBuffers(
        encoded,
        field.logicalType,
        hasNull ? 1 : 0,
        fsst,
      );
      const compressedValuePlane = planarVariableZippedValuePlane(
        values.length,
        field.logicalType,
        hasNull ? 1 : 0,
        fsst,
        undefined,
        true,
      );
      selected = choosePlanarPage(selected, {
        numRows: rows,
        priority: 0n,
        typeUrl: PLANAR_LAYOUT_TYPE,
        encoding: concatBytes([
          encodeProtoBytes(1, structure),
          encodeProtoBytes(2, compressedValuePlane),
        ]),
        buffers: [compressedData, compressedIndex],
      });
    }
    for (const generalCompression of generalCompressionCandidates) {
      const [generalData, generalIndex] = makePlanarVariableBuffers(
        encoded,
        field.logicalType,
        hasNull ? 1 : 0,
        undefined,
        generalCompression,
        compressionEncoders,
      );
      const generalValuePlane = planarVariableZippedValuePlane(
        values.length,
        field.logicalType,
        hasNull ? 1 : 0,
        undefined,
        generalCompression,
        true,
      );
      selected = choosePlanarPage(selected, {
        numRows: rows,
        priority: 0n,
        typeUrl: PLANAR_LAYOUT_TYPE,
        encoding: concatBytes([
          encodeProtoBytes(1, structure),
          encodeProtoBytes(2, generalValuePlane),
        ]),
        buffers: [generalData, generalIndex],
      });
    }
    const fixedLength = planarUsesCurrentCodecs(field)
      ? planarFixedLengthVariableByteLength(field.logicalType, nonNullEncoded)
      : undefined;
    if (fixedLength !== undefined) {
      const controlWordBytes = hasNull ? 1 : 0;
      const rowStride = controlWordBytes + fixedLength;
      const bufferLength = values.length * rowStride;
      if (Number.isSafeInteger(bufferLength) && bufferLength <= 0xffff_ffff) {
        const fixedLengthData = new Uint8Array(bufferLength);
        for (let row = 0; row < values.length; row += 1) {
          const value = encoded[row]!;
          const offset = row * rowStride;
          if (controlWordBytes > 0) fixedLengthData[offset] = value === null ? 1 : 0;
          if (value !== null) fixedLengthData.set(value, offset + controlWordBytes);
        }
        const fixedLengthValuePlane = planarFixedLengthVariableZippedValuePlane(
          values.length,
          field.logicalType,
          fixedLength,
          hasNull ? 1 : 0,
          true,
        );
        selected = choosePlanarPage(selected, {
          numRows: rows,
          priority: 0n,
          typeUrl: PLANAR_LAYOUT_TYPE,
          encoding: concatBytes([
            encodeProtoBytes(1, structure),
            encodeProtoBytes(2, fixedLengthValuePlane),
          ]),
          buffers: [fixedLengthData],
        });
      }
      for (const generalCompression of generalCompressionCandidates) {
        const [generalData, generalIndex] = makePlanarVariableBuffers(
          encoded,
          field.logicalType,
          hasNull ? 1 : 0,
          undefined,
          generalCompression,
          compressionEncoders,
        );
        const generalValuePlane = planarFixedLengthVariableGeneralZippedValuePlane(
          values.length,
          field.logicalType,
          fixedLength,
          generalCompression,
          hasNull ? 1 : 0,
          true,
        );
        selected = choosePlanarPage(selected, {
          numRows: rows,
          priority: 0n,
          typeUrl: PLANAR_LAYOUT_TYPE,
          encoding: concatBytes([
            encodeProtoBytes(1, structure),
            encodeProtoBytes(2, generalValuePlane),
          ]),
          buffers: [generalData, generalIndex],
        });
      }
    }
    if (sparseCandidate !== undefined) {
      selected = choosePlanarPage(selected, sparseCandidate);
    }
    return { pages: [selected] };
  }

  const bitsPerValue = field.logicalType === 'bool' ? 8 : primitiveBitWidth(field.logicalType);
  if (!Number.isSafeInteger(bitsPerValue) || bitsPerValue <= 0 ||
      bitsPerValue > 0xffff_ffff || bitsPerValue % 8 !== 0) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Lance 2.3 zipped primitive width must fit a byte-aligned uint32');
  }
  const valueWidth = bitsPerValue / 8;
  const controlWordBytes = hasNull ? 1 : 0;
  const rowStride = controlWordBytes + valueWidth;
  const bufferLength = values.length * rowStride;
  if (!Number.isSafeInteger(bufferLength) || bufferLength > 0xffff_ffff) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Lance 2.3 primitive page exceeds the in-memory writer limit');
  }
  const flat = encodeProtoUint(1, BigInt(bitsPerValue));
  const compression = encodeProtoBytes(1, flat);
  const zipped = concatBytes([
    encodeProtoBytes(1, compression),
    ...planarZipLevels(hasNull ? 1 : 0, true),
    encodeProtoUint(3, BigInt(bitsPerValue)),
    encodeProtoUint(5, rows),
    encodeProtoUint(6, rows),
  ]);
  const valuePlane = encodeProtoBytes(2, zipped);
  const data = new Uint8Array(bufferLength);
  const view = new DataView(data.buffer);
  for (let row = 0; row < values.length; row += 1) {
    const value = encoded[row]!;
    let offset = row * rowStride;
    if (hasNull) {
      view.setUint8(offset, value === null ? 1 : 0);
      offset += 1;
    }
    if (value !== null) data.set(value, offset);
  }
  const zippedPage = {
      numRows: rows,
      priority: 0n,
      typeUrl: PLANAR_LAYOUT_TYPE,
      encoding: concatBytes([encodeProtoBytes(1, structure), encodeProtoBytes(2, valuePlane)]),
      buffers: [data],
    };
  return { pages: [choosePlanarPage(zippedPage, chunkedCandidate)] };
}

const MIN_FULL_ZIP_GENERAL_COMPRESSION_BYTES = 32 * 1024;

type FullZipPackedStructCompression =
  | { readonly kind: 'fsst'; readonly encoder: FsstEncoder }
  | { readonly kind: 'general'; readonly settings: PlanarGeneralCompressionSettings };

interface FullZipPackedStructFieldWrite {
  readonly field: LanceFieldDescriptor;
  readonly kind: 'fixed' | 'variable';
  readonly bits: number;
  readonly valueEncoding: Uint8Array;
  readonly compression?: FullZipPackedStructCompression;
  readonly children?: readonly FullZipPackedStructFieldWrite[];
  readonly fixedSizeList?: {
    readonly dimensions: readonly number[];
    readonly itemType: string;
    readonly hasValidityByLayer: readonly boolean[];
    readonly rowBytes: number;
  };
}

function packedStructFullZipFieldDescriptor(field: FullZipPackedStructFieldWrite): Uint8Array {
  return encodeProtoBytes(1, concatBytes([
    encodeProtoBytes(1, field.valueEncoding),
    encodeProtoUint(field.kind === 'fixed' ? 2 : 3, BigInt(field.bits)),
  ]));
}

function fullZipPackedStructFixedSizeListWrite(
  field: LanceFieldDescriptor,
  generalCompression?: PlanarGeneralCompressionSettings,
): FullZipPackedStructFieldWrite {
  const { dimensions, itemType } = fixedSizeListShape(field.logicalType);
  if (isVariableWidthType(itemType)) {
    throw new LanceError(
      'UNSUPPORTED_FEATURE',
      'Packed Struct FixedSizeList children require fixed-width primitive items',
    );
  }
  const hasValidityByLayer = fixedSizeListItemNullability(
    field.logicalType,
    field.metadata,
    'INVALID_ARGUMENT',
  );
  // Native FullZip readers require byte-aligned values when unzipping validity.
  if (itemType === 'bool' && hasValidityByLayer.some(Boolean)) {
    throw new LanceError(
      'UNSUPPORTED_FEATURE',
      'Packed Struct FullZip Boolean tensors require non-nullable items',
    );
  }
  let itemCount = 1;
  let validityBytes = 0;
  for (let layer = 0; layer < dimensions.length; layer += 1) {
    itemCount *= dimensions[layer]!;
    if (!Number.isSafeInteger(itemCount)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Packed Struct FixedSizeList exceeds the runtime size limit');
    }
    if (hasValidityByLayer[layer]) validityBytes += Math.ceil(itemCount / 8);
  }
  if (itemType === 'bool' && itemCount % 8 !== 0) {
    throw new LanceError(
      'UNSUPPORTED_FEATURE',
      'Packed Struct FullZip boolean FixedSizeList dimensions must be byte aligned',
    );
  }
  const valueBytes = itemType === 'bool'
    ? itemCount / 8
    : isNullType(itemType) ? 0 : itemCount * primitiveByteWidth(itemType);
  const rowBytes = validityBytes + valueBytes;
  const bits = rowBytes * 8;
  if (!Number.isSafeInteger(bits) || bits <= 0 || bits > 0xffff_ffff) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Packed Struct FixedSizeList row width is outside the stable format range');
  }
  const leafEncoding = isNullType(itemType)
    ? encodeProtoBytes(3, new Uint8Array(0))
    : encodeProtoBytes(1, encodeProtoUint(1, BigInt(primitiveBitWidth(itemType))));
  const fixedSizeListEncoding = stableFixedSizeListCompression(dimensions, hasValidityByLayer, leafEncoding);
  return {
    field,
    kind: generalCompression === undefined ? 'fixed' : 'variable',
    bits: generalCompression === undefined ? bits : 32,
    valueEncoding: generalCompression === undefined
      ? fixedSizeListEncoding
      : planarGeneralCompressionEncoding(generalCompression.scheme, fixedSizeListEncoding),
    ...(generalCompression === undefined
      ? {}
      : { compression: { kind: 'general' as const, settings: generalCompression } }),
    fixedSizeList: { dimensions, itemType, hasValidityByLayer, rowBytes },
  };
}

function fullZipPackedStructFieldWrite(
  field: LanceFieldDescriptor,
  childrenByParent: ReadonlyMap<number, readonly LanceFieldDescriptor[]>,
  depth = 0,
  compressionByField: ReadonlyMap<number, FullZipPackedStructCompression> = new Map(),
): FullZipPackedStructFieldWrite {
  if (depth > 32) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Packed Struct nesting exceeds the supported depth');
  }
  if (field.kind === 'parent' && field.logicalType === 'struct') {
    const children = (childrenByParent.get(field.id) ?? []).map((child) =>
      fullZipPackedStructFieldWrite(child, childrenByParent, depth + 1, compressionByField));
    if (children.length === 0) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Packed Struct writing requires at least one child field');
    }
    const hasVariableChildren = children.some((child) => child.kind === 'variable');
    const fixedBits = children.reduce((total, child) => total + (child.kind === 'fixed' ? child.bits : 0), 0);
    if (!Number.isSafeInteger(fixedBits) || fixedBits > 0xffff_ffff || fixedBits % 8 !== 0) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Packed Struct fixed row width must fit a byte-aligned uint32');
    }
    return {
      field,
      kind: hasVariableChildren ? 'variable' : 'fixed',
      bits: hasVariableChildren ? 32 : fixedBits,
      valueEncoding: hasVariableChildren
        ? encodeProtoBytes(13, concatBytes(children.map(packedStructFullZipFieldDescriptor)))
        : encodeProtoBytes(12, concatBytes([
          ...children.map((child) => encodeProtoUint(1, BigInt(child.bits))),
          encodeProtoBytes(2, encodeProtoBytes(1, encodeProtoUint(1, BigInt(fixedBits)))),
        ])),
      children,
    };
  }
  if (field.kind === 'leaf' && fixedSizeListType(field.logicalType) !== undefined) {
    const compression = compressionByField.get(field.id);
    if (compression?.kind === 'fsst') {
      throw new LanceError('INTERNAL_ERROR', 'FSST cannot encode a PackedStruct FixedSizeList child');
    }
    return fullZipPackedStructFixedSizeListWrite(field, compression?.settings);
  }
  if (field.kind !== 'leaf') {
    throw new LanceError('UNSUPPORTED_FEATURE', `Packed Struct child ${field.id} must be a primitive or Struct`);
  }
  const variable = isVariableWidthType(field.logicalType);
  const bits = variable
    ? variableOffsetBits(field.logicalType)
    : field.logicalType === 'bool' ? 8 : primitiveBitWidth(field.logicalType);
  const valueEncoding = variable
    ? encodeProtoBytes(2, encodeProtoBytes(1, encodeProtoBytes(1, encodeProtoUint(1, BigInt(bits)))))
    : encodeProtoBytes(1, encodeProtoUint(1, BigInt(bits)));
  const compression = variable ? compressionByField.get(field.id) : undefined;
  const compressedEncoding = compression?.kind === 'fsst'
    ? fsstCompressiveEncoding(compression.encoder, valueEncoding)
    : compression?.kind === 'general'
      ? planarGeneralCompressionEncoding(compression.settings.scheme, valueEncoding)
      : valueEncoding;
  return {
    field,
    kind: variable ? 'variable' : 'fixed',
    bits,
    valueEncoding: compressedEncoding,
    ...(compression === undefined ? {} : { compression }),
  };
}

function encodeFullZipPackedFixedSizeListValue(
  field: LanceFieldDescriptor,
  value: unknown,
  layout: NonNullable<FullZipPackedStructFieldWrite['fixedSizeList']>,
): Uint8Array {
  if (!Array.isArray(value)) {
    throw new LanceError('INVALID_ARGUMENT', 'Packed Struct FixedSizeList child must be an array');
  }
  const normalized = normalizeStableFixedSizeListValues(
    [value as LancePrimitiveColumnValue],
    field,
    layout.dimensions,
    layout.itemType,
  );
  const encoded = new Uint8Array(layout.rowBytes);
  let offset = 0;
  for (let layer = 0; layer < layout.dimensions.length; layer += 1) {
    if (!layout.hasValidityByLayer[layer]) continue;
    const validity = normalized.validityByLayer[layer]!;
    encoded.set(validity, offset);
    offset += validity.byteLength;
  }
  if (!isNullType(layout.itemType)) {
    if (layout.itemType === 'bool') {
      for (let index = 0; index < normalized.values.length; index += 1) {
        if (normalized.values[index] === true) {
          encoded[offset + Math.floor(index / 8)]! |= 1 << (index % 8);
        }
      }
    } else {
      const width = primitiveByteWidth(layout.itemType);
      for (let index = 0; index < normalized.values.length; index += 1) {
        const item = normalized.values[index]!;
        if (item !== null) encoded.set(encodeScalar(item, layout.itemType), offset + index * width);
      }
    }
  }
  const valueBytes = layout.itemType === 'bool'
    ? Math.ceil(normalized.values.length / 8)
    : isNullType(layout.itemType) ? 0 : normalized.values.length * primitiveByteWidth(layout.itemType);
  if (offset + valueBytes !== encoded.byteLength) {
    throw new LanceError('INTERNAL_ERROR', 'Packed Struct FixedSizeList row has an inconsistent byte width');
  }
  return encoded;
}

function encodeFullZipPackedStructRow(
  fields: readonly FullZipPackedStructFieldWrite[],
  row: Readonly<Record<string, unknown>>,
  depth = 0,
  compressionEncoders?: LanceCompressionEncoders,
  compressionValuesByField?: Map<number, Uint8Array[]>,
): Uint8Array {
  if (depth > 32) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Packed Struct nesting exceeds the supported depth');
  }
  const parts: Uint8Array[] = [];
  for (const descriptor of fields) {
    const field = descriptor.field;
    if (!Object.prototype.hasOwnProperty.call(row, field.name) || row[field.name] === undefined) {
      throw new LanceError('INVALID_ARGUMENT', `Packed Struct field ${field.parentId} row is missing child ${field.name}`);
    }
    const value = row[field.name];
    if (value === null) {
      throw new LanceError('INVALID_ARGUMENT', `Packed Struct child ${field.name} must be non-null`);
    }
    let encoded: Uint8Array;
    if (field.kind === 'parent' && field.logicalType === 'struct') {
      if (!isStructRecord(value) || descriptor.children === undefined) {
        throw new LanceError('INVALID_ARGUMENT', `Packed Struct child ${field.name} must be a non-null Struct`);
      }
      encoded = encodeFullZipPackedStructRow(
        descriptor.children,
        value,
        depth + 1,
        compressionEncoders,
        compressionValuesByField,
      );
    } else if (descriptor.fixedSizeList !== undefined) {
      encoded = encodeFullZipPackedFixedSizeListValue(field, value, descriptor.fixedSizeList);
      if (compressionValuesByField !== undefined) {
        const values = compressionValuesByField.get(field.id) ?? [];
        values.push(encoded);
        compressionValuesByField.set(field.id, values);
      }
      if (descriptor.compression?.kind === 'general') {
        encoded = compressLanceBuffer(
          compressionEncoders,
          descriptor.compression.settings.scheme,
          encoded,
          descriptor.compression.settings.level,
        );
      }
    } else if (field.kind === 'leaf') {
      if (typeof value !== 'string' && typeof value !== 'number' && typeof value !== 'bigint' &&
          typeof value !== 'boolean' && !(value instanceof Uint8Array)) {
        throw new LanceError('INVALID_ARGUMENT', `Packed Struct child ${field.name} must be a primitive value`);
      }
      encoded = isVariableWidthType(field.logicalType)
        ? encodeVariableScalar(value as LancePrimitiveValue, field.logicalType)
        : encodeScalar(value as LancePrimitiveValue, field.logicalType);
      if (isVariableWidthType(field.logicalType)) {
        if (compressionValuesByField !== undefined) {
          const values = compressionValuesByField.get(field.id) ?? [];
          values.push(encoded);
          compressionValuesByField.set(field.id, values);
        }
        if (descriptor.compression?.kind === 'fsst') {
          encoded = descriptor.compression.encoder.encode(encoded);
        } else if (descriptor.compression?.kind === 'general') {
          encoded = compressLanceBuffer(
            compressionEncoders,
            descriptor.compression.settings.scheme,
            encoded,
            descriptor.compression.settings.level,
          );
        }
      }
    } else {
      throw new LanceError('UNSUPPORTED_FEATURE', `Packed Struct child ${field.id} must be a primitive, FixedSizeList, or Struct`);
    }

    if (descriptor.kind === 'fixed') {
      if (encoded.byteLength * 8 !== descriptor.bits) {
        throw new LanceError('INTERNAL_ERROR', `Packed Struct fixed field ${field.id} has an inconsistent value width`);
      }
      parts.push(encoded);
    } else {
      parts.push(encodePackedLength(encoded.byteLength, descriptor.bits), encoded);
    }
  }
  return concatBytes(parts);
}

function makeFullZipPackedStructPage(
  root: LanceFieldDescriptor,
  schemaFields: readonly LanceFieldDescriptor[],
  rows: readonly (LancePrimitiveColumnValue | undefined)[],
  options: {
    readonly definitions?: readonly number[];
    readonly repetitions?: readonly number[];
    readonly layers?: readonly LanceRepDefLayer[];
    readonly numRows?: bigint;
  } = {},
  compressionEncoders?: LanceCompressionEncoders,
  compressionByField?: ReadonlyMap<number, FullZipPackedStructCompression>,
): LanceColumnWriteInputShape {
  if (rows.length === 0) return { pages: [] };
  const children = schemaFields.filter((field) => field.parentId === root.id);
  if (children.length === 0 || children.some((field) => field.nullable)) {
    throw new LanceError('INVALID_ARGUMENT', 'Packed Structs require non-nullable child fields');
  }
  const childrenByParent = new Map<number, LanceFieldDescriptor[]>();
  for (const field of schemaFields) {
    if (field.parentId === -1) continue;
    const siblings = childrenByParent.get(field.parentId) ?? [];
    siblings.push(field);
    childrenByParent.set(field.parentId, siblings);
  }
  const fieldWrites = children.map((field) => fullZipPackedStructFieldWrite(
    field,
    childrenByParent,
    0,
    compressionByField,
  ));

  const layers = options.layers ?? [root.nullable ? 3 : 1];
  const definitions = options.definitions ?? rows.map((row) => row === null ? 1 : 0);
  const repetitions = options.repetitions ?? rows.map(() => 0);
  if (layers.length === 0 || definitions.length !== rows.length ||
      repetitions.length !== rows.length ||
      layers.some((layer) => ![1, 2, 3, 4, 5, 6].includes(layer))) {
    throw new LanceError('INVALID_ARGUMENT', 'Packed Struct validity does not match its schema path');
  }
  let nullableLayers = 0;
  const allowedDefinitions = new Set<number>();
  for (const layer of layers) {
    if (layer === 3) {
      allowedDefinitions.add(++nullableLayers);
    } else if (layer === 4 || layer === 5) {
      allowedDefinitions.add(++nullableLayers);
    } else if (layer === 6) {
      allowedDefinitions.add(++nullableLayers);
      allowedDefinitions.add(++nullableLayers);
    }
  }
  const maximumDefinition = nullableLayers;
  const isListLayer = (layer: LanceRepDefLayer): boolean =>
    layer === 2 || layer === 4 || layer === 5 || layer === 6;
  const maxRepetition = layers.filter(isListLayer).length;
  const firstListLayer = layers.findIndex(isListLayer);
  const maxVisibleDefinition = layers
    .slice(0, firstListLayer < 0 ? layers.length : firstListLayer)
    .reduce((sum, layer) => sum + (layer === 3 ? 1 : 0), 0);
  const numRows = options.numRows ?? BigInt(rows.length);
  const encodedRows: Array<Uint8Array | undefined> = new Array(rows.length);
  const compressionValuesByField = compressionByField === undefined
    ? new Map<number, Uint8Array[]>()
    : undefined;
  for (let rowIndex = 0; rowIndex < rows.length; rowIndex += 1) {
    const definition = definitions[rowIndex]!;
    const repetition = repetitions[rowIndex]!;
    const value = rows[rowIndex];
    if (!Number.isInteger(definition) || definition < 0 || definition > maximumDefinition ||
        (definition > 0 && !allowedDefinitions.has(definition)) ||
        !Number.isInteger(repetition) || repetition < 0 || repetition > maxRepetition ||
        (definition <= maxVisibleDefinition) !== (value !== undefined)) {
      throw new LanceError('INVALID_ARGUMENT', `Packed Struct row ${rowIndex} has an invalid definition level`);
    }
    if (definition > maxVisibleDefinition || value === null) continue;
    if (definition !== 0) {
      throw new LanceError('INVALID_ARGUMENT', `Packed Struct row ${rowIndex} has a value at a null definition level`);
    }
    if (value === undefined) {
      throw new LanceError('INVALID_ARGUMENT', `Packed Struct row ${rowIndex} is missing a visible value`);
    }
    if (!isStructRecord(value)) {
      throw new LanceError('INVALID_ARGUMENT', `Packed Struct row ${rowIndex} must be a Struct`);
    }
    encodedRows[rowIndex] = encodeFullZipPackedStructRow(
      fieldWrites,
      value,
      0,
      compressionEncoders,
      compressionValuesByField,
    );
  }
  const visibleCount = definitions.reduce(
    (count, definition) => count + Number(definition <= maxVisibleDefinition),
    0,
  );
  const definitionBits = maximumDefinition === 0 ? 0 : Math.ceil(Math.log2(maximumDefinition + 1));
  const repetitionBits = maxRepetition === 0 ? 0 : Math.ceil(Math.log2(maxRepetition + 1));
  const controlBits = definitionBits + repetitionBits;
  const controlWordBytes = controlBits === 0 ? 0 : controlBits <= 8 ? 1 : controlBits <= 16 ? 2 : 4;
  const rowLengths = encodedRows.map((row) => row?.byteLength ?? 0);
  let dataLength = 0;
  for (let index = 0; index < encodedRows.length; index += 1) {
    const row = encodedRows[index];
    dataLength += controlWordBytes + (row === undefined ? 0 : 4 + row.byteLength);
    if (!Number.isSafeInteger(dataLength) || dataLength > 0xffff_ffff) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Packed Struct page exceeds the stable FullZip size limit');
    }
  }

  const data = new Uint8Array(dataLength);
  const view = new DataView(data.buffer);
  const rowOffsets: number[] = [0];
  let dataOffset = 0;
  for (let rowIndex = 0; rowIndex < encodedRows.length; rowIndex += 1) {
    const encoded = encodedRows[rowIndex];
    if (rowIndex > 0 && repetitions[rowIndex] === maxRepetition) rowOffsets.push(dataOffset);
    if (controlWordBytes > 0) {
      const controlWord = (BigInt(repetitions[rowIndex]!) << BigInt(definitionBits)) |
        BigInt(definitions[rowIndex]!);
      if (controlWordBytes === 1) view.setUint8(dataOffset, Number(controlWord));
      else if (controlWordBytes === 2) view.setUint16(dataOffset, Number(controlWord), true);
      else view.setUint32(dataOffset, Number(controlWord), true);
      dataOffset += controlWordBytes;
    }
    if (encoded !== undefined) {
      view.setUint32(dataOffset, rowLengths[rowIndex]!, true);
      dataOffset += 4;
      data.set(encoded, dataOffset);
      dataOffset += encoded.byteLength;
    }
  }
  rowOffsets.push(dataOffset);
  if (BigInt(rowOffsets.length - 1) !== numRows || rowOffsets[0] !== 0 || rowOffsets.at(-1) !== dataLength) {
    throw new LanceError('INVALID_ARGUMENT', 'Packed Struct repetition levels do not match the page row count');
  }

  const indexWidth = fullZipRowIndexWidth(dataLength);
  const rowIndex = new Uint8Array(rowOffsets.length * indexWidth);
  const rowIndexView = new DataView(rowIndex.buffer);
  for (let index = 0; index < rowOffsets.length; index += 1) {
    const offset = rowOffsets[index]!;
    const byteOffset = index * indexWidth;
    if (indexWidth === 1) rowIndexView.setUint8(byteOffset, offset);
    else if (indexWidth === 2) rowIndexView.setUint16(byteOffset, offset, true);
    else if (indexWidth === 4) rowIndexView.setUint32(byteOffset, offset, true);
    else rowIndexView.setBigUint64(byteOffset, BigInt(offset), true);
  }

  const valueEncoding = encodeProtoBytes(13, concatBytes(fieldWrites.map(packedStructFullZipFieldDescriptor)));
  const fullZip = concatBytes([
    ...(repetitionBits === 0 ? [] : [encodeProtoUint(1, BigInt(repetitionBits))]),
    ...(definitionBits === 0 ? [] : [encodeProtoUint(2, BigInt(definitionBits))]),
    encodeProtoUint(4, 32n),
    encodeProtoUint(5, BigInt(rows.length)),
    encodeProtoUint(6, BigInt(visibleCount)),
    encodeProtoBytes(7, valueEncoding),
    ...layers.map((layer) => encodeProtoUint(8, BigInt(layer))),
  ]);
  const result: LanceColumnWriteInputShape = {
    pages: [{
      numRows,
      priority: 0n,
      typeUrl: PAGE_LAYOUT_TYPE,
      encoding: encodeProtoBytes(3, fullZip),
      buffers: [data, rowIndex],
    }],
  };
  if (compressionByField !== undefined) return result;

  const compressibleWrites: FullZipPackedStructFieldWrite[] = [];
  const collectCompressibleWrites = (fields: readonly FullZipPackedStructFieldWrite[]): void => {
    for (const field of fields) {
      if (field.fixedSizeList !== undefined ||
          field.field.kind === 'leaf' && isVariableWidthType(field.field.logicalType)) {
        compressibleWrites.push(field);
      }
      if (field.children !== undefined) collectCompressibleWrites(field.children);
    }
  };
  collectCompressibleWrites(fieldWrites);

  const pageSize = (page: LanceColumnWriteInputShape): number =>
    encodedMiniBlockPageSize(page.pages[0]!, Number(numRows));
  let bestPage = result;
  let bestPageSize = pageSize(bestPage);
  let selectedCompression = new Map<number, FullZipPackedStructCompression>();
  for (const fieldWrite of compressibleWrites) {
    const values = compressionValuesByField!.get(fieldWrite.field.id) ?? [];
    const isVariableScalar = fieldWrite.fixedSizeList === undefined;
    const compressionMode = isVariableScalar
      ? fieldMetadataText(fieldWrite.field, PLANAR_GENERAL_COMPRESSION_METADATA_KEY)
      : undefined;
    const compressionCandidates: FullZipPackedStructCompression[] = [];
    if (isVariableScalar && (compressionMode === undefined || compressionMode === 'fsst')) {
      const fsst = createFsstEncoder(values);
      if (fsst !== undefined) compressionCandidates.push({ kind: 'fsst', encoder: fsst });
    }
    if (!isVariableScalar || compressionMode !== 'fsst') {
      compressionCandidates.push(...planarGeneralCompressionCandidates(
        fieldWrite.field,
        values,
        compressionEncoders,
      ).map((settings) => ({ kind: 'general' as const, settings })));
    }
    let fieldBestPage = bestPage;
    let fieldBestPageSize = bestPageSize;
    let fieldBestCompression: FullZipPackedStructCompression | undefined;
    for (const candidateCompressionMode of compressionCandidates) {
      if (candidateCompressionMode.kind === 'general') {
        const settings = candidateCompressionMode.settings;
        const encoder = settings.scheme === 'lz4'
          ? compressionEncoders?.lz4
          : compressionEncoders?.zstd;
        if (encoder === undefined) {
          throw new LanceError(
            'UNSUPPORTED_FEATURE',
            `Writing ${settings.scheme} PackedStruct child values requires a compression encoder`,
          );
        }
      }
      const candidateCompression = new Map(selectedCompression);
      candidateCompression.set(fieldWrite.field.id, candidateCompressionMode);
      const candidatePage = makeFullZipPackedStructPage(
        root,
        schemaFields,
        rows,
        options,
        compressionEncoders,
        candidateCompression,
      );
      const candidatePageSize = pageSize(candidatePage);
      if (candidatePageSize < fieldBestPageSize) {
        fieldBestPage = candidatePage;
        fieldBestPageSize = candidatePageSize;
        fieldBestCompression = candidateCompressionMode;
      }
    }
    if (fieldBestCompression !== undefined) {
      selectedCompression = new Map(selectedCompression);
      selectedCompression.set(fieldWrite.field.id, fieldBestCompression);
      bestPage = fieldBestPage;
      bestPageSize = fieldBestPageSize;
    }
  }
  return bestPage;
}

interface PlanarPackedStructFieldWrite {
  readonly field: LanceFieldDescriptor;
  readonly values: readonly Uint8Array[];
  readonly kind: 'fixed' | 'variable';
  readonly bits: number;
  readonly encoding: Uint8Array;
  readonly children?: readonly PlanarPackedStructFieldWrite[];
  readonly fixedSizeListCodecs?: readonly string[];
}

interface PlanarPackedStructFixedSizeListCodecCandidate {
  readonly name: string;
  readonly values: readonly Uint8Array[];
  readonly encoding: Uint8Array;
  readonly kind: 'fixed' | 'variable';
  readonly bits: number;
}

interface PlanarPackedStructRowWrite {
  readonly fields: readonly PlanarPackedStructFieldWrite[];
  readonly rows: readonly Uint8Array[];
  readonly fixedBitsPerValue: number;
  readonly hasVariableLengthFields: boolean;
}

function encodePackedLength(length: number, bits: number): Uint8Array {
  const bytes = new Uint8Array(bits / 8);
  const view = new DataView(bytes.buffer);
  if (bits === 32) {
    if (length > 0xffff_ffff) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Packed Struct value exceeds its 32-bit length limit');
    }
    view.setUint32(0, length, true);
  } else if (bits === 64) {
    view.setBigUint64(0, BigInt(length), true);
  } else {
    throw new LanceError('INTERNAL_ERROR', 'Packed Struct length width must be 32 or 64 bits');
  }
  return bytes;
}

function packedStructFieldDescriptor(field: PlanarPackedStructFieldWrite): Uint8Array {
  return encodeProtoBytes(1, concatBytes([
    encodeProtoBytes(1, field.encoding),
    encodeProtoUint(field.kind === 'fixed' ? 2 : 3, BigInt(field.bits)),
  ]));
}

function packedStructGeneralInnerEncoding(field: LanceFieldDescriptor): Uint8Array {
  if (fixedSizeListType(field.logicalType) !== undefined) {
    const { dimensions, itemType } = fixedSizeListShape(field.logicalType);
    const scalarBits = isNullType(itemType) ? 0 : itemType === 'bool' ? 8 : primitiveBitWidth(itemType);
    const leafCodec = isNullType(itemType)
      ? encodeProtoBytes(3, new Uint8Array(0))
      : encodeProtoBytes(1, encodeProtoUint(1, BigInt(scalarBits)));
    return encodePlanarFixedSizeListCompression(
      dimensions,
      isNullType(itemType) ? 0 : scalarBits,
      leafCodec,
      fixedSizeListItemNullability(field.logicalType, field.metadata, 'INVALID_ARGUMENT'),
    );
  }
  if (isVariableWidthType(field.logicalType)) {
    const bits = variableOffsetBits(field.logicalType);
    return encodeProtoBytes(2, encodeProtoBytes(1, encodeProtoBytes(1, encodeProtoUint(1, BigInt(bits)))));
  }
  const bits = field.logicalType === 'bool' ? 8 : primitiveBitWidth(field.logicalType);
  return encodeProtoBytes(1, encodeProtoUint(1, BigInt(bits)));
}

function packedStructGeneralLengthBits(field: LanceFieldDescriptor): 32 | 64 {
  return isVariableWidthType(field.logicalType) ? variableOffsetBits(field.logicalType) : 32;
}

function planarPackedStructFixedSizeListRowBytes(
  dimensions: readonly number[],
  itemType: string,
  validityLayers: readonly boolean[],
): number {
  if (dimensions.length === 0 || dimensions.length !== validityLayers.length) {
    throw new LanceError('INTERNAL_ERROR', 'Packed Struct FixedSizeList dimensions do not match their validity layers');
  }
  let itemCount = 1;
  let validityBytes = 0;
  for (let layer = 0; layer < dimensions.length; layer += 1) {
    itemCount *= dimensions[layer]!;
    if (!Number.isSafeInteger(itemCount)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Packed Struct FixedSizeList exceeds the runtime size limit');
    }
    if (validityLayers[layer]) validityBytes += Math.ceil(itemCount / 8);
  }
  const leafBytes = isNullType(itemType) ? 0 : itemCount * primitiveByteWidth(itemType);
  const rowBytes = validityBytes + leafBytes;
  const zeroWidthNullItems = isNullType(itemType) && validityBytes === 0;
  if (!Number.isSafeInteger(rowBytes) || rowBytes < 0 ||
      (rowBytes === 0 && !zeroWidthNullItems) || rowBytes * 8 > 0xffff_ffff) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Packed Struct FixedSizeList row width is outside the Planar format range');
  }
  return rowBytes;
}

function planarPackedStructFixedSizeListCodecCandidates(
  field: LanceFieldDescriptor,
  dimensions: readonly number[],
  itemType: string,
  normalized: StableFixedSizeListValues,
  validityLayers: readonly boolean[],
): PlanarPackedStructFixedSizeListCodecCandidate[] {
  const scalarBits = isNullType(itemType) ? 0 : itemType === 'bool' ? 1 : primitiveBitWidth(itemType);
  const widthBytes = isNullType(itemType) ? 0 : primitiveByteWidth(itemType);
  const itemCountsByLayer: number[] = [];
  let itemCount = 1;
  for (const dimension of dimensions) {
    itemCount *= dimension;
    if (!Number.isSafeInteger(itemCount)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Packed Struct FixedSizeList exceeds the runtime size limit');
    }
    itemCountsByLayer.push(itemCount);
  }

  const zero = new Uint8Array(widthBytes);
  const flatLeafRows: Uint8Array[] = [];
  const validityRows: Uint8Array[] = [];
  const scalarBytes: Uint8Array[] = [];
  for (let rowIndex = 0; rowIndex < normalized.rowCount; rowIndex += 1) {
    const rowValues = normalized.values.slice(rowIndex * itemCount, (rowIndex + 1) * itemCount);
    const encodedScalars = rowValues.map((value) =>
      value === null ? zero : encodeScalar(value, itemType));
    for (const encoded of encodedScalars) scalarBytes.push(encoded);
    flatLeafRows.push(itemType === 'bool'
      ? packPlanarTensorBooleans(Uint8Array.from(rowValues, (value) => value === true ? 1 : 0))
      : concatBytes(encodedScalars));

    const validity: Uint8Array[] = [];
    for (let layer = 0; layer < dimensions.length; layer += 1) {
      if (!validityLayers[layer]) continue;
      const count = itemCountsByLayer[layer]!;
      validity.push(sliceBitmap(normalized.validityByLayer[layer]!, rowIndex * count, count));
    }
    validityRows.push(concatBytes(validity));
  }

  const candidates: PlanarPackedStructFixedSizeListCodecCandidate[] = [];
  const addCandidate = (
    name: string,
    leafCodec: Uint8Array,
    encodeLeaf: (flatLeaf: Uint8Array, rowIndex: number) => Uint8Array,
    allowVariable = false,
  ): void => {
    const values = flatLeafRows.map((flatLeaf, rowIndex) =>
      concatBytes([validityRows[rowIndex]!, encodeLeaf(flatLeaf, rowIndex)]));
    if (values.length === 0) return;
    const fixedWidth = values.every((value) => value.byteLength === values[0]!.byteLength);
    if (!fixedWidth && !allowVariable) return;
    const encoding = encodePlanarFixedSizeListCompression(
      dimensions,
      scalarBits,
      leafCodec,
      validityLayers,
    );
    candidates.push({
      name,
      values,
      encoding,
      kind: fixedWidth ? 'fixed' : 'variable',
      bits: fixedWidth ? values[0]!.byteLength * 8 : 32,
    });
  };

  if (isNullType(itemType)) {
    if (normalized.values.some((value) => value !== null)) {
      throw new LanceError('INVALID_ARGUMENT', 'Packed Struct FixedSizeList Null items must all be null');
    }
    addCandidate('constant-null', encodeProtoBytes(3, new Uint8Array(0)), () => new Uint8Array(0));
    return candidates;
  }

  const flatLeaf = encodeProtoBytes(1, encodeProtoUint(1, BigInt(scalarBits)));
  addCandidate('flat', flatLeaf, (bytes) => bytes);
  if (!planarUsesCurrentCodecs(field)) return candidates;

  const validScalars = normalized.values
    .filter((value): value is Exclude<LancePrimitiveValue, null> => value !== null)
    .map((value) => encodeScalar(value, itemType));
  const constant = validScalars[0] ?? zero;
  if (validScalars.every((value) => bytesEqual(value, constant))) {
    addCandidate('constant', encodeProtoBytes(3, encodeProtoBytes(1, constant)), () => new Uint8Array(0));
  }

  if (itemType !== 'bool' && [8, 16, 32, 64, 128].includes(scalarBits)) {
    const packedBits = planarChunkedPackedBitWidth(scalarBytes, scalarBits);
    if (packedBits !== undefined) {
      const width = scalarBits as 8 | 16 | 32 | 64 | 128;
      addCandidate(
        `inline-bitpacking:${packedBits}`,
        encodeProtoBytes(5, encodeProtoUint(1, BigInt(scalarBits))),
        (bytes) => encodePlanarTensorInlineBitpackedBuffer(bytes, width, packedBits),
      );
      addCandidate(
        `out-of-line-bitpacking:${packedBits}`,
        encodeProtoBytes(4, concatBytes([
          encodeProtoUint(1, BigInt(scalarBits)),
          encodeProtoBytes(3, encodeProtoBytes(1, encodeProtoUint(1, BigInt(packedBits)))),
        ])),
        (bytes) => encodePlanarChunkedOutOfLineBuffer(bytes, itemCount, width, packedBits),
      );
    }
  }

  if (itemType !== 'bool') {
    for (const candidate of planarTensorRleCandidates(flatLeafRows, scalarBits)) {
      addCandidate(
        `rle:${candidate.runLengthBits}`,
        candidate.leafEncoding,
        (_bytes, rowIndex) => candidate.frames[rowIndex]!,
        true,
      );
    }
  }

  if ((scalarBits === 16 || scalarBits === 32 || scalarBits === 64) &&
      planarByteStreamSplitShouldUse(field, scalarBytes, scalarBits)) {
    const width = scalarBits as 16 | 32 | 64;
    addCandidate(
      'byte-stream-split',
      planarByteStreamSplit(scalarBits),
      (bytes) => encodePlanarByteStreamSplitFrame(bytes, width),
    );
  }

  if (scalarBits === 16 || scalarBits === 32 || scalarBits === 64) {
    const width = scalarBits as 16 | 32 | 64;
    const shifted = planarUsesCurrentCodecs(field)
      ? planarTensorShiftedBitpackingParameters(scalarBytes, scalarBits) : undefined;
    if (shifted !== undefined) {
      addCandidate(
        `shifted-bitpacking:${shifted.packedBits}:${shifted.trailingZeroBits}`,
        encodeProtoBytes(20, concatBytes([
          encodeProtoUint(1, BigInt(scalarBits)),
          encodeProtoUint(2, BigInt(shifted.packedBits)),
          encodeProtoUint(3, BigInt(shifted.trailingZeroBits)),
        ])),
        (bytes) => encodePlanarTensorShiftedBitpackedRow(
          bytes,
          width,
          shifted.packedBits,
          shifted.trailingZeroBits,
        ),
      );
    }
  }

  if (['int8', 'uint8', 'int16', 'uint16', 'int32', 'uint32', 'int64', 'uint64'].includes(itemType) &&
      validityLayers.every((hasValidity) => !hasValidity)) {
    for (let axis = 0; axis < dimensions.length; axis += 1) {
      const encoding = encodePlanarAxisDeltaCompression(dimensions, scalarBits, axis);
      const values = flatLeafRows.map((bytes) => planarAxisDeltaRow(bytes, dimensions, itemType, axis));
      if (values.length > 0 && values.every((value) => value.byteLength === values[0]!.byteLength)) {
        candidates.push({
          name: `axis-delta:${axis}`,
          values,
          encoding,
          kind: 'fixed',
          bits: values[0]!.byteLength * 8,
        });
      }
    }
  }

  return candidates;
}

function makePlanarPackedStructRows(
  owner: LanceFieldDescriptor,
  fields: readonly LanceFieldDescriptor[],
  rows: readonly LancePrimitiveColumnValue[],
  childrenByParent: ReadonlyMap<number, readonly LanceFieldDescriptor[]>,
  enableFsst = false,
  generalCompressionByField: ReadonlyMap<number, PlanarGeneralCompressionSettings> = new Map(),
  fixedSizeListCodecByField: ReadonlyMap<number, string> = new Map(),
  compressionEncoders?: LanceCompressionEncoders,
  generalValuesCache: Map<string, readonly Uint8Array[]> = new Map(),
): PlanarPackedStructRowWrite {
  const fieldWrites = fields.map((field): PlanarPackedStructFieldWrite => {
    const fieldValues: LancePrimitiveColumnValue[] = [];
    for (const [rowIndex, row] of rows.entries()) {
      if (row === null || !isStructRecord(row)) {
        throw new LanceError('INVALID_ARGUMENT', `Packed Struct field ${owner.id} rows must be non-null records`);
      }
      if (!Object.prototype.hasOwnProperty.call(row, field.name)) {
        throw new LanceError('INVALID_ARGUMENT', `Packed Struct field ${owner.id} row ${rowIndex} is missing child ${field.name}`);
      }
      fieldValues.push(row[field.name] as LancePrimitiveColumnValue);
    }
    const generalCompression = generalCompressionByField.get(field.id);

    if (field.kind === 'parent' && field.logicalType === 'struct') {
      if (field.nullable) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Nested Packed Struct fields must be non-nullable');
      }
      const nestedRows = fieldValues.map((value, rowIndex) => {
        if (value === null || !isStructRecord(value)) {
          throw new LanceError('INVALID_ARGUMENT', `Packed Struct child ${field.id} row ${rowIndex} must be a non-null Struct`);
        }
        return value as LancePrimitiveColumnValue;
      });
      const nestedFields = childrenByParent.get(field.id) ?? [];
      const nested = makePlanarPackedStructRows(
        field,
        nestedFields,
        nestedRows,
        childrenByParent,
        enableFsst,
        generalCompressionByField,
        fixedSizeListCodecByField,
        compressionEncoders,
        generalValuesCache,
      );
      return {
        field,
        values: nested.rows,
        kind: 'variable',
        bits: 32,
        encoding: encodeProtoBytes(13, concatBytes(nested.fields.map(packedStructFieldDescriptor))),
        children: nested.fields,
      };
    }

    if (field.kind === 'leaf' && fixedSizeListType(field.logicalType) !== undefined) {
      const { dimensions, itemType } = fixedSizeListShape(field.logicalType);
      const itemNullability = fixedSizeListItemNullability(
        field.logicalType,
        field.metadata,
        'INVALID_ARGUMENT',
      );
      const scalarBits = isNullType(itemType) ? 0 : itemType === 'bool' ? 8 : primitiveBitWidth(itemType);
      const flatLeaf = isNullType(itemType)
        ? encodeProtoBytes(3, new Uint8Array(0))
        : encodeProtoBytes(1, encodeProtoUint(1, BigInt(scalarBits)));
      const generalInner = encodePlanarFixedSizeListCompression(
        dimensions,
        scalarBits,
        flatLeaf,
        itemNullability,
      );
      if (fieldValues.length === 0) {
        if (generalCompression !== undefined) {
          return {
            field,
            values: [],
            kind: 'variable',
            bits: 32,
            encoding: planarGeneralCompressionEncoding(generalCompression.scheme, generalInner),
          fixedSizeListCodecs: ['flat'],
          };
        }
        return {
          field,
          values: [],
          kind: 'fixed',
          bits: planarPackedStructFixedSizeListRowBytes(dimensions, itemType, itemNullability) * 8,
          encoding: generalInner,
        fixedSizeListCodecs: ['flat'],
        };
      }

      const normalized = normalizeStableFixedSizeListValues(
        fieldValues,
        field,
        dimensions,
        itemType,
      );
      const validityLayers = normalized.hasValidityByLayer;
      const candidates = planarPackedStructFixedSizeListCodecCandidates(
        field,
        dimensions,
        itemType,
        normalized,
        validityLayers,
      );
      const codecNames = candidates.map((candidate) => candidate.name);
      const selectedCodecName = fixedSizeListCodecByField.get(field.id) ?? 'flat';
      const selectedCodec = candidates.find((candidate) => candidate.name === selectedCodecName) ?? candidates[0]!;
      if (generalCompression !== undefined) {
        const cacheKey = `${field.id}:${selectedCodec.name}:${generalCompression.scheme}:${generalCompression.level ?? ''}`;
        let compressedValues = generalValuesCache.get(cacheKey);
        if (compressedValues === undefined) {
          compressedValues = selectedCodec.values.map((value) => compressLanceBuffer(
            compressionEncoders,
            generalCompression.scheme,
            value,
            generalCompression.level,
          ));
          generalValuesCache.set(cacheKey, compressedValues);
        }
        return {
          field,
          values: compressedValues,
          kind: 'variable',
          bits: 32,
          encoding: planarGeneralCompressionEncoding(generalCompression.scheme, selectedCodec.encoding),
          fixedSizeListCodecs: codecNames,
        };
      }
      return {
        field,
        values: selectedCodec.values,
        kind: selectedCodec.kind,
        bits: selectedCodec.bits,
        encoding: selectedCodec.encoding,
        fixedSizeListCodecs: codecNames,
      };
    }

    if (field.kind !== 'leaf') {
      throw new LanceError('UNSUPPORTED_FEATURE', `Packed Struct child ${field.id} must be a leaf or Struct`);
    }
    const variableWidth = isVariableWidthType(field.logicalType);
    if (fieldValues.length === 0) {
      if (generalCompression !== undefined) {
        return {
          field,
          values: [],
          kind: 'variable',
          bits: packedStructGeneralLengthBits(field),
          encoding: planarGeneralCompressionEncoding(
            generalCompression.scheme,
            packedStructGeneralInnerEncoding(field),
          ),
        };
      }
      if (variableWidth) {
        const bits = variableOffsetBits(field.logicalType);
        return {
          field,
          values: [],
          kind: 'variable',
          bits,
          encoding: encodeProtoBytes(2, encodeProtoBytes(1, encodeProtoBytes(1, encodeProtoUint(1, BigInt(bits))))),
        };
      }
      const bits = field.logicalType === 'bool' ? 8 : primitiveBitWidth(field.logicalType);
      return {
        field,
        values: [],
        kind: 'fixed',
        bits,
        encoding: encodeProtoBytes(1, encodeProtoUint(1, BigInt(bits))),
      };
    }
    const values: Uint8Array[] = [];
    let totalValueBytes = 0n;
    const maximumValueBytes = variableWidth
      ? variableOffsetBits(field.logicalType) === 32
        ? 0x7fff_ffffn
        : 0x7fff_ffff_ffff_ffffn
      : undefined;
    for (const [rowIndex, value] of fieldValues.entries()) {
      if (value === null || value === undefined ||
          (typeof value !== 'string' && typeof value !== 'number' && typeof value !== 'bigint' &&
            typeof value !== 'boolean' && !(value instanceof Uint8Array))) {
        throw new LanceError('INVALID_ARGUMENT', `Packed Struct child ${field.id} row ${rowIndex} must be a non-null primitive value`);
      }
      const encoded = variableWidth
        ? encodeVariableScalar(value as LancePrimitiveValue, field.logicalType)
        : encodeScalar(value as LancePrimitiveValue, field.logicalType);
      totalValueBytes += BigInt(encoded.byteLength);
      if (maximumValueBytes !== undefined && totalValueBytes > maximumValueBytes) {
        throw new LanceError('UNSUPPORTED_FEATURE', `Packed Struct child ${field.id} values exceed the Arrow offset limit`);
      }
      values.push(encoded);
    }

    if (generalCompression !== undefined) {
      const cacheKey = `${field.id}:${generalCompression.scheme}:${generalCompression.level ?? ''}`;
      let compressedValues = generalValuesCache.get(cacheKey);
      if (compressedValues === undefined) {
        compressedValues = values.map((value) => compressLanceBuffer(
          compressionEncoders,
          generalCompression.scheme,
          value,
          generalCompression.level,
        ));
        generalValuesCache.set(cacheKey, compressedValues);
      }
      return {
        field,
        values: compressedValues,
        kind: 'variable',
        bits: packedStructGeneralLengthBits(field),
        encoding: planarGeneralCompressionEncoding(
          generalCompression.scheme,
          packedStructGeneralInnerEncoding(field),
        ),
      };
    }

    if (variableWidth) {
      if (enableFsst) {
        const fsst = createFsstEncoder(values);
        if (fsst !== undefined) {
          const fsstValues = values.map((value) => fsst.encode(value));
          const fsstValueBytes = fsstValues.reduce((total, value) => total + BigInt(value.byteLength), 0n);
          const variableEncoding = encodeProtoBytes(
            2,
            encodeProtoBytes(1, encodeProtoBytes(1, encodeProtoUint(1, BigInt(variableOffsetBits(field.logicalType))))),
          );
          const fsstEncoding = fsstCompressiveEncoding(fsst, variableEncoding);
          if (fsstValueBytes + BigInt(fsstEncoding.byteLength) < totalValueBytes + BigInt(variableEncoding.byteLength)) {
            return {
              field,
              values: fsstValues,
              kind: 'variable',
              bits: variableOffsetBits(field.logicalType),
              encoding: fsstEncoding,
            };
          }
        }
      }

      const offsets = encodeProtoBytes(1, encodeProtoUint(1, BigInt(variableOffsetBits(field.logicalType))));
      return {
        field,
        values,
        kind: 'variable',
        bits: variableOffsetBits(field.logicalType),
        encoding: encodeProtoBytes(2, encodeProtoBytes(1, offsets)),
      };
    }

    const bits = field.logicalType === 'bool' ? 8 : primitiveBitWidth(field.logicalType);
    return {
      field,
      values,
      kind: 'fixed',
      bits,
      encoding: encodeProtoBytes(1, encodeProtoUint(1, BigInt(bits))),
    };
  });

  const fixedBitsPerValue = fieldWrites.reduce((total, field) => total + (field.kind === 'fixed' ? field.bits : 0), 0);
  if (!Number.isSafeInteger(fixedBitsPerValue) || fixedBitsPerValue > 0xffff_ffff || fixedBitsPerValue % 8 !== 0) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Packed Struct fixed row width must fit a byte-aligned uint32');
  }
  const hasVariableLengthFields = fieldWrites.some((field) => field.kind === 'variable');
  const encodedRows = rows.map((_, rowIndex) => {
    const parts: Uint8Array[] = [];
    for (const field of fieldWrites) {
      const value = field.values[rowIndex]!;
      if (field.kind === 'fixed') {
        if (field.bits === 0) continue;
        if (value.byteLength * 8 !== field.bits) {
          throw new LanceError('INTERNAL_ERROR', `Packed Struct fixed field ${field.field.id} has an inconsistent value width`);
        }
        parts.push(value);
      } else {
        parts.push(encodePackedLength(value.byteLength, field.bits), value);
      }
    }
    return concatBytes(parts);
  });
  return { fields: fieldWrites, rows: encodedRows, fixedBitsPerValue, hasVariableLengthFields };
}

function makePlanarPackedStructPage(
  root: LanceFieldDescriptor,
  schemaFields: readonly LanceFieldDescriptor[],
  rows: readonly LancePrimitiveColumnValue[],
  compressionEncoders?: LanceCompressionEncoders,
): LanceColumnWriteInputShape {
  if (rows.length === 0) return { pages: [] };

  const rowValidity = rows.map((row, rowIndex) => {
    if (row === null) {
      if (!root.nullable) {
        throw new LanceError('INVALID_ARGUMENT', `Packed Struct field ${root.id} row ${rowIndex} is not nullable`);
      }
      return false;
    }
    if (!isStructRecord(row)) {
      throw new LanceError('INVALID_ARGUMENT', `Packed Struct field ${root.id} row ${rowIndex} must be a Struct`);
    }
    return true;
  });
  const visibleRows = rows.filter((row): row is Exclude<LancePrimitiveColumnValue, null> => row !== null);
  const hasNullRows = rowValidity.some((valid) => !valid);

  const childrenByParent = new Map<number, LanceFieldDescriptor[]>();
  for (const field of schemaFields) {
    if (field.parentId === -1) continue;
    const children = childrenByParent.get(field.parentId) ?? [];
    children.push(field);
    childrenByParent.set(field.parentId, children);
  }
  const fields = childrenByParent.get(root.id) ?? [];
  const generalValuesCache = new Map<string, readonly Uint8Array[]>();
  const makePacked = (
    enableFsst: boolean,
    generalCompressionByField: ReadonlyMap<number, PlanarGeneralCompressionSettings>,
    fixedSizeListCodecByField: ReadonlyMap<number, string> = new Map(),
  ): PlanarPackedStructRowWrite => {
    return makePlanarPackedStructRows(
      root,
      fields,
      visibleRows,
      childrenByParent,
      enableFsst,
      generalCompressionByField,
      fixedSizeListCodecByField,
      compressionEncoders,
      generalValuesCache,
    );
  };
  const emptyGeneralCompression = new Map<number, PlanarGeneralCompressionSettings>();
  const plainPacked = makePacked(false, emptyGeneralCompression);
  const pageRowsBig = BigInt(rows.length);
  const makeCandidate = (
    packed: PlanarPackedStructRowWrite,
    structureKind: 'dense' | 'sparse',
    fixedEncoding = false,
  ): ReturnType<typeof makeConstantPage> => {
    const compression = fixedEncoding
      ? encodeProtoBytes(12, concatBytes([
        encodePackedUint64(1, packed.fields.map((field) => BigInt(field.bits))),
        encodeProtoBytes(2, encodeProtoBytes(1, encodeProtoUint(1, BigInt(packed.fixedBitsPerValue)))),
      ]))
      : encodeProtoBytes(13, concatBytes(packed.fields.map(packedStructFieldDescriptor)));
    const sparse = structureKind === 'sparse';
    const storedRows = sparse ? visibleRows.length : rows.length;
    const storedRowPayloads: Array<Uint8Array | undefined> = sparse
      ? [...packed.rows]
      : (() => {
        let visibleIndex = 0;
        return rows.map((row) => row === null ? undefined : packed.rows[visibleIndex++]!);
      })();
    const definitionBits = !sparse && hasNullRows ? 1 : 0;
    const controlWordBytes = definitionBits === 0 ? 0 : 1;
    const structureBuffers: Uint8Array[] = [];
    let structuralPlane: Uint8Array;
    if (sparse) {
      const validity = encodePlanarSparseValiditySet(rowValidity, true)!;
      structuralPlane = encodeProtoBytes(2, encodeProtoBytes(1, encodeProtoBytes(1, validity.payload)));
      if (validity.buffer !== undefined) structureBuffers.push(validity.buffer);
    } else {
      const denseLayers = encodeProtoUint(1, hasNullRows ? 3n : 1n);
      structuralPlane = encodeProtoBytes(1, denseLayers);
    }
    const levels = planarZipLevels(definitionBits, !sparse);
    let zipped: Uint8Array;
    let buffers: readonly Uint8Array[];

    if (fixedEncoding) {
      const bytesPerRow = packed.fixedBitsPerValue / 8;
      const rowStride = bytesPerRow + controlWordBytes;
      const bufferLength = storedRows * rowStride;
      if (!Number.isSafeInteger(bufferLength) || bufferLength > 0xffff_ffff) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Packed Struct page exceeds the in-memory writer limit');
      }
      const data = new Uint8Array(bufferLength);
      const view = new DataView(data.buffer);
      for (let row = 0; row < storedRows; row += 1) {
        let offset = row * rowStride;
        const payload = storedRowPayloads[row];
        if (controlWordBytes > 0) {
          view.setUint8(offset, payload === undefined ? 1 : 0);
          offset += controlWordBytes;
        }
        if (payload !== undefined) {
          if (payload.byteLength !== bytesPerRow) {
            throw new LanceError('INTERNAL_ERROR', 'Packed Struct fixed row width does not match its child fields');
          }
          data.set(payload, offset);
        }
      }
      zipped = concatBytes([
        encodeProtoBytes(1, compression),
        ...levels,
        encodeProtoUint(3, BigInt(packed.fixedBitsPerValue)),
        encodeProtoUint(5, BigInt(storedRows)),
        encodeProtoUint(6, BigInt(storedRows)),
      ]);
      buffers = [data];
    } else {
      const offsetBits = packed.fields.some((field) => field.kind === 'variable' && field.bits === 64) ? 64 : 32;
      const rowPrefixBytes = offsetBits / 8;
      const rowLengths = storedRowPayloads.map((row) => row?.byteLength ?? 0);
      const totalLength = storedRowPayloads.reduce((total, row) =>
        total + controlWordBytes + (row === undefined ? 0 : rowPrefixBytes + row.byteLength), 0);
      if (!Number.isSafeInteger(totalLength) || totalLength > 0xffff_ffff) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Packed Struct variable page exceeds the in-memory writer limit');
      }
      const data = new Uint8Array(totalLength);
      const rowOffsets = new Array<number>(storedRows + 1);
      const view = new DataView(data.buffer);
      let offset = 0;
      rowOffsets[0] = 0;
      for (let row = 0; row < storedRows; row += 1) {
        const encoded = storedRowPayloads[row];
        if (controlWordBytes > 0) {
          view.setUint8(offset, encoded === undefined ? 1 : 0);
          offset += controlWordBytes;
        }
        if (encoded !== undefined) {
          data.set(encodePackedLength(rowLengths[row]!, offsetBits), offset);
          offset += rowPrefixBytes;
          data.set(encoded, offset);
          offset += encoded.byteLength;
        }
        rowOffsets[row + 1] = offset;
      }
      const indexWidth = fullZipRowIndexWidth(totalLength);
      const indexLength = rowOffsets.length * indexWidth;
      if (!Number.isSafeInteger(indexLength) || indexLength > 0xffff_ffff) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Packed Struct row index exceeds the in-memory writer limit');
      }
      const index = new Uint8Array(indexLength);
      const indexView = new DataView(index.buffer);
      for (let entry = 0; entry < rowOffsets.length; entry += 1) {
        const indexOffset = entry * indexWidth;
        const value = rowOffsets[entry]!;
        if (indexWidth === 1) indexView.setUint8(indexOffset, value);
        else if (indexWidth === 2) indexView.setUint16(indexOffset, value, true);
        else if (indexWidth === 4) indexView.setUint32(indexOffset, value, true);
        else indexView.setBigUint64(indexOffset, BigInt(value), true);
      }
      zipped = concatBytes([
        encodeProtoBytes(1, compression),
        ...levels,
        encodeProtoUint(4, BigInt(offsetBits)),
        encodeProtoUint(5, BigInt(storedRows)),
        encodeProtoUint(6, BigInt(storedRows)),
      ]);
      buffers = [data, index];
    }

    return {
      numRows: pageRowsBig,
      priority: 0n,
      typeUrl: PLANAR_LAYOUT_TYPE,
      encoding: concatBytes([
        encodeProtoBytes(1, structuralPlane),
        encodeProtoBytes(2, encodeProtoBytes(2, zipped)),
      ]),
      buffers: [...buffers, ...structureBuffers],
    };
  };

  const fixedFields = plainPacked.fields.map((packedField): PlanarPackedStructFieldWrite | undefined => {
    const { field } = packedField;
    if (field.kind !== 'leaf' || isVariableWidthType(field.logicalType) ||
        isNullType(field.logicalType) || fixedSizeListType(field.logicalType) !== undefined) {
      return undefined;
    }
    const bits = field.logicalType === 'bool' ? 8 : primitiveBitWidth(field.logicalType);
    return { ...packedField, kind: 'fixed', bits, encoding: encodeProtoBytes(1, encodeProtoUint(1, BigInt(bits))) };
  });
  if (fixedFields.length > 0 && fixedFields.every((field): field is PlanarPackedStructFieldWrite => field !== undefined)) {
    const fixedBitsPerValue = fixedFields.reduce((sum, field) => sum + field.bits, 0);
    const packed: PlanarPackedStructRowWrite = {
      fields: fixedFields,
      rows: visibleRows.map((_, index) => concatBytes(fixedFields.map((field) => field.values[index]!))),
      fixedBitsPerValue,
      hasVariableLengthFields: false,
    };
    let selected = makeCandidate(packed, 'dense', true);
    if (hasNullRows) selected = choosePlanarPage(selected, makeCandidate(packed, 'sparse', true));
    return { pages: [selected] };
  }

  const bestPageFor = (
    generalCompressionByField: ReadonlyMap<number, PlanarGeneralCompressionSettings>,
    fixedSizeListCodecByField: ReadonlyMap<number, string> = new Map(),
  ): ReturnType<typeof makeConstantPage> => {
    let selected = makeCandidate(
      makePacked(false, generalCompressionByField, fixedSizeListCodecByField),
      'dense',
    );
    selected = choosePlanarPage(selected, makeCandidate(
      makePacked(true, generalCompressionByField, fixedSizeListCodecByField),
      'dense',
    ));
    if (hasNullRows) {
      selected = choosePlanarPage(selected, makeCandidate(
        makePacked(false, generalCompressionByField, fixedSizeListCodecByField),
        'sparse',
      ));
      selected = choosePlanarPage(selected, makeCandidate(
        makePacked(true, generalCompressionByField, fixedSizeListCodecByField),
        'sparse',
      ));
    }
    return selected;
  };

  let selected = bestPageFor(emptyGeneralCompression);
  let selectedGeneralCompression = emptyGeneralCompression;
  let selectedFixedSizeListCodecs = new Map<number, string>();
  const packedLeafFields: PlanarPackedStructFieldWrite[] = [];
  const collectPackedLeafFields = (packedFields: readonly PlanarPackedStructFieldWrite[]): void => {
    for (const packedField of packedFields) {
      if (packedField.children !== undefined) collectPackedLeafFields(packedField.children);
      else packedLeafFields.push(packedField);
    }
  };
  collectPackedLeafFields(plainPacked.fields);

  const optimizeFixedSizeListCodecs = (): void => {
    for (const packedField of packedLeafFields) {
      for (const codec of packedField.fixedSizeListCodecs ?? []) {
        if (selectedFixedSizeListCodecs.get(packedField.field.id) === codec) continue;
        const trialCodecs = new Map(selectedFixedSizeListCodecs);
        trialCodecs.set(packedField.field.id, codec);
        const trialPage = bestPageFor(selectedGeneralCompression, trialCodecs);
        if (serializedPlanarPageSize(trialPage) < serializedPlanarPageSize(selected)) {
          selected = trialPage;
          selectedFixedSizeListCodecs = trialCodecs;
        }
      }
    }
  };
  optimizeFixedSizeListCodecs();

  const generalCandidates: Array<{
    readonly field: LanceFieldDescriptor;
    readonly settings: PlanarGeneralCompressionSettings;
  }> = [];
  for (const packedField of packedLeafFields) {
    const explicitCompression = fieldMetadataText(packedField.field, PLANAR_GENERAL_COMPRESSION_METADATA_KEY);
    const configured = planarGeneralCompressionSettings(packedField.field);
    if (configured !== undefined) {
      generalCandidates.push({ field: packedField.field, settings: configured });
      continue;
    }
    if (explicitCompression !== undefined || compressionEncoders === undefined ||
        !packedField.values.some((value) => value.byteLength >= MIN_FULL_ZIP_GENERAL_COMPRESSION_BYTES)) {
      continue;
    }
    if (compressionEncoders.lz4 !== undefined) {
      generalCandidates.push({ field: packedField.field, settings: { scheme: 'lz4' } });
    }
    if (compressionEncoders.zstd !== undefined) {
      generalCandidates.push({ field: packedField.field, settings: { scheme: 'zstd' } });
    }
  }

  for (const candidate of generalCandidates) {
    const trialSettings = new Map(selectedGeneralCompression);
    trialSettings.set(candidate.field.id, candidate.settings);
    const trialPage = bestPageFor(trialSettings, selectedFixedSizeListCodecs);
    if (serializedPlanarPageSize(trialPage) < serializedPlanarPageSize(selected)) {
      selected = trialPage;
      selectedGeneralCompression = trialSettings;
    }

    const standaloneSettings = new Map([[candidate.field.id, candidate.settings]]);
    const standalonePage = bestPageFor(standaloneSettings, selectedFixedSizeListCodecs);
    if (serializedPlanarPageSize(standalonePage) < serializedPlanarPageSize(selected)) {
      selected = standalonePage;
      selectedGeneralCompression = standaloneSettings;
    }
  }
  optimizeFixedSizeListCodecs();
  return { pages: [selected] };
}

function makeSparsePlanarPrimitivePage(
  field: LanceFieldDescriptor,
  encoded: readonly (Uint8Array | null)[],
  generalCompressionCandidates: readonly PlanarGeneralCompressionSettings[] = [],
  compressionEncoders?: LanceCompressionEncoders,
): ReturnType<typeof makeConstantPage> | undefined {
  const nullRows: bigint[] = [];
  const validRows: bigint[] = [];
  const validValues: Uint8Array[] = [];
  for (let row = 0; row < encoded.length; row += 1) {
    const value = encoded[row]!;
    if (value === null) nullRows.push(BigInt(row));
    else {
      validRows.push(BigInt(row));
      validValues.push(value);
    }
  }
  const useNullPositions = nullRows.length <= validRows.length;
  const positions = useNullPositions ? nullRows : validRows;
  const meaning = useNullPositions ? 1n : 2n;
  const variable = isVariableWidthType(field.logicalType);
  const bitsPerValue = variable ? undefined : field.logicalType === 'bool' ? 8 : primitiveBitWidth(field.logicalType);
  if (bitsPerValue !== undefined && (!Number.isSafeInteger(bitsPerValue) || bitsPerValue <= 0 ||
      bitsPerValue > 0xffff_ffff || bitsPerValue % 8 !== 0)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Lance 2.3 zipped primitive width must fit a byte-aligned uint32');
  }
  const valueWidth = bitsPerValue === undefined ? undefined : bitsPerValue / 8;
  const valuesEqual = validValues.length > 0 &&
    validValues.every((value) => bytesEqual(value, validValues[0]!));
  const allEqual = !variable && valuesEqual && validValues[0]!.byteLength <= 32;
  const repeatedVariableScalar = variable && valuesEqual &&
    planarVariableConstantFits(field.logicalType, validValues.length, validValues[0]!);
  const fixedLength = variable && !repeatedVariableScalar && planarUsesCurrentCodecs(field)
    ? planarFixedLengthVariableByteLength(field.logicalType, validValues)
    : undefined;
  const indexedDictionary: Uint8Array[] = [];
  const rowIndices: number[] = [];
  let indexedEstimate = Number.POSITIVE_INFINITY;
  if (variable && validValues.length > 0 && !repeatedVariableScalar &&
    planarVariableValuesFit(field.logicalType, validValues)) {
    const prefixBytes = variableOffsetBits(field.logicalType) / 8;
    const dictionaryIndices = new Map<string, number>();
    for (const value of encoded) {
      if (value === null) {
        rowIndices.push(0);
        continue;
      }
      const key = miniBlockDictionaryKey(value);
      let itemIndex = dictionaryIndices.get(key);
      if (itemIndex === undefined) {
        itemIndex = indexedDictionary.length;
        dictionaryIndices.set(key, itemIndex);
        indexedDictionary.push(value);
      }
      rowIndices.push(itemIndex);
    }
    const indexPayloadBytes = encoded.length * 4;
    const dictionaryDataBytes = indexedDictionary.reduce(
      (size, value) => size + prefixBytes + value.byteLength,
      0,
    );
    const dictionaryIndexBytes = (indexedDictionary.length + 1) *
      fullZipRowIndexWidth(dictionaryDataBytes);
    if (Number.isSafeInteger(indexPayloadBytes) && indexPayloadBytes <= 0xffff_ffff &&
      Number.isSafeInteger(dictionaryDataBytes) && Number.isSafeInteger(dictionaryIndexBytes)) {
      indexedEstimate = positions.length * 8 + indexPayloadBytes + dictionaryDataBytes + dictionaryIndexBytes + 96;
    }
  }
  let sparseValueBytes: number;
  let denseValueBytes: number;
  let sparseIndexBytes = 0;
  let denseIndexBytes = 0;
  let fixedSparseEstimate = Number.POSITIVE_INFINITY;
  let fixedDenseEstimate = Number.POSITIVE_INFINITY;
  if (variable) {
    const prefixBytes = variableOffsetBits(field.logicalType) / 8;
    const rawSparseValueBytes = validValues.reduce((size, value) => size + prefixBytes + value.byteLength, 0);
    const rawDenseValueBytes = encoded.reduce((size, value) =>
      size + (nullRows.length > 0 ? 1 : 0) + (value === null ? 0 : prefixBytes + value.byteLength), 0);
    sparseValueBytes = repeatedVariableScalar ? 0 : rawSparseValueBytes;
    denseValueBytes = repeatedVariableScalar
      ? encoded.length * (nullRows.length > 0 ? 1 : 0)
      : rawDenseValueBytes;
    if (!Number.isSafeInteger(sparseValueBytes) || !Number.isSafeInteger(denseValueBytes)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Lance 2.3 variable-width page exceeds the in-memory writer limit');
    }
    if (validValues.length > 0 && !repeatedVariableScalar) {
      sparseIndexBytes = (validValues.length + 1) * fullZipRowIndexWidth(sparseValueBytes);
    }
    if (!repeatedVariableScalar) {
      denseIndexBytes = (encoded.length + 1) * fullZipRowIndexWidth(denseValueBytes);
    }
    if (fixedLength !== undefined) {
      const fixedSparseBytes = validValues.length * fixedLength;
      const fixedDenseBytes = encoded.length * (fixedLength + (nullRows.length > 0 ? 1 : 0));
      const sparseEstimateWithFixedLength = positions.length * 8 + fixedSparseBytes + 64;
      if (Number.isSafeInteger(fixedSparseBytes) && fixedSparseBytes <= 0xffff_ffff &&
        Number.isSafeInteger(sparseEstimateWithFixedLength)) {
        fixedSparseEstimate = sparseEstimateWithFixedLength;
      }
      if (Number.isSafeInteger(fixedDenseBytes) && fixedDenseBytes <= 0xffff_ffff) {
        fixedDenseEstimate = fixedDenseBytes + 32;
      }
    }
  } else {
    sparseValueBytes = allEqual ? 0 : validValues.length * valueWidth!;
    denseValueBytes = encoded.length * (valueWidth! + 1);
  }
  const sparseEstimate = positions.length * 8 + sparseValueBytes + sparseIndexBytes + 64;
  const denseEstimate = Math.min(denseValueBytes + denseIndexBytes + 32, fixedDenseEstimate);
  const bestSparseEstimate = Math.min(sparseEstimate, fixedSparseEstimate);
  const useIndexedValues = indexedEstimate < bestSparseEstimate && indexedEstimate < denseEstimate;
  if (!useIndexedValues && bestSparseEstimate >= denseEstimate &&
      generalCompressionCandidates.length === 0) return undefined;

  const positionEncoding = positions.length === 0
    ? encodeProtoBytes(3, new Uint8Array(0))
    : encodeProtoBytes(1, encodeProtoUint(1, 64n));
  const validity = concatBytes([
    encodeProtoUint(1, meaning),
    encodeProtoBytes(2, positionEncoding),
    encodeProtoUint(3, BigInt(positions.length)),
  ]);
  const sparseLayer = encodeProtoBytes(1, validity);
  const structuralPlane = encodeProtoBytes(2, encodeProtoBytes(1, sparseLayer));
  const positionPayload = new Uint8Array(positions.length * 8);
  const positionView = new DataView(positionPayload.buffer);
  for (let index = 0; index < positions.length; index += 1) {
    positionView.setBigUint64(index * 8, positions[index]!, true);
  }

  let valuePlane: Uint8Array;
  const buffers: Uint8Array[] = [];
  if (validValues.length === 0) {
    valuePlane = encodeProtoBytes(4, new Uint8Array(0));
  } else if (allEqual) {
    valuePlane = encodeProtoBytes(3, encodeProtoBytes(1, validValues[0]!));
  } else if (useIndexedValues) {
    const indicesFlat = encodeProtoUint(1, 32n);
    const indexEncoding = encodeProtoBytes(1, indicesFlat);
    const itemsEncoding = planarVariableZippedDescriptor(indexedDictionary.length, field.logicalType);
    valuePlane = planarIndexedValuePlane(indexEncoding, itemsEncoding);
    const indicesPayload = new Uint8Array(rowIndices.length * 4);
    const indicesView = new DataView(indicesPayload.buffer);
    for (let row = 0; row < rowIndices.length; row += 1) {
      indicesView.setUint32(row * 4, rowIndices[row]!, true);
    }
    buffers.push(indicesPayload, ...makePlanarVariableBuffers(indexedDictionary, field.logicalType, 0));
  } else if (repeatedVariableScalar) {
    valuePlane = planarVariableConstantValuePlane(
      validValues.length,
      validValues[0]!,
    );
    buffers.push(new Uint8Array(0));
  } else if (variable) {
    valuePlane = planarVariableZippedValuePlane(validValues.length, field.logicalType);
    buffers.push(...makePlanarVariableBuffers(validValues, field.logicalType, 0));
  } else {
    const flat = encodeProtoUint(1, BigInt(bitsPerValue!));
    const compression = encodeProtoBytes(1, flat);
    const zipped = concatBytes([
      encodeProtoBytes(1, compression),
      encodeProtoUint(3, BigInt(bitsPerValue!)),
      encodeProtoUint(5, BigInt(validValues.length)),
      encodeProtoUint(6, BigInt(validValues.length)),
    ]);
    valuePlane = encodeProtoBytes(2, zipped);
    buffers.push(concatBytes(validValues));
  }
  if (positions.length > 0) buffers.push(positionPayload);
  let page: ReturnType<typeof makeConstantPage> = {
    numRows: BigInt(encoded.length),
    priority: 0n,
    typeUrl: PLANAR_LAYOUT_TYPE,
    encoding: concatBytes([
      encodeProtoBytes(1, structuralPlane),
      encodeProtoBytes(2, valuePlane),
    ]),
    buffers,
  };
  if (variable && validValues.length > 0 && !allEqual && !repeatedVariableScalar) {
    const fsstValues = useIndexedValues ? indexedDictionary : validValues;
    const fsst = createFsstEncoder(fsstValues);
    if (fsst !== undefined) {
      let compressedValuePlane: Uint8Array;
      let compressedBuffers: Uint8Array[];
      if (useIndexedValues) {
        compressedValuePlane = planarIndexedValuePlane(
          encodeProtoBytes(1, encodeProtoUint(1, 32n)),
          planarVariableZippedDescriptor(indexedDictionary.length, field.logicalType, 0, fsst),
        );
        const indicesPayload = new Uint8Array(rowIndices.length * 4);
        const indicesView = new DataView(indicesPayload.buffer);
        for (let row = 0; row < rowIndices.length; row += 1) {
          indicesView.setUint32(row * 4, rowIndices[row]!, true);
        }
        compressedBuffers = [
          indicesPayload,
          ...makePlanarVariableBuffers(indexedDictionary, field.logicalType, 0, fsst),
        ];
      } else {
        compressedValuePlane = planarVariableZippedValuePlane(validValues.length, field.logicalType, 0, fsst);
        compressedBuffers = [...makePlanarVariableBuffers(validValues, field.logicalType, 0, fsst)];
      }
      if (positions.length > 0) compressedBuffers.push(positionPayload);
      page = choosePlanarPage(page, {
        numRows: BigInt(encoded.length),
        priority: 0n,
        typeUrl: PLANAR_LAYOUT_TYPE,
        encoding: concatBytes([
          encodeProtoBytes(1, structuralPlane),
          encodeProtoBytes(2, compressedValuePlane),
        ]),
        buffers: compressedBuffers,
      });
    }
  }
  if (fixedLength !== undefined && validValues.length > 0 &&
    fixedSparseEstimate !== Number.POSITIVE_INFINITY) {
    const fixedValuePlane = planarFixedLengthVariableZippedValuePlane(
      validValues.length,
      field.logicalType,
      fixedLength,
    );
    const fixedBuffers = [concatBytes(validValues)];
    if (positions.length > 0) fixedBuffers.push(positionPayload);
    page = choosePlanarPage(page, {
      numRows: BigInt(encoded.length),
      priority: 0n,
      typeUrl: PLANAR_LAYOUT_TYPE,
      encoding: concatBytes([
        encodeProtoBytes(1, structuralPlane),
        encodeProtoBytes(2, fixedValuePlane),
      ]),
      buffers: fixedBuffers,
    });
  }
  if (variable && validValues.length > 0) {
    for (const generalCompression of generalCompressionCandidates) {
      let generalValuePlane: Uint8Array;
      let generalBuffers: Uint8Array[];
      if (useIndexedValues) {
        const indicesEncoding = encodeProtoBytes(1, encodeProtoUint(1, 32n));
        const itemsEncoding = planarVariableZippedDescriptor(
          indexedDictionary.length,
          field.logicalType,
          0,
          undefined,
          generalCompression,
        );
        generalValuePlane = planarIndexedValuePlane(indicesEncoding, itemsEncoding);
        const indicesPayload = new Uint8Array(rowIndices.length * 4);
        const indicesView = new DataView(indicesPayload.buffer);
        for (let row = 0; row < rowIndices.length; row += 1) {
          indicesView.setUint32(row * 4, rowIndices[row]!, true);
        }
        generalBuffers = [
          indicesPayload,
          ...makePlanarVariableBuffers(
            indexedDictionary,
            field.logicalType,
            0,
            undefined,
            generalCompression,
            compressionEncoders,
          ),
        ];
      } else {
        generalValuePlane = planarVariableZippedValuePlane(
          validValues.length,
          field.logicalType,
          0,
          undefined,
          generalCompression,
        );
        generalBuffers = [...makePlanarVariableBuffers(
          validValues,
          field.logicalType,
          0,
          undefined,
          generalCompression,
          compressionEncoders,
        )];
      }
      if (positions.length > 0) generalBuffers.push(positionPayload);
      page = choosePlanarPage(page, {
        numRows: BigInt(encoded.length),
        priority: 0n,
        typeUrl: PLANAR_LAYOUT_TYPE,
        encoding: concatBytes([
          encodeProtoBytes(1, structuralPlane),
          encodeProtoBytes(2, generalValuePlane),
        ]),
        buffers: generalBuffers,
      });
      if (fixedLength !== undefined) {
        const [fixedGeneralData, fixedGeneralIndex] = makePlanarVariableBuffers(
          validValues,
          field.logicalType,
          0,
          undefined,
          generalCompression,
          compressionEncoders,
        );
        const fixedGeneralValuePlane = planarFixedLengthVariableGeneralZippedValuePlane(
          validValues.length,
          field.logicalType,
          fixedLength,
          generalCompression,
        );
        const fixedGeneralBuffers = [fixedGeneralData, fixedGeneralIndex];
        if (positions.length > 0) fixedGeneralBuffers.push(positionPayload);
        page = choosePlanarPage(page, {
          numRows: BigInt(encoded.length),
          priority: 0n,
          typeUrl: PLANAR_LAYOUT_TYPE,
          encoding: concatBytes([
            encodeProtoBytes(1, structuralPlane),
            encodeProtoBytes(2, fixedGeneralValuePlane),
          ]),
          buffers: fixedGeneralBuffers,
        });
      }
    }
  }
  return page;
}

function assertPlanarSparseWriterDomain(size: number, label: string): void {
  if (!Number.isSafeInteger(size) || size < 0 || size > MAX_PLANAR_SPARSE_DOMAIN_SIZE) {
    throw new LanceError('UNSUPPORTED_FEATURE', `Sparse ${label} domain is too large for this runtime`);
  }
}

function encodePlanarSparseSequence(values: readonly number[]): {
  readonly encoding: Uint8Array;
  readonly buffer?: Uint8Array;
} {
  if (values.length === 0) {
    return { encoding: encodeProtoBytes(3, new Uint8Array(0)) };
  }
  const byteLength = values.length * 8;
  if (!Number.isSafeInteger(byteLength) || byteLength > 0xffff_ffff) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Sparse structural sequence exceeds the in-memory writer limit');
  }
  const buffer = new Uint8Array(byteLength);
  const view = new DataView(buffer.buffer);
  for (let index = 0; index < values.length; index += 1) {
    view.setBigUint64(index * 8, BigInt(values[index]!), true);
  }
  return {
    encoding: encodeProtoBytes(1, encodeProtoUint(1, 64n)),
    buffer,
  };
}

function encodePlanarSparseValiditySet(
  valid: readonly boolean[],
  includeAllValid = false,
): {
  readonly payload: Uint8Array;
  readonly buffer?: Uint8Array;
} | undefined {
  const nullPositions: number[] = [];
  const validPositions: number[] = [];
  for (let index = 0; index < valid.length; index += 1) {
    (valid[index] ? validPositions : nullPositions).push(index);
  }
  if (nullPositions.length === 0 && validPositions.length === valid.length && !includeAllValid) return undefined;
  const useNullPositions = nullPositions.length <= validPositions.length;
  const positions = useNullPositions ? nullPositions : validPositions;
  const sequence = encodePlanarSparseSequence(positions);
  return {
    payload: concatBytes([
      encodeProtoUint(1, useNullPositions ? 1n : 2n),
      encodeProtoBytes(2, sequence.encoding),
      encodeProtoUint(3, BigInt(positions.length)),
    ]),
    ...(sequence.buffer === undefined ? {} : { buffer: sequence.buffer }),
  };
}

function isPlanarAxisDeltaIntegerType(logicalType: string): boolean {
  return logicalType === 'int8' || logicalType === 'uint8' ||
    logicalType === 'int16' || logicalType === 'uint16' ||
    logicalType === 'int32' || logicalType === 'uint32' ||
    logicalType === 'int64' || logicalType === 'uint64';
}

function planarFixedSizeListShape(logicalType: string): {
  readonly dimensions: readonly number[];
  readonly scalarType: string;
} {
  const dimensions: number[] = [];
  let scalarType = logicalType;
  while (fixedSizeListType(scalarType) !== undefined) {
    const fixed = fixedSizeListType(scalarType)!;
    dimensions.push(fixed.dimension);
    scalarType = fixed.itemType;
  }
  if (dimensions.length === 0) {
    throw new LanceError('INTERNAL_ERROR', 'Planar tensor writer needs a FixedSizeList type');
  }
  return { dimensions, scalarType };
}

function flattenPlanarTensorValue(
  value: unknown,
  dimensions: readonly number[],
  scalarType: string,
  fieldId: number,
  depth = 0,
): Uint8Array | undefined {
  if (depth === dimensions.length) {
    if (value === null) return undefined;
    if (value === undefined || (typeof value !== 'string' && typeof value !== 'number' &&
        typeof value !== 'bigint' && typeof value !== 'boolean' && !(value instanceof Uint8Array))) {
      throw new LanceError('INVALID_ARGUMENT', `FixedSizeList field ${fieldId} must contain primitive values`);
    }
    return encodeScalar(value as LancePrimitiveValue, scalarType);
  }
  if (value === null) return undefined;
  if (!Array.isArray(value)) {
    throw new LanceError('INVALID_ARGUMENT', `FixedSizeList field ${fieldId} rows must contain arrays`);
  }
  const dimension = dimensions[depth]!;
  if (value.length !== dimension) {
    throw new LanceError(
      'INVALID_ARGUMENT',
      `FixedSizeList field ${fieldId} rows must contain ${dimension} items at dimension ${depth}`,
    );
  }
  const encoded: Uint8Array[] = [];
  let hasNullChild = false;
  for (const child of value) {
    const item = flattenPlanarTensorValue(child, dimensions, scalarType, fieldId, depth + 1);
    if (item === undefined) hasNullChild = true;
    else encoded.push(item);
  }
  return hasNullChild ? undefined : concatBytes(encoded);
}

function packPlanarTensorBooleans(values: Uint8Array): Uint8Array {
  const packed = new Uint8Array(Math.ceil(values.byteLength / 8));
  for (let index = 0; index < values.byteLength; index += 1) {
    if (values[index] === 1) packed[Math.floor(index / 8)]! |= 1 << (index % 8);
  }
  return packed;
}

function encodePlanarFixedSizeListCompression(
  dimensions: readonly number[],
  scalarBits: number,
  leafCodec?: Uint8Array,
  validityLayers?: readonly boolean[],
): Uint8Array {
  let values = leafCodec ?? encodeProtoBytes(1, encodeProtoUint(1, BigInt(scalarBits)));
  for (let index = dimensions.length - 1; index >= 0; index -= 1) {
    values = encodeProtoBytes(11, concatBytes([
      encodeProtoUint(1, BigInt(dimensions[index]!)),
      encodeProtoBytes(2, values),
      ...(validityLayers?.[index] === true ? [encodeProtoUint(3, 1n)] : []),
    ]));
  }
  return values;
}

function planarPcodecCompression(
  dimensions: readonly number[],
  scalarBits: 16 | 32 | 64,
): Uint8Array {
  return encodeProtoBytes(18, encodeProtoBytes(
    1,
    encodePlanarFixedSizeListCompression(dimensions, scalarBits),
  ));
}

function planarTensorScalarValues(
  rows: readonly Uint8Array[],
  widthBits: number,
): Uint8Array[] {
  const widthBytes = widthBits / 8;
  const values: Uint8Array[] = [];
  for (const row of rows) {
    if (row.byteLength % widthBytes !== 0) {
      throw new LanceError('INTERNAL_ERROR', 'FixedSizeList row does not match its scalar width');
    }
    for (let offset = 0; offset < row.byteLength; offset += widthBytes) {
      values.push(row.subarray(offset, offset + widthBytes));
    }
  }
  return values;
}

function encodePlanarTensorInlineBitpackedBuffer(
  bytes: Uint8Array,
  widthBits: 8 | 16 | 32 | 64 | 128,
  packedBits: number,
): Uint8Array {
  const widthBytes = widthBits / 8;
  if (bytes.byteLength % widthBytes !== 0 || packedBits < 0 || packedBits > widthBits) {
    throw new LanceError('INTERNAL_ERROR', 'Planar FixedSizeList InlineBitpacking input is invalid');
  }
  const itemCount = bytes.byteLength / widthBytes;
  const blocks: Uint8Array[] = [];
  for (let start = 0; start < itemCount; start += 1024) {
    const values = Array.from({ length: 1024 }, () => 0n);
    const segmentCount = Math.min(1024, itemCount - start);
    for (let index = 0; index < segmentCount; index += 1) {
      const offset = (start + index) * widthBytes;
      let value = 0n;
      for (let byte = widthBytes - 1; byte >= 0; byte -= 1) {
        value = (value << 8n) | BigInt(bytes[offset + byte]!);
      }
      values[index] = value;
    }
    const header = new Uint8Array(widthBytes);
    writePlanarLittleEndianWord(header, 0, widthBytes, BigInt(packedBits));
    const payload = widthBits === 128
      ? encodePlanarPackedBlock128(values, packedBits)
      : encodePlanarFastLanesBlock(values, widthBits, packedBits);
    blocks.push(header, payload);
  }
  return concatBytes(blocks);
}

function encodePlanarTensorShiftedBitpackedRow(
  bytes: Uint8Array,
  widthBits: 16 | 32 | 64,
  packedBits: number,
  trailingZeroBits: number,
): Uint8Array {
  const widthBytes = widthBits / 8;
  if (bytes.byteLength % widthBytes !== 0) {
    throw new LanceError('INTERNAL_ERROR', 'Planar ShiftedBitpacking input has an invalid byte length');
  }
  const itemCount = bytes.byteLength / widthBytes;
  const blocks: Uint8Array[] = [];
  for (let start = 0; start < itemCount; start += 1024) {
    const count = Math.min(1024, itemCount - start);
    const values = new Array<bigint>(count);
    for (let index = 0; index < count; index += 1) {
      const offset = (start + index) * widthBytes;
      let value = 0n;
      for (let byte = widthBytes - 1; byte >= 0; byte -= 1) {
        value = (value << 8n) | BigInt(bytes[offset + byte]!);
      }
      values[index] = value >> BigInt(trailingZeroBits);
    }
    blocks.push(count === 1024
      ? encodePlanarFastLanesBlock(values, widthBits, packedBits)
      : encodePlanarDenseBitpackedValues(values, packedBits));
  }
  return concatBytes(blocks);
}

function planarTensorShiftedBitpackingParameters(
  scalarValues: readonly Uint8Array[],
  widthBits: number,
): { readonly packedBits: number; readonly trailingZeroBits: number } | undefined {
  if (scalarValues.length === 0 || (widthBits !== 16 && widthBits !== 32 && widthBits !== 64)) return undefined;
  const widthBytes = widthBits / 8;
  let trailingZeroBits = widthBits;
  const words: bigint[] = [];
  for (const bytes of scalarValues) {
    if (bytes.byteLength !== widthBytes) {
      throw new LanceError('INTERNAL_ERROR', 'Planar ShiftedBitpacking scalar width is invalid');
    }
    let word = 0n;
    for (let byte = widthBytes - 1; byte >= 0; byte -= 1) {
      word = (word << 8n) | BigInt(bytes[byte]!);
    }
    words.push(word);
    let zeros = 0;
    while (zeros < widthBits && ((word >> BigInt(zeros)) & 1n) === 0n) zeros += 1;
    trailingZeroBits = Math.min(trailingZeroBits, zeros);
  }
  if (trailingZeroBits === 0) return undefined;
  trailingZeroBits = Math.min(trailingZeroBits, widthBits - 1);
  let packedBits = 0;
  for (const word of words) {
    const shifted = word >> BigInt(trailingZeroBits);
    const bits = shifted === 0n ? 0 : shifted.toString(2).length;
    packedBits = Math.max(packedBits, bits);
  }
  packedBits = Math.max(packedBits, 1);
  if (packedBits + trailingZeroBits > widthBits) return undefined;
  return { packedBits, trailingZeroBits };
}

function encodePlanarAxisDeltaCompression(
  dimensions: readonly number[],
  scalarBits: number,
  axis: number,
): Uint8Array {
  let innerStride = 1n;
  for (let index = axis + 1; index < dimensions.length; index += 1) {
    innerStride *= BigInt(dimensions[index]!);
  }
  return encodeProtoBytes(16, concatBytes([
    encodeProtoBytes(1, encodePlanarFixedSizeListCompression(dimensions, scalarBits)),
    encodeProtoUint(2, BigInt(dimensions[axis]!)),
    encodeProtoUint(3, innerStride),
  ]));
}

function planarAxisDeltaRow(
  input: Uint8Array,
  dimensions: readonly number[],
  scalarType: string,
  axis: number,
): Uint8Array {
  const widthBytes = primitiveByteWidth(scalarType);
  if (input.byteLength % widthBytes !== 0) {
    throw new LanceError('INTERNAL_ERROR', 'AxisDelta input row does not match its integer width');
  }
  const elementCount = input.byteLength / widthBytes;
  let innerStride = 1;
  for (let index = axis + 1; index < dimensions.length; index += 1) {
    innerStride *= dimensions[index]!;
  }
  const spanLength = dimensions[axis]! * innerStride;
  if (!Number.isSafeInteger(spanLength) || spanLength <= 0 || elementCount % spanLength !== 0) {
    throw new LanceError('INTERNAL_ERROR', 'AxisDelta span does not divide its integer tensor');
  }
  const mask = (1n << BigInt(widthBytes * 8)) - 1n;
  const originals = new Array<bigint>(elementCount);
  for (let index = 0; index < elementCount; index += 1) {
    let value = 0n;
    const offset = index * widthBytes;
    for (let byteIndex = 0; byteIndex < widthBytes; byteIndex += 1) {
      value |= BigInt(input[offset + byteIndex]!) << BigInt(byteIndex * 8);
    }
    originals[index] = value;
  }
  const output = input.slice();
  for (let base = 0; base < elementCount; base += spanLength) {
    for (let index = innerStride; index < spanLength; index += 1) {
      const position = base + index;
      const delta = (originals[position]! - originals[position - innerStride]!) & mask;
      let value = delta;
      const offset = position * widthBytes;
      for (let byteIndex = 0; byteIndex < widthBytes; byteIndex += 1) {
        output[offset + byteIndex] = Number(value & 0xffn);
        value >>= 8n;
      }
    }
  }
  return output;
}

function planarGeneralCompressionEncoding(
  scheme: LanceBufferCompression,
  values: Uint8Array,
): Uint8Array {
  const bufferCompression = encodeProtoUint(1, scheme === 'lz4' ? 1n : 2n);
  return encodeProtoBytes(10, concatBytes([
    encodeProtoBytes(1, bufferCompression),
    encodeProtoBytes(3, values),
  ]));
}

function encodePlanarFullZipTensorOffsets(offsets: readonly number[], dataLength: number): Uint8Array {
  const indexWidth = fullZipRowIndexWidth(dataLength);
  const byteLength = offsets.length * indexWidth;
  if (!Number.isSafeInteger(byteLength) || byteLength > 0xffff_ffff) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'FixedSizeList tensor row index exceeds the writer limit');
  }
  const buffer = new Uint8Array(byteLength);
  const view = new DataView(buffer.buffer);
  for (let index = 0; index < offsets.length; index += 1) {
    const offset = offsets[index]!;
    const byteOffset = index * indexWidth;
    if (indexWidth === 1) view.setUint8(byteOffset, offset);
    else if (indexWidth === 2) view.setUint16(byteOffset, offset, true);
    else if (indexWidth === 4) view.setUint32(byteOffset, offset, true);
    else view.setBigUint64(byteOffset, BigInt(offset), true);
  }
  return buffer;
}

function makePlanarSparseTensorZippedPage(
  rows: readonly LancePrimitiveColumnValue[],
  field: LanceFieldDescriptor,
  dimensions: readonly number[],
  scalarType: string,
  materializedRows: readonly Uint8Array[],
  valueCompression: Uint8Array,
  generalCompression?: PlanarGeneralCompressionSettings,
  compressionEncoders?: LanceCompressionEncoders,
  variableFrameAddressing = false,
): ReturnType<typeof makeConstantPage> {
  const valid = rows.map((row) => row !== null);
  if (valid.some((isValid) => !isValid) && !field.nullable) {
    throw new LanceError('INVALID_ARGUMENT', `FixedSizeList field ${field.id} is not nullable`);
  }
  const validity = encodePlanarSparseValiditySet(valid, true);
  const structuralLayer = validity === undefined ? undefined : encodeProtoBytes(1, validity.payload);
  const sparseStructure = structuralLayer === undefined
    ? new Uint8Array(0)
    : encodeProtoBytes(1, structuralLayer);
  const structuralPlane = encodeProtoBytes(2, sparseStructure);
  const elementCount = dimensions.reduce((product, dimension) => product * BigInt(dimension), 1n);
  const rawFrameBytes = scalarType === 'bool'
    ? (elementCount + 7n) / 8n
    : elementCount * BigInt(primitiveByteWidth(scalarType));
  if (rawFrameBytes <= 0n) {
    throw new LanceError('INTERNAL_ERROR', 'FixedSizeList tensor frame must have a positive width');
  }

  let valueFrames = materializedRows;
  if (generalCompression !== undefined) {
    valueFrames = materializedRows.map((value) => compressLanceBuffer(
      compressionEncoders,
      generalCompression.scheme,
      value,
      generalCompression.level,
    ));
  }

  let zipped: Uint8Array;
  let valueBuffers: readonly Uint8Array[];
  const compression = generalCompression === undefined
    ? valueCompression
    : planarGeneralCompressionEncoding(generalCompression.scheme, valueCompression);
  if (generalCompression === undefined && !variableFrameAddressing) {
    const frameLength = valueFrames[0]?.byteLength ?? Number(rawFrameBytes);
    if (!Number.isSafeInteger(frameLength) || frameLength <= 0 || frameLength * 8 > 0xffff_ffff ||
      valueFrames.some((frame) => frame.byteLength !== frameLength)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'FixedSizeList tensor frame width exceeds the Zipped limit');
    }
    zipped = concatBytes([
      encodeProtoBytes(1, compression),
      encodeProtoUint(3, BigInt(frameLength) * 8n),
      encodeProtoUint(5, BigInt(valueFrames.length)),
      encodeProtoUint(6, BigInt(valueFrames.length)),
    ]);
    valueBuffers = [concatBytes(valueFrames)];
  } else {
    const frames: Uint8Array[] = [];
    const offsets = [0];
    let totalBytes = 0;
    for (const frame of valueFrames) {
      if (frame.byteLength > 0xffff_ffff) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'FixedSizeList tensor frame exceeds the 32-bit offset range');
      }
      const lengthPrefix = new Uint8Array(4);
      new DataView(lengthPrefix.buffer).setUint32(0, frame.byteLength, true);
      frames.push(lengthPrefix, frame);
      totalBytes += lengthPrefix.byteLength + frame.byteLength;
      if (!Number.isSafeInteger(totalBytes) || totalBytes > 0xffff_ffff) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'FixedSizeList tensor frames exceed the 32-bit page limit');
      }
      offsets.push(totalBytes);
    }
    const payload = concatBytes(frames);
    const rowOffsets = encodePlanarFullZipTensorOffsets(offsets, payload.byteLength);
    zipped = concatBytes([
      encodeProtoBytes(1, compression),
      encodeProtoUint(4, 32n),
      encodeProtoUint(5, BigInt(valueFrames.length)),
      encodeProtoUint(6, BigInt(valueFrames.length)),
    ]);
    valueBuffers = [payload, rowOffsets];
  }
  const valuePlane = encodeProtoBytes(2, zipped);
  const pageBuffers = [
    ...valueBuffers,
    ...(validity?.buffer === undefined ? [] : [validity.buffer]),
  ];
  return {
    numRows: BigInt(rows.length),
    priority: 0n,
    typeUrl: PLANAR_LAYOUT_TYPE,
    encoding: concatBytes([
      encodeProtoBytes(1, structuralPlane),
      encodeProtoBytes(2, valuePlane),
    ]),
    buffers: pageBuffers,
  };
}

interface PlanarFixedSizeListDictionaryRow {
  readonly validity: readonly (readonly boolean[])[];
  readonly validityBuffers: readonly Uint8Array[];
  readonly leafValues: Uint8Array;
  readonly allLeafValuesNull: boolean;
  readonly key: string;
}

interface PlanarFixedSizeListDictionaryStructure { readonly layers: readonly Uint8Array[]; readonly buffers: readonly Uint8Array[]; readonly materialized: readonly boolean[]; readonly numRows: bigint; }

function planarFixedSizeListDictionaryRow(
  value: unknown,
  dimensions: readonly number[],
  scalarType: string,
  fieldId: number,
): PlanarFixedSizeListDictionaryRow {
  if (value === null) {
    throw new LanceError('INTERNAL_ERROR', 'Null FixedSizeList rows are represented by sparse structure');
  }
  const validity = dimensions.map(() => [] as boolean[]);
  const scalarBytes = isNullType(scalarType) ? 0 : scalarType === 'bool' ? 1 : primitiveByteWidth(scalarType);
  const zero = new Uint8Array(scalarBytes);
  const leafValues: Uint8Array[] = [];
  let allLeafValuesNull = true;
  const visit = (current: unknown, depth: number): void => {
    if (depth === dimensions.length) {
      if (current === null) {
        leafValues.push(zero);
        return;
      }
      if (isNullType(scalarType)) {
        throw new LanceError('INVALID_ARGUMENT', `FixedSizeList field ${fieldId} must contain null items`);
      }
      if (current === undefined || (typeof current !== 'string' && typeof current !== 'number' &&
          typeof current !== 'bigint' && typeof current !== 'boolean' && !(current instanceof Uint8Array))) {
        throw new LanceError('INVALID_ARGUMENT', `FixedSizeList field ${fieldId} must contain primitive values`);
      }
      leafValues.push(encodeScalar(current as LancePrimitiveValue, scalarType));
      allLeafValuesNull = false;
      return;
    }

    const dimension = dimensions[depth]!;
    let children: readonly unknown[];
    if (current === null) {
      children = new Array<null>(dimension).fill(null);
    } else if (Array.isArray(current)) {
      if (current.length !== dimension) {
        throw new LanceError(
          'INVALID_ARGUMENT',
          `FixedSizeList field ${fieldId} rows must contain ${dimension} items at dimension ${depth}`,
        );
      }
      children = current;
    } else {
      throw new LanceError('INVALID_ARGUMENT', `FixedSizeList field ${fieldId} rows must contain arrays or null`);
    }
    for (const child of children) {
      validity[depth]!.push(child !== null);
      visit(child, depth + 1);
    }
  };
  visit(value, 0);

  const validityBuffers = validity.map((layer) => {
    const bitmap = new Uint8Array(Math.ceil(layer.length / 8));
    for (let index = 0; index < layer.length; index += 1) {
      if (layer[index]) bitmap[Math.floor(index / 8)]! |= 1 << (index % 8);
    }
    return bitmap;
  });
  const encodedLeafValues = concatBytes(leafValues);
  const leafBytes = scalarType === 'bool'
    ? packPlanarTensorBooleans(encodedLeafValues)
    : encodedLeafValues;
  return {
    validity,
    validityBuffers,
    leafValues: leafBytes,
    allLeafValuesNull,
    key: miniBlockDictionaryKey(concatBytes([...validityBuffers, leafBytes])),
  };
}

function planarFixedSizeListDictionaryCandidateBuffers(
  rows: readonly PlanarFixedSizeListDictionaryRow[],
  hasValidityLayers: readonly boolean[],
  encodeLeaf: (bytes: Uint8Array) => Uint8Array,
): Uint8Array | undefined {
  const frames: Uint8Array[] = [];
  let totalBytes = 0;
  for (const row of rows) {
    const buffers = row.validityBuffers.filter((_, index) => hasValidityLayers[index]);
    const leaf = encodeLeaf(row.leafValues);
    const frame = concatBytes([...buffers, leaf]);
    totalBytes += frame.byteLength;
    if (!Number.isSafeInteger(totalBytes) || totalBytes > 0xffff_ffff) return undefined;
    frames.push(frame);
  }
  return concatBytes(frames);
}

function encodePlanarTensorRleFrame(
  values: Uint8Array,
  scalarBits: number,
  runLengthBits: 8 | 16 | 32 = 16,
): Uint8Array | undefined {
  if (![8, 16, 32, 64, 128, 256].includes(scalarBits) ||
      ![8, 16, 32].includes(runLengthBits)) return undefined;
  const valueWidth = scalarBits / 8;
  if (values.byteLength === 0 || values.byteLength % valueWidth !== 0) return undefined;
  const maxRunLength = runLengthBits === 32 ? 0xffff_ffff : (2 ** runLengthBits) - 1;

  const runValues: Uint8Array[] = [];
  const runLengths: number[] = [];
  for (let offset = 0; offset < values.byteLength; offset += valueWidth) {
    const value = values.subarray(offset, offset + valueWidth);
    const lastRun = runValues.length - 1;
    if (lastRun >= 0 && runLengths[lastRun]! < maxRunLength && bytesEqual(runValues[lastRun]!, value)) {
      runLengths[lastRun]! += 1;
    } else {
      runValues.push(value.slice());
      runLengths.push(1);
    }
  }

  const runLengthWidth = runLengthBits / 8;
  const valuesByteLength = runValues.length * valueWidth;
  const runLengthsByteLength = runLengths.length * runLengthWidth;
  const frameByteLength = 8 + valuesByteLength + runLengthsByteLength;
  if (!Number.isSafeInteger(valuesByteLength) || !Number.isSafeInteger(runLengthsByteLength) ||
      !Number.isSafeInteger(frameByteLength) || frameByteLength > 0xffff_ffff) {
    return undefined;
  }
  const valuesBuffer = concatBytes(runValues);
  const runLengthsBuffer = new Uint8Array(runLengthsByteLength);
  const runLengthsView = new DataView(runLengthsBuffer.buffer);
  runLengths.forEach((length, index) => {
    const offset = index * runLengthWidth;
    if (runLengthBits === 8) runLengthsView.setUint8(offset, length);
    else if (runLengthBits === 16) runLengthsView.setUint16(offset, length, true);
    else runLengthsView.setUint32(offset, length, true);
  });
  const frame = new Uint8Array(frameByteLength);
  new DataView(frame.buffer).setBigUint64(0, BigInt(valuesBuffer.byteLength), true);
  frame.set(valuesBuffer, 8);
  frame.set(runLengthsBuffer, 8 + valuesBuffer.byteLength);
  return frame;
}

function planarTensorRleLeafEncoding(
  scalarBits: number,
  runLengthBits: 8 | 16 | 32 = 16,
): Uint8Array {
  const runValues = encodeProtoBytes(1, encodeProtoUint(1, BigInt(scalarBits)));
  const runLengths = encodeProtoBytes(1, encodeProtoUint(1, BigInt(runLengthBits)));
  return encodeProtoBytes(8, concatBytes([
    encodeProtoBytes(1, runValues),
    encodeProtoBytes(2, runLengths),
  ]));
}

function planarTensorRleCandidates(
  values: readonly Uint8Array[],
  scalarBits: number,
): readonly {
  readonly runLengthBits: 8 | 16 | 32;
  readonly leafEncoding: Uint8Array;
  readonly frames: readonly Uint8Array[];
}[] {
  if (values.length === 0) return [];
  const candidates: Array<{
    readonly runLengthBits: 8 | 16 | 32;
    readonly leafEncoding: Uint8Array;
    readonly frames: readonly Uint8Array[];
  }> = [];
  for (const runLengthBits of [8, 16, 32] as const) {
    const frames: Uint8Array[] = [];
    let valid = true;
    for (const value of values) {
      const frame = encodePlanarTensorRleFrame(value, scalarBits, runLengthBits);
      if (frame === undefined) {
        valid = false;
        break;
      }
      frames.push(frame);
    }
    if (valid) {
      candidates.push({
        runLengthBits,
        leafEncoding: planarTensorRleLeafEncoding(scalarBits, runLengthBits),
        frames,
      });
    }
  }
  return candidates;
}

function planarFixedSizeListDictionaryRleCandidate(
  rows: readonly PlanarFixedSizeListDictionaryRow[],
  dimensions: readonly number[],
  scalarBits: number,
  hasValidityLayers: readonly boolean[],
): PlanarDictionaryItemCandidate[] {
  if (![8, 16, 32, 64, 128, 256].includes(scalarBits) ||
      dimensions.length !== hasValidityLayers.length || rows.length === 0) {
    return [];
  }
  const widthBytes = scalarBits / 8;
  let scalarCountBig = 1n;
  for (const dimension of dimensions) scalarCountBig *= BigInt(dimension);
  const totalScalarCountBig = scalarCountBig * BigInt(rows.length);
  if (scalarCountBig > BigInt(Number.MAX_SAFE_INTEGER) ||
      totalScalarCountBig > BigInt(Number.MAX_SAFE_INTEGER)) {
    return [];
  }
  const scalarCount = Number(scalarCountBig);
  const totalScalarCount = Number(totalScalarCountBig);
  const rowByteLength = scalarCount * widthBytes;
  if (!Number.isSafeInteger(rowByteLength) || rows.some((row) => row.leafValues.byteLength !== rowByteLength)) {
    return [];
  }

  const validityBuffers: Uint8Array[] = [];
  let childCountPerRow = 1n;
  for (let layerIndex = 0; layerIndex < dimensions.length; layerIndex += 1) {
    childCountPerRow *= BigInt(dimensions[layerIndex]!);
    if (!hasValidityLayers[layerIndex]) continue;
    const childCountBig = childCountPerRow * BigInt(rows.length);
    if (childCountBig > BigInt(Number.MAX_SAFE_INTEGER)) return [];
    const childCount = Number(childCountBig);
    const bitmap = new Uint8Array(Math.ceil(childCount / 8));
    let position = 0;
    for (const row of rows) {
      const validity = row.validity[layerIndex]!;
      if (validity.length !== Number(childCountPerRow)) return [];
      for (const valid of validity) {
        if (valid) bitmap[Math.floor(position / 8)]! |= 1 << (position % 8);
        position += 1;
      }
    }
    validityBuffers.push(bitmap);
  }

  const runValues: Uint8Array[] = [];
  const runLengths: number[] = [];
  for (const row of rows) {
    for (let offset = 0; offset < row.leafValues.byteLength; offset += widthBytes) {
      const value = row.leafValues.subarray(offset, offset + widthBytes);
      const lastRun = runValues.length - 1;
      if (lastRun >= 0 && bytesEqual(runValues[lastRun]!, value)) {
        runLengths[lastRun]! += 1;
      } else {
        runValues.push(value.slice());
        runLengths.push(1);
      }
    }
  }
  if (runValues.length === 0 || runValues.length > totalScalarCount) return [];
  const runValuesEncoding = encodeProtoBytes(1, encodeProtoUint(1, BigInt(scalarBits)));
  const candidates: PlanarDictionaryItemCandidate[] = [];
  for (const runLengthBits of [8, 16, 32] as const) {
    const maxRunLength = runLengthBits === 32 ? 0xffff_ffff : (2 ** runLengthBits) - 1;
    const encodedRunValues: Uint8Array[] = [];
    const encodedRunLengths: number[] = [];
    for (let run = 0; run < runValues.length; run += 1) {
      let remaining = runLengths[run]!;
      while (remaining > maxRunLength) {
        encodedRunValues.push(runValues[run]!);
        encodedRunLengths.push(maxRunLength);
        remaining -= maxRunLength;
      }
      encodedRunValues.push(runValues[run]!);
      encodedRunLengths.push(remaining);
    }

    const runValuesBuffer = concatBytes(encodedRunValues);
    const runLengthWidth = runLengthBits / 8;
    const runLengthsBuffer = new Uint8Array(encodedRunLengths.length * runLengthWidth);
    const runLengthsView = new DataView(runLengthsBuffer.buffer);
    encodedRunLengths.forEach((length, index) => {
      const offset = index * runLengthWidth;
      if (runLengthBits === 8) runLengthsView.setUint8(offset, length);
      else if (runLengthBits === 16) runLengthsView.setUint16(offset, length, true);
      else runLengthsView.setUint32(offset, length, true);
    });
    const frameByteLength = 8 + runValuesBuffer.byteLength + runLengthsBuffer.byteLength;
    if (!Number.isSafeInteger(frameByteLength) || frameByteLength > 0xffff_ffff) continue;
    const rleFrame = new Uint8Array(frameByteLength);
    new DataView(rleFrame.buffer).setBigUint64(0, BigInt(runValuesBuffer.byteLength), true);
    rleFrame.set(runValuesBuffer, 8);
    rleFrame.set(runLengthsBuffer, 8 + runValuesBuffer.byteLength);

    const runLengthsEncoding = encodeProtoBytes(1, encodeProtoUint(1, BigInt(runLengthBits)));
    const rleEncoding = encodeProtoBytes(8, concatBytes([
      encodeProtoBytes(1, runValuesEncoding),
      encodeProtoBytes(2, runLengthsEncoding),
    ]));
    candidates.push({
      compression: encodePlanarFixedSizeListCompression(
        dimensions,
        scalarBits,
        rleEncoding,
        hasValidityLayers,
      ),
      buffer: concatBytes([...validityBuffers, rleFrame]),
    });
  }
  return candidates;
}

function makePlanarFixedSizeListDictionaryPage(
  rows: readonly unknown[],
  field: LanceFieldDescriptor,
  dimensions: readonly number[],
  scalarType: string,
  compressionEncoders: LanceCompressionEncoders | undefined,
  rawPage: ReturnType<typeof makeConstantPage>,
  nestedStructure?: PlanarFixedSizeListDictionaryStructure,
): ReturnType<typeof makeConstantPage> | undefined {
  if (planarPcodecSettings(field, scalarType) !== undefined) return undefined;
  const settings = lanceDictionarySettings(field);
  const maxDictionaryItems = lanceDictionaryCardinalityLimit(rows.length, settings);
  if (rows.length < settings.minimumValues || maxDictionaryItems === 0) return undefined;
  const materializedRows = nestedStructure?.materialized ?? new Array<boolean>(rows.length).fill(true);
  if (materializedRows.length !== rows.length) {
    throw new LanceError('INTERNAL_ERROR', 'FixedSizeList dictionary materialization does not match its row domain');
  }

  const dictionaryRows: PlanarFixedSizeListDictionaryRow[] = [];
  const dictionaryIndices = new Map<string, number>();
  const indices = new Array<number>(rows.length).fill(0);
  let dictionaryByteLength = 0;
  const maxDictionaryBytes = 64 * 1024 * 1024;

  for (let rowIndex = 0; rowIndex < rows.length; rowIndex += 1) {
    const value = rows[rowIndex];
    if (!materializedRows[rowIndex]) continue;
    if (value === null) continue;
    if (value === undefined) {
      throw new LanceError('INVALID_ARGUMENT', `FixedSizeList field ${field.id} has an undefined row`);
    }
    const encoded = planarFixedSizeListDictionaryRow(value, dimensions, scalarType, field.id);
    let dictionaryIndex = dictionaryIndices.get(encoded.key);
    if (dictionaryIndex === undefined) {
      if (dictionaryRows.length >= maxDictionaryItems) return undefined;
      dictionaryByteLength += encoded.leafValues.byteLength +
        encoded.validityBuffers.reduce((size, buffer) => size + buffer.byteLength, 0);
      if (!Number.isSafeInteger(dictionaryByteLength) || dictionaryByteLength > maxDictionaryBytes) {
        return undefined;
      }
      dictionaryIndex = dictionaryRows.length;
      dictionaryIndices.set(encoded.key, dictionaryIndex);
      dictionaryRows.push(encoded);
    }
    indices[rowIndex] = dictionaryIndex;
  }
  if (dictionaryRows.length === 0) return undefined;

  const hasValidityLayers = dimensions.map((_, layerIndex) =>
    dictionaryRows.some((row) => row.validity[layerIndex]!.some((valid) => !valid)));
  const scalarBits = scalarType === 'bool' ? 1 : primitiveBitWidth(scalarType);
  const scalarCountBig = dimensions.reduce((count, dimension) => count * BigInt(dimension), 1n);
  if (scalarCountBig > BigInt(Number.MAX_SAFE_INTEGER)) return undefined;
  const scalarCount = Number(scalarCountBig);

  const dictionaryItemCandidates: PlanarDictionaryItemCandidate[] = [];
  const flatLeaf = encodeProtoBytes(1, encodeProtoUint(1, BigInt(scalarBits)));
  const flatBuffer = planarFixedSizeListDictionaryCandidateBuffers(
    dictionaryRows,
    hasValidityLayers,
    (bytes) => bytes,
  );
  if (flatBuffer !== undefined) {
    dictionaryItemCandidates.push({
      compression: encodePlanarFixedSizeListCompression(
        dimensions,
        scalarBits,
        flatLeaf,
        hasValidityLayers,
      ),
      buffer: flatBuffer,
    });
  }

  dictionaryItemCandidates.push(...planarFixedSizeListDictionaryRleCandidate(
    dictionaryRows,
    dimensions,
    scalarBits,
    hasValidityLayers,
  ));

  if (dictionaryRows.every((row) => row.allLeafValuesNull)) {
    const nullConstant = encodeProtoBytes(3, new Uint8Array(0));
    const buffer = planarFixedSizeListDictionaryCandidateBuffers(
      dictionaryRows,
      hasValidityLayers,
      () => new Uint8Array(0),
    );
    if (buffer !== undefined) {
      dictionaryItemCandidates.push({
        compression: encodePlanarFixedSizeListCompression(
          dimensions,
          scalarBits,
          nullConstant,
          hasValidityLayers,
        ),
        buffer,
      });
    }
  }

  if ((scalarBits === 16 || scalarBits === 32 || scalarBits === 64) &&
      planarByteStreamSplitShouldUse(
        field,
        planarTensorScalarValues(dictionaryRows.map((row) => row.leafValues), scalarBits),
        scalarBits,
      )) {
    const widthBits = scalarBits as 16 | 32 | 64;
    const byteStreamSplit = planarByteStreamSplit(widthBits);
    const buffer = planarFixedSizeListDictionaryCandidateBuffers(
      dictionaryRows,
      hasValidityLayers,
      (bytes) => encodePlanarByteStreamSplitFrame(bytes, widthBits),
    );
    if (buffer !== undefined) {
      dictionaryItemCandidates.push({
        compression: encodePlanarFixedSizeListCompression(
          dimensions,
          scalarBits,
          byteStreamSplit,
          hasValidityLayers,
        ),
        buffer,
      });
    }
  }

  if ([8, 16, 32, 64, 128].includes(scalarBits)) {
    const widthBits = scalarBits as 8 | 16 | 32 | 64 | 128;
    const packedBits = planarChunkedPackedBitWidth(
      dictionaryRows.map((row) => row.leafValues),
      widthBits,
    );
    if (packedBits !== undefined && packedBits < widthBits) {
      const outOfLine = encodeProtoBytes(4, concatBytes([
        encodeProtoUint(1, BigInt(widthBits)),
        encodeProtoBytes(3, encodeProtoBytes(1, encodeProtoUint(1, BigInt(packedBits)))),
      ]));
      const outOfLineBuffer = planarFixedSizeListDictionaryCandidateBuffers(
        dictionaryRows,
        hasValidityLayers,
        (bytes) => encodePlanarChunkedOutOfLineBuffer(bytes, scalarCount, widthBits, packedBits),
      );
      if (outOfLineBuffer !== undefined) {
        dictionaryItemCandidates.push({
          compression: encodePlanarFixedSizeListCompression(
            dimensions,
            scalarBits,
            outOfLine,
            hasValidityLayers,
          ),
          buffer: outOfLineBuffer,
        });
      }

      const inline = encodeProtoBytes(5, encodeProtoUint(1, BigInt(widthBits)));
      const inlineBuffer = planarFixedSizeListDictionaryCandidateBuffers(
        dictionaryRows,
        hasValidityLayers,
        (bytes) => encodePlanarTensorInlineBitpackedBuffer(bytes, widthBits, packedBits),
      );
      if (inlineBuffer !== undefined) {
        dictionaryItemCandidates.push({
          compression: encodePlanarFixedSizeListCompression(
            dimensions,
            scalarBits,
            inline,
            hasValidityLayers,
          ),
          buffer: inlineBuffer,
        });
      }
    }
  }

  if (scalarBits === 16 || scalarBits === 32 || scalarBits === 64) {
    const widthBits = scalarBits as 16 | 32 | 64;
    const scalarValues = planarTensorScalarValues(
      dictionaryRows.map((row) => row.leafValues),
      widthBits,
    );
    const shifted = planarUsesCurrentCodecs(field)
      ? planarTensorShiftedBitpackingParameters(scalarValues, widthBits) : undefined;
    if (shifted !== undefined) {
      const shiftedLeaf = encodeProtoBytes(20, concatBytes([
        encodeProtoUint(1, BigInt(widthBits)),
        encodeProtoUint(2, BigInt(shifted.packedBits)),
        encodeProtoUint(3, BigInt(shifted.trailingZeroBits)),
      ]));
      const shiftedBuffer = planarFixedSizeListDictionaryCandidateBuffers(
        dictionaryRows,
        hasValidityLayers,
        (bytes) => encodePlanarTensorShiftedBitpackedRow(
          bytes,
          widthBits,
          shifted.packedBits,
          shifted.trailingZeroBits,
        ),
      );
      if (shiftedBuffer !== undefined) {
        dictionaryItemCandidates.push({
          compression: encodePlanarFixedSizeListCompression(
            dimensions,
            scalarBits,
            shiftedLeaf,
            hasValidityLayers,
          ),
          buffer: shiftedBuffer,
          generalCompressionAllowed: false,
        });
      }
    }
  }

  const axisDeltaMode = planarAxisDeltaMode(field);
  const generalCompression = planarGeneralCompressionSettings(field);
  if ((axisDeltaMode.kind === 'on' ||
       (axisDeltaMode.kind === 'auto' && generalCompression !== undefined)) &&
    isPlanarAxisDeltaIntegerType(scalarType) && !hasValidityLayers.some(Boolean)) {
    const selectedAxis = axisDeltaMode.axis ?? dimensions.reduce((selected, dimension, index) =>
      dimension >= dimensions[selected]! ? index : selected, 0);
    const axisDeltaBuffer = planarFixedSizeListDictionaryCandidateBuffers(
      dictionaryRows,
      hasValidityLayers,
      (bytes) => planarAxisDeltaRow(bytes, dimensions, scalarType, selectedAxis),
    );
    if (axisDeltaBuffer !== undefined) {
      dictionaryItemCandidates.push({
        compression: encodePlanarAxisDeltaCompression(dimensions, scalarBits, selectedAxis),
        buffer: axisDeltaBuffer,
      });
    }
  }

  if (dictionaryItemCandidates.length === 0) return undefined;

  const dictionaryValuesCompression = planarDictionaryValuesCompressionSettings(field);
  if (dictionaryValuesCompression !== undefined && compressionEncoders !== undefined) {
    const encoder = dictionaryValuesCompression.scheme === 'lz4'
      ? compressionEncoders.lz4
      : compressionEncoders.zstd;
    if (encoder !== undefined) {
      for (const candidate of [...dictionaryItemCandidates]) {
        if (candidate.generalCompressionAllowed === false || candidate.buffer.byteLength === 0) continue;
        dictionaryItemCandidates.push({
          compression: planarGeneralCompressionEncoding(
            dictionaryValuesCompression.scheme,
            candidate.compression,
          ),
          buffer: compressLanceBuffer(
            compressionEncoders,
            dictionaryValuesCompression.scheme,
            candidate.buffer,
            dictionaryValuesCompression.level,
          ),
        });
      }
    }
  }

  const validRows = rows.map((row, index) => !materializedRows[index] || row !== null);
  const validity = encodePlanarSparseValiditySet(validRows);
  const sparseLayer = validity === undefined
    ? undefined
    : encodeProtoBytes(1, validity.payload);
  const sparseStructureLayers = [
    ...(nestedStructure?.layers ?? []),
    ...(sparseLayer === undefined ? [] : [sparseLayer]),
  ];
  const sparseStructure = concatBytes(
    sparseStructureLayers.map((layer) => encodeProtoBytes(1, layer)),
  );
  const indexValues = indices.map((index) => {
    const bytes = new Uint8Array(4);
    new DataView(bytes.buffer).setUint32(0, index, true);
    return bytes;
  });
  const indexField: LanceFieldDescriptor = { ...field, logicalType: 'uint32' };
  const packedIndexBits = planarChunkedPackedBitWidth(indexValues, 32);
  let best: ReturnType<typeof makeConstantPage> | undefined;
  for (const dictionaryItem of dictionaryItemCandidates) {
    const dictionary = {
      compression: dictionaryItem.compression,
      numItems: dictionaryRows.length,
    };
    const indexPages = makePlanarChunkedPrimitiveCandidates(
      indexField,
      indexValues,
      undefined,
      dictionary,
      sparseStructure,
      undefined,
      compressionEncoders,
    );
    if (packedIndexBits !== undefined) {
      indexPages.push(...makePlanarChunkedPrimitiveCandidates(
        indexField,
        indexValues,
        packedIndexBits,
        dictionary,
        sparseStructure,
        undefined,
        compressionEncoders,
      ));
    }
    indexPages.push(...makePlanarChunkedRleCandidates(
      indexField,
      indexValues,
      sparseStructure,
      dictionary,
      compressionEncoders,
    ));
    for (const indexPage of indexPages) {
      const candidate = {
        ...indexPage,
        numRows: nestedStructure?.numRows ?? BigInt(rows.length),
        buffers: [
          ...indexPage.buffers,
          dictionaryItem.buffer,
          ...(nestedStructure?.buffers ?? []),
          ...(validity?.buffer === undefined ? [] : [validity.buffer]),
        ],
      };
      best = best === undefined ? candidate : choosePlanarPage(best, candidate);
    }
  }
  return best !== undefined && planarDictionaryMeetsSizeRatio(best, rawPage, settings.sizeRatio)
    ? best
    : undefined;
}

function makePlanarFixedSizeListZeroPlaceholder(dimensions: readonly number[], depth = 0): unknown {
  if (depth === dimensions.length) return 0;
  return Array.from(
    { length: dimensions[depth]! },
    () => makePlanarFixedSizeListZeroPlaceholder(dimensions, depth + 1),
  );
}

function planarFixedSizeListValidityBitmap(
  rows: readonly PlanarFixedSizeListDictionaryRow[],
  layerIndex: number,
  childCountPerRow: number,
): Uint8Array {
  const valueCount = rows.length * childCountPerRow;
  const bitmap = new Uint8Array(Math.ceil(valueCount / 8));
  let position = 0;
  for (const row of rows) {
    const validity = row.validity[layerIndex];
    if (validity === undefined || validity.length !== childCountPerRow) {
      throw new LanceError('INTERNAL_ERROR', 'FixedSizeList ALP validity does not match its row shape');
    }
    for (const valid of validity) {
      if (valid) bitmap[Math.floor(position / 8)]! |= 1 << (position % 8);
      position += 1;
    }
  }
  return bitmap;
}

function makePlanarChunkedFixedSizeListAlpPage(
  rows: readonly LancePrimitiveColumnValue[],
  field: LanceFieldDescriptor,
  dimensions: readonly number[],
  scalarType: string,
  generalCompression?: PlanarGeneralCompressionSettings,
  compressionEncoders?: LanceCompressionEncoders,
): ReturnType<typeof makeConstantPage> | undefined {
  const valueBits = scalarType === 'float' ? 32 : scalarType === 'double' ? 64 : undefined;
  if (rows.length === 0 || valueBits === undefined || !rows.some((row) => row !== null)) return undefined;

  const scalarCountBig = dimensions.reduce((count, dimension) => count * BigInt(dimension), 1n);
  const rowByteLengthBig = scalarCountBig * BigInt(valueBits / 8);
  if (scalarCountBig > BigInt(Number.MAX_SAFE_INTEGER) ||
      rowByteLengthBig > BigInt(Number.MAX_SAFE_INTEGER) ||
      rowByteLengthBig * BigInt(rows.length) > BigInt(Number.MAX_SAFE_INTEGER)) {
    return undefined;
  }
  const placeholder = makePlanarFixedSizeListZeroPlaceholder(dimensions) as LancePrimitiveColumnValue;
  const encodedRows = rows.map((row) => planarFixedSizeListDictionaryRow(
    row ?? placeholder,
    dimensions,
    scalarType,
    field.id,
  ));
  if (!encodedRows.some((row, index) => rows[index] !== null && !row.allLeafValuesNull)) return undefined;

  const hasValidityLayers = dimensions.map((_, layerIndex) =>
    encodedRows.some((row, rowIndex) => rows[rowIndex] !== null &&
      row.validity[layerIndex]!.some((valid) => !valid)));
  const sampleByteLength = Math.min(encodedRows.length * Number(rowByteLengthBig), 64 * (valueBits / 8));
  const sample = new Uint8Array(sampleByteLength);
  let sampleOffset = 0;
  for (const row of encodedRows) {
    const take = Math.min(row.leafValues.byteLength, sampleByteLength - sampleOffset);
    sample.set(row.leafValues.subarray(0, take), sampleOffset);
    sampleOffset += take;
    if (sampleOffset === sampleByteLength) break;
  }
  if (!planarAlpShouldScan(field, sample, valueBits)) return undefined;

  const alpEncoding = encodeProtoBytes(17, encodeProtoUint(1, BigInt(valueBits)));
  const leafEncoding = generalCompression === undefined
    ? alpEncoding
    : planarGeneralCompressionEncoding(generalCompression.scheme, alpEncoding);
  const compression = encodePlanarFixedSizeListCompression(
    dimensions,
    valueBits,
    leafEncoding,
    hasValidityLayers,
  );
  const valueBufferCount = hasValidityLayers.filter(Boolean).length + 4;
  const valuePlane = planarChunkedValuePlane(
    compression, 0, false, undefined, valueBufferCount, false, false,
  );

  const rootValidity = rows.map((row) => row !== null);
  if (rootValidity.some((valid) => !valid) && !field.nullable) {
    throw new LanceError('INVALID_ARGUMENT', `FixedSizeList field ${field.id} is not nullable`);
  }
  const rootValiditySet = encodePlanarSparseValiditySet(rootValidity);
  const sparseLayers = rootValiditySet === undefined
    ? []
    : [encodeProtoBytes(1, rootValiditySet.payload)];
  const sparseStructure = concatBytes(sparseLayers.map((layer) => encodeProtoBytes(1, layer)));
  const structure = encodeProtoBytes(2, sparseStructure);

  const metadata: Uint8Array[] = [];
  const chunks: Uint8Array[] = [];
  const maxChunkRowsBySize = Math.floor(0x1fff_ffff / Number(rowByteLengthBig));
  const maxChunkRows = Math.min(1024, maxChunkRowsBySize);
  if (maxChunkRows < 1 || (maxChunkRows < 2 && encodedRows.length > maxChunkRows)) return undefined;
  let rowOffset = 0;
  while (rowOffset < encodedRows.length) {
    const remainingRows = encodedRows.length - rowOffset;
    let chunkCount = Math.min(maxChunkRows, remainingRows);
    if (chunkCount < remainingRows) {
      let powerOfTwo = 1;
      while (powerOfTwo * 2 <= chunkCount) powerOfTwo *= 2;
      chunkCount = powerOfTwo;
    }
    const chunkRows = encodedRows.slice(rowOffset, rowOffset + chunkCount);
    const valueBuffers: Uint8Array[] = [];
    let childCountPerRow = 1;
    for (let layerIndex = 0; layerIndex < dimensions.length; layerIndex += 1) {
      childCountPerRow *= dimensions[layerIndex]!;
      if (hasValidityLayers[layerIndex]) {
        valueBuffers.push(planarFixedSizeListValidityBitmap(
          chunkRows,
          layerIndex,
          childCountPerRow,
        ));
      }
    }

    const chunkRawValues = concatBytes(chunkRows.map((row) => row.leafValues));
    const alpBuffers = planarAlpChunk(chunkRawValues, valueBits);
    const storedAlpBuffers: PlanarAlpBuffers = generalCompression === undefined
      ? alpBuffers
      : [
        compressLanceBuffer(
          compressionEncoders,
          generalCompression.scheme,
          alpBuffers[0],
          generalCompression.level,
        ),
        alpBuffers[1],
        alpBuffers[2],
        alpBuffers[3],
      ];
    valueBuffers.push(...storedAlpBuffers);

    const headerLength = 2 + valueBuffers.length * 4;
    let bufferOffset = alignEight(headerLength);
    const bufferOffsets: number[] = [];
    for (const buffer of valueBuffers) {
      bufferOffsets.push(bufferOffset);
      bufferOffset = alignEight(bufferOffset + buffer.byteLength);
    }
    if (!Number.isSafeInteger(bufferOffset) || bufferOffset > 0x8000_0000 ||
        valueBuffers.some((buffer) => buffer.byteLength > 0xffff_ffff)) {
      return undefined;
    }

    const chunk = new Uint8Array(bufferOffset);
    chunk.fill(0xfe);
    const chunkView = new DataView(chunk.buffer);
    chunkView.setUint16(0, 0, true);
    let sizeOffset = 2;
    for (const buffer of valueBuffers) {
      chunkView.setUint32(sizeOffset, buffer.byteLength, true);
      sizeOffset += 4;
    }
    for (let index = 0; index < valueBuffers.length; index += 1) {
      chunk.set(valueBuffers[index]!, bufferOffsets[index]!);
    }

    const isLast = rowOffset + chunkCount === encodedRows.length;
    const countCode = isLast ? 0 : Math.log2(chunkCount);
    const word = (chunk.byteLength / 8 - 1) * 16 + countCode;
    if (!Number.isSafeInteger(word) || word > 0xffff_ffff) {
      return undefined;
    }
    const metadataWord = new Uint8Array(4);
    new DataView(metadataWord.buffer).setUint32(0, word, true);
    metadata.push(metadataWord);
    chunks.push(chunk);
    rowOffset += chunkCount;
  }

  return {
    numRows: BigInt(rows.length),
    priority: 0n,
    typeUrl: PLANAR_LAYOUT_TYPE,
    encoding: concatBytes([encodeProtoBytes(1, structure), encodeProtoBytes(2, valuePlane)]),
    buffers: [
      concatBytes(metadata),
      concatBytes(chunks),
      ...(rootValiditySet?.buffer === undefined ? [] : [rootValiditySet.buffer]),
    ],
  };
}

function makePlanarChunkedFixedSizeListAlpCandidates(
  rows: readonly LancePrimitiveColumnValue[],
  field: LanceFieldDescriptor,
  dimensions: readonly number[],
  scalarType: string,
  compressionEncoders: LanceCompressionEncoders | undefined,
): ReturnType<typeof makeConstantPage>[] {
  const direct = makePlanarChunkedFixedSizeListAlpPage(rows, field, dimensions, scalarType);
  if (direct === undefined) return [];
  const candidates = [direct];
  const generalCompression = planarChunkedGeneralCompressionSettings(field, compressionEncoders);
  if (generalCompression !== undefined) {
    const compressed = makePlanarChunkedFixedSizeListAlpPage(
      rows,
      field,
      dimensions,
      scalarType,
      generalCompression,
      compressionEncoders,
    );
    if (compressed !== undefined) candidates.push(compressed);
  }
  return candidates;
}

function makePlanarFixedSizeListPage(
  rows: readonly LancePrimitiveColumnValue[],
  field: LanceFieldDescriptor,
  rawPage: ReturnType<typeof makeConstantPage>,
  compressionEncoders?: LanceCompressionEncoders,
): ReturnType<typeof makeConstantPage> {
  const { dimensions, scalarType } = planarFixedSizeListShape(field.logicalType);
  if (isNullType(scalarType) || isVariableWidthType(scalarType)) return rawPage;
  const scalarBits = primitiveBitWidth(scalarType);

  const pcodecSettings = planarPcodecSettings(field, scalarType);
  if (pcodecSettings !== undefined) {
    const rowsForPcodec: Array<Uint8Array | null> = [];
    for (const row of rows) {
      if (row === null) {
        if (!field.nullable) {
          throw new LanceError('INVALID_ARGUMENT', `FixedSizeList field ${field.id} is not nullable`);
        }
        rowsForPcodec.push(null);
        continue;
      }
      const flattened = flattenPlanarTensorValue(row, dimensions, scalarType, field.id);
      if (flattened === undefined) return rawPage;
      rowsForPcodec.push(flattened);
    }
    const pcodec = makePlanarChunkedPcodecPage(
      field,
      rowsForPcodec,
      scalarType,
      pcodecSettings.width,
      pcodecSettings.compressionLevel,
      dimensions,
    );
    let selected = pcodec === undefined ? rawPage : choosePlanarPage(rawPage, pcodec);
    return selected;
  }

  const useCurrentCodecs = planarUsesCurrentCodecs(field);
  const mode = planarAxisDeltaMode(field);
  const generalCompression = planarGeneralCompressionSettings(field);
  const shouldConsiderAxisDelta = mode.kind === 'on' ||
    (mode.kind === 'auto' && generalCompression !== undefined);
  if (mode.kind === 'on' && !isPlanarAxisDeltaIntegerType(scalarType)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'AxisDelta requires an integer FixedSizeList tensor');
  }
  if (shouldConsiderAxisDelta && dimensions.length > 7) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'AxisDelta supports up to seven FixedSizeList dimensions');
  }
  if (generalCompression !== undefined && compressionEncoders === undefined) {
    throw new LanceError(
      'UNSUPPORTED_FEATURE',
      `Writing ${generalCompression.scheme} FixedSizeList tensor frames requires a compression encoder`,
    );
  }
  const valid: boolean[] = [];
  const flattenedRows: Uint8Array[] = [];
  let hasChildValidity = false;
  for (const row of rows) {
    if (row === null) {
      if (!field.nullable) {
        throw new LanceError('INVALID_ARGUMENT', `FixedSizeList field ${field.id} is not nullable`);
      }
      valid.push(false);
      continue;
    }
    valid.push(true);
    const flattened = flattenPlanarTensorValue(row, dimensions, scalarType, field.id);
    if (flattened === undefined) hasChildValidity = true;
    else flattenedRows.push(scalarType === 'bool' ? packPlanarTensorBooleans(flattened) : flattened);
  }
  if (scalarType === 'bool') return rawPage;
  if (hasChildValidity) {
    if (mode.kind === 'on') {
      throw new LanceError('UNSUPPORTED_FEATURE', 'AxisDelta does not support null tensor elements');
    }
    const encodedRows = rows
      .filter((row): row is Exclude<LancePrimitiveColumnValue, null> => row !== null)
      .map((row) => planarFixedSizeListDictionaryRow(row, dimensions, scalarType, field.id));
    const hasValidityLayers = dimensions.map((_, layerIndex) =>
      encodedRows.some((row) => row.validity[layerIndex]!.some((valid) => !valid)));
    const flatLeaf = encodeProtoBytes(1, encodeProtoUint(1, BigInt(primitiveBitWidth(scalarType))));
    const flatRows = encodedRows.map((row) => concatBytes([
      ...row.validityBuffers.filter((_, index) => hasValidityLayers[index]),
      row.leafValues,
    ]));
    let best = rawPage;
    const considerChildValidityCodec = (
      frameRows: readonly Uint8Array[],
      leafCodec: Uint8Array,
      allowGeneral = true,
      allowDirect = true,
      allowVariableAddressing = false,
    ): void => {
      const frameLength = frameRows[0]?.byteLength ?? 0;
      const fixedFrameLength = frameRows.every((frame) => frame.byteLength === frameLength);
      const compression = encodePlanarFixedSizeListCompression(
        dimensions,
        scalarBits,
        leafCodec,
        hasValidityLayers,
      );
      if (allowDirect && fixedFrameLength && frameLength > 0 && frameLength * 8 <= 0xffff_ffff) {
        best = choosePlanarPage(best, makePlanarSparseTensorZippedPage(
          rows,
          field,
          dimensions,
          scalarType,
          frameRows,
          compression,
        ));
      }
      if (allowGeneral && generalCompression !== undefined &&
          frameRows.every((frame) => frame.byteLength <= 0xffff_ffff)) {
        best = choosePlanarPage(best, makePlanarSparseTensorZippedPage(
          rows,
          field,
          dimensions,
          scalarType,
          frameRows,
          compression,
          generalCompression,
          compressionEncoders,
        ));
      }
      if (allowVariableAddressing && frameRows.every((frame) => frame.byteLength <= 0xffff_ffff)) {
        best = choosePlanarPage(best, makePlanarSparseTensorZippedPage(
          rows,
          field,
          dimensions,
          scalarType,
          frameRows,
          compression,
          undefined,
          undefined,
          true,
        ));
      }
    };
    considerChildValidityCodec(flatRows, flatLeaf);
    if (!useCurrentCodecs) return best;

    let constantValue: Uint8Array | undefined;
    let hasValidLeaf = false;
    let hasConstantLeafValues = true;
    const scalarWidth = scalarType === 'bool' ? 1 : primitiveByteWidth(scalarType);
    for (const row of encodedRows) {
      const leafValidity = row.validity.at(-1)!;
      for (let index = 0; index < leafValidity.length; index += 1) {
        if (!leafValidity[index]) continue;
        hasValidLeaf = true;
        const value = scalarType === 'bool'
          ? Uint8Array.of((row.leafValues[Math.floor(index / 8)]! & (1 << (index % 8))) === 0 ? 0 : 1)
          : row.leafValues.subarray(index * scalarWidth, (index + 1) * scalarWidth);
        if (constantValue === undefined) constantValue = value.slice();
        else if (!bytesEqual(constantValue, value)) hasConstantLeafValues = false;
      }
    }
    if (!hasValidLeaf) {
      const nullConstant = encodeProtoBytes(3, new Uint8Array(0));
      const nullConstantRows = encodedRows.map((row) => concatBytes(
        row.validityBuffers.filter((_, index) => hasValidityLayers[index]),
      ));
      considerChildValidityCodec(nullConstantRows, nullConstant);
    } else if (hasConstantLeafValues && constantValue !== undefined) {
      const constantLeaf = encodeProtoBytes(3, encodeProtoBytes(1, constantValue));
      const constantRows = encodedRows.map((row) => concatBytes(
        row.validityBuffers.filter((_, index) => hasValidityLayers[index]),
      ));
      considerChildValidityCodec(constantRows, constantLeaf);
    }

    if ([8, 16, 32, 64, 128].includes(scalarBits)) {
      const widthBits = scalarBits as 8 | 16 | 32 | 64 | 128;
      const scalarValues = planarTensorScalarValues(
        encodedRows.map((row) => row.leafValues),
        widthBits,
      );
      const packedBits = planarChunkedPackedBitWidth(scalarValues, widthBits);
      const scalarCountBig = dimensions.reduce((count, dimension) => count * BigInt(dimension), 1n);
      if (packedBits !== undefined && scalarCountBig <= BigInt(Number.MAX_SAFE_INTEGER)) {
        const scalarCount = Number(scalarCountBig);
        const outOfLineLeaf = encodeProtoBytes(4, concatBytes([
          encodeProtoUint(1, BigInt(widthBits)),
          encodeProtoBytes(3, encodeProtoBytes(1, encodeProtoUint(1, BigInt(packedBits)))),
        ]));
        const outOfLineRows = encodedRows.map((row) => concatBytes([
          ...row.validityBuffers.filter((_, index) => hasValidityLayers[index]),
          encodePlanarChunkedOutOfLineBuffer(row.leafValues, scalarCount, widthBits, packedBits),
        ]));
        considerChildValidityCodec(outOfLineRows, outOfLineLeaf);

        const inlineLeaf = encodeProtoBytes(5, encodeProtoUint(1, BigInt(widthBits)));
        const inlineRows = encodedRows.map((row) => concatBytes([
          ...row.validityBuffers.filter((_, index) => hasValidityLayers[index]),
          encodePlanarTensorInlineBitpackedBuffer(row.leafValues, widthBits, packedBits),
        ]));
        considerChildValidityCodec(inlineRows, inlineLeaf, true, false);
      }
    }

    if (scalarBits === 16 || scalarBits === 32 || scalarBits === 64) {
      const widthBits = scalarBits as 16 | 32 | 64;
      const scalarValues = planarTensorScalarValues(
        encodedRows.map((row) => row.leafValues),
        widthBits,
      );
      const shifted = planarUsesCurrentCodecs(field)
        ? planarTensorShiftedBitpackingParameters(scalarValues, widthBits) : undefined;
      if (shifted !== undefined) {
        const shiftedLeaf = encodeProtoBytes(20, concatBytes([
          encodeProtoUint(1, BigInt(widthBits)),
          encodeProtoUint(2, BigInt(shifted.packedBits)),
          encodeProtoUint(3, BigInt(shifted.trailingZeroBits)),
        ]));
        const shiftedRows = encodedRows.map((row) => concatBytes([
          ...row.validityBuffers.filter((_, index) => hasValidityLayers[index]),
          encodePlanarTensorShiftedBitpackedRow(
            row.leafValues,
            widthBits,
            shifted.packedBits,
            shifted.trailingZeroBits,
          ),
        ]));
        considerChildValidityCodec(shiftedRows, shiftedLeaf, false, false, true);
      }
    }

    for (const candidate of planarTensorRleCandidates(
      encodedRows.map((row) => row.leafValues),
      scalarBits,
    )) {
      const rleRows = encodedRows.map((row, index) => concatBytes([
        ...row.validityBuffers.filter((_, layerIndex) => hasValidityLayers[layerIndex]),
        candidate.frames[index]!,
      ]));
      considerChildValidityCodec(rleRows, candidate.leafEncoding);
    }

    if (generalCompression !== undefined) {
      if ((scalarBits === 16 || scalarBits === 32 || scalarBits === 64) &&
          planarByteStreamSplitShouldUse(
            field,
            planarTensorScalarValues(encodedRows.map((row) => row.leafValues), scalarBits),
            scalarBits,
          )) {
        const widthBits = scalarBits as 16 | 32 | 64;
        const byteStreamSplitLeaf = planarByteStreamSplit(widthBits);
        const byteStreamSplitRows = encodedRows.map((row) => concatBytes([
          ...row.validityBuffers.filter((_, index) => hasValidityLayers[index]),
          encodePlanarByteStreamSplitFrame(row.leafValues, widthBits),
        ]));
        const byteStreamSplitCompression = encodePlanarFixedSizeListCompression(
          dimensions,
          scalarBits,
          byteStreamSplitLeaf,
          hasValidityLayers,
        );
        best = choosePlanarPage(best, makePlanarSparseTensorZippedPage(
          rows,
          field,
          dimensions,
          scalarType,
          byteStreamSplitRows,
          byteStreamSplitCompression,
          generalCompression,
          compressionEncoders,
        ));
      }
    }
    const dictionaryPage = makePlanarFixedSizeListDictionaryPage(
      rows,
      field,
      dimensions,
      scalarType,
      compressionEncoders,
      rawPage,
    );
    if (dictionaryPage !== undefined) best = choosePlanarPage(best, dictionaryPage);
    for (const alpCandidate of makePlanarChunkedFixedSizeListAlpCandidates(
      rows,
      field,
      dimensions,
      scalarType,
      compressionEncoders,
    )) {
      best = choosePlanarPage(best, alpCandidate);
    }
    return best;
  }
  const rootNullCount = valid.reduce((count, isValid) => count + (isValid ? 0 : 1), 0);
  if (rootNullCount > 0 && !field.nullable) {
    throw new LanceError('INVALID_ARGUMENT', `FixedSizeList field ${field.id} is not nullable`);
  }
  if (mode.kind === 'on') {
    const selectedAxis = mode.axis;
    const axisDelta = encodePlanarAxisDeltaCompression(dimensions, scalarBits, selectedAxis);
    return makePlanarSparseTensorZippedPage(
      rows,
      field,
      dimensions,
      scalarType,
      flattenedRows.map((value) => planarAxisDeltaRow(value, dimensions, scalarType, selectedAxis)),
      axisDelta,
      generalCompression,
      compressionEncoders,
    );
  }

  let best = rawPage;
  const consider = (
    frameRows: readonly Uint8Array[],
    leafCodec: Uint8Array,
    allowGeneral: boolean = true,
    allowDirect: boolean = true,
    allowVariableAddressing: boolean = false,
  ): void => {
    const directFrameLength = frameRows[0]?.byteLength ?? Number(
      scalarType === 'bool'
        ? (dimensions.reduce((product, dimension) => product * BigInt(dimension), 1n) + 7n) / 8n
        : dimensions.reduce((product, dimension) => product * BigInt(dimension), 1n) *
          BigInt(primitiveByteWidth(scalarType)),
    );
    const fixedFrameLength = frameRows.every((frame) => frame.byteLength === directFrameLength);
    const valueCompression = encodePlanarFixedSizeListCompression(dimensions, scalarBits, leafCodec);
    if (allowDirect && fixedFrameLength && directFrameLength > 0 && directFrameLength * 8 <= 0xffff_ffff) {
      const directCandidate = makePlanarSparseTensorZippedPage(
        rows,
        field,
        dimensions,
        scalarType,
        frameRows,
        valueCompression,
      );
      best = choosePlanarPage(best, directCandidate);
    }
    if (allowGeneral && generalCompression !== undefined) {
      const generalCandidate = makePlanarSparseTensorZippedPage(
        rows,
        field,
        dimensions,
        scalarType,
        frameRows,
        valueCompression,
        generalCompression,
        compressionEncoders,
      );
      best = choosePlanarPage(best, generalCandidate);
    }
    if (allowVariableAddressing) {
      const offsetCandidate = makePlanarSparseTensorZippedPage(
        rows,
        field,
        dimensions,
        scalarType,
        frameRows,
        valueCompression,
        undefined,
        undefined,
        true,
      );
      best = choosePlanarPage(best, offsetCandidate);
    }
  };

  const flatLeaf = encodeProtoBytes(1, encodeProtoUint(1, BigInt(scalarBits)));
  consider(flattenedRows, flatLeaf);
  if (!useCurrentCodecs) return best;

  for (const candidate of planarTensorRleCandidates(flattenedRows, scalarBits)) {
    consider(candidate.frames, candidate.leafEncoding);
  }

  if (generalCompression !== undefined &&
      (scalarBits === 16 || scalarBits === 32 || scalarBits === 64) &&
      planarByteStreamSplitShouldUse(
        field,
        planarTensorScalarValues(flattenedRows, scalarBits),
        scalarBits,
      )) {
    const widthBits = scalarBits as 16 | 32 | 64;
    const byteStreamSplitRows = flattenedRows.map((value) =>
      encodePlanarByteStreamSplitFrame(value, widthBits));
    const byteStreamSplitLeaf = planarByteStreamSplit(widthBits);
    consider(byteStreamSplitRows, byteStreamSplitLeaf);
  }

  if ([8, 16, 32, 64, 128].includes(scalarBits)) {
    const widthBits = scalarBits as 8 | 16 | 32 | 64 | 128;
    const scalarValues = planarTensorScalarValues(flattenedRows, widthBits);
    const packedBits = planarChunkedPackedBitWidth(scalarValues, widthBits);
    if (packedBits === undefined) {
      throw new LanceError('INTERNAL_ERROR', 'FixedSizeList bitpacking width is unsupported');
    }
    const scalarCount = dimensions.reduce((product, dimension) => product * dimension, 1);
    if (Number.isSafeInteger(scalarCount)) {
      const outOfLineRows = flattenedRows.map((value) => encodePlanarChunkedOutOfLineBuffer(
        value,
        scalarCount,
        widthBits,
        packedBits,
      ));
      const outOfLineLeaf = encodeProtoBytes(4, concatBytes([
        encodeProtoUint(1, BigInt(widthBits)),
        encodeProtoBytes(3, encodeProtoBytes(1, encodeProtoUint(1, BigInt(packedBits)))),
      ]));
      consider(outOfLineRows, outOfLineLeaf);

      const inlineRows = flattenedRows.map((value) => encodePlanarTensorInlineBitpackedBuffer(
        value,
        widthBits,
        packedBits,
      ));
      const inlineLeaf = encodeProtoBytes(5, encodeProtoUint(1, BigInt(widthBits)));
      consider(inlineRows, inlineLeaf, true, false);
    }

    const shifted = planarUsesCurrentCodecs(field)
      ? planarTensorShiftedBitpackingParameters(scalarValues, widthBits) : undefined;
    if (shifted !== undefined) {
      const shiftedWidth = widthBits as 16 | 32 | 64;
      const shiftedRows = flattenedRows.map((value) => encodePlanarTensorShiftedBitpackedRow(
        value,
        shiftedWidth,
        shifted.packedBits,
        shifted.trailingZeroBits,
      ));
      const shiftedLeaf = encodeProtoBytes(20, concatBytes([
        encodeProtoUint(1, BigInt(shiftedWidth)),
        encodeProtoUint(2, BigInt(shifted.packedBits)),
        encodeProtoUint(3, BigInt(shifted.trailingZeroBits)),
      ]));
      consider(shiftedRows, shiftedLeaf, false, false, true);
    }
  }

  if (shouldConsiderAxisDelta && isPlanarAxisDeltaIntegerType(scalarType)) {
    const selectedAxis = mode.axis ?? dimensions.reduce((selected, dimension, index) =>
      dimension >= dimensions[selected]! ? index : selected, 0);
    const axisDelta = encodePlanarAxisDeltaCompression(dimensions, scalarBits, selectedAxis);
    const axisRows = flattenedRows.map((value) =>
      planarAxisDeltaRow(value, dimensions, scalarType, selectedAxis));
    const directAxisCandidate = makePlanarSparseTensorZippedPage(
      rows,
      field,
      dimensions,
      scalarType,
      axisRows,
      axisDelta,
    );
    best = choosePlanarPage(best, directAxisCandidate);
    if (generalCompression !== undefined) {
      const generalAxisCandidate = makePlanarSparseTensorZippedPage(
        rows,
        field,
        dimensions,
        scalarType,
        axisRows,
        axisDelta,
        generalCompression,
        compressionEncoders,
      );
      best = choosePlanarPage(best, generalAxisCandidate);
    }
  }

  const dictionaryPage = makePlanarFixedSizeListDictionaryPage(
    rows,
    field,
    dimensions,
    scalarType,
    compressionEncoders,
    rawPage,
  );
  if (dictionaryPage !== undefined) best = choosePlanarPage(best, dictionaryPage);
  for (const alpCandidate of makePlanarChunkedFixedSizeListAlpCandidates(
    rows,
    field,
    dimensions,
    scalarType,
    compressionEncoders,
  )) {
    best = choosePlanarPage(best, alpCandidate);
  }

  return best;
}

function makePlanarSparsePackedStructLeafPage(
  numRows: bigint,
  structuralLayers: readonly Uint8Array[],
  structuralBuffers: readonly Uint8Array[],
  field: LanceFieldDescriptor,
  schemaFields: readonly LanceFieldDescriptor[],
  rows: readonly LancePrimitiveColumnValue[],
  compressionEncoders?: LanceCompressionEncoders,
): ReturnType<typeof makeConstantPage> {
  let valuePlane: Uint8Array;
  let valueBuffers: readonly Uint8Array[];
  if (rows.length === 0) {
    valuePlane = encodeProtoBytes(4, new Uint8Array(0));
    valueBuffers = [];
  } else {
    const packedPage = makePlanarPackedStructPage(field, schemaFields, rows, compressionEncoders).pages[0];
    if (packedPage === undefined) {
      throw new LanceError('INTERNAL_ERROR', 'Planar Blob descriptor values produced no PackedStruct page');
    }
    const valueField = readProtoFields(packedPage.encoding).find((candidate) => candidate.number === 2);
    if (valueField?.bytes === undefined) {
      throw new LanceError('INTERNAL_ERROR', 'Planar PackedStruct page has no value plane');
    }
    const zipped = readProtoFields(valueField.bytes).find((candidate) => candidate.number === 2)?.bytes;
    if (zipped === undefined || rows.some((row) => row === null)) {
      throw new LanceError('INTERNAL_ERROR', 'Sparse PackedStruct values must contain only materialized rows');
    }
    const sparseZipped = concatBytes(readProtoFields(zipped)
      .filter((candidate) => candidate.number !== 2)
      .map((candidate) => candidate.encoded));
    valuePlane = encodeProtoBytes(2, sparseZipped);
    valueBuffers = packedPage.buffers;
  }
  const sparseStructure = concatBytes(structuralLayers.map((layer) => encodeProtoBytes(1, layer)));
  return {
    numRows,
    priority: 0n,
    typeUrl: PLANAR_LAYOUT_TYPE,
    encoding: concatBytes([
      encodeProtoBytes(1, encodeProtoBytes(2, sparseStructure)),
      encodeProtoBytes(2, valuePlane),
    ]),
    buffers: [...valueBuffers, ...structuralBuffers],
  };
}

interface PlanarDenseZippedListEvent {
  readonly kind: 'leaf' | 'list' | 'struct';
  readonly repetitionLevel: number;
  readonly containerIndex?: number;
  readonly empty?: boolean;
  readonly valid?: boolean;
  readonly scalarBytes?: Uint8Array;
  readonly fixedSizeListRow?: PlanarFixedSizeListDictionaryRow;
  definitionLevel?: number;
  visible?: boolean;
}

function makePlanarDenseNestedPage(
  rows: readonly LancePrimitiveColumnValue[],
  containers: readonly LanceFieldDescriptor[],
  leafField: LanceFieldDescriptor,
  compressionEncoders?: LanceCompressionEncoders,
): ReturnType<typeof makeConstantPage> | undefined {
  const listFields = containers.filter((field) => field.kind === 'repeated');
  if (rows.length === 0 || listFields.length === 0 || listFields.length > MAX_NESTED_REPEATED_FIELD_DEPTH ||
      containers.some((field) =>
        field.kind === 'parent'
          ? field.logicalType !== 'struct'
          : field.kind !== 'repeated' ||
            (field.logicalType !== 'list' && field.logicalType !== 'large_list' &&
              field.logicalType !== 'map')) ||
      leafField.kind !== 'leaf') {
    return undefined;
  }

  let scalarType = leafField.logicalType;
  const fixedSizeListDimensions: number[] = [];
  while (fixedSizeListType(scalarType) !== undefined) {
    const fixedSizeList = fixedSizeListType(scalarType)!;
    fixedSizeListDimensions.push(fixedSizeList.dimension);
    scalarType = fixedSizeList.itemType;
  }
  if (isNullType(scalarType) ||
      (fixedSizeListDimensions.length > 0 && isVariableWidthType(scalarType)) ||
      fixedSizeListDimensions.length > 8) {
    return undefined;
  }

  let fixedSizeProduct = 1n;
  for (const dimension of fixedSizeListDimensions) {
    fixedSizeProduct *= BigInt(dimension);
    if (fixedSizeProduct > BigInt(Number.MAX_SAFE_INTEGER)) return undefined;
  }

  const listOrdinal = new Map(listFields.map((field, index) => [field.id, index]));
  const listStates = new Map(listFields.map((field) => [field.id, { hasNull: false, hasEmpty: false }]));
  const structHasNull = new Map(containers
    .filter((field) => field.kind === 'parent')
    .map((field) => [field.id, false]));
  const eventRows: PlanarDenseZippedListEvent[][] = [];
  const fixedSizeListRows: PlanarFixedSizeListDictionaryRow[] = [];

  const visit = (
    containerIndex: number,
    value: unknown,
    repetitionLevel: number,
    rowEvents: PlanarDenseZippedListEvent[],
  ): void => {
    if (containerIndex === containers.length) {
      if (value === null) {
        if (!leafField.nullable) {
          throw new LanceError('INVALID_ARGUMENT', `List child field ${leafField.id} is not nullable`);
        }
        rowEvents.push({ kind: 'leaf', repetitionLevel, valid: false });
        return;
      }
      if (fixedSizeListDimensions.length > 0) {
        normalizeStableFixedSizeListValues(
          [value as LancePrimitiveColumnValue],
          leafField,
          fixedSizeListDimensions,
          scalarType,
        );
        const fixedSizeListRow = planarFixedSizeListDictionaryRow(
          value,
          fixedSizeListDimensions,
          scalarType,
          leafField.id,
        );
        fixedSizeListRows.push(fixedSizeListRow);
        rowEvents.push({ kind: 'leaf', repetitionLevel, valid: true, fixedSizeListRow });
        return;
      }
      if (value === undefined || Array.isArray(value) ||
          typeof value === 'object' && !(value instanceof Uint8Array)) {
        throw new LanceError('INVALID_ARGUMENT', `List child field ${leafField.id} must contain primitive values`);
      }
      const primitive = value as LancePrimitiveValue;
      const scalarBytes = isVariableWidthType(scalarType)
        ? encodeVariableScalar(primitive, scalarType)
        : encodeScalar(primitive, scalarType);
      rowEvents.push({ kind: 'leaf', repetitionLevel, valid: true, scalarBytes });
      return;
    }

    const container = containers[containerIndex]!;
    if (container.kind === 'parent' && container.logicalType === 'struct') {
      if (value === null) {
        if (!container.nullable) {
          throw new LanceError('INVALID_ARGUMENT', `Struct field ${container.id} is not nullable`);
        }
        structHasNull.set(container.id, true);
        rowEvents.push({ kind: 'struct', repetitionLevel, containerIndex });
        return;
      }
      const child = containers[containerIndex + 1] ?? leafField;
      const previous = containers[containerIndex - 1];
      const mapEntryTuple = previous?.kind === 'repeated' && previous.logicalType === 'map' &&
        previous.id === container.parentId && Array.isArray(value);
      if (!mapEntryTuple && !isStructRecord(value)) {
        throw new LanceError('INVALID_ARGUMENT', `Struct field ${container.id} values must be objects or null`);
      }
      let childValue: unknown;
      if (mapEntryTuple) {
        const pair = value as readonly unknown[];
        const pairIndex = child.name === 'key' ? 0 : child.name === 'value' ? 1 : -1;
        if (pair.length !== 2 || pairIndex < 0) {
          throw new LanceError('INVALID_ARGUMENT', `Map field ${previous!.id} entries must contain key and value`);
        }
        childValue = pair[pairIndex];
      } else {
        const record = value as Readonly<Record<string, unknown>>;
        if (!Object.prototype.hasOwnProperty.call(record, child.name) || record[child.name] === undefined) {
          throw new LanceError('INVALID_ARGUMENT', `Struct field ${container.id} is missing child ${child.name}`);
        }
        childValue = record[child.name];
      }
      visit(containerIndex + 1, childValue, repetitionLevel, rowEvents);
      return;
    }
    if (container.kind !== 'repeated' ||
        (container.logicalType !== 'list' && container.logicalType !== 'large_list' &&
          container.logicalType !== 'map')) {
      return;
    }
    const listField = container;
    const listIndex = listOrdinal.get(listField.id)!;
    const state = listStates.get(listField.id)!;
    if (value === null) {
      if (!listField.nullable) {
        throw new LanceError('INVALID_ARGUMENT', `List field ${listField.id} is not nullable`);
      }
      state.hasNull = true;
      rowEvents.push({ kind: 'list', repetitionLevel, containerIndex, empty: false });
      return;
    }
    if (!Array.isArray(value)) {
      throw new LanceError('INVALID_ARGUMENT', `List field ${listField.id} values must be arrays or null`);
    }
    if (value.length === 0) {
      state.hasEmpty = true;
      rowEvents.push({ kind: 'list', repetitionLevel, containerIndex, empty: true });
      return;
    }
    for (let itemIndex = 0; itemIndex < value.length; itemIndex += 1) {
      const childRepetition = itemIndex === 0
        ? repetitionLevel
        : listFields.length - listIndex - 1;
      visit(containerIndex + 1, value[itemIndex], childRepetition, rowEvents);
    }
  };

  for (const row of rows) {
    const rowEvents: PlanarDenseZippedListEvent[] = [];
    visit(0, row, listFields.length, rowEvents);
    if (rowEvents.length === 0) {
      throw new LanceError('INTERNAL_ERROR', 'Dense Planar List row has no repetition/definition event');
    }
    eventRows.push(rowEvents);
  }

  // Nullable Structs with actual nulls use the sparse representation.
  if ([...structHasNull.values()].some(Boolean)) return undefined;

  const listLayers = new Map<number, LanceRepDefLayer>();
  for (const listField of listFields) {
    const state = listStates.get(listField.id)!;
    listLayers.set(listField.id, state.hasNull && state.hasEmpty ? 6
      : state.hasNull ? 4
        : state.hasEmpty ? 5
          : 2);
  }
  const layers: LanceRepDefLayer[] = [leafField.nullable ? 3 : 1];
  const containerLayerIndices = new Map<number, number>();
  for (let containerIndex = containers.length - 1; containerIndex >= 0; containerIndex -= 1) {
    const container = containers[containerIndex]!;
    const nextContainer = containers[containerIndex + 1];
    const hasExplicitMapEntries = nextContainer?.kind === 'parent' &&
      nextContainer.logicalType === 'struct' && nextContainer.parentId === container.id;
    if (container.kind === 'repeated' && container.logicalType === 'map' && !hasExplicitMapEntries) {
      layers.push(1);
    }
    containerLayerIndices.set(containerIndex, layers.length);
    layers.push(container.kind === 'repeated'
      ? listLayers.get(container.id)!
      : structHasNull.get(container.id) ? 3 : 1);
  }
  const definitionWidthForLayer = (layer: LanceRepDefLayer): number =>
    layer === 6 ? 2 : layer === 3 || layer === 4 || layer === 5 ? 1 : 0;
  const isListLayer = (layer: LanceRepDefLayer): boolean =>
    layer === 2 || layer === 4 || layer === 5 || layer === 6;
  let maxVisibleDefinition = 0;
  for (const layer of layers) {
    if (isListLayer(layer)) break;
    maxVisibleDefinition += definitionWidthForLayer(layer);
  }
  const maxDefinition = layers.reduce((total, layer) => total + definitionWidthForLayer(layer), 0);
  const bitsRepetition = Math.ceil(Math.log2(listFields.length + 1));
  const bitsDefinition = maxDefinition === 0 ? 0 : Math.ceil(Math.log2(maxDefinition + 1));
  const controlBits = bitsRepetition + bitsDefinition;
  if (controlBits > 32) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Dense Planar List levels exceed the control word width');
  }
  const controlWordBytes = controlBits <= 8 ? 1 : controlBits <= 16 ? 2 : 4;

  let eventCount = 0;
  let visibleCount = 0;
  for (const rowEvents of eventRows) {
    for (const event of rowEvents) {
      if (event.kind === 'leaf') {
        event.definitionLevel = event.valid ? 0 : definitionWidthForLayer(layers[0]!);
      } else {
        const containerIndex = event.containerIndex!;
        const layerIndex = containerLayerIndices.get(containerIndex)!;
        const layer = layers[layerIndex]!;
        const baseDefinition = layers.slice(0, layerIndex)
          .reduce((total, candidate) => total + definitionWidthForLayer(candidate), 0);
        if (event.kind === 'struct' && layer === 3) {
          event.definitionLevel = baseDefinition + 1;
        } else if (event.kind === 'list' && layer === 6) {
          event.definitionLevel = baseDefinition + (event.empty ? 2 : 1);
        } else if (event.kind === 'list' &&
            (layer === 4 && !event.empty || layer === 5 && event.empty)) {
          event.definitionLevel = baseDefinition + 1;
        } else {
          throw new LanceError('INTERNAL_ERROR', 'Dense Planar List marker has no matching definition layer');
        }
      }
      event.visible = event.definitionLevel! <= maxVisibleDefinition;
      if (event.kind === 'list' && event.visible) {
        throw new LanceError('INTERNAL_ERROR', 'Dense Planar List marker occupies a visible leaf slot');
      }
      if (event.visible) visibleCount += 1;
      eventCount += 1;
    }
  }
  if (!Number.isSafeInteger(eventCount) || eventCount > 0xffff_ffff ||
      !Number.isSafeInteger(visibleCount) || rows.length > 0xffff_ffff) {
    return undefined;
  }

  const fixedSizeListHasValidity = fixedSizeListDimensions.map((_, layerIndex) =>
    fixedSizeListRows.some((row) => row.validity[layerIndex]!.some((valid) => !valid)));
  const fixedSizeListFrame = (row: PlanarFixedSizeListDictionaryRow): Uint8Array => concatBytes([
    ...row.validityBuffers.filter((_, index) => fixedSizeListHasValidity[index]),
    row.leafValues,
  ]);
  const rawFrames = eventRows.flatMap((rowEvents) => rowEvents
    .filter((event) => event.kind === 'leaf' && event.valid)
    .map((event) => fixedSizeListDimensions.length > 0
      ? fixedSizeListFrame(event.fixedSizeListRow!)
      : event.scalarBytes!));
  const variable = isVariableWidthType(scalarType);
  if (variable && !planarVariableValuesFit(scalarType, rawFrames)) return undefined;

  let fixedFrameBytes = 0;
  let scalarBits = variable
    ? 0
    : scalarType === 'bool'
      ? fixedSizeListDimensions.length > 0 ? 1 : 8
      : primitiveBitWidth(scalarType);
  let bitsPerValue: number | undefined;
  let bitsPerOffset: 32 | 64 | undefined;
  let fixedNullFrame: Uint8Array | undefined;
  let flatCompression: Uint8Array;
  if (fixedSizeListDimensions.length > 0) {
    const scalarCount = fixedSizeProduct;
    fixedFrameBytes = scalarType === 'bool'
      ? Number((scalarCount + 7n) / 8n)
      : Number(scalarCount) * primitiveByteWidth(scalarType);
    let childCount = 1n;
    for (let index = 0; index < fixedSizeListDimensions.length; index += 1) {
      childCount *= BigInt(fixedSizeListDimensions[index]!);
      if (fixedSizeListHasValidity[index]) fixedFrameBytes += Number((childCount + 7n) / 8n);
    }
    if (!Number.isSafeInteger(fixedFrameBytes) || fixedFrameBytes <= 0 ||
        fixedFrameBytes * 8 > 0xffff_ffff) {
      return undefined;
    }
    bitsPerValue = fixedFrameBytes * 8;
    flatCompression = encodePlanarFixedSizeListCompression(
      fixedSizeListDimensions,
      scalarBits,
      undefined,
      fixedSizeListHasValidity,
    );
    fixedNullFrame = new Uint8Array(fixedFrameBytes);
  } else if (variable) {
    bitsPerOffset = variableOffsetBits(scalarType);
    const variableEncoding = encodeProtoBytes(1, encodeProtoBytes(
      1,
      encodeProtoUint(1, BigInt(bitsPerOffset)),
    ));
    flatCompression = encodeProtoBytes(2, variableEncoding);
  } else {
    fixedFrameBytes = scalarType === 'bool' ? 1 : primitiveByteWidth(scalarType);
    bitsPerValue = fixedFrameBytes * 8;
    scalarBits = bitsPerValue;
    flatCompression = encodeProtoBytes(1, encodeProtoUint(1, BigInt(scalarBits)));
    fixedNullFrame = new Uint8Array(fixedFrameBytes);
  }

  const denseLayers = concatBytes(layers.map((layer) => encodeProtoUint(1, BigInt(layer))));
  const structure = encodeProtoBytes(1, denseLayers);
  const denseLevels = concatBytes([
    encodeProtoUint(1, BigInt(bitsRepetition)),
    ...(bitsDefinition === 0 ? [] : [encodeProtoUint(2, BigInt(bitsDefinition))]),
  ]);
  const makePage = (
    valueCompression: Uint8Array,
    frameBits: number | undefined,
    offsetBits: 32 | 64 | undefined,
    encodeFrame: (event: PlanarDenseZippedListEvent) => Uint8Array | undefined,
  ): ReturnType<typeof makeConstantPage> | undefined => {
    if ((frameBits === undefined) === (offsetBits === undefined)) {
      throw new LanceError('INTERNAL_ERROR', 'Dense Planar Zipped values require one addressing mode');
    }
    const dataParts: Uint8Array[] = [];
    const rowOffsets = [0];
    let dataLength = 0;
    const append = (bytes: Uint8Array): boolean => {
      dataLength += bytes.byteLength;
      if (!Number.isSafeInteger(dataLength) || dataLength > 0xffff_ffff) return false;
      dataParts.push(bytes);
      return true;
    };

    for (const rowEvents of eventRows) {
      for (const event of rowEvents) {
        const controlWord = (BigInt(event.repetitionLevel) << BigInt(bitsDefinition)) |
          BigInt(event.definitionLevel!);
        const control = new Uint8Array(controlWordBytes);
        const controlView = new DataView(control.buffer);
        if (controlWordBytes === 1) controlView.setUint8(0, Number(controlWord));
        else if (controlWordBytes === 2) controlView.setUint16(0, Number(controlWord), true);
        else controlView.setUint32(0, Number(controlWord), true);
        if (!append(control)) return undefined;
        if (!event.visible) continue;
        if (frameBits !== undefined) {
          const frame = event.kind === 'leaf' && event.valid ? encodeFrame(event) : fixedNullFrame;
          if (frame === undefined || frame.byteLength !== fixedFrameBytes || !append(frame)) return undefined;
          continue;
        }
        if (event.kind !== 'leaf' || !event.valid) continue;
        const frame = encodeFrame(event);
        if (frame === undefined) {
          throw new LanceError('INTERNAL_ERROR', 'Dense Planar leaf value has no encoded frame');
        }
        const prefixBytes = offsetBits! / 8;
        const maxFrameLength = offsetBits === 32 ? 0xffff_ffffn : 0xffff_ffff_ffff_ffffn;
        if (BigInt(frame.byteLength) > maxFrameLength) return undefined;
        const prefix = new Uint8Array(prefixBytes);
        const prefixView = new DataView(prefix.buffer);
        if (offsetBits === 32) prefixView.setUint32(0, frame.byteLength, true);
        else prefixView.setBigUint64(0, BigInt(frame.byteLength), true);
        if (!append(prefix) || !append(frame)) return undefined;
      }
      rowOffsets.push(dataLength);
    }

    const valueDescriptor = concatBytes([
      encodeProtoBytes(1, valueCompression),
      encodeProtoBytes(2, denseLevels),
      ...(frameBits === undefined
        ? [encodeProtoUint(4, BigInt(offsetBits!))]
        : [encodeProtoUint(3, BigInt(frameBits))]),
      encodeProtoUint(5, BigInt(eventCount)),
      encodeProtoUint(6, BigInt(visibleCount)),
    ]);
    return {
      numRows: BigInt(rows.length),
      priority: 0n,
      typeUrl: PLANAR_LAYOUT_TYPE,
      encoding: concatBytes([
        encodeProtoBytes(1, structure),
        encodeProtoBytes(2, encodeProtoBytes(2, valueDescriptor)),
      ]),
      buffers: [concatBytes(dataParts), encodePlanarFullZipTensorOffsets(rowOffsets, dataLength)],
    };
  };

  const encodeRawFrame = (event: PlanarDenseZippedListEvent): Uint8Array | undefined => {
    if (!event.valid) return undefined;
    return fixedSizeListDimensions.length > 0
      ? fixedSizeListFrame(event.fixedSizeListRow!)
      : event.scalarBytes;
  };
  let bestPage = makePage(flatCompression, bitsPerValue, bitsPerOffset, encodeRawFrame);
  if (bestPage === undefined) return undefined;

  if (fixedSizeListDimensions.length > 0 && [16, 32, 64].includes(scalarBits)) {
    const widthBits = scalarBits as 16 | 32 | 64;
    const scalarValues = planarTensorScalarValues(
      fixedSizeListRows.map((row) => row.leafValues),
      widthBits,
    );
    const shifted = planarUsesCurrentCodecs(leafField)
      ? planarTensorShiftedBitpackingParameters(scalarValues, widthBits) : undefined;
    if (shifted !== undefined) {
      const shiftedLeaf = encodeProtoBytes(20, concatBytes([
        encodeProtoUint(1, BigInt(widthBits)),
        encodeProtoUint(2, BigInt(shifted.packedBits)),
        encodeProtoUint(3, BigInt(shifted.trailingZeroBits)),
      ]));
      const shiftedCompression = encodePlanarFixedSizeListCompression(
        fixedSizeListDimensions,
        scalarBits,
        shiftedLeaf,
        fixedSizeListHasValidity,
      );
      const shiftedPage = makePage(
        shiftedCompression,
        undefined,
        32,
        (event) => {
          if (!event.valid) return undefined;
          const row = event.fixedSizeListRow!;
          return concatBytes([
            ...row.validityBuffers.filter((_, index) => fixedSizeListHasValidity[index]),
            encodePlanarTensorShiftedBitpackedRow(
              row.leafValues,
              widthBits,
              shifted.packedBits,
              shifted.trailingZeroBits,
            ),
          ]);
        },
      );
      bestPage = choosePlanarPage(bestPage, shiftedPage);
    }
  }

  if (variable && rawFrames.length > 0) {
    const offsetBits = variableOffsetBits(scalarType);
    const fsst = createFsstEncoder(rawFrames);
    if (fsst !== undefined) {
      const fsstPage = makePage(
        fsstCompressiveEncoding(fsst, flatCompression),
        undefined,
        offsetBits,
        (event) => event.valid ? fsst.encode(encodeRawFrame(event)!) : undefined,
      );
      bestPage = choosePlanarPage(bestPage, fsstPage);
    }
  }

  if (rawFrames.length > 0 && planarPcodecSettings(leafField, scalarType) === undefined) {
    for (const generalCompression of planarGeneralCompressionCandidates(
      leafField,
      rawFrames,
      compressionEncoders,
    )) {
      const valueCompression = planarGeneralCompressionEncoding(
        generalCompression.scheme,
        flatCompression,
      );
      const offsetBits = variable ? variableOffsetBits(scalarType) : 32 as const;
      const generalPage = makePage(
        valueCompression,
        undefined,
        offsetBits,
        (event) => event.valid
          ? compressLanceBuffer(
            compressionEncoders,
            generalCompression.scheme,
            encodeRawFrame(event)!,
            generalCompression.level,
          )
          : undefined,
      );
      bestPage = choosePlanarPage(bestPage, generalPage);
    }
  }

  const denseChunkedPage = makePlanarDenseChunkedNestedPage(
    rows.length,
    layers,
    eventRows,
    leafField,
    scalarType,
    fixedSizeListDimensions,
    compressionEncoders,
  );
  if (scalarType === 'bool' && fixedSizeListDimensions.length > 0) {
    if (denseChunkedPage === undefined) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Boolean FixedSizeList exceeds the Chunked page limits');
    }
    return denseChunkedPage;
  }
  if (denseChunkedPage !== undefined) bestPage = choosePlanarPage(bestPage, denseChunkedPage);

  return bestPage;
}

interface PlanarDenseChunkedEvent {
  readonly repetitionLevel: number;
  readonly definitionLevel: number;
  readonly visible: boolean;
  readonly value: Uint8Array | null;
  readonly fixedSizeListRow?: PlanarFixedSizeListDictionaryRow;
}

interface PlanarDenseChunkedEventRange {
  readonly start: number;
  readonly end: number;
  readonly visibleCount: number;
  readonly isLast: boolean;
}

interface PlanarDenseChunkedFixedSizeListShape {
  readonly dimensions: readonly number[];
  readonly hasValidityLayers: readonly boolean[];
}

function planarDenseChunkedEventRanges(
  events: readonly PlanarDenseChunkedEvent[],
  logicalType: string,
  hasRepetition: boolean,
  hasDefinition: boolean,
  fixedSizeList?: PlanarDenseChunkedFixedSizeListShape,
): readonly PlanarDenseChunkedEventRange[] | undefined {
  const visibleEnds: number[] = [];
  for (let index = 0; index < events.length; index += 1) {
    if (events[index]!.visible) visibleEnds.push(index + 1);
  }
  const rangeLength = (start: number, end: number): number | undefined => {
    const eventCount = end - start;
    if (eventCount <= 0 || eventCount > 0x7fff) return undefined;
    let visibleCount = 0;
    let valueBytes = 0n;
    for (let index = start; index < end; index += 1) {
      const event = events[index]!;
      if (!event.visible) continue;
      visibleCount += 1;
      if (event.value !== null) valueBytes += BigInt(event.value.byteLength);
    }
    let valueBufferBytes: bigint;
    let valueBufferCount = 1;
    if (fixedSizeList === undefined) {
      valueBufferBytes = isVariableWidthType(logicalType)
        ? BigInt(visibleCount + 1) * BigInt(variableOffsetBits(logicalType) / 8) + valueBytes
        : logicalType === 'bool'
          ? BigInt(Math.ceil(visibleCount / 8))
          : BigInt(visibleCount) * BigInt(primitiveBitWidth(logicalType) / 8);
    } else {
      let scalarCount = BigInt(visibleCount);
      let childrenPerRow = 1n;
      valueBufferBytes = 0n;
      for (let layer = 0; layer < fixedSizeList.dimensions.length; layer += 1) {
        childrenPerRow *= BigInt(fixedSizeList.dimensions[layer]!);
        if (fixedSizeList.hasValidityLayers[layer]) {
          const childCount = BigInt(visibleCount) * childrenPerRow;
          valueBufferBytes += (childCount + 7n) / 8n;
          valueBufferCount += 1;
        }
      }
      scalarCount *= childrenPerRow;
      valueBufferBytes += logicalType === 'bool'
        ? (scalarCount + 7n) / 8n
        : scalarCount * BigInt(primitiveByteWidth(logicalType));
    }
    const headerBytes = 2 + (hasRepetition ? 2 : 0) + (hasDefinition ? 2 : 0) + valueBufferCount * 4;
    let dataOffset = alignEight(headerBytes);
    if (hasRepetition) dataOffset = alignEight(dataOffset + eventCount * 2);
    if (hasDefinition) dataOffset = alignEight(dataOffset + eventCount * 2);
    const chunkBytes = BigInt(alignEight(dataOffset)) + valueBufferBytes;
    if (chunkBytes > 0x7fff_ffffn) return undefined;
    return alignEight(Number(chunkBytes));
  };
  const visibleBefore = (eventIndex: number): number => {
    let low = 0;
    let high = visibleEnds.length;
    while (low < high) {
      const middle = Math.floor((low + high) / 2);
      if (visibleEnds[middle]! <= eventIndex) low = middle + 1;
      else high = middle;
    }
    return low;
  };
  const eventEndAfterVisibleCount = (start: number, count: number): number => {
    const firstVisible = visibleBefore(start);
    return visibleEnds[firstVisible + count - 1]!;
  };
  const ranges: PlanarDenseChunkedEventRange[] = [];
  let start = 0;
  while (start < events.length) {
    const firstVisible = visibleBefore(start);
    const remainingVisible = visibleEnds.length - firstVisible;
    const finalLength = rangeLength(start, events.length);
    if (remainingVisible <= MAX_MINI_BLOCK_ITEMS && finalLength !== undefined) {
      ranges.push({ start, end: events.length, visibleCount: remainingVisible, isLast: true });
      break;
    }

    let selected: PlanarDenseChunkedEventRange | undefined;
    let target = 1;
    const maxTarget = Math.min(MAX_MINI_BLOCK_ITEMS, remainingVisible - 1, 0x7fff);
    while (target * 2 <= maxTarget) target *= 2;
    for (; target >= 2; target /= 2) {
      let end = eventEndAfterVisibleCount(start, target);
      const nextVisibleIndex = firstVisible + target;
      if (nextVisibleIndex < visibleEnds.length) {
        end = Math.max(end, visibleEnds[nextVisibleIndex]! - 1);
      }
      const chunkBytes = rangeLength(start, end);
      if (chunkBytes !== undefined && chunkBytes <= MAX_MINI_BLOCK_BYTES) {
        selected = { start, end, visibleCount: target, isLast: false };
        break;
      }
    }
    if (selected === undefined && remainingVisible > 2) {
      const end = eventEndAfterVisibleCount(start, 2);
      if (rangeLength(start, end) !== undefined) {
        selected = { start, end, visibleCount: 2, isLast: false };
      }
    }
    if (selected === undefined) return undefined;
    ranges.push(selected);
    start = selected.end;
  }
  if (ranges.length === 0) return undefined;
  return ranges;
}

function makePlanarDenseChunkedNestedPage(
  numRows: number,
  layers: readonly LanceRepDefLayer[],
  eventRows: readonly (readonly PlanarDenseZippedListEvent[])[],
  field: LanceFieldDescriptor,
  logicalType: string,
  fixedSizeListDimensions: readonly number[],
  compressionEncoders?: LanceCompressionEncoders,
): ReturnType<typeof makeConstantPage> | undefined {
  if (fixedSizeListDimensions.length > 0) {
    return makePlanarDenseChunkedFixedSizeListNestedPage(
      numRows,
      layers,
      eventRows,
      field,
      logicalType,
      fixedSizeListDimensions,
      compressionEncoders,
    );
  }
  const events: PlanarDenseChunkedEvent[] = [];
  const rawValues: Uint8Array[] = [];
  for (const rowEvents of eventRows) {
    for (const event of rowEvents) {
      if (event.visible && event.kind !== 'leaf') return undefined;
      const value = !event.visible || !event.valid ? null : event.scalarBytes;
      if (event.visible && value === undefined) return undefined;
      const item = {
        repetitionLevel: event.repetitionLevel,
        definitionLevel: event.definitionLevel!,
        visible: event.visible!,
        value: event.visible ? value! : null,
      };
      events.push(item);
      if (item.visible && item.value !== null) rawValues.push(item.value);
    }
  }
  if (events.length === 0 || events.length > 0xffff_ffff) return undefined;

  const hasRepetition = layers.some((layer) => layer === 2 || layer === 4 || layer === 5 || layer === 6);
  const hasDefinition = layers.some((layer) => layer === 3 || layer === 4 || layer === 5 || layer === 6);
  if (!hasRepetition) return undefined;
  const ranges = planarDenseChunkedEventRanges(events, logicalType, hasRepetition, hasDefinition);
  if (ranges === undefined) return undefined;

  const variable = isVariableWidthType(logicalType);
  const variableEncoding = variable
    ? encodeProtoBytes(1, encodeProtoBytes(
      1,
      encodeProtoUint(1, BigInt(variableOffsetBits(logicalType))),
    ))
    : undefined;
  const flatCompression = variable
    ? encodeProtoBytes(2, variableEncoding!)
    : encodeProtoBytes(1, encodeProtoUint(
      1,
      BigInt(logicalType === 'bool' ? 1 : primitiveBitWidth(logicalType)),
    ));
  const denseLayers = concatBytes(layers.map((layer) => encodeProtoUint(1, BigInt(layer))));
  const structure = encodeProtoBytes(1, denseLayers);
  const visibleCount = events.reduce((total, event) => total + Number(event.visible), 0);

  const makePage = (
    valueCompression: Uint8Array,
    transform: (value: Uint8Array) => Uint8Array,
    generalCompression?: PlanarGeneralCompressionSettings,
    pcodecSettings?: { readonly width: 16 | 32 | 64; readonly compressionLevel: number },
  ): ReturnType<typeof makeConstantPage> | undefined => {
    const chunkMetadata: Uint8Array[] = [];
    const chunks: Uint8Array[] = [];
    let totalItems = 0;
    for (let chunkIndex = 0; chunkIndex < ranges.length; chunkIndex += 1) {
      const range = ranges[chunkIndex]!;
      const chunkEvents = events.slice(range.start, range.end);
      const chunkValues = chunkEvents
        .filter((event) => event.visible)
        .map((event) => event.value === null ? null : transform(event.value));
      const flatValueBuffer = planarChunkedValueBuffer(chunkValues, logicalType);
      const valueBuffer = pcodecSettings !== undefined
        ? encodePcoFloatFile(
          flatValueBuffer,
          pcodecSettings.width,
          chunkValues.length,
          1,
          pcodecSettings.compressionLevel,
        )
        : generalCompression === undefined
          ? flatValueBuffer
          : compressLanceBuffer(
            compressionEncoders,
            generalCompression.scheme,
            flatValueBuffer,
            generalCompression.level,
          );
      if (valueBuffer.byteLength > 0xffff_ffff) return undefined;

      const repetition = hasRepetition ? new Uint8Array(chunkEvents.length * 2) : undefined;
      const definition = hasDefinition ? new Uint8Array(chunkEvents.length * 2) : undefined;
      const repetitionView = repetition === undefined ? undefined : new DataView(repetition.buffer);
      const definitionView = definition === undefined ? undefined : new DataView(definition.buffer);
      for (let index = 0; index < chunkEvents.length; index += 1) {
        const event = chunkEvents[index]!;
        if (event.repetitionLevel > 0xffff || event.definitionLevel > 0xffff) return undefined;
        repetitionView?.setUint16(index * 2, event.repetitionLevel, true);
        definitionView?.setUint16(index * 2, event.definitionLevel, true);
      }

      const headerLength = 2 + (repetition === undefined ? 0 : 2) +
        (definition === undefined ? 0 : 2) + 4;
      let valueOffset = alignEight(headerLength);
      if (repetition !== undefined) valueOffset = alignEight(valueOffset + repetition.byteLength);
      if (definition !== undefined) valueOffset = alignEight(valueOffset + definition.byteLength);
      const chunkLength = alignEight(valueOffset + valueBuffer.byteLength);
      if (!Number.isSafeInteger(chunkLength) || chunkLength > 0x8000_0000 ||
          (repetition?.byteLength ?? 0) > 0xffff || (definition?.byteLength ?? 0) > 0xffff) {
        return undefined;
      }
      const chunk = new Uint8Array(chunkLength);
      const chunkView = new DataView(chunk.buffer);
      chunkView.setUint16(0, chunkEvents.length, true);
      let headerOffset = 2;
      if (repetition !== undefined) {
        chunkView.setUint16(headerOffset, repetition.byteLength, true);
        headerOffset += 2;
      }
      if (definition !== undefined) {
        chunkView.setUint16(headerOffset, definition.byteLength, true);
        headerOffset += 2;
      }
      chunkView.setUint32(headerOffset, valueBuffer.byteLength, true);
      let dataOffset = alignEight(headerLength);
      if (repetition !== undefined) {
        chunk.set(repetition, dataOffset);
        dataOffset = alignEight(dataOffset + repetition.byteLength);
      }
      if (definition !== undefined) {
        chunk.set(definition, dataOffset);
        dataOffset = alignEight(dataOffset + definition.byteLength);
      }
      chunk.set(valueBuffer, valueOffset);

      const isLast = range.isLast;
      const countCode = isLast ? 0 : Math.log2(range.visibleCount);
      if (!Number.isInteger(countCode) || countCode < 0 || countCode > 15 ||
          (!isLast && range.visibleCount < 2)) {
        return undefined;
      }
      const word = (chunkLength / 8 - 1) * 16 + countCode;
      if (!Number.isSafeInteger(word) || word > 0xffff_ffff) return undefined;
      const metadata = new Uint8Array(4);
      new DataView(metadata.buffer).setUint32(0, word, true);
      chunkMetadata.push(metadata);
      chunks.push(chunk);
      totalItems += range.visibleCount;
    }
    if (totalItems !== visibleCount) return undefined;

    const levels = planarChunkedValuePlane(
      generalCompression === undefined
        ? valueCompression
        : planarGeneralCompressionEncoding(generalCompression.scheme, valueCompression),
      visibleCount,
      hasDefinition,
      undefined,
      1,
      hasRepetition,
    );
    return {
      numRows: BigInt(numRows),
      priority: 0n,
      typeUrl: PLANAR_LAYOUT_TYPE,
      encoding: concatBytes([encodeProtoBytes(1, structure), encodeProtoBytes(2, levels)]),
      buffers: [concatBytes(chunkMetadata), concatBytes(chunks)],
    };
  };

  let bestPage = makePage(flatCompression, (value) => value);
  if (bestPage === undefined) return undefined;
  if (variable && rawValues.length > 0) {
    const fsst = createFsstEncoder(rawValues);
    if (fsst !== undefined) {
      const fsstCompression = fsstCompressiveEncoding(fsst, flatCompression);
      const fsstPage = makePage(
        fsstCompression,
        (value) => fsst.encode(value),
      );
      if (fsstPage !== undefined) bestPage = choosePlanarPage(bestPage, fsstPage);
    }
  }
  const pcodecSettings = planarPcodecSettings(field, logicalType);
  if (rawValues.length > 0 && pcodecSettings === undefined) {
    for (const generalCompression of planarGeneralCompressionCandidates(
      field,
      rawValues,
      compressionEncoders,
    )) {
      const generalPage = makePage(flatCompression, (value) => value, generalCompression);
      if (generalPage !== undefined) bestPage = choosePlanarPage(bestPage, generalPage);
    }
  }
  if (pcodecSettings !== undefined && visibleCount > 0 &&
      ranges.every((range) => range.visibleCount > 0)) {
    const pcodecPage = makePage(
      planarPcodecCompression([], pcodecSettings.width),
      (value) => value,
      undefined,
      pcodecSettings,
    );
    if (pcodecPage !== undefined) bestPage = choosePlanarPage(bestPage, pcodecPage);
  }
  return bestPage;
}

function planarDenseChunkedFixedSizeListLeafBuffer(
  rows: readonly (PlanarFixedSizeListDictionaryRow | undefined)[],
  scalarType: string,
  scalarCountPerRow: number,
): Uint8Array | undefined {
  if (scalarType === 'bool') {
    const scalarCount = rows.length * scalarCountPerRow;
    if (!Number.isSafeInteger(scalarCount)) return undefined;
    const output = new Uint8Array(Math.ceil(scalarCount / 8));
    let outputIndex = 0;
    for (const row of rows) {
      if (row !== undefined && row.leafValues.byteLength !== Math.ceil(scalarCountPerRow / 8)) {
        return undefined;
      }
      for (let index = 0; index < scalarCountPerRow; index += 1) {
        if (row !== undefined &&
            (row.leafValues[Math.floor(index / 8)]! & (1 << (index % 8))) !== 0) {
          output[Math.floor(outputIndex / 8)]! |= 1 << (outputIndex % 8);
        }
        outputIndex += 1;
      }
    }
    return output;
  }
  const expectedRowBytes = scalarCountPerRow * primitiveByteWidth(scalarType);
  const totalBytes = rows.length * expectedRowBytes;
  if (!Number.isSafeInteger(expectedRowBytes) || !Number.isSafeInteger(totalBytes)) return undefined;
  const output = new Uint8Array(totalBytes);
  for (let index = 0; index < rows.length; index += 1) {
    const row = rows[index];
    if (row === undefined) continue;
    if (row.leafValues.byteLength !== expectedRowBytes) return undefined;
    output.set(row.leafValues, index * expectedRowBytes);
  }
  return output;
}

function planarDenseChunkedFixedSizeListValidityBitmap(
  rows: readonly (PlanarFixedSizeListDictionaryRow | undefined)[],
  layerIndex: number,
  childCountPerRow: number,
): Uint8Array {
  const valueCount = rows.length * childCountPerRow;
  if (!Number.isSafeInteger(valueCount)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Planar Chunked FixedSizeList validity is too large');
  }
  const bitmap = new Uint8Array(Math.ceil(valueCount / 8));
  let position = 0;
  for (const row of rows) {
    const validity = row?.validity[layerIndex];
    if (validity !== undefined && validity.length !== childCountPerRow) {
      throw new LanceError('INTERNAL_ERROR', 'FixedSizeList Chunked validity does not match its child domain');
    }
    for (let index = 0; index < childCountPerRow; index += 1) {
      if (validity === undefined || validity[index]) {
        bitmap[Math.floor(position / 8)]! |= 1 << (position % 8);
      }
      position += 1;
    }
  }
  return bitmap;
}

function makePlanarDenseChunkedFixedSizeListNestedPage(
  numRows: number,
  layers: readonly LanceRepDefLayer[],
  eventRows: readonly (readonly PlanarDenseZippedListEvent[])[],
  field: LanceFieldDescriptor,
  logicalType: string,
  dimensions: readonly number[],
  compressionEncoders?: LanceCompressionEncoders,
  sparse?: { readonly structure: Uint8Array; readonly buffers: readonly Uint8Array[] },
): ReturnType<typeof makeConstantPage> | undefined {
  if (dimensions.length === 0) return undefined;
  let scalarCountPerRowBig = 1n;
  for (const dimension of dimensions) {
    scalarCountPerRowBig *= BigInt(dimension);
    if (scalarCountPerRowBig > BigInt(Number.MAX_SAFE_INTEGER)) return undefined;
  }
  const scalarCountPerRow = Number(scalarCountPerRowBig);
  const leafBytesPerRow = logicalType === 'bool'
    ? Math.ceil(scalarCountPerRow / 8)
    : scalarCountPerRow * primitiveByteWidth(logicalType);
  if (!Number.isSafeInteger(leafBytesPerRow) || leafBytesPerRow > 0x7fff_ffff) return undefined;

  const events: PlanarDenseChunkedEvent[] = [];
  const visibleRows: Array<PlanarFixedSizeListDictionaryRow | undefined> = [];
  const rawValues: Uint8Array[] = [];
  for (const rowEvents of eventRows) {
    for (const event of rowEvents) {
      if (event.visible && event.kind !== 'leaf') return undefined;
      let fixedSizeListRow: PlanarFixedSizeListDictionaryRow | undefined;
      if (event.visible) {
        fixedSizeListRow = event.valid ? event.fixedSizeListRow : undefined;
        if (event.valid && fixedSizeListRow === undefined) return undefined;
        visibleRows.push(fixedSizeListRow);
        if (event.valid && fixedSizeListRow !== undefined) {
          const leafValidity = fixedSizeListRow.validity.at(-1);
          for (let index = 0; index < scalarCountPerRow; index += 1) {
            if (leafValidity !== undefined && !leafValidity[index]) continue;
            if (logicalType === 'bool') {
              rawValues.push(Uint8Array.of(
                (fixedSizeListRow.leafValues[Math.floor(index / 8)]! & (1 << (index % 8))) === 0 ? 0 : 1,
              ));
            } else {
              const width = primitiveByteWidth(logicalType);
              rawValues.push(fixedSizeListRow.leafValues.subarray(index * width, (index + 1) * width));
            }
          }
        }
      }
      events.push({
        repetitionLevel: event.repetitionLevel,
        definitionLevel: event.definitionLevel!,
        visible: event.visible!,
        value: null,
        ...(fixedSizeListRow === undefined ? {} : { fixedSizeListRow }),
      });
    }
  }
  if (events.length === 0) return undefined;

  const hasValidityLayers = dimensions.map((_, layerIndex) =>
    visibleRows.some((row) => row?.validity[layerIndex]!.some((valid) => !valid) ?? false));
  const pcodecSettings = planarPcodecSettings(field, logicalType);
  const fixedSizeListShape = { dimensions, hasValidityLayers };
  const hasRepetition = layers.some((layer) => layer === 2 || layer === 4 || layer === 5 || layer === 6);
  const hasDefinition = layers.some((layer) => layer === 3 || layer === 4 || layer === 5 || layer === 6);
  if (!hasRepetition && sparse === undefined) return undefined;
  const ranges = planarDenseChunkedEventRanges(
    events,
    logicalType,
    hasRepetition,
    hasDefinition,
    fixedSizeListShape,
  );
  if (ranges === undefined) return undefined;

  const scalarBits = logicalType === 'bool' ? 1 : primitiveBitWidth(logicalType);
  const flatLeafCompression = encodeProtoBytes(1, encodeProtoUint(1, BigInt(scalarBits)));
  const visibleCount = visibleRows.length;
  const validityBufferCount = hasValidityLayers.filter(Boolean).length;
  const denseLayers = concatBytes(layers.map((layer) => encodeProtoUint(1, BigInt(layer))));
  const structure = sparse?.structure ?? encodeProtoBytes(1, denseLayers);

  const makePage = (
    generalCompression?: PlanarGeneralCompressionSettings,
    usePcodec = false,
  ): ReturnType<typeof makeConstantPage> | undefined => {
    if (usePcodec && (pcodecSettings === undefined || hasValidityLayers.some(Boolean))) return undefined;
    const leafCompression = generalCompression === undefined
      ? flatLeafCompression
      : planarGeneralCompressionEncoding(generalCompression.scheme, flatLeafCompression);
    const valueCompression = usePcodec
      ? planarPcodecCompression(dimensions, pcodecSettings!.width)
      : encodePlanarFixedSizeListCompression(
        dimensions,
        scalarBits,
        leafCompression,
        hasValidityLayers,
      );
    const chunkMetadata: Uint8Array[] = [];
    const chunks: Uint8Array[] = [];
    let totalItems = 0;
    for (const range of ranges) {
      const chunkEvents = events.slice(range.start, range.end);
      const chunkRows = chunkEvents
        .filter((event) => event.visible)
        .map((event) => event.fixedSizeListRow);
      const valueBuffers: Uint8Array[] = [];
      let childrenPerRow = 1;
      for (let layerIndex = 0; layerIndex < dimensions.length; layerIndex += 1) {
        childrenPerRow *= dimensions[layerIndex]!;
        if (hasValidityLayers[layerIndex]) {
          valueBuffers.push(planarDenseChunkedFixedSizeListValidityBitmap(
            chunkRows,
            layerIndex,
            childrenPerRow,
          ));
        }
      }
      const rawLeafBuffer = planarDenseChunkedFixedSizeListLeafBuffer(
        chunkRows,
        logicalType,
        scalarCountPerRow,
      );
      if (rawLeafBuffer === undefined) return undefined;
      const leafBuffer = usePcodec
        ? encodePcoFloatFile(
          rawLeafBuffer,
          pcodecSettings!.width,
          chunkRows.length,
          scalarCountPerRow,
          pcodecSettings!.compressionLevel,
        )
        : generalCompression === undefined
          ? rawLeafBuffer
          : compressLanceBuffer(
            compressionEncoders,
            generalCompression.scheme,
            rawLeafBuffer,
            generalCompression.level,
          );
      valueBuffers.push(leafBuffer);
      if (valueBuffers.length !== validityBufferCount + 1 ||
          valueBuffers.some((buffer) => buffer.byteLength > 0xffff_ffff)) return undefined;

      const repetition = hasRepetition ? new Uint8Array(chunkEvents.length * 2) : undefined;
      const definition = hasDefinition ? new Uint8Array(chunkEvents.length * 2) : undefined;
      const repetitionView = repetition === undefined ? undefined : new DataView(repetition.buffer);
      const definitionView = definition === undefined ? undefined : new DataView(definition.buffer);
      for (let index = 0; index < chunkEvents.length; index += 1) {
        const event = chunkEvents[index]!;
        if (event.repetitionLevel > 0xffff || event.definitionLevel > 0xffff) return undefined;
        repetitionView?.setUint16(index * 2, event.repetitionLevel, true);
        definitionView?.setUint16(index * 2, event.definitionLevel, true);
      }

      const headerLength = 2 + (repetition === undefined ? 0 : 2) +
        (definition === undefined ? 0 : 2) + valueBuffers.length * 4;
      let dataOffset = alignEight(headerLength);
      if (repetition !== undefined) dataOffset = alignEight(dataOffset + repetition.byteLength);
      if (definition !== undefined) dataOffset = alignEight(dataOffset + definition.byteLength);
      const valueOffsets: number[] = [];
      for (const buffer of valueBuffers) {
        valueOffsets.push(dataOffset);
        dataOffset = alignEight(dataOffset + buffer.byteLength);
      }
      const chunkLength = dataOffset;
      if (!Number.isSafeInteger(chunkLength) || chunkLength > 0x8000_0000 ||
          (repetition?.byteLength ?? 0) > 0xffff || (definition?.byteLength ?? 0) > 0xffff) {
        return undefined;
      }
      const chunk = new Uint8Array(chunkLength);
      const chunkView = new DataView(chunk.buffer);
      chunkView.setUint16(0, chunkEvents.length, true);
      let headerOffset = 2;
      if (repetition !== undefined) {
        chunkView.setUint16(headerOffset, repetition.byteLength, true);
        headerOffset += 2;
      }
      if (definition !== undefined) {
        chunkView.setUint16(headerOffset, definition.byteLength, true);
        headerOffset += 2;
      }
      for (const buffer of valueBuffers) {
        chunkView.setUint32(headerOffset, buffer.byteLength, true);
        headerOffset += 4;
      }
      dataOffset = alignEight(headerLength);
      if (repetition !== undefined) {
        chunk.set(repetition, dataOffset);
        dataOffset = alignEight(dataOffset + repetition.byteLength);
      }
      if (definition !== undefined) {
        chunk.set(definition, dataOffset);
        dataOffset = alignEight(dataOffset + definition.byteLength);
      }
      valueBuffers.forEach((buffer, index) => chunk.set(buffer, valueOffsets[index]!));

      const countCode = range.isLast ? 0 : Math.log2(range.visibleCount);
      if (!Number.isInteger(countCode) || countCode < 0 || countCode > 15 ||
          (!range.isLast && range.visibleCount < 2)) return undefined;
      const word = (chunkLength / 8 - 1) * 16 + countCode;
      if (!Number.isSafeInteger(word) || word > 0xffff_ffff) return undefined;
      const metadata = new Uint8Array(4);
      new DataView(metadata.buffer).setUint32(0, word, true);
      chunkMetadata.push(metadata);
      chunks.push(chunk);
      totalItems += range.visibleCount;
    }
    if (totalItems !== visibleCount) return undefined;

    const valuePlane = planarChunkedValuePlane(
      valueCompression,
      sparse === undefined ? visibleCount : 0,
      hasDefinition,
      undefined,
      validityBufferCount + 1,
      hasRepetition,
      sparse === undefined,
    );
    return {
      numRows: BigInt(numRows),
      priority: 0n,
      typeUrl: PLANAR_LAYOUT_TYPE,
      encoding: concatBytes([encodeProtoBytes(1, structure), encodeProtoBytes(2, valuePlane)]),
      buffers: [concatBytes(chunkMetadata), concatBytes(chunks), ...(sparse?.buffers ?? [])],
    };
  };

  let bestPage = makePage();
  if (bestPage === undefined) return undefined;
  if (pcodecSettings === undefined) {
    for (const generalCompression of planarGeneralCompressionCandidates(
      field,
      rawValues,
      compressionEncoders,
    )) {
      const compressed = makePage(generalCompression);
      if (compressed !== undefined) bestPage = choosePlanarPage(bestPage, compressed);
    }
  }
  if (pcodecSettings !== undefined && visibleCount > 0 &&
      ranges.every((range) => range.visibleCount > 0)) {
    const pcodec = makePage(undefined, true);
    if (pcodec !== undefined) bestPage = choosePlanarPage(bestPage, pcodec);
  }
  return bestPage;
}

function makePlanarSparseStructuredPage(
  rows: readonly LancePrimitiveColumnValue[],
  listFields: readonly LanceFieldDescriptor[],
  leafField: LanceFieldDescriptor,
  leadingValidityLayers: readonly (readonly boolean[])[] = [],
  trailingValidityLayers: readonly (readonly boolean[])[] = [],
  compressionEncoders?: LanceCompressionEncoders,
  structuralPath?: readonly LanceFieldDescriptor[],
  packedStructSchemaFields?: readonly LanceFieldDescriptor[],
  inlineBlobOffset?: bigint,
): ReturnType<typeof makeConstantPage> {
  const pathListCount = structuralPath?.filter((field) => field.kind === 'repeated').length ?? listFields.length;
  if (pathListCount > MAX_NESTED_REPEATED_FIELD_DEPTH) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Sparse List writing exceeds the supported nesting depth');
  }
  let scalarType = leafField.logicalType;
  const fixedSizeListDimensions: number[] = [];
  while (fixedSizeListType(scalarType) !== undefined) {
    const fixedSizeList = fixedSizeListType(scalarType)!;
    fixedSizeListDimensions.push(fixedSizeList.dimension);
    scalarType = fixedSizeList.itemType;
  }
  const fixedSizeListItemValidities = fixedSizeListItemNullability(
    leafField.logicalType,
    leafField.metadata,
    'INVALID_ARGUMENT',
  );
  let fixedSizeProduct = 1n;
  for (const dimension of fixedSizeListDimensions) {
    fixedSizeProduct *= BigInt(dimension);
    if (fixedSizeProduct > 0xffff_ffff_ffff_ffffn) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Sparse FixedSizeList dimensions exceed the uint64 page limit');
    }
  }
  const pageRowCount = BigInt(rows.length) * fixedSizeProduct;
  if (pageRowCount > 0xffff_ffff_ffff_ffffn) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Sparse page row count exceeds the uint64 page limit');
  }

  let domainValues: unknown[] = [...rows];
  assertPlanarSparseWriterDomain(domainValues.length, 'outer');
  let materialized = new Array<boolean>(domainValues.length).fill(true);
  const structuralLayers: Uint8Array[] = [];
  const structuralBuffers: Uint8Array[] = [];

  if (structuralPath !== undefined) {
    for (let index = 0; index < structuralPath.length; index += 1) {
      const container = structuralPath[index]!;
      if (container.kind === 'parent' && container.logicalType === 'struct') {
        assertPlanarSparseWriterDomain(domainValues.length, 'Struct parent');
        const valid = new Array<boolean>(domainValues.length);
        const childValues: unknown[] = new Array(domainValues.length);
        const childMaterialized = new Array<boolean>(domainValues.length);
        const child = structuralPath[index + 1] ?? leafField;
        for (let parent = 0; parent < domainValues.length; parent += 1) {
          const value = domainValues[parent];
          if (!materialized[parent]) {
            valid[parent] = true;
            childValues[parent] = undefined;
            childMaterialized[parent] = false;
            continue;
          }
          if (value === null) {
            if (!container.nullable) {
              throw new LanceError('INVALID_ARGUMENT', `Struct field ${container.id} is not nullable`);
            }
            valid[parent] = false;
            childValues[parent] = undefined;
            childMaterialized[parent] = false;
            continue;
          }
          const previous = structuralPath[index - 1];
          const mapEntryTuple = previous?.kind === 'repeated' && previous.logicalType === 'map' &&
            previous.id === container.parentId && Array.isArray(value);
          if (!mapEntryTuple && !isStructRecord(value)) {
            throw new LanceError('INVALID_ARGUMENT', `Struct field ${container.id} values must be objects or null`);
          }
          if (mapEntryTuple) {
            const pair = value as readonly unknown[];
            const pairIndex = child.name === 'key' ? 0 : child.name === 'value' ? 1 : -1;
            if (pair.length !== 2 || pairIndex < 0) {
              throw new LanceError('INVALID_ARGUMENT', `Map field ${previous!.id} entries must contain key and value`);
            }
            childValues[parent] = pair[pairIndex];
          } else {
            const record = value as Readonly<Record<string, unknown>>;
            if (!Object.prototype.hasOwnProperty.call(record, child.name) || record[child.name] === undefined) {
              throw new LanceError('INVALID_ARGUMENT', `Struct field ${container.id} is missing child ${child.name}`);
            }
            childValues[parent] = record[child.name];
          }
          valid[parent] = true;
          childMaterialized[parent] = true;
        }
        const validity = encodePlanarSparseValiditySet(valid, true)!;
        structuralLayers.push(encodeProtoBytes(1, validity.payload));
        if (validity.buffer !== undefined) structuralBuffers.push(validity.buffer);
        domainValues = childValues;
        materialized = childMaterialized;
        continue;
      }
      if (container.kind !== 'repeated' ||
          (container.logicalType !== 'list' && container.logicalType !== 'large_list' &&
            container.logicalType !== 'map')) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Sparse interleaved paths require Struct, List, and Map containers');
      }
      assertPlanarSparseWriterDomain(domainValues.length, 'List parent');
      const positions: number[] = [];
      const counts: number[] = [];
      const valid = new Array<boolean>(domainValues.length);
      const childValues: unknown[] = [];
      const childMaterialized: boolean[] = [];
      for (let parent = 0; parent < domainValues.length; parent += 1) {
        const listValue = domainValues[parent];
        if (!materialized[parent]) {
          valid[parent] = true;
          continue;
        }
        if (listValue === null) {
          if (!container.nullable) {
            throw new LanceError('INVALID_ARGUMENT', `List field ${container.id} is not nullable`);
          }
          valid[parent] = false;
          continue;
        }
        if (!Array.isArray(listValue)) {
          throw new LanceError('INVALID_ARGUMENT', `List field ${container.id} values must be arrays or null`);
        }
        valid[parent] = true;
        if (listValue.length === 0) continue;
        if (childValues.length + listValue.length > MAX_PLANAR_SPARSE_DOMAIN_SIZE) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'Sparse List child domain is too large for this runtime');
        }
        positions.push(parent);
        counts.push(listValue.length);
        for (const child of listValue) {
          childValues.push(child);
          childMaterialized.push(materialized[parent]!);
        }
      }

      const positionSequence = encodePlanarSparseSequence(positions);
      const countSequence = encodePlanarSparseSequence(counts);
      const validity = encodePlanarSparseValiditySet(valid, true);
      const listPayload = concatBytes([
        encodeProtoUint(1, BigInt(childValues.length)),
        encodeProtoBytes(2, positionSequence.encoding),
        encodeProtoUint(3, BigInt(positions.length)),
        encodeProtoBytes(4, countSequence.encoding),
        ...(validity === undefined ? [] : [encodeProtoBytes(5, validity.payload)]),
      ]);
      structuralLayers.push(encodeProtoBytes(2, listPayload));
      if (positionSequence.buffer !== undefined) structuralBuffers.push(positionSequence.buffer);
      if (countSequence.buffer !== undefined) structuralBuffers.push(countSequence.buffer);
      if (validity?.buffer !== undefined) structuralBuffers.push(validity.buffer);
      domainValues = childValues;
      materialized = childMaterialized;
      const next = structuralPath[index + 1];
      if (container.logicalType === 'map' && !(next?.kind === 'parent' && next.parentId === container.id)) {
        // Map entries are a non-nullable Struct in Arrow, even when the
        // projected path starts directly at the key or value.
        const entries = encodePlanarSparseValiditySet(new Array<boolean>(childValues.length).fill(true), true)!;
        structuralLayers.push(encodeProtoBytes(1, entries.payload));
      }
    }
  } else {
    for (const valid of leadingValidityLayers) {
      if (valid.length !== domainValues.length) {
        throw new LanceError('INTERNAL_ERROR', 'Sparse Struct validity layers do not match their row domain');
      }
      const validity = encodePlanarSparseValiditySet(valid, true)!;
      structuralLayers.push(encodeProtoBytes(1, validity.payload));
      if (validity.buffer !== undefined) structuralBuffers.push(validity.buffer);
      materialized = materialized.map((wasMaterialized, row) => wasMaterialized && valid[row]!);
    }

    for (const listField of listFields) {
      assertPlanarSparseWriterDomain(domainValues.length, 'List parent');
      const positions: number[] = [];
      const counts: number[] = [];
      const valid = new Array<boolean>(domainValues.length);
      const childValues: unknown[] = [];
      const childMaterialized: boolean[] = [];
      for (let parent = 0; parent < domainValues.length; parent += 1) {
        const listValue = domainValues[parent];
        if (!materialized[parent]) {
          valid[parent] = true;
          continue;
        }
        if (listValue === null) {
          if (!listField.nullable) {
            throw new LanceError('INVALID_ARGUMENT', `List field ${listField.id} is not nullable`);
          }
          valid[parent] = false;
          continue;
        }
        if (!Array.isArray(listValue)) {
          throw new LanceError('INVALID_ARGUMENT', `List field ${listField.id} values must be arrays or null`);
        }
        valid[parent] = true;
        if (listValue.length === 0) continue;
        if (childValues.length + listValue.length > MAX_PLANAR_SPARSE_DOMAIN_SIZE) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'Sparse List child domain is too large for this runtime');
        }
        positions.push(parent);
        counts.push(listValue.length);
        for (const child of listValue) {
          childValues.push(child);
          childMaterialized.push(materialized[parent]!);
        }
      }

      const positionSequence = encodePlanarSparseSequence(positions);
      const countSequence = encodePlanarSparseSequence(counts);
      const validity = encodePlanarSparseValiditySet(valid, true);
      const listPayload = concatBytes([
        encodeProtoUint(1, BigInt(childValues.length)),
        encodeProtoBytes(2, positionSequence.encoding),
        encodeProtoUint(3, BigInt(positions.length)),
        encodeProtoBytes(4, countSequence.encoding),
        ...(validity === undefined ? [] : [encodeProtoBytes(5, validity.payload)]),
      ]);
      structuralLayers.push(encodeProtoBytes(2, listPayload));
      if (positionSequence.buffer !== undefined) structuralBuffers.push(positionSequence.buffer);
      if (countSequence.buffer !== undefined) structuralBuffers.push(countSequence.buffer);
      if (validity?.buffer !== undefined) structuralBuffers.push(validity.buffer);
      domainValues = childValues;
      materialized = childMaterialized;
    }

    for (const valid of trailingValidityLayers) {
      if (valid.length !== domainValues.length) {
        throw new LanceError('INTERNAL_ERROR', 'Sparse trailing validity layers do not match their row domain');
      }
      const validity = encodePlanarSparseValiditySet(valid, true)!;
      structuralLayers.push(encodeProtoBytes(1, validity.payload));
      if (validity.buffer !== undefined) structuralBuffers.push(validity.buffer);
      materialized = materialized.map((wasMaterialized, row) => wasMaterialized && valid[row]!);
    }
  }

  if (fixedSizeListDimensions.length > 0 && isNullType(scalarType)) {
    const valid = domainValues.map((value, index) => {
      if (!materialized[index]) return true;
      if (value === null && !leafField.nullable) {
        throw new LanceError('INVALID_ARGUMENT', `FixedSizeList field ${leafField.id} is not nullable`);
      }
      return value !== null;
    });
    const visible = domainValues.flatMap((value, index) =>
      materialized[index] && value !== null ? [value] : []);
    normalizeStableFixedSizeListValues(
      visible as LancePrimitiveColumnValue[], leafField, fixedSizeListDimensions, scalarType,
    );
    const tensors = visible.map((value) =>
      planarFixedSizeListDictionaryRow(value, fixedSizeListDimensions, scalarType, leafField.id));
    const validity = encodePlanarSparseValiditySet(valid, true)!;
    structuralLayers.push(encodeProtoBytes(1, validity.payload));
    if (validity.buffer !== undefined) structuralBuffers.push(validity.buffer);
    const structure = encodeProtoBytes(2, concatBytes(structuralLayers.map((layer) => encodeProtoBytes(1, layer))));
    if (tensors.length === 0) {
      return {
        numRows: BigInt(rows.length), priority: 0n, typeUrl: PLANAR_LAYOUT_TYPE,
        encoding: concatBytes([encodeProtoBytes(1, structure), encodeProtoBytes(2, encodeProtoBytes(4, new Uint8Array(0)))]),
        buffers: structuralBuffers,
      };
    }
    const hasValidity = fixedSizeListDimensions.map((_, layer) =>
      tensors.some((tensor) => tensor.validity[layer]!.some((item) => !item)));
    const frames = tensors.map((tensor) => concatBytes(tensor.validityBuffers.filter((_, layer) => hasValidity[layer])));
    const frameBytes = frames[0]!.byteLength;
    if (frameBytes === 0 || frameBytes * 8 > 0xffff_ffff) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Null FixedSizeList frame exceeds the Zipped width');
    }
    const zipped = concatBytes([
      encodeProtoBytes(1, encodePlanarFixedSizeListCompression(
        fixedSizeListDimensions, 0, encodeProtoBytes(3, new Uint8Array(0)), hasValidity,
      )),
      encodeProtoUint(3, BigInt(frameBytes * 8)),
      encodeProtoUint(5, BigInt(tensors.length)),
      encodeProtoUint(6, BigInt(tensors.length)),
    ]);
    return {
      numRows: BigInt(rows.length), priority: 0n, typeUrl: PLANAR_LAYOUT_TYPE,
      encoding: concatBytes([encodeProtoBytes(1, structure), encodeProtoBytes(2, encodeProtoBytes(2, zipped))]),
      buffers: [concatBytes(frames), ...structuralBuffers],
    };
  }

  const fixedSizeListStructureStart = structuralLayers.length;
  const fixedSizeListBufferStart = structuralBuffers.length;
  const fixedSizeListDictionaryRows = fixedSizeListDimensions.length === 0
    ? undefined
    : domainValues.slice();
  const fixedSizeListDictionaryMaterialized = materialized.slice();

  for (let dimensionIndex = 0; dimensionIndex < fixedSizeListDimensions.length; dimensionIndex += 1) {
    const dimension = fixedSizeListDimensions[dimensionIndex]!;
    assertPlanarSparseWriterDomain(domainValues.length, 'FixedSizeList parent');
    const childDomainBig = BigInt(domainValues.length) * BigInt(dimension);
    if (childDomainBig > BigInt(MAX_PLANAR_SPARSE_DOMAIN_SIZE)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Sparse FixedSizeList child domain is too large for this runtime');
    }
    const childDomainSize = Number(childDomainBig);
    const valid = new Array<boolean>(domainValues.length);
    const childValues = new Array<unknown>(childDomainSize);
    const childMaterialized = new Array<boolean>(childDomainSize);
    for (let parent = 0; parent < domainValues.length; parent += 1) {
      const listValue = domainValues[parent];
      if (!materialized[parent]) {
        valid[parent] = true;
      } else if (listValue === null) {
        const nullable = dimensionIndex === 0
          ? leafField.nullable
          : fixedSizeListItemValidities[dimensionIndex - 1] ?? true;
        if (!nullable) {
          throw new LanceError('INVALID_ARGUMENT', `FixedSizeList field ${leafField.id} is not nullable`);
        }
        valid[parent] = false;
      } else if (!Array.isArray(listValue) || listValue.length !== dimension) {
        throw new LanceError(
          'INVALID_ARGUMENT',
          `FixedSizeList field ${leafField.id} rows must contain ${dimension} items or null`,
        );
      } else {
        valid[parent] = true;
      }
      const children = Array.isArray(listValue) ? listValue : undefined;
      const start = parent * dimension;
      for (let child = 0; child < dimension; child += 1) {
        const childPosition = start + child;
        childValues[childPosition] = children === undefined ? null : children[child];
        childMaterialized[childPosition] = materialized[parent]! && valid[parent]!;
      }
    }
    const validity = encodePlanarSparseValiditySet(valid, true);
    const fixedSizeListPayload = concatBytes([
      encodeProtoUint(1, BigInt(dimension)),
      ...(validity === undefined ? [] : [encodeProtoBytes(2, validity.payload)]),
    ]);
    structuralLayers.push(encodeProtoBytes(3, fixedSizeListPayload));
    if (validity?.buffer !== undefined) structuralBuffers.push(validity.buffer);
    domainValues = childValues;
    materialized = childMaterialized;
  }

  assertPlanarSparseWriterDomain(domainValues.length, 'terminal');
  if (isBlobDescriptorField(leafField)) {
    if (packedStructSchemaFields === undefined) {
      throw new LanceError('INTERNAL_ERROR', 'Planar Blob descriptor writing requires its schema fields');
    }
    const descriptors: LancePrimitiveColumnValue[] = [];
    const leafValidity = new Array<boolean>(domainValues.length).fill(true);
    let hasMaterializedNull = false;
    for (let index = 0; index < domainValues.length; index += 1) {
      const value = domainValues[index];
      if (!materialized[index]) continue;
      if (value === null) {
        if (!leafField.nullable) {
          throw new LanceError('INVALID_ARGUMENT', `Blob field ${leafField.id} is not nullable`);
        }
        leafValidity[index] = false;
        hasMaterializedNull = true;
        continue;
      }
      if (!isStructRecord(value)) {
        throw new LanceError('INVALID_ARGUMENT', `Blob field ${leafField.id} values must be descriptor objects or null`);
      }
      let descriptor = value as LancePrimitiveColumnValue;
      if (inlineBlobOffset !== undefined) {
        const kind = integerValue(value.kind as LancePrimitiveValue, 'Blob descriptor kind');
        if (kind === 0n) {
          const position = integerValue(value.position as LancePrimitiveValue, 'Inline Blob position');
          descriptor = { ...value, position: position + inlineBlobOffset } as LancePrimitiveColumnValue;
        }
      }
      descriptors.push(descriptor);
    }
    if (hasMaterializedNull) {
      const validity = encodePlanarSparseValiditySet(leafValidity)!;
      structuralLayers.push(encodeProtoBytes(1, validity.payload));
      if (validity.buffer !== undefined) structuralBuffers.push(validity.buffer);
    }
    return makePlanarSparsePackedStructLeafPage(
      pageRowCount,
      structuralLayers,
      structuralBuffers,
      leafField,
      packedStructSchemaFields,
      descriptors,
      compressionEncoders,
    );
  }
  const encodedValues: (Uint8Array | null)[] = new Array(domainValues.length);
  const leafValidity = new Array<boolean>(domainValues.length).fill(true);
  let hasMaterializedNull = false;
  for (let index = 0; index < domainValues.length; index += 1) {
    const value = domainValues[index];
    if (!materialized[index]) {
      encodedValues[index] = null;
      continue;
    }
    if (value === null) {
      const nullable = fixedSizeListDimensions.length === 0
        ? leafField.nullable
        : fixedSizeListItemValidities.at(-1) ?? true;
      if (!nullable) {
        throw new LanceError('INVALID_ARGUMENT', `List child field ${leafField.id} is not nullable`);
      }
      encodedValues[index] = null;
      leafValidity[index] = false;
      hasMaterializedNull = true;
      continue;
    }
    if (value === undefined || (typeof value !== 'string' && typeof value !== 'number' &&
        typeof value !== 'bigint' && typeof value !== 'boolean' && !(value instanceof Uint8Array))) {
      throw new LanceError('INVALID_ARGUMENT', `Sparse leaf field ${leafField.id} must contain primitive values`);
    }
    encodedValues[index] = isVariableWidthType(scalarType)
      ? encodeVariableScalar(value as LancePrimitiveValue, scalarType)
      : encodeScalar(value as LancePrimitiveValue, scalarType);
  }
  // Every primitive in an explicit structural path has a validity layer,
  // including non-nullable fields with all-valid values.
  const includeLeafValidity = structuralPath !== undefined &&
    fixedSizeListDimensions.length === 0;
  if (hasMaterializedNull || includeLeafValidity) {
    const validity = encodePlanarSparseValiditySet(leafValidity, includeLeafValidity)!;
    structuralLayers.push(encodeProtoBytes(1, validity.payload));
    if (validity.buffer !== undefined) structuralBuffers.push(validity.buffer);
  }

  const materializedValues = encodedValues.filter((value): value is Uint8Array => value !== null);
  let valuePlane: Uint8Array;
  let valueBuffers: readonly Uint8Array[];
  if (materializedValues.length === 0) {
    valuePlane = encodeProtoBytes(4, new Uint8Array(0));
    valueBuffers = [];
  } else if (isVariableWidthType(scalarType)) {
    valuePlane = planarVariableZippedValuePlane(materializedValues.length, scalarType);
    valueBuffers = makePlanarVariableBuffers(materializedValues, scalarType, 0);
  } else {
    const bitsPerValue = scalarType === 'bool' ? 8 : primitiveBitWidth(scalarType);
    if (!Number.isSafeInteger(bitsPerValue) || bitsPerValue <= 0 ||
        bitsPerValue > 0xffff_ffff || bitsPerValue % 8 !== 0) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Sparse zipped primitive width must be byte-aligned and fit uint32');
    }
    const valuesEqual = materializedValues.every((value) => bytesEqual(value, materializedValues[0]!));
    if (valuesEqual && materializedValues[0]!.byteLength <= 32) {
      valuePlane = encodeProtoBytes(3, encodeProtoBytes(1, materializedValues[0]!));
      valueBuffers = [];
    } else {
      const flat = encodeProtoUint(1, BigInt(bitsPerValue));
      const zipped = concatBytes([
        encodeProtoBytes(1, encodeProtoBytes(1, flat)),
        encodeProtoUint(3, BigInt(bitsPerValue)),
        encodeProtoUint(5, BigInt(materializedValues.length)),
        encodeProtoUint(6, BigInt(materializedValues.length)),
      ]);
      const byteLength = materializedValues.length * (bitsPerValue / 8);
      if (!Number.isSafeInteger(byteLength) || byteLength > 0xffff_ffff) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Sparse zipped values exceed the in-memory writer limit');
      }
      valuePlane = encodeProtoBytes(2, zipped);
      valueBuffers = [concatBytes(materializedValues)];
    }
  }

  const sparseStructure = concatBytes(structuralLayers.map((layer) => encodeProtoBytes(1, layer)));
  const structuralPlane = encodeProtoBytes(2, sparseStructure);
  const makePage = (
    candidateValuePlane: Uint8Array,
    candidateValueBuffers: readonly Uint8Array[],
  ): ReturnType<typeof makeConstantPage> => ({
    numRows: pageRowCount,
    priority: 0n,
    typeUrl: PLANAR_LAYOUT_TYPE,
    encoding: concatBytes([
      encodeProtoBytes(1, structuralPlane),
      encodeProtoBytes(2, candidateValuePlane),
    ]),
    buffers: [...candidateValueBuffers, ...structuralBuffers],
  });
  const rawPage = makePage(valuePlane, valueBuffers);
  if (fixedSizeListDictionaryRows !== undefined &&
      !isNullType(scalarType) && !isVariableWidthType(scalarType)) {
    const validRows = fixedSizeListDictionaryRows.map((value, index) =>
      fixedSizeListDictionaryMaterialized[index] === true && value !== null);
    const tensors = fixedSizeListDictionaryRows.flatMap((value, index) =>
      fixedSizeListDictionaryMaterialized[index] && value !== null
        ? [planarFixedSizeListDictionaryRow(value, fixedSizeListDimensions, scalarType, leafField.id)]
        : []);
    const childValidity = fixedSizeListDimensions.map((_, index) =>
      tensors.some((tensor) => tensor.validity[index]!.some((valid) => !valid)));
    const frames = tensors.map((tensor) => concatBytes([
      ...tensor.validityBuffers.filter((_, index) => childValidity[index]),
      tensor.leafValues,
    ]));
    const scalarBits = scalarType === 'bool' ? 1 : primitiveBitWidth(scalarType);
    const frameBytes = frames[0]?.byteLength ?? Math.ceil(Number(fixedSizeProduct) * scalarBits / 8);
    if (!Number.isSafeInteger(frameBytes) || frameBytes <= 0 || frameBytes * 8 > 0xffff_ffff ||
        frames.some((frame) => frame.byteLength !== frameBytes)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Nested FixedSizeList frames exceed the Zipped width');
    }
    const validity = encodePlanarSparseValiditySet(validRows, true)!;
    const layers = [
      ...structuralLayers.slice(0, fixedSizeListStructureStart),
      encodeProtoBytes(1, validity.payload),
    ];
    const sparseStructure = concatBytes(layers.map((layer) => encodeProtoBytes(1, layer)));
    const structure = encodeProtoBytes(2, sparseStructure);
    if (tensors.length === 0) {
      return {
        numRows: BigInt(rows.length), priority: 0n, typeUrl: PLANAR_LAYOUT_TYPE,
        encoding: concatBytes([encodeProtoBytes(1, structure), encodeProtoBytes(2, encodeProtoBytes(4, new Uint8Array(0)))]),
        buffers: structuralBuffers.slice(0, fixedSizeListBufferStart),
      };
    }
    if (scalarType === 'bool') {
      let tensorIndex = 0;
      const events: PlanarDenseZippedListEvent[] = validRows.map((valid) => ({
        kind: 'leaf', repetitionLevel: 0, definitionLevel: 0, visible: true, valid,
        ...(valid ? { fixedSizeListRow: tensors[tensorIndex++]! } : {}),
      }));
      const chunked = makePlanarDenseChunkedFixedSizeListNestedPage(
        rows.length, [], [events], leafField, scalarType, fixedSizeListDimensions, undefined,
        { structure, buffers: [
          ...structuralBuffers.slice(0, fixedSizeListBufferStart),
          ...(validity.buffer === undefined ? [] : [validity.buffer]),
        ] },
      );
      if (chunked === undefined) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Boolean FixedSizeList exceeds the Chunked page limits');
      }
      return chunked;
    }
    const zipped = concatBytes([
      encodeProtoBytes(1, encodePlanarFixedSizeListCompression(fixedSizeListDimensions, scalarBits, undefined, childValidity)),
      encodeProtoUint(3, BigInt(frameBytes * 8)),
      encodeProtoUint(5, BigInt(tensors.length)),
      encodeProtoUint(6, BigInt(tensors.length)),
    ]);
    const tensorPage = {
      numRows: BigInt(rows.length),
      priority: 0n,
      typeUrl: PLANAR_LAYOUT_TYPE,
      encoding: concatBytes([encodeProtoBytes(1, structure), encodeProtoBytes(2, encodeProtoBytes(2, zipped))]),
      buffers: [
        concatBytes(frames),
        ...structuralBuffers.slice(0, fixedSizeListBufferStart),
        ...(validity.buffer === undefined ? [] : [validity.buffer]),
      ],
    };
    const pcodec = fixedSizeListStructureStart > 0 ? planarPcodecSettings(leafField, scalarType) : undefined;
    if (pcodec === undefined || childValidity.some(Boolean)) return tensorPage;
    let tensorIndex = 0;
    const emptyTensor = new Uint8Array(frameBytes);
    const pcodecRows = validRows.map((valid) => valid ? tensors[tensorIndex++]!.leafValues : emptyTensor);
    const candidate = makePlanarChunkedPcodecPage(
      leafField,
      pcodecRows,
      scalarType,
      pcodec.width,
      pcodec.compressionLevel,
      fixedSizeListDimensions,
      sparseStructure,
    );
    return candidate === undefined ? tensorPage : choosePlanarPage(tensorPage, {
      ...candidate,
      numRows: BigInt(rows.length),
      buffers: [...candidate.buffers, ...structuralBuffers.slice(0, fixedSizeListBufferStart),
        ...(validity.buffer === undefined ? [] : [validity.buffer])],
    });
  }
  let page = rawPage;

  if (isVariableWidthType(scalarType) && materializedValues.length > 0) {
    const fsst = createFsstEncoder(materializedValues);
    if (fsst !== undefined) {
      page = choosePlanarPage(page, makePage(
        planarVariableZippedValuePlane(materializedValues.length, scalarType, 0, fsst),
        makePlanarVariableBuffers(materializedValues, scalarType, 0, fsst),
      ));
    }
    for (const generalCompression of planarGeneralCompressionCandidates(
      leafField,
      materializedValues,
      compressionEncoders,
    )) {
      const chunked = makePlanarChunkedPrimitivePage(
        { ...leafField, logicalType: scalarType },
        encodedValues.map((value) => value ?? new Uint8Array(0)),
        undefined,
        undefined,
        sparseStructure,
        undefined,
        generalCompression,
        compressionEncoders,
      );
      const compressedChunked = {
        ...chunked,
        numRows: pageRowCount,
        buffers: [...chunked.buffers, ...structuralBuffers],
      };
      if (planarGeneralCompressionSettings(leafField) !== undefined) return compressedChunked;
      page = choosePlanarPage(page, compressedChunked);
      page = choosePlanarPage(page, makePage(
        planarVariableZippedValuePlane(
          materializedValues.length,
          scalarType,
          0,
          undefined,
          generalCompression,
        ),
        makePlanarVariableBuffers(
          materializedValues,
          scalarType,
          0,
          undefined,
          generalCompression,
          compressionEncoders,
        ),
      ));
    }
  }

  if (materializedValues.length > 0 && !isVariableWidthType(scalarType)) {
    const widthBits = scalarType === 'bool' ? 1 : primitiveBitWidth(scalarType);
    if (Number.isSafeInteger(widthBits) && widthBits > 0 && (widthBits === 1 || widthBits % 8 === 0)) {
      const zeroValue = new Uint8Array(widthBits === 1 ? 1 : widthBits / 8);
      const chunkedValues = encodedValues.map((value) => value ?? zeroValue);
      const chunkedField: LanceFieldDescriptor = { ...leafField, logicalType: scalarType };
      const considerCandidate = (candidate: ReturnType<typeof makeConstantPage> | undefined): void => {
        if (candidate === undefined) return;
        page = choosePlanarPage(page, {
          ...candidate,
          numRows: pageRowCount,
          buffers: [...candidate.buffers, ...structuralBuffers],
        });
      };
      const pcodec = planarPcodecSettings(leafField, scalarType);
      if (pcodec !== undefined) {
        considerCandidate(makePlanarChunkedPcodecPage(
          chunkedField,
          chunkedValues,
          scalarType,
          pcodec.width,
          pcodec.compressionLevel,
          [],
          sparseStructure,
        ));
        return page;
      }

      for (const candidate of makePlanarChunkedPrimitiveCandidates(
        chunkedField,
        chunkedValues,
        undefined,
        undefined,
        sparseStructure,
        undefined,
        compressionEncoders,
      )) {
        considerCandidate(candidate);
      }
      for (const candidate of makePlanarChunkedByteStreamSplitCandidates(
        chunkedField,
        chunkedValues,
        sparseStructure,
        compressionEncoders,
      )) {
        considerCandidate(candidate);
      }
      const packedBits = planarChunkedPackedBitWidth(chunkedValues, widthBits);
      if (packedBits !== undefined) {
        for (const candidate of makePlanarChunkedPrimitiveCandidates(
          chunkedField,
          chunkedValues,
          packedBits,
          undefined,
          sparseStructure,
          undefined,
          compressionEncoders,
        )) {
          considerCandidate(candidate);
        }
      }
      for (const candidate of makePlanarChunkedRleCandidates(
        chunkedField,
        chunkedValues,
        sparseStructure,
        undefined,
        compressionEncoders,
      )) {
        considerCandidate(candidate);
      }
      considerCandidate(makePlanarChunkedIntegerBitpackingPage(
        chunkedField,
        chunkedValues,
        sparseStructure,
      ));
      considerCandidate(makePlanarChunkedDictionaryPage(
        chunkedField,
        chunkedValues,
        sparseStructure,
        compressionEncoders,
      ));
    }
  }

  if (isVariableWidthType(scalarType) && materializedValues.length > 1) {
    const dictionarySettings = lanceDictionarySettings(leafField);
    const maxDictionaryItems = lanceDictionaryCardinalityLimit(materializedValues.length, dictionarySettings);
    if (materializedValues.length >= dictionarySettings.minimumValues && maxDictionaryItems > 0) {
      const dictionaryValues: Uint8Array[] = [];
      const dictionaryIndices = new Map<string, number>();
      const indices = new Array<number>(encodedValues.length).fill(0);
      let exceedsMaxCardinality = false;
      let bestDictionaryPage: ReturnType<typeof makeConstantPage> | undefined;
      const rawDictionaryReference = makePage(
        planarVariableZippedValuePlane(materializedValues.length, scalarType),
        makePlanarVariableBuffers(materializedValues, scalarType, 0),
      );
      for (let position = 0; position < encodedValues.length; position += 1) {
        const value = encodedValues[position]!;
        if (value === null) continue;
        const key = miniBlockDictionaryKey(value);
        let index = dictionaryIndices.get(key);
        if (index === undefined) {
          if (dictionaryValues.length >= maxDictionaryItems) {
            exceedsMaxCardinality = true;
            break;
          }
          index = dictionaryValues.length;
          dictionaryIndices.set(key, index);
          dictionaryValues.push(value);
        }
        indices[position] = index;
      }

      if (!exceedsMaxCardinality && dictionaryValues.length > 0 &&
          dictionaryValues.length < materializedValues.length) {
        const indicesByteLength = encodedValues.length * 4;
        if (!Number.isSafeInteger(indicesByteLength) || indicesByteLength > 0xffff_ffff) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'Sparse Indexed values exceed the in-memory writer limit');
        }
        let indicesEncoding: Uint8Array;
        let indicesBuffer: Uint8Array;
        if (dictionaryValues.length === 1) {
          indicesEncoding = encodeProtoBytes(3, encodeProtoBytes(1, new Uint8Array(4)));
          indicesBuffer = new Uint8Array(0);
        } else {
          indicesEncoding = encodeProtoBytes(1, encodeProtoUint(1, 32n));
          indicesBuffer = new Uint8Array(indicesByteLength);
          const indexView = new DataView(indicesBuffer.buffer);
          for (let position = 0; position < indices.length; position += 1) {
            indexView.setUint32(position * 4, indices[position]!, true);
          }
        }
        const itemsEncoding = planarVariableZippedDescriptor(dictionaryValues.length, scalarType);
        const indexedValuePlane = planarIndexedValuePlane(indicesEncoding, itemsEncoding);
        const indexedBuffers = [
          indicesBuffer,
          ...makePlanarVariableBuffers(dictionaryValues, scalarType, 0),
        ];
        bestDictionaryPage = makePage(indexedValuePlane, indexedBuffers);
        const fsst = createFsstEncoder(dictionaryValues);
        if (fsst !== undefined) {
          const fsstItems = planarVariableZippedDescriptor(dictionaryValues.length, scalarType, 0, fsst);
          bestDictionaryPage = choosePlanarPage(bestDictionaryPage, makePage(
            planarIndexedValuePlane(indicesEncoding, fsstItems),
            [indicesBuffer, ...makePlanarVariableBuffers(dictionaryValues, scalarType, 0, fsst)],
          ));
        }
        for (const generalCompression of planarGeneralCompressionCandidates(
          leafField,
          dictionaryValues,
          compressionEncoders,
        )) {
          const generalItems = planarVariableZippedDescriptor(
            dictionaryValues.length,
            scalarType,
            0,
            undefined,
            generalCompression,
          );
          bestDictionaryPage = choosePlanarPage(bestDictionaryPage, makePage(
            planarIndexedValuePlane(indicesEncoding, generalItems),
            [
              indicesBuffer,
              ...makePlanarVariableBuffers(
                dictionaryValues,
                scalarType,
                0,
                undefined,
                generalCompression,
                compressionEncoders,
              ),
            ],
          ));
        }
      }
      if (bestDictionaryPage !== undefined &&
          planarDictionaryMeetsSizeRatio(bestDictionaryPage, rawDictionaryReference, dictionarySettings.sizeRatio)) {
        page = choosePlanarPage(page, bestDictionaryPage);
      }
    }
  }

  if (materializedValues.length > 0 && (scalarType === 'float' || scalarType === 'double')) {
    const valueBits = scalarType === 'float' ? 32 : 64;
    const rawValues = planarChunkedValueBuffer(encodedValues, scalarType);
    if (planarAlpShouldScan(leafField, rawValues, valueBits)) {
      const valueCompression = encodeProtoBytes(17, encodeProtoUint(1, BigInt(valueBits)));
      const valuePlane = planarChunkedValuePlane(valueCompression, 0, false, undefined, 4, false, false);
      const valueBuffers = makePlanarChunkedAlpValueBuffers(
        scalarType,
        encodedValues,
        valueBits,
        false,
      );
      page = choosePlanarPage(page, makePage(valuePlane, valueBuffers));
      const generalCompression = planarChunkedGeneralCompressionSettings(leafField, compressionEncoders);
      if (generalCompression !== undefined) {
        const generalValueCompression = planarGeneralCompressionEncoding(
          generalCompression.scheme,
          valueCompression,
        );
        const generalValuePlane = planarChunkedValuePlane(generalValueCompression, 0, false, undefined, 4, false, false);
        const generalValueBuffers = makePlanarChunkedAlpValueBuffers(
          scalarType,
          encodedValues,
          valueBits,
          false,
          generalCompression,
          compressionEncoders,
        );
        page = choosePlanarPage(page, makePage(generalValuePlane, generalValueBuffers));
      }
    }
  }

  return page;
}

function makeFlatColumnPages(
  field: LanceFieldDescriptor,
  values: readonly LancePrimitiveValue[],
  version: LanceFileVersion,
  compressionEncoders?: LanceCompressionEncoders,
): LanceColumnWriteInputShape {
  if (version.minor === 3) return makePlanarFlatColumnPages(field, values, compressionEncoders);
  if (values.length === 0) return { pages: [] };
  if (isNullType(field.logicalType)) {
    if (values.some((value) => value !== null)) {
      throw new LanceError('INVALID_ARGUMENT', 'Null fields can contain only null values');
    }
    return { pages: splitConstantPage(makeConstantPage(BigInt(values.length))) };
  }

  const nullCount = values.reduce<number>((count, value) => count + (value === null ? 1 : 0), 0);
  if (nullCount > 0) {
    if (!field.nullable) {
      throw new LanceError('INVALID_ARGUMENT', `Field ${field.id} is not nullable`);
    }
    if (nullCount === values.length) {
      return { pages: splitConstantPage(makeConstantPage(BigInt(values.length))) };
    }
  }

  const variable = isVariableWidthType(field.logicalType);
  const encoded = values.map((value) => value === null
    ? null
    : variable
      ? encodeVariableScalar(value, field.logicalType)
      : encodeScalar(value, field.logicalType));
  if (needsWideFixedBinaryFullZip(field.logicalType)) {
    return { pages: [makeFixedBinaryFullZipPage(encoded, primitiveByteWidth(field.logicalType))] };
  }
  if (variable) {
    const fsst = createFsstEncoder(encoded.filter((value): value is Uint8Array => value !== null));
    const useFullZip = encoded.some((value) => value !== null && value!.byteLength >= 256);
    let page: ReturnType<typeof makeConstantPage>;
    if (useFullZip) {
      const plain = makeVariableFullZipPage(encoded, field.logicalType);
      const compressed = fsst === undefined
        ? undefined
        : makeVariableFullZipPage(encoded, field.logicalType, undefined, undefined, fsst);
      page = compressed !== undefined &&
        encodedMiniBlockPageSize(compressed, values.length) < encodedMiniBlockPageSize(plain, values.length)
        ? compressed
        : plain;
    } else {
      const plain = encodeVariableMiniBlockPage(encoded, field.logicalType, version);
      const dictionary = encodeVariableDictionaryMiniBlockPage(
        encoded,
        field,
        version,
        compressionEncoders,
      );
      const compressed = fsst === undefined
        ? undefined
        : encodeVariableMiniBlockPage(encoded, field.logicalType, version, undefined, undefined, fsst);
      let selected = plain;
      for (const candidate of [dictionary, compressed]) {
        if (candidate !== undefined &&
          encodedMiniBlockPageSize(candidate, values.length) < encodedMiniBlockPageSize(selected, values.length)) {
          selected = candidate;
        }
      }
      page = {
        numRows: BigInt(values.length),
        priority: 0n,
        typeUrl: PAGE_LAYOUT_TYPE,
        encoding: selected.encoding,
        buffers: selected.buffers,
      };
    }
    return {
      pages: [page],
    };
  }
  const firstScalar = encoded[0];
  if (
    version.minor === 2 &&
    field.logicalType !== 'bool' &&
    planarByteStreamSplitMode(field) !== 'on' &&
    nullCount === 0 &&
    firstScalar !== null &&
    firstScalar !== undefined &&
    firstScalar.byteLength <= 32 &&
    encoded.every((value) => value !== null && bytesEqual(value, firstScalar))
  ) {
    return { pages: splitConstantPage(makeConstantPage(BigInt(values.length), firstScalar)) };
  }
  const page = version.major === 2 && version.minor >= 1
    ? encodeStableMiniBlockPage(encoded, field, version, undefined, undefined, compressionEncoders)
    : encodeMiniBlockPage(encoded, field.logicalType, version);
  return {
    pages: [{
      numRows: BigInt(values.length),
      priority: 0n,
      typeUrl: PAGE_LAYOUT_TYPE,
      encoding: page.encoding,
      buffers: page.buffers,
    }],
  };
}

interface LanceColumnWriteInputShape {
  readonly pages: ReturnType<typeof makeConstantPage>[];
  readonly buffers?: readonly Uint8Array[];
  readonly pagesFromBuffers?: (columnBuffers: readonly LanceBufferRange[]) => ReturnType<typeof makeConstantPage>[];
}

function makeStructLeafColumnPages(
  field: LanceFieldDescriptor,
  values: readonly LancePrimitiveColumnValue[],
  validityLayers: readonly (readonly (boolean | undefined)[])[],
  nullableLayers: readonly boolean[],
  version: LanceFileVersion,
  compressionEncoders?: LanceCompressionEncoders,
): LanceColumnWriteInputShape {
  if (validityLayers.length !== nullableLayers.length || validityLayers.length === 0 ||
      validityLayers.some((layer) => layer.length !== values.length)) {
    throw new LanceError('INTERNAL_ERROR', 'Struct validity layers do not match their child values');
  }
  if (values.length === 0) return { pages: [] };
  const fixedSizeList = fixedSizeListType(field.logicalType);
  const hasNullLayers = validityLayers.map((validities, index) => {
    const hasNull = validities.some((validity) => validity === false);
    if (hasNull && !nullableLayers[index]) {
      throw new LanceError(
        'INVALID_ARGUMENT',
        `Struct child ${field.id} has a null in a non-nullable path layer`,
      );
    }
    return hasNull;
  });
  const hasNullableStructAncestor = nullableLayers.slice(1).some(Boolean);
  const layers = hasNullLayers.map((hasNull) => hasNull ? 3 as const : 1 as const);
  const definitions = values.map((_, row) => {
    let definition = 0;
    for (let layer = 0; layer < layers.length; layer += 1) {
      if (layers[layer] === 3) definition += 1;
      if (validityLayers[layer]![row] === false) return definition;
    }
    return 0;
  });
  if (fixedSizeList !== undefined) {
    const shape = fixedSizeListShape(field.logicalType);
    if (version.minor === 3) {
      const leadingValidityLayers: boolean[][] = [];
      for (let layerIndex = validityLayers.length - 1; layerIndex >= 1; layerIndex -= 1) {
        leadingValidityLayers.push(validityLayers[layerIndex]!.map((validity) => validity !== false));
      }
      const rawPage = makePlanarSparseStructuredPage(
        values,
        [],
        field,
        leadingValidityLayers,
        [],
        compressionEncoders,
      );
      return {
        pages: [hasNullableStructAncestor || validityLayers.length > 2
          ? rawPage
          : makePlanarFixedSizeListPage(values, field, rawPage, compressionEncoders)],
      };
    }
    const fixedSizeListRows = values.map((value, row) => {
      if (value !== null || field.nullable ||
          !validityLayers.slice(1).some((layer) => layer[row] === false)) {
        return value;
      }
      return new Array<LancePrimitiveColumnValue>(shape.dimensions[0]!).fill(null);
    });
    return {
      pages: [makeFixedSizeListPage(
        fixedSizeListRows,
        field,
        shape.dimensions,
        shape.itemType,
        version,
        definitions,
        layers,
        compressionEncoders,
      )],
    };
  }
  if (version.minor === 3) {
    const sparseValidityLayers: boolean[][] = [];
    for (let layerIndex = validityLayers.length - 1; layerIndex >= 1; layerIndex -= 1) {
      sparseValidityLayers.push(validityLayers[layerIndex]!.map((validity) => validity !== false));
    }
    const leafValidity = validityLayers[0]!.map((validity) => validity !== false);
    if (isNullType(field.logicalType)) {
      const pages: ReturnType<typeof makeConstantPage>[] = [];
      for (let start = 0; start < values.length; start += DEFAULT_MAX_MATERIALIZED_PAGE_ROWS) {
        const end = Math.min(start + DEFAULT_MAX_MATERIALIZED_PAGE_ROWS, values.length);
        pages.push(makePlanarSparseStructuredPage(
          values.slice(start, end),
          [],
          field,
          sparseValidityLayers.map((layer) => layer.slice(start, end)),
          [leafValidity.slice(start, end)],
          compressionEncoders,
        ));
      }
      return { pages };
    }
    return {
      pages: [makePlanarSparseStructuredPage(
        values,
        [],
        field,
        sparseValidityLayers,
        [leafValidity],
        compressionEncoders,
      )],
    };
  }
  // A nullable leaf still needs its Struct layers when it contains nulls.
  // Upstream readers use the full path to interpret its definition levels.
  if (!hasNullableStructAncestor && !values.some((value) => value === null)) {
    return makeFlatColumnPages(
      field,
      values as readonly LancePrimitiveValue[],
      version,
      compressionEncoders,
    );
  }
  if (definitions.some((definition, row) => definition === 0 && values[row] === null)) {
    throw new LanceError('INTERNAL_ERROR', 'Struct child null values have no nullable definition layer');
  }
  if (isNullType(field.logicalType)) {
    if (values.some((value) => value !== null)) {
      throw new LanceError('INVALID_ARGUMENT', 'Null Struct children can contain only null values');
    }
    return {
      pages: makeConstantPagesWithDefinitionLevels(layers, definitions, version),
    };
  }
  const scalarValues = values as readonly LancePrimitiveValue[];
  const encoded = scalarValues.map((value) => value === null
    ? null
    : isVariableWidthType(field.logicalType)
      ? encodeVariableScalar(value, field.logicalType)
      : encodeScalar(value, field.logicalType));
  let page: ReturnType<typeof makeConstantPage>;
  if (needsWideFixedBinaryFullZip(field.logicalType)) {
    page = makeFixedBinaryFullZipPage(encoded, primitiveByteWidth(field.logicalType), definitions, layers);
  } else if (isVariableWidthType(field.logicalType) &&
      encoded.some((value) => value !== null && value!.byteLength >= 256)) {
    const plain = makeVariableFullZipPage(encoded, field.logicalType, definitions, layers);
    const fsst = createFsstEncoder(encoded.filter((value): value is Uint8Array => value !== null));
    const compressed = fsst === undefined
      ? undefined
      : makeVariableFullZipPage(encoded, field.logicalType, definitions, layers, fsst);
    page = compressed !== undefined &&
      encodedMiniBlockPageSize(compressed, values.length) < encodedMiniBlockPageSize(plain, values.length)
      ? compressed
      : plain;
  } else {
    let miniBlock = isVariableWidthType(field.logicalType)
      ? encodeVariableMiniBlockPage(encoded, field.logicalType, version, definitions, layers)
      : version.major === 2 && version.minor >= 1
        ? encodeStableMiniBlockPage(encoded, field, version, definitions, layers, compressionEncoders)
        : encodeMiniBlockPage(encoded, field.logicalType, version, definitions, layers);
    if (isVariableWidthType(field.logicalType)) {
      const fsst = createFsstEncoder(encoded.filter((value): value is Uint8Array => value !== null));
      if (fsst !== undefined) {
        const compressed = encodeVariableMiniBlockPage(
          encoded,
          field.logicalType,
          version,
          definitions,
          layers,
          fsst,
        );
        if (encodedMiniBlockPageSize(compressed, values.length) <
          encodedMiniBlockPageSize(miniBlock, values.length)) {
          miniBlock = compressed;
        }
      }
    }
    page = {
      numRows: BigInt(values.length),
      priority: 0n,
      typeUrl: PAGE_LAYOUT_TYPE,
      encoding: miniBlock.encoding,
      buffers: miniBlock.buffers,
    };
  }
  return { pages: [page] };
}

function preparePrimitiveLanceFileInput(input: WritePrimitiveLanceFileInput): WriteLanceFileInput {
  const version = input.version ?? { major: 2, minor: 2 };
  validateVersion(version);
  const roots = assertSchema(input.schema, version, input.compressionEncoders);
  if (input.columns.length !== roots.length) {
    throw new LanceError('INVALID_ARGUMENT', 'Primitive writer requires one column for each top-level field');
  }
  const columnsById = new Map<number, LancePrimitiveColumnInput>();
  for (const column of input.columns) {
    if (columnsById.has(column.fieldId)) {
      throw new LanceError('INVALID_ARGUMENT', `Duplicate primitive column for field ${column.fieldId}`);
    }
    columnsById.set(column.fieldId, column);
  }

  const rowCount = input.columns[0]?.values.length ?? 0;
  for (const root of roots) {
    const column = columnsById.get(root.field.id);
    if (column === undefined) {
      throw new LanceError('INVALID_ARGUMENT', `Missing primitive column for field ${root.field.id}`);
    }
    if (column.values.length !== rowCount) {
      throw new LanceError('INVALID_ARGUMENT', `Field ${root.field.id} has a different row count`);
    }
  }

  const columnsByLeafId = new Map<number, LanceColumnWriteInputShape>();
  const schemaFieldsById = new Map(input.schema.fields.map((field) => [field.id, field]));
  const planarMapLeaves = version.minor === 3
    ? primitivePhysicalColumnFields(input.schema).map((field) => ({
      field,
      containers: fieldContainers(field, schemaFieldsById),
    }))
    : [];
  for (const root of roots) {
    const inputColumn = columnsById.get(root.field.id)!;
    for (const blob of root.nestedBlobs ?? []) {
      const inlinePayloads = inputColumn.inlineBlobPayloadsByFieldPath?.get(
        fieldPathKey(blob.field, input.schema.fields),
      );
      const makePages = (inlineOffset?: bigint) => inputColumn.values.map((rootValue) => version.minor === 3
        ? makePlanarSparseStructuredPage(
          [rootValue],
          [],
          blob.field,
          [],
          [],
          input.compressionEncoders,
          blob.containers,
          input.schema.fields,
          inlineOffset,
        )
        : makeNestedBlobFullZipPage(rootValue, blob, input.schema.fields, inlineOffset));
      columnsByLeafId.set(blob.field.id, inlinePayloads === undefined
        ? { pages: makePages() }
        : {
          pages: [],
          buffers: [inlinePayloads],
          pagesFromBuffers: (columnBuffers) => {
            const range = columnBuffers[0];
            if (range === undefined) {
              throw new LanceError('INTERNAL_ERROR', 'Inline Blob payload buffer has no file range');
            }
            return makePages(range.offset);
          },
        });
    }
    for (const path of root.nestedPrimitives ?? []) {
      const sparsePages = inputColumn.values.map((rootValue) => version.minor === 3
        ? makePlanarSparseStructuredPage(
          [rootValue],
          [],
          path.field,
          [],
          [],
          input.compressionEncoders,
          path.containers,
        )
        : makeNestedPrimitiveFullZipPage(rootValue, path, version, input.compressionEncoders));
      let pages = sparsePages;
      if (version.minor === 3) {
        const densePage = makePlanarDenseNestedPage(
          inputColumn.values,
          path.containers,
          path.field,
          input.compressionEncoders,
        );
        const sparseSize = sparsePages.reduce(
          (total, page) => total + serializedPlanarPageSize(page),
          0n,
        );
        if (densePage !== undefined && serializedPlanarPageSize(densePage) < sparseSize) {
          pages = [densePage];
        }
      }
      columnsByLeafId.set(path.field.id, { pages });
    }
  }
  for (const root of roots) {
    const inputColumn = columnsById.get(root.field.id)!;
    if (version.minor === 3 && (root.mapFields !== undefined || root.listMapFields !== undefined)) {
      for (const { field, containers } of planarMapLeaves) {
        if (containers[0]?.id !== root.field.id) continue;
        const inlinePayloads = isBlobDescriptorField(field)
          ? inputColumn.inlineBlobPayloadsByFieldPath?.get(fieldPathKey(field, input.schema.fields))
          : undefined;
        const makePages = (inlineOffset?: bigint) => inputColumn.values.map((value) =>
          makePlanarSparseStructuredPage(
            [value],
            [],
            field,
            [],
            [],
            input.compressionEncoders,
            containers,
            input.schema.fields,
            inlineOffset,
          ));
        columnsByLeafId.set(field.id, inlinePayloads === undefined
          ? { pages: makePages() }
          : {
            pages: [],
            buffers: [inlinePayloads],
            pagesFromBuffers: (buffers) => {
              const range = buffers[0];
              if (range === undefined) {
                throw new LanceError('INTERNAL_ERROR', 'Inline Blob payload buffer has no file range');
              }
              return makePages(range.offset);
            },
          });
      }
      continue;
    }
    if (root.listMapFields !== undefined) {
      const { mapField, entries, key, value, valueListFields, valueBlob, valueListBlob, valueLeaf, valueStructLeaves } = root.listMapFields;
      if (root.listMapFields.recursiveMap !== undefined) {
        for (const path of recursiveMapLeafPaths(root.listMapFields.recursiveMap)) {
          const repeatedPath = [...root.listFields!, ...path.repeatedFields];
          if (path.interleavedContainers !== undefined) {
            const containers = [...root.listFields!, ...path.interleavedContainers];
            const sparsePages = inputColumn.values.map((row) => makeNestedPrimitiveFullZipPage(
              row,
              { field: path.field, containers },
              version,
              input.compressionEncoders,
            ));
            columnsByLeafId.set(path.field.id, { pages: sparsePages });
            continue;
          }
          const projectedRows = inputColumn.values.map((row) => projectListRecursiveMapLeaf(
            row,
            root.listFields!,
            root.listMapFields!.recursiveMap!,
            path.field,
          ));
          if (isBlobDescriptorField(path.field)) {
            const inlinePayloads = inputColumn.inlineBlobPayloadsByFieldPath?.get(
              fieldPathKey(path.field, input.schema.fields),
            );
            const makeBlobPages = (offset?: bigint) => projectedRows.map((projected) => {
              const rebased = offset === undefined
                ? projected
                : rebaseInlineBlobListValue(projected, repeatedPath, offset);
              return makeListBlobFullZipPage(rebased, repeatedPath, path.field, input.schema.fields);
            });
            if (inlinePayloads === undefined) {
              columnsByLeafId.set(path.field.id, { pages: makeBlobPages() });
            } else {
              columnsByLeafId.set(path.field.id, {
                pages: [],
                buffers: [inlinePayloads],
                pagesFromBuffers: (buffers) => {
                  const range = buffers[0];
                  if (range === undefined) {
                    throw new LanceError('INTERNAL_ERROR', 'Inline Blob payload buffer has no file range');
                  }
                  return makeBlobPages(range.offset);
                },
              });
            }
            continue;
          }
          if (path.structFields.length > 0) {
            columnsByLeafId.set(path.field.id, {
              pages: projectedRows.map((projected) => makeRecursiveMapStructLeafPage(
                projected,
                repeatedPath,
                path,
                version,
              )),
            });
            continue;
          }
          const pages = projectedRows.map((projected) => makeListMiniBlockPage(
            projected,
            repeatedPath,
            path.field,
            version,
            { mapEntriesStruct: true },
          ));
          columnsByLeafId.set(path.field.id, { pages });
        }
        continue;
      }
      const keyPath = [...root.listFields!, mapField];
      const projectedKeyRows = inputColumn.values.map((row) => projectListMapLeaf(
        row,
        root.listFields!,
        mapField,
        entries,
        key,
        value,
        valueListFields,
        valueLeaf,
        key,
      ));
      const keyPages = projectedKeyRows.map((projected) => makeListMiniBlockPage(
        projected,
        keyPath,
        key,
        version,
        { mapEntriesStruct: true },
      ));
      columnsByLeafId.set(key.id, { pages: keyPages });

      if (valueBlob !== undefined) {
        const repeatedPath = [...root.listFields!, mapField];
        const inlinePayloads = inputColumn.inlineBlobPayloadsByFieldPath?.get(
          fieldPathKey(valueBlob, input.schema.fields),
        );
        const makePages = (offset?: bigint) => inputColumn.values.map((row) => {
          const projected = projectListMapBlobValue(
            row,
            root.listFields!,
            mapField,
            key,
            valueBlob,
          );
          const rebased = offset === undefined
            ? projected
            : rebaseInlineBlobListValue(projected, repeatedPath, offset);
          return makeListBlobFullZipPage(rebased, repeatedPath, valueBlob, input.schema.fields);
        });
        if (inlinePayloads === undefined) {
          columnsByLeafId.set(valueBlob.id, { pages: makePages() });
        } else {
          columnsByLeafId.set(valueBlob.id, {
            pages: [],
            buffers: [inlinePayloads],
            pagesFromBuffers: (buffers) => {
              const range = buffers[0];
              if (range === undefined) {
                throw new LanceError('INTERNAL_ERROR', 'Inline Blob payload buffer has no file range');
              }
              return makePages(range.offset);
            },
          });
        }
      } else if (valueListBlob !== undefined) {
        const repeatedPath = [...root.listFields!, mapField, ...valueListFields];
        const inlinePayloads = inputColumn.inlineBlobPayloadsByFieldPath?.get(
          fieldPathKey(valueListBlob, input.schema.fields),
        );
        const makePages = (offset?: bigint) => inputColumn.values.map((row) => {
          const projected = projectListMapListBlobValue(
            row,
            root.listFields!,
            mapField,
            key,
            value,
            valueListFields,
            valueListBlob,
          );
          const rebased = offset === undefined
            ? projected
            : rebaseInlineBlobListValue(projected, repeatedPath, offset);
          return makeListBlobFullZipPage(rebased, repeatedPath, valueListBlob, input.schema.fields);
        });
        if (inlinePayloads === undefined) {
          columnsByLeafId.set(valueListBlob.id, { pages: makePages() });
        } else {
          columnsByLeafId.set(valueListBlob.id, {
            pages: [],
            buffers: [inlinePayloads],
            pagesFromBuffers: (buffers) => {
              const range = buffers[0];
              if (range === undefined) {
                throw new LanceError('INTERNAL_ERROR', 'Inline Blob payload buffer has no file range');
              }
              return makePages(range.offset);
            },
          });
        }
      } else if (valueStructLeaves !== undefined) {
        const repeatedPath = [...root.listFields!, mapField, ...valueListFields];
        for (const path of valueStructLeaves) {
          const pages = inputColumn.values.map((row) => {
            const mapValues = projectListMapValues(
              row,
              root.listFields!,
              mapField,
              key,
              value,
            );
            const extracted = extractListStructLeaf(
              mapValues,
              repeatedPath,
              path.ancestors,
              path.field,
            );
            return makeListMiniBlockPage(
              extracted.value,
              repeatedPath,
              path.field,
              version,
              {
                mapEntriesStruct: true,
                structFields: path.ancestors,
                structValidityLayers: extracted.validityLayers,
              },
            );
          });
          columnsByLeafId.set(path.field.id, { pages });
        }
      } else {
        const leaf = valueLeaf!;
        const repeatedPath = [...root.listFields!, mapField, ...valueListFields];
        const projectedRows = inputColumn.values.map((row) => projectListMapLeaf(
          row,
          root.listFields!,
          mapField,
          entries,
          key,
          value,
          valueListFields,
          valueLeaf,
          leaf,
        ));
        const pages = projectedRows.map((projected) => makeListMiniBlockPage(
          projected,
          repeatedPath,
          leaf,
          version,
          { mapEntriesStruct: true },
        ));
        columnsByLeafId.set(leaf.id, { pages });
      }
      continue;
    }
    if (root.listStructLeaves !== undefined || (root.listFields !== undefined &&
        (root.nestedBlobs !== undefined || root.nestedPrimitives !== undefined))) {
      for (const path of root.listStructLeaves ?? []) {
        const containers = [...path.listFields, ...path.structFields.slice().reverse()];
        if (version.minor < 3) {
          const extracted = inputColumn.values.map((value) =>
            extractListStructLeaf(value, path.listFields, path.structFields, path.field));
          const pages = makeListMiniBlockPages(extracted.map((item) => item.value), path.listFields, path.field, version, {
            structFields: path.structFields,
            structValidityLayersByRow: extracted.map((item) => item.validityLayers),
          });
          columnsByLeafId.set(path.field.id, { pages });
          continue;
        }
        const sparsePages = inputColumn.values.map((value) => {
          if (version.minor === 3) {
            return makePlanarSparseStructuredPage(
              [value],
              [],
              path.field,
              [],
              [],
              input.compressionEncoders,
              containers,
            );
          }
          const extracted = extractListStructLeaf(value, path.listFields, path.structFields, path.field);
          return makeListMiniBlockPage(
            extracted.value,
            path.listFields,
            path.field,
            version,
            {
              structFields: path.structFields,
              structValidityLayers: extracted.validityLayers,
            },
          );
        });
        let pages = sparsePages;
        if (version.minor === 3) {
          const densePage = makePlanarDenseNestedPage(
            inputColumn.values,
            containers,
            path.field,
            input.compressionEncoders,
          );
          const sparseSize = sparsePages.reduce(
            (total, page) => total + serializedPlanarPageSize(page),
            0n,
          );
          if (densePage !== undefined && serializedPlanarPageSize(densePage) < sparseSize) {
            pages = [densePage];
          }
        }
        columnsByLeafId.set(path.field.id, { pages });
      }
      for (const blob of root.listBlobs ?? []) {
        const inlinePayloads = inputColumn.inlineBlobPayloadsByFieldPath?.get(
          fieldPathKey(blob.field, input.schema.fields),
        );
        columnsByLeafId.set(blob.field.id, makeListBlobColumnPages(
          inputColumn.values,
          blob,
          input.schema.fields,
          version,
          input.compressionEncoders,
          inlinePayloads,
        ));
      }
      continue;
    }
    if (root.mapFields !== undefined) {
      if (root.mapFields.recursiveMap !== undefined) {
        for (const path of recursiveMapLeafPaths(root.mapFields.recursiveMap)) {
          const repeatedPath = [...path.repeatedFields];
          if (path.interleavedContainers !== undefined) {
            const containers = path.interleavedContainers;
            const sparsePages = inputColumn.values.map((row) => makeNestedPrimitiveFullZipPage(row, {
              field: path.field,
              containers,
            }, version, input.compressionEncoders));
            columnsByLeafId.set(path.field.id, { pages: sparsePages });
            continue;
          }
          const projectedRows = inputColumn.values.map((row) =>
            projectRecursiveMapLeaf(root.mapFields!.recursiveMap!, row, path.field));
          if (isBlobDescriptorField(path.field)) {
            const inlinePayloads = inputColumn.inlineBlobPayloadsByFieldPath?.get(
              fieldPathKey(path.field, input.schema.fields),
            );
            const makeBlobPages = (offset?: bigint) => projectedRows.map((projected) => {
              const rebased = offset === undefined
                ? projected
                : rebaseInlineBlobListValue(projected, repeatedPath, offset);
              return makeListBlobFullZipPage(rebased, repeatedPath, path.field, input.schema.fields);
            });
            if (inlinePayloads === undefined) {
              columnsByLeafId.set(path.field.id, { pages: makeBlobPages() });
            } else {
              columnsByLeafId.set(path.field.id, {
                pages: [],
                buffers: [inlinePayloads],
                pagesFromBuffers: (buffers) => {
                  const range = buffers[0];
                  if (range === undefined) {
                    throw new LanceError('INTERNAL_ERROR', 'Inline Blob payload buffer has no file range');
                  }
                  return makeBlobPages(range.offset);
                },
              });
            }
            continue;
          }
          if (path.structFields.length > 0) {
            columnsByLeafId.set(path.field.id, {
              pages: projectedRows.map((projected) => makeRecursiveMapStructLeafPage(
                projected,
                repeatedPath,
                path,
                version,
              )),
            });
            continue;
          }
          const pages = projectedRows.map((projected) => makeListMiniBlockPage(
            projected,
            repeatedPath,
            path.field,
            version,
            { mapEntriesStruct: true },
          ));
          columnsByLeafId.set(path.field.id, { pages });
        }
        continue;
      }
      const keyRows: LancePrimitiveColumnValue[] = [];
      const valueRows: LancePrimitiveColumnValue[] = [];
      const structValueRows = new Map((root.mapFields.valueStructLeaves ?? []).map(({ field }) => [
        field.id,
        [] as LancePrimitiveColumnValue[],
      ]));
      const structValidityRows = new Map<number, Array<readonly (readonly (boolean | undefined)[])[]>>(
        (root.mapFields.valueStructLeaves ?? []).map(({ field }) => [
          field.id,
          [] as Array<readonly (readonly (boolean | undefined)[])[]>,
        ]),
      );
      const listStructValueRows = new Map<number, LancePrimitiveColumnValue[]>((root.mapFields.valueListStructLeaves ?? []).map(({ field }) => [
        field.id,
        [],
      ]));
      const listStructValidityRows = new Map<number, Array<readonly (readonly (boolean | undefined)[])[]>>(
        (root.mapFields.valueListStructLeaves ?? []).map(({ field }) => [
          field.id,
          [] as Array<readonly (readonly (boolean | undefined)[])[]>,
        ]),
      );
      for (const mapValue of inputColumn.values) {
        if (mapValue === null) {
          if (!root.field.nullable) {
            throw new LanceError('INVALID_ARGUMENT', `Map field ${root.field.id} is not nullable`);
          }
          keyRows.push(null);
          valueRows.push(null);
          for (const path of root.mapFields.valueStructLeaves ?? []) {
            structValueRows.get(path.field.id)!.push(null);
            structValidityRows.get(path.field.id)!.push(
              Array.from({ length: path.ancestors.length + 1 }, () => [] as (boolean | undefined)[]),
            );
          }
          for (const path of root.mapFields.valueListStructLeaves ?? []) {
            listStructValueRows.get(path.field.id)!.push(null);
            listStructValidityRows.get(path.field.id)!.push(
              Array.from({ length: path.structFields.length + 1 }, () => [] as (boolean | undefined)[]),
            );
          }
          continue;
        }
        if (!Array.isArray(mapValue)) {
          throw new LanceError('INVALID_ARGUMENT', `Map field ${root.field.id} values must be entry arrays or null`);
        }
        const keys: LancePrimitiveValue[] = [];
        const values: LancePrimitiveColumnValue[] = [];
        const structValues = new Map((root.mapFields.valueStructLeaves ?? []).map(({ field }) => [
          field.id,
          [] as LancePrimitiveColumnValue[],
        ]));
        const structValidities = new Map((root.mapFields.valueStructLeaves ?? []).map(({ field, ancestors }) => [
          field.id,
          Array.from({ length: ancestors.length + 1 }, () => [] as (boolean | undefined)[]),
        ]));
        const listStructValues = new Map((root.mapFields.valueListStructLeaves ?? []).map(({ field }) => [
          field.id,
          [] as LancePrimitiveColumnValue[],
        ]));
        const listStructValidities = new Map((root.mapFields.valueListStructLeaves ?? []).map(({ field, structFields }) => [
          field.id,
          Array.from({ length: structFields.length + 1 }, () => [] as (boolean | undefined)[]),
        ]));
        for (const entry of mapValue) {
          let keyValue: unknown;
          let childValue: unknown;
          if (Array.isArray(entry)) {
            if (entry.length !== 2) {
              throw new LanceError('INVALID_ARGUMENT', `Map field ${root.field.id} entries must contain key and value`);
            }
            [keyValue, childValue] = entry;
          } else if (isStructRecord(entry)) {
            if (!Object.prototype.hasOwnProperty.call(entry, root.mapFields.key.name) ||
                !Object.prototype.hasOwnProperty.call(entry, root.mapFields.value.name)) {
              throw new LanceError('INVALID_ARGUMENT', `Map field ${root.field.id} entry is missing key or value`);
            }
            keyValue = entry[root.mapFields.key.name];
            childValue = entry[root.mapFields.value.name];
          } else {
            throw new LanceError('INVALID_ARGUMENT', `Map field ${root.field.id} entries must be key/value pairs`);
          }
          if (keyValue === null || (keyValue !== null && typeof keyValue !== 'string' &&
              typeof keyValue !== 'number' && typeof keyValue !== 'bigint' &&
              typeof keyValue !== 'boolean' && !(keyValue instanceof Uint8Array))) {
            throw new LanceError('INVALID_ARGUMENT', `Map field ${root.field.id} keys must be non-null primitive values`);
          }
          if (root.mapFields.valueBlob !== undefined) {
            if (childValue !== null && !isStructRecord(childValue)) {
              throw new LanceError('INVALID_ARGUMENT', `Map Blob value ${root.mapFields.valueBlob.id} must be a descriptor or null`);
            }
            if (childValue === null && !root.mapFields.valueBlob.nullable) {
              throw new LanceError('INVALID_ARGUMENT', `Map Blob value ${root.mapFields.valueBlob.id} is not nullable`);
            }
          } else if (root.mapFields.valueStructLeaves !== undefined) {
            if (childValue !== null && !isStructRecord(childValue)) {
              throw new LanceError('INVALID_ARGUMENT', `Map value field ${root.mapFields.value.id} values must be Struct records or null`);
            }
            if (childValue === null && !root.mapFields.value.nullable) {
              throw new LanceError('INVALID_ARGUMENT', `Map value field ${root.mapFields.value.id} is not nullable`);
            }
            for (const path of root.mapFields.valueStructLeaves) {
              const layerValidities = new Array<boolean | undefined>(path.ancestors.length + 1);
              const outerToInner = [...path.ancestors].reverse();
              let current: Readonly<Record<string, unknown>> | undefined =
                childValue === null ? undefined : childValue;
              const rootLayer = path.ancestors.findIndex((ancestor) => ancestor.id === root.mapFields!.value.id);
              if (rootLayer < 0) {
                throw new LanceError('INTERNAL_ERROR', 'Map Struct path is missing its value field');
              }
              layerValidities[rootLayer + 1] = childValue === null ? false : true;

              for (const ancestor of outerToInner.slice(1)) {
                if (current === undefined) continue;
                if (!Object.prototype.hasOwnProperty.call(current, ancestor.name)) {
                  throw new LanceError('INVALID_ARGUMENT', `Map Struct field ${ancestor.parentId} is missing child ${ancestor.name}`);
                }
                const nestedValue = current[ancestor.name];
                const layerIndex = path.ancestors.findIndex((candidate) => candidate.id === ancestor.id) + 1;
                if (nestedValue === null) {
                  if (!ancestor.nullable) {
                    throw new LanceError('INVALID_ARGUMENT', `Map Struct field ${ancestor.id} is not nullable`);
                  }
                  layerValidities[layerIndex] = false;
                  current = undefined;
                } else if (!isStructRecord(nestedValue)) {
                  throw new LanceError('INVALID_ARGUMENT', `Map Struct field ${ancestor.id} values must be records or null`);
                } else {
                  layerValidities[layerIndex] = true;
                  current = nestedValue;
                }
              }

              let childLeafValue: LancePrimitiveColumnValue = null;
              if (current !== undefined) {
                if (!Object.prototype.hasOwnProperty.call(current, path.field.name)) {
                  throw new LanceError('INVALID_ARGUMENT', `Map Struct field ${path.field.parentId} is missing child ${path.field.name}`);
                }
                const leafValue = current[path.field.name];
                if (fixedSizeListType(path.field.logicalType) !== undefined) {
                  childLeafValue = projectFixedSizeListMapValue(leafValue, path.field);
                } else {
                  if (leafValue !== null && typeof leafValue !== 'string' && typeof leafValue !== 'number' &&
                      typeof leafValue !== 'bigint' && typeof leafValue !== 'boolean' &&
                      !(leafValue instanceof Uint8Array)) {
                    throw new LanceError('INVALID_ARGUMENT', `Map Struct child ${path.field.id} must contain primitive values`);
                  }
                  if (leafValue === null && !path.field.nullable) {
                    throw new LanceError('INVALID_ARGUMENT', `Map Struct child ${path.field.id} is not nullable`);
                  }
                  childLeafValue = leafValue as LancePrimitiveValue;
                }
                layerValidities[0] = childLeafValue === null ? false : true;
              }
              structValues.get(path.field.id)!.push(childLeafValue);
              for (let layer = 0; layer < layerValidities.length; layer += 1) {
                structValidities.get(path.field.id)![layer]!.push(layerValidities[layer]);
              }
            }
          } else if (root.mapFields.valueListStructLeaves !== undefined) {
            for (const path of root.mapFields.valueListStructLeaves) {
              const extracted = extractListStructLeaf(
                childValue as LancePrimitiveColumnValue,
                path.listFields,
                path.structFields,
                path.field,
              );
              listStructValues.get(path.field.id)!.push(extracted.value);
              for (let layer = 0; layer < extracted.validityLayers.length; layer += 1) {
                appendValues(listStructValidities.get(path.field.id)![layer]!, extracted.validityLayers[layer]!);
              }
            }
          } else if (root.mapFields.valueListFields === undefined) {
            if (fixedSizeListType(root.mapFields.value.logicalType) !== undefined) {
              if (childValue !== null && !Array.isArray(childValue)) {
                throw new LanceError('INVALID_ARGUMENT', `Map value field ${root.mapFields.value.id} must contain FixedSizeList values or null`);
              }
            } else if (childValue !== null && typeof childValue !== 'string' && typeof childValue !== 'number' &&
                typeof childValue !== 'bigint' && typeof childValue !== 'boolean' &&
                !(childValue instanceof Uint8Array)) {
              throw new LanceError('INVALID_ARGUMENT', `Map field ${root.field.id} values must be primitive values or null`);
            }
            if (childValue === null && !root.mapFields.value.nullable) {
              throw new LanceError('INVALID_ARGUMENT', `Map value field ${root.mapFields.value.id} is not nullable`);
            }
          } else if (childValue !== null && !Array.isArray(childValue)) {
            throw new LanceError('INVALID_ARGUMENT', `Map field ${root.field.id} list values must be arrays or null`);
          }
          keys.push(keyValue as LancePrimitiveValue);
          if (root.mapFields.valueStructLeaves === undefined && root.mapFields.valueListStructLeaves === undefined) {
            values.push(childValue as LancePrimitiveColumnValue);
          }
        }
        keyRows.push(keys);
        valueRows.push(values);
        for (const path of root.mapFields.valueStructLeaves ?? []) {
          structValueRows.get(path.field.id)!.push(structValues.get(path.field.id)!);
          structValidityRows.get(path.field.id)!.push(structValidities.get(path.field.id)!);
        }
        for (const path of root.mapFields.valueListStructLeaves ?? []) {
          listStructValueRows.get(path.field.id)!.push(listStructValues.get(path.field.id)!);
          listStructValidityRows.get(path.field.id)!.push(listStructValidities.get(path.field.id)!);
        }
      }
      const keyPages = makeListMiniBlockPages(keyRows, [root.field], root.mapFields.key, version,
        { mapEntriesStruct: true });
      columnsByLeafId.set(root.mapFields.key.id, { pages: keyPages });
      if (root.mapFields.valueBlob !== undefined) {
        const blobField = root.mapFields.valueBlob;
        const inlinePayloads = inputColumn.inlineBlobPayloadsByFieldPath?.get(
          fieldPathKey(blobField, input.schema.fields),
        );
        const makePages = (offset?: bigint) => valueRows.map((row) => {
          const projected = offset === undefined
            ? row
            : rebaseInlineBlobListValue(row, [root.field], offset);
          return makeListBlobFullZipPage(projected, [root.field], blobField, input.schema.fields);
        });
        columnsByLeafId.set(blobField.id, inlinePayloads === undefined
          ? { pages: makePages() }
          : {
            pages: [],
            buffers: [inlinePayloads],
            pagesFromBuffers: (buffers) => {
              const range = buffers[0];
              if (range === undefined) {
                throw new LanceError('INTERNAL_ERROR', 'Inline Blob payload buffer has no file range');
              }
              return makePages(range.offset);
            },
          });
      } else if (root.mapFields.valueListBlob !== undefined) {
        const blobField = root.mapFields.valueListBlob;
        const repeatedPath = [root.field, ...(root.mapFields.valueListFields ?? [])];
        const inlinePayloads = inputColumn.inlineBlobPayloadsByFieldPath?.get(
          fieldPathKey(blobField, input.schema.fields),
        );
        const makePages = (offset?: bigint) => valueRows.map((row) => {
          const projected = offset === undefined
            ? row
            : rebaseInlineBlobListValue(row, repeatedPath, offset);
          return makeListBlobFullZipPage(projected, repeatedPath, blobField, input.schema.fields);
        });
        columnsByLeafId.set(blobField.id, inlinePayloads === undefined
          ? { pages: makePages() }
          : {
            pages: [],
            buffers: [inlinePayloads],
            pagesFromBuffers: (buffers) => {
              const range = buffers[0];
              if (range === undefined) {
                throw new LanceError('INTERNAL_ERROR', 'Inline Blob payload buffer has no file range');
              }
              return makePages(range.offset);
            },
          });
      } else if (root.mapFields.valueStructLeaves !== undefined) {
        for (const path of root.mapFields.valueStructLeaves) {
          const valuesByRow = structValueRows.get(path.field.id)!;
          const validityByRow = structValidityRows.get(path.field.id)!;
          const pages = makeListMiniBlockPages(valuesByRow, [root.field], path.field, version, {
            mapEntriesStruct: true, structFields: path.ancestors, structValidityLayersByRow: validityByRow,
          });
          columnsByLeafId.set(path.field.id, { pages });
        }
      } else if (root.mapFields.valueListStructLeaves !== undefined) {
        for (const path of root.mapFields.valueListStructLeaves) {
          const valuesByRow = listStructValueRows.get(path.field.id)!;
          const validityByRow = listStructValidityRows.get(path.field.id)!;
          const pages = makeListMiniBlockPages(valuesByRow, [root.field, ...path.listFields], path.field, version, {
            mapEntriesStruct: true, structFields: path.structFields, structValidityLayersByRow: validityByRow,
          });
          columnsByLeafId.set(path.field.id, { pages });
        }
      } else {
        const valueLeaf = root.mapFields.valueLeaf!;
        const repeatedPath = [root.field, ...(root.mapFields.valueListFields ?? [])];
        const pages = makeListMiniBlockPages(valueRows, repeatedPath, valueLeaf, version, { mapEntriesStruct: true });
        columnsByLeafId.set(valueLeaf.id, { pages });
      }
      for (const path of root.mapFields.valueStructNestedPrimitives ?? []) {
        const pages = inputColumn.values.map((row) => makeNestedPrimitiveFullZipPage(row, path, version, input.compressionEncoders));
        columnsByLeafId.set(path.field.id, { pages });
      }
      continue;
    }
    if (root.packedStructFields !== undefined) {
      const makePackedStructPage = (rows: readonly LancePrimitiveColumnValue[]) => {
        if (version.minor === 3) {
          return makePlanarPackedStructPage(root.field, input.schema.fields, rows, input.compressionEncoders);
        }
        if (version.minor === 1) {
          return makePackedStructMiniBlockPage(root.field, input.schema.fields, rows, version);
        }
        return makeFullZipPackedStructPage(
          root.field,
          input.schema.fields,
          rows,
          {},
          input.compressionEncoders,
        );
      };
      if (isBlobDescriptorField(root.field)) {
        if (inputColumn.inlineBlobPayloads === undefined) {
          columnsByLeafId.set(root.field.id, makePackedStructPage(inputColumn.values));
        } else {
          columnsByLeafId.set(root.field.id, {
            pages: [],
            buffers: [inputColumn.inlineBlobPayloads],
            pagesFromBuffers: (columnBuffers) => {
              const range = columnBuffers[0];
              if (range === undefined) {
                throw new LanceError('INTERNAL_ERROR', 'Inline Blob payload buffer has no file range');
              }
              const rows = inputColumn.values.map((row) => {
                if (row === null) return null;
                if (!isStructRecord(row)) {
                  throw new LanceError('INVALID_ARGUMENT', `Blob descriptor field ${root.field.id} values must be records or null`);
                }
                const kind = integerValue(row.kind as LancePrimitiveValue, 'Blob descriptor kind');
                if (kind !== 0n) return row;
                const relativePosition = integerValue(row.position as LancePrimitiveValue, 'Inline Blob position');
                return { ...row, position: relativePosition + range.offset };
              });
              return makePackedStructPage(rows).pages;
            },
          });
        }
        continue;
      }
      columnsByLeafId.set(root.field.id, makePackedStructPage(inputColumn.values));
      continue;
    }
    if (root.structLeaves !== undefined) {
      const valuesByLeaf = new Map(root.structLeaves.map(({ field }) => [field.id, [] as LancePrimitiveColumnValue[]]));
      const validityByLeaf = new Map(root.structLeaves.map(({ field, ancestors }) => [
        field.id,
        Array.from({ length: ancestors.length + 1 }, () => [] as (boolean | undefined)[]),
      ]));
      for (const rootValue of inputColumn.values) {
        if (rootValue !== null && !isStructRecord(rootValue)) {
          throw new LanceError('INVALID_ARGUMENT', `Struct field ${root.field.id} values must be objects or null`);
        }
        if (rootValue === null && !root.field.nullable) {
          throw new LanceError('INVALID_ARGUMENT', `Struct field ${root.field.id} is not nullable`);
        }
        for (const path of root.structLeaves) {
          const layerValidities = new Array<boolean | undefined>(path.ancestors.length + 1);
          const outerToInner = [...path.ancestors].reverse();
          let current: Readonly<Record<string, unknown>> | undefined =
            rootValue === null ? undefined : rootValue;
          if (rootValue === null) {
            const rootLayer = path.ancestors.findIndex((ancestor) => ancestor.id === root.field.id);
            layerValidities[rootLayer + 1] = false;
          } else {
            layerValidities[path.ancestors.findIndex((ancestor) => ancestor.id === root.field.id) + 1] = true;
          }

          for (const ancestor of outerToInner.slice(1)) {
            if (current === undefined) continue;
            if (!Object.prototype.hasOwnProperty.call(current, ancestor.name)) {
              throw new LanceError('INVALID_ARGUMENT', `Struct field ${ancestor.parentId} is missing child ${ancestor.name}`);
            }
            const nestedValue = current[ancestor.name];
            const layerIndex = path.ancestors.findIndex((candidate) => candidate.id === ancestor.id) + 1;
            if (nestedValue === null) {
              if (!ancestor.nullable) {
                throw new LanceError('INVALID_ARGUMENT', `Struct field ${ancestor.id} is not nullable`);
              }
              layerValidities[layerIndex] = false;
              current = undefined;
            } else if (!isStructRecord(nestedValue)) {
              throw new LanceError('INVALID_ARGUMENT', `Struct field ${ancestor.id} values must be objects or null`);
            } else {
              layerValidities[layerIndex] = true;
              current = nestedValue;
            }
          }

          let childValue: LancePrimitiveColumnValue = null;
          if (current !== undefined) {
            if (!Object.prototype.hasOwnProperty.call(current, path.field.name)) {
              throw new LanceError('INVALID_ARGUMENT', `Struct field ${path.field.parentId} is missing child ${path.field.name}`);
            }
            const value = current[path.field.name];
            if (fixedSizeListType(path.field.logicalType) !== undefined) {
              if (value !== null && !Array.isArray(value)) {
                throw new LanceError('INVALID_ARGUMENT', `Struct child ${path.field.id} must contain FixedSizeList values`);
              }
              childValue = value as LancePrimitiveColumnValue;
            } else if (value !== null && typeof value !== 'string' && typeof value !== 'number' &&
                typeof value !== 'bigint' && typeof value !== 'boolean' &&
                !(value instanceof Uint8Array)) {
              throw new LanceError('INVALID_ARGUMENT', `Struct child ${path.field.id} must contain primitive values`);
            } else {
              childValue = value as LancePrimitiveValue;
            }
            layerValidities[0] = childValue === null ? false : true;
          }
          valuesByLeaf.get(path.field.id)!.push(childValue);
          for (let layer = 0; layer < layerValidities.length; layer += 1) {
            validityByLeaf.get(path.field.id)![layer]!.push(layerValidities[layer]);
          }
        }
      }
      for (const path of root.structLeaves) {
        columnsByLeafId.set(path.field.id, makeStructLeafColumnPages(
          path.field,
          valuesByLeaf.get(path.field.id)!,
          validityByLeaf.get(path.field.id)!,
          [path.field.nullable, ...path.ancestors.map((ancestor) => ancestor.nullable)],
          version,
          input.compressionEncoders,
        ));
      }
      for (const path of root.structBlobs ?? []) {
        const rows: LancePrimitiveColumnValue[] = [];
        const definitions: number[] = [];
        const packedLayers = [path.field, ...path.ancestors].map((field) => field.nullable ? 3 as const : 1 as const);
        const outerToInner = [...path.ancestors].reverse();
        for (let rowIndex = 0; rowIndex < inputColumn.values.length; rowIndex += 1) {
          const rootValue = inputColumn.values[rowIndex];
          if (rootValue === null && !root.field.nullable) {
            throw new LanceError('INVALID_ARGUMENT', `Struct field ${root.field.id} row ${rowIndex} is not nullable`);
          }
          if (rootValue !== null && !isStructRecord(rootValue)) {
            throw new LanceError('INVALID_ARGUMENT', `Struct field ${root.field.id} row ${rowIndex} must be a Struct or null for nested Blob writing`);
          }
          const validityLayers = new Array<boolean | undefined>(path.ancestors.length + 1);
          const rootLayer = path.ancestors.findIndex((ancestor) => ancestor.id === root.field.id) + 1;
          validityLayers[rootLayer] = rootValue !== null;
          let current: Readonly<Record<string, unknown>> | undefined = rootValue === null ? undefined : rootValue;
          for (const ancestor of outerToInner.slice(1)) {
            if (current === undefined) continue;
            if (!Object.prototype.hasOwnProperty.call(current, ancestor.name)) {
              throw new LanceError('INVALID_ARGUMENT', `Struct field ${ancestor.parentId} is missing child ${ancestor.name}`);
            }
            const nested = current[ancestor.name];
            const layerIndex = path.ancestors.findIndex((candidate) => candidate.id === ancestor.id) + 1;
            if (nested === null) {
              if (!ancestor.nullable) {
                throw new LanceError('INVALID_ARGUMENT', `Struct field ${ancestor.id} row ${rowIndex} is not nullable`);
              }
              validityLayers[layerIndex] = false;
              current = undefined;
            } else if (!isStructRecord(nested)) {
              throw new LanceError('INVALID_ARGUMENT', `Struct field ${ancestor.id} row ${rowIndex} must be a Struct or null for nested Blob writing`);
            } else {
              validityLayers[layerIndex] = true;
              current = nested;
            }
          }
          let value: unknown = null;
          if (current !== undefined) {
            if (!Object.prototype.hasOwnProperty.call(current, path.field.name)) {
              throw new LanceError('INVALID_ARGUMENT', `Struct field ${path.field.parentId} is missing child ${path.field.name}`);
            }
            value = current[path.field.name];
            if (value === undefined) {
              throw new LanceError('INVALID_ARGUMENT', `Blob field ${path.field.name} row ${rowIndex} has no descriptor value`);
            }
            if (value === null && !path.field.nullable) {
              throw new LanceError('INVALID_ARGUMENT', `Blob field ${path.field.name} row ${rowIndex} is not nullable`);
            }
            if (value !== null && !isStructRecord(value)) {
              throw new LanceError('INVALID_ARGUMENT', `Blob field ${path.field.name} row ${rowIndex} must be a Struct or null`);
            }
            validityLayers[0] = value !== null;
          }
          rows.push(value as LancePrimitiveColumnValue);
          let definition = 0;
          for (let layer = 0; layer < packedLayers.length; layer += 1) {
            if (packedLayers[layer] !== 3) continue;
            definition += 1;
            if (validityLayers[layer] === false) break;
          }
          if (validityLayers.every((validity) => validity !== false)) definition = 0;
          definitions.push(definition);
        }

        const hasNullableAncestor = path.ancestors.some((ancestor) => ancestor.nullable);
        const makeBlobPage = (blobRows: readonly LancePrimitiveColumnValue[]) => version.minor === 3 && !hasNullableAncestor
          ? makePlanarPackedStructPage(path.field, input.schema.fields, blobRows, input.compressionEncoders)
          : makeFullZipPackedStructPage(path.field, input.schema.fields, blobRows, {
            definitions,
            layers: packedLayers,
          }, input.compressionEncoders);
        const inlinePayloads = inputColumn.inlineBlobPayloadsByFieldPath?.get(
          fieldPathKey(path.field, input.schema.fields),
        );
        if (inlinePayloads === undefined) {
          columnsByLeafId.set(path.field.id, makeBlobPage(rows));
        } else {
          columnsByLeafId.set(path.field.id, {
            pages: [],
            buffers: [inlinePayloads],
            pagesFromBuffers: (columnBuffers) => {
              const range = columnBuffers[0];
              if (range === undefined) {
                throw new LanceError('INTERNAL_ERROR', 'Inline Blob payload buffer has no file range');
              }
              const absoluteRows = rows.map((row) => {
                if (row === null) return null;
                if (!isStructRecord(row)) {
                  throw new LanceError('INVALID_ARGUMENT', `Blob descriptor field ${path.field.id} values must be records or null`);
                }
                const kind = integerValue(row.kind as LancePrimitiveValue, 'Blob descriptor kind');
                if (kind !== 0n) return row;
                const relativePosition = integerValue(row.position as LancePrimitiveValue, 'Inline Blob position');
                return { ...row, position: relativePosition + range.offset };
              });
              return makeBlobPage(absoluteRows).pages;
            },
          });
        }
      }
      for (const map of root.structMaps ?? []) {
        const keyRows: LancePrimitiveColumnValue[] = [];
        const valueRows: LancePrimitiveColumnValue[] = [];
        const structValueRows = new Map((map.valueStructLeaves ?? []).map(({ field }) => [
          field.id,
          [] as LancePrimitiveColumnValue[],
        ]));
        const structValidityRows = new Map((map.valueStructLeaves ?? []).map(({ field }) => [
          field.id,
          [] as Array<readonly (readonly (boolean | undefined)[])[]>,
        ]));
        const outerValidityRows: boolean[][] = [];
        const outerToInner = [...map.ancestors].reverse();
        for (const rootValue of inputColumn.values) {
          const outerValidity = new Map<number, boolean>();
          let current: Readonly<Record<string, unknown>> | undefined;
          if (rootValue === null) {
            if (!root.field.nullable) {
              throw new LanceError('INVALID_ARGUMENT', `Struct field ${root.field.id} is not nullable`);
            }
            outerValidity.set(root.field.id, false);
          } else if (!isStructRecord(rootValue)) {
            throw new LanceError('INVALID_ARGUMENT', `Struct field ${root.field.id} values must be objects or null`);
          } else {
            current = rootValue;
            outerValidity.set(root.field.id, true);
          }
          for (const ancestor of outerToInner.slice(1)) {
            if (current === undefined) break;
            if (!Object.prototype.hasOwnProperty.call(current, ancestor.name)) {
              throw new LanceError(
                'INVALID_ARGUMENT',
                `Struct field ${ancestor.parentId} is missing child ${ancestor.name}`,
              );
            }
            const nestedValue = current[ancestor.name];
            if (nestedValue === null) {
              if (!ancestor.nullable) {
                throw new LanceError('INVALID_ARGUMENT', `Struct field ${ancestor.id} is not nullable`);
              }
              outerValidity.set(ancestor.id, false);
              current = undefined;
            } else if (!isStructRecord(nestedValue)) {
              throw new LanceError(
                'INVALID_ARGUMENT',
                `Struct field ${ancestor.id} values must be objects or null`,
              );
            } else {
              outerValidity.set(ancestor.id, true);
              current = nestedValue;
            }
          }
          outerValidityRows.push(map.ancestors.map((ancestor) =>
            outerValidity.get(ancestor.id) ?? true));
          if (current === undefined) {
            keyRows.push(null);
            valueRows.push(null);
            for (const path of map.valueStructLeaves ?? []) {
              structValueRows.get(path.field.id)!.push(null);
              structValidityRows.get(path.field.id)!.push(
                Array.from({ length: path.ancestors.length + 1 }, () => [] as (boolean | undefined)[]),
              );
            }
            continue;
          }
          if (!Object.prototype.hasOwnProperty.call(current, map.field.name)) {
            throw new LanceError(
              'INVALID_ARGUMENT',
              `Struct field ${map.field.parentId} is missing child ${map.field.name}`,
            );
          }
          const mapValue = current[map.field.name];
          if (mapValue === null) {
            if (!map.field.nullable) {
              throw new LanceError('INVALID_ARGUMENT', `Map field ${map.field.id} is not nullable`);
            }
            keyRows.push(null);
            valueRows.push(null);
            for (const path of map.valueStructLeaves ?? []) {
              structValueRows.get(path.field.id)!.push(null);
              structValidityRows.get(path.field.id)!.push(
                Array.from({ length: path.ancestors.length + 1 }, () => [] as (boolean | undefined)[]),
              );
            }
            continue;
          }
          if (!Array.isArray(mapValue)) {
            throw new LanceError('INVALID_ARGUMENT', `Map field ${map.field.id} values must be entry arrays or null`);
          }
          const keys: LancePrimitiveValue[] = [];
          const values: LancePrimitiveColumnValue[] = [];
          const structValues = new Map((map.valueStructLeaves ?? []).map(({ field }) => [
            field.id,
            [] as LancePrimitiveColumnValue[],
          ]));
          const structValidities = new Map((map.valueStructLeaves ?? []).map(({ field, ancestors }) => [
            field.id,
            Array.from({ length: ancestors.length + 1 }, () => [] as (boolean | undefined)[]),
          ]));
          for (const entry of mapValue) {
            let keyValue: unknown;
            let childValue: unknown;
            if (Array.isArray(entry)) {
              if (entry.length !== 2) {
                throw new LanceError('INVALID_ARGUMENT', `Map field ${map.field.id} entries must contain key and value`);
              }
              [keyValue, childValue] = entry;
            } else if (isStructRecord(entry)) {
              if (!Object.prototype.hasOwnProperty.call(entry, map.key.name) ||
                  !Object.prototype.hasOwnProperty.call(entry, map.value.name)) {
                throw new LanceError('INVALID_ARGUMENT', `Map field ${map.field.id} entry is missing key or value`);
              }
              keyValue = entry[map.key.name];
              childValue = entry[map.value.name];
            } else {
              throw new LanceError('INVALID_ARGUMENT', `Map field ${map.field.id} entries must be key/value pairs`);
            }
            if (keyValue === null || (typeof keyValue !== 'string' && typeof keyValue !== 'number' &&
                typeof keyValue !== 'bigint' && typeof keyValue !== 'boolean' &&
                !(keyValue instanceof Uint8Array))) {
              throw new LanceError('INVALID_ARGUMENT', `Map field ${map.field.id} keys must be non-null primitive values`);
            }
            if (map.nestedValue) {
              keys.push(keyValue as LancePrimitiveValue);
              continue;
            }
            const valueIsStruct = map.value.kind === 'parent' && map.value.logicalType === 'struct';
            if (valueIsStruct) {
              if (childValue !== null && !isStructRecord(childValue)) {
                throw new LanceError('INVALID_ARGUMENT', `Map value field ${map.value.id} values must be Struct records or null`);
              }
              if (childValue === null && !map.value.nullable) {
                throw new LanceError('INVALID_ARGUMENT', `Map value field ${map.value.id} is not nullable`);
              }
              for (const path of map.valueStructLeaves ?? []) {
                const layerValidities = new Array<boolean | undefined>(path.ancestors.length + 1);
                const outerToInner = [...path.ancestors].reverse();
                let current: Readonly<Record<string, unknown>> | undefined =
                  childValue === null ? undefined : childValue;
                const rootLayer = path.ancestors.findIndex((ancestor) => ancestor.id === map.value.id);
                if (rootLayer < 0) {
                  throw new LanceError('INTERNAL_ERROR', 'Nested Map Struct path is missing its value field');
                }
                layerValidities[rootLayer + 1] = childValue === null ? false : true;
                for (const ancestor of outerToInner.slice(1)) {
                  if (current === undefined) continue;
                  if (!Object.prototype.hasOwnProperty.call(current, ancestor.name)) {
                    throw new LanceError('INVALID_ARGUMENT', `Map Struct field ${ancestor.parentId} is missing child ${ancestor.name}`);
                  }
                  const nestedValue = current[ancestor.name];
                  const layerIndex = path.ancestors.findIndex((candidate) => candidate.id === ancestor.id) + 1;
                  if (nestedValue === null) {
                    if (!ancestor.nullable) {
                      throw new LanceError('INVALID_ARGUMENT', `Map Struct field ${ancestor.id} is not nullable`);
                    }
                    layerValidities[layerIndex] = false;
                    current = undefined;
                  } else if (!isStructRecord(nestedValue)) {
                    throw new LanceError('INVALID_ARGUMENT', `Map Struct field ${ancestor.id} values must be records or null`);
                  } else {
                    layerValidities[layerIndex] = true;
                    current = nestedValue;
                  }
                }
                let leafValue: LancePrimitiveColumnValue = null;
                if (current !== undefined) {
                  if (!Object.prototype.hasOwnProperty.call(current, path.field.name)) {
                    throw new LanceError('INVALID_ARGUMENT', `Map Struct field ${path.field.parentId} is missing child ${path.field.name}`);
                  }
                  const value = current[path.field.name];
                  if (fixedSizeListType(path.field.logicalType) !== undefined) {
                    leafValue = projectFixedSizeListMapValue(value, path.field);
                  } else {
                    if (value !== null && typeof value !== 'string' && typeof value !== 'number' &&
                        typeof value !== 'bigint' && typeof value !== 'boolean' && !(value instanceof Uint8Array)) {
                      throw new LanceError('INVALID_ARGUMENT', `Map Struct child ${path.field.id} must contain primitive values`);
                    }
                    if (value === null && !path.field.nullable) {
                      throw new LanceError('INVALID_ARGUMENT', `Map Struct child ${path.field.id} is not nullable`);
                    }
                    leafValue = value as LancePrimitiveValue;
                  }
                  layerValidities[0] = leafValue !== null;
                }
                structValues.get(path.field.id)!.push(leafValue);
                for (let layer = 0; layer < layerValidities.length; layer += 1) {
                  structValidities.get(path.field.id)![layer]!.push(layerValidities[layer]);
                }
              }
            } else {
              if (fixedSizeListType(map.value.logicalType) !== undefined) {
                projectFixedSizeListMapValue(childValue, map.value);
              } else if (map.valueListFields !== undefined) {
                if (childValue !== null && !Array.isArray(childValue)) {
                  throw new LanceError('INVALID_ARGUMENT', `Map field ${map.field.id} List values must be arrays or null`);
                }
              } else if (childValue !== null && typeof childValue !== 'string' && typeof childValue !== 'number' &&
                  typeof childValue !== 'bigint' && typeof childValue !== 'boolean' &&
                  !(childValue instanceof Uint8Array)) {
                throw new LanceError('INVALID_ARGUMENT', `Map field ${map.field.id} values must be primitive values or null`);
              }
              if (childValue === null && !map.value.nullable) {
                throw new LanceError('INVALID_ARGUMENT', `Map value field ${map.value.id} is not nullable`);
              }
              values.push(childValue as LancePrimitiveColumnValue);
            }
            keys.push(keyValue as LancePrimitiveValue);
          }
          keyRows.push(keys);
          valueRows.push(values);
          for (const path of map.valueStructLeaves ?? []) {
            structValueRows.get(path.field.id)!.push(structValues.get(path.field.id)!);
            structValidityRows.get(path.field.id)!.push(structValidities.get(path.field.id)!);
          }
        }
        const mapEntryContainers = [
          ...map.ancestors.slice().reverse(),
          map.field,
          map.entries,
        ];
        const keyPages = keyRows.map((row, rowIndex) => version.minor === 3
          ? makePlanarSparseStructuredPage(
            [inputColumn.values[rowIndex]!],
            [],
            map.key,
            [],
            [],
            input.compressionEncoders,
            mapEntryContainers,
          )
          : makeListMiniBlockPage(
            row,
            [map.field],
            map.key,
            version,
            {
              mapEntriesStruct: true,
              outerStructFields: map.ancestors,
              outerStructValidity: outerValidityRows[rowIndex]!,
            },
          ));
        let selectedKeyPages = keyPages;
        if (version.minor === 3) {
          const densePage = makePlanarDenseNestedPage(
            inputColumn.values,
            mapEntryContainers,
            map.key,
            input.compressionEncoders,
          );
          const sparseSize = keyPages.reduce((total, page) => total + serializedPlanarPageSize(page), 0n);
          if (densePage !== undefined && serializedPlanarPageSize(densePage) < sparseSize) {
            selectedKeyPages = [densePage];
          }
        }
        columnsByLeafId.set(map.key.id, { pages: selectedKeyPages });

        if (map.nestedValue) continue;
        const valueContainers = [...mapEntryContainers, ...(map.valueListFields ?? [])];
        if (map.value.kind === 'parent' && map.value.logicalType === 'struct') {
          for (const path of map.valueStructLeaves ?? []) {
            const valueContainers = [
              ...mapEntryContainers,
              ...path.ancestors.slice().reverse(),
            ];
            const valuesByRow = structValueRows.get(path.field.id)!;
            const validityByRow = structValidityRows.get(path.field.id)!;
            const valuePages = valuesByRow.map((row, rowIndex) => version.minor === 3
              ? makePlanarSparseStructuredPage(
                [inputColumn.values[rowIndex]!],
                [],
                path.field,
                [],
                [],
                input.compressionEncoders,
                valueContainers,
              )
              : makeListMiniBlockPage(
                row,
                [map.field],
                path.field,
                version,
                {
                  mapEntriesStruct: true,
                  structFields: path.ancestors,
                  structValidityLayers: validityByRow[rowIndex]!,
                  outerStructFields: map.ancestors,
                  outerStructValidity: outerValidityRows[rowIndex]!,
                },
              ));
            let selectedValuePages = valuePages;
            if (version.minor === 3) {
              const densePage = makePlanarDenseNestedPage(
                inputColumn.values,
                valueContainers,
                path.field,
                input.compressionEncoders,
              );
              const sparseSize = valuePages.reduce((total, page) => total + serializedPlanarPageSize(page), 0n);
              if (densePage !== undefined && serializedPlanarPageSize(densePage) < sparseSize) {
                selectedValuePages = [densePage];
              }
            }
            columnsByLeafId.set(path.field.id, { pages: selectedValuePages });
          }
          continue;
        }

        const valueLeaf = map.valueLeaf;
        if (valueLeaf === undefined) {
          throw new LanceError('INTERNAL_ERROR', `Map field ${map.field.id} has no primitive value leaf`);
        }
        const valuePages = valueRows.map((row, rowIndex) => version.minor === 3
          ? makePlanarSparseStructuredPage(
            [inputColumn.values[rowIndex]!],
            [],
            valueLeaf,
            [],
            [],
            input.compressionEncoders,
            valueContainers,
          )
          : makeListMiniBlockPage(
            row,
            [map.field, ...(map.valueListFields ?? [])],
            valueLeaf,
            version,
            {
              mapEntriesStruct: true,
              outerStructFields: map.ancestors,
              outerStructValidity: outerValidityRows[rowIndex]!,
            },
          ));
        let selectedValuePages = valuePages;
        if (version.minor === 3) {
          const densePage = makePlanarDenseNestedPage(
            inputColumn.values,
            valueContainers,
            valueLeaf,
            input.compressionEncoders,
          );
          const sparseSize = valuePages.reduce((total, page) => total + serializedPlanarPageSize(page), 0n);
          if (densePage !== undefined && serializedPlanarPageSize(densePage) < sparseSize) {
            selectedValuePages = [densePage];
          }
        }
        columnsByLeafId.set(valueLeaf.id, { pages: selectedValuePages });
      }
      for (const path of root.structLists ?? []) {
        if (version.minor === 3 && !isBlobDescriptorField(path.leaf)) {
          const containers = [
            ...path.ancestors.slice().reverse(),
            ...path.listFields,
            ...path.structFields.slice().reverse(),
          ];
          const sparsePages = inputColumn.values.map((rootValue) => makePlanarSparseStructuredPage(
            [rootValue],
            [],
            path.leaf,
            [],
            [],
            input.compressionEncoders,
            containers,
          ));
          let pages = sparsePages;
          const densePage = makePlanarDenseNestedPage(
            inputColumn.values,
            containers,
            path.leaf,
            input.compressionEncoders,
          );
          const sparseSize = sparsePages.reduce(
            (total, page) => total + serializedPlanarPageSize(page),
            0n,
          );
          if (densePage !== undefined && serializedPlanarPageSize(densePage) < sparseSize) {
            pages = [densePage];
          }
          columnsByLeafId.set(path.leaf.id, { pages });
          continue;
        }
        if (isBlobDescriptorField(path.leaf)) {
          const inlinePayloads = inputColumn.inlineBlobPayloadsByFieldPath?.get(
            fieldPathKey(path.leaf, input.schema.fields),
          );
          if (version.major === 2 && version.minor === 3) {
            const structuralPath = [
              ...path.ancestors.slice().reverse(),
              ...path.listFields,
              ...path.structFields.slice().reverse(),
            ];
            const makePlanarPages = (inlineOffset?: bigint) => inputColumn.values.map((rootValue) =>
              makePlanarSparseStructuredPage(
                [rootValue],
                [],
                path.leaf,
                [],
                [],
                input.compressionEncoders,
                structuralPath,
                input.schema.fields,
                inlineOffset,
              ));
            if (inlinePayloads === undefined) {
              columnsByLeafId.set(path.leaf.id, { pages: makePlanarPages() });
            } else {
              columnsByLeafId.set(path.leaf.id, {
                pages: [],
                buffers: [inlinePayloads],
                pagesFromBuffers: (columnBuffers) => {
                  const range = columnBuffers[0];
                  if (range === undefined) {
                    throw new LanceError('INTERNAL_ERROR', 'Inline Blob payload buffer has no file range');
                  }
                  return makePlanarPages(range.offset);
                },
              });
            }
            continue;
          }
          if (inlinePayloads === undefined) {
            columnsByLeafId.set(path.leaf.id, {
              pages: inputColumn.values.map((rootValue) => makeStructListBlobPage(
                rootValue,
                path,
                input.schema.fields,
              )),
            });
          } else {
            columnsByLeafId.set(path.leaf.id, {
              pages: [],
              buffers: [inlinePayloads],
              pagesFromBuffers: (columnBuffers) => {
                const range = columnBuffers[0];
                if (range === undefined) {
                  throw new LanceError('INTERNAL_ERROR', 'Inline Blob payload buffer has no file range');
                }
                return inputColumn.values.map((rootValue) => makeStructListBlobPage(
                  rootValue,
                  path,
                  input.schema.fields,
                  range.offset,
                ));
              },
            });
          }
          continue;
        }
        const outerToInner = [...path.ancestors].reverse();
        columnsByLeafId.set(path.leaf.id, {
          pages: inputColumn.values.map((rootValue) => {
            const outerValidity = new Array<boolean | undefined>(path.ancestors.length);
            let current: unknown = rootValue;
            let hiddenByAncestor = false;
            for (let index = 0; index < outerToInner.length; index += 1) {
              const ancestor = outerToInner[index]!;
              const layerIndex = path.ancestors.findIndex((candidate) => candidate.id === ancestor.id);
              if (hiddenByAncestor) continue;
              if (current === null) {
                if (!ancestor.nullable) {
                  throw new LanceError('INVALID_ARGUMENT', `Struct field ${ancestor.id} is not nullable`);
                }
                outerValidity[layerIndex] = false;
                hiddenByAncestor = true;
                continue;
              }
              if (!isStructRecord(current)) {
                throw new LanceError(
                  'INVALID_ARGUMENT',
                  `Struct field ${ancestor.id} values containing Lists must be objects or null`,
                );
              }
              outerValidity[layerIndex] = true;
              if (index + 1 < outerToInner.length) {
                const child = outerToInner[index + 1]!;
                if (!Object.prototype.hasOwnProperty.call(current, child.name)) {
                  throw new LanceError(
                    'INVALID_ARGUMENT',
                    `Struct field ${ancestor.id} is missing child ${child.name}`,
                  );
                }
                current = current[child.name];
              }
            }

            let value: LancePrimitiveColumnValue = null;
            if (!hiddenByAncestor) {
              if (!isStructRecord(current)) {
                throw new LanceError('INTERNAL_ERROR', 'Visible Struct List path has no parent record');
              }
              if (!Object.prototype.hasOwnProperty.call(current, path.field.name)) {
                throw new LanceError(
                  'INVALID_ARGUMENT',
                  `Struct field ${path.field.parentId} is missing child ${path.field.name}`,
                );
              }
              value = current[path.field.name] as LancePrimitiveColumnValue;
            }
            const extracted = hiddenByAncestor
              ? { value: null, validityLayers: Array.from({ length: path.structFields.length + 1 }, () => []) }
              : extractListStructLeaf(value, path.listFields, path.structFields, path.leaf);
            return makeListMiniBlockPage(
              extracted.value,
              path.listFields,
              path.leaf,
              version,
              {
                ...(path.structFields.length === 0 ? {} : {
                  structFields: path.structFields,
                  structValidityLayers: extracted.validityLayers,
                }),
                outerStructFields: path.ancestors,
                outerStructValidity: outerValidity,
              },
            );
          }),
        });
      }
      continue;
    }
    if (!root.repeated) {
      if (root.fixedSizeList !== undefined) {
        if (version.minor === 3) {
          const rawPage = inputColumn.values.length === 0
            ? undefined
            : makePlanarSparseStructuredPage(
              inputColumn.values,
              [],
              root.leaf,
              [],
              [],
              input.compressionEncoders,
            );
          const pages = rawPage === undefined
            ? []
            : [makePlanarFixedSizeListPage(
              inputColumn.values,
              root.field,
              rawPage,
              input.compressionEncoders,
            )];
          columnsByLeafId.set(root.leaf.id, { pages });
          continue;
        }
        const pages = inputColumn.values.length === 0
          ? []
          : [makeFixedSizeListPage(
            inputColumn.values,
            root.field,
            root.fixedSizeList.dimensions,
            root.fixedSizeList.itemType,
            version,
            undefined,
            undefined,
            input.compressionEncoders,
          )];
        columnsByLeafId.set(root.leaf.id, { pages });
        continue;
      }
      const values: LancePrimitiveValue[] = [];
      for (const value of inputColumn.values) {
        if (Array.isArray(value) || (value !== null && typeof value === 'object' &&
            !(value instanceof Uint8Array))) {
          throw new LanceError('INVALID_ARGUMENT', `Primitive field ${root.field.id} must contain scalar values`);
        }
        values.push(value as LancePrimitiveValue);
      }
      columnsByLeafId.set(root.leaf.id, makeFlatColumnPages(
        root.leaf,
        values,
        version,
        input.compressionEncoders,
      ));
      continue;
    }
    if (root.listBlobs !== undefined) {
      for (const blob of root.listBlobs) {
        const inlinePayloads = inputColumn.inlineBlobPayloadsByFieldPath?.get(
          fieldPathKey(blob.field, input.schema.fields),
        );
        columnsByLeafId.set(blob.field.id, makeListBlobColumnPages(
          inputColumn.values,
          blob,
          input.schema.fields,
          version,
          input.compressionEncoders,
          inlinePayloads,
        ));
      }
      continue;
    }
    const sparsePages = version.minor === 3
      ? inputColumn.values.map((value) => makePlanarSparseStructuredPage(
        [value],
        root.listFields!,
        root.leaf,
        [],
        [],
        input.compressionEncoders,
      ))
      : makeListMiniBlockPages(inputColumn.values, root.listFields!, root.leaf, version);
    let pages = sparsePages;
    if (version.minor === 3) {
      const densePage = makePlanarDenseNestedPage(
        inputColumn.values,
        root.listFields!,
        root.leaf,
        input.compressionEncoders,
      );
      const sparseSize = sparsePages.reduce(
        (total, page) => total + serializedPlanarPageSize(page),
        0n,
      );
      if (densePage !== undefined && serializedPlanarPageSize(densePage) < sparseSize) {
        pages = [densePage];
      }
    }
    columnsByLeafId.set(root.leaf.id, { pages });
  }

  const columns = primitivePhysicalColumnFields(input.schema)
    .map((field) => {
      const column = columnsByLeafId.get(field.id);
      if (column === undefined) {
        throw new LanceError('UNSUPPORTED_FEATURE', `Physical field ${field.id} has no writable column`);
      }
      return {
        pages: column.pages,
        ...(column.buffers === undefined ? {} : { buffers: column.buffers }),
        ...(column.pagesFromBuffers === undefined ? {} : { pagesFromBuffers: column.pagesFromBuffers }),
      };
    });

  return {
    schema: input.schema,
    numRows: BigInt(rowCount),
    columns,
    bufferChecksums: input.bufferChecksums === true,
    ...(input.globalBuffers === undefined ? {} : { globalBuffers: input.globalBuffers }),
    version,
  };
}

/** @internal Keep IVF row addresses and vectors independently readable per partition. */
export function writePartitionedVectorFile(
  input: Omit<WritePrimitiveLanceFileInput, 'columns'>,
  partitions: Iterable<readonly LancePrimitiveColumnInput[]>,
): Uint8Array {
  const columns = input.schema.fields.map(() => ({ pages: [] as LancePageWriteInput[] }));
  let numRows = 0n;
  for (const partition of partitions) {
    const part = preparePrimitiveLanceFileInput({ ...input, columns: partition });
    for (const [index, column] of part.columns.entries()) {
      if (column.buffers?.length || column.pagesFromBuffers) {
        throw new LanceError('INTERNAL_ERROR', 'IVF_FLAT partitions require page-local buffers');
      }
      for (const page of column.pages) columns[index]!.pages.push({ ...page, priority: numRows });
    }
    numRows += part.numRows;
  }
  return writeLanceFile({ ...input, numRows, columns });
}

/** Write a Lance file containing primitive, Struct, FixedSizeList, List, and Map fields. */
export function writePrimitiveLanceFile(input: WritePrimitiveLanceFileInput): Uint8Array {
  return writeLanceFile(preparePrimitiveLanceFileInput(input));
}

/** Emit a primitive Lance file as aligned chunks without collecting its full output. */
export function* writePrimitiveLanceFileChunks(
  input: WritePrimitiveLanceFileInput,
): Generator<Uint8Array, void, void> {
  yield* writeLanceFileChunks(preparePrimitiveLanceFileInput(input));
}

/** Write primitive Lance file chunks sequentially and return the exact output size. */
export function writePrimitiveLanceFileToSink(
  input: WritePrimitiveLanceFileInput,
  writeChunk: LanceFileChunkWriter,
): Promise<bigint> {
  return writeLanceFileToSink(preparePrimitiveLanceFileInput(input), writeChunk);
}
