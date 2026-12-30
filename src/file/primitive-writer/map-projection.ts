import { LanceError } from '../../errors.js';
import type { LanceFieldDescriptor } from '../descriptor.js';
import type { LancePrimitiveValue } from '../primitive-reader.js';
import type { LancePrimitiveColumnValue } from './types.js';
import { fixedSizeListType, isStructRecord } from './fields.js';
import type { WritableRecursiveMapLeaf, WritableRecursiveMapNode } from './schema-types.js';

export function recursiveMapLeafPaths(node: WritableRecursiveMapNode): WritableRecursiveMapLeaf[] {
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

export function recursiveMapRepeatedDepth(node: WritableRecursiveMapNode): number {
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

export function projectFixedSizeListMapValue(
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

export function projectListBlobValue(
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

export function projectRecursiveMapLeaf(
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

export function projectListMapLeaf(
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

export function projectListMapValues(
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

export function projectListRecursiveMapLeaf(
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
