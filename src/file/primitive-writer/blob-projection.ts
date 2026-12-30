import { LanceError } from '../../errors.js';
import type { LanceFieldDescriptor } from '../descriptor.js';
import type { LancePrimitiveColumnValue } from './types.js';
import { isStructRecord } from './fields.js';
import { projectListBlobValue } from './map-projection.js';

export function projectListMapBlobValue(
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

export function projectListMapListBlobValue(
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
