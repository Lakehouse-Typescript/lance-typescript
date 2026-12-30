import { LanceError } from '../../errors.js';
import type { LanceFieldDescriptor } from '../descriptor.js';
import type { LanceFileVersion } from '../footer.js';
import type { LancePrimitiveColumnValue } from './types.js';
import { fixedSizeListType, isBlobDescriptorField, isStructRecord } from './fields.js';
import type { WritableRecursiveMapLeaf } from './schema-types.js';
import { makeConstantPage } from './constant-page.js';
import { makeListMiniBlockPage } from './mini-block/list.js';

export function extractListStructLeaf(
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

export function makeRecursiveMapStructLeafPage(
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
