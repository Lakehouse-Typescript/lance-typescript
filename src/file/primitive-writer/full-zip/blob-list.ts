import { LanceError } from '../../../errors.js';
import type { LanceFieldDescriptor } from '../../descriptor.js';
import type { LanceRepDefLayer, LancePrimitiveValue } from '../../primitive-reader.js';
import { MAX_NESTED_REPEATED_FIELD_DEPTH } from '../../../structure-limits.js';
import type { LancePrimitiveColumnValue } from '../types.js';
import { isStructRecord } from '../fields.js';
import { listStructDefinitionLevel } from '../mini-block/list-values.js';
import type { WritableNestedBlobPath } from '../schema-types.js';
import { integerValue } from '../scalar.js';
import { makeConstantPage } from '../constant-page.js';
import { makeFullZipPackedStructPage } from './packed-struct.js';

export function makeListBlobFullZipPage(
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

export function makeNestedBlobFullZipPage(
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
