import { LanceError } from '../errors.js';
import { fixedSizeListItemNullability } from '../file/fixed-size-list.js';
import type { LanceManifest } from './manifest.js';
import type {
  LancePrimitiveLevelItem,
  LancePrimitiveLevelPage,
  LancePrimitiveValue,
} from '../file/primitive-reader.js';
import { MAX_NESTED_REPEATED_FIELD_DEPTH } from '../structure-limits.js';

export interface LanceScanList extends ReadonlyArray<LanceScanValue> {}

export interface LanceScanStruct {
  readonly [name: string]: LanceScanValue;
}

export type LanceScanValue = LancePrimitiveValue | LanceScanList | LanceScanStruct;

export interface FixedSizeListType {
  readonly itemType: string;
  readonly dimension: number;
}

export function fixedSizeListType(logicalType: string): FixedSizeListType | undefined {
  const match = /^fixed_size_list:(.+):(\d+)$/u.exec(logicalType);
  if (match === null) return undefined;
  const dimension = Number(match[2]);
  if (!Number.isSafeInteger(dimension) || dimension < 1) {
    throw new LanceError('CORRUPT_FILE', 'FixedSizeList dimension must be a positive safe integer');
  }
  return { itemType: match[1]!, dimension };
}

function listStructFieldIsValid(
  page: LancePrimitiveLevelPage,
  item: LancePrimitiveLevelItem,
  field: LanceManifest['fields'][number],
  structFields: readonly LanceManifest['fields'][number][],
): boolean {
  const structIndex = structFields.findIndex((candidate) => candidate.id === field.id);
  if (structIndex < 0 || page.layers.length < structFields.length + 1) {
    throw new LanceError('CORRUPT_FILE', 'List Struct page layers do not match their schema path');
  }
  const leafLayer = page.layers[0]!;
  if (leafLayer !== 1 && leafLayer !== 3) {
    throw new LanceError('CORRUPT_FILE', 'List Struct leaf nullability does not match its structural layer');
  }
  let maximumDefinitionBeforeField = leafLayer === 3 ? 1 : 0;
  for (let index = 0; index < structFields.length; index += 1) {
    const structLayer = page.layers[index + 1]!;
    if (structLayer !== 1 && structLayer !== 3) {
      throw new LanceError('CORRUPT_FILE', 'List Struct field nullability does not match its structural layer');
    }
    if (index < structIndex && structLayer === 3) maximumDefinitionBeforeField += 1;
  }
  return item.definitionLevel <= maximumDefinitionBeforeField;
}

function decodeListStructValue(
  page: LancePrimitiveLevelPage,
  item: LancePrimitiveLevelItem,
  leaf: LanceManifest['fields'][number],
  structFields: readonly LanceManifest['fields'][number][],
): LanceScanValue {
  const validities = new Map(structFields.map((field) => [
    field.id,
    listStructFieldIsValid(page, item, field, structFields),
  ]));
  const root = structFields[structFields.length - 1]!;
  if (!validities.get(root.id) && !root.nullable) {
    throw new LanceError('CORRUPT_FILE', 'List Struct contains null for a non-nullable field');
  }
  if (!validities.get(root.id)) return null;
  const value: Record<string, LanceScanValue> = {};
  let current = value;
  for (let index = structFields.length - 1; index >= 0; index -= 1) {
    const field = structFields[index]!;
    if (!validities.get(field.id)) {
      if (!field.nullable) {
        throw new LanceError('CORRUPT_FILE', 'List Struct contains null for a non-nullable field');
      }
      if (index === structFields.length - 1) return null;
      current[field.name] = null;
      return value;
    }
    if (index === structFields.length - 1) continue;
    const nested: Record<string, LanceScanValue> = {};
    current[field.name] = nested;
    current = nested;
  }
  if (item.value === undefined) {
    throw new LanceError('CORRUPT_FILE', 'Valid List Struct item has no primitive leaf value');
  }
  if (item.value === null && !leaf.nullable) {
    throw new LanceError('CORRUPT_FILE', 'List Struct contains null for a non-nullable leaf');
  }
  current[leaf.name] = item.value;
  return value;
}

export function normalizeSparseListLayers(
  structure: NonNullable<LancePrimitiveLevelPage['sparseStructure']>,
  listFields: readonly LanceManifest['fields'][number][],
  leafField: LanceManifest['fields'][number],
  structFields: readonly LanceManifest['fields'][number][],
  outerStructFields: readonly LanceManifest['fields'][number][],
): NonNullable<LancePrimitiveLevelPage['sparseStructure']> {
  type Slot = { readonly kind: 'list' } | { readonly kind: 'validity'; readonly nullable: boolean };
  const slots: Slot[] = [];
  const addStruct = (field: LanceManifest['fields'][number]) =>
    slots.push({ kind: 'validity', nullable: field.nullable });
  for (const field of [...outerStructFields].reverse()) addStruct(field);
  for (const field of listFields) {
    slots.push({ kind: 'list' });
    if (field.logicalType === 'map') slots.push({ kind: 'validity', nullable: false });
  }
  for (const field of [...structFields].reverse()) addStruct(field);
  // A structural FixedSizeList carries its own validity. Dense tensor values
  // instead use a separate validity layer at the leaf domain.
  if (fixedSizeListType(leafField.logicalType) === undefined ||
      !structure.layers.some((layer) => layer.kind === 'fixed_size_list')) {
    addStruct(leafField);
  }

  const layers: typeof structure.layers[number][] = [];
  let sourceIndex = 0;
  let visible = new Uint8Array(structure.outerDomainSize).fill(1);
  for (let slotIndex = 0; slotIndex < slots.length; slotIndex += 1) {
    const slot = slots[slotIndex]!;
    if (slot.kind === 'list') {
      const layer = structure.layers[sourceIndex];
      if (layer?.kind !== 'list') return structure;
      if (layer.parentDomainSize !== visible.length || layer.valid.length !== visible.length ||
          layer.offsets.length !== visible.length + 1) return structure;
      const children = new Uint8Array(layer.childDomainSize);
      for (let parent = 0; parent < visible.length; parent += 1) {
        const start = layer.offsets[parent]!;
        const end = layer.offsets[parent + 1]!;
        if (start < 0 || end < start || end > children.length) return structure;
        children.fill(visible[parent] && layer.valid[parent] ? 1 : 0, start, end);
      }
      visible = children;
      layers.push(layer);
      sourceIndex += 1;
      continue;
    }
    const layer = structure.layers[sourceIndex];
    if (layer?.kind !== 'validity') continue;
    if (layer.parentDomainSize !== visible.length || layer.childDomainSize !== visible.length ||
        layer.valid.length !== visible.length) return structure;
    if (!slot.nullable) {
      let followingNullable = 0;
      for (let index = slotIndex + 1; index < slots.length; index += 1) {
        const following = slots[index]!;
        if (following.kind === 'list') break;
        if (following.nullable) followingNullable += 1;
      }
      let available = 0;
      while (structure.layers[sourceIndex + available]?.kind === 'validity') available += 1;
      if (available <= followingNullable) continue;
      // Writers may retain validity for non-nullable children masked by a null parent.
      if (layer.valid.some((valid, index) => visible[index] && !valid)) {
        throw new LanceError('CORRUPT_FILE', 'Sparse Struct contains a null for a non-nullable field');
      }
      sourceIndex += 1;
    } else {
      layers.push(layer);
      sourceIndex += 1;
    }
    visible = visible.map((active, index) => active && layer.valid[index] ? 1 : 0);
  }
  layers.push(...structure.layers.slice(sourceIndex));
  return { ...structure, layers };
}

function decodeSparseListPage(
  page: LancePrimitiveLevelPage & {
    readonly sparseStructure: NonNullable<LancePrimitiveLevelPage['sparseStructure']>;
    readonly valueFixedSizeListDimensions?: readonly number[];
  },
  listFields: readonly LanceManifest['fields'][number][],
  leafField: LanceManifest['fields'][number],
  options: {
    readonly mapEntriesStruct?: boolean;
    readonly decodeStructItems?: boolean;
    readonly structFields?: readonly LanceManifest['fields'][number][];
    readonly outerStructFields?: readonly LanceManifest['fields'][number][];
  },
): readonly LanceScanValue[] {
  const structFields = options.structFields ?? [];
  const outerStructFields = options.outerStructFields ?? [];
  const outerNullableStructFields = [...outerStructFields].reverse().filter((field) => field.nullable);
  const sparseMapStruct = options.mapEntriesStruct === true && structFields.length > 0;
  if (listFields.length === 0 || listFields.length > MAX_NESTED_REPEATED_FIELD_DEPTH ||
    (structFields.length > 0 && !sparseMapStruct) ||
    (sparseMapStruct && !listFields.some((field) => field.logicalType === 'map'))) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Sparse planar List and Map scans require primitive leaves or Map Struct values');
  }
  const structure = normalizeSparseListLayers(
    page.sparseStructure,
    listFields,
    leafField,
    structFields,
    outerStructFields,
  );
  if (structure.outerDomainSize !== Number(page.numRows) ||
    page.items.length !== structure.terminalDomainSize) {
    throw new LanceError('CORRUPT_FILE', 'Sparse planar List domains do not match the decoded page');
  }
  const listLayers = structure.layers.filter((layer) => layer.kind === 'list');
  const fixedSizeListLayers = structure.layers.filter((layer) => layer.kind === 'fixed_size_list');
  if (listLayers.length !== listFields.length) {
    throw new LanceError('CORRUPT_FILE', 'Sparse planar List layers do not match the schema path');
  }
  for (let index = 0; index < listLayers.length; index += 1) {
    const layer = listLayers[index]!;
    const field = listFields[index]!;
    if (layer.valid.length !== layer.parentDomainSize ||
      layer.offsets.length !== layer.parentDomainSize + 1 ||
      layer.offsets[0] !== 0 || layer.offsets[layer.offsets.length - 1] !== layer.childDomainSize) {
      throw new LanceError('CORRUPT_FILE', 'Sparse planar List offsets do not match their domains');
    }
    if (!field.nullable && layer.valid.some((valid) => !valid)) {
      throw new LanceError('CORRUPT_FILE', 'Sparse planar List contains a null for a non-nullable field');
    }
  }

  const expectedDimensions: number[] = [];
  let itemType = leafField.logicalType;
  while (fixedSizeListType(itemType) !== undefined) {
    const fixed = fixedSizeListType(itemType)!;
    expectedDimensions.push(fixed.dimension);
    itemType = fixed.itemType;
  }
  const fixedSizeListItemValidities = fixedSizeListItemNullability(
    leafField.logicalType,
    leafField.metadata,
  );
  const actualDimensions = [
    ...fixedSizeListLayers.map((layer) => layer.dimension),
    ...(page.valueFixedSizeListDimensions ?? []),
  ];
  if (actualDimensions.length !== expectedDimensions.length ||
    actualDimensions.some((dimension, index) => dimension !== expectedDimensions[index])) {
    throw new LanceError('CORRUPT_FILE', 'Sparse planar FixedSizeList layers do not match the leaf schema');
  }
  for (let index = 0; index < fixedSizeListLayers.length; index += 1) {
    const nullable = index === 0
      ? leafField.nullable
      : fixedSizeListItemValidities[index - 1] ?? true;
    if (!nullable && fixedSizeListLayers[index]!.valid.some((valid) => !valid)) {
      throw new LanceError('CORRUPT_FILE', 'Sparse planar FixedSizeList contains nulls for a non-nullable item field');
    }
  }

  const structValidityFields = [...structFields].reverse().filter((field) => field.nullable);
  const leafValidityIndex = outerNullableStructFields.length + listFields.length + structValidityFields.length;
  if (leafField.nullable && (fixedSizeListType(leafField.logicalType) === undefined ||
      structure.layers[leafValidityIndex]?.kind === 'validity')) {
    structValidityFields.push(leafField);
  }

  if (sparseMapStruct) {
    const expectedValidityFields = structValidityFields;
    const outerLayerCount = outerNullableStructFields.length;
    const listLayerStart = outerLayerCount;
    const validityLayerStart = listLayerStart + listFields.length;
    const fixedSizeListLayerStart = validityLayerStart + expectedValidityFields.length;
    const terminalValidity = fixedSizeListLayers.length > 0
      ? structure.layers[fixedSizeListLayerStart + fixedSizeListLayers.length]
      : undefined;
    const hasTerminalValidity = terminalValidity?.kind === 'validity';
    if (structure.layers.length !== fixedSizeListLayerStart + fixedSizeListLayers.length + Number(hasTerminalValidity) ||
      structure.layers.slice(0, outerLayerCount).some((layer) => layer.kind !== 'validity' ||
        layer.parentDomainSize !== structure.outerDomainSize ||
        layer.childDomainSize !== structure.outerDomainSize ||
        layer.valid.length !== structure.outerDomainSize)) {
      throw new LanceError('CORRUPT_FILE', 'Sparse Map Struct layers do not match the value schema path');
    }
    let listDomainSize = structure.outerDomainSize;
    for (let index = 0; index < listFields.length; index += 1) {
      const layer = structure.layers[listLayerStart + index];
      if (layer?.kind !== 'list' || layer.parentDomainSize !== listDomainSize ||
        layer.offsets.length !== layer.parentDomainSize + 1 ||
        layer.childDomainSize !== layer.offsets[layer.offsets.length - 1]) {
        throw new LanceError('CORRUPT_FILE', 'Sparse Map Struct list layers do not match their schema path');
      }
      listDomainSize = layer.childDomainSize;
    }
    const valueDomainSize = fixedSizeListLayers[0]?.parentDomainSize ?? structure.terminalDomainSize;
    if (valueDomainSize !== listDomainSize) {
      throw new LanceError('CORRUPT_FILE', 'Sparse Map Struct entries do not match their FixedSizeList value domain');
    }
    for (let index = 0; index < expectedValidityFields.length; index += 1) {
      const layer = structure.layers[validityLayerStart + index]!;
      if (layer.kind !== 'validity' ||
        layer.parentDomainSize !== valueDomainSize ||
        layer.childDomainSize !== valueDomainSize ||
        layer.valid.length !== valueDomainSize) {
        throw new LanceError('CORRUPT_FILE', 'Sparse Map Struct validity layers do not match their entry domain');
      }
    }
    if (structure.layers.slice(fixedSizeListLayerStart, fixedSizeListLayerStart + fixedSizeListLayers.length)
      .some((layer) => layer.kind !== 'fixed_size_list')) {
      throw new LanceError('CORRUPT_FILE', 'Sparse Map Struct FixedSizeList layers do not match their value schema');
    }
    if (hasTerminalValidity && (terminalValidity.parentDomainSize !== structure.terminalDomainSize ||
      terminalValidity.childDomainSize !== structure.terminalDomainSize ||
      terminalValidity.valid.length !== structure.terminalDomainSize ||
      (!(fixedSizeListItemValidities.at(-1) ?? true) && terminalValidity.valid.some((valid) => !valid)))) {
      throw new LanceError('CORRUPT_FILE', 'Sparse Map Struct terminal validity does not match its value schema');
    }
  } else {
    const leadingValidityLayers = structure.layers.slice(0, outerNullableStructFields.length);
    if (leadingValidityLayers.length !== outerNullableStructFields.length ||
      leadingValidityLayers.some((layer) => layer.kind !== 'validity' ||
        layer.parentDomainSize !== structure.outerDomainSize ||
        layer.childDomainSize !== structure.outerDomainSize ||
        layer.valid.length !== structure.outerDomainSize)) {
      throw new LanceError('CORRUPT_FILE', 'Sparse List Struct validity layers do not match their schema path');
    }
    const trailingLayers = structure.layers.slice(outerNullableStructFields.length);
    const standaloneValidity = trailingLayers.filter((layer) => layer.kind === 'validity');
    if (standaloneValidity.length > 1) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Sparse planar List scans support one terminal leaf validity layer');
    }
    if (standaloneValidity.length === 1) {
      const validity = standaloneValidity[0]!;
      const lastLayer = trailingLayers[trailingLayers.length - 1];
      if (lastLayer !== validity || validity.parentDomainSize !== structure.terminalDomainSize) {
        throw new LanceError('CORRUPT_FILE', 'Sparse List leaf validity layer is outside its terminal domain');
      }
      const terminalNullable = (page.valueFixedSizeListDimensions?.length ?? 0) > 0
        ? fixedSizeListLayers.length === 0
          ? leafField.nullable
          : fixedSizeListItemValidities[fixedSizeListLayers.length - 1] ?? true
        : expectedDimensions.length === 0
          ? leafField.nullable
          : fixedSizeListItemValidities.at(-1) ?? true;
      if (!terminalNullable &&
        validity.valid.some((valid) => !valid)) {
        throw new LanceError('CORRUPT_FILE', 'Sparse planar List leaf contains nulls for a non-nullable item field');
      }
    }
  }

  let values: LanceScanValue[] = page.items.map((item) => item.value === undefined
    ? null
    : item.value as LanceScanValue);
  const decodeStructItems = sparseMapStruct && options.decodeStructItems === true;
  const structValidityStart = outerNullableStructFields.length + listFields.length;
  for (let index = structure.layers.length - 1; index >= 0; index -= 1) {
    const layer = structure.layers[index]!;
    if (decodeStructItems && index >= structValidityStart &&
        index < structValidityStart + structValidityFields.length) continue;
    if (decodeStructItems && index === structValidityStart - 1) {
      const validityById = new Map<number, readonly boolean[]>();
      for (let offset = 0; offset < structValidityFields.length; offset += 1) {
        const validity = structure.layers[structValidityStart + offset]!;
        if (validity.kind !== 'validity' || validity.valid.length !== values.length) {
          throw new LanceError('CORRUPT_FILE', 'Sparse Struct validity does not match its value domain');
        }
        validityById.set(structValidityFields[offset]!.id, validity.valid);
      }
      const leafValidity = validityById.get(leafField.id);
      if (leafValidity !== undefined) {
        values = values.map((value, position) => leafValidity[position] ? value : null);
      }
      let child = leafField;
      for (const field of structFields) {
        const validity = validityById.get(field.id);
        const childName = child.name;
        values = values.map((value, position) => validity?.[position] === false
          ? null : { [childName]: value });
        child = field;
      }
    }
    if (layer.parentDomainSize > Number.MAX_SAFE_INTEGER || layer.childDomainSize > Number.MAX_SAFE_INTEGER ||
      values.length !== layer.childDomainSize) {
      throw new LanceError('CORRUPT_FILE', 'Sparse planar structural domains do not join');
    }
    if (layer.kind === 'validity') {
      if (layer.parentDomainSize !== layer.childDomainSize || layer.valid.length !== values.length) {
        throw new LanceError('CORRUPT_FILE', 'Sparse planar validity layer changes its domain');
      }
      values = values.map((value, position) => layer.valid[position] ? value : null);
    } else if (layer.kind === 'list') {
      const parents: LanceScanValue[] = new Array(layer.parentDomainSize);
      for (let parent = 0; parent < layer.parentDomainSize; parent += 1) {
        const start = layer.offsets[parent]!;
        const end = layer.offsets[parent + 1]!;
        if (start < 0 || end < start || end > values.length) {
          throw new LanceError('CORRUPT_FILE', 'Sparse planar List child range is invalid');
        }
        parents[parent] = layer.valid[parent] ? values.slice(start, end) : null;
      }
      values = parents;
    } else {
      const parents: LanceScanValue[] = new Array(layer.parentDomainSize);
      for (let parent = 0; parent < layer.parentDomainSize; parent += 1) {
        const start = parent * layer.dimension;
        const end = start + layer.dimension;
        if (end > values.length) {
          throw new LanceError('CORRUPT_FILE', 'Sparse planar FixedSizeList child range is invalid');
        }
        parents[parent] = layer.valid[parent] ? values.slice(start, end) : null;
      }
      values = parents;
    }
  }
  if (values.length !== structure.outerDomainSize) {
    throw new LanceError('CORRUPT_FILE', 'Sparse planar List values do not cover the outer row domain');
  }
  return values;
}

export function decodeListPage(
  page: LancePrimitiveLevelPage,
  listFields: readonly LanceManifest['fields'][number][],
  leafField: LanceManifest['fields'][number],
  options: {
    readonly mapEntriesStruct?: boolean;
    readonly decodeStructItems?: boolean;
    readonly structFields?: readonly LanceManifest['fields'][number][];
    readonly outerStructFields?: readonly LanceManifest['fields'][number][];
  } = {},
): readonly LanceScanValue[] {
  const sparseStructure = page.sparseStructure;
  if (sparseStructure !== undefined) {
    return decodeSparseListPage({
      numRows: page.numRows,
      layers: page.layers,
      items: page.items,
      sparseStructure,
      ...(page.valueFixedSizeListDimensions === undefined
        ? {}
        : { valueFixedSizeListDimensions: page.valueFixedSizeListDimensions }),
    }, listFields, leafField, options);
  }
  const depth = listFields.length;
  const structLayerCount = options.structFields?.length ?? 0;
  const mapEntryLayerCount = listFields.filter((field) => field.logicalType === 'map').length;
  const outerStructLayerCount = options.outerStructFields?.length ?? 0;
  const listLayerIndices = new Array<number>(depth);
  const mapEntryLayerIndices: number[] = [];
  let outerStructLayerIndex = 1 + structLayerCount;
  for (let listIndex = depth - 1; listIndex >= 0; listIndex -= 1) {
    if (listFields[listIndex]!.logicalType === 'map') {
      mapEntryLayerIndices.push(outerStructLayerIndex);
      outerStructLayerIndex += 1;
    }
    listLayerIndices[listIndex] = outerStructLayerIndex;
    outerStructLayerIndex += 1;
  }
  if (depth === 0 || depth > MAX_NESTED_REPEATED_FIELD_DEPTH ||
      (options.mapEntriesStruct && mapEntryLayerCount === 0) ||
      page.layers.length !== outerStructLayerIndex + outerStructLayerCount) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Nested list scan depth does not match its structural layers');
  }
  const leafLayer = page.layers[0]!;
  if (leafLayer !== 1 && leafLayer !== 3) {
    throw new LanceError('CORRUPT_FILE', 'Primitive list child nullability does not match its structural layer');
  }

  for (const layerIndex of mapEntryLayerIndices) {
    if (page.layers[layerIndex] !== 1) {
      throw new LanceError('CORRUPT_FILE', 'Map entry Struct does not match its all-valid structural layer');
    }
  }
  options.outerStructFields?.forEach((field, index) => {
    const layer = page.layers[outerStructLayerIndex + index];
    if (field.kind !== 'parent' || field.logicalType !== 'struct' || (layer !== 1 && layer !== 3)) {
      throw new LanceError('CORRUPT_FILE', 'Outer Struct nullability does not match its structural layer');
    }
  });
  if (options.structFields !== undefined) {
    options.structFields.forEach((_field, index) => {
      const layer = page.layers[index + 1]!;
      if (layer !== 1 && layer !== 3) {
        throw new LanceError('CORRUPT_FILE', 'List Struct field nullability does not match its structural layer');
      }
    });
  }
  const listLayers = listFields.map((_field, index) => page.layers[listLayerIndices[index]!]!);
  const childDefinitionLevels = leafLayer === 3 ? 1 : 0;
  const nullDefinitions = new Array<number | undefined>(depth);
  const emptyDefinitions = new Array<number | undefined>(depth);
  let childMaxDefinitionLevel = childDefinitionLevels +
    (options.structFields?.reduce((total, _field, index) =>
      total + (page.layers[index + 1] === 3 ? 1 : 0), 0) ?? 0);
  for (let listIndex = depth - 1; listIndex >= 0; listIndex -= 1) {
    const listLayer = listLayers[listIndex]!;
    if (![2, 4, 5, 6].includes(listLayer)) {
      throw new LanceError('CORRUPT_FILE', 'Nested list has an unknown structural layer');
    }
    if (listLayer === 4) nullDefinitions[listIndex] = childMaxDefinitionLevel + 1;
    else if (listLayer === 5) emptyDefinitions[listIndex] = childMaxDefinitionLevel + 1;
    else if (listLayer === 6) {
      nullDefinitions[listIndex] = childMaxDefinitionLevel + 1;
      emptyDefinitions[listIndex] = childMaxDefinitionLevel + 2;
    }
    childMaxDefinitionLevel += listLayer === 6 ? 2 : (listLayer === 4 || listLayer === 5 ? 1 : 0);
  }
  const outerStructDefinitionLevels = options.outerStructFields?.map((_field, index) =>
    page.layers[outerStructLayerIndex + index] === 3 ? 1 : 0) ?? [];
  const maximumDefinitionLevel = childMaxDefinitionLevel +
    outerStructDefinitionLevels.reduce<number>((total, level) => total + level, 0);
  const rows: LanceScanValue[] = [];
  const currentLists: (LanceScanValue[] | undefined)[] = new Array(depth);

  for (const item of page.items) {
    if (item.repetitionLevel < 0 || item.repetitionLevel > depth) {
      throw new LanceError('CORRUPT_FILE', 'List item has an invalid repetition level');
    }
    if (item.definitionLevel < 0 || item.definitionLevel > maximumDefinitionLevel) {
      throw new LanceError('CORRUPT_FILE', 'List item has an invalid definition level');
    }
    let markerDepth = -1;
    let markerValue: null | readonly LanceScanValue[] | undefined;
    for (let listIndex = depth - 1; listIndex >= 0; listIndex -= 1) {
      if (item.definitionLevel === nullDefinitions[listIndex]) {
        markerDepth = listIndex;
        markerValue = null;
        break;
      }
      if (item.definitionLevel === emptyDefinitions[listIndex]) {
        markerDepth = listIndex;
        markerValue = [];
        break;
      }
    }

    const structHidden = options.structFields?.some((field) =>
      !listStructFieldIsValid(page, item, field, options.structFields!)) ?? false;
    let maximumDefinitionBeforeOuterStruct = childMaxDefinitionLevel;
    let outerStructHidden = false;
    for (let index = 0; index < (options.outerStructFields?.length ?? 0); index += 1) {
      const layer = page.layers[outerStructLayerIndex + index]!;
      if (layer === 3 && item.definitionLevel > maximumDefinitionBeforeOuterStruct) {
        outerStructHidden = true;
      }
      if (layer === 3) maximumDefinitionBeforeOuterStruct += 1;
    }
    if ((markerDepth >= 0 && item.value !== undefined) ||
        (markerDepth < 0 && item.value === undefined && !structHidden && !outerStructHidden) ||
        (outerStructHidden && markerDepth >= 0)) {
      throw new LanceError('CORRUPT_FILE', 'List definition level does not identify a value or container marker');
    }

    const beginsRow = item.repetitionLevel === depth;
    if (outerStructHidden) {
      if (!beginsRow) {
        throw new LanceError('CORRUPT_FILE', 'Null outer Struct row does not begin a List row');
      }
      currentLists.fill(undefined);
      rows.push(null);
      continue;
    }
    if (markerDepth >= 0 && markerValue === null && !listFields[markerDepth]!.nullable) {
      throw new LanceError('CORRUPT_FILE', 'Null list value is not allowed by the schema');
    }
    if (beginsRow) {
      currentLists.fill(undefined);
      if (markerDepth === 0) {
        rows.push(markerValue!);
        continue;
      }
      const root: LanceScanValue[] = [];
      rows.push(root);
      currentLists[0] = root;
    } else if (rows.length === 0 || !Array.isArray(rows[rows.length - 1])) {
      throw new LanceError('CORRUPT_FILE', 'Nested list continuation has no parent row');
    }

    if (markerDepth === 0) {
      if (!beginsRow) throw new LanceError('CORRUPT_FILE', 'Outer list marker does not begin a row');
      continue;
    }

    for (let listIndex = 1; listIndex < depth; listIndex += 1) {
      const startsList = item.repetitionLevel >= depth - listIndex;
      if (markerDepth === listIndex) {
        if (!startsList) throw new LanceError('CORRUPT_FILE', 'Nested list marker does not begin a list value');
        const parent = currentLists[listIndex - 1];
        if (parent === undefined) throw new LanceError('CORRUPT_FILE', 'Nested list marker has no parent list');
        parent.push(markerValue!);
        currentLists.fill(undefined, listIndex);
        break;
      }
      if (startsList) {
        const parent = currentLists[listIndex - 1];
        if (parent === undefined) throw new LanceError('CORRUPT_FILE', 'Nested list value has no parent list');
        const nested: LanceScanValue[] = [];
        parent.push(nested);
        currentLists[listIndex] = nested;
        currentLists.fill(undefined, listIndex + 1);
      } else if (currentLists[listIndex] === undefined) {
        throw new LanceError('CORRUPT_FILE', 'List repetition level has no existing nested list');
      }
    }

    if (markerDepth > 0) continue;
    const leafList = currentLists[depth - 1];
    if (leafList === undefined || (item.value === undefined && !structHidden)) {
      throw new LanceError('CORRUPT_FILE', 'Primitive list item has no leaf list or value');
    }
    if (structLayerCount === 0 && item.value === null && !leafField.nullable) {
      throw new LanceError('CORRUPT_FILE', 'List contains null for a non-nullable leaf');
    }
    leafList.push(structLayerCount > 0 && (!options.mapEntriesStruct || options.decodeStructItems)
      ? decodeListStructValue(page, item, leafField, options.structFields!)
      : item.value ?? null);
  }
  if (BigInt(rows.length) !== page.numRows) {
    throw new LanceError('CORRUPT_FILE', 'Decoded list count does not match the page row count');
  }
  return rows;
}
