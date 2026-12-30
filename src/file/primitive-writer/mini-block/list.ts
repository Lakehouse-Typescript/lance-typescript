import { appendValues } from '../../../append-values.js';
import { LanceError } from '../../../errors.js';
import { createFsstEncoder, type FsstEncoder } from '../../fsst.js';
import { concatBytes, encodeProtoBytes, encodeProtoUint } from '../../../protobuf/writer.js';
import type { LanceFieldDescriptor } from '../../descriptor.js';
import type { LanceFileVersion } from '../../footer.js';
import {
  isVariableWidthType, primitiveBitWidth, primitiveByteWidth, type LancePrimitiveValue,
} from '../../primitive-reader.js';
import { MAX_NESTED_REPEATED_FIELD_DEPTH } from '../../../structure-limits.js';
import { MAX_MINI_BLOCK_BYTES, PAGE_LAYOUT_TYPE, alignEight } from '../page-layout.js';
import type { LancePrimitiveColumnValue } from '../types.js';
import { fixedSizeListType, isNullType, isStructRecord } from '../fields.js';
import {
  type ListMiniBlockEvent, encodeListValueBuffer, listStructDefinitionLevel,
  makeNullRepeatedPage,
} from './list-values.js';
import { encodeVariableScalar } from '../scalar.js';
import { makeConstantPage } from '../constant-page.js';
import { encodeMiniBlockRleValueBufferCandidates } from './rle.js';
import { encodedMiniBlockPageSize } from './variable-dictionary.js';
import { makeNestedPrimitiveFullZipPage } from '../full-zip/nested.js';
import {
  encodeStableFixedSizeListValueBuffers, makeNullFixedSizeListFullZipPage,
  normalizeStableFixedSizeListValues, stableFixedSizeListCompression,
  stableFixedSizeListPlaceholderValue,
} from '../fixed-size-list.js';
import { planarByteStreamSplit } from '../planar/value-plane.js';
import { planarByteStreamSplitMode, planarByteStreamSplitShouldUse } from '../planar/options.js';

export function makeListMiniBlockPage(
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

export function makeListMiniBlockPages(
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
