import { LanceError } from '../../../errors.js';
import { createFsstEncoder } from '../../fsst.js';
import { concatBytes, encodeProtoBytes, encodeProtoUint } from '../../../protobuf/writer.js';
import type { LanceFieldDescriptor } from '../../descriptor.js';
import { compressLanceBuffer, type LanceCompressionEncoders } from '../../compression.js';
import {
  isVariableWidthType, primitiveBitWidth, primitiveByteWidth, variableOffsetBits,
  type LanceRepDefLayer, type LancePrimitiveValue,
} from '../../primitive-reader.js';
import { MAX_NESTED_REPEATED_FIELD_DEPTH } from '../../../structure-limits.js';
import { PLANAR_LAYOUT_TYPE, fsstCompressiveEncoding } from '../page-layout.js';
import type { LancePrimitiveColumnValue } from '../types.js';
import { fixedSizeListType, isNullType, isStructRecord } from '../fields.js';
import { encodeScalar, encodeVariableScalar } from '../scalar.js';
import { makeConstantPage } from '../constant-page.js';
import { normalizeStableFixedSizeListValues } from '../fixed-size-list.js';
import { planarVariableValuesFit } from '../planar/variable.js';
import {
  planarGeneralCompressionCandidates, planarPcodecSettings, planarUsesCurrentCodecs,
} from '../planar/options.js';
import { choosePlanarPage } from '../planar/page-size.js';
import { encodePlanarFixedSizeListCompression, planarTensorScalarValues } from '../tensor/shape.js';
import {
  encodePlanarTensorShiftedBitpackedRow, planarTensorShiftedBitpackingParameters,
} from '../tensor/bitpacking.js';
import {
  encodePlanarFullZipTensorOffsets, planarGeneralCompressionEncoding,
} from '../tensor/compression.js';
import {
  type PlanarFixedSizeListDictionaryRow, planarFixedSizeListDictionaryRow,
} from '../tensor/dictionary-rows.js';
import { makePlanarDenseChunkedNestedPage } from './chunks.js';

export interface PlanarDenseZippedListEvent {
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

export function makePlanarDenseNestedPage(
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
