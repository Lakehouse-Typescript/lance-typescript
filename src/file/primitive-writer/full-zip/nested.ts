import { LanceError } from '../../../errors.js';
import { createFsstEncoder, type FsstEncoder } from '../../fsst.js';
import { concatBytes, encodeProtoBytes, encodeProtoUint } from '../../../protobuf/writer.js';
import { compressLanceBuffer, type LanceCompressionEncoders } from '../../compression.js';
import type { LanceFileVersion } from '../../footer.js';
import {
  isVariableWidthType, primitiveBitWidth, variableOffsetBits, type LanceRepDefLayer,
  type LancePrimitiveValue,
} from '../../primitive-reader.js';
import { MAX_NESTED_REPEATED_FIELD_DEPTH } from '../../../structure-limits.js';
import { PAGE_LAYOUT_TYPE, fsstCompressiveEncoding } from '../page-layout.js';
import type { LancePrimitiveColumnValue } from '../types.js';
import { fieldMetadataText, isNullType, isStructRecord } from '../fields.js';
import { makeNullRepeatedPage } from '../mini-block/list-values.js';
import type { WritableNestedPrimitivePath } from '../schema-types.js';
import { encodeScalar, encodeVariableScalar } from '../scalar.js';
import { makeConstantPage } from '../constant-page.js';
import { encodedMiniBlockPageSize } from '../mini-block/variable-dictionary.js';
import { fullZipRowIndexWidth } from './variable.js';
import {
  PLANAR_GENERAL_COMPRESSION_LEVEL_METADATA_KEY, PLANAR_GENERAL_COMPRESSION_METADATA_KEY,
  type PlanarGeneralCompressionSettings, planarGeneralCompressionCandidates,
} from '../planar/options.js';
import { planarGeneralCompressionEncoding } from '../tensor/compression.js';

export function makeNestedPrimitiveFullZipPage(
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
