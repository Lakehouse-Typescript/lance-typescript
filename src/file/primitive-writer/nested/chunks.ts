import { createFsstEncoder } from '../../fsst.js';
import { concatBytes, encodeProtoBytes, encodeProtoUint } from '../../../protobuf/writer.js';
import type { LanceFieldDescriptor } from '../../descriptor.js';
import { compressLanceBuffer, type LanceCompressionEncoders } from '../../compression.js';
import { encodePcoFloatFile } from '../../pco-writer.js';
import {
  isVariableWidthType, primitiveBitWidth, variableOffsetBits, type LanceRepDefLayer,
} from '../../primitive-reader.js';
import { PLANAR_LAYOUT_TYPE, alignEight, fsstCompressiveEncoding } from '../page-layout.js';
import { makeConstantPage } from '../constant-page.js';
import { planarChunkedValueBuffer, planarChunkedValuePlane } from '../planar/value-plane.js';
import {
  type PlanarGeneralCompressionSettings, planarGeneralCompressionCandidates,
  planarPcodecSettings,
} from '../planar/options.js';
import { choosePlanarPage } from '../planar/page-size.js';
import { planarPcodecCompression } from '../tensor/shape.js';
import { planarGeneralCompressionEncoding } from '../tensor/compression.js';
import type { PlanarDenseZippedListEvent } from './zipped.js';
import { type PlanarDenseChunkedEvent, planarDenseChunkedEventRanges } from './events.js';
import { makePlanarDenseChunkedFixedSizeListNestedPage } from './fixed-size-list.js';

export function makePlanarDenseChunkedNestedPage(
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
