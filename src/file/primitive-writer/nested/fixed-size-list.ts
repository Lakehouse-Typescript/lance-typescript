import { LanceError } from '../../../errors.js';
import { concatBytes, encodeProtoBytes, encodeProtoUint } from '../../../protobuf/writer.js';
import type { LanceFieldDescriptor } from '../../descriptor.js';
import { compressLanceBuffer, type LanceCompressionEncoders } from '../../compression.js';
import { encodePcoFloatFile } from '../../pco-writer.js';
import { primitiveBitWidth, primitiveByteWidth, type LanceRepDefLayer } from '../../primitive-reader.js';
import { PLANAR_LAYOUT_TYPE, alignEight } from '../page-layout.js';
import { makeConstantPage } from '../constant-page.js';
import { planarChunkedValuePlane } from '../planar/value-plane.js';
import {
  type PlanarGeneralCompressionSettings, planarGeneralCompressionCandidates,
  planarPcodecSettings,
} from '../planar/options.js';
import { choosePlanarPage } from '../planar/page-size.js';
import { encodePlanarFixedSizeListCompression, planarPcodecCompression } from '../tensor/shape.js';
import { planarGeneralCompressionEncoding } from '../tensor/compression.js';
import type { PlanarFixedSizeListDictionaryRow } from '../tensor/dictionary-rows.js';
import type { PlanarDenseZippedListEvent } from './zipped.js';
import { type PlanarDenseChunkedEvent, planarDenseChunkedEventRanges } from './events.js';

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

export function makePlanarDenseChunkedFixedSizeListNestedPage(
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
