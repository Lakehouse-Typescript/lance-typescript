import { LanceError } from '../../../errors.js';
import { concatBytes, encodeProtoBytes, encodeProtoUint } from '../../../protobuf/writer.js';
import type { LanceFieldDescriptor } from '../../descriptor.js';
import { compressLanceBuffer, type LanceCompressionEncoders } from '../../compression.js';
import { primitiveBitWidth } from '../../primitive-reader.js';
import { bytesEqual } from '../fields.js';
import { makeConstantPage } from '../constant-page.js';
import { planarByteStreamSplit } from '../planar/value-plane.js';
import {
  encodePlanarByteStreamSplitFrame, encodePlanarChunkedOutOfLineBuffer,
  planarChunkedPackedBitWidth,
} from '../planar/bitpacking.js';
import { makePlanarChunkedPrimitiveCandidates } from '../planar/chunk-candidates.js';
import { makePlanarChunkedRleCandidates } from '../planar/rle.js';
import {
  type PlanarDictionaryItemCandidate, lanceDictionaryCardinalityLimit,
  lanceDictionarySettings, planarAxisDeltaMode, planarByteStreamSplitShouldUse,
  planarDictionaryMeetsSizeRatio, planarDictionaryValuesCompressionSettings,
  planarGeneralCompressionSettings, planarPcodecSettings, planarUsesCurrentCodecs,
} from '../planar/options.js';
import { choosePlanarPage } from '../planar/page-size.js';
import { encodePlanarSparseValiditySet } from '../planar/sparse-structure.js';
import {
  encodePlanarFixedSizeListCompression, isPlanarAxisDeltaIntegerType,
  planarTensorScalarValues,
} from './shape.js';
import {
  encodePlanarAxisDeltaCompression, encodePlanarTensorInlineBitpackedBuffer,
  encodePlanarTensorShiftedBitpackedRow, planarAxisDeltaRow,
  planarTensorShiftedBitpackingParameters,
} from './bitpacking.js';
import { planarGeneralCompressionEncoding } from './compression.js';
import {
  type PlanarFixedSizeListDictionaryRow, type PlanarFixedSizeListDictionaryStructure,
  planarFixedSizeListDictionaryCandidateBuffers, planarFixedSizeListDictionaryRow,
} from './dictionary-rows.js';

function planarFixedSizeListDictionaryRleCandidate(
  rows: readonly PlanarFixedSizeListDictionaryRow[],
  dimensions: readonly number[],
  scalarBits: number,
  hasValidityLayers: readonly boolean[],
): PlanarDictionaryItemCandidate[] {
  if (![8, 16, 32, 64, 128, 256].includes(scalarBits) ||
      dimensions.length !== hasValidityLayers.length || rows.length === 0) {
    return [];
  }
  const widthBytes = scalarBits / 8;
  let scalarCountBig = 1n;
  for (const dimension of dimensions) scalarCountBig *= BigInt(dimension);
  const totalScalarCountBig = scalarCountBig * BigInt(rows.length);
  if (scalarCountBig > BigInt(Number.MAX_SAFE_INTEGER) ||
      totalScalarCountBig > BigInt(Number.MAX_SAFE_INTEGER)) {
    return [];
  }
  const scalarCount = Number(scalarCountBig);
  const totalScalarCount = Number(totalScalarCountBig);
  const rowByteLength = scalarCount * widthBytes;
  if (!Number.isSafeInteger(rowByteLength) || rows.some((row) => row.leafValues.byteLength !== rowByteLength)) {
    return [];
  }

  const validityBuffers: Uint8Array[] = [];
  let childCountPerRow = 1n;
  for (let layerIndex = 0; layerIndex < dimensions.length; layerIndex += 1) {
    childCountPerRow *= BigInt(dimensions[layerIndex]!);
    if (!hasValidityLayers[layerIndex]) continue;
    const childCountBig = childCountPerRow * BigInt(rows.length);
    if (childCountBig > BigInt(Number.MAX_SAFE_INTEGER)) return [];
    const childCount = Number(childCountBig);
    const bitmap = new Uint8Array(Math.ceil(childCount / 8));
    let position = 0;
    for (const row of rows) {
      const validity = row.validity[layerIndex]!;
      if (validity.length !== Number(childCountPerRow)) return [];
      for (const valid of validity) {
        if (valid) bitmap[Math.floor(position / 8)]! |= 1 << (position % 8);
        position += 1;
      }
    }
    validityBuffers.push(bitmap);
  }

  const runValues: Uint8Array[] = [];
  const runLengths: number[] = [];
  for (const row of rows) {
    for (let offset = 0; offset < row.leafValues.byteLength; offset += widthBytes) {
      const value = row.leafValues.subarray(offset, offset + widthBytes);
      const lastRun = runValues.length - 1;
      if (lastRun >= 0 && bytesEqual(runValues[lastRun]!, value)) {
        runLengths[lastRun]! += 1;
      } else {
        runValues.push(value.slice());
        runLengths.push(1);
      }
    }
  }
  if (runValues.length === 0 || runValues.length > totalScalarCount) return [];
  const runValuesEncoding = encodeProtoBytes(1, encodeProtoUint(1, BigInt(scalarBits)));
  const candidates: PlanarDictionaryItemCandidate[] = [];
  for (const runLengthBits of [8, 16, 32] as const) {
    const maxRunLength = runLengthBits === 32 ? 0xffff_ffff : (2 ** runLengthBits) - 1;
    const encodedRunValues: Uint8Array[] = [];
    const encodedRunLengths: number[] = [];
    for (let run = 0; run < runValues.length; run += 1) {
      let remaining = runLengths[run]!;
      while (remaining > maxRunLength) {
        encodedRunValues.push(runValues[run]!);
        encodedRunLengths.push(maxRunLength);
        remaining -= maxRunLength;
      }
      encodedRunValues.push(runValues[run]!);
      encodedRunLengths.push(remaining);
    }

    const runValuesBuffer = concatBytes(encodedRunValues);
    const runLengthWidth = runLengthBits / 8;
    const runLengthsBuffer = new Uint8Array(encodedRunLengths.length * runLengthWidth);
    const runLengthsView = new DataView(runLengthsBuffer.buffer);
    encodedRunLengths.forEach((length, index) => {
      const offset = index * runLengthWidth;
      if (runLengthBits === 8) runLengthsView.setUint8(offset, length);
      else if (runLengthBits === 16) runLengthsView.setUint16(offset, length, true);
      else runLengthsView.setUint32(offset, length, true);
    });
    const frameByteLength = 8 + runValuesBuffer.byteLength + runLengthsBuffer.byteLength;
    if (!Number.isSafeInteger(frameByteLength) || frameByteLength > 0xffff_ffff) continue;
    const rleFrame = new Uint8Array(frameByteLength);
    new DataView(rleFrame.buffer).setBigUint64(0, BigInt(runValuesBuffer.byteLength), true);
    rleFrame.set(runValuesBuffer, 8);
    rleFrame.set(runLengthsBuffer, 8 + runValuesBuffer.byteLength);

    const runLengthsEncoding = encodeProtoBytes(1, encodeProtoUint(1, BigInt(runLengthBits)));
    const rleEncoding = encodeProtoBytes(8, concatBytes([
      encodeProtoBytes(1, runValuesEncoding),
      encodeProtoBytes(2, runLengthsEncoding),
    ]));
    candidates.push({
      compression: encodePlanarFixedSizeListCompression(
        dimensions,
        scalarBits,
        rleEncoding,
        hasValidityLayers,
      ),
      buffer: concatBytes([...validityBuffers, rleFrame]),
    });
  }
  return candidates;
}

export function makePlanarFixedSizeListDictionaryPage(
  rows: readonly unknown[],
  field: LanceFieldDescriptor,
  dimensions: readonly number[],
  scalarType: string,
  compressionEncoders: LanceCompressionEncoders | undefined,
  rawPage: ReturnType<typeof makeConstantPage>,
  nestedStructure?: PlanarFixedSizeListDictionaryStructure,
): ReturnType<typeof makeConstantPage> | undefined {
  if (planarPcodecSettings(field, scalarType) !== undefined) return undefined;
  const settings = lanceDictionarySettings(field);
  const maxDictionaryItems = lanceDictionaryCardinalityLimit(rows.length, settings);
  if (rows.length < settings.minimumValues || maxDictionaryItems === 0) return undefined;
  const materializedRows = nestedStructure?.materialized ?? new Array<boolean>(rows.length).fill(true);
  if (materializedRows.length !== rows.length) {
    throw new LanceError('INTERNAL_ERROR', 'FixedSizeList dictionary materialization does not match its row domain');
  }

  const dictionaryRows: PlanarFixedSizeListDictionaryRow[] = [];
  const dictionaryIndices = new Map<string, number>();
  const indices = new Array<number>(rows.length).fill(0);
  let dictionaryByteLength = 0;
  const maxDictionaryBytes = 64 * 1024 * 1024;

  for (let rowIndex = 0; rowIndex < rows.length; rowIndex += 1) {
    const value = rows[rowIndex];
    if (!materializedRows[rowIndex]) continue;
    if (value === null) continue;
    if (value === undefined) {
      throw new LanceError('INVALID_ARGUMENT', `FixedSizeList field ${field.id} has an undefined row`);
    }
    const encoded = planarFixedSizeListDictionaryRow(value, dimensions, scalarType, field.id);
    let dictionaryIndex = dictionaryIndices.get(encoded.key);
    if (dictionaryIndex === undefined) {
      if (dictionaryRows.length >= maxDictionaryItems) return undefined;
      dictionaryByteLength += encoded.leafValues.byteLength +
        encoded.validityBuffers.reduce((size, buffer) => size + buffer.byteLength, 0);
      if (!Number.isSafeInteger(dictionaryByteLength) || dictionaryByteLength > maxDictionaryBytes) {
        return undefined;
      }
      dictionaryIndex = dictionaryRows.length;
      dictionaryIndices.set(encoded.key, dictionaryIndex);
      dictionaryRows.push(encoded);
    }
    indices[rowIndex] = dictionaryIndex;
  }
  if (dictionaryRows.length === 0) return undefined;

  const hasValidityLayers = dimensions.map((_, layerIndex) =>
    dictionaryRows.some((row) => row.validity[layerIndex]!.some((valid) => !valid)));
  const scalarBits = scalarType === 'bool' ? 1 : primitiveBitWidth(scalarType);
  const scalarCountBig = dimensions.reduce((count, dimension) => count * BigInt(dimension), 1n);
  if (scalarCountBig > BigInt(Number.MAX_SAFE_INTEGER)) return undefined;
  const scalarCount = Number(scalarCountBig);

  const dictionaryItemCandidates: PlanarDictionaryItemCandidate[] = [];
  const flatLeaf = encodeProtoBytes(1, encodeProtoUint(1, BigInt(scalarBits)));
  const flatBuffer = planarFixedSizeListDictionaryCandidateBuffers(
    dictionaryRows,
    hasValidityLayers,
    (bytes) => bytes,
  );
  if (flatBuffer !== undefined) {
    dictionaryItemCandidates.push({
      compression: encodePlanarFixedSizeListCompression(
        dimensions,
        scalarBits,
        flatLeaf,
        hasValidityLayers,
      ),
      buffer: flatBuffer,
    });
  }

  dictionaryItemCandidates.push(...planarFixedSizeListDictionaryRleCandidate(
    dictionaryRows,
    dimensions,
    scalarBits,
    hasValidityLayers,
  ));

  if (dictionaryRows.every((row) => row.allLeafValuesNull)) {
    const nullConstant = encodeProtoBytes(3, new Uint8Array(0));
    const buffer = planarFixedSizeListDictionaryCandidateBuffers(
      dictionaryRows,
      hasValidityLayers,
      () => new Uint8Array(0),
    );
    if (buffer !== undefined) {
      dictionaryItemCandidates.push({
        compression: encodePlanarFixedSizeListCompression(
          dimensions,
          scalarBits,
          nullConstant,
          hasValidityLayers,
        ),
        buffer,
      });
    }
  }

  if ((scalarBits === 16 || scalarBits === 32 || scalarBits === 64) &&
      planarByteStreamSplitShouldUse(
        field,
        planarTensorScalarValues(dictionaryRows.map((row) => row.leafValues), scalarBits),
        scalarBits,
      )) {
    const widthBits = scalarBits as 16 | 32 | 64;
    const byteStreamSplit = planarByteStreamSplit(widthBits);
    const buffer = planarFixedSizeListDictionaryCandidateBuffers(
      dictionaryRows,
      hasValidityLayers,
      (bytes) => encodePlanarByteStreamSplitFrame(bytes, widthBits),
    );
    if (buffer !== undefined) {
      dictionaryItemCandidates.push({
        compression: encodePlanarFixedSizeListCompression(
          dimensions,
          scalarBits,
          byteStreamSplit,
          hasValidityLayers,
        ),
        buffer,
      });
    }
  }

  if ([8, 16, 32, 64, 128].includes(scalarBits)) {
    const widthBits = scalarBits as 8 | 16 | 32 | 64 | 128;
    const packedBits = planarChunkedPackedBitWidth(
      dictionaryRows.map((row) => row.leafValues),
      widthBits,
    );
    if (packedBits !== undefined && packedBits < widthBits) {
      const outOfLine = encodeProtoBytes(4, concatBytes([
        encodeProtoUint(1, BigInt(widthBits)),
        encodeProtoBytes(3, encodeProtoBytes(1, encodeProtoUint(1, BigInt(packedBits)))),
      ]));
      const outOfLineBuffer = planarFixedSizeListDictionaryCandidateBuffers(
        dictionaryRows,
        hasValidityLayers,
        (bytes) => encodePlanarChunkedOutOfLineBuffer(bytes, scalarCount, widthBits, packedBits),
      );
      if (outOfLineBuffer !== undefined) {
        dictionaryItemCandidates.push({
          compression: encodePlanarFixedSizeListCompression(
            dimensions,
            scalarBits,
            outOfLine,
            hasValidityLayers,
          ),
          buffer: outOfLineBuffer,
        });
      }

      const inline = encodeProtoBytes(5, encodeProtoUint(1, BigInt(widthBits)));
      const inlineBuffer = planarFixedSizeListDictionaryCandidateBuffers(
        dictionaryRows,
        hasValidityLayers,
        (bytes) => encodePlanarTensorInlineBitpackedBuffer(bytes, widthBits, packedBits),
      );
      if (inlineBuffer !== undefined) {
        dictionaryItemCandidates.push({
          compression: encodePlanarFixedSizeListCompression(
            dimensions,
            scalarBits,
            inline,
            hasValidityLayers,
          ),
          buffer: inlineBuffer,
        });
      }
    }
  }

  if (scalarBits === 16 || scalarBits === 32 || scalarBits === 64) {
    const widthBits = scalarBits as 16 | 32 | 64;
    const scalarValues = planarTensorScalarValues(
      dictionaryRows.map((row) => row.leafValues),
      widthBits,
    );
    const shifted = planarUsesCurrentCodecs(field)
      ? planarTensorShiftedBitpackingParameters(scalarValues, widthBits) : undefined;
    if (shifted !== undefined) {
      const shiftedLeaf = encodeProtoBytes(20, concatBytes([
        encodeProtoUint(1, BigInt(widthBits)),
        encodeProtoUint(2, BigInt(shifted.packedBits)),
        encodeProtoUint(3, BigInt(shifted.trailingZeroBits)),
      ]));
      const shiftedBuffer = planarFixedSizeListDictionaryCandidateBuffers(
        dictionaryRows,
        hasValidityLayers,
        (bytes) => encodePlanarTensorShiftedBitpackedRow(
          bytes,
          widthBits,
          shifted.packedBits,
          shifted.trailingZeroBits,
        ),
      );
      if (shiftedBuffer !== undefined) {
        dictionaryItemCandidates.push({
          compression: encodePlanarFixedSizeListCompression(
            dimensions,
            scalarBits,
            shiftedLeaf,
            hasValidityLayers,
          ),
          buffer: shiftedBuffer,
          generalCompressionAllowed: false,
        });
      }
    }
  }

  const axisDeltaMode = planarAxisDeltaMode(field);
  const generalCompression = planarGeneralCompressionSettings(field);
  if ((axisDeltaMode.kind === 'on' ||
       (axisDeltaMode.kind === 'auto' && generalCompression !== undefined)) &&
    isPlanarAxisDeltaIntegerType(scalarType) && !hasValidityLayers.some(Boolean)) {
    const selectedAxis = axisDeltaMode.axis ?? dimensions.reduce((selected, dimension, index) =>
      dimension >= dimensions[selected]! ? index : selected, 0);
    const axisDeltaBuffer = planarFixedSizeListDictionaryCandidateBuffers(
      dictionaryRows,
      hasValidityLayers,
      (bytes) => planarAxisDeltaRow(bytes, dimensions, scalarType, selectedAxis),
    );
    if (axisDeltaBuffer !== undefined) {
      dictionaryItemCandidates.push({
        compression: encodePlanarAxisDeltaCompression(dimensions, scalarBits, selectedAxis),
        buffer: axisDeltaBuffer,
      });
    }
  }

  if (dictionaryItemCandidates.length === 0) return undefined;

  const dictionaryValuesCompression = planarDictionaryValuesCompressionSettings(field);
  if (dictionaryValuesCompression !== undefined && compressionEncoders !== undefined) {
    const encoder = dictionaryValuesCompression.scheme === 'lz4'
      ? compressionEncoders.lz4
      : compressionEncoders.zstd;
    if (encoder !== undefined) {
      for (const candidate of [...dictionaryItemCandidates]) {
        if (candidate.generalCompressionAllowed === false || candidate.buffer.byteLength === 0) continue;
        dictionaryItemCandidates.push({
          compression: planarGeneralCompressionEncoding(
            dictionaryValuesCompression.scheme,
            candidate.compression,
          ),
          buffer: compressLanceBuffer(
            compressionEncoders,
            dictionaryValuesCompression.scheme,
            candidate.buffer,
            dictionaryValuesCompression.level,
          ),
        });
      }
    }
  }

  const validRows = rows.map((row, index) => !materializedRows[index] || row !== null);
  const validity = encodePlanarSparseValiditySet(validRows);
  const sparseLayer = validity === undefined
    ? undefined
    : encodeProtoBytes(1, validity.payload);
  const sparseStructureLayers = [
    ...(nestedStructure?.layers ?? []),
    ...(sparseLayer === undefined ? [] : [sparseLayer]),
  ];
  const sparseStructure = concatBytes(
    sparseStructureLayers.map((layer) => encodeProtoBytes(1, layer)),
  );
  const indexValues = indices.map((index) => {
    const bytes = new Uint8Array(4);
    new DataView(bytes.buffer).setUint32(0, index, true);
    return bytes;
  });
  const indexField: LanceFieldDescriptor = { ...field, logicalType: 'uint32' };
  const packedIndexBits = planarChunkedPackedBitWidth(indexValues, 32);
  let best: ReturnType<typeof makeConstantPage> | undefined;
  for (const dictionaryItem of dictionaryItemCandidates) {
    const dictionary = {
      compression: dictionaryItem.compression,
      numItems: dictionaryRows.length,
    };
    const indexPages = makePlanarChunkedPrimitiveCandidates(
      indexField,
      indexValues,
      undefined,
      dictionary,
      sparseStructure,
      undefined,
      compressionEncoders,
    );
    if (packedIndexBits !== undefined) {
      indexPages.push(...makePlanarChunkedPrimitiveCandidates(
        indexField,
        indexValues,
        packedIndexBits,
        dictionary,
        sparseStructure,
        undefined,
        compressionEncoders,
      ));
    }
    indexPages.push(...makePlanarChunkedRleCandidates(
      indexField,
      indexValues,
      sparseStructure,
      dictionary,
      compressionEncoders,
    ));
    for (const indexPage of indexPages) {
      const candidate = {
        ...indexPage,
        numRows: nestedStructure?.numRows ?? BigInt(rows.length),
        buffers: [
          ...indexPage.buffers,
          dictionaryItem.buffer,
          ...(nestedStructure?.buffers ?? []),
          ...(validity?.buffer === undefined ? [] : [validity.buffer]),
        ],
      };
      best = best === undefined ? candidate : choosePlanarPage(best, candidate);
    }
  }
  return best !== undefined && planarDictionaryMeetsSizeRatio(best, rawPage, settings.sizeRatio)
    ? best
    : undefined;
}
