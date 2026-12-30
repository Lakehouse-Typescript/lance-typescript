import { LanceError } from '../../../errors.js';
import { concatBytes, encodeProtoBytes, encodeProtoUint } from '../../../protobuf/writer.js';
import type { LanceFieldDescriptor } from '../../descriptor.js';
import type { LanceCompressionEncoders } from '../../compression.js';
import { isVariableWidthType, primitiveBitWidth, primitiveByteWidth } from '../../primitive-reader.js';
import type { LancePrimitiveColumnValue } from '../types.js';
import { bytesEqual, isNullType } from '../fields.js';
import { makeConstantPage } from '../constant-page.js';
import { planarByteStreamSplit } from '../planar/value-plane.js';
import {
  encodePlanarByteStreamSplitFrame, encodePlanarChunkedOutOfLineBuffer,
  planarChunkedPackedBitWidth,
} from '../planar/bitpacking.js';
import { makePlanarChunkedPcodecPage } from '../planar/chunks.js';
import {
  planarAxisDeltaMode, planarByteStreamSplitShouldUse, planarGeneralCompressionSettings,
  planarPcodecSettings, planarUsesCurrentCodecs,
} from '../planar/options.js';
import { choosePlanarPage } from '../planar/page-size.js';
import {
  encodePlanarFixedSizeListCompression, flattenPlanarTensorValue,
  isPlanarAxisDeltaIntegerType, packPlanarTensorBooleans, planarFixedSizeListShape,
  planarTensorScalarValues,
} from './shape.js';
import {
  encodePlanarAxisDeltaCompression, encodePlanarTensorInlineBitpackedBuffer,
  encodePlanarTensorShiftedBitpackedRow, planarAxisDeltaRow,
  planarTensorShiftedBitpackingParameters,
} from './bitpacking.js';
import { makePlanarSparseTensorZippedPage } from './sparse.js';
import { planarFixedSizeListDictionaryRow } from './dictionary-rows.js';
import { planarTensorRleCandidates } from './rle.js';
import { makePlanarFixedSizeListDictionaryPage } from './dictionary.js';
import { makePlanarChunkedFixedSizeListAlpCandidates } from './alp.js';

export function makePlanarFixedSizeListPage(
  rows: readonly LancePrimitiveColumnValue[],
  field: LanceFieldDescriptor,
  rawPage: ReturnType<typeof makeConstantPage>,
  compressionEncoders?: LanceCompressionEncoders,
): ReturnType<typeof makeConstantPage> {
  const { dimensions, scalarType } = planarFixedSizeListShape(field.logicalType);
  if (isNullType(scalarType) || isVariableWidthType(scalarType)) return rawPage;
  const scalarBits = primitiveBitWidth(scalarType);

  const pcodecSettings = planarPcodecSettings(field, scalarType);
  if (pcodecSettings !== undefined) {
    const rowsForPcodec: Array<Uint8Array | null> = [];
    for (const row of rows) {
      if (row === null) {
        if (!field.nullable) {
          throw new LanceError('INVALID_ARGUMENT', `FixedSizeList field ${field.id} is not nullable`);
        }
        rowsForPcodec.push(null);
        continue;
      }
      const flattened = flattenPlanarTensorValue(row, dimensions, scalarType, field.id);
      if (flattened === undefined) return rawPage;
      rowsForPcodec.push(flattened);
    }
    const pcodec = makePlanarChunkedPcodecPage(
      field,
      rowsForPcodec,
      scalarType,
      pcodecSettings.width,
      pcodecSettings.compressionLevel,
      dimensions,
    );
    let selected = pcodec === undefined ? rawPage : choosePlanarPage(rawPage, pcodec);
    return selected;
  }

  const useCurrentCodecs = planarUsesCurrentCodecs(field);
  const mode = planarAxisDeltaMode(field);
  const generalCompression = planarGeneralCompressionSettings(field);
  const shouldConsiderAxisDelta = mode.kind === 'on' ||
    (mode.kind === 'auto' && generalCompression !== undefined);
  if (mode.kind === 'on' && !isPlanarAxisDeltaIntegerType(scalarType)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'AxisDelta requires an integer FixedSizeList tensor');
  }
  if (shouldConsiderAxisDelta && dimensions.length > 7) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'AxisDelta supports up to seven FixedSizeList dimensions');
  }
  if (generalCompression !== undefined && compressionEncoders === undefined) {
    throw new LanceError(
      'UNSUPPORTED_FEATURE',
      `Writing ${generalCompression.scheme} FixedSizeList tensor frames requires a compression encoder`,
    );
  }
  const valid: boolean[] = [];
  const flattenedRows: Uint8Array[] = [];
  let hasChildValidity = false;
  for (const row of rows) {
    if (row === null) {
      if (!field.nullable) {
        throw new LanceError('INVALID_ARGUMENT', `FixedSizeList field ${field.id} is not nullable`);
      }
      valid.push(false);
      continue;
    }
    valid.push(true);
    const flattened = flattenPlanarTensorValue(row, dimensions, scalarType, field.id);
    if (flattened === undefined) hasChildValidity = true;
    else flattenedRows.push(scalarType === 'bool' ? packPlanarTensorBooleans(flattened) : flattened);
  }
  if (scalarType === 'bool') return rawPage;
  if (hasChildValidity) {
    if (mode.kind === 'on') {
      throw new LanceError('UNSUPPORTED_FEATURE', 'AxisDelta does not support null tensor elements');
    }
    const encodedRows = rows
      .filter((row): row is Exclude<LancePrimitiveColumnValue, null> => row !== null)
      .map((row) => planarFixedSizeListDictionaryRow(row, dimensions, scalarType, field.id));
    const hasValidityLayers = dimensions.map((_, layerIndex) =>
      encodedRows.some((row) => row.validity[layerIndex]!.some((valid) => !valid)));
    const flatLeaf = encodeProtoBytes(1, encodeProtoUint(1, BigInt(primitiveBitWidth(scalarType))));
    const flatRows = encodedRows.map((row) => concatBytes([
      ...row.validityBuffers.filter((_, index) => hasValidityLayers[index]),
      row.leafValues,
    ]));
    let best = rawPage;
    const considerChildValidityCodec = (
      frameRows: readonly Uint8Array[],
      leafCodec: Uint8Array,
      allowGeneral = true,
      allowDirect = true,
      allowVariableAddressing = false,
    ): void => {
      const frameLength = frameRows[0]?.byteLength ?? 0;
      const fixedFrameLength = frameRows.every((frame) => frame.byteLength === frameLength);
      const compression = encodePlanarFixedSizeListCompression(
        dimensions,
        scalarBits,
        leafCodec,
        hasValidityLayers,
      );
      if (allowDirect && fixedFrameLength && frameLength > 0 && frameLength * 8 <= 0xffff_ffff) {
        best = choosePlanarPage(best, makePlanarSparseTensorZippedPage(
          rows,
          field,
          dimensions,
          scalarType,
          frameRows,
          compression,
        ));
      }
      if (allowGeneral && generalCompression !== undefined &&
          frameRows.every((frame) => frame.byteLength <= 0xffff_ffff)) {
        best = choosePlanarPage(best, makePlanarSparseTensorZippedPage(
          rows,
          field,
          dimensions,
          scalarType,
          frameRows,
          compression,
          generalCompression,
          compressionEncoders,
        ));
      }
      if (allowVariableAddressing && frameRows.every((frame) => frame.byteLength <= 0xffff_ffff)) {
        best = choosePlanarPage(best, makePlanarSparseTensorZippedPage(
          rows,
          field,
          dimensions,
          scalarType,
          frameRows,
          compression,
          undefined,
          undefined,
          true,
        ));
      }
    };
    considerChildValidityCodec(flatRows, flatLeaf);
    if (!useCurrentCodecs) return best;

    let constantValue: Uint8Array | undefined;
    let hasValidLeaf = false;
    let hasConstantLeafValues = true;
    const scalarWidth = scalarType === 'bool' ? 1 : primitiveByteWidth(scalarType);
    for (const row of encodedRows) {
      const leafValidity = row.validity.at(-1)!;
      for (let index = 0; index < leafValidity.length; index += 1) {
        if (!leafValidity[index]) continue;
        hasValidLeaf = true;
        const value = scalarType === 'bool'
          ? Uint8Array.of((row.leafValues[Math.floor(index / 8)]! & (1 << (index % 8))) === 0 ? 0 : 1)
          : row.leafValues.subarray(index * scalarWidth, (index + 1) * scalarWidth);
        if (constantValue === undefined) constantValue = value.slice();
        else if (!bytesEqual(constantValue, value)) hasConstantLeafValues = false;
      }
    }
    if (!hasValidLeaf) {
      const nullConstant = encodeProtoBytes(3, new Uint8Array(0));
      const nullConstantRows = encodedRows.map((row) => concatBytes(
        row.validityBuffers.filter((_, index) => hasValidityLayers[index]),
      ));
      considerChildValidityCodec(nullConstantRows, nullConstant);
    } else if (hasConstantLeafValues && constantValue !== undefined) {
      const constantLeaf = encodeProtoBytes(3, encodeProtoBytes(1, constantValue));
      const constantRows = encodedRows.map((row) => concatBytes(
        row.validityBuffers.filter((_, index) => hasValidityLayers[index]),
      ));
      considerChildValidityCodec(constantRows, constantLeaf);
    }

    if ([8, 16, 32, 64, 128].includes(scalarBits)) {
      const widthBits = scalarBits as 8 | 16 | 32 | 64 | 128;
      const scalarValues = planarTensorScalarValues(
        encodedRows.map((row) => row.leafValues),
        widthBits,
      );
      const packedBits = planarChunkedPackedBitWidth(scalarValues, widthBits);
      const scalarCountBig = dimensions.reduce((count, dimension) => count * BigInt(dimension), 1n);
      if (packedBits !== undefined && scalarCountBig <= BigInt(Number.MAX_SAFE_INTEGER)) {
        const scalarCount = Number(scalarCountBig);
        const outOfLineLeaf = encodeProtoBytes(4, concatBytes([
          encodeProtoUint(1, BigInt(widthBits)),
          encodeProtoBytes(3, encodeProtoBytes(1, encodeProtoUint(1, BigInt(packedBits)))),
        ]));
        const outOfLineRows = encodedRows.map((row) => concatBytes([
          ...row.validityBuffers.filter((_, index) => hasValidityLayers[index]),
          encodePlanarChunkedOutOfLineBuffer(row.leafValues, scalarCount, widthBits, packedBits),
        ]));
        considerChildValidityCodec(outOfLineRows, outOfLineLeaf);

        const inlineLeaf = encodeProtoBytes(5, encodeProtoUint(1, BigInt(widthBits)));
        const inlineRows = encodedRows.map((row) => concatBytes([
          ...row.validityBuffers.filter((_, index) => hasValidityLayers[index]),
          encodePlanarTensorInlineBitpackedBuffer(row.leafValues, widthBits, packedBits),
        ]));
        considerChildValidityCodec(inlineRows, inlineLeaf, true, false);
      }
    }

    if (scalarBits === 16 || scalarBits === 32 || scalarBits === 64) {
      const widthBits = scalarBits as 16 | 32 | 64;
      const scalarValues = planarTensorScalarValues(
        encodedRows.map((row) => row.leafValues),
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
        const shiftedRows = encodedRows.map((row) => concatBytes([
          ...row.validityBuffers.filter((_, index) => hasValidityLayers[index]),
          encodePlanarTensorShiftedBitpackedRow(
            row.leafValues,
            widthBits,
            shifted.packedBits,
            shifted.trailingZeroBits,
          ),
        ]));
        considerChildValidityCodec(shiftedRows, shiftedLeaf, false, false, true);
      }
    }

    for (const candidate of planarTensorRleCandidates(
      encodedRows.map((row) => row.leafValues),
      scalarBits,
    )) {
      const rleRows = encodedRows.map((row, index) => concatBytes([
        ...row.validityBuffers.filter((_, layerIndex) => hasValidityLayers[layerIndex]),
        candidate.frames[index]!,
      ]));
      considerChildValidityCodec(rleRows, candidate.leafEncoding);
    }

    if (generalCompression !== undefined) {
      if ((scalarBits === 16 || scalarBits === 32 || scalarBits === 64) &&
          planarByteStreamSplitShouldUse(
            field,
            planarTensorScalarValues(encodedRows.map((row) => row.leafValues), scalarBits),
            scalarBits,
          )) {
        const widthBits = scalarBits as 16 | 32 | 64;
        const byteStreamSplitLeaf = planarByteStreamSplit(widthBits);
        const byteStreamSplitRows = encodedRows.map((row) => concatBytes([
          ...row.validityBuffers.filter((_, index) => hasValidityLayers[index]),
          encodePlanarByteStreamSplitFrame(row.leafValues, widthBits),
        ]));
        const byteStreamSplitCompression = encodePlanarFixedSizeListCompression(
          dimensions,
          scalarBits,
          byteStreamSplitLeaf,
          hasValidityLayers,
        );
        best = choosePlanarPage(best, makePlanarSparseTensorZippedPage(
          rows,
          field,
          dimensions,
          scalarType,
          byteStreamSplitRows,
          byteStreamSplitCompression,
          generalCompression,
          compressionEncoders,
        ));
      }
    }
    const dictionaryPage = makePlanarFixedSizeListDictionaryPage(
      rows,
      field,
      dimensions,
      scalarType,
      compressionEncoders,
      rawPage,
    );
    if (dictionaryPage !== undefined) best = choosePlanarPage(best, dictionaryPage);
    for (const alpCandidate of makePlanarChunkedFixedSizeListAlpCandidates(
      rows,
      field,
      dimensions,
      scalarType,
      compressionEncoders,
    )) {
      best = choosePlanarPage(best, alpCandidate);
    }
    return best;
  }
  const rootNullCount = valid.reduce((count, isValid) => count + (isValid ? 0 : 1), 0);
  if (rootNullCount > 0 && !field.nullable) {
    throw new LanceError('INVALID_ARGUMENT', `FixedSizeList field ${field.id} is not nullable`);
  }
  if (mode.kind === 'on') {
    const selectedAxis = mode.axis;
    const axisDelta = encodePlanarAxisDeltaCompression(dimensions, scalarBits, selectedAxis);
    return makePlanarSparseTensorZippedPage(
      rows,
      field,
      dimensions,
      scalarType,
      flattenedRows.map((value) => planarAxisDeltaRow(value, dimensions, scalarType, selectedAxis)),
      axisDelta,
      generalCompression,
      compressionEncoders,
    );
  }

  let best = rawPage;
  const consider = (
    frameRows: readonly Uint8Array[],
    leafCodec: Uint8Array,
    allowGeneral: boolean = true,
    allowDirect: boolean = true,
    allowVariableAddressing: boolean = false,
  ): void => {
    const directFrameLength = frameRows[0]?.byteLength ?? Number(
      scalarType === 'bool'
        ? (dimensions.reduce((product, dimension) => product * BigInt(dimension), 1n) + 7n) / 8n
        : dimensions.reduce((product, dimension) => product * BigInt(dimension), 1n) *
          BigInt(primitiveByteWidth(scalarType)),
    );
    const fixedFrameLength = frameRows.every((frame) => frame.byteLength === directFrameLength);
    const valueCompression = encodePlanarFixedSizeListCompression(dimensions, scalarBits, leafCodec);
    if (allowDirect && fixedFrameLength && directFrameLength > 0 && directFrameLength * 8 <= 0xffff_ffff) {
      const directCandidate = makePlanarSparseTensorZippedPage(
        rows,
        field,
        dimensions,
        scalarType,
        frameRows,
        valueCompression,
      );
      best = choosePlanarPage(best, directCandidate);
    }
    if (allowGeneral && generalCompression !== undefined) {
      const generalCandidate = makePlanarSparseTensorZippedPage(
        rows,
        field,
        dimensions,
        scalarType,
        frameRows,
        valueCompression,
        generalCompression,
        compressionEncoders,
      );
      best = choosePlanarPage(best, generalCandidate);
    }
    if (allowVariableAddressing) {
      const offsetCandidate = makePlanarSparseTensorZippedPage(
        rows,
        field,
        dimensions,
        scalarType,
        frameRows,
        valueCompression,
        undefined,
        undefined,
        true,
      );
      best = choosePlanarPage(best, offsetCandidate);
    }
  };

  const flatLeaf = encodeProtoBytes(1, encodeProtoUint(1, BigInt(scalarBits)));
  consider(flattenedRows, flatLeaf);
  if (!useCurrentCodecs) return best;

  for (const candidate of planarTensorRleCandidates(flattenedRows, scalarBits)) {
    consider(candidate.frames, candidate.leafEncoding);
  }

  if (generalCompression !== undefined &&
      (scalarBits === 16 || scalarBits === 32 || scalarBits === 64) &&
      planarByteStreamSplitShouldUse(
        field,
        planarTensorScalarValues(flattenedRows, scalarBits),
        scalarBits,
      )) {
    const widthBits = scalarBits as 16 | 32 | 64;
    const byteStreamSplitRows = flattenedRows.map((value) =>
      encodePlanarByteStreamSplitFrame(value, widthBits));
    const byteStreamSplitLeaf = planarByteStreamSplit(widthBits);
    consider(byteStreamSplitRows, byteStreamSplitLeaf);
  }

  if ([8, 16, 32, 64, 128].includes(scalarBits)) {
    const widthBits = scalarBits as 8 | 16 | 32 | 64 | 128;
    const scalarValues = planarTensorScalarValues(flattenedRows, widthBits);
    const packedBits = planarChunkedPackedBitWidth(scalarValues, widthBits);
    if (packedBits === undefined) {
      throw new LanceError('INTERNAL_ERROR', 'FixedSizeList bitpacking width is unsupported');
    }
    const scalarCount = dimensions.reduce((product, dimension) => product * dimension, 1);
    if (Number.isSafeInteger(scalarCount)) {
      const outOfLineRows = flattenedRows.map((value) => encodePlanarChunkedOutOfLineBuffer(
        value,
        scalarCount,
        widthBits,
        packedBits,
      ));
      const outOfLineLeaf = encodeProtoBytes(4, concatBytes([
        encodeProtoUint(1, BigInt(widthBits)),
        encodeProtoBytes(3, encodeProtoBytes(1, encodeProtoUint(1, BigInt(packedBits)))),
      ]));
      consider(outOfLineRows, outOfLineLeaf);

      const inlineRows = flattenedRows.map((value) => encodePlanarTensorInlineBitpackedBuffer(
        value,
        widthBits,
        packedBits,
      ));
      const inlineLeaf = encodeProtoBytes(5, encodeProtoUint(1, BigInt(widthBits)));
      consider(inlineRows, inlineLeaf, true, false);
    }

    const shifted = planarUsesCurrentCodecs(field)
      ? planarTensorShiftedBitpackingParameters(scalarValues, widthBits) : undefined;
    if (shifted !== undefined) {
      const shiftedWidth = widthBits as 16 | 32 | 64;
      const shiftedRows = flattenedRows.map((value) => encodePlanarTensorShiftedBitpackedRow(
        value,
        shiftedWidth,
        shifted.packedBits,
        shifted.trailingZeroBits,
      ));
      const shiftedLeaf = encodeProtoBytes(20, concatBytes([
        encodeProtoUint(1, BigInt(shiftedWidth)),
        encodeProtoUint(2, BigInt(shifted.packedBits)),
        encodeProtoUint(3, BigInt(shifted.trailingZeroBits)),
      ]));
      consider(shiftedRows, shiftedLeaf, false, false, true);
    }
  }

  if (shouldConsiderAxisDelta && isPlanarAxisDeltaIntegerType(scalarType)) {
    const selectedAxis = mode.axis ?? dimensions.reduce((selected, dimension, index) =>
      dimension >= dimensions[selected]! ? index : selected, 0);
    const axisDelta = encodePlanarAxisDeltaCompression(dimensions, scalarBits, selectedAxis);
    const axisRows = flattenedRows.map((value) =>
      planarAxisDeltaRow(value, dimensions, scalarType, selectedAxis));
    const directAxisCandidate = makePlanarSparseTensorZippedPage(
      rows,
      field,
      dimensions,
      scalarType,
      axisRows,
      axisDelta,
    );
    best = choosePlanarPage(best, directAxisCandidate);
    if (generalCompression !== undefined) {
      const generalAxisCandidate = makePlanarSparseTensorZippedPage(
        rows,
        field,
        dimensions,
        scalarType,
        axisRows,
        axisDelta,
        generalCompression,
        compressionEncoders,
      );
      best = choosePlanarPage(best, generalAxisCandidate);
    }
  }

  const dictionaryPage = makePlanarFixedSizeListDictionaryPage(
    rows,
    field,
    dimensions,
    scalarType,
    compressionEncoders,
    rawPage,
  );
  if (dictionaryPage !== undefined) best = choosePlanarPage(best, dictionaryPage);
  for (const alpCandidate of makePlanarChunkedFixedSizeListAlpCandidates(
    rows,
    field,
    dimensions,
    scalarType,
    compressionEncoders,
  )) {
    best = choosePlanarPage(best, alpCandidate);
  }

  return best;
}
