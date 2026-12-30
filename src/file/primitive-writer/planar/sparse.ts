import { LanceError } from '../../../errors.js';
import { createFsstEncoder } from '../../fsst.js';
import { concatBytes, encodeProtoBytes, encodeProtoUint } from '../../../protobuf/writer.js';
import type { LanceFieldDescriptor } from '../../descriptor.js';
import type { LanceCompressionEncoders } from '../../compression.js';
import { isVariableWidthType, primitiveBitWidth, variableOffsetBits } from '../../primitive-reader.js';
import { PLANAR_LAYOUT_TYPE } from '../page-layout.js';
import { bytesEqual } from '../fields.js';
import { makeConstantPage } from '../constant-page.js';
import { miniBlockDictionaryKey } from '../mini-block/variable-dictionary.js';
import { fullZipRowIndexWidth } from '../full-zip/variable.js';
import {
  makePlanarVariableBuffers, planarFixedLengthVariableByteLength,
  planarFixedLengthVariableGeneralZippedValuePlane,
  planarFixedLengthVariableZippedValuePlane, planarVariableConstantFits,
  planarVariableValuesFit, planarVariableZippedDescriptor, planarVariableZippedValuePlane,
} from './variable.js';
import { planarIndexedValuePlane, planarVariableConstantValuePlane } from './value-plane.js';
import { type PlanarGeneralCompressionSettings, planarUsesCurrentCodecs } from './options.js';
import { choosePlanarPage } from './page-size.js';

export function makeSparsePlanarPrimitivePage(
  field: LanceFieldDescriptor,
  encoded: readonly (Uint8Array | null)[],
  generalCompressionCandidates: readonly PlanarGeneralCompressionSettings[] = [],
  compressionEncoders?: LanceCompressionEncoders,
): ReturnType<typeof makeConstantPage> | undefined {
  const nullRows: bigint[] = [];
  const validRows: bigint[] = [];
  const validValues: Uint8Array[] = [];
  for (let row = 0; row < encoded.length; row += 1) {
    const value = encoded[row]!;
    if (value === null) nullRows.push(BigInt(row));
    else {
      validRows.push(BigInt(row));
      validValues.push(value);
    }
  }
  const useNullPositions = nullRows.length <= validRows.length;
  const positions = useNullPositions ? nullRows : validRows;
  const meaning = useNullPositions ? 1n : 2n;
  const variable = isVariableWidthType(field.logicalType);
  const bitsPerValue = variable ? undefined : field.logicalType === 'bool' ? 8 : primitiveBitWidth(field.logicalType);
  if (bitsPerValue !== undefined && (!Number.isSafeInteger(bitsPerValue) || bitsPerValue <= 0 ||
      bitsPerValue > 0xffff_ffff || bitsPerValue % 8 !== 0)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Lance 2.3 zipped primitive width must fit a byte-aligned uint32');
  }
  const valueWidth = bitsPerValue === undefined ? undefined : bitsPerValue / 8;
  const valuesEqual = validValues.length > 0 &&
    validValues.every((value) => bytesEqual(value, validValues[0]!));
  const allEqual = !variable && valuesEqual && validValues[0]!.byteLength <= 32;
  const repeatedVariableScalar = variable && valuesEqual &&
    planarVariableConstantFits(field.logicalType, validValues.length, validValues[0]!);
  const fixedLength = variable && !repeatedVariableScalar && planarUsesCurrentCodecs(field)
    ? planarFixedLengthVariableByteLength(field.logicalType, validValues)
    : undefined;
  const indexedDictionary: Uint8Array[] = [];
  const rowIndices: number[] = [];
  let indexedEstimate = Number.POSITIVE_INFINITY;
  if (variable && validValues.length > 0 && !repeatedVariableScalar &&
    planarVariableValuesFit(field.logicalType, validValues)) {
    const prefixBytes = variableOffsetBits(field.logicalType) / 8;
    const dictionaryIndices = new Map<string, number>();
    for (const value of encoded) {
      if (value === null) {
        rowIndices.push(0);
        continue;
      }
      const key = miniBlockDictionaryKey(value);
      let itemIndex = dictionaryIndices.get(key);
      if (itemIndex === undefined) {
        itemIndex = indexedDictionary.length;
        dictionaryIndices.set(key, itemIndex);
        indexedDictionary.push(value);
      }
      rowIndices.push(itemIndex);
    }
    const indexPayloadBytes = encoded.length * 4;
    const dictionaryDataBytes = indexedDictionary.reduce(
      (size, value) => size + prefixBytes + value.byteLength,
      0,
    );
    const dictionaryIndexBytes = (indexedDictionary.length + 1) *
      fullZipRowIndexWidth(dictionaryDataBytes);
    if (Number.isSafeInteger(indexPayloadBytes) && indexPayloadBytes <= 0xffff_ffff &&
      Number.isSafeInteger(dictionaryDataBytes) && Number.isSafeInteger(dictionaryIndexBytes)) {
      indexedEstimate = positions.length * 8 + indexPayloadBytes + dictionaryDataBytes + dictionaryIndexBytes + 96;
    }
  }
  let sparseValueBytes: number;
  let denseValueBytes: number;
  let sparseIndexBytes = 0;
  let denseIndexBytes = 0;
  let fixedSparseEstimate = Number.POSITIVE_INFINITY;
  let fixedDenseEstimate = Number.POSITIVE_INFINITY;
  if (variable) {
    const prefixBytes = variableOffsetBits(field.logicalType) / 8;
    const rawSparseValueBytes = validValues.reduce((size, value) => size + prefixBytes + value.byteLength, 0);
    const rawDenseValueBytes = encoded.reduce((size, value) =>
      size + (nullRows.length > 0 ? 1 : 0) + (value === null ? 0 : prefixBytes + value.byteLength), 0);
    sparseValueBytes = repeatedVariableScalar ? 0 : rawSparseValueBytes;
    denseValueBytes = repeatedVariableScalar
      ? encoded.length * (nullRows.length > 0 ? 1 : 0)
      : rawDenseValueBytes;
    if (!Number.isSafeInteger(sparseValueBytes) || !Number.isSafeInteger(denseValueBytes)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Lance 2.3 variable-width page exceeds the in-memory writer limit');
    }
    if (validValues.length > 0 && !repeatedVariableScalar) {
      sparseIndexBytes = (validValues.length + 1) * fullZipRowIndexWidth(sparseValueBytes);
    }
    if (!repeatedVariableScalar) {
      denseIndexBytes = (encoded.length + 1) * fullZipRowIndexWidth(denseValueBytes);
    }
    if (fixedLength !== undefined) {
      const fixedSparseBytes = validValues.length * fixedLength;
      const fixedDenseBytes = encoded.length * (fixedLength + (nullRows.length > 0 ? 1 : 0));
      const sparseEstimateWithFixedLength = positions.length * 8 + fixedSparseBytes + 64;
      if (Number.isSafeInteger(fixedSparseBytes) && fixedSparseBytes <= 0xffff_ffff &&
        Number.isSafeInteger(sparseEstimateWithFixedLength)) {
        fixedSparseEstimate = sparseEstimateWithFixedLength;
      }
      if (Number.isSafeInteger(fixedDenseBytes) && fixedDenseBytes <= 0xffff_ffff) {
        fixedDenseEstimate = fixedDenseBytes + 32;
      }
    }
  } else {
    sparseValueBytes = allEqual ? 0 : validValues.length * valueWidth!;
    denseValueBytes = encoded.length * (valueWidth! + 1);
  }
  const sparseEstimate = positions.length * 8 + sparseValueBytes + sparseIndexBytes + 64;
  const denseEstimate = Math.min(denseValueBytes + denseIndexBytes + 32, fixedDenseEstimate);
  const bestSparseEstimate = Math.min(sparseEstimate, fixedSparseEstimate);
  const useIndexedValues = indexedEstimate < bestSparseEstimate && indexedEstimate < denseEstimate;
  if (!useIndexedValues && bestSparseEstimate >= denseEstimate &&
      generalCompressionCandidates.length === 0) return undefined;

  const positionEncoding = positions.length === 0
    ? encodeProtoBytes(3, new Uint8Array(0))
    : encodeProtoBytes(1, encodeProtoUint(1, 64n));
  const validity = concatBytes([
    encodeProtoUint(1, meaning),
    encodeProtoBytes(2, positionEncoding),
    encodeProtoUint(3, BigInt(positions.length)),
  ]);
  const sparseLayer = encodeProtoBytes(1, validity);
  const structuralPlane = encodeProtoBytes(2, encodeProtoBytes(1, sparseLayer));
  const positionPayload = new Uint8Array(positions.length * 8);
  const positionView = new DataView(positionPayload.buffer);
  for (let index = 0; index < positions.length; index += 1) {
    positionView.setBigUint64(index * 8, positions[index]!, true);
  }

  let valuePlane: Uint8Array;
  const buffers: Uint8Array[] = [];
  if (validValues.length === 0) {
    valuePlane = encodeProtoBytes(4, new Uint8Array(0));
  } else if (allEqual) {
    valuePlane = encodeProtoBytes(3, encodeProtoBytes(1, validValues[0]!));
  } else if (useIndexedValues) {
    const indicesFlat = encodeProtoUint(1, 32n);
    const indexEncoding = encodeProtoBytes(1, indicesFlat);
    const itemsEncoding = planarVariableZippedDescriptor(indexedDictionary.length, field.logicalType);
    valuePlane = planarIndexedValuePlane(indexEncoding, itemsEncoding);
    const indicesPayload = new Uint8Array(rowIndices.length * 4);
    const indicesView = new DataView(indicesPayload.buffer);
    for (let row = 0; row < rowIndices.length; row += 1) {
      indicesView.setUint32(row * 4, rowIndices[row]!, true);
    }
    buffers.push(indicesPayload, ...makePlanarVariableBuffers(indexedDictionary, field.logicalType, 0));
  } else if (repeatedVariableScalar) {
    valuePlane = planarVariableConstantValuePlane(
      validValues.length,
      validValues[0]!,
    );
    buffers.push(new Uint8Array(0));
  } else if (variable) {
    valuePlane = planarVariableZippedValuePlane(validValues.length, field.logicalType);
    buffers.push(...makePlanarVariableBuffers(validValues, field.logicalType, 0));
  } else {
    const flat = encodeProtoUint(1, BigInt(bitsPerValue!));
    const compression = encodeProtoBytes(1, flat);
    const zipped = concatBytes([
      encodeProtoBytes(1, compression),
      encodeProtoUint(3, BigInt(bitsPerValue!)),
      encodeProtoUint(5, BigInt(validValues.length)),
      encodeProtoUint(6, BigInt(validValues.length)),
    ]);
    valuePlane = encodeProtoBytes(2, zipped);
    buffers.push(concatBytes(validValues));
  }
  if (positions.length > 0) buffers.push(positionPayload);
  let page: ReturnType<typeof makeConstantPage> = {
    numRows: BigInt(encoded.length),
    priority: 0n,
    typeUrl: PLANAR_LAYOUT_TYPE,
    encoding: concatBytes([
      encodeProtoBytes(1, structuralPlane),
      encodeProtoBytes(2, valuePlane),
    ]),
    buffers,
  };
  if (variable && validValues.length > 0 && !allEqual && !repeatedVariableScalar) {
    const fsstValues = useIndexedValues ? indexedDictionary : validValues;
    const fsst = createFsstEncoder(fsstValues);
    if (fsst !== undefined) {
      let compressedValuePlane: Uint8Array;
      let compressedBuffers: Uint8Array[];
      if (useIndexedValues) {
        compressedValuePlane = planarIndexedValuePlane(
          encodeProtoBytes(1, encodeProtoUint(1, 32n)),
          planarVariableZippedDescriptor(indexedDictionary.length, field.logicalType, 0, fsst),
        );
        const indicesPayload = new Uint8Array(rowIndices.length * 4);
        const indicesView = new DataView(indicesPayload.buffer);
        for (let row = 0; row < rowIndices.length; row += 1) {
          indicesView.setUint32(row * 4, rowIndices[row]!, true);
        }
        compressedBuffers = [
          indicesPayload,
          ...makePlanarVariableBuffers(indexedDictionary, field.logicalType, 0, fsst),
        ];
      } else {
        compressedValuePlane = planarVariableZippedValuePlane(validValues.length, field.logicalType, 0, fsst);
        compressedBuffers = [...makePlanarVariableBuffers(validValues, field.logicalType, 0, fsst)];
      }
      if (positions.length > 0) compressedBuffers.push(positionPayload);
      page = choosePlanarPage(page, {
        numRows: BigInt(encoded.length),
        priority: 0n,
        typeUrl: PLANAR_LAYOUT_TYPE,
        encoding: concatBytes([
          encodeProtoBytes(1, structuralPlane),
          encodeProtoBytes(2, compressedValuePlane),
        ]),
        buffers: compressedBuffers,
      });
    }
  }
  if (fixedLength !== undefined && validValues.length > 0 &&
    fixedSparseEstimate !== Number.POSITIVE_INFINITY) {
    const fixedValuePlane = planarFixedLengthVariableZippedValuePlane(
      validValues.length,
      field.logicalType,
      fixedLength,
    );
    const fixedBuffers = [concatBytes(validValues)];
    if (positions.length > 0) fixedBuffers.push(positionPayload);
    page = choosePlanarPage(page, {
      numRows: BigInt(encoded.length),
      priority: 0n,
      typeUrl: PLANAR_LAYOUT_TYPE,
      encoding: concatBytes([
        encodeProtoBytes(1, structuralPlane),
        encodeProtoBytes(2, fixedValuePlane),
      ]),
      buffers: fixedBuffers,
    });
  }
  if (variable && validValues.length > 0) {
    for (const generalCompression of generalCompressionCandidates) {
      let generalValuePlane: Uint8Array;
      let generalBuffers: Uint8Array[];
      if (useIndexedValues) {
        const indicesEncoding = encodeProtoBytes(1, encodeProtoUint(1, 32n));
        const itemsEncoding = planarVariableZippedDescriptor(
          indexedDictionary.length,
          field.logicalType,
          0,
          undefined,
          generalCompression,
        );
        generalValuePlane = planarIndexedValuePlane(indicesEncoding, itemsEncoding);
        const indicesPayload = new Uint8Array(rowIndices.length * 4);
        const indicesView = new DataView(indicesPayload.buffer);
        for (let row = 0; row < rowIndices.length; row += 1) {
          indicesView.setUint32(row * 4, rowIndices[row]!, true);
        }
        generalBuffers = [
          indicesPayload,
          ...makePlanarVariableBuffers(
            indexedDictionary,
            field.logicalType,
            0,
            undefined,
            generalCompression,
            compressionEncoders,
          ),
        ];
      } else {
        generalValuePlane = planarVariableZippedValuePlane(
          validValues.length,
          field.logicalType,
          0,
          undefined,
          generalCompression,
        );
        generalBuffers = [...makePlanarVariableBuffers(
          validValues,
          field.logicalType,
          0,
          undefined,
          generalCompression,
          compressionEncoders,
        )];
      }
      if (positions.length > 0) generalBuffers.push(positionPayload);
      page = choosePlanarPage(page, {
        numRows: BigInt(encoded.length),
        priority: 0n,
        typeUrl: PLANAR_LAYOUT_TYPE,
        encoding: concatBytes([
          encodeProtoBytes(1, structuralPlane),
          encodeProtoBytes(2, generalValuePlane),
        ]),
        buffers: generalBuffers,
      });
      if (fixedLength !== undefined) {
        const [fixedGeneralData, fixedGeneralIndex] = makePlanarVariableBuffers(
          validValues,
          field.logicalType,
          0,
          undefined,
          generalCompression,
          compressionEncoders,
        );
        const fixedGeneralValuePlane = planarFixedLengthVariableGeneralZippedValuePlane(
          validValues.length,
          field.logicalType,
          fixedLength,
          generalCompression,
        );
        const fixedGeneralBuffers = [fixedGeneralData, fixedGeneralIndex];
        if (positions.length > 0) fixedGeneralBuffers.push(positionPayload);
        page = choosePlanarPage(page, {
          numRows: BigInt(encoded.length),
          priority: 0n,
          typeUrl: PLANAR_LAYOUT_TYPE,
          encoding: concatBytes([
            encodeProtoBytes(1, structuralPlane),
            encodeProtoBytes(2, fixedGeneralValuePlane),
          ]),
          buffers: fixedGeneralBuffers,
        });
      }
    }
  }
  return page;
}
