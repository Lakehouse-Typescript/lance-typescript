import { LanceError } from '../../../errors.js';
import { createFsstEncoder } from '../../fsst.js';
import { concatBytes, encodeProtoBytes, encodeProtoUint } from '../../../protobuf/writer.js';
import type { LanceFieldDescriptor } from '../../descriptor.js';
import type { LanceCompressionEncoders } from '../../compression.js';
import {
  isVariableWidthType, primitiveBitWidth, type LancePrimitiveValue,
} from '../../primitive-reader.js';
import { PLANAR_LAYOUT_TYPE } from '../page-layout.js';
import { bytesEqual, isNullType } from '../fields.js';
import { encodeScalar, encodeVariableScalar } from '../scalar.js';
import { makeConstantPage, splitConstantPage } from '../constant-page.js';
import {
  makePlanarVariableBuffers, planarFixedLengthVariableByteLength,
  planarFixedLengthVariableGeneralZippedValuePlane,
  planarFixedLengthVariableZippedValuePlane, planarVariableConstantFits,
  planarVariableZippedValuePlane, planarZipLevels,
} from './variable.js';
import { planarVariableConstantValuePlane } from './value-plane.js';
import { planarChunkedPackedBitWidth } from './bitpacking.js';
import { makePlanarChunkedPcodecPage, makePlanarChunkedPrimitivePage } from './chunks.js';
import {
  makePlanarChunkedByteStreamSplitCandidates, makePlanarChunkedPrimitiveCandidates,
} from './chunk-candidates.js';
import { makePlanarChunkedRleCandidates } from './rle.js';
import {
  planarGeneralCompressionCandidates, planarPcodecSettings, planarUsesCurrentCodecs,
} from './options.js';
import { makePlanarChunkedAlpCandidates } from './alp-pages.js';
import { makePlanarChunkedIntegerBitpackingPage } from './integer.js';
import { makePlanarChunkedDictionaryPage } from './dictionary.js';
import { choosePlanarPage } from './page-size.js';
import { makeSparsePlanarPrimitivePage } from './sparse.js';
import type { LanceColumnWriteInputShape } from '../column-pages.js';

export function makePlanarFlatColumnPages(
  field: LanceFieldDescriptor,
  values: readonly LancePrimitiveValue[],
  compressionEncoders?: LanceCompressionEncoders,
): LanceColumnWriteInputShape {
  if (values.length === 0) return { pages: [] };
  if (isNullType(field.logicalType)) {
    if (values.some((value) => value !== null)) {
      throw new LanceError('INVALID_ARGUMENT', 'Null fields can contain only null values');
    }
    const structure = encodeProtoBytes(1, encodeProtoBytes(1, new Uint8Array(0)));
    const valuePlane = encodeProtoBytes(2, encodeProtoBytes(4, new Uint8Array(0)));
    return {
      pages: splitConstantPage({
        numRows: BigInt(values.length),
        priority: 0n,
        typeUrl: PLANAR_LAYOUT_TYPE,
        encoding: concatBytes([structure, valuePlane]),
        buffers: [],
      }),
    };
  }
  const hasNullValue = values.some((value) => value === null);
  if (hasNullValue && !field.nullable) {
    throw new LanceError('INVALID_ARGUMENT', `Field ${field.id} is not nullable`);
  }

  const variable = isVariableWidthType(field.logicalType);
  const encoded = values.map((value) => value === null
    ? null
    : variable ? encodeVariableScalar(value, field.logicalType) : encodeScalar(value, field.logicalType));
  const generalCompressionCandidates = variable
    ? planarGeneralCompressionCandidates(
      field,
      encoded.filter((value): value is Uint8Array => value !== null),
      compressionEncoders,
    )
    : [];
  const rows = BigInt(values.length);
  const hasNull = encoded.some((value) => value === null);
  const pcodecSettings = planarPcodecSettings(field, field.logicalType);
  if (pcodecSettings !== undefined) {
    const denseStructure = encodeProtoUint(1, hasNull ? 3n : 1n);
    const structure = encodeProtoBytes(1, denseStructure);
    const first = encoded[0]!;
    if (!hasNull && first !== null && first.byteLength <= 32 &&
      encoded.every((value) => value !== null && bytesEqual(value, first))) {
      const valuePlane = encodeProtoBytes(3, encodeProtoBytes(1, first));
      return {
        pages: splitConstantPage({
          numRows: rows,
          priority: 0n,
          typeUrl: PLANAR_LAYOUT_TYPE,
          encoding: concatBytes([encodeProtoBytes(1, structure), encodeProtoBytes(2, valuePlane)]),
          buffers: [],
        }),
      };
    }
    const flatChunked = makePlanarChunkedPrimitivePage(field, encoded);
    const pcodec = makePlanarChunkedPcodecPage(
      field,
      encoded,
      field.logicalType,
      pcodecSettings.width,
      pcodecSettings.compressionLevel,
    );
    const selected = pcodec === undefined ? flatChunked : choosePlanarPage(flatChunked, pcodec);
    return { pages: [selected] };
  }
  const fsst = variable
    ? createFsstEncoder(encoded.filter((value): value is Uint8Array => value !== null))
    : undefined;
  let sparseCandidate: ReturnType<typeof makeConstantPage> | undefined;
  let denseChunkedCandidate: ReturnType<typeof makeConstantPage> | undefined;
  const bestChunkedCandidate = (): ReturnType<typeof makeConstantPage> => {
    if (denseChunkedCandidate !== undefined) return denseChunkedCandidate;
    for (const candidate of makePlanarChunkedPrimitiveCandidates(
      field,
      encoded,
      undefined,
      undefined,
      undefined,
      undefined,
      compressionEncoders,
    )) {
      denseChunkedCandidate = denseChunkedCandidate === undefined
        ? candidate
        : choosePlanarPage(denseChunkedCandidate, candidate);
    }
    for (const candidate of makePlanarChunkedByteStreamSplitCandidates(
      field,
      encoded,
      undefined,
      compressionEncoders,
    )) {
      denseChunkedCandidate = choosePlanarPage(denseChunkedCandidate!, candidate);
    }
    if (fsst !== undefined) {
      for (const candidate of makePlanarChunkedPrimitiveCandidates(
        field,
        encoded,
        undefined,
        undefined,
        undefined,
        fsst,
        compressionEncoders,
      )) {
        denseChunkedCandidate = choosePlanarPage(denseChunkedCandidate!, candidate);
      }
    }
    const widthBits = variable || field.logicalType === 'bool'
      ? undefined
      : primitiveBitWidth(field.logicalType);
    if (widthBits !== undefined) {
      const packedBits = planarChunkedPackedBitWidth(encoded, widthBits);
      if (packedBits !== undefined) {
        for (const candidate of makePlanarChunkedPrimitiveCandidates(
          field,
          encoded,
          packedBits,
          undefined,
          undefined,
          undefined,
          compressionEncoders,
        )) {
          denseChunkedCandidate = choosePlanarPage(denseChunkedCandidate!, candidate);
        }
      }
    }
    const dictionaryCandidate = makePlanarChunkedDictionaryPage(
      field,
      encoded,
      undefined,
      compressionEncoders,
    );
    if (dictionaryCandidate !== undefined) {
      denseChunkedCandidate = choosePlanarPage(denseChunkedCandidate!, dictionaryCandidate);
    }
    for (const rleCandidate of makePlanarChunkedRleCandidates(
      field,
      encoded,
      undefined,
      undefined,
      compressionEncoders,
    )) {
      denseChunkedCandidate = choosePlanarPage(denseChunkedCandidate!, rleCandidate);
    }
    const integerBitpackingCandidate = makePlanarChunkedIntegerBitpackingPage(field, encoded);
    if (integerBitpackingCandidate !== undefined) {
      denseChunkedCandidate = choosePlanarPage(denseChunkedCandidate!, integerBitpackingCandidate);
    }
    for (const alpCandidate of makePlanarChunkedAlpCandidates(field, encoded, compressionEncoders)) {
      denseChunkedCandidate = choosePlanarPage(denseChunkedCandidate!, alpCandidate);
    }
    return denseChunkedCandidate!;
  };
  if (hasNull) {
    sparseCandidate = makeSparsePlanarPrimitivePage(
      field,
      encoded,
      generalCompressionCandidates,
      compressionEncoders,
    );
    if (sparseCandidate !== undefined && generalCompressionCandidates.length === 0 && !variable) {
      return { pages: [choosePlanarPage(sparseCandidate, bestChunkedCandidate())] };
    }
  }
  const layers = [hasNull ? 3n : 1n];
  const denseStructure = concatBytes(layers.map((layer) => encodeProtoUint(1, layer)));
  const structure = encodeProtoBytes(1, denseStructure);
  const first = encoded[0]!;
  const nonNullEncoded = encoded.filter((value): value is Uint8Array => value !== null);
  if (!variable && !hasNull && first !== null && first.byteLength <= 32 &&
    encoded.every((value) => value !== null && bytesEqual(value, first))) {
    const constant = encodeProtoBytes(1, first);
    const valuePlane = encodeProtoBytes(3, constant);
    return {
      pages: splitConstantPage({
        numRows: rows,
        priority: 0n,
        typeUrl: PLANAR_LAYOUT_TYPE,
        encoding: concatBytes([encodeProtoBytes(1, structure), encodeProtoBytes(2, valuePlane)]),
        buffers: [],
      }),
    };
  }

  const repeatedVariableScalar = variable && nonNullEncoded.length > 0 &&
    nonNullEncoded.every((value) => bytesEqual(value, nonNullEncoded[0]!)) &&
    planarVariableConstantFits(field.logicalType, nonNullEncoded.length, nonNullEncoded[0]!);
  if (repeatedVariableScalar) {
    const controlWordBytes = hasNull ? 1 : 0;
    const controls = new Uint8Array(values.length * controlWordBytes);
    if (hasNull) {
      for (let row = 0; row < values.length; row += 1) {
        controls[row] = encoded[row] === null ? 1 : 0;
      }
    }
    const valuePlane = planarVariableConstantValuePlane(
      values.length,
      nonNullEncoded[0]!,
      hasNull ? 1 : 0,
      true,
    );
    return {
      pages: [{
        numRows: rows,
        priority: 0n,
        typeUrl: PLANAR_LAYOUT_TYPE,
        encoding: concatBytes([encodeProtoBytes(1, structure), encodeProtoBytes(2, valuePlane)]),
        buffers: [controls],
      }],
    };
  }

  const chunkedCandidate = bestChunkedCandidate();

  if (variable) {
    const [data, index] = makePlanarVariableBuffers(encoded, field.logicalType, hasNull ? 1 : 0);
    const valuePlane = planarVariableZippedValuePlane(values.length, field.logicalType, hasNull ? 1 : 0, undefined, undefined, true);
    const zippedPage = {
        numRows: rows,
        priority: 0n,
        typeUrl: PLANAR_LAYOUT_TYPE,
        encoding: concatBytes([encodeProtoBytes(1, structure), encodeProtoBytes(2, valuePlane)]),
        buffers: [data, index],
      };
    let selected = choosePlanarPage(zippedPage, chunkedCandidate);
    if (fsst !== undefined) {
      const [compressedData, compressedIndex] = makePlanarVariableBuffers(
        encoded,
        field.logicalType,
        hasNull ? 1 : 0,
        fsst,
      );
      const compressedValuePlane = planarVariableZippedValuePlane(
        values.length,
        field.logicalType,
        hasNull ? 1 : 0,
        fsst,
        undefined,
        true,
      );
      selected = choosePlanarPage(selected, {
        numRows: rows,
        priority: 0n,
        typeUrl: PLANAR_LAYOUT_TYPE,
        encoding: concatBytes([
          encodeProtoBytes(1, structure),
          encodeProtoBytes(2, compressedValuePlane),
        ]),
        buffers: [compressedData, compressedIndex],
      });
    }
    for (const generalCompression of generalCompressionCandidates) {
      const [generalData, generalIndex] = makePlanarVariableBuffers(
        encoded,
        field.logicalType,
        hasNull ? 1 : 0,
        undefined,
        generalCompression,
        compressionEncoders,
      );
      const generalValuePlane = planarVariableZippedValuePlane(
        values.length,
        field.logicalType,
        hasNull ? 1 : 0,
        undefined,
        generalCompression,
        true,
      );
      selected = choosePlanarPage(selected, {
        numRows: rows,
        priority: 0n,
        typeUrl: PLANAR_LAYOUT_TYPE,
        encoding: concatBytes([
          encodeProtoBytes(1, structure),
          encodeProtoBytes(2, generalValuePlane),
        ]),
        buffers: [generalData, generalIndex],
      });
    }
    const fixedLength = planarUsesCurrentCodecs(field)
      ? planarFixedLengthVariableByteLength(field.logicalType, nonNullEncoded)
      : undefined;
    if (fixedLength !== undefined) {
      const controlWordBytes = hasNull ? 1 : 0;
      const rowStride = controlWordBytes + fixedLength;
      const bufferLength = values.length * rowStride;
      if (Number.isSafeInteger(bufferLength) && bufferLength <= 0xffff_ffff) {
        const fixedLengthData = new Uint8Array(bufferLength);
        for (let row = 0; row < values.length; row += 1) {
          const value = encoded[row]!;
          const offset = row * rowStride;
          if (controlWordBytes > 0) fixedLengthData[offset] = value === null ? 1 : 0;
          if (value !== null) fixedLengthData.set(value, offset + controlWordBytes);
        }
        const fixedLengthValuePlane = planarFixedLengthVariableZippedValuePlane(
          values.length,
          field.logicalType,
          fixedLength,
          hasNull ? 1 : 0,
          true,
        );
        selected = choosePlanarPage(selected, {
          numRows: rows,
          priority: 0n,
          typeUrl: PLANAR_LAYOUT_TYPE,
          encoding: concatBytes([
            encodeProtoBytes(1, structure),
            encodeProtoBytes(2, fixedLengthValuePlane),
          ]),
          buffers: [fixedLengthData],
        });
      }
      for (const generalCompression of generalCompressionCandidates) {
        const [generalData, generalIndex] = makePlanarVariableBuffers(
          encoded,
          field.logicalType,
          hasNull ? 1 : 0,
          undefined,
          generalCompression,
          compressionEncoders,
        );
        const generalValuePlane = planarFixedLengthVariableGeneralZippedValuePlane(
          values.length,
          field.logicalType,
          fixedLength,
          generalCompression,
          hasNull ? 1 : 0,
          true,
        );
        selected = choosePlanarPage(selected, {
          numRows: rows,
          priority: 0n,
          typeUrl: PLANAR_LAYOUT_TYPE,
          encoding: concatBytes([
            encodeProtoBytes(1, structure),
            encodeProtoBytes(2, generalValuePlane),
          ]),
          buffers: [generalData, generalIndex],
        });
      }
    }
    if (sparseCandidate !== undefined) {
      selected = choosePlanarPage(selected, sparseCandidate);
    }
    return { pages: [selected] };
  }

  const bitsPerValue = field.logicalType === 'bool' ? 8 : primitiveBitWidth(field.logicalType);
  if (!Number.isSafeInteger(bitsPerValue) || bitsPerValue <= 0 ||
      bitsPerValue > 0xffff_ffff || bitsPerValue % 8 !== 0) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Lance 2.3 zipped primitive width must fit a byte-aligned uint32');
  }
  const valueWidth = bitsPerValue / 8;
  const controlWordBytes = hasNull ? 1 : 0;
  const rowStride = controlWordBytes + valueWidth;
  const bufferLength = values.length * rowStride;
  if (!Number.isSafeInteger(bufferLength) || bufferLength > 0xffff_ffff) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Lance 2.3 primitive page exceeds the in-memory writer limit');
  }
  const flat = encodeProtoUint(1, BigInt(bitsPerValue));
  const compression = encodeProtoBytes(1, flat);
  const zipped = concatBytes([
    encodeProtoBytes(1, compression),
    ...planarZipLevels(hasNull ? 1 : 0, true),
    encodeProtoUint(3, BigInt(bitsPerValue)),
    encodeProtoUint(5, rows),
    encodeProtoUint(6, rows),
  ]);
  const valuePlane = encodeProtoBytes(2, zipped);
  const data = new Uint8Array(bufferLength);
  const view = new DataView(data.buffer);
  for (let row = 0; row < values.length; row += 1) {
    const value = encoded[row]!;
    let offset = row * rowStride;
    if (hasNull) {
      view.setUint8(offset, value === null ? 1 : 0);
      offset += 1;
    }
    if (value !== null) data.set(value, offset);
  }
  const zippedPage = {
      numRows: rows,
      priority: 0n,
      typeUrl: PLANAR_LAYOUT_TYPE,
      encoding: concatBytes([encodeProtoBytes(1, structure), encodeProtoBytes(2, valuePlane)]),
      buffers: [data],
    };
  return { pages: [choosePlanarPage(zippedPage, chunkedCandidate)] };
}
