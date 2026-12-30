import { LanceError } from '../../../errors.js';
import { concatBytes, encodeProtoBytes, encodeProtoUint } from '../../../protobuf/writer.js';
import type { LanceFieldDescriptor } from '../../descriptor.js';
import { compressLanceBuffer, type LanceCompressionEncoders } from '../../compression.js';
import { primitiveByteWidth } from '../../primitive-reader.js';
import { PLANAR_LAYOUT_TYPE } from '../page-layout.js';
import type { LancePrimitiveColumnValue } from '../types.js';
import { makeConstantPage } from '../constant-page.js';
import type { PlanarGeneralCompressionSettings } from '../planar/options.js';
import { encodePlanarSparseValiditySet } from '../planar/sparse-structure.js';
import { encodePlanarFullZipTensorOffsets, planarGeneralCompressionEncoding } from './compression.js';

export function makePlanarSparseTensorZippedPage(
  rows: readonly LancePrimitiveColumnValue[],
  field: LanceFieldDescriptor,
  dimensions: readonly number[],
  scalarType: string,
  materializedRows: readonly Uint8Array[],
  valueCompression: Uint8Array,
  generalCompression?: PlanarGeneralCompressionSettings,
  compressionEncoders?: LanceCompressionEncoders,
  variableFrameAddressing = false,
): ReturnType<typeof makeConstantPage> {
  const valid = rows.map((row) => row !== null);
  if (valid.some((isValid) => !isValid) && !field.nullable) {
    throw new LanceError('INVALID_ARGUMENT', `FixedSizeList field ${field.id} is not nullable`);
  }
  const validity = encodePlanarSparseValiditySet(valid, true);
  const structuralLayer = validity === undefined ? undefined : encodeProtoBytes(1, validity.payload);
  const sparseStructure = structuralLayer === undefined
    ? new Uint8Array(0)
    : encodeProtoBytes(1, structuralLayer);
  const structuralPlane = encodeProtoBytes(2, sparseStructure);
  const elementCount = dimensions.reduce((product, dimension) => product * BigInt(dimension), 1n);
  const rawFrameBytes = scalarType === 'bool'
    ? (elementCount + 7n) / 8n
    : elementCount * BigInt(primitiveByteWidth(scalarType));
  if (rawFrameBytes <= 0n) {
    throw new LanceError('INTERNAL_ERROR', 'FixedSizeList tensor frame must have a positive width');
  }

  let valueFrames = materializedRows;
  if (generalCompression !== undefined) {
    valueFrames = materializedRows.map((value) => compressLanceBuffer(
      compressionEncoders,
      generalCompression.scheme,
      value,
      generalCompression.level,
    ));
  }

  let zipped: Uint8Array;
  let valueBuffers: readonly Uint8Array[];
  const compression = generalCompression === undefined
    ? valueCompression
    : planarGeneralCompressionEncoding(generalCompression.scheme, valueCompression);
  if (generalCompression === undefined && !variableFrameAddressing) {
    const frameLength = valueFrames[0]?.byteLength ?? Number(rawFrameBytes);
    if (!Number.isSafeInteger(frameLength) || frameLength <= 0 || frameLength * 8 > 0xffff_ffff ||
      valueFrames.some((frame) => frame.byteLength !== frameLength)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'FixedSizeList tensor frame width exceeds the Zipped limit');
    }
    zipped = concatBytes([
      encodeProtoBytes(1, compression),
      encodeProtoUint(3, BigInt(frameLength) * 8n),
      encodeProtoUint(5, BigInt(valueFrames.length)),
      encodeProtoUint(6, BigInt(valueFrames.length)),
    ]);
    valueBuffers = [concatBytes(valueFrames)];
  } else {
    const frames: Uint8Array[] = [];
    const offsets = [0];
    let totalBytes = 0;
    for (const frame of valueFrames) {
      if (frame.byteLength > 0xffff_ffff) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'FixedSizeList tensor frame exceeds the 32-bit offset range');
      }
      const lengthPrefix = new Uint8Array(4);
      new DataView(lengthPrefix.buffer).setUint32(0, frame.byteLength, true);
      frames.push(lengthPrefix, frame);
      totalBytes += lengthPrefix.byteLength + frame.byteLength;
      if (!Number.isSafeInteger(totalBytes) || totalBytes > 0xffff_ffff) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'FixedSizeList tensor frames exceed the 32-bit page limit');
      }
      offsets.push(totalBytes);
    }
    const payload = concatBytes(frames);
    const rowOffsets = encodePlanarFullZipTensorOffsets(offsets, payload.byteLength);
    zipped = concatBytes([
      encodeProtoBytes(1, compression),
      encodeProtoUint(4, 32n),
      encodeProtoUint(5, BigInt(valueFrames.length)),
      encodeProtoUint(6, BigInt(valueFrames.length)),
    ]);
    valueBuffers = [payload, rowOffsets];
  }
  const valuePlane = encodeProtoBytes(2, zipped);
  const pageBuffers = [
    ...valueBuffers,
    ...(validity?.buffer === undefined ? [] : [validity.buffer]),
  ];
  return {
    numRows: BigInt(rows.length),
    priority: 0n,
    typeUrl: PLANAR_LAYOUT_TYPE,
    encoding: concatBytes([
      encodeProtoBytes(1, structuralPlane),
      encodeProtoBytes(2, valuePlane),
    ]),
    buffers: pageBuffers,
  };
}
