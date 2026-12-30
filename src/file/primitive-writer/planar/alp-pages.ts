import { LanceError } from '../../../errors.js';
import { concatBytes, encodeProtoBytes, encodeProtoUint } from '../../../protobuf/writer.js';
import type { LanceFieldDescriptor } from '../../descriptor.js';
import { compressLanceBuffer, type LanceCompressionEncoders } from '../../compression.js';
import { PLANAR_LAYOUT_TYPE, alignEight } from '../page-layout.js';
import { makeConstantPage } from '../constant-page.js';
import { planarChunkedValueBuffer, planarChunkedValuePlane } from './value-plane.js';
import { planarChunkedGeneralCompressionSettings } from './chunk-settings.js';
import { type PlanarAlpBuffers, planarAlpChunk } from './alp.js';
import { type PlanarGeneralCompressionSettings, planarAlpShouldScan } from './options.js';
import { planarGeneralCompressionEncoding } from '../tensor/compression.js';

export function makePlanarChunkedAlpValueBuffers(
  logicalType: string,
  values: readonly (Uint8Array | null)[],
  valueBits: 32 | 64,
  hasDefinition: boolean,
  generalCompression?: PlanarGeneralCompressionSettings,
  compressionEncoders?: LanceCompressionEncoders,
): readonly [Uint8Array, Uint8Array] {
  const metadata: Uint8Array[] = [];
  const chunks: Uint8Array[] = [];
  let rowOffset = 0;

  while (rowOffset < values.length) {
    const chunkCount = Math.min(1024, values.length - rowOffset);
    const chunkValues = values.slice(rowOffset, rowOffset + chunkCount);
    const definition = hasDefinition ? new Uint8Array(chunkCount * 2) : undefined;
    if (definition !== undefined) {
      const definitionView = new DataView(definition.buffer);
      for (let index = 0; index < chunkCount; index += 1) {
        definitionView.setUint16(index * 2, chunkValues[index] === null ? 1 : 0, true);
      }
    }

    const flatValueBuffer = planarChunkedValueBuffer(chunkValues, logicalType);
    const encodedBuffers = planarAlpChunk(flatValueBuffer, valueBits);
    const storedBuffers: PlanarAlpBuffers = generalCompression === undefined
      ? encodedBuffers
      : [
        compressLanceBuffer(
          compressionEncoders,
          generalCompression.scheme,
          encodedBuffers[0],
          generalCompression.level,
        ),
        encodedBuffers[1],
        encodedBuffers[2],
        encodedBuffers[3],
      ];
    const headerLength = 2 + (definition === undefined ? 0 : 2) + storedBuffers.length * 4;
    const headerEnd = alignEight(headerLength);
    const bufferOffsets: number[] = [];
    let chunkLength = alignEight(headerEnd + (definition?.byteLength ?? 0));
    for (const buffer of storedBuffers) {
      bufferOffsets.push(chunkLength);
      chunkLength = alignEight(chunkLength + buffer.byteLength);
    }
    if (!Number.isSafeInteger(chunkLength) || chunkLength > 0x8000_0000 ||
      storedBuffers.some((buffer) => buffer.byteLength > 0xffff_ffff) ||
      (definition?.byteLength ?? 0) > 0xffff) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Planar ALP block exceeds its physical size limit');
    }

    const chunk = new Uint8Array(chunkLength);
    chunk.fill(0xfe);
    const chunkView = new DataView(chunk.buffer);
    chunkView.setUint16(0, definition === undefined ? 0 : chunkCount, true);
    let sizeOffset = 2;
    if (definition !== undefined) {
      chunkView.setUint16(sizeOffset, definition.byteLength, true);
      sizeOffset += 2;
    }
    for (const buffer of storedBuffers) {
      chunkView.setUint32(sizeOffset, buffer.byteLength, true);
      sizeOffset += 4;
    }
    if (definition !== undefined) chunk.set(definition, headerEnd);
    for (let index = 0; index < storedBuffers.length; index += 1) {
      chunk.set(storedBuffers[index]!, bufferOffsets[index]!);
    }

    const isLast = rowOffset + chunkCount === values.length;
    const countCode = isLast ? 0 : Math.log2(chunkCount);
    const word = (chunkLength / 8 - 1) * 16 + countCode;
    if (!Number.isSafeInteger(word) || word > 0xffff_ffff) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Planar ALP metadata word exceeds its 32-bit range');
    }
    const metadataWord = new Uint8Array(4);
    new DataView(metadataWord.buffer).setUint32(0, word, true);
    metadata.push(metadataWord);
    chunks.push(chunk);
    rowOffset += chunkCount;
  }

  return [concatBytes(metadata), concatBytes(chunks)];
}

function makePlanarChunkedAlpPage(
  field: LanceFieldDescriptor,
  values: readonly (Uint8Array | null)[],
  generalCompression?: PlanarGeneralCompressionSettings,
  compressionEncoders?: LanceCompressionEncoders,
): ReturnType<typeof makeConstantPage> | undefined {
  const valueBits = field.logicalType === 'float' ? 32 : field.logicalType === 'double' ? 64 : undefined;
  if (values.length === 0 || valueBits === undefined) return undefined;
  if (!planarAlpShouldScan(field, planarChunkedValueBuffer(values, field.logicalType), valueBits)) return undefined;

  const valueCompression = encodeProtoBytes(17, encodeProtoUint(1, BigInt(valueBits)));
  const compression = generalCompression === undefined
    ? valueCompression
    : planarGeneralCompressionEncoding(generalCompression.scheme, valueCompression);
  const hasDefinition = values.some((value) => value === null);
  const valuePlane = planarChunkedValuePlane(compression, values.length, hasDefinition, undefined, 4);
  const denseStructure = encodeProtoUint(1, hasDefinition ? 3n : 1n);
  const structure = encodeProtoBytes(1, denseStructure);
  const [metadata, chunkData] = makePlanarChunkedAlpValueBuffers(
    field.logicalType,
    values,
    valueBits,
    hasDefinition,
    generalCompression,
    compressionEncoders,
  );

  return {
    numRows: BigInt(values.length),
    priority: 0n,
    typeUrl: PLANAR_LAYOUT_TYPE,
    encoding: concatBytes([encodeProtoBytes(1, structure), encodeProtoBytes(2, valuePlane)]),
    buffers: [metadata, chunkData],
  };
}

export function makePlanarChunkedAlpCandidates(
  field: LanceFieldDescriptor,
  values: readonly (Uint8Array | null)[],
  compressionEncoders: LanceCompressionEncoders | undefined,
): ReturnType<typeof makeConstantPage>[] {
  const direct = makePlanarChunkedAlpPage(field, values);
  if (direct === undefined) return [];
  const candidates = [direct];
  const generalCompression = planarChunkedGeneralCompressionSettings(field, compressionEncoders);
  if (generalCompression !== undefined) {
    const candidate = makePlanarChunkedAlpPage(field, values, generalCompression, compressionEncoders);
    if (candidate !== undefined) candidates.push(candidate);
  }
  return candidates;
}
