import { LanceError } from '../../../errors.js';
import { concatBytes, encodeProtoBytes, encodeProtoUint } from '../../../protobuf/writer.js';
import type { LanceFileVersion } from '../../footer.js';
import { primitiveBitWidth } from '../../primitive-reader.js';
import { alignEight, maxChunkItems } from '../page-layout.js';
import { planarByteStreamSplit } from '../planar/value-plane.js';
import { encodePlanarFastLanesBlock } from '../planar/bitpacking.js';

export interface MiniBlockFixedWidthValueCodec {
  readonly encoding: Uint8Array;
  readonly maxItemsPerChunk?: number;
  readonly encodeChunk: (startIndex: number, itemCount: number) => Uint8Array;
}

export function encodeMiniBlockInlineBitpackedIndices(
  indices: Uint32Array,
  startIndex: number,
  itemCount: number,
  packedBits: number,
): Uint8Array {
  if (packedBits < 0 || packedBits > 32) {
    throw new LanceError('INTERNAL_ERROR', 'Mini-block dictionary index width is invalid');
  }
  const blocks: Uint8Array[] = [];
  for (let blockStart = 0; blockStart < itemCount; blockStart += 1024) {
    const block = Array.from({ length: 1024 }, () => 0n);
    const blockCount = Math.min(1024, itemCount - blockStart);
    for (let index = 0; index < blockCount; index += 1) {
      block[index] = BigInt(indices[startIndex + blockStart + index]!);
    }
    const header = new Uint8Array(4);
    new DataView(header.buffer).setUint32(0, packedBits, true);
    blocks.push(header, encodePlanarFastLanesBlock(block, 32, packedBits));
  }
  return concatBytes(blocks);
}

export function encodeMiniBlockPage(
  values: readonly (Uint8Array | null)[],
  logicalType: string,
  version: LanceFileVersion,
  definitionLevels?: readonly number[],
  structuralLayers?: readonly number[],
  writeFixedWidthValue?: (view: DataView, byteOffset: number, valueIndex: number) => void,
  fixedWidthValueCodec?: MiniBlockFixedWidthValueCodec,
): {
  readonly encoding: Uint8Array;
  readonly buffers: readonly Uint8Array[];
} {
  const bitWidth = primitiveBitWidth(logicalType);
  const hasDefinition = definitionLevels === undefined
    ? values.some((value) => value === null)
    : definitionLevels.some((level) => level > 0);
  if (definitionLevels !== undefined && definitionLevels.length !== values.length) {
    throw new LanceError('INTERNAL_ERROR', 'Mini-block definition count does not match its values');
  }
  const itemLimit = Math.min(maxChunkItems(bitWidth, hasDefinition), fixedWidthValueCodec?.maxItemsPerChunk ?? Infinity);
  const hasLargeChunk = version.minor >= 2;
  const chunkWordBytes = hasLargeChunk ? 4 : 2;
  const chunks: Uint8Array[] = [];
  const metadata = new Uint8Array(Math.ceil(values.length / itemLimit) * chunkWordBytes);
  const metadataView = new DataView(metadata.buffer);
  let valueIndex = 0;
  let chunkIndex = 0;

  while (valueIndex < values.length) {
    const itemCount = Math.min(itemLimit, values.length - valueIndex);
    const chunkValues = values.slice(valueIndex, valueIndex + itemCount);
    const definitionSize = hasDefinition ? itemCount * 2 : 0;
    const encodedValueBytes = fixedWidthValueCodec?.encodeChunk(valueIndex, itemCount);
    const rawValueBytesLength = bitWidth === 1
      ? Math.ceil(itemCount / 8)
      : itemCount * (bitWidth / 8);
    const valueBytesLength = encodedValueBytes?.byteLength ?? rawValueBytesLength;
    const valueStart = alignEight(alignEight(hasDefinition ? 6 : 4) + definitionSize);
    const chunkLength = alignEight(valueStart + valueBytesLength);
    const chunk = new Uint8Array(chunkLength);
    const chunkView = new DataView(chunk.buffer);
    chunkView.setUint16(0, hasDefinition ? itemCount : 0, true);
    if (hasDefinition) chunkView.setUint16(2, definitionSize, true);
    if (hasLargeChunk) chunkView.setUint32(hasDefinition ? 4 : 2, valueBytesLength, true);
    else chunkView.setUint16(hasDefinition ? 4 : 2, valueBytesLength, true);
    if (hasDefinition) {
      for (let index = 0; index < itemCount; index += 1) {
        const definition = definitionLevels === undefined
          ? chunkValues[index] === null ? 1 : 0
          : definitionLevels[valueIndex + index]!;
        chunkView.setUint16(8 + index * 2, definition, true);
      }
    }
    if (encodedValueBytes !== undefined) {
      chunk.set(encodedValueBytes, valueStart);
    } else if (bitWidth === 1) {
      for (let index = 0; index < itemCount; index += 1) {
        if (chunkValues[index] !== null && chunkValues[index]![0] === 1) {
          chunk[valueStart + Math.floor(index / 8)]! |= 1 << (index % 8);
        }
      }
    } else {
      const width = bitWidth / 8;
      for (let index = 0; index < itemCount; index += 1) {
        const value = chunkValues[index];
        if (value !== null) {
          if (writeFixedWidthValue === undefined) {
            chunk.set(value!, valueStart + index * width);
          } else {
            writeFixedWidthValue(chunkView, valueStart + index * width, valueIndex + index);
          }
        }
      }
    }
    const isLastChunk = valueIndex + itemCount === values.length;
    const countCode = isLastChunk ? 0 : Math.log2(itemCount);
    if (!Number.isInteger(countCode) || countCode < 0 || countCode > 15) {
      throw new LanceError('INTERNAL_ERROR', 'Mini-block item count does not fit its metadata');
    }
    const word = (((chunkLength / 8) - 1) << 4) | countCode;
    if (hasLargeChunk) metadataView.setUint32(chunkIndex * 4, word, true);
    else metadataView.setUint16(chunkIndex * 2, word, true);
    chunks.push(chunk);
    valueIndex += itemCount;
    chunkIndex += 1;
  }

  const flatEncoding = encodeProtoUint(1, BigInt(bitWidth));
  const valueCompression = fixedWidthValueCodec?.encoding ?? encodeProtoBytes(1, flatEncoding);
  const definitionEncoding = encodeProtoBytes(1, encodeProtoUint(1, 16n));
  const layers = structuralLayers ?? [hasDefinition ? 3 : 1];
  const miniBlock = concatBytes([
    ...(hasDefinition ? [encodeProtoBytes(2, definitionEncoding)] : []),
    encodeProtoBytes(3, valueCompression),
    ...layers.map((layer) => encodeProtoUint(6, BigInt(layer))),
    encodeProtoUint(7, 1n),
    encodeProtoUint(9, BigInt(values.length)),
    ...(hasLargeChunk ? [encodeProtoUint(10, 1n)] : []),
  ]);
  return {
    encoding: encodeProtoBytes(1, miniBlock),
    buffers: [metadata, concatBytes(chunks)],
  };
}

export function encodeMiniBlockByteStreamSplitPage(
  values: readonly (Uint8Array | null)[],
  logicalType: string,
  version: LanceFileVersion,
  definitionLevels?: readonly number[],
  structuralLayers?: readonly number[],
): { readonly encoding: Uint8Array; readonly buffers: readonly Uint8Array[] } | undefined {
  const valueBits = primitiveBitWidth(logicalType);
  if ((valueBits !== 32 && valueBits !== 64) || values.length === 0) return undefined;
  const valueWidth = valueBits / 8;
  const flat = encodeMiniBlockPage(values, logicalType, version, definitionLevels, structuralLayers);
  const metadata = flat.buffers[0]!;
  const chunkData = flat.buffers[1]!.slice();
  const hasDefinition = definitionLevels === undefined
    ? values.some((value) => value === null)
    : definitionLevels.some((level) => level > 0);
  const itemLimit = maxChunkItems(valueBits, hasDefinition);
  const hasLargeChunk = version.minor >= 2;
  const metadataWordBytes = hasLargeChunk ? 4 : 2;
  const metadataView = new DataView(metadata.buffer, metadata.byteOffset, metadata.byteLength);
  let rowOffset = 0;
  let chunkOffset = 0;
  for (let chunkIndex = 0; chunkIndex < metadata.byteLength / metadataWordBytes; chunkIndex += 1) {
    const itemCount = Math.min(itemLimit, values.length - rowOffset);
    const word = hasLargeChunk
      ? metadataView.getUint32(chunkIndex * 4, true)
      : metadataView.getUint16(chunkIndex * 2, true);
    const chunkLength = ((word >>> 4) + 1) * 8;
    const chunk = chunkData.subarray(chunkOffset, chunkOffset + chunkLength);
    const chunkView = new DataView(chunk.buffer, chunk.byteOffset, chunk.byteLength);
    const definitionSize = hasDefinition ? chunkView.getUint16(2, true) : 0;
    const valueStart = alignEight(alignEight(hasDefinition ? 6 : 4) + definitionSize);
    const flatValues = chunk.subarray(valueStart, valueStart + itemCount * valueWidth);
    if (flatValues.byteLength !== itemCount * valueWidth) {
      throw new LanceError('INTERNAL_ERROR', 'Mini-block ByteStreamSplit input does not match its chunk width');
    }
    const splitValues = new Uint8Array(flatValues.byteLength);
    for (let byte = 0; byte < valueWidth; byte += 1) {
      for (let item = 0; item < itemCount; item += 1) {
        splitValues[byte * itemCount + item] = flatValues[item * valueWidth + byte]!;
      }
    }
    chunk.set(splitValues, valueStart);
    rowOffset += itemCount;
    chunkOffset += chunkLength;
  }
  if (rowOffset !== values.length || chunkOffset !== chunkData.byteLength) {
    throw new LanceError('INTERNAL_ERROR', 'Mini-block ByteStreamSplit chunks do not cover the page values');
  }
  const definitionEncoding = encodeProtoBytes(1, encodeProtoUint(1, 16n));
  const layers = structuralLayers ?? [hasDefinition ? 3 : 1];
  const miniBlock = concatBytes([
    ...(hasDefinition ? [encodeProtoBytes(2, definitionEncoding)] : []),
    encodeProtoBytes(3, planarByteStreamSplit(valueBits)),
    ...layers.map((layer) => encodeProtoUint(6, BigInt(layer))),
    encodeProtoUint(7, 1n),
    encodeProtoUint(9, BigInt(values.length)),
    ...(hasLargeChunk ? [encodeProtoUint(10, 1n)] : []),
  ]);
  return { encoding: encodeProtoBytes(1, miniBlock), buffers: [metadata, chunkData] };
}
