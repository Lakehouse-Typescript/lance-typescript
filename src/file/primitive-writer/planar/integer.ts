import { LanceError } from '../../../errors.js';
import { concatBytes, encodeProtoBytes, encodeProtoUint } from '../../../protobuf/writer.js';
import type { LanceFieldDescriptor } from '../../descriptor.js';
import { primitiveBitWidth } from '../../primitive-reader.js';
import { PLANAR_LAYOUT_TYPE, alignEight } from '../page-layout.js';
import { makeConstantPage } from '../constant-page.js';
import { planarChunkedValueBuffer, planarChunkedValuePlane } from './value-plane.js';
import { encodePlanarFastLanesBlock, writePlanarLittleEndianWord } from './bitpacking.js';
import { planarUsesCurrentCodecs } from './options.js';

export function isPlanarIntegerBitpackingType(logicalType: string): boolean {
  return logicalType === 'int8' || logicalType === 'int16' || logicalType === 'int32' || logicalType === 'int64' ||
    logicalType === 'uint8' || logicalType === 'uint16' || logicalType === 'uint32' || logicalType === 'uint64' ||
    logicalType === 'date32:day' || logicalType === 'date64:ms' ||
    logicalType === 'time32:s' || logicalType === 'time32:ms' ||
    logicalType === 'time64:us' || logicalType === 'time64:ns' ||
    logicalType.startsWith('timestamp:') || logicalType.startsWith('duration:');
}

export function encodePlanarDenseBitpackedValues(
  values: readonly bigint[],
  packedBits: number,
): Uint8Array {
  const byteLength = Math.ceil(values.length * packedBits / 8);
  if (!Number.isSafeInteger(byteLength)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Planar dense bitpacked values exceed the in-memory writer limit');
  }
  const output = new Uint8Array(byteLength);
  for (let index = 0; index < values.length; index += 1) {
    const value = values[index]!;
    const bitOffset = index * packedBits;
    for (let bit = 0; bit < packedBits; bit += 1) {
      if ((value & (1n << BigInt(bit))) !== 0n) {
        const destinationBit = bitOffset + bit;
        output[Math.floor(destinationBit / 8)]! |= 1 << (destinationBit % 8);
      }
    }
  }
  return output;
}

function encodePlanarIntegerBitpackingBuffer(
  bytes: Uint8Array,
  itemCount: number,
  widthBits: 8 | 16 | 32 | 64,
): Uint8Array | undefined {
  if (itemCount < 1 || itemCount > 1024 || bytes.byteLength !== itemCount * (widthBits / 8)) {
    throw new LanceError('INTERNAL_ERROR', 'Planar IntegerBitpacking input has an invalid shape');
  }
  const widthBytes = widthBits / 8;
  const wordMask = (1n << BigInt(widthBits)) - 1n;
  const words = new Array<bigint>(itemCount);
  for (let index = 0; index < itemCount; index += 1) {
    let word = 0n;
    const offset = index * widthBytes;
    for (let byte = widthBytes - 1; byte >= 0; byte -= 1) {
      word = (word << 8n) | BigInt(bytes[offset + byte]!);
    }
    words[index] = word;
  }

  const frameReference = (referenceValues: readonly bigint[]): bigint => {
    const ordered = [...referenceValues].sort((left, right) => left < right ? -1 : left > right ? 1 : 0);
    const modulus = wordMask + 1n;
    let largestGap = -1n;
    let reference = ordered[0]!;
    for (let index = 0; index < ordered.length; index += 1) {
      const current = ordered[index]!;
      const next = index + 1 < ordered.length ? ordered[index + 1]! : ordered[0]! + modulus;
      const gap = next - current;
      if (gap > largestGap) {
        largestGap = gap;
        reference = next & wordMask;
      }
    }
    return reference;
  };

  let best: Uint8Array | undefined;
  const consider = (mode: 0 | 1, base: bigint, referenceDelta: bigint): void => {
    const residuals: bigint[] = [];
    if (mode === 0) {
      for (const word of words) residuals.push((word - base) & wordMask);
    } else {
      for (let index = 1; index < words.length; index += 1) {
        const delta = (words[index]! - words[index - 1]!) & wordMask;
        residuals.push((delta - referenceDelta) & wordMask);
      }
      if (itemCount === 1024) residuals.push(0n);
    }

    let packedBits = 0;
    for (const residual of residuals) {
      const bits = residual === 0n ? 0 : residual.toString(2).length;
      if (bits > packedBits) packedBits = bits;
    }
    const payload = itemCount === 1024
      ? encodePlanarFastLanesBlock(residuals, widthBits, packedBits)
      : encodePlanarDenseBitpackedValues(residuals, packedBits);
    const referenceCount = mode === 0 ? 1 : 2;
    const buffer = new Uint8Array(widthBytes * (1 + referenceCount) + payload.byteLength);
    writePlanarLittleEndianWord(buffer, 0, widthBytes, (BigInt(packedBits) << 2n) | BigInt(mode));
    writePlanarLittleEndianWord(buffer, widthBytes, widthBytes, base);
    if (mode === 1) writePlanarLittleEndianWord(buffer, widthBytes * 2, widthBytes, referenceDelta);
    buffer.set(payload, widthBytes * (1 + referenceCount));
    if (buffer.byteLength > 8186) return;
    if (best === undefined || buffer.byteLength < best.byteLength) best = buffer;
  };

  consider(0, frameReference(words), 0n);
  if (itemCount > 1) {
    const deltas = new Array<bigint>(itemCount - 1);
    for (let index = 1; index < itemCount; index += 1) {
      deltas[index - 1] = (words[index]! - words[index - 1]!) & wordMask;
    }
    consider(1, words[0]!, frameReference(deltas));
  }
  return best;
}

export function makePlanarChunkedIntegerBitpackingPage(
  field: LanceFieldDescriptor,
  values: readonly (Uint8Array | null)[],
  sparseStructure?: Uint8Array,
): ReturnType<typeof makeConstantPage> | undefined {
  if (!planarUsesCurrentCodecs(field) || values.length === 0 ||
      !isPlanarIntegerBitpackingType(field.logicalType)) return undefined;
  const widthBits = primitiveBitWidth(field.logicalType);
  if (![8, 16, 32, 64].includes(widthBits)) return undefined;
  const typedWidth = widthBits as 8 | 16 | 32 | 64;
  const compression = encodeProtoBytes(19, encodeProtoUint(1, BigInt(widthBits)));
  const hasDefinition = values.some((value) => value === null);
  if (sparseStructure !== undefined && hasDefinition) {
    throw new LanceError('INTERNAL_ERROR', 'Sparse Planar IntegerBitpacking values cannot contain definition levels');
  }
  const valuePlane = planarChunkedValuePlane(
    compression,
    sparseStructure === undefined ? values.length : 0,
    hasDefinition,
    undefined,
    1,
    false,
    sparseStructure === undefined,
  );
  const denseStructure = encodeProtoUint(1, hasDefinition ? 3n : 1n);
  const structure = sparseStructure === undefined
    ? encodeProtoBytes(1, denseStructure)
    : encodeProtoBytes(2, sparseStructure);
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

    const flatValueBuffer = planarChunkedValueBuffer(chunkValues, field.logicalType);
    const valueBuffer = encodePlanarIntegerBitpackingBuffer(flatValueBuffer, chunkCount, typedWidth);
    if (valueBuffer === undefined) return undefined;
    const headerLength = 2 + (definition === undefined ? 0 : 2) + 4;
    const valueOffset = alignEight(alignEight(headerLength) + (definition?.byteLength ?? 0));
    const chunkLength = alignEight(valueOffset + valueBuffer.byteLength);
    if (!Number.isSafeInteger(chunkLength) || chunkLength > 0x8000_0000 ||
        (definition?.byteLength ?? 0) > 0xffff) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Planar IntegerBitpacking block exceeds its physical size limit');
    }

    const chunk = new Uint8Array(chunkLength);
    const chunkView = new DataView(chunk.buffer);
    chunkView.setUint16(0, definition === undefined ? 0 : chunkCount, true);
    let headerOffset = 2;
    if (definition !== undefined) {
      chunkView.setUint16(headerOffset, definition.byteLength, true);
      headerOffset += 2;
    }
    chunkView.setUint32(headerOffset, valueBuffer.byteLength, true);
    if (definition !== undefined) chunk.set(definition, alignEight(headerLength));
    chunk.set(valueBuffer, valueOffset);

    const isLast = rowOffset + chunkCount === values.length;
    const countCode = isLast ? 0 : Math.log2(chunkCount);
    const word = (chunkLength / 8 - 1) * 16 + countCode;
    if (!Number.isSafeInteger(word) || word > 0xffff_ffff) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Planar Chunked metadata word exceeds its 32-bit range');
    }
    const metadataWord = new Uint8Array(4);
    new DataView(metadataWord.buffer).setUint32(0, word, true);
    metadata.push(metadataWord);
    chunks.push(chunk);
    rowOffset += chunkCount;
  }

  return {
    numRows: BigInt(values.length),
    priority: 0n,
    typeUrl: PLANAR_LAYOUT_TYPE,
    encoding: concatBytes([encodeProtoBytes(1, structure), encodeProtoBytes(2, valuePlane)]),
    buffers: [concatBytes(metadata), concatBytes(chunks)],
  };
}
