import { appendValues } from '../../../append-values.js';
import { LanceError } from '../../../errors.js';
import type { LanceFileReader } from '../../reader.js';
import { decodeLanceGenericUnsignedBlock } from '../../generic-unsigned.js';
import type { LanceFixedSizeListValue, LancePrimitiveValue, LanceRepDefLayer } from '../types.js';
import {
  alignedEight, definitionLevelsForLayer, isListRepDefLayer, maxDefinitionLevel,
  maxVisibleDefinitionLevel,
} from '../page-layout.js';
import { decodeMiniBlockLevelBuffer, miniBlockLevelCompressionLayout } from '../mini-block/levels.js';
import { clonePlanarDictionaryItem } from '../dictionary/values.js';
import { decodePlanarChunkedDictionaryItems } from '../dictionary/chunked.js';
import { readLevelBuffer } from '../constant-page.js';
import type { PlanarChunkedValuesLayout } from './layout.js';
import { decodePlanarChunkedScalarChunk } from './chunk-values.js';

interface DecodedPlanarChunkedScalarValues {
  readonly values: readonly (LancePrimitiveValue | LanceFixedSizeListValue)[];
  readonly repetitions: readonly number[] | undefined;
  readonly definitions: readonly number[] | undefined;
}

export async function decodePlanarChunkedScalarValues(
  reader: LanceFileReader,
  layout: PlanarChunkedValuesLayout,
  logicalType: string,
  expectedItemCount: bigint,
  buffers: readonly Uint8Array[],
  denseLayers?: readonly LanceRepDefLayer[],
  pageRowCount?: bigint,
): Promise<DecodedPlanarChunkedScalarValues> {
  const dictionaryBufferCount = layout.dictionary === undefined ? 0 : 1;
  const repetitionIndexBufferCount = Number(layout.repetitionIndexDepth > 0n);
  const expectedBufferCount = 2 + dictionaryBufferCount + repetitionIndexBufferCount;
  if (expectedItemCount > BigInt(Number.MAX_SAFE_INTEGER - 1) || buffers.length !== expectedBufferCount) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Planar Chunked page is too large or has an invalid buffer count');
  }
  const metadata = buffers[0]!;
  const chunkData = buffers[1]!;
  if (expectedItemCount === 0n && metadata.byteLength === 0 && chunkData.byteLength === 0) {
    if (layout.dictionary !== undefined || layout.repetitionIndexDepth > 0n) {
      throw new LanceError('CORRUPT_FILE', 'Empty Planar Chunked page has value chunks');
    }
    if (denseLayers !== undefined && pageRowCount !== 0n) {
      throw new LanceError('CORRUPT_FILE', 'Dense Planar Chunked levels do not cover the page rows');
    }
    return {
      values: [],
      repetitions: layout.repetitionEncoding === undefined ? undefined : [],
      definitions: layout.definitionEncoding === undefined ? undefined : [],
    };
  }
  const dictionaryValues = layout.dictionary === undefined
    ? undefined
    : await decodePlanarChunkedDictionaryItems(
      reader,
      layout.dictionary,
      buffers[2]!,
      logicalType,
    );
  const chunkLogicalType = dictionaryValues === undefined ? logicalType : 'uint32';
  if (metadata.byteLength === 0 || metadata.byteLength % 4 !== 0) {
    throw new LanceError('CORRUPT_FILE', 'Planar Chunked metadata must contain 32-bit chunk descriptors');
  }
  const repetitionCompression = layout.repetitionEncoding === undefined
    ? undefined
    : miniBlockLevelCompressionLayout(layout.repetitionEncoding, 16);
  const definitionCompression = layout.definitionEncoding === undefined
    ? undefined
    : miniBlockLevelCompressionLayout(layout.definitionEncoding, 16);
  if (repetitionCompression?.buffer !== undefined || definitionCompression?.buffer !== undefined) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Planar Chunked levels cannot use direct buffer compression');
  }
  let maxRepetition = 0;
  let maxDefinition = 0;
  let maxVisibleDefinition = 0;
  const allowedDefinitions = new Set<number>([0]);
  if (denseLayers !== undefined) {
    if (pageRowCount === undefined) {
      throw new LanceError('INTERNAL_ERROR', 'Dense Planar Chunked decoding needs the page row count');
    }
    maxRepetition = denseLayers.filter(isListRepDefLayer).length;
    maxDefinition = maxDefinitionLevel(denseLayers);
    maxVisibleDefinition = maxVisibleDefinitionLevel(denseLayers);
    if ((maxRepetition > 0) !== (repetitionCompression !== undefined) ||
        (maxDefinition > 0) !== (definitionCompression !== undefined) ||
        layout.repetitionIndexDepth > BigInt(maxRepetition)) {
      throw new LanceError('CORRUPT_FILE', 'Planar Chunked level streams do not match their dense layers');
    }
    let definition = 0;
    for (const layer of denseLayers) {
      const width = definitionLevelsForLayer(layer);
      for (let bit = 0; bit < width; bit += 1) allowedDefinitions.add(++definition);
    }
  } else if (repetitionCompression !== undefined || layout.repetitionIndexDepth !== 0n) {
    throw new LanceError('CORRUPT_FILE', 'Sparse Planar Chunked values cannot contain repetition levels');
  }
  const metadataView = new DataView(metadata.buffer, metadata.byteOffset, metadata.byteLength);
  const chunkCount = metadata.byteLength / 4;
  const values: Array<LancePrimitiveValue | LanceFixedSizeListValue> = [];
  const repetitions: number[] | undefined = repetitionCompression === undefined ? undefined : [];
  const definitions: number[] | undefined = definitionCompression === undefined ? undefined : [];
  const chunkRepetitions: number[][] = [];
  let rowStarts = 0n;
  let totalItems = 0n;
  let chunkOffset = 0;
  for (let chunkIndex = 0; chunkIndex < chunkCount; chunkIndex += 1) {
    const word = metadataView.getUint32(chunkIndex * 4, true);
    const sizeWords = Math.floor(word / 16);
    const chunkLength = (sizeWords + 1) * 8;
    const countCode = word & 0x0f;
    const isLastChunk = chunkIndex === chunkCount - 1;
    if (!isLastChunk && countCode === 0) {
      throw new LanceError('CORRUPT_FILE', 'Non-final Planar Chunked block has no value count');
    }
    const chunkItems = isLastChunk
      ? expectedItemCount - totalItems
      : 1n << BigInt(countCode);
    const hasLists = maxRepetition > 0;
    if (chunkItems < 0n || (chunkItems === 0n && (!isLastChunk || !hasLists)) ||
      totalItems + chunkItems > expectedItemCount ||
      (!isLastChunk && chunkItems > 32_768n)) {
      throw new LanceError('CORRUPT_FILE', 'Planar Chunked block counts exceed the page item count');
    }
    if (isLastChunk && countCode !== 0 && (1n << BigInt(countCode)) !== chunkItems) {
      throw new LanceError('CORRUPT_FILE', 'Final Planar Chunked block count does not match its metadata');
    }
    const chunkEnd = chunkOffset + chunkLength;
    if (!Number.isSafeInteger(chunkLength) || chunkEnd > chunkData.byteLength) {
      throw new LanceError('CORRUPT_FILE', 'Planar Chunked block extends past its data buffer');
    }
    const chunk = chunkData.subarray(chunkOffset, chunkEnd);
    const hasRepetition = repetitionCompression !== undefined;
    const hasDefinition = definitionCompression !== undefined;
    const headerSize = 2 + (hasRepetition ? 2 : 0) + (hasDefinition ? 2 : 0) + layout.numBuffers * 4;
    if (chunk.byteLength < alignedEight(headerSize)) {
      throw new LanceError('CORRUPT_FILE', 'Planar Chunked block header is truncated');
    }
    const chunkView = new DataView(chunk.buffer, chunk.byteOffset, chunk.byteLength);
    const numLevels = chunkView.getUint16(0, true);
    const hasStructuralLevels = hasRepetition || hasDefinition;
    const levelCount = hasStructuralLevels ? BigInt(numLevels) : chunkItems;
    if (levelCount > BigInt(Number.MAX_SAFE_INTEGER)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Planar Chunked block has too many structural levels');
    }
    let sizeOffset = 2;
    let repetitionSize = 0;
    if (hasRepetition) {
      repetitionSize = chunkView.getUint16(sizeOffset, true);
      sizeOffset += 2;
    }
    let definitionSize = 0;
    if (hasDefinition) {
      definitionSize = chunkView.getUint16(sizeOffset, true);
      sizeOffset += 2;
    }
    const encodedBufferSizes: number[] = [];
    for (let bufferIndex = 0; bufferIndex < layout.numBuffers; bufferIndex += 1) {
      encodedBufferSizes.push(chunkView.getUint32(sizeOffset, true));
      sizeOffset += 4;
    }
    let dataOffset = alignedEight(headerSize);
    const chunkRepetitionLevels = new Array<number>(Number(levelCount)).fill(0);
    const chunkDefinitionLevels = new Array<number>(Number(levelCount)).fill(0);
    if (hasRepetition) {
      const repetitionEnd = dataOffset + repetitionSize;
      if (repetitionEnd > chunk.byteLength) {
        throw new LanceError('CORRUPT_FILE', 'Planar Chunked repetition buffer extends past its block');
      }
      const decoded = await decodeMiniBlockLevelBuffer(
        reader,
        chunk.subarray(dataOffset, repetitionEnd),
        repetitionCompression!,
        levelCount,
      );
      const levels = readLevelBuffer(decoded, 0, decoded.byteLength);
      for (let index = 0; index < levels.length; index += 1) {
        chunkRepetitionLevels[index] = levels[index]!;
        repetitions!.push(levels[index]!);
      }
      dataOffset = alignedEight(repetitionEnd);
    }
    if (hasDefinition) {
      const definitionEnd = dataOffset + definitionSize;
      if (definitionEnd > chunk.byteLength) {
        throw new LanceError('CORRUPT_FILE', 'Planar Chunked definition buffer extends past its block');
      }
      const decoded = await decodeMiniBlockLevelBuffer(
        reader,
        chunk.subarray(dataOffset, definitionEnd),
        definitionCompression!,
        levelCount,
      );
      const levels = readLevelBuffer(decoded, 0, decoded.byteLength);
      for (let index = 0; index < levels.length; index += 1) {
        chunkDefinitionLevels[index] = levels[index]!;
        definitions!.push(levels[index]!);
      }
      dataOffset = alignedEight(definitionEnd);
    }
    const valueBuffers: Uint8Array[] = [];
    let valueBufferOffset = dataOffset;
    for (const encodedSize of encodedBufferSizes) {
      const valueEnd = valueBufferOffset + encodedSize;
      if (!Number.isSafeInteger(valueEnd) || valueEnd > chunk.byteLength) {
        throw new LanceError('CORRUPT_FILE', 'Planar Chunked value buffer extends past its block');
      }
      valueBuffers.push(chunk.subarray(valueBufferOffset, valueEnd));
      valueBufferOffset = alignedEight(valueEnd);
    }
    if (valueBufferOffset !== chunk.byteLength) {
      throw new LanceError('CORRUPT_FILE', 'Planar Chunked value buffers do not cover their block');
    }
    const chunkValues = await decodePlanarChunkedScalarChunk(
      reader,
      layout,
      chunkLogicalType,
      chunkItems,
      valueBuffers,
    );
    let visibleItemCount = 0n;
    for (let levelIndex = 0; levelIndex < Number(levelCount); levelIndex += 1) {
      const repetition = chunkRepetitionLevels[levelIndex]!;
      const definition = chunkDefinitionLevels[levelIndex]!;
      if (repetition > maxRepetition || definition > maxDefinition || !allowedDefinitions.has(definition)) {
        throw new LanceError('CORRUPT_FILE', 'Planar Chunked structural level exceeds its dense layers');
      }
      if (maxRepetition > 0 && repetition === maxRepetition) {
        rowStarts += 1n;
      }
      if (definition <= maxVisibleDefinition) visibleItemCount += 1n;
    }
    if (denseLayers !== undefined && visibleItemCount !== chunkItems) {
      throw new LanceError('CORRUPT_FILE', 'Planar Chunked levels do not map to the declared value slots');
    }
    if (maxRepetition > 0) chunkRepetitions.push(chunkRepetitionLevels);
    if (dictionaryValues === undefined) {
      appendValues(values, chunkValues);
    } else {
      for (const value of chunkValues) {
        if (typeof value !== 'number' || !Number.isInteger(value) || value < 0 ||
          value >= dictionaryValues.length) {
          throw new LanceError('CORRUPT_FILE', 'Planar Chunked dictionary index is outside its item table');
        }
        const dictionaryValue = dictionaryValues[value];
        if (dictionaryValue === undefined) {
          throw new LanceError('CORRUPT_FILE', 'Planar Chunked dictionary item is missing');
        }
        values.push(clonePlanarDictionaryItem(dictionaryValue));
      }
    }
    totalItems += chunkItems;
    chunkOffset = chunkEnd;
  }
  if (totalItems !== expectedItemCount || chunkOffset !== chunkData.byteLength) {
    throw new LanceError('CORRUPT_FILE', 'Planar Chunked metadata does not cover its items and data buffers');
  }
  if (denseLayers !== undefined) {
    if (maxRepetition > 0 && rowStarts !== pageRowCount) {
      throw new LanceError('CORRUPT_FILE', 'Planar Chunked repetition levels do not match the page row count');
    }
    if (layout.repetitionIndexDepth > 0n) {
      await validatePlanarChunkedRepetitionIndex(
        reader,
        layout,
        buffers[2 + dictionaryBufferCount]!,
        chunkRepetitions,
        maxRepetition,
        pageRowCount!,
      );
    }
  }
  return { values, repetitions, definitions };
}

async function validatePlanarChunkedRepetitionIndex(
  reader: LanceFileReader,
  layout: PlanarChunkedValuesLayout,
  buffer: Uint8Array,
  chunkRepetitions: readonly (readonly number[])[],
  maxRepetition: number,
  pageRowCount: bigint,
): Promise<void> {
  const depth = Number(layout.repetitionIndexDepth);
  if (depth < 1 || depth > maxRepetition || layout.repetitionEncoding === undefined) {
    throw new LanceError('CORRUPT_FILE', 'Planar Chunked repetition index depth does not match its list layers');
  }
  if (chunkRepetitions.length === 0) {
    if (buffer.byteLength !== 0) {
      throw new LanceError('CORRUPT_FILE', 'Empty Planar repetition index has an unexpected payload');
    }
    return;
  }
  const stride = depth + 1;
  const chunkCount = chunkRepetitions.length;
  const valuesPerChunk = Math.ceil(stride / 2);
  const entries: bigint[] = [];
  if (layout.repetitionIndexEncoding !== undefined) {
    const encodedCount = BigInt(chunkCount) * BigInt(valuesPerChunk);
    const decoded = await decodeLanceGenericUnsignedBlock(
      reader,
      layout.repetitionIndexEncoding,
      encodedCount,
      32,
      [buffer],
    );
    if (decoded.values.length !== Number(encodedCount) || decoded.buffersConsumed > 1 ||
        (decoded.buffersConsumed === 0 && buffer.byteLength !== 0)) {
      throw new LanceError('CORRUPT_FILE', 'Packed Planar repetition index does not match its chunk count');
    }
    for (let chunk = 0; chunk < chunkCount; chunk += 1) {
      for (let pair = 0; pair < valuesPerChunk; pair += 1) {
        const packed = decoded.values[chunk * valuesPerChunk + pair]!;
        const low = packed & 0xffffn;
        const high = (packed >> 16n) & 0xffffn;
        entries.push(low);
        if (pair * 2 + 1 < stride) entries.push(high);
        else if (high !== 0n) {
          throw new LanceError('CORRUPT_FILE', 'Packed Planar repetition index has a nonzero unused half');
        }
      }
    }
  } else {
    const expectedLength = BigInt(chunkCount) * BigInt(stride) * 8n;
    if (expectedLength > BigInt(Number.MAX_SAFE_INTEGER) || BigInt(buffer.byteLength) !== expectedLength) {
      throw new LanceError('CORRUPT_FILE', 'Planar repetition index length does not match its chunk count');
    }
    const view = new DataView(buffer.buffer, buffer.byteOffset, buffer.byteLength);
    for (let index = 0; index < chunkCount * stride; index += 1) {
      entries.push(view.getBigUint64(index * 8, true));
    }
  }
  if (entries.length !== chunkCount * stride) {
    throw new LanceError('CORRUPT_FILE', 'Planar repetition index has an invalid stride');
  }

  let rowsStarted = 0n;
  for (let chunkIndex = 0; chunkIndex < chunkCount; chunkIndex += 1) {
    const levels = chunkRepetitions[chunkIndex]!;
    const ends = entries[chunkIndex * stride]!;
    const partial = entries[chunkIndex * stride + 1]!;
    const preamble = chunkIndex > 0 && entries[(chunkIndex - 1) * stride + 1]! > 0n;
    const nextLevels = chunkRepetitions[chunkIndex + 1];
    const continues = nextLevels !== undefined && nextLevels.length > 0 && nextLevels[0] !== maxRepetition;
    const lastMarker = levels.lastIndexOf(maxRepetition);
    const expectedPartial = continues
      ? BigInt(levels.length - (lastMarker < 0 ? 0 : lastMarker))
      : 0n;
    const topLevelStarts = levels.reduce((count, repetition) =>
      count + Number(repetition === maxRepetition), 0);
    const expectedEnds = topLevelStarts - Number(continues) + Number(preamble);
    if (expectedEnds < 0 || ends !== BigInt(expectedEnds) || partial !== expectedPartial ||
        (chunkIndex === chunkCount - 1 && partial !== 0n)) {
      throw new LanceError('CORRUPT_FILE', 'Planar repetition index does not match its chunk levels');
    }
    if (layout.repetitionIndexEncoding !== undefined && ends + partial > 0xffffn) {
      throw new LanceError('CORRUPT_FILE', 'Packed Planar repetition index counts exceed 16-bit capacity');
    }
    rowsStarted += BigInt(topLevelStarts);
  }
  if (rowsStarted !== pageRowCount) {
    throw new LanceError('CORRUPT_FILE', 'Planar repetition index does not cover the page row count');
  }
}
