import { LanceError } from '../../../errors.js';
import type { FsstEncoder } from '../../fsst.js';
import { concatBytes, encodeProtoBytes, encodeProtoUint } from '../../../protobuf/writer.js';
import type { LanceFileVersion } from '../../footer.js';
import { variableOffsetBits } from '../../primitive-reader.js';
import { MAX_MINI_BLOCK_BYTES, alignEight, fsstCompressiveEncoding } from '../page-layout.js';

interface VariableMiniBlockChunk {
  readonly numRows: number;
  readonly definition: Uint8Array | undefined;
  readonly values: Uint8Array;
  readonly length: number;
}

function variableBufferLength(
  values: readonly (Uint8Array | null)[],
  start: number,
  count: number,
  offsetWidth: number,
): number {
  let valueLength = 0;
  for (let index = start; index < start + count; index += 1) {
    const value = values[index];
    if (value !== null) {
      valueLength += value!.byteLength;
      if (!Number.isSafeInteger(valueLength)) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Variable-width mini-block values are too large');
      }
    }
  }
  const offsetLength = (count + 1) * offsetWidth;
  const total = offsetLength + valueLength;
  if (!Number.isSafeInteger(total)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Variable-width mini-block values are too large');
  }
  return alignEight(total);
}

function chooseVariableChunkRows(
  values: readonly (Uint8Array | null)[],
  start: number,
  offsetWidth: number,
): number {
  const remaining = values.length - start;
  const candidateLimit = Math.min(1 << 12, remaining);
  if (remaining <= (1 << 12) && variableBufferLength(values, start, remaining, offsetWidth) <= 4096) {
    return remaining;
  }
  let selected = 0;
  for (let count = 2; count <= candidateLimit; count *= 2) {
    if (variableBufferLength(values, start, count, offsetWidth) > 4096) break;
    selected = count;
  }
  if (selected > 0) return selected;
  return Math.min(2, remaining);
}

export function encodeVariableMiniBlockPage(
  values: readonly (Uint8Array | null)[],
  logicalType: string,
  version: LanceFileVersion,
  definitionLevels?: readonly number[],
  structuralLayers?: readonly number[],
  fsst?: FsstEncoder,
): { readonly encoding: Uint8Array; readonly buffers: readonly Uint8Array[] } {
  const offsetBits = variableOffsetBits(logicalType);
  const offsetWidth = offsetBits / 8;
  const hasDefinition = definitionLevels === undefined
    ? values.some((value) => value === null)
    : definitionLevels.some((level) => level > 0);
  if (definitionLevels !== undefined && definitionLevels.length !== values.length) {
    throw new LanceError('INTERNAL_ERROR', 'Variable mini-block definition count does not match its values');
  }
  const storedValues = fsst === undefined
    ? values
    : values.map((value) => value === null ? null : fsst.encode(value));
  const chunks: VariableMiniBlockChunk[] = [];
  let rowOffset = 0;

  while (rowOffset < values.length) {
    const numRows = chooseVariableChunkRows(values, rowOffset, offsetWidth);
    const definition = hasDefinition ? new Uint8Array(numRows * 2) : undefined;
    let itemCount = 0;
    let dataLength = 0;
    for (let index = 0; index < numRows; index += 1) {
      const value = storedValues[rowOffset + index];
      if (value !== null) {
        dataLength += value!.byteLength;
      }
      itemCount += 1;
      if (!Number.isSafeInteger(dataLength)) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Variable-width mini-block values are too large');
      }
    }
    const offsetTableBytes = (itemCount + 1) * offsetWidth;
    const innerLength = alignEight(offsetTableBytes + dataLength);
    if (!Number.isSafeInteger(innerLength)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Variable-width mini-block chunk is too large');
    }
    const inner = new Uint8Array(innerLength);
    const offsetView = new DataView(inner.buffer);
    let valueOffset = offsetTableBytes;
    const writeOffset = (index: number, value: number): void => {
      if (offsetBits === 32) {
        if (value > 0x7fff_ffff) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'String or binary value exceeds the 32-bit offset range');
        }
        offsetView.setInt32(index * 4, value, true);
      } else {
        offsetView.setBigInt64(index * 8, BigInt(value), true);
      }
    };
    writeOffset(0, valueOffset);
    const definitionView = definition === undefined ? undefined : new DataView(definition.buffer);
    for (let index = 0; index < numRows; index += 1) {
      const value = storedValues[rowOffset + index];
      if (definitionView !== undefined) {
        definitionView.setUint16(index * 2, definitionLevels === undefined
          ? value === null ? 1 : 0
          : definitionLevels[rowOffset + index]!, true);
      }
      if (value !== null) {
        inner.set(value!, valueOffset);
        valueOffset += value!.byteLength;
      }
      writeOffset(index + 1, valueOffset);
    }
    const valueBufferStart = hasDefinition ? alignEight(8 + definition!.byteLength) : 8;
    const chunkLength = alignEight(valueBufferStart + inner.byteLength);
    chunks.push({ numRows, definition, values: inner, length: chunkLength });
    rowOffset += numRows;
  }

  const hasLargeChunk = version.minor >= 2 || chunks.some((chunk) => chunk.length > MAX_MINI_BLOCK_BYTES);
  if (hasLargeChunk && version.minor < 2) {
    throw new LanceError('UNSUPPORTED_VERSION', 'Large variable-width mini-blocks require Lance file version 2.2');
  }
  const wordBytes = hasLargeChunk ? 4 : 2;
  const metadata = new Uint8Array(chunks.length * wordBytes);
  const metadataView = new DataView(metadata.buffer);
  const chunkBytes: Uint8Array[] = [];
  for (let index = 0; index < chunks.length; index += 1) {
    const chunk = chunks[index]!;
    let dataOffset = alignEight(2 + (chunk.definition === undefined ? 0 : 2) + (hasLargeChunk ? 4 : 2));
    const definitionOffset = dataOffset;
    if (chunk.definition !== undefined) {
      dataOffset = alignEight(dataOffset + chunk.definition.byteLength);
    }
    const chunkLength = alignEight(dataOffset + chunk.values.byteLength);
    if (chunkLength > 0x8000_0000) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Variable-width mini-block chunk exceeds the Lance chunk size limit');
    }
    const isLast = index === chunks.length - 1;
    const countCode = isLast ? 0 : Math.log2(chunk.numRows);
    if (!Number.isInteger(countCode) || countCode < 0 || countCode > 15) {
      throw new LanceError('INTERNAL_ERROR', 'Variable-width mini-block row count does not fit its metadata');
    }
    const word = ((chunkLength / 8 - 1) * 16) + countCode;
    if (hasLargeChunk) metadataView.setUint32(index * 4, word, true);
    else metadataView.setUint16(index * 2, word, true);

    const encodedChunk = new Uint8Array(chunkLength);
    const view = new DataView(encodedChunk.buffer);
    view.setUint16(0, chunk.definition === undefined ? 0 : chunk.numRows, true);
    let sizeOffset = 2;
    if (chunk.definition !== undefined) {
      view.setUint16(sizeOffset, chunk.definition.byteLength, true);
      sizeOffset += 2;
    }
    if (hasLargeChunk) view.setUint32(sizeOffset, chunk.values.byteLength, true);
    else view.setUint16(sizeOffset, chunk.values.byteLength, true);
    if (chunk.definition !== undefined) {
      encodedChunk.set(chunk.definition, definitionOffset);
    }
    encodedChunk.set(chunk.values, dataOffset);
    chunkBytes.push(encodedChunk);
  }

  const offsetFlat = encodeProtoUint(1, BigInt(offsetBits));
  const variable = encodeProtoBytes(1, encodeProtoBytes(1, offsetFlat));
  const valueCompression = fsst === undefined
    ? encodeProtoBytes(2, variable)
    : fsstCompressiveEncoding(fsst, encodeProtoBytes(2, variable));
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
    buffers: [metadata, concatBytes(chunkBytes)],
  };
}
