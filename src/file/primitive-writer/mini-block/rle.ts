import { LanceError } from '../../../errors.js';
import { concatBytes, encodeProtoBytes, encodeProtoUint } from '../../../protobuf/writer.js';
import type { LanceFileVersion } from '../../footer.js';
import { primitiveBitWidth } from '../../primitive-reader.js';
import { MAX_MINI_BLOCK_BYTES, alignEight, maxChunkItems } from '../page-layout.js';
import { bytesEqual } from '../fields.js';

export function encodeMiniBlockRlePageCandidates(
  values: readonly (Uint8Array | null)[],
  logicalType: string,
  version: LanceFileVersion,
  definitionLevels?: readonly number[],
  structuralLayers?: readonly number[],
): readonly { readonly encoding: Uint8Array; readonly buffers: readonly Uint8Array[] }[] {
  const valueBits = primitiveBitWidth(logicalType);
  if (values.length === 0 || ![8, 16, 32, 64].includes(valueBits)) return [];
  if (definitionLevels !== undefined && definitionLevels.length !== values.length) {
    throw new LanceError('INTERNAL_ERROR', 'Mini-block RLE definition count does not match its values');
  }
  const valueWidth = valueBits / 8;
  const hasDefinition = definitionLevels === undefined
    ? values.some((value) => value === null)
    : definitionLevels.some((level) => level > 0);
  const itemLimit = maxChunkItems(valueBits, hasDefinition);
  const hasLargeChunk = version.minor >= 2;
  const sizeWidth = hasLargeChunk ? 4 : 2;
  const metadataWordBytes = hasLargeChunk ? 4 : 2;
  const candidates: { readonly encoding: Uint8Array; readonly buffers: readonly Uint8Array[] }[] = [];

  // The stable MiniBlock reader requires u8 run lengths. Long runs are split.
  for (const runLengthBits of [8] as readonly (8 | 16 | 32)[]) {
    const runLengthWidth = runLengthBits / 8;
    const maxRunLength = runLengthBits === 32 ? 0xffff_ffff : (2 ** runLengthBits) - 1;
    const chunks: Uint8Array[] = [];
    const chunkItems: number[] = [];
    let rowOffset = 0;
    let valid = true;
    while (rowOffset < values.length) {
      const itemCount = Math.min(itemLimit, values.length - rowOffset);
      const rawValues = new Uint8Array(itemCount * valueWidth);
      for (let index = 0; index < itemCount; index += 1) {
        const value = values[rowOffset + index];
        if (value !== null) {
          if (value === undefined || value.byteLength !== valueWidth) {
            throw new LanceError('INTERNAL_ERROR', 'Mini-block RLE input does not match its scalar width');
          }
          rawValues.set(value, index * valueWidth);
        }
      }
      const runValues: Uint8Array[] = [];
      const runLengths: number[] = [];
      for (let index = 0; index < itemCount; index += 1) {
        const value = rawValues.subarray(index * valueWidth, (index + 1) * valueWidth);
        const previousRun = runValues.length - 1;
        if (previousRun >= 0 && runLengths[previousRun]! < maxRunLength &&
            bytesEqual(runValues[previousRun]!, value)) {
          runLengths[previousRun] = runLengths[previousRun]! + 1;
        } else {
          runValues.push(value.slice());
          runLengths.push(1);
        }
      }
      const valueBuffer = concatBytes(runValues);
      const runLengthBuffer = new Uint8Array(runLengths.length * runLengthWidth);
      const runLengthView = new DataView(runLengthBuffer.buffer);
      for (let index = 0; index < runLengths.length; index += 1) {
        const runLength = runLengths[index]!;
        const offset = index * runLengthWidth;
        if (runLengthBits === 8) runLengthView.setUint8(offset, runLength);
        else if (runLengthBits === 16) runLengthView.setUint16(offset, runLength, true);
        else runLengthView.setUint32(offset, runLength, true);
      }

      const definitionBytes = hasDefinition ? new Uint8Array(itemCount * 2) : undefined;
      if (definitionBytes !== undefined) {
        const definitionView = new DataView(definitionBytes.buffer);
        for (let index = 0; index < itemCount; index += 1) {
          const definition = definitionLevels === undefined
            ? values[rowOffset + index] === null ? 1 : 0
            : definitionLevels[rowOffset + index]!;
          definitionView.setUint16(index * 2, definition, true);
        }
      }

      const headerSize = 2 + (hasDefinition ? 2 : 0) + 2 * sizeWidth;
      const valueStart = alignEight(alignEight(headerSize) + (definitionBytes?.byteLength ?? 0));
      const runLengthStart = alignEight(valueStart + valueBuffer.byteLength);
      const chunkLength = alignEight(runLengthStart + runLengthBuffer.byteLength);
      if (!Number.isSafeInteger(chunkLength) || chunkLength > 0x8000_0000 ||
          valueBuffer.byteLength > (hasLargeChunk ? 0xffff_ffff : 0xffff) ||
          runLengthBuffer.byteLength > (hasLargeChunk ? 0xffff_ffff : 0xffff) ||
          (!hasLargeChunk && chunkLength > MAX_MINI_BLOCK_BYTES)) {
        valid = false;
        break;
      }
      const chunk = new Uint8Array(chunkLength);
      const chunkView = new DataView(chunk.buffer);
      chunkView.setUint16(0, hasDefinition ? itemCount : 0, true);
      if (hasDefinition) chunkView.setUint16(2, definitionBytes!.byteLength, true);
      let sizeOffset = hasDefinition ? 4 : 2;
      if (hasLargeChunk) {
        chunkView.setUint32(sizeOffset, valueBuffer.byteLength, true);
        sizeOffset += 4;
        chunkView.setUint32(sizeOffset, runLengthBuffer.byteLength, true);
      } else {
        chunkView.setUint16(sizeOffset, valueBuffer.byteLength, true);
        sizeOffset += 2;
        chunkView.setUint16(sizeOffset, runLengthBuffer.byteLength, true);
      }
      if (definitionBytes !== undefined) chunk.set(definitionBytes, alignEight(headerSize));
      chunk.set(valueBuffer, valueStart);
      chunk.set(runLengthBuffer, runLengthStart);
      chunks.push(chunk);
      chunkItems.push(itemCount);
      rowOffset += itemCount;
    }
    if (!valid) continue;

    const metadata = new Uint8Array(chunks.length * metadataWordBytes);
    const metadataView = new DataView(metadata.buffer);
    let priorRows = 0;
    for (let index = 0; index < chunks.length; index += 1) {
      const finalChunk = index === chunks.length - 1;
      const countCode = finalChunk ? 0 : Math.log2(chunkItems[index]!);
      if (!Number.isInteger(countCode) || countCode < 0 || countCode > 15) {
        throw new LanceError('INTERNAL_ERROR', 'Mini-block RLE item count does not fit its metadata');
      }
      const word = (((chunks[index]!.byteLength / 8) - 1) * 16) + countCode;
      if (hasLargeChunk) metadataView.setUint32(index * 4, word, true);
      else metadataView.setUint16(index * 2, word, true);
      priorRows += chunkItems[index]!;
    }
    if (priorRows !== values.length) {
      throw new LanceError('INTERNAL_ERROR', 'Mini-block RLE chunks do not cover the page values');
    }

    const valueChild = encodeProtoBytes(1, encodeProtoUint(1, BigInt(valueBits)));
    const runLengthChild = encodeProtoBytes(1, encodeProtoUint(1, BigInt(runLengthBits)));
    const valueEncoding = encodeProtoBytes(8, concatBytes([
      encodeProtoBytes(1, valueChild),
      encodeProtoBytes(2, runLengthChild),
    ]));
    const definitionEncoding = encodeProtoBytes(1, encodeProtoUint(1, 16n));
    const layers = structuralLayers ?? [hasDefinition ? 3 : 1];
    const miniBlock = concatBytes([
      ...(hasDefinition ? [encodeProtoBytes(2, definitionEncoding)] : []),
      encodeProtoBytes(3, valueEncoding),
      ...layers.map((layer) => encodeProtoUint(6, BigInt(layer))),
      encodeProtoUint(7, 2n),
      encodeProtoUint(9, BigInt(values.length)),
      ...(hasLargeChunk ? [encodeProtoUint(10, 1n)] : []),
    ]);
    candidates.push({
      encoding: encodeProtoBytes(1, miniBlock),
      buffers: [metadata, concatBytes(chunks)],
    });
  }
  return candidates;
}

export function encodeMiniBlockRleValueBufferCandidates(
  flatValues: Uint8Array,
  logicalType: string,
): readonly {
  readonly valueEncoding: Uint8Array;
  readonly valueBuffers: readonly Uint8Array[];
}[] {
  const valueBits = primitiveBitWidth(logicalType);
  if (flatValues.length === 0 || ![8, 16, 32, 64].includes(valueBits)) return [];
  const valueWidth = valueBits / 8;
  const candidates: { readonly valueEncoding: Uint8Array; readonly valueBuffers: readonly Uint8Array[] }[] = [];
  for (const runLengthBits of [8] as readonly (8 | 16 | 32)[]) {
    const maxRunLength = runLengthBits === 32 ? 0xffff_ffff : (2 ** runLengthBits) - 1;
    const runValues: Uint8Array[] = [];
    const runLengths: number[] = [];
    for (let index = 0; index < flatValues.length / valueWidth; index += 1) {
      const scalar = flatValues.subarray(index * valueWidth, (index + 1) * valueWidth);
      const previousRun = runValues.length - 1;
      if (previousRun >= 0 && runLengths[previousRun]! < maxRunLength &&
          bytesEqual(runValues[previousRun]!, scalar)) {
        runLengths[previousRun] = runLengths[previousRun]! + 1;
      } else {
        runValues.push(scalar);
        runLengths.push(1);
      }
    }
    const runValuesBuffer = concatBytes(runValues);
    const runLengthWidth = runLengthBits / 8;
    const runLengthsBuffer = new Uint8Array(runLengths.length * runLengthWidth);
    const runLengthsView = new DataView(runLengthsBuffer.buffer);
    for (let index = 0; index < runLengths.length; index += 1) {
      const offset = index * runLengthWidth;
      if (runLengthBits === 8) runLengthsView.setUint8(offset, runLengths[index]!);
      else if (runLengthBits === 16) runLengthsView.setUint16(offset, runLengths[index]!, true);
      else runLengthsView.setUint32(offset, runLengths[index]!, true);
    }
    const valueChild = encodeProtoBytes(1, encodeProtoUint(1, BigInt(valueBits)));
    const runLengthChild = encodeProtoBytes(1, encodeProtoUint(1, BigInt(runLengthBits)));
    candidates.push({
      valueEncoding: encodeProtoBytes(8, concatBytes([
        encodeProtoBytes(1, valueChild),
        encodeProtoBytes(2, runLengthChild),
      ])),
      valueBuffers: [runValuesBuffer, runLengthsBuffer],
    });
  }
  return candidates;
}
