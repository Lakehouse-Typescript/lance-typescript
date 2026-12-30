import { LanceError } from '../../../errors.js';
import { decodePcoFloatFile } from '../../pco.js';
import type { LanceFileReader } from '../../reader.js';
import { decodeScalar, primitiveBitWidth, primitiveByteWidth, utf8Decoder } from '../scalar.js';
import type { LanceFixedSizeListValue, LancePrimitiveValue } from '../types.js';
import type { PlanarChunkedValuesLayout } from './layout.js';
import {
  decodePlanarByteStreamSplitValues, decodePlanarChunkedInlineBitpacked,
  decodePlanarChunkedOutOfLineBitpacked, decodePlanarIntegerBitpackingChunk,
  decodePlanarShiftedBitpacked,
} from './bitpacking.js';
import { decodePlanarChunkedVariableBytes } from './variable.js';
import { decodePlanarAlpChunk } from './alp.js';
import { assemblePlanarFixedSizeListValues, decodePlanarFixedSizeListValidity } from './zipped-lists.js';
import { safePlanarSparseDomainSize } from './sparse-structure.js';
import { decodeFsstValue } from '../fsst.js';

export async function decodePlanarChunkedScalarChunk(
  reader: LanceFileReader,
  layout: PlanarChunkedValuesLayout,
  logicalType: string,
  chunkItems: bigint,
  valueBuffers: readonly Uint8Array[],
): Promise<readonly (LancePrimitiveValue | LanceFixedSizeListValue)[]> {
  if (chunkItems > BigInt(Number.MAX_SAFE_INTEGER) || valueBuffers.length !== layout.numBuffers) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Planar Chunked scalar chunk is too large or has an invalid buffer count');
  }
  const decodedBuffers = [...valueBuffers];
  let scalarItemCount = chunkItems;
  for (const layer of layout.fixedSizeListLayers) {
    scalarItemCount *= BigInt(layer.dimension);
    if (scalarItemCount > BigInt(Number.MAX_SAFE_INTEGER)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Planar Chunked FixedSizeList values exceed the runtime limit');
    }
  }
  const itemCount = safePlanarSparseDomainSize(chunkItems, 'Chunked FixedSizeList row');
  const scalarCount = safePlanarSparseDomainSize(scalarItemCount, 'Chunked FixedSizeList child');
  const validityByLayer: Array<readonly boolean[] | undefined> = [];
  let validityBufferIndex = 0;
  let cumulativeDimension = 1n;
  for (const layer of layout.fixedSizeListLayers) {
    cumulativeDimension *= BigInt(layer.dimension);
    const childCount = safePlanarSparseDomainSize(
      chunkItems * cumulativeDimension,
      'Chunked FixedSizeList validity',
    );
    if (!layer.hasValidity) {
      validityByLayer.push(undefined);
      continue;
    }
    const validityBuffer = decodedBuffers[validityBufferIndex];
    if (validityBuffer === undefined) {
      throw new LanceError('CORRUPT_FILE', 'Planar Chunked FixedSizeList child validity buffer is missing');
    }
    validityByLayer.push(decodePlanarFixedSizeListValidity(
      validityBuffer,
      childCount,
      'Planar Chunked FixedSizeList',
    ));
    validityBufferIndex += 1;
  }
  if (validityBufferIndex !== layout.fixedSizeListValidityBuffers) {
    throw new LanceError('INTERNAL_ERROR', 'Planar Chunked FixedSizeList validity buffer count is inconsistent');
  }
  const leafBuffers = decodedBuffers.slice(layout.fixedSizeListValidityBuffers);
  if (leafBuffers.length > 0) {
    let first = leafBuffers[0]!;
    for (const scheme of layout.chunkCompressions) first = await reader.decompressBuffer(scheme, first);
    leafBuffers[0] = first;
  }
  const finish = (values: readonly LancePrimitiveValue[]) => {
    if (values.length !== scalarCount) {
      throw new LanceError('CORRUPT_FILE', 'Planar Chunked scalar count does not match its FixedSizeList shape');
    }
    return assemblePlanarFixedSizeListValues(
      values,
      itemCount,
      layout.fixedSizeListLayers,
      validityByLayer,
    );
  };

  if (layout.valueKind === 'constant' || layout.valueKind === 'null-constant') {
    if (leafBuffers.length !== 0 || layout.chunkCompressions.length > 0) {
      throw new LanceError('CORRUPT_FILE', 'Planar Chunked Constant values have unexpected value buffers');
    }
    const values = Array.from({ length: scalarCount }, () => {
      const constant = layout.valueKind === 'null-constant' ? null : layout.constantValue!;
      return constant instanceof Uint8Array ? constant.slice() : constant;
    });
    return finish(values);
  }
  if (layout.valueKind === 'flat') {
    const valueBits = logicalType === 'bool' ? 1 : primitiveBitWidth(logicalType);
    const expectedByteLength = logicalType === 'bool'
      ? Math.ceil(scalarCount / 8)
      : scalarCount * primitiveByteWidth(logicalType);
    const bytes = leafBuffers[0]!;
    if (!Number.isSafeInteger(expectedByteLength) || bytes.byteLength !== expectedByteLength) {
      throw new LanceError('CORRUPT_FILE', 'Planar Chunked Flat buffer length does not match its item count');
    }
    const values: LancePrimitiveValue[] = [];
    if (logicalType === 'bool') {
      for (let index = 0; index < scalarCount; index += 1) {
        values.push((bytes[Math.floor(index / 8)]! & (1 << (index % 8))) !== 0);
      }
    } else {
      const valueWidth = valueBits / 8;
      for (let index = 0; index < scalarCount; index += 1) {
        values.push(decodeScalar(bytes, index * valueWidth, logicalType));
      }
    }
    return finish(values);
  }

  if (layout.valueKind === 'pcodec') {
    if ((layout.valueBits !== 16 && layout.valueBits !== 32 && layout.valueBits !== 64) ||
      leafBuffers.length !== 1 || itemCount === 0 || scalarCount % itemCount !== 0) {
      throw new LanceError('CORRUPT_FILE', 'Planar Pcodec buffer does not match its value descriptor');
    }
    const width = layout.valueBits as 16 | 32 | 64;
    const decoded = decodePcoFloatFile(leafBuffers[0]!, width, scalarCount);
    const valueWidth = width / 8;
    const values = new Array<LancePrimitiveValue>(scalarCount);
    const dimension = scalarCount / itemCount;
    for (let position = 0; position < dimension; position += 1) {
      for (let row = 0; row < itemCount; row += 1) {
        const itemMajorIndex = position * itemCount + row;
        const rowMajorIndex = row * dimension + position;
        values[rowMajorIndex] = decodeScalar(decoded, itemMajorIndex * valueWidth, logicalType);
      }
    }
    return finish(values);
  }

  if (layout.valueKind === 'rle') {
    if (layout.valueBits === undefined || layout.rleRunLengthBits === undefined || leafBuffers.length !== 2) {
      throw new LanceError('CORRUPT_FILE', 'Planar Chunked RLE buffers do not match their descriptor');
    }
    const valueWidth = layout.valueBits / 8;
    const runLengthWidth = layout.rleRunLengthBits / 8;
    const valueBuffer = layout.rleValuesCompression === undefined
      ? leafBuffers[0]!
      : await reader.decompressBuffer(layout.rleValuesCompression, leafBuffers[0]!);
    const runLengthBuffer = layout.rleRunLengthsCompression === undefined
      ? leafBuffers[1]!
      : await reader.decompressBuffer(layout.rleRunLengthsCompression, leafBuffers[1]!);
    if (valueBuffer.byteLength === 0 || valueBuffer.byteLength % valueWidth !== 0) {
      throw new LanceError('CORRUPT_FILE', 'Planar Chunked RLE values do not contain whole fixed-width values');
    }
    const runCount = valueBuffer.byteLength / valueWidth;
    const expectedRunLengthBytes = runCount * runLengthWidth;
    if (!Number.isSafeInteger(expectedRunLengthBytes) || runLengthBuffer.byteLength !== expectedRunLengthBytes) {
      throw new LanceError('CORRUPT_FILE', 'Planar Chunked RLE run lengths do not match the run values');
    }
    const runs = new DataView(runLengthBuffer.buffer, runLengthBuffer.byteOffset, runLengthBuffer.byteLength);
    const values = new Array<LancePrimitiveValue>(scalarCount);
    let outputOffset = 0;
    for (let run = 0; run < runCount; run += 1) {
      const lengthOffset = run * runLengthWidth;
      const runLength = layout.rleRunLengthBits === 8
        ? runs.getUint8(lengthOffset)
        : layout.rleRunLengthBits === 16
          ? runs.getUint16(lengthOffset, true)
          : runs.getUint32(lengthOffset, true);
      if (runLength === 0 || runLength > scalarCount - outputOffset) {
        throw new LanceError('CORRUPT_FILE', 'Planar Chunked RLE run lengths must be positive and cover the scalar domain');
      }
      const value = decodeScalar(valueBuffer, run * valueWidth, logicalType);
      values.fill(value, outputOffset, outputOffset + runLength);
      outputOffset += runLength;
    }
    if (outputOffset !== scalarCount) {
      throw new LanceError('CORRUPT_FILE', 'Planar Chunked RLE run lengths do not cover the scalar domain');
    }
    return finish(values);
  }

  if (layout.valueKind === 'integer-bitpacked') {
    if (layout.valueBits === undefined || leafBuffers.length !== 1 ||
      ![8, 16, 32, 64].includes(layout.valueBits)) {
      throw new LanceError('CORRUPT_FILE', 'Planar IntegerBitpacking buffer does not match its descriptor');
    }
    return finish(decodePlanarIntegerBitpackingChunk(
      leafBuffers[0]!,
      scalarCount,
      logicalType,
      layout.valueBits as 8 | 16 | 32 | 64,
    ));
  }

  if (layout.valueKind === 'alp') {
    if (layout.valueBits !== 32 && layout.valueBits !== 64) {
      throw new LanceError('CORRUPT_FILE', 'Planar ALP descriptor has an unsupported float width');
    }
    return finish(decodePlanarAlpChunk(
      leafBuffers,
      scalarCount,
      logicalType,
      layout.valueBits,
    ));
  }

  if (layout.valueKind === 'shifted-bitpacked') {
    if (layout.valueBits === undefined || layout.packedBits === undefined ||
      layout.trailingZeroBits === undefined || leafBuffers.length !== 1 ||
      ![16, 32, 64].includes(layout.valueBits)) {
      throw new LanceError('CORRUPT_FILE', 'Planar ShiftedBitpacking buffer does not match its descriptor');
    }
    const bytes = decodePlanarShiftedBitpacked(
      leafBuffers[0]!,
      scalarCount,
      layout.valueBits as 16 | 32 | 64,
      layout.packedBits,
      layout.trailingZeroBits,
    );
    const widthBytes = layout.valueBits / 8;
    return finish(Array.from({ length: scalarCount }, (_, index) =>
      decodeScalar(bytes, index * widthBytes, logicalType)));
  }

  if (layout.valueKind === 'byte-stream-split' ||
    layout.valueKind === 'inline-bitpacked' ||
    layout.valueKind === 'out-of-line-bitpacked') {
    if (layout.valueBits === undefined) {
      throw new LanceError('CORRUPT_FILE', 'Planar Chunked fixed-width codec has no value width');
    }
    const widthBytes = layout.valueBits / 8;
    let bytes = leafBuffers[0]!;
    if (layout.valueKind === 'byte-stream-split') {
      if (leafBuffers.length !== 1) {
        throw new LanceError('CORRUPT_FILE', 'Planar Chunked ByteStreamSplit requires one value buffer');
      }
      return finish(decodePlanarByteStreamSplitValues(bytes, scalarCount, logicalType));
    } else if (layout.valueKind === 'inline-bitpacked') {
      bytes = decodePlanarChunkedInlineBitpacked(bytes, scalarCount, layout.valueBits as 8 | 16 | 32 | 64 | 128);
    } else {
      if (layout.packedBits === undefined) {
        throw new LanceError('CORRUPT_FILE', 'Planar Chunked OutOfLineBitpacking has no packed width');
      }
      bytes = decodePlanarChunkedOutOfLineBitpacked(
        bytes,
        scalarCount,
        layout.valueBits as 8 | 16 | 32 | 64 | 128,
        layout.packedBits,
      );
    }
    const expectedLength = scalarCount * widthBytes;
    if (!Number.isSafeInteger(expectedLength) || bytes.byteLength !== expectedLength) {
      throw new LanceError('CORRUPT_FILE', 'Planar Chunked decoded value length does not match its item count');
    }
    return finish(Array.from({ length: scalarCount }, (_, index) =>
      decodeScalar(bytes, index * widthBytes, logicalType)));
  }

  if (layout.valueKind !== 'variable') {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Planar Chunked scalar codec is not supported');
  }

  if (layout.offsetEncoding === undefined || layout.offsetBits === undefined) {
    throw new LanceError('CORRUPT_FILE', 'Planar Chunked Variable offsets are incomplete');
  }
  const compressedValues = await decodePlanarChunkedVariableBytes(reader, layout, chunkItems, leafBuffers);
  const values: LancePrimitiveValue[] = [];
  const decoder = logicalType === 'string' || logicalType === 'large_string'
    ? utf8Decoder
    : undefined;
  for (let index = 0; index < itemCount; index += 1) {
    const encoded = compressedValues[index]!;
    const itemBytes = layout.fsstTable === undefined
      ? encoded
      : decodeFsstValue(encoded, layout.fsstTable);
    if (decoder === undefined) {
      values.push(itemBytes.slice());
    } else {
      try {
        values.push(decoder.decode(itemBytes));
      } catch (error) {
        throw new LanceError('CORRUPT_FILE', 'Planar Chunked string contains invalid UTF-8', { cause: error });
      }
    }
  }
  return finish(values);
}
