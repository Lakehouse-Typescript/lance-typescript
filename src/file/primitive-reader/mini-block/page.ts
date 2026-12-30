import { LanceError } from '../../../errors.js';
import type { LanceFileReader } from '../../reader.js';
import type { LancePageMetadata } from '../../column-metadata.js';
import {
  decodeScalar, decodeVariableValues, isVariableWidthType, primitiveBitWidth,
  primitiveByteWidth, primitiveDictionaryIndexType, primitiveValueType, variableOffsetBits,
} from '../scalar.js';
import type {
  LanceFixedSizeListValue, LancePackedStructField, LancePackedStructValue,
  LancePrimitiveLevelItem, LancePrimitiveLevelPage, LancePrimitiveValue,
} from '../types.js';
import { decodeMiniBlockRleValues, parseMiniBlockValueLayout } from './layout.js';
import {
  alignedEight, decodeFlatBuffer, flatCompression, isListRepDefLayer, maxDefinitionLevel,
  maxVisibleDefinitionLevel, pageLayout,
} from '../page-layout.js';
import {
  decodeMiniBlockDictionaryIndices, decodeMiniBlockLevelBuffer, decodeWrappedMiniBlockChunk,
  miniBlockLevelCompressionLayout, parseMiniBlockDictionaryIndexLayout,
} from './levels.js';
import { decodeDictionaryScalar, dictionaryIndexAsNumber } from '../dictionary/general.js';
import { decodeMiniBlockDictionaryValues } from '../dictionary/values.js';
import { decodeMiniBlockInlineValues } from './bitpacking.js';
import { decodeFixedSizeListChunk } from './fixed-size-list.js';
import { readLevelBuffer } from '../constant-page.js';
import { decodePlanarByteStreamSplitValues } from '../planar/bitpacking.js';
import { fixedSizeListLogicalType, fixedSizeListShape } from '../fixed-size-list-shape.js';
import { decodeFsstValue } from '../fsst.js';

export async function decodeMiniBlockPage(
  reader: LanceFileReader,
  columnIndex: number,
  pageIndex: number,
  page: LancePageMetadata,
  logicalType: string,
  packedStructFields?: readonly LancePackedStructField[],
): Promise<LancePrimitiveLevelPage> {
  const layout = pageLayout(page);
  const valueLayout = parseMiniBlockValueLayout(layout.value);
  const variable = isVariableWidthType(logicalType);
  const hasDictionary = valueLayout.dictionaryEncoding !== undefined;
  const fixedSizeList = logicalType.startsWith('fixed_size_list:')
    ? fixedSizeListLogicalType(logicalType)
    : undefined;
  const packedStruct = valueLayout.valueKind === 'packed-struct';
  const runLengthEncoded = valueLayout.valueKind === 'rle';
  const byteStreamSplit = valueLayout.valueKind === 'byte-stream-split';
  if (hasDictionary && (fixedSizeList !== undefined || packedStruct || logicalType === 'struct')) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Mini-block dictionaries currently require a primitive scalar field');
  }
  if ((variable !== (valueLayout.valueKind === 'variable') && !hasDictionary) ||
    (fixedSizeList !== undefined) !== (valueLayout.valueKind === 'fixed-size-list') ||
    packedStruct !== (packedStructFields !== undefined)) {
    throw new LanceError('CORRUPT_FILE', 'Mini-block value encoding does not match the field type');
  }
  if (runLengthEncoded || byteStreamSplit) {
    const fixedType = hasDictionary ? primitiveDictionaryIndexType(logicalType) : logicalType;
    if ((!hasDictionary && variable) || fixedType === 'bool' || fixedType === 'null') {
      throw new LanceError('CORRUPT_FILE', 'Mini-block fixed-width encoding does not match the field type');
    }
    const expectedBits = primitiveBitWidth(fixedType);
    if (runLengthEncoded && (valueLayout.rle === undefined ||
        valueLayout.rle.values.bitsPerValue !== expectedBits ||
        ![8, 16, 32, 64].includes(expectedBits))) {
      throw new LanceError('CORRUPT_FILE', 'Mini-block RLE width does not match the field type');
    }
    if (byteStreamSplit && valueLayout.byteStreamSplitBits !== expectedBits) {
      throw new LanceError('CORRUPT_FILE', 'Mini-block ByteStreamSplit width does not match the field type');
    }
  }
  const packedStructBitWidths = valueLayout.packedStructBitsPerValue;
  if (packedStruct) {
    if (packedStructFields === undefined || packedStructBitWidths === undefined ||
      packedStructFields.length !== packedStructBitWidths.length) {
      throw new LanceError('CORRUPT_FILE', 'PackedStruct field metadata does not match the schema');
    }
    for (let index = 0; index < packedStructFields.length; index += 1) {
      const field = packedStructFields[index]!;
      const bits = packedStructBitWidths[index]!;
      const expectedBits = field.logicalType === 'bool' ? 8n : BigInt(primitiveBitWidth(field.logicalType));
      if (bits < 8n || bits % 8n !== 0n || bits !== expectedBits) {
        throw new LanceError('CORRUPT_FILE', `PackedStruct width does not match field ${field.name}`);
      }
    }
  }
  const hasLists = valueLayout.layers.some(isListRepDefLayer);
  const maxRep = valueLayout.layers.filter(isListRepDefLayer).length;
  const maxDef = maxDefinitionLevel(valueLayout.layers);
  const maxVisibleDef = maxVisibleDefinitionLevel(valueLayout.layers);
  const leafNullable = valueLayout.layers[0] === 3;
  if (!hasLists && valueLayout.numItems !== page.numRows) {
    throw new LanceError('CORRUPT_FILE', 'Mini-block item count does not match the page row count');
  }
  if (valueLayout.numItems > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Mini-block has too many items for this runtime');
  }
  if (variable && !hasDictionary) {
    const expectedOffsetBits = variableOffsetBits(logicalType);
    if (valueLayout.variableOffsetBits !== expectedOffsetBits) {
      throw new LanceError('CORRUPT_FILE', 'Variable-width offset width does not match the field type');
    }
  }
  if (fixedSizeList !== undefined && fixedSizeListShape(logicalType).itemType === 'null' &&
      valueLayout.fixedSizeListLeafKind !== 'constant') {
    throw new LanceError('CORRUPT_FILE', 'FixedSizeList Null leaves must use Constant encoding');
  }
  const fixedSizeListLeafCompression = fixedSizeList === undefined || valueLayout.fixedSizeListLeafKind === 'constant'
    ? undefined
    : flatCompression(valueLayout.valueEncoding, primitiveBitWidth(fixedSizeListShape(logicalType).itemType));
  const dictionaryIndexLayout = hasDictionary && !runLengthEncoded && !byteStreamSplit
    ? parseMiniBlockDictionaryIndexLayout(
      valueLayout.valueKind,
      valueLayout.valueEncoding,
      primitiveDictionaryIndexType(logicalType),
    )
    : undefined;
  const valueLeafCompression = hasDictionary || variable || fixedSizeList !== undefined || packedStruct ||
    runLengthEncoded || byteStreamSplit
    ? undefined
    : flatCompression(valueLayout.valueEncoding, primitiveBitWidth(logicalType));
  const packedStructBits = packedStruct
    ? packedStructBitWidths!.reduce((total, bits) => total + bits, 0n)
    : 0n;
  if (packedStructBits > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'PackedStruct row width is too large for this runtime');
  }
  const packedStructCompression = packedStruct
    ? flatCompression(valueLayout.valueEncoding, Number(packedStructBits))
    : undefined;
  const repetitionCompression = valueLayout.repetitionEncoding === undefined
    ? undefined
    : miniBlockLevelCompressionLayout(valueLayout.repetitionEncoding, 16);
  const definitionCompression = valueLayout.definitionEncoding === undefined
    ? undefined
    : miniBlockLevelCompressionLayout(valueLayout.definitionEncoding, 16);
  const expectedPageBuffers = 2 + Number(hasDictionary) +
    Number(valueLayout.repetitionIndexDepth > 0n);
  if (page.buffers.length !== expectedPageBuffers) {
    throw new LanceError('CORRUPT_FILE', 'Mini-block page has an unexpected number of buffers');
  }

  const buffers = await reader.readPageBuffers(columnIndex, pageIndex);
  const metadata = buffers[0]!;
  const chunkData = buffers[1]!;
  const dictionaryValues = hasDictionary
    ? await decodeMiniBlockDictionaryValues(
      reader,
      valueLayout.dictionaryEncoding!,
      buffers[2],
      primitiveValueType(logicalType),
      valueLayout.numDictionaryItems,
    )
    : undefined;
  const metadataWordBytes = valueLayout.hasLargeChunk ? 4 : 2;
  if (metadata.byteLength === 0 || metadata.byteLength % metadataWordBytes !== 0) {
    throw new LanceError('CORRUPT_FILE', 'Mini-block chunk metadata has an invalid length');
  }
  const view = new DataView(metadata.buffer, metadata.byteOffset, metadata.byteLength);
  const numChunks = metadata.byteLength / metadataWordBytes;
  let totalItems = 0n;
  let chunkOffset = 0;
  let rowStarts = 0n;
  const items: LancePrimitiveLevelItem[] = [];

  for (let chunkIndex = 0; chunkIndex < numChunks; chunkIndex += 1) {
    const word = valueLayout.hasLargeChunk
      ? view.getUint32(chunkIndex * 4, true)
      : view.getUint16(chunkIndex * 2, true);
    const sizeWords = Math.floor(word / 16);
    const chunkLength = (sizeWords + 1) * 8;
    const logValues = word & 0x0f;
    const isLastChunk = chunkIndex === numChunks - 1;
    if (!isLastChunk && logValues === 0) {
      throw new LanceError('CORRUPT_FILE', 'Non-final mini-block chunk has no value count');
    }
    const chunkItems = isLastChunk
      ? valueLayout.numItems - totalItems
      : 1n << BigInt(logValues);
    if (chunkItems < 0n || totalItems + chunkItems > valueLayout.numItems) {
      throw new LanceError('CORRUPT_FILE', 'Mini-block chunk value counts exceed the page item count');
    }
    if (chunkItems === 0n && (!isLastChunk || !hasLists)) {
      throw new LanceError('CORRUPT_FILE', 'Mini-block chunk has no leaf values');
    }
    if (isLastChunk && logValues !== 0 && (1n << BigInt(logValues)) !== chunkItems) {
      throw new LanceError('CORRUPT_FILE', 'Final mini-block count does not match its metadata');
    }
    const chunkEnd = chunkOffset + chunkLength;
    if (!Number.isSafeInteger(chunkLength) || chunkEnd > chunkData.byteLength) {
      throw new LanceError('CORRUPT_FILE', 'Mini-block chunk extends past its data buffer');
    }
    const encodedChunk = chunkData.subarray(chunkOffset, chunkEnd);
    const chunk = await decodeWrappedMiniBlockChunk(
      reader,
      encodedChunk,
      valueLayout.outerBufferCompressions,
    );
    const sizeWidth = valueLayout.hasLargeChunk ? 4 : 2;
    const repetitionSizeWidth = valueLayout.repetitionEncoding === undefined ? 0 : 2;
    const definitionSizeWidth = valueLayout.definitionEncoding === undefined ? 0 : 2;
    const headerSize = 2 + repetitionSizeWidth + definitionSizeWidth + valueLayout.numBuffers * sizeWidth;
    if (chunk.byteLength < alignedEight(headerSize)) {
      throw new LanceError('CORRUPT_FILE', 'Mini-block chunk header is truncated');
    }
    const chunkView = new DataView(chunk.buffer, chunk.byteOffset, chunk.byteLength);
    const numLevels = chunkView.getUint16(0, true);
    const hasStructuralLevels = valueLayout.repetitionEncoding !== undefined ||
      valueLayout.definitionEncoding !== undefined;
    const levelCount = hasStructuralLevels ? BigInt(numLevels) : chunkItems;
    if (levelCount > BigInt(Number.MAX_SAFE_INTEGER)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Mini-block has too many structural levels for this runtime');
    }
    let sizeOffset = 2;
    let repetitionSize = 0;
    if (valueLayout.repetitionEncoding !== undefined) {
      repetitionSize = chunkView.getUint16(sizeOffset, true);
      sizeOffset += 2;
    }
    let definitionSize = 0;
    if (valueLayout.definitionEncoding !== undefined) {
      definitionSize = chunkView.getUint16(sizeOffset, true);
      sizeOffset += 2;
    }
    const encodedBufferSizes: number[] = [];
    for (let bufferIndex = 0; bufferIndex < valueLayout.numBuffers; bufferIndex += 1) {
      encodedBufferSizes.push(valueLayout.hasLargeChunk
        ? chunkView.getUint32(sizeOffset, true)
        : chunkView.getUint16(sizeOffset, true));
      sizeOffset += sizeWidth;
    }
    let structuralOffset = alignedEight(headerSize);
    let repetitions: Uint16Array | undefined;
    let definitions: Uint16Array | undefined;
    if (valueLayout.repetitionEncoding !== undefined) {
      const encoded = chunk.subarray(structuralOffset, structuralOffset + repetitionSize);
      const decoded = await decodeMiniBlockLevelBuffer(reader, encoded, repetitionCompression!, levelCount);
      repetitions = readLevelBuffer(decoded, 0, decoded.byteLength);
      structuralOffset = alignedEight(structuralOffset + repetitionSize);
    } else if (hasLists) {
      throw new LanceError('CORRUPT_FILE', 'Mini-block list layers have no repetition levels');
    }
    if (valueLayout.definitionEncoding !== undefined) {
      const encoded = chunk.subarray(structuralOffset, structuralOffset + definitionSize);
      const decoded = await decodeMiniBlockLevelBuffer(reader, encoded, definitionCompression!, levelCount);
      definitions = readLevelBuffer(decoded, 0, decoded.byteLength);
      structuralOffset = alignedEight(structuralOffset + definitionSize);
    }
    const valueBuffers: Uint8Array[] = [];
    let valueBufferOffset = structuralOffset;
    for (const encodedSize of encodedBufferSizes) {
      const valueEnd = valueBufferOffset + encodedSize;
      if (!Number.isSafeInteger(valueEnd) || valueEnd > chunk.byteLength) {
        throw new LanceError('CORRUPT_FILE', 'Mini-block value buffer extends past its chunk');
      }
      valueBuffers.push(chunk.subarray(valueBufferOffset, valueEnd));
      valueBufferOffset = alignedEight(valueEnd);
    }
    let visibleItemCount = 0n;
    for (let levelIndex = 0; levelIndex < Number(levelCount); levelIndex += 1) {
      const repetition = repetitions?.[levelIndex] ?? 0;
      const definition = definitions?.[levelIndex] ?? 0;
      if (repetition > maxRep || definition > maxDef) {
        throw new LanceError('CORRUPT_FILE', 'Mini-block structural level exceeds its schema depth');
      }
      if (repetition === maxRep && maxRep > 0) rowStarts += 1n;
      if (definition <= maxVisibleDef) visibleItemCount += 1n;
    }
    if (visibleItemCount !== chunkItems) {
      throw new LanceError('CORRUPT_FILE', 'Mini-block levels do not map to the declared leaf item count');
    }

    if (valueBufferOffset !== chunk.byteLength) {
      throw new LanceError('CORRUPT_FILE', 'Mini-block value buffers do not cover their chunk');
    }
    let decodedValues: readonly LancePrimitiveValue[] | undefined;
    let decodedDictionaryIndices: readonly number[] | undefined;
    let decodedFixedSizeLists: readonly LanceFixedSizeListValue[] | undefined;
    let decodedPackedStructs: readonly LancePackedStructValue[] | undefined;
    if (packedStruct) {
      const fields = packedStructFields!;
      const rowBytes = fields.reduce((total, field) => total + primitiveByteWidth(field.logicalType), 0);
      const expectedBytesBig = chunkItems * BigInt(rowBytes);
      if (!Number.isSafeInteger(rowBytes) || expectedBytesBig > BigInt(Number.MAX_SAFE_INTEGER)) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'PackedStruct mini-block is too large for this runtime');
      }
      const valueBytes = await decodeFlatBuffer(
        reader,
        valueBuffers[0]!,
        { outer: [], buffer: packedStructCompression },
        Number(expectedBytesBig),
      );
      const values: LancePackedStructValue[] = [];
      const offsets: number[] = [];
      let fieldOffset = 0;
      for (const field of fields) {
        offsets.push(fieldOffset);
        fieldOffset += primitiveByteWidth(field.logicalType);
      }
      for (let row = 0; row < Number(chunkItems); row += 1) {
        const rowOffset = row * rowBytes;
        const value: Record<string, LancePrimitiveValue> = {};
        for (let fieldIndex = 0; fieldIndex < fields.length; fieldIndex += 1) {
          const field = fields[fieldIndex]!;
          value[field.name] = decodeScalar(
            valueBytes,
            rowOffset + offsets[fieldIndex]!,
            field.logicalType,
          );
        }
        values.push(value);
      }
      decodedPackedStructs = values;
    } else if (fixedSizeList !== undefined) {
      decodedFixedSizeLists = await decodeFixedSizeListChunk(
        reader,
        valueBuffers,
        chunkItems,
        logicalType,
        valueLayout.fixedSizeListLayers,
        valueLayout.fixedSizeListLeafKind!,
        fixedSizeListLeafCompression,
      );
    } else {
      const encodedValueBytes = valueBuffers[0]!;
      if (hasDictionary) {
        const indexType = primitiveDictionaryIndexType(logicalType);
        if (runLengthEncoded) {
          decodedDictionaryIndices = (await decodeMiniBlockRleValues(
            reader, valueLayout.rle!, valueBuffers, Number(chunkItems), indexType,
          )).map(dictionaryIndexAsNumber);
        } else if (byteStreamSplit) {
          decodedDictionaryIndices = decodePlanarByteStreamSplitValues(
            encodedValueBytes, Number(chunkItems), indexType,
          ).map(dictionaryIndexAsNumber);
        } else {
          decodedDictionaryIndices = await decodeMiniBlockDictionaryIndices(
            reader, encodedValueBytes, chunkItems, dictionaryIndexLayout!,
          );
        }
      } else if (valueLayout.valueKind === 'inline-bitpacked') {
        decodedValues = await decodeMiniBlockInlineValues(
          reader,
          encodedValueBytes,
          chunkItems,
          logicalType,
          valueLayout.valueEncoding,
        );
      } else if (variable) {
        const variableType = valueLayout.fsstTable === undefined
          ? logicalType
          : logicalType === 'string' || logicalType === 'large_string'
            ? logicalType === 'string' ? 'binary' : 'large_binary'
            : logicalType;
        const variableValues = decodeVariableValues(
          encodedValueBytes,
          chunkItems,
          variableType,
          valueLayout.variableOffsetBits!,
        );
        decodedValues = valueLayout.fsstTable === undefined
          ? variableValues
          : variableValues.map((value) => {
            if (value === null) return null;
            if (!(value instanceof Uint8Array)) {
              throw new LanceError('CORRUPT_FILE', 'Mini-block FSST values must decode to binary');
            }
            return decodeDictionaryScalar(decodeFsstValue(value, valueLayout.fsstTable!), logicalType);
          });
      } else if (runLengthEncoded) {
        decodedValues = await decodeMiniBlockRleValues(
          reader,
          valueLayout.rle!,
          valueBuffers,
          Number(chunkItems),
          logicalType,
        );
      } else if (byteStreamSplit) {
        decodedValues = decodePlanarByteStreamSplitValues(
          valueBuffers[0]!,
          Number(chunkItems),
          logicalType,
        );
      } else {
        const expectedSizeBig = logicalType === 'bool'
          ? (chunkItems + 7n) / 8n
          : chunkItems * BigInt(primitiveByteWidth(logicalType));
        if (expectedSizeBig > BigInt(Number.MAX_SAFE_INTEGER)) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'Mini-block value buffer is too large for this runtime');
        }
        const valueBytes = await decodeFlatBuffer(
          reader,
          encodedValueBytes,
          { outer: [], buffer: valueLeafCompression },
          Number(expectedSizeBig),
        );
        if (logicalType === 'bool') {
          const decoded: boolean[] = [];
          for (let item = 0n; item < chunkItems; item += 1n) {
            const index = Number(item);
            decoded.push((valueBytes[Math.floor(index / 8)]! & (1 << (index % 8))) !== 0);
          }
          decodedValues = decoded;
        } else {
          const width = primitiveByteWidth(logicalType);
          const decoded: LancePrimitiveValue[] = [];
          for (let item = 0n; item < chunkItems; item += 1n) {
            decoded.push(decodeScalar(valueBytes, Number(item) * width, logicalType));
          }
          decodedValues = decoded;
        }
      }
    }

    let visibleIndex = 0;
    for (let levelIndex = 0; levelIndex < Number(levelCount); levelIndex += 1) {
      const definition = definitions?.[levelIndex] ?? 0;
      const repetition = repetitions?.[levelIndex] ?? 0;
      let value: LancePrimitiveValue | LanceFixedSizeListValue | LancePackedStructValue | undefined;
      if (definition <= maxVisibleDef) {
        if (hasDictionary) {
          const dictionaryIndex = decodedDictionaryIndices![visibleIndex++]!;
          if (leafNullable && definition === 1) {
            value = null;
          } else {
            if (dictionaryIndex >= dictionaryValues!.length) {
              throw new LanceError('CORRUPT_FILE', 'Mini-block dictionary index is outside the dictionary');
            }
            value = dictionaryValues![dictionaryIndex]!;
          }
        } else {
          value = packedStruct
            ? decodedPackedStructs![visibleIndex++]!
            : fixedSizeList === undefined
              ? decodedValues![visibleIndex++]!
              : decodedFixedSizeLists![visibleIndex++]!;
          if (leafNullable && definition === 1) value = null;
        }
      }
      items.push({ repetitionLevel: repetition, definitionLevel: definition, value });
    }
    const decodedValueCount = hasDictionary
      ? decodedDictionaryIndices!.length
      : packedStruct
        ? decodedPackedStructs!.length
        : fixedSizeList === undefined
          ? decodedValues!.length
          : decodedFixedSizeLists!.length;
    if (visibleIndex !== decodedValueCount) {
      throw new LanceError('CORRUPT_FILE', 'Mini-block values do not match its structural levels');
    }
    totalItems += chunkItems;
    chunkOffset = chunkEnd;
  }

  if (totalItems !== valueLayout.numItems || chunkOffset !== chunkData.byteLength) {
    throw new LanceError('CORRUPT_FILE', 'Mini-block metadata does not cover its item and data buffers');
  }
  if (hasLists) {
    if (rowStarts !== page.numRows) {
      throw new LanceError('CORRUPT_FILE', 'Mini-block repetition levels do not match the page row count');
    }
  } else if (BigInt(items.length) !== page.numRows) {
    throw new LanceError('CORRUPT_FILE', 'Mini-block levels do not match the page row count');
  }
  return { numRows: page.numRows, layers: valueLayout.layers, items };
}

export function* miniBlockValues(decoded: LancePrimitiveLevelPage): Iterable<LancePrimitiveValue> {
  if (decoded.layers.some(isListRepDefLayer)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Primitive value streaming cannot flatten a list field');
  }
  for (const item of decoded.items) {
    if (item.value === undefined) {
      throw new LanceError('CORRUPT_FILE', 'Primitive page has an invisible item without a list layer');
    }
    if (Array.isArray(item.value)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Primitive value streaming cannot flatten a FixedSizeList value');
    }
    yield item.value as LancePrimitiveValue;
  }
}
