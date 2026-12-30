import { LanceError } from '../../../errors.js';
import type { LanceFileReader } from '../../reader.js';
import { asBytes, asInteger, readProtoFields } from '../../../protobuf/wire.js';
import { decodeLanceGenericUnsignedBlock } from '../../generic-unsigned.js';
import {
  decodeScalar, isVariableWidthType, littleEndianInteger, primitiveBitWidth,
  primitiveByteWidth,
} from '../scalar.js';
import type { LanceFixedSizeListValue, LancePrimitiveValue } from '../types.js';
import {
  decodeDictionaryScalar, oneCompressiveVariant, unwrapGeneralDictionaryBlock,
} from './general.js';
import { decodeFramedRleValues } from './framed-rle.js';
import { decodeMiniBlockDictionaryValues, decodeVariableDictionaryValues } from './values.js';
import { decodePlanarPcodecDictionaryItems, findPlanarDictionaryPcodecEncoding } from './pcodec.js';
import {
  planarDictionaryUsesByteStreamSplit, planarDictionaryUsesFramedRle,
  planarDictionaryUsesGeneralBitpacking, validatePlanarDictionaryVariableEncoding,
} from './encoding.js';
import { decodePlanarConstantScalar } from '../constant-page.js';
import {
  type PlanarChunkedValuesLayout, parsePlanarShiftedBitpackingDescriptor,
  parsePlanarZippedCompression,
} from '../planar/layout.js';
import {
  planarBitpackingWidths, planarByteStreamSplitWidth, planarEncodingVariant,
} from '../planar/encoding.js';
import {
  assemblePlanarFixedSizeListValues, decodePlanarAxisDeltaZippedRow,
  decodePlanarFixedSizeListValidity, decodePlanarFixedSizeListZippedRow,
} from '../planar/zipped-lists.js';
import { safePlanarSparseDomainSize } from '../planar/sparse-structure.js';
import { decodeFsstValue, parseFsstSymbolTable } from '../fsst.js';

function planarInlineBitpackedFrameEnd(
  bytes: Uint8Array,
  start: number,
  itemCount: number,
  widthBits: number,
): number {
  if (![8, 16, 32, 64, 128].includes(widthBits)) {
    throw new LanceError('CORRUPT_FILE', 'Planar InlineBitpacking row width is invalid');
  }
  const widthBytes = widthBits / 8;
  let offset = start;
  for (let item = 0; item < itemCount; item += 1024) {
    if (offset + widthBytes > bytes.byteLength) {
      throw new LanceError('CORRUPT_FILE', 'Planar InlineBitpacking row header is truncated');
    }
    const packedBits = littleEndianInteger(bytes, offset, widthBytes);
    if (packedBits > BigInt(widthBits)) {
      throw new LanceError('CORRUPT_FILE', 'Planar InlineBitpacking row width exceeds its scalar type');
    }
    const packedBytes = Number(packedBits) * 128;
    const nextOffset = offset + widthBytes + packedBytes;
    if (!Number.isSafeInteger(nextOffset) || nextOffset > bytes.byteLength) {
      throw new LanceError('CORRUPT_FILE', 'Planar InlineBitpacking row payload is truncated');
    }
    offset = nextOffset;
  }
  return offset;
}

export async function decodePlanarChunkedDictionaryItems(
  reader: LanceFileReader,
  dictionary: NonNullable<PlanarChunkedValuesLayout['dictionary']>,
  bytes: Uint8Array,
  logicalType: string,
): Promise<readonly (LancePrimitiveValue | LanceFixedSizeListValue)[]> {
  if (dictionary.numItems > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Planar Chunked dictionary is too large for this runtime');
  }
  const itemCount = Number(dictionary.numItems);
  if (findPlanarDictionaryPcodecEncoding(dictionary.compression) !== undefined) {
    return decodePlanarPcodecDictionaryItems(reader, dictionary, bytes, logicalType, itemCount);
  }
  if (dictionary.fixedSizeListLayers.length > 0) {
    const fixedSizeListItemCount = safePlanarSparseDomainSize(
      dictionary.numItems,
      'Chunked dictionary FixedSizeList item',
    );
    if (isVariableWidthType(logicalType)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Planar FixedSizeList dictionary rows require fixed-width child values');
    }
    const unwrapped = await unwrapGeneralDictionaryBlock(reader, dictionary.compression, bytes);
    if (unwrapped.bytes === undefined) {
      throw new LanceError('CORRUPT_FILE', 'Planar Chunked FixedSizeList dictionary has no data buffer');
    }
    const itemCompression = parsePlanarZippedCompression(
      unwrapped.encoding,
      'Planar Chunked FixedSizeList dictionary compression',
      logicalType,
    );
    if (itemCompression.fixedSizeListLayers.length !== dictionary.fixedSizeListLayers.length ||
      itemCompression.fixedSizeListLayers.some((layer, index) =>
        layer.dimension !== dictionary.fixedSizeListLayers[index]!.dimension ||
        layer.hasValidity !== dictionary.fixedSizeListLayers[index]!.hasValidity)) {
      throw new LanceError('CORRUPT_FILE', 'Planar Chunked FixedSizeList dictionary dimensions changed after decompression');
    }

    if (itemCompression.axisDelta !== undefined) {
      const rowElementCountBig = itemCompression.fixedSizeListLayers.reduce(
        (count, layer) => count * BigInt(layer.dimension),
        1n,
      );
      const rowByteLengthBig = rowElementCountBig * BigInt(primitiveByteWidth(logicalType));
      const expectedByteLength = BigInt(itemCount) * rowByteLengthBig;
      if (rowByteLengthBig > BigInt(Number.MAX_SAFE_INTEGER) ||
        expectedByteLength > BigInt(Number.MAX_SAFE_INTEGER) ||
        BigInt(unwrapped.bytes.byteLength) !== expectedByteLength) {
        throw new LanceError('CORRUPT_FILE', 'Planar Chunked AxisDelta dictionary rows do not match their descriptor');
      }
      const rowByteLength = Number(rowByteLengthBig);
      return Array.from({ length: itemCount }, (_, index) =>
        decodePlanarAxisDeltaZippedRow(
          unwrapped.bytes!.subarray(index * rowByteLength, (index + 1) * rowByteLength),
          logicalType,
          itemCompression,
        ));
    }

    let leafCountBig = 1n;
    let validityBytes = 0;
    for (const layer of itemCompression.fixedSizeListLayers) {
      leafCountBig *= BigInt(layer.dimension);
      const childCount = safePlanarSparseDomainSize(leafCountBig, 'Chunked dictionary FixedSizeList child');
      if (layer.hasValidity) validityBytes += Math.ceil(childCount / 8);
    }
    const leafCount = safePlanarSparseDomainSize(leafCountBig, 'Chunked dictionary FixedSizeList leaf');
    const leaf = planarEncodingVariant(itemCompression.leafCompression, 'Planar Chunked FixedSizeList dictionary leaf');
    let leafBytesPerRow: number | undefined;
    let inlineBitpackingWidth: number | undefined;
    const expectedBits = logicalType === 'bool' ? 1 : primitiveBitWidth(logicalType);
    if (leaf.number === 1) {
      let bits: bigint | undefined;
      let hasDataCompression = false;
      for (const field of readProtoFields(leaf.value)) {
        if (field.number === 1) bits = asInteger(field, 'Planar Chunked FixedSizeList dictionary Flat width');
        else if (field.number === 2) hasDataCompression = true;
      }
      const expectedLeafBytes = logicalType === 'bool'
        ? Math.ceil(leafCount / 8)
        : leafCount * primitiveByteWidth(logicalType);
      if (bits !== BigInt(expectedBits) || hasDataCompression || !Number.isSafeInteger(expectedLeafBytes)) {
        throw new LanceError('CORRUPT_FILE', 'Planar Chunked FixedSizeList dictionary Flat values do not match their row shape');
      }
      leafBytesPerRow = expectedLeafBytes;
    } else if (leaf.number === 3) {
      decodePlanarConstantScalar(
        leaf.value,
        logicalType,
        'Planar Chunked FixedSizeList dictionary',
      );
      leafBytesPerRow = 0;
    } else if (leaf.number === 8) {
      const totalLeafCountBig = leafCountBig * BigInt(fixedSizeListItemCount);
      if (totalLeafCountBig > BigInt(Number.MAX_SAFE_INTEGER)) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Planar Chunked FixedSizeList dictionary RLE is too large for this runtime');
      }
      const validityByLayer: Array<readonly boolean[] | undefined> = [];
      let validityOffset = 0;
      let childCountBig = BigInt(fixedSizeListItemCount);
      for (const layer of itemCompression.fixedSizeListLayers) {
        childCountBig *= BigInt(layer.dimension);
        const childCount = safePlanarSparseDomainSize(childCountBig, 'Chunked dictionary FixedSizeList RLE child');
        if (!layer.hasValidity) {
          validityByLayer.push(undefined);
          continue;
        }
        const bitmapBytes = Math.ceil(childCount / 8);
        const end = validityOffset + bitmapBytes;
        if (!Number.isSafeInteger(end) || end > unwrapped.bytes.byteLength) {
          throw new LanceError('CORRUPT_FILE', 'Planar Chunked FixedSizeList dictionary RLE validity is truncated');
        }
        validityByLayer.push(decodePlanarFixedSizeListValidity(
          unwrapped.bytes.subarray(validityOffset, end),
          childCount,
          'Planar Chunked FixedSizeList dictionary RLE',
        ));
        validityOffset = end;
      }
      const scalarValues = await decodeFramedRleValues(
        reader,
        leaf.value,
        unwrapped.bytes.subarray(validityOffset),
        logicalType,
        Number(totalLeafCountBig),
      );
      return assemblePlanarFixedSizeListValues(
        scalarValues,
        fixedSizeListItemCount,
        itemCompression.fixedSizeListLayers,
        validityByLayer,
      ) as readonly (LancePrimitiveValue | LanceFixedSizeListValue)[];
    } else if (leaf.number === 4 || leaf.number === 5) {
      const { bits, packedBits, hasBufferCompression } = planarBitpackingWidths(
        leaf.value, 'Planar Chunked FixedSizeList dictionary bitpacking',
      );
      if (bits !== BigInt(expectedBits) || hasBufferCompression ||
        ![8, 16, 32, 64, 128].includes(expectedBits) ||
        (leaf.number === 4 && (packedBits === undefined || packedBits > bits!)) ||
        (leaf.number === 5 && packedBits !== undefined)) {
        throw new LanceError('CORRUPT_FILE', 'Planar Chunked FixedSizeList dictionary bitpacking descriptor is invalid');
      }
      if (leaf.number === 5) {
        inlineBitpackingWidth = expectedBits;
      } else {
        const widthBytes = expectedBits / 8;
        const fullBlockCount = Math.floor(leafCount / 1024);
        const tailCount = leafCount % 1024;
        const packedBlockBytes = BigInt(Number(packedBits)) * 128n;
        const fullBytes = BigInt(fullBlockCount) * packedBlockBytes;
        const tailBytes = BigInt(Math.min(
          tailCount * widthBytes,
          tailCount === 0 ? 0 : Number(packedBlockBytes),
        ));
        const rowLeafBytes = fullBytes + tailBytes;
        if (rowLeafBytes > BigInt(Number.MAX_SAFE_INTEGER)) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'Planar Chunked FixedSizeList dictionary bitpacked row is too large');
        }
        leafBytesPerRow = Number(rowLeafBytes);
      }
    } else if (leaf.number === 9) {
      const bits = planarByteStreamSplitWidth(leaf.value, 'Planar Chunked FixedSizeList dictionary ByteStreamSplit');
      const expectedLeafBytes = BigInt(leafCount) * BigInt(primitiveByteWidth(logicalType));
      if (bits !== BigInt(expectedBits) || ![16, 32, 64].includes(expectedBits) ||
          expectedLeafBytes > BigInt(Number.MAX_SAFE_INTEGER)) {
        throw new LanceError('CORRUPT_FILE', 'Planar Chunked FixedSizeList dictionary ByteStreamSplit descriptor is invalid');
      }
      leafBytesPerRow = Number(expectedLeafBytes);
    } else if (leaf.number === 20) {
      const shifted = parsePlanarShiftedBitpackingDescriptor(leaf.value, logicalType);
      if (shifted.widthBits !== expectedBits) {
        throw new LanceError('CORRUPT_FILE', 'Planar Chunked FixedSizeList dictionary ShiftedBitpacking width is invalid');
      }
      const fullBlockCount = Math.floor(leafCount / 1024);
      const tailCount = leafCount % 1024;
      const rowLeafBytes = BigInt(fullBlockCount) * BigInt(shifted.packedBits) * 128n +
        (BigInt(tailCount) * BigInt(shifted.packedBits) + 7n) / 8n;
      if (rowLeafBytes > BigInt(Number.MAX_SAFE_INTEGER)) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Planar Chunked FixedSizeList dictionary ShiftedBitpacking row is too large');
      }
      leafBytesPerRow = Number(rowLeafBytes);
    } else {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Planar Chunked FixedSizeList dictionary leaf codec is not supported');
    }

    if (leafBytesPerRow !== undefined) {
      const rowByteLength = validityBytes + leafBytesPerRow;
      if (!Number.isSafeInteger(rowByteLength)) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Planar Chunked FixedSizeList dictionary rows are too large for this runtime');
      }
      const expectedByteLength = BigInt(itemCount) * BigInt(rowByteLength);
      if (expectedByteLength > BigInt(Number.MAX_SAFE_INTEGER) ||
        BigInt(unwrapped.bytes.byteLength) !== expectedByteLength) {
        throw new LanceError('CORRUPT_FILE', 'Planar Chunked FixedSizeList dictionary rows do not match their descriptor');
      }
      return Array.from({ length: fixedSizeListItemCount }, (_, index) => {
        const start = index * rowByteLength;
        return decodePlanarFixedSizeListZippedRow(
          unwrapped.bytes!.subarray(start, start + rowByteLength),
          logicalType,
          itemCompression.fixedSizeListLayers,
          itemCompression.leafCompression,
          true,
        );
      });
    }

    if (inlineBitpackingWidth === undefined) {
      throw new LanceError('INTERNAL_ERROR', 'Planar Chunked FixedSizeList dictionary has no row leaf width');
    }
    const values: LanceFixedSizeListValue[] = [];
    let offset = 0;
    for (let index = 0; index < fixedSizeListItemCount; index += 1) {
      const frameStart = offset;
      const leafStart = frameStart + validityBytes;
      if (leafStart > unwrapped.bytes.byteLength) {
        throw new LanceError('CORRUPT_FILE', 'Planar Chunked FixedSizeList dictionary validity frame is truncated');
      }
      const frameEnd = planarInlineBitpackedFrameEnd(
        unwrapped.bytes,
        leafStart,
        leafCount,
        inlineBitpackingWidth,
      );
      values.push(decodePlanarFixedSizeListZippedRow(
        unwrapped.bytes.subarray(frameStart, frameEnd),
        logicalType,
        itemCompression.fixedSizeListLayers,
        itemCompression.leafCompression,
        true,
      ));
      offset = frameEnd;
    }
    if (offset !== unwrapped.bytes.byteLength) {
      throw new LanceError('CORRUPT_FILE', 'Planar Chunked FixedSizeList dictionary has trailing row bytes');
    }
    return values;
  }

  if (isVariableWidthType(logicalType)) {
    const unwrapped = await unwrapGeneralDictionaryBlock(reader, dictionary.compression, bytes);
    const variant = oneCompressiveVariant(unwrapped.encoding, 'Planar Chunked dictionary encoding');
    if (variant.number === 6) {
      let symbolTable: Uint8Array | undefined;
      let valuesEncoding: Uint8Array | undefined;
      for (const field of readProtoFields(asBytes(variant, 'Planar Chunked dictionary FSST encoding'))) {
        if (field.number === 1) symbolTable = asBytes(field, 'Planar Chunked dictionary FSST symbol table');
        else if (field.number === 2) valuesEncoding = asBytes(field, 'Planar Chunked dictionary FSST values');
      }
      if (symbolTable === undefined || valuesEncoding === undefined) {
        throw new LanceError('CORRUPT_FILE', 'Planar Chunked dictionary FSST descriptor is incomplete');
      }
      const table = parseFsstSymbolTable(symbolTable);
      const values = await unwrapGeneralDictionaryBlock(reader, valuesEncoding, unwrapped.bytes);
      validatePlanarDictionaryVariableEncoding(values.encoding);
    const binaryType = logicalType === 'large_string' || logicalType === 'large_binary' || logicalType === 'json'
        ? 'large_binary'
        : 'binary';
      const encoded = await decodeVariableDictionaryValues(
        reader,
        planarEncodingVariant(values.encoding, 'Planar Chunked dictionary FSST values').value,
        values.bytes,
        binaryType,
        itemCount,
        true,
      );
      return encoded.map((value) => {
        if (!(value instanceof Uint8Array)) {
          throw new LanceError('CORRUPT_FILE', 'Planar Chunked dictionary FSST value is not binary');
        }
        return decodeDictionaryScalar(decodeFsstValue(value, table), logicalType);
      });
    }
    if (variant.number === 2) {
      validatePlanarDictionaryVariableEncoding(unwrapped.encoding);
      return decodeVariableDictionaryValues(
        reader,
        asBytes(variant, 'Planar Chunked dictionary Variable encoding'),
        unwrapped.bytes,
        logicalType,
        itemCount,
        true,
      );
    }
    return decodeMiniBlockDictionaryValues(
      reader,
      dictionary.compression,
      bytes,
      logicalType,
      dictionary.numItems,
      true,
    );
  }

  const widthBytes = primitiveByteWidth(logicalType);
  if (logicalType !== 'bool' && (widthBytes === 4 || widthBytes === 8)) {
    const valueEncoding = planarEncodingVariant(dictionary.compression, 'Planar Chunked dictionary encoding');
    if (valueEncoding.number === 1 ||
      planarDictionaryUsesByteStreamSplit(dictionary.compression) ||
      planarDictionaryUsesGeneralBitpacking(dictionary.compression) ||
      planarDictionaryUsesFramedRle(dictionary.compression)) {
      return decodeMiniBlockDictionaryValues(
        reader,
        dictionary.compression,
        bytes,
        logicalType,
        dictionary.numItems,
        true,
      );
    }
    const decoded = await decodeLanceGenericUnsignedBlock(
      reader,
      dictionary.compression,
      dictionary.numItems,
      (widthBytes * 8) as 32 | 64,
      [bytes],
    );
    if (decoded.values.length !== itemCount || decoded.buffersConsumed > 1 ||
      (decoded.buffersConsumed === 0 && bytes.byteLength !== 0)) {
      throw new LanceError('CORRUPT_FILE', 'Planar Chunked dictionary payload does not match its descriptor');
    }
    const output = new Uint8Array(itemCount * widthBytes);
    for (let index = 0; index < itemCount; index += 1) {
      let value = decoded.values[index]!;
      for (let byte = 0; byte < widthBytes; byte += 1) {
        output[index * widthBytes + byte] = Number(value & 0xffn);
        value >>= 8n;
      }
    }
    return Array.from({ length: itemCount }, (_, index) =>
      decodeScalar(output, index * widthBytes, logicalType));
  }

  return decodeMiniBlockDictionaryValues(
    reader,
    dictionary.compression,
    bytes,
    logicalType,
    dictionary.numItems,
    true,
  );
}
