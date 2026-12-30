import { appendValues } from '../../../append-values.js';
import { LanceError } from '../../../errors.js';
import type { LanceFileReader } from '../../reader.js';
import { asBytes, asInteger, readPackedVarints, readProtoFields } from '../../../protobuf/wire.js';
import { parseLanceBufferCompression, type LanceBufferCompression } from '../../compression.js';
import { decodeScalar } from '../scalar.js';
import type { LancePrimitiveValue, LanceRepDefLayer } from '../types.js';
import { encodingVariant, isListRepDefLayer } from '../page-layout.js';
import { generalBlockChild, oneCompressiveVariant } from '../dictionary/general.js';
import { assertNullConstantEncoding } from '../constant-page.js';
import { planarByteStreamSplitWidth } from '../planar/encoding.js';
import { parseFsstSymbolTable } from '../fsst.js';

export interface MiniBlockFixedSizeListLayer {
  readonly dimension: number;
  readonly hasValidity: boolean;
}

interface MiniBlockRleChild {
  readonly bitsPerValue: number;
  readonly compression: LanceBufferCompression | undefined;
}

interface MiniBlockRleLayout {
  readonly values: MiniBlockRleChild;
  readonly runLengths: MiniBlockRleChild;
}

function parseMiniBlockRleChild(bytes: Uint8Array, label: string): MiniBlockRleChild {
  const root = oneCompressiveVariant(bytes, `Mini-block RLE ${label}`);
  let flatEncoding: Uint8Array;
  let compression: LanceBufferCompression | undefined;
  if (root.number === 10) {
    const wrapped = generalBlockChild(asBytes(root, `Mini-block RLE ${label} General`));
    flatEncoding = wrapped.values;
    compression = wrapped.compression;
  } else if (root.number === 1) {
    flatEncoding = bytes;
  } else {
    throw new LanceError('UNSUPPORTED_FEATURE', `Mini-block RLE ${label} must use Flat or General(Flat) encoding`);
  }
  const flat = oneCompressiveVariant(flatEncoding, `Mini-block RLE ${label} Flat child`);
  if (flat.number !== 1) {
    throw new LanceError('UNSUPPORTED_FEATURE', `Mini-block RLE ${label} General child must use Flat encoding`);
  }
  let bitsPerValue: bigint | undefined;
  let hasBufferCompression = false;
  for (const field of readProtoFields(asBytes(flat, `Mini-block RLE ${label} Flat child`))) {
    if (field.number === 1) bitsPerValue = asInteger(field, `Mini-block RLE ${label} width`);
    else if (field.number === 2) hasBufferCompression = true;
  }
  if (bitsPerValue === undefined || bitsPerValue < 1n || bitsPerValue > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new LanceError('CORRUPT_FILE', `Mini-block RLE ${label} width is invalid`);
  }
  if (hasBufferCompression) {
    throw new LanceError('UNSUPPORTED_FEATURE', `Mini-block RLE ${label} Flat values cannot use direct buffer compression`);
  }
  return { bitsPerValue: Number(bitsPerValue), compression };
}

function variableOffsetWidth(bytes: Uint8Array): 32 | 64 {
  let offsets: Uint8Array | undefined;
  let hasValueCompression = false;
  for (const field of readProtoFields(bytes)) {
    if (field.number === 1) offsets = asBytes(field, 'variable offset encoding');
    else if (field.number === 2) hasValueCompression = true;
  }
  if (hasValueCompression || offsets === undefined) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Compressed variable-width mini-block values are not supported');
  }
  const offsetVariant = oneCompressiveVariant(offsets, 'Variable-width offset encoding');
  if (offsetVariant.number !== 1) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Variable-width offsets must use Flat encoding');
  }
  let bits: bigint | undefined;
  let hasCompression = false;
  for (const field of readProtoFields(asBytes(offsetVariant, 'Flat variable-width offsets'))) {
    if (field.number === 1) bits = asInteger(field, 'offset bit width');
    else if (field.number === 2) hasCompression = true;
  }
  if (bits !== 32n && bits !== 64n) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Variable-width offsets must use 32-bit or 64-bit flat encoding');
  }
  if (hasCompression) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Compressed variable-width offsets are not supported');
  }
  return Number(bits) as 32 | 64;
}

export function parseMiniBlockValueLayout(bytes: Uint8Array): {
  readonly numItems: bigint;
  readonly valueEncoding: Uint8Array;
  readonly valueKind: 'flat' | 'variable' | 'inline-bitpacked' | 'fixed-size-list' | 'packed-struct' |
    'rle' | 'byte-stream-split';
  readonly rle: MiniBlockRleLayout | undefined;
  readonly byteStreamSplitBits: number | undefined;
  readonly dictionaryEncoding: Uint8Array | undefined;
  readonly numDictionaryItems: bigint;
  readonly fixedSizeListLayers: readonly MiniBlockFixedSizeListLayer[];
  readonly fixedSizeListLeafKind: 'flat' | 'constant' | undefined;
  readonly numBuffers: number;
  readonly variableOffsetBits: 32 | 64 | undefined;
  readonly fsstTable: ReturnType<typeof parseFsstSymbolTable> | undefined;
  readonly packedStructBitsPerValue: readonly bigint[] | undefined;
  readonly outerBufferCompressions: readonly LanceBufferCompression[];
  readonly repetitionEncoding: Uint8Array | undefined;
  readonly definitionEncoding: Uint8Array | undefined;
  readonly layers: readonly LanceRepDefLayer[];
  readonly repetitionIndexDepth: bigint;
  readonly hasLargeChunk: boolean;
} {
  let repetitionEncoding: Uint8Array | undefined;
  let valueCompression: Uint8Array | undefined;
  let dictionaryEncoding: Uint8Array | undefined;
  let definitionCompression: Uint8Array | undefined;
  let numItems: bigint | undefined;
  let numDictionaryItems = 0n;
  let numBuffers = 0n;
  let repetitionIndexDepth = 0n;
  let hasLargeChunk = false;
  const layers: bigint[] = [];
  for (const field of readProtoFields(bytes)) {
    if (field.number === 1) repetitionEncoding = asBytes(field, 'mini-block repetition encoding');
    else if (field.number === 2) definitionCompression = asBytes(field, 'mini-block definition encoding');
    else if (field.number === 3) valueCompression = asBytes(field, 'mini-block value encoding');
    else if (field.number === 4) dictionaryEncoding = asBytes(field, 'mini-block dictionary encoding');
    else if (field.number === 5) numDictionaryItems = asInteger(field, 'mini-block dictionary item count');
    else if (field.number === 6) {
      if (field.wireType === 2) {
        appendValues(layers, readPackedVarints(asBytes(field, 'mini-block structural layers')));
      } else {
        layers.push(asInteger(field, 'mini-block structural layer'));
      }
    }
    else if (field.number === 7) numBuffers = asInteger(field, 'mini-block buffer count');
    else if (field.number === 8) repetitionIndexDepth = asInteger(field, 'mini-block repetition index depth');
    else if (field.number === 9) numItems = asInteger(field, 'mini-block item count');
    else if (field.number === 10) hasLargeChunk = asInteger(field, 'mini-block large-chunk flag') !== 0n;
  }
  if (layers.some((layer) => layer < 1n || layer > 6n)) {
    throw new LanceError('CORRUPT_FILE', 'Mini-block has an unknown structural layer');
  }
  const listLayers = layers.filter((layer) => isListRepDefLayer(layer));
  if ((listLayers.length > 0) !== (repetitionEncoding !== undefined)) {
    throw new LanceError('CORRUPT_FILE', 'Mini-block list layers and repetition encoding do not match');
  }
  if (repetitionEncoding !== undefined && repetitionIndexDepth < 1n) {
    throw new LanceError('CORRUPT_FILE', 'Mini-block repetition levels require a repetition index');
  }
  if (repetitionEncoding === undefined && repetitionIndexDepth !== 0n) {
    throw new LanceError('CORRUPT_FILE', 'Mini-block repetition index has no repetition levels');
  }
  if (valueCompression === undefined || numItems === undefined || numBuffers < 1n ||
    numBuffers > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new LanceError('CORRUPT_FILE', 'Mini-block fixed-width value layout is incomplete');
  }
  if (dictionaryEncoding === undefined && numDictionaryItems !== 0n) {
    throw new LanceError('CORRUPT_FILE', 'Mini-block dictionary count has no dictionary encoding');
  }
  if (dictionaryEncoding !== undefined && numDictionaryItems > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Mini-block dictionary is too large for this runtime');
  }
  const outerBufferCompressions: LanceBufferCompression[] = [];
  let innerValueCompression = valueCompression;
  for (let depth = 0; depth < 8; depth += 1) {
    const variants = readProtoFields(innerValueCompression).filter((field) => field.number >= 1 && field.number <= 13);
    if (variants.length !== 1 || variants[0]!.number !== 10) break;
    let compression: Uint8Array | undefined;
    let values: Uint8Array | undefined;
    for (const field of readProtoFields(asBytes(variants[0]!, 'general mini-block encoding'))) {
      if (field.number === 1) compression = asBytes(field, 'general mini-block compression');
      else if (field.number === 3) values = asBytes(field, 'general mini-block values');
    }
    if (compression === undefined || values === undefined) {
      throw new LanceError('CORRUPT_FILE', 'General mini-block encoding is incomplete');
    }
    outerBufferCompressions.push(parseLanceBufferCompression(compression, 'General mini-block'));
    innerValueCompression = values;
  }
  const variants = readProtoFields(innerValueCompression).filter((field) => field.number >= 1 && field.number <= 13);
  if (variants.length !== 1) {
    throw new LanceError('CORRUPT_FILE', 'Mini-block value encoding must contain exactly one variant');
  }
  const fixedSizeListLayers: MiniBlockFixedSizeListLayer[] = [];
  let fixedSizeListLeafKind: 'flat' | 'constant' | undefined;
  let valueKind: 'flat' | 'variable' | 'inline-bitpacked' | 'fixed-size-list' | 'packed-struct' |
    'rle' | 'byte-stream-split';
  let valueEncoding: Uint8Array;
  let rle: MiniBlockRleLayout | undefined;
  let byteStreamSplitBits: number | undefined;
  let variableOffsetBits: 32 | 64 | undefined;
  let fsstTable: ReturnType<typeof parseFsstSymbolTable> | undefined;
  let packedStructBitsPerValue: readonly bigint[] | undefined;
  if (variants[0]!.number === 11) {
    valueKind = 'fixed-size-list';
    let descriptor = asBytes(variants[0]!, 'mini-block FixedSizeList value encoding');
    let leafEncoding: Uint8Array | undefined;
    for (let depth = 0; depth < 64; depth += 1) {
      let dimension: bigint | undefined;
      let hasValidity = false;
      let values: Uint8Array | undefined;
      for (const field of readProtoFields(descriptor)) {
        if (field.number === 1) dimension = asInteger(field, 'FixedSizeList dimension');
        else if (field.number === 2) values = asBytes(field, 'FixedSizeList child encoding');
        else if (field.number === 3) hasValidity = asInteger(field, 'FixedSizeList validity flag') !== 0n;
      }
      if (dimension === undefined || dimension < 1n || dimension > BigInt(Number.MAX_SAFE_INTEGER) || values === undefined) {
        throw new LanceError('CORRUPT_FILE', 'FixedSizeList value descriptor is incomplete');
      }
      fixedSizeListLayers.push({ dimension: Number(dimension), hasValidity });
      const childVariants = readProtoFields(values).filter((field) => field.number >= 1 && field.number <= 13);
      if (childVariants.length !== 1) {
        throw new LanceError('CORRUPT_FILE', 'FixedSizeList child encoding must contain exactly one variant');
      }
      if (childVariants[0]!.number === 11) {
        descriptor = asBytes(childVariants[0]!, 'nested FixedSizeList value encoding');
        continue;
      }
      if (childVariants[0]!.number === 1) {
        fixedSizeListLeafKind = 'flat';
        leafEncoding = asBytes(childVariants[0]!, 'FixedSizeList flat leaf encoding');
      } else if (childVariants[0]!.number === 3) {
        fixedSizeListLeafKind = 'constant';
        leafEncoding = asBytes(childVariants[0]!, 'FixedSizeList constant leaf encoding');
        assertNullConstantEncoding(leafEncoding, 'FixedSizeList');
      } else {
        throw new LanceError('UNSUPPORTED_FEATURE', 'FixedSizeList leaves must use Flat or Constant encoding');
      }
      break;
    }
    if (fixedSizeListLeafKind === undefined) {
      throw new LanceError('CORRUPT_FILE', 'FixedSizeList value descriptor is too deeply nested');
    }
    if (leafEncoding === undefined) {
      throw new LanceError('CORRUPT_FILE', 'FixedSizeList value descriptor has no leaf encoding');
    }
    const expectedBuffers = fixedSizeListLayers.filter((layer) => layer.hasValidity).length + 1;
    if (numBuffers !== BigInt(expectedBuffers)) {
      throw new LanceError('CORRUPT_FILE', 'FixedSizeList buffer count does not match its validity layers');
    }
    valueEncoding = leafEncoding;
    variableOffsetBits = undefined;
  } else if (variants[0]!.number === 1 || variants[0]!.number === 2) {
    valueKind = variants[0]!.number === 1 ? 'flat' : 'variable';
    valueEncoding = asBytes(
      variants[0]!,
      valueKind === 'flat' ? 'mini-block flat value encoding' : 'mini-block variable value encoding',
    );
    if (numBuffers !== 1n) {
      throw new LanceError('CORRUPT_FILE', 'Flat or variable mini-block values require one buffer');
    }
    variableOffsetBits = valueKind === 'variable' ? variableOffsetWidth(valueEncoding) : undefined;
  } else if (variants[0]!.number === 6) {
    let symbolTable: Uint8Array | undefined;
    let values: Uint8Array | undefined;
    for (const field of readProtoFields(asBytes(variants[0]!, 'mini-block FSST encoding'))) {
      if (field.number === 1) symbolTable = asBytes(field, 'mini-block FSST symbol table');
      else if (field.number === 2) values = asBytes(field, 'mini-block FSST values');
    }
    if (symbolTable === undefined || values === undefined) {
      throw new LanceError('CORRUPT_FILE', 'Mini-block FSST encoding is incomplete');
    }
    const variable = encodingVariant(values, 'mini-block FSST values');
    if (variable.number !== 2) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Mini-block FSST values must use Variable encoding');
    }
    valueKind = 'variable';
    valueEncoding = variable.value;
    variableOffsetBits = variableOffsetWidth(variable.value);
    fsstTable = parseFsstSymbolTable(symbolTable);
    if (numBuffers !== 1n) {
      throw new LanceError('CORRUPT_FILE', 'FSST mini-block values require one buffer');
    }
  } else if (variants[0]!.number === 5) {
    valueKind = 'inline-bitpacked';
    valueEncoding = asBytes(variants[0]!, 'mini-block InlineBitpacking encoding');
    variableOffsetBits = undefined;
    if (numBuffers !== 1n) {
      throw new LanceError('CORRUPT_FILE', 'InlineBitpacking mini-block values require one buffer');
    }
  } else if (variants[0]!.number === 8) {
    let valuesEncoding: Uint8Array | undefined;
    let runLengthsEncoding: Uint8Array | undefined;
    for (const field of readProtoFields(asBytes(variants[0]!, 'mini-block RLE encoding'))) {
      if (field.number === 1) valuesEncoding = asBytes(field, 'mini-block RLE values');
      else if (field.number === 2) runLengthsEncoding = asBytes(field, 'mini-block RLE run lengths');
    }
    if (valuesEncoding === undefined || runLengthsEncoding === undefined) {
      throw new LanceError('CORRUPT_FILE', 'Mini-block RLE descriptor is incomplete');
    }
    const values = parseMiniBlockRleChild(valuesEncoding, 'values');
    const runLengths = parseMiniBlockRleChild(runLengthsEncoding, 'run lengths');
    if (values.bitsPerValue !== 8 && values.bitsPerValue !== 16 &&
        values.bitsPerValue !== 32 && values.bitsPerValue !== 64) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Mini-block RLE supports 8-, 16-, 32-, and 64-bit scalars');
    }
    if (runLengths.bitsPerValue !== 8 && runLengths.bitsPerValue !== 16 && runLengths.bitsPerValue !== 32) {
      throw new LanceError('CORRUPT_FILE', 'Mini-block RLE run lengths must use 8-, 16-, or 32-bit values');
    }
    valueKind = 'rle';
    valueEncoding = asBytes(variants[0]!, 'mini-block RLE encoding');
    rle = { values, runLengths };
    if (numBuffers !== 2n) {
      throw new LanceError('CORRUPT_FILE', 'RLE mini-block values require two buffers');
    }
  } else if (variants[0]!.number === 9) {
    const bitsPerValue = planarByteStreamSplitWidth(
      asBytes(variants[0]!, 'mini-block ByteStreamSplit encoding'), 'mini-block ByteStreamSplit',
    );
    if (bitsPerValue !== 32n && bitsPerValue !== 64n) {
      throw new LanceError('CORRUPT_FILE', 'Stable Mini-block ByteStreamSplit requires 32- or 64-bit values');
    }
    valueKind = 'byte-stream-split';
    valueEncoding = asBytes(variants[0]!, 'mini-block ByteStreamSplit encoding');
    byteStreamSplitBits = Number(bitsPerValue);
    if (numBuffers !== 1n) {
      throw new LanceError('CORRUPT_FILE', 'ByteStreamSplit mini-block values require one buffer');
    }
  } else if (variants[0]!.number === 12) {
    valueKind = 'packed-struct';
    const packedFields: bigint[] = [];
    let values: Uint8Array | undefined;
    for (const field of readProtoFields(asBytes(variants[0]!, 'mini-block PackedStruct encoding'))) {
      if (field.number === 1) {
        if (field.wireType === 0) {
          packedFields.push(asInteger(field, 'PackedStruct field width'));
        } else if (field.wireType === 2) {
          appendValues(packedFields, readPackedVarints(asBytes(field, 'PackedStruct field widths')));
        } else {
          throw new LanceError('CORRUPT_FILE', 'PackedStruct field widths have an invalid wire type');
        }
      } else if (field.number === 2) {
        values = asBytes(field, 'PackedStruct values encoding');
      }
    }
    if (packedFields.length === 0 || values === undefined) {
      throw new LanceError('CORRUPT_FILE', 'PackedStruct value layout is incomplete');
    }
    const valueVariants = readProtoFields(values).filter((field) => field.number >= 1 && field.number <= 13);
    if (valueVariants.length !== 1 || valueVariants[0]!.number !== 1) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'PackedStruct values must use Flat encoding');
    }
    valueEncoding = asBytes(valueVariants[0]!, 'PackedStruct Flat values');
    packedStructBitsPerValue = packedFields;
    if (numBuffers !== 1n) {
      throw new LanceError('CORRUPT_FILE', 'PackedStruct mini-block values require one buffer');
    }
  } else {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Mini-block values use an unsupported encoding');
  }
  return {
    numItems,
    valueEncoding,
    valueKind,
    rle,
    byteStreamSplitBits,
    dictionaryEncoding,
    numDictionaryItems,
    fixedSizeListLayers,
    fixedSizeListLeafKind,
    numBuffers: Number(numBuffers),
    variableOffsetBits,
    fsstTable,
    packedStructBitsPerValue,
    outerBufferCompressions,
    repetitionEncoding,
    definitionEncoding: definitionCompression,
    layers: layers.map((layer) => Number(layer) as LanceRepDefLayer),
    repetitionIndexDepth,
    hasLargeChunk,
  };
}

export async function decodeMiniBlockRleValues(
  reader: LanceFileReader,
  layout: MiniBlockRleLayout,
  encodedBuffers: readonly Uint8Array[],
  itemCount: number,
  logicalType: string,
): Promise<readonly LancePrimitiveValue[]> {
  if (!Number.isSafeInteger(itemCount) || itemCount < 0 || encodedBuffers.length !== 2) {
    throw new LanceError('CORRUPT_FILE', 'Mini-block RLE buffers do not match the chunk value count');
  }
  const valueWidth = layout.values.bitsPerValue / 8;
  const runLengthWidth = layout.runLengths.bitsPerValue / 8;
  let valueBytes = encodedBuffers[0]!;
  let runLengthBytes = encodedBuffers[1]!;
  if (layout.values.compression !== undefined) {
    valueBytes = await reader.decompressBuffer(layout.values.compression, valueBytes);
  }
  if (layout.runLengths.compression !== undefined) {
    runLengthBytes = await reader.decompressBuffer(layout.runLengths.compression, runLengthBytes);
  }
  if (itemCount === 0) {
    if (valueBytes.byteLength === 0 && runLengthBytes.byteLength === 0) return [];
    throw new LanceError('CORRUPT_FILE', 'Empty Mini-block RLE chunks cannot contain runs');
  }
  if (valueBytes.byteLength === 0 || valueBytes.byteLength % valueWidth !== 0) {
    throw new LanceError('CORRUPT_FILE', 'Mini-block RLE values do not contain whole fixed-width values');
  }
  const runCount = valueBytes.byteLength / valueWidth;
  const expectedRunLengthBytes = runCount * runLengthWidth;
  if (!Number.isSafeInteger(expectedRunLengthBytes) || runLengthBytes.byteLength !== expectedRunLengthBytes ||
      runCount > itemCount) {
    throw new LanceError('CORRUPT_FILE', 'Mini-block RLE run lengths do not match the run values');
  }
  const runLengthView = new DataView(runLengthBytes.buffer, runLengthBytes.byteOffset, runLengthBytes.byteLength);
  const output = new Array<LancePrimitiveValue>(itemCount);
  let outputOffset = 0;
  for (let run = 0; run < runCount; run += 1) {
    const lengthOffset = run * runLengthWidth;
    const runLength = layout.runLengths.bitsPerValue === 8
      ? runLengthView.getUint8(lengthOffset)
      : layout.runLengths.bitsPerValue === 16
        ? runLengthView.getUint16(lengthOffset, true)
        : runLengthView.getUint32(lengthOffset, true);
    const remaining = itemCount - outputOffset;
    if (runLength === 0 || (runLength > remaining && run !== runCount - 1)) {
      throw new LanceError('CORRUPT_FILE', 'Mini-block RLE run lengths must be positive and cover the chunk');
    }
    const value = decodeScalar(valueBytes, run * valueWidth, logicalType);
    const expandedLength = Math.min(runLength, remaining);
    output.fill(value, outputOffset, outputOffset + expandedLength);
    outputOffset += expandedLength;
  }
  if (outputOffset !== itemCount) {
    throw new LanceError('CORRUPT_FILE', 'Mini-block RLE run lengths do not cover the chunk');
  }
  return output;
}
