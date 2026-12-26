import { appendValues } from '../append-values.js';
import { LanceError } from '../errors.js';
import { parseLanceDecimalType } from './decimal.js';
import { decodePcoFloatFile } from './pco.js';
import type { LanceFileReader } from './reader.js';
import type { LancePageMetadata } from './column-metadata.js';
import { asBytes, asInteger, asString, readPackedVarints, readProtoFields } from '../protobuf/wire.js';
import { concatBytes, encodeProtoBytes, encodeProtoUint } from '../protobuf/writer.js';
import {
  parseLanceBufferCompression,
  type LanceBufferCompression,
} from './compression.js';
import { decodeLanceGenericUnsignedBlock, genericUnsignedBlockBufferCount } from './generic-unsigned.js';

export type LancePrimitiveValue = number | bigint | boolean | null | string | Uint8Array;
export type LanceFixedSizeListValue = readonly (LancePrimitiveValue | LanceFixedSizeListValue)[] | null;

export interface LanceFixedSizeListDecodeOptions {
  /** Number of leading sparse validity layers supplied by nullable Struct ancestors. */
  readonly outerValidityLayerCount?: number;
}
export interface LancePackedStructValue {
  readonly [key: string]: LancePrimitiveValue | LanceFixedSizeListValue | LancePackedStructValue | null;
}

export interface LancePackedStructField {
  readonly name: string;
  readonly logicalType: string;
  readonly nullable: boolean;
  readonly children?: readonly LancePackedStructField[];
  readonly fixedSizeListItemNullability?: readonly boolean[];
}

interface MiniBlockFixedSizeListLayer {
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

export type LanceRepDefLayer = 1 | 2 | 3 | 4 | 5 | 6;

export interface LancePrimitiveLevelItem {
  readonly repetitionLevel: number;
  readonly definitionLevel: number;
  /** Undefined marks a null or empty container without a value in the leaf column. */
  readonly value: LancePrimitiveValue | LanceFixedSizeListValue | LancePackedStructValue | undefined;
}

export interface LancePrimitiveLevelPage {
  readonly numRows: bigint;
  /** Layers are ordered from the primitive leaf out toward its parent containers. */
  readonly layers: readonly LanceRepDefLayer[];
  readonly items: readonly LancePrimitiveLevelItem[];
  /** Sparse 2.3 layers are ordered from the outer row domain toward leaf slots. */
  readonly sparseStructure?: LanceSparseStructurePage;
  /** FixedSizeList dimensions represented by value-plane compression, outermost first. */
  readonly valueFixedSizeListDimensions?: readonly number[];
}

export type LanceSparseStructurePageLayer =
  | {
    readonly kind: 'validity';
    readonly parentDomainSize: number;
    readonly childDomainSize: number;
    readonly valid: readonly boolean[];
  }
  | {
    readonly kind: 'list';
    readonly parentDomainSize: number;
    readonly childDomainSize: number;
    readonly offsets: readonly number[];
    readonly valid: readonly boolean[];
  }
  | {
    readonly kind: 'fixed_size_list';
    readonly parentDomainSize: number;
    readonly childDomainSize: number;
    readonly dimension: number;
    readonly valid: readonly boolean[];
  };

export interface LanceSparseStructurePage {
  readonly outerDomainSize: number;
  readonly terminalDomainSize: number;
  readonly layers: readonly LanceSparseStructurePageLayer[];
}

export interface LanceLegacyListRowRange {
  readonly start: bigint;
  readonly end: bigint;
  readonly isNull: boolean;
}

export interface LanceLegacyListPageRanges {
  readonly numRows: bigint;
  readonly numItems: bigint;
  readonly rows: readonly LanceLegacyListRowRange[];
}

export function isVariableWidthType(logicalType: string): boolean {
  return logicalType === 'string' || logicalType === 'large_string' ||
    logicalType === 'binary' || logicalType === 'large_binary' || logicalType === 'json';
}

function primitiveDictionaryTypes(logicalType: string): { readonly valueType: string; readonly indexType: string } {
  const match = /^dict:(.+):(int8|int16|int32|int64|uint8|uint16|uint32|uint64):(?:true|false)$/u.exec(logicalType);
  if (match?.[1] === undefined || match[2] === undefined) {
    throw new LanceError('UNSUPPORTED_FEATURE', `Dictionary type ${logicalType} is not supported`);
  }
  return { valueType: match[1], indexType: match[2] };
}

function primitiveValueType(logicalType: string): string {
  return logicalType.startsWith('dict:')
    ? primitiveDictionaryTypes(logicalType).valueType
    : logicalType;
}

function primitiveDictionaryIndexType(logicalType: string): string {
  return logicalType.startsWith('dict:')
    ? primitiveDictionaryTypes(logicalType).indexType
    : 'uint32';
}

export function variableOffsetBits(logicalType: string): 32 | 64 {
  if (logicalType === 'string' || logicalType === 'binary') return 32;
  if (logicalType === 'large_string' || logicalType === 'large_binary' || logicalType === 'json') return 64;
  throw new LanceError('UNSUPPORTED_FEATURE', `Variable-width type ${logicalType} is not supported`);
}

export function primitiveByteWidth(logicalType: string): number {
  if (logicalType === 'bool' || logicalType === 'int8' || logicalType === 'uint8') return 1;
  if (logicalType === 'int16' || logicalType === 'uint16' || logicalType === 'halffloat' ||
      logicalType === 'lance.bfloat16') return 2;
  if (
    logicalType === 'int32' || logicalType === 'uint32' ||
    logicalType === 'float' || logicalType === 'date32:day' ||
    logicalType === 'time32:s' || logicalType === 'time32:ms'
  ) return 4;
  if (
    logicalType === 'int64' || logicalType === 'uint64' ||
    logicalType === 'double' || logicalType === 'date64:ms' ||
    logicalType.startsWith('timestamp:') || logicalType.startsWith('duration:') ||
    logicalType === 'time64:us' || logicalType === 'time64:ns'
  ) return 8;
  const decimal = parseLanceDecimalType(logicalType);
  if (decimal !== undefined) return decimal.bitWidth / 8;
  const fixedBinary = /^fixed_size_binary:(\d+)$/u.exec(logicalType);
  if (fixedBinary?.[1] !== undefined) {
    const width = Number(fixedBinary[1]);
    if (Number.isSafeInteger(width) && width > 0) return width;
  }
  throw new LanceError('UNSUPPORTED_FEATURE', `Primitive type ${logicalType} is not supported`);
}

export function primitiveBitWidth(logicalType: string): number {
  return logicalType === 'bool' ? 1 : primitiveByteWidth(logicalType) * 8;
}

const scalarViews = new WeakMap<Uint8Array, DataView>();
const littleEndian = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1;

function scalarView(bytes: Uint8Array): DataView {
  let view = scalarViews.get(bytes);
  if (!view || view.byteLength !== bytes.byteLength) {
    view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    scalarViews.set(bytes, view);
  }
  return view;
}

function float16(bytes: Uint8Array, offset: number): number {
  const bits = scalarView(bytes).getUint16(offset, true);
  const sign = (bits & 0x8000) === 0 ? 1 : -1;
  const exponent = (bits >> 10) & 0x1f;
  const fraction = bits & 0x03ff;
  if (exponent === 0) return sign * 2 ** -14 * (fraction / 1024);
  if (exponent === 0x1f) return fraction === 0 ? sign * Infinity : Number.NaN;
  return sign * 2 ** (exponent - 15) * (1 + fraction / 1024);
}

function littleEndianInteger(bytes: Uint8Array, offset: number, width: number): bigint {
  let value = 0n;
  for (let index = width - 1; index >= 0; index -= 1) {
    value = (value << 8n) | BigInt(bytes[offset + index]!);
  }
  return value;
}

export function decodeScalar(bytes: Uint8Array, offset: number, logicalType: string): LancePrimitiveValue {
  const width = primitiveByteWidth(logicalType);
  if (offset < 0 || offset + width > bytes.byteLength) {
    throw new LanceError('CORRUPT_FILE', 'Encoded value extends past the page buffer');
  }
  if (logicalType === 'bool') {
    const value = bytes[offset];
    if (value !== 0 && value !== 1) throw new LanceError('CORRUPT_FILE', 'Invalid boolean value');
    return value === 1;
  }
  if (logicalType === 'int8') return scalarView(bytes).getInt8(offset);
  if (logicalType === 'uint8') return bytes[offset]!;
  if (logicalType === 'int16') return scalarView(bytes).getInt16(offset, true);
  if (logicalType === 'uint16') return scalarView(bytes).getUint16(offset, true);
  if (logicalType === 'halffloat') return float16(bytes, offset);
  if (logicalType === 'int32' || logicalType === 'date32:day' || logicalType === 'time32:s' || logicalType === 'time32:ms') {
    return scalarView(bytes).getInt32(offset, true);
  }
  if (logicalType === 'uint32') return scalarView(bytes).getUint32(offset, true);
  if (logicalType === 'float') return scalarView(bytes).getFloat32(offset, true);
  if (logicalType === 'int64' || logicalType === 'date64:ms' || logicalType.startsWith('timestamp:') || logicalType.startsWith('duration:') || logicalType === 'time64:us' || logicalType === 'time64:ns') {
    return scalarView(bytes).getBigInt64(offset, true);
  }
  if (logicalType === 'uint64') {
    return scalarView(bytes).getBigUint64(offset, true);
  }
  if (logicalType === 'double') return scalarView(bytes).getFloat64(offset, true);
  if (logicalType.startsWith('decimal:')) {
    const widthBits = width * 8;
    const value = littleEndianInteger(bytes, offset, width);
    return (bytes[offset + width - 1]! & 0x80) === 0
      ? value
      : value - (1n << BigInt(widthBits));
  }
  return bytes.slice(offset, offset + width);
}

function pageLayout(page: LancePageMetadata): { readonly kind: number; readonly value: Uint8Array } {
  const encoding = page.encoding;
  if (encoding.location.kind !== 'direct' || encoding.layoutPayload === undefined) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Page encoding is not an inline stable page layout');
  }
  if (!encoding.typeUrl?.endsWith('/lance.encodings21.PageLayout')) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Page encoding does not use the stable 2.1 page layout');
  }
  const layouts = readProtoFields(encoding.layoutPayload)
    .filter((field) => field.number >= 1 && field.number <= 4);
  if (layouts.length !== 1) {
    throw new LanceError('CORRUPT_FILE', 'Page layout must contain exactly one layout variant');
  }
  const layout = layouts[0]!;
  return { kind: layout.number, value: asBytes(layout, 'page layout') };
}

function flatCompression(bytes: Uint8Array, expectedBits: number): LanceBufferCompression | undefined {
  let bitsPerValue: bigint | undefined;
  let dataCompression: Uint8Array | undefined;
  for (const field of readProtoFields(bytes)) {
    if (field.number === 1) bitsPerValue = asInteger(field, 'flat bits per value');
    else if (field.number === 2) dataCompression = asBytes(field, 'flat data compression');
  }
  if (bitsPerValue !== BigInt(expectedBits)) {
    throw new LanceError('CORRUPT_FILE', 'Flat value width does not match the page layout');
  }
  return dataCompression === undefined
    ? undefined
    : parseLanceBufferCompression(dataCompression, 'Flat buffer');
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

function parseMiniBlockValueLayout(bytes: Uint8Array): {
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

async function decodeMiniBlockRleValues(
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

interface FlatCompressionLayout {
  readonly outer: readonly LanceBufferCompression[];
  readonly buffer: LanceBufferCompression | undefined;
}

interface MiniBlockLevelCompressionLayout {
  readonly kind: 'flat' | 'inline-bitpacked' | 'out-of-line-bitpacked' | 'rle';
  readonly outer: readonly LanceBufferCompression[];
  readonly buffer: LanceBufferCompression | undefined;
  readonly packedBits?: number;
  readonly rle?: Uint8Array;
}

function parseMiniBlockOutOfLineBitpackingWidth(
  bytes: Uint8Array,
  expectedBits: number,
): number {
  let declaredWidth: bigint | undefined;
  let valuesEncoding: Uint8Array | undefined;
  for (const field of readProtoFields(bytes)) {
    if (field.number === 1) declaredWidth = asInteger(field, 'OutOfLineBitpacking value width');
    else if (field.number === 3) valuesEncoding = asBytes(field, 'OutOfLineBitpacking values encoding');
  }
  if (declaredWidth !== BigInt(expectedBits) || valuesEncoding === undefined) {
    throw new LanceError('CORRUPT_FILE', 'OutOfLineBitpacking structural level descriptor is incomplete');
  }
  const variants = readProtoFields(valuesEncoding).filter((field) => field.number >= 1 && field.number <= 13);
  if (variants.length !== 1 || variants[0]!.number !== 1) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'OutOfLineBitpacking structural levels must use Flat values');
  }
  let packedBits = 0n;
  for (const field of readProtoFields(asBytes(variants[0]!, 'OutOfLineBitpacking Flat values'))) {
    if (field.number === 1) packedBits = asInteger(field, 'OutOfLineBitpacking packed width');
    else if (field.number === 2) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'OutOfLineBitpacking structural levels cannot compress Flat values');
    }
  }
  if (packedBits > BigInt(expectedBits)) {
    throw new LanceError('CORRUPT_FILE', 'OutOfLineBitpacking structural level width exceeds its value type');
  }
  return Number(packedBits);
}

function miniBlockLevelCompressionLayout(
  bytes: Uint8Array,
  expectedBits: number,
): MiniBlockLevelCompressionLayout {
  let inner = bytes;
  const outer: LanceBufferCompression[] = [];
  for (let depth = 0; depth < 8; depth += 1) {
    const variants = readProtoFields(inner).filter((field) => field.number >= 1 && field.number <= 13);
    if (variants.length !== 1 || variants[0]!.number !== 10) break;
    let compression: Uint8Array | undefined;
    let values: Uint8Array | undefined;
    for (const field of readProtoFields(asBytes(variants[0]!, 'general structural encoding'))) {
      if (field.number === 1) compression = asBytes(field, 'general structural compression');
      else if (field.number === 3) values = asBytes(field, 'general structural values');
    }
    if (compression === undefined || values === undefined) {
      throw new LanceError('CORRUPT_FILE', 'General structural encoding is incomplete');
    }
    outer.push(parseLanceBufferCompression(compression, 'General structural encoding'));
    inner = values;
  }
  const variants = readProtoFields(inner).filter((field) => field.number >= 1 && field.number <= 13);
  if (variants.length !== 1) {
    throw new LanceError('CORRUPT_FILE', 'Mini-block structural levels must contain one encoding');
  }
  if (variants[0]!.number === 1) {
    return {
      kind: 'flat',
      outer,
      buffer: flatCompression(asBytes(variants[0]!, 'flat structural encoding'), expectedBits),
    };
  }
  if (variants[0]!.number === 5) {
    return {
      kind: 'inline-bitpacked',
      outer,
      buffer: parseMiniBlockInlineBitpackingLayout(
        asBytes(variants[0]!, 'InlineBitpacking structural encoding'),
        'Mini-block structural level',
        expectedBits,
      ),
    };
  }
  if (variants[0]!.number === 4) {
    return {
      kind: 'out-of-line-bitpacked',
      outer,
      buffer: undefined,
      packedBits: parseMiniBlockOutOfLineBitpackingWidth(
        asBytes(variants[0]!, 'OutOfLineBitpacking structural encoding'),
        expectedBits,
      ),
    };
  }
  if (variants[0]!.number === 8) {
    return {
      kind: 'rle',
      outer,
      buffer: undefined,
      rle: asBytes(variants[0]!, 'RLE structural encoding'),
    };
  }
  throw new LanceError('UNSUPPORTED_FEATURE', 'Mini-block structural level encoding is not supported');
}

async function decodeFlatBuffer(
  reader: LanceFileReader,
  encoded: Uint8Array,
  compression: FlatCompressionLayout,
  expectedBytes: number,
): Promise<Uint8Array> {
  let decoded = encoded;
  for (const scheme of compression.outer) {
    decoded = await reader.decompressBuffer(scheme, decoded);
  }
  if (compression.buffer !== undefined) {
    decoded = await reader.decompressBuffer(compression.buffer, decoded, expectedBytes);
  }
  if (decoded.byteLength !== expectedBytes) {
    throw new LanceError('CORRUPT_FILE', 'Flat buffer length does not match its value count');
  }
  return decoded;
}

async function decodeMiniBlockLevelBuffer(
  reader: LanceFileReader,
  encoded: Uint8Array,
  compression: MiniBlockLevelCompressionLayout,
  valueCount: bigint,
): Promise<Uint8Array> {
  const expectedBytesBig = valueCount * 2n;
  if (expectedBytesBig > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Mini-block structural level buffer is too large for this runtime');
  }
  const expectedBytes = Number(expectedBytesBig);
  if (compression.kind === 'flat') {
    return decodeFlatBuffer(reader, encoded, compression, expectedBytes);
  }
  let bytes = encoded;
  for (const scheme of compression.outer) bytes = await reader.decompressBuffer(scheme, bytes);
  if (compression.kind === 'rle') {
    const count = Number(valueCount);
    if (count === 0 && bytes.byteLength === 0) return new Uint8Array(0);
    const levels = await decodeFramedRleValues(reader, compression.rle!, bytes, 'uint16', count);
    const decoded = new Uint8Array(expectedBytes);
    const view = new DataView(decoded.buffer);
    for (let index = 0; index < count; index += 1) {
      const level = levels[index];
      if (typeof level !== 'number') throw new LanceError('CORRUPT_FILE', 'RLE structural level is not numeric');
      view.setUint16(index * 2, level, true);
    }
    return decoded;
  }
  if (compression.kind === 'out-of-line-bitpacked') {
    const count = Number(valueCount);
    const packedBits = compression.packedBits!;
    const fullBlockCount = Math.floor(count / 1024);
    const tailCount = count % 1024;
    const fullBytes = fullBlockCount * packedBits * 128;
    const rawTailBytes = tailCount * 2;
    const packedTailBytes = tailCount === 0 ? 0 : packedBits * 128;
    if (!Number.isSafeInteger(fullBytes + rawTailBytes) || !Number.isSafeInteger(fullBytes + packedTailBytes)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'OutOfLineBitpacking structural level buffer is too large');
    }
    let tailIsRaw = true;
    if (tailCount > 0) {
      if (fullBytes + rawTailBytes === bytes.byteLength) tailIsRaw = true;
      else if (fullBytes + packedTailBytes === bytes.byteLength) tailIsRaw = false;
      else throw new LanceError('CORRUPT_FILE', 'OutOfLineBitpacking structural level length does not match its count');
    } else if (fullBytes !== bytes.byteLength) {
      throw new LanceError('CORRUPT_FILE', 'OutOfLineBitpacking structural level length does not match its count');
    }
    const values = new Array<number>(count);
    let cursor = 0;
    for (let block = 0; block < fullBlockCount; block += 1) {
      const blockBytes = packedBits * 128;
      decodeFastLanesUIntBlock(
        bytes.subarray(cursor, cursor + blockBytes),
        packedBits,
        1024,
        16,
        values,
        block * 1024,
      );
      cursor += blockBytes;
    }
    if (tailCount > 0) {
      if (tailIsRaw) {
        const view = new DataView(bytes.buffer, bytes.byteOffset + cursor, rawTailBytes);
        for (let index = 0; index < tailCount; index += 1) values[fullBlockCount * 1024 + index] = view.getUint16(index * 2, true);
        cursor += rawTailBytes;
      } else {
        const blockBytes = packedBits * 128;
        decodeFastLanesUIntBlock(
          bytes.subarray(cursor, cursor + blockBytes),
          packedBits,
          tailCount,
          16,
          values,
          fullBlockCount * 1024,
        );
        cursor += blockBytes;
      }
    }
    if (cursor !== bytes.byteLength) {
      throw new LanceError('CORRUPT_FILE', 'OutOfLineBitpacking structural level buffer has trailing bytes');
    }
    const decoded = new Uint8Array(expectedBytes);
    const view = new DataView(decoded.buffer);
    for (let index = 0; index < count; index += 1) view.setUint16(index * 2, values[index]!, true);
    return decoded;
  }
  if (compression.buffer !== undefined) bytes = await reader.decompressBuffer(compression.buffer, bytes);
  const count = Number(valueCount);
  const values = new Array<number>(count);
  let cursor = 0;
  for (let itemOffset = 0; itemOffset < count; itemOffset += 1024) {
    if (cursor + 2 > bytes.byteLength) {
      throw new LanceError('CORRUPT_FILE', 'InlineBitpacking structural level header is truncated');
    }
    const packedBits = new DataView(bytes.buffer, bytes.byteOffset + cursor, 2).getUint16(0, true);
    cursor += 2;
    if (packedBits > 16) {
      throw new LanceError('CORRUPT_FILE', 'InlineBitpacking structural level width exceeds 16 bits');
    }
    const packedBytes = packedBits * 128;
    if (cursor + packedBytes > bytes.byteLength) {
      throw new LanceError('CORRUPT_FILE', 'InlineBitpacking structural level block is truncated');
    }
    decodeFastLanesUIntBlock(
      bytes.subarray(cursor, cursor + packedBytes),
      packedBits,
      Math.min(1024, count - itemOffset),
      16,
      values,
      itemOffset,
    );
    cursor += packedBytes;
  }
  if (cursor !== bytes.byteLength) {
    throw new LanceError('CORRUPT_FILE', 'InlineBitpacking structural level buffer has trailing bytes');
  }
  const decoded = new Uint8Array(expectedBytes);
  const view = new DataView(decoded.buffer);
  for (let index = 0; index < count; index += 1) view.setUint16(index * 2, values[index]!, true);
  return decoded;
}

async function decodeWrappedMiniBlockChunk(
  reader: LanceFileReader,
  encoded: Uint8Array,
  compressions: readonly LanceBufferCompression[],
): Promise<Uint8Array> {
  let decoded = encoded;
  for (const scheme of compressions) decoded = await reader.decompressBuffer(scheme, decoded);
  return decoded;
}

function isListRepDefLayer(layer: bigint | number): boolean {
  return layer === 2 || layer === 2n || layer === 4 || layer === 4n ||
    layer === 5 || layer === 5n || layer === 6 || layer === 6n;
}

function definitionLevelsForLayer(layer: LanceRepDefLayer): number {
  if (layer === 3 || layer === 4 || layer === 5) return 1;
  if (layer === 6) return 2;
  return 0;
}

function maxVisibleDefinitionLevel(layers: readonly LanceRepDefLayer[]): number {
  let max = 0;
  for (const layer of layers) {
    if (isListRepDefLayer(layer)) break;
    max += definitionLevelsForLayer(layer);
  }
  return max;
}

function maxDefinitionLevel(layers: readonly LanceRepDefLayer[]): number {
  return layers.reduce((sum, layer) => sum + definitionLevelsForLayer(layer), 0);
}

function alignedEight(value: number): number {
  return Math.ceil(value / 8) * 8;
}

function decodeVariableValues(
  bytes: Uint8Array,
  numValues: bigint,
  logicalType: string,
  offsetBits: 32 | 64,
): readonly (string | Uint8Array)[] {
  if (numValues > BigInt(Number.MAX_SAFE_INTEGER - 1)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Variable-width mini-block has too many values for this runtime');
  }
  const count = Number(numValues);
  const offsetWidth = offsetBits / 8;
  const offsetCount = count + 1;
  const tableBytes = offsetCount * offsetWidth;
  if (!Number.isSafeInteger(tableBytes) || tableBytes > bytes.byteLength) {
    throw new LanceError('CORRUPT_FILE', 'Variable-width mini-block offset table is truncated');
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const offsets = new Array<number>(offsetCount);
  for (let index = 0; index < offsetCount; index += 1) {
    let value: number;
    if (offsetBits === 32) {
      value = view.getInt32(index * 4, true);
      if (value < 0) throw new LanceError('CORRUPT_FILE', 'Variable-width mini-block has a negative offset');
    } else {
      const wide = view.getBigInt64(index * 8, true);
      if (wide < 0n) throw new LanceError('CORRUPT_FILE', 'Variable-width mini-block has a negative offset');
      if (wide > BigInt(Number.MAX_SAFE_INTEGER)) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Variable-width mini-block offset is too large for this runtime');
      }
      value = Number(wide);
    }
    if (value > bytes.byteLength || (index === 0 && value !== tableBytes)) {
      throw new LanceError('CORRUPT_FILE', 'Variable-width mini-block offsets do not match the chunk buffer');
    }
    if (index > 0 && value < offsets[index - 1]!) {
      throw new LanceError('CORRUPT_FILE', 'Variable-width mini-block offsets are not monotonic');
    }
    offsets[index] = value;
  }
  const payloadEnd = offsets[offsetCount - 1]!;
  if (bytes.byteLength - payloadEnd >= 8) {
    throw new LanceError('CORRUPT_FILE', 'Variable-width mini-block has excessive trailing padding');
  }
  const decoder = logicalType === 'string' || logicalType === 'large_string'
    ? new TextDecoder('utf-8', { fatal: true, ignoreBOM: true })
    : undefined;
  const values: (string | Uint8Array)[] = [];
  for (let index = 0; index < count; index += 1) {
    const valueBytes = bytes.subarray(offsets[index]!, offsets[index + 1]!);
    if (decoder === undefined) {
      values.push(valueBytes.slice());
    } else {
      try {
        values.push(decoder.decode(valueBytes));
      } catch (error) {
        throw new LanceError('CORRUPT_FILE', 'String mini-block contains invalid UTF-8', { cause: error });
      }
    }
  }
  return values;
}

function oneCompressiveVariant(bytes: Uint8Array, label: string, maxVariant = 13) {
  const variants = readProtoFields(bytes).filter((field) => field.number >= 1 && field.number <= maxVariant);
  if (variants.length !== 1) {
    throw new LanceError('CORRUPT_FILE', `${label} must contain exactly one encoding variant`);
  }
  return variants[0]!;
}

function generalBlockChild(bytes: Uint8Array): {
  readonly compression: LanceBufferCompression;
  readonly values: Uint8Array;
} {
  let compression: Uint8Array | undefined;
  let values: Uint8Array | undefined;
  for (const field of readProtoFields(bytes)) {
    if (field.number === 1) compression = asBytes(field, 'General block compression');
    else if (field.number === 3) values = asBytes(field, 'General block values');
  }
  if (compression === undefined || values === undefined) {
    throw new LanceError('CORRUPT_FILE', 'General dictionary encoding is incomplete');
  }
  return {
    compression: parseLanceBufferCompression(compression, 'General dictionary encoding'),
    values,
  };
}

async function unwrapGeneralDictionaryBlock(
  reader: LanceFileReader,
  encoding: Uint8Array,
  bytes: Uint8Array | undefined,
): Promise<{ readonly encoding: Uint8Array; readonly bytes: Uint8Array | undefined }> {
  let inner = encoding;
  let decoded = bytes;
  for (let depth = 0; depth < 64; depth += 1) {
    const variant = oneCompressiveVariant(inner, 'Mini-block dictionary encoding', 20);
    if (variant.number !== 10) return { encoding: inner, bytes: decoded };
    const wrapped = generalBlockChild(asBytes(variant, 'General dictionary encoding'));
    if (decoded === undefined) {
      throw new LanceError('CORRUPT_FILE', 'General dictionary encoding has no data buffer');
    }
    decoded = await reader.decompressBuffer(wrapped.compression, decoded);
    inner = wrapped.values;
  }
  throw new LanceError('CORRUPT_FILE', 'Mini-block dictionary encoding is too deeply nested');
}

interface FramedRleChild {
  readonly bitsPerValue: 8 | 16 | 32 | 64 | 128 | 256;
  readonly kind: 'flat' | 'out_of_line_bitpacking';
  readonly packedBits?: number;
  readonly compression?: LanceBufferCompression | undefined;
  readonly requiresRunCount: boolean;
}

function parseFramedRleChild(
  encoding: Uint8Array,
  label: string,
): FramedRleChild {
  const variant = oneCompressiveVariant(encoding, `Framed RLE ${label}`);
  let innerEncoding: Uint8Array | undefined;
  let compression: LanceBufferCompression | undefined;
  if (variant.number === 10) {
    const wrapped = generalBlockChild(asBytes(variant, `Framed RLE ${label} General`));
    innerEncoding = wrapped.values;
    compression = wrapped.compression;
  } else {
    innerEncoding = encoding;
  }

  const leaf = oneCompressiveVariant(innerEncoding, `Framed RLE ${label} child`);
  if (leaf.number !== 1 && leaf.number !== 4) {
    throw new LanceError(
      'UNSUPPORTED_FEATURE',
      `Framed RLE ${label} child codec ${leaf.number} is not supported`,
    );
  }
  let bitsPerValue: bigint | undefined;
  let packedBits: bigint | undefined;
  let hasFlatBufferCompression = false;
  for (const field of readProtoFields(asBytes(leaf, `Framed RLE ${label} child`))) {
    if (field.number === 1) bitsPerValue = asInteger(field, `Framed RLE ${label} width`);
    else if (field.number === 2 && leaf.number === 1) hasFlatBufferCompression = true;
    else if (field.number === 3) packedBits = asInteger(field, `Framed RLE ${label} packed width`);
  }
  if (bitsPerValue !== 8n && bitsPerValue !== 16n && bitsPerValue !== 32n &&
      bitsPerValue !== 64n && bitsPerValue !== 128n && bitsPerValue !== 256n) {
    throw new LanceError('CORRUPT_FILE', `Framed RLE ${label} width is invalid`);
  }
  if (leaf.number === 1) {
    if (hasFlatBufferCompression) {
      throw new LanceError('UNSUPPORTED_FEATURE', `Framed RLE ${label} Flat buffer compression is not supported`);
    }
    return {
      bitsPerValue: Number(bitsPerValue) as 8 | 16 | 32 | 64 | 128 | 256,
      kind: 'flat',
      compression,
      requiresRunCount: false,
    };
  }
  if (packedBits === undefined || packedBits > bitsPerValue) {
    throw new LanceError('CORRUPT_FILE', `Framed RLE ${label} OutOfLineBitpacking width is invalid`);
  }
  if (bitsPerValue === 256n) {
    throw new LanceError(
      'UNSUPPORTED_FEATURE',
      `Framed RLE ${label} OutOfLineBitpacking does not support 256-bit values`,
    );
  }
  return {
    bitsPerValue: Number(bitsPerValue) as 8 | 16 | 32 | 64 | 128,
    kind: 'out_of_line_bitpacking',
    packedBits: Number(packedBits),
    compression,
    requiresRunCount: true,
  };
}

async function decodeFramedRleChild(
  reader: LanceFileReader,
  child: FramedRleChild,
  payload: Uint8Array,
  runCount: number | undefined,
  label: string,
): Promise<Uint8Array> {
  let encoded = payload;
  if (child.compression !== undefined) {
    encoded = await reader.decompressBuffer(child.compression, encoded);
  }
  const widthBytes = child.bitsPerValue / 8;
  if (child.kind === 'flat') {
    if (encoded.byteLength % widthBytes !== 0 ||
      (runCount !== undefined && encoded.byteLength !== runCount * widthBytes)) {
      throw new LanceError('CORRUPT_FILE', `Framed RLE ${label} length does not match its run count`);
    }
    return encoded;
  }
  if (runCount === undefined) {
    throw new LanceError('CORRUPT_FILE', `Framed RLE ${label} bitpacking requires a run count`);
  }
  if (child.bitsPerValue === 256) {
    throw new LanceError('UNSUPPORTED_FEATURE', `Framed RLE ${label} bitpacking does not support 256-bit values`);
  }
  return decodePlanarChunkedOutOfLineBitpacked(
    encoded,
    runCount,
    child.bitsPerValue as 8 | 16 | 32 | 64 | 128,
    child.packedBits!,
  );
}

async function decodeFramedRleValues(
  reader: LanceFileReader,
  encoding: Uint8Array,
  frame: Uint8Array | undefined,
  logicalType: string,
  itemCount: number,
): Promise<readonly LancePrimitiveValue[]> {
  const valueBits = primitiveBitWidth(logicalType);
  const decimalType = parseLanceDecimalType(logicalType);
  const supportedWidth = valueBits === 8 || valueBits === 16 || valueBits === 32 || valueBits === 64 ||
    decimalType?.bitWidth === 128 || decimalType?.bitWidth === 256;
  if (!supportedWidth) {
    throw new LanceError(
      'UNSUPPORTED_FEATURE',
      'Framed RLE supports scalar values through 64 bits plus Decimal128 and Decimal256',
    );
  }
  if (frame === undefined || frame.byteLength < 8) {
    throw new LanceError('CORRUPT_FILE', 'Framed RLE payload frame is missing or truncated');
  }

  let valuesEncoding: Uint8Array | undefined;
  let lengthsEncoding: Uint8Array | undefined;
  for (const field of readProtoFields(encoding)) {
    if (field.number === 1) valuesEncoding = asBytes(field, 'Framed RLE values encoding');
    else if (field.number === 2) lengthsEncoding = asBytes(field, 'Framed RLE run-length encoding');
  }
  if (valuesEncoding === undefined || lengthsEncoding === undefined) {
    throw new LanceError('CORRUPT_FILE', 'Framed RLE descriptor is incomplete');
  }
  const valuesChild = parseFramedRleChild(valuesEncoding, 'values');
  const lengthsChild = parseFramedRleChild(lengthsEncoding, 'run lengths');
  if (valuesChild.bitsPerValue !== valueBits ||
      ![8, 16, 32].includes(lengthsChild.bitsPerValue)) {
    throw new LanceError('CORRUPT_FILE', 'Framed RLE child widths do not match the scalar type');
  }
  if (valuesChild.requiresRunCount && lengthsChild.requiresRunCount) {
    throw new LanceError('CORRUPT_FILE', 'Framed RLE children both require a run count');
  }

  const valuesPayloadLength = new DataView(frame.buffer, frame.byteOffset, frame.byteLength).getBigUint64(0, true);
  if (valuesPayloadLength > BigInt(frame.byteLength - 8) ||
      valuesPayloadLength > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new LanceError('CORRUPT_FILE', 'Framed RLE values payload extends past its frame');
  }
  const valuesPayloadEnd = 8 + Number(valuesPayloadLength);
  const valuesPayload = frame.subarray(8, valuesPayloadEnd);
  const lengthsPayload = frame.subarray(valuesPayloadEnd);

  let runCount: number;
  let valuesBytes: Uint8Array;
  let lengthsBytes: Uint8Array;
  if (valuesChild.requiresRunCount) {
    lengthsBytes = await decodeFramedRleChild(reader, lengthsChild, lengthsPayload, undefined, 'run lengths');
    if (lengthsBytes.byteLength % (lengthsChild.bitsPerValue / 8) !== 0) {
      throw new LanceError('CORRUPT_FILE', 'Framed RLE run-length bytes are misaligned');
    }
    runCount = lengthsBytes.byteLength / (lengthsChild.bitsPerValue / 8);
    valuesBytes = await decodeFramedRleChild(reader, valuesChild, valuesPayload, runCount, 'values');
  } else if (lengthsChild.requiresRunCount) {
    valuesBytes = await decodeFramedRleChild(reader, valuesChild, valuesPayload, undefined, 'values');
    if (valuesBytes.byteLength % (valueBits / 8) !== 0) {
      throw new LanceError('CORRUPT_FILE', 'Framed RLE value bytes are misaligned');
    }
    runCount = valuesBytes.byteLength / (valueBits / 8);
    lengthsBytes = await decodeFramedRleChild(reader, lengthsChild, lengthsPayload, runCount, 'run lengths');
  } else {
    valuesBytes = await decodeFramedRleChild(reader, valuesChild, valuesPayload, undefined, 'values');
    lengthsBytes = await decodeFramedRleChild(reader, lengthsChild, lengthsPayload, undefined, 'run lengths');
    if (valuesBytes.byteLength % (valueBits / 8) !== 0 ||
        lengthsBytes.byteLength % (lengthsChild.bitsPerValue / 8) !== 0) {
      throw new LanceError('CORRUPT_FILE', 'Framed RLE child bytes are misaligned');
    }
    runCount = valuesBytes.byteLength / (valueBits / 8);
  }
  if (!Number.isSafeInteger(runCount) || runCount < 1 || runCount > itemCount ||
      valuesBytes.byteLength !== runCount * (valueBits / 8) ||
      lengthsBytes.byteLength !== runCount * (lengthsChild.bitsPerValue / 8)) {
    throw new LanceError('CORRUPT_FILE', 'Framed RLE child counts do not match the frame');
  }

  const lengthsView = new DataView(lengthsBytes.buffer, lengthsBytes.byteOffset, lengthsBytes.byteLength);
  const output: LancePrimitiveValue[] = new Array(itemCount);
  let outputOffset = 0;
  for (let run = 0; run < runCount; run += 1) {
    const lengthOffset = run * (lengthsChild.bitsPerValue / 8);
    const runLength = lengthsChild.bitsPerValue === 8
      ? BigInt(lengthsView.getUint8(lengthOffset))
      : lengthsChild.bitsPerValue === 16
        ? BigInt(lengthsView.getUint16(lengthOffset, true))
        : BigInt(lengthsView.getUint32(lengthOffset, true));
    if (runLength === 0n || runLength > BigInt(itemCount - outputOffset)) {
      throw new LanceError('CORRUPT_FILE', 'Framed RLE run lengths must be positive and sum to the item count');
    }
    const valueOffset = run * (valueBits / 8);
    const value = decodeDictionaryScalar(
      valuesBytes.subarray(valueOffset, valueOffset + valueBits / 8),
      logicalType,
    );
    const end = outputOffset + Number(runLength);
    output.fill(value, outputOffset, end);
    outputOffset = end;
  }
  if (outputOffset !== itemCount) {
    throw new LanceError('CORRUPT_FILE', 'Framed RLE run lengths do not sum to the item count');
  }
  return output;
}

function decodeDictionaryScalar(
  bytes: Uint8Array,
  logicalType: string,
): LancePrimitiveValue {
  if (logicalType === 'null') return null;
  if (logicalType === 'string' || logicalType === 'large_string') {
    try {
      return new TextDecoder('utf-8', { fatal: true, ignoreBOM: true }).decode(bytes);
    } catch (error) {
      throw new LanceError('CORRUPT_FILE', 'Dictionary string contains invalid UTF-8', { cause: error });
    }
  }
  if (logicalType === 'binary' || logicalType === 'large_binary' || logicalType === 'json') return bytes.slice();
  if (bytes.byteLength !== primitiveByteWidth(logicalType)) {
    throw new LanceError('CORRUPT_FILE', 'Dictionary scalar width does not match the field type');
  }
  return decodeScalar(bytes, 0, logicalType);
}

async function decodeVariableDictionaryValues(
  reader: LanceFileReader,
  encoding: Uint8Array,
  bytes: Uint8Array | undefined,
  logicalType: string,
  numItems: number,
  allowGenericOffsets = false,
): Promise<readonly LancePrimitiveValue[]> {
  if (!isVariableWidthType(logicalType)) {
    throw new LanceError('CORRUPT_FILE', 'Variable dictionary encoding does not match a variable-width field');
  }
  let offsetsEncoding: Uint8Array | undefined;
  let valuesCompression: Uint8Array | undefined;
  for (const field of readProtoFields(encoding)) {
    if (field.number === 1) offsetsEncoding = asBytes(field, 'dictionary offset encoding');
    else if (field.number === 2) valuesCompression = asBytes(field, 'dictionary value compression');
  }
  if (offsetsEncoding === undefined || bytes === undefined) {
    throw new LanceError('CORRUPT_FILE', 'Variable dictionary encoding is missing offsets or data');
  }
  const offsetVariant = oneCompressiveVariant(offsetsEncoding, 'Dictionary offset encoding', allowGenericOffsets ? 20 : 13);
  if (offsetVariant.number !== 1 && !allowGenericOffsets) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Variable dictionary offsets must use Flat encoding');
  }
  let offsetBits: bigint | undefined;
  let offsetBufferCompression: Uint8Array | undefined;
  if (offsetVariant.number === 1) {
    for (const field of readProtoFields(asBytes(offsetVariant, 'dictionary Flat offsets'))) {
      if (field.number === 1) offsetBits = asInteger(field, 'dictionary offset bit width');
      else if (field.number === 2) offsetBufferCompression = asBytes(field, 'dictionary offset buffer compression');
    }
  }
  const expectedOffsetBits = variableOffsetBits(logicalType);
  if (offsetVariant.number === 1 && offsetBits !== BigInt(expectedOffsetBits)) {
    throw new LanceError('CORRUPT_FILE', 'Dictionary offset width does not match the field type');
  }
  const offsetWidth = expectedOffsetBits / 8;
  const headerBytes = offsetWidth * 2;
  if (bytes.byteLength < headerBytes) {
    throw new LanceError('CORRUPT_FILE', 'Variable dictionary buffer is missing its header');
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let bytesStart: number;
  const encodedBits = expectedOffsetBits === 32
    ? BigInt(view.getUint32(0, true))
    : view.getBigUint64(0, true);
  const encodedStart = expectedOffsetBits === 32
    ? BigInt(view.getUint32(offsetWidth, true))
    : view.getBigUint64(offsetWidth, true);
  if (encodedBits !== BigInt(expectedOffsetBits) || encodedStart > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new LanceError('CORRUPT_FILE', 'Variable dictionary header is invalid');
  }
  bytesStart = Number(encodedStart);
  if (bytesStart < headerBytes || bytesStart > bytes.byteLength) {
    throw new LanceError('CORRUPT_FILE', 'Variable dictionary offset range is invalid');
  }
  const encodedOffsets = bytes.subarray(headerBytes, bytesStart);
  const offsetCount = numItems + 1;
  if (!Number.isSafeInteger(offsetCount)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Variable dictionary offset count is too large for this runtime');
  }
  const offsets: number[] = [];
  if (offsetVariant.number === 1) {
    const expectedOffsetBytes = offsetCount * offsetWidth;
    if (!Number.isSafeInteger(expectedOffsetBytes)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Variable dictionary offset array is too large for this runtime');
    }
    const offsetBufferScheme = offsetBufferCompression === undefined
      ? undefined
      : parseLanceBufferCompression(offsetBufferCompression, 'Dictionary offsets');
    let offsetsBytes = encodedOffsets;
    if (offsetBufferScheme !== undefined) {
      offsetsBytes = await reader.decompressBuffer(offsetBufferScheme, encodedOffsets, expectedOffsetBytes);
    }
    if (offsetsBytes.byteLength !== expectedOffsetBytes) {
      throw new LanceError('CORRUPT_FILE', 'Variable dictionary offset length does not match its item count');
    }
    const offsetsView = new DataView(offsetsBytes.buffer, offsetsBytes.byteOffset, offsetsBytes.byteLength);
    for (let index = 0; index < offsetCount; index += 1) {
      let offset: number;
      if (expectedOffsetBits === 32) {
        offset = offsetsView.getInt32(index * offsetWidth, true);
        if (offset < 0) throw new LanceError('CORRUPT_FILE', 'Variable dictionary has a negative offset');
      } else {
        const wide = offsetsView.getBigInt64(index * offsetWidth, true);
        if (wide < 0n) throw new LanceError('CORRUPT_FILE', 'Variable dictionary has a negative offset');
        if (wide > BigInt(Number.MAX_SAFE_INTEGER)) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'Variable dictionary offset is too large for this runtime');
        }
        offset = Number(wide);
      }
      offsets.push(offset);
    }
  } else {
    const decoded = await decodeLanceGenericUnsignedBlock(
      reader,
      offsetsEncoding,
      BigInt(offsetCount),
      expectedOffsetBits,
      [encodedOffsets],
    );
    if (decoded.values.length !== offsetCount || decoded.buffersConsumed > 1 ||
      (decoded.buffersConsumed === 0 && encodedOffsets.byteLength !== 0)) {
      throw new LanceError('CORRUPT_FILE', 'Variable dictionary offset payload does not match its codec');
    }
    const maxOffset = expectedOffsetBits === 32 ? 0x7fff_ffffn : 0x7fff_ffff_ffff_ffffn;
    for (const value of decoded.values) {
      if (value > maxOffset) {
        throw new LanceError('CORRUPT_FILE', 'Variable dictionary offset exceeds its signed Arrow width');
      }
      if (value > BigInt(Number.MAX_SAFE_INTEGER)) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Variable dictionary offset is too large for this runtime');
      }
      offsets.push(Number(value));
    }
  }
  for (let index = 0; index < offsets.length; index += 1) {
    if (index === 0 && offsets[index] !== 0) {
      throw new LanceError('CORRUPT_FILE', 'Variable dictionary first offset must be zero');
    }
    if (index > 0 && offsets[index]! < offsets[index - 1]!) {
      throw new LanceError('CORRUPT_FILE', 'Variable dictionary offsets are not monotonic');
    }
  }
  const expectedValueBytes = offsets[offsetCount - 1]!;
  const encodedValues = bytes.subarray(bytesStart);
  let valueBytes = encodedValues;
  if (valuesCompression !== undefined) {
    valueBytes = await reader.decompressBuffer(
      parseLanceBufferCompression(valuesCompression, 'Dictionary values'),
      encodedValues,
      expectedValueBytes,
    );
  }
  if (valueBytes.byteLength !== expectedValueBytes) {
    throw new LanceError('CORRUPT_FILE', 'Variable dictionary values do not match the final offset');
  }
  const result: LancePrimitiveValue[] = [];
  for (let index = 0; index < numItems; index += 1) {
    result.push(decodeDictionaryScalar(
      valueBytes.subarray(offsets[index]!, offsets[index + 1]!),
      logicalType,
    ));
  }
  return result;
}

async function decodeMiniBlockDictionaryValues(
  reader: LanceFileReader,
  encoding: Uint8Array,
  bytes: Uint8Array | undefined,
  logicalType: string,
  numItems: bigint,
  allow16BitByteStreamSplit = false,
): Promise<readonly LancePrimitiveValue[]> {
  if (numItems === 0n && bytes === undefined) return [];
  if (numItems > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Mini-block dictionary is too large for this runtime');
  }
  const unwrapped = await unwrapGeneralDictionaryBlock(reader, encoding, bytes);
  const count = Number(numItems);
  const variant = oneCompressiveVariant(unwrapped.encoding, 'Mini-block dictionary encoding');
  if (variant.number === 3) {
    if (unwrapped.bytes !== undefined && unwrapped.bytes.byteLength !== 0) {
      throw new LanceError('CORRUPT_FILE', 'Constant dictionary encoding has an unexpected data buffer');
    }
    let value: Uint8Array | undefined;
    for (const field of readProtoFields(asBytes(variant, 'dictionary Constant encoding'))) {
      if (field.number === 1) value = asBytes(field, 'dictionary constant value');
    }
    const scalar = value === undefined ? null : decodeDictionaryScalar(value, logicalType);
    return Array.from({ length: count }, () => scalar);
  }
  if (variant.number === 1) {
    if (isVariableWidthType(logicalType) || logicalType === 'null') {
      throw new LanceError('CORRUPT_FILE', 'Flat dictionary encoding does not match the field type');
    }
    const bits = primitiveBitWidth(logicalType);
    const byteLength = logicalType === 'bool' ? Math.ceil(count / 8) : count * primitiveByteWidth(logicalType);
    if (!Number.isSafeInteger(byteLength)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Dictionary buffer is too large for this runtime');
    }
    if (unwrapped.bytes === undefined) {
      throw new LanceError('CORRUPT_FILE', 'Flat dictionary encoding has no data buffer');
    }
    const decoded = await decodeFlatBuffer(
      reader,
      unwrapped.bytes,
      { outer: [], buffer: flatCompression(asBytes(variant, 'dictionary Flat encoding'), bits) },
      byteLength,
    );
    const values: LancePrimitiveValue[] = [];
    const width = primitiveByteWidth(logicalType);
    for (let index = 0; index < count; index += 1) {
      values.push(logicalType === 'bool'
        ? (decoded[Math.floor(index / 8)]! & (1 << (index % 8))) !== 0
        : decodeScalar(decoded, index * width, logicalType));
    }
    return values;
  }
  if (variant.number === 4 || variant.number === 5) {
    if (isVariableWidthType(logicalType) || logicalType === 'null') {
      throw new LanceError('CORRUPT_FILE', 'Bitpacked dictionary encoding does not match the field type');
    }
    const expectedBits = primitiveBitWidth(logicalType);
    const { bits, packedBits, hasBufferCompression } = planarBitpackingWidths(
      asBytes(variant, 'dictionary bitpacking encoding'), 'Dictionary bitpacking',
    );
    if (bits !== BigInt(expectedBits) || ![8, 16, 32, 64, 128].includes(expectedBits) ||
      hasBufferCompression || unwrapped.bytes === undefined) {
      throw new LanceError('CORRUPT_FILE', 'Dictionary bitpacking descriptor does not match the field type');
    }
    const decoded = variant.number === 4
      ? (() => {
        if (packedBits === undefined || packedBits > bits!) {
          throw new LanceError('CORRUPT_FILE', 'Dictionary OutOfLineBitpacking width is invalid');
        }
        return decodePlanarChunkedOutOfLineBitpacked(
          unwrapped.bytes!,
          count,
          expectedBits as 8 | 16 | 32 | 64 | 128,
          Number(packedBits),
        );
      })()
      : decodePlanarChunkedInlineBitpacked(
        unwrapped.bytes,
        count,
        expectedBits as 8 | 16 | 32 | 64 | 128,
      );
    const width = primitiveByteWidth(logicalType);
    return Array.from({ length: count }, (_, index) => decodeScalar(decoded, index * width, logicalType));
  }
  if (variant.number === 8) {
    return decodeFramedRleValues(
      reader,
      asBytes(variant, 'Framed RLE encoding'),
      unwrapped.bytes,
      logicalType,
      count,
    );
  }
  if (variant.number === 9) {
    if (isVariableWidthType(logicalType) || logicalType === 'null' || logicalType === 'bool') {
      throw new LanceError('CORRUPT_FILE', 'Dictionary ByteStreamSplit does not match the field type');
    }
    const bitsPerValue = planarByteStreamSplitWidth(
      asBytes(variant, 'Dictionary ByteStreamSplit encoding'), 'Dictionary ByteStreamSplit',
    );
    const expectedBits = primitiveBitWidth(logicalType);
    const supportsWidth = expectedBits === 32 || expectedBits === 64 ||
      (allow16BitByteStreamSplit && expectedBits === 16);
    if (bitsPerValue !== BigInt(expectedBits) || !supportsWidth ||
      unwrapped.bytes === undefined) {
      throw new LanceError('CORRUPT_FILE', 'Dictionary ByteStreamSplit descriptor does not match the field type');
    }
    return decodePlanarByteStreamSplitValues(unwrapped.bytes, count, logicalType);
  }
  if (variant.number === 6) {
    let symbolTable: Uint8Array | undefined;
    let valuesEncoding: Uint8Array | undefined;
    for (const field of readProtoFields(asBytes(variant, 'Mini-block dictionary FSST encoding'))) {
      if (field.number === 1) symbolTable = asBytes(field, 'dictionary FSST symbol table');
      else if (field.number === 2) valuesEncoding = asBytes(field, 'dictionary FSST values');
    }
    if (symbolTable === undefined || valuesEncoding === undefined) {
      throw new LanceError('CORRUPT_FILE', 'Mini-block dictionary FSST descriptor is incomplete');
    }
    const table = parseFsstSymbolTable(symbolTable);
    const values = await unwrapGeneralDictionaryBlock(reader, valuesEncoding, unwrapped.bytes);
    const variable = oneCompressiveVariant(values.encoding, 'Dictionary FSST values');
    if (variable.number !== 2) {
      throw new LanceError('CORRUPT_FILE', 'Mini-block dictionary FSST values must use Variable encoding');
    }
    const binaryType = logicalType === 'large_string' || logicalType === 'large_binary' || logicalType === 'json'
      ? 'large_binary'
      : 'binary';
    const encoded = await decodeVariableDictionaryValues(
      reader,
      asBytes(variable, 'Dictionary FSST Variable encoding'),
      values.bytes,
      binaryType,
      count,
      reader.version.major === 2 && reader.version.minor >= 3,
    );
    return encoded.map((value) => {
      if (!(value instanceof Uint8Array)) {
        throw new LanceError('CORRUPT_FILE', 'Mini-block dictionary FSST entry is not binary');
      }
      return decodeDictionaryScalar(decodeFsstValue(value, table), logicalType);
    });
  }
  if (variant.number === 2) {
    return decodeVariableDictionaryValues(
      reader,
      asBytes(variant, 'dictionary Variable encoding'),
      unwrapped.bytes,
      logicalType,
      count,
      reader.version.major === 2 && reader.version.minor >= 3,
    );
  }
  throw new LanceError('UNSUPPORTED_FEATURE', `Mini-block dictionary encoding variant ${variant.number} is not supported`);
}

function findPlanarDictionaryPcodecEncoding(encoding: Uint8Array): Uint8Array | undefined {
  let current = encoding;
  for (let depth = 0; depth < 64; depth += 1) {
    const variant = planarEncodingVariant(current, 'Planar dictionary item encoding');
    if (variant.number === 18) return variant.value;
    if (variant.number !== 10) return undefined;
    current = generalBlockChild(variant.value).values;
  }
  throw new LanceError('CORRUPT_FILE', 'Planar dictionary item compression is too deeply nested');
}

function parsePlanarPcodecValuesDescriptor(
  encoding: Uint8Array,
  label: string,
): { readonly layers: readonly PlanarValueFixedSizeListLayer[]; readonly values: Uint8Array } {
  let valuesEncoding: Uint8Array | undefined;
  for (const field of readProtoFields(encoding)) {
    if (field.number === 1) valuesEncoding = asBytes(field, `${label} values`);
  }
  if (valuesEncoding === undefined) {
    throw new LanceError('CORRUPT_FILE', `${label} is missing its values descriptor`);
  }
  return parsePlanarValueFixedSizeListCompression(valuesEncoding, `${label} values`);
}

async function unwrapPlanarDictionaryItemEncoding(
  reader: LanceFileReader,
  encoding: Uint8Array,
  bytes: Uint8Array,
): Promise<{ readonly encoding: Uint8Array; readonly bytes: Uint8Array }> {
  let currentEncoding = encoding;
  let currentBytes = bytes;
  for (let depth = 0; depth < 64; depth += 1) {
    const variant = planarEncodingVariant(currentEncoding, 'Planar dictionary item encoding');
    if (variant.number !== 10) return { encoding: currentEncoding, bytes: currentBytes };
    const wrapped = generalBlockChild(variant.value);
    currentBytes = await reader.decompressBuffer(wrapped.compression, currentBytes);
    currentEncoding = wrapped.values;
  }
  throw new LanceError('CORRUPT_FILE', 'Planar dictionary item compression is too deeply nested');
}

async function decodePlanarPcodecDictionaryItems(
  reader: LanceFileReader,
  dictionary: NonNullable<PlanarChunkedValuesLayout['dictionary']>,
  bytes: Uint8Array,
  logicalType: string,
  itemCount: number,
): Promise<readonly (LancePrimitiveValue | LanceFixedSizeListValue)[]> {
  const unwrapped = await unwrapPlanarDictionaryItemEncoding(reader, dictionary.compression, bytes);
  const variant = planarEncodingVariant(unwrapped.encoding, 'Planar dictionary Pcodec encoding');
  if (variant.number !== 18) {
    throw new LanceError('CORRUPT_FILE', 'Planar dictionary Pcodec wrapper does not contain Pcodec');
  }

  const expectedBits = logicalType === 'halffloat' ? 16
    : logicalType === 'float' ? 32
      : logicalType === 'double' ? 64
        : undefined;
  if (expectedBits === undefined) {
    throw new LanceError('CORRUPT_FILE', 'Planar dictionary Pcodec does not match a float scalar field');
  }

  const pcodecValues = parsePlanarPcodecValuesDescriptor(
    variant.value,
    'Planar dictionary Pcodec',
  );
  if (pcodecValues.layers.length !== dictionary.fixedSizeListLayers.length ||
    pcodecValues.layers.some((layer, index) =>
      layer.dimension !== dictionary.fixedSizeListLayers[index]!.dimension ||
      layer.hasValidity !== dictionary.fixedSizeListLayers[index]!.hasValidity)) {
    throw new LanceError('CORRUPT_FILE', 'Planar dictionary Pcodec dimensions do not match its descriptor');
  }
  if (pcodecValues.layers.some((layer) => layer.hasValidity)) {
    throw new LanceError('CORRUPT_FILE', 'Planar dictionary Pcodec does not support nullable FixedSizeList items');
  }
  const leaf = planarEncodingVariant(pcodecValues.values, 'Planar dictionary Pcodec Flat leaf');
  if (leaf.number !== 1) {
    throw new LanceError('CORRUPT_FILE', 'Planar dictionary Pcodec values must end in a Flat leaf');
  }
  let bits: bigint | undefined;
  let hasBufferCompression = false;
  for (const field of readProtoFields(leaf.value)) {
    if (field.number === 1) bits = asInteger(field, 'Planar dictionary Pcodec Flat width');
    else if (field.number === 2) hasBufferCompression = true;
  }
  if (bits !== BigInt(expectedBits) || hasBufferCompression || unwrapped.bytes.byteLength === 0) {
    throw new LanceError('CORRUPT_FILE', 'Planar dictionary Pcodec Flat leaf does not match its float field');
  }

  const leafCount = pcodecValues.layers.reduce(
    (count, layer) => count * BigInt(layer.dimension),
    1n,
  );
  const totalScalarCount = BigInt(itemCount) * leafCount;
  if (leafCount > BigInt(Number.MAX_SAFE_INTEGER) ||
    totalScalarCount > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Planar dictionary Pcodec values are too large for this runtime');
  }
  const scalarCount = Number(totalScalarCount);
  const decoded = decodePcoFloatFile(unwrapped.bytes, expectedBits, scalarCount);
  const valueWidth = expectedBits / 8;
  if (decoded.byteLength !== scalarCount * valueWidth) {
    throw new LanceError('CORRUPT_FILE', 'Planar dictionary Pcodec values do not match the item count');
  }
  if (pcodecValues.layers.length === 0) {
    return Array.from({ length: itemCount }, (_, index) =>
      decodeScalar(decoded, index * valueWidth, logicalType));
  }

  const rowByteLength = Number(leafCount) * valueWidth;
  const rowMajorValues = new Uint8Array(decoded.byteLength);
  const leafItems = Number(leafCount);
  for (let position = 0; position < leafItems; position += 1) {
    for (let row = 0; row < itemCount; row += 1) {
      const itemMajorIndex = position * itemCount + row;
      const rowMajorIndex = row * leafItems + position;
      rowMajorValues.set(
        decoded.subarray(itemMajorIndex * valueWidth, (itemMajorIndex + 1) * valueWidth),
        rowMajorIndex * valueWidth,
      );
    }
  }
  return Array.from({ length: itemCount }, (_, index) =>
    decodePlanarFixedSizeListZippedRow(
      rowMajorValues.subarray(index * rowByteLength, (index + 1) * rowByteLength),
      logicalType,
      pcodecValues.layers,
      pcodecValues.values,
    ));
}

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

async function decodePlanarChunkedDictionaryItems(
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

function planarDictionaryUsesByteStreamSplit(encoding: Uint8Array): boolean {
  let current = encoding;
  for (let depth = 0; depth < 64; depth += 1) {
    const variant = planarEncodingVariant(current, 'Planar Chunked dictionary encoding');
    if (variant.number === 9) return true;
    if (variant.number !== 10) return false;
    current = generalBlockChild(variant.value).values;
  }
  throw new LanceError('CORRUPT_FILE', 'Planar Chunked dictionary encoding is too deeply nested');
}

function planarDictionaryUsesGeneralBitpacking(encoding: Uint8Array): boolean {
  let current = encoding;
  let depth = 0;
  while (depth < 64) {
    const variant = planarEncodingVariant(current, 'Planar Chunked dictionary encoding');
    if (variant.number === 4 || variant.number === 5) return depth > 0;
    if (variant.number !== 10) return false;
    current = generalBlockChild(variant.value).values;
    depth += 1;
  }
  throw new LanceError('CORRUPT_FILE', 'Planar Chunked dictionary encoding is too deeply nested');
}

function planarDictionaryUsesFramedRle(encoding: Uint8Array): boolean {
  let current = encoding;
  let depth = 0;
  while (depth < 64) {
    const variant = planarEncodingVariant(current, 'Planar Chunked dictionary encoding');
    if (variant.number === 8) {
      if (depth > 0) return true;
      const lengths = readProtoFields(variant.value).find((field) => field.number === 2);
      if (lengths === undefined) return false;
      let child = planarEncodingVariant(asBytes(lengths, 'Planar dictionary RLE lengths'), 'Planar dictionary RLE lengths');
      if (child.number === 10) {
        child = planarEncodingVariant(generalBlockChild(child.value).values, 'Planar dictionary RLE lengths');
      }
      if (child.number !== 1 && child.number !== 4) return false;
      const bits = readProtoFields(child.value).find((field) => field.number === 1);
      return bits !== undefined && (asInteger(bits, 'Planar dictionary RLE length width') === 8n ||
        asInteger(bits, 'Planar dictionary RLE length width') === 16n);
    }
    if (variant.number !== 10) return false;
    current = generalBlockChild(variant.value).values;
    depth += 1;
  }
  throw new LanceError('CORRUPT_FILE', 'Planar Chunked dictionary encoding is too deeply nested');
}

function validatePlanarDictionaryVariableEncoding(encoding: Uint8Array): void {
  const variable = planarEncodingVariant(encoding, 'Planar Chunked dictionary Variable encoding');
  if (variable.number !== 2) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Planar Chunked dictionary FSST values must use Variable encoding');
  }
  let offsetsEncoding: Uint8Array | undefined;
  let hasValueCompression = false;
  for (const field of readProtoFields(variable.value)) {
    if (field.number === 1) offsetsEncoding = asBytes(field, 'Planar Chunked dictionary Variable offsets');
    else if (field.number === 2) hasValueCompression = true;
  }
  if (offsetsEncoding === undefined || hasValueCompression) {
    throw new LanceError('CORRUPT_FILE', 'Planar Chunked dictionary Variable descriptor is incomplete or compressed');
  }
  const offsets = planarEncodingVariant(offsetsEncoding, 'Planar Chunked dictionary offset codec');
  if (offsets.number === 1) {
    for (const field of readProtoFields(offsets.value)) {
      if (field.number === 2) {
        throw new LanceError('CORRUPT_FILE', 'Planar Chunked dictionary offsets cannot use direct buffer compression');
      }
    }
  } else if (![3, 4, 5, 7, 8, 10, 14, 15].includes(offsets.number)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Planar Chunked dictionary uses an unsupported offset codec');
  }
}

interface MiniBlockDictionaryIndexLayout {
  readonly kind: 'flat' | 'inline-bitpacked';
  readonly indexType: string;
  readonly flatCompression?: FlatCompressionLayout;
  readonly inlineBufferCompression?: LanceBufferCompression;
}

function parseMiniBlockInlineBitpackingLayout(
  valueEncoding: Uint8Array,
  label: string,
  expectedBits: number,
): LanceBufferCompression | undefined {
  let bitsPerValue: bigint | undefined;
  let valuesCompression: Uint8Array | undefined;
  for (const field of readProtoFields(valueEncoding)) {
    if (field.number === 1) bitsPerValue = asInteger(field, `${label} bit width`);
    else if (field.number === 2) valuesCompression = asBytes(field, `${label} value compression`);
  }
  if (bitsPerValue !== BigInt(expectedBits)) {
    throw new LanceError('CORRUPT_FILE', `${label} bit width does not match the value type`);
  }
  return valuesCompression === undefined
    ? undefined
    : parseLanceBufferCompression(valuesCompression, `${label} values`);
}

function parseMiniBlockDictionaryIndexLayout(
  valueKind: 'flat' | 'variable' | 'inline-bitpacked' | 'fixed-size-list' | 'packed-struct' |
    'rle' | 'byte-stream-split',
  valueEncoding: Uint8Array,
  indexType: string,
): MiniBlockDictionaryIndexLayout {
  const indexBits = primitiveBitWidth(indexType);
  if (valueKind === 'flat') {
    return {
      kind: 'flat',
      indexType,
      flatCompression: { outer: [], buffer: flatCompression(valueEncoding, indexBits) },
    };
  }
  if (valueKind === 'inline-bitpacked') {
    const inlineBufferCompression = parseMiniBlockInlineBitpackingLayout(
      valueEncoding,
      'Dictionary index',
      indexBits,
    );
    return inlineBufferCompression === undefined
      ? { kind: 'inline-bitpacked', indexType }
      : { kind: 'inline-bitpacked', indexType, inlineBufferCompression };
  }
  throw new LanceError('UNSUPPORTED_FEATURE', 'Dictionary indices must use Flat or InlineBitpacking encoding');
}

function decodeFastLanesUIntBlock(
  bytes: Uint8Array,
  packedBits: number,
  valuesToRead: number,
  valueBits: 8 | 16 | 32 | 64,
  output: number[],
  outputStart: number,
): void {
  if (packedBits === 0) {
    for (let index = 0; index < valuesToRead; index += 1) output[outputStart + index] = 0;
    return;
  }
  const lanes = 1024 / valueBits;
  const wordBytes = valueBits / 8;
  const byteLength = packedBits * 128;
  if (bytes.byteLength !== byteLength) {
    throw new LanceError('CORRUPT_FILE', 'InlineBitpacking block length does not match its packed width');
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const order = [0, 4, 2, 6, 1, 5, 3, 7] as const;
  if (valueBits === 64 && packedBits <= 32) {
    const mask = 2 ** packedBits - 1;
    for (let row = 0; row < 64; row += 1) {
      const bitOffset = row * packedBits;
      const wordIndex = Math.floor(bitOffset / 64);
      const shift = bitOffset % 64;
      const half = Math.floor(shift / 32);
      const halfShift = shift % 32;
      const rowOffset = order[Math.floor(row / 8)]! * 16 + (row % 8) * 128;
      for (let lane = 0; lane < lanes; lane += 1) {
        const index = rowOffset + lane;
        if (index >= valuesToRead) continue;
        const offset = (wordIndex * lanes + lane) * 8 + half * 4;
        let value = view.getUint32(offset, true) >>> halfShift;
        if (halfShift + packedBits > 32) {
          const next = half === 0 ? offset + 4 : ((wordIndex + 1) * lanes + lane) * 8;
          value |= view.getUint32(next, true) << (32 - halfShift);
        }
        output[outputStart + index] = (value & mask) >>> 0;
      }
    }
    return;
  }
  if (valueBits <= 32) {
    const mask = 2 ** packedBits - 1;
    const readWord = valueBits === 8
      ? (offset: number) => view.getUint8(offset)
      : valueBits === 16
        ? (offset: number) => view.getUint16(offset, true)
        : (offset: number) => view.getUint32(offset, true);
    for (let row = 0; row < valueBits; row += 1) {
      const bitOffset = row * packedBits;
      const wordIndex = Math.floor(bitOffset / valueBits);
      const shift = bitOffset % valueBits;
      const rowOffset = order[Math.floor(row / 8)]! * 16 + (row % 8) * 128;
      for (let lane = 0; lane < lanes; lane += 1) {
        const index = rowOffset + lane;
        if (index >= valuesToRead) continue;
        const offset = (wordIndex * lanes + lane) * wordBytes;
        let value = readWord(offset) >>> shift;
        if (shift + packedBits > valueBits) {
          value |= readWord(((wordIndex + 1) * lanes + lane) * wordBytes) << (valueBits - shift);
        }
        output[outputStart + index] = (value & mask) >>> 0;
      }
    }
    return;
  }
  const mask = (1n << BigInt(packedBits)) - 1n;
  for (let row = 0; row < valueBits; row += 1) {
    for (let lane = 0; lane < lanes; lane += 1) {
      const index = order[Math.floor(row / 8)]! * 16 + (row % 8) * 128 + lane;
      if (index >= valuesToRead) continue;
      const bitOffset = row * packedBits;
      const wordIndex = Math.floor(bitOffset / valueBits);
      const offsetInWord = bitOffset % valueBits;
      const wordOffset = (wordIndex * lanes + lane) * wordBytes;
      const readWord = (offset: number): bigint => {
        if (valueBits === 8) return BigInt(view.getUint8(offset));
        if (valueBits === 16) return BigInt(view.getUint16(offset, true));
        if (valueBits === 32) return BigInt(view.getUint32(offset, true));
        return view.getBigUint64(offset, true);
      };
      let value = readWord(wordOffset) >> BigInt(offsetInWord);
      if (offsetInWord + packedBits > valueBits) {
        const nextWordOffset = ((wordIndex + 1) * lanes + lane) * wordBytes;
        value |= readWord(nextWordOffset) << BigInt(valueBits - offsetInWord);
      }
      const decoded = value & mask;
      if (decoded > BigInt(Number.MAX_SAFE_INTEGER)) {
        throw new LanceError('CORRUPT_FILE', 'InlineBitpacking value exceeds the supported integer range');
      }
      output[outputStart + index] = Number(decoded);
    }
  }
}

async function decodeMiniBlockDictionaryIndices(
  reader: LanceFileReader,
  encoded: Uint8Array,
  numValues: bigint,
  layout: MiniBlockDictionaryIndexLayout,
): Promise<readonly number[]> {
  if (numValues > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Mini-block dictionary index count is too large for this runtime');
  }
  const count = Number(numValues);
  if (layout.kind === 'flat') {
    const width = primitiveByteWidth(layout.indexType);
    const expectedBytes = count * width;
    if (!Number.isSafeInteger(expectedBytes)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Mini-block dictionary index buffer is too large for this runtime');
    }
    const bytes = await decodeFlatBuffer(reader, encoded, layout.flatCompression!, expectedBytes);
    return Array.from({ length: count }, (_, index) => dictionaryIndexAsNumber(
      decodeScalar(bytes, index * width, layout.indexType),
    ));
  }

  return decodeMiniBlockInlineUIntValues(
    reader,
    encoded,
    count,
    layout.inlineBufferCompression,
    primitiveBitWidth(layout.indexType) as 8 | 16 | 32 | 64,
  );
}

function dictionaryIndexAsNumber(value: LancePrimitiveValue): number {
  if (typeof value === 'bigint') {
    if (value < 0n || value > BigInt(Number.MAX_SAFE_INTEGER)) {
      throw new LanceError('CORRUPT_FILE', 'Mini-block dictionary index is outside the supported range');
    }
    return Number(value);
  }
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < 0) {
    throw new LanceError('CORRUPT_FILE', 'Mini-block dictionary index is invalid');
  }
  return value;
}

async function decodeMiniBlockInlineUIntValues(
  reader: LanceFileReader,
  encoded: Uint8Array,
  count: number,
  inlineBufferCompression: LanceBufferCompression | undefined,
  valueBits: 8 | 16 | 32 | 64,
): Promise<readonly number[]> {
  let bytes = encoded;
  if (inlineBufferCompression !== undefined) {
    bytes = await reader.decompressBuffer(inlineBufferCompression, bytes);
  }
  const output = new Array<number>(count);
  let cursor = 0;
  const headerBytes = valueBits / 8;
  for (let offset = 0; offset < count; offset += 1024) {
    if (cursor + headerBytes > bytes.byteLength) {
      throw new LanceError('CORRUPT_FILE', 'InlineBitpacking dictionary index header is truncated');
    }
    const header = new DataView(bytes.buffer, bytes.byteOffset + cursor, headerBytes);
    const packedBits = valueBits === 8
      ? header.getUint8(0)
      : valueBits === 16
        ? header.getUint16(0, true)
        : valueBits === 32
          ? header.getUint32(0, true)
          : Number(header.getBigUint64(0, true));
    cursor += headerBytes;
    if (packedBits > valueBits) {
      throw new LanceError(
        'CORRUPT_FILE',
        `InlineBitpacking dictionary index width ${packedBits} exceeds its ${valueBits}-bit integer type`,
      );
    }
    const packedBytes = packedBits * 128;
    if (cursor + packedBytes > bytes.byteLength) {
      throw new LanceError('CORRUPT_FILE', 'InlineBitpacking dictionary index block is truncated');
    }
    decodeFastLanesUIntBlock(
      bytes.subarray(cursor, cursor + packedBytes),
      packedBits,
      Math.min(1024, count - offset),
      valueBits,
      output,
      offset,
    );
    cursor += packedBytes;
  }
  if (cursor !== bytes.byteLength) {
    throw new LanceError('CORRUPT_FILE', 'InlineBitpacking buffer has trailing bytes');
  }
  return output;
}

async function decodeMiniBlockInlineValues(
  reader: LanceFileReader,
  encoded: Uint8Array,
  numValues: bigint,
  logicalType: string,
  valueEncoding: Uint8Array,
): Promise<readonly LancePrimitiveValue[]> {
  const bits = primitiveBitWidth(logicalType);
  if (![8, 16, 32, 64, 128].includes(bits) || (bits === 128 && reader.version.minor < 3)) {
    throw new LanceError('UNSUPPORTED_FEATURE', `InlineBitpacking is not supported for ${logicalType} values`);
  }
  if (numValues > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'InlineBitpacking value count is too large for this runtime');
  }
  const width = bits as 8 | 16 | 32 | 64 | 128;
  const compression = parseMiniBlockInlineBitpackingLayout(valueEncoding, 'Mini-block value', width);
  if ((width === 8 || width === 16 || width === 32) &&
      (logicalType === 'int8' || logicalType === 'int16' || logicalType === 'int32' ||
       logicalType === 'uint8' || logicalType === 'uint16' || logicalType === 'uint32' ||
       logicalType === 'date32:day' || logicalType === 'time32:s' || logicalType === 'time32:ms')) {
    const values = await decodeMiniBlockInlineUIntValues(reader, encoded, Number(numValues), compression, width);
    const shift = 32 - width;
    return logicalType.startsWith('uint') ? values : values.map((value) => (value << shift) >> shift);
  }
  const data = compression === undefined ? encoded : await reader.decompressBuffer(compression, encoded);
  if (width === 64 && (logicalType === 'int64' || logicalType === 'uint64' || logicalType === 'date64:ms' ||
      logicalType.startsWith('timestamp:') || logicalType.startsWith('duration:') ||
      logicalType === 'time64:us' || logicalType === 'time64:ns')) {
    const view = new DataView(data.buffer, data.byteOffset, data.byteLength);
    let cursor = 0;
    let small = true;
    for (let start = 0; start < Number(numValues); start += 1024) {
      if (cursor + 8 > data.byteLength) throw new LanceError('CORRUPT_FILE', 'InlineBitpacking header is truncated');
      const packedBits = view.getBigUint64(cursor, true);
      if (packedBits > 64n) throw new LanceError('CORRUPT_FILE', 'InlineBitpacking width exceeds the scalar width');
      if (packedBits > 32n) {
        small = false;
        break;
      }
      cursor += 8 + Number(packedBits) * 128;
      if (cursor > data.byteLength) throw new LanceError('CORRUPT_FILE', 'InlineBitpacking block is truncated');
    }
    if (small) {
      if (cursor !== data.byteLength) throw new LanceError('CORRUPT_FILE', 'InlineBitpacking buffer has trailing bytes');
      const values = await decodeMiniBlockInlineUIntValues(reader, data, Number(numValues), undefined, 64);
      return values.map(BigInt);
    }
  }
  const bytes = decodePlanarChunkedInlineBitpacked(data, Number(numValues), width);
  return Array.from({ length: Number(numValues) }, (_, index) => decodeScalar(bytes, index * (width / 8), logicalType));
}

async function decodeFixedSizeListChunk(
  reader: LanceFileReader,
  buffers: readonly Uint8Array[],
  numRows: bigint,
  logicalType: string,
  layers: readonly MiniBlockFixedSizeListLayer[],
  leafKind: 'flat' | 'constant',
  leafCompression: LanceBufferCompression | undefined,
): Promise<readonly LanceFixedSizeListValue[]> {
  const schema = fixedSizeListShape(logicalType);
  if (layers.length !== schema.dimensions.length ||
    layers.some((layer, index) => layer.dimension !== schema.dimensions[index])) {
    throw new LanceError('CORRUPT_FILE', 'FixedSizeList value dimensions do not match the schema');
  }
  if (numRows > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'FixedSizeList chunk has too many rows for this runtime');
  }
  const rowCount = Number(numRows);
  const totalDimension = schema.dimensions.reduce((total, dimension) => total * BigInt(dimension), 1n);
  const itemCountBig = numRows * totalDimension;
  if (itemCountBig > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'FixedSizeList chunk has too many items for this runtime');
  }
  const itemCount = Number(itemCountBig);
  const validityBufferCount = layers.filter((layer) => layer.hasValidity).length;
  if (buffers.length !== validityBufferCount + 1) {
    throw new LanceError('CORRUPT_FILE', 'FixedSizeList chunk has an unexpected buffer count');
  }
  const validityByLayer: Array<readonly boolean[] | undefined> = [];
  let validityBufferIndex = 0;
  let cumulativeDimension = 1n;
  for (const layer of layers) {
    cumulativeDimension *= BigInt(layer.dimension);
    const childCountBig = numRows * cumulativeDimension;
    if (childCountBig > BigInt(Number.MAX_SAFE_INTEGER)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'FixedSizeList validity domain is too large for this runtime');
    }
    if (!layer.hasValidity) {
      validityByLayer.push(undefined);
      continue;
    }
    const bitmap = buffers[validityBufferIndex]!;
    const childCount = Number(childCountBig);
    const expectedValidityBytes = Math.ceil(childCount / 8);
    if (bitmap.byteLength !== expectedValidityBytes) {
      throw new LanceError('CORRUPT_FILE', 'FixedSizeList item validity length does not match its dimension');
    }
    validityByLayer.push(Array.from({ length: childCount }, (_, index) =>
      (bitmap[Math.floor(index / 8)]! & (1 << (index % 8))) !== 0));
    validityBufferIndex += 1;
  }
  if (leafKind === 'constant') {
    const leafValidity = validityByLayer.at(-1);
    if (leafValidity === undefined) {
      throw new LanceError('CORRUPT_FILE', 'Constant null FixedSizeList leaves require item validity');
    }
    for (const isValid of leafValidity) {
      if (isValid) {
        throw new LanceError('CORRUPT_FILE', 'Constant null FixedSizeList leaf has a valid item');
      }
    }
  }
  if (schema.itemType === 'null' && leafKind !== 'constant') {
    throw new LanceError('CORRUPT_FILE', 'FixedSizeList Null leaves must use Constant encoding');
  }
  const valuesBuffer = buffers[buffers.length - 1]!;
  const valueBits = schema.itemType === 'null' ? 0 : primitiveBitWidth(schema.itemType);
  const expectedValueBytesBig = leafKind === 'constant'
    ? 0n
    : (itemCountBig * BigInt(valueBits) + 7n) / 8n;
  if (expectedValueBytesBig > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'FixedSizeList value buffer is too large for this runtime');
  }
  const decodedItems: LancePrimitiveValue[] = [];
  if (leafKind === 'constant') {
    if (valuesBuffer.byteLength !== 0) {
      throw new LanceError('CORRUPT_FILE', 'Constant FixedSizeList leaf has an unexpected value buffer');
    }
    for (let item = 0; item < itemCount; item += 1) decodedItems.push(null);
  } else {
    const valueBytes = await decodeFlatBuffer(
      reader,
      valuesBuffer,
      { outer: [], buffer: leafCompression },
      Number(expectedValueBytesBig),
    );
    if (schema.itemType === 'uint8' && layers.length === 1) {
      const dimension = layers[0]!.dimension;
      const validity = validityByLayer[0];
      const rows: LanceFixedSizeListValue[] = new Array(rowCount);
      for (let row = 0; row < rowCount; row += 1) {
        const start = row * dimension;
        if (validity === undefined) {
          rows[row] = Array.from(valueBytes.subarray(start, start + dimension));
        } else {
          const values: LancePrimitiveValue[] = new Array(dimension);
          for (let item = 0; item < dimension; item += 1) {
            values[item] = validity[start + item] ? valueBytes[start + item]! : null;
          }
          rows[row] = values;
        }
      }
      return rows;
    }
    if (schema.itemType === 'bool') {
      for (let item = 0; item < itemCount; item += 1) {
        decodedItems.push((valueBytes[Math.floor(item / 8)]! & (1 << (item % 8))) !== 0);
      }
    } else {
      const width = primitiveByteWidth(schema.itemType);
      for (let item = 0; item < itemCount; item += 1) {
        decodedItems.push(decodeScalar(valueBytes, item * width, schema.itemType));
      }
    }
  }
  return assemblePlanarFixedSizeListValues(decodedItems, rowCount, layers, validityByLayer) as readonly LanceFixedSizeListValue[];
}

async function decodeMiniBlockPage(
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

function readLevelBuffer(chunk: Uint8Array, offset: number, byteLength: number): Uint16Array {
  if ((byteLength & 1) !== 0 || offset < 0 || offset + byteLength > chunk.byteLength) {
    throw new LanceError('CORRUPT_FILE', 'Mini-block structural buffer has an invalid range');
  }
  const values = new Uint16Array(byteLength / 2);
  const view = new DataView(chunk.buffer, chunk.byteOffset, chunk.byteLength);
  for (let index = 0; index < values.length; index += 1) {
    values[index] = view.getUint16(offset + index * 2, true);
  }
  return values;
}

function decodeConstantScalarValueBuffer(bytes: Uint8Array, logicalType: string): LancePrimitiveValue {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let cursor = 0;
  const readLength = (label: string): number => {
    if (cursor + 4 > bytes.byteLength) {
      throw new LanceError('CORRUPT_FILE', `Constant scalar ${label} header is truncated`);
    }
    const length = view.getUint32(cursor, true);
    cursor += 4;
    return length;
  };
  const numBuffers = readLength('buffer count');
  if (numBuffers < 1 || numBuffers > 2) {
    throw new LanceError('CORRUPT_FILE', 'Constant scalar buffer has an invalid Arrow buffer count');
  }
  const lengths = Array.from({ length: numBuffers }, (_, index) => readLength(`buffer ${index} length`));
  const arrowBuffers: Uint8Array[] = [];
  for (const length of lengths) {
    const end = cursor + length;
    if (!Number.isSafeInteger(end) || end > bytes.byteLength) {
      throw new LanceError('CORRUPT_FILE', 'Constant scalar Arrow buffer extends past its value buffer');
    }
    arrowBuffers.push(bytes.subarray(cursor, end));
    cursor = end;
  }
  if (cursor !== bytes.byteLength) {
    throw new LanceError('CORRUPT_FILE', 'Constant scalar value buffer has trailing bytes');
  }

  if (isVariableWidthType(logicalType)) {
    if (numBuffers !== 2) {
      throw new LanceError('CORRUPT_FILE', 'Variable-width constant scalar requires offsets and values buffers');
    }
    const offsetBits = variableOffsetBits(logicalType);
    const offsetWidth = offsetBits / 8;
    const arrowOffsets = arrowBuffers[0]!;
    const valueBytes = arrowBuffers[1]!;
    if (arrowOffsets.byteLength !== offsetWidth * 2) {
      throw new LanceError('CORRUPT_FILE', 'Variable-width constant scalar has an invalid offset buffer');
    }
    const offsetView = new DataView(arrowOffsets.buffer, arrowOffsets.byteOffset, arrowOffsets.byteLength);
    const start = offsetBits === 32
      ? BigInt(offsetView.getInt32(0, true))
      : offsetView.getBigInt64(0, true);
    const end = offsetBits === 32
      ? BigInt(offsetView.getInt32(offsetWidth, true))
      : offsetView.getBigInt64(offsetWidth, true);
    if (start !== 0n || end < start || end !== BigInt(valueBytes.byteLength)) {
      throw new LanceError('CORRUPT_FILE', 'Variable-width constant scalar offsets do not match its values buffer');
    }
    const tableBytes = offsetWidth * 2;
    const combined = new Uint8Array(tableBytes + valueBytes.byteLength);
    const combinedView = new DataView(combined.buffer);
    if (offsetBits === 32) {
      combinedView.setInt32(0, tableBytes, true);
      combinedView.setInt32(offsetWidth, tableBytes + valueBytes.byteLength, true);
    } else {
      combinedView.setBigInt64(0, BigInt(tableBytes), true);
      combinedView.setBigInt64(offsetWidth, BigInt(tableBytes + valueBytes.byteLength), true);
    }
    combined.set(valueBytes, tableBytes);

    const [value] = decodeVariableValues(combined, 1n, logicalType, offsetBits);
    if (value === undefined) {
      throw new LanceError('CORRUPT_FILE', 'Variable-width constant scalar has no value');
    }
    return value;
  }

  if (numBuffers !== 1 || arrowBuffers[0]!.byteLength !== primitiveByteWidth(logicalType)) {
    throw new LanceError('CORRUPT_FILE', 'Fixed-width constant scalar has an invalid value buffer');
  }
  if (logicalType === 'bool') return (arrowBuffers[0]![0]! & 1) !== 0;
  return decodeScalar(arrowBuffers[0]!, 0, logicalType);
}

async function decodeConstantPageLevels(
  reader: LanceFileReader,
  columnIndex: number,
  pageIndex: number,
  page: LancePageMetadata,
  logicalType: string,
  bytes: Uint8Array,
): Promise<LancePrimitiveLevelPage> {
  const rowCount = reader.materializedPageRowCount(page.numRows, 'Constant page');
  let inlineValue: Uint8Array | undefined;
  let repetitionEncoding: Uint8Array | undefined;
  let definitionEncoding: Uint8Array | undefined;
  let numRepetitionValues = 0n;
  let numDefinitionValues: bigint | undefined;
  const layers: LanceRepDefLayer[] = [];
  for (const field of readProtoFields(bytes)) {
    if (field.number === 5) {
      const encodedLayers = field.wireType === 2
        ? readPackedVarints(asBytes(field, 'constant structural layers'))
        : [asInteger(field, 'constant structural layer')];
      layers.push(...encodedLayers.map((layer) => Number(layer) as LanceRepDefLayer));
    } else if (field.number === 6) inlineValue = asBytes(field, 'constant scalar value');
    else if (field.number === 7) repetitionEncoding = asBytes(field, 'constant repetition encoding');
    else if (field.number === 8) definitionEncoding = asBytes(field, 'constant definition encoding');
    else if (field.number === 9) numRepetitionValues = asInteger(field, 'constant repetition value count');
    else if (field.number === 10) numDefinitionValues = asInteger(field, 'constant definition value count');
  }
  if (layers.some((layer) => layer < 1 || layer > 6)) {
    throw new LanceError('CORRUPT_FILE', 'Constant page has an unknown structural layer');
  }
  let scalarBufferIndex: number | undefined;
  let repetitionBufferIndex: number | undefined;
  let definitionBufferIndex: number | undefined;
  if (inlineValue !== undefined) {
    if (page.buffers.length === 2) {
      repetitionBufferIndex = 0;
      definitionBufferIndex = 1;
    }
    else if (page.buffers.length !== 0) {
      throw new LanceError('CORRUPT_FILE', 'Constant page buffer count does not match its inline value');
    }
  } else if (page.buffers.length === 1) {
    scalarBufferIndex = 0;
  } else if (page.buffers.length === 2) {
    repetitionBufferIndex = 0;
    definitionBufferIndex = 1;
  } else if (page.buffers.length === 3) {
    scalarBufferIndex = 0;
    repetitionBufferIndex = 1;
    definitionBufferIndex = 2;
  } else if (page.buffers.length !== 0) {
    throw new LanceError('CORRUPT_FILE', 'Constant page has an unexpected number of value buffers');
  }
  const pageBuffers = page.buffers.length === 0
    ? []
    : await reader.readPageBuffers(columnIndex, pageIndex);
  const scalar = inlineValue !== undefined
    ? decodeDictionaryScalar(inlineValue, logicalType)
    : scalarBufferIndex === undefined
      ? null
      : decodeConstantScalarValueBuffer(pageBuffers[scalarBufferIndex]!, logicalType);
  const readLevels = async (
    bufferIndex: number | undefined,
    encoding: Uint8Array | undefined,
    declaredCount: bigint | undefined,
    label: string,
  ): Promise<Uint16Array | undefined> => {
    const encoded = bufferIndex === undefined ? undefined : pageBuffers[bufferIndex];
    if (encoded === undefined || encoded.byteLength === 0) {
      if (declaredCount !== undefined && declaredCount !== 0n) {
        throw new LanceError('CORRUPT_FILE', `Constant page is missing its ${label} buffer`);
      }
      return undefined;
    }
    // Uncompressed constant pages omit the counts and store raw u16 levels.
    const count = declaredCount === undefined || declaredCount === 0n
      ? encoding === undefined ? encoded.byteLength / 2 : NaN
      : Number(declaredCount);
    if (!Number.isSafeInteger(count) || count < 1 || count > Number.MAX_SAFE_INTEGER / 2) {
      throw new LanceError('CORRUPT_FILE', `Constant page has an invalid ${label} count`);
    }
    const expectedBytes = count * 2;
    if (expectedBytes > reader.maxDecompressedBufferBytes) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Constant levels exceed the configured decompression limit');
    }
    const decoded = encoding === undefined ? encoded : await decodeMiniBlockLevelBuffer(
      reader, encoded, miniBlockLevelCompressionLayout(encoding, 16), BigInt(count),
    );
    if (decoded.byteLength !== expectedBytes) {
      throw new LanceError('CORRUPT_FILE', `Constant ${label} buffer length does not match its value count`);
    }
    return readLevelBuffer(decoded, 0, decoded.byteLength);
  };
  const repetitions = await readLevels(repetitionBufferIndex, repetitionEncoding, numRepetitionValues, 'repetition');
  const definitions = await readLevels(definitionBufferIndex, definitionEncoding, numDefinitionValues, 'definition');
  const levelCount = repetitions?.length ?? rowCount;
  if (definitions !== undefined && definitions.length !== levelCount) {
    throw new LanceError('CORRUPT_FILE', 'Constant definition and repetition counts do not match');
  }
  const maxRepetition = layers.filter(isListRepDefLayer).length;

  const maxDefinition = maxDefinitionLevel(layers);
  let rows = 0;
  const items = Array.from({ length: levelCount }, (_, index): LancePrimitiveLevelItem => {
    const repetition = repetitions?.[index] ?? maxRepetition;
    const definition = definitions?.[index] ?? 0;
    if (repetition > maxRepetition || (index === 0 && repetition !== maxRepetition)) {
      throw new LanceError('CORRUPT_FILE', 'Constant page has an invalid repetition level');
    }
    if (repetition === maxRepetition) rows += 1;
    if (definition > maxDefinition) {
      throw new LanceError('CORRUPT_FILE', 'Constant definition level exceeds its structural layers');
    }
    const value = definition === 0
      ? scalar
      : layers[0] === 3 && definition === 1 ? null : undefined;
    return { repetitionLevel: repetition, definitionLevel: definition, value };
  });
  if (rows !== rowCount) {
    throw new LanceError('CORRUPT_FILE', 'Constant page levels do not cover its rows');
  }
  return { numRows: page.numRows, layers, items };
}

interface PlanarPrimitiveLayout {
  readonly structureKind: 'dense' | 'sparse';
  readonly layers: readonly LanceRepDefLayer[];
  readonly sparseStructuralLayers: readonly PlanarSparseStructuralLayer[];
  readonly valueKind: 1 | 2 | 3 | 4 | 5;
  readonly valueEncoding: Uint8Array;
}

interface PlanarChunkedValuesLayout {
  readonly compression: Uint8Array;
  readonly dictionary: {
    readonly compression: Uint8Array;
    readonly numItems: bigint;
    readonly fixedSizeListLayers: readonly PlanarValueFixedSizeListLayer[];
  } | undefined;
  readonly chunkCompressions: readonly LanceBufferCompression[];
  readonly valueCompression: Uint8Array;
  readonly valueKind:
    | 'flat'
    | 'variable'
    | 'byte-stream-split'
    | 'inline-bitpacked'
    | 'out-of-line-bitpacked'
    | 'integer-bitpacked'
    | 'shifted-bitpacked'
    | 'rle'
    | 'alp'
    | 'pcodec'
    | 'constant'
    | 'null-constant';
  readonly repetitionEncoding: Uint8Array | undefined;
  readonly definitionEncoding: Uint8Array | undefined;
  readonly repetitionIndexEncoding: Uint8Array | undefined;
  readonly repetitionIndexDepth: bigint;
  readonly numBuffers: number;
  readonly numItems: bigint;
  readonly offsetEncoding: Uint8Array | undefined;
  readonly offsetBits: 32 | 64 | undefined;
  readonly valueBits: number | undefined;
  readonly packedBits: number | undefined;
  readonly trailingZeroBits: number | undefined;
  readonly rleRunLengthBits: 8 | 16 | 32 | undefined;
  readonly rleValuesCompression: LanceBufferCompression | undefined;
  readonly rleRunLengthsCompression: LanceBufferCompression | undefined;
  readonly fsstTable: ReturnType<typeof parseFsstSymbolTable> | undefined;
  readonly fixedSizeListLayers: readonly PlanarValueFixedSizeListLayer[];
  readonly fixedSizeListValidityBuffers: number;
  readonly constantValue: LancePrimitiveValue | undefined;
}

interface PlanarValueFixedSizeListLayer {
  readonly dimension: number;
  readonly hasValidity: boolean;
}

interface PlanarZippedCompressionLayout {
  readonly generalCompressions: readonly LanceBufferCompression[];
  readonly fixedSizeListLayers: readonly PlanarValueFixedSizeListLayer[];
  readonly leafCompression: Uint8Array;
  readonly axisDelta: { readonly axisLength: number; readonly innerStride: number } | undefined;
}

function planarEncodingVariant(
  bytes: Uint8Array,
  label: string,
): { readonly number: number; readonly value: Uint8Array } {
  const variants = readProtoFields(bytes).filter((field) => field.number >= 1 && field.number <= 20);
  if (variants.length !== 1) {
    throw new LanceError('CORRUPT_FILE', `${label} must contain exactly one Planar compression variant`);
  }
  return { number: variants[0]!.number, value: asBytes(variants[0]!, label) };
}

function planarBitpackingWidths(bytes: Uint8Array, label: string): {
  readonly bits: bigint | undefined;
  readonly packedBits: bigint | undefined;
  readonly hasBufferCompression: boolean;
} {
  let bits: bigint | undefined;
  let packedBits: bigint | undefined;
  let hasBufferCompression = false;
  for (const field of readProtoFields(bytes)) {
    if (field.number === 1) bits = asInteger(field, `${label} value width`);
    else if (field.number === 2) hasBufferCompression = true;
    else if (field.number === 3) {
      if (field.wireType === 0) {
        packedBits = asInteger(field, `${label} packed width`);
      } else {
        const values = planarEncodingVariant(asBytes(field, `${label} values`), `${label} values`);
        if (values.number !== 1) {
          throw new LanceError('UNSUPPORTED_FEATURE', `${label} packed values must use Flat encoding`);
        }
        for (const flatField of readProtoFields(values.value)) {
          if (flatField.number === 1) packedBits = asInteger(flatField, `${label} packed width`);
          else if (flatField.number === 2) hasBufferCompression = true;
        }
      }
    }
  }
  return { bits, packedBits, hasBufferCompression };
}

function planarByteStreamSplitWidth(bytes: Uint8Array, label: string): bigint | undefined {
  let bits: bigint | undefined;
  for (const field of readProtoFields(bytes)) {
    if (field.number !== 1) continue;
    if (field.wireType === 0) {
      bits = asInteger(field, `${label} width`);
    } else {
      const values = planarEncodingVariant(asBytes(field, `${label} values`), `${label} values`);
      if (values.number !== 1) {
        throw new LanceError('UNSUPPORTED_FEATURE', `${label} values must use Flat encoding`);
      }
      for (const flatField of readProtoFields(values.value)) {
        if (flatField.number === 1) bits = asInteger(flatField, `${label} width`);
        else if (flatField.number === 2) {
          throw new LanceError('UNSUPPORTED_FEATURE', `${label} Flat values cannot use buffer compression`);
        }
      }
    }
  }
  return bits;
}

interface PlanarIndexedValuesLayout {
  readonly indicesEncoding: Uint8Array;
  readonly itemsCompression: Uint8Array;
  readonly itemCount: bigint;
  readonly bitsPerOffset: 32 | 64;
}

interface PlanarSparseValidityLayer {
  readonly meaning: 1 | 2;
  readonly positionsEncoding: Uint8Array;
  readonly numPositions: bigint;
}

type PlanarSparseStructuralLayer =
  | { readonly kind: 'validity'; readonly validity: PlanarSparseValidityLayer }
  | {
    readonly kind: 'list';
    readonly numChildSlots: bigint;
    readonly nonEmptyPositions: Uint8Array;
    readonly numNonEmptyPositions: bigint;
    readonly counts: Uint8Array;
    readonly validity: PlanarSparseValidityLayer | undefined;
  }
  | {
    readonly kind: 'fixed_size_list';
    readonly dimension: bigint;
    readonly validity: PlanarSparseValidityLayer | undefined;
  };

function parsePlanarSparseValidityLayer(bytes: Uint8Array): PlanarSparseValidityLayer {
  let meaning: bigint | undefined;
  let positionsEncoding: Uint8Array | undefined;
  let numPositions = 0n;
  for (const field of readProtoFields(bytes)) {
    if (field.number === 1) meaning = asInteger(field, 'sparse validity meaning');
    else if (field.number === 2) positionsEncoding = asBytes(field, 'sparse validity positions');
    else if (field.number === 3) numPositions = asInteger(field, 'sparse validity position count');
  }
  if ((meaning !== 1n && meaning !== 2n) || positionsEncoding === undefined) {
    throw new LanceError('CORRUPT_FILE', 'Sparse validity descriptor is incomplete or invalid');
  }
  return { meaning: Number(meaning) as 1 | 2, positionsEncoding, numPositions };
}

function parsePlanarPrimitiveLayout(bytes: Uint8Array): PlanarPrimitiveLayout {
  const fields = readProtoFields(bytes);
  const structures = fields.filter((field) => field.number === 1);
  const valuePlanes = fields.filter((field) => field.number === 2);
  if (structures.length !== 1 || valuePlanes.length !== 1) {
    throw new LanceError('CORRUPT_FILE', 'Planar page must contain exactly one structure and value plane');
  }

  const structureCodecs = readProtoFields(asBytes(structures[0]!, 'planar structural plane'))
    .filter((field) => field.number === 1 || field.number === 2);
  if (structureCodecs.length !== 1) {
    throw new LanceError('CORRUPT_FILE', 'Planar structural plane must contain exactly one codec');
  }
  const layers: LanceRepDefLayer[] = [];
  const sparseStructuralLayers: PlanarSparseStructuralLayer[] = [];
  if (structureCodecs[0]!.number === 1) {
    for (const field of readProtoFields(asBytes(structureCodecs[0]!, 'dense structural plane'))) {
      if (field.number !== 1) continue;
      const values = field.wireType === 0
        ? [asInteger(field, 'dense structural layer')]
        : field.wireType === 2
          ? readPackedVarints(asBytes(field, 'packed dense structural layers'))
          : (() => { throw new LanceError('CORRUPT_FILE', 'Dense structural layer has an invalid wire type'); })();
      for (const layer of values) {
        if (layer < 1n || layer > 6n) {
          throw new LanceError('CORRUPT_FILE', 'Planar page has an unknown dense structural layer');
        }
        layers.push(Number(layer) as LanceRepDefLayer);
      }
    }
  } else {
    for (const layerField of readProtoFields(asBytes(structureCodecs[0]!, 'sparse structural plane'))) {
      if (layerField.number !== 1) continue;
      const variants = readProtoFields(asBytes(layerField, 'sparse structural layer'))
        .filter((field) => field.number >= 1 && field.number <= 3);
      if (variants.length !== 1) {
        throw new LanceError('CORRUPT_FILE', 'Sparse structural layer must contain exactly one layer variant');
      }
      const variant = variants[0]!;
      const value = asBytes(variant, 'sparse structural layer payload');
      if (variant.number === 1) {
        const validity = parsePlanarSparseValidityLayer(value);
        sparseStructuralLayers.push({ kind: 'validity', validity });
      } else if (variant.number === 2) {
        let numChildSlots = 0n;
        let nonEmptyPositions: Uint8Array | undefined;
        let numNonEmptyPositions = 0n;
        let counts: Uint8Array | undefined;
        let validity: PlanarSparseValidityLayer | undefined;
        for (const field of readProtoFields(value)) {
          if (field.number === 1) numChildSlots = asInteger(field, 'sparse list child-slot count');
          else if (field.number === 2) nonEmptyPositions = asBytes(field, 'sparse list non-empty positions');
          else if (field.number === 3) numNonEmptyPositions = asInteger(field, 'sparse list non-empty count');
          else if (field.number === 4) counts = asBytes(field, 'sparse list counts');
          else if (field.number === 5) {
            validity = parsePlanarSparseValidityLayer(asBytes(field, 'sparse list validity'));
          }
        }
        if (nonEmptyPositions === undefined || counts === undefined) {
          throw new LanceError('CORRUPT_FILE', 'Sparse List descriptor is incomplete');
        }
        sparseStructuralLayers.push({
          kind: 'list',
          numChildSlots,
          nonEmptyPositions,
          numNonEmptyPositions,
          counts,
          validity,
        });
      } else {
        let dimension: bigint | undefined;
        let validity: PlanarSparseValidityLayer | undefined;
        for (const field of readProtoFields(value)) {
          if (field.number === 1) dimension = asInteger(field, 'sparse FixedSizeList dimension');
          else if (field.number === 2) {
            validity = parsePlanarSparseValidityLayer(asBytes(field, 'sparse FixedSizeList validity'));
          }
        }
        if (dimension === undefined || dimension === 0n) {
          throw new LanceError('CORRUPT_FILE', 'Sparse FixedSizeList descriptor has an invalid dimension');
        }
        sparseStructuralLayers.push({ kind: 'fixed_size_list', dimension, validity });
      }
    }
  }

  const valueCodecs = readProtoFields(asBytes(valuePlanes[0]!, 'planar value plane'))
    .filter((field) => field.number >= 1 && field.number <= 5);
  if (valueCodecs.length !== 1) {
    throw new LanceError('CORRUPT_FILE', 'Planar value plane must contain exactly one codec');
  }
  if (valueCodecs[0]!.number !== 1 && valueCodecs[0]!.number !== 2 && valueCodecs[0]!.number !== 3 &&
    valueCodecs[0]!.number !== 4 && valueCodecs[0]!.number !== 5) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Planar page uses an unsupported value-plane codec');
  }
  return {
    structureKind: structureCodecs[0]!.number === 1 ? 'dense' : 'sparse',
    layers,
    sparseStructuralLayers,
    valueKind: valueCodecs[0]!.number,
    valueEncoding: asBytes(valueCodecs[0]!, 'planar primitive value encoding'),
  };
}

export function lancePageLogicalRowCount(page: LancePageMetadata): bigint {
  if (page.encoding.layout !== 'planar' || page.encoding.layoutPayload === undefined) return page.numRows;
  const layout = parsePlanarPrimitiveLayout(page.encoding.layoutPayload);
  if (layout.structureKind !== 'sparse') return page.numRows;
  const scale = layout.sparseStructuralLayers.reduce(
    (product, layer) => layer.kind === 'fixed_size_list' ? product * layer.dimension : product,
    1n,
  );
  if (scale <= 0n || page.numRows % scale !== 0n) {
    throw new LanceError('CORRUPT_FILE', 'Sparse FixedSizeList dimensions do not divide the page row count');
  }
  return page.numRows / scale;
}

function parsePlanarValueFixedSizeListCompression(
  compression: Uint8Array,
  label: string,
): { readonly layers: readonly PlanarValueFixedSizeListLayer[]; readonly values: Uint8Array } {
  const layers: PlanarValueFixedSizeListLayer[] = [];
  let values = compression;
  for (let depth = 0; depth < 8; depth += 1) {
    const variant = planarEncodingVariant(values, label);
    if (variant.number !== 11) return { layers, values };
    let dimension: bigint | undefined;
    let hasValidity = false;
    let childEncoding: Uint8Array | undefined;
    for (const field of readProtoFields(variant.value)) {
      if (field.number === 1) dimension = asInteger(field, 'FixedSizeList value dimension');
      else if (field.number === 2) childEncoding = asBytes(field, 'FixedSizeList child value encoding');
      else if (field.number === 3) hasValidity = asInteger(field, 'FixedSizeList child validity flag') !== 0n;
    }
    if (dimension === undefined || dimension === 0n ||
      dimension > BigInt(Number.MAX_SAFE_INTEGER) || childEncoding === undefined) {
      throw new LanceError('CORRUPT_FILE', 'Planar FixedSizeList value descriptor is incomplete');
    }
    layers.push({ dimension: Number(dimension), hasValidity });
    values = childEncoding;
    if (depth === 7 && planarEncodingVariant(values, label).number === 11) {
      throw new LanceError('CORRUPT_FILE', 'Planar FixedSizeList value descriptor is too deeply nested');
    }
  }
  throw new LanceError('CORRUPT_FILE', 'Planar FixedSizeList value descriptor is too deeply nested');
}

function parsePlanarZippedCompression(
  compression: Uint8Array,
  label: string,
  logicalType: string,
): PlanarZippedCompressionLayout {
  const generalCompressions: LanceBufferCompression[] = [];
  let values = compression;
  for (let depth = 0; depth < 8; depth += 1) {
    const variant = planarEncodingVariant(values, label);
    if (variant.number !== 10) break;
    let bufferCompression: Uint8Array | undefined;
    let innerValues: Uint8Array | undefined;
    for (const field of readProtoFields(variant.value)) {
      if (field.number === 1) bufferCompression = asBytes(field, `${label} General compression`);
      else if (field.number === 3) innerValues = asBytes(field, `${label} General values`);
    }
    if (bufferCompression === undefined || innerValues === undefined) {
      throw new LanceError('CORRUPT_FILE', `${label} General descriptor is incomplete`);
    }
    generalCompressions.push(parseLanceBufferCompression(bufferCompression, `${label} General`));
    values = innerValues;
    if (depth === 7 && planarEncodingVariant(values, label).number === 10) {
      throw new LanceError('CORRUPT_FILE', `${label} General encoding is too deeply nested`);
    }
  }

  let axisDelta: PlanarZippedCompressionLayout['axisDelta'] = undefined;
  const root = planarEncodingVariant(values, label);
  if (root.number === 16) {
    let axisValues: Uint8Array | undefined;
    let axisLength: bigint | undefined;
    let innerStride: bigint | undefined;
    for (const field of readProtoFields(root.value)) {
      if (field.number === 1) axisValues = asBytes(field, `${label} AxisDelta values`);
      else if (field.number === 2) axisLength = asInteger(field, `${label} AxisDelta axis length`);
      else if (field.number === 3) innerStride = asInteger(field, `${label} AxisDelta inner stride`);
    }
    if (axisValues === undefined || axisLength === undefined || axisLength === 0n ||
      innerStride === undefined || innerStride === 0n ||
      axisLength > BigInt(Number.MAX_SAFE_INTEGER) || innerStride > BigInt(Number.MAX_SAFE_INTEGER)) {
      throw new LanceError('CORRUPT_FILE', `${label} AxisDelta descriptor is incomplete or invalid`);
    }
    const fixedSizeListCompression = parsePlanarValueFixedSizeListCompression(axisValues, label);
    const scalarType = sparsePlanarLeafLogicalType(logicalType);
    const dimensions = fixedSizeListCompression.layers;
    if (dimensions.length === 0 || dimensions.some((layer) => layer.hasValidity) ||
      isVariableWidthType(scalarType) ||
      !['int8', 'uint8', 'int16', 'uint16', 'int32', 'uint32', 'int64', 'uint64'].includes(scalarType)) {
      throw new LanceError('CORRUPT_FILE', `${label} AxisDelta requires a fixed-size integer tensor without child validity`);
    }
    const leaf = planarEncodingVariant(fixedSizeListCompression.values, `${label} AxisDelta leaf`);
    let leafBits: bigint | undefined;
    let hasDataCompression = false;
    if (leaf.number === 1) {
      for (const field of readProtoFields(leaf.value)) {
        if (field.number === 1) leafBits = asInteger(field, `${label} AxisDelta Flat width`);
        else if (field.number === 2) hasDataCompression = true;
      }
    }
    if (leaf.number !== 1 || hasDataCompression ||
      leafBits !== BigInt(primitiveBitWidth(scalarType))) {
      throw new LanceError('CORRUPT_FILE', `${label} AxisDelta leaf must be plain Flat of the integer element width`);
    }
    const elementCount = dimensions.reduce((count, layer) => count * BigInt(layer.dimension), 1n);
    const spanLength = axisLength * innerStride;
    if (elementCount > BigInt(Number.MAX_SAFE_INTEGER) || spanLength > elementCount ||
      elementCount % spanLength !== 0n) {
      throw new LanceError('CORRUPT_FILE', `${label} AxisDelta span does not divide the tensor element count`);
    }
    axisDelta = { axisLength: Number(axisLength), innerStride: Number(innerStride) };
    values = fixedSizeListCompression.values;

    return {
      generalCompressions,
      fixedSizeListLayers: dimensions,
      leafCompression: values,
      axisDelta,
    };
  }

  const fixedSizeListCompression = parsePlanarValueFixedSizeListCompression(values, label);
  if (generalCompressions.length > 0 && fixedSizeListCompression.layers.length > 0 &&
    planarEncodingVariant(fixedSizeListCompression.values, label).number === 20) {
    throw new LanceError('CORRUPT_FILE', 'Planar General cannot wrap a ShiftedBitpacking FixedSizeList value');
  }
  return {
    generalCompressions,
    fixedSizeListLayers: fixedSizeListCompression.layers,
    leafCompression: fixedSizeListCompression.values,
    axisDelta,
  };
}

function planarZippedHasShiftedFixedSizeListLeaf(
  compression: PlanarZippedCompressionLayout,
): boolean {
  return compression.fixedSizeListLayers.length > 0 &&
    planarEncodingVariant(compression.leafCompression, 'Planar Zipped FixedSizeList leaf codec').number === 20;
}

function parsePlanarShiftedBitpackingDescriptor(
  bytes: Uint8Array,
  logicalType: string,
): { readonly widthBits: 16 | 32 | 64; readonly packedBits: number; readonly trailingZeroBits: number } {
  if (isVariableWidthType(logicalType)) {
    throw new LanceError('CORRUPT_FILE', 'Planar ShiftedBitpacking requires a fixed-width leaf type');
  }
  let bits: bigint | undefined;
  let packedBits: bigint | undefined;
  let trailingZeroBits: bigint | undefined;
  for (const field of readProtoFields(bytes)) {
    if (field.number === 1) bits = asInteger(field, 'planar ShiftedBitpacking value width');
    else if (field.number === 2) packedBits = asInteger(field, 'planar ShiftedBitpacking packed width');
    else if (field.number === 3) trailingZeroBits = asInteger(field, 'planar ShiftedBitpacking trailing-zero width');
  }
  const expectedBits = primitiveBitWidth(logicalType);
  if ((expectedBits !== 16 && expectedBits !== 32 && expectedBits !== 64) ||
    bits !== BigInt(expectedBits) || packedBits === undefined || packedBits < 1n ||
    trailingZeroBits === undefined || trailingZeroBits < 1n ||
    trailingZeroBits + packedBits > BigInt(expectedBits)) {
    throw new LanceError('CORRUPT_FILE', 'Planar ShiftedBitpacking descriptor does not match its fixed-width leaf');
  }
  return {
    widthBits: expectedBits,
    packedBits: Number(packedBits),
    trailingZeroBits: Number(trailingZeroBits),
  };
}

function parsePlanarChunkedValuesLayout(
  bytes: Uint8Array,
  logicalType: string,
  structureKind: 'dense' | 'sparse',
): PlanarChunkedValuesLayout {
  let compression: Uint8Array | undefined;
  let levels: Uint8Array | undefined;
  let dictionaryBytes: Uint8Array | undefined;
  let fourth: bigint | undefined;
  let fifth: bigint | undefined;
  let sixth: bigint | undefined;
  for (const field of readProtoFields(bytes)) {
    if (field.number === 1) compression = asBytes(field, 'planar Chunked compression');
    else if (field.number === 2) levels = asBytes(field, 'planar Chunked levels');
    else if (field.number === 3) dictionaryBytes = asBytes(field, 'planar Chunked dictionary');
    else if (field.number === 4) fourth = asInteger(field, 'planar Chunked count');
    else if (field.number === 5) fifth = asInteger(field, 'planar Chunked count');
    else if (field.number === 6) sixth = asInteger(field, 'planar Chunked item count');
  }
  const nestedDictionary = dictionaryBytes !== undefined && readProtoFields(dictionaryBytes)
    .some((field) => field.number === 2 && field.wireType === 0);
  const olderLayout = sixth !== undefined || (dictionaryBytes !== undefined && !nestedDictionary) ||
    (structureKind === 'sparse' && fourth === undefined);
  const numBuffers = olderLayout ? fifth ?? 0n : fourth ?? 0n;
  const numItems = olderLayout ? sixth ?? 0n : fifth ?? 0n;
  if (compression === undefined || numBuffers > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new LanceError('CORRUPT_FILE', 'Planar Chunked descriptor is incomplete');
  }
  let dictionary: PlanarChunkedValuesLayout['dictionary'];
  if (dictionaryBytes !== undefined) {
    let dictionaryCompression: Uint8Array | undefined;
    let dictionaryItemCount: bigint | undefined;
    if (nestedDictionary) {
      for (const field of readProtoFields(dictionaryBytes)) {
        if (field.number === 1) dictionaryCompression = asBytes(field, 'planar Chunked dictionary compression');
        else if (field.number === 2) dictionaryItemCount = asInteger(field, 'planar Chunked dictionary item count');
      }
    } else {
      dictionaryCompression = dictionaryBytes;
      dictionaryItemCount = fourth;
    }
    if (dictionaryCompression === undefined || dictionaryItemCount === undefined || dictionaryItemCount === 0n) {
      throw new LanceError('CORRUPT_FILE', 'Planar Chunked dictionary descriptor is incomplete or empty');
    }
    const pcodecEncoding = findPlanarDictionaryPcodecEncoding(dictionaryCompression);
    let dictionaryFixedSizeListLayers: readonly PlanarValueFixedSizeListLayer[];
    if (pcodecEncoding === undefined) {
      const itemCompression = parsePlanarZippedCompression(
        dictionaryCompression,
        'planar Chunked dictionary compression',
        logicalType,
      );
      dictionaryFixedSizeListLayers = itemCompression.fixedSizeListLayers;
      if (dictionaryFixedSizeListLayers.length === 0 &&
          planarEncodingVariant(itemCompression.leafCompression, 'planar Chunked dictionary leaf').number === 20) {
        throw new LanceError('CORRUPT_FILE', 'Planar ShiftedBitpacking dictionary items require a FixedSizeList value layer');
      }
    } else {
      dictionaryFixedSizeListLayers = parsePlanarPcodecValuesDescriptor(
        pcodecEncoding,
        'planar Chunked dictionary Pcodec',
      ).layers;
    }
    dictionary = {
      compression: dictionaryCompression,
      numItems: dictionaryItemCount,
      fixedSizeListLayers: dictionaryFixedSizeListLayers,
    };
  } else {
    dictionary = undefined;
  }
  if (structureKind === 'sparse' && levels !== undefined) {
    throw new LanceError('CORRUPT_FILE', 'Sparse Planar Chunked values cannot contain dense levels');
  }

  let repetitionEncoding: Uint8Array | undefined;
  let definitionEncoding: Uint8Array | undefined;
  let repetitionIndexEncoding: Uint8Array | undefined;
  let repetitionIndexDepth = 0n;
  if (levels !== undefined) {
    for (const field of readProtoFields(levels)) {
      if (field.number === 1) repetitionEncoding = asBytes(field, 'planar Chunked repetition encoding');
      else if (field.number === 2) definitionEncoding = asBytes(field, 'planar Chunked definition encoding');
      else if (field.number === 3) repetitionIndexDepth = asInteger(field, 'planar Chunked repetition index depth');
      else if (field.number === 4) repetitionIndexEncoding = asBytes(field, 'planar Chunked repetition index encoding');
    }
  }
  if (repetitionIndexDepth > 0xffffn ||
      (repetitionIndexDepth === 0n && repetitionIndexEncoding !== undefined) ||
      (repetitionIndexDepth > 0n && repetitionEncoding === undefined)) {
    throw new LanceError('CORRUPT_FILE', 'Planar Chunked repetition index metadata is inconsistent');
  }

  const valueLogicalType = dictionary === undefined ? logicalType : 'uint32';
  const fixedSizeListCompression = parsePlanarValueFixedSizeListCompression(
    compression,
    'planar Chunked compression',
  );
  let fixedSizeListLayers = fixedSizeListCompression.layers;
  if (dictionary !== undefined && fixedSizeListLayers.length > 0) {
    throw new LanceError('CORRUPT_FILE', 'Planar Chunked dictionary indices cannot use FixedSizeList values');
  }
  if (fixedSizeListLayers.length > 0 && isVariableWidthType(valueLogicalType)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Planar FixedSizeList values require fixed-width child values');
  }
  let fixedSizeListValidityBuffers = fixedSizeListLayers.filter((layer) => layer.hasValidity).length;
  let innerCompression = fixedSizeListCompression.values;
  const chunkCompressions: LanceBufferCompression[] = [];
  for (let depth = 0; depth < 8; depth += 1) {
    const variant = planarEncodingVariant(innerCompression, 'planar Chunked compression');
    if (variant.number !== 10) break;
    let bufferCompression: Uint8Array | undefined;
    let values: Uint8Array | undefined;
    for (const field of readProtoFields(variant.value)) {
      if (field.number === 1) bufferCompression = asBytes(field, 'planar Chunked General compression');
      else if (field.number === 3) values = asBytes(field, 'planar Chunked General values');
    }
    if (bufferCompression === undefined || values === undefined) {
      throw new LanceError('CORRUPT_FILE', 'Planar Chunked General descriptor is incomplete');
    }
    chunkCompressions.push(parseLanceBufferCompression(bufferCompression, 'Planar Chunked General'));
    innerCompression = values;
    if (depth === 7 && planarEncodingVariant(innerCompression, 'planar Chunked compression').number === 10) {
      throw new LanceError('CORRUPT_FILE', 'Planar Chunked General encoding is too deeply nested');
    }
  }

  const valueVariant = planarEncodingVariant(innerCompression, 'planar Chunked value compression');
  let valueKind: PlanarChunkedValuesLayout['valueKind'];
  let offsetEncoding: Uint8Array | undefined;
  let offsetBits: 32 | 64 | undefined;
  let valueBits: number | undefined;
  let packedBits: number | undefined;
  let trailingZeroBits: number | undefined;
  let rleRunLengthBits: 8 | 16 | 32 | undefined;
  let rleValuesCompression: LanceBufferCompression | undefined;
  let rleRunLengthsCompression: LanceBufferCompression | undefined;
  let fsstTable: ReturnType<typeof parseFsstSymbolTable> | undefined;
  let constantValue: LancePrimitiveValue | undefined;
  let expectedBuffers: number;
  if (valueVariant.number === 1) {
    if (isVariableWidthType(valueLogicalType)) {
      throw new LanceError('CORRUPT_FILE', 'Planar Chunked Flat values do not match a variable-width scalar');
    }
    const bits = valueLogicalType === 'bool' ? 1 : primitiveBitWidth(valueLogicalType);
    if (flatCompression(valueVariant.value, bits) !== undefined) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Planar Chunked Flat values cannot use direct buffer compression');
    }
    valueKind = 'flat';
    expectedBuffers = 1;
  } else if (valueVariant.number === 2 || valueVariant.number === 6) {
    let variableEncoding = valueVariant.value;
    if (valueVariant.number === 6) {
      if (!isVariableWidthType(valueLogicalType)) {
        throw new LanceError('CORRUPT_FILE', 'Planar Chunked FSST values do not match a variable-width scalar');
      }
      let symbolTable: Uint8Array | undefined;
      variableEncoding = new Uint8Array(0);
      for (const field of readProtoFields(valueVariant.value)) {
        if (field.number === 1) symbolTable = asBytes(field, 'planar Chunked FSST symbol table');
        else if (field.number === 2) variableEncoding = asBytes(field, 'planar Chunked FSST values');
      }
      if (symbolTable === undefined || variableEncoding.byteLength === 0) {
        throw new LanceError('CORRUPT_FILE', 'Planar Chunked FSST descriptor is incomplete');
      }
      const variable = planarEncodingVariant(variableEncoding, 'planar Chunked FSST values');
      if (variable.number !== 2) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Planar Chunked FSST values must use Variable encoding');
      }
      variableEncoding = variable.value;
      fsstTable = parseFsstSymbolTable(symbolTable);
    } else if (!isVariableWidthType(valueLogicalType)) {
      throw new LanceError('CORRUPT_FILE', 'Planar Chunked Variable values do not match a fixed-width scalar');
    }
    let hasValueCompression = false;
    for (const field of readProtoFields(variableEncoding)) {
      if (field.number === 1) offsetEncoding = asBytes(field, 'planar Chunked Variable offsets');
      else if (field.number === 2) hasValueCompression = true;
    }
    if (offsetEncoding === undefined || hasValueCompression) {
      throw new LanceError('CORRUPT_FILE', 'Planar Chunked Variable descriptor is incomplete or compressed');
    }
    const offsetVariant = planarEncodingVariant(offsetEncoding, 'planar Chunked Variable offset codec');
    offsetBits = variableOffsetBits(valueLogicalType);
    if (offsetVariant.number === 1) {
      if (flatCompression(offsetVariant.value, offsetBits) !== undefined) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Planar Chunked offsets cannot use direct buffer compression');
      }
      expectedBuffers = 1;
    } else {
      expectedBuffers = genericUnsignedBlockBufferCount(offsetEncoding) + 1;
    }
    valueKind = 'variable';
  } else if (valueVariant.number === 9) {
    if (isVariableWidthType(valueLogicalType) || valueLogicalType === 'bool') {
      throw new LanceError('CORRUPT_FILE', 'Planar Chunked ByteStreamSplit does not match this scalar type');
    }
    let bits: bigint | undefined;
    for (const field of readProtoFields(valueVariant.value)) {
      if (field.number !== 1) continue;
      if (field.wireType === 0) {
        bits = asInteger(field, 'planar Chunked ByteStreamSplit width');
      } else {
        const child = planarEncodingVariant(asBytes(field, 'planar Chunked ByteStreamSplit values'),
          'planar Chunked ByteStreamSplit values');
        if (child.number !== 1) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'Planar ByteStreamSplit values must use Flat encoding');
        }
        bits = flatCompression(child.value, primitiveBitWidth(valueLogicalType)) === undefined
          ? BigInt(primitiveBitWidth(valueLogicalType))
          : undefined;
      }
    }
    const expectedBits = primitiveBitWidth(valueLogicalType);
    if (bits !== BigInt(expectedBits) || (bits !== 16n && bits !== 32n && bits !== 64n)) {
      throw new LanceError('CORRUPT_FILE', 'Planar Chunked ByteStreamSplit width does not match its scalar type');
    }
    valueKind = 'byte-stream-split';
    valueBits = expectedBits;
    expectedBuffers = 1;
  } else if (valueVariant.number === 5) {
    if (isVariableWidthType(valueLogicalType)) {
      throw new LanceError('CORRUPT_FILE', 'Planar Chunked InlineBitpacking does not match a variable-width scalar');
    }
    let bits: bigint | undefined;
    let hasBufferCompression = false;
    for (const field of readProtoFields(valueVariant.value)) {
      if (field.number === 1) bits = asInteger(field, 'planar Chunked InlineBitpacking width');
      else if (field.number === 2) hasBufferCompression = true;
    }
    const expectedBits = primitiveBitWidth(valueLogicalType);
    if (bits !== BigInt(expectedBits) || ![8, 16, 32, 64, 128].includes(expectedBits) || hasBufferCompression) {
      throw new LanceError('CORRUPT_FILE', 'Planar Chunked InlineBitpacking descriptor is invalid for its scalar type');
    }
    valueKind = 'inline-bitpacked';
    valueBits = expectedBits;
    expectedBuffers = 1;
  } else if (valueVariant.number === 4) {
    if (isVariableWidthType(valueLogicalType)) {
      throw new LanceError('CORRUPT_FILE', 'Planar Chunked OutOfLineBitpacking does not match a variable-width scalar');
    }
    const { bits, packedBits: packed, hasBufferCompression } = planarBitpackingWidths(
      valueVariant.value, 'Planar Chunked OutOfLineBitpacking',
    );
    const expectedBits = primitiveBitWidth(valueLogicalType);
    if (bits !== BigInt(expectedBits) || hasBufferCompression || packed === undefined || packed > bits ||
      ![8, 16, 32, 64, 128].includes(expectedBits)) {
      throw new LanceError('CORRUPT_FILE', 'Planar Chunked OutOfLineBitpacking descriptor is invalid for its scalar type');
    }
    valueKind = 'out-of-line-bitpacked';
    valueBits = expectedBits;
    packedBits = Number(packed);
    expectedBuffers = 1;
  } else if (valueVariant.number === 17) {
    const expectedBits = valueLogicalType === 'float' ? 32 : valueLogicalType === 'double' ? 64 : undefined;
    let bits: bigint | undefined;
    for (const field of readProtoFields(valueVariant.value)) {
      if (field.number === 1) bits = asInteger(field, 'planar ALP width');
    }
    if (expectedBits === undefined || bits !== BigInt(expectedBits)) {
      throw new LanceError('CORRUPT_FILE', 'Planar ALP width does not match an f32 or f64 scalar');
    }
    valueKind = 'alp';
    valueBits = expectedBits;
    expectedBuffers = 4;
  } else if (valueVariant.number === 18) {
    const expectedBits = valueLogicalType === 'halffloat' ? 16
      : valueLogicalType === 'float' ? 32
        : valueLogicalType === 'double' ? 64
          : undefined;
    let valuesEncoding: Uint8Array | undefined;
    for (const field of readProtoFields(valueVariant.value)) {
      if (field.number === 1) valuesEncoding = asBytes(field, 'planar Pcodec values');
    }
    if (expectedBits === undefined || valuesEncoding === undefined) {
      throw new LanceError('CORRUPT_FILE', 'Planar Pcodec requires a float16, float32, or float64 value descriptor');
    }
    const pcodecValues = parsePlanarValueFixedSizeListCompression(valuesEncoding, 'planar Pcodec values');
    if (pcodecValues.layers.some((layer) => layer.hasValidity)) {
      throw new LanceError('CORRUPT_FILE', 'Planar Pcodec FixedSizeList values cannot contain child validity');
    }
    const leaf = planarEncodingVariant(pcodecValues.values, 'planar Pcodec Flat leaf');
    if (leaf.number !== 1) {
      throw new LanceError('CORRUPT_FILE', 'Planar Pcodec values must end in a Flat leaf');
    }
    let bits: bigint | undefined;
    let hasBufferCompression = false;
    for (const field of readProtoFields(leaf.value)) {
      if (field.number === 1) bits = asInteger(field, 'planar Pcodec Flat width');
      else if (field.number === 2) hasBufferCompression = true;
    }
    if (bits !== BigInt(expectedBits) || hasBufferCompression) {
      throw new LanceError('CORRUPT_FILE', 'Planar Pcodec Flat leaf does not match its float field');
    }
    fixedSizeListLayers = pcodecValues.layers;
    fixedSizeListValidityBuffers = 0;
    valueKind = 'pcodec';
    valueBits = expectedBits;
    expectedBuffers = 1;
  } else if (valueVariant.number === 19) {
    if (!isLegacyIntegerType(valueLogicalType) || fixedSizeListLayers.length > 0 || dictionary !== undefined) {
      throw new LanceError('CORRUPT_FILE', 'Planar IntegerBitpacking requires a top-level integer or temporal scalar');
    }
    let bits: bigint | undefined;
    for (const field of readProtoFields(valueVariant.value)) {
      if (field.number === 1) bits = asInteger(field, 'planar IntegerBitpacking width');
    }
    const expectedBits = primitiveBitWidth(valueLogicalType);
    if (bits !== BigInt(expectedBits) || ![8, 16, 32, 64].includes(expectedBits)) {
      throw new LanceError('CORRUPT_FILE', 'Planar IntegerBitpacking width does not match its integer or temporal scalar');
    }
    valueKind = 'integer-bitpacked';
    valueBits = expectedBits;
    expectedBuffers = 1;
  } else if (valueVariant.number === 20) {
    if (fixedSizeListLayers.length === 0) {
      throw new LanceError('CORRUPT_FILE', 'Planar ShiftedBitpacking requires a FixedSizeList value layer');
    }
    const shifted = parsePlanarShiftedBitpackingDescriptor(valueVariant.value, logicalType);
    valueKind = 'shifted-bitpacked';
    valueBits = shifted.widthBits;
    packedBits = shifted.packedBits;
    trailingZeroBits = shifted.trailingZeroBits;
    expectedBuffers = 1;
  } else if (valueVariant.number === 8) {
    if (isVariableWidthType(valueLogicalType) || valueLogicalType === 'bool') {
      throw new LanceError('CORRUPT_FILE', 'Planar Chunked RLE does not match this scalar type');
    }
    const expectedBits = primitiveBitWidth(valueLogicalType);
    const decimalType = parseLanceDecimalType(valueLogicalType);
    if (![8, 16, 32, 64].includes(expectedBits) &&
        decimalType?.bitWidth !== 128 && decimalType?.bitWidth !== 256) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Planar Chunked RLE supports 8/16/32/64-bit scalars and Decimal128/256');
    }
    let valuesEncoding: Uint8Array | undefined;
    let runLengthsEncoding: Uint8Array | undefined;
    for (const field of readProtoFields(valueVariant.value)) {
      if (field.number === 1) valuesEncoding = asBytes(field, 'planar Chunked RLE values');
      else if (field.number === 2) runLengthsEncoding = asBytes(field, 'planar Chunked RLE run lengths');
    }
    if (valuesEncoding === undefined || runLengthsEncoding === undefined) {
      throw new LanceError('CORRUPT_FILE', 'Planar Chunked RLE descriptor is incomplete');
    }
    const parseRleChild = (encoding: Uint8Array, label: string) => {
      const root = planarEncodingVariant(encoding, label);
      let flatEncoding = root.value;
      let bufferCompression: LanceBufferCompression | undefined;
      if (root.number === 10) {
        let compression: Uint8Array | undefined;
        let values: Uint8Array | undefined;
        for (const field of readProtoFields(root.value)) {
          if (field.number === 1) compression = asBytes(field, `${label} General compression`);
          else if (field.number === 3) values = asBytes(field, `${label} General values`);
        }
        if (compression === undefined || values === undefined) {
          throw new LanceError('CORRUPT_FILE', `${label} General descriptor is incomplete`);
        }
        bufferCompression = parseLanceBufferCompression(compression, `${label} General`);
        flatEncoding = values;
      } else if (root.number !== 1) {
        throw new LanceError('UNSUPPORTED_FEATURE', `${label} must use Flat or General(Flat) encoding`);
      }
      const flat = root.number === 1
        ? root
        : planarEncodingVariant(flatEncoding, `${label} Flat values`);
      if (flat.number !== 1) {
        throw new LanceError('UNSUPPORTED_FEATURE', `${label} General values must use Flat encoding`);
      }
      let bits: bigint | undefined;
      let hasBufferCompression = false;
      for (const field of readProtoFields(flat.value)) {
        if (field.number === 1) bits = asInteger(field, `${label} Flat width`);
        else if (field.number === 2) hasBufferCompression = true;
      }
      if (bits === undefined || bits === 0n || bits > BigInt(Number.MAX_SAFE_INTEGER)) {
        throw new LanceError('CORRUPT_FILE', `${label} Flat width is invalid`);
      }
      if (hasBufferCompression) {
        throw new LanceError('UNSUPPORTED_FEATURE', `${label} Flat values cannot use direct buffer compression`);
      }
      return { bits: Number(bits), bufferCompression };
    };
    const valuesChild = parseRleChild(valuesEncoding, 'planar Chunked RLE values');
    const runLengthsChild = parseRleChild(runLengthsEncoding, 'planar Chunked RLE run lengths');
    if (valuesChild.bits !== expectedBits) {
      throw new LanceError('CORRUPT_FILE', 'Planar Chunked RLE value width does not match its scalar type');
    }
    if (runLengthsChild.bits !== 8 && runLengthsChild.bits !== 16 && runLengthsChild.bits !== 32) {
      throw new LanceError('CORRUPT_FILE', 'Planar Chunked RLE run-length width must be 8, 16, or 32 bits');
    }
    valueKind = 'rle';
    valueBits = expectedBits;
    rleRunLengthBits = runLengthsChild.bits as 8 | 16 | 32;
    rleValuesCompression = valuesChild.bufferCompression;
    rleRunLengthsCompression = runLengthsChild.bufferCompression;
    expectedBuffers = 2;
  } else if (valueVariant.number === 3) {
    if (isVariableWidthType(valueLogicalType)) {
      throw new LanceError('CORRUPT_FILE', 'Planar Chunked Constant values must use fixed-width scalars');
    }
    let scalar: Uint8Array | undefined;
    for (const field of readProtoFields(valueVariant.value)) {
      if (field.number === 1) scalar = asBytes(field, 'planar Chunked Constant scalar');
    }
    if (scalar === undefined) {
      valueKind = 'null-constant';
    } else {
      valueKind = 'constant';
      constantValue = decodePlanarScalar(scalar, valueLogicalType);
    }
    expectedBuffers = 0;
  } else {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Planar Chunked scalar values use an unsupported compression codec');
  }
  if (chunkCompressions.length > 0 && expectedBuffers === 0) {
    throw new LanceError('CORRUPT_FILE', 'Planar Chunked General cannot wrap a zero-buffer value codec');
  }
  if (valueKind === 'integer-bitpacked' && chunkCompressions.length > 0) {
    throw new LanceError('CORRUPT_FILE', 'Planar IntegerBitpacking must be the direct Chunked value codec');
  }
  if (valueKind === 'shifted-bitpacked' && chunkCompressions.length > 0) {
    throw new LanceError('CORRUPT_FILE', 'Planar ShiftedBitpacking cannot use a General wrapper');
  }
  if (dictionary !== undefined && (valueKind === 'integer-bitpacked' || valueKind === 'shifted-bitpacked' ||
    valueKind === 'alp' || valueKind === 'pcodec')) {
    throw new LanceError('CORRUPT_FILE', 'Planar Chunked dictionary indices use an invalid value codec');
  }
  expectedBuffers += fixedSizeListValidityBuffers;
  if (numBuffers !== BigInt(expectedBuffers)) {
    throw new LanceError('CORRUPT_FILE', 'Planar Chunked buffer count does not match its value codec');
  }
  return {
    compression,
    dictionary,
    chunkCompressions,
    valueCompression: innerCompression,
    valueKind,
    repetitionEncoding,
    definitionEncoding,
    repetitionIndexEncoding,
    repetitionIndexDepth,
    numBuffers: Number(numBuffers),
    numItems,
    offsetEncoding,
    offsetBits,
    valueBits,
    packedBits,
    trailingZeroBits,
    rleRunLengthBits,
    rleValuesCompression,
    rleRunLengthsCompression,
    fsstTable,
    fixedSizeListLayers,
    fixedSizeListValidityBuffers,
    constantValue,
  };
}

function parsePlanarIndexedValuesLayout(
  bytes: Uint8Array,
  logicalType: string,
): PlanarIndexedValuesLayout {
  if (!isVariableWidthType(logicalType)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Planar Indexed values require a string or binary leaf');
  }
  let indicesEncoding: Uint8Array | undefined;
  let itemsBytes: Uint8Array | undefined;
  for (const field of readProtoFields(bytes)) {
    if (field.number === 1) indicesEncoding = asBytes(field, 'planar Indexed indices encoding');
    else if (field.number === 2) itemsBytes = asBytes(field, 'planar Indexed items');
  }
  if (indicesEncoding === undefined || itemsBytes === undefined) {
    throw new LanceError('CORRUPT_FILE', 'Planar Indexed descriptor is incomplete');
  }

  let itemsCompression: Uint8Array | undefined;
  let levelsPresent = false;
  let bitsPerValue: bigint | undefined;
  let bitsPerOffset: bigint | undefined;
  let itemCount: bigint | undefined;
  let visibleItemCount: bigint | undefined;
  for (const field of readProtoFields(itemsBytes)) {
    if (field.number === 1) itemsCompression = asBytes(field, 'planar Indexed item compression');
    else if (field.number === 2) levelsPresent = true;
    else if (field.number === 3) bitsPerValue = asInteger(field, 'planar Indexed item value width');
    else if (field.number === 4) bitsPerOffset = asInteger(field, 'planar Indexed item offset width');
    else if (field.number === 5) itemCount = asInteger(field, 'planar Indexed item count');
    else if (field.number === 6) visibleItemCount = asInteger(field, 'planar Indexed visible item count');
  }
  const expectedOffsetBits = variableOffsetBits(logicalType);
  if (itemsCompression === undefined || levelsPresent || bitsPerValue !== undefined ||
    bitsPerOffset !== BigInt(expectedOffsetBits) || itemCount === undefined || itemCount === 0n ||
    visibleItemCount !== itemCount) {
    throw new LanceError('CORRUPT_FILE', 'Planar Indexed items must be variable-width zipped values without levels');
  }
  validatePlanarVariableScalarEncoding(itemsCompression, logicalType);
  return {
    indicesEncoding,
    itemsCompression,
    itemCount,
    bitsPerOffset: expectedOffsetBits,
  };
}

function assertPlanarPrimitiveLayers(layers: readonly LanceRepDefLayer[]): void {
  if (layers.length === 0 || (layers[0] !== 1 && layers[0] !== 3) ||
      layers.some((layer) => ![1, 2, 3, 4, 5, 6].includes(layer))) {
    throw new LanceError('CORRUPT_FILE', 'Planar dense primitive layers are empty or invalid');
  }
}

function decodePlanarScalar(bytes: Uint8Array, logicalType: string): LancePrimitiveValue {
  if (bytes.byteLength !== primitiveByteWidth(logicalType)) {
    throw new LanceError('CORRUPT_FILE', 'Planar scalar width does not match the primitive field type');
  }
  return logicalType === 'bool' ? bytes[0] !== 0 : decodeScalar(bytes, 0, logicalType);
}

function decodePlanarPerValueConstantScalar(
  compression: Uint8Array,
  logicalType: string,
  numItems: bigint,
): LancePrimitiveValue {
  const variant = planarEncodingVariant(compression, 'planar per-value Constant encoding');
  if (variant.number !== 3) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Planar zero-width scalar values must use Constant encoding');
  }
  let scalar: Uint8Array | undefined;
  for (const field of readProtoFields(variant.value)) {
    if (field.number === 1) scalar = asBytes(field, 'planar per-value Constant scalar');
  }
  if (scalar === undefined) {
    throw new LanceError('CORRUPT_FILE', 'Planar per-value Constant has no scalar value');
  }
  if (!isVariableWidthType(logicalType)) return decodePlanarScalar(scalar, logicalType);

  const totalLength = numItems * BigInt(scalar.byteLength);
  const maxOffset = variableOffsetBits(logicalType) === 32
    ? 0x7fff_ffffn
    : 0x7fff_ffff_ffff_ffffn;
  if (totalLength > maxOffset) {
    throw new LanceError('CORRUPT_FILE', 'Planar per-value Constant exceeds the Arrow offset limit');
  }
  if (logicalType === 'binary' || logicalType === 'large_binary' || logicalType === 'json') return scalar.slice();
  try {
    return new TextDecoder('utf-8', { fatal: true, ignoreBOM: true }).decode(scalar);
  } catch (error) {
    throw new LanceError('CORRUPT_FILE', 'Planar per-value Constant string contains invalid UTF-8', { cause: error });
  }
}

async function decodePlanarVariableItems(
  reader: LanceFileReader,
  logicalType: string,
  compression: Uint8Array,
  bitsPerOffset: 32 | 64,
  numItems: bigint,
  valueBuffers: readonly Uint8Array[],
): Promise<readonly LancePrimitiveValue[]> {
  if (numItems > BigInt(Number.MAX_SAFE_INTEGER - 1)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Planar variable item count is too large for this runtime');
  }
  if (bitsPerOffset !== variableOffsetBits(logicalType) || valueBuffers.length !== 2) {
    throw new LanceError('CORRUPT_FILE', 'Planar variable items need a matching byte width, data buffer, and offset index');
  }
  validatePlanarVariableScalarEncoding(compression, logicalType);
  const payload = valueBuffers[0]!;
  const offsets = decodeFullZipOffsets(valueBuffers[1]!, numItems, payload.byteLength);
  const prefixBytes = bitsPerOffset / 8;
  const field: LancePackedStructField = { name: 'value', logicalType, nullable: false };
  const descriptor: VariablePackedStructFieldEncoding = {
    kind: 'variable',
    bits: bitsPerOffset,
    valueEncoding: compression,
  };
  const view = new DataView(payload.buffer, payload.byteOffset, payload.byteLength);
  const values: LancePrimitiveValue[] = [];
  let totalValueBytes = 0n;
  for (let index = 0; index < Number(numItems); index += 1) {
    const start = Number(offsets[index]!);
    const end = Number(offsets[index + 1]!);
    if (end - start < prefixBytes) {
      throw new LanceError('CORRUPT_FILE', 'Planar variable frame is shorter than its length prefix');
    }
    const valueLength = bitsPerOffset === 32
      ? BigInt(view.getUint32(start, true))
      : view.getBigUint64(start, true);
    const valueStart = start + prefixBytes;
    if (valueLength > BigInt(Number.MAX_SAFE_INTEGER) ||
      valueLength !== BigInt(end - valueStart)) {
      throw new LanceError('CORRUPT_FILE', 'Planar variable frame length does not match its byte index');
    }
    const value = await decodeVariablePackedField(
      reader,
      field,
      descriptor,
      payload.subarray(valueStart, end),
    ) as LancePrimitiveValue;
    totalValueBytes += BigInt(typeof value === 'string'
      ? new TextEncoder().encode(value).byteLength
      : (value as Uint8Array).byteLength);
    if (totalValueBytes > (bitsPerOffset === 32 ? 0x7fff_ffffn : 0x7fff_ffff_ffff_ffffn)) {
      throw new LanceError('CORRUPT_FILE', 'Planar variable items exceed the Arrow offset limit');
    }
    values.push(value);
  }
  return values;
}

interface DecodedPlanarChunkedScalarValues {
  readonly values: readonly (LancePrimitiveValue | LanceFixedSizeListValue)[];
  readonly repetitions: readonly number[] | undefined;
  readonly definitions: readonly number[] | undefined;
}

function decodePlanarFastLanesBlock(
  bytes: Uint8Array,
  widthBits: 8 | 16 | 32 | 64,
  packedBits: number,
): readonly bigint[] {
  if (bytes.byteLength !== packedBits * 128) {
    throw new LanceError('CORRUPT_FILE', 'Planar FastLanes block length does not match its packed width');
  }
  if (packedBits === 0) return Array.from({ length: 1024 }, () => 0n);
  const lanes = 1024 / widthBits;
  const wordBytes = widthBits / 8;
  const order = [0, 4, 2, 6, 1, 5, 3, 7] as const;
  const mask = (1n << BigInt(packedBits)) - 1n;
  const values = new Array<bigint>(1024);
  for (let row = 0; row < widthBits; row += 1) {
    for (let lane = 0; lane < lanes; lane += 1) {
      const index = order[Math.floor(row / 8)]! * 16 + (row % 8) * 128 + lane;
      const bitOffset = row * packedBits;
      const wordIndex = Math.floor(bitOffset / widthBits);
      const offsetInWord = bitOffset % widthBits;
      const wordOffset = (wordIndex * lanes + lane) * wordBytes;
      let value = littleEndianInteger(bytes, wordOffset, wordBytes) >> BigInt(offsetInWord);
      if (offsetInWord + packedBits > widthBits) {
        const nextWordOffset = ((wordIndex + 1) * lanes + lane) * wordBytes;
        value |= littleEndianInteger(bytes, nextWordOffset, wordBytes) << BigInt(widthBits - offsetInWord);
      }
      values[index] = value & mask;
    }
  }
  return values;
}

function decodePlanarPackedBlock128(bytes: Uint8Array, packedBits: number): readonly bigint[] {
  if (bytes.byteLength !== packedBits * 128) {
    throw new LanceError('CORRUPT_FILE', 'Planar 128-bit FastLanes block length does not match its packed width');
  }
  if (packedBits === 0) return Array.from({ length: 1024 }, () => 0n);
  if (packedBits === 128) {
    return Array.from({ length: 1024 }, (_, index) => littleEndianInteger(bytes, index * 16, 16));
  }
  if (packedBits <= 64) {
    const wordWidth: 32 | 64 = packedBits <= 32 ? 32 : 64;
    return decodePlanarFastLanesBlock(bytes, wordWidth, packedBits);
  }
  const lowBytes = 1024 * 8;
  const highBits = packedBits - 64;
  const lows = Array.from(
    { length: 1024 },
    (_, index) => littleEndianInteger(bytes, index * 8, 8),
  );
  const highs = decodePlanarFastLanesBlock(bytes.subarray(lowBytes), 64, highBits);
  return lows.map((low, index) => low | (highs[index]! << 64n));
}

function writePlanarLittleEndianWord(
  bytes: Uint8Array,
  offset: number,
  widthBytes: number,
  value: bigint,
): void {
  for (let index = 0; index < widthBytes; index += 1) {
    bytes[offset + index] = Number((value >> BigInt(index * 8)) & 0xffn);
  }
}

function decodePlanarDenseBitpackedValues(
  bytes: Uint8Array,
  valueCount: number,
  packedBits: number,
): readonly bigint[] {
  if (!Number.isInteger(valueCount) || valueCount < 0 || !Number.isInteger(packedBits) ||
    packedBits < 0 || packedBits > 64) {
    throw new LanceError('CORRUPT_FILE', 'Planar dense bitpacking dimensions are invalid');
  }
  const bitCount = BigInt(valueCount) * BigInt(packedBits);
  const expectedBytes = Number((bitCount + 7n) / 8n);
  if (!Number.isSafeInteger(expectedBytes) || bytes.byteLength !== expectedBytes) {
    throw new LanceError('CORRUPT_FILE', 'Planar dense bitpacked buffer length does not match its values');
  }
  const values = new Array<bigint>(valueCount);
  for (let index = 0; index < valueCount; index += 1) {
    let value = 0n;
    const bitOffset = index * packedBits;
    for (let bit = 0; bit < packedBits; bit += 1) {
      const sourceBit = bitOffset + bit;
      if ((bytes[Math.floor(sourceBit / 8)]! & (1 << (sourceBit % 8))) !== 0) {
        value |= 1n << BigInt(bit);
      }
    }
    values[index] = value;
  }
  const usedBitsInFinalByte = Number(bitCount % 8n);
  if (usedBitsInFinalByte !== 0 && bytes.byteLength > 0) {
    const unusedMask = (0xff << usedBitsInFinalByte) & 0xff;
    if ((bytes[bytes.byteLength - 1]! & unusedMask) !== 0) {
      throw new LanceError('CORRUPT_FILE', 'Planar dense bitpacked buffer has nonzero padding bits');
    }
  }
  return values;
}

function decodePlanarShiftedBitpacked(
  bytes: Uint8Array,
  itemCount: number,
  widthBits: 16 | 32 | 64,
  packedBits: number,
  trailingZeroBits: number,
): Uint8Array {
  if (!Number.isInteger(itemCount) || itemCount < 0 || !Number.isInteger(packedBits) || packedBits < 1 ||
    !Number.isInteger(trailingZeroBits) || trailingZeroBits < 1 || packedBits + trailingZeroBits > widthBits) {
    throw new LanceError('CORRUPT_FILE', 'Planar ShiftedBitpacking dimensions are invalid');
  }
  const widthBytes = widthBits / 8;
  const fullBlockCount = Math.floor(itemCount / 1024);
  const tailCount = itemCount % 1024;
  const packedBlockBytes = packedBits * 128;
  const fullBytes = fullBlockCount * packedBlockBytes;
  const tailBytes = Math.ceil(tailCount * packedBits / 8);
  const expectedBytes = fullBytes + tailBytes;
  const outputByteLength = itemCount * widthBytes;
  if (!Number.isSafeInteger(expectedBytes) || !Number.isSafeInteger(outputByteLength) || bytes.byteLength !== expectedBytes) {
    throw new LanceError('CORRUPT_FILE', 'Planar ShiftedBitpacking payload length does not match its leaf count');
  }
  const outputBytes = new Uint8Array(outputByteLength);
  const wordMask = (1n << BigInt(widthBits)) - 1n;
  let sourceOffset = 0;
  for (let block = 0; block < fullBlockCount; block += 1) {
    const residuals = decodePlanarFastLanesBlock(
      bytes.subarray(sourceOffset, sourceOffset + packedBlockBytes),
      widthBits,
      packedBits,
    );
    for (let index = 0; index < 1024; index += 1) {
      writePlanarLittleEndianWord(
        outputBytes,
        (block * 1024 + index) * widthBytes,
        widthBytes,
        (residuals[index]! << BigInt(trailingZeroBits)) & wordMask,
      );
    }
    sourceOffset += packedBlockBytes;
  }
  if (tailCount > 0) {
    const residuals = decodePlanarDenseBitpackedValues(
      bytes.subarray(sourceOffset),
      tailCount,
      packedBits,
    );
    for (let index = 0; index < tailCount; index += 1) {
      writePlanarLittleEndianWord(
        outputBytes,
        (fullBlockCount * 1024 + index) * widthBytes,
        widthBytes,
        (residuals[index]! << BigInt(trailingZeroBits)) & wordMask,
      );
    }
  }
  return outputBytes;
}

function decodePlanarIntegerBitpackingChunk(
  bytes: Uint8Array,
  itemCount: number,
  logicalType: string,
  widthBits: 8 | 16 | 32 | 64,
): readonly LancePrimitiveValue[] {
  if (!Number.isInteger(itemCount) || itemCount < 1 || itemCount > 1024) {
    throw new LanceError('CORRUPT_FILE', 'Planar IntegerBitpacking chunk count must be between 1 and 1024');
  }
  const widthBytes = widthBits / 8;
  if (bytes.byteLength < widthBytes) {
    throw new LanceError('CORRUPT_FILE', 'Planar IntegerBitpacking control word is truncated');
  }
  const control = littleEndianInteger(bytes, 0, widthBytes);
  const mode = Number(control & 3n);
  const packedBitsValue = control >> 2n;
  if (mode > 1 || packedBitsValue > BigInt(widthBits)) {
    throw new LanceError('CORRUPT_FILE', 'Planar IntegerBitpacking control word has an invalid mode or packed width');
  }
  if (mode === 1 && itemCount < 2) {
    throw new LanceError('CORRUPT_FILE', 'Planar IntegerBitpacking delta mode requires at least two values');
  }
  const packedBits = Number(packedBitsValue);
  const referenceWords = mode === 0 ? 1 : 2;
  const payloadOffset = widthBytes * (1 + referenceWords);
  const residualCount = itemCount === 1024 ? 1024 : itemCount - (mode === 1 ? 1 : 0);
  const payloadBitCount = BigInt(residualCount) * BigInt(packedBits);
  const payloadByteCount = Number((payloadBitCount + 7n) / 8n);
  const expectedLength = payloadOffset + payloadByteCount;
  if (!Number.isSafeInteger(expectedLength) || expectedLength > 8186 || bytes.byteLength !== expectedLength) {
    throw new LanceError('CORRUPT_FILE', 'Planar IntegerBitpacking value buffer length does not match its chunk');
  }

  let residuals: readonly bigint[];
  const payload = bytes.subarray(payloadOffset);
  if (itemCount === 1024) {
    residuals = decodePlanarFastLanesBlock(payload, widthBits, packedBits);
  } else {
    residuals = decodePlanarDenseBitpackedValues(payload, residualCount, packedBits);
  }

  if (mode === 1 && itemCount === 1024 && residuals[1023] !== 0n) {
    throw new LanceError('CORRUPT_FILE', 'Planar IntegerBitpacking delta chunk has a nonzero final residual');
  }
  const base = littleEndianInteger(bytes, widthBytes, widthBytes);
  const delta = mode === 1 ? littleEndianInteger(bytes, widthBytes * 2, widthBytes) : 0n;
  const wordMask = (1n << BigInt(widthBits)) - 1n;
  const outputBytes = new Uint8Array(itemCount * widthBytes);
  if (mode === 0) {
    for (let index = 0; index < itemCount; index += 1) {
      writePlanarLittleEndianWord(
        outputBytes,
        index * widthBytes,
        widthBytes,
        (base + residuals[index]!) & wordMask,
      );
    }
  } else {
    let previous = base;
    writePlanarLittleEndianWord(outputBytes, 0, widthBytes, previous);
    for (let index = 1; index < itemCount; index += 1) {
      previous = (previous + delta + residuals[index - 1]!) & wordMask;
      writePlanarLittleEndianWord(outputBytes, index * widthBytes, widthBytes, previous);
    }
  }
  return Array.from({ length: itemCount }, (_, index) =>
    decodeScalar(outputBytes, index * widthBytes, logicalType));
}

async function decodePlanarChunkedVariableBytes(
  reader: LanceFileReader,
  layout: PlanarChunkedValuesLayout,
  chunkItems: bigint,
  valueBuffers: readonly Uint8Array[],
): Promise<readonly Uint8Array[]> {
  if (layout.offsetEncoding === undefined || layout.offsetBits === undefined) {
    throw new LanceError('CORRUPT_FILE', 'Planar Chunked Variable offsets are incomplete');
  }
  if (planarEncodingVariant(layout.offsetEncoding, 'planar Chunked Variable offset codec').number === 1) {
    return decodeVariableValues(valueBuffers[0]!, chunkItems, 'binary', layout.offsetBits) as readonly Uint8Array[];
  }

  const offsetsBlock = await decodeLanceGenericUnsignedBlock(
    reader,
    layout.offsetEncoding,
    chunkItems + 1n,
    layout.offsetBits,
    valueBuffers,
  );
  if (offsetsBlock.values.length !== Number(chunkItems + 1n)) {
    throw new LanceError('CORRUPT_FILE', 'Planar Chunked offset count does not match its item count');
  }
  if (offsetsBlock.buffersConsumed > 1 || valueBuffers.length !== offsetsBlock.buffersConsumed + 1) {
    throw new LanceError('CORRUPT_FILE', 'Planar Chunked offset codec consumed an invalid buffer count');
  }
  const valueBytes = valueBuffers[offsetsBlock.buffersConsumed]!;
  const maxOffset = layout.offsetBits === 32 ? 0x7fff_ffffn : 0x7fff_ffff_ffff_ffffn;
  const offsets: number[] = [];
  let previous = 0n;
  for (let index = 0; index < offsetsBlock.values.length; index += 1) {
    const offset = offsetsBlock.values[index]!;
    if ((index === 0 && offset !== 0n) || offset < previous || offset > maxOffset ||
      offset > BigInt(Number.MAX_SAFE_INTEGER)) {
      throw new LanceError('CORRUPT_FILE', 'Planar Chunked offsets must start at zero and increase within the Arrow offset range');
    }
    offsets.push(Number(offset));
    previous = offset;
  }
  if (previous !== BigInt(valueBytes.byteLength)) {
    throw new LanceError('CORRUPT_FILE', 'Planar Chunked final offset does not match its value buffer');
  }
  return Array.from(
    { length: Number(chunkItems) },
    (_, index) => valueBytes.subarray(offsets[index]!, offsets[index + 1]!).slice(),
  );
}

function decodePlanarChunkedInlineBitpacked(
  bytes: Uint8Array,
  itemCount: number,
  widthBits: 8 | 16 | 32 | 64 | 128,
): Uint8Array {
  const widthBytes = widthBits / 8;
  const output = new Uint8Array(itemCount * widthBytes);
  let cursor = 0;
  for (let start = 0; start < itemCount; start += 1024) {
    if (cursor + widthBytes > bytes.byteLength) {
      throw new LanceError('CORRUPT_FILE', 'Planar InlineBitpacking segment header is truncated');
    }
    const packedBitsValue = littleEndianInteger(bytes, cursor, widthBytes);
    cursor += widthBytes;
    if (packedBitsValue > BigInt(widthBits)) {
      throw new LanceError('CORRUPT_FILE', 'Planar InlineBitpacking width exceeds the scalar width');
    }
    const packedBits = Number(packedBitsValue);
    const packedBytes = packedBits * 128;
    if (cursor + packedBytes > bytes.byteLength) {
      throw new LanceError('CORRUPT_FILE', 'Planar InlineBitpacking payload is truncated');
    }
    const segment = widthBits === 128
      ? decodePlanarPackedBlock128(bytes.subarray(cursor, cursor + packedBytes), packedBits)
      : decodePlanarFastLanesBlock(
        bytes.subarray(cursor, cursor + packedBytes),
        widthBits,
        packedBits,
      );
    const segmentCount = Math.min(1024, itemCount - start);
    for (let index = 0; index < segmentCount; index += 1) {
      writePlanarLittleEndianWord(output, (start + index) * widthBytes, widthBytes, segment[index]!);
    }
    cursor += packedBytes;
  }
  if (cursor !== bytes.byteLength) {
    throw new LanceError('CORRUPT_FILE', 'Planar InlineBitpacking buffer has trailing bytes');
  }
  return output;
}

function decodePlanarChunkedOutOfLineBitpacked(
  bytes: Uint8Array,
  itemCount: number,
  widthBits: 8 | 16 | 32 | 64 | 128,
  packedBits: number,
): Uint8Array {
  const widthBytes = widthBits / 8;
  const fullBlockCount = Math.floor(itemCount / 1024);
  const tailCount = itemCount % 1024;
  const packedBlockBytes = packedBits * 128;
  const fullBytes = fullBlockCount * packedBlockBytes;
  const rawTailBytes = tailCount * widthBytes;
  const packedTailBytes = tailCount === 0 ? 0 : packedBlockBytes;
  if (!Number.isSafeInteger(fullBytes + rawTailBytes) || !Number.isSafeInteger(fullBytes + packedTailBytes)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Planar OutOfLineBitpacking payload is too large for this runtime');
  }
  let tailIsRaw = true;
  if (tailCount > 0) {
    if (fullBytes + rawTailBytes === bytes.byteLength) tailIsRaw = true;
    else if (fullBytes + packedTailBytes === bytes.byteLength) tailIsRaw = false;
    else throw new LanceError('CORRUPT_FILE', 'Planar OutOfLineBitpacking length does not match its item count');
  } else if (fullBytes !== bytes.byteLength) {
    throw new LanceError('CORRUPT_FILE', 'Planar OutOfLineBitpacking length does not match its item count');
  }
  const output = new Uint8Array(itemCount * widthBytes);
  let cursor = 0;
  for (let block = 0; block < fullBlockCount; block += 1) {
    const packed = bytes.subarray(cursor, cursor + packedBlockBytes);
    const values = widthBits === 128
      ? decodePlanarPackedBlock128(packed, packedBits)
      : decodePlanarFastLanesBlock(packed, widthBits, packedBits);
    for (let index = 0; index < 1024; index += 1) {
      writePlanarLittleEndianWord(output, (block * 1024 + index) * widthBytes, widthBytes, values[index]!);
    }
    cursor += packedBlockBytes;
  }
  if (tailCount > 0) {
    if (tailIsRaw) {
      output.set(bytes.subarray(cursor, cursor + rawTailBytes), fullBlockCount * 1024 * widthBytes);
      cursor += rawTailBytes;
    } else {
      const packed = bytes.subarray(cursor, cursor + packedBlockBytes);
      const values = widthBits === 128
        ? decodePlanarPackedBlock128(packed, packedBits)
        : decodePlanarFastLanesBlock(packed, widthBits, packedBits);
      for (let index = 0; index < tailCount; index += 1) {
        writePlanarLittleEndianWord(
          output,
          (fullBlockCount * 1024 + index) * widthBytes,
          widthBytes,
          values[index]!,
        );
      }
      cursor += packedBlockBytes;
    }
  }
  if (cursor !== bytes.byteLength) {
    throw new LanceError('CORRUPT_FILE', 'Planar OutOfLineBitpacking buffer has trailing bytes');
  }
  return output;
}

function decodePlanarAlpPackedValues(
  bytes: Uint8Array,
  valueCount: number,
  valueBits: 32 | 64,
  packedBits: number,
): readonly bigint[] {
  if (!Number.isSafeInteger(valueCount) || valueCount < 0 ||
    !Number.isInteger(packedBits) || packedBits < 0 || packedBits > valueBits) {
    throw new LanceError('CORRUPT_FILE', 'Planar ALP packed-stream dimensions are invalid');
  }
  if (valueCount === 0) return [];

  const wordBytes = valueBits / 8;
  const fullBlockCount = Math.floor(valueCount / 1024);
  const tailCount = valueCount % 1024;
  const packedBlockBytes = packedBits * 128;
  const fullBytes = fullBlockCount * packedBlockBytes;
  const rawTailBytes = tailCount * wordBytes;
  const packedTailBytes = tailCount === 0 ? 0 : packedBlockBytes;
  if (!Number.isSafeInteger(fullBytes + rawTailBytes) ||
    !Number.isSafeInteger(fullBytes + packedTailBytes)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Planar ALP packed stream is too large for this runtime');
  }

  let tailIsRaw = true;
  if (tailCount > 0) {
    if (fullBytes + rawTailBytes === bytes.byteLength) {
      tailIsRaw = true;
    } else if (fullBytes + packedTailBytes === bytes.byteLength) {
      tailIsRaw = false;
    } else {
      throw new LanceError('CORRUPT_FILE', 'Planar ALP packed stream length does not match its values');
    }
  } else if (fullBytes !== bytes.byteLength) {
    throw new LanceError('CORRUPT_FILE', 'Planar ALP packed stream length does not match its values');
  }

  const values: bigint[] = [];
  let cursor = 0;
  for (let blockIndex = 0; blockIndex < fullBlockCount; blockIndex += 1) {
    const block = decodePlanarFastLanesBlock(
      bytes.subarray(cursor, cursor + packedBlockBytes),
      valueBits,
      packedBits,
    );
    values.push(...block);
    cursor += packedBlockBytes;
  }
  if (tailCount > 0) {
    if (tailIsRaw) {
      const maxValue = packedBits === 0 ? 0n : (1n << BigInt(packedBits)) - 1n;
      for (let index = 0; index < tailCount; index += 1) {
        const value = littleEndianInteger(bytes, cursor + index * wordBytes, wordBytes);
        if (value > maxValue) {
          throw new LanceError('CORRUPT_FILE', 'Planar ALP raw tail value exceeds its packed width');
        }
        values.push(value);
      }
      cursor += rawTailBytes;
    } else {
      const block = decodePlanarFastLanesBlock(
        bytes.subarray(cursor, cursor + packedBlockBytes),
        valueBits,
        packedBits,
      );
      for (let index = 0; index < tailCount; index += 1) values.push(block[index]!);
      cursor += packedBlockBytes;
    }
  }
  if (cursor !== bytes.byteLength || values.length !== valueCount) {
    throw new LanceError('CORRUPT_FILE', 'Planar ALP packed stream contains trailing values');
  }
  return values;
}

const PLANAR_ALP_F32_POWERS = [
  1, 10, 100, 1_000, 10_000, 100_000, 1_000_000, 10_000_000, 100_000_000, 1_000_000_000,
  10_000_000_000,
] as const;
const PLANAR_ALP_F32_INVERSE_POWERS = [
  1, 0.1, 0.01, 0.001, 0.0001, 0.00001, 0.000001, 0.0000001, 0.00000001, 0.000000001,
  0.0000000001,
] as const;
const PLANAR_ALP_F64_POWERS = [
  1, 10, 100, 1_000, 10_000, 100_000, 1_000_000, 10_000_000, 100_000_000, 1_000_000_000,
  10_000_000_000, 100_000_000_000, 1_000_000_000_000, 10_000_000_000_000,
  100_000_000_000_000, 1_000_000_000_000_000, 10_000_000_000_000_000,
  100_000_000_000_000_000, 1_000_000_000_000_000_000,
] as const;
const PLANAR_ALP_F64_INVERSE_POWERS = [
  1, 0.1, 0.01, 0.001, 0.0001, 0.00001, 0.000001, 0.0000001, 0.00000001, 0.000000001,
  0.0000000001, 0.00000000001, 0.000000000001, 0.0000000000001, 0.00000000000001,
  0.000000000000001, 0.0000000000000001, 0.00000000000000001, 0.000000000000000001,
] as const;

function decodePlanarAlpChunk(
  valueBuffers: readonly Uint8Array[],
  valueCount: number,
  logicalType: string,
  valueBits: 32 | 64,
): readonly LancePrimitiveValue[] {
  if (valueCount === 0) return [];
  if (valueBuffers.length !== 4 ||
    (valueBits === 32 && logicalType !== 'float') ||
    (valueBits === 64 && logicalType !== 'double')) {
    throw new LanceError('CORRUPT_FILE', 'Planar ALP buffers do not match an f32 or f64 chunk');
  }
  const [packed, header, sideBuffer, finalBuffer] = valueBuffers as [
    Uint8Array,
    Uint8Array,
    Uint8Array,
    Uint8Array,
  ];
  const valueBytes = valueBits / 8;
  const outputByteLength = valueCount * valueBytes;
  if (!Number.isSafeInteger(outputByteLength)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Planar ALP output is too large for this runtime');
  }
  const output = new Uint8Array(outputByteLength);
  const outputView = new DataView(output.buffer, output.byteOffset, output.byteLength);

  if (header[0] === 0x04) {
    if (valueBits !== 64 || header.byteLength !== 8) {
      throw new LanceError('CORRUPT_FILE', 'Planar ALP-RD requires an f64 chunk and an 8-byte header');
    }
    const rightBits = header[1]!;
    const indexBits = header[2]!;
    const headerView = new DataView(header.buffer, header.byteOffset, header.byteLength);
    const declaredDictionaryCount = headerView.getUint32(4, true);
    if (rightBits === 0 || rightBits > 63 || indexBits > 31 || declaredDictionaryCount === 0) {
      throw new LanceError('CORRUPT_FILE', 'Planar ALP-RD header fields are invalid');
    }
    const dictionaryByteLength = declaredDictionaryCount * 8;
    if (!Number.isSafeInteger(dictionaryByteLength) || sideBuffer.byteLength !== dictionaryByteLength) {
      throw new LanceError('CORRUPT_FILE', 'Planar ALP-RD dictionary length does not match its header');
    }
    if (indexBits > 0 &&
      BigInt(declaredDictionaryCount - 1) >= (1n << BigInt(indexBits))) {
      throw new LanceError('CORRUPT_FILE', 'Planar ALP-RD index width cannot address its dictionary');
    }
    const dictionary = new Array<bigint>(declaredDictionaryCount);
    const dictionaryView = new DataView(sideBuffer.buffer, sideBuffer.byteOffset, sideBuffer.byteLength);
    const rightMask = (1n << BigInt(rightBits)) - 1n;
    let previousHigh: bigint | undefined;
    for (let index = 0; index < declaredDictionaryCount; index += 1) {
      const high = dictionaryView.getBigUint64(index * 8, true);
      if ((high & rightMask) !== 0n || (previousHigh !== undefined && high <= previousHigh)) {
        throw new LanceError('CORRUPT_FILE', 'Planar ALP-RD dictionary entries must be ordered high parts');
      }
      dictionary[index] = high;
      previousHigh = high;
    }
    const rightParts = decodePlanarAlpPackedValues(packed, valueCount, 64, rightBits);
    const indices = indexBits === 0
      ? undefined
      : decodePlanarAlpPackedValues(finalBuffer, valueCount, 64, indexBits);
    for (let index = 0; index < valueCount; index += 1) {
      const dictionaryIndex = indices === undefined ? 0 : Number(indices[index]!);
      if (dictionaryIndex >= declaredDictionaryCount) {
        throw new LanceError('CORRUPT_FILE', 'Planar ALP-RD dictionary index is out of range');
      }
      outputView.setBigUint64(
        index * valueBytes,
        dictionary[dictionaryIndex]! | rightParts[index]!,
        true,
      );
    }
    return Array.from({ length: valueCount }, (_, index) =>
      decodeScalar(output, index * valueBytes, logicalType));
  }

  const delta = ((header[0] ?? 0) & 0x01) !== 0;
  const divide = ((header[0] ?? 0) & 0x02) !== 0;
  const exponentE = header[1];
  const exponentF = header[2];
  const packedBits = header[3];
  const expectedHeaderLength = 4 + valueBytes * (delta ? 2 : 1);
  const maxExponent = valueBits === 32 ? 10 : 18;
  const maxPackedBits = valueBits - 1;
  if (header.byteLength !== expectedHeaderLength || exponentE === undefined || exponentF === undefined ||
    packedBits === undefined || exponentE > maxExponent || exponentF > maxExponent ||
    (!divide && exponentF >= exponentE) || packedBits > maxPackedBits) {
    throw new LanceError('CORRUPT_FILE', 'Planar ALP decimal header is invalid');
  }

  const headerView = new DataView(header.buffer, header.byteOffset, header.byteLength);
  const readSignedBase = (offset: number): bigint => valueBits === 32
    ? BigInt(headerView.getInt32(offset, true))
    : headerView.getBigInt64(offset, true);
  const base = readSignedBase(4);
  const deltaBase = delta ? readSignedBase(4 + valueBytes) : 0n;
  const offsetCount = valueCount - (delta ? 1 : 0);
  const offsets = decodePlanarAlpPackedValues(packed, offsetCount, valueBits, packedBits);
  const powers = valueBits === 32 ? PLANAR_ALP_F32_POWERS : PLANAR_ALP_F64_POWERS;
  const inversePowers = valueBits === 32 ? PLANAR_ALP_F32_INVERSE_POWERS : PLANAR_ALP_F64_INVERSE_POWERS;
  const factorE = valueBits === 32 ? Math.fround(powers[exponentE]!) : powers[exponentE]!;
  const factorF = valueBits === 32 ? Math.fround(powers[exponentF]!) : powers[exponentF]!;
  const inverseE = valueBits === 32 ? Math.fround(inversePowers[exponentE]!) : inversePowers[exponentE]!;
  const restoreFloat = (encoded: bigint): number => {
    const signed = BigInt.asIntN(valueBits, encoded);
    let value = Number(signed);
    if (valueBits === 32) value = Math.fround(value);
    if (divide) {
      return valueBits === 32 ? Math.fround(value / factorE) : value / factorE;
    }
    const scaled = valueBits === 32 ? Math.fround(value * factorF) : value * factorF;
    return valueBits === 32 ? Math.fround(scaled * inverseE) : scaled * inverseE;
  };

  if (delta) {
    let current = base;
    for (let index = 0; index < valueCount; index += 1) {
      outputView[valueBits === 32 ? 'setFloat32' : 'setFloat64'](
        index * valueBytes,
        restoreFloat(current),
        true,
      );
      if (index < offsets.length) {
        current = BigInt.asIntN(valueBits, current + deltaBase + offsets[index]!);
      }
    }
  } else {
    for (let index = 0; index < valueCount; index += 1) {
      const encoded = BigInt.asIntN(valueBits, base + offsets[index]!);
      outputView[valueBits === 32 ? 'setFloat32' : 'setFloat64'](
        index * valueBytes,
        restoreFloat(encoded),
        true,
      );
    }
  }

  if (sideBuffer.byteLength % 2 !== 0) {
    throw new LanceError('CORRUPT_FILE', 'Planar ALP exception positions must use 16-bit values');
  }
  const exceptionCount = sideBuffer.byteLength / 2;
  const expectedExceptionBytes = exceptionCount * valueBytes;
  if (!Number.isSafeInteger(expectedExceptionBytes) || finalBuffer.byteLength !== expectedExceptionBytes) {
    throw new LanceError('CORRUPT_FILE', 'Planar ALP exception values do not match their positions');
  }
  const positionsView = new DataView(sideBuffer.buffer, sideBuffer.byteOffset, sideBuffer.byteLength);
  for (let index = 0; index < exceptionCount; index += 1) {
    const position = positionsView.getUint16(index * 2, true);
    if (position >= valueCount) {
      throw new LanceError('CORRUPT_FILE', 'Planar ALP exception position is outside its chunk');
    }
    output.set(finalBuffer.subarray(index * valueBytes, (index + 1) * valueBytes), position * valueBytes);
  }
  return Array.from({ length: valueCount }, (_, index) =>
    decodeScalar(output, index * valueBytes, logicalType));
}

async function decodePlanarChunkedScalarChunk(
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
    ? new TextDecoder('utf-8', { fatal: true, ignoreBOM: true })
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

function decodePlanarByteStreamSplitValues(
  bytes: Uint8Array,
  itemCount: number,
  logicalType: string,
): readonly LancePrimitiveValue[] {
  if (!Number.isSafeInteger(itemCount) || itemCount < 0 || isVariableWidthType(logicalType) ||
    logicalType === 'bool' || logicalType === 'null') {
    throw new LanceError('CORRUPT_FILE', 'ByteStreamSplit does not match the scalar type or item count');
  }
  const widthBits = primitiveBitWidth(logicalType);
  if (widthBits !== 16 && widthBits !== 32 && widthBits !== 64) {
    throw new LanceError('CORRUPT_FILE', 'ByteStreamSplit requires a 16-, 32-, or 64-bit scalar');
  }
  const widthBytes = widthBits / 8;
  const expectedLength = itemCount * widthBytes;
  if (!Number.isSafeInteger(expectedLength) || bytes.byteLength !== expectedLength) {
    throw new LanceError('CORRUPT_FILE', 'ByteStreamSplit buffer length does not match its item count');
  }
  const valueMajor = new Uint8Array(expectedLength);
  for (let byte = 0; byte < widthBytes; byte += 1) {
    for (let index = 0; index < itemCount; index += 1) {
      valueMajor[index * widthBytes + byte] = bytes[byte * itemCount + index]!;
    }
  }
  return Array.from({ length: itemCount }, (_, index) =>
    decodeScalar(valueMajor, index * widthBytes, logicalType));
}

function decodePlanarFixedSizeListValidity(
  bytes: Uint8Array,
  itemCount: number,
  label: string,
): readonly boolean[] {
  const expectedByteLength = Math.ceil(itemCount / 8);
  if (!Number.isSafeInteger(expectedByteLength) || bytes.byteLength !== expectedByteLength) {
    throw new LanceError('CORRUPT_FILE', `${label} validity length does not match its child domain`);
  }
  return Array.from({ length: itemCount }, (_, index) =>
    (bytes[Math.floor(index / 8)]! & (1 << (index % 8))) !== 0);
}

function assemblePlanarFixedSizeListValues(
  leafValues: readonly LancePrimitiveValue[],
  rowCount: number,
  layers: readonly PlanarValueFixedSizeListLayer[],
  validityByLayer: readonly (readonly boolean[] | undefined)[],
): readonly (LancePrimitiveValue | LanceFixedSizeListValue)[] {
  if (layers.length === 0) return leafValues;
  if (validityByLayer.length !== layers.length) {
    throw new LanceError('INTERNAL_ERROR', 'Planar FixedSizeList validity layers do not match their descriptors');
  }
  let values: Array<LancePrimitiveValue | LanceFixedSizeListValue> = [...leafValues];
  for (let layerIndex = layers.length - 1; layerIndex >= 0; layerIndex -= 1) {
    const layer = layers[layerIndex]!;
    const validity = validityByLayer[layerIndex];
    if (validity !== undefined) {
      if (validity.length !== values.length) {
        throw new LanceError('CORRUPT_FILE', 'Planar FixedSizeList child validity does not match its domain');
      }
      values = values.map((value, index) => validity[index] ? value : null);
    }
    if (values.length % layer.dimension !== 0) {
      throw new LanceError('CORRUPT_FILE', 'Planar FixedSizeList item count does not match its dimension');
    }
    const parentCount = values.length / layer.dimension;
    const parents: LanceFixedSizeListValue[] = new Array(parentCount);
    for (let parent = 0; parent < parentCount; parent += 1) {
      const start = parent * layer.dimension;
      parents[parent] = values.slice(start, start + layer.dimension);
    }
    values = parents;
  }
  if (values.length !== rowCount) {
    throw new LanceError('CORRUPT_FILE', 'Planar FixedSizeList values do not cover their row domain');
  }
  return values;
}

function decodePlanarFixedSizeListRleFrame(
  frame: Uint8Array,
  descriptor: Uint8Array,
  logicalType: string,
  itemCount: number,
): LancePrimitiveValue[] {
  if (frame.byteLength < 8 || logicalType === 'bool') {
    throw new LanceError('CORRUPT_FILE', 'Planar Zipped FixedSizeList RLE frame is truncated or mismatched');
  }
  let valuesEncoding: Uint8Array | undefined;
  let runLengthsEncoding: Uint8Array | undefined;
  for (const field of readProtoFields(descriptor)) {
    if (field.number === 1) valuesEncoding = asBytes(field, 'Planar Zipped FixedSizeList RLE values');
    else if (field.number === 2) runLengthsEncoding = asBytes(field, 'Planar Zipped FixedSizeList RLE run lengths');
  }
  if (valuesEncoding === undefined || runLengthsEncoding === undefined) {
    throw new LanceError('CORRUPT_FILE', 'Planar Zipped FixedSizeList RLE descriptor is incomplete');
  }

  const parseFlatWidth = (encoding: Uint8Array, label: string): number => {
    const variant = planarEncodingVariant(encoding, label);
    if (variant.number !== 1) {
      throw new LanceError('UNSUPPORTED_FEATURE', `${label} must use Flat encoding`);
    }
    let bits: bigint | undefined;
    let hasBufferCompression = false;
    for (const field of readProtoFields(variant.value)) {
      if (field.number === 1) bits = asInteger(field, `${label} width`);
      else if (field.number === 2) hasBufferCompression = true;
    }
    if (bits === undefined || bits === 0n || bits > 256n || hasBufferCompression) {
      throw new LanceError('CORRUPT_FILE', `${label} Flat descriptor is invalid`);
    }
    return Number(bits);
  };
  const valuesBits = parseFlatWidth(valuesEncoding, 'Planar Zipped FixedSizeList RLE values');
  const runLengthBits = parseFlatWidth(runLengthsEncoding, 'Planar Zipped FixedSizeList RLE run lengths');
  const expectedBits = primitiveBitWidth(logicalType);
  if (valuesBits !== expectedBits || ![8, 16, 32].includes(runLengthBits)) {
    throw new LanceError('CORRUPT_FILE', 'Planar Zipped FixedSizeList RLE widths do not match the leaf type');
  }

  const valuesLength = new DataView(frame.buffer, frame.byteOffset, frame.byteLength).getBigUint64(0, true);
  if (valuesLength > BigInt(frame.byteLength - 8) || valuesLength > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new LanceError('CORRUPT_FILE', 'Planar Zipped FixedSizeList RLE values exceed their frame');
  }
  const valuesStart = 8;
  const valuesEnd = valuesStart + Number(valuesLength);
  const valuesBytes = frame.subarray(valuesStart, valuesEnd);
  const runLengthsBytes = frame.subarray(valuesEnd);
  const valueWidth = valuesBits / 8;
  const runLengthWidth = runLengthBits / 8;
  if (valuesBytes.byteLength === 0 || valuesBytes.byteLength % valueWidth !== 0) {
    throw new LanceError('CORRUPT_FILE', 'Planar Zipped FixedSizeList RLE values are misaligned');
  }
  const runCount = valuesBytes.byteLength / valueWidth;
  if (runCount < 1 || runCount > itemCount || runLengthsBytes.byteLength !== runCount * runLengthWidth) {
    throw new LanceError('CORRUPT_FILE', 'Planar Zipped FixedSizeList RLE run counts do not match the frame');
  }

  const lengths = new DataView(
    runLengthsBytes.buffer,
    runLengthsBytes.byteOffset,
    runLengthsBytes.byteLength,
  );
  const values = new Array<LancePrimitiveValue>(itemCount);
  let outputOffset = 0;
  for (let run = 0; run < runCount; run += 1) {
    const lengthOffset = run * runLengthWidth;
    const runLength = runLengthBits === 8
      ? lengths.getUint8(lengthOffset)
      : runLengthBits === 16
        ? lengths.getUint16(lengthOffset, true)
        : lengths.getUint32(lengthOffset, true);
    if (runLength === 0 || runLength > itemCount - outputOffset) {
      throw new LanceError('CORRUPT_FILE', 'Planar Zipped FixedSizeList RLE runs do not cover the row');
    }
    const value = decodeScalar(valuesBytes, run * valueWidth, logicalType);
    values.fill(value, outputOffset, outputOffset + runLength);
    outputOffset += runLength;
  }
  if (outputOffset !== itemCount) {
    throw new LanceError('CORRUPT_FILE', 'Planar Zipped FixedSizeList RLE runs do not cover the row');
  }
  return values;
}

function decodePlanarFixedSizeListZippedRow(
  frame: Uint8Array,
  logicalType: string,
  layers: readonly PlanarValueFixedSizeListLayer[],
  leafCompression: Uint8Array,
  allowInlineBitpacking = false,
): LanceFixedSizeListValue {
  let itemCount = 1n;
  let validityOffset = 0;
  const validityByLayer: Array<readonly boolean[] | undefined> = [];
  for (const layer of layers) {
    itemCount *= BigInt(layer.dimension);
    if (itemCount > BigInt(Number.MAX_SAFE_INTEGER)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Planar Zipped FixedSizeList row is too large for this runtime');
    }
    if (!layer.hasValidity) {
      validityByLayer.push(undefined);
      continue;
    }
    const childCount = safePlanarSparseDomainSize(itemCount, 'Zipped FixedSizeList child');
    const bitmapBytes = Math.ceil(childCount / 8);
    const end = validityOffset + bitmapBytes;
    if (!Number.isSafeInteger(end) || end > frame.byteLength) {
      throw new LanceError('CORRUPT_FILE', 'Planar Zipped FixedSizeList child validity is truncated');
    }
    validityByLayer.push(decodePlanarFixedSizeListValidity(
      frame.subarray(validityOffset, end),
      childCount,
      'Planar Zipped FixedSizeList',
    ));
    validityOffset = end;
  }

  const leafBytes = frame.subarray(validityOffset);
  const leafCount = safePlanarSparseDomainSize(itemCount, 'Zipped FixedSizeList leaf');
  const variant = planarEncodingVariant(leafCompression, 'planar Zipped FixedSizeList leaf codec');
  let scalarValues: LancePrimitiveValue[];
  if (variant.number === 1) {
    let bits: bigint | undefined;
    let hasDataCompression = false;
    for (const field of readProtoFields(variant.value)) {
      if (field.number === 1) bits = asInteger(field, 'planar Zipped FixedSizeList Flat width');
      else if (field.number === 2) hasDataCompression = true;
    }
    const expandedBoolean = allowInlineBitpacking && logicalType === 'bool' && bits === 8n;
    const expectedBits = expandedBoolean ? 8 : logicalType === 'bool' ? 1 : primitiveBitWidth(logicalType);
    const expectedBytes = logicalType === 'bool' && !expandedBoolean
      ? Math.ceil(leafCount / 8)
      : leafCount * primitiveByteWidth(logicalType);
    if (bits !== BigInt(expectedBits) || hasDataCompression || !Number.isSafeInteger(expectedBytes) ||
      leafBytes.byteLength !== expectedBytes) {
      throw new LanceError('CORRUPT_FILE', 'Planar Zipped FixedSizeList Flat values do not match their shape');
    }
    scalarValues = logicalType === 'bool' && !expandedBoolean
      ? Array.from({ length: leafCount }, (_, index) =>
        (leafBytes[Math.floor(index / 8)]! & (1 << (index % 8))) !== 0)
      : Array.from({ length: leafCount }, (_, index) =>
        decodeScalar(leafBytes, index * primitiveByteWidth(logicalType), logicalType));
  } else if (variant.number === 3) {
    if (leafBytes.byteLength !== 0) {
      throw new LanceError('CORRUPT_FILE', 'Planar Zipped FixedSizeList Constant values must not contain leaf bytes');
    }
    const scalar = decodePlanarConstantScalar(
      variant.value,
      logicalType,
      'Planar Zipped FixedSizeList',
    );
    scalarValues = Array.from({ length: leafCount }, () => scalar);
  } else if (variant.number === 4) {
    const { bits, packedBits, hasBufferCompression } = planarBitpackingWidths(
      variant.value, 'Planar Zipped FixedSizeList bitpacking',
    );
    const expectedBits = primitiveBitWidth(logicalType);
    if (bits !== BigInt(expectedBits) || hasBufferCompression || packedBits === undefined || packedBits > bits ||
      ![8, 16, 32, 64, 128].includes(expectedBits)) {
      throw new LanceError('CORRUPT_FILE', 'Planar Zipped FixedSizeList bitpacking descriptor is invalid');
    }
    const decoded = decodePlanarChunkedOutOfLineBitpacked(
      leafBytes,
      leafCount,
      expectedBits as 8 | 16 | 32 | 64 | 128,
      Number(packedBits),
    );
    const valueWidth = expectedBits / 8;
    scalarValues = Array.from({ length: leafCount }, (_, index) =>
      decodeScalar(decoded, index * valueWidth, logicalType));
  } else if (variant.number === 5) {
    if (!allowInlineBitpacking) {
      throw new LanceError('CORRUPT_FILE', 'Planar Zipped FixedSizeList InlineBitpacking requires a General frame or dictionary item');
    }
    let bits: bigint | undefined;
    let hasBufferCompression = false;
    for (const field of readProtoFields(variant.value)) {
      if (field.number === 1) bits = asInteger(field, 'planar Zipped FixedSizeList InlineBitpacking width');
      else if (field.number === 2) hasBufferCompression = true;
    }
    const expectedBits = primitiveBitWidth(logicalType);
    if (bits !== BigInt(expectedBits) || hasBufferCompression ||
      ![8, 16, 32, 64, 128].includes(expectedBits)) {
      throw new LanceError('CORRUPT_FILE', 'Planar Zipped FixedSizeList InlineBitpacking descriptor is invalid');
    }
    const decoded = decodePlanarChunkedInlineBitpacked(
      leafBytes,
      leafCount,
      expectedBits as 8 | 16 | 32 | 64 | 128,
    );
    const valueWidth = expectedBits / 8;
    scalarValues = Array.from({ length: leafCount }, (_, index) =>
      decodeScalar(decoded, index * valueWidth, logicalType));
  } else if (variant.number === 8) {
    scalarValues = decodePlanarFixedSizeListRleFrame(
      leafBytes,
      variant.value,
      logicalType,
      leafCount,
    );
  } else if (variant.number === 9) {
    const bits = planarByteStreamSplitWidth(variant.value, 'Planar Zipped FixedSizeList ByteStreamSplit');
    const expectedBits = primitiveBitWidth(logicalType);
    if (bits !== BigInt(expectedBits) || ![16, 32, 64].includes(expectedBits)) {
      throw new LanceError('CORRUPT_FILE', 'Planar Zipped FixedSizeList ByteStreamSplit descriptor is invalid');
    }
    scalarValues = [...decodePlanarByteStreamSplitValues(leafBytes, leafCount, logicalType)];
  } else if (variant.number === 20) {
    if (layers.length === 0) {
      throw new LanceError('CORRUPT_FILE', 'Planar Zipped ShiftedBitpacking requires a FixedSizeList value layer');
    }
    const shifted = parsePlanarShiftedBitpackingDescriptor(variant.value, logicalType);
    const decoded = decodePlanarShiftedBitpacked(
      leafBytes,
      leafCount,
      shifted.widthBits,
      shifted.packedBits,
      shifted.trailingZeroBits,
    );
    const valueWidth = shifted.widthBits / 8;
    scalarValues = Array.from({ length: leafCount }, (_, index) =>
      decodeScalar(decoded, index * valueWidth, logicalType));
  } else {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Planar Zipped FixedSizeList leaf codec is not supported');
  }

  const values = assemblePlanarFixedSizeListValues(scalarValues, 1, layers, validityByLayer);
  const value = values[0];
  if (value === undefined || value === null || !Array.isArray(value)) {
    throw new LanceError('CORRUPT_FILE', 'Planar Zipped FixedSizeList row did not decode as a list');
  }
  return value as LanceFixedSizeListValue;
}

function decodePlanarAxisDeltaZippedRow(
  frame: Uint8Array,
  logicalType: string,
  compression: PlanarZippedCompressionLayout,
): LanceFixedSizeListValue {
  const axisDelta = compression.axisDelta;
  if (axisDelta === undefined || compression.fixedSizeListLayers.length === 0) {
    throw new LanceError('INTERNAL_ERROR', 'Planar AxisDelta decoder needs its tensor descriptor');
  }
  const widthBytes = primitiveByteWidth(logicalType);
  const elementCount = compression.fixedSizeListLayers.reduce((count, layer) => count * layer.dimension, 1);
  const spanLength = axisDelta.axisLength * axisDelta.innerStride;
  const expectedBytes = elementCount * widthBytes;
  if (!Number.isSafeInteger(elementCount) || !Number.isSafeInteger(spanLength) ||
    !Number.isSafeInteger(expectedBytes) || frame.byteLength !== expectedBytes ||
    spanLength > elementCount || elementCount % spanLength !== 0) {
    throw new LanceError('CORRUPT_FILE', 'Planar AxisDelta frame length does not match its tensor shape');
  }

  const valueBits = widthBytes * 8;
  const valueMask = (1n << BigInt(valueBits)) - 1n;
  const words = new Array<bigint>(elementCount);
  for (let spanStart = 0; spanStart < elementCount; spanStart += spanLength) {
    const firstPredicted = spanStart + axisDelta.innerStride;
    for (let index = spanStart; index < firstPredicted; index += 1) {
      words[index] = littleEndianInteger(frame, index * widthBytes, widthBytes);
    }
    for (let index = firstPredicted; index < spanStart + spanLength; index += 1) {
      const delta = littleEndianInteger(frame, index * widthBytes, widthBytes);
      words[index] = (words[index - axisDelta.innerStride]! + delta) & valueMask;
    }
  }

  const decoded = new Uint8Array(expectedBytes);
  for (let index = 0; index < elementCount; index += 1) {
    let value = words[index]!;
    for (let byte = 0; byte < widthBytes; byte += 1) {
      decoded[index * widthBytes + byte] = Number(value & 0xffn);
      value >>= 8n;
    }
  }
  const scalarValues = Array.from({ length: elementCount }, (_, index) =>
    decodeScalar(decoded, index * widthBytes, logicalType));
  const values = assemblePlanarFixedSizeListValues(
    scalarValues,
    1,
    compression.fixedSizeListLayers,
    compression.fixedSizeListLayers.map(() => undefined),
  );
  const value = values[0];
  if (value === undefined || value === null || !Array.isArray(value)) {
    throw new LanceError('CORRUPT_FILE', 'Planar AxisDelta tensor did not decode as a FixedSizeList value');
  }
  return value as LanceFixedSizeListValue;
}

function decodePlanarZippedFixedRow(
  frame: Uint8Array,
  logicalType: string,
  compression: PlanarZippedCompressionLayout,
  allowInlineBitpacking = false,
): LanceFixedSizeListValue {
  if (compression.axisDelta !== undefined) {
    return decodePlanarAxisDeltaZippedRow(frame, logicalType, compression);
  }
  return decodePlanarFixedSizeListZippedRow(
    frame,
    logicalType,
    compression.fixedSizeListLayers,
    compression.leafCompression,
    allowInlineBitpacking,
  );
}

async function decodePlanarGeneralZippedFrame(
  reader: LanceFileReader,
  frame: Uint8Array,
  logicalType: string,
  compression: PlanarZippedCompressionLayout,
): Promise<LancePrimitiveValue | LanceFixedSizeListValue> {
  let decoded = frame;
  for (const scheme of compression.generalCompressions) {
    decoded = await reader.decompressBuffer(scheme, decoded);
  }
  if (compression.fixedSizeListLayers.length > 0) {
    return decodePlanarZippedFixedRow(decoded, logicalType, compression, true);
  }
  if (isVariableWidthType(logicalType)) {
    const itemByteLength = planarRangeVariableByteLength(compression.leafCompression, logicalType);
    if (decoded.byteLength !== itemByteLength) {
      throw new LanceError('CORRUPT_FILE', 'Planar General Zipped Range frame does not match its fixed width');
    }
    return decodePlanarFixedLengthVariableScalar(decoded, logicalType);
  }

  const variant = planarEncodingVariant(compression.leafCompression, 'planar General Zipped scalar leaf');
  if (variant.number !== 1) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Planar General Zipped scalar values must wrap Flat encoding');
  }
  let bits: bigint | undefined;
  let hasDataCompression = false;
  for (const field of readProtoFields(variant.value)) {
    if (field.number === 1) bits = asInteger(field, 'planar General Zipped Flat width');
    else if (field.number === 2) hasDataCompression = true;
  }
  const expectedBits = logicalType === 'bool' ? 8 : primitiveBitWidth(logicalType);
  const expectedBytes = primitiveByteWidth(logicalType);
  if (bits !== BigInt(expectedBits) || hasDataCompression || decoded.byteLength !== expectedBytes) {
    throw new LanceError('CORRUPT_FILE', 'Planar General Zipped Flat frame does not match its scalar type');
  }
  return logicalType === 'bool' ? decoded[0] !== 0 : decodeScalar(decoded, 0, logicalType);
}

async function decodePlanarGeneralZippedItems(
  reader: LanceFileReader,
  logicalType: string,
  compression: PlanarZippedCompressionLayout,
  bitsPerOffset: 32 | 64,
  numItems: bigint,
  valueBuffers: readonly Uint8Array[],
): Promise<readonly (LancePrimitiveValue | LanceFixedSizeListValue)[]> {
  if (bitsPerOffset !== 32 && bitsPerOffset !== 64) {
    throw new LanceError('CORRUPT_FILE', 'Planar General Zipped offset width must be 32 or 64 bits');
  }
  if (numItems > BigInt(Number.MAX_SAFE_INTEGER) || valueBuffers.length !== 2) {
    throw new LanceError('CORRUPT_FILE', 'Planar General Zipped values need data and row-offset buffers');
  }
  const payload = valueBuffers[0]!;
  const offsets = decodeFullZipOffsets(valueBuffers[1]!, numItems, payload.byteLength);
  const prefixBytes = bitsPerOffset / 8;
  const view = new DataView(payload.buffer, payload.byteOffset, payload.byteLength);
  const values: Array<LancePrimitiveValue | LanceFixedSizeListValue> = [];
  let totalVariableBytes = 0n;
  for (let index = 0; index < Number(numItems); index += 1) {
    const start = Number(offsets[index]!);
    const end = Number(offsets[index + 1]!);
    if (end - start < prefixBytes) {
      throw new LanceError('CORRUPT_FILE', 'Planar General Zipped frame is shorter than its length prefix');
    }
    const frameLength = bitsPerOffset === 32
      ? BigInt(view.getUint32(start, true))
      : view.getBigUint64(start, true);
    const frameStart = start + prefixBytes;
    if (frameLength > BigInt(Number.MAX_SAFE_INTEGER) || frameLength !== BigInt(end - frameStart)) {
      throw new LanceError('CORRUPT_FILE', 'Planar General Zipped frame length does not match its row offset');
    }
    const value = await decodePlanarGeneralZippedFrame(
      reader,
      payload.subarray(frameStart, end),
      logicalType,
      compression,
    );
    if (isVariableWidthType(logicalType)) {
      totalVariableBytes += BigInt(typeof value === 'string'
        ? new TextEncoder().encode(value).byteLength
        : (value as Uint8Array).byteLength);
      const maxOffset = bitsPerOffset === 32 ? 0x7fff_ffffn : 0x7fff_ffff_ffff_ffffn;
      if (totalVariableBytes > maxOffset) {
        throw new LanceError('CORRUPT_FILE', 'Planar General Zipped values exceed the Arrow offset limit');
      }
    }
    values.push(value);
  }
  return values;
}

async function decodePlanarChunkedScalarValues(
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

function clonePlanarDictionaryItem(
  value: LancePrimitiveValue | LanceFixedSizeListValue,
): LancePrimitiveValue | LanceFixedSizeListValue {
  if (value instanceof Uint8Array) return value.slice();
  if (!Array.isArray(value)) return value;
  return value.map((child) => clonePlanarDictionaryItem(child)) as LanceFixedSizeListValue;
}

interface DecodedPlanarSparseStructure {
  readonly structure: LanceSparseStructurePage;
  readonly materializedTerminalPositions: readonly number[];
  readonly buffersConsumed: number;
}

function safePlanarSparseDomainSize(value: bigint, label: string): number {
  // Sparse decoding materializes domain-sized JavaScript arrays. Keep the
  // largest domain below both the safe-integer and Array length limits; List
  // offsets need one additional entry.
  const maxArrayDomainSize = 0xffff_fffen;
  if (value < 0n || value > BigInt(Number.MAX_SAFE_INTEGER) || value > maxArrayDomainSize) {
    throw new LanceError('UNSUPPORTED_FEATURE', `Sparse ${label} domain is too large for this runtime`);
  }
  return Number(value);
}

async function decodePlanarSparseValidity(
  reader: LanceFileReader,
  descriptor: PlanarSparseValidityLayer,
  domainSize: number,
  buffers: readonly Uint8Array[],
): Promise<{ readonly valid: readonly boolean[]; readonly buffersConsumed: number }> {
  if (descriptor.numPositions > BigInt(domainSize)) {
    throw new LanceError('CORRUPT_FILE', 'Sparse validity position count exceeds its domain');
  }
  const decoded = await decodeLanceGenericUnsignedBlock(
    reader,
    descriptor.positionsEncoding,
    descriptor.numPositions,
    64,
    buffers,
  );
  if (decoded.values.length !== Number(descriptor.numPositions) || decoded.buffersConsumed > 1) {
    throw new LanceError('CORRUPT_FILE', 'Sparse validity positions do not match their declared count');
  }
  const valid = new Array<boolean>(domainSize).fill(descriptor.meaning === 1);
  let previous = -1n;
  for (const position of decoded.values) {
    if (position <= previous || position >= BigInt(domainSize)) {
      throw new LanceError('CORRUPT_FILE', 'Sparse validity positions must be strictly increasing and within their domain');
    }
    valid[Number(position)] = descriptor.meaning === 2;
    previous = position;
  }
  return { valid, buffersConsumed: decoded.buffersConsumed };
}

async function decodePlanarSparseStructure(
  reader: LanceFileReader,
  descriptors: readonly PlanarSparseStructuralLayer[],
  pageRowCount: bigint,
  buffers: readonly Uint8Array[],
  valueBufferCount: number,
): Promise<DecodedPlanarSparseStructure> {
  const fixedSizeProduct = descriptors.reduce(
    (scale, descriptor) => descriptor.kind === 'fixed_size_list' ? scale * descriptor.dimension : scale,
    1n,
  );
  if (fixedSizeProduct <= 0n || pageRowCount % fixedSizeProduct !== 0n) {
    throw new LanceError('CORRUPT_FILE', 'Sparse FixedSizeList dimensions do not divide the page row count');
  }
  const outerDomainSize = safePlanarSparseDomainSize(pageRowCount / fixedSizeProduct, 'outer');
  let domainSize = outerDomainSize;
  let materialized = new Array<boolean>(domainSize).fill(true);
  let bufferOffset = valueBufferCount;
  const layers: LanceSparseStructurePageLayer[] = [];

  for (const descriptor of descriptors) {
    const parentDomainSize = domainSize;
    if (descriptor.kind === 'validity') {
      const decoded = await decodePlanarSparseValidity(
        reader,
        descriptor.validity,
        parentDomainSize,
        buffers.slice(bufferOffset),
      );
      bufferOffset += decoded.buffersConsumed;
      const childMaterialized = materialized.map((parentValid, index) => parentValid && decoded.valid[index]!);
      layers.push({
        kind: 'validity',
        parentDomainSize,
        childDomainSize: parentDomainSize,
        valid: decoded.valid,
      });
      materialized = childMaterialized;
      continue;
    }

    if (descriptor.kind === 'list') {
      const childDomainSize = safePlanarSparseDomainSize(descriptor.numChildSlots, 'list child');
      if (descriptor.numNonEmptyPositions > BigInt(parentDomainSize)) {
        throw new LanceError('CORRUPT_FILE', 'Sparse List non-empty position count exceeds its parent domain');
      }
      const decodedPositions = await decodeLanceGenericUnsignedBlock(
        reader,
        descriptor.nonEmptyPositions,
        descriptor.numNonEmptyPositions,
        64,
        buffers.slice(bufferOffset),
      );
      bufferOffset += decodedPositions.buffersConsumed;
      const decodedCounts = await decodeLanceGenericUnsignedBlock(
        reader,
        descriptor.counts,
        descriptor.numNonEmptyPositions,
        64,
        buffers.slice(bufferOffset),
      );
      bufferOffset += decodedCounts.buffersConsumed;
      if (decodedPositions.values.length !== Number(descriptor.numNonEmptyPositions) ||
        decodedCounts.values.length !== Number(descriptor.numNonEmptyPositions) ||
        decodedPositions.buffersConsumed > 1 || decodedCounts.buffersConsumed > 1) {
        throw new LanceError('CORRUPT_FILE', 'Sparse List sequences do not match their declared cardinality');
      }
      let valid: readonly boolean[];
      if (descriptor.validity === undefined) {
        valid = new Array<boolean>(parentDomainSize).fill(true);
      } else {
        const decoded = await decodePlanarSparseValidity(
          reader,
          descriptor.validity,
          parentDomainSize,
          buffers.slice(bufferOffset),
        );
        bufferOffset += decoded.buffersConsumed;
        valid = decoded.valid;
      }
      const offsets = new Array<number>(parentDomainSize + 1).fill(0);
      let positionIndex = 0;
      let childOffset = 0n;
      let previous = -1n;
      const nonEmptyCounts: number[] = [];
      for (let index = 0; index < decodedPositions.values.length; index += 1) {
        const position = decodedPositions.values[index]!;
        const count = decodedCounts.values[index]!;
        if (position <= previous || position >= BigInt(parentDomainSize) || count <= 0n) {
          throw new LanceError('CORRUPT_FILE', 'Sparse List positions must be ordered and counts must be positive');
        }
        if (!valid[Number(position)]) {
          throw new LanceError('CORRUPT_FILE', 'Sparse List marks a null parent as non-empty');
        }
        if (childOffset > descriptor.numChildSlots - count) {
          throw new LanceError('CORRUPT_FILE', 'Sparse List counts exceed the declared child domain');
        }
        childOffset += count;
        nonEmptyCounts.push(Number(count));
        previous = position;
      }
      if (childOffset !== descriptor.numChildSlots) {
        throw new LanceError('CORRUPT_FILE', 'Sparse List counts do not sum to its child domain');
      }
      let nextChildOffset = 0;
      const childMaterialized = new Array<boolean>(childDomainSize);
      for (let parent = 0; parent < parentDomainSize; parent += 1) {
        offsets[parent] = nextChildOffset;
        if (positionIndex < decodedPositions.values.length &&
          decodedPositions.values[positionIndex] === BigInt(parent)) {
          const count = nonEmptyCounts[positionIndex]!;
          const parentMaterialized = materialized[parent]! && valid[parent]!;
          for (let child = 0; child < count; child += 1) {
            childMaterialized[nextChildOffset + child] = parentMaterialized;
          }
          nextChildOffset += count;
          positionIndex += 1;
        }
      }
      offsets[parentDomainSize] = nextChildOffset;
      if (positionIndex !== decodedPositions.values.length || nextChildOffset !== childDomainSize) {
        throw new LanceError('CORRUPT_FILE', 'Sparse List child offsets do not cover the declared child domain');
      }
      layers.push({
        kind: 'list',
        parentDomainSize,
        childDomainSize,
        offsets,
        valid,
      });
      domainSize = childDomainSize;
      materialized = childMaterialized;
      continue;
    }

    let valid: readonly boolean[];
    if (descriptor.validity === undefined) {
      valid = new Array<boolean>(parentDomainSize).fill(true);
    } else {
      const decoded = await decodePlanarSparseValidity(
        reader,
        descriptor.validity,
        parentDomainSize,
        buffers.slice(bufferOffset),
      );
      bufferOffset += decoded.buffersConsumed;
      valid = decoded.valid;
    }

    const dimension = safePlanarSparseDomainSize(descriptor.dimension, 'FixedSizeList dimension');
    const childDomainSize = safePlanarSparseDomainSize(
      BigInt(parentDomainSize) * descriptor.dimension,
      'FixedSizeList child',
    );
    const childMaterialized = new Array<boolean>(childDomainSize);
    for (let parent = 0; parent < parentDomainSize; parent += 1) {
      const parentMaterialized = materialized[parent]! && valid[parent]!;
      const start = parent * dimension;
      for (let child = 0; child < dimension; child += 1) {
        childMaterialized[start + child] = parentMaterialized;
      }
    }
    layers.push({
      kind: 'fixed_size_list',
      parentDomainSize,
      childDomainSize,
      dimension,
      valid,
    });
    domainSize = childDomainSize;
    materialized = childMaterialized;
  }

  const materializedTerminalPositions = materialized.reduce<number[]>((positions, isMaterialized, index) => {
    if (isMaterialized) positions.push(index);
    return positions;
  }, []);
  return {
    structure: { outerDomainSize, terminalDomainSize: domainSize, layers },
    materializedTerminalPositions,
    buffersConsumed: bufferOffset - valueBufferCount,
  };
}

function sparsePlanarLeafLogicalType(logicalType: string): string {
  let current = logicalType;
  while (current.startsWith('fixed_size_list:')) {
    current = fixedSizeListLogicalType(current).itemType;
  }
  return current;
}

function validatePlanarFixedSizeListDimensions(
  logicalType: string,
  structureLayers: readonly LanceSparseStructurePageLayer[],
  valueLayers: readonly PlanarValueFixedSizeListLayer[],
  allowAbsentValues = false,
): readonly number[] {
  const expected: number[] = [];
  let current = logicalType;
  while (current.startsWith('fixed_size_list:')) {
    const fixed = fixedSizeListLogicalType(current);
    expected.push(fixed.dimension);
    current = fixed.itemType;
  }
  const structural = structureLayers
    .filter((layer): layer is Extract<LanceSparseStructurePageLayer, { readonly kind: 'fixed_size_list' }> =>
      layer.kind === 'fixed_size_list')
    .map((layer) => layer.dimension);
  // A None plane has no value codec to carry masked FixedSizeList dimensions.
  if (allowAbsentValues && valueLayers.length === 0 && structural.length <= expected.length &&
      structural.every((dimension, index) => dimension === expected[index])) {
    return expected.slice(structural.length);
  }
  const actual = [...structural, ...valueLayers.map((layer) => layer.dimension)];
  if (actual.length !== expected.length || actual.some((dimension, index) => dimension !== expected[index])) {
    throw new LanceError('CORRUPT_FILE', 'Planar FixedSizeList descriptors do not match the schema dimensions');
  }
  return valueLayers.map((layer) => layer.dimension);
}

async function decodeSparsePlanarStructuredPage(
  reader: LanceFileReader,
  columnIndex: number,
  pageIndex: number,
  page: LancePageMetadata,
  logicalType: string,
  layout: PlanarPrimitiveLayout,
): Promise<LancePrimitiveLevelPage> {
  const scalarType = sparsePlanarLeafLogicalType(logicalType);
  let valueBufferCount = 0;
  let chunkedLayout: PlanarChunkedValuesLayout | undefined;
  let indexedLayout: PlanarIndexedValuesLayout | undefined;
  let zippedEncoding: Uint8Array | undefined;
  let zippedCompression: PlanarZippedCompressionLayout | undefined;
  let zippedBits: number | undefined;
  let zippedOffsetBits: number | undefined;
  let zippedItems: bigint | undefined;
  let zippedVisibleItems: bigint | undefined;
  let constantValue: LancePrimitiveValue | undefined;
  let valueFixedSizeListLayers: readonly PlanarValueFixedSizeListLayer[] = [];

  if (layout.valueKind === 1) {
    chunkedLayout = parsePlanarChunkedValuesLayout(layout.valueEncoding, scalarType, 'sparse');
    valueFixedSizeListLayers = chunkedLayout.dictionary?.fixedSizeListLayers ?? chunkedLayout.fixedSizeListLayers;
    valueBufferCount = 2 + (chunkedLayout.dictionary === undefined ? 0 : 1);
  } else if (layout.valueKind === 2) {
    let levelsPresent = false;
    for (const field of readProtoFields(layout.valueEncoding)) {
      if (field.number === 1) zippedEncoding = asBytes(field, 'sparse planar zipped compression');
      else if (field.number === 2) levelsPresent = true;
      else if (field.number === 3) zippedBits = Number(asInteger(field, 'sparse planar value width'));
      else if (field.number === 4) zippedOffsetBits = Number(asInteger(field, 'sparse planar offset width'));
      else if (field.number === 5) zippedItems = asInteger(field, 'sparse planar item count');
      else if (field.number === 6) zippedVisibleItems = asInteger(field, 'sparse planar visible item count');
    }
    if (levelsPresent || zippedEncoding === undefined ||
      (zippedBits === undefined) === (zippedOffsetBits === undefined) ||
      zippedItems === undefined || zippedVisibleItems === undefined) {
      throw new LanceError('CORRUPT_FILE', 'Sparse planar zipped descriptor is incomplete or dense');
    }
    if (zippedBits !== undefined && (!Number.isSafeInteger(zippedBits) || zippedBits < 0)) {
      throw new LanceError('CORRUPT_FILE', 'Sparse planar zipped value width is invalid');
    }
    zippedCompression = parsePlanarZippedCompression(
      zippedEncoding,
      'sparse planar zipped compression',
      scalarType,
    );
    valueFixedSizeListLayers = zippedCompression.fixedSizeListLayers;
    if (valueFixedSizeListLayers.length > 0 && isVariableWidthType(scalarType)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Planar FixedSizeList values require fixed-width child values');
    }
    if (zippedOffsetBits === undefined && planarZippedHasShiftedFixedSizeListLeaf(zippedCompression)) {
      throw new LanceError('CORRUPT_FILE', 'Planar Zipped ShiftedBitpacking FixedSizeList values require offset addressing');
    }
    if (zippedOffsetBits !== undefined) {
      if (zippedOffsetBits !== 32 && zippedOffsetBits !== 64) {
        throw new LanceError('CORRUPT_FILE', 'Sparse planar zipped offset width must be 32 or 64 bits');
      }
      if (zippedCompression.generalCompressions.length === 0) {
        const shiftedFixedSizeList = planarZippedHasShiftedFixedSizeListLeaf(zippedCompression);
        if (!shiftedFixedSizeList && (valueFixedSizeListLayers.length > 0 ||
          !isVariableWidthType(scalarType) || zippedOffsetBits !== variableOffsetBits(scalarType))) {
          throw new LanceError('CORRUPT_FILE', 'Sparse planar offset width does not match the variable-width field');
        }
      }
      valueBufferCount = 2;
    } else {
      valueBufferCount = 1;
    }
  } else if (layout.valueKind === 3) {
    if (isVariableWidthType(scalarType)) {
      throw new LanceError('CORRUPT_FILE', 'Sparse planar Constant values must use a fixed-width scalar type');
    }
    let scalarBytes: Uint8Array | undefined;
    for (const field of readProtoFields(layout.valueEncoding)) {
      if (field.number === 1) scalarBytes = asBytes(field, 'sparse planar constant scalar');
    }
    if (scalarBytes === undefined) {
      throw new LanceError('CORRUPT_FILE', 'Sparse planar Constant has no scalar value');
    }
    constantValue = decodePlanarScalar(scalarBytes, scalarType);
  } else if (layout.valueKind === 5) {
    indexedLayout = parsePlanarIndexedValuesLayout(layout.valueEncoding, scalarType);
    valueBufferCount = 3;
  }

  const buffers = await reader.readPageBuffers(columnIndex, pageIndex);
  if (buffers.length < valueBufferCount) {
    throw new LanceError('CORRUPT_FILE', 'Sparse planar value buffer is missing');
  }
  const decodedStructure = await decodePlanarSparseStructure(
    reader,
    layout.sparseStructuralLayers,
    page.numRows,
    buffers,
    valueBufferCount,
  );
  if (buffers.length !== valueBufferCount + decodedStructure.buffersConsumed) {
    throw new LanceError('CORRUPT_FILE', 'Sparse planar page has missing or extra structural buffers');
  }
  const valueFixedSizeListDimensions = validatePlanarFixedSizeListDimensions(
    logicalType,
    decodedStructure.structure.layers,
    valueFixedSizeListLayers,
    layout.valueKind === 4 && decodedStructure.materializedTerminalPositions.length === 0,
  );
  const terminalCount = decodedStructure.structure.terminalDomainSize;
  const materializedPositions = decodedStructure.materializedTerminalPositions;
  const materializedCount = BigInt(materializedPositions.length);
  const terminalValues = new Array<LancePrimitiveValue | LanceFixedSizeListValue>(terminalCount).fill(null);

  if (chunkedLayout !== undefined) {
    const storedCount = chunkedLayout.numItems === 0n ? BigInt(terminalCount) : chunkedLayout.numItems;
    if (chunkedLayout.numItems !== 0n &&
        (storedCount !== materializedCount || storedCount >= BigInt(terminalCount))) {
      throw new LanceError('CORRUPT_FILE', 'Sparse Planar Chunked item count does not match its materialized slots');
    }
    const decoded = await decodePlanarChunkedScalarValues(
      reader,
      chunkedLayout,
      scalarType,
      storedCount,
      buffers.slice(0, valueBufferCount),
    );
    if (BigInt(decoded.values.length) !== storedCount || decoded.definitions !== undefined) {
      throw new LanceError('CORRUPT_FILE', 'Sparse Planar Chunked values do not match the terminal slot domain');
    }
    for (let index = 0; index < materializedPositions.length; index += 1) {
      const position = materializedPositions[index]!;
      terminalValues[position] = decoded.values[chunkedLayout.numItems === 0n ? position : index]!;
    }
  } else if (layout.valueKind === 2) {
    if (zippedItems !== materializedCount || zippedVisibleItems !== materializedCount) {
      throw new LanceError('CORRUPT_FILE', 'Sparse planar zipped counts do not match materialized leaf slots');
    }
    let decodedValues: readonly (LancePrimitiveValue | LanceFixedSizeListValue)[];
    const generalVariableRange = isVariableWidthType(scalarType) &&
      zippedCompression!.generalCompressions.length > 0 &&
      planarHasRangeVariableOffset(zippedCompression!.leafCompression);
    const shiftedFixedSizeListOffset = zippedOffsetBits !== undefined &&
      planarZippedHasShiftedFixedSizeListLeaf(zippedCompression!);
    if ((zippedCompression!.generalCompressions.length > 0 &&
      (!isVariableWidthType(scalarType) || generalVariableRange)) || shiftedFixedSizeListOffset) {
      if (zippedBits !== undefined || zippedOffsetBits === undefined) {
        throw new LanceError('CORRUPT_FILE', 'Sparse planar variable-width frames require offset addressing');
      }
      const bitsPerOffset = zippedOffsetBits as 32 | 64;
      decodedValues = await decodePlanarGeneralZippedItems(
        reader,
        scalarType,
        zippedCompression!,
        bitsPerOffset,
        materializedCount,
        buffers.slice(0, 2),
      );
    } else if (zippedOffsetBits !== undefined) {
      if (valueFixedSizeListLayers.length > 0) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Planar FixedSizeList values do not support variable-width zipped frames');
      }
      if (zippedBits !== undefined) {
        throw new LanceError('CORRUPT_FILE', 'Sparse planar variable values use fixed-width addressing');
      }
      if (zippedOffsetBits !== 32 && zippedOffsetBits !== 64) {
        throw new LanceError('CORRUPT_FILE', 'Sparse planar offset width does not match the variable-width field');
      }
      const bitsPerOffset: 32 | 64 = zippedOffsetBits;
      if (bitsPerOffset !== variableOffsetBits(scalarType)) {
        throw new LanceError('CORRUPT_FILE', 'Sparse planar offset width does not match the variable-width field');
      }
      validatePlanarVariableScalarEncoding(zippedEncoding!, scalarType);
      decodedValues = await decodePlanarVariableItems(
        reader,
        scalarType,
        zippedEncoding!,
        bitsPerOffset,
        materializedCount,
        buffers.slice(0, 2),
      );
    } else {
      if (zippedOffsetBits !== undefined || zippedBits === undefined) {
        throw new LanceError('CORRUPT_FILE', 'Sparse planar fixed-width values have invalid addressing');
      }
      if (valueFixedSizeListLayers.length > 0) {
        if (!Number.isSafeInteger(zippedBits) || zippedBits <= 0 || zippedBits % 8 !== 0) {
          throw new LanceError('CORRUPT_FILE', 'Sparse planar FixedSizeList zipped width is invalid');
        }
        const frameByteLength = zippedBits / 8;
        const expectedLength = materializedCount * BigInt(frameByteLength);
        if (expectedLength > BigInt(Number.MAX_SAFE_INTEGER) ||
          BigInt(buffers[0]!.byteLength) !== expectedLength) {
          throw new LanceError('CORRUPT_FILE', 'Sparse planar FixedSizeList frames do not match their row count');
        }
        decodedValues = Array.from({ length: materializedPositions.length }, (_, index) =>
          decodePlanarZippedFixedRow(
            buffers[0]!.subarray(index * frameByteLength, (index + 1) * frameByteLength),
            scalarType,
            zippedCompression!,
          ));
      } else if (isVariableWidthType(scalarType) && zippedBits !== 0) {
        decodedValues = decodePlanarFixedLengthVariableItems(
          zippedEncoding!,
          scalarType,
          BigInt(zippedBits),
          materializedCount,
          buffers[0]!,
        );
      } else if (zippedBits === 0) {
        if (materializedCount === 0n) {
          throw new LanceError('CORRUPT_FILE', 'Sparse planar per-value Constant requires materialized values');
        }
        const scalar = decodePlanarPerValueConstantScalar(
          zippedCompression!.leafCompression,
          scalarType,
          materializedCount,
        );
        if (buffers[0]!.byteLength !== 0) {
          throw new LanceError('CORRUPT_FILE', 'Sparse planar zero-width values must have an empty value buffer');
        }
        decodedValues = Array.from({ length: materializedPositions.length }, () =>
          scalar instanceof Uint8Array ? scalar.slice() : scalar);
      } else {
        const expectedBits = scalarType === 'bool' ? 8 : primitiveBitWidth(scalarType);
        if (zippedBits !== expectedBits || expectedBits % 8 !== 0) {
          throw new LanceError('CORRUPT_FILE', 'Sparse planar zipped width does not match the primitive type');
        }
        const variants = readProtoFields(zippedCompression!.leafCompression)
          .filter((field) => field.number >= 1 && field.number <= 20);
        if (variants.length !== 1 || variants[0]!.number !== 1) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'Sparse planar zipped values must use plain Flat encoding');
        }
        let flatBits: bigint | undefined;
        let hasDataCompression = false;
        for (const field of readProtoFields(asBytes(variants[0]!, 'sparse planar Flat encoding'))) {
          if (field.number === 1) flatBits = asInteger(field, 'sparse planar Flat width');
          else if (field.number === 2) hasDataCompression = true;
        }
        if (hasDataCompression) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'Sparse planar Flat buffer compression is not supported');
        }
        if (flatBits !== BigInt(expectedBits)) {
          throw new LanceError('CORRUPT_FILE', 'Sparse planar Flat width does not match the primitive type');
        }
        const payload = buffers[0]!;
        const valueWidth = expectedBits / 8;
        const expectedLength = materializedCount * BigInt(valueWidth);
        if (expectedLength > BigInt(Number.MAX_SAFE_INTEGER) ||
          BigInt(payload.byteLength) !== expectedLength) {
          throw new LanceError('CORRUPT_FILE', 'Sparse planar value buffer length does not match materialized leaf slots');
        }
        decodedValues = Array.from({ length: materializedPositions.length }, (_, index) =>
          decodeScalar(payload, index * valueWidth, scalarType));
      }
    }
    if (decodedValues.length !== materializedPositions.length) {
      throw new LanceError('CORRUPT_FILE', 'Sparse planar zipped values do not match materialized leaf slots');
    }
    for (let index = 0; index < materializedPositions.length; index += 1) {
      const value = decodedValues[index]!;
      terminalValues[materializedPositions[index]!] = value instanceof Uint8Array ? value.slice() : value;
    }
  } else if (indexedLayout !== undefined) {
    const materializedTerminalPositionSet = new Set(materializedPositions);
    const decodedIndices = await decodeLanceGenericUnsignedBlock(
      reader,
      indexedLayout.indicesEncoding,
      BigInt(terminalCount),
      32,
      buffers.slice(0, valueBufferCount),
    );
    if (decodedIndices.values.length !== terminalCount || decodedIndices.buffersConsumed > 1) {
      throw new LanceError('CORRUPT_FILE', 'Planar Indexed index count does not match terminal slots');
    }
    let indexBufferCount = decodedIndices.buffersConsumed;
    if (indexBufferCount === 0) {
      if (buffers[0]!.byteLength !== 0) {
        throw new LanceError('CORRUPT_FILE', 'Planar Indexed metadata-only indices require an empty buffer slot');
      }
      indexBufferCount = 1;
    }
    const itemValues = await decodePlanarVariableItems(
      reader,
      scalarType,
      indexedLayout.itemsCompression,
      indexedLayout.bitsPerOffset,
      indexedLayout.itemCount,
      buffers.slice(indexBufferCount, indexBufferCount + 2),
    );
    const maxOffset = variableOffsetBits(scalarType) === 32
      ? 0x7fff_ffffn
      : 0x7fff_ffff_ffff_ffffn;
    let totalValueBytes = 0n;
    for (let index = 0; index < decodedIndices.values.length; index += 1) {
      const itemIndex = decodedIndices.values[index]!;
      if (itemIndex >= indexedLayout.itemCount) {
        throw new LanceError('CORRUPT_FILE', 'Planar Indexed index is outside the dictionary item table');
      }
      if (!materializedTerminalPositionSet.has(index)) continue;
      const value = itemValues[Number(itemIndex)]!;
      totalValueBytes += BigInt(typeof value === 'string'
        ? new TextEncoder().encode(value).byteLength
        : (value as Uint8Array).byteLength);
      if (totalValueBytes > maxOffset) {
        throw new LanceError('CORRUPT_FILE', 'Planar Indexed values exceed the Arrow offset limit');
      }
      terminalValues[index] = value instanceof Uint8Array ? value.slice() : value;
    }
  } else if (layout.valueKind === 3) {
    if (materializedCount === 0n) {
      throw new LanceError('CORRUPT_FILE', 'Sparse planar Constant requires at least one materialized value');
    }
    for (const position of materializedPositions) {
      terminalValues[position] = constantValue instanceof Uint8Array
        ? constantValue.slice()
        : constantValue!;
    }
  } else if (layout.valueKind === 4) {
    if (materializedCount !== 0n) {
      throw new LanceError('CORRUPT_FILE', 'Sparse planar None requires no materialized leaf values');
    }
  }

  const items = terminalValues.map((value): LancePrimitiveLevelItem => ({
    repetitionLevel: 0,
    definitionLevel: 0,
    value,
  }));
  return {
    numRows: BigInt(decodedStructure.structure.outerDomainSize),
    layers: [],
    items,
    sparseStructure: decodedStructure.structure,
    ...(valueFixedSizeListDimensions.length === 0 ? {} : { valueFixedSizeListDimensions }),
  };
}

async function decodeSparsePlanarPrimitivePage(
  reader: LanceFileReader,
  columnIndex: number,
  pageIndex: number,
  page: LancePageMetadata,
  logicalType: string,
  layout: PlanarPrimitiveLayout,
): Promise<LancePrimitiveLevelPage> {
  const decoded = await decodeSparsePlanarStructuredPage(
    reader,
    columnIndex,
    pageIndex,
    page,
    logicalType,
    layout,
  );
  if (layout.sparseStructuralLayers.length === 0 && !logicalType.startsWith('fixed_size_list:')) {
    return { numRows: decoded.numRows, layers: decoded.layers, items: decoded.items };
  }
  return decoded;
}

interface PlanarDenseZipEvent {
  readonly repetitionLevel: number;
  readonly definitionLevel: number;
  readonly hasVisibleValue: boolean;
}

type PlanarDenseZipValueDecoder = (
  data: Uint8Array,
  view: DataView,
  valueOffset: number,
  rowEnd: number,
  event: PlanarDenseZipEvent,
) => Promise<{
  readonly nextOffset: number;
  readonly value: LancePrimitiveLevelItem['value'];
}>;

async function decodePlanarDenseZippedEvents(
  page: LancePageMetadata,
  layers: readonly LanceRepDefLayer[],
  bitsRepetition: number,
  bitsDefinition: number,
  numItems: bigint,
  numVisibleItems: bigint,
  buffers: readonly Uint8Array[],
  decodeValue: PlanarDenseZipValueDecoder,
): Promise<LancePrimitiveLevelItem[]> {
  if (page.numRows > BigInt(Number.MAX_SAFE_INTEGER) ||
      numItems > BigInt(Number.MAX_SAFE_INTEGER) ||
      numVisibleItems > BigInt(Number.MAX_SAFE_INTEGER) ||
      numVisibleItems > numItems || buffers.length !== 2) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Dense Planar Zipped page is too large or has invalid buffers');
  }
  const data = buffers[0]!;
  const offsets = decodeFullZipOffsets(buffers[1]!, page.numRows, data.byteLength);
  const maxRepetition = layers.filter(isListRepDefLayer).length;
  const maxDefinition = maxDefinitionLevel(layers);
  const maxVisibleDefinition = maxVisibleDefinitionLevel(layers);
  const controlWordBytes = fullZipControlWordBytes(bitsRepetition + bitsDefinition);
  if (controlWordBytes === 0) {
    throw new LanceError('CORRUPT_FILE', 'Dense Planar Zipped repetition requires control words');
  }
  const repetitionMask = bitsRepetition === 0
    ? 0n
    : (1n << BigInt(bitsRepetition)) - 1n;
  const definitionMask = bitsDefinition === 0
    ? 0n
    : (1n << BigInt(bitsDefinition)) - 1n;
  const allowedDefinitions = new Set<number>();
  let allowedDefinition = 0;
  for (const layer of layers) {
    const width = definitionLevelsForLayer(layer);
    for (let bit = 0; bit < width; bit += 1) allowedDefinitions.add(++allowedDefinition);
  }
  const view = new DataView(data.buffer, data.byteOffset, data.byteLength);
  const items: LancePrimitiveLevelItem[] = [];
  let offset = 0;
  let eventCount = 0n;
  let visibleCount = 0n;
  for (let row = 0; row < Number(page.numRows); row += 1) {
    if (BigInt(offset) !== offsets[row]) {
      throw new LanceError('CORRUPT_FILE', 'Dense Planar Zipped row index does not match an event boundary');
    }
    const rowEnd = Number(offsets[row + 1]!);
    let rowHasEvent = false;
    while (offset < rowEnd) {
      if (offset + controlWordBytes > rowEnd) {
        throw new LanceError('CORRUPT_FILE', 'Dense Planar Zipped control word is truncated');
      }
      let controlWord = 0n;
      if (controlWordBytes === 1) controlWord = BigInt(view.getUint8(offset));
      else if (controlWordBytes === 2) controlWord = BigInt(view.getUint16(offset, true));
      else controlWord = BigInt(view.getUint32(offset, true));
      offset += controlWordBytes;
      const definition = Number(controlWord & definitionMask);
      const repetition = Number((controlWord >> BigInt(bitsDefinition)) & repetitionMask);
      if (definition > maxDefinition ||
          (definition !== 0 && !allowedDefinitions.has(definition)) ||
          repetition > maxRepetition ||
          (controlWord >> BigInt(bitsDefinition + bitsRepetition)) !== 0n ||
          (rowHasEvent ? repetition === maxRepetition : repetition !== maxRepetition)) {
        throw new LanceError('CORRUPT_FILE', 'Dense Planar Zipped control word has invalid repetition or definition levels');
      }
      rowHasEvent = true;
      eventCount += 1n;
      const hasVisibleValue = definition <= maxVisibleDefinition;
      if (hasVisibleValue) visibleCount += 1n;
      const event = { repetitionLevel: repetition, definitionLevel: definition, hasVisibleValue };
      const decoded = await decodeValue(data, view, offset, rowEnd, event);
      if (!Number.isSafeInteger(decoded.nextOffset) || decoded.nextOffset < offset ||
          decoded.nextOffset > rowEnd) {
        throw new LanceError('CORRUPT_FILE', 'Dense Planar Zipped value frame has an invalid range');
      }
      offset = decoded.nextOffset;
      items.push({
        repetitionLevel: repetition,
        definitionLevel: definition,
        value: decoded.value,
      });
    }
    if (!rowHasEvent || offset !== rowEnd) {
      throw new LanceError('CORRUPT_FILE', 'Dense Planar Zipped row index does not span its events');
    }
  }
  if (offset !== data.byteLength || eventCount !== numItems || visibleCount !== numVisibleItems) {
    throw new LanceError('CORRUPT_FILE', 'Dense Planar Zipped event counts do not match its descriptor');
  }
  return items;
}

async function decodePlanarPrimitivePage(
  reader: LanceFileReader,
  columnIndex: number,
  pageIndex: number,
  page: LancePageMetadata,
  logicalType: string,
): Promise<LancePrimitiveLevelPage> {
  if (reader.version.major !== 2 || reader.version.minor !== 3) {
    throw new LanceError('CORRUPT_FILE', 'Planar page metadata requires Lance file version 2.3');
  }
  if (page.encoding.location.kind !== 'direct' || page.encoding.layoutPayload === undefined) {
    throw new LanceError('CORRUPT_FILE', 'Planar page must use inline encoding metadata');
  }
  if (page.numRows > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Planar page has too many rows for this runtime');
  }

  const layout = parsePlanarPrimitiveLayout(page.encoding.layoutPayload);
  if (logicalType === 'null') {
    const rowCount = reader.materializedPageRowCount(page.numRows, 'Planar Null page');
    if (layout.structureKind === 'sparse') {
      if (layout.valueKind !== 4) {
        throw new LanceError('CORRUPT_FILE', 'Planar Null fields require a None value plane');
      }
      return decodeSparsePlanarPrimitivePage(
        reader,
        columnIndex,
        pageIndex,
        page,
        logicalType,
        layout,
      );
    }
    if (layout.structureKind !== 'dense' || layout.layers.length !== 0 ||
        layout.valueKind !== 4 || layout.valueEncoding.byteLength !== 0 || page.buffers.length !== 0) {
      throw new LanceError('CORRUPT_FILE', 'Planar Null fields require a dense None page without buffers');
    }
    return {
      numRows: page.numRows,
      layers: [],
      items: Array.from({ length: rowCount }, (): LancePrimitiveLevelItem => ({
        repetitionLevel: 0,
        definitionLevel: 0,
        value: null,
      })),
    };
  }
  if (layout.structureKind === 'sparse') {
    return decodeSparsePlanarPrimitivePage(
      reader,
      columnIndex,
      pageIndex,
      page,
      logicalType,
      layout,
    );
  }
  if (layout.valueKind === 5) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Planar Indexed values require sparse structure');
  }
  assertPlanarPrimitiveLayers(layout.layers);
  if (layout.valueKind === 1) {
    const scalarType = sparsePlanarLeafLogicalType(logicalType);
    const chunkedLayout = parsePlanarChunkedValuesLayout(layout.valueEncoding, scalarType, 'dense');
    const expectedBuffers = 2 + (chunkedLayout.dictionary === undefined ? 0 : 1) +
      Number(chunkedLayout.repetitionIndexDepth > 0n);
    const hasLists = layout.layers.some(isListRepDefLayer);
    if ((!hasLists && chunkedLayout.numItems !== page.numRows) || page.buffers.length !== expectedBuffers) {
      throw new LanceError('CORRUPT_FILE', 'Dense Planar Chunked counts or page buffers do not match its structure');
    }
    const valueFixedSizeListDimensions = validatePlanarFixedSizeListDimensions(
      logicalType,
      [],
      chunkedLayout.dictionary?.fixedSizeListLayers ?? chunkedLayout.fixedSizeListLayers,
    );
    const buffers = await reader.readPageBuffers(columnIndex, pageIndex);
    const decoded = await decodePlanarChunkedScalarValues(
      reader,
      chunkedLayout,
      scalarType,
      chunkedLayout.numItems,
      buffers,
      layout.layers,
      page.numRows,
    );
    const eventCount = Math.max(
      decoded.repetitions?.length ?? 0,
      decoded.definitions?.length ?? 0,
      Number(chunkedLayout.numItems),
    );
    if (!hasLists && BigInt(eventCount) !== page.numRows) {
      throw new LanceError('CORRUPT_FILE', 'Dense Planar Chunked levels do not match the page row count');
    }
    const repetitions = decoded.repetitions ?? new Array<number>(eventCount).fill(0);
    const definitions = decoded.definitions ?? new Array<number>(eventCount).fill(0);
    if (repetitions.length !== eventCount || definitions.length !== eventCount ||
        decoded.values.length !== Number(chunkedLayout.numItems)) {
      throw new LanceError('CORRUPT_FILE', 'Dense Planar Chunked levels do not match their value slots');
    }
    const maxVisibleDefinition = maxVisibleDefinitionLevel(layout.layers);
    const items: LancePrimitiveLevelItem[] = [];
    let visibleIndex = 0;
    for (let event = 0; event < eventCount; event += 1) {
      const definition = definitions[event]!;
      let value: LancePrimitiveLevelItem['value'];
      if (definition <= maxVisibleDefinition) {
        value = decoded.values[visibleIndex++];
        if (layout.layers[0] === 3 && definition === 1) value = null;
      }
      items.push({
        repetitionLevel: repetitions[event]!,
        definitionLevel: definition,
        value,
      });
    }
    if (visibleIndex !== decoded.values.length) {
      throw new LanceError('CORRUPT_FILE', 'Dense Planar Chunked values do not match their visible level slots');
    }
    return {
      numRows: page.numRows,
      layers: layout.layers,
      items,
      ...(valueFixedSizeListDimensions.length === 0 ? {} : { valueFixedSizeListDimensions }),
    };
  }
  if (layout.valueKind === 4) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Dense planar None values are not supported for primitive scalars');
  }
  if (layout.valueKind === 3) {
    if (isVariableWidthType(logicalType)) {
      throw new LanceError('CORRUPT_FILE', 'Planar Constant values must use a fixed-width scalar type');
    }
    if (layout.layers.some((layer) => layer === 3)) {
      throw new LanceError('CORRUPT_FILE', 'Planar Constant pages require all-valid structure');
    }
    let scalar: Uint8Array | undefined;
    for (const field of readProtoFields(layout.valueEncoding)) {
      if (field.number === 1) scalar = asBytes(field, 'planar constant scalar');
    }
    if (scalar === undefined) {
      throw new LanceError('CORRUPT_FILE', 'Planar constant page has no scalar value');
    }
    if (page.buffers.length !== 0) {
      throw new LanceError('CORRUPT_FILE', 'Planar constant page must not have value buffers');
    }
    const rowCount = reader.materializedPageRowCount(page.numRows, 'Planar Constant page');
    const value = decodePlanarScalar(scalar, logicalType);
    const items = Array.from({ length: rowCount }, (): LancePrimitiveLevelItem => ({
      repetitionLevel: 0,
      definitionLevel: 0,
      value,
    }));
    return { numRows: page.numRows, layers: layout.layers, items };
  }

  let compression: Uint8Array | undefined;
  let levels: Uint8Array | undefined;
  let bitsPerValue: bigint | undefined;
  let bitsPerOffset: bigint | undefined;
  let numItems: bigint | undefined;
  let numVisibleItems: bigint | undefined;
  for (const field of readProtoFields(layout.valueEncoding)) {
    if (field.number === 1) compression = asBytes(field, 'planar zipped compression');
    else if (field.number === 2) levels = asBytes(field, 'planar dense zip levels');
    else if (field.number === 3) bitsPerValue = asInteger(field, 'planar zipped value width');
    else if (field.number === 4) bitsPerOffset = asInteger(field, 'planar zipped offset width');
    else if (field.number === 5) numItems = asInteger(field, 'planar zipped item count');
    else if (field.number === 6) numVisibleItems = asInteger(field, 'planar zipped visible item count');
  }
  if (compression === undefined || numItems === undefined || numVisibleItems === undefined ||
    (bitsPerValue === undefined) === (bitsPerOffset === undefined)) {
    throw new LanceError('CORRUPT_FILE', 'Planar zipped page descriptor is incomplete or has ambiguous addressing');
  }
  let bitsRepetition = 0n;
  let bitsDefinition = 0n;
  if (levels !== undefined) {
    for (const field of readProtoFields(levels)) {
      if (field.number === 1) bitsRepetition = asInteger(field, 'planar repetition level width');
      else if (field.number === 2) bitsDefinition = asInteger(field, 'planar definition level width');
    }
  }
  const maxRepetitionLevelValue = layout.layers.filter(isListRepDefLayer).length;
  const expectedRepetitionBits = maxRepetitionLevelValue === 0
    ? 0
    : Math.ceil(Math.log2(maxRepetitionLevelValue + 1));
  if (bitsRepetition !== BigInt(expectedRepetitionBits)) {
    throw new LanceError('CORRUPT_FILE', 'Planar repetition width does not match its structural layers');
  }
  const maxDefinitionLevelValue = maxDefinitionLevel(layout.layers);
  const expectedDefinitionBits = maxDefinitionLevelValue === 0
    ? 0
    : Math.ceil(Math.log2(maxDefinitionLevelValue + 1));
  if (bitsDefinition !== BigInt(expectedDefinitionBits)) {
    throw new LanceError('CORRUPT_FILE', 'Planar definition width does not match its structural layers');
  }
  if (numVisibleItems > numItems ||
      (bitsRepetition === 0n && (numItems !== page.numRows || numVisibleItems !== page.numRows))) {
    throw new LanceError('CORRUPT_FILE', 'Planar zipped item counts do not match the page row count');
  }

  const zippedValueEncoding = compression;
  const zippedCompression = parsePlanarZippedCompression(
    compression,
    'planar zipped compression',
    logicalType,
  );
  const valueFixedSizeListLayers = zippedCompression.fixedSizeListLayers;
  const shiftedFixedSizeList = planarZippedHasShiftedFixedSizeListLeaf(zippedCompression);
  if (shiftedFixedSizeList && bitsPerOffset === undefined) {
    throw new LanceError('CORRUPT_FILE', 'Planar Zipped ShiftedBitpacking FixedSizeList values require offset addressing');
  }
  compression = zippedCompression.leafCompression;
  const scalarType = sparsePlanarLeafLogicalType(logicalType);
  const generalVariableRange = isVariableWidthType(scalarType) &&
    zippedCompression.generalCompressions.length > 0 &&
    planarHasRangeVariableOffset(compression);

  if (bitsRepetition > 0n) {
    const valueFixedSizeListDimensions = validatePlanarFixedSizeListDimensions(
      logicalType,
      [],
      valueFixedSizeListLayers,
    );
    const buffers = await reader.readPageBuffers(columnIndex, pageIndex);
    if (bitsPerValue === 0n) {
      if (bitsPerOffset !== undefined || valueFixedSizeListLayers.length > 0) {
        throw new LanceError('CORRUPT_FILE', 'Dense Planar per-value Constant has an invalid value shape');
      }
      const events = await decodePlanarDenseZippedEvents(
        page,
        layout.layers,
        Number(bitsRepetition),
        Number(bitsDefinition),
        numItems,
        numVisibleItems,
        buffers,
        async (_data, _view, valueOffset, _rowEnd) => ({
          nextOffset: valueOffset,
          value: undefined,
        }),
      );
      const validCount = BigInt(events.reduce(
        (count, event) => count + Number(event.definitionLevel === 0),
        0,
      ));
      const scalar = decodePlanarPerValueConstantScalar(zippedValueEncoding, logicalType, validCount);
      const items = events.map((event): LancePrimitiveLevelItem => ({
        ...event,
        value: event.definitionLevel === 0
          ? scalar instanceof Uint8Array ? scalar.slice() : scalar
          : layout.layers[0] === 3 && event.definitionLevel === 1 ? null : undefined,
      }));
      return { numRows: page.numRows, layers: layout.layers, items };
    }

    let variableDescriptor: VariablePackedStructFieldEncoding | undefined;
    let variableField: LancePackedStructField | undefined;
    let fixedLengthVariableBytes: number | undefined;
    let fixedValueBytes: number | undefined;
    if (bitsPerOffset !== undefined) {
      if (bitsPerOffset !== 32n && bitsPerOffset !== 64n) {
        throw new LanceError('CORRUPT_FILE', 'Dense Planar Zipped offsets must use 32-bit or 64-bit lengths');
      }
      if (isVariableWidthType(scalarType)) {
        const expectedOffsetBits = variableOffsetBits(scalarType);
        if (bitsPerOffset !== BigInt(expectedOffsetBits)) {
          throw new LanceError('CORRUPT_FILE', 'Planar zipped offset width does not match the variable-width field');
        }
        if (generalVariableRange) {
          planarRangeVariableByteLength(compression, scalarType);
        } else {
          validatePlanarVariableScalarEncoding(zippedValueEncoding, scalarType);
        }
        variableField = {
          name: 'value',
          logicalType: scalarType,
          nullable: layout.layers[0] === 3,
        };
        variableDescriptor = {
          kind: 'variable',
          bits: expectedOffsetBits,
          valueEncoding: zippedValueEncoding,
        };
      } else if (zippedCompression.generalCompressions.length === 0 && !shiftedFixedSizeList) {
        throw new LanceError('CORRUPT_FILE', 'Fixed-width dense Planar Zipped values require General frames');
      }
    } else if (isVariableWidthType(scalarType)) {
      if (valueFixedSizeListLayers.length > 0 || zippedCompression.generalCompressions.length > 0 ||
          bitsPerValue === undefined || bitsPerValue <= 0n ||
          bitsPerValue > 0xffff_ffffn || bitsPerValue % 8n !== 0n) {
        throw new LanceError('CORRUPT_FILE', 'Dense Planar fixed-length Variable values have an invalid width or wrapper');
      }
      fixedLengthVariableBytes = planarFixedLengthVariableByteLength(
        zippedValueEncoding,
        scalarType,
        bitsPerValue,
      );
    } else {
      if (bitsPerValue === undefined || bitsPerValue <= 0n || bitsPerValue % 8n !== 0n) {
        throw new LanceError('CORRUPT_FILE', 'Dense Planar fixed-width values have an invalid frame width');
      }
      fixedValueBytes = Number(bitsPerValue / 8n);
      if (!Number.isSafeInteger(fixedValueBytes)) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Dense Planar Zipped value frame is too large for this runtime');
      }
      if (valueFixedSizeListLayers.length === 0) {
        const leaf = planarEncodingVariant(zippedCompression.leafCompression, 'Dense Planar scalar encoding');
        const expectedBits = primitiveByteWidth(scalarType) * 8;
        if (leaf.number !== 1 || fixedValueBytes * 8 !== expectedBits ||
          flatCompression(leaf.value, expectedBits) !== undefined) {
          throw new LanceError('CORRUPT_FILE', 'Dense Planar scalar frame does not match its field type');
        }
      }
    }

    const maxArrowOffset = bitsPerOffset === 32n ||
      (bitsPerOffset === undefined && isVariableWidthType(scalarType) && variableOffsetBits(scalarType) === 32)
      ? 0x7fff_ffffn
      : 0x7fff_ffff_ffff_ffffn;
    let totalVariableBytes = 0n;
    const items = await decodePlanarDenseZippedEvents(
      page,
      layout.layers,
      Number(bitsRepetition),
      Number(bitsDefinition),
      numItems,
      numVisibleItems,
      buffers,
      async (data, view, valueOffset, rowEnd, event) => {
        const definition = event.definitionLevel;
        const nullValue = event.hasVisibleValue && layout.layers[0] === 3 && definition === 1
          ? null
          : undefined;
        if (!event.hasVisibleValue) return { nextOffset: valueOffset, value: undefined };

        if (bitsPerOffset !== undefined) {
          if (definition > 0) return { nextOffset: valueOffset, value: nullValue };
          const prefixBytes = Number(bitsPerOffset / 8n);
          if (valueOffset + prefixBytes > rowEnd) {
            throw new LanceError('CORRUPT_FILE', 'Dense Planar Zipped value length prefix is truncated');
          }
          const frameLength = bitsPerOffset === 32n
            ? BigInt(view.getUint32(valueOffset, true))
            : view.getBigUint64(valueOffset, true);
          const frameOffset = valueOffset + prefixBytes;
          if (frameLength > BigInt(Number.MAX_SAFE_INTEGER) || frameLength > BigInt(rowEnd - frameOffset)) {
            throw new LanceError('CORRUPT_FILE', 'Dense Planar Zipped value frame extends past its row');
          }
          const frameEnd = frameOffset + Number(frameLength);
          const frame = data.subarray(frameOffset, frameEnd);
          let value: LancePrimitiveLevelItem['value'];
          if ((zippedCompression.generalCompressions.length > 0 &&
              (!isVariableWidthType(scalarType) || generalVariableRange)) || shiftedFixedSizeList) {
            value = await decodePlanarGeneralZippedFrame(reader, frame, scalarType, zippedCompression);
          } else if (isVariableWidthType(scalarType)) {
            value = await decodeVariablePackedField(reader, variableField!, variableDescriptor!, frame) as LancePrimitiveValue;
          } else {
            throw new LanceError('CORRUPT_FILE', 'Fixed-width dense Planar Zipped frames require General compression');
          }
          if (isVariableWidthType(scalarType)) {
            totalVariableBytes += BigInt(typeof value === 'string'
              ? new TextEncoder().encode(value).byteLength
              : (value as Uint8Array).byteLength);
            if (totalVariableBytes > maxArrowOffset) {
              throw new LanceError('CORRUPT_FILE', 'Dense Planar Zipped values exceed the Arrow offset limit');
            }
          }
          return { nextOffset: frameEnd, value };
        }

        if (fixedLengthVariableBytes !== undefined) {
          const frameEnd = valueOffset + fixedLengthVariableBytes;
          if (frameEnd > rowEnd) {
            throw new LanceError('CORRUPT_FILE', 'Dense Planar fixed-length Variable frame is truncated');
          }
          const value = decodePlanarFixedLengthVariableScalar(
            data.subarray(valueOffset, frameEnd),
            scalarType,
          );
          if (definition === 0) {
            totalVariableBytes += BigInt(fixedLengthVariableBytes);
            if (totalVariableBytes > maxArrowOffset) {
              throw new LanceError('CORRUPT_FILE', 'Dense Planar fixed-length Variable values exceed the Arrow offset limit');
            }
          }
          return { nextOffset: frameEnd, value: definition === 0 ? value : nullValue };
        }

        const frameEnd = valueOffset + fixedValueBytes!;
        if (frameEnd > rowEnd) {
          throw new LanceError('CORRUPT_FILE', 'Dense Planar fixed-width frame is truncated');
        }
        const frame = data.subarray(valueOffset, frameEnd);
        const value = definition === 0
          ? valueFixedSizeListLayers.length === 0
            ? decodePlanarScalar(frame, scalarType)
            : decodePlanarZippedFixedRow(frame, scalarType, zippedCompression)
          : nullValue;
        return { nextOffset: frameEnd, value };
      },
    );
    return {
      numRows: page.numRows,
      layers: layout.layers,
      items,
      ...(valueFixedSizeListDimensions.length === 0 ? {} : { valueFixedSizeListDimensions }),
    };
  }

  if ((zippedCompression.generalCompressions.length > 0 &&
    (!isVariableWidthType(scalarType) || generalVariableRange)) || shiftedFixedSizeList) {
    if (bitsPerValue !== undefined || (bitsPerOffset !== 32n && bitsPerOffset !== 64n)) {
      throw new LanceError('CORRUPT_FILE', 'Dense Planar General values require 32-bit or 64-bit frame addressing');
    }
    if (page.buffers.length !== 2) {
      throw new LanceError('CORRUPT_FILE', 'Dense Planar General page requires data and row-offset buffers');
    }
    const valueFixedSizeListDimensions = validatePlanarFixedSizeListDimensions(
      logicalType,
      [],
      valueFixedSizeListLayers,
    );
    const buffers = await reader.readPageBuffers(columnIndex, pageIndex);
    const bytes = buffers[0]!;
    const offsets = decodeFullZipOffsets(buffers[1]!, page.numRows, bytes.byteLength);
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const prefixBytes = Number(bitsPerOffset / 8n);
    const rowCount = Number(page.numRows);
    const controlWordBytes = fullZipControlWordBytes(expectedDefinitionBits);
    const definitionMask = expectedDefinitionBits === 0
      ? 0n
      : (1n << BigInt(expectedDefinitionBits)) - 1n;
    const maxDefinition = BigInt(maxDefinitionLevel(layout.layers));
    const items: LancePrimitiveLevelItem[] = [];
    let totalVariableBytes = 0n;
    let offset = 0;
    for (let row = 0; row < rowCount; row += 1) {
      const rowEnd = Number(offsets[row + 1]!);
      if (BigInt(offset) !== offsets[row]) {
        throw new LanceError('CORRUPT_FILE', 'Dense Planar General row offset does not match a value boundary');
      }
      if (offset + controlWordBytes > rowEnd) {
        throw new LanceError('CORRUPT_FILE', 'Dense Planar General control word is truncated');
      }
      let controlWord = 0n;
      if (controlWordBytes === 1) controlWord = BigInt(view.getUint8(offset));
      else if (controlWordBytes === 2) controlWord = BigInt(view.getUint16(offset, true));
      else if (controlWordBytes === 4) controlWord = BigInt(view.getUint32(offset, true));
      offset += controlWordBytes;
      const definition = Number(controlWord & definitionMask);
      if ((controlWord >> BigInt(expectedDefinitionBits)) !== 0n || BigInt(definition) > maxDefinition) {
        throw new LanceError('CORRUPT_FILE', 'Dense Planar General control word has an invalid definition level');
      }
      if (definition > 0) {
        if (offset !== rowEnd) {
          throw new LanceError('CORRUPT_FILE', 'Dense Planar General null row contains value bytes');
        }
        items.push({
          repetitionLevel: 0,
          definitionLevel: definition,
          value: layout.layers[0] === 3 && definition === 1 ? null : undefined,
        });
        continue;
      }
      if (offset + prefixBytes > rowEnd) {
        throw new LanceError('CORRUPT_FILE', 'Dense Planar General frame length prefix is truncated');
      }
      const frameLength = bitsPerOffset === 32n
        ? BigInt(view.getUint32(offset, true))
        : view.getBigUint64(offset, true);
      offset += prefixBytes;
      if (frameLength > BigInt(Number.MAX_SAFE_INTEGER) || frameLength !== BigInt(rowEnd - offset)) {
        throw new LanceError('CORRUPT_FILE', 'Dense Planar General frame length does not match its row offset');
      }
      const value = await decodePlanarGeneralZippedFrame(
        reader,
        bytes.subarray(offset, rowEnd),
        scalarType,
        zippedCompression,
      );
      if (isVariableWidthType(scalarType)) {
        totalVariableBytes += BigInt(typeof value === 'string'
          ? new TextEncoder().encode(value).byteLength
          : (value as Uint8Array).byteLength);
        const maxOffset = variableOffsetBits(scalarType) === 32
          ? 0x7fff_ffffn
          : 0x7fff_ffff_ffff_ffffn;
        if (totalVariableBytes > maxOffset) {
          throw new LanceError('CORRUPT_FILE', 'Dense Planar General Zipped values exceed the Arrow offset limit');
        }
      }
      items.push({ repetitionLevel: 0, definitionLevel: 0, value });
      offset = rowEnd;
    }
    if (offset !== bytes.byteLength) {
      throw new LanceError('CORRUPT_FILE', 'Dense Planar General page contains unclaimed data bytes');
    }
    return {
      numRows: page.numRows,
      layers: layout.layers,
      items,
      ...(valueFixedSizeListDimensions.length === 0 ? {} : { valueFixedSizeListDimensions }),
    };
  }

  if (valueFixedSizeListLayers.length > 0) {
    if (isVariableWidthType(scalarType) || bitsPerOffset !== undefined || bitsPerValue === undefined ||
      bitsPerValue <= 0n || bitsPerValue % 8n !== 0n) {
      throw new LanceError('CORRUPT_FILE', 'Dense Planar FixedSizeList values require fixed-width zipped frames');
    }
    const valueFixedSizeListDimensions = validatePlanarFixedSizeListDimensions(
      logicalType,
      [],
      valueFixedSizeListLayers,
    );
    const valueWidth = Number(bitsPerValue / 8n);
    const rowCount = Number(page.numRows);
    const controlWordBytes = fullZipControlWordBytes(expectedDefinitionBits);
    const rowStride = controlWordBytes + valueWidth;
    const expectedLength = rowCount * rowStride;
    if (!Number.isSafeInteger(valueWidth) || !Number.isSafeInteger(rowStride) ||
      !Number.isSafeInteger(expectedLength) || page.buffers.length !== 1) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Dense Planar FixedSizeList page is too large or has invalid buffers');
    }
    const buffers = await reader.readPageBuffers(columnIndex, pageIndex);
    if (buffers[0]!.byteLength !== expectedLength) {
      throw new LanceError('CORRUPT_FILE', 'Dense Planar FixedSizeList frames do not match their row count');
    }
    const bytes = buffers[0]!;
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const definitionMask = expectedDefinitionBits === 0
      ? 0n
      : (1n << BigInt(expectedDefinitionBits)) - 1n;
    const maxDefinition = BigInt(maxDefinitionLevel(layout.layers));
    const items: LancePrimitiveLevelItem[] = [];
    let offset = 0;
    for (let row = 0; row < rowCount; row += 1) {
      let controlWord = 0n;
      if (controlWordBytes === 1) controlWord = BigInt(view.getUint8(offset));
      else if (controlWordBytes === 2) controlWord = BigInt(view.getUint16(offset, true));
      else if (controlWordBytes === 4) controlWord = BigInt(view.getUint32(offset, true));
      offset += controlWordBytes;
      const definition = Number(controlWord & definitionMask);
      if ((controlWord >> BigInt(expectedDefinitionBits)) !== 0n || BigInt(definition) > maxDefinition) {
        throw new LanceError('CORRUPT_FILE', 'Dense Planar FixedSizeList control word has an invalid definition level');
      }
      const frame = bytes.subarray(offset, offset + valueWidth);
      const value = decodePlanarZippedFixedRow(
        frame,
        scalarType,
        zippedCompression,
      );
      offset += valueWidth;
      items.push({
        repetitionLevel: 0,
        definitionLevel: definition,
        value: definition === 0
          ? value
          : layout.layers[0] === 3 && definition === 1 ? null : undefined,
      });
    }
    if (offset !== bytes.byteLength) {
      throw new LanceError('CORRUPT_FILE', 'Dense Planar FixedSizeList page has trailing bytes');
    }
    return {
      numRows: page.numRows,
      layers: layout.layers,
      items,
      ...(valueFixedSizeListDimensions.length === 0 ? {} : { valueFixedSizeListDimensions }),
    };
  }

  if (bitsPerValue === 0n) {
    if (bitsPerOffset !== undefined) {
      throw new LanceError('CORRUPT_FILE', 'Planar zero-width values cannot use variable-width addressing');
    }
    if (page.buffers.length !== 1) {
      throw new LanceError('CORRUPT_FILE', 'Planar per-value Constant page requires one value buffer');
    }
    const buffers = await reader.readPageBuffers(columnIndex, pageIndex);
    const bytes = buffers[0]!;
    const rowCount = Number(page.numRows);
    const controlWordBytes = fullZipControlWordBytes(expectedDefinitionBits);
    const expectedLength = rowCount * controlWordBytes;
    if (!Number.isSafeInteger(expectedLength) || bytes.byteLength !== expectedLength) {
      throw new LanceError('CORRUPT_FILE', 'Planar per-value Constant control buffer does not match its row count');
    }
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const definitionMask = expectedDefinitionBits === 0
      ? 0n
      : (1n << BigInt(expectedDefinitionBits)) - 1n;
    const maxDefinition = BigInt(maxDefinitionLevel(layout.layers));
    const definitions: number[] = [];
    let validValues = 0n;
    for (let row = 0; row < rowCount; row += 1) {
      const offset = row * controlWordBytes;
      const controlWord = controlWordBytes === 1
        ? BigInt(view.getUint8(offset))
        : controlWordBytes === 2
          ? BigInt(view.getUint16(offset, true))
          : controlWordBytes === 4
            ? BigInt(view.getUint32(offset, true))
            : 0n;
      const definition = Number(controlWord & definitionMask);
      if ((controlWord >> BigInt(expectedDefinitionBits)) !== 0n || BigInt(definition) > maxDefinition) {
        throw new LanceError('CORRUPT_FILE', 'Planar per-value Constant control word has an invalid definition level');
      }
      definitions.push(definition);
      if (definition === 0) validValues += 1n;
    }
    const scalar = decodePlanarPerValueConstantScalar(compression, logicalType, validValues);
    const items = definitions.map((definition): LancePrimitiveLevelItem => ({
      repetitionLevel: 0,
      definitionLevel: definition,
      value: definition === 0
        ? scalar instanceof Uint8Array ? scalar.slice() : scalar
        : layout.layers[0] === 3 && definition === 1 ? null : undefined,
    }));
    return { numRows: page.numRows, layers: layout.layers, items };
  }

  if (isVariableWidthType(scalarType) && bitsPerValue !== undefined && bitsPerOffset === undefined) {
    if (valueFixedSizeListLayers.length > 0 || zippedCompression.generalCompressions.length > 0 ||
      bitsPerValue <= 0n || bitsPerValue > 0xffff_ffffn || bitsPerValue % 8n !== 0n) {
      throw new LanceError('CORRUPT_FILE', 'Dense Planar fixed-length Variable values have an invalid width or wrapper');
    }
    const itemByteLength = planarFixedLengthVariableByteLength(
      zippedValueEncoding,
      scalarType,
      bitsPerValue,
    );
    if (page.buffers.length !== 1) {
      throw new LanceError('CORRUPT_FILE', 'Dense Planar fixed-length Variable page requires one value buffer');
    }
    const controlWordBytes = fullZipControlWordBytes(expectedDefinitionBits);
    const rowStride = controlWordBytes + itemByteLength;
    const rowCount = Number(page.numRows);
    const expectedLength = rowCount * rowStride;
    if (!Number.isSafeInteger(rowStride) || !Number.isSafeInteger(expectedLength)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Dense Planar fixed-length Variable page is too large for this runtime');
    }
    const buffers = await reader.readPageBuffers(columnIndex, pageIndex);
    const bytes = buffers[0]!;
    if (bytes.byteLength !== expectedLength) {
      throw new LanceError('CORRUPT_FILE', 'Dense Planar fixed-length Variable buffer does not match its rows');
    }
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const definitionMask = expectedDefinitionBits === 0
      ? 0n
      : (1n << BigInt(expectedDefinitionBits)) - 1n;
    const maxDefinition = BigInt(maxDefinitionLevel(layout.layers));
    const maxArrowOffset = variableOffsetBits(scalarType) === 32
      ? 0x7fff_ffffn
      : 0x7fff_ffff_ffff_ffffn;
    const items: LancePrimitiveLevelItem[] = [];
    let totalValueBytes = 0n;
    let offset = 0;
    for (let row = 0; row < rowCount; row += 1) {
      let controlWord = 0n;
      if (controlWordBytes === 1) controlWord = BigInt(view.getUint8(offset));
      else if (controlWordBytes === 2) controlWord = BigInt(view.getUint16(offset, true));
      else if (controlWordBytes === 4) controlWord = BigInt(view.getUint32(offset, true));
      offset += controlWordBytes;
      const definition = Number(controlWord & definitionMask);
      if ((controlWord >> BigInt(expectedDefinitionBits)) !== 0n || BigInt(definition) > maxDefinition) {
        throw new LanceError('CORRUPT_FILE', 'Dense Planar fixed-length Variable control word is invalid');
      }
      const encoded = bytes.subarray(offset, offset + itemByteLength);
      const decodedValue = decodePlanarFixedLengthVariableScalar(encoded, scalarType);
      offset += itemByteLength;
      if (definition === 0) {
        totalValueBytes += BigInt(itemByteLength);
        if (totalValueBytes > maxArrowOffset) {
          throw new LanceError('CORRUPT_FILE', 'Dense Planar fixed-length Variable values exceed the Arrow offset limit');
        }
      }
      items.push({
        repetitionLevel: 0,
        definitionLevel: definition,
        value: definition === 0
          ? decodedValue
          : layout.layers[0] === 3 && definition === 1 ? null : undefined,
      });
    }
    if (offset !== bytes.byteLength) {
      throw new LanceError('CORRUPT_FILE', 'Dense Planar fixed-length Variable buffer has trailing bytes');
    }
    return { numRows: page.numRows, layers: layout.layers, items };
  }

  if (isVariableWidthType(logicalType)) {
    const expectedOffsetBits = variableOffsetBits(logicalType);
    if (bitsPerValue !== undefined || bitsPerOffset !== BigInt(expectedOffsetBits)) {
      throw new LanceError('CORRUPT_FILE', 'Planar zipped offset width does not match the variable-width field');
    }
    validatePlanarVariableScalarEncoding(zippedValueEncoding, logicalType);
    if (page.buffers.length !== 2) {
      throw new LanceError('CORRUPT_FILE', 'Planar variable-width zipped page requires a data buffer and byte index');
    }
    const buffers = await reader.readPageBuffers(columnIndex, pageIndex);
    const bytes = buffers[0]!;
    const offsets = decodeFullZipOffsets(buffers[1]!, page.numRows, bytes.byteLength);
    const prefixBytes = expectedOffsetBits / 8;
    const rowCount = Number(page.numRows);
    const controlWordBytes = fullZipControlWordBytes(expectedDefinitionBits);
    const field: LancePackedStructField = {
      name: 'value',
      logicalType,
      nullable: layout.layers[0] === 3,
    };
    const descriptor: VariablePackedStructFieldEncoding = {
      kind: 'variable',
      bits: expectedOffsetBits,
      valueEncoding: zippedValueEncoding,
    };
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const definitionMask = expectedDefinitionBits === 0
      ? 0n
      : (1n << BigInt(expectedDefinitionBits)) - 1n;
    const maxDefinition = BigInt(maxDefinitionLevel(layout.layers));
    const items: LancePrimitiveLevelItem[] = [];
    let totalValueBytes = 0n;
    let offset = 0;
    for (let row = 0; row < rowCount; row += 1) {
      const rowEnd = Number(offsets[row + 1]!);
      if (BigInt(offset) !== offsets[row]) {
        throw new LanceError('CORRUPT_FILE', 'Planar variable row index does not match a value boundary');
      }
      if (offset + controlWordBytes > rowEnd) {
        throw new LanceError('CORRUPT_FILE', 'Planar variable control word is truncated');
      }
      let controlWord = 0n;
      if (controlWordBytes === 1) controlWord = BigInt(view.getUint8(offset));
      else if (controlWordBytes === 2) controlWord = BigInt(view.getUint16(offset, true));
      else if (controlWordBytes === 4) controlWord = BigInt(view.getUint32(offset, true));
      offset += controlWordBytes;
      const definition = Number(controlWord & definitionMask);
      if ((controlWord >> BigInt(expectedDefinitionBits)) !== 0n || BigInt(definition) > maxDefinition) {
        throw new LanceError('CORRUPT_FILE', 'Planar variable control word contains an invalid definition level');
      }
      if (definition > 0) {
        const value = layout.layers[0] === 3 && definition === 1 ? null : undefined;
        items.push({ repetitionLevel: 0, definitionLevel: definition, value });
        if (offset !== rowEnd) {
          throw new LanceError('CORRUPT_FILE', 'Planar null row contains variable value bytes');
        }
        continue;
      }
      if (offset + prefixBytes > rowEnd) {
        throw new LanceError('CORRUPT_FILE', 'Planar variable length prefix is truncated');
      }
      const valueLength = expectedOffsetBits === 32
        ? BigInt(view.getUint32(offset, true))
        : view.getBigUint64(offset, true);
      offset += prefixBytes;
      if (valueLength > BigInt(Number.MAX_SAFE_INTEGER) ||
        valueLength !== BigInt(rowEnd - offset)) {
        throw new LanceError('CORRUPT_FILE', 'Planar variable length does not match its row index');
      }
      const encoded = bytes.subarray(offset, rowEnd);
      const value = await decodeVariablePackedField(reader, field, descriptor, encoded) as LancePrimitiveValue;
      totalValueBytes += BigInt(typeof value === 'string'
        ? new TextEncoder().encode(value).byteLength
        : (value as Uint8Array).byteLength);
      if (totalValueBytes > (expectedOffsetBits === 32 ? 0x7fff_ffffn : 0x7fff_ffff_ffff_ffffn)) {
        throw new LanceError('CORRUPT_FILE', 'Planar variable values exceed the Arrow offset limit');
      }
      items.push({
        repetitionLevel: 0,
        definitionLevel: 0,
        value,
      });
      offset = rowEnd;
    }
    if (offset !== bytes.byteLength) {
      throw new LanceError('CORRUPT_FILE', 'Planar variable page contains unclaimed data bytes');
    }
    return { numRows: page.numRows, layers: layout.layers, items };
  }

  if (bitsPerOffset !== undefined || bitsPerValue === undefined) {
    throw new LanceError('CORRUPT_FILE', 'Planar fixed-width scalar values use variable-width addressing');
  }

  const encodingVariants = readProtoFields(compression).filter((field) => field.number >= 1 && field.number <= 20);
  if (encodingVariants.length !== 1 || encodingVariants[0]!.number !== 1) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Planar zipped values must use plain Flat encoding');
  }
  const flatFields = readProtoFields(asBytes(encodingVariants[0]!, 'planar Flat encoding'));
  let flatBits: bigint | undefined;
  let hasFlatDataCompression = false;
  for (const field of flatFields) {
    if (field.number === 1) flatBits = asInteger(field, 'planar Flat value width');
    else if (field.number === 2) hasFlatDataCompression = true;
  }
  const expectedBits = logicalType === 'bool' ? 8 : primitiveBitWidth(logicalType);
  if (hasFlatDataCompression) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Planar zipped Flat buffer compression is not supported');
  }
  if (bitsPerValue !== BigInt(expectedBits) || flatBits !== BigInt(expectedBits) ||
    expectedBits % 8 !== 0) {
    throw new LanceError('CORRUPT_FILE', 'Planar Flat value width does not match the primitive field');
  }
  if (page.buffers.length !== 1) {
    throw new LanceError('CORRUPT_FILE', 'Planar fixed-width zipped page must contain one value buffer');
  }
  const buffers = await reader.readPageBuffers(columnIndex, pageIndex);
  const bytes = buffers[0]!;
  const rowCount = Number(page.numRows);
  const valueWidth = expectedBits / 8;
  const controlWordBytes = fullZipControlWordBytes(expectedDefinitionBits);
  const rowStride = controlWordBytes + valueWidth;
  const expectedLength = rowCount * rowStride;
  const legacyPaddingLength = rowCount * (valueWidth + 1);
  if (!Number.isSafeInteger(expectedLength) || !Number.isSafeInteger(legacyPaddingLength)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Planar zipped page is too large for this runtime');
  }
  const legacyPadding = controlWordBytes === 0 && bytes.byteLength === legacyPaddingLength &&
    bytes.byteLength !== expectedLength;
  if (bytes.byteLength !== expectedLength && !legacyPadding) {
    throw new LanceError('CORRUPT_FILE', 'Planar zipped buffer length does not match its row count');
  }
  const items: LancePrimitiveLevelItem[] = [];
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const definitionMask = expectedDefinitionBits === 0
    ? 0n
    : (1n << BigInt(expectedDefinitionBits)) - 1n;
  const maxDefinition = BigInt(maxDefinitionLevel(layout.layers));
  let offset = 0;
  for (let row = 0; row < rowCount; row += 1) {
    if (legacyPadding) {
      if (bytes[offset] !== 0) {
        throw new LanceError('CORRUPT_FILE', 'Planar zipped row padding must be zero');
      }
      offset += 1;
    }
    let controlWord = 0n;
    if (controlWordBytes === 1) controlWord = BigInt(view.getUint8(offset));
    else if (controlWordBytes === 2) controlWord = BigInt(view.getUint16(offset, true));
    else if (controlWordBytes === 4) controlWord = BigInt(view.getUint32(offset, true));
    offset += controlWordBytes;
    const definition = Number(controlWord & definitionMask);
    if ((controlWord >> BigInt(expectedDefinitionBits)) !== 0n || BigInt(definition) > maxDefinition) {
      throw new LanceError('CORRUPT_FILE', 'Planar control word contains an invalid definition level');
    }
    if (offset + valueWidth > bytes.byteLength) {
      throw new LanceError('CORRUPT_FILE', 'Planar zipped value frame is truncated');
    }
    const valueBytes = bytes.subarray(offset, offset + valueWidth);
    offset += valueWidth;
    const value = definition === 0
      ? logicalType === 'bool' ? valueBytes[0] !== 0 : decodeScalar(valueBytes, 0, logicalType)
      : layout.layers[0] === 3 && definition === 1 ? null : undefined;
    items.push({ repetitionLevel: 0, definitionLevel: definition, value });
  }
  if (offset !== bytes.byteLength) {
    throw new LanceError('CORRUPT_FILE', 'Planar zipped buffer has trailing bytes');
  }
  return { numRows: page.numRows, layers: layout.layers, items };
}

function* miniBlockValues(decoded: LancePrimitiveLevelPage): Iterable<LancePrimitiveValue> {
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

interface FullZipFixedSizeListEncoding {
  readonly layers: readonly MiniBlockFixedSizeListLayer[];
  readonly leafKind: 'flat' | 'constant';
  readonly leafEncoding: Uint8Array;
}

interface FullZipPackedFixedSizeListLayout {
  readonly encoding: FullZipFixedSizeListEncoding;
  readonly dimensions: readonly number[];
  readonly itemType: string;
  readonly rowBytes: number;
}

interface FullZipValueLayout {
  readonly bitsPerValue: number;
  readonly numItems: bigint;
  readonly layers: readonly LanceRepDefLayer[];
  readonly fixedSizeList: FullZipFixedSizeListEncoding | undefined;
}

interface VariablePackedStructFieldEncoding {
  readonly kind: 'fixed' | 'variable';
  readonly bits: number;
  readonly valueEncoding: Uint8Array;
  readonly children?: readonly VariablePackedStructFieldEncoding[];
}

interface FullZipVariablePackedStructLayout {
  readonly bitsPerOffset: 32 | 64;
  readonly numItems: bigint;
  readonly numVisibleItems: bigint;
  readonly repetitionBits: number;
  readonly definitionBits: number;
  readonly maxRepetition: number;
  readonly maxVisibleDefinition: number;
  readonly layers: readonly LanceRepDefLayer[];
  readonly fields: readonly VariablePackedStructFieldEncoding[];
}

interface DecodedFullZipPackedStructRows {
  readonly values: readonly (LancePackedStructValue | null)[];
  readonly items: readonly LancePrimitiveLevelItem[];
  readonly numRows: bigint;
  readonly repetitions: readonly number[];
  readonly definitionLevels: readonly number[];
  readonly layers: readonly LanceRepDefLayer[];
}

function assertNullConstantEncoding(bytes: Uint8Array, label: string): void {
  if (readProtoFields(bytes).some((field) => field.number === 1)) {
    throw new LanceError('UNSUPPORTED_FEATURE', `${label} constant leaves must represent all-null values`);
  }
}

function decodePlanarConstantScalar(
  bytes: Uint8Array,
  logicalType: string,
  label: string,
): LancePrimitiveValue {
  let scalar: Uint8Array | undefined;
  for (const field of readProtoFields(bytes)) {
    if (field.number === 1) scalar = asBytes(field, `${label} Constant scalar`);
  }
  if (scalar === undefined) return null;
  if (isVariableWidthType(logicalType) || logicalType === 'null' ||
    scalar.byteLength !== primitiveByteWidth(logicalType) ||
    (logicalType === 'bool' && scalar[0]! > 1)) {
    throw new LanceError('CORRUPT_FILE', `${label} Constant scalar does not match its FixedSizeList leaf type`);
  }
  return decodeScalar(scalar, 0, logicalType);
}

function parseFullZipFixedSizeListEncoding(bytes: Uint8Array): FullZipFixedSizeListEncoding {
  const layers: MiniBlockFixedSizeListLayer[] = [];
  let descriptor = bytes;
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
      throw new LanceError('CORRUPT_FILE', 'Full-zip FixedSizeList value descriptor is incomplete');
    }
    layers.push({ dimension: Number(dimension), hasValidity });
    const childVariants = readProtoFields(values).filter((field) => field.number >= 1 && field.number <= 13);
    if (childVariants.length !== 1) {
      throw new LanceError('CORRUPT_FILE', 'Full-zip FixedSizeList child encoding must contain exactly one variant');
    }
    if (childVariants[0]!.number === 11) {
      descriptor = asBytes(childVariants[0]!, 'nested full-zip FixedSizeList value encoding');
      continue;
    }
    if (childVariants[0]!.number !== 1 && childVariants[0]!.number !== 3) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Full-zip FixedSizeList leaves must use Flat or Constant encoding');
    }
    const leafEncoding = asBytes(childVariants[0]!, 'full-zip FixedSizeList leaf encoding');
    if (childVariants[0]!.number === 3) assertNullConstantEncoding(leafEncoding, 'Full-zip FixedSizeList');
    return {
      layers,
      leafKind: childVariants[0]!.number === 1 ? 'flat' : 'constant',
      leafEncoding,
    };
  }
  throw new LanceError('CORRUPT_FILE', 'Full-zip FixedSizeList value descriptor is too deeply nested');
}

function fullZipPackedFixedSizeListLayout(
  field: LancePackedStructField,
  compression: Uint8Array,
  depth = 0,
): FullZipPackedFixedSizeListLayout {
  if (depth > 8) {
    throw new LanceError('CORRUPT_FILE', 'PackedStruct FixedSizeList compression is too deeply nested');
  }
  const variant = encodingVariant(compression, `PackedStruct FixedSizeList field ${field.name} encoding`);
  if (variant.number === 10) {
    let innerCompression: Uint8Array | undefined;
    let innerValues: Uint8Array | undefined;
    for (const detail of readProtoFields(variant.value)) {
      if (detail.number === 1) innerCompression = asBytes(detail, 'PackedStruct FixedSizeList General compression');
      else if (detail.number === 3) innerValues = asBytes(detail, 'PackedStruct FixedSizeList General values');
    }
    if (innerCompression === undefined || innerValues === undefined) {
      throw new LanceError('CORRUPT_FILE', 'PackedStruct FixedSizeList General encoding is incomplete');
    }
    parseLanceBufferCompression(innerCompression, 'PackedStruct FixedSizeList General encoding');
    return fullZipPackedFixedSizeListLayout(field, innerValues, depth + 1);
  }
  if (variant.number !== 11 || !field.logicalType.startsWith('fixed_size_list:')) {
    throw new LanceError('UNSUPPORTED_FEATURE', `PackedStruct FixedSizeList field ${field.name} requires FixedSizeList encoding`);
  }
  const encoding = parseFullZipFixedSizeListEncoding(variant.value);
  const schema = fixedSizeListShape(field.logicalType);
  if (encoding.layers.length !== schema.dimensions.length ||
      encoding.layers.some((layer, index) => layer.dimension !== schema.dimensions[index])) {
    throw new LanceError('CORRUPT_FILE', `PackedStruct FixedSizeList dimensions do not match field ${field.name}`);
  }
  const itemNullability = field.fixedSizeListItemNullability ?? new Array<boolean>(schema.dimensions.length).fill(true);
  if (itemNullability.length !== schema.dimensions.length) {
    throw new LanceError('CORRUPT_FILE', `PackedStruct FixedSizeList item nullability does not match field ${field.name}`);
  }
  if (schema.itemType === 'null' && encoding.leafKind !== 'constant') {
    throw new LanceError('CORRUPT_FILE', `PackedStruct FixedSizeList Null leaves must use Constant encoding`);
  }
  let childCount = 1;
  let validityBytes = 0;
  for (const layer of encoding.layers) {
    childCount *= layer.dimension;
    if (!Number.isSafeInteger(childCount)) {
      throw new LanceError('UNSUPPORTED_FEATURE', `PackedStruct FixedSizeList field ${field.name} exceeds the runtime size limit`);
    }
    if (layer.hasValidity) validityBytes += Math.ceil(childCount / 8);
  }
  let leafBytes = 0;
  if (encoding.leafKind === 'flat') {
    const leafBits = primitiveBitWidth(schema.itemType);
    if (flatCompression(encoding.leafEncoding, leafBits) !== undefined) {
      throw new LanceError('UNSUPPORTED_FEATURE', `Compressed PackedStruct FixedSizeList leaves are not supported for field ${field.name}`);
    }
    if (schema.itemType === 'bool') {
      if (childCount % 8 !== 0) {
        throw new LanceError('CORRUPT_FILE', 'Full-zip boolean FixedSizeList dimensions must be byte aligned');
      }
      leafBytes = childCount / 8;
    } else {
      leafBytes = childCount * primitiveByteWidth(schema.itemType);
    }
  } else if (!encoding.layers.at(-1)!.hasValidity || !itemNullability.at(-1)) {
    throw new LanceError('CORRUPT_FILE', 'Constant null FixedSizeList leaves require nullable item validity');
  }
  const rowBytes = validityBytes + leafBytes;
  if (!Number.isSafeInteger(rowBytes) || rowBytes <= 0) {
    throw new LanceError('UNSUPPORTED_FEATURE', `PackedStruct FixedSizeList field ${field.name} has an invalid row width`);
  }
  return { encoding, dimensions: schema.dimensions, itemType: schema.itemType, rowBytes };
}

function decodeFullZipPackedFixedSizeListValue(
  field: LancePackedStructField,
  descriptor: VariablePackedStructFieldEncoding,
  encoded: Uint8Array,
): LanceFixedSizeListValue {
  const layout = fullZipPackedFixedSizeListLayout(field, descriptor.valueEncoding);
  if (descriptor.kind !== 'fixed' || descriptor.bits !== layout.rowBytes * 8 ||
      encoded.byteLength !== layout.rowBytes) {
    throw new LanceError('CORRUPT_FILE', `PackedStruct FixedSizeList width does not match field ${field.name}`);
  }
  const validityByLayer: Array<readonly boolean[] | undefined> = [];
  let offset = 0;
  for (const [index, layer] of layout.encoding.layers.entries()) {
    const childCount = layout.dimensions.slice(0, index + 1)
      .reduce((count, dimension) => count * dimension, 1);
    if (!layer.hasValidity) {
      validityByLayer.push(undefined);
      continue;
    }
    const byteLength = Math.ceil(childCount / 8);
    const validity = decodePlanarFixedSizeListValidity(
      encoded.subarray(offset, offset + byteLength),
      childCount,
      'PackedStruct FullZip FixedSizeList',
    );
    if (!(field.fixedSizeListItemNullability?.[index] ?? true) && validity.some((valid) => !valid)) {
      throw new LanceError('CORRUPT_FILE', `PackedStruct FixedSizeList contains a null for non-nullable items in field ${field.name}`);
    }
    validityByLayer.push(validity);
    offset += byteLength;
  }
  const leafValidity = validityByLayer.at(-1);
  if (layout.encoding.leafKind === 'constant' && leafValidity?.some(Boolean)) {
    throw new LanceError('CORRUPT_FILE', 'Constant null FixedSizeList leaf has a valid item');
  }
  const itemCount = layout.dimensions.reduce((count, dimension) => count * dimension, 1);
  const items: LancePrimitiveValue[] = [];
  if (layout.encoding.leafKind === 'constant') {
    for (let item = 0; item < itemCount; item += 1) items.push(null);
  } else if (layout.itemType === 'bool') {
    for (let item = 0; item < itemCount; item += 1) {
      items.push((encoded[offset + Math.floor(item / 8)]! & (1 << (item % 8))) !== 0);
    }
  } else {
    const width = primitiveByteWidth(layout.itemType);
    for (let item = 0; item < itemCount; item += 1) {
      items.push(decodeScalar(encoded, offset + item * width, layout.itemType));
    }
  }
  return assemblePlanarFixedSizeListValues(items, 1, layout.encoding.layers, validityByLayer)[0] as LanceFixedSizeListValue;
}

function fullZipValueLayout(bytes: Uint8Array): FullZipValueLayout {
  let bitsRep = 0n;
  let bitsDef = 0n;
  let bitsPerValue: bigint | undefined;
  let numItems: bigint | undefined;
  let numVisibleItems: bigint | undefined;
  let valueCompression: Uint8Array | undefined;
  const layers: bigint[] = [];
  for (const field of readProtoFields(bytes)) {
    if (field.number === 1) bitsRep = asInteger(field, 'full-zip repetition width');
    else if (field.number === 2) bitsDef = asInteger(field, 'full-zip definition width');
    else if (field.number === 3) bitsPerValue = asInteger(field, 'full-zip value width');
    else if (field.number === 4) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Variable-width full-zip pages are not supported');
    } else if (field.number === 5) numItems = asInteger(field, 'full-zip item count');
    else if (field.number === 6) numVisibleItems = asInteger(field, 'full-zip visible item count');
    else if (field.number === 7) valueCompression = asBytes(field, 'full-zip value encoding');
    else if (field.number === 8) layers.push(...(field.wireType === 2
      ? readPackedVarints(asBytes(field, 'full-zip structural layers'))
      : [asInteger(field, 'full-zip structural layer')]));
  }
  if (layers.some((layer) => layer < 1n || layer > 6n)) {
    throw new LanceError('CORRUPT_FILE', 'Full-zip page has invalid structural layers');
  }
  if (bitsRep !== 0n || bitsDef !== 0n || layers.some((layer) => layer !== 1n)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Nullable or nested full-zip pages need structural decoding');
  }
  if (numItems !== numVisibleItems) {
    throw new LanceError('CORRUPT_FILE', 'Full-zip item counts are inconsistent');
  }
  if (valueCompression === undefined || bitsPerValue === undefined || numItems === undefined) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Full-zip page does not have fixed-width values');
  }
  const compressions = readProtoFields(valueCompression)
    .filter((field) => field.number >= 1 && field.number <= 13);
  if (compressions.length !== 1) {
    throw new LanceError('CORRUPT_FILE', 'Full-zip value encoding must contain exactly one variant');
  }
  let fixedSizeList: FullZipFixedSizeListEncoding | undefined;
  if (compressions[0]!.number === 1) {
    if (bitsPerValue <= 0n || bitsPerValue > 0xffff_ffffn) {
      throw new LanceError('CORRUPT_FILE', 'Full-zip scalar value width is invalid');
    }
    flatCompression(asBytes(compressions[0]!, 'flat value encoding'), Number(bitsPerValue));
  } else if (compressions[0]!.number === 11) {
    fixedSizeList = parseFullZipFixedSizeListEncoding(asBytes(compressions[0]!, 'FixedSizeList value encoding'));
    const legacyZeroWidthNulls = bitsPerValue === 0n &&
      fixedSizeList.leafKind === 'constant' &&
      fixedSizeList.layers.every((layer) => !layer.hasValidity);
    if ((bitsPerValue === 0n && !legacyZeroWidthNulls) ||
        bitsPerValue > BigInt(Number.MAX_SAFE_INTEGER) || bitsPerValue % 8n !== 0n) {
      throw new LanceError('CORRUPT_FILE', 'Full-zip FixedSizeList value width must be byte aligned and addressable');
    }
  } else {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Full-zip value encoding is not flat or FixedSizeList');
  }
  return {
    bitsPerValue: Number(bitsPerValue),
    numItems,
    layers: layers.map((layer) => Number(layer) as LanceRepDefLayer),
    fixedSizeList,
  };
}

interface FullZipPerValueScalarLayout {
  readonly bitsPerOffset: 32 | 64;
  readonly bitsPerValue?: number;
  readonly numItems: bigint;
  readonly numVisibleItems: bigint;
  readonly valueEncoding: Uint8Array;
  readonly repetitionBits: number;
  readonly definitionBits: number;
  readonly maxRepetition: number;
  readonly maxVisibleDefinition: number;
  readonly nullable: boolean;
  readonly layers: readonly LanceRepDefLayer[];
}

function validateFullZipGeneralScalarEncoding(
  bytes: Uint8Array,
  logicalType: string,
  depth = 0,
): void {
  if (depth > 8) {
    throw new LanceError('CORRUPT_FILE', 'FullZip General encoding is too deeply nested');
  }
  const variant = encodingVariant(bytes, 'FullZip scalar value encoding');
  if (variant.number === 10) {
    let compression: Uint8Array | undefined;
    let values: Uint8Array | undefined;
    for (const detail of readProtoFields(variant.value)) {
      if (detail.number === 1) compression = asBytes(detail, 'FullZip General compression');
      else if (detail.number === 3) values = asBytes(detail, 'FullZip General values');
    }
    if (compression === undefined || values === undefined) {
      throw new LanceError('CORRUPT_FILE', 'FullZip General encoding is incomplete');
    }
    parseLanceBufferCompression(compression, 'FullZip General encoding');
    validateFullZipGeneralScalarEncoding(values, logicalType, depth + 1);
    return;
  }
  if (variant.number === 11 && logicalType.startsWith('fixed_size_list:')) {
    const encoding = parseFullZipFixedSizeListEncoding(variant.value);
    const schema = fixedSizeListShape(logicalType);
    if (encoding.layers.length !== schema.dimensions.length ||
        encoding.layers.some((layer, index) => layer.dimension !== schema.dimensions[index])) {
      throw new LanceError('CORRUPT_FILE', 'FullZip General FixedSizeList dimensions do not match the schema');
    }
    if (schema.itemType === 'bool' && encoding.leafKind === 'flat' &&
        schema.dimensions.reduce((count, dimension) => count * dimension, 1) % 8 !== 0) {
      throw new LanceError('CORRUPT_FILE', 'FullZip boolean FixedSizeList dimensions must be byte aligned');
    }
    return;
  }
  if (variant.number !== 1) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'FullZip General values must wrap Flat or FixedSizeList encoding');
  }
  if (logicalType.startsWith('fixed_size_list:')) {
    throw new LanceError('CORRUPT_FILE', 'FullZip FixedSizeList General values need a FixedSizeList descriptor');
  }
  const bits = logicalType === 'bool' ? 8 : primitiveBitWidth(logicalType);
  flatCompression(variant.value, bits);
}

function fullZipGeneralScalarLayout(
  bytes: Uint8Array,
  logicalType: string,
): FullZipPerValueScalarLayout | undefined {
  let bitsRep = 0n;
  let bitsDef = 0n;
  let bitsPerValue: bigint | undefined;
  let bitsPerOffset: bigint | undefined;
  let numItems: bigint | undefined;
  let numVisibleItems: bigint | undefined;
  let valueCompression: Uint8Array | undefined;
  const layers: bigint[] = [];
  for (const field of readProtoFields(bytes)) {
    if (field.number === 1) bitsRep = asInteger(field, 'full-zip repetition width');
    else if (field.number === 2) bitsDef = asInteger(field, 'full-zip definition width');
    else if (field.number === 3) bitsPerValue = asInteger(field, 'full-zip value width');
    else if (field.number === 4) bitsPerOffset = asInteger(field, 'full-zip offset width');
    else if (field.number === 5) numItems = asInteger(field, 'full-zip item count');
    else if (field.number === 6) numVisibleItems = asInteger(field, 'full-zip visible item count');
    else if (field.number === 7) valueCompression = asBytes(field, 'full-zip value encoding');
    else if (field.number === 8) layers.push(...(field.wireType === 2
      ? readPackedVarints(asBytes(field, 'full-zip structural layers'))
      : [asInteger(field, 'full-zip structural layer')]));
  }
  if (valueCompression === undefined) {
    throw new LanceError('CORRUPT_FILE', 'FullZip page has no value encoding');
  }
  const variant = encodingVariant(valueCompression, 'FullZip value encoding');
  if (variant.number !== 10 || (isVariableWidthType(logicalType) &&
      !logicalType.startsWith('fixed_size_list:'))) return undefined;
  if (logicalType === 'null') throw new LanceError('UNSUPPORTED_FEATURE', 'FullZip General null scalars are not supported');
  if (layers.some((layer) => layer < 1n || layer > 6n)) {
    throw new LanceError('CORRUPT_FILE', 'FullZip General scalar page has invalid structural layers');
  }
  const typedLayers = layers.map((layer) => Number(layer) as LanceRepDefLayer);
  const maxDefinition = maxDefinitionLevel(typedLayers);
  const expectedDefinitionBits = maxDefinition === 0 ? 0 : Math.ceil(Math.log2(maxDefinition + 1));
  const maxRepetition = typedLayers.filter(isListRepDefLayer).length;
  const expectedRepetitionBits = maxRepetition === 0 ? 0 : Math.ceil(Math.log2(maxRepetition + 1));
  if (bitsRep !== BigInt(expectedRepetitionBits) || bitsDef !== BigInt(expectedDefinitionBits)) {
    throw new LanceError('CORRUPT_FILE', 'FullZip General repetition or definition width does not match its structural layers');
  }
  if (bitsPerValue !== undefined || (bitsPerOffset !== 32n && bitsPerOffset !== 64n)) {
    throw new LanceError('CORRUPT_FILE', 'FullZip General scalar pages require 32-bit or 64-bit offsets');
  }
  if (numItems === undefined || numVisibleItems === undefined || numVisibleItems > numItems) {
    throw new LanceError('CORRUPT_FILE', 'FullZip General scalar item counts are inconsistent');
  }
  validateFullZipGeneralScalarEncoding(valueCompression, logicalType);
  return {
    bitsPerOffset: Number(bitsPerOffset) as 32 | 64,
    numItems,
    numVisibleItems,
    valueEncoding: valueCompression,
    repetitionBits: Number(bitsRep),
    definitionBits: Number(bitsDef),
    maxRepetition,
    maxVisibleDefinition: maxVisibleDefinitionLevel(typedLayers),
    nullable: typedLayers[0] === 3,
    layers: typedLayers,
  };
}

function validateFullZipVariableScalarEncoding(
  bytes: Uint8Array,
  logicalType: string,
  depth = 0,
): void {
  if (depth > 8) {
    throw new LanceError('CORRUPT_FILE', 'FullZip variable encoding is too deeply nested');
  }
  const variant = encodingVariant(bytes, 'FullZip variable value encoding');
  if (variant.number === 10) {
    let compression: Uint8Array | undefined;
    let values: Uint8Array | undefined;
    for (const detail of readProtoFields(variant.value)) {
      if (detail.number === 1) compression = asBytes(detail, 'FullZip General compression');
      else if (detail.number === 3) values = asBytes(detail, 'FullZip General values');
    }
    if (compression === undefined || values === undefined) {
      throw new LanceError('CORRUPT_FILE', 'FullZip General encoding is incomplete');
    }
    parseLanceBufferCompression(compression, 'FullZip General encoding');
    validateFullZipVariableScalarEncoding(values, logicalType, depth + 1);
    return;
  }
  if (variant.number === 2) {
    let offsets: Uint8Array | undefined;
    let valuesCompression: Uint8Array | undefined;
    for (const detail of readProtoFields(variant.value)) {
      if (detail.number === 1) offsets = asBytes(detail, 'FullZip variable offsets encoding');
      else if (detail.number === 2) valuesCompression = asBytes(detail, 'FullZip variable values compression');
    }
    if (offsets === undefined) {
      throw new LanceError('CORRUPT_FILE', 'FullZip Variable encoding has no offsets descriptor');
    }
    const offsetVariant = encodingVariant(offsets, 'FullZip variable offsets descriptor');
    if (offsetVariant.number !== 1 || flatCompression(offsetVariant.value, variableOffsetBits(logicalType)) !== undefined) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'FullZip Variable offsets must use plain Flat encoding');
    }
    if (valuesCompression !== undefined) {
      parseLanceBufferCompression(valuesCompression, 'FullZip Variable values');
    }
    return;
  }
  if (variant.number === 6) {
    let symbolTable: Uint8Array | undefined;
    let values: Uint8Array | undefined;
    for (const detail of readProtoFields(variant.value)) {
      if (detail.number === 1) symbolTable = asBytes(detail, 'FullZip FSST symbol table');
      else if (detail.number === 2) values = asBytes(detail, 'FullZip FSST values encoding');
    }
    if (symbolTable === undefined || values === undefined) {
      throw new LanceError('CORRUPT_FILE', 'FullZip FSST encoding is incomplete');
    }
    parseFsstSymbolTable(symbolTable);
    const valuesVariant = encodingVariant(values, 'FullZip FSST values encoding');
    if (valuesVariant.number !== 2) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'FullZip FSST values must use Variable encoding');
    }
    validateFullZipVariableScalarEncoding(values, logicalType, depth + 1);
    return;
  }
  throw new LanceError('UNSUPPORTED_FEATURE', 'FullZip variable scalar values must use Variable, FSST, or General encoding');
}

function validatePlanarVariableScalarEncoding(
  bytes: Uint8Array,
  logicalType: string,
  depth = 0,
): void {
  if (depth > 8) {
    throw new LanceError('CORRUPT_FILE', 'Planar variable encoding is too deeply nested');
  }
  const variant = planarEncodingVariant(bytes, 'Planar variable value encoding');
  if (variant.number === 10) {
    let compression: Uint8Array | undefined;
    let values: Uint8Array | undefined;
    for (const detail of readProtoFields(variant.value)) {
      if (detail.number === 1) compression = asBytes(detail, 'Planar General compression');
      else if (detail.number === 3) values = asBytes(detail, 'Planar General values');
    }
    if (compression === undefined || values === undefined) {
      throw new LanceError('CORRUPT_FILE', 'Planar General variable encoding is incomplete');
    }
    parseLanceBufferCompression(compression, 'Planar General variable encoding');
    validatePlanarVariableScalarEncoding(values, logicalType, depth + 1);
    return;
  }
  if (variant.number === 6) {
    let symbolTable: Uint8Array | undefined;
    let values: Uint8Array | undefined;
    for (const detail of readProtoFields(variant.value)) {
      if (detail.number === 1) symbolTable = asBytes(detail, 'Planar FSST symbol table');
      else if (detail.number === 2) values = asBytes(detail, 'Planar FSST values encoding');
    }
    if (symbolTable === undefined || values === undefined) {
      throw new LanceError('CORRUPT_FILE', 'Planar FSST variable encoding is incomplete');
    }
    parseFsstSymbolTable(symbolTable);
    const valuesVariant = planarEncodingVariant(values, 'Planar FSST values encoding');
    if (valuesVariant.number !== 2) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Planar FSST values must use Variable encoding');
    }
    validatePlanarVariableScalarEncoding(values, logicalType, depth + 1);
    return;
  }
  if (variant.number === 2) {
    let offsets: Uint8Array | undefined;
    let valuesCompression: Uint8Array | undefined;
    for (const detail of readProtoFields(variant.value)) {
      if (detail.number === 1) offsets = asBytes(detail, 'Planar Variable offsets encoding');
      else if (detail.number === 2) valuesCompression = asBytes(detail, 'Planar Variable value compression');
    }
    if (offsets === undefined) {
      throw new LanceError('CORRUPT_FILE', 'Planar Variable encoding has no offsets descriptor');
    }
    if (valuesCompression !== undefined) {
      throw new LanceError('CORRUPT_FILE', 'Planar Variable value buffers cannot have direct buffer compression');
    }
    const offsetVariant = planarEncodingVariant(offsets, 'Planar Variable offsets descriptor');
    if (offsetVariant.number !== 1 ||
      flatCompression(offsetVariant.value, variableOffsetBits(logicalType)) !== undefined) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Planar Variable offsets must use plain Flat encoding');
    }
    return;
  }
  throw new LanceError('UNSUPPORTED_FEATURE', 'Planar variable scalar values must use Variable, FSST, or General encoding');
}

function isPlanarFixedLengthVariableType(logicalType: string): boolean {
  return logicalType === 'string' || logicalType === 'large_string' ||
    logicalType === 'binary' || logicalType === 'large_binary';
}

function planarHasRangeVariableOffset(encoding: Uint8Array): boolean {
  const variable = planarEncodingVariant(encoding, 'Planar fixed-length Variable encoding');
  if (variable.number !== 2) return false;
  let offsetsEncoding: Uint8Array | undefined;
  for (const field of readProtoFields(variable.value)) {
    if (field.number === 1) offsetsEncoding = asBytes(field, 'Planar fixed-length Variable offsets');
  }
  return offsetsEncoding !== undefined &&
    planarEncodingVariant(offsetsEncoding, 'Planar fixed-length Variable offsets').number === 14;
}

function planarRangeVariableByteLength(encoding: Uint8Array, logicalType: string): number {
  if (!isPlanarFixedLengthVariableType(logicalType)) {
    throw new LanceError('CORRUPT_FILE', 'Fixed-length Variable values require a string or binary field');
  }
  const variable = planarEncodingVariant(encoding, 'Planar fixed-length Variable encoding');
  if (variable.number !== 2) {
    throw new LanceError('CORRUPT_FILE', 'Fixed-length zipped values must use Variable encoding');
  }
  let offsetsEncoding: Uint8Array | undefined;
  let hasValueCompression = false;
  for (const field of readProtoFields(variable.value)) {
    if (field.number === 1) offsetsEncoding = asBytes(field, 'Planar fixed-length Variable offsets');
    else if (field.number === 2) hasValueCompression = true;
  }
  if (offsetsEncoding === undefined || hasValueCompression) {
    throw new LanceError('CORRUPT_FILE', 'Planar fixed-length Variable descriptor is incomplete or compressed');
  }
  const range = planarEncodingVariant(offsetsEncoding, 'Planar fixed-length Variable offsets');
  if (range.number !== 14) {
    throw new LanceError('CORRUPT_FILE', 'Fixed-length Variable values require Range offsets');
  }
  let offsetBits: bigint | undefined;
  let start = 0n;
  let step: bigint | undefined;
  for (const field of readProtoFields(range.value)) {
    if (field.number === 1) offsetBits = asInteger(field, 'Planar fixed-length offset width');
    else if (field.number === 2) start = asInteger(field, 'Planar fixed-length offset start');
    else if (field.number === 3) step = asInteger(field, 'Planar fixed-length offset step');
  }
  if (offsetBits !== BigInt(variableOffsetBits(logicalType)) || start !== 0n || step === undefined ||
    step === 0n || step > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new LanceError('CORRUPT_FILE', 'Planar fixed-length Variable descriptor is invalid');
  }
  return Number(step);
}

function planarFixedLengthVariableByteLength(
  encoding: Uint8Array,
  logicalType: string,
  bitsPerValue: bigint,
): number {
  const itemByteLength = planarRangeVariableByteLength(encoding, logicalType);
  if (BigInt(itemByteLength) * 8n !== bitsPerValue) {
    throw new LanceError('CORRUPT_FILE', 'Planar fixed-length Variable descriptor does not match its row width');
  }
  return itemByteLength;
}

function decodePlanarFixedLengthVariableScalar(
  encoded: Uint8Array,
  logicalType: string,
): LancePrimitiveValue {
  if (logicalType === 'binary' || logicalType === 'large_binary' || logicalType === 'json') return encoded.slice();
  try {
    return new TextDecoder('utf-8', { fatal: true, ignoreBOM: true }).decode(encoded);
  } catch (error) {
    throw new LanceError('CORRUPT_FILE', 'Planar fixed-length string contains invalid UTF-8', { cause: error });
  }
}

function decodePlanarFixedLengthVariableItems(
  encoding: Uint8Array,
  logicalType: string,
  bitsPerValue: bigint,
  numItems: bigint,
  bytes: Uint8Array,
): readonly LancePrimitiveValue[] {
  if (numItems > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Planar fixed-length Variable item count is too large for this runtime');
  }
  const itemByteLength = planarFixedLengthVariableByteLength(encoding, logicalType, bitsPerValue);
  const expectedByteLength = numItems * BigInt(itemByteLength);
  const maxOffset = variableOffsetBits(logicalType) === 32
    ? 0x7fff_ffffn
    : 0x7fff_ffff_ffff_ffffn;
  if (expectedByteLength > BigInt(Number.MAX_SAFE_INTEGER) ||
    expectedByteLength > maxOffset || expectedByteLength !== BigInt(bytes.byteLength)) {
    throw new LanceError('CORRUPT_FILE', 'Planar fixed-length Variable buffer does not match its rows or Arrow offset limit');
  }
  return Array.from({ length: Number(numItems) }, (_, index) => {
    const start = index * itemByteLength;
    return decodePlanarFixedLengthVariableScalar(bytes.subarray(start, start + itemByteLength), logicalType);
  });
}

function fullZipVariableScalarLayout(
  bytes: Uint8Array,
  logicalType: string,
): FullZipPerValueScalarLayout | undefined {
  let bitsRep = 0n;
  let bitsDef = 0n;
  let bitsPerValue: bigint | undefined;
  let bitsPerOffset: bigint | undefined;
  let numItems: bigint | undefined;
  let numVisibleItems: bigint | undefined;
  let valueCompression: Uint8Array | undefined;
  const layers: bigint[] = [];
  for (const field of readProtoFields(bytes)) {
    if (field.number === 1) bitsRep = asInteger(field, 'full-zip repetition width');
    else if (field.number === 2) bitsDef = asInteger(field, 'full-zip definition width');
    else if (field.number === 3) bitsPerValue = asInteger(field, 'full-zip value width');
    else if (field.number === 4) bitsPerOffset = asInteger(field, 'full-zip offset width');
    else if (field.number === 5) numItems = asInteger(field, 'full-zip item count');
    else if (field.number === 6) numVisibleItems = asInteger(field, 'full-zip visible item count');
    else if (field.number === 7) valueCompression = asBytes(field, 'full-zip value encoding');
    else if (field.number === 8) layers.push(...(field.wireType === 2
      ? readPackedVarints(asBytes(field, 'full-zip structural layers'))
      : [asInteger(field, 'full-zip structural layer')]));
  }
  if (valueCompression === undefined) {
    throw new LanceError('CORRUPT_FILE', 'FullZip page has no value encoding');
  }
  const variant = encodingVariant(valueCompression, 'FullZip value encoding');
  if (!isVariableWidthType(logicalType) ||
      (variant.number !== 2 && variant.number !== 6 && variant.number !== 10)) return undefined;
  if (layers.some((layer) => layer < 1n || layer > 6n)) {
    throw new LanceError('CORRUPT_FILE', 'FullZip variable scalar page has invalid structural layers');
  }
  const typedLayers = layers.map((layer) => Number(layer) as LanceRepDefLayer);
  const maxDefinition = maxDefinitionLevel(typedLayers);
  const expectedDefinitionBits = maxDefinition === 0 ? 0 : Math.ceil(Math.log2(maxDefinition + 1));
  const maxRepetition = typedLayers.filter(isListRepDefLayer).length;
  const expectedRepetitionBits = maxRepetition === 0 ? 0 : Math.ceil(Math.log2(maxRepetition + 1));
  if (bitsRep !== BigInt(expectedRepetitionBits) || bitsDef !== BigInt(expectedDefinitionBits)) {
    throw new LanceError('CORRUPT_FILE', 'FullZip repetition or definition width does not match its structural layers');
  }
  if (bitsPerValue !== undefined || (bitsPerOffset !== 32n && bitsPerOffset !== 64n)) {
    throw new LanceError('CORRUPT_FILE', 'FullZip variable scalar pages require 32-bit or 64-bit offsets');
  }
  if (bitsPerOffset !== BigInt(variableOffsetBits(logicalType))) {
    throw new LanceError('CORRUPT_FILE', 'FullZip offset width does not match the field type');
  }
  if (numItems === undefined || numVisibleItems === undefined || numVisibleItems > numItems) {
    throw new LanceError('CORRUPT_FILE', 'FullZip variable scalar item counts are inconsistent');
  }
  validateFullZipVariableScalarEncoding(valueCompression, logicalType);
  return {
    bitsPerOffset: Number(bitsPerOffset) as 32 | 64,
    numItems,
    numVisibleItems,
    valueEncoding: valueCompression,
    repetitionBits: Number(bitsRep),
    definitionBits: Number(bitsDef),
    maxRepetition,
    maxVisibleDefinition: maxVisibleDefinitionLevel(typedLayers),
    nullable: typedLayers[0] === 3,
    layers: typedLayers,
  };
}

function fullZipFlatScalarLayout(
  bytes: Uint8Array,
  logicalType: string,
): FullZipPerValueScalarLayout | undefined {
  if (isVariableWidthType(logicalType) || logicalType === 'null') return undefined;
  let bitsRep = 0n;
  let bitsDef = 0n;
  let bitsPerValue: bigint | undefined;
  let bitsPerOffset: bigint | undefined;
  let numItems: bigint | undefined;
  let numVisibleItems: bigint | undefined;
  let valueCompression: Uint8Array | undefined;
  const layers: bigint[] = [];
  for (const field of readProtoFields(bytes)) {
    if (field.number === 1) bitsRep = asInteger(field, 'full-zip repetition width');
    else if (field.number === 2) bitsDef = asInteger(field, 'full-zip definition width');
    else if (field.number === 3) bitsPerValue = asInteger(field, 'full-zip value width');
    else if (field.number === 4) bitsPerOffset = asInteger(field, 'full-zip offset width');
    else if (field.number === 5) numItems = asInteger(field, 'full-zip item count');
    else if (field.number === 6) numVisibleItems = asInteger(field, 'full-zip visible item count');
    else if (field.number === 7) valueCompression = asBytes(field, 'full-zip value encoding');
    else if (field.number === 8) layers.push(...(field.wireType === 2
      ? readPackedVarints(asBytes(field, 'full-zip structural layers'))
      : [asInteger(field, 'full-zip structural layer')]));
  }
  if (valueCompression === undefined) return undefined;
  const variant = encodingVariant(valueCompression, 'FullZip fixed value encoding');
  const fixedSizeList = logicalType.startsWith('fixed_size_list:');
  if (variant.number !== 1 && !(fixedSizeList && variant.number === 11)) return undefined;
  if (layers.some((layer) => layer < 1n || layer > 6n)) {
    throw new LanceError('CORRUPT_FILE', 'FullZip fixed scalar page has invalid structural layers');
  }
  const typedLayers = layers.map((layer) => Number(layer) as LanceRepDefLayer);
  const maxRepetition = typedLayers.filter(isListRepDefLayer).length;
  const maxDefinition = maxDefinitionLevel(typedLayers);
  if (maxRepetition === 0 && maxDefinition === 0) return undefined;
  const expectedRepetitionBits = maxRepetition === 0 ? 0 : Math.ceil(Math.log2(maxRepetition + 1));
  const expectedDefinitionBits = maxDefinition === 0 ? 0 : Math.ceil(Math.log2(maxDefinition + 1));
  const expectedValueBits = fixedSizeList
    ? fullZipPackedFixedSizeListLayout(
      { name: 'value', logicalType, nullable: typedLayers[0] === 3 }, valueCompression,
    ).rowBytes * 8
    : logicalType === 'bool' ? 8 : primitiveBitWidth(logicalType);
  if (bitsRep !== BigInt(expectedRepetitionBits) || bitsDef !== BigInt(expectedDefinitionBits)) {
    throw new LanceError('CORRUPT_FILE', 'FullZip fixed repetition or definition width does not match its structural layers');
  }
  if (bitsPerValue !== BigInt(expectedValueBits) || bitsPerOffset !== undefined) {
    throw new LanceError('CORRUPT_FILE', 'FullZip fixed value width does not match its field type');
  }
  if (numItems === undefined || numVisibleItems === undefined || numVisibleItems > numItems) {
    throw new LanceError('CORRUPT_FILE', 'FullZip fixed scalar item counts are inconsistent');
  }
  if (!fixedSizeList) flatCompression(variant.value, expectedValueBits);
  return {
    bitsPerOffset: 32,
    bitsPerValue: expectedValueBits,
    numItems,
    numVisibleItems,
    valueEncoding: valueCompression,
    repetitionBits: Number(bitsRep),
    definitionBits: Number(bitsDef),
    maxRepetition,
    maxVisibleDefinition: maxVisibleDefinitionLevel(typedLayers),
    nullable: typedLayers[0] === 3,
    layers: typedLayers,
  };
}

function fullZipControlWordBytes(bits: number): number {
  if (bits === 0) return 0;
  if (bits <= 8) return 1;
  if (bits <= 16) return 2;
  if (bits <= 32) return 4;
  throw new LanceError('UNSUPPORTED_FEATURE', 'FullZip control word is wider than 32 bits');
}

function fixedPackedStructFieldEncoding(
  field: LancePackedStructField,
  depth: number,
): VariablePackedStructFieldEncoding {
  if (depth > 32 || isVariableWidthType(field.logicalType)) {
    throw new LanceError('UNSUPPORTED_FEATURE', `Fixed PackedStruct field ${field.name} is not fixed-width`);
  }
  if (field.logicalType === 'struct') {
    if (field.children === undefined || field.children.length === 0) {
      throw new LanceError('CORRUPT_FILE', `Fixed PackedStruct field ${field.name} has no children`);
    }
    const children = field.children.map((child) => fixedPackedStructFieldEncoding(child, depth + 1));
    const bits = children.reduce((sum, child) => sum + child.bits, 0);
    if (!Number.isSafeInteger(bits) || bits > 0xffff_ffff) {
      throw new LanceError('CORRUPT_FILE', 'Fixed PackedStruct row width exceeds uint32');
    }
    const valueEncoding = encodeProtoBytes(12, concatBytes([
      ...children.map((child) => encodeProtoUint(1, BigInt(child.bits))),
      encodeProtoBytes(2, encodeProtoBytes(1, encodeProtoUint(1, BigInt(bits)))),
    ]));
    return { kind: 'fixed', bits, valueEncoding, children };
  }
  if (field.logicalType.startsWith('fixed_size_list:')) {
    const { dimensions, itemType } = fixedSizeListShape(field.logicalType);
    if (isVariableWidthType(itemType)) {
      throw new LanceError('UNSUPPORTED_FEATURE', `Fixed PackedStruct field ${field.name} has variable-width items`);
    }
    const validity = field.fixedSizeListItemNullability ?? dimensions.map(() => true);
    if (validity.length !== dimensions.length) {
      throw new LanceError('CORRUPT_FILE', `Fixed PackedStruct field ${field.name} has invalid item nullability`);
    }
    let items = 1;
    let bytes = 0;
    for (const [index, dimension] of dimensions.entries()) {
      items *= dimension;
      if (validity[index]) bytes += Math.ceil(items / 8);
    }
    const leafBits = itemType === 'null' ? 0 : primitiveBitWidth(itemType);
    bytes += Math.ceil(items * leafBits / 8);
    const bits = bytes * 8;
    if (!Number.isSafeInteger(bits) || bits <= 0 || bits > 0xffff_ffff) {
      throw new LanceError('CORRUPT_FILE', `Fixed PackedStruct field ${field.name} has an invalid width`);
    }
    let valueEncoding = itemType === 'null'
      ? encodeProtoBytes(3, new Uint8Array(0))
      : encodeProtoBytes(1, encodeProtoUint(1, BigInt(leafBits)));
    for (let index = dimensions.length - 1; index >= 0; index -= 1) {
      valueEncoding = encodeProtoBytes(11, concatBytes([
        encodeProtoUint(1, BigInt(dimensions[index]!)),
        encodeProtoBytes(2, valueEncoding),
        ...(validity[index] ? [encodeProtoUint(3, 1n)] : []),
      ]));
    }
    return { kind: 'fixed', bits, valueEncoding };
  }
  const bits = field.logicalType === 'bool' ? 8 : primitiveBitWidth(field.logicalType);
  return { kind: 'fixed', bits, valueEncoding: encodeProtoBytes(1, encodeProtoUint(1, BigInt(bits))) };
}

function parseFullZipFixedPackedStructFields(
  bytes: Uint8Array,
  fields: readonly LancePackedStructField[],
  depth: number,
): readonly VariablePackedStructFieldEncoding[] {
  const variant = encodingVariant(bytes, 'fixed PackedStruct encoding');
  if (variant.number !== 12) throw new LanceError('CORRUPT_FILE', 'Expected fixed PackedStruct encoding');
  const widths: bigint[] = [];
  let values: Uint8Array | undefined;
  for (const detail of readProtoFields(variant.value)) {
    if (detail.number === 1) {
      if (detail.wireType === 0) widths.push(asInteger(detail, 'PackedStruct field width'));
      else if (detail.wireType === 2) appendValues(widths, readPackedVarints(asBytes(detail, 'PackedStruct field widths')));
      else throw new LanceError('CORRUPT_FILE', 'PackedStruct field width has an invalid wire type');
    } else if (detail.number === 2) values = asBytes(detail, 'PackedStruct values');
  }
  if (values === undefined || widths.length !== fields.length || widths.length === 0 ||
      widths.some((width) => width <= 0n || width > 0xffff_ffffn || width % 8n !== 0n)) {
    throw new LanceError('CORRUPT_FILE', 'PackedStruct fixed field widths are invalid');
  }
  const total = widths.reduce((sum, width) => sum + width, 0n);
  const flat = encodingVariant(values, 'PackedStruct values');
  if (total > 0xffff_ffffn || flat.number !== 1 || flatCompression(flat.value, Number(total)) !== undefined) {
    throw new LanceError('CORRUPT_FILE', 'PackedStruct values must use matching uncompressed Flat encoding');
  }
  return fields.map((field, index) => {
    const descriptor = fixedPackedStructFieldEncoding(field, depth + 1);
    if (BigInt(descriptor.bits) !== widths[index]) {
      throw new LanceError('CORRUPT_FILE', `PackedStruct width does not match field ${field.name}`);
    }
    return descriptor;
  });
}

function parseFullZipVariablePackedStructFields(
  bytes: Uint8Array,
  schemaFields: readonly LancePackedStructField[],
  depth = 0,
): readonly VariablePackedStructFieldEncoding[] {
  if (depth > 32) {
    throw new LanceError('CORRUPT_FILE', 'VariablePackedStruct encoding is too deeply nested');
  }
  const variant = encodingVariant(bytes, 'VariablePackedStruct field encoding');
  if (variant.number !== 13) {
    throw new LanceError('CORRUPT_FILE', 'Packed Struct child must use VariablePackedStruct encoding');
  }
  const fields: VariablePackedStructFieldEncoding[] = [];
  for (const field of readProtoFields(variant.value)) {
    if (field.number !== 1) continue;
    let valueEncoding: Uint8Array | undefined;
    let bitsPerValue: bigint | undefined;
    let bitsPerLength: bigint | undefined;
    for (const detail of readProtoFields(asBytes(field, 'VariablePackedStruct field encoding'))) {
      if (detail.number === 1) valueEncoding = asBytes(detail, 'packed field value encoding');
      else if (detail.number === 2) bitsPerValue = asInteger(detail, 'packed field value width');
      else if (detail.number === 3) bitsPerLength = asInteger(detail, 'packed field length width');
    }
    if (valueEncoding === undefined || (bitsPerValue === undefined) === (bitsPerLength === undefined)) {
      throw new LanceError('CORRUPT_FILE', 'VariablePackedStruct field layout is incomplete');
    }
    const bits = bitsPerValue ?? bitsPerLength!;
    if (bits <= 0n || bits > BigInt(Number.MAX_SAFE_INTEGER) || bits % 8n !== 0n ||
        (bitsPerLength !== undefined && bits !== 32n && bits !== 64n)) {
      throw new LanceError('CORRUPT_FILE', 'VariablePackedStruct field width is invalid');
    }
    fields.push({
      kind: bitsPerValue === undefined ? 'variable' : 'fixed',
      bits: Number(bits),
      valueEncoding,
    });
  }
  if (fields.length === 0 || fields.length !== schemaFields.length) {
    throw new LanceError('CORRUPT_FILE', 'VariablePackedStruct field count does not match the schema');
  }
  for (let index = 0; index < schemaFields.length; index += 1) {
    const field = schemaFields[index]!;
    const encoding = fields[index]!;
    if (field.logicalType !== 'struct') continue;
    const nestedVariant = encodingVariant(encoding.valueEncoding, 'nested PackedStruct encoding');
    if (field.children === undefined || field.children.length === 0 ||
        (nestedVariant.number !== 13 && (nestedVariant.number !== 12 || encoding.kind !== 'fixed'))) {
      throw new LanceError('UNSUPPORTED_FEATURE', `Nested PackedStruct field ${field.name} requires VariablePackedStruct encoding`);
    }
    const children = nestedVariant.number === 12
      ? parseFullZipFixedPackedStructFields(encoding.valueEncoding, field.children, depth + 1)
      : parseFullZipVariablePackedStructFields(encoding.valueEncoding, field.children, depth + 1);
    if (encoding.kind === 'fixed' && (children.some((child) => child.kind !== 'fixed') ||
        children.reduce((sum, child) => sum + child.bits, 0) !== encoding.bits)) {
      throw new LanceError('CORRUPT_FILE', `Nested PackedStruct width does not match field ${field.name}`);
    }
    fields[index] = {
      ...encoding,
      children,
    };
  }
  return fields;
}

function fullZipVariablePackedStructLayout(
  bytes: Uint8Array,
  schemaFields: readonly LancePackedStructField[],
  expectedStructuralLayers?: readonly LanceRepDefLayer[],
): FullZipVariablePackedStructLayout {
  let bitsRep = 0n;
  let bitsDef = 0n;
  let bitsPerOffset: bigint | undefined;
  let numItems: bigint | undefined;
  let numVisibleItems: bigint | undefined;
  let valueCompression: Uint8Array | undefined;
  const layers: bigint[] = [];
  for (const field of readProtoFields(bytes)) {
    if (field.number === 1) bitsRep = asInteger(field, 'full-zip repetition width');
    else if (field.number === 2) bitsDef = asInteger(field, 'full-zip definition width');
    else if (field.number === 4) bitsPerOffset = asInteger(field, 'full-zip offset width');
    else if (field.number === 5) numItems = asInteger(field, 'full-zip item count');
    else if (field.number === 6) numVisibleItems = asInteger(field, 'full-zip visible item count');
    else if (field.number === 7) valueCompression = asBytes(field, 'full-zip value encoding');
    else if (field.number === 8) layers.push(...(field.wireType === 2
      ? readPackedVarints(asBytes(field, 'full-zip structural layers'))
      : [asInteger(field, 'full-zip structural layer')]));
  }
  if (layers.length === 0 || layers.some((layer) => layer < 1n || layer > 6n)) {
    throw new LanceError('CORRUPT_FILE', 'PackedStruct FullZip page has invalid structural layers');
  }
  if (expectedStructuralLayers !== undefined) {
    if (layers.length !== expectedStructuralLayers.length || layers.some((layer, index) => {
      const expected = expectedStructuralLayers[index]!;
      if (isListRepDefLayer(expected)) {
        const actualNullableList = layer === 4n || layer === 6n;
        const schemaNullableList = expected === 4 || expected === 6;
        // A null Struct can mask a required List in a FullZip page.
        const hasNullableStructAncestor = expectedStructuralLayers.slice(index + 1).includes(3);
        return !isListRepDefLayer(layer) || (!schemaNullableList && actualNullableList && !hasNullableStructAncestor);
      }
      const actualNullableValue = layer === 3n;
      return (layer !== 1n && layer !== 3n) || (expected === 1 && actualNullableValue);
    })) {
      throw new LanceError('CORRUPT_FILE', 'PackedStruct FullZip structural layers do not match the schema path');
    }
  }
  const maxRepetition = layers.filter(isListRepDefLayer).length;
  const expectedRepetitionBits = maxRepetition === 0 ? 0 : Math.ceil(Math.log2(maxRepetition + 1));
  if (bitsRep !== BigInt(expectedRepetitionBits)) {
    throw new LanceError('CORRUPT_FILE', 'PackedStruct FullZip repetition width does not match its structural layers');
  }
  let maxDefinition = 0;
  for (const layer of layers) {
    const levelWidth = definitionLevelsForLayer(Number(layer) as LanceRepDefLayer);
    maxDefinition += levelWidth;
  }
  const maxVisibleDefinition = maxVisibleDefinitionLevel(layers.map((layer) => Number(layer) as LanceRepDefLayer));
  const expectedDefinitionBits = maxDefinition === 0 ? 0 : Math.ceil(Math.log2(maxDefinition + 1));
  if (bitsDef !== BigInt(expectedDefinitionBits)) {
    throw new LanceError('CORRUPT_FILE', 'PackedStruct FullZip definition width does not match its row layer');
  }
  if (numItems === undefined || numVisibleItems === undefined || numVisibleItems > numItems ||
      valueCompression === undefined) {
    throw new LanceError('CORRUPT_FILE', 'PackedStruct FullZip value layout is incomplete');
  }
  if (bitsPerOffset !== 32n && bitsPerOffset !== 64n) {
    throw new LanceError('CORRUPT_FILE', 'PackedStruct FullZip rows require 32-bit or 64-bit lengths');
  }
  const fields = parseFullZipVariablePackedStructFields(valueCompression, schemaFields);
  return {
    bitsPerOffset: Number(bitsPerOffset) as 32 | 64,
    numItems,
    numVisibleItems,
    repetitionBits: Number(bitsRep),
    definitionBits: Number(bitsDef),
    maxRepetition,
    maxVisibleDefinition,
    layers: layers.map((layer) => Number(layer) as LanceRepDefLayer),
    fields,
  };
}

function encodingVariant(bytes: Uint8Array, label: string): { readonly number: number; readonly value: Uint8Array } {
  const variants = readProtoFields(bytes).filter((field) => field.number >= 1 && field.number <= 13);
  if (variants.length !== 1) {
    throw new LanceError('CORRUPT_FILE', `${label} must contain exactly one encoding variant`);
  }
  return { number: variants[0]!.number, value: asBytes(variants[0]!, label) };
}

async function decodeVariablePackedField(
  reader: LanceFileReader,
  field: LancePackedStructField,
  descriptor: VariablePackedStructFieldEncoding,
  encoded: Uint8Array,
  depth = 0,
  kind: 'planar' | 'full-zip' = 'full-zip',
): Promise<LancePrimitiveValue | LanceFixedSizeListValue> {
  if (depth > 8) {
    throw new LanceError('CORRUPT_FILE', 'VariablePackedStruct encoding is too deeply nested');
  }
  if (kind === 'planar' && field.logicalType.startsWith('fixed_size_list:')) {
    const scalarType = sparsePlanarLeafLogicalType(field.logicalType);
    const compression = parsePlanarZippedCompression(
      descriptor.valueEncoding,
      `PackedStruct FixedSizeList field ${field.name}`,
      scalarType,
    );
    const dimensions = validatePlanarFixedSizeListDimensions(
      field.logicalType,
      [],
      compression.fixedSizeListLayers,
    );
    let frame = encoded;
    for (const scheme of compression.generalCompressions) {
      frame = await reader.decompressBuffer(scheme, frame);
    }
    const decoded = decodePlanarZippedFixedRow(frame, scalarType, compression, true);
    validatePackedStructFixedSizeListNullability(decoded, dimensions, field);
    return decoded;
  }
  const variant = encodingVariant(descriptor.valueEncoding, 'packed field value encoding');
  if (variant.number === 10) {
    let compression: Uint8Array | undefined;
    let values: Uint8Array | undefined;
    for (const detail of readProtoFields(variant.value)) {
      if (detail.number === 1) compression = asBytes(detail, 'packed field general compression');
      else if (detail.number === 3) values = asBytes(detail, 'packed field general values');
    }
    if (compression === undefined || values === undefined) {
      throw new LanceError('CORRUPT_FILE', 'VariablePackedStruct General encoding is incomplete');
    }
    const innerVariant = encodingVariant(values, 'packed field inner encoding');
    const innerKind = innerVariant.number === 10
      ? descriptor.kind
      : innerVariant.number === 1 || innerVariant.number === 3 || innerVariant.number === 11
        ? 'fixed'
        : innerVariant.number === 2 || innerVariant.number === 6
          ? 'variable'
          : undefined;
    if (innerKind === undefined) {
      throw new LanceError('UNSUPPORTED_FEATURE', `Packed field ${field.name} uses an unsupported General inner encoding`);
    }
    const fixedSizeListRowBytes = field.logicalType.startsWith('fixed_size_list:')
      ? fullZipPackedFixedSizeListLayout(field, values).rowBytes
      : undefined;
    const scheme = parseLanceBufferCompression(compression, 'Packed field General encoding');
    let expectedLength: number | undefined;
    if ((descriptor.kind === 'fixed' || fixedSizeListRowBytes !== undefined) && innerVariant.number !== 10) {
      expectedLength = fixedSizeListRowBytes ?? primitiveByteWidth(field.logicalType);
    }
    const decoded = await reader.decompressBuffer(scheme, encoded, expectedLength);
    let innerBits: number;
    if (innerVariant.number === 10) {
      innerBits = descriptor.bits;
    } else if (innerKind === 'fixed') {
      innerBits = fixedSizeListRowBytes === undefined
        ? (field.logicalType === 'bool' ? 8 : primitiveBitWidth(field.logicalType))
        : fixedSizeListRowBytes * 8;
    } else {
      innerBits = variableOffsetBits(field.logicalType);
    }
    return decodeVariablePackedField(
      reader,
      field,
      { kind: innerKind, bits: innerBits, valueEncoding: values },
      decoded,
      depth + 1,
      kind,
    );
  }

  if (field.logicalType.startsWith('fixed_size_list:')) {
    return decodeFullZipPackedFixedSizeListValue(field, descriptor, encoded);
  }

  if (variant.number === 6) {
    if (descriptor.kind !== 'variable' || !isVariableWidthType(field.logicalType)) {
      throw new LanceError('CORRUPT_FILE', `Packed field ${field.name} uses FSST with a fixed-width layout`);
    }
    let symbolTable: Uint8Array | undefined;
    let values: Uint8Array | undefined;
    for (const detail of readProtoFields(variant.value)) {
      if (detail.number === 1) symbolTable = asBytes(detail, 'packed FSST symbol table');
      else if (detail.number === 2) values = asBytes(detail, 'packed FSST values encoding');
    }
    if (symbolTable === undefined || values === undefined) {
      throw new LanceError('CORRUPT_FILE', `Packed FSST field ${field.name} is incomplete`);
    }
    const valuesVariant = encodingVariant(values, 'packed FSST values encoding');
    if (valuesVariant.number !== 2) {
      throw new LanceError('UNSUPPORTED_FEATURE', `Packed FSST field ${field.name} needs Variable values`);
    }
    let offsets: Uint8Array | undefined;
    let valuesCompression: Uint8Array | undefined;
    for (const detail of readProtoFields(valuesVariant.value)) {
      if (detail.number === 1) offsets = asBytes(detail, 'packed FSST offsets encoding');
      else if (detail.number === 2) valuesCompression = asBytes(detail, 'packed FSST values compression');
    }
    if (offsets === undefined) {
      throw new LanceError('CORRUPT_FILE', `Packed FSST field ${field.name} has no offsets descriptor`);
    }
    const offsetVariant = encodingVariant(offsets, 'packed FSST offsets descriptor');
    const expectedBits = variableOffsetBits(field.logicalType);
    if (offsetVariant.number !== 1 || flatCompression(offsetVariant.value, expectedBits) !== undefined) {
      throw new LanceError('UNSUPPORTED_FEATURE', `Packed FSST field ${field.name} needs plain Flat offsets`);
    }
    let compressed = encoded;
    if (valuesCompression !== undefined) {
      compressed = await reader.decompressBuffer(
        parseLanceBufferCompression(valuesCompression, 'Packed FSST values'),
        compressed,
      );
    }
    const decoded = decodeFsstValue(compressed, parseFsstSymbolTable(symbolTable));
    if (field.logicalType === 'binary' || field.logicalType === 'large_binary' || field.logicalType === 'json') return decoded;
    try {
      return new TextDecoder('utf-8', { fatal: true, ignoreBOM: true }).decode(decoded);
    } catch (error) {
      throw new LanceError('CORRUPT_FILE', `Packed FSST string field ${field.name} contains invalid UTF-8`, { cause: error });
    }
  }

  if (descriptor.kind === 'fixed') {
    const expectedBits = field.logicalType === 'bool' ? 8 : primitiveBitWidth(field.logicalType);
    if (descriptor.bits !== expectedBits || descriptor.bits % 8 !== 0) {
      throw new LanceError('CORRUPT_FILE', `Packed field width does not match field ${field.name}`);
    }
    if (variant.number !== 1) {
      throw new LanceError('UNSUPPORTED_FEATURE', `Packed fixed field ${field.name} must use Flat encoding`);
    }
    const compression = flatCompression(variant.value, descriptor.bits);
    const width = descriptor.bits / 8;
    const bytes = compression === undefined
      ? encoded
      : await reader.decompressBuffer(compression, encoded, width);
    if (bytes.byteLength !== width) {
      throw new LanceError('CORRUPT_FILE', `Packed field ${field.name} has an invalid fixed-width value`);
    }
    return decodeScalar(bytes, 0, field.logicalType);
  }

  if (!isVariableWidthType(field.logicalType)) {
    throw new LanceError('CORRUPT_FILE', `Packed field ${field.name} uses a variable layout for a fixed-width type`);
  }
  const expectedBits = variableOffsetBits(field.logicalType);
  if (descriptor.bits !== expectedBits) {
    throw new LanceError('CORRUPT_FILE', `Packed field length width does not match field ${field.name}`);
  }
  if (variant.number !== 2) {
    throw new LanceError('UNSUPPORTED_FEATURE', `Packed variable field ${field.name} must use Variable encoding`);
  }
  let offsets: Uint8Array | undefined;
  let valuesCompression: Uint8Array | undefined;
  for (const detail of readProtoFields(variant.value)) {
    if (detail.number === 1) offsets = asBytes(detail, 'packed variable offsets encoding');
    else if (detail.number === 2) valuesCompression = asBytes(detail, 'packed variable value compression');
  }
  if (offsets === undefined) {
    throw new LanceError('CORRUPT_FILE', 'Packed Variable encoding has no offsets descriptor');
  }
  const offsetVariant = encodingVariant(offsets, 'packed variable offsets descriptor');
  if (offsetVariant.number !== 1 || flatCompression(offsetVariant.value, descriptor.bits) !== undefined) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Packed Variable offsets must use plain Flat encoding');
  }
  let bytes = encoded;
  if (valuesCompression !== undefined) {
    bytes = await reader.decompressBuffer(
      parseLanceBufferCompression(valuesCompression, 'Packed Variable values'),
      bytes,
    );
  }
  if (field.logicalType === 'binary' || field.logicalType === 'large_binary' || field.logicalType === 'json') return bytes.slice();
  try {
    return new TextDecoder('utf-8', { fatal: true, ignoreBOM: true }).decode(bytes);
  } catch (error) {
    throw new LanceError('CORRUPT_FILE', `Packed string field ${field.name} contains invalid UTF-8`, { cause: error });
  }
}

function decodeFullZipOffsets(
  encoded: Uint8Array,
  numRows: bigint,
  dataLength: number,
): readonly bigint[] {
  if (numRows > BigInt(Number.MAX_SAFE_INTEGER - 1)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'FullZip page has too many row offsets for this runtime');
  }
  const entryCount = numRows + 1n;
  const width = [1, 2, 4, 8].find((candidate) =>
    BigInt(encoded.byteLength) === entryCount * BigInt(candidate));
  if (width === undefined) {
    throw new LanceError('CORRUPT_FILE', 'FullZip row offset index has an invalid length');
  }
  const count = Number(entryCount);
  const view = new DataView(encoded.buffer, encoded.byteOffset, encoded.byteLength);
  const offsets: bigint[] = [];
  let previous = -1n;
  for (let index = 0; index < count; index += 1) {
    const byteOffset = index * width;
    const value = width === 1
      ? BigInt(view.getUint8(byteOffset))
      : width === 2
        ? BigInt(view.getUint16(byteOffset, true))
        : width === 4
          ? BigInt(view.getUint32(byteOffset, true))
          : view.getBigUint64(byteOffset, true);
    if (value < previous || value > BigInt(dataLength)) {
      throw new LanceError('CORRUPT_FILE', 'FullZip row offsets are out of order or outside the data buffer');
    }
    offsets.push(value);
    previous = value;
  }
  if (offsets[0] !== 0n || offsets[offsets.length - 1] !== BigInt(dataLength)) {
    throw new LanceError('CORRUPT_FILE', 'FullZip row offsets do not span the data buffer');
  }
  return offsets;
}

async function decodeFullZipPerValueScalarPage(
  reader: LanceFileReader,
  columnIndex: number,
  pageIndex: number,
  page: LancePageMetadata,
  logicalType: string,
  layout: FullZipPerValueScalarLayout,
  kind: 'fixed' | 'variable' | 'flat',
): Promise<LancePrimitiveLevelPage> {
  if (page.numRows > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'FullZip page has too many rows for this runtime');
  }
  if (layout.numItems > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'FullZip page has too many items for this runtime');
  }
  const fixedRowBytes = kind === 'flat' && layout.maxRepetition === 0
    ? fullZipControlWordBytes(layout.definitionBits) + layout.bitsPerValue! / 8
    : undefined;
  if (page.buffers.length !== 2 && !(page.buffers.length === 1 && fixedRowBytes !== undefined)) {
    throw new LanceError('CORRUPT_FILE', 'FullZip scalar page requires data and row-offset buffers');
  }
  const buffers = await reader.readPageBuffers(columnIndex, pageIndex);
  const data = buffers[0]!;
  const rowOffsets = page.buffers.length === 2
    ? decodeFullZipOffsets(buffers[1]!, page.numRows, data.byteLength)
    : undefined;
  if (rowOffsets === undefined && BigInt(data.byteLength) !== page.numRows * BigInt(fixedRowBytes!)) {
    throw new LanceError('CORRUPT_FILE', 'FullZip scalar data length does not match its row count');
  }
  const view = new DataView(data.buffer, data.byteOffset, data.byteLength);
  const prefixBytes = kind === 'flat' ? 0 : layout.bitsPerOffset / 8;
  const controlWordBytes = fullZipControlWordBytes(layout.repetitionBits + layout.definitionBits);
  const definitionMask = layout.definitionBits === 0
    ? 0n
    : (1n << BigInt(layout.definitionBits)) - 1n;
  const maxDefinition = BigInt(maxDefinitionLevel(layout.layers));
  const allowedDefinitions = new Set<number>();
  let allowedDefinition = 0;
  for (const layer of layout.layers) {
    if (layer === 3 || layer === 4 || layer === 5) {
      allowedDefinitions.add(++allowedDefinition);
    } else if (layer === 6) {
      allowedDefinitions.add(++allowedDefinition);
      allowedDefinitions.add(++allowedDefinition);
    }
  }
  const field: LancePackedStructField = { name: 'value', logicalType, nullable: layout.nullable };
  const valueEncoding: VariablePackedStructFieldEncoding | undefined = kind === 'flat'
    ? undefined
    : {
      kind,
      bits: kind === 'variable'
        ? variableOffsetBits(logicalType)
        : logicalType.startsWith('fixed_size_list:')
          ? fullZipPackedFixedSizeListLayout(field, layout.valueEncoding).rowBytes * 8
        : logicalType === 'bool'
          ? 8
          : primitiveBitWidth(logicalType),
      valueEncoding: layout.valueEncoding,
    };
  const items: LancePrimitiveLevelItem[] = [];
  let offset = 0;
  let itemCount = 0n;
  let visibleCount = 0n;
  for (let row = 0; row < Number(page.numRows); row += 1) {
    if (rowOffsets !== undefined && BigInt(offset) !== rowOffsets[row]) {
      throw new LanceError('CORRUPT_FILE', 'FullZip row offset does not match a value boundary');
    }
    const rowEnd = rowOffsets === undefined ? (row + 1) * fixedRowBytes! : Number(rowOffsets[row + 1]);
    let rowHasItem = false;
    while (offset < rowEnd) {
      if (offset + controlWordBytes > rowEnd) {
        throw new LanceError('CORRUPT_FILE', 'FullZip control word is truncated');
      }
      let controlWord = 0n;
      if (controlWordBytes === 1) controlWord = BigInt(view.getUint8(offset));
      else if (controlWordBytes === 2) controlWord = BigInt(view.getUint16(offset, true));
      else if (controlWordBytes === 4) controlWord = BigInt(view.getUint32(offset, true));
      offset += controlWordBytes;
      const definition = Number(controlWord & definitionMask);
      const repetition = Number(controlWord >> BigInt(layout.definitionBits));
      if (BigInt(definition) > maxDefinition ||
          (definition !== 0 && !allowedDefinitions.has(definition)) ||
          repetition > layout.maxRepetition ||
          (controlWord >> BigInt(layout.definitionBits + layout.repetitionBits)) !== 0n ||
          (rowHasItem ? repetition === layout.maxRepetition : repetition !== layout.maxRepetition)) {
        throw new LanceError('CORRUPT_FILE', 'FullZip scalar control word has invalid repetition or definition levels');
      }
      rowHasItem = true;
      itemCount += 1n;
      const visible = definition <= layout.maxVisibleDefinition;
      if (visible) visibleCount += 1n;
      let value: LancePrimitiveValue | LanceFixedSizeListValue | undefined;
      if (definition > 0) {
        value = visible && layout.layers[0] === 3 && definition === 1 ? null : undefined;
        if (visible && kind === 'flat') {
          const valueBytes = layout.bitsPerValue! / 8;
          if (offset + valueBytes > rowEnd) {
            throw new LanceError('CORRUPT_FILE', 'FullZip fixed placeholder is truncated');
          }
          offset += valueBytes;
        }
      } else if (kind === 'flat') {
        const valueBytes = layout.bitsPerValue! / 8;
        if (offset + valueBytes > rowEnd) {
          throw new LanceError('CORRUPT_FILE', 'FullZip fixed value is truncated');
        }
        value = logicalType.startsWith('fixed_size_list:')
          ? decodeFullZipPackedFixedSizeListValue(field, {
            kind: 'fixed', bits: layout.bitsPerValue!, valueEncoding: layout.valueEncoding,
          }, data.subarray(offset, offset + valueBytes))
          : decodeScalar(data, offset, logicalType);
        offset += valueBytes;
      } else {
        if (offset + prefixBytes > rowEnd) {
          throw new LanceError('CORRUPT_FILE', 'FullZip value length prefix is truncated');
        }
        const valueLength = layout.bitsPerOffset === 32
          ? BigInt(view.getUint32(offset, true))
          : view.getBigUint64(offset, true);
        offset += prefixBytes;
        if (valueLength > BigInt(Number.MAX_SAFE_INTEGER) || valueLength > BigInt(rowEnd - offset)) {
          throw new LanceError('CORRUPT_FILE', 'FullZip value extends past its row');
        }
        const valueEnd = offset + Number(valueLength);
        value = await decodeVariablePackedField(
          reader,
          field,
          valueEncoding!,
          data.subarray(offset, valueEnd),
        ) as LancePrimitiveValue | LanceFixedSizeListValue;
        offset = valueEnd;
      }
      items.push({ repetitionLevel: repetition, definitionLevel: definition, value });
    }
    if (!rowHasItem || offset !== rowEnd) {
      throw new LanceError('CORRUPT_FILE', 'FullZip row offset does not match a value boundary');
    }
  }
  if (offset !== data.byteLength || itemCount !== layout.numItems || visibleCount !== layout.numVisibleItems) {
    throw new LanceError('CORRUPT_FILE', 'FullZip scalar item counts or data bytes do not match its layout');
  }
  return {
    numRows: page.numRows,
    layers: layout.layers,
    items,
  };
}

async function decodeFullZipVariablePackedStructPage(
  reader: LanceFileReader,
  columnIndex: number,
  pageIndex: number,
  page: LancePageMetadata,
  fields: readonly LancePackedStructField[],
  layoutBytes: Uint8Array,
  nullableRoot: boolean,
  nullableLayers?: readonly boolean[],
  expectedStructuralLayers?: readonly LanceRepDefLayer[],
): Promise<DecodedFullZipPackedStructRows> {
  const layout = fullZipVariablePackedStructLayout(layoutBytes, fields, expectedStructuralLayers);
  if (page.numRows > BigInt(Number.MAX_SAFE_INTEGER) || layout.numItems > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'PackedStruct FullZip page has too many rows for this runtime');
  }
  if ((layout.maxRepetition === 0 && layout.numItems !== page.numRows) ||
      (layout.maxRepetition > 0 && layout.numItems < page.numRows) ||
      BigInt(layout.fields.length) !== BigInt(fields.length)) {
    throw new LanceError('CORRUPT_FILE', 'PackedStruct FullZip counts do not match the page schema');
  }
  if (expectedStructuralLayers === undefined) {
    const expectedLayers = nullableLayers ?? [nullableRoot];
    if (layout.layers.length !== expectedLayers.length ||
        layout.layers.some((layer, index) => (layer === 3) !== expectedLayers[index])) {
      throw new LanceError('CORRUPT_FILE', 'PackedStruct FullZip validity layers do not match the schema path');
    }
  } else {
    const valueLayers = layout.layers.filter((layer) => !isListRepDefLayer(layer));
    const expectedNullableLayers = nullableLayers ?? [nullableRoot];
    if (valueLayers.length !== expectedNullableLayers.length ||
        valueLayers.some((layer, index) => layer !== 1 && layer !== 3 ||
          (layer === 3 && !expectedNullableLayers[index]))) {
      throw new LanceError('CORRUPT_FILE', 'PackedStruct FullZip nullable value layers do not match the schema path');
    }
  }
  const allowedDefinitions = new Set<number>();
  let definitionLevel = 0;
  for (const layer of layout.layers) {
    const width = definitionLevelsForLayer(layer);
    for (let level = 0; level < width; level += 1) {
      allowedDefinitions.add(++definitionLevel);
    }
  }
  const fieldEncodings = layout.fields;
  for (let index = 0; index < fields.length; index += 1) {
    const field = fields[index]!;
    const encoding = fieldEncodings[index]!;
    const valueVariant = encodingVariant(encoding.valueEncoding, 'packed field value encoding');
    const hasGeneralWrapper = valueVariant.number === 10;
    const isVariable = isVariableWidthType(field.logicalType);
    const isFixedSizeList = field.logicalType.startsWith('fixed_size_list:');
    if (field.logicalType === 'struct') {
      const children = encoding.children ?? [];
      const childHasVariable = children.some((child) => child.kind === 'variable');
      const childFixedBits = children.reduce((total, child) => total + (child.kind === 'fixed' ? child.bits : 0), 0);
      if (field.children === undefined || children.length !== field.children.length ||
          (valueVariant.number !== 13 && valueVariant.number !== 12) ||
          (encoding.kind === 'fixed' && (childHasVariable || childFixedBits !== encoding.bits)) ||
          (encoding.kind === 'variable' && (!childHasVariable || (encoding.bits !== 32 && encoding.bits !== 64)))) {
        throw new LanceError('CORRUPT_FILE', `Nested PackedStruct layout does not match field ${field.name}`);
      }
    } else if (isFixedSizeList) {
      const valueLayout = fullZipPackedFixedSizeListLayout(field, encoding.valueEncoding);
      if (encoding.kind === 'variable' && (!hasGeneralWrapper || (encoding.bits !== 32 && encoding.bits !== 64))) {
        throw new LanceError('CORRUPT_FILE', `PackedStruct FixedSizeList field ${field.name} has an invalid variable layout`);
      }
      if (encoding.kind === 'fixed' && encoding.bits !== valueLayout.rowBytes * 8) {
        throw new LanceError('CORRUPT_FILE', `PackedStruct FixedSizeList width does not match field ${field.name}`);
      }
    } else if (!hasGeneralWrapper && isVariable !== (encoding.kind === 'variable')) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'PackedStruct FullZip requires fields matching their value layouts');
    }
    if (encoding.kind === 'variable' && !hasGeneralWrapper && isVariable &&
        encoding.bits !== variableOffsetBits(field.logicalType)) {
      throw new LanceError('CORRUPT_FILE', `PackedStruct length width does not match field ${field.name}`);
    }
  }
  if (page.buffers.length !== 2) {
    throw new LanceError('CORRUPT_FILE', 'VariablePackedStruct FullZip page requires data and repetition-index buffers');
  }
  const buffers = await reader.readPageBuffers(columnIndex, pageIndex);
  const data = buffers[0]!;
  const repetitionIndex = buffers[1]!;
  const repetitionOffsets = decodeFullZipOffsets(repetitionIndex, page.numRows, data.byteLength);
  const view = new DataView(data.buffer, data.byteOffset, data.byteLength);
  const prefixBytes = layout.bitsPerOffset / 8;
  const controlWordBytes = fullZipControlWordBytes(layout.definitionBits + layout.repetitionBits);
  const definitionMask = layout.definitionBits === 0
    ? 0n
    : (1n << BigInt(layout.definitionBits)) - 1n;
  const maxDefinition = BigInt(maxDefinitionLevel(layout.layers));
  const values: Array<LancePackedStructValue | null> = [];
  const items: LancePrimitiveLevelItem[] = [];
  const repetitions: number[] = [];
  const definitionLevels: number[] = [];
  let visibleCount = 0n;
  let itemCount = 0n;
  let offset = 0;
  for (let row = 0; row < Number(page.numRows); row += 1) {
    if (BigInt(offset) !== repetitionOffsets[row]) {
      throw new LanceError('CORRUPT_FILE', 'PackedStruct FullZip repetition index does not match a row boundary');
    }
    const rowEnd = Number(repetitionOffsets[row + 1]);
    let rowHasItem = false;
    while (offset < rowEnd) {
      if (offset + controlWordBytes > rowEnd) {
        throw new LanceError('CORRUPT_FILE', 'PackedStruct FullZip control word is truncated');
      }
      let controlWord = 0n;
      if (controlWordBytes === 1) controlWord = BigInt(view.getUint8(offset));
      else if (controlWordBytes === 2) controlWord = BigInt(view.getUint16(offset, true));
      else if (controlWordBytes === 4) controlWord = BigInt(view.getUint32(offset, true));
      offset += controlWordBytes;
      const definition = Number(controlWord & definitionMask);
      const repetition = Number(controlWord >> BigInt(layout.definitionBits));
      if (BigInt(definition) > maxDefinition || !allowedDefinitions.has(definition) && definition !== 0 ||
          repetition > layout.maxRepetition ||
          (controlWord >> BigInt(layout.definitionBits + layout.repetitionBits)) !== 0n ||
          (rowHasItem ? repetition === layout.maxRepetition : repetition !== layout.maxRepetition)) {
        throw new LanceError('CORRUPT_FILE', 'PackedStruct FullZip control word has an invalid repetition or definition level');
      }
      rowHasItem = true;
      itemCount += 1n;
      const visible = definition <= layout.maxVisibleDefinition;
      if (visible) visibleCount += 1n;

      let value: LancePackedStructValue | null | undefined;
      if (definition === 0) {
        if (offset + prefixBytes > rowEnd || offset + prefixBytes > data.byteLength) {
          throw new LanceError('CORRUPT_FILE', 'VariablePackedStruct value length prefix is truncated');
        }
        const valueLength = layout.bitsPerOffset === 32
          ? BigInt(view.getUint32(offset, true))
          : view.getBigUint64(offset, true);
        offset += prefixBytes;
        if (valueLength > BigInt(Number.MAX_SAFE_INTEGER) || valueLength > BigInt(rowEnd - offset)) {
          throw new LanceError('CORRUPT_FILE', 'VariablePackedStruct value extends past its row');
        }
        const valueEnd = offset + Number(valueLength);
        value = await decodePackedStructRow(
          reader,
          fields,
          fieldEncodings,
          data.subarray(offset, valueEnd),
          'full-zip',
          layout.numItems,
        );
        offset = valueEnd;
      } else if (visible && layout.layers[0] === 3 && definition === 1) {
        value = null;
      }
      repetitions.push(repetition);
      definitionLevels.push(definition);
      items.push({ repetitionLevel: repetition, definitionLevel: definition, value });
      values.push(value ?? null);
    }
    if (!rowHasItem || offset !== rowEnd) {
      throw new LanceError('CORRUPT_FILE', 'PackedStruct FullZip repetition index does not match a row boundary');
    }
  }
  if (offset !== data.byteLength || itemCount !== layout.numItems || visibleCount !== layout.numVisibleItems) {
    throw new LanceError('CORRUPT_FILE', 'VariablePackedStruct page contains unclaimed bytes');
  }
  return { values, items, numRows: page.numRows, repetitions, definitionLevels, layers: layout.layers };
}

interface PlanarPackedStructEncoding {
  readonly fields: readonly VariablePackedStructFieldEncoding[];
  readonly fixedBitsPerValue: number;
}

function planarPackedStructFixedSizeListRowBytes(
  compression: PlanarZippedCompressionLayout,
  logicalType: string,
  declaredBits: number,
  label: string,
): number {
  let itemCount = 1n;
  let validityBytes = 0n;
  for (const layer of compression.fixedSizeListLayers) {
    itemCount *= BigInt(layer.dimension);
    if (itemCount > BigInt(Number.MAX_SAFE_INTEGER)) {
      throw new LanceError('CORRUPT_FILE', `${label} exceeds the runtime size limit`);
    }
    if (layer.hasValidity) validityBytes += (itemCount + 7n) / 8n;
  }
  const valueBits = logicalType === 'null' ? 0 : logicalType === 'bool' ? 1 : primitiveBitWidth(logicalType);
  const widthBytes = logicalType === 'null' ? 0 : primitiveByteWidth(logicalType);
  const leaf = planarEncodingVariant(compression.leafCompression, `${label} leaf codec`);
  let leafBytes: bigint;

  if (logicalType === 'null' && leaf.number !== 3) {
    throw new LanceError('CORRUPT_FILE', `${label} Null leaves must use Constant encoding`);
  }

  if (compression.axisDelta !== undefined) {
    leafBytes = itemCount * BigInt(widthBytes);
  } else if (leaf.number === 1) {
    let bits: bigint | undefined;
    let hasDataCompression = false;
    for (const field of readProtoFields(leaf.value)) {
      if (field.number === 1) bits = asInteger(field, `${label} Flat width`);
      else if (field.number === 2) hasDataCompression = true;
    }
    const expandedBoolean = logicalType === 'bool' && bits === 8n;
    if ((!expandedBoolean && bits !== BigInt(valueBits)) || hasDataCompression) {
      throw new LanceError('CORRUPT_FILE', `${label} Flat descriptor does not match its leaf type`);
    }
    leafBytes = logicalType === 'bool' && !expandedBoolean
      ? (itemCount + 7n) / 8n
      : itemCount * BigInt(widthBytes);
  } else if (leaf.number === 3) {
    decodePlanarConstantScalar(leaf.value, logicalType, label);
    leafBytes = 0n;
  } else if (leaf.number === 4) {
    const { bits, packedBits, hasBufferCompression } = planarBitpackingWidths(
      leaf.value, `${label} OutOfLineBitpacking`,
    );
    if (bits !== BigInt(valueBits) || packedBits === undefined || packedBits > bits! ||
        hasBufferCompression || ![8, 16, 32, 64, 128].includes(valueBits)) {
      throw new LanceError('CORRUPT_FILE', `${label} OutOfLineBitpacking descriptor is invalid`);
    }
    const fullBlocks = itemCount / 1024n;
    const tailCount = itemCount % 1024n;
    const packedBlockBytes = packedBits * 128n;
    const rawTailBytes = tailCount * BigInt(widthBytes);
    leafBytes = fullBlocks * packedBlockBytes + (rawTailBytes < packedBlockBytes ? rawTailBytes : packedBlockBytes);
  } else if (leaf.number === 5) {
    let bits: bigint | undefined;
    let hasBufferCompression = false;
    for (const field of readProtoFields(leaf.value)) {
      if (field.number === 1) bits = asInteger(field, `${label} InlineBitpacking width`);
      else if (field.number === 2) hasBufferCompression = true;
    }
    const rowBytes = BigInt(declaredBits / 8);
    const encodedLeafBytes = rowBytes - validityBytes;
    const blockCount = (itemCount + 1023n) / 1024n;
    const headerBytes = blockCount * BigInt(widthBytes);
    const payloadBytes = encodedLeafBytes - headerBytes;
    if (bits !== BigInt(valueBits) || hasBufferCompression ||
        ![8, 16, 32, 64, 128].includes(valueBits) || payloadBytes < 0n ||
        payloadBytes % 128n !== 0n || payloadBytes / 128n > blockCount * BigInt(valueBits)) {
      throw new LanceError('CORRUPT_FILE', `${label} InlineBitpacking frame width is invalid`);
    }
    leafBytes = encodedLeafBytes;
  } else if (leaf.number === 8) {
    if (logicalType === 'bool') {
      throw new LanceError('CORRUPT_FILE', `${label} RLE does not support Boolean values`);
    }
    let valuesEncoding: Uint8Array | undefined;
    let runLengthsEncoding: Uint8Array | undefined;
    for (const field of readProtoFields(leaf.value)) {
      if (field.number === 1) valuesEncoding = asBytes(field, `${label} RLE values`);
      else if (field.number === 2) runLengthsEncoding = asBytes(field, `${label} RLE run lengths`);
    }
    if (valuesEncoding === undefined || runLengthsEncoding === undefined) {
      throw new LanceError('CORRUPT_FILE', `${label} RLE descriptor is incomplete`);
    }
    const flatWidth = (encoding: Uint8Array, childLabel: string): number => {
      const variant = planarEncodingVariant(encoding, childLabel);
      let bits: bigint | undefined;
      let hasBufferCompression = false;
      if (variant.number !== 1) {
        throw new LanceError('UNSUPPORTED_FEATURE', `${childLabel} must use Flat encoding`);
      }
      for (const field of readProtoFields(variant.value)) {
        if (field.number === 1) bits = asInteger(field, `${childLabel} width`);
        else if (field.number === 2) hasBufferCompression = true;
      }
      if (bits === undefined || bits === 0n || bits > 256n || hasBufferCompression) {
        throw new LanceError('CORRUPT_FILE', `${childLabel} Flat descriptor is invalid`);
      }
      return Number(bits);
    };
    const valuesBits = flatWidth(valuesEncoding, `${label} RLE values`);
    const runLengthBits = flatWidth(runLengthsEncoding, `${label} RLE run lengths`);
    const leafFrameBytes = BigInt(declaredBits / 8) - validityBytes;
    const runBytes = leafFrameBytes - 8n;
    const bytesPerRun = BigInt(widthBytes + runLengthBits / 8);
    const runCount = bytesPerRun > 0n ? runBytes / bytesPerRun : 0n;
    if (valuesBits !== valueBits || ![8, 16, 32].includes(runLengthBits) ||
        leafFrameBytes < 8n || runBytes <= 0n || runBytes % bytesPerRun !== 0n ||
        runCount < 1n || runCount > itemCount) {
      throw new LanceError('CORRUPT_FILE', `${label} RLE frame width does not match its descriptor`);
    }
    leafBytes = leafFrameBytes;
  } else if (leaf.number === 9) {
    const bits = planarByteStreamSplitWidth(leaf.value, `${label} ByteStreamSplit`);
    if (bits !== BigInt(valueBits) || ![16, 32, 64].includes(valueBits)) {
      throw new LanceError('CORRUPT_FILE', `${label} ByteStreamSplit descriptor is invalid`);
    }
    leafBytes = itemCount * BigInt(widthBytes);
  } else if (leaf.number === 20) {
    if (compression.fixedSizeListLayers.length === 0) {
      throw new LanceError('CORRUPT_FILE', `${label} ShiftedBitpacking requires a FixedSizeList layer`);
    }
    const shifted = parsePlanarShiftedBitpackingDescriptor(leaf.value, logicalType);
    const fullBlocks = itemCount / 1024n;
    const tailCount = itemCount % 1024n;
    leafBytes = fullBlocks * BigInt(shifted.packedBits) * 128n +
      (tailCount * BigInt(shifted.packedBits) + 7n) / 8n;
  } else {
    throw new LanceError('UNSUPPORTED_FEATURE', `${label} leaf codec ${leaf.number} is not supported`);
  }

  const rowBytes = validityBytes + leafBytes;
  if (rowBytes > BigInt(Number.MAX_SAFE_INTEGER) || rowBytes * 8n !== BigInt(declaredBits)) {
    throw new LanceError('CORRUPT_FILE', `${label} width does not match its child codec`);
  }
  return Number(rowBytes);
}

function parsePlanarPackedStructEncoding(
  bytes: Uint8Array,
  fields: readonly LancePackedStructField[],
  depth = 0,
): PlanarPackedStructEncoding {
  if (depth > 32) {
    throw new LanceError('CORRUPT_FILE', 'Planar VariablePackedStruct is too deeply nested');
  }
  const variant = planarEncodingVariant(bytes, 'Planar PackedStruct value encoding');
  if (variant.number === 12) {
    const widths: bigint[] = [];
    let values: Uint8Array | undefined;
    for (const detail of readProtoFields(variant.value)) {
      if (detail.number === 1) {
        if (detail.wireType === 0) widths.push(asInteger(detail, 'PackedStruct field width'));
        else if (detail.wireType === 2) appendValues(widths, readPackedVarints(asBytes(detail, 'PackedStruct field widths')));
        else throw new LanceError('CORRUPT_FILE', 'PackedStruct field width has an invalid wire type');
      } else if (detail.number === 2) {
        values = asBytes(detail, 'PackedStruct values');
      }
    }
    if (widths.length === 0 || widths.length !== fields.length || values === undefined ||
        widths.some((width) => width === 0n || width > 0xffff_ffffn || width % 8n !== 0n)) {
      throw new LanceError('CORRUPT_FILE', 'PackedStruct fixed field widths are invalid');
    }
    const total = widths.reduce((sum, width) => sum + width, 0n);
    const flat = planarEncodingVariant(values, 'PackedStruct values');
    if (total > 0xffff_ffffn || flat.number !== 1 || flatCompression(flat.value, Number(total)) !== undefined) {
      throw new LanceError('CORRUPT_FILE', 'PackedStruct values must use matching uncompressed Flat encoding');
    }
    const descriptors = fields.map((field, index) => {
      if (field.logicalType === 'struct' || isVariableWidthType(field.logicalType) || field.logicalType === 'null') {
        throw new LanceError('UNSUPPORTED_FEATURE', `Fixed PackedStruct field ${field.name} requires a fixed-width leaf`);
      }
      const shape = field.logicalType.startsWith('fixed_size_list:')
        ? fixedSizeListShape(field.logicalType)
        : undefined;
      const scalarType = shape?.itemType ?? field.logicalType;
      if (scalarType === 'null' || isVariableWidthType(scalarType)) {
        throw new LanceError('UNSUPPORTED_FEATURE', `Fixed PackedStruct field ${field.name} requires fixed-width items`);
      }
      const scalarBits = scalarType === 'bool' && shape === undefined ? 8 : primitiveBitWidth(scalarType);
      const expectedBits = shape === undefined
        ? scalarBits
        : Math.ceil(shape.dimensions.reduce((count, dimension) => count * dimension, 1) * scalarBits / 8) * 8;
      if (!Number.isSafeInteger(expectedBits) || widths[index] !== BigInt(expectedBits)) {
        throw new LanceError('CORRUPT_FILE', `PackedStruct width does not match field ${field.name}`);
      }
      let encoding = encodeProtoBytes(1, encodeProtoUint(1, BigInt(scalarBits)));
      if (shape !== undefined) {
        for (let layer = shape.dimensions.length - 1; layer >= 0; layer -= 1) {
          encoding = encodeProtoBytes(11, concatBytes([
            encodeProtoUint(1, BigInt(shape.dimensions[layer]!)),
            encodeProtoBytes(2, encoding),
          ]));
        }
      }
      return encodeProtoBytes(1, concatBytes([
        encodeProtoBytes(1, encoding),
        encodeProtoUint(2, widths[index]!),
      ]));
    });
    return parsePlanarPackedStructEncoding(encodeProtoBytes(13, concatBytes(descriptors)), fields, depth + 1);
  }
  if (variant.number !== 13) {
    throw new LanceError('CORRUPT_FILE', 'Planar PackedStruct values must use VariablePackedStruct encoding');
  }
  const encodings: VariablePackedStructFieldEncoding[] = [];
  let fixedBitsPerValue = 0;
  for (const field of readProtoFields(variant.value)) {
    if (field.number !== 1) continue;
    let valueEncoding: Uint8Array | undefined;
    let bitsPerValue: bigint | undefined;
    let bitsPerLength: bigint | undefined;
    for (const detail of readProtoFields(asBytes(field, 'Planar VariablePackedStruct field'))) {
      if (detail.number === 1) valueEncoding = asBytes(detail, 'Planar packed field value encoding');
      else if (detail.number === 2) bitsPerValue = asInteger(detail, 'Planar packed field value width');
      else if (detail.number === 3) bitsPerLength = asInteger(detail, 'Planar packed field length width');
    }
    if (valueEncoding === undefined || (bitsPerValue === undefined) === (bitsPerLength === undefined)) {
      throw new LanceError('CORRUPT_FILE', 'Planar VariablePackedStruct field layout is incomplete');
    }
    const bits = bitsPerValue ?? bitsPerLength!;
    if (bits > 0xffff_ffffn || bits % 8n !== 0n ||
        (bitsPerLength !== undefined && bits !== 32n && bits !== 64n)) {
      throw new LanceError('CORRUPT_FILE', 'Planar VariablePackedStruct field width is invalid');
    }
    if (bitsPerValue !== undefined) {
      fixedBitsPerValue += Number(bits);
      if (!Number.isSafeInteger(fixedBitsPerValue) || fixedBitsPerValue > 0xffff_ffff) {
        throw new LanceError('CORRUPT_FILE', 'Planar VariablePackedStruct row width exceeds uint32');
      }
    }
    encodings.push({
      kind: bitsPerValue === undefined ? 'variable' : 'fixed',
      bits: Number(bits),
      valueEncoding,
    });
  }
  if (encodings.length === 0 || encodings.length !== fields.length) {
    throw new LanceError('CORRUPT_FILE', 'Planar VariablePackedStruct field count does not match the schema');
  }
  for (let index = 0; index < fields.length; index += 1) {
    const field = fields[index]!;
    const encoding = encodings[index]!;
    const valueVariant = planarEncodingVariant(encoding.valueEncoding, 'Planar packed field value encoding');
    if (field.logicalType === 'struct') {
      if (field.children === undefined || field.children.length === 0 || valueVariant.number !== 13) {
        throw new LanceError('UNSUPPORTED_FEATURE', `Nested PackedStruct field ${field.name} requires child fields and VariablePackedStruct encoding`);
      }
      const nested = parsePlanarPackedStructEncoding(encoding.valueEncoding, field.children, depth + 1);
      if (encoding.kind === 'fixed') {
        if (nested.fields.some((child) => child.kind === 'variable') ||
            encoding.bits !== nested.fixedBitsPerValue) {
          throw new LanceError('CORRUPT_FILE', `Nested PackedStruct fixed width does not match field ${field.name}`);
        }
      } else if (encoding.bits !== 32 && encoding.bits !== 64) {
        throw new LanceError('CORRUPT_FILE', `Nested PackedStruct variable width does not match field ${field.name}`);
      }
      encodings[index] = { ...encoding, children: nested.fields };
      continue;
    }
    if (field.logicalType.startsWith('fixed_size_list:')) {
      const scalarType = sparsePlanarLeafLogicalType(field.logicalType);
      if (isVariableWidthType(scalarType)) {
        throw new LanceError('UNSUPPORTED_FEATURE', `PackedStruct FixedSizeList field ${field.name} requires fixed-width primitive items`);
      }
      const compression = parsePlanarZippedCompression(
        encoding.valueEncoding,
        `PackedStruct FixedSizeList field ${field.name}`,
        scalarType,
      );
      validatePlanarFixedSizeListDimensions(field.logicalType, [], compression.fixedSizeListLayers);
      if (encoding.kind === 'fixed') {
        if (compression.generalCompressions.length > 0) {
          throw new LanceError('CORRUPT_FILE', `Fixed PackedStruct FixedSizeList field ${field.name} cannot use General compression`);
        }
        planarPackedStructFixedSizeListRowBytes(
          compression,
          scalarType,
          encoding.bits,
          `PackedStruct FixedSizeList field ${field.name}`,
        );
      } else if ((encoding.bits !== 32 && encoding.bits !== 64) ||
          !(planarEncodingVariant(encoding.valueEncoding, `PackedStruct FixedSizeList field ${field.name}`).number === 11 &&
            compression.generalCompressions.length === 0 &&
            planarEncodingVariant(compression.leafCompression, `PackedStruct FixedSizeList field ${field.name} leaf`).number === 8) &&
          !(planarEncodingVariant(encoding.valueEncoding, `PackedStruct FixedSizeList field ${field.name}`).number === 10 &&
            compression.generalCompressions.length > 0)) {
        throw new LanceError('CORRUPT_FILE', `Variable PackedStruct FixedSizeList field ${field.name} has an unsupported value codec`);
      }
      encodings[index] = encoding;
      continue;
    }
    if (encoding.kind === 'fixed') {
      if (encoding.bits === 0) {
        if (valueVariant.number !== 3) {
          throw new LanceError('CORRUPT_FILE', `Zero-width PackedStruct field ${field.name} must use Constant`);
        }
      } else if (isVariableWidthType(field.logicalType)) {
        if (valueVariant.number !== 2) {
          throw new LanceError('UNSUPPORTED_FEATURE', `Fixed-length PackedStruct field ${field.name} must use Variable(Range)`);
        }
      } else {
        const expectedBits = field.logicalType === 'bool' ? 8 : primitiveBitWidth(field.logicalType);
        if (encoding.bits !== expectedBits || valueVariant.number !== 1) {
          throw new LanceError('CORRUPT_FILE', `PackedStruct width or codec does not match field ${field.name}`);
        }
      }
    } else {
      if (isVariableWidthType(field.logicalType) && encoding.bits !== variableOffsetBits(field.logicalType)) {
        throw new LanceError('CORRUPT_FILE', `PackedStruct length width does not match field ${field.name}`);
      }
      if (!isVariableWidthType(field.logicalType) && valueVariant.number !== 10) {
        throw new LanceError('UNSUPPORTED_FEATURE', `Variable PackedStruct field ${field.name} requires a General encoding`);
      }
    }
  }
  return { fields: encodings, fixedBitsPerValue };
}

function decodePlanarFixedLengthPackedVariableField(
  field: LancePackedStructField,
  descriptor: VariablePackedStructFieldEncoding,
  encoded: Uint8Array,
  numRows: bigint,
): LancePrimitiveValue {
  const itemByteLength = planarFixedLengthVariableByteLength(
    descriptor.valueEncoding,
    field.logicalType,
    BigInt(descriptor.bits),
  );
  if (numRows === 0n || encoded.byteLength !== itemByteLength) {
    throw new LanceError('CORRUPT_FILE', `Fixed-length PackedStruct field ${field.name} does not match its Range descriptor`);
  }
  const maxOffset = variableOffsetBits(field.logicalType) === 32
    ? 0x7fff_ffffn
    : 0x7fff_ffff_ffff_ffffn;
  if (numRows * BigInt(itemByteLength) > maxOffset) {
    throw new LanceError('CORRUPT_FILE', `Fixed-length PackedStruct field ${field.name} exceeds the Arrow offset limit`);
  }
  try {
    return decodePlanarFixedLengthVariableScalar(encoded, field.logicalType);
  } catch (error) {
    if (error instanceof LanceError && field.logicalType !== 'binary' && field.logicalType !== 'large_binary' &&
        field.logicalType !== 'json') {
      throw new LanceError('CORRUPT_FILE', `PackedStruct string field ${field.name} contains invalid UTF-8`, { cause: error });
    }
    throw error;
  }
}

async function decodePlanarFixedPackedStructField(
  reader: LanceFileReader,
  field: LancePackedStructField,
  descriptor: VariablePackedStructFieldEncoding,
  encoded: Uint8Array,
  numRows: bigint,
): Promise<LancePrimitiveValue | LanceFixedSizeListValue | LancePackedStructValue> {
  if (field.logicalType === 'struct') {
    if (field.children === undefined || descriptor.children === undefined) {
      throw new LanceError('CORRUPT_FILE', `Nested PackedStruct field ${field.name} has no child schema`);
    }
    return decodePackedStructRow(reader, field.children, descriptor.children, encoded, 'planar', numRows);
  }
  if (field.logicalType.startsWith('fixed_size_list:')) {
    const scalarType = sparsePlanarLeafLogicalType(field.logicalType);
    const compression = parsePlanarZippedCompression(
      descriptor.valueEncoding,
      `PackedStruct FixedSizeList field ${field.name}`,
      scalarType,
    );
    const dimensions = validatePlanarFixedSizeListDimensions(
      field.logicalType,
      [],
      compression.fixedSizeListLayers,
    );
    if (compression.generalCompressions.length > 0) {
      throw new LanceError('CORRUPT_FILE', `PackedStruct FixedSizeList field ${field.name} has an invalid fixed-width encoding`);
    }
    const decoded = decodePlanarZippedFixedRow(encoded, scalarType, compression, true);
    validatePackedStructFixedSizeListNullability(decoded, dimensions, field);
    return decoded;
  }
  if (descriptor.bits === 0) {
    return decodePlanarPerValueConstantScalar(descriptor.valueEncoding, field.logicalType, numRows);
  }
  if (isVariableWidthType(field.logicalType)) {
    return decodePlanarFixedLengthPackedVariableField(field, descriptor, encoded, numRows);
  }
  const variant = planarEncodingVariant(descriptor.valueEncoding, 'Planar PackedStruct fixed field encoding');
  if (variant.number !== 1) {
    throw new LanceError('UNSUPPORTED_FEATURE', `PackedStruct fixed field ${field.name} must use Flat encoding`);
  }
  const bits = field.logicalType === 'bool' ? 8 : primitiveBitWidth(field.logicalType);
  const compression = flatCompression(variant.value, bits);
  const width = bits / 8;
  const bytes = compression === undefined
    ? encoded
    : await reader.decompressBuffer(compression, encoded, width);
  if (bytes.byteLength !== width) {
    throw new LanceError('CORRUPT_FILE', `PackedStruct field ${field.name} has an invalid fixed-width value`);
  }
  return decodeScalar(bytes, 0, field.logicalType);
}

function validatePackedStructFixedSizeListNullability(
  value: LanceFixedSizeListValue,
  dimensions: readonly number[],
  field: LancePackedStructField,
): void {
  const itemNullability = field.fixedSizeListItemNullability ?? dimensions.map(() => true);
  if (dimensions.length === 0 || itemNullability.length !== dimensions.length || value === null) {
    throw new LanceError('CORRUPT_FILE', `PackedStruct FixedSizeList field ${field.name} has an invalid shape`);
  }
  let parents: unknown[] = [value];
  for (let layer = 0; layer < dimensions.length; layer += 1) {
    const children: unknown[] = [];
    for (const parent of parents) {
      if (parent === null) continue;
      if (!Array.isArray(parent) || parent.length !== dimensions[layer]) {
        throw new LanceError('CORRUPT_FILE', `PackedStruct FixedSizeList field ${field.name} does not match its dimensions`);
      }
      for (const child of parent) {
        if (child === null) {
          if (!itemNullability[layer]) {
            throw new LanceError('CORRUPT_FILE', `PackedStruct FixedSizeList field ${field.name} has a null in a non-nullable item layer`);
          }
        } else {
          children.push(child);
        }
      }
    }
    parents = children;
  }
}

async function decodePackedStructRow(
  reader: LanceFileReader,
  fields: readonly LancePackedStructField[],
  encodings: readonly VariablePackedStructFieldEncoding[],
  data: Uint8Array,
  kind: 'planar' | 'full-zip',
  numRows = 1n,
  depth = 0,
): Promise<LancePackedStructValue> {
  if (depth > 32 || fields.length !== encodings.length) {
    throw new LanceError('CORRUPT_FILE', 'Nested VariablePackedStruct layout does not match its schema');
  }
  const view = new DataView(data.buffer, data.byteOffset, data.byteLength);
  const value: Record<string, LancePrimitiveValue | LanceFixedSizeListValue | LancePackedStructValue | null> = {};
  let offset = 0;
  for (let index = 0; index < fields.length; index += 1) {
    const field = fields[index]!;
    const descriptor = encodings[index]!;
    let encoded: Uint8Array;
    if (descriptor.kind === 'fixed') {
      const length = descriptor.bits / 8;
      if (offset + length > data.byteLength) {
        throw new LanceError('CORRUPT_FILE', `PackedStruct field ${field.name} extends past its row`);
      }
      encoded = data.subarray(offset, offset + length);
      offset += length;
    } else {
      const prefixBytes = descriptor.bits / 8;
      if (offset + prefixBytes > data.byteLength) {
        throw new LanceError('CORRUPT_FILE', `PackedStruct field ${field.name} has a truncated length prefix`);
      }
      const length = descriptor.bits === 32
        ? BigInt(view.getUint32(offset, true))
        : descriptor.bits === 64
          ? view.getBigUint64(offset, true)
          : -1n;
      offset += prefixBytes;
      if (length < 0n || length > BigInt(Number.MAX_SAFE_INTEGER) ||
          length > BigInt(data.byteLength - offset)) {
        throw new LanceError('CORRUPT_FILE', `PackedStruct field ${field.name} extends past its row`);
      }
      encoded = data.subarray(offset, offset + Number(length));
      offset += Number(length);
    }

    let decoded: LancePrimitiveValue | LanceFixedSizeListValue | LancePackedStructValue;
    if (field.logicalType === 'struct') {
      if (field.children === undefined || descriptor.children === undefined) {
        throw new LanceError('CORRUPT_FILE', `Nested PackedStruct field ${field.name} has no child schema`);
      }
      decoded = await decodePackedStructRow(
        reader,
        field.children,
        descriptor.children,
        encoded,
        kind,
        numRows,
        depth + 1,
      );
    } else if (kind === 'planar' && descriptor.kind === 'fixed') {
      decoded = await decodePlanarFixedPackedStructField(reader, field, descriptor, encoded, numRows);
    } else {
      decoded = await decodeVariablePackedField(reader, field, descriptor, encoded, depth, kind);
    }
    value[field.name] = decoded instanceof Uint8Array ? decoded.slice() : decoded;
  }
  if (offset !== data.byteLength) {
    throw new LanceError('CORRUPT_FILE', 'PackedStruct row contains unclaimed bytes');
  }
  return value;
}

function validatePlanarPackedStructSparseStructure(
  structure: LanceSparseStructurePage,
  nullableLayers: readonly boolean[],
  expectedStructuralLayers: readonly LanceRepDefLayer[] | undefined,
): void {
  const validityLayers = structure.layers.filter((layer) => layer.kind === 'validity');
  const expectedValidityLayers = nullableLayers.filter(Boolean).length;
  if (expectedStructuralLayers === undefined) {
    if (validityLayers.filter((layer) => layer.valid.some((valid) => !valid)).length > expectedValidityLayers) {
      throw new LanceError('CORRUPT_FILE', 'Sparse PackedStruct validity layers do not match the schema path');
    }
    return;
  }

  let actualIndex = 0;
  const skipAllValidLayers = (): void => {
    while (structure.layers[actualIndex]?.kind === 'validity') {
      const layer = structure.layers[actualIndex]!;
      if (layer.kind !== 'validity' || layer.valid.some((valid) => !valid)) break;
      actualIndex += 1;
    }
  };
  const expectedLayers = [...expectedStructuralLayers].reverse();
  for (const [expectedIndex, expected] of expectedLayers.entries()) {
    const actual = structure.layers[actualIndex];
    if (expected === 1) {
      if (actual?.kind === 'validity' && actual.valid.every(Boolean)) actualIndex += 1;
    } else if (expected === 3) {
      let required = 1;
      for (const following of expectedLayers.slice(expectedIndex + 1)) {
        if (following === 2 || following === 4 || following === 5 || following === 6) break;
        if (following === 3) required += 1;
      }
      let available = 0;
      while (structure.layers[actualIndex + available]?.kind === 'validity') available += 1;
      while (available > required) {
        const extra = structure.layers[actualIndex]!;
        if (extra.kind !== 'validity' || extra.valid.some((valid) => !valid)) break;
        actualIndex += 1;
        available -= 1;
      }
      if (structure.layers[actualIndex]?.kind === 'validity') actualIndex += 1;
    } else if (expected === 2 || expected === 4) {
      skipAllValidLayers();
      const list = structure.layers[actualIndex];
      if (list?.kind !== 'list' || (expected === 2 && list.valid.some((valid) => !valid))) {
        throw new LanceError('CORRUPT_FILE', 'Sparse PackedStruct List layers do not match the schema path');
      }
      actualIndex += 1;
    } else if (expected === 5 || expected === 6) {
      skipAllValidLayers();
      const fixed = structure.layers[actualIndex];
      if (fixed?.kind !== 'fixed_size_list' || (expected === 5 && fixed.valid.some((valid) => !valid))) {
        throw new LanceError('CORRUPT_FILE', 'Sparse PackedStruct FixedSizeList layers do not match the schema path');
      }
      actualIndex += 1;
    } else if (expected !== 1) {
      throw new LanceError('CORRUPT_FILE', 'Sparse PackedStruct schema path has an unknown structural layer');
    }
  }
  skipAllValidLayers();
  if (actualIndex !== structure.layers.length) {
    throw new LanceError('CORRUPT_FILE', 'Sparse PackedStruct structure has extra schema layers');
  }
}

async function decodePlanarChunkedPackedStructPage(
  reader: LanceFileReader,
  columnIndex: number,
  pageIndex: number,
  page: LancePageMetadata,
  layout: PlanarPrimitiveLayout,
  fields: readonly LancePackedStructField[],
  nullableRoot: boolean,
): Promise<readonly (LancePackedStructValue | null)[]> {
  if (layout.structureKind !== 'dense' || layout.layers.length !== 1 ||
      (layout.layers[0] !== 1 && layout.layers[0] !== 3)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Chunked PackedStruct requires a single dense Struct layer');
  }
  const chunkFields = readProtoFields(layout.valueEncoding);
  const compressionFields = chunkFields.filter((field) => field.number === 1);
  if (compressionFields.length !== 1) {
    throw new LanceError('CORRUPT_FILE', 'Chunked PackedStruct must have one value encoding');
  }
  const compression = asBytes(compressionFields[0]!, 'Chunked PackedStruct compression');
  const packed = parsePlanarPackedStructEncoding(compression, fields);
  if (planarEncodingVariant(compression, 'Chunked PackedStruct compression').number !== 12 ||
      packed.fixedBitsPerValue === 0 || packed.fields.some((field) => field.kind !== 'fixed')) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Chunked PackedStruct requires fixed-width fields');
  }
  // PackedStruct mini-blocks store the concatenated fields as one flat value per row.
  const flat = encodeProtoBytes(1, encodeProtoUint(1, BigInt(packed.fixedBitsPerValue)));
  const flatLayout = concatBytes(chunkFields.map((field) =>
    field.number === 1 ? encodeProtoBytes(1, flat) : field.encoded));
  const byteType = `fixed_size_binary:${packed.fixedBitsPerValue / 8}`;
  const chunked = parsePlanarChunkedValuesLayout(flatLayout, byteType, 'dense');
  if (chunked.dictionary !== undefined || chunked.numItems !== page.numRows) {
    throw new LanceError('CORRUPT_FILE', 'Chunked PackedStruct counts do not match its rows');
  }
  const buffers = await reader.readPageBuffers(columnIndex, pageIndex);
  const decoded = await decodePlanarChunkedScalarValues(
    reader, chunked, byteType, chunked.numItems, buffers, layout.layers, page.numRows,
  );
  if (decoded.values.length !== Number(page.numRows) ||
      (decoded.definitions !== undefined && decoded.definitions.length !== decoded.values.length)) {
    throw new LanceError('CORRUPT_FILE', 'Chunked PackedStruct levels do not match its rows');
  }
  const values: Array<LancePackedStructValue | null> = [];
  for (let row = 0; row < decoded.values.length; row += 1) {
    const definition = decoded.definitions?.[row] ?? 0;
    if (definition !== 0) {
      if (definition !== 1 || !nullableRoot || layout.layers[0] !== 3) {
        throw new LanceError('CORRUPT_FILE', 'Chunked PackedStruct has an invalid null row');
      }
      values.push(null);
      continue;
    }
    const encoded = decoded.values[row];
    if (!(encoded instanceof Uint8Array)) {
      throw new LanceError('CORRUPT_FILE', 'Chunked PackedStruct row is not a fixed-width value');
    }
    values.push(await decodePackedStructRow(reader, fields, packed.fields, encoded, 'planar', page.numRows));
  }
  return values;
}

async function decodePlanarPackedStructPage(
  reader: LanceFileReader,
  columnIndex: number,
  pageIndex: number,
  page: LancePageMetadata,
  fields: readonly LancePackedStructField[],
  nullableRoot: boolean,
  nullableLayers: readonly boolean[] = [nullableRoot],
  expectedStructuralLayers?: readonly LanceRepDefLayer[],
): Promise<readonly (LancePackedStructValue | null)[]> {
  if (reader.version.major !== 2 || reader.version.minor !== 3 ||
      page.encoding.location.kind !== 'direct' || page.encoding.layoutPayload === undefined) {
    throw new LanceError('CORRUPT_FILE', 'Planar PackedStruct page metadata is invalid');
  }
  if (page.numRows > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Planar PackedStruct page has too many rows for this runtime');
  }
  const layout = parsePlanarPrimitiveLayout(page.encoding.layoutPayload);
  if (layout.valueKind === 1) {
    return decodePlanarChunkedPackedStructPage(reader, columnIndex, pageIndex, page, layout, fields, nullableRoot);
  }
  if (layout.valueKind !== 2 ||
      (layout.structureKind === 'sparse' && layout.layers.length > 0) ||
      (layout.structureKind === 'dense' &&
        (layout.sparseStructuralLayers.length > 0 || layout.layers.length > 1 ||
          layout.layers.some((layer) => layer !== 1 && layer !== 3)))) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Planar PackedStruct values require a compatible row structure');
  }

  let compression: Uint8Array | undefined;
  let levels: Uint8Array | undefined;
  let bitsPerValue: bigint | undefined;
  let bitsPerOffset: bigint | undefined;
  let numItems: bigint | undefined;
  let numVisibleItems: bigint | undefined;
  for (const field of readProtoFields(layout.valueEncoding)) {
    if (field.number === 1) compression = asBytes(field, 'Planar PackedStruct compression');
    else if (field.number === 2) levels = asBytes(field, 'Planar PackedStruct dense levels');
    else if (field.number === 3) bitsPerValue = asInteger(field, 'Planar PackedStruct value width');
    else if (field.number === 4) bitsPerOffset = asInteger(field, 'Planar PackedStruct offset width');
    else if (field.number === 5) numItems = asInteger(field, 'Planar PackedStruct item count');
    else if (field.number === 6) numVisibleItems = asInteger(field, 'Planar PackedStruct visible item count');
  }
  if (compression === undefined || numItems === undefined || numVisibleItems === undefined ||
      (bitsPerValue === undefined) === (bitsPerOffset === undefined)) {
    throw new LanceError('CORRUPT_FILE', 'Planar PackedStruct value descriptor is incomplete or has inconsistent counts');
  }
  if (layout.structureKind === 'sparse') {
    if (levels !== undefined) {
      throw new LanceError('CORRUPT_FILE', 'Sparse Planar PackedStruct values cannot contain dense levels');
    }
  } else {
    let bitsRepetition = 0n;
    let bitsDefinition = 0n;
    if (levels !== undefined) {
      for (const field of readProtoFields(levels)) {
        if (field.number === 1) bitsRepetition = asInteger(field, 'Planar PackedStruct repetition width');
        else if (field.number === 2) bitsDefinition = asInteger(field, 'Planar PackedStruct definition width');
      }
    }
    const expectedDefinitionBits = maxDefinitionLevel(layout.layers) === 0
      ? 0
      : Math.ceil(Math.log2(maxDefinitionLevel(layout.layers) + 1));
    if (bitsRepetition !== 0n || bitsDefinition !== BigInt(expectedDefinitionBits)) {
      throw new LanceError('CORRUPT_FILE', 'Planar PackedStruct dense levels do not match its Struct row layer');
    }
  }

  const packed = parsePlanarPackedStructEncoding(compression, fields);
  if (bitsPerValue !== undefined) {
    if (bitsPerValue > 0xffff_ffffn || packed.fields.some((field) => field.kind !== 'fixed') ||
        bitsPerValue !== BigInt(packed.fixedBitsPerValue)) {
      throw new LanceError('CORRUPT_FILE', 'Planar PackedStruct fixed width does not match its child fields');
    }
  } else if ((bitsPerOffset !== 32n && bitsPerOffset !== 64n) ||
      planarEncodingVariant(compression, 'Planar PackedStruct compression').number !== 13) {
    throw new LanceError('CORRUPT_FILE', 'Planar PackedStruct variable row width is invalid');
  }

  const expectedBufferCount = bitsPerOffset === undefined ? 1 : 2;
  const buffers = await reader.readPageBuffers(columnIndex, pageIndex);
  const rowCount = Number(page.numRows);
  let rootValidity = new Array<boolean>(rowCount).fill(true);
  let storedRowPositions = Array.from({ length: rowCount }, (_, row) => row);
  let structuralBuffersConsumed = 0;
  let sparseTerminalDomainSize = rowCount;
  if (layout.structureKind === 'sparse') {
    const decodedStructure = await decodePlanarSparseStructure(
      reader,
      layout.sparseStructuralLayers,
      page.numRows,
      buffers,
      expectedBufferCount,
    );
    if (decodedStructure.structure.outerDomainSize !== rowCount ||
        decodedStructure.structure.layers.length !== layout.sparseStructuralLayers.length) {
      throw new LanceError('CORRUPT_FILE', 'Sparse PackedStruct structure does not match the page row domain');
    }
    structuralBuffersConsumed = decodedStructure.buffersConsumed;
    sparseTerminalDomainSize = decodedStructure.structure.terminalDomainSize;
    storedRowPositions = [...decodedStructure.materializedTerminalPositions];
    validatePlanarPackedStructSparseStructure(
      decodedStructure.structure,
      nullableLayers,
      expectedStructuralLayers,
    );
  }
  if (buffers.length !== expectedBufferCount + structuralBuffersConsumed) {
    throw new LanceError('CORRUPT_FILE', 'Planar PackedStruct page has missing or extra structural buffers');
  }
  const materializedCount = BigInt(storedRowPositions.length);
  if (layout.structureKind === 'sparse') {
    if (numItems !== materializedCount || numVisibleItems !== materializedCount) {
      throw new LanceError('CORRUPT_FILE', 'Sparse PackedStruct counts do not match its valid row slots');
    }
  } else if (numItems !== page.numRows || numVisibleItems !== page.numRows) {
    throw new LanceError('CORRUPT_FILE', 'Dense PackedStruct counts do not match the page row count');
  }

  const maxDefinition = BigInt(maxDefinitionLevel(layout.layers));
  let bitsDefinition = 0;
  if (levels !== undefined) {
    for (const field of readProtoFields(levels)) {
      if (field.number === 2) bitsDefinition = Number(asInteger(field, 'Planar PackedStruct definition width'));
    }
  }
  const controlWordBytes = fullZipControlWordBytes(bitsDefinition);
  const definitionMask = bitsDefinition === 0 ? 0n : (1n << BigInt(bitsDefinition)) - 1n;
  const readDefinition = (view: DataView, offset: number): number => {
    let controlWord = 0n;
    if (controlWordBytes === 1) controlWord = BigInt(view.getUint8(offset));
    else if (controlWordBytes === 2) controlWord = BigInt(view.getUint16(offset, true));
    else if (controlWordBytes === 4) controlWord = BigInt(view.getUint32(offset, true));
    const definition = Number(controlWord & definitionMask);
    if ((controlWord >> BigInt(bitsDefinition)) !== 0n || BigInt(definition) > maxDefinition ||
        (definition > 0 && (layout.layers[0] !== 3 || definition !== 1))) {
      throw new LanceError('CORRUPT_FILE', 'PackedStruct control word has an invalid definition level');
    }
    if (definition > 0 && !nullableRoot) {
      throw new LanceError('CORRUPT_FILE', 'Non-nullable PackedStruct root contains a null row');
    }
    return definition;
  };
  const valueDomainSize = layout.structureKind === 'sparse' ? sparseTerminalDomainSize : rowCount;
  const values: Array<LancePackedStructValue | null> = new Array(valueDomainSize).fill(null);
  const decodeRow = (encoded: Uint8Array, visibleRows: bigint): Promise<LancePackedStructValue> =>
    decodePackedStructRow(reader, fields, packed.fields, encoded, 'planar', visibleRows);

  if (bitsPerValue !== undefined) {
    const bytesPerRow = packed.fixedBitsPerValue / 8;
    const valueRowCount = layout.structureKind === 'sparse' ? storedRowPositions.length : rowCount;
    const expectedLength = valueRowCount * (bytesPerRow + controlWordBytes);
    const legacyPaddedLength = valueRowCount * (bytesPerRow + 1);
    if (!Number.isSafeInteger(expectedLength) || !Number.isSafeInteger(legacyPaddedLength) ||
        (buffers[0]!.byteLength !== expectedLength &&
          !(layout.structureKind === 'dense' && controlWordBytes === 0 && bytesPerRow > 0 &&
            buffers[0]!.byteLength === legacyPaddedLength))) {
      throw new LanceError('CORRUPT_FILE', 'Planar PackedStruct fixed-width buffer does not match its row count');
    }
    const legacyRowPadding = buffers[0]!.byteLength === legacyPaddedLength &&
      legacyPaddedLength !== expectedLength ? 1 : 0;
    const denseDefinitions: number[] = [];
    let offset = 0;
    for (let row = 0; row < valueRowCount; row += 1) {
      if (legacyRowPadding !== 0) {
        if (buffers[0]![offset] !== 0) {
          throw new LanceError('CORRUPT_FILE', 'Planar PackedStruct row padding must be zero');
        }
        offset += 1;
      }
      const definition = layout.structureKind === 'dense'
        ? readDefinition(new DataView(buffers[0]!.buffer, buffers[0]!.byteOffset, buffers[0]!.byteLength), offset)
        : 0;
      if (controlWordBytes > 0 && layout.structureKind === 'dense') offset += controlWordBytes;
      denseDefinitions.push(definition);
      if (offset + bytesPerRow > buffers[0]!.byteLength) {
        throw new LanceError('CORRUPT_FILE', 'Planar PackedStruct fixed-width row extends past its data buffer');
      }
      offset += bytesPerRow;
    }
    if (offset !== buffers[0]!.byteLength) {
      throw new LanceError('CORRUPT_FILE', 'Planar PackedStruct fixed-width buffer has unclaimed bytes');
    }
    const visibleRows = layout.structureKind === 'sparse'
      ? materializedCount
      : BigInt(denseDefinitions.filter((definition) => definition === 0).length);
    offset = 0;
    for (let index = 0; index < valueRowCount; index += 1) {
      if (legacyRowPadding !== 0) offset += 1;
      if (layout.structureKind === 'dense' && controlWordBytes > 0) offset += controlWordBytes;
      const encoded = buffers[0]!.subarray(offset, offset + bytesPerRow);
      offset += bytesPerRow;
      const definition = denseDefinitions[index] ?? 0;
      if (definition === 0) {
        const value = await decodeRow(encoded, visibleRows);
        values[storedRowPositions[index]!] = value;
        if (layout.structureKind === 'dense') rootValidity[index] = true;
      } else if (layout.structureKind === 'dense') {
        rootValidity[index] = false;
      }
    }
    return values;
  }

  const bitsPerLength = Number(bitsPerOffset!);
  const prefixBytes = bitsPerLength / 8;
  const data = buffers[0]!;
  const valueRowCount = layout.structureKind === 'sparse' ? storedRowPositions.length : rowCount;
  const rowOffsets = decodeFullZipOffsets(buffers[1]!, BigInt(valueRowCount), data.byteLength);
  const view = new DataView(data.buffer, data.byteOffset, data.byteLength);
  const denseDefinitions: number[] = [];
  const rowPayloads: Array<{ readonly start: number; readonly end: number } | undefined> = [];
  let offset = 0;
  for (let row = 0; row < valueRowCount; row += 1) {
    if (BigInt(offset) !== rowOffsets[row] || offset + controlWordBytes > data.byteLength) {
      throw new LanceError('CORRUPT_FILE', 'Planar PackedStruct row index does not match its length prefix');
    }
    const definition = layout.structureKind === 'dense'
      ? readDefinition(view, offset)
      : 0;
    if (layout.structureKind === 'dense') offset += controlWordBytes;
    denseDefinitions.push(definition);
    if (definition > 0) {
      if (offset !== Number(rowOffsets[row + 1])) {
        throw new LanceError('CORRUPT_FILE', 'Null PackedStruct row contains value bytes');
      }
      rowPayloads.push(undefined);
      continue;
    }
    if (offset + prefixBytes > Number(rowOffsets[row + 1]) || offset + prefixBytes > data.byteLength) {
      throw new LanceError('CORRUPT_FILE', 'Planar PackedStruct row length prefix is truncated');
    }
    const rowLength = bitsPerLength === 32
      ? BigInt(view.getUint32(offset, true))
      : view.getBigUint64(offset, true);
    offset += prefixBytes;
    const rowEnd = Number(rowOffsets[row + 1]);
    const remainingLength = rowEnd - offset;
    if (rowLength > BigInt(Number.MAX_SAFE_INTEGER) ||
        (rowLength !== BigInt(remainingLength) && rowLength !== BigInt(rowEnd - Number(rowOffsets[row])))) {
      throw new LanceError('CORRUPT_FILE', 'Planar PackedStruct row length does not match its row index');
    }
    rowPayloads.push({ start: offset, end: rowEnd });
    offset = rowEnd;
  }
  if (offset !== data.byteLength) {
    throw new LanceError('CORRUPT_FILE', 'Planar PackedStruct page contains unclaimed data bytes');
  }
  const visibleRows = layout.structureKind === 'sparse'
    ? materializedCount
    : BigInt(denseDefinitions.filter((definition) => definition === 0).length);
  for (let index = 0; index < rowPayloads.length; index += 1) {
    const payload = rowPayloads[index];
    if (payload === undefined) {
      if (layout.structureKind === 'dense') rootValidity[index] = false;
      continue;
    }
    const value = await decodeRow(data.subarray(payload.start, payload.end), visibleRows);
    values[storedRowPositions[index]!] = value;
    if (layout.structureKind === 'dense') rootValidity[index] = true;
  }
  return values;
}

async function decodePlanarPackedStructColumnLevelsPageValues(
  reader: LanceFileReader,
  columnIndex: number,
  pageIndex: number,
  page: LancePageMetadata,
  fields: readonly LancePackedStructField[],
  nullableRoot: boolean,
  nullableLayers: readonly boolean[],
  expectedStructuralLayers?: readonly LanceRepDefLayer[],
): Promise<LancePrimitiveLevelPage> {
  if (page.encoding.layoutPayload === undefined) {
    throw new LanceError('CORRUPT_FILE', 'Planar PackedStruct page has no layout payload');
  }
  const layout = parsePlanarPrimitiveLayout(page.encoding.layoutPayload);
  if (layout.structureKind !== 'sparse' || (layout.valueKind !== 2 && layout.valueKind !== 4)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'PackedStruct level scans require sparse Planar values');
  }
  let valueBufferCount = 0;
  if (layout.valueKind === 2) {
    let bitsPerOffset: bigint | undefined;
    for (const field of readProtoFields(layout.valueEncoding)) {
      if (field.number === 4) bitsPerOffset = asInteger(field, 'Planar PackedStruct offset width');
    }
    valueBufferCount = bitsPerOffset === undefined ? 1 : 2;
  }
  const decodedValues = layout.valueKind === 2
    ? await decodePlanarPackedStructPage(
      reader,
      columnIndex,
      pageIndex,
      page,
      fields,
      nullableRoot,
      nullableLayers,
      expectedStructuralLayers,
    )
    : [];
  const buffers = await reader.readPageBuffers(columnIndex, pageIndex);
  const decodedStructure = await decodePlanarSparseStructure(
    reader,
    layout.sparseStructuralLayers,
    page.numRows,
    buffers,
    valueBufferCount,
  );
  if (decodedStructure.structure.outerDomainSize !== Number(page.numRows) ||
      decodedStructure.structure.layers.length !== layout.sparseStructuralLayers.length ||
      buffers.length !== valueBufferCount + decodedStructure.buffersConsumed) {
    throw new LanceError('CORRUPT_FILE', 'Sparse PackedStruct structure buffers do not match the page layout');
  }
  validatePlanarPackedStructSparseStructure(
    decodedStructure.structure,
    nullableLayers,
    expectedStructuralLayers,
  );
  if (layout.valueKind === 4 && decodedStructure.materializedTerminalPositions.length !== 0) {
    throw new LanceError('CORRUPT_FILE', 'Sparse PackedStruct None values contain materialized descriptors');
  }
  if (layout.valueKind === 2 && decodedValues.length < decodedStructure.structure.terminalDomainSize) {
    throw new LanceError('CORRUPT_FILE', 'PackedStruct values do not cover the sparse terminal domain');
  }
  const items = Array.from(
    { length: decodedStructure.structure.terminalDomainSize },
    (_, index): LancePrimitiveLevelItem => {
      const value = decodedValues[index] ?? null;
      if (decodedStructure.materializedTerminalPositions.includes(index) &&
          (value === null || typeof value !== 'object' || value instanceof Uint8Array || Array.isArray(value))) {
        throw new LanceError('CORRUPT_FILE', 'Sparse PackedStruct materialized slot has no Struct value');
      }
      return { repetitionLevel: 0, definitionLevel: 0, value };
    },
  );
  return {
    numRows: page.numRows,
    layers: [],
    items,
    sparseStructure: decodedStructure.structure,
  };
}

/** A validated, row-major view of a dense FullZip float column. */
export class DenseFloatPage {
  constructor(
    readonly values: Float32Array | Float64Array,
    readonly dimension: number,
  ) {}

  get length(): number {
    return this.values.length / this.dimension;
  }

  row(index: number): number[] {
    const start = index * this.dimension;
    const result = new Array<number>(this.dimension);
    for (let i = 0; i < this.dimension; i += 1) result[i] = this.values[start + i]!;
    return result;
  }
}

export type FixedSizeListPage = DenseFloatPage | readonly LanceFixedSizeListValue[];

function materializeFixedSizeListPage(page: FixedSizeListPage): readonly LanceFixedSizeListValue[] {
  if (!(page instanceof DenseFloatPage)) return page;
  const rows = new Array<number[]>(page.length);
  for (let index = 0; index < rows.length; index += 1) rows[index] = page.row(index);
  return rows;
}

async function decodeFullZipFixedSizeListPage(
  reader: LanceFileReader,
  columnIndex: number,
  pageIndex: number,
  page: LancePageMetadata,
  logicalType: string,
  layout: FullZipValueLayout,
): Promise<FixedSizeListPage> {
  const schema = fixedSizeListShape(logicalType);
  const encoding = layout.fixedSizeList;
  if (encoding === undefined) {
    throw new LanceError('CORRUPT_FILE', 'Full-zip FixedSizeList field has a scalar value encoding');
  }
  if (encoding.layers.length !== schema.dimensions.length ||
    encoding.layers.some((layer, index) => layer.dimension !== schema.dimensions[index])) {
    throw new LanceError('CORRUPT_FILE', 'Full-zip FixedSizeList dimension does not match the schema');
  }
  if (layout.numItems !== page.numRows) {
    throw new LanceError('CORRUPT_FILE', 'Full-zip FixedSizeList item count does not match the page row count');
  }
  if (page.buffers.length !== 1) {
    throw new LanceError('CORRUPT_FILE', 'Full-zip FixedSizeList page must contain one buffer');
  }
  if (schema.itemType === 'null' && encoding.leafKind !== 'constant') {
    throw new LanceError('CORRUPT_FILE', 'Full-zip FixedSizeList Null leaves must use Constant encoding');
  }
  const leafBits = encoding.leafKind === 'flat' ? primitiveBitWidth(schema.itemType) : 0;
  const leafCompression = encoding.leafKind === 'flat'
    ? flatCompression(encoding.leafEncoding, leafBits)
    : undefined;
  if (leafCompression !== undefined) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Compressed full-zip FixedSizeList leaves are not supported');
  }
  const legacyZeroWidthNulls = layout.bitsPerValue === 0 &&
    encoding.leafKind === 'constant' &&
    encoding.layers.every((layer) => !layer.hasValidity);
  if (encoding.leafKind === 'constant' && !encoding.layers.at(-1)!.hasValidity && !legacyZeroWidthNulls) {
    throw new LanceError('CORRUPT_FILE', 'Constant null FixedSizeList leaves require item validity');
  }
  const layerValidityBytes = encoding.layers.map((layer, index) => {
    if (!layer.hasValidity) return 0;
    const childCount = schema.dimensions.slice(0, index + 1).reduce((count, dimension) => count * dimension, 1);
    return Math.ceil(childCount / 8);
  });
  const validityBytesPerRow = layerValidityBytes.reduce((total, size) => total + size, 0);
  const itemCountPerRow = schema.dimensions.reduce((total, dimension) => total * dimension, 1);
  if (schema.itemType === 'bool' && encoding.leafKind === 'flat' && itemCountPerRow % 8 !== 0) {
    throw new LanceError('CORRUPT_FILE', 'Full-zip boolean FixedSizeList dimensions must be byte aligned');
  }
  const valueBytesPerRow = encoding.leafKind === 'constant'
    ? 0
    : schema.itemType === 'bool'
      ? itemCountPerRow / 8
      : primitiveByteWidth(schema.itemType) * itemCountPerRow;
  const bytesPerRow = validityBytesPerRow + valueBytesPerRow;
  const expectedBits = bytesPerRow * 8;
  if (!Number.isSafeInteger(expectedBits) || layout.bitsPerValue !== expectedBits) {
    throw new LanceError('CORRUPT_FILE', 'Full-zip FixedSizeList value width does not match its descriptor');
  }
  const rowCount = legacyRowCount(page.numRows);
  const expectedBytes = rowCount * bytesPerRow;
  if (!Number.isSafeInteger(expectedBytes)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Full-zip FixedSizeList page is too large for this runtime');
  }
  const [encoded] = await reader.readPageBuffers(columnIndex, pageIndex);
  if (encoded === undefined || encoded.byteLength !== expectedBytes) {
    throw new LanceError('CORRUPT_FILE', 'Full-zip FixedSizeList buffer length does not match its row count');
  }

  if (encoding.leafKind === 'flat' && encoding.layers.length === 1 &&
      validityBytesPerRow === 0 && (schema.itemType === 'float' || schema.itemType === 'double')) {
    const width = schema.itemType === 'float' ? 4 : 8;
    if (littleEndian && encoded.byteOffset % width === 0) {
      const values = width === 4
        ? new Float32Array(encoded.buffer, encoded.byteOffset, rowCount * itemCountPerRow)
        : new Float64Array(encoded.buffer, encoded.byteOffset, rowCount * itemCountPerRow);
      return new DenseFloatPage(values, itemCountPerRow);
    }
    const view = new DataView(encoded.buffer, encoded.byteOffset, encoded.byteLength);
    const rows: number[][] = new Array(rowCount);
    for (let row = 0; row < rowCount; row += 1) {
      const rowValues = new Array<number>(itemCountPerRow);
      const start = row * bytesPerRow;
      for (let item = 0; item < itemCountPerRow; item += 1) {
        const offset = start + item * width;
        rowValues[item] = width === 4 ? view.getFloat32(offset, true) : view.getFloat64(offset, true);
      }
      rows[row] = rowValues;
    }
    return rows;
  }

  const rows: LanceFixedSizeListValue[] = [];
  for (let row = 0; row < rowCount; row += 1) {
    const rowOffset = row * bytesPerRow;
    let validityOffset = rowOffset;
    const validityByLayer: Array<readonly boolean[] | undefined> = [];
    for (let layerIndex = 0; layerIndex < encoding.layers.length; layerIndex += 1) {
      const layer = encoding.layers[layerIndex]!;
      const byteLength = layerValidityBytes[layerIndex]!;
      if (!layer.hasValidity) {
        validityByLayer.push(undefined);
        continue;
      }
      const childCount = schema.dimensions.slice(0, layerIndex + 1)
        .reduce((count, dimension) => count * dimension, 1);
      validityByLayer.push(decodePlanarFixedSizeListValidity(
        encoded.subarray(validityOffset, validityOffset + byteLength),
        childCount,
        'Full-zip FixedSizeList',
      ));
      validityOffset += byteLength;
    }
    const valueOffset = rowOffset + validityBytesPerRow;
    const leafValidity = validityByLayer.at(-1);
    if (encoding.leafKind === 'constant' && leafValidity?.some(Boolean)) {
      throw new LanceError('CORRUPT_FILE', 'Constant null FixedSizeList leaf has a valid item');
    }
    const items: LancePrimitiveValue[] = [];
    for (let item = 0; item < itemCountPerRow; item += 1) {
      if (encoding.leafKind === 'constant') {
        items.push(null);
      } else if (schema.itemType === 'bool') {
        items.push((encoded[valueOffset + Math.floor(item / 8)]! & (1 << (item % 8))) !== 0);
      } else {
        const width = primitiveByteWidth(schema.itemType);
        items.push(decodeScalar(encoded, valueOffset + item * width, schema.itemType));
      }
    }
    rows.push(assemblePlanarFixedSizeListValues(items, 1, encoding.layers, validityByLayer)[0] as LanceFixedSizeListValue);
  }
  return rows;
}

function legacyArrayVariant(bytes: Uint8Array): { readonly number: number; readonly value: Uint8Array } {
  const variants = readProtoFields(bytes).filter((field) => field.number >= 1 && field.number <= 21);
  if (variants.length !== 1) {
    throw new LanceError('CORRUPT_FILE', 'Legacy array encoding must contain exactly one variant');
  }
  return { number: variants[0]!.number, value: asBytes(variants[0]!, 'legacy array encoding') };
}

function legacyRowCount(count: bigint): number {
  if (count < 0n || count > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Legacy array page is too large for this runtime');
  }
  return Number(count);
}

async function legacyBuffer(
  reader: LanceFileReader,
  columnIndex: number,
  pageIndex: number,
  bufferEncoding: Uint8Array,
): Promise<Uint8Array> {
  let index = 0n;
  let type = 0n;
  for (const field of readProtoFields(bufferEncoding)) {
    if (field.number === 1) index = asInteger(field, 'legacy buffer index');
    else if (field.number === 2) type = asInteger(field, 'legacy buffer type');
  }
  if (index < 0n || index > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Legacy buffer index is too large for this runtime');
  }
  const bufferIndex = Number(index);
  let buffers: readonly Uint8Array[];
  if (type === 0n) buffers = await reader.readPageBuffers(columnIndex, pageIndex);
  else if (type === 1n) buffers = await reader.readColumnBuffers(columnIndex);
  else if (type === 2n) return reader.readGlobalBuffer(bufferIndex);
  else throw new LanceError('CORRUPT_FILE', 'Legacy buffer has an unknown storage type');
  const buffer = buffers[bufferIndex];
  if (buffer === undefined) {
    throw new LanceError('CORRUPT_FILE', 'Legacy encoding references a missing buffer');
  }
  return buffer;
}

async function legacyImplicitPageBuffers(
  reader: LanceFileReader,
  columnIndex: number,
  pageIndex: number,
  bufferIndex: number,
  bufferCount: number,
  encodingName: string,
): Promise<readonly Uint8Array[]> {
  if (!Number.isSafeInteger(bufferIndex) || bufferIndex < 0 ||
    !Number.isSafeInteger(bufferCount) || bufferCount < 1 ||
    !Number.isSafeInteger(bufferIndex + bufferCount)) {
    throw new LanceError('CORRUPT_FILE', `${encodingName} page buffer range is invalid`);
  }
  const buffers = await reader.readPageBuffers(columnIndex, pageIndex);
  if (buffers.length !== bufferIndex + bufferCount ||
    buffers.slice(bufferIndex, bufferIndex + bufferCount).some((buffer) => buffer === undefined)) {
    throw new LanceError('CORRUPT_FILE', `${encodingName} page buffers do not match its encoding tree`);
  }
  return buffers.slice(bufferIndex, bufferIndex + bufferCount);
}

async function legacyImplicitPageBuffer(
  reader: LanceFileReader,
  columnIndex: number,
  pageIndex: number,
  bufferIndex: number,
  encodingName: string,
): Promise<Uint8Array> {
  const [buffer] = await legacyImplicitPageBuffers(
    reader, columnIndex, pageIndex, bufferIndex, 1, encodingName,
  );
  return buffer!;
}

function legacyFlatLayout(bytes: Uint8Array): {
  readonly bitsPerValue: bigint;
  readonly bufferEncoding: Uint8Array;
  readonly compression: LanceBufferCompression | undefined;
} {
  let bitsPerValue: bigint | undefined;
  let bufferEncoding: Uint8Array | undefined;
  let compression: LanceBufferCompression | undefined;
  for (const field of readProtoFields(bytes)) {
    if (field.number === 1) bitsPerValue = asInteger(field, 'legacy flat value width');
    else if (field.number === 2) bufferEncoding = asBytes(field, 'legacy flat buffer');
    else if (field.number === 3) {
      let scheme: string | undefined;
      for (const compressionField of readProtoFields(asBytes(field, 'legacy flat compression'))) {
        if (compressionField.number === 1) scheme = asString(compressionField, 'legacy compression scheme');
      }
      if (scheme === 'none') compression = undefined;
      else if (scheme === 'lz4' || scheme === 'zstd') compression = scheme;
      else throw new LanceError('UNSUPPORTED_FEATURE', `Legacy flat compression ${scheme ?? '(unspecified)'} is not supported`);
    }
  }
  if (bitsPerValue === undefined || bufferEncoding === undefined) {
    throw new LanceError('CORRUPT_FILE', 'Legacy flat encoding is missing its width or value buffer');
  }
  return { bitsPerValue, bufferEncoding, compression };
}

function legacyFlatByteLength(numValues: bigint, bitsPerValue: bigint): number {
  const byteLength = (numValues * bitsPerValue + 7n) / 8n;
  if (byteLength > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Legacy flat buffer is too large for this runtime');
  }
  return Number(byteLength);
}

async function decodeLegacyFlatBuffer(
  reader: LanceFileReader,
  columnIndex: number,
  pageIndex: number,
  encoding: Uint8Array,
  expectedBitsPerValue: bigint,
  expectedByteLength?: number,
): Promise<Uint8Array> {
  const flat = legacyFlatLayout(encoding);
  if (flat.bitsPerValue !== expectedBitsPerValue) {
    throw new LanceError('CORRUPT_FILE', 'Legacy flat value width does not match the field type');
  }
  let valueBytes = await legacyBuffer(reader, columnIndex, pageIndex, flat.bufferEncoding);
  if (flat.compression !== undefined) {
    valueBytes = await reader.decompressBuffer(flat.compression, valueBytes, expectedByteLength);
  }
  if (expectedByteLength !== undefined && valueBytes.byteLength !== expectedByteLength) {
    throw new LanceError('CORRUPT_FILE', 'Legacy flat buffer length does not match its row count');
  }
  return valueBytes;
}

async function decodeLegacyBinaryBytes(
  reader: LanceFileReader,
  columnIndex: number,
  pageIndex: number,
  encoding: Uint8Array,
): Promise<Uint8Array> {
  const variant = legacyArrayVariant(encoding);
  if (variant.number !== 1) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Legacy binary byte values must use flat encoding');
  }
  return decodeLegacyFlatBuffer(reader, columnIndex, pageIndex, variant.value, 8n);
}

async function decodeLegacyBinaryEncoding(
  reader: LanceFileReader,
  columnIndex: number,
  pageIndex: number,
  encoding: Uint8Array,
  logicalType: string,
  numRows: bigint,
  depth: number,
): Promise<LancePrimitiveValue[]> {
  if (!isVariableWidthType(logicalType)) {
    throw new LanceError('CORRUPT_FILE', 'Legacy binary encoding does not match the field type');
  }
  let indicesEncoding: Uint8Array | undefined;
  let bytesEncoding: Uint8Array | undefined;
  let nullAdjustment = 0n;
  for (const field of readProtoFields(encoding)) {
    if (field.number === 1) indicesEncoding = asBytes(field, 'legacy binary indices');
    else if (field.number === 2) bytesEncoding = asBytes(field, 'legacy binary bytes');
    else if (field.number === 3) nullAdjustment = asInteger(field, 'legacy binary null adjustment');
  }
  if (indicesEncoding === undefined || bytesEncoding === undefined) {
    throw new LanceError('CORRUPT_FILE', 'Legacy binary encoding is missing indices or bytes');
  }
  const rowCount = legacyRowCount(numRows);
  if (rowCount > 0 && nullAdjustment === 0n) {
    throw new LanceError('CORRUPT_FILE', 'Legacy binary null adjustment must be positive');
  }
  const [indices, valueBytes] = await Promise.all([
    decodeLegacyArrayEncoding(
      reader, columnIndex, pageIndex, indicesEncoding, 'uint64', numRows, depth + 1,
    ),
    decodeLegacyBinaryBytes(reader, columnIndex, pageIndex, bytesEncoding),
  ]);
  if (indices.length !== rowCount) {
    throw new LanceError('CORRUPT_FILE', 'Legacy binary indices do not match the row count');
  }
  if (rowCount > 0 && nullAdjustment <= BigInt(valueBytes.byteLength)) {
    throw new LanceError('CORRUPT_FILE', 'Legacy binary null adjustment must exceed the values buffer length');
  }
  const decoded: LancePrimitiveValue[] = [];
  const textDecoder = logicalType === 'string' || logicalType === 'large_string'
    ? new TextDecoder('utf-8', { fatal: true, ignoreBOM: true })
    : undefined;
  let previousEnd = 0n;
  for (const index of indices) {
    if (typeof index !== 'bigint' || index < 0n) {
      throw new LanceError('CORRUPT_FILE', 'Legacy binary indices must be unsigned integers');
    }
    const isNull = index >= nullAdjustment;
    const end = isNull ? index - nullAdjustment : index;
    if (end < previousEnd || end > BigInt(valueBytes.byteLength)) {
      throw new LanceError('CORRUPT_FILE', 'Legacy binary indices extend past or move backward in the values buffer');
    }
    const startOffset = Number(previousEnd);
    const endOffset = Number(end);
    if (isNull) {
      decoded.push(null);
    } else {
      const value = valueBytes.subarray(startOffset, endOffset);
      if (textDecoder === undefined) {
        decoded.push(value.slice());
      } else {
        try {
          decoded.push(textDecoder.decode(value));
        } catch (error) {
          throw new LanceError('CORRUPT_FILE', 'Legacy string value contains invalid UTF-8', { cause: error });
        }
      }
    }
    previousEnd = end;
  }
  if (previousEnd !== BigInt(valueBytes.byteLength)) {
    throw new LanceError('CORRUPT_FILE', 'Legacy binary indices do not cover the values buffer');
  }
  return decoded;
}

async function decodeLegacyDictionaryEncoding(
  reader: LanceFileReader,
  columnIndex: number,
  pageIndex: number,
  encoding: Uint8Array,
  logicalType: string,
  numRows: bigint,
  depth: number,
): Promise<LancePrimitiveValue[]> {
  let indicesEncoding: Uint8Array | undefined;
  let itemsEncoding: Uint8Array | undefined;
  let numDictionaryItems = 0n;
  for (const field of readProtoFields(encoding)) {
    if (field.number === 1) indicesEncoding = asBytes(field, 'legacy dictionary indices');
    else if (field.number === 2) itemsEncoding = asBytes(field, 'legacy dictionary items');
    else if (field.number === 3) numDictionaryItems = asInteger(field, 'legacy dictionary item count');
  }
  if (indicesEncoding === undefined || itemsEncoding === undefined) {
    throw new LanceError('CORRUPT_FILE', 'Legacy dictionary encoding is missing indices or items');
  }
  if (numDictionaryItems > 0xffff_ffffn) {
    throw new LanceError('CORRUPT_FILE', 'Legacy dictionary item count exceeds its 32-bit field');
  }
  const itemCount = legacyRowCount(numDictionaryItems);
  const explicitDictionary = logicalType.startsWith('dict:');
  const [indices, items] = await Promise.all([
    decodeLegacyArrayEncoding(
      reader, columnIndex, pageIndex, indicesEncoding,
      explicitDictionary ? primitiveDictionaryIndexType(logicalType) : 'uint8',
      numRows, depth + 1,
    ),
    decodeLegacyArrayEncoding(
      reader, columnIndex, pageIndex, itemsEncoding, primitiveValueType(logicalType), numDictionaryItems, depth + 1,
    ),
  ]);
  if (indices.length !== legacyRowCount(numRows) || items.length !== itemCount) {
    throw new LanceError('CORRUPT_FILE', 'Legacy dictionary children have inconsistent lengths');
  }
  return indices.map((index) => {
    if (index === null) return null;
    const code = dictionaryIndexAsNumber(index);
    if (!explicitDictionary && code === 0) return null;
    const item = items[explicitDictionary ? code : code - 1];
    if (item === undefined) {
      throw new LanceError('CORRUPT_FILE', 'Legacy dictionary index is outside the dictionary');
    }
    return item;
  });
}

function parseFsstSymbolTable(bytes: Uint8Array): {
  readonly decoderSwitchOn: boolean;
  readonly symbols: readonly Uint8Array[];
} {
  if (bytes.byteLength !== 2312) {
    throw new LanceError('CORRUPT_FILE', 'FSST symbol table has an invalid length');
  }
  const info = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength).getBigUint64(0, true);
  if ((info >> 32n) !== 0x4653_5354n) {
    throw new LanceError('CORRUPT_FILE', 'FSST symbol table has an invalid magic value');
  }
  const decoderSwitchOn = (info & (1n << 24n)) !== 0n;
  const symbolCount = Number(info & 0xffn);
  const lengthsStart = 8 + symbolCount * 8;
  const symbols: Uint8Array[] = [];
  for (let index = 0; index < symbolCount; index += 1) {
    const length = bytes[lengthsStart + index]!;
    if (length < 1 || length > 8) {
      throw new LanceError('CORRUPT_FILE', `FSST symbol ${index} has an invalid length`);
    }
    const start = 8 + index * 8;
    symbols.push(bytes.subarray(start, start + length).slice());
  }
  if (decoderSwitchOn && symbolCount === 0) {
    throw new LanceError('CORRUPT_FILE', 'FSST symbol table has no symbols');
  }
  return { decoderSwitchOn, symbols };
}

function decodeFsstValue(
  compressed: Uint8Array,
  table: { readonly decoderSwitchOn: boolean; readonly symbols: readonly Uint8Array[] },
): Uint8Array {
  if (!table.decoderSwitchOn) return compressed.slice();
  const pieces: Uint8Array[] = [];
  let outputLength = 0;
  for (let index = 0; index < compressed.byteLength;) {
    const code = compressed[index]!;
    let piece: Uint8Array;
    if (code === 255) {
      if (index + 1 >= compressed.byteLength) {
        throw new LanceError('CORRUPT_FILE', 'FSST escape has no literal byte');
      }
      piece = compressed.subarray(index + 1, index + 2);
      index += 2;
    } else {
      piece = table.symbols[code]!;
      if (piece === undefined) {
        throw new LanceError('CORRUPT_FILE', `FSST value uses undefined symbol ${code}`);
      }
      index += 1;
    }
    if (outputLength > Number.MAX_SAFE_INTEGER - piece.byteLength) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'FSST output is too large for this runtime');
    }
    pieces.push(piece);
    outputLength += piece.byteLength;
  }
  const output = new Uint8Array(outputLength);
  let offset = 0;
  for (const piece of pieces) {
    output.set(piece, offset);
    offset += piece.byteLength;
  }
  return output;
}

async function decodeLegacyFsstEncoding(
  reader: LanceFileReader,
  columnIndex: number,
  pageIndex: number,
  encoding: Uint8Array,
  logicalType: string,
  numRows: bigint,
  depth: number,
): Promise<LancePrimitiveValue[]> {
  if (!isVariableWidthType(logicalType)) {
    throw new LanceError('CORRUPT_FILE', 'Legacy FSST encoding does not match a variable-width field');
  }
  let binaryEncoding: Uint8Array | undefined;
  let symbolTableEncoding: Uint8Array | undefined;
  for (const field of readProtoFields(encoding)) {
    if (field.number === 1) binaryEncoding = asBytes(field, 'legacy FSST binary encoding');
    else if (field.number === 2) symbolTableEncoding = asBytes(field, 'legacy FSST symbol table');
  }
  if (binaryEncoding === undefined || symbolTableEncoding === undefined) {
    throw new LanceError('CORRUPT_FILE', 'Legacy FSST encoding is missing its binary child or symbol table');
  }
  const table = parseFsstSymbolTable(symbolTableEncoding);
  const compressedValues = await decodeLegacyArrayEncoding(
    reader, columnIndex, pageIndex, binaryEncoding, 'binary', numRows, depth + 1,
  );
  const textDecoder = logicalType === 'string' || logicalType === 'large_string'
    ? new TextDecoder('utf-8', { fatal: true, ignoreBOM: true })
    : undefined;
  return compressedValues.map((compressed) => {
    if (compressed === null) return null;
    if (!(compressed instanceof Uint8Array)) {
      throw new LanceError('CORRUPT_FILE', 'Legacy FSST child did not decode to bytes');
    }
    const value = decodeFsstValue(compressed, table);
    if (textDecoder === undefined) return value;
    try {
      return textDecoder.decode(value);
    } catch (error) {
      throw new LanceError('CORRUPT_FILE', 'Legacy FSST string contains invalid UTF-8', { cause: error });
    }
  });
}

async function decodeLegacyFixedSizeBinaryEncoding(
  reader: LanceFileReader,
  columnIndex: number,
  pageIndex: number,
  encoding: Uint8Array,
  logicalType: string,
  numRows: bigint,
): Promise<LancePrimitiveValue[]> {
  let bytesEncoding: Uint8Array | undefined;
  let byteWidth = 0n;
  for (const field of readProtoFields(encoding)) {
    if (field.number === 1) bytesEncoding = asBytes(field, 'legacy fixed-size binary bytes');
    else if (field.number === 2) byteWidth = asInteger(field, 'legacy fixed-size binary width');
  }
  if (bytesEncoding === undefined) {
    throw new LanceError('CORRUPT_FILE', 'Legacy fixed-size binary encoding has no bytes child');
  }
  if (byteWidth > 0xffff_ffffn) {
    throw new LanceError('CORRUPT_FILE', 'Legacy fixed-size binary width exceeds its 32-bit field');
  }
  const fixedBinary = /^fixed_size_binary:(\d+)$/u.exec(logicalType);
  if (!isVariableWidthType(logicalType) && fixedBinary === null) {
    throw new LanceError('CORRUPT_FILE', 'Legacy fixed-size binary encoding does not match the field type');
  }
  if (fixedBinary !== null && BigInt(fixedBinary[1]!) !== byteWidth) {
    throw new LanceError('CORRUPT_FILE', 'Legacy fixed-size binary width does not match the field type');
  }
  const rowCount = legacyRowCount(numRows);
  const expectedLength = legacyFlatByteLength(numRows * byteWidth, 8n);
  const valueBytes = await decodeLegacyBinaryBytes(reader, columnIndex, pageIndex, bytesEncoding);
  if (valueBytes.byteLength !== expectedLength) {
    throw new LanceError('CORRUPT_FILE', 'Legacy fixed-size binary byte count does not match its row count');
  }
  const byteCount = Number(byteWidth);
  const textDecoder = logicalType === 'string' || logicalType === 'large_string'
    ? new TextDecoder('utf-8', { fatal: true, ignoreBOM: true })
    : undefined;
  const values: LancePrimitiveValue[] = [];
  for (let row = 0; row < rowCount; row += 1) {
    const value = valueBytes.subarray(row * byteCount, (row + 1) * byteCount);
    if (textDecoder === undefined) {
      values.push(value.slice());
    } else {
      try {
        values.push(textDecoder.decode(value));
      } catch (error) {
        throw new LanceError('CORRUPT_FILE', 'Legacy fixed-size string contains invalid UTF-8', { cause: error });
      }
    }
  }
  return values;
}

function isLegacyIntegerType(logicalType: string): boolean {
  return logicalType === 'int8' || logicalType === 'int16' || logicalType === 'int32' || logicalType === 'int64' ||
    logicalType === 'uint8' || logicalType === 'uint16' || logicalType === 'uint32' || logicalType === 'uint64' ||
    logicalType === 'date32:day' || logicalType === 'date64:ms' ||
    logicalType === 'time32:s' || logicalType === 'time32:ms' ||
    logicalType === 'time64:us' || logicalType === 'time64:ns' ||
    logicalType.startsWith('timestamp:') || logicalType.startsWith('duration:');
}

function isLegacySignedIntegerType(logicalType: string): boolean {
  return logicalType === 'int8' || logicalType === 'int16' || logicalType === 'int32' || logicalType === 'int64' ||
    logicalType === 'date32:day' || logicalType === 'date64:ms' ||
    logicalType === 'time32:s' || logicalType === 'time32:ms' ||
    logicalType === 'time64:us' || logicalType === 'time64:ns' ||
    logicalType.startsWith('timestamp:') || logicalType.startsWith('duration:');
}

function legacyPackedScalar(
  value: bigint,
  logicalType: string,
  compressedBits: number,
  signed: boolean,
): LancePrimitiveValue {
  if (!isLegacyIntegerType(logicalType)) {
    throw new LanceError('UNSUPPORTED_FEATURE', `Legacy bitpacked type ${logicalType} is not an integer`);
  }
  const outputBits = primitiveBitWidth(logicalType);
  if (signed && !isLegacySignedIntegerType(logicalType)) {
    throw new LanceError('CORRUPT_FILE', 'Legacy bitpacked signed flag does not match the field type');
  }
  let expanded = value;
  if (signed && (value & (1n << BigInt(compressedBits - 1))) !== 0n) {
    expanded = value - (1n << BigInt(compressedBits));
  }
  if (!signed && isLegacySignedIntegerType(logicalType) && expanded >= (1n << BigInt(outputBits - 1))) {
    throw new LanceError('CORRUPT_FILE', 'Legacy non-negative bitpacked value exceeds the signed field range');
  }
  const mask = (1n << BigInt(outputBits)) - 1n;
  let littleEndian = expanded & mask;
  const encoded = new Uint8Array(outputBits / 8);
  for (let index = 0; index < encoded.byteLength; index += 1) {
    encoded[index] = Number(littleEndian & 0xffn);
    littleEndian >>= 8n;
  }
  return decodeScalar(encoded, 0, logicalType);
}

function readLegacyPackedValue(bytes: Uint8Array, bitOffset: number, bitWidth: number): bigint {
  let value = 0n;
  for (let bit = 0; bit < bitWidth; bit += 1) {
    const sourceBit = bitOffset + bit;
    const byte = bytes[Math.floor(sourceBit / 8)];
    if (byte === undefined) {
      throw new LanceError('CORRUPT_FILE', 'Legacy bitpacked value extends past its buffer');
    }
    if ((byte & (1 << (sourceBit % 8))) !== 0) value |= 1n << BigInt(bit);
  }
  return value;
}

async function decodeLegacyBitpackedEncoding(
  reader: LanceFileReader,
  columnIndex: number,
  pageIndex: number,
  encoding: Uint8Array,
  logicalType: string,
  numRows: bigint,
  nonNegative: boolean,
): Promise<LancePrimitiveValue[]> {
  let compressedBits: bigint | undefined;
  let uncompressedBits: bigint | undefined;
  let bufferEncoding: Uint8Array | undefined;
  let signed = false;
  for (const field of readProtoFields(encoding)) {
    if (field.number === 1) compressedBits = asInteger(field, 'legacy compressed bit width');
    else if (field.number === 2) uncompressedBits = asInteger(field, 'legacy uncompressed bit width');
    else if (field.number === 3) bufferEncoding = asBytes(field, 'legacy bitpacked buffer');
    else if (field.number === 4 && !nonNegative) {
      const flag = asInteger(field, 'legacy bitpacked signed flag');
      if (flag !== 0n && flag !== 1n) {
        throw new LanceError('CORRUPT_FILE', 'Legacy bitpacked signed flag must be a boolean');
      }
      signed = flag === 1n;
    }
  }
  if (compressedBits === undefined || uncompressedBits === undefined || bufferEncoding === undefined) {
    throw new LanceError('CORRUPT_FILE', 'Legacy bitpacked encoding is missing its widths or value buffer');
  }
  const rowCount = legacyRowCount(numRows);
  if (!isLegacyIntegerType(logicalType) || uncompressedBits !== BigInt(primitiveBitWidth(logicalType)) ||
    ![8n, 16n, 32n, 64n].includes(uncompressedBits)) {
    throw new LanceError('CORRUPT_FILE', 'Legacy bitpacked width does not match an integer field');
  }
  if (compressedBits > uncompressedBits || compressedBits > 64n || (compressedBits === 0n && !nonNegative)) {
    throw new LanceError('CORRUPT_FILE', 'Legacy bitpacked width is invalid');
  }
  const bitsPerValue = Number(compressedBits);
  const output: LancePrimitiveValue[] = new Array(rowCount);
  const valueBytes = await legacyBuffer(reader, columnIndex, pageIndex, bufferEncoding);

  if (!nonNegative) {
    const expectedLength = legacyFlatByteLength(numRows, compressedBits);
    if (valueBytes.byteLength !== expectedLength) {
      throw new LanceError('CORRUPT_FILE', 'Legacy bitpacked buffer length does not match its row count');
    }
    for (let row = 0; row < rowCount; row += 1) {
      const value = readLegacyPackedValue(valueBytes, row * bitsPerValue, bitsPerValue);
      output[row] = legacyPackedScalar(value, logicalType, bitsPerValue, signed);
    }
    return output;
  }

  const valuesPerChunk = 1024;
  const chunkBits = valuesPerChunk * bitsPerValue;
  const chunkBytes = chunkBits / 8;
  const chunkCount = Math.ceil(rowCount / valuesPerChunk);
  const expectedLength = chunkCount * chunkBytes;
  if (!Number.isSafeInteger(expectedLength) || valueBytes.byteLength !== expectedLength) {
    throw new LanceError('CORRUPT_FILE', 'Legacy FastLanes bitpacked buffer length does not match its row count');
  }
  const elementBits = Number(uncompressedBits);
  const lanes = 1024 / elementBits;
  const bytesPerElement = elementBits / 8;
  const fastLanesOrder = [0, 4, 2, 6, 1, 5, 3, 7] as const;
  for (let chunkIndex = 0; chunkIndex < chunkCount; chunkIndex += 1) {
    const chunkOffset = chunkIndex * chunkBytes;
    for (let row = 0; row < elementBits; row += 1) {
      for (let lane = 0; lane < lanes; lane += 1) {
        const outputIndex = chunkIndex * valuesPerChunk +
          fastLanesOrder[Math.floor(row / 8)]! * 16 + (row % 8) * 128 + lane;
        if (outputIndex >= rowCount) continue;
        let value = 0n;
        if (bitsPerValue > 0) {
          const bitOffset = row * bitsPerValue;
          const wordIndex = Math.floor(bitOffset / elementBits);
          const offsetInWord = bitOffset % elementBits;
          const wordOffset = chunkOffset + (wordIndex * lanes + lane) * bytesPerElement;
          let word = 0n;
          for (let byte = 0; byte < bytesPerElement; byte += 1) {
            word |= BigInt(valueBytes[wordOffset + byte]!) << BigInt(byte * 8);
          }
          value = word >> BigInt(offsetInWord);
          if (offsetInWord + bitsPerValue > elementBits) {
            const nextWordOffset = chunkOffset + ((wordIndex + 1) * lanes + lane) * bytesPerElement;
            let nextWord = 0n;
            for (let byte = 0; byte < bytesPerElement; byte += 1) {
              nextWord |= BigInt(valueBytes[nextWordOffset + byte]!) << BigInt(byte * 8);
            }
            value |= nextWord << BigInt(elementBits - offsetInWord);
          }
          value &= (1n << BigInt(bitsPerValue)) - 1n;
        }
        output[outputIndex] = legacyPackedScalar(value, logicalType, Math.max(1, bitsPerValue), false);
      }
    }
  }
  return output;
}

async function decodeLegacyRleEncoding(
  reader: LanceFileReader,
  columnIndex: number,
  pageIndex: number,
  encoding: Uint8Array,
  logicalType: string,
  numRows: bigint,
  bufferIndex: number,
): Promise<LancePrimitiveValue[]> {
  if (logicalType === 'null' || isVariableWidthType(logicalType)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Legacy RLE requires a fixed-width primitive type');
  }
  let bitsPerValue: bigint | undefined;
  for (const field of readProtoFields(encoding)) {
    if (field.number === 1) bitsPerValue = asInteger(field, 'legacy RLE value width');
  }
  const typeBits = primitiveBitWidth(logicalType);
  if (bitsPerValue === undefined || ![8n, 16n, 32n, 64n, 128n].includes(bitsPerValue) ||
    bitsPerValue !== BigInt(typeBits)) {
    throw new LanceError('CORRUPT_FILE', 'Legacy RLE width does not match an 8- to 128-bit field');
  }
  const rowCount = legacyRowCount(numRows);
  legacyFlatByteLength(numRows, bitsPerValue);
  const buffers = await legacyImplicitPageBuffers(
    reader, columnIndex, pageIndex, bufferIndex, 2, 'Legacy RLE',
  );
  const valuesBuffer = buffers[0]!;
  const runLengths = buffers[1]!;
  const valueWidth = Number(bitsPerValue / 8n);
  if (valuesBuffer.byteLength % valueWidth !== 0 ||
    valuesBuffer.byteLength / valueWidth !== runLengths.byteLength) {
    throw new LanceError('CORRUPT_FILE', 'Legacy RLE value and run-length counts do not match');
  }
  const runCount = valuesBuffer.byteLength / valueWidth;
  const output = new Array<LancePrimitiveValue>(rowCount);
  let outputIndex = 0;
  for (let run = 0; run < runCount; run += 1) {
    const runLength = runLengths[run]!;
    if (runLength === 0 || runLength > rowCount - outputIndex) {
      throw new LanceError('CORRUPT_FILE', 'Legacy RLE runs do not match the page row count');
    }
    const value = decodeScalar(valuesBuffer, run * valueWidth, logicalType);
    for (let offset = 0; offset < runLength; offset += 1) {
      output[outputIndex] = value;
      outputIndex += 1;
    }
  }
  if (outputIndex !== rowCount) {
    throw new LanceError('CORRUPT_FILE', 'Legacy RLE runs do not cover the page row count');
  }
  return output;
}

async function decodeLegacyArrayEncoding(
  reader: LanceFileReader,
  columnIndex: number,
  pageIndex: number,
  bytes: Uint8Array,
  logicalType: string,
  numRows: bigint,
  depth = 0,
  implicitBufferIndex = 0,
): Promise<LancePrimitiveValue[]> {
  if (depth > 64) {
    throw new LanceError('CORRUPT_FILE', 'Legacy array encoding tree is too deeply nested');
  }
  const rowCount = legacyRowCount(numRows);
  const variant = legacyArrayVariant(bytes);
  if (variant.number === 1) {
    if (logicalType === 'null' || isVariableWidthType(logicalType)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Legacy flat encoding requires a fixed-width primitive type');
    }
    const bitsPerValue = BigInt(primitiveBitWidth(logicalType));
    const valueBytes = await decodeLegacyFlatBuffer(
      reader,
      columnIndex,
      pageIndex,
      variant.value,
      bitsPerValue,
      legacyFlatByteLength(numRows, bitsPerValue),
    );
    const width = primitiveByteWidth(logicalType);
    const values: LancePrimitiveValue[] = [];
    for (let row = 0; row < rowCount; row += 1) {
      if (logicalType === 'bool') {
        values.push((valueBytes[Math.floor(row / 8)]! & (1 << (row % 8))) !== 0);
      } else {
        values.push(decodeScalar(valueBytes, row * width, logicalType));
      }
    }
    return values;
  }
  if (variant.number === 2) {
    const nullability = readProtoFields(variant.value).filter((field) => field.number >= 1 && field.number <= 3);
    if (nullability.length !== 1) {
      throw new LanceError('CORRUPT_FILE', 'Legacy nullable encoding must contain exactly one variant');
    }
    const nullable = nullability[0]!;
    const nullableValue = asBytes(nullable, 'legacy nullable encoding');
    if (nullable.number === 1) {
      let valuesEncoding: Uint8Array | undefined;
      for (const field of readProtoFields(nullableValue)) {
        if (field.number === 1) valuesEncoding = asBytes(field, 'legacy non-null values');
      }
      if (valuesEncoding === undefined) {
        throw new LanceError('CORRUPT_FILE', 'Legacy non-null encoding has no values');
      }
      return decodeLegacyArrayEncoding(
        reader, columnIndex, pageIndex, valuesEncoding, logicalType, numRows, depth + 1,
        implicitBufferIndex,
      );
    }
    if (nullable.number === 3) return Array.from({ length: rowCount }, () => null);
    let validityEncoding: Uint8Array | undefined;
    let valuesEncoding: Uint8Array | undefined;
    for (const field of readProtoFields(nullableValue)) {
      if (field.number === 1) validityEncoding = asBytes(field, 'legacy validity encoding');
      else if (field.number === 2) valuesEncoding = asBytes(field, 'legacy nullable values');
    }
    if (validityEncoding === undefined || valuesEncoding === undefined) {
      throw new LanceError('CORRUPT_FILE', 'Legacy nullable encoding is missing validity or values');
    }
    const [validity, values] = await Promise.all([
      decodeLegacyArrayEncoding(
        reader, columnIndex, pageIndex, validityEncoding, 'bool', numRows, depth + 1,
        implicitBufferIndex,
      ),
      decodeLegacyArrayEncoding(
        reader, columnIndex, pageIndex, valuesEncoding, logicalType, numRows, depth + 1,
        implicitBufferIndex + 1,
      ),
    ]);
    if (validity.length !== rowCount || values.length !== rowCount) {
      throw new LanceError('CORRUPT_FILE', 'Legacy nullable children have inconsistent lengths');
    }
    return values.map((value, index) => {
      if (typeof validity[index] !== 'boolean') {
        throw new LanceError('CORRUPT_FILE', 'Legacy validity encoding contains a non-boolean value');
      }
      return validity[index] ? value! : null;
    });
  }
  if (variant.number === 13) {
    let value: Uint8Array<ArrayBufferLike> = new Uint8Array(0);
    for (const field of readProtoFields(variant.value)) {
      if (field.number === 1) value = asBytes(field, 'legacy constant value');
    }
    if (logicalType === 'null') return Array.from({ length: rowCount }, () => null);
    let scalar: LancePrimitiveValue;
    if (isVariableWidthType(logicalType)) {
      if (logicalType === 'string' || logicalType === 'large_string') {
        try {
          scalar = new TextDecoder('utf-8', { fatal: true, ignoreBOM: true }).decode(value);
        } catch (error) {
          throw new LanceError('CORRUPT_FILE', 'Legacy string constant contains invalid UTF-8', { cause: error });
        }
      } else {
        scalar = value.slice();
      }
    } else {
      if (value.byteLength !== primitiveByteWidth(logicalType)) {
        throw new LanceError('CORRUPT_FILE', 'Legacy constant width does not match the field type');
      }
      scalar = decodeScalar(value, 0, logicalType);
    }
    return Array.from({ length: rowCount }, () => scalar);
  }
  if (variant.number === 6) {
    return decodeLegacyBinaryEncoding(
      reader, columnIndex, pageIndex, variant.value, logicalType, numRows, depth,
    );
  }
  if (variant.number === 7) {
    return decodeLegacyDictionaryEncoding(
      reader, columnIndex, pageIndex, variant.value, logicalType, numRows, depth,
    );
  }
  if (variant.number === 8) {
    return decodeLegacyFsstEncoding(
      reader, columnIndex, pageIndex, variant.value, logicalType, numRows, depth,
    );
  }
  if (variant.number === 14) {
    let bitsPerValue: bigint | undefined;
    for (const field of readProtoFields(variant.value)) {
      if (field.number === 2) bitsPerValue = asInteger(field, 'legacy InlineBitpacking value width');
    }
    const typeBits = primitiveBitWidth(logicalType);
    if (bitsPerValue === undefined || ![8n, 16n, 32n, 64n].includes(bitsPerValue) ||
      bitsPerValue !== BigInt(typeBits)) {
      throw new LanceError('CORRUPT_FILE', 'Legacy InlineBitpacking width does not match an 8- to 64-bit field');
    }
    legacyFlatByteLength(numRows, bitsPerValue);
    const valuesBuffer = await legacyImplicitPageBuffer(
      reader, columnIndex, pageIndex, implicitBufferIndex, 'Legacy InlineBitpacking',
    );
    const widthBits = Number(bitsPerValue) as 8 | 16 | 32 | 64;
    const valueBytes = decodePlanarChunkedInlineBitpacked(valuesBuffer, rowCount, widthBits);
    const widthBytes = widthBits / 8;
    return Array.from({ length: rowCount }, (_, index) =>
      decodeScalar(valueBytes, index * widthBytes, logicalType));
  }
  if (variant.number === 15) {
    let uncompressedBits: bigint | undefined;
    let compressedBits: bigint | undefined;
    for (const field of readProtoFields(variant.value)) {
      if (field.number === 2) {
        uncompressedBits = asInteger(field, 'legacy OutOfLineBitpacking value width');
      } else if (field.number === 3) {
        compressedBits = asInteger(field, 'legacy OutOfLineBitpacking packed width');
      }
    }
    const typeBits = primitiveBitWidth(logicalType);
    if (!isLegacyIntegerType(logicalType) || uncompressedBits === undefined ||
      compressedBits === undefined || ![8n, 16n, 32n, 64n].includes(uncompressedBits) ||
      uncompressedBits !== BigInt(typeBits) || compressedBits > uncompressedBits) {
      throw new LanceError('CORRUPT_FILE', 'Legacy OutOfLineBitpacking widths do not match an integer field');
    }
    legacyFlatByteLength(numRows, uncompressedBits);
    const valuesBuffer = await legacyImplicitPageBuffer(
      reader, columnIndex, pageIndex, implicitBufferIndex, 'Legacy OutOfLineBitpacking',
    );
    const widthBits = Number(uncompressedBits) as 8 | 16 | 32 | 64;
    const valueBytes = decodePlanarChunkedOutOfLineBitpacked(
      valuesBuffer, rowCount, widthBits, Number(compressedBits),
    );
    const widthBytes = widthBits / 8;
    return Array.from({ length: rowCount }, (_, index) =>
      decodeScalar(valueBytes, index * widthBytes, logicalType));
  }
  if (variant.number === 19) {
    return decodeLegacyRleEncoding(
      reader, columnIndex, pageIndex, variant.value, logicalType, numRows, implicitBufferIndex,
    );
  }
  if (variant.number === 10 || variant.number === 12) {
    return decodeLegacyBitpackedEncoding(
      reader, columnIndex, pageIndex, variant.value, logicalType, numRows, variant.number === 12,
    );
  }
  if (variant.number === 11) {
    return decodeLegacyFixedSizeBinaryEncoding(
      reader, columnIndex, pageIndex, variant.value, logicalType, numRows,
    );
  }
  if (variant.number === 21) {
    let bitsPerValue: bigint | undefined;
    for (const field of readProtoFields(variant.value)) {
      if (field.number === 1) bitsPerValue = asInteger(field, 'legacy ByteStreamSplit value width');
    }
    const typeBits = primitiveBitWidth(logicalType);
    if ((bitsPerValue !== 32n && bitsPerValue !== 64n) || bitsPerValue !== BigInt(typeBits)) {
      throw new LanceError('CORRUPT_FILE', 'Legacy ByteStreamSplit width does not match a 32- or 64-bit field');
    }
    const valuesBuffer = await legacyImplicitPageBuffer(
      reader, columnIndex, pageIndex, implicitBufferIndex, 'Legacy ByteStreamSplit',
    );
    return [...decodePlanarByteStreamSplitValues(valuesBuffer, rowCount, logicalType)];
  }
  throw new LanceError('UNSUPPORTED_FEATURE', `Lance 2.0 array encoding variant ${variant.number} is not supported`);
}

interface LegacyPackedStructFixedSizeListLayer {
  readonly dimension: number;
  readonly hasValidity: boolean;
}

interface LegacyPackedStructFixedSizeListLayout {
  readonly dimensions: readonly number[];
  readonly itemCount: number;
  readonly itemType: string;
  readonly layers: readonly LegacyPackedStructFixedSizeListLayer[];
  readonly rowBytes: number;
  readonly scalarOffset: number;
  readonly scalarWidth: number;
}

function legacyPackedStructChildEncoding(encoding: Uint8Array): Uint8Array {
  let current = encoding;
  for (let depth = 0; depth < 64; depth += 1) {
    const variant = legacyArrayVariant(current);
    if (variant.number !== 2) return current;
    const nullable = readProtoFields(variant.value).filter((field) => field.number >= 1 && field.number <= 3);
    if (nullable.length !== 1 || nullable[0]!.number !== 1) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Legacy PackedStruct children must contain non-null values');
    }
    const values = readProtoFields(asBytes(nullable[0]!, 'legacy PackedStruct non-null encoding'))
      .filter((field) => field.number === 1);
    if (values.length !== 1) {
      throw new LanceError('CORRUPT_FILE', 'Legacy PackedStruct non-null encoding has no values');
    }
    current = asBytes(values[0]!, 'legacy PackedStruct child values');
  }
  throw new LanceError('CORRUPT_FILE', 'Legacy PackedStruct child encoding is too deeply nested');
}

function legacyPackedStructFixedSizeListLayout(
  encoding: Uint8Array,
  logicalType: string,
): LegacyPackedStructFixedSizeListLayout {
  const shape = fixedSizeListShape(logicalType);
  let descriptor = encoding;
  let itemCount = 1;
  let scalarOffset = 0;
  const layers: LegacyPackedStructFixedSizeListLayer[] = [];
  for (const expectedDimension of shape.dimensions) {
    const variant = legacyArrayVariant(legacyPackedStructChildEncoding(descriptor));
    if (variant.number !== 3) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Legacy PackedStruct FixedSizeList children must use FixedSizeList encoding');
    }
    let dimension = 0n;
    let hasValidity = false;
    let itemsEncoding: Uint8Array | undefined;
    for (const field of readProtoFields(variant.value)) {
      if (field.number === 1) dimension = asInteger(field, 'legacy PackedStruct FixedSizeList dimension');
      else if (field.number === 2) itemsEncoding = asBytes(field, 'legacy PackedStruct FixedSizeList items');
      else if (field.number === 3) {
        const value = asInteger(field, 'legacy PackedStruct FixedSizeList validity flag');
        if (value !== 0n && value !== 1n) {
          throw new LanceError('CORRUPT_FILE', 'Legacy PackedStruct FixedSizeList validity flag must be a boolean');
        }
        hasValidity = value === 1n;
      }
    }
    if (dimension !== BigInt(expectedDimension)) {
      throw new LanceError('CORRUPT_FILE', 'Legacy PackedStruct FixedSizeList dimension does not match the schema');
    }
    if (itemsEncoding === undefined) {
      throw new LanceError('CORRUPT_FILE', 'Legacy PackedStruct FixedSizeList has no item encoding');
    }
    itemCount *= expectedDimension;
    if (!Number.isSafeInteger(itemCount)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Legacy PackedStruct FixedSizeList child is too large for this runtime');
    }
    if (hasValidity) scalarOffset += Math.ceil(itemCount / 8);
    layers.push({ dimension: expectedDimension, hasValidity });
    descriptor = itemsEncoding;
  }

  const itemType = shape.itemType;
  if (isVariableWidthType(itemType) || itemType === 'null') {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Legacy PackedStruct requires fixed-width primitive children');
  }
  const scalarWidth = primitiveByteWidth(itemType);
  const variant = legacyArrayVariant(legacyPackedStructChildEncoding(descriptor));
  if (variant.number !== 1) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Legacy PackedStruct primitive children must use Flat encoding');
  }
  const flat = legacyFlatLayout(variant.value);
  if (flat.bitsPerValue !== BigInt(scalarWidth * 8)) {
    throw new LanceError('CORRUPT_FILE', 'Legacy PackedStruct child width does not match the schema');
  }
  if (flat.compression !== undefined) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Legacy PackedStruct child values must be stored without compression');
  }
  const scalarBytes = itemCount * scalarWidth;
  const rowBytes = scalarOffset + scalarBytes;
  if (!Number.isSafeInteger(rowBytes)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Legacy PackedStruct FixedSizeList child is too large for this runtime');
  }
  return {
    dimensions: shape.dimensions,
    itemCount,
    itemType,
    layers,
    rowBytes,
    scalarOffset,
    scalarWidth,
  };
}

function legacyPackedStructChildByteWidth(
  encoding: Uint8Array,
  logicalType: string,
  depth = 0,
): number {
  if (depth > 64) {
    throw new LanceError('CORRUPT_FILE', 'Legacy PackedStruct child encoding tree is too deeply nested');
  }
  if (logicalType.startsWith('fixed_size_list:')) {
    return legacyPackedStructFixedSizeListLayout(encoding, logicalType).rowBytes;
  }

  if (isVariableWidthType(logicalType) || logicalType === 'null') {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Legacy PackedStruct requires fixed-width primitive children');
  }
  let width: number;
  try {
    width = primitiveByteWidth(logicalType);
  } catch (error) {
    throw new LanceError(
      'UNSUPPORTED_FEATURE',
      'Legacy PackedStruct requires fixed-width primitive children',
      { cause: error },
    );
  }
  const variant = legacyArrayVariant(legacyPackedStructChildEncoding(encoding));
  if (variant.number !== 1) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Legacy PackedStruct primitive children must use Flat encoding');
  }
  const flat = legacyFlatLayout(variant.value);
  if (flat.bitsPerValue !== BigInt(width * 8)) {
    throw new LanceError('CORRUPT_FILE', 'Legacy PackedStruct child width does not match the schema');
  }
  if (flat.compression !== undefined) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Legacy PackedStruct child values must be stored without compression');
  }
  return width;
}

function decodeLegacyPackedStructChildValue(
  bytes: Uint8Array,
  offset: number,
  logicalType: string,
  encoding: Uint8Array,
  field: LancePackedStructField,
): LancePrimitiveValue | LanceFixedSizeListValue {
  if (!logicalType.startsWith('fixed_size_list:')) {
    return decodeScalar(bytes, offset, logicalType);
  }
  const layout = legacyPackedStructFixedSizeListLayout(encoding, logicalType);
  if (offset < 0 || offset + layout.rowBytes > bytes.byteLength) {
    throw new LanceError('CORRUPT_FILE', `Legacy PackedStruct FixedSizeList field ${field.name} extends past its row`);
  }
  const itemNullability = field.fixedSizeListItemNullability;
  if (itemNullability !== undefined && itemNullability.length !== layout.layers.length) {
    throw new LanceError('CORRUPT_FILE', `Legacy PackedStruct FixedSizeList item nullability does not match field ${field.name}`);
  }
  let validityOffset = offset;
  let itemCount = 1;
  const validityByLayer: Array<readonly boolean[] | undefined> = [];
  for (const [index, layer] of layout.layers.entries()) {
    itemCount *= layer.dimension;
    if (!layer.hasValidity) {
      validityByLayer.push(undefined);
      continue;
    }
    const byteLength = Math.ceil(itemCount / 8);
    const validity = decodePlanarFixedSizeListValidity(
      bytes.subarray(validityOffset, validityOffset + byteLength),
      itemCount,
      'Legacy PackedStruct FixedSizeList',
    );
    if (itemNullability?.[index] === false && validity.some((valid) => !valid)) {
      throw new LanceError('CORRUPT_FILE', `Legacy PackedStruct FixedSizeList field ${field.name} has a null in a non-nullable item layer`);
    }
    validityByLayer.push(validity);
    validityOffset += byteLength;
  }
  if (validityOffset !== offset + layout.scalarOffset) {
    throw new LanceError('CORRUPT_FILE', 'Legacy PackedStruct FixedSizeList validity width is inconsistent');
  }
  const scalarValues = Array.from({ length: layout.itemCount }, (_, index) =>
    decodeScalar(bytes, validityOffset + index * layout.scalarWidth, layout.itemType));
  const values = assemblePlanarFixedSizeListValues(scalarValues, 1, layout.layers, validityByLayer);
  return values[0] as LanceFixedSizeListValue;
}

async function decodeLegacyPackedStructEncoding(
  reader: LanceFileReader,
  columnIndex: number,
  pageIndex: number,
  encoding: Uint8Array,
  numRows: bigint,
  fields: readonly LancePackedStructField[],
  nullableRoot: boolean,
  depth = 0,
): Promise<(LancePackedStructValue | null)[]> {
  if (depth > 64) {
    throw new LanceError('CORRUPT_FILE', 'Legacy PackedStruct encoding tree is too deeply nested');
  }
  const rowCount = legacyRowCount(numRows);
  const variant = legacyArrayVariant(encoding);
  if (variant.number === 2) {
    const nullability = readProtoFields(variant.value).filter((field) => field.number >= 1 && field.number <= 3);
    if (nullability.length !== 1) {
      throw new LanceError('CORRUPT_FILE', 'Legacy PackedStruct nullability must contain exactly one variant');
    }
    const nullable = nullability[0]!;
    const nullableValue = asBytes(nullable, 'legacy PackedStruct nullability');
    if (nullable.number === 1) {
      let valuesEncoding: Uint8Array | undefined;
      for (const field of readProtoFields(nullableValue)) {
        if (field.number === 1) valuesEncoding = asBytes(field, 'legacy non-null PackedStruct values');
      }
      if (valuesEncoding === undefined) {
        throw new LanceError('CORRUPT_FILE', 'Legacy non-null PackedStruct encoding has no values');
      }
      return decodeLegacyPackedStructEncoding(
        reader, columnIndex, pageIndex, valuesEncoding, numRows, fields, nullableRoot, depth + 1,
      );
    }
    if (nullable.number === 3) {
      if (!nullableRoot) {
        throw new LanceError('CORRUPT_FILE', 'Non-nullable Legacy PackedStruct root contains null rows');
      }
      return Array.from({ length: rowCount }, () => null);
    }
    let validityEncoding: Uint8Array | undefined;
    let valuesEncoding: Uint8Array | undefined;
    for (const field of readProtoFields(nullableValue)) {
      if (field.number === 1) validityEncoding = asBytes(field, 'legacy PackedStruct validity');
      else if (field.number === 2) valuesEncoding = asBytes(field, 'legacy nullable PackedStruct values');
    }
    if (validityEncoding === undefined || valuesEncoding === undefined) {
      throw new LanceError('CORRUPT_FILE', 'Legacy nullable PackedStruct encoding is incomplete');
    }
    const [validity, values] = await Promise.all([
      decodeLegacyArrayEncoding(
        reader, columnIndex, pageIndex, validityEncoding, 'bool', numRows, depth + 1,
      ),
      decodeLegacyPackedStructEncoding(
        reader, columnIndex, pageIndex, valuesEncoding, numRows, fields, nullableRoot, depth + 1,
      ),
    ]);
    if (validity.length !== rowCount || values.length !== rowCount) {
      throw new LanceError('CORRUPT_FILE', 'Legacy nullable PackedStruct children have inconsistent lengths');
    }
    return values.map((value, index) => {
      const isValid = validity[index];
      if (typeof isValid !== 'boolean') {
        throw new LanceError('CORRUPT_FILE', 'Legacy PackedStruct validity contains a non-boolean value');
      }
      if (!isValid) {
        if (!nullableRoot) {
          throw new LanceError('CORRUPT_FILE', 'Non-nullable Legacy PackedStruct root contains a null row');
        }
        return null;
      }
      if (value === null) {
        throw new LanceError('CORRUPT_FILE', 'Legacy PackedStruct has a null value under a valid row');
      }
      return value;
    });
  }
  if (variant.number !== 9) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Legacy Struct page does not use the PackedStruct encoding');
  }
  let valueBufferEncoding: Uint8Array | undefined;
  const childEncodings: Uint8Array[] = [];
  for (const field of readProtoFields(variant.value)) {
    if (field.number === 1) childEncodings.push(asBytes(field, 'legacy PackedStruct child encoding'));
    else if (field.number === 2) valueBufferEncoding = asBytes(field, 'legacy PackedStruct value buffer');
  }
  if (valueBufferEncoding === undefined || childEncodings.length !== fields.length) {
    throw new LanceError('CORRUPT_FILE', 'Legacy PackedStruct encoding does not match its child fields');
  }
  if (fields.length === 0) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Legacy PackedStruct needs at least one child field');
  }

  const childWidths: number[] = [];
  let rowWidth = 0;
  for (let index = 0; index < fields.length; index += 1) {
    const child = fields[index]!;
    if (child.children !== undefined || isVariableWidthType(child.logicalType)) {
      throw new LanceError(
        'UNSUPPORTED_FEATURE',
        'Legacy PackedStruct requires fixed-width child fields',
      );
    }
    const width = legacyPackedStructChildByteWidth(childEncodings[index]!, child.logicalType);
    if (!Number.isSafeInteger(rowWidth + width)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Legacy PackedStruct row width is too large for this runtime');
    }
    childWidths.push(width);
    rowWidth += width;
  }

  const expectedBytes = numRows * BigInt(rowWidth);
  if (expectedBytes > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Legacy PackedStruct page is too large for this runtime');
  }
  const valueBytes = await legacyBuffer(reader, columnIndex, pageIndex, valueBufferEncoding);
  if (valueBytes.byteLength !== Number(expectedBytes)) {
    throw new LanceError('CORRUPT_FILE', 'Legacy PackedStruct buffer length does not match its row count');
  }

  const values: LancePackedStructValue[] = [];
  for (let row = 0; row < rowCount; row += 1) {
    const rowOffset = row * rowWidth;
    let childOffset = 0;
    const entries: [string, LancePrimitiveValue | LanceFixedSizeListValue][] = [];
    for (let fieldIndex = 0; fieldIndex < fields.length; fieldIndex += 1) {
      const child = fields[fieldIndex]!;
      entries.push([
        child.name,
        decodeLegacyPackedStructChildValue(
          valueBytes,
          rowOffset + childOffset,
          child.logicalType,
          childEncodings[fieldIndex]!,
          child,
        ),
      ]);
      childOffset += childWidths[fieldIndex]!;
    }
    values.push(Object.fromEntries(entries) as LancePackedStructValue);
  }
  return values;
}

function fixedSizeListLogicalType(logicalType: string): { readonly itemType: string; readonly dimension: number } {
  const match = /^fixed_size_list:(.+):(\d+)$/u.exec(logicalType);
  if (match === null) {
    throw new LanceError('UNSUPPORTED_FEATURE', `FixedSizeList type ${logicalType} is not supported`);
  }
  const dimension = Number(match[2]);
  if (!Number.isSafeInteger(dimension) || dimension < 1) {
    throw new LanceError('CORRUPT_FILE', 'FixedSizeList dimension must be a positive safe integer');
  }
  return { itemType: match[1]!, dimension };
}

function fixedSizeListShape(logicalType: string): {
  readonly dimensions: readonly number[];
  readonly itemType: string;
} {
  const dimensions: number[] = [];
  let itemType = logicalType;
  while (itemType.startsWith('fixed_size_list:')) {
    const layer = fixedSizeListLogicalType(itemType);
    dimensions.push(layer.dimension);
    itemType = layer.itemType;
    if (dimensions.length > 64) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'FixedSizeList nesting exceeds the supported limit');
    }
  }
  if (dimensions.length === 0) {
    throw new LanceError('UNSUPPORTED_FEATURE', `FixedSizeList type ${logicalType} is not supported`);
  }
  return { dimensions, itemType };
}

async function decodeLegacyFixedSizeListEncoding(
  reader: LanceFileReader,
  columnIndex: number,
  pageIndex: number,
  encoding: Uint8Array,
  logicalType: string,
  numRows: bigint,
  depth = 0,
): Promise<LanceFixedSizeListValue[]> {
  if (depth > 64) {
    throw new LanceError('CORRUPT_FILE', 'Legacy FixedSizeList encoding tree is too deeply nested');
  }
  const rowCount = legacyRowCount(numRows);
  const variant = legacyArrayVariant(encoding);
  if (variant.number === 2) {
    const nullability = readProtoFields(variant.value).filter((field) => field.number >= 1 && field.number <= 3);
    if (nullability.length !== 1) {
      throw new LanceError('CORRUPT_FILE', 'Legacy FixedSizeList nullability must contain exactly one variant');
    }
    const nullable = nullability[0]!;
    const value = asBytes(nullable, 'legacy FixedSizeList nullability');
    if (nullable.number === 1) {
      let valuesEncoding: Uint8Array | undefined;
      for (const field of readProtoFields(value)) {
        if (field.number === 1) valuesEncoding = asBytes(field, 'legacy non-null FixedSizeList values');
      }
      if (valuesEncoding === undefined) {
        throw new LanceError('CORRUPT_FILE', 'Legacy non-null FixedSizeList encoding has no values');
      }
      return decodeLegacyFixedSizeListEncoding(
        reader, columnIndex, pageIndex, valuesEncoding, logicalType, numRows, depth + 1,
      );
    }
    if (nullable.number === 3) return Array.from({ length: rowCount }, () => null);
    let validityEncoding: Uint8Array | undefined;
    let valuesEncoding: Uint8Array | undefined;
    for (const field of readProtoFields(value)) {
      if (field.number === 1) validityEncoding = asBytes(field, 'legacy FixedSizeList validity');
      else if (field.number === 2) valuesEncoding = asBytes(field, 'legacy nullable FixedSizeList values');
    }
    if (validityEncoding === undefined || valuesEncoding === undefined) {
      throw new LanceError('CORRUPT_FILE', 'Legacy nullable FixedSizeList encoding is incomplete');
    }
    const [validity, values] = await Promise.all([
      decodeLegacyArrayEncoding(reader, columnIndex, pageIndex, validityEncoding, 'bool', numRows, depth + 1),
      decodeLegacyFixedSizeListEncoding(
        reader, columnIndex, pageIndex, valuesEncoding, logicalType, numRows, depth + 1,
      ),
    ]);
    if (validity.length !== rowCount || values.length !== rowCount) {
      throw new LanceError('CORRUPT_FILE', 'Legacy nullable FixedSizeList children have inconsistent lengths');
    }
    return values.map((item, index) => {
      if (typeof validity[index] !== 'boolean') {
        throw new LanceError('CORRUPT_FILE', 'Legacy FixedSizeList validity contains a non-boolean value');
      }
      return validity[index] ? item! : null;
    });
  }
  if (variant.number !== 3) {
    throw new LanceError('CORRUPT_FILE', 'FixedSizeList field does not use the legacy FixedSizeList encoding');
  }
  let dimension = 0n;
  let itemsEncoding: Uint8Array | undefined;
  for (const field of readProtoFields(variant.value)) {
    if (field.number === 1) dimension = asInteger(field, 'legacy FixedSizeList dimension');
    else if (field.number === 2) itemsEncoding = asBytes(field, 'legacy FixedSizeList items');
  }
  if (itemsEncoding === undefined) {
    throw new LanceError('CORRUPT_FILE', 'Legacy FixedSizeList encoding has no item values');
  }
  const expected = fixedSizeListLogicalType(logicalType);
  if (dimension !== BigInt(expected.dimension)) {
    throw new LanceError('CORRUPT_FILE', 'Legacy FixedSizeList dimension does not match the schema');
  }
  const itemCount = numRows * dimension;
  const items = expected.itemType.startsWith('fixed_size_list:')
    ? await decodeLegacyFixedSizeListEncoding(
      reader, columnIndex, pageIndex, itemsEncoding, expected.itemType, itemCount, depth + 1,
    )
    : await decodeLegacyArrayEncoding(
      reader, columnIndex, pageIndex, itemsEncoding, expected.itemType, itemCount, depth + 1,
    );
  if (BigInt(items.length) !== itemCount) {
    throw new LanceError('CORRUPT_FILE', 'Legacy FixedSizeList item count does not match its dimension');
  }
  const values: LanceFixedSizeListValue[] = [];
  for (let row = 0; row < rowCount; row += 1) {
    const start = row * expected.dimension;
    values.push(items.slice(start, start + expected.dimension));
  }
  return values;
}

export async function decodeFixedSizeListPage(
  reader: LanceFileReader,
  columnIndex: number,
  pageIndex: number,
  page: LancePageMetadata,
  logicalType: string,
  options: LanceFixedSizeListDecodeOptions = {},
): Promise<readonly LanceFixedSizeListValue[]> {
  return materializeFixedSizeListPage(await readFixedSizeListPage(
    reader, columnIndex, pageIndex, page, logicalType, options,
  ));
}

export async function readFixedSizeListPage(
  reader: LanceFileReader,
  columnIndex: number,
  pageIndex: number,
  page: LancePageMetadata,
  logicalType: string,
  options: LanceFixedSizeListDecodeOptions = {},
): Promise<FixedSizeListPage> {
  const expected = fixedSizeListLogicalType(logicalType);
  if (reader.version.major !== 2 || reader.version.minor < 0 || reader.version.minor > 3) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'FixedSizeList columns currently support Lance 2.0–2.3 pages');
  }
  if (reader.version.minor === 3) {
    if (page.encoding.layout !== 'planar') {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Lance 2.3 FixedSizeList pages require planar sparse structure');
    }
    const expectedDimensions = [expected.dimension];
    let scalarType = expected.itemType;
    while (scalarType.startsWith('fixed_size_list:')) {
      const fixedSizeList = fixedSizeListLogicalType(scalarType);
      expectedDimensions.push(fixedSizeList.dimension);
      scalarType = fixedSizeList.itemType;
    }
    const decoded = await decodePlanarPrimitivePage(
      reader,
      columnIndex,
      pageIndex,
      page,
      logicalType,
    );
    const structure = decoded.sparseStructure;
    if (structure === undefined) {
      const valueDimensions = decoded.valueFixedSizeListDimensions ?? [];
      if (decoded.items.length !== Number(decoded.numRows) ||
        valueDimensions.length !== expectedDimensions.length ||
        valueDimensions.some((dimension, index) => dimension !== expectedDimensions[index])) {
        throw new LanceError('CORRUPT_FILE', 'Dense Lance 2.3 FixedSizeList values do not match the schema');
      }
      return decoded.items.map((item) => item.value === undefined ? null : item.value as LanceFixedSizeListValue);
    }
    if (structure.layers.some((layer) => layer.kind === 'list')) {
      throw new LanceError('CORRUPT_FILE', 'FixedSizeList page contains a variable-size List layer');
    }
    const firstFixedLayerIndex = structure.layers.findIndex((layer) => layer.kind === 'fixed_size_list');
    const fixedLayers = structure.layers.filter((layer) => layer.kind === 'fixed_size_list');
    const leadingLayerCount = firstFixedLayerIndex < 0 ? structure.layers.length : firstFixedLayerIndex;
    const leadingLayers = structure.layers.slice(0, leadingLayerCount);
    if (leadingLayers.some((layer) => layer.kind !== 'validity') ||
        options.outerValidityLayerCount !== undefined &&
          (!Number.isInteger(options.outerValidityLayerCount) || options.outerValidityLayerCount < 0 ||
            options.outerValidityLayerCount > leadingLayers.length)) {
      throw new LanceError('CORRUPT_FILE', 'Lance 2.3 FixedSizeList leading validity layers are invalid');
    }
    if (leadingLayers.some((layer) => layer.parentDomainSize !== structure.outerDomainSize ||
        layer.childDomainSize !== structure.outerDomainSize ||
        layer.valid.length !== structure.outerDomainSize)) {
      throw new LanceError('CORRUPT_FILE', 'Lance 2.3 FixedSizeList leading validity has an invalid row domain');
    }
    const fixedLayerEnd = firstFixedLayerIndex < 0
      ? structure.layers.length
      : firstFixedLayerIndex + fixedLayers.length;
    if (fixedLayers.some((layer, index) => structure.layers[firstFixedLayerIndex + index] !== layer)) {
      throw new LanceError('CORRUPT_FILE', 'Lance 2.3 FixedSizeList dimensions are not contiguous');
    }
    const trailingLayers = structure.layers.slice(fixedLayerEnd);
    if (trailingLayers.length > 1 || trailingLayers.some((layer) => layer.kind !== 'validity')) {
      throw new LanceError('CORRUPT_FILE', 'Lance 2.3 FixedSizeList terminal validity layers are invalid');
    }
    const actualDimensions = [
      ...fixedLayers.map((layer) => layer.dimension),
      ...(decoded.valueFixedSizeListDimensions ?? []),
    ];
    if (actualDimensions.length !== expectedDimensions.length ||
      actualDimensions.some((dimension, index) => dimension !== expectedDimensions[index])) {
      throw new LanceError('CORRUPT_FILE', 'Lance 2.3 FixedSizeList layers do not match the schema');
    }
    let leafValues: LanceFixedSizeListValue[] = decoded.items.map((item) =>
      item.value === undefined ? null : item.value as LanceFixedSizeListValue);
    const terminalValidity = trailingLayers[0];
    if (terminalValidity !== undefined &&
        (terminalValidity.parentDomainSize !== leafValues.length ||
          terminalValidity.childDomainSize !== leafValues.length ||
          terminalValidity.valid.length !== leafValues.length)) {
      throw new LanceError('CORRUPT_FILE', 'Lance 2.3 FixedSizeList terminal validity does not match the scalar item domain');
    }
    if (terminalValidity !== undefined) {
      const validity = terminalValidity;
      leafValues = leafValues.map((value, index) => validity.valid[index] ? value : null);
    }
    for (let layerIndex = fixedLayers.length - 1; layerIndex >= 0; layerIndex -= 1) {
      const fixedLayer = fixedLayers[layerIndex]!;
      if (fixedLayer.childDomainSize !== leafValues.length) {
        throw new LanceError('CORRUPT_FILE', 'Lance 2.3 FixedSizeList child domain does not match its values');
      }
      const parents: LanceFixedSizeListValue[] = new Array(fixedLayer.parentDomainSize);
      for (let parent = 0; parent < fixedLayer.parentDomainSize; parent += 1) {
        const start = parent * fixedLayer.dimension;
        const end = start + fixedLayer.dimension;
        if (end > leafValues.length) {
          throw new LanceError('CORRUPT_FILE', 'Lance 2.3 FixedSizeList child range is invalid');
        }
        parents[parent] = fixedLayer.valid[parent]
          ? leafValues.slice(start, end)
          : null;
      }
      leafValues = parents;
    }
    if (BigInt(leafValues.length) !== decoded.numRows || leafValues.length !== structure.outerDomainSize) {
      throw new LanceError('CORRUPT_FILE', 'Lance 2.3 FixedSizeList rows do not cover the outer domain');
    }
    const rowValidityLayers = leadingLayers.slice(options.outerValidityLayerCount ?? 0);
    if (rowValidityLayers.length > 0) {
      leafValues = leafValues.map((value, row) =>
        rowValidityLayers.every((validity) => validity.valid[row]) ? value : null);
    }
    return leafValues;
  }

  if (reader.version.minor === 0) {
    if (page.encoding.layout !== 'legacy-array' ||
      page.encoding.location.kind !== 'direct' || page.encoding.layoutPayload === undefined) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Lance 2.0 FixedSizeList page does not use a legacy array encoding');
    }
    return decodeLegacyFixedSizeListEncoding(
      reader, columnIndex, pageIndex, page.encoding.layoutPayload, logicalType, page.numRows,
    );
  }
  if (page.encoding.layout === 'constant') {
    const layout = pageLayout(page);
    if (layout.kind !== 2) {
      throw new LanceError('CORRUPT_FILE', 'Constant FixedSizeList page has an inconsistent layout descriptor');
    }
    const hasInlineValue = readProtoFields(layout.value).some((field) => field.number === 6);
    if (hasInlineValue || page.buffers.length === 1 || page.buffers.length === 3) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Non-null Constant FixedSizeList values are not supported');
    }
    const decoded = await decodeConstantPageLevels(
      reader, columnIndex, pageIndex, page, logicalType, layout.value,
    );
    if (decoded.layers.some(isListRepDefLayer) || !decoded.layers.includes(3) ||
        BigInt(decoded.items.length) !== page.numRows) {
      throw new LanceError('CORRUPT_FILE', 'Constant FixedSizeList page has invalid structural levels');
    }
    return decoded.items.map(() => null);
  }
  if (page.encoding.layout !== 'mini-block') {
    if (page.encoding.layout !== 'full-zip') {
      throw new LanceError('UNSUPPORTED_FEATURE', `Stable FixedSizeList page layout ${page.encoding.layout} is not supported`);
    }
    const stableLayout = pageLayout(page);
    if (stableLayout.kind !== 3) {
      throw new LanceError('CORRUPT_FILE', 'Full-zip FixedSizeList page has an inconsistent layout descriptor');
    }
    const generalLayout = fullZipGeneralScalarLayout(stableLayout.value, logicalType);
    if (generalLayout !== undefined) {
      const decoded = await decodeFullZipPerValueScalarPage(
        reader,
        columnIndex,
        pageIndex,
        page,
        logicalType,
        generalLayout,
        'fixed',
      );
      if (decoded.items.length !== Number(page.numRows)) {
        throw new LanceError('CORRUPT_FILE', 'FullZip General FixedSizeList values do not match the page row count');
      }
      return decoded.items.map((item) => {
        if (item.value === undefined || (item.value !== null && !Array.isArray(item.value))) {
          throw new LanceError('CORRUPT_FILE', 'FullZip General FixedSizeList page contains an invalid row');
        }
        return item.value as LanceFixedSizeListValue;
      });
    }
    const structuralLayout = fullZipFlatScalarLayout(stableLayout.value, logicalType);
    if (structuralLayout !== undefined) {
      const decoded = await decodeFullZipPerValueScalarPage(
        reader, columnIndex, pageIndex, page, logicalType, structuralLayout, 'flat',
      );
      if (structuralLayout.maxRepetition !== 0 || decoded.items.length !== Number(page.numRows)) {
        throw new LanceError('CORRUPT_FILE', 'FullZip FixedSizeList values do not match the page rows');
      }
      return decoded.items.map((item) => {
        // A null ancestor has no leaf value. Parent validity is decoded separately.
        if (item.value === undefined && item.definitionLevel > 0) return null;
        if (item.value === undefined || (item.value !== null && !Array.isArray(item.value))) {
          throw new LanceError('CORRUPT_FILE', 'FullZip FixedSizeList page contains an invalid row');
        }
        return item.value as LanceFixedSizeListValue;
      });
    }
    const fullZipLayout = fullZipValueLayout(stableLayout.value);
    return decodeFullZipFixedSizeListPage(
      reader, columnIndex, pageIndex, page, logicalType, fullZipLayout,
    );
  }
  const decoded = await decodeMiniBlockPage(reader, columnIndex, pageIndex, page, logicalType);
  if (decoded.layers.some(isListRepDefLayer)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'FixedSizeList scans cannot decode variable-list parent layers');
  }
  if (BigInt(decoded.items.length) !== page.numRows) {
    throw new LanceError('CORRUPT_FILE', 'FixedSizeList page values do not match its row count');
  }
  return decoded.items.map((item) => {
    if (item.value === undefined) {
      throw new LanceError('CORRUPT_FILE', 'FixedSizeList page contains an invisible row without a list layer');
    }
    if (item.value !== null && !Array.isArray(item.value)) {
      throw new LanceError('CORRUPT_FILE', 'FixedSizeList page contains a scalar value');
    }
    return item.value as LanceFixedSizeListValue;
  });
}

export async function* streamFixedSizeListColumn(
  reader: LanceFileReader,
  columnIndex: number,
  logicalType: string,
  options: LanceFixedSizeListDecodeOptions = {},
): AsyncIterable<LanceFixedSizeListValue> {
  fixedSizeListLogicalType(logicalType);
  if (reader.version.major !== 2 || reader.version.minor < 0 || reader.version.minor > 3) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'FixedSizeList columns currently support Lance 2.0–2.3 pages');
  }
  const column = await reader.readColumn(columnIndex);
  for (let pageIndex = 0; pageIndex < column.pages.length; pageIndex += 1) {
    yield* await decodeFixedSizeListPage(
      reader,
      columnIndex,
      pageIndex,
      column.pages[pageIndex]!,
      logicalType,
      options,
    );
  }
}

export async function decodeLegacyListPageRanges(
  reader: LanceFileReader,
  columnIndex: number,
  pageIndex: number,
  page: LancePageMetadata,
): Promise<LanceLegacyListPageRanges> {
  const { offsetsEncoding, nullOffsetAdjustment, numItems } = legacyListPageEncoding(page);
  const rowCount = legacyRowCount(page.numRows);
  const offsets = await decodeLegacyArrayEncoding(
    reader, columnIndex, pageIndex, offsetsEncoding, 'uint64', page.numRows,
  );
  if (offsets.length !== rowCount) {
    throw new LanceError('CORRUPT_FILE', 'Legacy List offsets do not match the page row count');
  }
  const rows: LanceLegacyListRowRange[] = [];
  let previousEnd = 0n;
  for (const rawOffset of offsets) {
    if (typeof rawOffset !== 'bigint' || rawOffset < 0n) {
      throw new LanceError('CORRUPT_FILE', 'Legacy List offsets must be unsigned integers');
    }
    const isNull = rawOffset >= nullOffsetAdjustment;
    const end = isNull ? rawOffset - nullOffsetAdjustment : rawOffset;
    if (end < previousEnd || end > numItems) {
      throw new LanceError('CORRUPT_FILE', 'Legacy List offsets move backward or exceed the page item count');
    }
    rows.push({ start: previousEnd, end, isNull });
    previousEnd = end;
  }
  if (previousEnd !== numItems) {
    throw new LanceError('CORRUPT_FILE', 'Legacy List offsets do not cover the page item count');
  }
  return { numRows: page.numRows, numItems, rows };
}

export function legacyListPageItemCount(page: LancePageMetadata): bigint {
  return legacyListPageEncoding(page).numItems;
}

function legacyListPageEncoding(page: LancePageMetadata): {
  readonly offsetsEncoding: Uint8Array;
  readonly nullOffsetAdjustment: bigint;
  readonly numItems: bigint;
} {
  const payload = page.encoding.layoutPayload;
  if (page.encoding.layout !== 'legacy-array' ||
    page.encoding.location.kind !== 'direct' || payload === undefined) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Legacy List pages must use inline array encodings');
  }
  const variant = legacyArrayVariant(payload);
  if (variant.number !== 4) {
    throw new LanceError('CORRUPT_FILE', 'Repeated field page does not use the legacy List encoding');
  }
  let offsetsEncoding: Uint8Array | undefined;
  let nullOffsetAdjustment = 0n;
  let numItems = 0n;
  for (const field of readProtoFields(variant.value)) {
    if (field.number === 1) offsetsEncoding = asBytes(field, 'legacy List offsets');
    else if (field.number === 2) nullOffsetAdjustment = asInteger(field, 'legacy List null adjustment');
    else if (field.number === 3) numItems = asInteger(field, 'legacy List item count');
  }
  if (offsetsEncoding === undefined) {
    throw new LanceError('CORRUPT_FILE', 'Legacy List encoding has no offsets');
  }
  if (numItems < 0n || nullOffsetAdjustment <= numItems) {
    throw new LanceError('CORRUPT_FILE', 'Legacy List null adjustment must exceed its item count');
  }
  return { offsetsEncoding, nullOffsetAdjustment, numItems };
}

export async function validateLegacySimpleStructColumn(
  reader: LanceFileReader,
  columnIndex: number,
  expectedRows: bigint,
): Promise<void> {
  if (reader.version.major !== 2 || reader.version.minor !== 0) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'SimpleStruct columns require Lance 2.0 pages');
  }
  const column = await reader.readColumn(columnIndex);
  let numRows = 0n;
  for (const page of column.pages) {
    const payload = page.encoding.layoutPayload;
    if (page.encoding.layout !== 'legacy-array' ||
      page.encoding.location.kind !== 'direct' || payload === undefined) {
      throw new LanceError('CORRUPT_FILE', 'Struct parent page does not use a legacy array encoding');
    }
    const variant = legacyArrayVariant(payload);
    if (variant.number !== 5 || readProtoFields(variant.value).length !== 0 || page.buffers.length !== 0) {
      throw new LanceError('CORRUPT_FILE', 'Struct parent page is not an empty SimpleStruct marker');
    }
    numRows += page.numRows;
  }
  if (numRows !== expectedRows) {
    throw new LanceError('CORRUPT_FILE', 'SimpleStruct page count does not match its fragment');
  }
}

function* primitiveLevelValues(decoded: LancePrimitiveLevelPage): Iterable<LancePrimitiveValue> {
  for (const item of decoded.items) yield item.value === undefined ? null : item.value as LancePrimitiveValue;
}

// Only fetching and decoding the page is asynchronous. Keep iteration lazy for
// streams, and let materializing callers consume values without per-row promises.
async function decodePage(
  reader: LanceFileReader,
  columnIndex: number,
  pageIndex: number,
  page: LancePageMetadata,
  logicalType: string,
): Promise<Iterable<LancePrimitiveValue>> {
  if (page.encoding.layout === 'legacy-array') {
    const payload = page.encoding.layoutPayload;
    if (page.encoding.location.kind !== 'direct' || payload === undefined) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Legacy array encoding must be inline');
    }
    return decodeLegacyArrayEncoding(reader, columnIndex, pageIndex, payload, logicalType, page.numRows);
  }
  const valueType = primitiveValueType(logicalType);
  if (page.encoding.layout === 'planar') {
    const decoded = await decodePlanarPrimitivePage(reader, columnIndex, pageIndex, page, valueType);
    if (decoded.layers.some(isListRepDefLayer)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Dense list values require a List scan');
    }
    if (decoded.sparseStructure?.layers.some((layer) => layer.kind !== 'validity')) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Sparse structural values require a List or FixedSizeList scan');
    }
    return primitiveLevelValues(decoded);
  }
  const width = valueType === 'null' || isVariableWidthType(valueType)
    ? undefined
    : primitiveByteWidth(valueType);
  const layout = pageLayout(page);
  if (layout.kind === 1) {
    return miniBlockValues(await decodeMiniBlockPage(reader, columnIndex, pageIndex, page, logicalType));
  }
  if (layout.kind === 2) {
    const decoded = await decodeConstantPageLevels(
      reader, columnIndex, pageIndex, page, valueType, layout.value,
    );
    return primitiveLevelValues(decoded);
  }
  if (layout.kind !== 3) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Page layout needs a decoder that is not available');
  }
  const generalScalarLayout = fullZipGeneralScalarLayout(layout.value, valueType);
  if (generalScalarLayout !== undefined) {
    const decoded = await decodeFullZipPerValueScalarPage(
      reader,
      columnIndex,
      pageIndex,
      page,
      valueType,
      generalScalarLayout,
      'fixed',
    );
    return primitiveLevelValues(decoded);
  }
  const variableScalarLayout = fullZipVariableScalarLayout(layout.value, valueType);
  if (variableScalarLayout !== undefined) {
    const decoded = await decodeFullZipPerValueScalarPage(
      reader,
      columnIndex,
      pageIndex,
      page,
      valueType,
      variableScalarLayout,
      'variable',
    );
    return primitiveLevelValues(decoded);
  }
  const repeatedFixedScalarLayout = fullZipFlatScalarLayout(layout.value, valueType);
  if (repeatedFixedScalarLayout !== undefined) {
    const decoded = await decodeFullZipPerValueScalarPage(
      reader,
      columnIndex,
      pageIndex,
      page,
      valueType,
      repeatedFixedScalarLayout,
      'flat',
    );
    return primitiveLevelValues(decoded);
  }
  const valueLayout = fullZipValueLayout(layout.value);
  if (valueLayout.fixedSizeList !== undefined) {
    throw new LanceError('CORRUPT_FILE', 'Primitive field has a FixedSizeList full-zip value encoding');
  }
  if (valueLayout.bitsPerValue !== primitiveBitWidth(valueType)) {
    throw new LanceError('CORRUPT_FILE', 'Full-zip value width does not match the field type');
  }
  if (valueLayout.numItems !== page.numRows) {
    throw new LanceError('CORRUPT_FILE', 'Full-zip item count does not match the page row count');
  }
  if (page.buffers.length !== 1) {
    throw new LanceError('CORRUPT_FILE', 'Flat full-zip page must contain one buffer');
  }
  const buffers = await reader.readPageBuffers(columnIndex, pageIndex);
  const bytes = buffers[0]!;
  const expectedLength = valueType === 'bool'
    ? (page.numRows + 7n) / 8n
    : page.numRows * BigInt(width!);
  // Older writers could include a zero control byte before each fixed-width value.
  const padded = page.numRows > 0n && valueLayout.bitsPerValue % 8 === 0 &&
    valueType !== 'bool' && BigInt(bytes.byteLength) === page.numRows * BigInt(width! + 1);
  if (expectedLength !== BigInt(bytes.byteLength) && !padded) {
    throw new LanceError('CORRUPT_FILE', 'Full-zip buffer length does not match its row count');
  }
  return fullZipScalarValues(bytes, valueType, Number(page.numRows), width, padded);
}

function* fullZipScalarValues(
  bytes: Uint8Array,
  valueType: string,
  rows: number,
  width: number | undefined,
  padded: boolean,
): Iterable<LancePrimitiveValue> {
  // The byte length check above bounds the row count, including packed booleans.
  for (let row = 0; row < rows; row += 1) {
    if (valueType === 'bool') {
      yield (bytes[Math.floor(row / 8)]! & (1 << (row % 8))) !== 0;
    } else {
      const offset = row * (width! + Number(padded));
      if (padded && bytes[offset] !== 0) {
        throw new LanceError('CORRUPT_FILE', 'Full-zip padding byte must be zero');
      }
      yield decodeScalar(bytes, offset + Number(padded), valueType);
    }
  }
}

export async function decodePrimitivePage(
  reader: LanceFileReader,
  columnIndex: number,
  pageIndex: number,
  page: LancePageMetadata,
  logicalType: string,
): Promise<readonly LancePrimitiveValue[]> {
  const values = await decodePage(reader, columnIndex, pageIndex, page, logicalType);
  return Array.isArray(values) ? values : Array.from(values);
}

function validatePrimitiveLevelLogicalType(logicalType: string): void {
  const valueType = primitiveValueType(logicalType);
  if (valueType === 'null' || isVariableWidthType(valueType)) return;
  let scalarType = valueType;
  while (scalarType.startsWith('fixed_size_list:')) {
    scalarType = fixedSizeListLogicalType(scalarType).itemType;
  }
  if (scalarType !== 'null' && !isVariableWidthType(scalarType)) primitiveByteWidth(scalarType);
}

export async function* streamPrimitiveColumn(
  reader: LanceFileReader,
  columnIndex: number,
  logicalType: string,
): AsyncIterable<LancePrimitiveValue> {
  const valueType = primitiveValueType(logicalType);
  if (valueType !== 'null' && !isVariableWidthType(valueType)) primitiveByteWidth(valueType);
  const column = await reader.readColumn(columnIndex);
  for (let pageIndex = 0; pageIndex < column.pages.length; pageIndex += 1) {
    yield* await decodePage(
      reader,
      columnIndex,
      pageIndex,
      column.pages[pageIndex]!,
      logicalType,
    );
  }
}

export async function decodePrimitiveColumnLevelsPage(
  reader: LanceFileReader,
  columnIndex: number,
  pageIndex: number,
  page: LancePageMetadata,
  logicalType: string,
): Promise<LancePrimitiveLevelPage> {
  validatePrimitiveLevelLogicalType(logicalType);
  const valueType = primitiveValueType(logicalType);
  if (page.encoding.layout === 'planar') {
    return decodePlanarPrimitivePage(reader, columnIndex, pageIndex, page, valueType);
  }
  const layout = pageLayout(page);
  if (layout.kind === 1) {
    return decodeMiniBlockPage(reader, columnIndex, pageIndex, page, logicalType);
  }
  if (layout.kind === 2) {
    return decodeConstantPageLevels(
      reader, columnIndex, pageIndex, page, valueType, layout.value,
    );
  }
  if (layout.kind !== 3) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Nested primitive scans require MiniBlock or scalar FullZip pages');
  }
  const general = fullZipGeneralScalarLayout(layout.value, valueType);
  if (general !== undefined) {
    return decodeFullZipPerValueScalarPage(
      reader, columnIndex, pageIndex, page, valueType, general, 'fixed',
    );
  }
  const variable = fullZipVariableScalarLayout(layout.value, valueType);
  if (variable !== undefined) {
    return decodeFullZipPerValueScalarPage(
      reader, columnIndex, pageIndex, page, valueType, variable, 'variable',
    );
  }
  const repeatedFixed = fullZipFlatScalarLayout(layout.value, valueType);
  if (repeatedFixed !== undefined) {
    return decodeFullZipPerValueScalarPage(
      reader, columnIndex, pageIndex, page, valueType, repeatedFixed, 'flat',
    );
  }
  const dense = fullZipValueLayout(layout.value);
  const values = dense.fixedSizeList === undefined
    ? await decodePrimitivePage(reader, columnIndex, pageIndex, page, valueType)
    : materializeFixedSizeListPage(await decodeFullZipFixedSizeListPage(
      reader, columnIndex, pageIndex, page, valueType, dense,
    ));
  return {
    numRows: page.numRows,
    layers: dense.layers,
    items: values.map((value) => ({ repetitionLevel: 0, definitionLevel: 0, value })),
  };
}

export async function* streamPrimitiveColumnLevels(
  reader: LanceFileReader,
  columnIndex: number,
  logicalType: string,
): AsyncIterable<LancePrimitiveLevelPage> {
  validatePrimitiveLevelLogicalType(logicalType);
  const column = await reader.readColumn(columnIndex);
  for (let pageIndex = 0; pageIndex < column.pages.length; pageIndex += 1) {
    yield await decodePrimitiveColumnLevelsPage(
      reader,
      columnIndex,
      pageIndex,
      column.pages[pageIndex]!,
      logicalType,
    );
  }
}

export async function decodePackedStructPage(
  reader: LanceFileReader,
  columnIndex: number,
  pageIndex: number,
  page: LancePageMetadata,
  fields: readonly LancePackedStructField[],
  nullableRoot = false,
  nullableLayers?: readonly boolean[],
): Promise<readonly (LancePackedStructValue | null)[]> {
  if (reader.version.major !== 2 || reader.version.minor > 3) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'PackedStruct columns support Lance 2.0–2.3 pages');
  }
  if (fields.length === 0) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'PackedStruct columns need at least one child field');
  }
  if (new Set(fields.map((field) => field.name)).size !== fields.length) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'PackedStruct columns need unique child field names');
  }
  if (reader.version.minor === 0) {
    const payload = page.encoding.layoutPayload;
    if (page.encoding.layout !== 'legacy-array' ||
        page.encoding.location.kind !== 'direct' || payload === undefined) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Lance 2.0 PackedStruct pages must use inline array encodings');
    }
    const values = await decodeLegacyPackedStructEncoding(
      reader, columnIndex, pageIndex, payload, page.numRows, fields, nullableRoot,
    );
    if (!nullableRoot && values.some((value) => value === null)) {
      throw new LanceError('CORRUPT_FILE', 'Non-nullable PackedStruct root contains null rows');
    }
    return values;
  }
  if (reader.version.minor === 3) {
    if (page.encoding.layout === 'planar') {
      return decodePlanarPackedStructPage(
        reader,
        columnIndex,
        pageIndex,
        page,
        fields,
        nullableRoot,
        nullableLayers ?? [nullableRoot],
      );
    }
    if (page.encoding.layout === 'full-zip' && nullableLayers !== undefined) {
      const layout = pageLayout(page);
      if (layout.kind !== 3) {
        throw new LanceError('CORRUPT_FILE', 'PackedStruct FullZip page has an inconsistent layout descriptor');
      }
      const decoded = await decodeFullZipVariablePackedStructPage(
        reader, columnIndex, pageIndex, page, fields, layout.value, nullableRoot, nullableLayers,
      );
      if (decoded.layers.some(isListRepDefLayer)) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'PackedStruct value scans cannot decode repeated parent layers');
      }
      return decoded.values;
    }
    throw new LanceError('UNSUPPORTED_FEATURE', `Lance 2.3 PackedStruct page layout ${page.encoding.layout} is not supported`);
  }
  if (page.encoding.layout === 'mini-block') {
    const decoded = await decodeMiniBlockPage(reader, columnIndex, pageIndex, page, 'struct', fields);
    if (decoded.layers.some(isListRepDefLayer)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'PackedStruct scans cannot decode repeated parent layers');
    }
    if (BigInt(decoded.items.length) !== page.numRows) {
      throw new LanceError('CORRUPT_FILE', 'PackedStruct item count does not match the page row count');
    }
    return decoded.items.map((item) => {
      if (item.value === null) {
        if (!nullableRoot) {
          throw new LanceError('CORRUPT_FILE', 'Non-nullable PackedStruct root contains a null row');
        }
        return null;
      }
      if (item.value === undefined || Array.isArray(item.value) ||
        item.value instanceof Uint8Array || typeof item.value !== 'object') {
        throw new LanceError('CORRUPT_FILE', 'PackedStruct item has no Struct row value');
      }
      return item.value as LancePackedStructValue;
    });
  }
  if (page.encoding.layout === 'full-zip' && reader.version.minor >= 2) {
    const layout = pageLayout(page);
    if (layout.kind !== 3) {
      throw new LanceError('CORRUPT_FILE', 'PackedStruct FullZip page has an inconsistent layout descriptor');
    }
    const decoded = await decodeFullZipVariablePackedStructPage(
      reader,
      columnIndex,
      pageIndex,
      page,
      fields,
      layout.value,
      nullableRoot,
      nullableLayers,
    );
    if (decoded.layers.some(isListRepDefLayer)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'PackedStruct value scans cannot decode repeated parent layers');
    }
    return decoded.values;
  }
  throw new LanceError('UNSUPPORTED_FEATURE', `PackedStruct page layout ${page.encoding.layout} is not supported`);
}

export async function* streamPackedStructColumn(
  reader: LanceFileReader,
  columnIndex: number,
  fields: readonly LancePackedStructField[],
  nullableRoot = false,
  nullableLayers?: readonly boolean[],
): AsyncIterable<LancePackedStructValue | null> {
  if (reader.version.major !== 2 || reader.version.minor > 3) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'PackedStruct columns support Lance 2.0–2.3 pages');
  }
  if (fields.length === 0) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'PackedStruct columns need at least one child field');
  }
  if (new Set(fields.map((field) => field.name)).size !== fields.length) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'PackedStruct columns need unique child field names');
  }
  const column = await reader.readColumn(columnIndex);
  for (let pageIndex = 0; pageIndex < column.pages.length; pageIndex += 1) {
    yield* await decodePackedStructPage(
      reader,
      columnIndex,
      pageIndex,
      column.pages[pageIndex]!,
      fields,
      nullableRoot,
      nullableLayers,
    );
  }
}

export async function decodePackedStructColumnLevelsPage(
  reader: LanceFileReader,
  columnIndex: number,
  pageIndex: number,
  page: LancePageMetadata,
  fields: readonly LancePackedStructField[],
  nullableRoot: boolean,
  nullableLayers: readonly boolean[],
  expectedStructuralLayers?: readonly LanceRepDefLayer[],
): Promise<LancePrimitiveLevelPage> {
  if (reader.version.major !== 2 || reader.version.minor < 2 || reader.version.minor > 3) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'PackedStruct definition levels require Lance 2.2 or later');
  }
  if (page.encoding.layout === 'planar' && page.encoding.layoutPayload !== undefined) {
    return decodePlanarPackedStructColumnLevelsPageValues(
      reader,
      columnIndex,
      pageIndex,
      page,
      fields,
      nullableRoot,
      nullableLayers,
      expectedStructuralLayers,
    );
  }
  if (page.encoding.layout !== 'full-zip' || page.encoding.layoutPayload === undefined) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'PackedStruct definition-level scans require FullZip pages');
  }
  const layout = pageLayout(page);
  if (layout.kind !== 3) {
    throw new LanceError('CORRUPT_FILE', 'PackedStruct FullZip page has an inconsistent layout descriptor');
  }
  const decoded = await decodeFullZipVariablePackedStructPage(
    reader,
    columnIndex,
    pageIndex,
    page,
    fields,
    layout.value,
    nullableRoot,
    nullableLayers,
    expectedStructuralLayers,
  );
  return { numRows: decoded.numRows, layers: decoded.layers, items: decoded.items };
}

export async function* streamPackedStructColumnLevels(
  reader: LanceFileReader,
  columnIndex: number,
  fields: readonly LancePackedStructField[],
  nullableRoot: boolean,
  nullableLayers: readonly boolean[],
  expectedStructuralLayers?: readonly LanceRepDefLayer[],
): AsyncIterable<LancePrimitiveLevelPage> {
  if (reader.version.major !== 2 || reader.version.minor < 2 || reader.version.minor > 3) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'PackedStruct definition levels require Lance 2.2 or later');
  }
  const column = await reader.readColumn(columnIndex);
  for (let pageIndex = 0; pageIndex < column.pages.length; pageIndex += 1) {
    const page = column.pages[pageIndex]!;
    yield await decodePackedStructColumnLevelsPage(
      reader,
      columnIndex,
      pageIndex,
      page,
      fields,
      nullableRoot,
      nullableLayers,
      expectedStructuralLayers,
    );
  }
}
