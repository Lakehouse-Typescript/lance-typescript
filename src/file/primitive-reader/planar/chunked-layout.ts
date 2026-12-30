import { LanceError } from '../../../errors.js';
import { parseLanceDecimalType } from '../../decimal.js';
import { asBytes, asInteger, readProtoFields } from '../../../protobuf/wire.js';
import { parseLanceBufferCompression, type LanceBufferCompression } from '../../compression.js';
import { genericUnsignedBlockBufferCount } from '../../generic-unsigned.js';
import { isVariableWidthType, primitiveBitWidth, variableOffsetBits } from '../scalar.js';
import type { LancePrimitiveValue } from '../types.js';
import { flatCompression } from '../page-layout.js';
import {
  findPlanarDictionaryPcodecEncoding, parsePlanarPcodecValuesDescriptor,
} from '../dictionary/pcodec.js';
import {
  type PlanarChunkedValuesLayout, type PlanarValueFixedSizeListLayer,
  parsePlanarShiftedBitpackingDescriptor, parsePlanarValueFixedSizeListCompression,
  parsePlanarZippedCompression,
} from './layout.js';
import { planarBitpackingWidths, planarEncodingVariant } from './encoding.js';
import { decodePlanarScalar } from './scalar.js';
import { parseFsstSymbolTable } from '../fsst.js';
import { isLegacyIntegerType } from '../legacy/integer.js';

export function parsePlanarChunkedValuesLayout(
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
