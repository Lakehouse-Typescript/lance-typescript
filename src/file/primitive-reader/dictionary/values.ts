import { LanceError } from '../../../errors.js';
import type { LanceFileReader } from '../../reader.js';
import { asBytes, asInteger, readProtoFields } from '../../../protobuf/wire.js';
import { parseLanceBufferCompression } from '../../compression.js';
import { decodeLanceGenericUnsignedBlock } from '../../generic-unsigned.js';
import {
  decodeScalar, isVariableWidthType, primitiveBitWidth, primitiveByteWidth,
  variableOffsetBits,
} from '../scalar.js';
import type { LanceFixedSizeListValue, LancePrimitiveValue } from '../types.js';
import { decodeFlatBuffer, flatCompression } from '../page-layout.js';
import {
  decodeDictionaryScalar, oneCompressiveVariant, unwrapGeneralDictionaryBlock,
} from './general.js';
import { decodeFramedRleValues } from './framed-rle.js';
import { planarBitpackingWidths, planarByteStreamSplitWidth } from '../planar/encoding.js';
import {
  decodePlanarByteStreamSplitValues, decodePlanarChunkedInlineBitpacked,
  decodePlanarChunkedOutOfLineBitpacked,
} from '../planar/bitpacking.js';
import { decodeFsstValue, parseFsstSymbolTable } from '../fsst.js';

export async function decodeVariableDictionaryValues(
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

export async function decodeMiniBlockDictionaryValues(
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

export function clonePlanarDictionaryItem(
  value: LancePrimitiveValue | LanceFixedSizeListValue,
): LancePrimitiveValue | LanceFixedSizeListValue {
  if (value instanceof Uint8Array) return value.slice();
  if (!Array.isArray(value)) return value;
  return value.map((child) => clonePlanarDictionaryItem(child)) as LanceFixedSizeListValue;
}
