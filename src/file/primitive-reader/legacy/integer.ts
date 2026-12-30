import { LanceError } from '../../../errors.js';
import type { LanceFileReader } from '../../reader.js';
import { asBytes, asInteger, readProtoFields } from '../../../protobuf/wire.js';
import { decodeScalar, isVariableWidthType, primitiveBitWidth } from '../scalar.js';
import type { LancePrimitiveValue } from '../types.js';
import {
  legacyBuffer, legacyFlatByteLength, legacyImplicitPageBuffers, legacyRowCount,
} from './layout.js';

export function isLegacyIntegerType(logicalType: string): boolean {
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

export async function decodeLegacyBitpackedEncoding(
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

export async function decodeLegacyRleEncoding(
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
