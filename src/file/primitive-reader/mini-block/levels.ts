import { LanceError } from '../../../errors.js';
import type { LanceFileReader } from '../../reader.js';
import { asBytes, asInteger, readProtoFields } from '../../../protobuf/wire.js';
import { parseLanceBufferCompression, type LanceBufferCompression } from '../../compression.js';
import { decodeScalar, primitiveBitWidth, primitiveByteWidth } from '../scalar.js';
import { decodeFlatBuffer, flatCompression } from '../page-layout.js';
import { dictionaryIndexAsNumber } from '../dictionary/general.js';
import { decodeFramedRleValues } from '../dictionary/framed-rle.js';
import {
  decodeFastLanesUIntBlock, decodeMiniBlockInlineUIntValues,
  parseMiniBlockInlineBitpackingLayout,
} from './bitpacking.js';

export interface FlatCompressionLayout {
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

export function miniBlockLevelCompressionLayout(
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

export async function decodeMiniBlockLevelBuffer(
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

export async function decodeWrappedMiniBlockChunk(
  reader: LanceFileReader,
  encoded: Uint8Array,
  compressions: readonly LanceBufferCompression[],
): Promise<Uint8Array> {
  let decoded = encoded;
  for (const scheme of compressions) decoded = await reader.decompressBuffer(scheme, decoded);
  return decoded;
}

interface MiniBlockDictionaryIndexLayout {
  readonly kind: 'flat' | 'inline-bitpacked';
  readonly indexType: string;
  readonly flatCompression?: FlatCompressionLayout;
  readonly inlineBufferCompression?: LanceBufferCompression;
}

export function parseMiniBlockDictionaryIndexLayout(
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

export async function decodeMiniBlockDictionaryIndices(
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
