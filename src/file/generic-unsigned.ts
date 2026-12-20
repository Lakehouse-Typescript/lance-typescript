import { LanceError } from '../errors.js';
import { asBytes, asInteger, readProtoFields } from '../protobuf/wire.js';
import { parseLanceBufferCompression } from './compression.js';
import type { LanceFileReader } from './reader.js';

export interface LanceGenericUnsignedBlock {
  readonly values: readonly bigint[];
  readonly buffersConsumed: number;
}

interface EncodingVariant {
  readonly number: number;
  readonly value: Uint8Array;
}

function encodingVariant(bytes: Uint8Array, label: string): EncodingVariant {
  const variants = readProtoFields(bytes).filter((field) => field.number >= 1 && field.number <= 20);
  if (variants.length !== 1) {
    throw new LanceError('CORRUPT_FILE', `${label} must contain exactly one compression variant`);
  }
  return { number: variants[0]!.number, value: asBytes(variants[0]!, label) };
}

function safeCount(count: bigint, label: string): number {
  if (count > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new LanceError('UNSUPPORTED_FEATURE', `${label} is too large for this runtime`);
  }
  return Number(count);
}

function maxForWidth(widthBits: 32 | 64): bigint {
  return (1n << BigInt(widthBits)) - 1n;
}

function littleEndian(bytes: Uint8Array, offset: number, widthBits: 32 | 64): bigint {
  if (widthBits === 32) {
    return BigInt(new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength).getUint32(offset, true));
  }
  return new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength).getBigUint64(offset, true);
}

function parseFlatWidth(bytes: Uint8Array, expectedWidth: 32 | 64): void {
  let bitsPerValue: bigint | undefined;
  let hasDataCompression = false;
  for (const field of readProtoFields(bytes)) {
    if (field.number === 1) bitsPerValue = asInteger(field, 'generic Flat value width');
    else if (field.number === 2) hasDataCompression = true;
  }
  if (bitsPerValue !== BigInt(expectedWidth)) {
    throw new LanceError('CORRUPT_FILE', 'Generic Flat width does not match its unsigned block');
  }
  if (hasDataCompression) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Generic Flat leaf buffer compression is not supported');
  }
}

async function decodeFlat(
  bytes: Uint8Array,
  count: bigint,
  widthBits: 32 | 64,
  buffers: readonly Uint8Array[],
): Promise<LanceGenericUnsignedBlock> {
  if (count === 0n) {
    throw new LanceError('CORRUPT_FILE', 'An empty generic unsigned block must use Constant encoding');
  }
  const itemCount = safeCount(count, 'Generic unsigned block');
  const expectedLength = count * BigInt(widthBits / 8);
  if (expectedLength > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Generic unsigned block is too large for this runtime');
  }
  const payload = buffers[0];
  if (payload === undefined) {
    throw new LanceError('CORRUPT_FILE', 'Generic Flat block has no payload buffer');
  }
  if (BigInt(payload.byteLength) !== expectedLength) {
    throw new LanceError('CORRUPT_FILE', 'Generic Flat payload length does not match its cardinality');
  }
  parseFlatWidth(bytes, widthBits);
  const values: bigint[] = [];
  const widthBytes = widthBits / 8;
  for (let index = 0; index < itemCount; index += 1) {
    values.push(littleEndian(payload, index * widthBytes, widthBits));
  }
  return { values, buffersConsumed: 1 };
}

function decodeConstant(bytes: Uint8Array, count: bigint, widthBits: 32 | 64): LanceGenericUnsignedBlock {
  let scalar: Uint8Array | undefined;
  for (const field of readProtoFields(bytes)) {
    if (field.number === 1) scalar = asBytes(field, 'generic Constant scalar');
  }
  if (count === 0n) {
    if (scalar !== undefined) {
      throw new LanceError('CORRUPT_FILE', 'Empty generic Constant block must omit its scalar');
    }
    return { values: [], buffersConsumed: 0 };
  }
  if (scalar === undefined || scalar.byteLength !== widthBits / 8) {
    throw new LanceError('CORRUPT_FILE', 'Generic Constant scalar width does not match its unsigned block');
  }
  const itemCount = safeCount(count, 'Generic Constant block');
  const value = littleEndian(scalar, 0, widthBits);
  return { values: Array.from({ length: itemCount }, () => value), buffersConsumed: 0 };
}

function decodeRange(bytes: Uint8Array, count: bigint, widthBits: 32 | 64): LanceGenericUnsignedBlock {
  const descriptor = parseRangeDescriptor(bytes, widthBits);
  if (count < 2n) {
    throw new LanceError('CORRUPT_FILE', 'Generic Range descriptor is invalid');
  }
  const itemCount = safeCount(count, 'Generic Range block');
  const last = descriptor.start + descriptor.step * (count - 1n);
  if (last > maxForWidth(widthBits)) {
    throw new LanceError('CORRUPT_FILE', 'Generic Range values overflow their unsigned width');
  }
  return {
    values: Array.from(
      { length: itemCount },
      (_, index) => descriptor.start + descriptor.step * BigInt(index),
    ),
    buffersConsumed: 0,
  };
}

interface RangeDescriptor {
  readonly start: bigint;
  readonly step: bigint;
}

function parseRangeDescriptor(bytes: Uint8Array, widthBits: 32 | 64): RangeDescriptor {
  let declaredWidth: bigint | undefined;
  let start = 0n;
  let step: bigint | undefined;
  for (const field of readProtoFields(bytes)) {
    if (field.number === 1) declaredWidth = asInteger(field, 'Range value width');
    else if (field.number === 2) start = asInteger(field, 'Range start');
    else if (field.number === 3) step = asInteger(field, 'Range step');
  }
  if (declaredWidth !== BigInt(widthBits) || step === undefined || step === 0n) {
    throw new LanceError('CORRUPT_FILE', 'Generic Range descriptor is invalid');
  }
  return { start, step };
}

function decodeFastLanesBlock(
  bytes: Uint8Array,
  widthBits: 32 | 64,
  packedBits: number,
  valuesToRead: number,
): readonly bigint[] {
  const expectedBytes = packedBits * 128;
  if (bytes.byteLength !== expectedBytes) {
    throw new LanceError('CORRUPT_FILE', 'FastLanes block length does not match its packed width');
  }
  if (packedBits === 0) return Array.from({ length: valuesToRead }, () => 0n);

  const output = new Array<bigint>(valuesToRead);
  const lanes = 1024 / widthBits;
  const wordBytes = widthBits / 8;
  const order = [0, 4, 2, 6, 1, 5, 3, 7] as const;
  const mask = (1n << BigInt(packedBits)) - 1n;
  for (let row = 0; row < widthBits; row += 1) {
    for (let lane = 0; lane < lanes; lane += 1) {
      const index = order[Math.floor(row / 8)]! * 16 + (row % 8) * 128 + lane;
      if (index >= valuesToRead) continue;
      const bitOffset = row * packedBits;
      const wordIndex = Math.floor(bitOffset / widthBits);
      const offsetInWord = bitOffset % widthBits;
      const wordOffset = (wordIndex * lanes + lane) * wordBytes;
      let value = littleEndian(bytes, wordOffset, widthBits) >> BigInt(offsetInWord);
      if (offsetInWord + packedBits > widthBits) {
        const nextWordOffset = ((wordIndex + 1) * lanes + lane) * wordBytes;
        value |= littleEndian(bytes, nextWordOffset, widthBits) << BigInt(widthBits - offsetInWord);
      }
      output[index] = value & mask;
    }
  }
  return output;
}

async function decodeInlineBitpacking(
  bytes: Uint8Array,
  count: bigint,
  widthBits: 32 | 64,
  payload: Uint8Array,
): Promise<LanceGenericUnsignedBlock> {
  if (count === 0n) {
    throw new LanceError('CORRUPT_FILE', 'An empty generic unsigned block must use Constant encoding');
  }
  let declaredWidth: bigint | undefined;
  let hasValueCompression = false;
  for (const field of readProtoFields(bytes)) {
    if (field.number === 1) declaredWidth = asInteger(field, 'InlineBitpacking value width');
    else if (field.number === 2) hasValueCompression = true;
  }
  if (declaredWidth !== BigInt(widthBits)) {
    throw new LanceError('CORRUPT_FILE', 'InlineBitpacking width does not match its unsigned block');
  }
  if (hasValueCompression) {
    throw new LanceError('CORRUPT_FILE', 'InlineBitpacking buffer compression is not allowed in generic blocks');
  }

  const itemCount = safeCount(count, 'Generic InlineBitpacking block');
  const wordBytes = widthBits / 8;
  const values: bigint[] = [];
  let offset = 0;
  for (let start = 0; start < itemCount; start += 1024) {
    if (offset + wordBytes > payload.byteLength) {
      throw new LanceError('CORRUPT_FILE', 'InlineBitpacking block header is truncated');
    }
    const packedBitsValue = littleEndian(payload, offset, widthBits);
    offset += wordBytes;
    if (packedBitsValue > BigInt(widthBits)) {
      throw new LanceError('CORRUPT_FILE', 'InlineBitpacking packed width exceeds its unsigned value width');
    }
    const packedBits = Number(packedBitsValue);
    const packedBytes = packedBits * 128;
    if (offset + packedBytes > payload.byteLength) {
      throw new LanceError('CORRUPT_FILE', 'InlineBitpacking block payload is truncated');
    }
    values.push(...decodeFastLanesBlock(
      payload.subarray(offset, offset + packedBytes),
      widthBits,
      packedBits,
      Math.min(1024, itemCount - start),
    ));
    offset += packedBytes;
  }
  if (offset !== payload.byteLength) {
    throw new LanceError('CORRUPT_FILE', 'InlineBitpacking payload has trailing bytes');
  }
  return { values, buffersConsumed: 1 };
}

function decodeOutOfLineBitpacking(
  bytes: Uint8Array,
  count: bigint,
  widthBits: 32 | 64,
  payload: Uint8Array,
): LanceGenericUnsignedBlock {
  let declaredWidth: bigint | undefined;
  let packedBitsValue: bigint | undefined;
  for (const field of readProtoFields(bytes)) {
    if (field.number === 1) declaredWidth = asInteger(field, 'OutOfLineBitpacking value width');
    else if (field.number === 3) {
      if (field.wireType === 0) {
        packedBitsValue = asInteger(field, 'OutOfLineBitpacking packed width');
      } else {
        const child = encodingVariant(asBytes(field, 'OutOfLineBitpacking values'), 'OutOfLineBitpacking values');
        if (child.number !== 1) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'OutOfLineBitpacking values must use Flat encoding');
        }
        for (const childField of readProtoFields(child.value)) {
          if (childField.number === 1) packedBitsValue = asInteger(childField, 'OutOfLineBitpacking packed width');
          else if (childField.number === 2) {
            throw new LanceError('UNSUPPORTED_FEATURE', 'OutOfLineBitpacking Flat buffer compression is not supported');
          }
        }
      }
    }
  }
  if (declaredWidth !== BigInt(widthBits) || packedBitsValue === undefined ||
      packedBitsValue < 1n || packedBitsValue >= BigInt(widthBits)) {
    throw new LanceError('CORRUPT_FILE', 'OutOfLineBitpacking descriptor is invalid for a generic block');
  }
  if (count === 0n) {
    throw new LanceError('CORRUPT_FILE', 'An empty generic unsigned block must use Constant encoding');
  }
  const itemCount = safeCount(count, 'Generic OutOfLineBitpacking block');
  const packedBits = Number(packedBitsValue);
  const fullBlockCount = Math.floor(itemCount / 1024);
  const tailCount = itemCount % 1024;
  const fullBytes = fullBlockCount * packedBits * 128;
  const rawTailBytes = tailCount * (widthBits / 8);
  const packedTailBytes = tailCount === 0 ? 0 : packedBits * 128;
  if (!Number.isSafeInteger(fullBytes + rawTailBytes) || !Number.isSafeInteger(fullBytes + packedTailBytes)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Generic OutOfLineBitpacking payload is too large for this runtime');
  }

  let tailIsRaw = true;
  if (tailCount > 0) {
    if (fullBytes + rawTailBytes === payload.byteLength) {
      tailIsRaw = true;
    } else if (fullBytes + packedTailBytes === payload.byteLength) {
      tailIsRaw = false;
    } else {
      throw new LanceError('CORRUPT_FILE', 'OutOfLineBitpacking payload length does not match its block count');
    }
  } else if (fullBytes !== payload.byteLength) {
    throw new LanceError('CORRUPT_FILE', 'OutOfLineBitpacking payload length does not match its block count');
  }

  const values: bigint[] = [];
  let offset = 0;
  for (let block = 0; block < fullBlockCount; block += 1) {
    const blockBytes = packedBits * 128;
    values.push(...decodeFastLanesBlock(
      payload.subarray(offset, offset + blockBytes),
      widthBits,
      packedBits,
      1024,
    ));
    offset += blockBytes;
  }
  if (tailCount > 0) {
    if (tailIsRaw) {
      const wordBytes = widthBits / 8;
      for (let index = 0; index < tailCount; index += 1) {
        values.push(littleEndian(payload, offset + index * wordBytes, widthBits));
      }
      offset += rawTailBytes;
    } else {
      const blockBytes = packedBits * 128;
      values.push(...decodeFastLanesBlock(
        payload.subarray(offset, offset + blockBytes),
        widthBits,
        packedBits,
        tailCount,
      ));
      offset += blockBytes;
    }
  }
  if (offset !== payload.byteLength || values.length !== itemCount) {
    throw new LanceError('CORRUPT_FILE', 'OutOfLineBitpacking payload has invalid trailing values');
  }
  return { values, buffersConsumed: 1 };
}

function isGenericLeaf(variant: EncodingVariant): boolean {
  return variant.number === 1 || variant.number === 3 || variant.number === 4 ||
    variant.number === 5 || variant.number === 14;
}

function genericLeafHasPayload(variant: EncodingVariant): boolean {
  return variant.number === 1 || variant.number === 4 || variant.number === 5 ||
    variant.number === 10;
}

export function genericUnsignedBlockBufferCount(encoding: Uint8Array, allowComposite = true): number {
  const variant = encodingVariant(encoding, 'Generic unsigned block');
  if (variant.number === 1 || variant.number === 4 || variant.number === 5) return 1;
  if (variant.number === 3 || variant.number === 14) return 0;
  if (!allowComposite) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Generic composite block children must use a leaf encoding');
  }
  if (variant.number === 15) {
    const deltas = readProtoFields(variant.value).find((field) => field.number === 3);
    if (deltas === undefined) throw new LanceError('CORRUPT_FILE', 'Generic MonotonicDelta descriptor is invalid');
    return genericUnsignedBlockBufferCount(asBytes(deltas, 'MonotonicDelta values'), false);
  }
  if (variant.number === 10) return 1;
  if (variant.number === 7 || variant.number === 8) {
    const fields = readProtoFields(variant.value);
    const first = fields.find((field) => field.number === 1);
    const second = fields.find((field) => field.number === 2);
    if (first === undefined || second === undefined) {
      throw new LanceError('CORRUPT_FILE', 'Generic composite descriptor is incomplete');
    }
    const children = [first, second].map((field) => encodingVariant(asBytes(field, 'Generic child'), 'Generic child'));
    if (children.some((child) => !isGenericLeaf(child) && child.number !== 10)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Generic composite block children must use a leaf encoding');
    }
    return Number(children.some(genericLeafHasPayload));
  }
  throw new LanceError('UNSUPPORTED_FEATURE', `Generic unsigned block codec ${variant.number} is not supported`);
}

function parseGenericGeneralFlat(
  variant: EncodingVariant,
  widthBits: 32 | 64,
): { readonly compression: Uint8Array; readonly flat: EncodingVariant } {
  let compression: Uint8Array | undefined;
  let valuesEncoding: Uint8Array | undefined;
  for (const field of readProtoFields(variant.value)) {
    if (field.number === 1) compression = asBytes(field, 'Generic General compression');
    else if (field.number === 3) valuesEncoding = asBytes(field, 'Generic General values');
  }
  if (compression === undefined || valuesEncoding === undefined) {
    throw new LanceError('CORRUPT_FILE', 'Generic General descriptor is incomplete');
  }
  const flat = encodingVariant(valuesEncoding, 'Generic General child');
  if (flat.number !== 1) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Generic General must wrap plain Flat encoding');
  }
  parseFlatWidth(flat.value, widthBits);
  return { compression, flat };
}

function isGenericRleChild(variant: EncodingVariant, widthBits: 32 | 64): boolean {
  if (isGenericLeaf(variant)) return true;
  if (variant.number === 10) {
    parseGenericGeneralFlat(variant, widthBits);
    return true;
  }
  return false;
}

async function decodeGenericLeaf(
  reader: LanceFileReader,
  encoding: Uint8Array,
  count: bigint,
  widthBits: 32 | 64,
  payload: Uint8Array,
): Promise<LanceGenericUnsignedBlock> {
  const variant = encodingVariant(encoding, 'Generic unsigned leaf');
  if (variant.number === 1) return decodeFlat(variant.value, count, widthBits, [payload]);
  if (variant.number === 3) {
    if (payload.byteLength !== 0) {
      throw new LanceError('CORRUPT_FILE', 'Generic Constant leaf has an unexpected payload');
    }
    return decodeConstant(variant.value, count, widthBits);
  }
  if (variant.number === 4) {
    return decodeOutOfLineBitpacking(variant.value, count, widthBits, payload);
  }
  if (variant.number === 5) {
    return decodeInlineBitpacking(variant.value, count, widthBits, payload);
  }
  if (variant.number === 14) {
    if (payload.byteLength !== 0) {
      throw new LanceError('CORRUPT_FILE', 'Generic Range leaf has an unexpected payload');
    }
    return decodeRange(variant.value, count, widthBits);
  }
  if (variant.number === 10) {
    const { compression, flat } = parseGenericGeneralFlat(variant, widthBits);
    const itemCount = safeCount(count, 'Generic General child');
    const expectedLength = count * BigInt(widthBits / 8);
    if (expectedLength > BigInt(Number.MAX_SAFE_INTEGER)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Generic General child is too large for this runtime');
    }
    const decoded = await reader.decompressBuffer(
      parseLanceBufferCompression(compression, 'Generic General child'),
      payload,
      Number(expectedLength),
    );
    if (decoded.length !== itemCount * (widthBits / 8)) {
      throw new LanceError('CORRUPT_FILE', 'Generic General child length does not match its cardinality');
    }
    return decodeFlat(flat.value, count, widthBits, [decoded]);
  }
  throw new LanceError('UNSUPPORTED_FEATURE', `Generic unsigned leaf codec ${variant.number} is not supported`);
}

function flatLeafCardinality(
  variant: EncodingVariant,
  widthBits: 32 | 64,
  payload: Uint8Array,
): bigint | undefined {
  if (variant.number !== 1) return undefined;
  parseFlatWidth(variant.value, widthBits);
  const widthBytes = widthBits / 8;
  if (payload.byteLength === 0 || payload.byteLength % widthBytes !== 0) {
    throw new LanceError('CORRUPT_FILE', 'Generic Flat child cannot determine a valid run count');
  }
  return BigInt(payload.byteLength / widthBytes);
}

function rangeRunCount(
  descriptorBytes: Uint8Array,
  total: bigint,
): bigint {
  const { start, step } = parseRangeDescriptor(descriptorBytes, 32);
  if (start === 0n || total < 3n) {
    throw new LanceError('CORRUPT_FILE', 'RLE Range run lengths must be positive and contain at least two runs');
  }
  const sum = (count: bigint): bigint => count * start + step * count * (count - 1n) / 2n;
  let low = 2n;
  let high = total;
  while (low <= high) {
    const middle = (low + high) / 2n;
    const current = sum(middle);
    if (current === total) return middle;
    if (current < total) low = middle + 1n;
    else high = middle - 1n;
  }
  throw new LanceError('CORRUPT_FILE', 'RLE Range run lengths do not sum to the input cardinality');
}

function constantRunCount(descriptorBytes: Uint8Array, total: bigint): bigint {
  let scalar: Uint8Array | undefined;
  for (const field of readProtoFields(descriptorBytes)) {
    if (field.number === 1) scalar = asBytes(field, 'RLE Constant run length');
  }
  if (scalar === undefined || scalar.byteLength !== 4) {
    throw new LanceError('CORRUPT_FILE', 'RLE Constant run length must be a u32 scalar');
  }
  const runLength = littleEndian(scalar, 0, 32);
  if (runLength === 0n || total % runLength !== 0n) {
    throw new LanceError('CORRUPT_FILE', 'RLE Constant run length does not divide the input cardinality');
  }
  return total / runLength;
}

async function decodeRunLengthEncoded(
  reader: LanceFileReader,
  bytes: Uint8Array,
  count: bigint,
  widthBits: 32 | 64,
  buffers: readonly Uint8Array[],
): Promise<LanceGenericUnsignedBlock> {
  if (count === 0n) {
    throw new LanceError('CORRUPT_FILE', 'An empty generic unsigned block must use Constant encoding');
  }
  let valuesEncoding: Uint8Array | undefined;
  let lengthsEncoding: Uint8Array | undefined;
  for (const field of readProtoFields(bytes)) {
    if (field.number === 1) valuesEncoding = asBytes(field, 'RLE values encoding');
    else if (field.number === 2) lengthsEncoding = asBytes(field, 'RLE run-length encoding');
  }
  if (valuesEncoding === undefined || lengthsEncoding === undefined) {
    throw new LanceError('CORRUPT_FILE', 'Generic RLE descriptor is incomplete');
  }
  const valuesVariant = encodingVariant(valuesEncoding, 'RLE values');
  const lengthsVariant = encodingVariant(lengthsEncoding, 'RLE run lengths');
  if (!isGenericRleChild(valuesVariant, widthBits) || !isGenericRleChild(lengthsVariant, 32)) {
    throw new LanceError(
      'UNSUPPORTED_FEATURE',
      'Generic RLE children must use leaf encodings or General(Flat)',
    );
  }
  const valuesHavePayload = genericLeafHasPayload(valuesVariant);
  const lengthsHavePayload = genericLeafHasPayload(lengthsVariant);
  let valuesPayload: Uint8Array = new Uint8Array(0);
  let lengthsPayload: Uint8Array = new Uint8Array(0);
  let buffersConsumed = 0;
  if (valuesHavePayload || lengthsHavePayload) {
    const frame = buffers[0];
    if (frame === undefined || frame.byteLength < 8) {
      throw new LanceError('CORRUPT_FILE', 'Generic RLE payload frame is missing or truncated');
    }
    const valuesLength = littleEndian(frame, 0, 64);
    if (valuesLength > BigInt(frame.byteLength - 8)) {
      throw new LanceError('CORRUPT_FILE', 'Generic RLE values payload extends past its frame');
    }
    const valuesEnd = 8 + Number(valuesLength);
    valuesPayload = frame.subarray(8, valuesEnd);
    lengthsPayload = frame.subarray(valuesEnd);
    if ((!valuesHavePayload && valuesPayload.byteLength !== 0) ||
        (!lengthsHavePayload && lengthsPayload.byteLength !== 0)) {
      throw new LanceError('CORRUPT_FILE', 'Generic RLE payload does not match its child codecs');
    }
    buffersConsumed = 1;
  }

  const candidates: bigint[] = [];
  if (lengthsVariant.number === 3) {
    candidates.push(constantRunCount(lengthsVariant.value, count));
  } else if (lengthsVariant.number === 14) {
    candidates.push(rangeRunCount(lengthsVariant.value, count));
  }
  const valuesFlatCount = flatLeafCardinality(valuesVariant, widthBits, valuesPayload);
  const lengthsFlatCount = flatLeafCardinality(lengthsVariant, 32, lengthsPayload);
  if (valuesFlatCount !== undefined) candidates.push(valuesFlatCount);
  if (lengthsFlatCount !== undefined) candidates.push(lengthsFlatCount);
  if (candidates.length === 0 || candidates.some((candidate) => candidate !== candidates[0])) {
    throw new LanceError('CORRUPT_FILE', 'Generic RLE children do not determine a consistent run count');
  }
  const runCount = candidates[0]!;
  if (runCount === 0n || runCount > count) {
    throw new LanceError('CORRUPT_FILE', 'Generic RLE run count is outside the input cardinality');
  }

  const values = await decodeGenericLeaf(reader, valuesEncoding, runCount, widthBits, valuesPayload);
  const lengths = await decodeGenericLeaf(reader, lengthsEncoding, runCount, 32, lengthsPayload);
  const outputCount = safeCount(count, 'Generic RLE block');
  const expanded = new Array<bigint>(outputCount);
  let outputOffset = 0;
  for (let run = 0; run < values.values.length; run += 1) {
    const runLength = lengths.values[run]!;
    if (runLength === 0n || runLength > count - BigInt(outputOffset)) {
      throw new LanceError('CORRUPT_FILE', 'Generic RLE run lengths must be positive and sum to the input cardinality');
    }
    const end = outputOffset + Number(runLength);
    expanded.fill(values.values[run]!, outputOffset, end);
    outputOffset = end;
  }
  if (outputOffset !== outputCount) {
    throw new LanceError('CORRUPT_FILE', 'Generic RLE run lengths do not sum to the input cardinality');
  }
  return { values: expanded, buffersConsumed };
}

async function decodeDictionary(
  reader: LanceFileReader,
  bytes: Uint8Array,
  count: bigint,
  widthBits: 32 | 64,
  buffers: readonly Uint8Array[],
): Promise<LanceGenericUnsignedBlock> {
  if (count === 0n) {
    throw new LanceError('CORRUPT_FILE', 'An empty generic unsigned block must use Constant encoding');
  }
  let indicesEncoding: Uint8Array | undefined;
  let itemsEncoding: Uint8Array | undefined;
  let dictionaryItemCount: bigint | undefined;
  for (const field of readProtoFields(bytes)) {
    if (field.number === 1) indicesEncoding = asBytes(field, 'Dictionary indices encoding');
    else if (field.number === 2) itemsEncoding = asBytes(field, 'Dictionary items encoding');
    else if (field.number === 3) dictionaryItemCount = asInteger(field, 'Dictionary item count');
  }
  if (indicesEncoding === undefined || itemsEncoding === undefined ||
      dictionaryItemCount === undefined || dictionaryItemCount === 0n) {
    throw new LanceError('CORRUPT_FILE', 'Generic Dictionary descriptor is incomplete or empty');
  }
  const itemCount = safeCount(dictionaryItemCount, 'Generic Dictionary items');
  const indicesVariant = encodingVariant(indicesEncoding, 'Dictionary indices');
  const itemsVariant = encodingVariant(itemsEncoding, 'Dictionary items');
  if (!isGenericLeaf(indicesVariant) || !isGenericLeaf(itemsVariant)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Generic Dictionary children must use leaf encodings');
  }
  const indicesHavePayload = genericLeafHasPayload(indicesVariant);
  const itemsHavePayload = genericLeafHasPayload(itemsVariant);
  let indicesPayload: Uint8Array = new Uint8Array(0);
  let itemsPayload: Uint8Array = new Uint8Array(0);
  let buffersConsumed = 0;
  if (indicesHavePayload || itemsHavePayload) {
    const frame = buffers[0];
    if (frame === undefined || frame.byteLength < 16) {
      throw new LanceError('CORRUPT_FILE', 'Generic Dictionary payload frame is missing or truncated');
    }
    const view = new DataView(frame.buffer, frame.byteOffset, frame.byteLength);
    const indicesLength = view.getBigUint64(0, true);
    const itemsLength = view.getBigUint64(8, true);
    if (indicesLength + itemsLength !== BigInt(frame.byteLength - 16)) {
      throw new LanceError('CORRUPT_FILE', 'Generic Dictionary child payload lengths do not match the frame');
    }
    const indicesEnd = 16 + Number(indicesLength);
    const itemsEnd = indicesEnd + Number(itemsLength);
    indicesPayload = frame.subarray(16, indicesEnd);
    itemsPayload = frame.subarray(indicesEnd, itemsEnd);
    if ((!indicesHavePayload && indicesPayload.byteLength !== 0) ||
        (!itemsHavePayload && itemsPayload.byteLength !== 0)) {
      throw new LanceError('CORRUPT_FILE', 'Generic Dictionary payload does not match its child codecs');
    }
    buffersConsumed = 1;
  }

  const decodedIndices = await decodeGenericLeaf(reader, indicesEncoding, count, 32, indicesPayload);
  const decodedItems = await decodeGenericLeaf(reader, itemsEncoding, dictionaryItemCount, widthBits, itemsPayload);
  if (decodedItems.values.length !== itemCount) {
    throw new LanceError('CORRUPT_FILE', 'Generic Dictionary item count does not match its items block');
  }
  const values: bigint[] = [];
  for (const index of decodedIndices.values) {
    if (index >= dictionaryItemCount) {
      throw new LanceError('CORRUPT_FILE', 'Generic Dictionary index is outside the item table');
    }
    values.push(decodedItems.values[Number(index)]!);
  }
  return { values, buffersConsumed };
}

export async function decodeLanceGenericUnsignedBlock(
  reader: LanceFileReader,
  encoding: Uint8Array,
  count: bigint,
  widthBits: 32 | 64,
  buffers: readonly Uint8Array[],
  allowComposite = true,
): Promise<LanceGenericUnsignedBlock> {
  const variant = encodingVariant(encoding, 'Generic unsigned block');
  if (variant.number === 1) return decodeFlat(variant.value, count, widthBits, buffers);
  if (variant.number === 3) return decodeConstant(variant.value, count, widthBits);
  if (variant.number === 14) return decodeRange(variant.value, count, widthBits);
  if (variant.number === 4 || variant.number === 5) {
    const payload = buffers[0];
    if (payload === undefined) {
      throw new LanceError('CORRUPT_FILE', 'Generic bitpacking block has no payload buffer');
    }
    return variant.number === 4
      ? decodeOutOfLineBitpacking(variant.value, count, widthBits, payload)
      : decodeInlineBitpacking(variant.value, count, widthBits, payload);
  }
  if (!allowComposite) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Generic composite block children must use a leaf encoding');
  }
  if (variant.number === 15) {
    let declaredWidth: bigint | undefined;
    let base = 0n;
    let deltas: Uint8Array | undefined;
    for (const field of readProtoFields(variant.value)) {
      if (field.number === 1) declaredWidth = asInteger(field, 'MonotonicDelta value width');
      else if (field.number === 2) base = asInteger(field, 'MonotonicDelta base');
      else if (field.number === 3) deltas = asBytes(field, 'MonotonicDelta values');
    }
    if (declaredWidth !== BigInt(widthBits) || deltas === undefined || count < 2n) {
      throw new LanceError('CORRUPT_FILE', 'Generic MonotonicDelta descriptor is invalid');
    }
    const decodedDeltas = await decodeLanceGenericUnsignedBlock(
      reader,
      deltas,
      count - 1n,
      widthBits,
      buffers,
      false,
    );
    const maxValue = maxForWidth(widthBits);
    if (base > maxValue) {
      throw new LanceError('CORRUPT_FILE', 'MonotonicDelta base exceeds its unsigned width');
    }
    const values = [base];
    let current = base;
    for (const delta of decodedDeltas.values) {
      current += delta;
      if (current > maxValue) {
        throw new LanceError('CORRUPT_FILE', 'MonotonicDelta values overflow their unsigned width');
      }
      values.push(current);
    }
    return { values, buffersConsumed: decodedDeltas.buffersConsumed };
  }
  if (variant.number === 10) {
    let compression: Uint8Array | undefined;
    let valuesEncoding: Uint8Array | undefined;
    for (const field of readProtoFields(variant.value)) {
      if (field.number === 1) compression = asBytes(field, 'Generic General compression');
      else if (field.number === 3) valuesEncoding = asBytes(field, 'Generic General values');
    }
    if (compression === undefined || valuesEncoding === undefined) {
      throw new LanceError('CORRUPT_FILE', 'Generic General descriptor is incomplete');
    }
    const inner = encodingVariant(valuesEncoding, 'Generic General child');
    if (inner.number !== 1) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Generic General must wrap plain Flat encoding');
    }
    parseFlatWidth(inner.value, widthBits);
    if (count === 0n) {
      throw new LanceError('CORRUPT_FILE', 'An empty generic unsigned block must use Constant encoding');
    }
    const itemCount = safeCount(count, 'Generic General block');
    const expectedLength = count * BigInt(widthBits / 8);
    if (expectedLength > BigInt(Number.MAX_SAFE_INTEGER)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Generic General block is too large for this runtime');
    }
    const payload = buffers[0];
    if (payload === undefined) {
      throw new LanceError('CORRUPT_FILE', 'Generic General block has no payload buffer');
    }
    const scheme = parseLanceBufferCompression(compression, 'Generic General block');
    const decoded = await reader.decompressBuffer(scheme, payload, Number(expectedLength));
    const widthBytes = widthBits / 8;
    const values: bigint[] = [];
    for (let index = 0; index < itemCount; index += 1) {
      values.push(littleEndian(decoded, index * widthBytes, widthBits));
    }
    return { values, buffersConsumed: 1 };
  }
  if (variant.number === 8) {
    return decodeRunLengthEncoded(reader, variant.value, count, widthBits, buffers);
  }
  if (variant.number === 7) {
    return decodeDictionary(reader, variant.value, count, widthBits, buffers);
  }
  throw new LanceError('UNSUPPORTED_FEATURE', `Generic unsigned block codec ${variant.number} is not supported`);
}
