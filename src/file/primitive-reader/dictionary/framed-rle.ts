import { LanceError } from '../../../errors.js';
import { parseLanceDecimalType } from '../../decimal.js';
import type { LanceFileReader } from '../../reader.js';
import { asBytes, asInteger, readProtoFields } from '../../../protobuf/wire.js';
import type { LanceBufferCompression } from '../../compression.js';
import { primitiveBitWidth } from '../scalar.js';
import type { LancePrimitiveValue } from '../types.js';
import { decodeDictionaryScalar, generalBlockChild, oneCompressiveVariant } from './general.js';
import { decodePlanarChunkedOutOfLineBitpacked } from '../planar/bitpacking.js';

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

export async function decodeFramedRleValues(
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
