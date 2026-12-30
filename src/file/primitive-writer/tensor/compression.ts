import { LanceError } from '../../../errors.js';
import { concatBytes, encodeProtoBytes, encodeProtoUint } from '../../../protobuf/writer.js';
import type { LanceBufferCompression } from '../../compression.js';
import { fullZipRowIndexWidth } from '../full-zip/variable.js';

export function planarGeneralCompressionEncoding(
  scheme: LanceBufferCompression,
  values: Uint8Array,
): Uint8Array {
  const bufferCompression = encodeProtoUint(1, scheme === 'lz4' ? 1n : 2n);
  return encodeProtoBytes(10, concatBytes([
    encodeProtoBytes(1, bufferCompression),
    encodeProtoBytes(3, values),
  ]));
}

export function encodePlanarFullZipTensorOffsets(offsets: readonly number[], dataLength: number): Uint8Array {
  const indexWidth = fullZipRowIndexWidth(dataLength);
  const byteLength = offsets.length * indexWidth;
  if (!Number.isSafeInteger(byteLength) || byteLength > 0xffff_ffff) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'FixedSizeList tensor row index exceeds the writer limit');
  }
  const buffer = new Uint8Array(byteLength);
  const view = new DataView(buffer.buffer);
  for (let index = 0; index < offsets.length; index += 1) {
    const offset = offsets[index]!;
    const byteOffset = index * indexWidth;
    if (indexWidth === 1) view.setUint8(byteOffset, offset);
    else if (indexWidth === 2) view.setUint16(byteOffset, offset, true);
    else if (indexWidth === 4) view.setUint32(byteOffset, offset, true);
    else view.setBigUint64(byteOffset, BigInt(offset), true);
  }
  return buffer;
}
