import { LanceError } from '../../../errors.js';

export function decodeFullZipOffsets(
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
