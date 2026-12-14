import { LanceError } from '../errors.js';

export const LANCE_FOOTER_SIZE = 40;

export interface LanceFileVersion {
  readonly major: number;
  readonly minor: number;
}

export interface LanceFileFooter {
  readonly columnMetadataStart: bigint;
  readonly columnMetadataOffsetsStart: bigint;
  readonly globalBufferOffsetsStart: bigint;
  readonly numGlobalBuffers: number;
  readonly numColumns: number;
  readonly version: LanceFileVersion;
  readonly footerOffset: bigint;
}

function assertOffset(offset: bigint, fileSize: bigint, label: string): void {
  if (offset < 0n || offset > fileSize) {
    throw new LanceError('CORRUPT_FILE', `${label} is outside the file`);
  }
}

export function parseLanceFileFooter(
  bytes: Uint8Array,
  fileSize: bigint,
): LanceFileFooter {
  if (bytes.byteLength !== LANCE_FOOTER_SIZE || fileSize < BigInt(LANCE_FOOTER_SIZE)) {
    throw new LanceError('CORRUPT_FILE', 'Lance footer must contain 40 bytes');
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const magic = String.fromCharCode(...bytes.subarray(36, 40));
  if (magic !== 'LANC') {
    throw new LanceError('CORRUPT_FILE', 'Lance footer magic is missing');
  }
  const footerOffset = fileSize - BigInt(LANCE_FOOTER_SIZE);
  const major = view.getUint16(32, true);
  const minor = view.getUint16(34, true);
  const footer: LanceFileFooter = {
    columnMetadataStart: view.getBigUint64(0, true),
    columnMetadataOffsetsStart: view.getBigUint64(8, true),
    globalBufferOffsetsStart: view.getBigUint64(16, true),
    numGlobalBuffers: view.getUint32(24, true),
    numColumns: view.getUint32(28, true),
    version: major === 0 && minor === 3 ? { major: 2, minor: 0 } : { major, minor },
    footerOffset,
  };
  assertOffset(footer.columnMetadataStart, footerOffset, 'Column metadata start');
  assertOffset(footer.columnMetadataOffsetsStart, footerOffset, 'Column offset table');
  assertOffset(footer.globalBufferOffsetsStart, footerOffset, 'Global buffer table');
  if (
    footer.columnMetadataStart > footer.columnMetadataOffsetsStart ||
    footer.columnMetadataOffsetsStart > footer.globalBufferOffsetsStart
  ) {
    throw new LanceError('CORRUPT_FILE', 'Lance footer offsets are out of order');
  }
  const columnTableEnd = footer.columnMetadataOffsetsStart + BigInt(footer.numColumns) * 16n;
  const globalTableEnd = footer.globalBufferOffsetsStart + BigInt(footer.numGlobalBuffers) * 16n;
  if (columnTableEnd > footer.globalBufferOffsetsStart || globalTableEnd > footerOffset) {
    throw new LanceError('CORRUPT_FILE', 'Lance footer offset table extends past its section');
  }
  return footer;
}

export function isSupportedStableFileVersion(version: LanceFileVersion): boolean {
  return version.major === 2 && version.minor <= 2;
}
