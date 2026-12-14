import { LanceError } from '../errors.js';
import { asRandomAccessFile, readExact, type LanceFileInput } from '../io/random-access-file.js';
import { parseLanceManifest, type LanceManifest } from './manifest.js';

export const LANCE_MANIFEST_FOOTER_SIZE = 16;
export const DEFAULT_MAX_MANIFEST_BYTES = 512 * 1024 * 1024;

export interface LanceManifestFileFooter {
  readonly manifestPosition: bigint;
  readonly majorVersion: number;
  readonly minorVersion: number;
}

export interface ReadLanceManifestOptions {
  readonly signal?: AbortSignal;
  readonly maxManifestBytes?: number;
}

export function parseLanceManifestFileFooter(
  bytes: Uint8Array,
  fileSize: bigint,
): LanceManifestFileFooter {
  if (bytes.byteLength !== LANCE_MANIFEST_FOOTER_SIZE || fileSize < 20n) {
    throw new LanceError('CORRUPT_FILE', 'Lance manifest footer must contain 16 bytes');
  }
  if (String.fromCharCode(...bytes.subarray(12, 16)) !== 'LANC') {
    throw new LanceError('CORRUPT_FILE', 'Lance manifest footer magic is missing');
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const manifestPosition = view.getBigUint64(0, true);
  if (manifestPosition + 4n > fileSize - 16n) {
    throw new LanceError('CORRUPT_FILE', 'Lance manifest offset is outside the file');
  }
  return {
    manifestPosition,
    majorVersion: view.getUint16(8, true),
    minorVersion: view.getUint16(10, true),
  };
}

export async function readLanceManifestFile(
  input: LanceFileInput,
  options: ReadLanceManifestOptions = {},
): Promise<{ readonly footer: LanceManifestFileFooter; readonly manifest: LanceManifest }> {
  const file = asRandomAccessFile(input);
  if (file.size < BigInt(LANCE_MANIFEST_FOOTER_SIZE + 4)) {
    throw new LanceError('CORRUPT_FILE', 'Lance manifest file is too short');
  }
  const footerBytes = await readExact(
    file,
    file.size - BigInt(LANCE_MANIFEST_FOOTER_SIZE),
    LANCE_MANIFEST_FOOTER_SIZE,
    options.signal,
  );
  const footer = parseLanceManifestFileFooter(footerBytes, file.size);
  const sizePrefix = await readExact(file, footer.manifestPosition, 4, options.signal);
  const encodedLength = new DataView(
    sizePrefix.buffer,
    sizePrefix.byteOffset,
    sizePrefix.byteLength,
  ).getUint32(0, true);
  const expectedLength = file.size - BigInt(LANCE_MANIFEST_FOOTER_SIZE + 4) - footer.manifestPosition;
  if (BigInt(encodedLength) !== expectedLength) {
    throw new LanceError('CORRUPT_FILE', 'Lance manifest protobuf length does not match its footer');
  }
  const maximum = options.maxManifestBytes ?? DEFAULT_MAX_MANIFEST_BYTES;
  if (!Number.isSafeInteger(maximum) || maximum < 0 || encodedLength > maximum) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Lance manifest exceeds the configured read limit');
  }
  const bytes = await readExact(file, footer.manifestPosition + 4n, encodedLength, options.signal);
  return { footer, manifest: parseLanceManifest(bytes) };
}
