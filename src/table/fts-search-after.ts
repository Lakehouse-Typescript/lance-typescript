import { LanceError } from '../errors.js';

const CURSOR_PREFIX = 'lfts1.';
const MAX_CURSOR_LENGTH = 4096;
const MAX_ROW_ADDRESS = 0xffff_ffff_ffff_ffffn;

export interface LanceFtsSearchCursor {
  readonly score: number;
  readonly rowAddress: bigint;
}

interface EncodedCursor {
  readonly v: 1;
  readonly f: string;
  readonly s: number;
  readonly r: string;
}

export interface LanceFtsSearchFingerprintInput {
  readonly manifestPath: string;
  readonly datasetVersion: bigint;
  readonly fieldId: number;
  readonly query: unknown;
  readonly fieldIds: readonly number[];
  readonly filter?: unknown;
}

function encodeBase64Url(bytes: Uint8Array): string {
  let binary = '';
  for (const byte of bytes) binary += String.fromCharCode(byte);
  return btoa(binary).replaceAll('+', '-').replaceAll('/', '_').replace(/=+$/u, '');
}

function decodeBase64Url(value: string): Uint8Array {
  const base64 = value.replaceAll('-', '+').replaceAll('_', '/') + '='.repeat((4 - value.length % 4) % 4);
  const binary = atob(base64);
  const bytes = new Uint8Array(binary.length);
  for (let index = 0; index < binary.length; index += 1) bytes[index] = binary.charCodeAt(index);
  return bytes;
}

function invalidCursor(): never {
  throw new LanceError('INVALID_ARGUMENT', 'FTS search cursor is invalid or does not match this dataset and query');
}

// Each conversion writes and reads synchronously, including in the ranking comparator.
const scoreView = new DataView(new ArrayBuffer(4));

function float32Bits(value: number): number {
  scoreView.setFloat32(0, value === 0 ? 0 : Math.fround(value), true);
  return scoreView.getUint32(0, true);
}

function float32FromBits(value: number): number {
  scoreView.setUint32(0, value, true);
  return scoreView.getFloat32(0, true);
}

function orderedFloat32Key(value: number): number {
  const bits = float32Bits(value);
  return (bits & 0x8000_0000) !== 0 ? (~bits >>> 0) : ((bits ^ 0x8000_0000) >>> 0);
}

export function compareLanceFtsSearchOrder(
  leftScore: number,
  leftRowAddress: bigint,
  rightScore: number,
  rightRowAddress: bigint,
): number {
  const leftKey = orderedFloat32Key(leftScore);
  const rightKey = orderedFloat32Key(rightScore);
  if (leftKey !== rightKey) return leftKey > rightKey ? -1 : 1;
  return leftRowAddress < rightRowAddress ? -1 : leftRowAddress > rightRowAddress ? 1 : 0;
}

export async function fingerprintLanceFtsSearch(input: LanceFtsSearchFingerprintInput): Promise<string> {
  let value: string;
  try {
    value = JSON.stringify({
      manifestPath: input.manifestPath,
      datasetVersion: input.datasetVersion.toString(),
      fieldId: input.fieldId,
      query: input.query,
      fieldIds: input.fieldIds,
      filter: input.filter,
    }, (_key, item: unknown) => {
      if (typeof item === 'bigint') return { bigint: item.toString() };
      if (typeof item === 'number' && !Number.isFinite(item)) return { number: String(item) };
      if (item instanceof Uint8Array) return { bytes: [...item] };
      return item;
    });
  } catch (error) {
    throw new LanceError('INVALID_ARGUMENT', 'FTS search filter cannot be serialized', { cause: error });
  }
  const cryptoApi = globalThis.crypto;
  if (cryptoApi?.subtle === undefined) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'FTS search cursors require Web Crypto SHA-256 support');
  }
  const digest = new Uint8Array(await cryptoApi.subtle.digest('SHA-256', new TextEncoder().encode(value)));
  return [...digest].map((byte) => byte.toString(16).padStart(2, '0')).join('');
}

export function decodeLanceFtsSearchAfter(
  token: string | undefined,
  fingerprint: string,
): LanceFtsSearchCursor | undefined {
  if (token === undefined) return undefined;
  if (typeof token !== 'string' || token.length > MAX_CURSOR_LENGTH || !token.startsWith(CURSOR_PREFIX)) {
    return invalidCursor();
  }
  const encoded = token.slice(CURSOR_PREFIX.length);
  if (!/^[A-Za-z0-9_-]+$/.test(encoded) || encoded.length % 4 === 1) return invalidCursor();
  let bytes: Uint8Array;
  try {
    bytes = decodeBase64Url(encoded);
    if (encodeBase64Url(bytes) !== encoded) return invalidCursor();
  } catch {
    return invalidCursor();
  }

  let value: unknown;
  try {
    value = JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(bytes));
  } catch {
    return invalidCursor();
  }
  if (value === null || typeof value !== 'object' || Array.isArray(value)) return invalidCursor();
  const cursor = value as Record<string, unknown>;
  if (Object.keys(cursor).length !== 4 || cursor.v !== 1 || cursor.f !== fingerprint ||
      typeof cursor.s !== 'number' || !Number.isInteger(cursor.s) || cursor.s < 0 || cursor.s > 0xffff_ffff ||
      cursor.s === 0x8000_0000 || typeof cursor.r !== 'string' || !/^(0|[1-9][0-9]*)$/.test(cursor.r)) {
    return invalidCursor();
  }
  let rowAddress: bigint;
  try {
    rowAddress = BigInt(cursor.r);
  } catch {
    return invalidCursor();
  }
  if (rowAddress > MAX_ROW_ADDRESS) return invalidCursor();
  return { score: float32FromBits(cursor.s), rowAddress };
}

export function encodeLanceFtsSearchAfter(
  cursor: LanceFtsSearchCursor,
  fingerprint: string,
): string {
  if (cursor.rowAddress < 0n || cursor.rowAddress > MAX_ROW_ADDRESS) {
    throw new LanceError('CORRUPT_FILE', 'FTS result row address is outside the Lance row-address range');
  }
  const value: EncodedCursor = {
    v: 1,
    f: fingerprint,
    s: float32Bits(cursor.score),
    r: cursor.rowAddress.toString(),
  };
  const token = `${CURSOR_PREFIX}${encodeBase64Url(new TextEncoder().encode(JSON.stringify(value)))}`;
  if (token.length > MAX_CURSOR_LENGTH) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'FTS search cursor exceeds the maximum token length');
  }
  return token;
}
