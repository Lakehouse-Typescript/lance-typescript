import { LanceError } from '../errors.js';

const MAX_VERSION = 0xffff_ffff_ffff_ffffn;

export interface LanceManifestPath {
  readonly path: string;
  readonly version: bigint;
  readonly naming: 'direct' | 'inverted';
}

export function formatLanceManifestPath(
  version: bigint,
  naming: 'direct' | 'inverted' = 'inverted',
): string {
  if (version < 1n || version > MAX_VERSION) {
    throw new LanceError('INVALID_ARGUMENT', 'Manifest version must fit in uint64 and be positive');
  }
  const encoded = naming === 'inverted' ? MAX_VERSION - version : version;
  const name = naming === 'inverted'
    ? encoded.toString().padStart(20, '0')
    : encoded.toString();
  return `_versions/${name}.manifest`;
}

export function parseLanceManifestPath(path: string): LanceManifestPath | undefined {
  const name = path.slice(path.lastIndexOf('/') + 1);
  const match = /^(\d+)\.manifest$/u.exec(name);
  if (match?.[1] === undefined) return undefined;
  const digits = match[1];
  const encoded = BigInt(digits);
  if (encoded > MAX_VERSION) return undefined;
  const naming = digits.length === 20 ? 'inverted' : 'direct';
  const version = naming === 'inverted' ? MAX_VERSION - encoded : encoded;
  if (version < 1n) return undefined;
  return { path, version, naming };
}

export function parseLanceExternalManifestPath(path: string): LanceManifestPath | undefined {
  const committed = parseLanceManifestPath(path);
  if (committed !== undefined) return committed;
  const name = path.slice(path.lastIndexOf('/') + 1);
  const match = /^(\d+)\.manifest-[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}$/iu.exec(name);
  const digits = match?.[1];
  if (digits === undefined) return undefined;
  const encoded = BigInt(digits);
  if (encoded > MAX_VERSION) return undefined;
  const naming = digits.length === 20 ? 'inverted' : 'direct';
  const version = naming === 'inverted' ? MAX_VERSION - encoded : encoded;
  if (version < 1n) return undefined;
  return { path, version, naming };
}

export function findLatestLanceManifest(
  paths: readonly string[],
): LanceManifestPath | undefined {
  let latest: LanceManifestPath | undefined;
  for (const path of paths) {
    const entry = parseLanceManifestPath(path);
    if (entry !== undefined && (latest === undefined || entry.version > latest.version)) {
      latest = entry;
    }
  }
  return latest;
}
