import { LanceError } from '../../../errors.js';
import { concatBytes, encodeProtoBytes, encodeProtoUint } from '../../../protobuf/writer.js';
import { MAX_PLANAR_SPARSE_DOMAIN_SIZE } from '../page-layout.js';

export function assertPlanarSparseWriterDomain(size: number, label: string): void {
  if (!Number.isSafeInteger(size) || size < 0 || size > MAX_PLANAR_SPARSE_DOMAIN_SIZE) {
    throw new LanceError('UNSUPPORTED_FEATURE', `Sparse ${label} domain is too large for this runtime`);
  }
}

export function encodePlanarSparseSequence(values: readonly number[]): {
  readonly encoding: Uint8Array;
  readonly buffer?: Uint8Array;
} {
  if (values.length === 0) {
    return { encoding: encodeProtoBytes(3, new Uint8Array(0)) };
  }
  const byteLength = values.length * 8;
  if (!Number.isSafeInteger(byteLength) || byteLength > 0xffff_ffff) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Sparse structural sequence exceeds the in-memory writer limit');
  }
  const buffer = new Uint8Array(byteLength);
  const view = new DataView(buffer.buffer);
  for (let index = 0; index < values.length; index += 1) {
    view.setBigUint64(index * 8, BigInt(values[index]!), true);
  }
  return {
    encoding: encodeProtoBytes(1, encodeProtoUint(1, 64n)),
    buffer,
  };
}

export function encodePlanarSparseValiditySet(
  valid: readonly boolean[],
  includeAllValid = false,
): {
  readonly payload: Uint8Array;
  readonly buffer?: Uint8Array;
} | undefined {
  const nullPositions: number[] = [];
  const validPositions: number[] = [];
  for (let index = 0; index < valid.length; index += 1) {
    (valid[index] ? validPositions : nullPositions).push(index);
  }
  if (nullPositions.length === 0 && validPositions.length === valid.length && !includeAllValid) return undefined;
  const useNullPositions = nullPositions.length <= validPositions.length;
  const positions = useNullPositions ? nullPositions : validPositions;
  const sequence = encodePlanarSparseSequence(positions);
  return {
    payload: concatBytes([
      encodeProtoUint(1, useNullPositions ? 1n : 2n),
      encodeProtoBytes(2, sequence.encoding),
      encodeProtoUint(3, BigInt(positions.length)),
    ]),
    ...(sequence.buffer === undefined ? {} : { buffer: sequence.buffer }),
  };
}
