import type { DenseFloatPage } from '../file/primitive-reader.js';

const MIN_NORMAL = Number.MIN_VALUE / Number.EPSILON;

/** The returned vector is borrowed until the next read into scratch. */
export function readFiniteVector(
  page: DenseFloatPage,
  row: number,
  scratch: number[],
): readonly number[] | undefined {
  const start = row * page.dimension;
  for (let i = 0; i < page.dimension; i += 1) {
    const value = page.values[start + i]!;
    if (!Number.isFinite(value)) return undefined;
    scratch[i] = value;
  }
  return scratch;
}

export function normalizeLanceVector(vector: readonly number[]): number[] {
  let squaredLength = 0;
  for (const value of vector) squaredLength += value * value;
  if (squaredLength >= MIN_NORMAL && Number.isFinite(squaredLength)) {
    const scale = 1 / Math.sqrt(squaredLength);
    return vector.map((value) => value * scale);
  }

  let maximum = 0;
  for (const value of vector) maximum = Math.max(maximum, Math.abs(value));
  if (maximum === 0) return [...vector];
  let scaledSquaredLength = 0;
  for (const value of vector) {
    const scaled = value / maximum;
    scaledSquaredLength += scaled * scaled;
  }
  const length = Math.sqrt(scaledSquaredLength);
  return vector.map((value) => (value / maximum) / length);
}

export function lanceCosineDistance(left: readonly number[], right: readonly number[]): number {
  let dot = 0;
  let leftSquared = 0;
  let rightSquared = 0;
  for (let index = 0; index < left.length; index += 1) {
    const a = left[index]!;
    const b = right[index]!;
    dot += a * b;
    leftSquared += a * a;
    rightSquared += b * b;
  }
  // For identical vectors, squaring the rounded length can move the distance
  // to either side of zero. Reuse equal squared lengths directly.
  const denominator = leftSquared === rightSquared
    ? leftSquared
    : Math.sqrt(leftSquared) * Math.sqrt(rightSquared);
  if (leftSquared >= MIN_NORMAL && rightSquared >= MIN_NORMAL &&
      Number.isFinite(dot) && Number.isFinite(denominator) && denominator > 0) {
    return Math.max(0, Math.min(2, 1 - dot / denominator));
  }
  if (left.every((value) => value === 0) || right.every((value) => value === 0)) return Number.NaN;
  if (left.every((value, i) => Number.isFinite(value) && value === right[i])) return 0;
  const normalizedLeft = normalizeLanceVector(left);
  const normalizedRight = normalizeLanceVector(right);
  let similarity = 0;
  for (let index = 0; index < normalizedLeft.length; index += 1) {
    similarity += normalizedLeft[index]! * normalizedRight[index]!;
  }
  return Math.max(0, Math.min(2, 1 - similarity));
}
