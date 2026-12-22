import { normalizeLanceVector } from './vector-math.js';

export interface PqDistanceLookup {
  readonly distances: Float64Array;
  readonly numCentroids: number;
  readonly numSubVectors: number;
  readonly numBits: 4 | 8;
  readonly scale: number;
  readonly errorFactor: number;
}

export function createPqDistanceLookup(
  query: readonly number[],
  centroid: readonly number[],
  metric: 'l2' | 'cosine',
  codebook: readonly number[],
  numBits: 4 | 8,
  numSubVectors: number,
): PqDistanceLookup {
  const numCentroids = 2 ** numBits;
  const subDimension = query.length / numSubVectors;
  const queryVector = metric === 'cosine' ? normalizeLanceVector(query) : query;
  const distances = new Float64Array(numSubVectors * numCentroids);
  for (let subVector = 0; subVector < numSubVectors; subVector += 1) {
    const start = subVector * subDimension;
    for (let code = 0; code < numCentroids; code += 1) {
      let distance = 0;
      const codebookStart = (subVector * numCentroids + code) * subDimension;
      for (let coordinate = 0; coordinate < subDimension; coordinate += 1) {
        const value = queryVector[start + coordinate]! - centroid[start + coordinate]!;
        const delta = value - codebook[codebookStart + coordinate]!;
        distance += delta * delta;
      }
      distances[subVector * numCentroids + code] = distance;
    }
  }
  return {
    distances, numCentroids, numSubVectors, numBits,
    scale: metric === 'cosine' ? 0.5 : 1,
    errorFactor: query.length * Number.EPSILON * 8 + 2 ** -22,
  };
}

export function canSkipPqDistance(
  lookup: PqDistanceLookup,
  bytes: readonly number[],
  offset: number,
  stride: number,
  worstDistance: number | undefined,
): boolean {
  if (worstDistance === undefined || !Number.isFinite(worstDistance) || worstDistance < 0) {
    return false;
  }
  let distance = 0;
  for (let subVector = 0; subVector < lookup.numSubVectors; subVector += 1) {
    const byteIndex = lookup.numBits === 8 ? subVector : Math.floor(subVector / 2);
    const byte = bytes[offset + byteIndex * stride]!;
    const code = lookup.numBits === 8 ? byte :
      (subVector % 2 === 0 ? byte & 15 : byte >>> 4);
    distance += lookup.distances[subVector * lookup.numCentroids + code]!;
  }
  // Only discard clearly worse candidates. Recompute the exact distance for
  // candidates near the cutoff to preserve float rounding and row-address ties.
  return Number.isFinite(distance) &&
    distance * lookup.scale > worstDistance * (1 + lookup.errorFactor) + 2 ** -148;
}
