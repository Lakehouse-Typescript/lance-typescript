import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Field, FixedSizeList, Float32, tableFromArrays, vectorFromArray } from 'apache-arrow';
import { createLanceDataset, createLanceIvfPqIndex } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';
import { LanceVectorTopK, readLanceIvfFlatCandidates } from '../dist/table/vector-index-search.js';
import { normalizeLanceVector } from '../dist/table/vector-math.js';
import { canSkipPqDistance, createPqDistanceLookup } from '../dist/table/vector-pq-lookup.js';

function exactDistance(query, centroid, metric, codebook, bytes, bits, subVectors) {
  const normalized = metric === 'cosine' ? normalizeLanceVector(query) : query;
  const width = query.length / subVectors;
  const centroids = 2 ** bits;
  let distance = 0;
  for (let sub = 0; sub < subVectors; sub++) {
    const byte = bytes[bits === 8 ? sub : Math.floor(sub / 2)];
    const code = bits === 8 ? byte : sub % 2 === 0 ? byte & 15 : byte >>> 4;
    for (let coordinate = 0; coordinate < width; coordinate++) {
      const index = sub * width + coordinate;
      const delta = normalized[index] - centroid[index] - codebook[(sub * centroids + code) * width + coordinate];
      distance += delta * delta;
    }
  }
  return Math.fround(metric === 'cosine' ? distance / 2 : distance);
}

test('PQ lookup only skips distances above the exact rounded cutoff', () => {
  let seed = 1234567;
  const random = () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 0x1_0000_0000;
  };
  for (const bits of [4, 8]) {
    for (const metric of ['l2', 'cosine']) {
      for (const dimension of [8, 64, 128]) {
        const subVectors = 4;
        const query = Array.from({ length: dimension }, () => random() * 2 - 1);
        const centroid = Array.from({ length: dimension }, () => random() - 0.5);
        const codebook = Array.from({ length: dimension * 2 ** bits }, () => random() - 0.5);
        const lookup = createPqDistanceLookup(query, centroid, metric, codebook, bits, subVectors);
        for (let row = 0; row < 100; row++) {
          const bytes = Array.from({ length: subVectors * bits / 8 }, () => Math.floor(random() * 256));
          const distance = exactDistance(query, centroid, metric, codebook, bytes, bits, subVectors);
          const transposed = bytes.flatMap((byte) => [0, byte, 0]);
          for (const cutoff of [undefined, 0, distance, distance * (1 - 2 ** -24), distance * 0.8]) {
            const skip = canSkipPqDistance(lookup, bytes, 0, 1, cutoff);
            assert.equal(canSkipPqDistance(lookup, transposed, 1, 3, cutoff), skip);
            if (skip) assert.ok(distance > cutoff);
          }
        }
      }
    }
  }
});

test('PQ cutoff search preserves exact candidate distances and ordering', async () => {
  class WithoutCutoff extends LanceVectorTopK {
    distanceLimit() { return undefined; }
  }
  const directory = await mkdtemp(join(tmpdir(), 'lance-pq-cutoff-'));
  try {
    const type = new FixedSizeList(4, new Field('item', new Float32(), false));
    const vectors = Array.from({ length: 1024 }, (_, index) => [
      Math.sin(index * 0.13) + 2, Math.cos(index * 0.37) + 2,
      Math.sin(index * 0.71) + 2, Math.cos(index * 0.23) + 2,
    ]);
    const table = tableFromArrays({ vector: vectorFromArray(vectors, type) });
    for (const metric of ['l2', 'cosine']) {
      const storage = new NodeLanceStorage(join(directory, metric));
      await createLanceDataset(storage, table);
      const dataset = await createLanceIvfPqIndex(storage, 0, {
        metric, numBits: 4, numSubVectors: 2, numPartitions: 2,
        sampleRate: 2, maxIterations: 3,
      });
      for (const query of [vectors[17], vectors[231]]) {
        const read = (topK) => readLanceIvfFlatCandidates(
          storage, dataset.manifest, dataset.indices[0], 0, query, 2, topK,
        );
        const expected = await read(new WithoutCutoff(10));
        const actual = await read(new LanceVectorTopK(10));
        assert.equal(actual?.quantized, true);
        assert.deepEqual(actual?.candidates, expected?.candidates);
      }
    }
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});
