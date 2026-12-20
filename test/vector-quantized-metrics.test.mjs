import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Field, FixedSizeList, Float32, Int32, Schema, Table, vectorFromArray } from 'apache-arrow';
import {
  createLanceDataset,
  createLanceIvfFlatIndex,
  createLanceIvfHnswFlatIndex,
  createLanceIvfHnswPqIndex,
  createLanceIvfHnswSqIndex,
  createLanceIvfPqIndex,
  createLanceIvfRqIndex,
  createLanceIvfSqIndex,
} from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

const vectors = Array.from({ length: 32 }, (_, row) => row === 0 ? [0, 0, 0, 0]
  : Array.from({ length: 4 }, (_, column) => Math.fround(Math.sin(row * 0.7 + column * 1.1))));
const vectorType = new FixedSizeList(4, new Field('item', new Float32(), true));
const table = new Table(new Schema([new Field('id', new Int32(), false), new Field('vector', vectorType, true)]), {
  id: vectorFromArray(vectors.map((_, index) => index), new Int32()),
  vector: vectorFromArray(vectors, vectorType),
});
const hnsw = { maxConnections: 4, constructionEf: 12, maxLevel: 3 };
const variants = [
  ['flat', createLanceIvfFlatIndex, {}],
  ['hnsw-flat', createLanceIvfHnswFlatIndex, { hnsw }],
  ['sq', createLanceIvfSqIndex, {}],
  ['hnsw-sq', createLanceIvfHnswSqIndex, { hnsw }],
  ['pq', createLanceIvfPqIndex, { numBits: 4, numSubVectors: 2 }],
  ['hnsw-pq', createLanceIvfHnswPqIndex, { hnsw, numBits: 4, numSubVectors: 2 }],
  ['rq', createLanceIvfRqIndex, { numBits: 3, rotationType: 'fast' }],
];

for (const [name, createIndex, indexOptions] of variants) {
  test(`preserves undefined cosine distances with ${name} indexes`, async () => {
    const directory = await mkdtemp(join(tmpdir(), 'lance-zero-cosine-'));
    try {
      const storage = new NodeLanceStorage(directory);
      const exact = await createLanceDataset(storage, table);
      const indexed = await createIndex(storage, 1, {
        metric: 'cosine', numPartitions: 1, maxIterations: 3, sampleRate: 2, ...indexOptions,
      });
      const options = { k: vectors.length, nprobes: 1, ef: vectors.length, fieldIds: [0], metric: 'cosine' };
      const rows = (batch) => Array.from(batch, (row) => [row.toJSON().id, row.toJSON()._distance]);
      for (const query of [[0, 0, 0, 0], [1, 0, 0, 0]]) {
        const expected = rows(await exact.searchVector(1, query, options));
        assert.deepEqual(rows(await indexed.searchVector(1, query, options)), expected, `${name}: ${query}`);
        const { metric: _metric, ...inferred } = options;
        assert.deepEqual(rows(await indexed.searchVector(1, query, inferred)), expected, `${name}: inferred metric`);
      }
    } finally { await rm(directory, { recursive: true, force: true }); }
  });
}

for (const [name, createIndex, indexOptions] of variants.filter(([name]) => ['sq', 'hnsw-sq', 'pq', 'hnsw-pq', 'rq'].includes(name))) {
  test(`keeps ordinary ${name} cosine searches indexed`, async () => {
    const directory = await mkdtemp(join(tmpdir(), 'lance-index-cosine-'));
    try {
      const storage = new NodeLanceStorage(directory);
      const nonzeroTable = table.slice(1);
      await createLanceDataset(storage, nonzeroTable);
      const indexed = await createIndex(storage, 1, {
        metric: 'cosine', numPartitions: 1, maxIterations: 3, sampleRate: 2, ...indexOptions,
      });
      const selections = [];
      const take = indexed.take.bind(indexed);
      indexed.take = async (indices, ...args) => {
        selections.push(indices.length);
        return take(indices, ...args);
      };
      const result = await indexed.searchVector(1, vectors[7], { k: 3, nprobes: 1, fieldIds: [0] });
      const distances = Array.from(result.getChild('_distance'));
      assert.equal(distances.length, 3);
      assert.ok(distances.every(Number.isFinite));
      assert.deepEqual(distances, [...distances].sort((a, b) => a - b));
      assert.ok(selections.length > 0 && selections.every((count) => count <= 3));
    } finally { await rm(directory, { recursive: true, force: true }); }
  });
}

for (const [name, createIndex, indexOptions] of variants.filter(([name]) => ['sq', 'hnsw-sq'].includes(name))) {
  test(`scores ${name} dot products within scalar quantization error`, async () => {
    const directory = await mkdtemp(join(tmpdir(), 'lance-sq-dot-'));
    try {
      const storage = new NodeLanceStorage(directory);
      await createLanceDataset(storage, table);
      const indexed = await createIndex(storage, 1, {
        metric: 'dot', numPartitions: 1, maxIterations: 3, sampleRate: 2, ...indexOptions,
      });
      const query = [0.5, -0.25, 1, 2];
      const result = await indexed.searchVector(1, query, { k: 8, nprobes: 1, ef: 32, fieldIds: [0] });
      const ids = Array.from(result.getChild('id'));
      const distances = Array.from(result.getChild('_distance'));
      const values = vectors.flat();
      const maxError = (Math.max(...values) - Math.min(...values)) / 255 * 3.75 + 1e-5;
      assert.equal(ids.length, 8);
      assert.deepEqual(distances, [...distances].sort((a, b) => a - b));
      for (const [index, id] of ids.entries()) {
        const exact = 1 - vectors[id].reduce((sum, value, dimension) => sum + value * query[dimension], 0);
        assert.ok(Math.abs(distances[index] - exact) <= maxError, `${id}: ${distances[index]} vs ${exact}`);
      }
    } finally { await rm(directory, { recursive: true, force: true }); }
  });
}
