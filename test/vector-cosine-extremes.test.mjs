import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Field, FixedSizeList, Float64, Int32, Schema, Table, vectorFromArray } from 'apache-arrow';
import {
  createLanceDataset, createLanceIvfFlatIndex, createLanceIvfHnswFlatIndex, createLanceIvfHnswPqIndex,
  createLanceIvfHnswSqIndex, createLanceIvfPqIndex, createLanceIvfRqIndex, createLanceIvfSqIndex,
} from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';
import { lanceVectorDistance } from '../dist/table/vector-index-search.js';

test('computes cosine distances across the finite Float64 range', () => {
  for (const scale of [Number.MIN_VALUE, 1e-200, 1, 1e200, 1e308]) {
    const close = (value, expected) => assert.ok(Math.abs(value - expected) < 1e-6, `${scale}: ${value}`);
    close(lanceVectorDistance([scale, scale], [scale, scale], 'cosine'), 0);
    close(lanceVectorDistance([scale, scale], [-scale, -scale], 'cosine'), 2);
    close(lanceVectorDistance([scale, scale], [scale, -scale], 'cosine'), 1);
    assert.ok(Number.isNaN(lanceVectorDistance([scale, 0], [0, 0], 'cosine')));
  }
  assert.equal(lanceVectorDistance([1e308, 0], [1e-300, 0], 'cosine'), 0);
});

const hnsw = { maxConnections: 4, constructionEf: 12, maxLevel: 3 };
for (const [name, createIndex, settings] of [
  ['flat', createLanceIvfFlatIndex, {}],
  ['hnsw-flat', createLanceIvfHnswFlatIndex, { hnsw }],
  ['sq', createLanceIvfSqIndex, {}],
  ['hnsw-sq', createLanceIvfHnswSqIndex, { hnsw }],
  ['pq', createLanceIvfPqIndex, { numBits: 4, numSubVectors: 2 }],
  ['hnsw-pq', createLanceIvfHnswPqIndex, { hnsw, numBits: 4, numSubVectors: 2 }],
  ['rq', createLanceIvfRqIndex, { numBits: 3, rotationType: 'matrix' }],
]) {
  test(`searches extreme finite Float64 vectors with ${name} cosine indexes`, async () => {
    const directory = await mkdtemp(join(tmpdir(), 'lance-extreme-cosine-'));
    try {
      const storage = new NodeLanceStorage(directory);
      const directions = [[1, 0], [0, 1], [-1, 0], [0, -1]];
      const values = [1e308, 1e-300, 1e200, 1e-200].flatMap((scale) =>
        directions.map((direction) => direction.map((value) => value * scale)));
      values.push([0, 0]);
      const type = new FixedSizeList(2, new Field('item', new Float64(), true));
      const table = new Table(new Schema([new Field('id', new Int32(), false), new Field('vector', type, true)]), {
        id: vectorFromArray(values.map((_, index) => index), new Int32()), vector: vectorFromArray(values, type),
      });
      const exact = await createLanceDataset(storage, table);
      const indexed = await createIndex(storage, 1, {
        metric: 'cosine', numPartitions: 1, maxIterations: 3, sampleRate: 32, ...settings,
      });
      const read = (batch) => Array.from(batch, (row) => [row.toJSON().id, row.toJSON()._distance]);
      const options = { metric: 'cosine', k: values.length, ef: values.length, nprobes: 1, fieldIds: [0] };
      for (const query of [[1e308, 0], [1e-300, 0]]) {
        const expected = read(await exact.searchVector(1, query, options));
        assert.deepEqual(expected.map(([id]) => id), [0, 4, 8, 12, 1, 3, 5, 7, 9, 11, 13, 15, 2, 6, 10, 14, 16]);
        assert.deepEqual(read(await indexed.searchVector(1, query, options)), expected);
      }
    } finally { await rm(directory, { recursive: true, force: true }); }
  });
}
