import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Field, FixedSizeBinary, FixedSizeList, Float16, Float32, Float64, Int32, Schema, Table, vectorFromArray } from 'apache-arrow';
import { createLanceDataset, createLanceIvfFlatIndex, createLanceIvfPqIndex, createLanceIvfRqIndex } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

async function withStorage(run) {
  const directory = await mkdtemp(join(tmpdir(), 'lance-vector-formats-'));
  try { await run(new NodeLanceStorage(join(directory, 'table'))); }
  finally { await rm(directory, { recursive: true, force: true }); }
}

function checkResults(result, count) {
  const ids = Array.from(result.getChild('id'));
  const distances = Array.from(result.getChild('_distance'));
  assert.equal(ids.length, count);
  assert.equal(new Set(ids).size, count);
  assert.ok(distances.every(Number.isFinite));
  assert.deepEqual(distances, [...distances].sort((a, b) => a - b));
}

test('searches RQ codes at every bit width across block boundaries and metrics', async () => {
  for (let bits = 1; bits <= 9; bits++) {
    await withStorage(async (storage) => {
      const dimension = [1, 5, 64, 65, 127][(bits - 1) % 5];
      const metric = ['l2', 'cosine', 'dot'][(bits - 1) % 3];
      const vectors = Array.from({ length: 20 }, (_, row) => Array.from({ length: dimension }, (_, col) =>
        Math.fround(1 + Math.sin(row * 0.6 + col * 0.3) + row / 30)));
      const vectorType = new FixedSizeList(dimension, new Field('item', new Float32(), true));
      const input = new Table(new Schema([new Field('id', new Int32(), false), new Field('vector', vectorType, true)]), {
        id: vectorFromArray(vectors.map((_, i) => i), new Int32()), vector: vectorFromArray(vectors, vectorType),
      });
      const initial = await createLanceDataset(storage, input);
      const vector = initial.schema.find((field) => field.name === 'vector').id;
      const id = initial.schema.find((field) => field.name === 'id').id;
      const indexed = await createLanceIvfRqIndex(storage, vector, {
        numBits: bits, metric, numPartitions: 2, maxIterations: 3, sampleRate: 2,
      });
      const options = { k: 3, nprobes: 2, fieldIds: [id], metric };
      checkResults(await indexed.searchVector(vector, vectors[8], options), 3);
      const batch = await indexed.searchVectorBatch(vector, [vectors[8], vectors[12]], options);
      assert.deepEqual(Array.from(batch.getChild('query_index')), [0, 0, 0, 1, 1, 1]);
    });
  }
});

test('searches and trains indexes for half, bfloat16, and double vectors', async () => {
  const float32 = new Float32Array(1);
  const bits32 = new Uint32Array(float32.buffer);
  const bfloat = (value) => {
    float32[0] = value;
    const high = bits32[0] >>> 16;
    return Uint8Array.of(high & 255, high >>> 8);
  };
  const cases = [
    [new Float16(), undefined, (value) => value],
    [new FixedSizeBinary(2), new Map([['ARROW:extension:name', 'lance.bfloat16']]), bfloat],
    [new Float64(), undefined, (value) => value],
  ];
  for (const [scalar, metadata, encode] of cases) {
    for (const [createIndex, options] of [
      [createLanceIvfFlatIndex, {}],
      [createLanceIvfPqIndex, { numBits: 4, numSubVectors: 2 }],
      [createLanceIvfRqIndex, { numBits: 3, rotationType: 'matrix' }],
    ]) {
      await withStorage(async (storage) => {
        const vectors = Array.from({ length: 20 }, (_, row) => Array.from({ length: 4 }, (_, col) =>
          (1 + ((row * (col + 3)) % 17)) / 4));
        const type = new FixedSizeList(4, new Field('item', scalar, true, metadata));
        const input = new Table(new Schema([new Field('id', new Int32(), false), new Field('vector', type, true)]), {
          id: vectorFromArray(vectors.map((_, i) => i), new Int32()),
          vector: vectorFromArray(vectors.map((row) => row.map(encode)), type),
        });
        const initial = await createLanceDataset(storage, input);
        const vector = initial.schema.find((field) => field.name === 'vector').id;
        const id = initial.schema.find((field) => field.name === 'id').id;
        const search = { k: 3, nprobes: 2, fieldIds: [id] };
        const exact = await initial.searchVector(vector, vectors[7], search);
        assert.equal(exact.getChild('id').get(0), 7);
        const indexed = await createIndex(storage, vector, { numPartitions: 2, maxIterations: 3, sampleRate: 2, ...options });
        const result = await indexed.searchVector(vector, vectors[7], search);
        checkResults(result, 3);
        if (createIndex === createLanceIvfFlatIndex) assert.equal(result.getChild('id').get(0), 7);
      });
    }
  }
});
