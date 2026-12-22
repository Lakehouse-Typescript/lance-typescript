import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Field, FixedSizeList, Float32, Int32, tableFromArrays, vectorFromArray } from 'apache-arrow';
import { createLanceDataset, createLanceIvfPqIndex } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

test('refines quantized candidates with the original vectors', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-refine-'));
  try {
    const vectors = Array.from({ length: 32 }, (_, i) => [
      Math.fround(Math.sin(i * 0.7)), Math.fround(Math.cos(i * 0.4)),
      Math.fround(Math.sin(i * 0.3)), Math.fround(Math.cos(i * 0.9)),
    ]);
    const table = tableFromArrays({
      id: vectorFromArray(vectors.map((_, i) => i), new Int32()),
      embedding: vectorFromArray(vectors, new FixedSizeList(4, new Field('item', new Float32(), true))),
    });
    const storage = new NodeLanceStorage(directory);
    const initial = await createLanceDataset(storage, table);
    const field = initial.schema.find((item) => item.name === 'embedding').id;
    const id = initial.schema.find((item) => item.name === 'id').id;
    const options = { k: 3, nprobes: 2, fieldIds: [id] };
    const exact = await initial.searchVector(field, vectors[7], options);
    const indexed = await createLanceIvfPqIndex(storage, field, {
      numPartitions: 2, numBits: 4, numSubVectors: 2, maxIterations: 4, sampleRate: 2,
    });
    const refined = await indexed.searchVector(field, vectors[7], { ...options, refineFactor: 11 });
    assert.deepEqual(Array.from(refined.getChild('id')), Array.from(exact.getChild('id')));
    assert.deepEqual(Array.from(refined.getChild('_distance')), Array.from(exact.getChild('_distance')));
    const single = await indexed.searchVector(field, vectors[7], { ...options, refineFactor: 1 });
    for (let i = 0; i < single.numRows; i += 1) {
      const row = single.getChild('id').get(i);
      const distance = Math.fround(vectors[row].reduce((sum, x, d) => sum + (x - vectors[7][d]) ** 2, 0));
      assert.equal(single.getChild('_distance').get(i), distance);
    }
    const batch = await indexed.searchVectorBatch(field, [vectors[7]], { ...options, refineFactor: 11 });
    assert.deepEqual(Array.from(batch.getChild('id')), Array.from(exact.getChild('id')));
    for (const refineFactor of [0, -1, 0.5, 1_000_000]) {
      await assert.rejects(() => indexed.searchVector(field, vectors[7], { ...options, refineFactor }), {
        lanceCode: 'INVALID_ARGUMENT',
      });
    }
    await assert.rejects(() => indexed.searchVector(field, vectors[7], { ...options, refineFactor: 3, ef: 8 }), {
      lanceCode: 'INVALID_ARGUMENT',
    });
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});
