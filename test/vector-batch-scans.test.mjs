import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Field, FixedSizeList, Float32, Int32, Schema, Table, vectorFromArray } from 'apache-arrow';
import { appendLanceDataset, createLanceDataset, createLanceIvfSqIndex, deleteLanceRows } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

const vectorType = new FixedSizeList(2, new Field('item', new Float32(), false));
const schema = new Schema([new Field('id', new Int32(), false), new Field('vector', vectorType, false)]);
const vector = (id) => [Math.fround(1 + id / 1000), Math.fround((id % 13) / 100)];

function table(ids) {
  return new Table(schema, {
    id: vectorFromArray(ids, new Int32()),
    vector: vectorFromArray(ids.map(vector), vectorType),
  });
}

test('searches and rechecks cosine vectors across multiple fallback batches', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-vector-batches-'));
  try {
    const storage = new NodeLanceStorage(directory);
    const ids = Array.from({ length: 532 }, (_, id) => id);
    await createLanceDataset(storage, table(ids.slice(0, 12)));
    await createLanceIvfSqIndex(storage, 1, { metric: 'cosine', numPartitions: 1, maxIterations: 3 });
    await appendLanceDataset(storage, table(ids.slice(12)));
    const dataset = await deleteLanceRows(storage, [
      { fragmentId: 0n, rowOffsets: [2] }, { fragmentId: 1n, rowOffsets: [3] },
    ]);
    const result = await dataset.searchVector(1, [1, 0], {
      k: 530, nprobes: 1, metric: 'cosine', fieldIds: [0],
    });
    const selected = Array.from(result.getChild('id'));
    const distances = Array.from(result.getChild('_distance'));
    assert.deepEqual([...selected].sort((a, b) => a - b), ids.filter((id) => id !== 2 && id !== 15));
    assert.ok(distances.every(Number.isFinite));
    assert.deepEqual(distances, [...distances].sort((a, b) => a - b));
    for (const [index, id] of selected.entries()) {
      const [x, y] = vector(id);
      const exact = 1 - x / Math.hypot(x, y);
      assert.ok(Math.abs(distances[index] - exact) < (id < 12 ? 0.001 : 1e-6));
    }
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});
