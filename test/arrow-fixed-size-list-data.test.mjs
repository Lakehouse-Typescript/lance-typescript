import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import * as arrow from 'arrow-typescript';
import { createLanceDataset } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

test('writes an Arrow batch larger than the JavaScript argument limit', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-arrow-large-batch-'));
  try {
    const type = 'int32';
    const data = Int32Array.from({ length: 130_000 }, (_, index) => index);
    const vector = arrow.vectorFromBuffers(type, { length: data.length, data });
    const table = arrow.tableFromArrays({ id: vector }, arrow.schema([arrow.field('id', type, false)]));
    assert.equal(table.batches.length, 1);
    const dataset = await createLanceDataset(new NodeLanceStorage(directory), table);
    assert.equal(await dataset.countRows(), 130_000n);
    const field = dataset.schema.find(({ name }) => name === 'id');
    let index = 0;
    for await (const value of dataset.scanPrimitiveColumn(field.id)) assert.equal(value, index++);
    assert.equal(index, data.length);
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});

test('writes FixedSizeList vectors built from typed array data', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-arrow-fixed-list-'));
  try {
    const scalar = 'float32';
    const type = arrow.fixedSizeList(scalar, 2, false);
    const data = new Float32Array([1, 2, 3, 4, 5, 6]);
    const vector = arrow.vectorFromBuffers(type, { length: 3, children: [arrow.vectorFromBuffers(scalar, { length: data.length, data })] });
    data[2] = 9;
    const table = arrow.tableFromArrays({ vector: vector.slice(1, 3) }, arrow.schema([arrow.field('vector', type, false)]));
    const dataset = await createLanceDataset(new NodeLanceStorage(directory), table);
    const rows = [];
    for await (const batch of dataset.scanBatches([0])) {
      rows.push(...Array.from(batch.getChildAt(0), (value) => Array.from(value)));
    }
    assert.deepEqual(rows, [[9, 4], [5, 6]]);
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});
