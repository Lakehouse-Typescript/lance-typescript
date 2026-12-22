import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { Field, FixedSizeList, Float32, makeData, makeVector, Schema, Table } from 'apache-arrow';
import { createLanceDataset } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

test('writes an Arrow batch larger than the JavaScript argument limit', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-arrow-large-batch-'));
  try {
    const { Int32 } = await import('apache-arrow');
    const type = new Int32();
    const data = Int32Array.from({ length: 130_000 }, (_, index) => index);
    const vector = makeVector(makeData({ type, length: data.length, data }));
    const table = new Table(new Schema([new Field('id', type, false)]), { id: vector });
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
    const scalar = new Float32();
    const type = new FixedSizeList(2, new Field('item', scalar, false));
    const data = new Float32Array([1, 2, 3, 4, 5, 6]);
    const vector = makeVector(makeData({ type, length: 3, child: makeData({ type: scalar, data }) }));
    data[2] = 9;
    const table = new Table(new Schema([new Field('vector', type, false)]), { vector: vector.slice(1, 3) });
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
