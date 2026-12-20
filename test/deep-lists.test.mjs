import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Field, Int32, LargeList, List, Schema, Table, vectorFromArray } from 'apache-arrow';
import { createLanceDataset, LanceDataset } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

function plain(value) {
  if (value === null || typeof value !== 'object') return value;
  return Array.from(value, plain);
}

function wrap(value, depth) {
  return depth === 0 ? value : [wrap(value, depth - 1)];
}

for (const minor of [2, 3]) {
  test(`reads deep primitive Lists in Lance 2.${minor}`, async () => {
    const directory = await mkdtemp(join(tmpdir(), 'lance-deep-lists-'));
    try {
      for (const depth of [6, 32, 64]) {
        let type = new Int32();
        for (let level = 0; level < depth; level += 1) {
          const ListType = level % 2 === 0 ? List : LargeList;
          type = new ListType(new Field('item', type, true));
        }
        const values = [wrap(7, depth), null, [], wrap(null, depth), wrap([], depth - 1)];
        const vector = vectorFromArray(values, type);
        const input = new Table(new Schema([new Field('value', type, true)]), { value: vector });
        const storage = new NodeLanceStorage(join(directory, String(depth)));
        await createLanceDataset(storage, input, { fileVersion: { major: 2, minor } });
        const dataset = await LanceDataset.open(storage, { enableUnstableFileVersion23: minor === 3 });
        const actual = [];
        for await (const batch of dataset.scanBatches([0], { batchSize: 2 })) actual.push(...Array.from(batch.getChildAt(0), plain));
        assert.deepEqual(actual, values, `depth ${depth}`);
        const selected = await dataset.take([4n, 0n, 3n, 1n, 0n], [0]);
        assert.deepEqual(Array.from(selected.getChildAt(0), plain), [values[4], values[0], values[3], null, values[0]]);
      }
    } finally { await rm(directory, { recursive: true, force: true }); }
  });
}
