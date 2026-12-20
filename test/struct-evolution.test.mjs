import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Field, Int32, Schema, Struct, Table, Utf8, tableFromArrays, vectorFromArray } from 'apache-arrow';
import { addLanceColumns, appendLanceDataset, createLanceDataset, deleteLanceRows, replaceLanceColumns } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

function plain(value) {
  if (value === null || typeof value !== 'object') return value;
  if (typeof value.toJSON === 'function') return plain(value.toJSON());
  return Object.fromEntries(Object.entries(value).map(([key, item]) => [key, plain(item)]));
}

for (const minor of [2, 3]) {
  test(`projects nullable Structs across backfilled fragments in Lance 2.${minor}`, async () => {
    const directory = await mkdtemp(join(tmpdir(), 'lance-struct-evolution-'));
    try {
      const storage = new NodeLanceStorage(directory);
      const options = { fileVersion: { major: 2, minor } };
      const ids = (values) => tableFromArrays({ id: vectorFromArray(values, new Int32()) });
      await createLanceDataset(storage, ids([1, 2, 3]), options);
      await appendLanceDataset(storage, ids([4, 5, 6, 7]), options);
      const group = new Field('group', new Struct([
        new Field('number', new Int32(), true), new Field('label', new Utf8(), true),
      ]), true);
      const added = await addLanceColumns(storage, new Schema([group]), options);
      const groupId = added.schema.find((field) => field.name === 'group').id;
      const backfill = [null, { number: null, label: null }, { number: 6, label: 'six' }, { number: 7, label: null }];
      const updated = await replaceLanceColumns(storage, [{ fragmentId: 1n, rows: new Table(new Schema([group]), {
        group: vectorFromArray(backfill, group.type),
      }) }], options);
      const deleted = await deleteLanceRows(storage, [
        { fragmentId: 0n, rowOffsets: [1] }, { fragmentId: 1n, rowOffsets: [2] },
      ], options);
      for (const [dataset, expected] of [
        [added, Array(7).fill(null)],
        [updated, [...Array(3).fill(null), ...backfill]],
        [deleted, [null, null, null, backfill[1], backfill[3]]],
      ]) {
        const scanned = [];
        for await (const batch of dataset.scanBatches([groupId], { batchSize: 2 })) {
          scanned.push(...Array.from(batch.getChildAt(0), plain));
        }
        assert.deepEqual(scanned, expected);
        const indices = [expected.length - 1, 0, 2, 0];
        const taken = await dataset.take(indices.map(BigInt), [groupId]);
        assert.deepEqual(Array.from(taken.getChildAt(0), plain), indices.map((index) => expected[index]));
      }
    } finally { await rm(directory, { recursive: true, force: true }); }
  });
}
