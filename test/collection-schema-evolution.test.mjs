import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import * as arrow from 'arrow-typescript';
import { addLanceColumns, appendLanceDataset, createLanceDataset, deleteLanceRows, replaceLanceColumns } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

const id = arrow.field('id', 'int32', false);
const collections = [
  arrow.field('items', arrow.list('int32', true), true),
  arrow.field('labels', ({ kind: 'map', child: arrow.field('entries', arrow.struct([
    arrow.field('key', 'utf8', false), arrow.field('value', 'int32', true),
  ]), false), keysSorted: false }), true),
  arrow.field('vector', arrow.fixedSizeList('float32', 2, true), true),
];

function table(fields, rows) {
  return arrow.tableFromArrays(Object.fromEntries(fields.map((field) =>
    [field.name, arrow.vectorFromArray(rows.map((row) => row[field.name]), field.type)])), arrow.schema(fields));
}

function plain(value) {
  if (value === null || typeof value !== 'object') return value;
  if (Array.isArray(value) || ArrayBuffer.isView(value) || typeof value[Symbol.iterator] === 'function') {
    return Array.from(value, plain);
  }
  return Object.fromEntries(Object.entries(value).map(([key, item]) => [key, plain(item)]));
}

async function scan(dataset, fieldId) {
  const values = [];
  for await (const batch of dataset.scanBatches([fieldId], { batchSize: 2 })) {
    values.push(...Array.from(batch.getChildAt(0), plain));
  }
  return values;
}

for (const minor of [2, 3]) {
  test(`reads added collection columns across fragments in Lance 2.${minor}`, async () => {
    const directory = await mkdtemp(join(tmpdir(), 'lance-collection-evolution-'));
    try {
      const storage = new NodeLanceStorage(directory);
      const options = { fileVersion: { major: 2, minor } };
      await createLanceDataset(storage, table([id], [{ id: 1 }, { id: 2 }, { id: 3 }]), options);
      await appendLanceDataset(storage, table([id], [{ id: 4 }, { id: 5 }, { id: 6 }]), options);
      const added = await addLanceColumns(storage, arrow.schema(collections), options);
      const rows = [
        { items: [4, null], labels: new Map([['a', 4], ['b', null]]), vector: [4, null] },
        { items: [], labels: new Map(), vector: null },
        { items: null, labels: null, vector: [6, 7] },
      ];
      const backfill = table(collections, rows);
      const updated = await replaceLanceColumns(storage, [{ fragmentId: 1n, rows: backfill }], options);
      const deleted = await deleteLanceRows(storage, [{ fragmentId: 0n, rowOffsets: [1] }], options);
      for (const field of collections) {
        const fieldId = added.schema.find((candidate) => candidate.name === field.name).id;
        const expected = Array.from(backfill.getChild(field.name), plain);
        assert.deepEqual(await scan(added, fieldId), Array(6).fill(null), field.name);
        assert.deepEqual(await scan(updated, fieldId), [null, null, null, ...expected], field.name);
        assert.deepEqual(await scan(deleted, fieldId), [null, null, ...expected], field.name);
        const selected = await deleted.take([4n, 0n, 2n, 3n, 1n, 2n], [fieldId]);
        assert.deepEqual(Array.from(selected.getChildAt(0), plain),
          [expected[2], null, expected[0], expected[1], null, expected[0]], field.name);
      }
    } finally { await rm(directory, { recursive: true, force: true }); }
  });
}
