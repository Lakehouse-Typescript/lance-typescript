import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Field, Int32, List, Map_, Schema, Struct, Table, Utf8, vectorFromArray } from 'apache-arrow';
import {
  appendLanceDataset, compactLanceDataset, createLanceDataset, deleteLanceRows,
  LanceDataset, projectLanceSchema, updateLanceRows,
} from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

const field = (name, type, nullable = true) => new Field(name, type, nullable);
const schema = (rankName) => new Schema([
  field('id', new Int32(), false),
  field('profile', new Struct([
    field(rankName, new Int32()),
    field('items', new List(field('item', new Int32()))),
    field('labels', new Map_(field('entries', new Struct([
      field('key', new Utf8(), false), field('value', new Int32()),
    ]), false))),
  ])),
]);
function table(rankName, rows) {
  const current = schema(rankName);
  return new Table(current, Object.fromEntries(current.fields.map((item) =>
    [item.name, vectorFromArray(rows.map((row) => row[item.name]), item.type)])));
}
function plain(value) {
  if (value === null || typeof value !== 'object') return value;
  if (typeof value.toJSON === 'function') return plain(value.toJSON());
  if (Array.isArray(value) || ArrayBuffer.isView(value) || typeof value[Symbol.iterator] === 'function') {
    return Array.from(value, plain);
  }
  return Object.fromEntries(Object.entries(value).map(([key, item]) => [key, plain(item)]));
}
async function scan(dataset, ids) {
  const result = [];
  for await (const batch of dataset.scanBatches(ids, { batchSize: 2 })) result.push(...Array.from(batch, plain));
  return result;
}
const row = (id, rank) => ({ id, profile: rank === null ? null : {
  rank, items: [rank, null], labels: new Map([['a', rank], ['b', null]]),
} });
function renamedRows(rows) {
  return rows.map((entry) => {
    if (entry.profile === null) return entry;
    const { rank, ...rest } = entry.profile;
    return { ...entry, profile: { ...rest, score: rank } };
  });
}

for (const minor of [2, 3]) {
  test(`preserves nested values through table changes in Lance 2.${minor}`, async () => {
    const directory = await mkdtemp(join(tmpdir(), 'lance-nested-lifecycle-'));
    try {
      const storage = new NodeLanceStorage(directory);
      const options = { fileVersion: { major: 2, minor } };
      const first = [row(1, 10), row(2, 20), row(3, null)];
      const second = [row(4, 40), row(5, 50)];
      const replacement = row(2, 25);
      const initial = await createLanceDataset(storage, table('rank', first), options);
      await appendLanceDataset(storage, table('rank', second), options);
      await updateLanceRows(storage, [{ fragmentId: 0n, rowOffsets: [1], rows: table('rank', [replacement]) }], options);
      await deleteLanceRows(storage, [{ fragmentId: 1n, rowOffsets: [1] }]);
      const rankId = initial.schema.find((item) => item.name === 'rank').id;
      await projectLanceSchema(storage, { renames: [{ fieldId: rankId, name: 'score' }] });
      const last = row(6, 60);
      const appended = await appendLanceDataset(storage, table('score', renamedRows([last])), options);
      const expected = Array.from(table('score', renamedRows([first[0], first[2], second[0], replacement, last])), plain);
      const ids = appended.schema.filter((item) => item.parentId === -1).map((item) => item.id);
      assert.deepEqual(await scan(appended, ids), expected);
      const compacted = await compactLanceDataset(storage, { ...options, targetRowsPerFragment: 2 });
      assert.deepEqual(await scan(compacted, ids), expected);
      const indices = [4, 1, 0, 3, 4];
      const taken = await compacted.take(indices.map(BigInt), ids);
      assert.deepEqual(Array.from(taken, plain), indices.map((index) => expected[index]));
      const projected = [];
      for await (const batch of compacted.scanBatches([rankId])) projected.push(...batch.getChildAt(0));
      assert.deepEqual(projected, [10, null, 40, 25, 60]);
      const historical = await LanceDataset.open(storage, { version: initial.version, enableUnstableFileVersion23: minor === 3 });
      assert.deepEqual(await scan(historical, ids), Array.from(table('rank', first), plain));
    } finally { await rm(directory, { recursive: true, force: true }); }
  });
}
