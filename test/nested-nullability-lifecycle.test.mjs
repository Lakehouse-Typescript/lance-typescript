import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Field, FixedSizeList, Int32, List, Map_, Null, Schema, Struct, Table, Utf8, vectorFromArray } from 'apache-arrow';
import { appendLanceDataset, compactLanceDataset, createLanceBTreeIndex, createLanceDataset, deleteLanceRows,
  LanceDataset, replaceLanceColumns } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

const field = (name, type, nullable = true) => new Field(name, type, nullable);
const tensor = new FixedSizeList(2, field('item', new Int32(), false));
const entries = new Map_(field('entries', new Struct([
  field('key', new Utf8(), false),
  field('value', new Struct([field('tensor', tensor), field('nulls', new List(field('item', new Null())))])),
]), false));
const profile = field('profile', new Struct([field('entries', entries), field('label', new Utf8(), false)]));
const schema = new Schema([field('id', new Int32(), false), profile]);

function table(rows, fields = schema.fields) {
  return new Table(new Schema(fields), Object.fromEntries(fields.map((item) =>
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

function row(id) {
  return { id, profile: id % 3 === 1 ? null : { label: `row${id}`,
    entries: new Map([['a', { tensor: id % 2 ? [id, id + 1] : null, nulls: [null, null] }], ['b', null]]) } };
}

async function scan(dataset) {
  const rows = [];
  for await (const batch of dataset.scanBatches([0, 1], { batchSize: 2 })) rows.push(...Array.from(batch, plain));
  return rows;
}

test('preserves nested nullability and indexed rows through compaction', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-nullability-lifecycle-'));
  const storage = new NodeLanceStorage(directory);
  const options = { fileVersion: { major: 2, minor: 3 }, enableUnstableFileVersion23: true };
  try {
    const initial = await createLanceDataset(storage, table([0, 1, 2, 3].map(row)),
      { ...options, enableStableRowIds: true });
    await createLanceBTreeIndex(storage, 0, options);
    await appendLanceDataset(storage, table([4, 5, 6].map(row)), options);
    await deleteLanceRows(storage, [{ fragmentId: 0n, rowOffsets: [1] }, { fragmentId: 1n, rowOffsets: [1] }], options);
    const replacements = [0, 1, 2, 3].map(row);
    replacements[2] = { id: 2, profile: { label: 'replacement',
      entries: new Map([['z', { tensor: [9, 10], nulls: [] }], ['x', null]]) } };
    const changed = await replaceLanceColumns(storage, [{ fragmentId: 0n, rows: table(replacements, [profile]) }], options);
    const expected = Array.from(table([replacements[0], replacements[2], replacements[3], row(4), row(6)]), plain);
    assert.deepEqual(await scan(changed), expected);
    const compacted = await compactLanceDataset(storage, { ...options, targetRowsPerFragment: 2 });
    assert.deepEqual(await scan(compacted), expected);
    const indices = [4, 0, 2, 1, 4];
    assert.deepEqual(Array.from(await compacted.take(indices, [0, 1]), plain), indices.map((index) => expected[index]));
    for (const id of [0, 2, 3, 4, 6]) {
      const matches = [];
      for await (const batch of compacted.scanBatches([0], { predicate: { fieldId: 0, operator: 'eq', value: id } })) {
        matches.push(...batch.getChildAt(0));
      }
      assert.deepEqual(matches, [id]);
    }
    const historical = await LanceDataset.open(storage, { version: initial.version, enableUnstableFileVersion23: true });
    assert.deepEqual(await scan(historical), Array.from(table([0, 1, 2, 3].map(row)), plain));
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});
