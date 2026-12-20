import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Field, Int32, Schema, Table, Utf8, vectorFromArray } from 'apache-arrow';
import {
  addLanceColumns, appendLanceDataset, compactLanceDataset, createLanceBTreeIndex,
  createLanceBitmapIndex, createLanceDataset, createLanceZoneMapIndex, deleteLanceRows,
  LanceDataset, LanceQueryEngine, projectLanceSchema, replaceLanceColumns, updateLanceRows,
} from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

const field = (name, type, nullable = true) => new Field(name, type, nullable);
const baseFields = [field('id', new Int32(), false), field('bucket', new Int32()), field('label', new Utf8())];
const rankField = field('rank', new Int32());
const table = (rows, fields = baseFields) => new Table(new Schema(fields), Object.fromEntries(fields.map((item) =>
  [item.name, vectorFromArray(rows.map((row) => row[item.name] ?? null), item.type)])));
const row = (id) => ({ id, bucket: id % 4 === 0 ? null : id % 3, label: id % 5 === 0 ? null : `label-${id}` });
const byId = (a, b) => a.id - b.id;

async function scan(dataset, ids) {
  const result = [];
  for await (const batch of dataset.scanBatches(ids, { batchSize: 3 })) {
    result.push(...Array.from(batch, (item) => item.toJSON()));
  }
  return result;
}

async function positions(dataset) {
  const rows = await scan(dataset, [0]);
  const result = new Map();
  let index = 0;
  for (const fragment of dataset.manifest.fragments) {
    const deleted = await dataset.getFragmentDeletionVector(fragment.id);
    for (let offset = 0n; offset < fragment.physicalRows; offset += 1n) {
      if (!deleted.has(offset)) result.set(rows[index++].id, { fragmentId: fragment.id, offset });
    }
  }
  assert.equal(index, rows.length);
  return result;
}

async function check(dataset, model, fields) {
  const ids = fields.map((item) => dataset.schema.find((candidate) => candidate.name === item.name).id);
  const rows = await scan(dataset, ids);
  assert.deepEqual([...rows].sort(byId), [...model.values()].sort(byId));
  assert.equal(await dataset.countRows(), BigInt(model.size));
  if (rows.length) {
    const indices = [rows.length - 1, 0, Math.floor(rows.length / 2), 0];
    const taken = await dataset.take(indices.map(BigInt), ids);
    assert.deepEqual(Array.from(taken, (item) => item.toJSON()), indices.map((index) => rows[index]));
  }
  const bucket = ids[1];
  for (const value of [0, 1, 2, 9, null]) {
    const predicate = value === null ? { fieldId: bucket, operator: 'isNull' } : { fieldId: bucket, operator: 'eq', value };
    const matches = [];
    for await (const { batch, rowIndices } of dataset.scanBatchesWithRowIndices([ids[0]], { predicate, batchSize: 2 })) {
      assert.equal(rowIndices.length, batch.numRows);
      for (const [offset, id] of Array.from(batch.getChildAt(0)).entries()) {
        assert.equal(rows[Number(rowIndices[offset])].id, id);
        matches.push(id);
      }
    }
    assert.deepEqual(matches, rows.filter((entry) => entry[fields[1].name] === value).map((entry) => entry.id));
  }
  const engine = new LanceQueryEngine({ batchSize: 2 }).registerTable('items', dataset);
  const selected = await engine.query(`SELECT id FROM items WHERE ${fields[1].name} = 1 ORDER BY id`);
  assert.deepEqual(Array.from(selected, (item) => item.toJSON().id),
    [...model.values()].filter((entry) => entry[fields[1].name] === 1).map((entry) => entry.id).sort((a, b) => a - b));
}

for (const minor of [2, 3]) {
  test(`keeps scans, indexes, and snapshots consistent through mixed changes in Lance 2.${minor}`, async () => {
    const directory = await mkdtemp(join(tmpdir(), 'lance-stateful-'));
    try {
      const storage = new NodeLanceStorage(directory);
      const options = { fileVersion: { major: 2, minor } };
      const readOptions = { enableUnstableFileVersion23: minor === 3 };
      const initialRows = [0, 1, 2, 3].map(row);
      const model = new Map(initialRows.map((item) => [item.id, item]));
      const initial = await createLanceDataset(storage, table(initialRows), options);
      let current = initial;
      const fields = [...baseFields];
      await createLanceBTreeIndex(storage, 0, { ...readOptions, name: 'id_btree' });
      await createLanceBitmapIndex(storage, 1, { ...readOptions, name: 'bucket_bitmap' });
      current = await createLanceZoneMapIndex(storage, 2, { ...readOptions, name: 'label_zone', rowsPerZone: 2 });
      await check(current, model, fields);
      const added = [4, 5, 6, 7].map(row);
      current = await appendLanceDataset(storage, table(added), options);
      for (const item of added) model.set(item.id, item);
      await check(current, model, fields);

      let locations = await positions(current);
      const changes = [{ ...row(1), bucket: 2, label: 'changed' }, { ...row(6), bucket: null, label: 'updated' }];
      for (const item of changes) {
        const { fragmentId, offset } = locations.get(item.id);
        current = await updateLanceRows(storage, [{ fragmentId, rowOffsets: [offset], rows: table([item]) }], options);
        model.set(item.id, item);
      }
      await check(current, model, fields);
      locations = await positions(current);
      for (const id of [0, 5, 7]) {
        const { fragmentId, offset } = locations.get(id);
        current = await deleteLanceRows(storage, [{ fragmentId, rowOffsets: [offset] }], readOptions);
        model.delete(id);
      }
      await check(current, model, fields);

      const selected = current.manifest.fragments.slice(0, 2).map((fragment) => fragment.id);
      current = await compactLanceDataset(storage, { ...readOptions, fragmentIds: selected, targetRowsPerFragment: 3 });
      await check(current, model, fields);
      current = await addLanceColumns(storage, new Schema([rankField]), readOptions);
      fields.push(rankField);
      for (const [id, item] of model) model.set(id, { ...item, rank: null });
      await check(current, model, fields);
      current = await projectLanceSchema(storage, { renames: [{ fieldId: 2, name: 'title' }] }, readOptions);
      fields[2] = field('title', new Utf8());
      for (const [id, { label, ...item }] of model) model.set(id, { ...item, title: label });
      await check(current, model, fields);

      const last = [{ id: 8, bucket: 2, title: 'last', rank: 80 }, { id: 9, bucket: 1, title: null, rank: null }];
      current = await appendLanceDataset(storage, table(last, fields), options);
      for (const item of last) model.set(item.id, item);
      await check(current, model, fields);
      const location = (await positions(current)).get(8);
      current = await replaceLanceColumns(storage, [{ fragmentId: location.fragmentId,
        rows: table([{ rank: 81 }, { rank: 91 }], [rankField]) }], readOptions);
      model.set(8, { ...model.get(8), rank: 81 });
      model.set(9, { ...model.get(9), rank: 91 });
      await check(current, model, fields);
      const historical = await LanceDataset.open(storage, { version: initial.version, enableUnstableFileVersion23: minor === 3 });
      assert.deepEqual(await scan(historical, [0, 1, 2]), initialRows);
    } finally { await rm(directory, { recursive: true, force: true }); }
  });
}


test('validates the 2.3 write opt-in before accessing storage', async () => {
  let accesses = 0;
  const unavailable = Object.fromEntries(['list', 'open', 'writeIfAbsent'].map((name) => [name, async () => {
    accesses += 1;
    throw new Error('Unexpected storage access');
  }]));
  const input = table([row(1)]);
  for (const options of [
    { enableUnstableFileVersion23: 'yes' },
    { enableUnstableFileVersion23: null },
    { enableUnstableFileVersion23: false, fileVersion: { major: 2, minor: 3 } },
  ]) {
    await assert.rejects(() => createLanceDataset(unavailable, input, options), { lanceCode: 'INVALID_ARGUMENT' });
    await assert.rejects(() => appendLanceDataset(unavailable, input, options), { lanceCode: 'INVALID_ARGUMENT' });
    await assert.rejects(() => compactLanceDataset(unavailable, options), { lanceCode: 'INVALID_ARGUMENT' });
  }
  await assert.rejects(() => deleteLanceRows(unavailable, [], { enableUnstableFileVersion23: 1 }),
    { lanceCode: 'INVALID_ARGUMENT' });
  assert.equal(accesses, 0);
});
