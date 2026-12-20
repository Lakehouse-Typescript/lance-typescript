import assert from 'node:assert/strict';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Field, Int32, List, Map_, Schema, Struct, Table, Utf8, vectorFromArray } from 'apache-arrow';
import { addLanceColumns, appendLanceDataset, createLanceDataset, deleteLanceRows, LanceDataset, replaceLanceColumns } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

const id = new Field('id', new Int32(), false);
const details = new Field('details', new Struct([
  new Field('label', new Utf8(), true),
  new Field('nested', new Struct([new Field('count', new Int32(), true)]), true),
  new Field('items', new List(new Field('item', new Int32(), true)), true),
]), true);

function column(field, values) {
  return new Table(new Schema([field]), { [field.name]: vectorFromArray(values, field.type) });
}

function plain(value) {
  if (value === null || typeof value !== 'object') return value;
  if (typeof value.toJSON === 'function') return plain(value.toJSON());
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

test('projects nullable nested columns across old and backfilled fragments', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-nested-evolution-'));
  try {
    const storage = new NodeLanceStorage(directory);
    await createLanceDataset(storage, column(id, [1, 2, 3]));
    await appendLanceDataset(storage, column(id, [4, 5, 6]));
    const added = await addLanceColumns(storage, new Schema([details]));
    const fieldId = added.schema.find((field) => field.name === 'details').id;
    assert.deepEqual(await scan(added, fieldId), [null, null, null, null, null, null]);

    const values = [
      { label: 'four', nested: { count: 4 }, items: [4, null] },
      null,
      { label: null, nested: null, items: [] },
    ];
    const replaced = await replaceLanceColumns(storage, [{ fragmentId: 1n, rows: column(details, values) }]);
    assert.deepEqual(await scan(replaced, fieldId), [null, null, null, ...values]);
    const deleted = await deleteLanceRows(storage, [{ fragmentId: 0n, rowOffsets: [1] }]);
    assert.deepEqual(await scan(deleted, fieldId), [null, null, ...values]);
    const selected = await deleted.take([4, 0, 2, 3, 1, 2], [fieldId]);
    assert.deepEqual(Array.from(selected.getChildAt(0), plain), [values[2], null, values[0], null, null, values[0]]);

    const nestedId = deleted.schema.find((field) => field.name === 'nested').id;
    assert.deepEqual(await scan(deleted, nestedId), [null, null, { count: 4 }, null, null]);
    const nested = await deleted.take([0, 2, 4], [nestedId]);
    assert.deepEqual(Array.from(nested.getChildAt(0), plain), [null, { count: 4 }, null]);
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});

test('selects missing children inside a nullable Struct', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-nested-map-evolution-'));
  try {
    const storage = new NodeLanceStorage(directory);
    const rows = [null, { label: 'a', nested: null, items: [] },
      { label: 'b', nested: { count: 3 }, items: [3, null] }];
    const dataset = await createLanceDataset(storage, column(details, rows));
    const root = dataset.schema.find((field) => field.name === 'details');
    const nested = dataset.schema.find((field) => field.name === 'nested');
    const firstId = Math.max(...dataset.schema.map((field) => field.id)) + 1;
    const field = (id, parentId, name, kind, logicalType, nullable) =>
      ({ id, parentId, name, kind, logicalType, nullable, metadata: new Map() });
    const fields = [...dataset.schema,
      field(firstId, nested.id, 'labels', 'repeated', 'map', true),
      field(firstId + 1, firstId, 'entries', 'parent', 'struct', false),
      field(firstId + 2, firstId + 1, 'key', 'leaf', 'string', false),
      field(firstId + 3, firstId + 1, 'value', 'leaf', 'int32', true),
      field(firstId + 4, nested.id, 'score', 'leaf', 'int32', true),
      field(firstId + 5, nested.id, 'tags', 'repeated', 'list', true),
      field(firstId + 6, firstId + 5, 'item', 'leaf', 'string', true),
      field(firstId + 7, nested.id, 'extra', 'parent', 'struct', true),
      field(firstId + 8, firstId + 7, 'number', 'leaf', 'int32', true)];
    const view = LanceDataset.createWriterView(dataset, { ...dataset.manifest, fields });
    const expected = rows.map((row) => row === null ? null : { ...row,
      nested: row.nested === null ? null : { ...row.nested, labels: null, score: null, tags: null, extra: null } });
    assert.deepEqual(await scan(view, root.id), expected);
    const scanFieldValues = view.scanFieldValues;
    view.scanFieldValues = () => { throw new Error('Selection should read physical pages'); };
    try {
      const indices = [2, 0, 1, 2];
      const selected = await view.take(indices, [root.id]);
      assert.deepEqual(Array.from(selected.getChildAt(0), plain), indices.map((index) => expected[index]));
    } finally { view.scanFieldValues = scanFieldValues; }
  } finally { await rm(directory, { recursive: true, force: true }); }
});

for (const minor of [2, 3]) {
  test(`reads nested additions across old and new fragments in Lance 2.${minor}`, async () => {
    const directory = await mkdtemp(join(tmpdir(), 'lance-nested-fragments-'));
    try {
      const oldStorage = new NodeLanceStorage(join(directory, 'old'));
      const newStorage = new NodeLanceStorage(join(directory, 'new'));
      const options = { fileVersion: { major: 2, minor } };
      const count = new Field('count', new Int32(), true);
      const oldNested = new Struct([count]);
      const newNested = new Struct([count, new Field('score', new Int32(), true),
        new Field('tags', new List(new Field('item', new Utf8(), true)), true),
        new Field('labels', new Map_(new Field('entries', new Struct([
          new Field('key', new Utf8(), false), new Field('value', new Int32(), true),
        ]), false)), true),
        new Field('extra', new Struct([new Field('number', new Int32(), true)]), true)]);
      const rootType = (nested) => new Field('root', new Struct([
        new Field('label', new Utf8(), true), new Field('nested', nested, true),
      ]), true);
      const oldRoot = rootType(oldNested);
      const newRoot = rootType(newNested);
      const oldRows = [null, { label: 'a', nested: null }, { label: 'b', nested: { count: 2 } }];
      const newRows = [{ label: 'c', nested: { count: 3, score: 4, tags: ['x', null],
        labels: new Map([['a', 5]]), extra: { number: 6 } } }, null,
      { label: 'd', nested: { count: null, score: null, tags: [], labels: new Map(), extra: null } }];
      const oldDataset = await createLanceDataset(oldStorage, column(oldRoot, oldRows), options);
      const newDataset = await createLanceDataset(newStorage, column(newRoot, newRows), options);
      const newFragment = newDataset.manifest.fragments[0];
      for (const file of newFragment.files) {
        const contents = await readFile(join(directory, 'new', 'data', file.path));
        assert.equal(await oldStorage.writeIfAbsent(`data/${file.path}`, contents), true);
      }
      const view = LanceDataset.createWriterView(oldDataset, { ...oldDataset.manifest,
        fields: newDataset.schema, fragments: [...oldDataset.manifest.fragments, { ...newFragment, id: 1n }] });
      const expected = [
        ...oldRows.map((row) => row === null ? null : { ...row, nested: row.nested === null ? null :
          { ...row.nested, score: null, tags: null, labels: null, extra: null } }),
        ...Array.from(column(newRoot, newRows).getChild('root'), plain),
      ];
      assert.deepEqual(await scan(view, 0), expected);
      const indices = [5, 2, 3, 0, 4, 1, 3];
      const selected = await view.take(indices, [0]);
      assert.deepEqual(Array.from(selected.getChildAt(0), plain), indices.map((index) => expected[index]));
    } finally { await rm(directory, { recursive: true, force: true }); }
  });
}

for (const minor of [2, 3]) {
  test(`fills nullable additions in List Structs in Lance 2.${minor}`, async () => {
    const directory = await mkdtemp(join(tmpdir(), 'lance-list-struct-evolution-'));
    try {
      const storage = new NodeLanceStorage(join(directory, 'old'));
      const newStorage = new NodeLanceStorage(join(directory, 'new'));
      const options = { fileVersion: { major: 2, minor } };
      const count = new Field('count', new Int32(), true);
      const label = new Field('label', new Utf8(), true);
      const item = (fields) => new Field('root', new List(new Field('item', new Struct(fields), true)), true);
      const oldRoot = item([count, new Field('nested', new Struct([label]), true)]);
      const newRoot = item([count, new Field('nested', new Struct([label, new Field('score', new Int32(), true)]), true),
        new Field('tags', new List(new Field('item', new Utf8(), true)), true),
        new Field('extra', new Struct([new Field('number', new Int32(), false)]), true)]);
      const oldRows = [[{ count: 1, nested: { label: 'one' } }, null], null, [],
        [{ count: null, nested: null }]];
      const newRows = [[{ count: 2, nested: { label: null, score: 3 }, tags: ['a', null], extra: { number: 4 } }], null];
      const oldDataset = await createLanceDataset(storage, column(oldRoot, oldRows), options);
      const newDataset = await createLanceDataset(newStorage, column(newRoot, newRows), options);
      const fragment = newDataset.manifest.fragments[0];
      for (const file of fragment.files) {
        assert.equal(await storage.writeIfAbsent(`data/${file.path}`,
          await readFile(join(directory, 'new', 'data', file.path))), true);
      }
      const view = LanceDataset.createWriterView(oldDataset, { ...oldDataset.manifest,
        fields: newDataset.schema, fragments: [...oldDataset.manifest.fragments, { ...fragment, id: 1n }] });
      const expected = [...oldRows.map((row) => row === null ? null : row.map((entry) => entry === null ? null :
        { ...entry, nested: entry.nested === null ? null : { ...entry.nested, score: null }, tags: null, extra: null })),
      ...Array.from(column(newRoot, newRows).getChild('root'), plain)];
      assert.deepEqual(await scan(view, 0), expected);
      const indices = [5, 0, 3, 2, 4, 1, 0];
      const selected = await view.take(indices, [0]);
      assert.deepEqual(Array.from(selected.getChildAt(0), plain), indices.map((index) => expected[index]));
      const raw = [];
      for await (const row of view.scanListColumn(0)) raw.push(row);
      assert.deepEqual(raw, expected);
    } finally { await rm(directory, { recursive: true, force: true }); }
  });
}

test('projects Lists through required and nullable Struct ancestors', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-list-ancestors-'));
  try {
    for (let mask = 0; mask < 8; mask += 1) {
      const nullable = (bit) => Boolean(mask & (1 << bit));
      const items = new Field('items', new List(new Field('item', new Int32(), true)), nullable(2));
      const inner = new Field('inner', new Struct([items]), nullable(1));
      const root = new Field('root', new Struct([inner]), nullable(0));
      const values = [
        { inner: { items: [1, null, 2] } },
        nullable(0) ? null : { inner: { items: [] } },
        nullable(1) ? { inner: null } : { inner: { items: [3] } },
        { inner: { items: nullable(2) ? null : [] } },
      ];
      const storage = new NodeLanceStorage(join(directory, String(mask)));
      const dataset = await createLanceDataset(storage, column(root, values), { fileVersion: { major: 2, minor: 3 } });
      for (const [name, expected] of [
        ['root', values],
        ['inner', values.map((row) => row?.inner ?? null)],
        ['items', values.map((row) => row?.inner?.items ?? null)],
      ]) {
        const fieldId = dataset.schema.find((field) => field.name === name).id;
        assert.deepEqual(await scan(dataset, fieldId), expected, `${mask}: ${name}`);
        const indices = [3, 0, 2, 1, 0];
        const selected = await dataset.take(indices, [fieldId]);
        assert.deepEqual(Array.from(selected.getChildAt(0), plain), indices.map((index) => expected[index]), `${mask}: ${name}`);
      }
    }
  } finally { await rm(directory, { recursive: true, force: true }); }
});
