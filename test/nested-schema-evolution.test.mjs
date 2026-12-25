import assert from 'node:assert/strict';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import * as arrow from 'arrow-typescript';
import { addLanceColumns, appendLanceDataset, createLanceDataset, deleteLanceRows, LanceDataset, replaceLanceColumns } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

const id = arrow.field('id', 'int32', false);
const details = arrow.field('details', arrow.struct([
  arrow.field('label', 'utf8', true),
  arrow.field('nested', arrow.struct([arrow.field('count', 'int32', true)]), true),
  arrow.field('items', arrow.list('int32', true), true),
]), true);

function column(field, values) {
  return arrow.tableFromArrays({ [field.name]: arrow.vectorFromArray(values, field.type) }, arrow.schema([field]));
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

test('projects nullable nested columns across old and backfilled fragments', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-nested-evolution-'));
  try {
    const storage = new NodeLanceStorage(directory);
    await createLanceDataset(storage, column(id, [1, 2, 3]));
    await appendLanceDataset(storage, column(id, [4, 5, 6]));
    const added = await addLanceColumns(storage, arrow.schema([details]));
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
      const count = arrow.field('count', 'int32', true);
      const oldNested = arrow.struct([count]);
      const newNested = arrow.struct([count, arrow.field('score', 'int32', true),
        arrow.field('tags', arrow.list('utf8', true), true),
        arrow.field('labels', ({ kind: 'map', child: arrow.field('entries', arrow.struct([
          arrow.field('key', 'utf8', false), arrow.field('value', 'int32', true),
        ]), false), keysSorted: false }), true),
        arrow.field('extra', arrow.struct([arrow.field('number', 'int32', true)]), true)]);
      const rootType = (nested) => arrow.field('root', arrow.struct([
        arrow.field('label', 'utf8', true), arrow.field('nested', nested, true),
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
      const count = arrow.field('count', 'int32', true);
      const label = arrow.field('label', 'utf8', true);
      const item = (fields) => arrow.field('root', ({ kind: 'list', child: arrow.field('item', arrow.struct(fields), true) }), true);
      const oldRoot = item([count, arrow.field('nested', arrow.struct([label]), true)]);
      const newRoot = item([count, arrow.field('nested', arrow.struct([label, arrow.field('score', 'int32', true)]), true),
        arrow.field('tags', arrow.list('utf8', true), true),
        arrow.field('extra', arrow.struct([arrow.field('number', 'int32', false)]), true)]);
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
      const items = arrow.field('items', arrow.list('int32', true), nullable(2));
      const inner = arrow.field('inner', arrow.struct([items]), nullable(1));
      const root = arrow.field('root', arrow.struct([inner]), nullable(0));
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
