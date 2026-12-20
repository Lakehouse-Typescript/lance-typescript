import assert from 'node:assert/strict';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Field, FixedSizeList, Int32, List, Map_, Schema, Struct, Table, Utf8, vectorFromArray } from 'apache-arrow';
import { createLanceDataset, LanceDataset } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

function plain(value) {
  if (value === null || typeof value !== 'object') return value;
  if (typeof value.toJSON === 'function') return plain(value.toJSON());
  if (Array.isArray(value) || ArrayBuffer.isView(value) || typeof value[Symbol.iterator] === 'function') {
    return Array.from(value, plain);
  }
  return Object.fromEntries(Object.entries(value).map(([key, item]) => [key, plain(item)]));
}

function mapType(value) {
  return new Map_(new Field('entries', new Struct([
    new Field('key', new Utf8(), false), new Field('value', value, true),
  ]), false));
}

function mapColumn(valueFields, values) {
  const type = mapType(new Struct(valueFields));
  const vector = vectorFromArray(values, type);
  return { table: new Table(new Schema([new Field('attributes', type, true)]), { attributes: vector }),
    expected: Array.from(vector, plain) };
}

async function evolvedView(directory, oldTable, newTable, options, oldOptions = options) {
  const oldStorage = new NodeLanceStorage(join(directory, 'old'));
  const newStorage = new NodeLanceStorage(join(directory, 'new'));
  await createLanceDataset(oldStorage, oldTable, oldOptions);
  const previous = await LanceDataset.open(oldStorage, { enableUnstableFileVersion23: true });
  const next = await createLanceDataset(newStorage, newTable, options);
  const fragment = next.manifest.fragments[0];
  for (const file of fragment.files) {
    const contents = await readFile(join(directory, 'new', 'data', file.path));
    assert.equal(await oldStorage.writeIfAbsent(`data/${file.path}`, contents), true);
  }
  return LanceDataset.createWriterView(previous, { ...previous.manifest, fields: next.schema,
    fragments: [...previous.manifest.fragments, { ...fragment, id: 1n }] });
}

async function checkView(view, expected) {
  const scanned = [];
  for await (const batch of view.scanBatches([0], { batchSize: 2 })) {
    scanned.push(...Array.from(batch.getChildAt(0), plain));
  }
  assert.deepEqual(scanned, expected);
  const indices = [4, 2, 0, 3, 1, 2];
  const selected = await view.take(indices, [0]);
  assert.deepEqual(Array.from(selected.getChildAt(0), plain), indices.map((index) => expected[index]));
}

for (const minor of [2, 3]) {
  test(`reads added nullable fields in Map Struct values in Lance 2.${minor}`, async () => {
    const directory = await mkdtemp(join(tmpdir(), 'lance-map-evolution-'));
    try {
      const options = { fileVersion: { major: 2, minor } };
      const label = new Field('label', new Utf8(), true);
      const oldFields = [new Field('count', new Int32(), true),
        new Field('nested', new Struct([label]), true)];
      const newFields = [oldFields[0], new Field('nested', new Struct([label, new Field('rank', new Int32(), true)]), true),
        new Field('score', new Int32(), true),
        new Field('tags', new List(new Field('item', new Utf8(), true)), true),
        new Field('extra', new Struct([new Field('number', new Int32(), false)]), true)];
      const old = mapColumn(oldFields, [null, new Map(), new Map([
        ['a', { count: 1, nested: { label: 'one' } }], ['b', null], ['c', { count: null, nested: null }],
      ])]);
      const updated = mapColumn(newFields, [new Map([
        ['d', { count: 2, nested: { label: null, rank: 3 }, score: 4, tags: ['x', null], extra: { number: 9 } }],
        ['e', { count: null, nested: null, score: null, tags: [], extra: null }],
      ]), null]);
      const view = await evolvedView(directory, old.table, updated.table, options);
      const upgraded = old.expected.map((row) => row === null ? null : Object.fromEntries(
        Object.entries(row).map(([key, value]) => [key, value === null ? null :
          { ...value, nested: value.nested === null ? null : { ...value.nested, rank: null },
            score: null, tags: null, extra: null }]),
      ));
      await checkView(view, [...upgraded, ...updated.expected]);
    } finally { await rm(directory, { recursive: true, force: true }); }
  });

  test(`reads evolved Struct values inside nested Maps in Lance 2.${minor}`, async () => {
    const directory = await mkdtemp(join(tmpdir(), 'lance-recursive-map-evolution-'));
    try {
      const count = new Field('count', new Int32(), true);
      const oldType = mapType(mapType(new Struct([count])));
      const newType = mapType(mapType(new Struct([count, new Field('score', new Int32(), true)])));
      const oldValues = [new Map([['outer', new Map([['a', { count: 1 }], ['b', null]])], ['none', null]]), null, new Map()];
      const newValues = [new Map([['outer', new Map([['a', { count: 1, score: null }], ['b', null]])], ['none', null]]),
        null, new Map(), new Map([['next', new Map([['c', { count: 2, score: 3 }]])]]), null];
      const table = (type, values) => new Table(new Schema([new Field('attributes', type, true)]), {
        attributes: vectorFromArray(values, type),
      });
      const view = await evolvedView(directory, table(oldType, oldValues), table(newType, newValues.slice(3)),
        { fileVersion: { major: 2, minor } });
      await checkView(view, Array.from(vectorFromArray(newValues, newType), plain));
    } finally { await rm(directory, { recursive: true, force: true }); }
  });

  test(`reads additions inside Lists of Structs in Map values in Lance 2.${minor}`, async () => {
    const directory = await mkdtemp(join(tmpdir(), 'lance-map-list-evolution-'));
    try {
      const count = new Field('count', new Int32(), true);
      const item = (fields) => new Field('items', new List(new Field('item', new Struct(fields), true)), true);
      const old = mapColumn([item([count])], [new Map([['a', { items: [null, { count: 1 }] }],
        ['b', { items: null }], ['c', null]]), null, new Map()]);
      const updated = mapColumn([item([count, new Field('note', new Utf8(), true)])], [
        new Map([['d', { items: [{ count: 2, note: 'two' }, null] }]]), null,
      ]);
      const upgraded = mapColumn([item([count, new Field('note', new Utf8(), true)])], [
        new Map([['a', { items: [null, { count: 1, note: null }] }], ['b', { items: null }], ['c', null]]),
        null, new Map(),
      ]);
      const view = await evolvedView(directory, old.table, updated.table, { fileVersion: { major: 2, minor } });
      await checkView(view, [...upgraded.expected, ...updated.expected]);
    } finally { await rm(directory, { recursive: true, force: true }); }
  });

  test(`reads a new Map inside a Map value Struct in Lance 2.${minor}`, async () => {
    const directory = await mkdtemp(join(tmpdir(), 'lance-map-child-evolution-'));
    try {
      const count = new Field('count', new Int32(), true);
      const labels = new Field('labels', mapType(new Int32()), true);
      const old = mapColumn([count], [new Map([['a', { count: 1 }], ['b', null]]), null, new Map()]);
      const updated = mapColumn([count, labels], [new Map([
        ['c', { count: 2, labels: new Map([['x', 3], ['y', null]]) }], ['d', { count: null, labels: null }],
      ]), null]);
      const upgraded = mapColumn([count, labels], [new Map([['a', { count: 1, labels: null }], ['b', null]]), null, new Map()]);
      const view = await evolvedView(directory, old.table, updated.table, { fileVersion: { major: 2, minor } });
      await checkView(view, [...upgraded.expected, ...updated.expected]);
    } finally { await rm(directory, { recursive: true, force: true }); }
  });

  test(`reads evolved Maps under nullable Structs in Lance 2.${minor}`, async () => {
    const directory = await mkdtemp(join(tmpdir(), 'lance-map-parent-evolution-'));
    try {
      const count = new Field('count', new Int32(), true);
      const oldMap = mapType(new Struct([count]));
      const newMap = mapType(new Struct([count, new Field('score', new Int32(), true)]));
      const root = (map) => new Struct([new Field('label', new Utf8(), true), new Field('attributes', map, true)]);
      const table = (type, values) => new Table(new Schema([new Field('root', type, true)]), {
        root: vectorFromArray(values, type),
      });
      const old = table(root(oldMap), [{ label: 'a', attributes: new Map([['x', { count: 1 }], ['y', null]]) },
        null, { label: null, attributes: null }]);
      const updated = table(root(newMap), [{ label: 'b', attributes: new Map([['z', { count: 2, score: 3 }]]) }, null]);
      const upgraded = table(root(newMap), [{ label: 'a', attributes: new Map([['x', { count: 1, score: null }], ['y', null]]) },
        null, { label: null, attributes: null }]);
      const view = await evolvedView(directory, old, updated, { fileVersion: { major: 2, minor } });
      await checkView(view, [...Array.from(upgraded.getChild('root'), plain), ...Array.from(updated.getChild('root'), plain)]);
    } finally { await rm(directory, { recursive: true, force: true }); }
  });

  test(`reads evolved Maps inside Lists in Lance 2.${minor}`, async () => {
    const directory = await mkdtemp(join(tmpdir(), 'lance-map-list-parent-evolution-'));
    try {
      const count = new Field('count', new Int32(), true);
      const list = (value) => new List(new Field('item', mapType(new Struct(value)), true));
      const oldType = list([count]);
      const newType = list([count, new Field('score', new Int32(), true),
        new Field('extra', new Struct([new Field('number', new Int32(), false)]), true)]);
      const table = (type, values) => new Table(new Schema([new Field('root', type, true)]), {
        root: vectorFromArray(values, type),
      });
      const old = table(oldType, [[new Map([['x', { count: 1 }], ['y', null]]), null], null, []]);
      const updated = table(newType, [[new Map([['z', { count: 2, score: 3, extra: { number: 4 } }]])], null]);
      const upgraded = table(newType, [[new Map([['x', { count: 1, score: null, extra: null }], ['y', null]]), null], null, []]);
      const view = await evolvedView(directory, old, updated, { fileVersion: { major: 2, minor } });
      await checkView(view, [...Array.from(upgraded.getChild('root'), plain), ...Array.from(updated.getChild('root'), plain)]);
      const raw = [];
      for await (const row of view.scanListColumn(0)) raw.push(row);
      assert.deepEqual(raw, [
        [[{ key: 'x', value: { count: 1, score: null, extra: null } }, { key: 'y', value: null }], null],
        null, [], [[{ key: 'z', value: { count: 2, score: 3, extra: { number: 4 } } }]], null,
      ]);
    } finally { await rm(directory, { recursive: true, force: true }); }
  });
}

test('reads a new tensor field alongside older Map fragments', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-map-tensor-evolution-'));
  try {
    const count = new Field('count', new Int32(), true);
    const tensor = new Field('tensor', new FixedSizeList(2, new Field('item', new Int32(), true)), true);
    const old = mapColumn([count], [new Map([['a', { count: 1 }], ['b', null]]), null, new Map()]);
    const updated = mapColumn([count, tensor], [new Map([['c', { count: 2, tensor: [3, null] }]]), null]);
    const upgraded = mapColumn([count, tensor], [new Map([['a', { count: 1, tensor: null }], ['b', null]]), null, new Map()]);
    const view = await evolvedView(directory, old.table, updated.table,
      { fileVersion: { major: 2, minor: 3 } }, { fileVersion: { major: 2, minor: 2 } });
    await checkView(view, [...upgraded.expected, ...updated.expected]);
  } finally { await rm(directory, { recursive: true, force: true }); }
});

test('rejects a missing required Map value field', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-map-required-evolution-'));
  try {
    const count = new Field('count', new Int32(), true);
    const old = mapColumn([count], [new Map([['a', { count: 1 }]])]);
    const updated = mapColumn([count, new Field('required', new Int32(), false)], [
      new Map([['b', { count: 2, required: 3 }]]),
    ]);
    const view = await evolvedView(directory, old.table, updated.table, { fileVersion: { major: 2, minor: 2 } });
    await assert.rejects(async () => {
      for await (const _batch of view.scanBatches([0])) { /* consume */ }
    }, { lanceCode: 'CORRUPT_FILE' });
    await assert.rejects(() => view.take([0], [0]), { lanceCode: 'CORRUPT_FILE' });
  } finally { await rm(directory, { recursive: true, force: true }); }
});

test('rejects incompatible Map value field types and incomplete physical mappings', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-map-schema-mismatch-'));
  try {
    const count = new Field('count', new Int32(), true);
    const old = mapColumn([count], [new Map([['a', { count: 1 }]])]);
    const changed = mapColumn([new Field('count', new Utf8(), true)], [new Map([['b', { count: 'two' }]])]);
    const view = await evolvedView(directory, old.table, changed.table, { fileVersion: { major: 2, minor: 2 } });
    const rejectsBoth = async (dataset) => {
      await assert.rejects(async () => {
        for await (const _batch of dataset.scanBatches([0])) { /* consume */ }
      }, { lanceCode: 'CORRUPT_FILE' });
      await assert.rejects(() => dataset.take([0], [0]), { lanceCode: 'CORRUPT_FILE' });
    };
    await rejectsBoth(view);

    const fragment = view.manifest.fragments[1];
    const valueLeaf = view.schema.find((field) => field.name === 'count');
    const files = fragment.files.map((file) => {
      const positions = file.fieldIds.flatMap((id, index) => id === valueLeaf.id ? [] : [index]);
      return { ...file, fieldIds: positions.map((index) => file.fieldIds[index]),
        columnIndices: positions.map((index) => file.columnIndices[index]) };
    });
    const incomplete = LanceDataset.createWriterView(view, { ...view.manifest, fragments: [{ ...fragment, files }] });
    await rejectsBoth(incomplete);
  } finally { await rm(directory, { recursive: true, force: true }); }
});

test('rejects a required Map value addition inside a List', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-list-map-required-'));
  try {
    const count = new Field('count', new Int32(), true);
    const list = (fields) => new List(new Field('item', mapType(new Struct(fields)), true));
    const table = (type, values) => new Table(new Schema([new Field('root', type, true)]), {
      root: vectorFromArray(values, type),
    });
    const old = table(list([count]), [[new Map([['a', { count: 1 }]])]]);
    const updated = table(list([count, new Field('required', new Int32(), false)]), [
      [new Map([['b', { count: 2, required: 3 }]])],
    ]);
    const view = await evolvedView(directory, old, updated, { fileVersion: { major: 2, minor: 2 } });
    await assert.rejects(async () => {
      for await (const _batch of view.scanBatches([0])) { /* consume */ }
    }, { lanceCode: 'CORRUPT_FILE' });
    await assert.rejects(() => view.take([0], [0]), { lanceCode: 'CORRUPT_FILE' });
  } finally { await rm(directory, { recursive: true, force: true }); }
});
