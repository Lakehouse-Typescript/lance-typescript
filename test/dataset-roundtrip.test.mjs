import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import {
  Field,
  Int32,
  List,
  makeData,
  Map_,
  RecordBatch,
  Schema,
  Struct,
  Table,
  Utf8,
  tableFromArrays,
  vectorFromArray,
} from 'apache-arrow';
import { appendLanceDataset, createLanceDataset, LanceDataset } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';
import { FetchLanceStorage } from '../dist/web.js';

test('create, append, reopen, and scan a Lance dataset through the package entry points', async () => {
  const temporaryDirectory = await mkdtemp(join(tmpdir(), 'lance-typescript-'));
  try {
    const storage = new NodeLanceStorage(join(temporaryDirectory, 'table'));
    const initial = tableFromArrays({ id: [1, 2], label: ['oak', 'elm'] });
    const created = await createLanceDataset(storage, initial);
    assert.equal(await created.countRows(), 2n);

    const appended = await appendLanceDataset(storage, tableFromArrays({ id: [3], label: ['ash'] }));
    assert.equal(await appended.countRows(), 3n);

    const reopened = await LanceDataset.open(storage);
    assert.equal(await reopened.countRows(), 3n);
    const idField = reopened.schema.find((field) => field.name === 'id');
    assert.ok(idField);
    const ids = [];
    for await (const id of reopened.scanPrimitiveColumn(idField.id)) ids.push(id);
    assert.deepEqual(ids, [1, 2, 3]);

    const webStorage = new FetchLanceStorage('https://storage.example/table/', { list: async () => [] });
    assert.ok(webStorage instanceof FetchLanceStorage);
  } finally {
    await rm(temporaryDirectory, { recursive: true, force: true });
  }
});

test('round-trips Lists inside Struct values in nested Maps', async () => {
  const valueType = new Struct([
    new Field('tags', new List(new Field('item', new Int32(), true)), true),
  ]);
  const innerEntries = new Struct([
    new Field('key', new Utf8(), false),
    new Field('value', valueType, true),
  ]);
  const innerMap = new Map_(new Field('entries', innerEntries, false));
  const outerEntries = new Struct([
    new Field('key', new Utf8(), false),
    new Field('value', innerMap, true),
  ]);
  const outerMap = new Map_(new Field('entries', outerEntries, false));
  const attrs = new Field('attrs', outerMap, true);
  const values = [
    new Map([
      ['north', new Map([
        ['oak', { tags: [1, 2] }],
        ['elm', { tags: [] }],
        ['pine', { tags: null }],
        ['willow', null],
      ])],
    ]),
    new Map([
      ['south', new Map([
        ['ash', { tags: [3] }],
        ['empty', { tags: [] }],
      ])],
    ]),
  ];
  const vector = vectorFromArray(values, outerMap);
  const schema = new Schema([attrs]);
  const data = makeData({
    type: new Struct([attrs]),
    length: vector.length,
    children: [vector.data[0]],
  });
  const table = new Table(new RecordBatch(schema, data));
  const temporaryDirectory = await mkdtemp(join(tmpdir(), 'lance-nested-map-'));
  try {
    const storage = new NodeLanceStorage(join(temporaryDirectory, 'table'));
    await createLanceDataset(storage, table);
    const reopened = await LanceDataset.open(storage);
    const attrsField = reopened.schema.find((field) => field.name === 'attrs');
    assert.ok(attrsField);

    const rows = [];
    for await (const row of reopened.scanMapColumn(attrsField.id)) rows.push(row);
    assert.deepEqual(rows, [
      [{ key: 'north', value: [
        { key: 'oak', value: { tags: [1, 2] } },
        { key: 'elm', value: { tags: [] } },
        { key: 'pine', value: { tags: null } },
        { key: 'willow', value: null },
      ] }],
      [{ key: 'south', value: [
        { key: 'ash', value: { tags: [3] } },
        { key: 'empty', value: { tags: [] } },
      ] }],
    ]);
  } finally {
    await rm(temporaryDirectory, { recursive: true, force: true });
  }
});

test('round-trips Maps inside Lists in Struct values in nested Maps', async () => {
  const nestedEntries = new Struct([
    new Field('key', new Utf8(), false),
    new Field('value', new Int32(), true),
  ]);
  const nestedMap = new Map_(new Field('entries', nestedEntries, false));
  const valueType = new Struct([
    new Field('items', new List(new Field('item', nestedMap, true)), true),
  ]);
  const innerEntries = new Struct([
    new Field('key', new Utf8(), false),
    new Field('value', valueType, true),
  ]);
  const innerMap = new Map_(new Field('entries', innerEntries, false));
  const outerEntries = new Struct([
    new Field('key', new Utf8(), false),
    new Field('value', innerMap, true),
  ]);
  const outerMap = new Map_(new Field('entries', outerEntries, false));
  const attrs = new Field('attrs', outerMap, true);
  const values = [new Map([
    ['north', new Map([
      ['city', { items: [new Map([['oak', 1], ['elm', 2]]), null, new Map()] }],
      ['harbor', { items: [] }],
      ['coast', { items: null }],
    ])],
  ])];
  const vector = vectorFromArray(values, outerMap);
  const schema = new Schema([attrs]);
  const data = makeData({
    type: new Struct([attrs]),
    length: vector.length,
    children: [vector.data[0]],
  });
  const table = new Table(new RecordBatch(schema, data));
  const temporaryDirectory = await mkdtemp(join(tmpdir(), 'lance-nested-map-list-'));
  try {
    for (const minor of [2, 3]) {
      const storage = new NodeLanceStorage(join(temporaryDirectory, `table-v2.${minor}`));
      const fileVersion = { major: 2, minor };
      await createLanceDataset(storage, table, { fileVersion });
      const reopened = await LanceDataset.open(storage, {
        enableUnstableFileVersion23: minor === 3,
      });
      const attrsField = reopened.schema.find((field) => field.name === 'attrs');
      assert.ok(attrsField);

      const rows = [];
      for await (const row of reopened.scanMapColumn(attrsField.id)) rows.push(row);
      assert.deepEqual(rows, [[{
        key: 'north',
        value: [
          {
            key: 'city',
            value: { items: [
              [
                { key: 'oak', value: 1 },
                { key: 'elm', value: 2 },
              ],
              null,
              [],
            ] },
          },
          { key: 'harbor', value: { items: [] } },
          { key: 'coast', value: { items: null } },
        ],
      }]]);
    }
  } finally {
    await rm(temporaryDirectory, { recursive: true, force: true });
  }
});
