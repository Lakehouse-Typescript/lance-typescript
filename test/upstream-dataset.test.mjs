import assert from 'node:assert/strict';
import { cp, mkdtemp, readFile, readdir, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { Bool, Int32, Int64, Table, Utf8, tableFromIPC, vectorFromArray } from 'apache-arrow';
import {
  appendLanceDataset,
  createLanceDataset,
  createLanceBTreeIndex,
  deleteLanceRows,
  LanceDataset,
  LanceQueryEngine,
} from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';
import { LanceFileReader } from '../dist/file/reader.js';

function fixture(version) {
  return fileURLToPath(new URL(`./fixtures/upstream-datasets/datasets/${version}/`, import.meta.url));
}

function rootIds(dataset) {
  return dataset.schema.filter((field) => field.parentId === -1).map((field) => field.id);
}

function nestedRow(batch, index) {
  const row = batch.get(index).toJSON();
  return {
    id: row.id,
    items: row.items === null ? null : Array.from(row.items),
    detail: row.detail === null ? null : row.detail.toJSON(),
    attrs: row.attrs === null ? null : row.attrs.toJSON(),
  };
}

function plainValue(value) {
  if (value === null || typeof value !== 'object') return value;
  if (typeof value.toJSON === 'function') return plainValue(value.toJSON());
  if (Array.isArray(value) || ArrayBuffer.isView(value) || typeof value[Symbol.iterator] === 'function') {
    return Array.from(value, plainValue);
  }
  return Object.fromEntries(Object.entries(value).map(([key, item]) => [key, plainValue(item)]));
}

function plainRows(batch) {
  return Array.from({ length: batch.numRows }, (_, row) => Object.fromEntries(
    batch.schema.fields.map((field, column) => [field.name, plainValue(batch.getChildAt(column).get(row))]),
  ));
}

test('scans scalar columns from upstream Lance 2.0, 2.1, and 2.2 tables', async () => {
  for (const version of ['v2.0', 'v2.1', 'v2.2']) {
    const dataset = await LanceDataset.open(new NodeLanceStorage(fixture(version)));
    assert.deepEqual(dataset.schema.map((field) => field.kind), ['leaf', 'leaf', 'leaf', 'leaf']);
    const rows = [];
    for await (const batch of dataset.scanBatches(rootIds(dataset), { batchSize: 2 })) {
      for (const row of batch) rows.push(row.toJSON());
    }
    assert.deepEqual(rows, [
      { id: 1, name: 'oak', active: true, total: 9007199254740993n },
      { id: 2, name: null, active: null, total: null },
      { id: 3, name: 'élm', active: false, total: -7n },
    ], version);
  }
});

test('scans and selects upstream nested columns with leaf-only file mappings', async () => {
  const expected = [
    { id: 1, items: [1, null], detail: { city: 'Oslo', score: 1 }, attrs: { a: 1, b: null } },
    { id: 2, items: null, detail: null, attrs: null },
    { id: 3, items: [], detail: { city: null, score: 3 }, attrs: {} },
    { id: 4, items: [3], detail: { city: 'Lima', score: null }, attrs: { c: 3 } },
  ];
  for (const version of ['v2.2-nested', 'v2.2-detail-first', 'v2.2-attrs-first', 'v2.2-items-first']) {
    const dataset = await LanceDataset.open(new NodeLanceStorage(fixture(version)));
    const rows = [];
    for await (const batch of dataset.scanBatches(rootIds(dataset), { batchSizeBytes: 64 })) {
      for (let index = 0; index < batch.numRows; index += 1) rows.push(nestedRow(batch, index));
    }
    assert.deepEqual(rows, expected, version);

    const selected = await dataset.take([3n, 0n, 2n, 1n, 0n], rootIds(dataset));
    assert.deepEqual(
      Array.from({ length: selected.numRows }, (_, index) => nestedRow(selected, index)),
      [expected[3], expected[0], expected[2], expected[1], expected[0]],
      version,
    );
  }
});

test('reads upstream nested Struct, List of Struct, and Map of Struct pages', async () => {
  const expected = [
    {
      events: [{ a: 1, b: 'x' }, null],
      detail: { a: 1, nested: { b: 'x', c: 2n } },
      group: { a: 1, items: [1, null] },
      properties: { x: { a: 1, b: 'x' }, y: null },
    },
    { events: null, detail: null, group: null, properties: null },
    { events: [], detail: { a: null, nested: null }, group: { a: null, items: null }, properties: {} },
    {
      events: [{ a: null, b: 'y' }],
      detail: { a: 2, nested: { b: null, c: 3n } },
      group: { a: 2, items: [] },
      properties: { z: { a: null, b: 'y' } },
    },
  ];
  for (const version of ['v2.1-complex', 'v2.2-complex']) {
    const dataset = await LanceDataset.open(new NodeLanceStorage(fixture(version)));
    const expectedRows = version === 'v2.2-complex'
      ? expected
      : expected.map(({ events, detail, group }) => ({ events, detail, group }));
    const rows = [];
    for await (const batch of dataset.scanBatches(rootIds(dataset), { batchSize: 2 })) {
      rows.push(...plainRows(batch));
    }
    assert.deepEqual(rows, expectedRows, version);
    const selected = await dataset.take([3n, 0n, 1n, 2n, 0n], rootIds(dataset));
    assert.deepEqual(plainRows(selected), [3, 0, 1, 2, 0].map((index) => expectedRows[index]), version);
  }
});

test('reads nested FixedSizeLists from upstream stable file versions', async () => {
  const expected = [
    [[1, null], [0, 1]], null, [[2, 3], null], [[4, 5], [6, 7]],
  ];
  for (const version of ['v2.0-fixed', 'v2.1-fixed', 'v2.2-fixed']) {
    const dataset = await LanceDataset.open(new NodeLanceStorage(fixture(version)));
    const values = [];
    for await (const batch of dataset.scanBatches(rootIds(dataset))) {
      const column = batch.getChildAt(0);
      for (let index = 0; index < column.length; index += 1) values.push(plainValue(column.get(index)));
    }
    assert.deepEqual(values, expected, version);
    const selected = await dataset.take([3n, 0n, 2n, 1n, 0n], rootIds(dataset));
    assert.deepEqual(
      Array.from(selected.getChildAt(0), plainValue),
      [3, 0, 2, 1, 0].map((index) => expected[index]),
      version,
    );
  }
});

test('selects nested Lists inside Structs in Lance 2.0 files', async () => {
  const bytes = await readFile(new URL('./fixtures/upstream-datasets/datasets/v2.0-struct-list.arrow', import.meta.url));
  const expected = plainRows(tableFromIPC(bytes));
  const dataset = await LanceDataset.open(new NodeLanceStorage(fixture('v2.0-struct-list')));
  const rows = [];
  for await (const batch of dataset.scanBatches(rootIds(dataset))) rows.push(...plainRows(batch));
  assert.deepEqual(rows, expected);
  const indices = [3, 0, 1, 2, 0];
  const selected = await dataset.take(indices.map(BigInt), rootIds(dataset));
  assert.deepEqual(plainRows(selected), indices.map((index) => expected[index]));
});

test('selects legacy Lists, nested Lists, and all-valid Struct items by page', async () => {
  const bytes = await readFile(new URL('./fixtures/upstream-datasets/datasets/v2.0-lists.arrow', import.meta.url));
  const expected = plainRows(tableFromIPC(bytes));
  const dataset = await LanceDataset.open(new NodeLanceStorage(fixture('v2.0-lists')));
  const indices = [4, 0, 2, 1, 3, 0];
  for (const fieldId of rootIds(dataset)) {
    const field = dataset.schema.find((candidate) => candidate.id === fieldId);
    const selected = await dataset.take(indices.map(BigInt), [fieldId]);
    const values = Array.from(selected.getChildAt(0), plainValue);
    assert.deepEqual(values, indices.map((index) => expected[index][field.name]), field.name);
  }
});

test('selects a Lance 2.0 Struct and its List through marker columns', async () => {
  const reference = tableFromIPC(await readFile(new URL('./fixtures/upstream-datasets/datasets/v2.0-lists.arrow', import.meta.url)));
  const dataset = await LanceDataset.open(new NodeLanceStorage(fixture('v2.0-lists')));
  const group = dataset.schema.find((field) => field.name === 'group' && field.parentId === -1);
  const expected = plainRows(reference).map((row) => row.group);
  const scan = dataset.scanFieldValues;
  dataset.scanFieldValues = () => { throw new Error('Selection should use the physical marker columns'); };
  try {
    const indices = [4, 0, 2, 1, 0];
    const selected = await dataset.take(indices.map(BigInt), [group.id]);
    assert.deepEqual(Array.from(selected.getChildAt(0), plainValue), indices.map((index) => expected[index]));
  } finally {
    dataset.scanFieldValues = scan;
  }
});

test('reads RLE-compressed upstream structural levels', async () => {
  const bytes = await readFile(new URL('./fixtures/upstream-datasets/datasets/v2.2-rle.arrow', import.meta.url));
  const expected = plainRows(tableFromIPC(bytes));
  const dataset = await LanceDataset.open(new NodeLanceStorage(fixture('v2.2-rle')));
  const rows = [];
  for await (const batch of dataset.scanBatches(rootIds(dataset), { batchSize: 13 })) {
    rows.push(...plainRows(batch));
  }
  assert.deepEqual(rows, expected);
  const indices = [63, 0, 17, 33, 1, 17];
  const selected = await dataset.take(indices.map(BigInt), rootIds(dataset));
  assert.deepEqual(plainRows(selected), indices.map((index) => expected[index]));
});

test('writes nullable Struct values inside Lists and Maps from Arrow IPC', async () => {
  const bytes = await readFile(new URL('./fixtures/upstream-datasets/datasets/v2.2-rle.arrow', import.meta.url));
  const input = tableFromIPC(bytes);
  const expected = plainRows(input);
  const directory = await mkdtemp(join(tmpdir(), 'lance-nested-write-'));
  try {
    const storage = new NodeLanceStorage(join(directory, 'table'));
    await createLanceDataset(storage, input);
    const dataset = await appendLanceDataset(storage, input);
    const rows = [];
    for await (const batch of dataset.scanBatches(rootIds(dataset))) rows.push(...plainRows(batch));
    assert.deepEqual(rows, [...expected, ...expected]);
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});

test('reads and writes non-nullable Lists masked by nullable Structs', async () => {
  const bytes = await readFile(new URL('./fixtures/upstream-datasets/datasets/v2.2-masked-list.arrow', import.meta.url));
  const input = tableFromIPC(bytes);
  const expected = plainRows(input);
  const upstream = await LanceDataset.open(new NodeLanceStorage(fixture('v2.2-masked-list')));
  const directory = await mkdtemp(join(tmpdir(), 'lance-masked-list-'));
  try {
    const storage = new NodeLanceStorage(join(directory, 'table'));
    const written = await createLanceDataset(storage, input);
    for (const dataset of [upstream, written]) {
      const rows = [];
      for await (const batch of dataset.scanBatches(rootIds(dataset))) rows.push(...plainRows(batch));
      assert.deepEqual(rows, expected);
      const indices = [4, 0, 2, 1, 3, 0];
      const selected = await dataset.take(indices.map(BigInt), rootIds(dataset));
      assert.deepEqual(plainRows(selected), indices.map((index) => expected[index]));
    }
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});

test('reads and writes Maps nested in Lists and nullable Structs', async () => {
  const bytes = await readFile(new URL('./fixtures/upstream-datasets/datasets/v2.2-nested-maps.arrow', import.meta.url));
  const input = tableFromIPC(bytes);
  const expected = plainRows(input);
  const upstream = await LanceDataset.open(new NodeLanceStorage(fixture('v2.2-nested-maps')));
  const directory = await mkdtemp(join(tmpdir(), 'lance-nested-maps-'));
  try {
    const written = await createLanceDataset(new NodeLanceStorage(join(directory, 'table')), input);
    for (const dataset of [upstream, written]) {
      const rows = [];
      for await (const batch of dataset.scanBatches(rootIds(dataset))) rows.push(...plainRows(batch));
      assert.deepEqual(rows, expected);
      const indices = [3, 0, 1, 2, 0];
      const selected = await dataset.take(indices.map(BigInt), rootIds(dataset));
      assert.deepEqual(plainRows(selected), indices.map((index) => expected[index]));
    }
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});

for (const name of ['v2.2-shapes', 'v2.3-shapes']) {
  test(`reads and selects interleaved nested shapes from ${name}`, async () => {
    const reference = tableFromIPC(await readFile(new URL(`./fixtures/upstream-datasets/datasets/${name}.arrow`, import.meta.url)));
    const dataset = await LanceDataset.open(new NodeLanceStorage(fixture(name)), { enableUnstableFileVersion23: name === 'v2.3-shapes' });
    const expected = plainRows(reference);
    const fields = rootIds(dataset);
    const scanned = [];
    for await (const batch of dataset.scanBatches(fields, { batchSize: 5 })) scanned.push(...plainRows(batch));
    assert.deepEqual(scanned, expected);
    const indices = [15, 0, 7, 3, 15, 1];
    const selected = await dataset.take(indices.map(BigInt), fields);
    assert.deepEqual(plainRows(selected), indices.map((index) => expected[index]));
    for (const id of fields) {
      const field = dataset.schema.find((candidate) => candidate.id === id);
      const projected = await dataset.take(indices.map(BigInt), [id]);
      assert.deepEqual(Array.from(projected.getChildAt(0), plainValue), indices.map((index) => expected[index][field.name]), field.name);
    }
  });
}

for (const name of ['v2.3-empty-lists', 'v2.3-masked-fixed', 'v2.3-masked-struct']) {
  test(`reads upstream ${name} with masked sparse domains`, async () => {
    const reference = tableFromIPC(await readFile(new URL(`./fixtures/upstream-datasets/datasets/${name}.arrow`, import.meta.url)));
    const dataset = await LanceDataset.open(new NodeLanceStorage(fixture(name)), { enableUnstableFileVersion23: true });
    const expected = plainRows(reference);
    const fields = rootIds(dataset);
    const scanned = [];
    for await (const batch of dataset.scanBatches(fields)) scanned.push(...plainRows(batch));
    assert.deepEqual(scanned, expected);
    const indices = [expected.length - 1, 0, 1, 0];
    const selected = await dataset.take(indices.map(BigInt), fields);
    assert.deepEqual(plainRows(selected), indices.map((index) => expected[index]));
  });
}

for (const name of ['v2.2-masked-fields', 'v2.2-masked-struct', 'v2.2-constant-levels']) {
  test(`reads and writes ${name} structural levels`, async () => {
    const bytes = await readFile(new URL(`./fixtures/upstream-datasets/datasets/${name}.arrow`, import.meta.url));
    const input = tableFromIPC(bytes);
    const expected = plainRows(input);
    const upstream = await LanceDataset.open(new NodeLanceStorage(fixture(name)));
    const directory = await mkdtemp(join(tmpdir(), 'lance-levels-'));
    try {
      const written = await createLanceDataset(new NodeLanceStorage(join(directory, 'table')), input);
      if (name === 'v2.2-masked-struct') {
        const dataDirectory = join(directory, 'table', 'data');
        const [file] = await readdir(dataDirectory);
        const reader = await LanceFileReader.open(await readFile(join(dataDirectory, file)));
        const columnIndex = reader.schema.fields.filter((field) => field.kind === 'leaf')
          .findIndex((field) => field.name === 'nullable_value');
        assert.ok(columnIndex >= 0);
        const column = await reader.readColumn(columnIndex);
        const page = await reader.decodePrimitiveColumnLevelsPage(columnIndex, 0, column.pages[0], 'int32');
        assert.deepEqual(page.layers, [3, 1, 1]);
      }
      for (const dataset of [upstream, written]) {
        const rows = [];
        for await (const batch of dataset.scanBatches(rootIds(dataset))) rows.push(...plainRows(batch));
        assert.deepEqual(rows, expected);
        const indices = [expected.length - 1, 0, 1, 2, 0];
        const selected = await dataset.take(indices.map(BigInt), rootIds(dataset));
        assert.deepEqual(plainRows(selected), indices.map((index) => expected[index]));
      }
    } finally {
      await rm(directory, { recursive: true, force: true });
    }
  });
}

test('appends, deletes, indexes, and queries an upstream table', async () => {
  const temporaryDirectory = await mkdtemp(join(tmpdir(), 'lance-upstream-mutations-'));
  try {
    const path = join(temporaryDirectory, 'table');
    await cp(fixture('v2.2'), path, { recursive: true });
    const storage = new NodeLanceStorage(path);
    const added = new Table({
      id: vectorFromArray([4], new Int32()),
      name: vectorFromArray(['ash'], new Utf8()),
      active: vectorFromArray([true], new Bool()),
      total: vectorFromArray([123n], new Int64()),
    });
    const appended = await appendLanceDataset(storage, added);
    assert.equal(await appended.countRows(), 4n);
    const deleted = await deleteLanceRows(storage, [{ fragmentId: 0n, rowOffsets: [1] }]);
    assert.equal(await deleted.countRows(), 3n);
    const id = deleted.schema.find((field) => field.name === 'id');
    assert.ok(id);
    const indexed = await createLanceBTreeIndex(storage, id.id);
    const rows = [];
    for await (const batch of indexed.scanBatches([id.id], {
      predicate: { fieldId: id.id, operator: 'gte', value: 3 },
    })) {
      for (const row of batch) rows.push(row.toJSON());
    }
    assert.deepEqual(rows, [{ id: 3 }, { id: 4 }]);

    const engine = new LanceQueryEngine().registerTable('items', indexed);
    const result = await engine.query('SELECT id FROM items WHERE id >= 3 ORDER BY id DESC');
    assert.deepEqual(Array.from(result, (row) => row.toJSON()), [{ id: 4 }, { id: 3 }]);
  } finally {
    await rm(temporaryDirectory, { recursive: true, force: true });
  }
});
