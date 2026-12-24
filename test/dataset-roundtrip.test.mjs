import assert from 'node:assert/strict';
import { mkdir, mkdtemp, readFile, rm, symlink, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import {
  Field,
  FixedSizeList,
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
import {
  appendLanceDataset,
  createLanceBranch,
  createLanceDataset,
  deleteLanceRows,
  LanceFileReader,
  LanceDataset,
  listLanceBranches,
} from '../dist/index.js';
import { primitivePhysicalColumnFields } from '../dist/file/primitive-writer.js';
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
    const labelField = reopened.schema.find((field) => field.name === 'label');
    assert.ok(labelField);
    const labels = [];
    for await (const label of reopened.scanPrimitiveColumn(labelField.id)) labels.push(label);
    assert.deepEqual(labels, ['oak', 'elm', 'ash']);

    const webStorage = new FetchLanceStorage('https://storage.example/table/', { list: async () => [] });
    assert.ok(webStorage instanceof FetchLanceStorage);
    await assert.rejects(
      () => webStorage.openBasePath('http://169.254.169.254/latest/', 'meta-data'),
      /outside the storage root/u,
    );

    const externalStorage = new FetchLanceStorage('https://storage.example/table/', {
      list: async () => [],
      allowedExternalBasePaths: ['https://objects.example/datasets/'],
      fetch: async (_url, init) => {
        assert.equal(init?.redirect, 'error');
        return new Response(null, { status: 200, headers: { 'content-length': '7' } });
      },
    });
    const externalFile = await externalStorage.openBasePath(
      'https://objects.example/datasets/one/',
      'manifest.lance',
    );
    assert.equal(externalFile.size, 7n);
    await assert.rejects(
      () => externalStorage.openBasePath('https://objects.example/private/', 'manifest.lance'),
      /outside the storage root/u,
    );
  } finally {
    await rm(temporaryDirectory, { recursive: true, force: true });
  }
});

test('returns List and FixedSizeList fields in Arrow batches', async () => {
  const itemsType = new List(new Field('item', new Int32(), true));
  const pairType = new FixedSizeList(2, new Field('item', new Int32(), true));
  const itemsField = new Field('items', itemsType, true);
  const pairField = new Field('pair', pairType, true);
  const itemValues = [[1, 2], null, [], [3, null]];
  const pairValues = [[10, 20], null, [30, null], [40, 50]];
  const items = vectorFromArray(itemValues, itemsType);
  const pairs = vectorFromArray(pairValues, pairType);
  const schema = new Schema([itemsField, pairField]);
  const data = makeData({
    type: new Struct([itemsField, pairField]),
    length: items.length,
    children: [items.data[0], pairs.data[0]],
  });
  const table = new Table(new RecordBatch(schema, data));
  const temporaryDirectory = await mkdtemp(join(tmpdir(), 'lance-arrow-list-scan-'));
  try {
    const storage = new NodeLanceStorage(join(temporaryDirectory, 'table'));
    await createLanceDataset(storage, table);
    const reopened = await LanceDataset.open(storage);
    const storedItemsField = reopened.schema.find((field) => field.name === 'items');
    const storedPairField = reopened.schema.find((field) => field.name === 'pair');
    assert.ok(storedItemsField);
    assert.ok(storedPairField);

    const scannedItems = [];
    const scannedPairs = [];
    for await (const batch of reopened.scanBatches([storedItemsField.id, storedPairField.id], { batchSize: 2 })) {
      const itemsColumn = batch.getChildAt(0);
      const pairsColumn = batch.getChildAt(1);
      assert.ok(itemsColumn);
      assert.ok(pairsColumn);
      for (let row = 0; row < batch.numRows; row += 1) {
        const itemRow = itemsColumn.get(row);
        const pairRow = pairsColumn.get(row);
        scannedItems.push(itemRow === null ? null : Array.from(itemRow));
        scannedPairs.push(pairRow === null ? null : Array.from(pairRow));
      }
    }
    assert.deepEqual(scannedItems, itemValues);
    assert.deepEqual(scannedPairs, pairValues);
  } finally {
    await rm(temporaryDirectory, { recursive: true, force: true });
  }
});

test('restricts local reads to the storage root and explicitly allowed roots', async () => {
  const temporaryDirectory = await mkdtemp(join(tmpdir(), 'lance-path-policy-'));
  try {
    const storageRoot = join(temporaryDirectory, 'table');
    const externalRoot = join(temporaryDirectory, 'external');
    await mkdir(storageRoot, { recursive: true });
    await mkdir(externalRoot, { recursive: true });
    await writeFile(join(externalRoot, 'fixture.bin'), Uint8Array.of(1, 2, 3));

    const storage = new NodeLanceStorage(storageRoot);
    await assert.rejects(
      () => storage.openBasePath(externalRoot, 'fixture.bin'),
      /outside the storage root/u,
    );
    await symlink(join(externalRoot, 'fixture.bin'), join(storageRoot, 'external-link.bin'));
    await assert.rejects(
      () => storage.open('external-link.bin'),
      /Resolved file is outside the storage root/u,
    );
    await assert.rejects(
      () => storage.open('../external/fixture.bin'),
      /Storage path escapes its root/u,
    );

    const allowedStorage = new NodeLanceStorage(storageRoot, {
      allowedExternalBasePaths: [externalRoot],
    });
    const file = await allowedStorage.openBasePath(externalRoot, 'fixture.bin');
    try {
      assert.deepEqual(await file.read(0n, 3), Uint8Array.of(1, 2, 3));
    } finally {
      await file.close?.();
    }
  } finally {
    await rm(temporaryDirectory, { recursive: true, force: true });
  }
});

test('reads upstream Lance 2.0, 2.1, and 2.2 file fixtures', async () => {
  const fixtures = [
    { file: 'v2_0.lance', minor: 0, rows: 4097 },
    { file: 'v2_0_self_described.lance', minor: 0, rows: 257 },
    { file: 'v2_1.lance', minor: 1, rows: 4097 },
    { file: 'v2_2.lance', minor: 2, rows: 4097 },
  ];
  for (const fixture of fixtures) {
    const bytes = new Uint8Array(await readFile(new URL(`./fixtures/upstream-lance/${fixture.file}`, import.meta.url)));
    const reader = await LanceFileReader.open(bytes);
    assert.deepEqual(reader.version, { major: 2, minor: fixture.minor });
    assert.equal(reader.numRows, BigInt(fixture.rows));

    const physicalFields = primitivePhysicalColumnFields(reader.schema);
    const idField = reader.schema.fields.find((field) => field.parentId === -1 && field.name === 'id');
    const nameField = reader.schema.fields.find((field) => field.parentId === -1 && field.name === 'name');
    assert.ok(idField);
    assert.ok(nameField);
    const idColumn = physicalFields.findIndex((field) => field.id === idField.id);
    const nameColumn = physicalFields.findIndex((field) => field.id === nameField.id);
    assert.ok(idColumn >= 0);
    assert.ok(nameColumn >= 0);

    const ids = [];
    for await (const value of reader.streamPrimitiveColumn(idColumn, 'int32')) ids.push(value);
    assert.equal(ids.length, fixture.rows);
    assert.deepEqual(ids.slice(0, 5), [0, 1, 2, 3, 4]);
    assert.equal(ids.at(-1), fixture.rows - 1);

    const names = [];
    for await (const value of reader.streamPrimitiveColumn(nameColumn, 'string')) names.push(value);
    assert.equal(names.length, fixture.rows);
    assert.deepEqual(names.slice(0, 10), Array.from({ length: 10 }, (_, index) =>
      index % 7 === 0 ? null : `value-${String(index).padStart(4, '0')}-deterministic-fixture`));

    const categoryField = reader.schema.fields.find((field) => field.name === 'category');
    if (categoryField !== undefined) {
      const categoryColumn = fixture.minor === 0
        ? categoryField.id
        : physicalFields.findIndex((field) => field.id === categoryField.id);
      assert.ok(categoryColumn >= 0);
      const categories = [];
      for await (const value of reader.streamPrimitiveColumn(categoryColumn, categoryField.logicalType)) {
        categories.push(value);
      }
      const expectedCategories = Array.from({ length: fixture.rows }, (_, index) =>
        index % 13 === 0 ? null : ['red', 'green', 'blue'][index % 3]);
      assert.equal(categories.length, fixture.rows);
      for (let index = 0; index < fixture.rows; index += 1) {
        assert.equal(categories[index], expectedCategories[index], `category row ${index}`);
      }
    }

    if (fixture.minor >= 1) {
      const itemField = physicalFields.find((field) => field.name === 'item');
      assert.ok(itemField);
      const itemColumn = physicalFields.findIndex((field) => field.id === itemField.id);
      assert.ok(itemColumn >= 0);
      const lists = [];
      for await (const page of reader.streamPrimitiveColumnLevels(itemColumn, itemField.logicalType)) {
        for (const item of page.items) {
          if (item.repetitionLevel === 1) {
            lists.push(item.definitionLevel > 1 ? null : []);
          }
          if (item.value !== undefined) {
            const current = lists.at(-1);
            assert.ok(Array.isArray(current));
            current.push(item.value);
          }
        }
      }
      const expectedLists = Array.from({ length: fixture.rows }, (_, index) =>
        index % 11 === 0 ? null : [index, index % 5 === 0 ? null : index * 2, index * 3]);
      assert.equal(lists.length, fixture.rows);
      for (let index = 0; index < fixture.rows; index += 1) {
        assert.deepEqual(lists[index], expectedLists[index], `List row ${index}`);
      }
    }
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

test('creates and opens a shallow branch with the source rows', async () => {
  const temporaryDirectory = await mkdtemp(join(tmpdir(), 'lance-branch-'));
  try {
    const storage = new NodeLanceStorage(join(temporaryDirectory, 'table'));
    await createLanceDataset(storage, tableFromArrays({ id: [1, 2], label: ['oak', 'elm'] }));

    const branch = await createLanceBranch(storage, 'feature/search');
    assert.equal(await branch.countRows(), 2n);
    const branches = await listLanceBranches(storage);
    assert.deepEqual(branches.map((entry) => entry.name), ['feature/search']);

    const reopened = await LanceDataset.open(storage, { branch: 'feature/search' });
    assert.equal(await reopened.countRows(), 2n);
  } finally {
    await rm(temporaryDirectory, { recursive: true, force: true });
  }
});

test('clears the branch reference when shallow branch publication fails', async () => {
  const temporaryDirectory = await mkdtemp(join(tmpdir(), 'lance-branch-failure-'));
  try {
    const storage = new NodeLanceStorage(join(temporaryDirectory, 'table'));
    await createLanceDataset(storage, tableFromArrays({ id: [1], label: ['oak'] }));
    const failingStorage = new Proxy(storage, {
      get(target, property) {
        if (property === 'writeIfAbsent') {
          return async (path, contents) => {
            if (path.startsWith('tree/failed/_versions/')) {
              throw new Error('injected manifest publication failure');
            }
            return target.writeIfAbsent(path, contents);
          };
        }
        const value = Reflect.get(target, property, target);
        return typeof value === 'function' ? value.bind(target) : value;
      },
    });

    await assert.rejects(
      () => createLanceBranch(failingStorage, 'failed'),
      /injected manifest publication failure/u,
    );
    assert.deepEqual(await listLanceBranches(storage), []);
    assert.deepEqual(await storage.list('tree/failed/_versions'), []);
    assert.deepEqual(await storage.list('tree/failed/_transactions'), []);

    let rejectManifestRead = true;
    const openFailingStorage = new Proxy(storage, {
      get(target, property) {
        if (property === 'open') {
          return async (path) => {
            if (rejectManifestRead && path.startsWith('tree/failed/_versions/')) {
              rejectManifestRead = false;
              throw new Error('injected branch manifest read failure');
            }
            return target.open(path);
          };
        }
        const value = Reflect.get(target, property, target);
        return typeof value === 'function' ? value.bind(target) : value;
      },
    });
    await assert.rejects(
      () => createLanceBranch(openFailingStorage, 'failed'),
      /injected branch manifest read failure/u,
    );
    assert.deepEqual(await listLanceBranches(storage), []);
    assert.deepEqual(await storage.list('tree/failed/_versions'), []);
    assert.deepEqual(await storage.list('tree/failed/_transactions'), []);

    const retried = await createLanceBranch(storage, 'failed');
    assert.equal(await retried.countRows(), 1n);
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

test('fragment batches isolate snapshot data and respect deletions and predicates', async t => {
  const path = await mkdtemp(join(tmpdir(), 'lance-fragment-'));
  t.after(() => rm(path, {recursive: true, force: true}));
  const storage = new NodeLanceStorage(path);
  const data = ids => new Table({id: vectorFromArray(ids, new Int32())});
  const first = await createLanceDataset(storage, data([1, 2, 3]));
  const appended = await appendLanceDataset(storage, data([4, 5]));
  const [a, b] = appended.manifest.fragments;
  await deleteLanceRows(storage, [{fragmentId: a.id, rowOffsets: [1]}]);
  const latest = await LanceDataset.open(storage);
  const fieldId = first.schema[0].id;
  async function read(dataset, fragment, options = {}) {
    const rows = [];
    for await (const batch of dataset.scanFragmentBatches(fragment.id, [fieldId], {batchSize: 1, ...options})) {
      rows.push(...batch.getChild('id'));
    }
    return rows;
  }
  assert.deepEqual(await read(first, a), [1, 2, 3]);
  assert.deepEqual(await read(latest, a), [1, 3]);
  assert.deepEqual(await read(latest, b, {predicate: {fieldId, operator: 'gt', value: 4}}), [5]);
  await assert.rejects(read(first, b), /no fragment id/);
  await assert.rejects(read(latest, a, {signal: AbortSignal.abort()}), {name: 'AbortError'});
});
