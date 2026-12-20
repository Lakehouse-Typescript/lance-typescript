import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Int32, tableFromArrays, vectorFromArray } from 'apache-arrow';
import { appendLanceDataset, createLanceDataset, LanceDirectoryCatalogV1 } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

const rows = (values) => tableFromArrays({ id: vectorFromArray(values, new Int32()) });
const code = (lanceCode) => ({ lanceCode });

async function withRoot(run) {
  const root = await mkdtemp(join(tmpdir(), 'lance-catalog-v1-storage-'));
  try {
    await run(root, new NodeLanceStorage(root));
  } finally {
    await rm(root, { recursive: true, force: true });
  }
}

function storageView(storage, overrides = {}) {
  return {
    getRootUri: storage.getRootUri.bind(storage),
    list: storage.list.bind(storage),
    listRecursive: storage.listRecursive.bind(storage),
    open: storage.open.bind(storage),
    writeIfAbsent: storage.writeIfAbsent.bind(storage),
    deleteIfExists: storage.deleteIfExists.bind(storage),
    ...overrides,
  };
}

test('validates V1 catalog identifiers, cursors, versions, and declared tables', async () => {
  await withRoot(async (root, storage) => {
    const catalog = new LanceDirectoryCatalogV1(storage);
    for (const id of [undefined, [], [''], ['.'], ['..'], ['a/b'], ['a\\b'], ['a\0b'], ['a', 'b']]) {
      await assert.rejects(() => catalog.tableExists({ id }), code('INVALID_ARGUMENT'));
    }
    for (const request of [{ id: ['nested'] }, { limit: 0 }, { limit: 1.5 },
      { pageToken: 'v2:a' }, { pageToken: 'v1:%' }]) {
      await assert.rejects(() => catalog.listTables(request), code('INVALID_ARGUMENT'));
    }
    await catalog.declareTable({ id: ['éclair'] });
    await catalog.declareTable({ id: ['alpha'] });
    const first = await catalog.listTables({ limit: 1 });
    assert.deepEqual(first.tables, ['alpha']);
    assert.deepEqual(await catalog.listTables({ pageToken: first.pageToken }), { tables: ['éclair'] });
    assert.deepEqual(await catalog.listTables({ includeDeclared: false }), { tables: [] });
    assert.deepEqual(await catalog.tableExists({ id: ['missing'], version: 0n }), { exists: false });
    await assert.rejects(() => catalog.tableExists({ id: ['alpha'], version: 0n }), code('INVALID_ARGUMENT'));
    await assert.rejects(() => catalog.describeTable({ id: ['alpha'] }), code('NOT_FOUND'));
    await assert.rejects(() => catalog.describeTable({ id: ['alpha'], version: 0n }), code('INVALID_ARGUMENT'));
    await assert.rejects(() => catalog.describeTable({ id: ['alpha'], checkDeclared: true, loadDetailedMetadata: true }), code('NOT_FOUND'));
    await assert.rejects(() => catalog.describeTable({ id: ['alpha'], version: 1n, checkDeclared: true }), code('NOT_FOUND'));
    await assert.rejects(() => catalog.declareTable({ id: ['alpha'], location: 'elsewhere' }), code('INVALID_ARGUMENT'));

    const datasetStorage = new NodeLanceStorage(join(root, 'alpha.lance'));
    await createLanceDataset(datasetStorage, rows([1]));
    await appendLanceDataset(datasetStorage, rows([2]));
    const described = await catalog.describeTable({ id: ['alpha'], version: 1n, withTableUri: true, loadDetailedMetadata: true });
    assert.equal(described.version, 1n);
    assert.match(described.tableUri, /alpha\.lance$/u);
    assert.deepEqual(await catalog.tableExists({ id: ['alpha'], version: 2n }), { exists: true });
    assert.deepEqual(await catalog.tableExists({ id: ['alpha'], version: 3n }), { exists: false });
    await assert.rejects(() => catalog.describeTable({ id: ['alpha'], version: 3n }), code('NOT_FOUND'));
    await assert.rejects(() => catalog.declareTable({ id: ['alpha'] }), code('CONFLICT'));
    await assert.rejects(() => catalog.deregisterTable({ id: ['missing'] }), code('NOT_FOUND'));
  });
});

test('handles V1 reservation races and missing storage capabilities', async () => {
  await withRoot(async (_root, storage) => {
    const unsupported = new LanceDirectoryCatalogV1(storageView(storage, { listRecursive: undefined }));
    await assert.rejects(() => unsupported.listTables(), code('UNSUPPORTED_FEATURE'));
    await assert.rejects(() => unsupported.tableExists({ id: ['events'] }), code('UNSUPPORTED_FEATURE'));

    const lost = new LanceDirectoryCatalogV1(storageView(storage, { writeIfAbsent: async () => false }));
    await assert.rejects(() => lost.declareTable({ id: ['events'] }), code('CONFLICT'));
    const catalog = new LanceDirectoryCatalogV1(storage);
    await catalog.declareTable({ id: ['events'] });
    assert.deepEqual(await lost.declareTable({ id: ['events'] }), { location: 'events.lance' });

    const noUri = new LanceDirectoryCatalogV1(storageView(storage, { getRootUri: undefined }));
    await assert.rejects(() => noUri.describeTable({ id: ['events'], checkDeclared: true, withTableUri: true }), code('UNSUPPORTED_FEATURE'));
    const badUri = new LanceDirectoryCatalogV1(storageView(storage, { getRootUri: () => 'not a URI' }));
    await assert.rejects(() => badUri.describeTable({ id: ['events'], checkDeclared: true, withTableUri: true }), code('UNSUPPORTED_FEATURE'));
    assert.deepEqual(await noUri.dropTable({ id: ['events'] }), { id: ['events'], properties: null });
  });
});

test('validates V1 drop paths and reports storage failures without escaping the table', async () => {
  await withRoot(async (_root, storage) => {
    const catalog = new LanceDirectoryCatalogV1(storage);
    await catalog.declareTable({ id: ['events'] });
    const request = { id: ['events'] };
    await assert.rejects(() => new LanceDirectoryCatalogV1(storageView(storage, { deleteIfExists: undefined })).dropTable(request), code('UNSUPPORTED_FEATURE'));
    for (const invalidPath of ['events.lance/../other', 'events.lance//other', 'events.lance/a\\b', 'events.lance/a\0b']) {
      const invalid = new LanceDirectoryCatalogV1(storageView(storage, {
        async listRecursive(prefix) {
          const paths = await storage.listRecursive(prefix);
          return [...paths, invalidPath];
        },
      }));
      await assert.rejects(() => invalid.dropTable(request), code('IO_FAILURE'));
    }
    const failure = new Error('storage unavailable');
    const failing = new LanceDirectoryCatalogV1(storageView(storage, {
      async deleteIfExists() { throw failure; },
    }));
    await assert.rejects(() => failing.dropTable(request), (error) => error.lanceCode === 'IO_FAILURE' && error.cause === failure);
    assert.deepEqual(await catalog.tableExists(request), { exists: true });
    await catalog.deregisterTable(request);
    await catalog.dropTable(request);
    await assert.rejects(() => catalog.dropTable(request), code('NOT_FOUND'));
  });
});

test('handles V1 registration modes and marker deletion races', async () => {
  await withRoot(async (root, storage) => {
    const catalog = new LanceDirectoryCatalogV1(storage);
    const request = { id: ['events'], location: 'events.lance' };
    await assert.rejects(() => catalog.registerTable({ ...request, location: '../events' }), code('INVALID_ARGUMENT'));
    await assert.rejects(() => catalog.registerTable({ ...request, mode: 'skip' }), code('INVALID_ARGUMENT'));
    await assert.rejects(() => catalog.registerTable(request), code('NOT_FOUND'));
    await createLanceDataset(new NodeLanceStorage(join(root, request.location)), rows([1]));
    await assert.rejects(() => catalog.registerTable(request), code('CONFLICT'));
    assert.deepEqual(await catalog.registerTable({ ...request, mode: 'Over_write' }), { location: request.location, properties: null });
    await catalog.deregisterTable(request);
    const noDelete = new LanceDirectoryCatalogV1(storageView(storage, { deleteIfExists: undefined }));
    await assert.rejects(() => noDelete.registerTable(request), code('UNSUPPORTED_FEATURE'));
    const stillPresent = new LanceDirectoryCatalogV1(storageView(storage, { deleteIfExists: async () => false }));
    await assert.rejects(() => stillPresent.registerTable(request), code('CONFLICT'));
    const removedByAnother = new LanceDirectoryCatalogV1(storageView(storage, {
      async deleteIfExists(path) { await storage.deleteIfExists(path); return false; },
    }));
    await assert.rejects(() => removedByAnother.registerTable(request), code('CONFLICT'));
    await catalog.deregisterTable(request);
    assert.deepEqual(await removedByAnother.registerTable({ ...request, mode: 'overwrite' }), {
      location: request.location, properties: null,
    });
    assert.deepEqual(await catalog.tableExists({ id: request.id }), { exists: true });
  });
});
