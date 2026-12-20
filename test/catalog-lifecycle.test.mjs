import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Int32, tableFromArrays, vectorFromArray } from 'apache-arrow';
import { appendLanceDataset, createLanceDataset, LanceDirectoryCatalogV1, LanceDirectoryCatalogV2 } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

const rows = (values) => tableFromArrays({ id: vectorFromArray(values, new Int32()) });

async function withRoot(run) {
  const root = await mkdtemp(join(tmpdir(), 'lance-catalog-lifecycle-'));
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
    mutateIfUnchanged: storage.mutateIfUnchanged.bind(storage),
    deleteIfExists: storage.deleteIfExists.bind(storage),
    ...overrides,
  };
}

test('coordinates discovered and manifest-backed root tables across their lifecycle', async () => {
  await withRoot(async (root, storage) => {
    const legacy = new LanceDirectoryCatalogV1(storage);
    const catalog = new LanceDirectoryCatalogV2(storage);
    const legacyLocation = (await legacy.declareTable({ id: ['legacy'] })).location;
    await createLanceDataset(new NodeLanceStorage(join(root, legacyLocation)), rows([1, 2]));
    const managedLocation = (await catalog.declareTable({ id: ['managed'] })).location;
    assert.equal(managedLocation, 'managed.lance');
    assert.deepEqual(await catalog.describeTable({ id: ['managed'], checkDeclared: true }), {
      location: managedLocation, isOnlyDeclared: true,
    });
    await assert.rejects(() => catalog.describeTable({ id: ['managed'] }), { lanceCode: 'NOT_FOUND' });
    const managed = new NodeLanceStorage(join(root, managedLocation));
    await createLanceDataset(managed, rows([3]));
    await appendLanceDataset(managed, rows([4]));
    await catalog.declareTable({ id: ['pending'] });

    assert.deepEqual(await catalog.listTables({ includeDeclared: false }), { tables: ['legacy', 'managed'] });
    const first = await catalog.listTables({ limit: 1 });
    assert.deepEqual(first.tables, ['legacy']);
    const second = await catalog.listTables({ limit: 1, pageToken: first.pageToken });
    assert.deepEqual(second.tables, ['managed']);
    assert.deepEqual(await catalog.listTables({ pageToken: second.pageToken }), { tables: ['pending'] });
    assert.deepEqual(await catalog.tableExists({ id: ['managed'], version: 2n }), { exists: true });
    assert.deepEqual(await catalog.tableExists({ id: ['managed'], version: 3n }), { exists: false });
    const described = await catalog.describeTable({ id: ['managed'], version: 1n, withTableUri: true, loadDetailedMetadata: true });
    assert.equal(described.version, 1n);
    assert.equal(described.isOnlyDeclared, false);
    assert.match(described.tableUri, /managed\.lance$/u);
    assert.equal((await catalog.describeTable({ id: ['legacy'], loadDetailedMetadata: true })).version, 1n);
    await assert.rejects(() => catalog.describeTable({ id: ['managed'], version: 3n }), { lanceCode: 'NOT_FOUND' });
    await assert.rejects(() => catalog.declareTable({ id: ['legacy'] }), { lanceCode: 'CONFLICT' });
    await assert.rejects(() => catalog.registerTable({ id: ['legacy'], location: managedLocation }), { lanceCode: 'CONFLICT' });

    await catalog.deregisterTable({ id: ['managed'] });
    assert.deepEqual(await catalog.tableExists({ id: ['managed'] }), { exists: false });
    assert.deepEqual(await catalog.registerTable({ id: ['managed'], location: managedLocation }), {
      location: managedLocation, properties: null,
    });
    await catalog.deregisterTable({ id: ['legacy'] });
    assert.deepEqual(await catalog.tableExists({ id: ['legacy'] }), { exists: false });
    await catalog.registerTable({ id: ['legacy'], location: legacyLocation });
    assert.deepEqual(await catalog.tableExists({ id: ['legacy'] }), { exists: true });
    const dropped = await catalog.dropTable({ id: ['managed'] });
    assert.deepEqual(dropped.id, ['managed']);
    assert.deepEqual(await catalog.tableExists({ id: ['managed'] }), { exists: false });
    assert.deepEqual(await storage.listRecursive(managedLocation), []);
  });
});

test('pages nested namespaces and validates identifiers, modes, and versions', async () => {
  await withRoot(async (_root, storage) => {
    const catalog = new LanceDirectoryCatalogV2(storage, { directoryListingEnabled: false });
    assert.deepEqual(await catalog.namespaceExists({}), { exists: true });
    assert.deepEqual(await catalog.describeNamespace({}), { properties: {} });
    for (const name of ['beta', 'alpha', 'éclair']) await catalog.createNamespace({ id: [name] });
    await catalog.createNamespace({ id: ['alpha', 'child'], properties: { owner: 'data' } });
    const first = await catalog.listNamespaces({ limit: 2 });
    assert.deepEqual(first.namespaces, ['alpha', 'beta']);
    assert.deepEqual(await catalog.listNamespaces({ pageToken: first.pageToken }), { namespaces: ['éclair'] });
    assert.deepEqual(await catalog.listNamespaces({ id: ['alpha'] }), { namespaces: ['child'] });
    await assert.rejects(() => catalog.createNamespace({ id: ['absent', 'child'] }), { lanceCode: 'NOT_FOUND' });
    await assert.rejects(() => catalog.describeNamespace({ id: ['absent'] }), { lanceCode: 'NOT_FOUND' });
    await assert.rejects(() => catalog.listTables({ id: ['absent'] }), { lanceCode: 'NOT_FOUND' });
    assert.deepEqual(await catalog.tableExists({ id: ['absent', 'table'] }), { exists: false });
    await assert.rejects(() => catalog.dropNamespace({ id: ['absent'] }), { lanceCode: 'NOT_FOUND' });
    for (const request of [
      { id: [] }, { id: ['__manifest'] }, { id: ['a$b'] }, { id: ['../bad'] },
      { id: ['bad'], mode: 'other' }, { id: ['bad'], properties: [] },
      { id: ['bad'], properties: { owner: 12 } },
    ]) await assert.rejects(() => catalog.createNamespace(request), { lanceCode: 'INVALID_ARGUMENT' });
    for (const request of [{ limit: 0 }, { limit: 1.5 }, { pageToken: 'v2:%' }]) {
      await assert.rejects(() => catalog.listNamespaces(request), { lanceCode: 'INVALID_ARGUMENT' });
    }
    await assert.rejects(() => catalog.dropNamespace({ id: ['alpha'], behavior: 'other' }), { lanceCode: 'INVALID_ARGUMENT' });
    await assert.rejects(() => catalog.dropNamespace({ id: ['alpha'], mode: 'other' }), { lanceCode: 'INVALID_ARGUMENT' });
    await assert.rejects(() => catalog.tableExists({ id: ['alpha', 'table'], version: 0n }), { lanceCode: 'INVALID_ARGUMENT' });
    await assert.rejects(() => catalog.describeTable({ id: ['alpha', 'table'], version: 0n }), { lanceCode: 'INVALID_ARGUMENT' });
    await assert.rejects(() => catalog.deregisterTable({ id: ['alpha', 'missing'] }), { lanceCode: 'NOT_FOUND' });
    await assert.rejects(() => catalog.dropTable({ id: ['alpha', 'missing'] }), { lanceCode: 'NOT_FOUND' });
    await catalog.dropNamespace({ id: ['alpha'], behavior: 'Cascade' });
    assert.deepEqual(await catalog.namespaceExists({ id: ['alpha', 'child'] }), { exists: false });
  });
});

test('preserves catalog entries when deletion is unsupported and reports partial storage failures', async () => {
  await withRoot(async (_root, storage) => {
    const catalog = new LanceDirectoryCatalogV2(storage, { directoryListingEnabled: false });
    await catalog.createNamespace({ id: ['team'] });
    const { location } = await catalog.declareTable({ id: ['team', 'events'] });
    const noDelete = new LanceDirectoryCatalogV2(storageView(storage, { deleteIfExists: undefined }), {
      directoryListingEnabled: false,
    });
    await assert.rejects(() => noDelete.dropNamespace({ id: ['team'], behavior: 'Cascade' }), { lanceCode: 'UNSUPPORTED_FEATURE' });
    assert.deepEqual(await catalog.tableExists({ id: ['team', 'events'] }), { exists: true });
    const failing = new LanceDirectoryCatalogV2(storageView(storage, {
      async deleteIfExists(path) {
        if (path.startsWith(location + '/')) throw new Error('storage unavailable');
        return storage.deleteIfExists(path);
      },
    }), { directoryListingEnabled: false });
    await assert.rejects(() => failing.dropNamespace({ id: ['team'], behavior: 'Cascade' }), { lanceCode: 'IO_FAILURE' });
    assert.deepEqual(await catalog.namespaceExists({ id: ['team'] }), { exists: false });
  });
});

test('validates V2 storage capabilities and registration locations', async () => {
  await withRoot(async (_root, storage) => {
    for (const directoryListingEnabled of [null, 0, 'false']) {
      assert.throws(() => new LanceDirectoryCatalogV2(storage, { directoryListingEnabled }),
        { lanceCode: 'INVALID_ARGUMENT' });
    }
    const catalog = new LanceDirectoryCatalogV2(storage);
    for (const location of ['', '/absolute', '../table', 'a/../table', 'a//table', 'a\\table',
      '__manifest', '__manifest/table']) {
      await assert.rejects(() => catalog.registerTable({ id: ['events'], location }),
        { lanceCode: 'INVALID_ARGUMENT' }, location);
    }
    const limited = new LanceDirectoryCatalogV2(storageView(storage, { listRecursive: undefined }));
    await assert.rejects(() => limited.registerTable({ id: ['events'], location: 'custom/events.lance' }),
      { lanceCode: 'UNSUPPORTED_FEATURE', message: /recursive file listing/u });
    await assert.rejects(() => limited.declareTable({ id: ['events'] }),
      { lanceCode: 'UNSUPPORTED_FEATURE', message: /recursive file listing/u });
  });
});

test('validates table identifiers, modes, and namespace collisions', async () => {
  await withRoot(async (root, storage) => {
    const catalog = new LanceDirectoryCatalogV2(storage, { directoryListingEnabled: false });
    for (const id of [undefined, [], 'events']) {
      await assert.rejects(() => catalog.tableExists({ id }), {
        lanceCode: 'INVALID_ARGUMENT', message: /must contain a table name/u,
      });
    }
    await assert.rejects(() => catalog.registerTable({ id: ['events'], location: 'events.lance', mode: 'ExistOk' }), {
      lanceCode: 'INVALID_ARGUMENT', message: /RegisterTable mode/u,
    });
    await assert.rejects(() => catalog.createNamespace({ id: [] }), { lanceCode: 'INVALID_ARGUMENT' });
    await assert.rejects(() => catalog.dropNamespace({ id: [] }), { lanceCode: 'INVALID_ARGUMENT' });
    await catalog.createNamespace({ id: ['team'] });
    const location = 'custom/events.lance';
    await createLanceDataset(new NodeLanceStorage(join(root, location)), rows([1]));
    await assert.rejects(() => catalog.registerTable({ id: ['team'], location, mode: 'Overwrite' }), {
      lanceCode: 'CONFLICT', message: /already exists/u,
    });
    await catalog.registerTable({ id: ['events'], location });
    await assert.rejects(() => catalog.createNamespace({ id: ['events'], mode: 'Overwrite' }), {
      lanceCode: 'CONFLICT', message: /already exists as a table/u,
    });
    const discovered = new LanceDirectoryCatalogV2(storage);
    await assert.rejects(() => discovered.declareTable({ id: ['other'], location: 'wrong.lance' }), {
      lanceCode: 'INVALID_ARGUMENT', message: /table location must use other.lance/u,
    });
  });
});
