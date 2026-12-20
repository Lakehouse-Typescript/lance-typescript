import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Int32, tableFromArrays, vectorFromArray } from 'apache-arrow';
import { createLanceDataset, LanceDataset, LanceDirectoryCatalogV2 } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

const location = 'custom/events.lance';
const options = { directoryListingEnabled: false };

async function withCatalog(run) {
  const root = await mkdtemp(join(tmpdir(), 'lance-catalog-storage-errors-'));
  try {
    const storage = new NodeLanceStorage(root);
    const tableStorage = new NodeLanceStorage(join(root, location));
    await createLanceDataset(tableStorage, tableFromArrays({
      id: vectorFromArray([1, 2], new Int32()),
    }));
    const catalog = new LanceDirectoryCatalogV2(storage, options);
    await catalog.createNamespace({ id: ['team'] });
    await catalog.registerTable({ id: ['team', 'events'], location });
    const view = {
      getRootUri: storage.getRootUri.bind(storage),
      list: storage.list.bind(storage),
      listRecursive: storage.listRecursive.bind(storage),
      open: storage.open.bind(storage),
      writeIfAbsent: storage.writeIfAbsent.bind(storage),
      deleteIfExists: storage.deleteIfExists.bind(storage),
    };
    await run({ storage, tableStorage, catalog, view });
  } finally {
    await rm(root, { recursive: true, force: true });
  }
}

async function assertPreserved(catalog, tableStorage) {
  assert.deepEqual(await catalog.namespaceExists({ id: ['team'] }), { exists: true });
  assert.deepEqual(await catalog.tableExists({ id: ['team', 'events'] }), { exists: true });
  assert.equal((await LanceDataset.open(tableStorage)).version, 1n);
}

test('checks storage deletion capabilities before removing catalog entries', async () => {
  await withCatalog(async ({ catalog, tableStorage, view }) => {
    for (const missing of ['listRecursive', 'deleteIfExists']) {
      const limited = { ...view };
      delete limited[missing];
      const deleting = new LanceDirectoryCatalogV2(limited, options);
      await assert.rejects(() => deleting.dropNamespace({ id: ['team'], behavior: 'Cascade' }), {
        lanceCode: 'UNSUPPORTED_FEATURE',
      });
      await assertPreserved(catalog, tableStorage);
    }
  });
});

test('rejects unsafe storage listings before removing catalog entries', async () => {
  await withCatalog(async ({ catalog, tableStorage, view }) => {
    const deleting = new LanceDirectoryCatalogV2({
      ...view,
      async listRecursive(prefix) {
        const paths = await view.listRecursive(prefix);
        return prefix === location ? [...paths, `${location}/../outside`] : paths;
      },
    }, options);
    await assert.rejects(() => deleting.dropTable({ id: ['team', 'events'] }), (error) => {
      assert.equal(error.lanceCode, 'IO_FAILURE');
      assert.equal(error.cause.lanceCode, 'INVALID_ARGUMENT');
      return true;
    });
    await assertPreserved(catalog, tableStorage);
  });
});

test('reports data deletion failures after removing catalog entries', async () => {
  await withCatalog(async ({ catalog, tableStorage, view }) => {
    const failure = new Error('storage unavailable');
    const deleting = new LanceDirectoryCatalogV2({
      ...view,
      async deleteIfExists(path) {
        if (path.startsWith(location + '/')) throw failure;
        return view.deleteIfExists(path);
      },
    }, options);
    await assert.rejects(() => deleting.dropNamespace({ id: ['team'], behavior: 'Cascade' }), (error) => {
      assert.equal(error.lanceCode, 'IO_FAILURE');
      assert.equal(error.cause, failure);
      return true;
    });
    assert.deepEqual(await catalog.namespaceExists({ id: ['team'] }), { exists: false });
    assert.equal((await LanceDataset.open(tableStorage)).version, 1n);
  });
});

test('ignores storage listing paths outside the table during deletion', async () => {
  await withCatalog(async ({ catalog, storage, view }) => {
    const deleted = [];
    const deleting = new LanceDirectoryCatalogV2({
      ...view,
      async listRecursive(prefix) {
        const paths = await view.listRecursive(prefix);
        return prefix === location ? [...paths, 'other.lance/data/file.lance'] : paths;
      },
      async deleteIfExists(path) {
        deleted.push(path);
        return view.deleteIfExists(path);
      },
    }, options);
    await deleting.dropTable({ id: ['team', 'events'] });
    assert.ok(deleted.length > 0 && deleted.every((path) => path.startsWith(location + '/')));
    assert.deepEqual(await storage.listRecursive(location), []);
    assert.deepEqual(await catalog.tableExists({ id: ['team', 'events'] }), { exists: false });
  });
});
