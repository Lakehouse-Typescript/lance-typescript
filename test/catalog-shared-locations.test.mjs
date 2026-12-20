import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Int32, tableFromArrays, vectorFromArray } from 'apache-arrow';
import { createLanceDataset, LanceDataset, LanceDirectoryCatalogV1, LanceDirectoryCatalogV2 } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

const data = tableFromArrays({ id: vectorFromArray([1, 2], new Int32()) });
const conflict = { lanceCode: 'CONFLICT' };

async function withRoot(run) {
  const root = await mkdtemp(join(tmpdir(), 'lance-catalog-shared-'));
  try {
    await run(root, new NodeLanceStorage(root));
  } finally {
    await rm(root, { recursive: true, force: true });
  }
}

test('preserves root tables referenced by namespace entries', async () => {
  await withRoot(async (root, storage) => {
    const legacy = new LanceDirectoryCatalogV1(storage);
    const { location } = await legacy.declareTable({ id: ['events'] });
    const tableStorage = new NodeLanceStorage(join(root, location));
    await createLanceDataset(tableStorage, data);
    const catalog = new LanceDirectoryCatalogV2(storage);
    await catalog.createNamespace({ id: ['team'], properties: { owner: 'original' } });
    await catalog.registerTable({ id: ['team', 'alias'], location });
    await assert.rejects(() => catalog.dropTable({ id: ['team', 'alias'] }), conflict);
    await assert.rejects(() => catalog.dropNamespace({ id: ['team'], behavior: 'Cascade' }), conflict);
    await assert.rejects(() => catalog.createNamespace({
      id: ['team'], mode: 'Overwrite', properties: { owner: 'replacement' },
    }), conflict);
    assert.deepEqual(await catalog.describeNamespace({ id: ['team'] }), { properties: { owner: 'original' } });
    assert.equal((await LanceDataset.open(tableStorage)).version, 1n);
    await catalog.deregisterTable({ id: ['team', 'alias'] });
    await catalog.dropNamespace({ id: ['team'], behavior: 'Cascade' });
    await catalog.dropTable({ id: ['events'] });
    assert.deepEqual(await storage.listRecursive(location), []);
  });
});

test('preserves shared and overlapping locations outside a deleted namespace', async () => {
  await withRoot(async (root, storage) => {
    const catalog = new LanceDirectoryCatalogV2(storage, { directoryListingEnabled: false });
    await catalog.createNamespace({ id: ['first'] });
    await catalog.createNamespace({ id: ['second'] });
    const outer = 'custom/outer.lance';
    const inner = outer + '/nested.lance';
    const outerStorage = new NodeLanceStorage(join(root, outer));
    const innerStorage = new NodeLanceStorage(join(root, inner));
    await createLanceDataset(outerStorage, data);
    await createLanceDataset(innerStorage, data);
    await catalog.registerTable({ id: ['first', 'outer'], location: outer });
    await catalog.registerTable({ id: ['second', 'alias'], location: outer });
    await catalog.registerTable({ id: ['second', 'inner'], location: inner });
    await assert.rejects(() => catalog.dropNamespace({ id: ['first'], behavior: 'Cascade' }), conflict);
    await assert.rejects(() => catalog.dropTable({ id: ['second', 'inner'] }), conflict);
    await catalog.deregisterTable({ id: ['second', 'alias'] });
    await assert.rejects(() => catalog.dropTable({ id: ['first', 'outer'] }), conflict);
    assert.equal((await LanceDataset.open(outerStorage)).version, 1n);
    assert.equal((await LanceDataset.open(innerStorage)).version, 1n);
    await catalog.deregisterTable({ id: ['second', 'inner'] });
    await catalog.registerTable({ id: ['first', 'alias'], location: outer });
    await catalog.dropNamespace({ id: ['first'], behavior: 'Cascade' });
    assert.deepEqual(await storage.listRecursive(outer), []);
    assert.deepEqual(await catalog.namespaceExists({ id: ['second'] }), { exists: true });
  });
});

test('rechecks shared locations when the catalog changes during deletion', async () => {
  await withRoot(async (root, storage) => {
    const options = { directoryListingEnabled: false };
    const catalog = new LanceDirectoryCatalogV2(storage, options);
    await catalog.createNamespace({ id: ['first'] });
    await catalog.createNamespace({ id: ['second'] });
    const location = 'custom/events.lance';
    const tableStorage = new NodeLanceStorage(join(root, location));
    await createLanceDataset(tableStorage, data);
    await catalog.registerTable({ id: ['first', 'events'], location });
    let raced = false;
    const racedStorage = {
      getRootUri: storage.getRootUri.bind(storage),
      list: storage.list.bind(storage),
      open: storage.open.bind(storage),
      writeIfAbsent: storage.writeIfAbsent.bind(storage),
      deleteIfExists: storage.deleteIfExists.bind(storage),
      async listRecursive(prefix) {
        if (!raced && prefix === location) {
          raced = true;
          await catalog.registerTable({ id: ['second', 'alias'], location });
        }
        return storage.listRecursive(prefix);
      },
    };
    const deleting = new LanceDirectoryCatalogV2(racedStorage, options);
    await assert.rejects(() => deleting.dropNamespace({ id: ['first'], behavior: 'Cascade' }), conflict);
    assert.equal(raced, true);
    assert.deepEqual(await catalog.namespaceExists({ id: ['first'] }), { exists: true });
    assert.deepEqual(await catalog.tableExists({ id: ['second', 'alias'] }), { exists: true });
    assert.equal((await LanceDataset.open(tableStorage)).version, 1n);
  });
});
