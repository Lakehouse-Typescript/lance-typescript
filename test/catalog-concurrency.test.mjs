import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Int32, tableFromArrays, vectorFromArray } from 'apache-arrow';
import { createLanceDataset, LanceDataset, LanceDirectoryCatalogV2 } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

const data = (id) => tableFromArrays({ id: vectorFromArray([id], new Int32()) });

function raceCatalogPublication(storage, concurrent) {
  let fired = false;
  return {
    get fired() { return fired; },
    storage: {
      getRootUri: storage.getRootUri.bind(storage),
      list: storage.list.bind(storage),
      listRecursive: storage.listRecursive.bind(storage),
      open: storage.open.bind(storage),
      deleteIfExists: storage.deleteIfExists.bind(storage),
      async writeIfAbsent(path, contents) {
        if (!fired && path.startsWith('__manifest/_versions/') && path.endsWith('.manifest')) {
          fired = true;
          await concurrent();
        }
        return storage.writeIfAbsent(path, contents);
      },
    },
  };
}

test('retries catalog mutations after competing manifest publications', async () => {
  const root = await mkdtemp(join(tmpdir(), 'lance-catalog-race-'));
  const storage = new NodeLanceStorage(root);
  const options = { directoryListingEnabled: false };
  const catalog = new LanceDirectoryCatalogV2(storage, options);
  try {
    await catalog.createNamespace({ id: ['team'] });
    const first = 'custom/first.lance';
    const second = 'custom/second.lance';
    await createLanceDataset(new NodeLanceStorage(join(root, first)), data(1));
    await createLanceDataset(new NodeLanceStorage(join(root, second)), data(2));
    const raced = async (name, operation) => {
      const race = raceCatalogPublication(storage, () => catalog.createNamespace({ id: [name] }));
      const result = await operation(new LanceDirectoryCatalogV2(race.storage, options));
      assert.equal(race.fired, true, name);
      assert.deepEqual(await catalog.namespaceExists({ id: [name] }), { exists: true });
      return result;
    };
    await raced('created', (client) => client.createNamespace({ id: ['new'] }));
    await raced('declared', (client) => client.declareTable({ id: ['team', 'pending'] }));
    await raced('registered', (client) => client.registerTable({ id: ['team', 'events'], location: first }));
    await raced('updated', (client) => client.registerTable({
      id: ['team', 'events'], location: second, mode: 'Overwrite',
    }));
    assert.equal((await catalog.describeTable({ id: ['team', 'events'] })).location, second);
    await raced('deregistered', (client) => client.deregisterTable({ id: ['team', 'events'] }));
    assert.deepEqual(await catalog.tableExists({ id: ['team', 'events'] }), { exists: false });
    assert.equal((await LanceDataset.open(new NodeLanceStorage(join(root, second)))).version, 1n);
    await raced('dropped', (client) => client.dropTable({ id: ['team', 'pending'] }));
    await raced('overwritten', (client) => client.createNamespace({
      id: ['team'], mode: 'Overwrite', properties: { owner: 'new' },
    }));
    assert.deepEqual(await catalog.describeNamespace({ id: ['team'] }), { properties: { owner: 'new' } });
    await raced('removed', (client) => client.dropNamespace({ id: ['new'] }));
    assert.deepEqual(await catalog.namespaceExists({ id: ['new'] }), { exists: false });
  } finally {
    await rm(root, { recursive: true, force: true });
  }
});
