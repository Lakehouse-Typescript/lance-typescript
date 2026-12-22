import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { tableFromArrays, Utf8, vectorFromArray } from 'apache-arrow';
import { createLanceDataset, LanceDataset, LanceDirectoryCatalogV2, updateLanceDatasetMetadata } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

const reader = 'lance.namespace.manifest.reader_feature_flags';
const writer = 'lance.namespace.manifest.writer_feature_flags';

async function setup(run) {
  const root = await mkdtemp(join(tmpdir(), 'lance-catalog-flags-'));
  const manifest = new NodeLanceStorage(join(root, '__manifest'));
  const catalog = new LanceDirectoryCatalogV2(new NodeLanceStorage(root), { directoryListingEnabled: false });
  try { await run(catalog, manifest); } finally { await rm(root, { recursive: true, force: true }); }
}

async function manifestWithRows(storage, ids) {
  return createLanceDataset(storage, tableFromArrays({
    object_id: vectorFromArray(ids, new Utf8()),
    object_type: vectorFromArray(ids.map(() => 'namespace'), new Utf8()),
    location: vectorFromArray(ids.map(() => null), new Utf8()),
    metadata: vectorFromArray(ids.map(() => null), new Utf8()),
  }));
}

async function flags(storage, read, write) {
  return updateLanceDatasetMetadata(storage, { tableMetadata: { updates: new Map([[reader, read], [writer, write]]) } });
}

test('reads escaped catalog IDs and refuses unknown feature flags before writes', async () => {
  await setup(async (catalog, manifest) => {
    await manifestWithRows(manifest, ['analytics', 'analytics$a%2541b', 'analytics$money%24value']);
    await flags(manifest, '1', '1');
    assert.deepEqual(await catalog.listNamespaces({ id: ['analytics'] }), { namespaces: ['a%41b', 'money$value'] });
    assert.deepEqual(await catalog.namespaceExists({ id: ['analytics', 'a%41b'] }), { exists: true });
    await catalog.createNamespace({ id: ['analytics', 'new%$name'] });
    assert.deepEqual(await catalog.namespaceExists({ id: ['analytics', 'new%$name'] }), { exists: true });

    await flags(manifest, '1', '3');
    const version = (await LanceDataset.open(manifest)).version;
    assert.equal((await catalog.listNamespaces()).namespaces[0], 'analytics');
    await assert.rejects(() => catalog.createNamespace({ id: ['blocked'] }), { lanceCode: 'UNSUPPORTED_FEATURE' });
    assert.equal((await LanceDataset.open(manifest)).version, version);

    await flags(manifest, '3', '3');
    await assert.rejects(() => catalog.listNamespaces(), { lanceCode: 'UNSUPPORTED_FEATURE' });
    await assert.rejects(() => catalog.dropNamespace({ id: ['analytics'], behavior: 'cascade' }), {
      lanceCode: 'UNSUPPORTED_FEATURE',
    });
  });
});

test('upgrades ordinary catalogs before writing escaped IDs', async () => {
  await setup(async (catalog, manifest) => {
    await catalog.createNamespace({ id: ['analytics'] });
    await catalog.createNamespace({ id: ['analytics', 'a%41b'] });
    await catalog.createNamespace({ id: ['analytics', 'a$b'] });
    const dataset = await LanceDataset.open(manifest);
    assert.equal(dataset.manifest.tableMetadata.get(reader), '1');
    assert.equal(dataset.manifest.tableMetadata.get(writer), '1');
    assert.deepEqual(await catalog.listNamespaces({ id: ['analytics'] }), { namespaces: ['a$b', 'a%41b'] });
    await catalog.dropNamespace({ id: ['analytics', 'a$b'] });
    assert.deepEqual(await catalog.namespaceExists({ id: ['analytics', 'a$b'] }), { exists: false });
  });
});

test('preserves legacy percent IDs and refuses an unsafe flag-only upgrade', async () => {
  await setup(async (catalog, manifest) => {
    await manifestWithRows(manifest, ['a%41b']);
    assert.deepEqual(await catalog.namespaceExists({ id: ['a%41b'] }), { exists: true });
    await catalog.createNamespace({ id: ['a%41b'], mode: 'Overwrite', properties: { owner: 'data' } });
    assert.deepEqual(await catalog.describeNamespace({ id: ['a%41b'] }), { properties: { owner: 'data' } });
    await assert.rejects(() => catalog.createNamespace({ id: ['new$name'] }), { lanceCode: 'UNSUPPORTED_FEATURE' });
  });
});
