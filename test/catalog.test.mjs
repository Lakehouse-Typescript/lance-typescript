import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Int32, tableFromArrays, tableFromIPC, vectorFromArray } from 'apache-arrow';
import { createLanceDataset, LanceDirectoryCatalogV1, LanceDirectoryCatalogV2, LanceRestCatalog } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

const data = tableFromArrays({ id: vectorFromArray([1, 2], new Int32()) });

async function withCatalogRoot(run) {
  const root = await mkdtemp(join(tmpdir(), 'lance-catalog-'));
  try {
    await run(root, new NodeLanceStorage(root));
  } finally {
    await rm(root, { recursive: true, force: true });
  }
}

test('discovers, deregisters, registers, and drops directory V1 tables', async () => {
  await withCatalogRoot(async (root, storage) => {
    const catalog = new LanceDirectoryCatalogV1(storage);
    const reserved = await catalog.declareTable({ id: ['events'] });
    await catalog.declareTable({ id: ['logs'] });
    assert.deepEqual(await catalog.listTables({ includeDeclared: false }), { tables: [] });
    const page = await catalog.listTables({ limit: 1 });
    assert.deepEqual(page.tables, ['events']);
    assert.deepEqual((await catalog.listTables({ pageToken: page.pageToken })).tables, ['logs']);
    assert.equal((await catalog.describeTable({ id: ['events'], checkDeclared: true })).isOnlyDeclared, true);
    await createLanceDataset(new NodeLanceStorage(join(root, reserved.location)), data);
    const described = await catalog.describeTable({ id: ['events'], loadDetailedMetadata: true });
    assert.equal(described.version, 1n);
    assert.equal(described.stats.numFragments, 1);
    assert.deepEqual(await catalog.tableExists({ id: ['events'], version: 1n }), { exists: true });
    await catalog.deregisterTable({ id: ['events'] });
    assert.deepEqual(await catalog.tableExists({ id: ['events'] }), { exists: false });
    await catalog.registerTable({ id: ['events'], location: reserved.location });
    assert.deepEqual(await catalog.tableExists({ id: ['events'] }), { exists: true });
    await catalog.dropTable({ id: ['events'] });
    assert.deepEqual(await catalog.tableExists({ id: ['events'] }), { exists: false });
    await assert.rejects(() => catalog.listTables({ id: ['nested'] }), { lanceCode: 'INVALID_ARGUMENT' });
  });
});

test('manages nested namespaces and tables in directory V2', async () => {
  await withCatalogRoot(async (root, storage) => {
    const catalog = new LanceDirectoryCatalogV2(storage, { directoryListingEnabled: false });
    await catalog.createNamespace({ id: ['analytics'], properties: { owner: 'data' } });
    await catalog.createNamespace({ id: ['analytics', 'daily'] });
    assert.deepEqual(await catalog.describeNamespace({ id: ['analytics'] }), { properties: { owner: 'data' } });
    assert.deepEqual(await catalog.namespaceExists({ id: ['analytics', 'daily'] }), { exists: true });
    assert.deepEqual((await catalog.listNamespaces({ id: ['analytics'] })).namespaces, ['daily']);
    const declared = await catalog.declareTable({ id: ['analytics', 'daily', 'events'] });
    assert.deepEqual((await catalog.listTables({ id: ['analytics', 'daily'] })).tables, ['events']);
    assert.deepEqual(await catalog.tableExists({ id: ['analytics', 'daily', 'events'] }), { exists: true });
    await createLanceDataset(new NodeLanceStorage(join(root, declared.location)), data);
    const described = await catalog.describeTable({ id: ['analytics', 'daily', 'events'], loadDetailedMetadata: true });
    assert.equal(described.version, 1n);
    assert.equal(described.stats.numFragments, 1);
    await assert.rejects(() => catalog.dropNamespace({ id: ['analytics'] }), { lanceCode: 'CONFLICT' });
    await catalog.dropNamespace({ id: ['analytics'], behavior: 'Cascade' });
    assert.deepEqual(await catalog.namespaceExists({ id: ['analytics'] }), { exists: false });
    assert.deepEqual(await catalog.tableExists({ id: ['analytics', 'daily', 'events'] }), { exists: false });
  });
});

test('replaces directory V2 registrations and namespaces', async () => {
  await withCatalogRoot(async (root, storage) => {
    const catalog = new LanceDirectoryCatalogV2(storage, { directoryListingEnabled: false });
    await catalog.createNamespace({ id: ['team'], properties: { owner: 'first' } });
    assert.deepEqual(await catalog.createNamespace({ id: ['team'], mode: 'ExistOk' }), { properties: { owner: 'first' } });
    await catalog.createNamespace({ id: ['team', 'child'] });
    const first = 'custom/first.lance';
    const second = 'custom/second.lance';
    await createLanceDataset(new NodeLanceStorage(join(root, first)), data);
    await createLanceDataset(new NodeLanceStorage(join(root, second)), data);
    const id = ['team', 'events'];
    assert.equal((await catalog.registerTable({ id, location: first })).location, first);
    await assert.rejects(() => catalog.registerTable({ id, location: second }), { lanceCode: 'CONFLICT' });
    assert.equal((await catalog.registerTable({ id, location: second, mode: 'Overwrite' })).location, second);
    assert.equal((await catalog.registerTable({ id, location: second, mode: 'Overwrite' })).location, second);
    await catalog.registerTable({ id: ['team', 'alias'], location: second });
    await assert.rejects(() => catalog.dropTable({ id }), { lanceCode: 'CONFLICT' });
    await catalog.deregisterTable({ id: ['team', 'alias'] });
    assert.deepEqual((await catalog.listTables({ id: ['team'], limit: 1 })).tables, ['events']);
    assert.deepEqual(await catalog.createNamespace({ id: ['team'], mode: 'Overwrite', properties: { owner: 'second' } }),
      { properties: { owner: 'second' } });
    assert.deepEqual(await catalog.describeNamespace({ id: ['team'] }), { properties: { owner: 'second' } });
    assert.deepEqual(await catalog.namespaceExists({ id: ['team', 'child'] }), { exists: false });
    assert.deepEqual(await catalog.tableExists({ id }), { exists: false });
    assert.deepEqual(await catalog.dropNamespace({ id: ['missing'], mode: 'Skip' }), {});
    await assert.rejects(() => catalog.registerTable({ id, location: '../escape' }), { lanceCode: 'INVALID_ARGUMENT' });
    await assert.rejects(() => catalog.listNamespaces({ pageToken: 'bad' }), { lanceCode: 'INVALID_ARGUMENT' });
  });
});

test('sends REST catalog requests with typed responses and Arrow bodies', async () => {
  const requests = [];
  const replies = new Map([
    ['namespace/analytics/create', { properties: { owner: 'data' } }],
    ['namespace/%24/list', { namespaces: ['analytics'], page_token: 'next' }],
    ['namespace/analytics/describe', { properties: { owner: 'data' } }],
    ['namespace/missing/exists', null],
    ['table/analytics%24events/create', { location: 'events.lance', version: '9007199254740993' }],
    ['table/analytics%24events/describe', { location: 'events.lance', version: '9007199254740993', stats: { num_deleted_rows: 0, num_fragments: 1 } }],
    ['table/analytics%24events/exists', {}],
    ['table/analytics%24events/count_rows', '9007199254740993'],
    ['table/analytics%24events/tags/version', { version: '9007199254740993', branch: 'main' }],
    ['table/analytics%24events/tags/create', { transaction_id: 'tx1' }],
    ['table/analytics%24events/branches/create', { transaction_id: 'tx2' }],
    ['table/analytics%24events/rename', { transaction_id: 'tx3' }],
  ]);
  const catalog = new LanceRestCatalog('https://catalog.example/api/', {
    apiKey: 'key', authToken: 'token', context: { 'header.X-Tenant': 'one' },
    fetch: async (input, init) => {
      const url = new URL(input);
      const route = url.pathname.replace('/api/v1/', '');
      requests.push({ route, url, init });
      assert.equal(init.headers.get('x-api-key'), 'key');
      assert.equal(init.headers.get('authorization'), 'Bearer token');
      assert.equal(init.headers.get('x-tenant'), 'one');
      assert.equal(init.redirect, 'error');
      assert.ok(replies.has(route), route);
      const response = replies.get(route);
      if (response === null) return new Response(JSON.stringify({ code: 1 }), { status: 404 });
      return new Response(typeof response === 'string' ? response : JSON.stringify(response), { status: 200 });
    },
  });
  assert.deepEqual(await catalog.createNamespace({ id: ['analytics'], properties: { owner: 'data' } }), { properties: { owner: 'data' } });
  assert.deepEqual(await catalog.listNamespaces({ id: [], limit: 2 }), { namespaces: ['analytics'], pageToken: 'next' });
  assert.deepEqual(await catalog.describeNamespace({ id: ['analytics'] }), { properties: { owner: 'data' } });
  assert.deepEqual(await catalog.namespaceExists({ id: ['missing'] }), { exists: false });
  const id = ['analytics', 'events'];
  assert.equal((await catalog.createTable({ id, data })).version, 9007199254740993n);
  const create = requests.find(({ route }) => route.endsWith('/create') && route.startsWith('table/'));
  assert.equal(tableFromIPC(create.init.body).numRows, 2);
  assert.equal((await catalog.describeTable({ id, loadDetailedMetadata: true })).version, 9007199254740993n);
  assert.deepEqual(await catalog.tableExists({ id }), { exists: true });
  assert.equal(await catalog.countRows({ id, predicate: 'id > 0' }), 9007199254740993n);
  assert.deepEqual(await catalog.getTableTagVersion({ id, tag: 'release' }), { version: 9007199254740993n, branch: 'main' });
  assert.deepEqual(await catalog.createTableTag({ id, tag: 'release', version: 2n }), { transactionId: 'tx1' });
  assert.deepEqual(await catalog.createTableBranch({ id, name: 'feature', fromVersion: 2n }), { transactionId: 'tx2' });
  assert.deepEqual(await catalog.renameTable({ id, newTableName: 'archive' }), { transactionId: 'tx3' });
  await assert.rejects(() => catalog.createTableBranch({ id, name: 'main' }), { lanceCode: 'INVALID_ARGUMENT' });
});

test('reports REST transport, response, and validation errors', async () => {
  assert.throws(() => new LanceRestCatalog('file:///tmp/catalog'), { lanceCode: 'INVALID_ARGUMENT' });
  assert.throws(() => new LanceRestCatalog('https://catalog.example', { delimiter: '/' }), { lanceCode: 'INVALID_ARGUMENT' });
  const id = ['events'];
  const failing = new LanceRestCatalog('https://catalog.example', { fetch: async () => { throw new Error('offline'); } });
  await assert.rejects(() => failing.tableExists({ id }), { lanceCode: 'IO_FAILURE' });
  const remote = new LanceRestCatalog('https://catalog.example', {
    fetch: async () => new Response(JSON.stringify({ error: 'Conflict', detail: 'already exists' }), { status: 409 }),
  });
  await assert.rejects(() => remote.describeTable({ id }), { lanceCode: 'CONFLICT' });
  const invalid = new LanceRestCatalog('https://catalog.example', { fetch: async () => new Response('not json') });
  await assert.rejects(() => invalid.describeTable({ id }), { lanceCode: 'CORRUPT_FILE' });
});
