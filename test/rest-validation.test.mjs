import assert from 'node:assert/strict';
import { test } from 'node:test';
import { LanceRestCatalog } from '../dist/index.js';

const id = ['team', 'events'];
const entry = { id, version: 1n, manifestPath: 'versions/1' };
const invalid = { lanceCode: 'INVALID_ARGUMENT' };
const corrupt = { lanceCode: 'CORRUPT_FILE' };

test('validates REST mutation arguments before contacting the catalog', async () => {
  let calls = 0;
  const client = new LanceRestCatalog('https://catalog.example', {
    fetch: async () => { calls += 1; return new Response('{}'); },
  });
  const requests = [
    ...[
      { ...entry, manifestPath: '' }, { ...entry, manifestSize: -1n },
      { ...entry, namingScheme: 'V3' }, { ...entry, id: [] },
    ].flatMap((value) => [
      () => client.createTableVersion(value),
      () => client.batchCreateTableVersions({ entries: [value] }),
    ]),
    () => client.updateTable({ id, updates: [['', '1']] }),
    () => client.updateTable({ id, updates: [['id', '']] }),
    () => client.updateTable({ id, updates: [['id']] }),
    ...['numPartitions', 'numSubVectors', 'numBits', 'sampleRate', 'maxIterations',
      'targetPartitionSize', 'm', 'efConstruction'].map((option) =>
      () => client.createTableIndex({ id, column: 'id', indexType: 'BTREE', [option]: 0 })),
    () => client.createTableScalarIndex({ id, column: 'id', indexType: 'BITMAP', maxTokenLength: -1 }),
    () => client.alterTableAddColumns({ id, newColumns: [] }),
    () => client.alterTableAddColumns({ id, newColumns: [{ name: 'x', expression: '', computed: 'id' }] }),
    () => client.alterTableAddColumns({ id, newColumns: [{ name: 'x', expression: 'id', computed: '' }] }),
    () => client.alterTableAlterColumns({ id, alterations: [] }),
    () => client.alterTableDropColumns({ id, columns: [] }),
    () => client.alterTableDropColumns({ id, columns: [''] }),
    () => client.alterTableBackfillColumns({ id, column: '' }),
    () => client.createTableBranch({ id, name: 'feature', fromBranch: '' }),
    () => client.alterTransaction({ id, actions: [] }),
    () => client.describeTable({ id: ['bad/name'] }),
    () => client.describeTable({ id: 'events' }),
  ];
  for (const request of requests) await assert.rejects(request, invalid);
  assert.equal(calls, 0);
});

test('validates batch commit response shapes and optional metadata', async () => {
  const operation = { declareTable: { id } };
  for (const result of [
    null, {}, { declare_table: null }, { declare_table: [] },
    { declare_table: {}, deregister_table: {} },
    { declare_table: { storage_options: null } },
    { declare_table: { managed_versioning: 'true' } },
    { declare_table: { properties: { owner: 1 } } },
  ]) {
    const client = new LanceRestCatalog('https://catalog.example', {
      fetch: async () => new Response(JSON.stringify({ results: [result] })),
    });
    await assert.rejects(() => client.batchCommitTables({ operations: [operation] }), corrupt);
  }
  const client = new LanceRestCatalog('https://catalog.example', {
    fetch: async () => new Response(JSON.stringify({ results: [{ deregister_table: {
      id, location: 'events.lance', properties: { owner: 'data' }, transaction_id: 'tx',
    } }] })),
  });
  assert.deepEqual(await client.batchCommitTables({ operations: [{ deregisterTable: { id } }] }), {
    results: [{ deregisterTable: { id, location: 'events.lance', properties: { owner: 'data' }, transactionId: 'tx' } }],
  });
});

test('validates catalog URLs and transaction status changes', async () => {
  for (const url of ['not a URL', 'file:///catalog', 'https://catalog.example/?key=value', 'https://catalog.example/#section']) {
    assert.throws(() => new LanceRestCatalog(url), invalid);
  }
  const client = new LanceRestCatalog('https://catalog.example', { fetch: async () => {
    throw new Error('Unexpected request');
  } });
  for (const action of [
    { setStatusAction: { status: 'unknown' } },
    { setStatusAction: { status: 'running' }, unsetPropertyAction: { key: 'owner' } },
  ]) {
    await assert.rejects(() => client.alterTransaction({ id, actions: [action] }), invalid);
  }
});

test('requires complete responses for batch operations and updates', async () => {
  for (const [body, request, message] of [
    ['null', (client) => client.describeTable({ id }), /non-object JSON/u],
    ['{"versions":{}}', (client) => client.batchCreateTableVersions({ entries: [entry] }), /versions must be an array/u],
    ['{"versions":[]}', (client) => client.batchCreateTableVersions({ entries: [entry] }), /one version for each entry/u],
    ['{"results":{}}', (client) => client.batchCommitTables({ operations: [{ declareTable: { id } }] }), /results must be an array/u],
    ['{"results":[]}', (client) => client.batchCommitTables({ operations: [{ declareTable: { id } }] }), /one result for each operation/u],
    ['{}', (client) => client.updateTable({ id, updates: [['id', 'id + 1']] }), /missing its row count or version/u],
    ['{}', (client) => client.listTableIndices({ id }), /indexes must be an array/u],
  ]) {
    const client = new LanceRestCatalog('https://catalog.example', { fetch: async () => new Response(body) });
    await assert.rejects(() => request(client), { ...corrupt, message });
  }
});
