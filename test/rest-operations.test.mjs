import assert from 'node:assert/strict';
import { inspect } from 'node:util';
import { test } from 'node:test';
import { Int32, tableFromArrays, tableFromIPC, tableToIPC, vectorFromArray } from 'apache-arrow';
import { LanceRestCatalog } from '../dist/index.js';

const id = ['analytics', 'events'];
const data = tableFromArrays({ id: vectorFromArray([1, 2], new Int32()) });
const version = { version: '9', manifest_path: 'versions/9', manifest_size: '128', e_tag: 'etag' };

test('uses namespace wire fields for credentials, properties and query vectors', async () => {
  const calls = [];
  const client = new LanceRestCatalog('https://catalog.example', {
    apiKey: 'private-key', authToken: 'private-token', context: { 'header.X-Trace': 'trace' },
    fetch: async (input, init) => {
      const url = new URL(input);
      const body = typeof init.body === 'string' ? JSON.parse(init.body) : init.body;
      calls.push({ url, body, headers: init.headers });
      if (url.pathname.endsWith('/query')) return new Response(tableToIPC(data, 'file'));
      return new Response(JSON.stringify({ location: 'events.lance', storage_options: { token: 'vended' }, properties: { owner: 'data' } }));
    },
  });
  assert.doesNotMatch(inspect(client), /private-key|private-token/);
  assert.deepEqual(await client.describeTable({ id, vendCredentials: true, branch: 'feature' }), {
    location: 'events.lance', properties: { owner: 'data' }, storageOptions: { token: 'vended' },
  });
  assert.deepEqual(calls.at(-1).body, { vend_credentials: true, branch: 'feature' });
  assert.equal(calls.at(-1).headers.get('x-trace'), 'trace');
  assert.deepEqual(await client.declareTable({ id, vendCredentials: true, properties: { owner: 'data' } }), {
    location: 'events.lance', properties: { owner: 'data' }, storageOptions: { token: 'vended' },
  });
  assert.deepEqual(calls.at(-1).body, { vend_credentials: true, properties: { owner: 'data' } });
  await client.createTable({ id, data, properties: { label: 'naïve ✓' }, storageOptions: { region: 'eu' } });
  assert.deepEqual(JSON.parse(calls.at(-1).url.searchParams.get('properties')), { label: 'naïve ✓' });
  assert.deepEqual(JSON.parse(calls.at(-1).url.searchParams.get('storage_options')), { region: 'eu' });
  await client.queryTable({ id, vector: null, k: 2, filter: 'id > 1' });
  assert.deepEqual(calls.at(-1).body.vector, { single_vector: [] });
  await client.queryTable({ id, vector: { singleVector: new Float32Array([1, 2]) }, k: 2 });
  assert.deepEqual(calls.at(-1).body.vector, { single_vector: [1, 2] });
});

test('preserves retry delays and recognizes only namespace 404s', async () => {
  const missing = new LanceRestCatalog('https://catalog.example', { fetch: async () =>
    new Response(JSON.stringify({ code: 1 }), { status: 404 }) });
  assert.deepEqual(await missing.tableExists({ id }), { exists: false });
  const proxy = new LanceRestCatalog('https://catalog.example', { fetch: async () => new Response('Not found', { status: 404 }) });
  await assert.rejects(() => proxy.tableExists({ id }), { httpStatus: 404 });
  const busy = new LanceRestCatalog('https://catalog.example', { fetch: async () =>
    new Response('{}', { status: 429, headers: { 'retry-after': '7' } }) });
  await assert.rejects(() => busy.describeTable({ id }), { httpStatus: 429, retryAfter: '7' });
  assert.throws(() => new LanceRestCatalog('https://catalog.example', { timeoutMs: 0 }), { lanceCode: 'INVALID_ARGUMENT' });
  const timed = new LanceRestCatalog('https://catalog.example', { timeoutMs: 10, fetch: async (_url, init) => {
    await new Promise((resolve, reject) => {
      const timer = setTimeout(resolve, 1000);
      init.signal.addEventListener('abort', () => { clearTimeout(timer); reject(init.signal.reason); }, { once: true });
    });
    return new Response('{}');
  } });
  await assert.rejects(() => timed.describeTable({ id }), { lanceCode: 'IO_FAILURE' });
});

function catalog(respond) {
  return new LanceRestCatalog('https://catalog.example', { fetch: async (input, init) => {
    const url = new URL(input);
    const route = url.pathname.split('/').at(-1);
    const body = typeof init.body === 'string' ? JSON.parse(init.body) : init.body;
    const result = await respond({ route, url, body, init });
    return result instanceof Response ? result : new Response(JSON.stringify(result));
  } });
}

test('serializes structured queries and returns Arrow results and plans', async () => {
  const bodies = [];
  const client = catalog(({ route, body, init }) => {
    bodies.push(body);
    if (route === 'query') {
      assert.equal(init.headers.get('accept'), 'application/vnd.apache.arrow.file');
      return new Response(tableToIPC(data, 'file'));
    }
    return new Response(route === 'explain_plan' ? 'scan' : 'rows=2');
  });
  const query = {
    vector: { multiVector: [[1, 2], [3, 4]] }, k: 2, branch: 'feature', version: 9n,
    columns: { columnAliases: { key: 'id' } }, distanceType: 'l2', nprobes: 2, withRowId: true,
    fullTextQuery: { structuredQuery: { query: { boolean: {
      must: [{ match: { terms: 'red', column: 'body', fuzziness: 1, maxExpansions: 4, prefixLength: 2, operator: 'and', boost: 2 } }],
      should: [{ phrase: { terms: 'apple tree', slop: 1 } }, { multiMatch: { matchQueries: [{ terms: 'pear' }] } }],
      mustNot: [{ boost: { positive: { match: { terms: 'green' } }, negative: { match: { terms: 'blue' } }, negativeBoost: 0.5 } }],
    } } } },
  };
  assert.equal((await client.queryTable({ id, ...query })).numRows, 2);
  assert.deepEqual(await client.explainTableQueryPlan({ id, query, verbose: true }), { plan: 'scan' });
  assert.deepEqual(await client.analyzeTableQueryPlan({ id, query }), { analysis: 'rows=2' });
  assert.deepEqual(bodies[0].vector, { multi_vector: [[1, 2], [3, 4]] });
  assert.equal(bodies[0].full_text_query.structured_query.query.boolean.must[0].match.max_expansions, 4);
  assert.equal(bodies[1].verbose, true);
  await client.queryTable({ id, vector: { singleVector: [1] }, k: 0, fullTextQuery: { stringQuery: { query: 'red', columns: ['body'] } } });
  await client.queryTable({ id, vector: null, k: 1, fullTextQuery: null });
  await assert.rejects(() => client.queryTable({ id, vector: null, k: -1 }), { lanceCode: 'INVALID_ARGUMENT' });
  await assert.rejects(() => client.queryTable({ id, vector: null, k: 1, columns: { columnNames: [], columnAliases: {} } }), { lanceCode: 'INVALID_ARGUMENT' });
  const invalid = catalog(() => new Response('invalid arrow'));
  await assert.rejects(() => invalid.queryTable({ id, vector: null, k: 1 }), { lanceCode: 'CORRUPT_FILE' });
});

test('creates versions and commits mixed catalog operations', async () => {
  const calls = [];
  const client = catalog(({ route, body }) => {
    calls.push(body);
    if (route === 'batch-create') return { versions: [version], transaction_id: 'create' };
    if (route === 'delete') return { deleted_count: '3', transaction_id: 'delete' };
    return { transaction_id: 'commit', results: [
      { declare_table: { location: 'events.lance', properties: { owner: 'data' } } },
      { create_table_version: { version, transaction_id: 'v9' } },
      { delete_table_versions: { deleted_count: '2' } },
      { deregister_table: { id, transaction_id: 'gone' } },
    ] };
  });
  const entry = { id, version: 9n, manifestPath: 'versions/9', manifestSize: 128n, namingScheme: 'V2' };
  assert.equal((await client.batchCreateTableVersions({ entries: [entry] })).versions[0].version, 9n);
  assert.equal((await client.batchDeleteTableVersions({ id, ranges: [{ startVersion: 1n, endVersion: 4n }] })).deletedCount, 3n);
  const operations = [
    { declareTable: { id, location: 'events.lance', vendCredentials: true, properties: { owner: 'data' } } },
    { createTableVersion: entry }, { deleteTableVersions: { id, ranges: [{ startVersion: 0n, endVersion: -1n }] } },
    { deregisterTable: { id } },
  ];
  const result = await client.batchCommitTables({ operations });
  assert.equal(result.transactionId, 'commit');
  assert.equal(result.results[1].createTableVersion.version.version, 9n);
  assert.equal(result.results[2].deleteTableVersions.deletedCount, 2n);
  assert.equal(calls[2].operations[1].create_table_version.manifest_path, 'versions/9');
  await assert.rejects(() => client.batchCommitTables({ operations: [{}] }), { lanceCode: 'INVALID_ARGUMENT' });
  await assert.rejects(() => client.batchCreateTableVersions({ entries: [] }), { lanceCode: 'INVALID_ARGUMENT' });
  await assert.rejects(() => client.batchDeleteTableVersions({ id, ranges: [{ startVersion: 2n, endVersion: 1n }] }), { lanceCode: 'INVALID_ARGUMENT' });
  const invalid = catalog(() => ({ results: [{ deregister_table: {} }] }));
  await assert.rejects(() => invalid.batchCommitTables({ operations: [{ declareTable: { id } }] }), { lanceCode: 'CORRUPT_FILE' });
});

test('validates batch commit operations before sending a request', async () => {
  const client = catalog(() => { throw new Error('Invalid requests must not be sent'); });
  const entry = { id, version: 9n, manifestPath: 'versions/9' };
  const invalid = { lanceCode: 'INVALID_ARGUMENT' };
  for (const operations of [
    [], [{}], [{ declareTable: { id }, deregisterTable: { id } }],
    [{ createTableVersion: { ...entry, version: -1n } }],
    [{ createTableVersion: { ...entry, manifestPath: '' } }],
    [{ createTableVersion: { ...entry, manifestSize: -1n } }],
    [{ createTableVersion: { ...entry, namingScheme: 'V3' } }],
    [{ deleteTableVersions: { id, ranges: [] } }],
    ...[
      { startVersion: -1n, endVersion: 1n },
      { startVersion: 0x8000_0000_0000_0000n, endVersion: -1n },
      { startVersion: 0n, endVersion: -2n },
      { startVersion: 0n, endVersion: 0x8000_0000_0000_0000n },
      { startVersion: 1n, endVersion: -1n },
      { startVersion: 2n, endVersion: 2n },
    ].map((range) => [{ deleteTableVersions: { id, ranges: [range] } }]),
  ]) await assert.rejects(() => client.batchCommitTables({ operations }), invalid);
});

test('serializes index, schema, backfill, and merge operations', async () => {
  const calls = [];
  const client = catalog(({ route, body, url }) => {
    calls.push({ route, body, url });
    if (route === 'merge_insert') return { num_updated_rows: '2', num_inserted_rows: '1', version: '9' };
    if (route === 'backfill_column') return { job_id: 'job' };
    return { version: '9', transaction_id: 'tx', fields: { id: { description: 'key' } } };
  });
  assert.deepEqual(await client.createTableIndex({ id, column: 'id', indexType: 'BTREE', numPartitions: 2 }), { transactionId: 'tx' });
  assert.deepEqual(await client.createTableScalarIndex({ id, column: 'id', indexType: 'BITMAP' }), { transactionId: 'tx' });
  assert.equal((await client.alterTableAddColumns({ id, newColumns: [{ name: 'double_id', expression: 'id * 2' }] })).version, 9n);
  assert.equal((await client.alterTableAlterColumns({ id, alterations: [{ path: 'id', rename: 'key', nullable: false }] })).version, 9n);
  assert.deepEqual((await client.updateFieldMetadata({ id, updates: [{ path: 'id', metadata: { description: 'key' }, replace: true }] })).fields, { id: { description: 'key' } });
  assert.equal((await client.alterTableDropColumns({ id, columns: ['old'] })).version, 9n);
  assert.deepEqual(await client.alterTableBackfillColumns({ id, column: 'key', readVersion: 8n, concurrency: 2 }), { jobId: 'job' });
  assert.deepEqual(await client.mergeInsertIntoTable({ id, data, on: ['id'], whenMatchedUpdateAll: true }), { numUpdatedRows: 2n, numInsertedRows: 1n, version: 9n });
  assert.equal(tableFromIPC(calls.at(-1).body).numRows, 2);
  assert.equal(calls.at(-1).url.searchParams.get('on'), 'id');
  await assert.rejects(() => client.createTableIndex({ id, column: 'id', indexType: '', numPartitions: 0 }), { lanceCode: 'INVALID_ARGUMENT' });
  await assert.rejects(() => client.alterTableAddColumns({ id, newColumns: [{ name: 'x' }] }), { lanceCode: 'INVALID_ARGUMENT' });
  await assert.rejects(() => client.updateFieldMetadata({ id, updates: [{ path: 'id', metadata: { x: 1 } }] }), { lanceCode: 'INVALID_ARGUMENT' });
  await assert.rejects(() => client.mergeInsertIntoTable({ id, data, on: [] }), { lanceCode: 'INVALID_ARGUMENT' });
});

test('reads and updates versioned tables, tags, branches, and indexes', async () => {
  const calls = [];
  const client = catalog(({ route, body, url }) => {
    calls.push({ route, body, url });
    if (route === 'update') return { updated_rows: '4', version: '10', transaction_id: 'tx', properties: { owner: 'data' } };
    if (route === 'list') {
      if (url.pathname.includes('/tags/')) return { tags: { release: { version: '9', manifestSize: '128', branch: 'main' } }, page_token: 't' };
      if (url.pathname.includes('/branches/')) return { branches: { feature: { parentBranch: 'main', parentVersion: '9', createAt: '123', manifestSize: '128', metadata: { owner: 'data' } } }, page_token: 'b' };
      return { indexes: [{ index_name: 'idx', index_uuid: 'uuid', columns: ['id'], status: 'ready', index_type: 'BTREE',
        type_url: 'type', num_indexed_rows: '8', num_unindexed_rows: '1', size_bytes: '128', num_segments: '2',
        created_at: 'today', index_version: '9', index_details: 'details' }], page_token: 'i' };
    }
    if (route === 'stats' && url.pathname.includes('/index/')) return { distance_type: 'l2', index_type: 'IVF', num_indexed_rows: '8', num_unindexed_rows: '1', num_indices: '2' };
    if (route === 'stats') return { total_bytes: 100, num_rows: 8, num_indices: 2, fragment_stats: {
      num_fragments: 3, num_small_fragments: 1, lengths: { min: 1, max: 4, mean: 2, p25: 1, p50: 3, p75: 4, p99: 4 },
    } };
    if (route === 'create' && url.pathname.includes('/version/')) return { version, transaction_id: 'v9' };
    if (route === 'describe' && url.pathname.includes('/version/')) return { version };
    return { transaction_id: 'tx' };
  });
  assert.deepEqual(await client.updateTable({ id, branch: 'feature', predicate: 'id > 0', updates: [['id', 'id + 1']], properties: { owner: 'data' } }),
    { updatedRows: 4n, version: 10n, transactionId: 'tx', properties: { owner: 'data' } });
  assert.deepEqual(await client.listTableTags({ id, limit: 1 }), { tags: { release: { version: 9n, manifestSize: 128n, branch: 'main' } }, pageToken: 't' });
  assert.deepEqual(await client.listTableBranches({ id, limit: 1 }), { branches: { feature: { parentBranch: 'main', parentVersion: 9n, createAt: 123n, manifestSize: 128n, metadata: { owner: 'data' } } }, pageToken: 'b' });
  assert.deepEqual(await client.listTableIndices({ id, version: 9n, branch: 'feature' }), { indexes: [{
    indexName: 'idx', indexUuid: 'uuid', columns: ['id'], status: 'ready', indexType: 'BTREE', typeUrl: 'type',
    numIndexedRows: 8n, numUnindexedRows: 1n, sizeBytes: 128n, numSegments: 2n, createdAt: 'today', indexVersion: 9n, indexDetails: 'details',
  }], pageToken: 'i' });
  assert.deepEqual(await client.describeTableIndexStats({ id, indexName: 'idx', version: 9n }),
    { distanceType: 'l2', indexType: 'IVF', numIndexedRows: 8n, numUnindexedRows: 1n, numIndices: 2n });
  assert.deepEqual(await client.getTableStats({ id }), { totalBytes: 100, numRows: 8, numIndices: 2, fragmentStats: {
    numFragments: 3, numSmallFragments: 1, lengths: { min: 1, max: 4, mean: 2, p25: 1, p50: 3, p75: 4, p99: 4 },
  } });
  assert.equal((await client.createTableVersion({ id, version: 9n, manifestPath: 'versions/9', manifestSize: 128n, namingScheme: 'V2' })).transactionId, 'v9');
  assert.equal((await client.describeTableVersion({ id, version: 9n })).version.version, 9n);
  assert.deepEqual(await client.dropTableIndex({ id, indexName: 'idx', branch: 'feature' }), { transactionId: 'tx' });
  assert.deepEqual(await client.updateTableTag({ id, tag: 'release', version: 9n }), { transactionId: 'tx' });
  assert.deepEqual(await client.deleteTableTag({ id, tag: 'release' }), { transactionId: 'tx' });
  assert.deepEqual(await client.deleteTableBranch({ id, name: 'feature' }), { transactionId: 'tx' });
  assert.deepEqual(await client.restoreTable({ id, version: 9n, branch: 'feature' }), { transactionId: 'tx' });
  assert.equal(calls[0].body.updates[0][1], 'id + 1');
  await assert.rejects(() => client.updateTable({ id, updates: [] }), { lanceCode: 'INVALID_ARGUMENT' });
  await assert.rejects(() => client.describeTableIndexStats({ id, indexName: '' }), { lanceCode: 'INVALID_ARGUMENT' });
  await assert.rejects(() => client.createTableVersion({ id, version: -1n, manifestPath: 'x' }), { lanceCode: 'INVALID_ARGUMENT' });
  await assert.rejects(() => catalog(() => ({ indexes: [{}] })).listTableIndices({ id }), { lanceCode: 'CORRUPT_FILE' });
});

test('serializes transaction actions and materialized view jobs', async () => {
  const calls = [];
  const client = catalog(({ route, body, url }) => {
    calls.push({ route, body, url });
    if (url.pathname.includes('/transaction/')) return { status: 'Running', properties: { owner: 'data' } };
    if (route === 'refresh') return { job_id: 'refresh-job' };
    return { version: '9', job_id: null };
  });
  assert.deepEqual(await client.describeTransaction({ id }), { status: 'running', properties: { owner: 'data' } });
  assert.deepEqual(await client.alterTransaction({ id, actions: [
    { setStatusAction: { status: 'Succeeded' } }, { setPropertyAction: { key: 'a', value: 'b', mode: 'Overwrite' } },
    { unsetPropertyAction: { key: 'old', mode: 'Skip' } },
  ] }), { status: 'running', properties: { owner: 'data' } });
  assert.equal(calls[1].body.actions[1].setPropertyAction.value, 'b');
  const view = { id, sourceQuery: 'SELECT id FROM events', outputSchema: 'schema' };
  assert.deepEqual(await client.createMaterializedView({ ...view, kind: 'query', withNoData: true }), { version: 9n, jobId: null });
  const udtfSpec = { kind: 'chunker', udtf: 'image', udtfSha: 'sha', udtfName: 'split', udtfVersion: '1', inputColumns: ['body'],
    partitionBy: 'id', partitionByIndexedColumn: 'id', numCpus: 1, numGpus: 0, memory: 1024, errorHandling: {}, batch: true,
    manifest: 'manifest', manifestChecksum: 'sum' };
  await client.createMaterializedView({ ...view, kind: 'chunker', udtfSpec, autoRefresh: true });
  assert.equal(calls.at(-1).body.udtf_spec.manifest_checksum, 'sum');
  assert.deepEqual(await client.refreshMaterializedView({ id, srcVersion: 9n, maxRowsPerFragment: 100, concurrency: 2,
    intraApplierConcurrency: 1, sourceTaskSize: 10, cluster: 'small', outputLimit: 20, manifest: 'm' }), { jobId: 'refresh-job' });
  await assert.rejects(() => client.alterTransaction({ id, actions: [{}] }), { lanceCode: 'INVALID_ARGUMENT' });
  await assert.rejects(() => client.createMaterializedView({ ...view, kind: 'udtf' }), { lanceCode: 'INVALID_ARGUMENT' });
  await assert.rejects(() => catalog(() => ({ status: 'unknown' })).describeTransaction({ id }), { lanceCode: 'CORRUPT_FILE' });
});

test('serializes virtual column additions and changes', async () => {
  const calls = [];
  const client = catalog(({ route, body }) => {
    calls.push({ route, body });
    return new Response('{"version":9007199254740993}');
  });
  const virtualColumn = {
    inputColumns: ['body'], outputs: [{ column: 'embedding', structField: 'vector',
      dataType: { type: 'float32' }, nullable: true, metadata: { model: 'small' } }],
    image: 'example/model:1', udf: 'encode', udfName: 'encoder', udfVersion: '1',
    udfBackend: 'container', autoBackfill: true, manifest: 'model.json',
    manifestChecksum: 'abc', fieldMetadata: { owner: 'search' },
  };
  assert.deepEqual(await client.alterTableAddColumns({ id, branch: 'feature', newColumns: [
    { name: 'embedding', virtualColumn }, { name: 'copy', computed: 'id', virtualColumn: null },
  ] }), { version: 9007199254740993n });
  assert.deepEqual(calls[0], { route: 'add_columns', body: { id, branch: 'feature', new_columns: [
    { name: 'embedding', virtual_column: {
      input_columns: ['body'], outputs: [{ column: 'embedding', struct_field: 'vector',
        data_type: { type: 'float32' }, nullable: true, metadata: { model: 'small' } }],
      image: 'example/model:1', udf: 'encode', udf_name: 'encoder', udf_version: '1',
      udf_backend: 'container', auto_backfill: true, manifest: 'model.json',
      manifest_checksum: 'abc', field_metadata: { owner: 'search' },
    } }, { name: 'copy', computed: 'id', virtual_column: null },
  ] } });
  await client.alterTableAlterColumns({ id, alterations: [
    { path: 'embedding', virtualColumn: { inputColumns: ['summary'], udfBackend: null,
      autoBackfill: false, manifestChecksum: 'def', fieldMetadata: { owner: 'data' } } },
    { path: 'old', virtualColumn: null },
  ] });
  assert.deepEqual(calls[1].body.alterations, [
    { path: 'embedding', virtual_column: { input_columns: ['summary'], udf_backend: null,
      auto_backfill: false, manifest_checksum: 'def', field_metadata: { owner: 'data' } } },
    { path: 'old', virtual_column: null },
  ]);
  for (const column of [
    { name: '', expression: '1' }, { name: 'x', expression: '' },
    { name: 'x', virtualColumn: { ...virtualColumn, inputColumns: [] } },
    { name: 'x', virtualColumn: { ...virtualColumn, outputs: [{ ...virtualColumn.outputs[0], structField: '' }] } },
  ]) {
    await assert.rejects(() => client.alterTableAddColumns({ id, newColumns: [column] }), { lanceCode: 'INVALID_ARGUMENT' });
  }
  for (const alteration of [{ path: '' }, { path: 'x' }, { path: 'x', rename: '' }]) {
    await assert.rejects(() => client.alterTableAlterColumns({ id, alterations: [alteration] }), { lanceCode: 'INVALID_ARGUMENT' });
  }
});

test('manages REST namespaces, table registrations, and version listings', async () => {
  const calls = [];
  const client = catalog(({ route, url, body, init }) => {
    calls.push({ route, url, body, init });
    const path = url.pathname;
    if (path.includes('/namespace/')) {
      if (route === 'create') return { properties: { owner: 'data' } };
      if (route === 'describe') return { properties: null };
      if (route === 'list') return path.includes('/table/')
        ? { tables: ['events'], page_token: 'next' }
        : { namespaces: ['analytics'], page_token: 'next' };
      return {};
    }
    if (path.endsWith('/table/')) return { tables: ['analytics.events'], page_token: 'next' };
    if (path.endsWith('/version/list')) return { versions: [{ ...version, timestamp_millis: '123', metadata: { owner: 'data' } }], page_token: 'next' };
    if (route === 'create') return { location: 'events.lance', version: '9', properties: { owner: 'data' }, storage_options: { region: 'local' }, transaction_id: 'tx' };
    if (route === 'insert') return { num_inserted_rows: 2, version: '10' };
    if (route === 'delete') return { version: '11', transaction_id: 'tx' };
    if (route === 'declare') return {};
    if (route === 'register') return { location: 'events.lance', properties: { owner: 'data' } };
    if (route === 'drop') return { id, location: 'events.lance', properties: { owner: 'data' }, transaction_id: 'tx' };
    if (route === 'schema_metadata/update'.split('/').at(-1)) return { owner: 'data' };
    if (route === 'describe') return { location: 'events.lance', table_uri: 'uri', table: 'events', namespace: ['analytics'],
      version: '9', schema: { fields: [] }, stats: { num_deleted_rows: 0, num_fragments: 1 },
      metadata: { source: 'test' }, properties: { owner: 'data' }, managed_versioning: true, is_only_declared: false };
    return {};
  });
  assert.deepEqual(await client.createNamespace({ id: ['analytics'], mode: 'ExistOk', properties: { owner: 'data' } }), { properties: { owner: 'data' } });
  assert.deepEqual(await client.describeNamespace({ id: ['analytics'] }), { properties: null });
  assert.deepEqual(await client.listTables({ id: ['analytics'], limit: 1, includeDeclared: true }), { tables: ['events'], pageToken: 'next' });
  assert.deepEqual(await client.listAllTables({ limit: 1, delimiter: '.' }), { tables: ['analytics.events'], pageToken: 'next' });
  assert.deepEqual(await client.dropNamespace({ id: ['analytics'], behavior: 'Cascade' }), {});
  assert.deepEqual(await client.createTable({ id, data, properties: { owner: 'data' } }),
    { location: 'events.lance', version: 9n, properties: { owner: 'data' }, storageOptions: { region: 'local' }, transactionId: 'tx' });
  assert.deepEqual(JSON.parse(calls.at(-1).url.searchParams.get('properties')), { owner: 'data' });
  await assert.rejects(() => client.createTable({ id, data, location: 'events.lance' }), { lanceCode: 'UNSUPPORTED_FEATURE' });
  assert.equal(tableFromIPC(calls.at(-1).body).numRows, 2);
  assert.deepEqual(await client.insertIntoTable({ id, data, branch: 'feature' }), { numInsertedRows: 2, version: 10n });
  assert.equal(calls.at(-1).url.searchParams.get('branch'), 'feature');
  assert.deepEqual(await client.deleteFromTable({ id, predicate: 'id = 1', branch: 'feature' }), { version: 11n, transactionId: 'tx' });
  assert.deepEqual(await client.listTableVersions({ id, descending: true, limit: 2 }), {
    versions: [{ version: 9n, manifestPath: 'versions/9', manifestSize: 128n, eTag: 'etag', timestampMillis: 123n, metadata: { owner: 'data' } }],
    pageToken: 'next',
  });
  assert.deepEqual(await client.declareTable({ id, location: 'events.lance' }), { location: 'events.lance' });
  assert.deepEqual(await client.registerTable({ id, location: 'events.lance', properties: { owner: 'data' } }),
    { location: 'events.lance', properties: { owner: 'data' } });
  assert.deepEqual(await client.deregisterTable({ id }), {});
  assert.deepEqual(await client.dropTable({ id }), { id, location: 'events.lance', properties: { owner: 'data' }, transactionId: 'tx' });
  assert.deepEqual(await client.updateTableSchemaMetadata({ id, metadata: { owner: 'data' }, branch: 'feature' }), { owner: 'data' });
  assert.deepEqual(await client.describeTable({ id, withTableUri: true }), {
    location: 'events.lance', tableUri: 'uri', table: 'events', namespace: ['analytics'], version: 9n,
    schema: { fields: [] }, stats: { numDeletedRows: 0, numFragments: 1 }, metadata: { source: 'test' },
    properties: { owner: 'data' }, managedVersioning: true, isOnlyDeclared: false,
  });
});

test('rejects malformed REST operation responses and requests', async () => {
  const client = catalog(() => ({}));
  await assert.rejects(() => client.deleteFromTable({ id, predicate: '' }), { lanceCode: 'INVALID_ARGUMENT' });
  await assert.rejects(() => client.describeTable({ id }), { lanceCode: 'CORRUPT_FILE' });
  await assert.rejects(() => client.listTableVersions({ id }), { lanceCode: 'CORRUPT_FILE' });
  await assert.rejects(() => client.getTableStats({ id }), { lanceCode: 'CORRUPT_FILE' });
  await assert.rejects(() => client.getTableTagVersion({ id, tag: '' }), { lanceCode: 'INVALID_ARGUMENT' });
  await assert.rejects(() => client.createTableTag({ id, tag: 'release', version: -1n }), { lanceCode: 'INVALID_ARGUMENT' });
  await assert.rejects(() => client.deleteTableBranch({ id, name: 'main' }), { lanceCode: 'INVALID_ARGUMENT' });
  await assert.rejects(() => client.countTableRows({ id }), { lanceCode: 'CORRUPT_FILE' });
  await assert.rejects(() => catalog(() => ({ location: 'x', schema: {} })).describeTable({ id }), { lanceCode: 'CORRUPT_FILE' });
  await assert.rejects(() => catalog(() => ({ versions: [{ version: '1' }] })).listTableVersions({ id }), { lanceCode: 'CORRUPT_FILE' });
});
