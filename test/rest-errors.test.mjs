import assert from 'node:assert/strict';
import { test } from 'node:test';
import { LanceRestCatalog, LanceRestError } from '../dist/index.js';

function catalog(status, body) {
  return new LanceRestCatalog('https://catalog.example', {
    fetch: async () => new Response(body, { status }),
  });
}

test('preserves namespace error codes and details across REST failures', async () => {
  const codes = [
    ['UNSUPPORTED_FEATURE', [0]],
    ['NOT_FOUND', [1, 4, 6, 8, 10, 11, 12, 22]],
    ['CONFLICT', [2, 3, 5, 7, 9, 14, 23]],
    ['INVALID_ARGUMENT', [13, 19, 20]],
    ['IO_FAILURE', [15, 16, 17, 21]],
    ['INTERNAL_ERROR', [18]],
  ];
  for (const [expected, values] of codes) {
    for (const code of values) {
      const client = catalog(500, JSON.stringify({
        code, error: 'Remote error', detail: 'Operation failed',
        context: { table: 'events' }, instance: 'request-1',
      }));
      await assert.rejects(() => client.describeTable({ id: ['events'] }), (error) => {
        assert.ok(error instanceof LanceRestError);
        assert.equal(error.lanceCode, expected);
        assert.equal(error.httpStatus, 500);
        assert.equal(error.namespaceCode, code);
        assert.equal(error.message, 'Remote error: Operation failed');
        assert.deepEqual(error.context, { table: 'events' });
        assert.equal(error.instance, 'request-1');
        return true;
      });
    }
  }
});

test('maps HTTP failures when namespace error details are unavailable', async () => {
  for (const [status, expected] of [
    [400, 'INVALID_ARGUMENT'], [404, 'NOT_FOUND'], [406, 'UNSUPPORTED_FEATURE'],
    [409, 'CONFLICT'], [429, 'IO_FAILURE'], [502, 'IO_FAILURE'], [503, 'IO_FAILURE'],
    [504, 'IO_FAILURE'], [500, 'INTERNAL_ERROR'], [403, 'IO_FAILURE'],
  ]) {
    for (const body of [null, 'not json', '[]', '{"code":"2"}']) {
      const client = catalog(status, body);
      await assert.rejects(() => client.describeTable({ id: ['events'] }), (error) => {
        assert.equal(error.lanceCode, expected);
        assert.equal(error.namespaceCode, undefined);
        assert.match(error.message, new RegExp(`HTTP ${status}`));
        return true;
      });
    }
  }
  const unknown = catalog(409, '{"code":99,"detail":"Try again"}');
  await assert.rejects(() => unknown.describeTable({ id: ['events'] }), {
    lanceCode: 'CONFLICT', namespaceCode: 99, message: 'Try again',
  });
});

test('rejects malformed table metadata returned by the catalog', async () => {
  for (const patch of [
    { location: null }, { location: 1 }, { stats: [] },
    { stats: { num_deleted_rows: -1, num_fragments: 1 } },
    { stats: { num_deleted_rows: 0, num_fragments: 1.5 } },
    { metadata: [] }, { metadata: { owner: 1 } }, { properties: { owner: false } },
    { namespace: ['analytics', 1] }, { table_uri: 1 }, { table: [] },
    { version: '-1' }, { schema: { fields: 'id' } },
    { managed_versioning: 1 }, { is_only_declared: 'true' },
  ]) {
    const client = catalog(200, JSON.stringify({ location: 'events.lance', ...patch }));
    await assert.rejects(() => client.describeTable({ id: ['events'] }),
      { lanceCode: 'CORRUPT_FILE' }, JSON.stringify(patch));
  }
});

test('validates version, tag, branch, and index response contents', async () => {
  const id = ['events'];
  const index = { index_name: 'id_idx', index_uuid: 'uuid', columns: ['id'], status: 'ready' };
  const cases = [
    [{ versions: {} }, (client) => client.listTableVersions({ id })],
    [{ versions: [null] }, (client) => client.listTableVersions({ id })],
    [{ versions: [{ version: '-1', manifest_path: 'v1' }] }, (client) => client.listTableVersions({ id })],
    [{ versions: [{ version: '1', manifest_path: 'v1', timestamp_millis: '-9223372036854775809' }] },
      (client) => client.listTableVersions({ id })],
    [{ tags: [] }, (client) => client.listTableTags({ id })],
    [{ tags: { latest: { version: '1' } } }, (client) => client.listTableTags({ id })],
    [{ branches: { feature: { parentVersion: '1', manifestSize: '2' } } },
      (client) => client.listTableBranches({ id })],
    [{ branches: { feature: { parentVersion: '1', createAt: '1', manifestSize: '-1' } } },
      (client) => client.listTableBranches({ id })],
    [{ indexes: [null] }, (client) => client.listTableIndices({ id })],
    ...[{ columns: [1] }, { status: null }, { num_indexed_rows: '-1' },
      { size_bytes: '9223372036854775808' }, { index_version: 1.5 }]
      .map((patch) => [{ indexes: [{ ...index, ...patch }] }, (client) => client.listTableIndices({ id })]),
    [{ status: 'unknown' }, (client) => client.describeTransaction({ id: ['txn'] })],
    [{ status: 'running', properties: null }, (client) => client.describeTransaction({ id: ['txn'] })],
  ];
  for (const [body, request] of cases) {
    await assert.rejects(() => request(catalog(200, JSON.stringify(body))),
      { lanceCode: 'CORRUPT_FILE' }, JSON.stringify(body));
  }
});

test('validates catalog mutations before sending requests', async () => {
  const id = ['events'];
  let calls = 0;
  const client = new LanceRestCatalog('https://catalog.example', { fetch: async () => {
    calls += 1;
    return new Response('{}');
  } });
  const requests = [
    ...[[], [{ path: '', metadata: {} }], [{ path: 'id', metadata: null }],
      [{ path: 'id', metadata: [] }], [{ path: 'id', metadata: { owner: 1 } }],
      [{ path: 'id', metadata: {}, replace: 'yes' }]]
      .map((updates) => () => client.updateFieldMetadata({ id, updates })),
    ...[[], [{ startVersion: -1n, endVersion: 2n }], [{ startVersion: 0n, endVersion: -2n }],
      [{ startVersion: 1n, endVersion: -1n }], [{ startVersion: 2n, endVersion: 2n }]]
      .map((ranges) => () => client.batchDeleteTableVersions({ id, ranges })),
    ...[{ kind: 'unknown', sourceQuery: 'SELECT 1', outputSchema: '{}' },
      { kind: 'query', sourceQuery: 'SELECT 1', outputSchema: '{}', udtfSpec: {} },
      { kind: 'udtf', sourceQuery: 'SELECT 1', outputSchema: '{}' }]
      .map((request) => () => client.createMaterializedView({ id, ...request })),
  ];
  for (const request of requests) await assert.rejects(request, { lanceCode: 'INVALID_ARGUMENT' });
  assert.equal(calls, 0);
});

test('validates field metadata returned by the catalog', async () => {
  const request = { id: ['events'], updates: [{ path: 'id', metadata: { owner: 'data' } }] };
  for (const fields of [[], { id: null }, { id: [] }, { id: { owner: 1 } }]) {
    const client = catalog(200, JSON.stringify({ version: '1', fields }));
    await assert.rejects(() => client.updateFieldMetadata(request), { lanceCode: 'CORRUPT_FILE' });
  }
  const client = catalog(200, '{"version":"1","fields":{"id":{"owner":"data"}}}');
  assert.deepEqual(await client.updateFieldMetadata(request), { version: 1n, fields: { id: { owner: 'data' } } });
});
