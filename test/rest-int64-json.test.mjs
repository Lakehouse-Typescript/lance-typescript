import assert from 'node:assert/strict';
import { test } from 'node:test';
import { LanceRestCatalog } from '../dist/index.js';

const id = ['events'];
function catalog(body, inspect = () => {}) {
  return new LanceRestCatalog('https://catalog.example', {
    fetch: async (url, init) => {
      inspect(new URL(url), init);
      return new Response(body);
    },
  });
}

test('preserves integer precision in REST JSON with escaped keys and strings', async () => {
  const body = String.raw`{
    "versions": [
      { "versi\u006fn" : 9223372036854775807, "manifest_path": "versions/1",
        "manifest_size": 9007199254740993, "timestamp_millis": -9223372036854775808,
        "metadata": { "note": "quoted \"version\":123 and \\ paths", "version": "123" } },
      { "version": 2e3, "manifest_path": "versions/2", "timestamp_millis": 1e3 }
    ], "page_token": "next"
  }`;
  assert.deepEqual(await catalog(body).listTableVersions({ id }), {
    versions: [
      { version: 9223372036854775807n, manifestPath: 'versions/1',
        manifestSize: 9007199254740993n, timestampMillis: -9223372036854775808n,
        metadata: { note: 'quoted "version":123 and \\ paths', version: '123' } },
      { version: 2000n, manifestPath: 'versions/2', timestampMillis: 1000n },
    ],
    pageToken: 'next',
  });
  for (const value of ['1.5', '9223372036854775808', '-1', 'null', '"01"']) {
    const response = `{"versions":[{"version":${value},"manifest_path":"v"}]}`;
    await assert.rejects(() => catalog(response).listTableVersions({ id }), { lanceCode: 'CORRUPT_FILE' });
  }
});

test('preserves branch integers and handles optional REST response fields', async () => {
  const branches = String.raw`{"branches":{"feature":{"parentBranch":"main",
    "parentVersion":9007199254740993,"createAt":-123,"manifestSize":9223372036854775807}}}`;
  assert.deepEqual(await catalog(branches).listTableBranches({ id }), {
    branches: { feature: { parentBranch: 'main', parentVersion: 9007199254740993n,
      createAt: -123n, manifestSize: 9223372036854775807n } },
  });
  const rename = catalog('{"transaction_id":"move"}', (url, init) => {
    assert.match(url.pathname, /\/rename$/);
    assert.deepEqual(JSON.parse(init.body), { id, new_table_name: 'archive', new_namespace_id: ['cold'] });
  });
  assert.deepEqual(await rename.renameTable({ id, newTableName: 'archive', newNamespaceId: ['cold'] }),
    { transactionId: 'move' });
  const view = { id, kind: 'query', sourceQuery: 'select * from events', outputSchema: '{}' };
  assert.deepEqual(await catalog('{"version":9007199254740993,"job_id":"job-1"}').createMaterializedView(view),
    { version: 9007199254740993n, jobId: 'job-1' });
  assert.deepEqual(await catalog('{"version":1}').createMaterializedView(view), { version: 1n });
});
