import assert from 'node:assert/strict';
import { test } from 'node:test';
import { FetchLanceStorage } from '../dist/io/fetch-storage.js';

const list = async () => [];
const response = (status, body, headers = {}) => new Response(body, { status, headers });
const store = (fetch, options = {}) => new FetchLanceStorage('https://example.test/table', { list, fetch, ...options });

test('probes HTTP file sizes and reads bounded byte ranges', async () => {
  for (const head of [response(405, null), response(501, null), response(200, null),
    response(200, null, { 'content-length': '03' })]) {
    const calls = [];
    const storage = store(async (url, init) => {
      calls.push([url, init]);
      if (init.method === 'HEAD') return head;
      const range = init.headers.Range;
      if (range === 'bytes=0-0') return response(206, Uint8Array.of(7), { 'content-range': 'bytes 0-0/3' });
      assert.equal(range, 'bytes=1-2');
      return response(206, Uint8Array.of(8, 9), { 'content-range': 'bytes 1-2/*' });
    });
    const file = await storage.open('data/a b.lance');
    assert.equal(file.size, 3n);
    assert.deepEqual(await file.read(1n, 99), Uint8Array.of(8, 9));
    assert.deepEqual(await file.read(3n, 1), new Uint8Array());
    assert.deepEqual(await file.read(0n, 0), new Uint8Array());
    await assert.rejects(file.read(-1n, 1), { lanceCode: 'INVALID_ARGUMENT' });
    await assert.rejects(file.read(0n, 0.5), { lanceCode: 'INVALID_ARGUMENT' });
    const controller = new AbortController();
    controller.abort();
    await assert.rejects(file.read(0n, 1, { signal: controller.signal }), { name: 'AbortError' });
    assert.ok(calls.every(([url, init]) => url === 'https://example.test/table/data/a%20b.lance' && init.redirect === 'error'));
  }
  const empty = store(async (_url, init) => init.method === 'HEAD'
    ? response(405, null) : response(416, null, { 'content-range': 'bytes */0' }));
  assert.equal((await empty.open('empty')).size, 0n);
});

test('reports malformed HTTP metadata and range responses', async () => {
  for (const [head, probe, code] of [
    [response(403, null), null, 'IO_FAILURE'],
    [response(405, null), response(206, Uint8Array.of(1), { 'content-range': 'bytes 1-1/5' }), 'CORRUPT_FILE'],
    [response(405, null), response(206, Uint8Array.of(1, 2), { 'content-range': 'bytes 0-0/5' }), 'CORRUPT_FILE'],
    [response(405, null), response(200, Uint8Array.of(1)), 'UNSUPPORTED_FEATURE'],
    [response(405, null), response(500, null), 'IO_FAILURE'],
  ]) {
    const storage = store(async (_url, init) => init.method === 'HEAD' ? head : probe);
    await assert.rejects(storage.open('file'), { lanceCode: code });
  }
  for (const [result, code] of [
    [response(200, Uint8Array.of(1)), 'UNSUPPORTED_FEATURE'], [response(500, null), 'IO_FAILURE'],
    [response(206, Uint8Array.of(1), { 'content-range': 'bytes 1-1/3' }), 'CORRUPT_FILE'],
    [response(206, Uint8Array.of(1), { 'content-range': 'bytes 0-1/4' }), 'CORRUPT_FILE'],
    [response(206, Uint8Array.of(1), { 'content-range': 'bytes 0-1/3' }), 'IO_FAILURE'],
  ]) {
    const storage = store(async (_url, init) => init.method === 'HEAD'
      ? response(200, null, { 'content-length': '3' }) : result);
    const file = await storage.open('file');
    await assert.rejects(file.read(0n, 2), { lanceCode: code });
  }
  const failed = store(async () => { throw new Error('network'); });
  await assert.rejects(failed.open('file'), (error) => error.lanceCode === 'IO_FAILURE' && error.cause?.message === 'network');
});

test('validates HTTP storage paths, listings, and external bases', async () => {
  const fetch = async () => response(200, null, { 'content-length': '0' });
  assert.throws(() => new FetchLanceStorage('bad', { list, fetch }), { lanceCode: 'INVALID_ARGUMENT' });
  assert.throws(() => new FetchLanceStorage('file:///tmp', { list, fetch }), { lanceCode: 'UNSUPPORTED_FEATURE' });
  assert.throws(() => new FetchLanceStorage('https://user:pass@example.test', { list, fetch }), { lanceCode: 'INVALID_ARGUMENT' });
  assert.throws(() => store(fetch, { allowedExternalBasePaths: ['https://other.test/path?x=1'] }), { lanceCode: 'INVALID_ARGUMENT' });
  for (const paths of [null, [12], ['elsewhere'], ['data/../file']]) {
    const storage = store(fetch, { list: async () => paths });
    await assert.rejects(storage.list('data'), (error) => ['IO_FAILURE', 'INVALID_ARGUMENT'].includes(error.lanceCode));
  }
  const storage = store(fetch, { list: async () => ['data', 'data/a'], listRecursive: async () => ['data/a/b'],
    allowedExternalBasePaths: ['https://other.test/allowed'] });
  assert.deepEqual(await storage.list('data'), ['data', 'data/a']);
  assert.deepEqual(await storage.listRecursive('data'), ['data/a/b']);
  assert.equal((await storage.openBasePath('https://other.test/allowed', 'file')).size, 0n);
  assert.equal((await storage.openExternalBlob('https://other.test/allowed/file?token=1#part')).size, 0n);
  await assert.rejects(storage.openBasePath('https://other.test/allowed-other', 'file'), { lanceCode: 'UNSUPPORTED_FEATURE' });
  await assert.rejects(storage.openExternalBlob('file:///tmp/file'), { lanceCode: 'UNSUPPORTED_FEATURE' });
  await assert.rejects(storage.openExternalBlob('https://user@example.test/table/file'), { lanceCode: 'INVALID_ARGUMENT' });
  await assert.rejects(storage.open('../file'), { lanceCode: 'INVALID_ARGUMENT' });
});

test('resolves relative HTTP bases and rejects unsafe base URLs', async () => {
  const requested = [];
  const fetch = async (url) => {
    requested.push(url);
    return response(200, null, { 'content-length': '0' });
  };
  const storage = store(fetch);
  assert.equal((await storage.openBasePath('nested', 'a b')).size, 0n);
  assert.deepEqual(requested, ['https://example.test/table/nested/a%20b']);
  for (const [base, code] of [
    ['file:///table', 'UNSUPPORTED_FEATURE'],
    ['https://user@example.test/table', 'INVALID_ARGUMENT'],
    ['https://example.test/table?token=1', 'INVALID_ARGUMENT'],
    ['../outside', 'UNSUPPORTED_FEATURE'],
  ]) await assert.rejects(() => storage.openBasePath(base, 'file'), { lanceCode: code });
  await assert.rejects(() => storage.openExternalBlob('invalid'), { lanceCode: 'INVALID_ARGUMENT' });
  assert.throws(() => new FetchLanceStorage('https://example.test', {}), { lanceCode: 'INVALID_ARGUMENT' });
  assert.throws(() => store(fetch, { allowedExternalBasePaths: 'https://other.test' }),
    { lanceCode: 'INVALID_ARGUMENT' });
});
