import assert from 'node:assert/strict';
import { getEventListeners } from 'node:events';
import { Readable, Writable } from 'node:stream';
import { test } from 'node:test';
import { S3Client } from '@aws-sdk/client-s3';
import { S3LanceStorage } from '../dist/s3.js';
import { GoogleCloudStorageLanceStorage } from '../dist/gcs.js';
import { AzureBlobLanceStorage } from '../dist/azure.js';
import { FetchLanceStorage, ObjectStoreLanceStorage } from '../dist/web.js';
import { LanceError } from '../dist/errors.js';
import { readableStorageForLanceBranch, storageForLanceBranch } from '../dist/io/branch-storage.js';

const bytes = (...values) => Uint8Array.of(...values);
function failure(status, code = '') {
  return Object.assign(new Error(code || String(status)), { code, statusCode: status, $metadata: { httpStatusCode: status } });
}
function memory() {
  const objects = new Map();
  let generation = 0;
  const key = (bucket, name) => `${bucket}/${name}`;
  const get = (bucket, name) => {
    const object = objects.get(key(bucket, name));
    if (!object) throw failure(404, 'NotFound');
    return object;
  };
  const put = (bucket, name, contents, condition) => {
    const current = objects.get(key(bucket, name));
    if ((condition === '*' && current) || (condition !== undefined && condition !== '*' && current?.tag !== condition)) {
      throw failure(412, 'PreconditionFailed');
    }
    const object = { contents: Uint8Array.from(contents), tag: String(++generation) };
    objects.set(key(bucket, name), object);
    return object;
  };
  const remove = (bucket, name, condition) => {
    const current = get(bucket, name);
    if (condition !== undefined && condition !== '*' && current.tag !== condition) throw failure(412, 'PreconditionFailed');
    objects.delete(key(bucket, name));
  };
  const list = (bucket, prefix) => [...objects.keys()]
    .filter((name) => name.startsWith(key(bucket, prefix))).map((name) => name.slice(bucket.length + 1)).sort();
  return { objects, get, put, remove, list };
}

function s3Storage(store) {
  const client = new S3Client({ region: 'us-east-1', credentials: { accessKeyId: 'test', secretAccessKey: 'test' } });
  const calls = [];
  const uploads = new Map();
  let nextUpload = 0;
  client.send = async (command, options) => {
    const input = command.input;
    calls.push([command.constructor.name, input, options]);
    const { Bucket, Key } = input;
    switch (command.constructor.name) {
      case 'ListObjectsV2Command': {
        const names = store.list(Bucket, input.Prefix);
        if (input.Delimiter) {
          const entries = new Map();
          for (const name of names) {
            const rest = name.slice(input.Prefix.length);
            const separator = rest.indexOf(input.Delimiter);
            const key = separator < 0 ? name : input.Prefix + rest.slice(0, separator + 1);
            entries.set(key, separator < 0 ? 'file' : 'prefix');
          }
          const all = [...entries].sort(([a], [b]) => a.localeCompare(b));
          const start = Number(input.ContinuationToken ?? 0);
          const page = all.slice(start, start + 2);
          return { Contents: page.filter(([, kind]) => kind === 'file').map(([Key]) => ({ Key })),
            CommonPrefixes: page.filter(([, kind]) => kind === 'prefix').map(([Prefix]) => ({ Prefix })),
            IsTruncated: start + 2 < all.length,
            ...(start + 2 < all.length ? { NextContinuationToken: String(start + 2) } : {}) };
        }
        const start = Number(input.ContinuationToken ?? 0);
        const page = names.slice(start, start + 2);
        return { Contents: page.map((name) => ({ Key: name })), IsTruncated: start + 2 < names.length,
          ...(start + 2 < names.length ? { NextContinuationToken: String(start + 2) } : {}) };
      }
      case 'HeadObjectCommand': {
        const object = store.get(Bucket, Key);
        return { ContentLength: object.contents.length, ETag: object.tag };
      }
      case 'GetObjectCommand': {
        const object = store.get(Bucket, Key);
        if (input.IfMatch !== undefined && input.IfMatch !== object.tag) throw failure(412);
        const match = input.Range?.match(/^bytes=(\d+)-(\d+)$/u);
        const data = match ? object.contents.slice(Number(match[1]), Number(match[2]) + 1) : object.contents;
        return { ContentLength: data.length, Body: { transformToByteArray: async () => data } };
      }
      case 'PutObjectCommand':
        store.put(Bucket, Key, input.Body, input.IfNoneMatch ?? input.IfMatch);
        return {};
      case 'DeleteObjectCommand':
        store.remove(Bucket, Key, input.IfMatch);
        return {};
      case 'CreateMultipartUploadCommand': {
        const id = String(++nextUpload);
        uploads.set(id, []);
        return { UploadId: id };
      }
      case 'UploadPartCommand':
        uploads.get(input.UploadId).push(input.Body);
        return { ETag: String(input.PartNumber) };
      case 'CompleteMultipartUploadCommand':
        store.put(Bucket, Key, Buffer.concat(uploads.get(input.UploadId)), input.IfNoneMatch);
        uploads.delete(input.UploadId);
        return {};
      case 'AbortMultipartUploadCommand':
        uploads.delete(input.UploadId);
        return {};
      default: throw new Error(`Unexpected S3 request ${command.constructor.name}`);
    }
  };
  return { storage: new S3LanceStorage({ client, bucket: 'test-bucket', prefix: 'table', expectedBucketOwner: '123' }), calls, uploads };
}

function gcsStorage(store) {
  const calls = [];
  const client = {
    bucket(bucket) {
      return {
        async getFiles({ prefix, delimiter }) {
          const names = store.list(bucket, prefix);
          const files = names.filter((name) => !delimiter || !name.slice(prefix.length).includes('/'))
            .map((name) => ({ name }));
          const prefixes = delimiter ? [...new Set(names.flatMap((name) => {
            const separator = name.slice(prefix.length).indexOf('/');
            return separator < 0 ? [] : [name.slice(0, prefix.length + separator + 1)];
          }))] : [];
          return [files, null, { prefixes }];
        },
        file(name, options = {}) {
          const condition = options.preconditionOpts?.ifGenerationMatch;
          const check = () => {
            if (options.generation !== undefined && store.get(bucket, name).tag !== options.generation) throw failure(404);
          };
          const put = (data) => {
            const expected = String(condition ?? '');
            store.put(bucket, name, data, expected === '0' ? '*' : condition === undefined ? undefined : expected);
          };
          return {
            async getMetadata() {
              check();
              const object = store.get(bucket, name);
              return [{ size: String(object.contents.length), generation: object.tag }];
            },
            createReadStream(range = {}) {
              calls.push(['read', name, range, options]);
              return Readable.from((async function* () {
                check();
                const data = store.get(bucket, name).contents;
                const selected = data.slice(range.start ?? 0, range.end === undefined ? undefined : range.end + 1);
                yield selected.subarray(0, 1);
                yield selected.subarray(1);
              })());
            },
            async save(data, settings) {
              calls.push(['save', name, options, settings]);
              put(data);
            },
            createWriteStream(settings) {
              calls.push(['stream', name, options, settings]);
              const chunks = [];
              return new Writable({
                write(chunk, _encoding, callback) { chunks.push(chunk); callback(); },
                final(callback) {
                  try { put(Buffer.concat(chunks)); callback(); } catch (error) { callback(error); }
                },
              });
            },
            async delete() {
              if (condition !== undefined && store.get(bucket, name).tag !== String(condition)) throw failure(412);
              store.remove(bucket, name);
            },
          };
        },
      };
    },
  };
  return { storage: new GoogleCloudStorageLanceStorage({ client, bucket: 'test-bucket', prefix: 'table' }), calls };
}

function azureStorage(store, url = 'https://account.example.test') {
  const calls = [];
  const client = {
    url,
    getContainerClient(container) {
      const blob = (name) => {
        const condition = (conditions) => conditions?.ifNoneMatch ?? conditions?.ifMatch;
        const put = (data, options) => store.put(container, name, data, condition(options?.conditions));
        return {
          async getProperties() {
            const object = store.get(container, name);
            return { contentLength: object.contents.length, etag: object.tag };
          },
          async download(offset, count, options) {
            calls.push(['read', name, offset, count, options]);
            const object = store.get(container, name);
            if (options?.conditions?.ifMatch !== undefined && options.conditions.ifMatch !== object.tag) throw failure(412);
            const data = object.contents.slice(offset, count === undefined ? undefined : offset + count);
            return { readableStreamBody: Readable.from([data.subarray(0, 1), data.subarray(1)]) };
          },
          async deleteIfExists(options) {
            try { store.remove(container, name, condition(options?.conditions)); return { succeeded: true }; }
            catch (error) { if (error.statusCode === 404) return { succeeded: false }; throw error; }
          },
          async uploadData(data, options) { calls.push(['upload', name, options]); put(data, options); },
          async uploadStream(stream, size, concurrency, options) {
            calls.push(['stream', name, size, concurrency, options]);
            const chunks = [];
            for await (const chunk of stream) chunks.push(chunk);
            put(Buffer.concat(chunks), options);
          },
        };
      };
      return {
        async *listBlobsFlat({ prefix }) {
          for (const name of store.list(container, prefix)) yield { name };
        },
        async *listBlobsByHierarchy(delimiter, { prefix }) {
          const seen = new Set();
          for (const name of store.list(container, prefix)) {
            const separator = name.slice(prefix.length).indexOf(delimiter);
            const key = separator < 0 ? name : name.slice(0, prefix.length + separator + 1);
            if (!seen.has(key)) yield { name: key, kind: separator < 0 ? 'blob' : 'prefix' };
            seen.add(key);
          }
        },
        getBlobClient: blob,
        getBlockBlobClient: blob,
      };
    },
  };
  return { storage: new AzureBlobLanceStorage({
    client, container: 'test-bucket', prefix: 'table', streamBlockSize: 1024, streamConcurrency: 2,
  }), calls };
}

test('lists immediate cloud directories across pages', async () => {
  for (const make of [s3Storage, gcsStorage, azureStorage]) {
    const store = memory();
    for (const key of ['table/a.lance/_versions/1', 'table/a.lance/data/a',
      'table/b.lance/_versions/1', 'table/c.lance/_versions/1', 'table/root-file']) {
      store.put('test-bucket', key, bytes(1));
    }
    const { storage } = make(store);
    assert.deepEqual(await storage.listDirectories(''), ['a.lance', 'b.lance', 'c.lance']);
    assert.deepEqual(await storage.listDirectories('a.lance'), ['a.lance/_versions', 'a.lance/data']);
    assert.deepEqual(await storage.list('a.lance'), []);
  }
});

test('Azure resolves account-qualified Blob and DFS paths', async () => {
  const store = memory();
  store.put('test-bucket', 'folder/file name', bytes(3, 4));
  for (const endpoint of ['https://account.blob.core.windows.net', 'https://account.dfs.core.windows.net']) {
    const { storage } = azureStorage(store, endpoint);
    assert.equal(storage.getRootUri(), `az://test-bucket@${new URL(endpoint).host}/table/`);
    for (const host of ['account.blob.core.windows.net', 'ACCOUNT.dfs.core.windows.net']) {
      const uri = `az://test-bucket@${host}/folder/file%20name`;
      assert.deepEqual(await (await storage.openExternalBlob(uri)).read(0n, 2), bytes(3, 4));
      const base = `az://test-bucket@${host}/folder/`;
      assert.deepEqual(await (await storage.openBasePath(base, 'file name')).read(0n, 2), bytes(3, 4));
    }
    for (const [uri, code] of [
      ['az://test-bucket@other.blob.core.windows.net/folder/file', 'UNSUPPORTED_FEATURE'],
      ['az://%ZZ@account.blob.core.windows.net/folder/file', 'INVALID_ARGUMENT'],
      ['az://test-bucket@account.blob.core.windows.net/folder/%ZZ', 'INVALID_ARGUMENT'],
      ['az://test-bucket:password@account.blob.core.windows.net/folder/file', 'UNSUPPORTED_FEATURE'],
    ]) await assert.rejects(async () => storage.openExternalBlob(uri), { lanceCode: code });
  }
});

for (const [name, make, external] of [
  ['S3', s3Storage, 's3://other-bucket/other/file'],
  ['GCS', gcsStorage, 'gs://other-bucket/other/file'],
  ['Azure', azureStorage, 'az://other-bucket/other/file'],
]) {
  test(`${name} supports ranged reads, listing, conditional writes, and streams`, async () => {
    const store = memory();
    const { storage, calls } = make(store);
    assert.equal(await storage.writeIfAbsent('data/a', bytes(1, 2, 3)), true);
    assert.equal(await storage.writeIfAbsent('data/a', bytes(9)), false);
    assert.equal(await storage.writeIfAbsent('data/nested/b', bytes(4)), true);
    assert.equal(await storage.writeIfAbsent('data/c', bytes()), true);
    assert.deepEqual(await storage.list('data'), ['data/a', 'data/c']);
    assert.deepEqual(await storage.listRecursive('data'), ['data/a', 'data/c', 'data/nested/b']);
    const file = await storage.open('data/a');
    assert.equal(file.size, 3n);
    assert.deepEqual(await file.read(1n, 9), bytes(2, 3));
    assert.deepEqual(await file.read(3n, 1), bytes());
    await assert.rejects(() => file.read(-1n, 1), /range/u);
    const abort = new AbortController();
    abort.abort(new Error('cancelled'));
    await assert.rejects(() => file.read(0n, 1, { signal: abort.signal }), /cancelled/u);
    assert.equal(await storage.mutateIfUnchanged('data/a', bytes(1, 2), bytes(9)), false);
    assert.equal(await storage.mutateIfUnchanged('data/a', bytes(1, 9, 3), bytes(9)), false);
    assert.equal(await storage.mutateIfUnchanged('data/a', bytes(1, 2, 3), bytes(5, 6)), true);
    assert.equal(await storage.mutateIfUnchanged('data/a', bytes(1, 2, 3), bytes(9)), false);
    assert.equal(await storage.mutateIfUnchanged('data/a', bytes(5, 6)), true);
    assert.equal(await storage.mutateIfUnchanged('data/a', bytes(5, 6)), false);
    assert.equal(await storage.deleteIfExists('data/c'), true);
    assert.equal(await storage.deleteIfExists('data/c'), false);
    const produce = async (write) => { await write(bytes(7, 8)); await write(bytes(9)); return 3n; };
    assert.equal(await storage.writeIfAbsentStream('data/stream', produce), true);
    assert.equal(await storage.writeIfAbsentStream('data/stream', produce), false);
    assert.deepEqual(await (await storage.open('data/stream')).read(0n, 3), bytes(7, 8, 9));
    store.put('other-bucket', 'other/file', bytes(42));
    const other = await storage.openExternalBlob(external);
    assert.deepEqual(await other.read(0n, 1), bytes(42));
    const base = await storage.openBasePath(external.slice(0, external.lastIndexOf('/') + 1), 'file');
    assert.deepEqual(await base.read(0n, 1), bytes(42));
    await assert.rejects(() => storage.open('../escape'), /normalized/u);
    await assert.rejects(() => storage.open('missing'), /not found/u);
    assert.ok(calls.length > 0);
  });
}

test('S3 uploads and aborts multipart streams', async () => {
  const store = memory();
  const { storage, calls, uploads } = s3Storage(store);
  const large = new Uint8Array(64 * 1024 * 1024 + 1);
  large[large.length - 1] = 9;
  const produce = async (write) => {
    await write(bytes(1, 2, 3));
    await write(large);
    return BigInt(large.length + 3);
  };
  assert.equal(await storage.writeIfAbsentStream('data/large', produce), true);
  assert.deepEqual(calls.filter(([name]) => name === 'UploadPartCommand').map(([, input]) => input.Body.length),
    [64 * 1024 * 1024, 4]);
  const uploaded = store.get('test-bucket', 'table/data/large').contents;
  assert.deepEqual(uploaded.subarray(0, 3), bytes(1, 2, 3));
  assert.equal(uploaded.at(-1), 9);
  await assert.rejects(() => storage.writeIfAbsentStream('data/broken', async (write) => {
    await write(large);
    throw new Error('producer stopped');
  }), /stream-create/u);
  assert.equal(uploads.size, 0);
  assert.ok(calls.some(([name]) => name === 'AbortMultipartUploadCommand'));
});

test('cloud mutations handle objects changed during reads and writes', async () => {
  for (const make of [s3Storage, gcsStorage, azureStorage]) {
    for (const stage of ['read', 'replace', 'remove']) {
      for (const status of [404, 412, 500]) {
        if (make === gcsStorage && stage === 'read' && status === 412) continue;
        const store = memory();
        const { storage } = make(store);
        await storage.writeIfAbsent('data', bytes(1, 2));
        const error = failure(status);
        if (stage === 'read') {
          const get = store.get;
          let reads = 0;
          store.get = (...args) => {
            if (++reads === 2) throw error;
            return get(...args);
          };
        } else {
          store[stage === 'replace' ? 'put' : 'remove'] = () => { throw error; };
        }
        const mutate = () => storage.mutateIfUnchanged('data', bytes(1, 2),
          ...(stage === 'replace' ? [bytes(3)] : []));
        if (status === 500) {
          await assert.rejects(mutate, (caught) => caught.lanceCode === 'IO_FAILURE' && caught.cause === error);
        } else {
          assert.equal(await mutate(), false, `${make.name} ${stage} ${status}`);
        }
        assert.deepEqual(store.get('test-bucket', 'table/data').contents, bytes(1, 2));
      }
    }
  }
});

test('cloud adapters validate options and failed streams', async () => {
  assert.throws(() => new S3LanceStorage({ client: {}, bucket: 'test-bucket' }), /S3Client/u);
  assert.throws(() => new GoogleCloudStorageLanceStorage({ client: {}, bucket: 'test-bucket' }), /SDK client/u);
  assert.throws(() => new AzureBlobLanceStorage({ client: { url: 'file:///tmp', getContainerClient() {} }, container: 'test' }), /HTTP endpoint/u);
  for (const make of [s3Storage, gcsStorage, azureStorage]) {
    const { storage } = make(memory());
    await assert.rejects(() => storage.writeIfAbsentStream('bad', async (write) => {
      await write(bytes(1));
      return 2n;
    }));
    assert.deepEqual(await storage.listRecursive(''), []);
  }
});

test('object-store adapter validates callbacks, ranges, and listed paths', async () => {
  const options = {
    rootUri: 'mock://bucket/root',
    list: async () => ['data/a'],
    getSize: async () => 3,
    readRange: async (_location, offset, length) => bytes(1, 2, 3).slice(Number(offset), Number(offset) + length),
    writeIfAbsent: async () => true,
  };
  const storage = new ObjectStoreLanceStorage(options);
  assert.equal(storage.getRootUri(), 'mock://bucket/root/');
  assert.deepEqual(await storage.list('data'), ['data/a']);
  assert.deepEqual(await (await storage.open('data/a')).read(1n, 2), bytes(2, 3));
  assert.equal(await storage.writeIfAbsent('data/a', bytes(1)), true);
  assert.throws(() => new ObjectStoreLanceStorage({ ...options, rootUri: 'https://user:pass@example.com/' }), /credentials/u);
  await assert.rejects(() => storage.list('other'), /outside its prefix/u);
  await assert.rejects(() => new ObjectStoreLanceStorage({ ...options, getSize: async () => -1 }).open('a'), /invalid object size/u);
  const short = await new ObjectStoreLanceStorage({ ...options, readRange: async () => bytes(1) }).open('a');
  await assert.rejects(() => short.read(0n, 2), /incomplete/u);
});

test('storage roots identify the same table through each adapter', () => {
  assert.equal(s3Storage(memory()).storage.getRootUri(), 's3://test-bucket/table/');
  assert.equal(gcsStorage(memory()).storage.getRootUri(), 'gs://test-bucket/table/');
  const http = new FetchLanceStorage('https://example.test/table', { list: async () => [] });
  assert.equal(http.getRootUri(), 'https://example.test/table/');
});

test('object-store operations preserve Lance errors and wrap client failures', async () => {
  const failure = new Error('service unavailable');
  const known = new LanceError('NOT_FOUND', 'missing');
  const fail = async () => { throw failure; };
  const options = { rootUri: 'mock://bucket/root', list: fail, listRecursive: fail, getSize: fail,
    readRange: fail, writeIfAbsent: fail, writeIfAbsentStream: fail, mutateIfUnchanged: fail, deleteIfExists: fail };
  const storage = new ObjectStoreLanceStorage(options);
  for (const operation of [
    () => storage.list('data'), () => storage.listRecursive('data'), () => storage.open('data/a'),
    () => storage.writeIfAbsent('data/a', bytes(1)), () => storage.writeIfAbsentStream('data/a', async () => 0n),
    () => storage.mutateIfUnchanged('data/a', bytes(1)), () => storage.deleteIfExists('data/a'),
  ]) await assert.rejects(operation, (error) => error.lanceCode === 'IO_FAILURE' && error.cause === failure);
  const file = await new ObjectStoreLanceStorage({ ...options, getSize: async () => 1n }).open('data/a');
  await assert.rejects(() => file.read(0n, 1), (error) => error.lanceCode === 'IO_FAILURE' && error.cause === failure);
  const missing = async () => { throw known; };
  const preserved = new ObjectStoreLanceStorage({ ...options, list: missing, getSize: missing });
  await assert.rejects(() => preserved.list('data'), (error) => error === known);
  await assert.rejects(() => preserved.open('data/a'), (error) => error === known);
});

test('cancels an active Google Cloud Storage range stream', async () => {
  const controller = new AbortController();
  const reason = new Error('stop reading');
  let stream;
  const client = { bucket: () => ({ getFiles: async () => [], file: () => ({
    getMetadata: async () => [{ size: '3', generation: '1' }],
    createReadStream: () => {
      let started = false;
      stream = new Readable({ read() {
        if (started) return;
        started = true;
        this.push(bytes(1));
        setImmediate(() => controller.abort(reason));
      } });
      return stream;
    },
  }) }) };
  const storage = new GoogleCloudStorageLanceStorage({ client, bucket: 'test-bucket' });
  const file = await storage.open('data/a');
  await assert.rejects(() => file.read(0n, 3, { signal: controller.signal }), (error) => error === reason);
  assert.equal(stream.destroyed, true);
  assert.equal(getEventListeners(controller.signal, 'abort').length, 0);
});

test('branch storage scopes data paths and keeps references at the root', async () => {
  const { storage } = gcsStorage(memory());
  const branch = storageForLanceBranch(storage, 'feature');
  assert.equal(storageForLanceBranch(storage, 'main'), storage);
  assert.equal(storageForLanceBranch(branch, 'feature'), branch);
  assert.equal(readableStorageForLanceBranch(branch, 'feature'), branch);
  await branch.writeIfAbsent('data/a', bytes(1));
  await branch.writeIfAbsent('_refs/heads/feature', bytes(2));
  assert.deepEqual(await (await storage.open('tree/feature/data/a')).read(0n, 1), bytes(1));
  assert.deepEqual(await (await storage.open('_refs/heads/feature')).read(0n, 1), bytes(2));
  const readOnly = readableStorageForLanceBranch(storage, 'feature');
  assert.deepEqual(await (await readOnly.open('data/a')).read(0n, 1), bytes(1));
});

test('branch storage forwards optional capabilities and preserves absolute paths', async () => {
  const calls = [];
  const result = {};
  const record = (name) => (...args) => { calls.push([name, ...args]); return result; };
  const storage = {
    getRootUri: () => 'mock://bucket/table/',
    list: record('list'), listRecursive: record('recursive'), open: record('open'),
    openBasePath: record('base'), openExternalBlob: record('blob'),
    writeIfAbsent: record('write'), writeIfAbsentStream: record('stream'),
    mutateIfUnchanged: record('mutate'), deleteIfExists: record('delete'),
  };
  const branch = storageForLanceBranch(storage, 'feature');
  const readOnly = readableStorageForLanceBranch(storage, 'feature');
  const contents = bytes(1, 2);
  const replacement = bytes(3);
  const produce = async () => 0n;
  for (const scoped of [branch, readOnly]) {
    assert.equal(scoped.getRootUri(), 'mock://bucket/table/');
    assert.equal(scoped.list(''), result);
    assert.equal(scoped.listRecursive('data/'), result);
    assert.equal(scoped.open('_refs/heads/feature'), result);
    assert.equal(scoped.open('tree/other/data/a'), result);
    assert.equal(scoped.open('data/a'), result);
    assert.equal(scoped.openBasePath('mock://external/', 'data/a'), result);
    assert.equal(scoped.openExternalBlob('mock://external/blob'), result);
  }
  assert.equal(branch.writeIfAbsent('data/a', contents), result);
  assert.equal(branch.writeIfAbsentStream('data/b', produce), result);
  assert.equal(branch.mutateIfUnchanged('data/a', contents, replacement), result);
  assert.equal(branch.mutateIfUnchanged('_refs/heads/feature', contents), result);
  assert.equal(branch.deleteIfExists('data/a'), result);
  const reads = [
    ['list', 'tree/feature/'], ['recursive', 'tree/feature/data/'],
    ['open', '_refs/heads/feature'], ['open', 'tree/other/data/a'], ['open', 'tree/feature/data/a'],
    ['base', 'mock://external/', 'data/a'], ['blob', 'mock://external/blob'],
  ];
  assert.deepEqual(calls, [...reads, ...reads,
    ['write', 'tree/feature/data/a', contents], ['stream', 'tree/feature/data/b', produce],
    ['mutate', 'tree/feature/data/a', contents, replacement], ['mutate', '_refs/heads/feature', contents, undefined],
    ['delete', 'tree/feature/data/a'],
  ]);
  const minimal = { list: record('list'), open: record('open'), writeIfAbsent: record('write') };
  for (const scoped of [storageForLanceBranch(minimal, 'feature'), readableStorageForLanceBranch(minimal, 'feature')]) {
    for (const name of ['getRootUri', 'listRecursive', 'openBasePath', 'openExternalBlob',
      'writeIfAbsentStream', 'mutateIfUnchanged', 'deleteIfExists']) assert.equal(scoped[name], undefined);
  }
  assert.equal(storageForLanceBranch(storage, undefined), storage);
  assert.equal(readableStorageForLanceBranch(storage, 'main'), storage);
});

test('HTTP storage validates ranges, probes servers, and restricts external URLs', async () => {
  const data = bytes(1, 2, 3, 4);
  const requests = [];
  const fetch = async (url, init) => {
    requests.push([url, init]);
    assert.equal(init.redirect, 'error');
    if (init.method === 'HEAD') return new Response(null, { status: 405 });
    const match = init.headers.Range.match(/^bytes=(\d+)-(\d+)$/u);
    const start = Number(match[1]), end = Number(match[2]);
    return new Response(data.slice(start, end + 1), { status: 206, headers: { 'content-range': `bytes ${start}-${end}/4` } });
  };
  const storage = new FetchLanceStorage('https://example.test/table', {
    list: async () => ['data/a'], listRecursive: async () => ['data/a'],
    allowedExternalBasePaths: ['https://other.test/allowed'], fetch,
  });
  assert.deepEqual(await storage.list('data'), ['data/a']);
  assert.deepEqual(await storage.listRecursive('data'), ['data/a']);
  const file = await storage.open('data/a b');
  assert.equal(file.size, 4n);
  assert.deepEqual(await file.read(2n, 10), bytes(3, 4));
  assert.equal(requests[0][0], 'https://example.test/table/data/a%20b');
  assert.deepEqual(await (await storage.openExternalBlob('https://other.test/allowed/blob?token=x')).read(0n, 1), bytes(1));
  await assert.rejects(() => storage.openExternalBlob('https://other.test/private/blob'), /outside/u);
  await assert.rejects(() => storage.openBasePath('https://example.test/table-other/', 'a'), /outside/u);
  await assert.rejects(() => storage.list('other'), /outside its prefix/u);
  const noRange = new FetchLanceStorage('https://example.test/', {
    list: async () => [], fetch: async () => new Response(data, { status: 200 }),
  });
  await assert.rejects(() => noRange.open('a'), /byte-range/u);
});
