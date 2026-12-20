import assert from 'node:assert/strict';
import { Readable } from 'node:stream';
import { test } from 'node:test';
import { S3Client } from '@aws-sdk/client-s3';
import { S3LanceStorage } from '../dist/s3.js';
import { GoogleCloudStorageLanceStorage } from '../dist/gcs.js';
import { AzureBlobLanceStorage } from '../dist/azure.js';
import { LanceError } from '../dist/errors.js';
import { ObjectStoreLanceStorage } from '../dist/io/object-store-storage.js';

const bytes = (...values) => Uint8Array.of(...values);
const cloudError = (status) => Object.assign(new Error(`HTTP ${status}`), { $metadata: { httpStatusCode: status }, code: status });
const client = (send) => Object.assign(new S3Client({ region: 'us-east-1',
  credentials: { accessKeyId: 'test', secretAccessKey: 'test' } }), { send });
const s3 = (send) => new S3LanceStorage({ bucket: 'test-bucket', client: client(send) });

test('validates storage clients, roots, and stream settings', () => {
  const azure = { url: 'https://account.blob.core.windows.net', getContainerClient: () => ({
    listBlobsFlat() {}, getBlobClient() {}, getBlockBlobClient() {},
  }) };
  const gcs = { bucket: () => ({ getFiles() {}, file() {} }) };
  for (const create of [
    () => new S3LanceStorage(null),
    () => new S3LanceStorage({ client: {}, bucket: 'test-bucket' }),
    () => new S3LanceStorage({ client: client(), bucket: 'bad..bucket' }),
    () => new GoogleCloudStorageLanceStorage(null),
    () => new GoogleCloudStorageLanceStorage({ client: {}, bucket: 'test-bucket' }),
    () => new GoogleCloudStorageLanceStorage({ client: gcs, bucket: '127.0.0.1' }),
    () => new GoogleCloudStorageLanceStorage({ client: gcs, bucket: 'test-bucket', prefix: '/table' }),
    () => new AzureBlobLanceStorage(null),
    () => new AzureBlobLanceStorage({ client: { ...azure, url: 'invalid' }, container: 'test-bucket' }),
    () => new AzureBlobLanceStorage({ client: { ...azure, url: 'https://user@example.test' }, container: 'test-bucket' }),
    () => new AzureBlobLanceStorage({ client: azure, container: 'bad--name' }),
    () => new AzureBlobLanceStorage({ client: azure, container: 'test-bucket', prefix: '/table' }),
    () => new AzureBlobLanceStorage({ client: azure, container: 'test-bucket', streamBlockSize: 0 }),
    () => new AzureBlobLanceStorage({ client: azure, container: 'test-bucket', streamConcurrency: 1.5 }),
    () => new AzureBlobLanceStorage({ client: { ...azure, getContainerClient: () => null }, container: 'test-bucket' }),
    () => new ObjectStoreLanceStorage(null),
    () => new ObjectStoreLanceStorage({ rootUri: 'custom://bucket' }),
  ]) assert.throws(create, { lanceCode: 'INVALID_ARGUMENT' });
});

test('validates provider-specific object locations', async () => {
  const stores = [
    [s3(), [
      ['https://example.test/file', 'UNSUPPORTED_FEATURE'],
      ['s3://test-bucket/file?other=1', 'INVALID_ARGUMENT'],
      ['s3://test-bucket/file%ZZ', 'INVALID_ARGUMENT'],
    ]],
    [new GoogleCloudStorageLanceStorage({ bucket: 'test-bucket', client: {
      bucket: () => ({ getFiles() {}, file() {} }),
    } }), [
      ['https://example.test/file', 'UNSUPPORTED_FEATURE'],
      ['gs://test-bucket/file?generation=0', 'INVALID_ARGUMENT'],
      ['gs://test-bucket/file?other=1', 'INVALID_ARGUMENT'],
      ['gs://test-bucket/file%ZZ', 'INVALID_ARGUMENT'],
    ]],
    [new AzureBlobLanceStorage({ container: 'test-bucket', client: {
      url: 'https://account.blob.core.windows.net', getContainerClient: () => ({
        listBlobsFlat() {}, getBlobClient() {}, getBlockBlobClient() {},
      }),
    } }), [
      ['https://example.test/file', 'UNSUPPORTED_FEATURE'],
      ['az://test-bucket/file?other=1', 'UNSUPPORTED_FEATURE'],
      ['az://test-bucket@other.blob.core.windows.net/file', 'UNSUPPORTED_FEATURE'],
      ['az://test-bucket/file%ZZ', 'INVALID_ARGUMENT'],
    ]],
  ];
  for (const [storage, locations] of stores) {
    for (const [uri, lanceCode] of locations) {
      await assert.rejects(storage.openExternalBlob(uri), { lanceCode }, uri);
    }
  }
  const azure = stores[2][0];
  await assert.rejects(azure.openBasePath('az://test-bucket/table?other=1', 'file'), { lanceCode: 'UNSUPPORTED_FEATURE' });
});

test('handles S3 conditional conflicts and malformed responses', async () => {
  let attempts = 0;
  const retry = s3(async () => { if (++attempts < 3) throw cloudError(409); });
  assert.equal(await retry.writeIfAbsent('file', bytes(1)), true);
  assert.equal(attempts, 3);
  attempts = 0;
  await assert.rejects(() => s3(async () => { attempts += 1; throw cloudError(409); })
    .writeIfAbsent('file', bytes(1)), { lanceCode: 'CONFLICT' });
  assert.equal(attempts, 3);
  assert.equal(await s3(async () => { throw cloudError(412); }).writeIfAbsent('file', bytes(1)), false);
  await assert.rejects(() => s3(async () => { throw cloudError(500); }).writeIfAbsent('file', bytes(1)),
    { lanceCode: 'IO_FAILURE' });
  await assert.rejects(() => s3(async () => ({ ContentLength: -1 })).open('file'), { lanceCode: 'IO_FAILURE' });
  const noBody = s3(async (command) => command.constructor.name === 'HeadObjectCommand' ? { ContentLength: 1 } : {});
  const file = await noBody.open('file');
  await assert.rejects(() => file.read(0n, 1), { lanceCode: 'IO_FAILURE' });
  await assert.rejects(() => noBody.mutateIfUnchanged('file', bytes(1), bytes(2)), { lanceCode: 'UNSUPPORTED_FEATURE' });
  const changed = s3(async (command) => {
    if (command.constructor.name === 'HeadObjectCommand') return { ContentLength: 1, ETag: 'tag' };
    throw cloudError(412);
  });
  assert.equal(await changed.mutateIfUnchanged('file', bytes(1), bytes(2)), false);
  await assert.rejects(() => s3(async () => ({ IsTruncated: true })).list(''), { lanceCode: 'IO_FAILURE' });
});

test('validates cloud storage configuration and object metadata', async () => {
  assert.throws(() => new S3LanceStorage({ bucket: '127.0.0.1', client: client() }), { lanceCode: 'INVALID_ARGUMENT' });
  assert.throws(() => new S3LanceStorage({ bucket: 'test-bucket', prefix: '/root', client: client() }), { lanceCode: 'INVALID_ARGUMENT' });
  assert.throws(() => new GoogleCloudStorageLanceStorage({ bucket: 'test-bucket', client: { bucket: () => null } }),
    { lanceCode: 'INVALID_ARGUMENT' });
  assert.throws(() => new AzureBlobLanceStorage({ container: 'BadName', client: { url: 'https://example.test' } }),
    { lanceCode: 'INVALID_ARGUMENT' });
  const gcs = (metadata) => new GoogleCloudStorageLanceStorage({ bucket: 'test-bucket', client: {
    bucket: () => ({ getFiles: async () => [[]], file: () => ({ getMetadata: async () => [metadata] }) }),
  } });
  for (const size of [undefined, -1, 1.5, 'invalid']) {
    await assert.rejects(() => gcs({ size }).open('file'), { lanceCode: 'IO_FAILURE' });
  }
  for (const generation of [undefined, 0, 1.5, 'invalid']) {
    await assert.rejects(() => gcs({ size: '1', generation }).mutateIfUnchanged('file', bytes(1), bytes(2)),
      { lanceCode: 'IO_FAILURE' });
  }
});

test('handles Azure range responses and stream failures', async () => {
  const azure = (download) => new AzureBlobLanceStorage({ container: 'test-bucket', client: {
    url: 'https://account.example.test', getContainerClient: () => ({
      listBlobsFlat() {}, getBlockBlobClient() {}, getBlobClient: () => ({
        getProperties: async () => ({ contentLength: 3 }), download,
      }),
    }),
  } });
  const cases = [
    [async () => ({}), 'IO_FAILURE', /no response body/u],
    [async () => ({ readableStreamBody: bytes(1) }), 'IO_FAILURE', /non-stream body/u],
    [async () => ({ readableStreamBody: (async function* () { yield 'text'; })() }), 'IO_FAILURE', /non-byte chunk/u],
    [async () => { throw cloudError(404); }, 'NOT_FOUND', /not found/u],
    [async () => { throw cloudError(500); }, 'IO_FAILURE', /Cannot read/u],
  ];
  for (const [download, lanceCode, message] of cases) {
    const file = await azure(download).open('file');
    await assert.rejects(() => file.read(0n, 1), { lanceCode, message });
  }
  const failure = new LanceError('IO_FAILURE', 'stream failed');
  const file = await azure(async () => ({ readableStreamBody: (async function* () {
    yield bytes(1);
    throw failure;
  })() })).open('file');
  await assert.rejects(() => file.read(0n, 2), (error) => error === failure);
  const controller = new AbortController();
  const aborted = await azure(async () => ({ readableStreamBody: (async function* () {
    yield bytes(1);
    controller.abort(new Error('cancelled'));
  })() })).open('file');
  await assert.rejects(() => aborted.read(0n, 1, { signal: controller.signal }), /cancelled/u);
});

test('handles S3 objects removed during a read and empty conditional writes', async () => {
  const removed = s3(async (command) => {
    if (command.constructor.name === 'HeadObjectCommand') return { ContentLength: 3, ETag: 'old' };
    throw cloudError(404);
  });
  const file = await removed.open('file');
  await assert.rejects(() => file.read(0n, 1), { lanceCode: 'NOT_FOUND' });
  const calls = [];
  const empty = s3(async (command) => {
    calls.push([command.constructor.name, command.input]);
    if (command.constructor.name === 'HeadObjectCommand') return { ContentLength: 0, ETag: 'empty' };
    if (command.constructor.name === 'GetObjectCommand') return { ContentLength: 0 };
    return {};
  });
  assert.equal(await empty.mutateIfUnchanged('file', bytes(), bytes(1)), true);
  assert.deepEqual(calls.map(([name]) => name), ['HeadObjectCommand', 'GetObjectCommand', 'PutObjectCommand']);
  assert.equal(calls[1][1].IfMatch, 'empty');
  assert.equal(calls[2][1].IfMatch, 'empty');
});

test('preserves and maps Google Cloud Storage range stream failures', async () => {
  const storage = (stream) => new GoogleCloudStorageLanceStorage({ bucket: 'test-bucket', client: {
    bucket: () => ({ getFiles() {}, file: () => ({
      getMetadata: async () => [{ size: '3', generation: '1' }], createReadStream: stream,
    }) }),
  } });
  const failure = new LanceError('IO_FAILURE', 'stream failed');
  for (const [error, code] of [[cloudError(404), 'NOT_FOUND'], [cloudError(500), 'IO_FAILURE'], [failure, 'IO_FAILURE']]) {
    const file = await storage(() => Readable.from((async function* () { yield bytes(1); throw error; })())).open('file');
    await assert.rejects(() => file.read(0n, 2), (actual) => actual.lanceCode === code && (error !== failure || actual === failure));
  }
  const file = await storage(() => Readable.from(['text'])).open('file');
  await assert.rejects(() => file.read(0n, 2), { lanceCode: 'IO_FAILURE', message: /non-byte chunk/ });
});
