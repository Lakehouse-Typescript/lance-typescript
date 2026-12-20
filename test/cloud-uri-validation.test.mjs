import assert from 'node:assert/strict';
import { test } from 'node:test';
import { S3Client } from '@aws-sdk/client-s3';
import { S3LanceStorage } from '../dist/s3.js';
import { GoogleCloudStorageLanceStorage } from '../dist/gcs.js';
import { AzureBlobLanceStorage } from '../dist/azure.js';

test('validates S3 object URIs and preserves version IDs', async () => {
  const calls = [];
  const client = new S3Client({ region: 'us-east-1', credentials: { accessKeyId: 'test', secretAccessKey: 'test' } });
  client.send = async (command) => { calls.push(command.input); return { ContentLength: 0 }; };
  const storage = new S3LanceStorage({ client, bucket: 'test-bucket', prefix: 'table' });
  for (const [uri, code] of [
    ['not a URI', 'INVALID_ARGUMENT'], ['https://bucket/key', 'UNSUPPORTED_FEATURE'],
    ['s3://user:password@bucket/key', 'INVALID_ARGUMENT'], ['s3://bucket/key?other=1', 'INVALID_ARGUMENT'],
    ['s3://bucket/%E0%A4%A', 'INVALID_ARGUMENT'],
  ]) await assert.rejects(() => storage.openExternalBlob(uri), { lanceCode: code }, uri);
  assert.equal((await storage.openExternalBlob('s3://other-bucket/caf%C3%A9?versionId=v1')).size, 0n);
  assert.deepEqual([calls[0].Bucket, calls[0].Key, calls[0].VersionId], ['other-bucket', 'café', 'v1']);
});

test('validates Google Cloud object URIs and preserves generations', async () => {
  const calls = [];
  const client = { bucket(bucket) { return { getFiles: async () => [[]], file(key, options) {
    calls.push([bucket, key, options]);
    return { getMetadata: async () => [{ size: '0' }] };
  } }; } };
  const storage = new GoogleCloudStorageLanceStorage({ client, bucket: 'test-bucket', prefix: 'table/' });
  for (const [uri, code] of [
    ['not a URI', 'INVALID_ARGUMENT'], ['https://bucket/key', 'UNSUPPORTED_FEATURE'],
    ['gs://bucket/key?generation=0', 'INVALID_ARGUMENT'], ['gs://bucket/key?other=1', 'INVALID_ARGUMENT'],
    ['gs://bucket/%E0%A4%A', 'INVALID_ARGUMENT'],
  ]) await assert.rejects(() => storage.openExternalBlob(uri), { lanceCode: code }, uri);
  assert.equal((await storage.openExternalBlob('gs://other-bucket/caf%C3%A9?generation=123')).size, 0n);
  assert.deepEqual(calls.at(-1), ['other-bucket', 'café', { generation: '123' }]);
});

test('validates Azure account-qualified and unqualified object URIs', async () => {
  const calls = [];
  const client = { url: 'https://account.blob.core.windows.net', getContainerClient(container) {
    return { listBlobsFlat: async function* () {}, getBlockBlobClient() {}, getBlobClient(key) {
      calls.push([container, key]);
      return { getProperties: async () => ({ contentLength: 0 }) };
    } };
  } };
  const storage = new AzureBlobLanceStorage({ client, container: 'container', prefix: 'table' });
  assert.equal(storage.getRootUri(), 'az://container@account.blob.core.windows.net/table/');
  for (const [uri, code] of [
    ['not a URI', 'INVALID_ARGUMENT'], ['https://container/key', 'UNSUPPORTED_FEATURE'],
    ['az://container@other.blob.core.windows.net/key', 'UNSUPPORTED_FEATURE'],
    ['az://container/key?version=1', 'UNSUPPORTED_FEATURE'], ['az://container/%E0%A4%A', 'INVALID_ARGUMENT'],
  ]) await assert.rejects(async () => storage.openExternalBlob(uri), { lanceCode: code }, uri);
  for (const uri of ['az://container/caf%C3%A9', 'az://container@account.dfs.core.windows.net/caf%C3%A9']) {
    assert.equal((await storage.openExternalBlob(uri)).size, 0n);
  }
  assert.deepEqual(calls, [['container', 'café'], ['container', 'café']]);
});

test('normalizes cloud SDK missing-object and precondition errors', async () => {
  let failure;
  const client = new S3Client({ region: 'us-east-1', credentials: { accessKeyId: 'test', secretAccessKey: 'test' } });
  client.send = async () => { throw failure; };
  const s3 = new S3LanceStorage({ client, bucket: 'test-bucket' });
  for (failure of [{ Code: 'NoSuchKey' }, { name: 'NotFound' }, { $metadata: { httpStatusCode: 404 } }]) {
    await assert.rejects(() => s3.open('key'), { lanceCode: 'NOT_FOUND' });
  }

  const gcs = new GoogleCloudStorageLanceStorage({ bucket: 'test-bucket', client: { bucket() {
    return { getFiles: async () => [[]], file() { return {
      async getMetadata() { throw failure; }, async save() { throw failure; },
    }; } };
  } } });
  for (failure of [{ code: '404' }, { statusCode: 404 }, { $metadata: { httpStatusCode: 404 } },
    { response: { status: 404 } }, new Error('No such object')]) {
    await assert.rejects(() => gcs.open('key'), { lanceCode: 'NOT_FOUND' });
  }
  for (failure of [{ code: '412' }, { statusCode: 412 }, { response: { status: 412 } }]) {
    assert.equal(await gcs.writeIfAbsent('key', Uint8Array.of(1)), false);
  }

  const azure = new AzureBlobLanceStorage({ container: 'container', client: {
    url: 'https://account.blob.core.windows.net', getContainerClient() {
      return { listBlobsFlat: async function* () {}, getBlobClient() {
        return { async getProperties() { throw failure; } };
      }, getBlockBlobClient() { return { async uploadData() { throw failure; } }; } };
    },
  } });
  for (failure of [{ statusCode: '404' }, { $metadata: { httpStatusCode: 404 } }, { code: 'BlobNotFound' }]) {
    await assert.rejects(() => azure.open('key'), { lanceCode: 'NOT_FOUND' });
  }
  for (failure of [{ status: 412 }, { code: 'ConditionNotMet' }, { statusCode: 409, code: 'BlobAlreadyExists' }]) {
    assert.equal(await azure.writeIfAbsent('key', Uint8Array.of(1)), false);
  }
});
