import assert from 'node:assert/strict';
import { Readable, Writable } from 'node:stream';
import { test } from 'node:test';
import { S3Client } from '@aws-sdk/client-s3';
import { S3LanceStorage } from '../dist/s3.js';
import { GoogleCloudStorageLanceStorage } from '../dist/gcs.js';
import { AzureBlobLanceStorage } from '../dist/azure.js';
import { ObjectStoreLanceStorage } from '../dist/io/object-store-storage.js';

const bytes = (...values) => Uint8Array.of(...values);

function s3Storage(hit) {
  const client = new S3Client({ region: 'us-east-1',
    credentials: { accessKeyId: 'test', secretAccessKey: 'test' } });
  client.send = async (command) => {
    switch (command.constructor.name) {
      case 'ListObjectsV2Command': hit('list'); return { Contents: [] };
      case 'HeadObjectCommand': hit('metadata'); return { ContentLength: 2, ETag: 'tag' };
      case 'GetObjectCommand': hit('read'); return { Body: { transformToByteArray: async () => bytes(1, 2) } };
      case 'PutObjectCommand': hit('write'); return {};
      case 'DeleteObjectCommand': hit('remove'); return {};
      default: throw new Error(`Unexpected command ${command.constructor.name}`);
    }
  };
  return new S3LanceStorage({ client, bucket: 'test-bucket' });
}

function gcsStorage(hit) {
  return new GoogleCloudStorageLanceStorage({ bucket: 'test-bucket', client: { bucket: () => ({
    async getFiles() { hit('list'); return [[]]; },
    file: () => ({
      async getMetadata() { hit('metadata'); return [{ size: '2', generation: '1' }]; },
      createReadStream() {
        hit('read');
        return Readable.from([bytes(1, 2)]);
      },
      async save() { hit('write'); },
      async delete() { hit('remove'); },
    }),
  }) } });
}

function azureStorage(hit) {
  const blob = () => ({
    async getProperties() { hit('metadata'); return { contentLength: 2, etag: 'tag' }; },
    async download() { hit('read'); return { readableStreamBody: Readable.from([bytes(1, 2)]) }; },
    async uploadData() { hit('write'); },
    async deleteIfExists() { hit('remove'); return { succeeded: true }; },
  });
  return new AzureBlobLanceStorage({ container: 'test-bucket', client: {
    url: 'https://account.example.test',
    getContainerClient: () => ({
      async *listBlobsFlat() { hit('list'); },
      getBlobClient: blob,
      getBlockBlobClient: blob,
    }),
  } });
}

for (const [name, make] of [['S3', s3Storage], ['GCS', gcsStorage], ['Azure', azureStorage]]) {
  test(`${name} preserves service errors across storage operations`, async () => {
    let stage;
    const failure = new Error('service unavailable');
    const storage = make((operation) => { if (operation === stage) throw failure; });
    const operations = [
      ['list', () => storage.list('')],
      ['metadata', () => storage.open('key')],
      ['write', () => storage.writeIfAbsent('key', bytes(1, 2))],
      ['metadata', () => storage.mutateIfUnchanged('key', bytes(1, 2), bytes(3))],
      ...(name === 'GCS' ? [['metadata', () => storage.deleteIfExists('key')]] : []),
      ['read', async () => (await storage.open('key')).read(0n, 2)],
      ['remove', () => storage.deleteIfExists('key')],
    ];
    for (const [operation, run] of operations) {
      stage = operation;
      await assert.rejects(run, (error) => error.lanceCode === 'IO_FAILURE' && error.cause === failure,
        `${name} ${operation}`);
    }
  });
}

test('rejects malformed object-store listings', async () => {
  let listing;
  const storage = new ObjectStoreLanceStorage({
    rootUri: 'mock://bucket/table', list: async () => listing, listRecursive: async () => listing,
    getSize: async () => 0, readRange: async () => bytes(), writeIfAbsent: async () => true,
  });
  for (const value of [undefined, {}, ['data/a', 3]]) {
    listing = value;
    await assert.rejects(() => storage.list('data'), { lanceCode: 'IO_FAILURE' });
    await assert.rejects(() => storage.listRecursive('data'), { lanceCode: 'IO_FAILURE' });
  }
});

test('aborts S3 multipart uploads when the service omits required identifiers', async () => {
  const large = new Uint8Array(64 * 1024 * 1024 + 1);
  for (const missing of ['upload ID', 'ETag']) {
    const calls = [];
    const client = new S3Client({ region: 'us-east-1',
      credentials: { accessKeyId: 'test', secretAccessKey: 'test' } });
    client.send = async (command) => {
      const name = command.constructor.name;
      calls.push(name);
      if (name === 'CreateMultipartUploadCommand') return missing === 'upload ID' ? {} : { UploadId: 'upload' };
      if (name === 'UploadPartCommand' || name === 'AbortMultipartUploadCommand') return {};
      throw new Error(`Unexpected command ${name}`);
    };
    const storage = new S3LanceStorage({ client, bucket: 'test-bucket' });
    await assert.rejects(() => storage.writeIfAbsentStream('key', async (write) => {
      await write(large);
      return BigInt(large.length);
    }), { lanceCode: 'IO_FAILURE', message: new RegExp(missing, 'u') });
    assert.deepEqual(calls, missing === 'upload ID' ? ['CreateMultipartUploadCommand'] :
      ['CreateMultipartUploadCommand', 'UploadPartCommand', 'AbortMultipartUploadCommand']);
  }
});

test('settles GCS writes when an upload fails while the producer is paused', async () => {
  for (const status of [412, 500, undefined]) {
    const failure = Object.assign(new Error('upload failed'), { code: status });
    let stream;
    const storage = new GoogleCloudStorageLanceStorage({ bucket: 'test-bucket', client: { bucket: () => ({
      getFiles: async () => [[]],
      file: () => ({
        createWriteStream() {
          stream = new Writable({ write(_chunk, _encoding, callback) { callback(); } });
          setImmediate(() => stream.destroy(status === undefined ? undefined : failure));
          return stream;
        },
      }),
    }) } });
    let release;
    let finished;
    const gate = new Promise((resolve) => { release = resolve; });
    const done = new Promise((resolve) => { finished = resolve; });
    const result = storage.writeIfAbsentStream('key', async (write) => {
      try {
        await gate;
        await write(bytes(1));
        return 1n;
      } finally {
        finished();
      }
    }).then((value) => ({ value }), (error) => ({ error }));
    let timer;
    try {
      const outcome = await Promise.race([result, new Promise((resolve) => {
        timer = setTimeout(() => resolve({ pending: true }), 2000);
      })]);
      assert.equal(outcome.pending, undefined);
      if (status === 412) assert.equal(outcome.value, false);
      else {
        assert.equal(outcome.error?.lanceCode, 'IO_FAILURE');
        if (status === 500) assert.equal(outcome.error.cause, failure);
        else assert.match(outcome.error.cause.message, /closed before finishing/u);
      }
      assert.equal(stream.destroyed, true);
    } finally {
      clearTimeout(timer);
      release();
      await done;
    }
  }
});

test('settles GCS writes when a producer throws a non-Error value', async () => {
  for (const emitClose of [true, false]) {
    const storage = new GoogleCloudStorageLanceStorage({ bucket: 'test-bucket', client: { bucket: () => ({
      getFiles: async () => [[]],
      file: () => ({ createWriteStream: () => new Writable({
        emitClose, write(_chunk, _encoding, callback) { callback(); },
      }) }),
    }) } });
    await assert.rejects(() => storage.writeIfAbsentStream('key', async () => { throw 'producer stopped'; }),
      (error) => error.lanceCode === 'IO_FAILURE' && error.cause === 'producer stopped');
  }
});

test('settles Azure writes when an upload fails while the producer is paused', async () => {
  for (const status of [412, 409, 500, undefined]) {
    const failure = Object.assign(new Error('upload failed'), {
      statusCode: status, ...(status === 409 ? { code: 'BlobAlreadyExists' } : {}),
    });
    let stream;
    const storage = new AzureBlobLanceStorage({ container: 'test-bucket', client: {
      url: 'https://account.example.test',
      getContainerClient: () => ({
        listBlobsFlat() {}, getBlobClient() {},
        getBlockBlobClient: () => ({
          uploadStream(input) {
            stream = input;
            if (status === undefined) {
              setImmediate(() => stream.destroy());
              return new Promise(() => {});
            }
            return new Promise((_, reject) => setImmediate(() => reject(failure)));
          },
        }),
      }),
    } });
    let release;
    let finished;
    const gate = new Promise((resolve) => { release = resolve; });
    const done = new Promise((resolve) => { finished = resolve; });
    const result = storage.writeIfAbsentStream('key', async (write) => {
      try {
        await gate;
        await write(bytes(1));
        return 1n;
      } finally {
        finished();
      }
    }).then((value) => ({ value }), (error) => ({ error }));
    let timer;
    try {
      const outcome = await Promise.race([result, new Promise((resolve) => {
        timer = setTimeout(() => resolve({ pending: true }), 2000);
      })]);
      assert.equal(outcome.pending, undefined);
      if (status === 412 || status === 409) assert.equal(outcome.value, false);
      else {
        assert.equal(outcome.error?.lanceCode, 'IO_FAILURE');
        if (status === 500) assert.equal(outcome.error.cause, failure);
        else assert.match(outcome.error.cause.message, /closed before finishing/u);
      }
      assert.equal(stream.destroyed, true);
    } finally {
      clearTimeout(timer);
      release();
      await done;
    }
  }
});

test('settles Azure writes when the stream fails after production', async () => {
  const failure = new Error('stream failed');
  const storage = new AzureBlobLanceStorage({ container: 'test-bucket', client: {
    url: 'https://account.example.test',
    getContainerClient: () => ({
      listBlobsFlat() {}, getBlobClient() {},
      getBlockBlobClient: () => ({
        uploadStream(stream) {
          setImmediate(() => stream.destroy(failure));
          return new Promise(() => {});
        },
      }),
    }),
  } });
  await assert.rejects(() => storage.writeIfAbsentStream('key', async () => 0n),
    (error) => error.lanceCode === 'IO_FAILURE' && error.cause === failure);
});
