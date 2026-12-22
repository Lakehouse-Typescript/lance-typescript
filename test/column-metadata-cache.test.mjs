import assert from 'node:assert/strict';
import { test } from 'node:test';
import { LanceFileReader } from '../dist/file/reader.js';
import { writeLanceFile } from '../dist/file/writer.js';

function fileContents() {
  return writeLanceFile({
    schema: {
      fields: [{ id: 0, parentId: -1, name: 'value', kind: 'leaf', nullable: false,
        logicalType: 'int32', metadata: new Map() }],
      metadata: new Map(),
    },
    numRows: 2n,
    columns: [{ pages: [{ numRows: 2n, priority: 0n, typeUrl: '/lance.encodings21.PageLayout',
      encoding: new Uint8Array(), buffers: [Uint8Array.of(1, 2, 3)] }] }],
  });
}

test('page reads share column metadata while public metadata remains independent', async () => {
  const reader = await LanceFileReader.open(fileContents());
  const readMetadata = reader.readColumnMetadata.bind(reader);
  let reads = 0;
  reader.readColumnMetadata = async (index) => {
    reads += 1;
    return readMetadata(index);
  };
  const pages = await Promise.all(Array.from({ length: 20 }, () => reader.readPageBuffers(0, 0)));
  assert.equal(reads, 1);
  for (const [buffer] of pages) assert.deepEqual([...buffer], [1, 2, 3]);
  const column = await reader.readColumn(0);
  column.pages[0].buffers[0].offset = 2n ** 63n;
  assert.deepEqual([...(await reader.readPageBuffers(0, 0))[0]], [1, 2, 3]);
  assert.equal(reads, 2);
});

test('failed metadata reads can be retried and cached reads respect cancellation', async () => {
  const controller = new AbortController();
  const reader = await LanceFileReader.open(fileContents(), { signal: controller.signal });
  const readMetadata = reader.readColumnMetadata.bind(reader);
  let reads = 0;
  reader.readColumnMetadata = async (index) => {
    reads += 1;
    if (reads === 1) throw new Error('temporary failure');
    return readMetadata(index);
  };
  await assert.rejects(() => reader.readPageBuffers(0, 0), /temporary failure/);
  assert.deepEqual([...(await reader.readPageBuffers(0, 0))[0]], [1, 2, 3]);
  assert.equal(reads, 2);
  controller.abort(new Error('stop'));
  await assert.rejects(() => reader.readPageBuffers(0, 0), /stop/);
});
