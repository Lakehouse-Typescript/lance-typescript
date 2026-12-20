import assert from 'node:assert/strict';
import { test } from 'node:test';
import { LanceFileReader } from '../dist/file/reader.js';
import { buildLanceFtsIndexSegment, LanceFtsIndexSegmentBuilder } from '../dist/table/fts-index-writer.js';

const options = {
  uuid: new Uint8Array(16),
  name: 'body',
  field: { id: 1 },
  datasetVersion: 3n,
  fragmentBitmap: new Uint8Array(),
  tokenizer: { baseTokenizer: 'simple', stem: false, removeStopWords: false },
  targetPartitionBytes: 200,
  withPosition: true,
};

test('builds the same ordered FTS partitions from an unordered document batch', async () => {
  const documents = [
    { rowId: 9n, text: 'red apple' },
    { rowId: 2n, text: null },
    { rowId: 5n, text: 'green apple' },
  ];
  const segment = buildLanceFtsIndexSegment({ ...options, documents });
  const builder = new LanceFtsIndexSegmentBuilder(options);
  const files = [];
  for (const document of [...documents].sort((a, b) => Number(a.rowId - b.rowId))) {
    builder.addDocument(document);
    files.push(...builder.takeCompletedFiles());
  }
  files.push(...builder.finish().files);
  assert.deepEqual(segment.files.map((file) => file.path), files.map((file) => file.path));
  for (let index = 0; index < files.length; index += 1) {
    if (files[index].path !== 'metadata.lance') assert.deepEqual(segment.files[index].contents, files[index].contents);
  }
  const metadata = segment.files.find((file) => file.path === 'metadata.lance');
  const reader = await LanceFileReader.open(metadata.contents);
  assert.equal(reader.numRows, 1n);
  assert.throws(() => buildLanceFtsIndexSegment({ ...options, documents: [documents[0], documents[0]] }), {
    lanceCode: 'CORRUPT_FILE',
  });
});

test('writes an empty FTS segment and validates document text', () => {
  const segment = buildLanceFtsIndexSegment({ ...options, documents: [] });
  assert.ok(segment.files.some((file) => file.path === 'metadata.lance'));
  const builder = new LanceFtsIndexSegmentBuilder(options);
  assert.throws(() => builder.addDocument({ rowId: 1n, text: 42 }), { lanceCode: 'CORRUPT_FILE' });
});
