import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Int32, Utf8, tableFromArrays, vectorFromArray } from 'apache-arrow';
import { createLanceDataset, createLanceFtsIndex } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';
import { readLanceFtsIndex } from '../dist/table/fts-index-search.js';
import { LanceFtsIndexSegmentBuilder } from '../dist/table/fts-index-writer.js';

for (const baseTokenizer of ['simple', 'code']) {
  test(`merges ${baseTokenizer} FTS partitions and positions`, async () => {
    const directory = await mkdtemp(join(tmpdir(), 'lance-fts-partitions-'));
    try {
      const storage = new NodeLanceStorage(join(directory, 'table'));
      const texts = ['red apple red', 'green apple', null, '', 'red pear', 'apple tree', 'red apple'];
      const dataset = await createLanceDataset(storage, tableFromArrays({
        id: vectorFromArray(texts.map((_, index) => index), new Int32()),
        text: vectorFromArray(texts, new Utf8()),
      }));
      const indexed = await createLanceFtsIndex(storage, 1, {
        targetPartitionBytes: 600, withPosition: true,
        tokenizer: {
          baseTokenizer, stem: false, removeStopWords: false,
          ...(baseTokenizer === 'code' ? { splitIdentifiers: true, preserveOriginal: false } : {}),
        },
      });
      const metadata = indexed.indices[0];
      assert.ok(metadata.files.filter((file) => /^part_\d+_tokens\.lance$/.test(file.path)).length > 1);
      const data = await readLanceFtsIndex(storage, indexed.manifest, metadata, ['red', 'apple'], { includePositions: true });
      assert.equal(data.documentLengths.size, texts.length);
      assert.equal(data.positionsAvailable, true);
      assert.equal(data.postingsByToken.get('red').get(0n), 2);
      assert.deepEqual(data.positionsByToken.get('red').get(0n), [0, 2]);
      assert.deepEqual([...data.postingsByToken.get('apple').keys()].sort((a, b) => Number(a - b)), [0n, 1n, 5n, 6n]);
      const empty = await readLanceFtsIndex(storage, indexed.manifest, metadata, []);
      assert.equal(empty.documentLengths.size, texts.length);
      assert.equal(empty.postingsByToken.size, 0);
      const matches = await indexed.searchFts(1, { phrase: { terms: 'red apple' } }, { fieldIds: [0], k: 10 });
      assert.deepEqual([...matches.getChild('id')].sort((a, b) => a - b), [0, 6]);
      const controller = new AbortController();
      controller.abort();
      await assert.rejects(readLanceFtsIndex(storage, indexed.manifest, metadata, ['red'], { signal: controller.signal }), {
        name: 'AbortError',
      });
      assert.equal(dataset.schema[1].name, 'text');
    } finally {
      await rm(directory, { recursive: true, force: true });
    }
  });
}

test('validates the FTS segment builder lifecycle', () => {
  const options = {
    uuid: new Uint8Array(16), name: 'text', datasetVersion: 1n,
    field: { id: 0 }, fragmentBitmap: new Uint8Array(), tokenizer: { baseTokenizer: 'simple' },
    targetPartitionBytes: 128,
  };
  assert.throws(() => new LanceFtsIndexSegmentBuilder({ ...options, uuid: new Uint8Array(15) }), {
    lanceCode: 'INVALID_ARGUMENT',
  });
  assert.throws(() => new LanceFtsIndexSegmentBuilder({ ...options, targetPartitionBytes: 0 }), {
    lanceCode: 'INVALID_ARGUMENT',
  });
  const builder = new LanceFtsIndexSegmentBuilder(options);
  builder.addDocument({ rowId: 0n, text: 'one' });
  builder.addDocument({ rowId: 1n, text: 'two' });
  assert.equal(builder.takeCompletedFiles().length, 3);
  assert.throws(() => builder.addDocument({ rowId: 1n, text: 'duplicate' }), { lanceCode: 'CORRUPT_FILE' });
  assert.throws(() => builder.addDocument({ rowId: -1n, text: 'bad' }), { lanceCode: 'CORRUPT_FILE' });
  assert.equal(builder.finish().files.length, 4);
  assert.throws(() => builder.finish(), { lanceCode: 'INVALID_ARGUMENT' });
  assert.throws(() => builder.takeCompletedFiles(), { lanceCode: 'INVALID_ARGUMENT' });
  assert.throws(() => builder.addDocument({ rowId: 2n, text: null }), { lanceCode: 'INVALID_ARGUMENT' });
});
