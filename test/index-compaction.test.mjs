import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Field, FixedSizeList, Float32, Int32, Utf8, tableFromArrays, vectorFromArray } from 'apache-arrow';
import {
  appendLanceDataset, compactLanceDataset, createLanceBTreeIndex, createLanceBitmapIndex,
  createLanceBloomFilterIndex, createLanceDataset, createLanceFtsIndex, createLanceIvfFlatIndex,
  createLanceZoneMapIndex, deleteLanceRows,
} from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

const vectorType = new FixedSizeList(2, new Field('item', new Float32(), true));

function table(ids) {
  return tableFromArrays({
    id: vectorFromArray(ids, new Int32()),
    category: vectorFromArray(ids.map((id) => id % 2), new Int32()),
    body: vectorFromArray(ids.map((id) => id % 2 ? 'red apple' : 'green pear'), new Utf8()),
    embedding: vectorFromArray(ids.map((id) => [id, 1]), vectorType),
  });
}

async function matchingIds(dataset, category) {
  const id = dataset.schema.find((field) => field.name === 'id').id;
  const result = [];
  for await (const batch of dataset.scanBatches([id], { predicate: { fieldId: category, operator: 'eq', value: 1 } })) {
    result.push(...batch.getChildAt(0));
  }
  return result.sort((a, b) => a - b);
}

test('rebuilds scalar, text, and vector indexes after fragment rewrites', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-index-compaction-'));
  try {
    const storage = new NodeLanceStorage(join(directory, 'table'));
    const initial = await createLanceDataset(storage, table([1, 2, 3, 4]), { enableStableRowIds: true });
    const field = (name) => initial.schema.find((item) => item.name === name).id;
    const category = field('category');
    const body = field('body');
    const embedding = field('embedding');
    await createLanceBTreeIndex(storage, category, { name: 'category_btree' });
    await createLanceBitmapIndex(storage, category, { name: 'category_bitmap' });
    await createLanceBloomFilterIndex(storage, category, { name: 'category_bloom', numberOfItems: 8, probability: 0.01 });
    await createLanceZoneMapIndex(storage, category, { name: 'category_zone', rowsPerZone: 2 });
    await createLanceFtsIndex(storage, body, {
      name: 'body_fts', withPosition: true, tokenizer: { baseTokenizer: 'simple', stem: false },
    });
    const indexed = await createLanceIvfFlatIndex(storage, embedding, {
      name: 'embedding_ivf', numPartitions: 2, maxIterations: 3, sampleRate: 2,
    });
    assert.equal(initial.numRows, 4n);
    assert.equal(initial.numIndices, 0);
    assert.equal(indexed.numIndices, 6);
    const originalIds = new Map(indexed.indices.map((index) => [index.name, Buffer.from(index.uuid).toString('hex')]));
    await appendLanceDataset(storage, table([5, 6]));
    await deleteLanceRows(storage, [{ fragmentId: 0n, rowOffsets: [1] }]);
    const compacted = await compactLanceDataset(storage, { targetRowsPerFragment: 3 });
    assert.equal(await compacted.countRows(), 5n);
    assert.equal(compacted.numRows, 5n);
    assert.equal(compacted.numIndices, 6);
    assert.equal(compacted.indices.length, 6);
    for (const index of compacted.indices) {
      assert.notEqual(Buffer.from(index.uuid).toString('hex'), originalIds.get(index.name), index.name);
    }
    assert.deepEqual(await matchingIds(compacted, category), [1, 3, 5]);
    const fts = await compacted.searchFts(body, { match: { terms: 'apple' } }, { k: 10, fieldIds: [field('id')] });
    assert.deepEqual(Array.from(fts.getChild('id')).sort((a, b) => a - b), [1, 3, 5]);
    const nearest = await compacted.searchVector(embedding, [5, 1], { k: 2, nprobes: 2, fieldIds: [field('id')] });
    assert.equal(nearest.getChild('id').get(0), 5);
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});
