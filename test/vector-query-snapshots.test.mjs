import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { fixedSizeList, tableFromArrays, vectorFromArray } from 'arrow-typescript';
import { createLanceDataset, createLanceIvfFlatIndex } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

async function fixture(t, indexed = false) {
  const path = await mkdtemp(join(tmpdir(), 'lance-query-input-'));
  t.after(() => rm(path, { recursive: true, force: true }));
  const storage = new NodeLanceStorage(path);
  const dataset = await createLanceDataset(storage, tableFromArrays({
    id: vectorFromArray([0, 1], 'int32'),
    vector: vectorFromArray([[1, 0], [0, 1]], fixedSizeList('float32', 2, false)),
    body: vectorFromArray(['one', 'two'], 'utf8'),
  }));
  return indexed ? createLanceIvfFlatIndex(storage, 1, { numPartitions: 1 }) : dataset;
}

const options = { k: 1, fieldIds: [0] };

test('rejects missing coordinates and missing batch entries before scanning', async (t) => {
  const dataset = await fixture(t);
  dataset.scanVectorFragment = () => assert.fail('unexpected scan');
  const invalid = { lanceCode: 'INVALID_ARGUMENT' };
  for (const query of [Array(2), [1, ,], [, 1], [undefined, 1]]) {
    await assert.rejects(dataset.searchVector(1, query, options), invalid);
    await assert.rejects(dataset.searchVectorBatch(1, [[1, 0], query], options), invalid);
  }
  await assert.rejects(dataset.searchVectorBatch(1, Array(2), options), invalid);
});

for (const indexed of [false, true]) {
  test(`keeps the submitted coordinates for ${indexed ? 'indexed' : 'exact'} searches`, async (t) => {
    const dataset = await fixture(t, indexed);
    const query = [1, 0];
    const single = dataset.searchVector(1, query, options);
    query.reverse();
    assert.deepEqual([...(await single).getChild('id')], [0]);

    const batch = Array.from({ length: indexed ? 3 : 65 }, (_, i) => {
      const values = i % 2 ? [0, 1] : [1, 0];
      return i % 3 === 0 ? values : i % 3 === 1 ? new Float32Array(values) : new Float64Array(values);
    });
    const expected = batch.map((_, i) => i % 2);
    const pending = dataset.searchVectorBatch(1, batch, options);
    for (const vector of batch) vector.fill(NaN);
    batch.length = 0;
    const result = await pending;
    assert.deepEqual([...result.getChild('id')], expected);
    assert.deepEqual([...result.getChild('_distance')], expected.map(() => 0));
    assert.deepEqual([...result.getChild('query_index')], expected.map((_, i) => i));

    const hybrid = dataset.searchHybrid({
      text: { fieldId: 2, query: { match: { terms: 'absent' } } },
      vector: { fieldId: 1, query },
    }, options);
    query.reverse();
    assert.deepEqual([...(await hybrid).getChild('id')], [1]);
  });
}
