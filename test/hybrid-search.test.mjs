import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { fixedSizeList, tableFromArrays, vectorFromArray } from 'arrow-typescript';
import {
  appendLanceDataset, createLanceDataset, createLanceFtsIndex, createLanceIvfFlatIndex, deleteLanceRows,
} from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

function table(ids, text = ids.map(() => 'apple'), name = 'id') {
  return tableFromArrays({
    [name]: vectorFromArray(ids, 'int32'),
    body: vectorFromArray(text, 'utf8'),
    vector: vectorFromArray(ids.map((v) => [v, 1]), fixedSizeList('float32', 2, false)),
  });
}
const request = (x, terms = 'apple') => ({
  text: { fieldId: 1, query: { match: { terms } } },
  vector: { fieldId: 2, query: new Float32Array([x, 1]) },
});
async function open(t, rows, options = {}) {
  const directory = await mkdtemp(join(tmpdir(), 'lance-hybrid-'));
  t.after(() => rm(directory, { recursive: true, force: true }));
  const storage = new NodeLanceStorage(directory);
  return { storage, dataset: await createLanceDataset(storage, rows, options) };
}

test('RRF combines one-based ranks, preserves source scores and orders ties by row address', async (t) => {
  const { dataset } = await open(t, table([0, 1, 2], ['apple', 'apple', 'pear']));
  const options = { k: 3, fieldIds: [-3, 0] };
  const batch = await dataset.searchHybrid(request(1), options);
  assert.deepEqual(batch.schema.fields.map((f) => f.name),
    ['_rowid', 'id', '_score', '_distance', '_relevance_score']);
  assert.deepEqual([...batch.getChild('_rowid')], [0n, 1n, 2n]);
  assert.deepEqual([...batch.getChild('id')], [0, 1, 2]);
  assert.deepEqual([...batch.getChild('_distance')], [1, 0, 1]);
  const tied = (61 + 62) / (61 * 62);
  assert.deepEqual([...batch.getChild('_relevance_score')], [tied, tied, 1/63]);
  const text = await dataset.searchFts(1, request(1).text.query, options);
  assert.deepEqual([...batch.getChild('_score')], [...text.getChild('_score'), null]);
  const narrow = await dataset.searchHybrid(request(2), { k: 2, fieldIds: [0], rrfK: 0 });
  assert.deepEqual([...narrow.getChild('id')], [0, 1]);
  assert.deepEqual([...narrow.getChild('_relevance_score')], [1, 1]);
  assert.deepEqual([...narrow.getChild('_distance')], [null, 1]);
  const broad = await dataset.searchHybrid(request(2), { k: 2, fieldIds: [0], candidateLimit: 3 });
  assert.deepEqual([...broad.getChild('id')], [0, 1]);
  assert.deepEqual([...broad.getChild('_relevance_score')], [1/61 + 1/63, 2/62]);
  const none = await dataset.searchHybrid(request(2, 'missing'), { k: 2 });
  assert.deepEqual([...none.getChild('id')], [2, 1]);
  assert.deepEqual([...none.getChild('_score')], [null, null]);
});

test('both indexes apply the same filter before top-k and project only the winning rows', async (t) => {
  const ids = Array.from({ length: 32 }, (_, i) => i);
  const { storage, dataset } = await open(t, table(ids));
  const options = { k: 2, nprobes: 2, fieldIds: [0],
    predicate: { fieldId: 0, operator: 'gte', value: 27 } };
  const expected = await dataset.searchHybrid(request(0), options);
  assert.deepEqual([...expected.getChild('id')], [27, 28]);
  await createLanceIvfFlatIndex(storage, 2, { numPartitions: 2, maxIterations: 4, sampleRate: 2 });
  const indexed = await createLanceFtsIndex(storage, 1);
  indexed.scanVectorFragment = () => assert.fail('unexpected vector scan');
  const take = indexed.take.bind(indexed);
  let projections = 0;
  indexed.take = (rows, fields, opts) => {
    assert.deepEqual(fields, [0]);
    projections++;
    return take(rows, fields, opts);
  };
  const result = await indexed.searchHybrid(request(0), options);
  assert.deepEqual([...result], [...expected]);
  assert.equal(projections, 1);
  delete indexed.scanVectorFragment;
  delete indexed.take;
  const empty = await indexed.searchHybrid(request(0), {
    k: 1, fieldIds: [0], filter: { kind: 'predicate', predicate: { fieldId: 0, operator: 'gt', value: 999 } },
  });
  assert.equal(empty.numRows, 0);
  assert.deepEqual(empty.schema.fields, result.schema.fields);
});

test('stable row IDs survive mixed indexed and appended fragments with deletions', async (t) => {
  const { storage } = await open(t, table([0, 1, 2, 3]), { enableStableRowIds: true });
  await createLanceFtsIndex(storage, 1);
  await appendLanceDataset(storage, table([3, 1, 5]));
  const dataset = await deleteLanceRows(storage, [
    { fragmentId: 0n, rowOffsets: [0, 2] }, { fragmentId: 1n, rowOffsets: [1] },
  ]);
  const opts = { k: 4, fieldIds: [-3, 0], filter: {
    kind: 'predicate', predicate: { fieldId: 0, operator: 'gte', value: 3 },
  } };
  const rows = await dataset.searchHybrid(request(3), opts);
  assert.deepEqual([...rows.getChild('_rowid')], [3n, 4n, 6n]);
  assert.deepEqual([...rows.getChild('id')], [3, 3, 5]);
  assert.deepEqual([...rows.getChild('_relevance_score')], [2/61, 2/62, 2/63]);
  assert.deepEqual([...(await dataset.searchHybrid(request(3), opts))], [...rows]);
});

test('hybrid validation checks query shape, budgets, projections, filters and cancellation', async (t) => {
  const { dataset } = await open(t, table([0, 1]));
  const filter = { kind: 'predicate', predicate: { fieldId: 0, operator: 'gte', value: 0 } };
  const invalid = { lanceCode: 'INVALID_ARGUMENT' };
  for (const opts of [
    { k: 0 }, { k: 1.5 }, { k: 1000001 }, { candidateLimit: 9 }, { candidateLimit: 1000001 },
    { rrfK: -1 }, { rrfK: Infinity }, { rrfK: 0.5 }, { fieldIds: [] }, { fieldIds: [1, 1] },
    { fieldIds: [999] }, { fieldIds: null }, { filter, predicate: filter.predicate },
    { metric: 'manhattan' }, { nprobes: 0 }, { candidateLimit: 12, ef: 11 }, { refineFactor: 100001 },
  ]) await assert.rejects(() => dataset.searchHybrid(request(0), opts), invalid);
  for (const query of [
    null, {}, { text: request(0).text },
    { ...request(0), text: { fieldId: 0, query: request(0).text.query } },
    { ...request(0), text: { fieldId: 1, query: { match: { terms: 9 } } } },
    ...[[1], [1, NaN], [Infinity, 1], null, Array(2)].map((query) => ({ ...request(0), vector: { fieldId: 2, query } })),
  ]) await assert.rejects(() => dataset.searchHybrid(query), invalid);
  await assert.rejects(() => dataset.searchHybrid(request(0), { signal: AbortSignal.abort() }), { name: 'AbortError' });
  for (const name of ['_score', '_distance', '_relevance_score']) {
    const { dataset: conflict } = await open(t, table([1], ['apple'], name));
    await assert.rejects(() => conflict.searchHybrid(request(0)), invalid);
  }
});
