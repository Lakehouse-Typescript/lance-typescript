import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { vectorFromArray } from 'arrow-typescript';
import { appendLanceDataset, createLanceDataset, lanceEmbeddingTable, LanceDataset } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

const eq = (fieldId, value) => ({ kind: 'predicate', predicate: { fieldId, operator: 'eq', value } });
const id = (i) => 9007199254740992n + BigInt(i);
const place = (i) => [null, '東京', 'Zürich', '東京'][i % 4];
const status = (i) => i % 3 === 0 ? 503 : 200;
const table = (start, length) => {
  const rows = Array.from({ length }, (_, index) => start + index);
  return lanceEmbeddingTable({
    rows: length, dimensions: 2, data: Float32Array.from(rows.flatMap((i) => [i, 1])),
  }, {
    id: BigInt64Array.from(rows, id),
    place: vectorFromArray(rows.map(place), 'utf8'),
    status: Int32Array.from(rows, status),
  });
};

async function fixture(t) {
  const path = await mkdtemp(join(tmpdir(), 'lance-filtered-pages-'));
  t.after(() => rm(path, { recursive: true, force: true }));
  const storage = new NodeLanceStorage(path);
  await createLanceDataset(storage, table(0, 13));
  await appendLanceDataset(storage, table(13, 22));
  return LanceDataset.open(storage);
}

test('aligns projected rows with predicate-only columns across independent page boundaries', async (t) => {
  const dataset = await fixture(t);
  const pages = dataset.scanFlatPrimitivePages.bind(dataset);
  dataset.scanFlatPrimitivePages = async function* (field, signal) {
    const step = [7, 2, 5][field.id];
    for await (const values of pages(field, signal)) {
      for (let i = 0; i < values.length; i += step) yield values.slice(i, i + step);
    }
  };
  dataset.scanFieldValues = () => { throw new Error('Expected a page scan'); };
  const filter = { kind: 'and', children: [
    { kind: 'or', children: [eq(1, '東京'), { kind: 'predicate', predicate: { fieldId: 1, operator: 'isNull' } }] },
    { kind: 'not', child: eq(2, 503) },
  ] };
  const expected = Array.from({ length: 35 }, (_, i) => i)
    .filter((i) => place(i) !== 'Zürich' && status(i) === 200)
    .map((i) => [BigInt(i), status(i), id(i)]);
  for (const batchSize of [1, 3, 7, 35]) {
    const actual = [];
    for await (const { batch, rowIndices } of dataset.scanBatchesWithRowIndices([2, 0], { batchSize, filter })) {
      assert.ok(batch.numRows > 0 && batch.numRows <= batchSize);
      assert.equal(rowIndices.length, batch.numRows);
      for (const [i, row] of batch.toArray().entries()) actual.push([rowIndices[i], row.status, row.id]);
    }
    assert.deepEqual(actual, expected);
  }
  const selected = await dataset.searchVectorBatch(3, [[1, 1], [33, 1]], {
    k: 1, fieldIds: [0], filter: { kind: 'and', children: [eq(1, '東京'), eq(2, 200)] },
  });
  assert.deepEqual([...selected.getChild('id')], [id(1), id(31)]);
});

test('empty metadata matches retain vector result schemas and skip the vector pages', async (t) => {
  const dataset = await fixture(t);
  dataset.scanVectorFragment = () => { throw new Error('Expected no vector scan'); };
  const options = { k: 4, fieldIds: [0], predicate: eq(1, 'unknown').predicate };
  const result = await dataset.searchVector(3, [0, 1], options);
  assert.equal(result.numRows, 0);
  assert.deepEqual(result.schema.fields.map((field) => field.name), ['id', '_distance']);
  for (const queries of [[[0, 1]], [[0, 1], [1, 1]]]) {
    const batch = await dataset.searchVectorBatch(3, queries, options);
    assert.equal(batch.numRows, 0);
    assert.equal(batch.batches.length, queries.length);
    assert.deepEqual(batch.schema.fields.map((field) => field.name), ['id', '_distance', 'query_index']);
  }
  await assert.rejects(dataset.searchVector(3, [0, 1], { ...options, fieldIds: [99] }), /no field id/);
});
