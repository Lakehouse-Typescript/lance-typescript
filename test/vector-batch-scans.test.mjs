import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import * as arrow from 'arrow-typescript';
import { appendLanceDataset, createLanceDataset, createLanceIvfSqIndex, deleteLanceRows } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

const vectorType = arrow.fixedSizeList('float32', 2, false);
const schema = arrow.schema([arrow.field('id', 'int32', false), arrow.field('vector', vectorType, false)]);
const vector = (id) => [Math.fround(1 + id / 1000), Math.fround((id % 13) / 100)];

function table(ids) {
  return arrow.tableFromArrays({
    id: arrow.vectorFromArray(ids, 'int32'),
    vector: arrow.vectorFromArray(ids.map(vector), vectorType),
  }, schema);
}

test('searches and rechecks cosine vectors across multiple fallback batches', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-vector-batches-'));
  try {
    const storage = new NodeLanceStorage(directory);
    const ids = Array.from({ length: 532 }, (_, id) => id);
    await createLanceDataset(storage, table(ids.slice(0, 12)));
    await createLanceIvfSqIndex(storage, 1, { metric: 'cosine', numPartitions: 1, maxIterations: 3 });
    await appendLanceDataset(storage, table(ids.slice(12)));
    const dataset = await deleteLanceRows(storage, [
      { fragmentId: 0n, rowOffsets: [2] }, { fragmentId: 1n, rowOffsets: [3] },
    ]);
    const result = await dataset.searchVector(1, [1, 0], {
      k: 530, nprobes: 1, metric: 'cosine', fieldIds: [0],
    });
    const selected = Array.from(result.getChild('id'));
    const distances = Array.from(result.getChild('_distance'));
    assert.deepEqual([...selected].sort((a, b) => a - b), ids.filter((id) => id !== 2 && id !== 15));
    assert.ok(distances.every(Number.isFinite));
    assert.deepEqual(distances, [...distances].sort((a, b) => a - b));
    for (const [index, id] of selected.entries()) {
      const [x, y] = vector(id);
      const exact = 1 - x / Math.hypot(x, y);
      assert.ok(Math.abs(distances[index] - exact) < (id < 12 ? 0.001 : 1e-6));
    }
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});

test('shares exact batch scans and projections across queries with filters and deletions', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-vector-exact-batch-'));
  try {
    const storage = new NodeLanceStorage(directory);
    await createLanceDataset(storage, table([0, 1, 2, 3, 4, 5]));
    await appendLanceDataset(storage, table([6, 7, 8, 9, 10, 11]));
    const dataset = await deleteLanceRows(storage, [
      { fragmentId: 0n, rowOffsets: [0, 3, 5] }, { fragmentId: 1n, rowOffsets: [2] },
    ]);
    const queries = [new Float32Array(vector(9)), new Float64Array(vector(3)), [0, 0], vector(9)];
    let scans = 0;
    let takes = 0;
    const scan = dataset.scanFixedSizeListColumn.bind(dataset);
    const take = dataset.take.bind(dataset);
    dataset.scanFixedSizeListColumn = (...args) => { scans += 1; return scan(...args); };
    dataset.take = (...args) => { takes += 1; return take(...args); };

    for (const metric of ['l2', 'cosine', 'dot']) {
      const options = {
        k: 3, metric, refineFactor: 2, fieldIds: [1, 0],
        predicate: { fieldId: 0, operator: 'gte', value: 2 },
      };
      const expected = [];
      for (const query of queries) expected.push(await dataset.searchVector(1, query, options));
      scans = takes = 0;
      const result = await dataset.searchVectorBatch(1, queries, options);
      assert.equal(scans, 2, 'one vector scan per fragment');
      assert.equal(takes, 1, 'one projection for the query group');
      assert.equal(result.batches.length, queries.length);
      for (const [i, batch] of result.batches.entries()) {
        for (const name of ['id', 'vector', '_distance']) {
          assert.deepEqual([...batch.getChild(name)], [...expected[i].getChild(name)], name);
        }
        assert.deepEqual([...batch.getChild('query_index')], [i, i, i]);
      }
    }
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});

test('keeps query indices across groups and skips missing or non-finite vectors', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-vector-batch-groups-'));
  try {
    const type = arrow.fixedSizeList('float32', 2, true);
    const input = arrow.tableFromArrays({
      id: arrow.vectorFromArray([0, 1, 2, 3, 4, 5], 'int32'),
      vector: arrow.vectorFromArray([null, [1, 0], [NaN, 1], [1, 0], [null, 1], [0, 1]], type),
    });
    const dataset = await createLanceDataset(new NodeLanceStorage(directory), input);
    const queries = Array.from({ length: 65 }, (_, i) => i % 2 ? [1, 0] : [0, 1]);
    const result = await dataset.searchVectorBatch(1, queries, { k: 10, fieldIds: [0] });
    assert.deepEqual([...result.getChild('query_index')], queries.flatMap((_, i) => [i, i, i]));
    assert.deepEqual([...result.getChild('id')], queries.flatMap((_, i) => i % 2 ? [1, 3, 5] : [5, 1, 3]));

    const empty = await dataset.searchVectorBatch(1, queries.slice(0, 2), {
      fieldIds: [0], predicate: { fieldId: 0, operator: 'lt', value: 0 },
    });
    assert.equal(empty.numRows, 0);
    assert.deepEqual(empty.schema.fields.map((field) => field.name), ['id', '_distance', 'query_index']);
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});
