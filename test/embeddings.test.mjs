import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { tableFromIPC, tableToIPC } from 'arrow-typescript';
import {
  appendLanceDataset, createLanceDataset, createLanceIvfFlatIndex, LanceDataset, lanceEmbeddingTable,
} from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';
import { lanceCosineDistance } from '../dist/table/vector-math.js';

test('packed and per-row embeddings preserve exact IDs and distances through append, reopen and indexing', async (t) => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-embedding-'));
  t.after(() => rm(directory, { recursive: true, force: true }));
  const storage = new NodeLanceStorage(directory);
  const ids = [9007199254740993n, 9007199254740994n, 18446744073709551615n];
  const snapshot = '1767225600123456789';
  const source = Float32Array.of(NaN, 1, 1, -1, -1, Infinity);
  const table = lanceEmbeddingTable({ data: source.subarray(1, -1), rows: 2, dimensions: 2 }, {
    id: BigUint64Array.from(ids.slice(0, 2)), snapshot: [snapshot, snapshot],
  });
  source.fill(0);
  assert.deepEqual(tableFromIPC(tableToIPC(table)).get(0), { id: ids[0], snapshot, vector: [1, 1] });
  await createLanceDataset(storage, table, { enableStableRowIds: true });
  const row = Float32Array.of(0, 1, 1, 0);
  const addition = lanceEmbeddingTable([row.subarray(1, 3)], {
    id: BigUint64Array.of(ids[2]), snapshot: [snapshot],
  });
  row.fill(0);
  await appendLanceDataset(storage, addition);
  const search = async () => {
    const dataset = await LanceDataset.open(new NodeLanceStorage(directory));
    const rows = await dataset.searchVector(2, Float32Array.of(1, 1), {
      metric: 'cosine', k: 3, fieldIds: [0, 1, -3],
    });
    assert.deepEqual(Array.from(rows, (r) => [r.id, r._rowid, r.snapshot, r._distance]), [
      [ids[0], 0n, snapshot, 0], [ids[2], 2n, snapshot, 0], [ids[1], 1n, snapshot, 2],
    ]);
  };
  await search();
  await createLanceIvfFlatIndex(storage, 2, { metric: 'cosine', numPartitions: 1, maxIterations: 2 });
  await search();
});

test('embedding tables support a chosen name, an empty matrix and exact subviews', () => {
  const empty = lanceEmbeddingTable({ data: new Float32Array(), rows: 0, dimensions: 7 }, {}, 'embedding');
  assert.equal(empty.numRows, 0);
  const [field] = empty.schema.fields;
  assert.equal(field.type.kind, 'fixedSizeList');
  assert.equal(field.type.size, 7);
  assert.equal(field.name, 'embedding');
  assert.equal(field.nullable, false);
  assert.equal(field.type.child.nullable, false);
  const data = Float32Array.of(NaN, -0, 0.5, Infinity);
  const table = lanceEmbeddingTable([data.subarray(1, 3)], { tag: ['one'] }, '0');
  assert.deepEqual(table.schema.fields.map(({ name }) => name), ['tag', '0']);
  assert.deepEqual(table.get(0)['0'], [-0, 0.5]);
});

test('invalid dimensions, data, metadata, and nonfinite coordinates fail during construction', () => {
  const valid = { rows: 2, dimensions: 1, data: Float32Array.of(1, 2) };
  for (const input of [
    null, [], [[1, 2]], [Float32Array.of(1), Float32Array.of(1, 2)],
    ...[-1, 0.5, Infinity, 2 ** 31].map((rows) => ({ ...valid, rows })),
    ...[0, -1, NaN, 1.5, 2 ** 31].map((dimensions) => ({ ...valid, dimensions })),
    { ...valid, rows: 2 ** 30, dimensions: 2 }, { ...valid, data: Float64Array.of(1, 2) },
    { ...valid, data: Float32Array.of(1) }, { ...valid, data: Float32Array.of(1, 2, 3) },
  ]) assert.throws(() => lanceEmbeddingTable(input), { lanceCode: 'INVALID_ARGUMENT' });
  for (const bad of [Infinity, -Infinity, NaN]) {
    assert.throws(() => lanceEmbeddingTable({ ...valid, data: Float32Array.of(0, bad) }),
      { lanceCode: 'INVALID_ARGUMENT', message: /row 1 .*coordinate 0/ });
  }
  for (const metadata of [null, { id: [1] }, { vector: ['a', 'b'] }]) {
    assert.throws(() => lanceEmbeddingTable(valid, metadata), { lanceCode: 'INVALID_ARGUMENT' });
  }
});

test('cosine distance stays in range and identical nonzero vectors have distance zero', () => {
  for (const v of [[1, 1], [1, 1, 1], [1e300, 1e300], [1e-300, 1e-300]]) {
    assert.equal(lanceCosineDistance(v, v.slice()), 0);
    const distance = lanceCosineDistance(v, v.map((x) => -x));
    assert.ok(distance <= 2 && distance > 2 - 1e-14);
  }
  assert.ok(Number.isNaN(lanceCosineDistance([0, 0], [0, 0])));
});
