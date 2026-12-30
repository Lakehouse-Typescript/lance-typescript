import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import {
  field, RecordBatch, schema, Table, tableFromIPC, tableToIPC, vectorFromArray,
} from 'arrow-typescript';
import { createLanceDataset, lanceEmbeddingTable, LanceDataset } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

const layout = schema([
  field('id', 'int64', false, { role: 'request' }),
  field('label', 'utf8', true),
], { source: 'quotes' });
const batch = (ids, labels, part) => new RecordBatch(layout, [
  vectorFromArray(ids, 'int64'), vectorFromArray(labels, 'utf8'),
], ids.length, { part });

test('Arrow batches retain columns, metadata and boundaries while vectors snapshot the supplied view', async (t) => {
  const path = await mkdtemp(join(tmpdir(), 'lance-embedding-batches-'));
  t.after(() => rm(path, { recursive: true, force: true }));
  const ids = [-9223372036854775808n, 9007199254740993n, 9223372036854775807n];
  const first = batch([0n, ids[0]], ['prefix', '東京'], 'a').slice(1);
  const input = new Table(layout, [first, batch([], [], 'empty'), batch(ids.slice(1), [null, 'Zürich'], 'b')],
    { producer: 'report' });
  const data = Float32Array.of(NaN, 1, 0, 0, 1, -1, 0, Infinity);
  const output = lanceEmbeddingTable({ data: data.subarray(1, -1), rows: 3, dimensions: 2 }, input);
  data.fill(7);
  assert.deepEqual(output.schema.metadata, layout.metadata);
  assert.deepEqual(output.fileMetadata, input.fileMetadata);
  assert.deepEqual(output.schema.fields.slice(0, 2), layout.fields);
  assert.deepEqual(output.batches.map((b) => b.numRows), [1, 0, 2]);
  for (const [i, source] of input.batches.entries()) {
    assert.deepEqual(output.batches[i].metadata, source.metadata);
    for (const [j, column] of source.columns.entries()) assert.equal(output.batches[i].columns[j], column);
  }
  const expected = [
    { id: ids[0], label: '東京', vector: [1, 0] },
    { id: ids[1], label: null, vector: [0, 1] },
    { id: ids[2], label: 'Zürich', vector: [-1, 0] },
  ];
  for (const format of ['file', 'stream']) {
    assert.deepEqual(tableFromIPC(tableToIPC(output, format)).toArray(), expected);
  }
  const storage = new NodeLanceStorage(path);
  await createLanceDataset(storage, output);
  const dataset = await LanceDataset.open(new NodeLanceStorage(path));
  assert.deepEqual((await dataset.take([0, 1, 2], [0, 1, 2])).toArray(), expected);
});

test('record batches, schema-only tables and zero-column inputs retain their explicit row counts', () => {
  const input = batch([1n, 2n], ['a', 'b'], 'one');
  const vectors = [Float32Array.of(1, 2), Float32Array.of(3, 4)];
  const result = lanceEmbeddingTable(vectors, input, 'embedding');
  assert.deepEqual(result.batches[0].metadata, input.metadata);
  assert.equal(result.batches[0].columns[0], input.columns[0]);
  assert.deepEqual(result.get(1), { id: 2n, label: 'b', embedding: [3, 4] });
  const empty = lanceEmbeddingTable({ rows: 0, dimensions: 2, data: new Float32Array() }, new Table(layout, []));
  assert.equal(empty.numRows, 0);
  assert.equal(empty.batches.length, 0);
  assert.equal(empty.schema.fields[2].type.size, 2);
  const bare = new RecordBatch(schema([]), [], 2);
  assert.deepEqual(lanceEmbeddingTable(vectors, bare).toArray(), [{ vector: [1, 2] }, { vector: [3, 4] }]);
  for (const metadata of [input, new Table(layout, [input]), bare]) {
    assert.throws(() => lanceEmbeddingTable(vectors.slice(1), metadata), { lanceCode: 'INVALID_ARGUMENT' });
  }
  for (const metadata of [input, new Table(layout, [input])]) {
    assert.throws(() => lanceEmbeddingTable(vectors, metadata, 'id'), { lanceCode: 'INVALID_ARGUMENT' });
  }
});
