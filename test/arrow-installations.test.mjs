import assert from 'node:assert/strict';
import { cp, mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { basename, dirname, join } from 'node:path';
import { test } from 'node:test';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { RecordBatch, Table, tableFromIPC, tableToIPC } from 'arrow-typescript';
import { createLanceDataset, lanceEmbeddingTable, LanceDataset, updateLanceRows } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

async function installed(t) {
  const root = await mkdtemp(join(tmpdir(), 'lance-other-arrow-'));
  t.after(() => rm(root, { recursive: true, force: true }));
  const entry = fileURLToPath(import.meta.resolve('arrow-typescript'));
  await cp(dirname(entry), join(root, 'dist'), { recursive: true });
  await cp(join(dirname(entry), '..', 'package.json'), join(root, 'package.json'));
  const arrow = await import(pathToFileURL(join(root, 'dist', basename(entry))).href);
  assert.notEqual(arrow.Table, Table);
  assert.notEqual(arrow.RecordBatch, RecordBatch);
  return { arrow, root };
}

test('embedding metadata can come from a second installation of Arrow', async t => {
  const { arrow } = await installed(t);
  const id = 9007199254740993n;
  const layout = arrow.schema([arrow.field('id', 'int64', false), arrow.field('name', 'utf8', true)], { key: 'id' });
  const batch = (key, name) => new arrow.RecordBatch(layout, [
    arrow.vectorFromArray([0n, key], 'int64').slice(1),
    arrow.vectorFromArray([name], 'utf8'),
  ], 1, { page: String(key) });
  const a = batch(id, null);
  const b = batch(id + 1n, 'Zürich');
  const table = new arrow.Table(layout, [a, b], { origin: 'report' });
  const vectors = [Float32Array.of(1, 0), Float32Array.of(0, 1)];
  const combined = lanceEmbeddingTable(vectors, table);
  assert.ok(combined instanceof Table);
  assert.equal(combined.batches.length, 2);
  assert.equal(combined.batches[0].columns[0], a.columns[0]);
  assert.deepEqual(combined.fileMetadata, table.fileMetadata);
  assert.deepEqual(combined.schema.metadata, layout.metadata);
  assert.deepEqual(combined.batches[1].metadata, b.metadata);
  const expected = [{ id, name: null, vector: [1, 0] }, { id: id + 1n, name: 'Zürich', vector: [0, 1] }];
  for (const format of ['stream', 'file']) {
    assert.deepEqual(tableFromIPC(tableToIPC(combined, format)).toArray(), expected);
  }
  assert.deepEqual(lanceEmbeddingTable(vectors.slice(0, 1), a).toArray(), expected.slice(0, 1));
  assert.deepEqual(lanceEmbeddingTable(vectors, { id: table.getChild('id'), name: table.getChild('name') }).toArray(), expected);
  assert.throws(() => lanceEmbeddingTable(vectors, a), { lanceCode: 'INVALID_ARGUMENT' });
  assert.throws(() => lanceEmbeddingTable(vectors, table, 'id'), { lanceCode: 'INVALID_ARGUMENT' });
});

test('row updates accept a table or batch from another Arrow installation', async t => {
  const { arrow, root } = await installed(t);
  for (const kind of ['table', 'batch']) {
    const storage = new NodeLanceStorage(join(root, kind));
    const input = arrow.tableFromArrays({ key: BigInt64Array.of(7n, 8n) });
    await createLanceDataset(storage, input);
    const other = arrow.tableFromArrays({ key: BigInt64Array.of(9007199254740993n) });
    const rows = kind === 'table' ? other : other.batches[0];
    await updateLanceRows(storage, [{ fragmentId: 0n, rowOffsets: [1], rows }]);
    const ds = await LanceDataset.open(storage);
    const keys = [];
    for await (const part of ds.scanBatches([0])) keys.push(...part.toArray().map(row => row.key));
    assert.deepEqual(keys, [7n, 9007199254740993n]);
  }
});
