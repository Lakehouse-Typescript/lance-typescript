import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Field, FixedSizeList, Float32, Int32, Int64, Utf8, tableFromArrays, vectorFromArray } from 'apache-arrow';
import {
  appendLanceDataset, createLanceDataset, createLanceFtsIndex, createLanceIvfFlatIndex,
  createLanceIvfHnswFlatIndex, createLanceIvfPqIndex, deleteLanceRows,
} from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

const vectorType = new FixedSizeList(2, new Field('item', new Float32(), false));
function table(start, count) {
  const ids = Array.from({ length: count }, (_, index) => start + index);
  return tableFromArrays({
    id: vectorFromArray(ids, new Int32()),
    tenant: vectorFromArray(ids.map((id) => BigInt(id % 2)), new Int64()),
    body: vectorFromArray(ids.map(() => 'apple'), new Utf8()),
    vector: vectorFromArray(ids.map((id) => [id, 1]), vectorType),
  });
}

test('filters indexed and unindexed search rows before ranking and binds text cursors to the filter', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-filtered-search-'));
  try {
    const storage = new NodeLanceStorage(directory);
    const initial = await createLanceDataset(storage, table(0, 16));
    const id = initial.schema.find((field) => field.name === 'id').id;
    const tenant = initial.schema.find((field) => field.name === 'tenant').id;
    const body = initial.schema.find((field) => field.name === 'body').id;
    const vector = initial.schema.find((field) => field.name === 'vector').id;
    await createLanceIvfFlatIndex(storage, vector, { numPartitions: 2, sampleRate: 2, maxIterations: 4 });
    const indexed = await createLanceFtsIndex(storage, body);
    indexed.scanFixedSizeListColumn = () => { throw new Error('Unexpected vector scan'); };
    const indexedResult = await indexed.searchVector(vector, [0, 1], {
      k: 2, nprobes: 2, fieldIds: [id], predicate: { fieldId: id, operator: 'gte', value: 10 },
    });
    assert.deepEqual([...indexedResult.getChild('id')], [10, 11]);
    await appendLanceDataset(storage, table(16, 16));
    const dataset = await deleteLanceRows(storage, [
      { fragmentId: 0n, rowOffsets: [0, 2, 7] }, { fragmentId: 1n, rowOffsets: [1, 3] },
    ]);
    const filter = { kind: 'and', children: [
      { kind: 'predicate', predicate: { fieldId: id, operator: 'in', values: [0, 2, 5, 6, 10, 17, 18, 20, 22] } },
      { kind: 'predicate', predicate: { fieldId: tenant, operator: 'eq', value: 0n } },
    ] };
    const options = { k: 4, nprobes: 2, fieldIds: [id], filter };
    const result = await dataset.searchVector(vector, new Float32Array([0, 1]), options);
    assert.deepEqual([...result.getChild('id')], [6, 10, 18, 20]);
    const batch = await dataset.searchVectorBatch(vector, [new Float64Array([0, 1]), [0, 1]], options);
    assert.deepEqual([...batch.getChild('id')], [6, 10, 18, 20, 6, 10, 18, 20]);
    const text = await dataset.searchFtsPage(body, { match: { terms: 'apple' } }, { k: 2, fieldIds: [id], filter });
    assert.deepEqual([...text.batch.getChild('id')], [6, 10]);
    assert.ok(text.nextCursor);
    const next = await dataset.searchFtsPage(body, { match: { terms: 'apple' } }, {
      k: 2, fieldIds: [id], filter, searchAfter: text.nextCursor,
    });
    assert.deepEqual([...next.batch.getChild('id')], [18, 20]);
    await assert.rejects(() => dataset.searchFtsPage(body, { match: { terms: 'apple' } }, {
      k: 2, fieldIds: [id], predicate: { fieldId: tenant, operator: 'eq', value: 1n }, searchAfter: text.nextCursor,
    }), { lanceCode: 'INVALID_ARGUMENT' });
    const single = await dataset.searchFts(body, { match: { terms: 'apple' } }, {
      k: 2, fieldIds: [id], predicate: { fieldId: id, operator: 'gte', value: 28 },
    });
    assert.deepEqual([...single.getChild('id')], [28, 29]);
    for (const search of [
      (opts) => dataset.searchVector(vector, [0, 1], opts),
      (opts) => dataset.searchFts(body, { match: { terms: 'apple' } }, opts),
    ]) {
      await assert.rejects(() => search({ predicate: { fieldId: id, operator: 'eq', value: 1 }, filter }),
        { lanceCode: 'INVALID_ARGUMENT' });
      await assert.rejects(() => search({ predicate: { fieldId: 999, operator: 'eq', value: 1 } }),
        { lanceCode: 'INVALID_ARGUMENT' });
    }
    const cyclic = { kind: 'not' };
    cyclic.child = cyclic;
    await assert.rejects(() => dataset.searchFts(body, { match: { terms: 'apple' } }, { filter: cyclic }),
      { lanceCode: 'INVALID_ARGUMENT' });
  } finally { await rm(directory, { recursive: true, force: true }); }
});

test('uses the index metric when a filter requires a scan fallback', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-filtered-cosine-'));
  try {
    const storage = new NodeLanceStorage(directory);
    const initial = await createLanceDataset(storage, table(0, 16));
    const id = initial.schema.find((field) => field.name === 'id').id;
    const vector = initial.schema.find((field) => field.name === 'vector').id;
    const indexed = await createLanceIvfFlatIndex(storage, vector, {
      metric: 'cosine', numPartitions: 2, sampleRate: 2, maxIterations: 4,
    });
    const result = await indexed.searchVector(vector, [1, 0], {
      k: 10, nprobes: 2, fieldIds: [id], predicate: { fieldId: id, operator: 'in', values: [1, 2, 3] },
    });
    assert.deepEqual([...result.getChild('id')], [3, 2, 1]);
  } finally { await rm(directory, { recursive: true, force: true }); }
});

test('filters graph and quantized vector candidates', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-filtered-indexes-'));
  try {
    for (const [name, createIndex, extra] of [
      ['graph', createLanceIvfHnswFlatIndex, { hnsw: { maxConnections: 4, constructionEf: 24, maxLevel: 3 } }],
      ['pq', createLanceIvfPqIndex, { numBits: 4, numSubVectors: 2 }],
    ]) {
      const storage = new NodeLanceStorage(join(directory, name));
      const initial = await createLanceDataset(storage, table(0, 32));
      const id = initial.schema.find((field) => field.name === 'id').id;
      const vector = initial.schema.find((field) => field.name === 'vector').id;
      const indexed = await createIndex(storage, vector, { numPartitions: 2, sampleRate: 2, maxIterations: 4, ...extra });
      const result = await indexed.searchVector(vector, [0, 1], {
        k: 3, nprobes: 2, refineFactor: 10, fieldIds: [id],
        predicate: { fieldId: id, operator: 'gte', value: 20 },
      });
      assert.deepEqual([...result.getChild('id')], [20, 21, 22], name);
    }
  } finally { await rm(directory, { recursive: true, force: true }); }
});
