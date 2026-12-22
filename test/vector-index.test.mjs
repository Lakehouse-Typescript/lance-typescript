import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Field, FixedSizeList, Float32, Int32, tableFromArrays, vectorFromArray } from 'apache-arrow';
import {
  appendLanceDataset,
  compactLanceDataset,
  createLanceDataset,
  createLanceIvfFlatIndex,
  createLanceIvfHnswFlatIndex,
  createLanceIvfHnswPqIndex,
  createLanceIvfHnswSqIndex,
  createLanceIvfPqIndex,
  createLanceIvfRqIndex,
  createLanceIvfSqIndex,
  deleteLanceRows,
  LanceDataset,
  LanceError,
} from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';
import { readLanceIvfRqPcaModel } from '../dist/table/vector-index-search.js';

const vectors = Array.from({ length: 32 }, (_, index) => [
  Math.fround(2 + Math.sin(index * 0.7)),
  Math.fround(2 + Math.cos(index * 0.4)),
  Math.fround(2 + Math.sin(index * 0.3)),
  Math.fround(2 + Math.cos(index * 0.9)),
]);

const vectorType = new FixedSizeList(4, new Field('item', new Float32(), true));
const table = tableFromArrays({
  id: vectorFromArray(vectors.map((_, index) => index), new Int32()),
  embedding: vectorFromArray(vectors, vectorType),
});

const hnsw = { maxConnections: 4, constructionEf: 12, maxLevel: 3 };
const variants = [
  ['flat', createLanceIvfFlatIndex, {}],
  ['pq', createLanceIvfPqIndex, { numBits: 4, numSubVectors: 2 }],
  ['sq', createLanceIvfSqIndex, {}],
  ['rq-fast', createLanceIvfRqIndex, { numBits: 3, rotationType: 'fast' }],
  ['rq-pca', createLanceIvfRqIndex, { numBits: 3, rotationType: 'matrix', pca: { dimension: 2, sampleSize: 20 } }],
  ['hnsw-flat', createLanceIvfHnswFlatIndex, { hnsw }],
  ['hnsw-pq', createLanceIvfHnswPqIndex, { hnsw, numBits: 4, numSubVectors: 2 }],
  ['hnsw-sq', createLanceIvfHnswSqIndex, { hnsw }],
];

test('searches compatible older IVF index metadata without a vector scan', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-vector-index-version-'));
  try {
    for (const [createIndex, options, version] of [
      [createLanceIvfPqIndex, { numBits: 4, numSubVectors: 2 }, 1],
      [createLanceIvfRqIndex, { numBits: 3 }, 2],
    ]) {
      const storage = new NodeLanceStorage(join(directory, String(version)));
      const initial = await createLanceDataset(storage, table);
      const vector = initial.schema.find((field) => field.name === 'embedding').id;
      const id = initial.schema.find((field) => field.name === 'id').id;
      const indexed = await createIndex(storage, vector, {
        numPartitions: 2, maxIterations: 4, sampleRate: 2, ...options,
      });
      indexed.indices[0].indexVersion = version;
      indexed.scanFixedSizeListColumn = () => {
        throw new Error('Vector search fell back to a full scan');
      };
      const result = await indexed.searchVector(vector, vectors[7], {
        k: 3, nprobes: 2, fieldIds: [id],
      });
      assert.equal(result.numRows, 3);
    }
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});

for (const [name, createIndex, options] of variants) {
  test(`builds and searches ${name} vector indexes`, async () => {
    const directory = await mkdtemp(join(tmpdir(), 'lance-vector-index-'));
    try {
      const storage = new NodeLanceStorage(join(directory, 'table'));
      const initial = await createLanceDataset(storage, table);
      const id = initial.schema.find((field) => field.name === 'id').id;
      const embedding = initial.schema.find((field) => field.name === 'embedding').id;
      const search = { k: 3, nprobes: 2, fieldIds: [id] };
      const exact = await initial.searchVector(embedding, vectors[7], search);
      assert.equal(exact.getChild('id').get(0), 7);
      const indexed = await createIndex(storage, embedding, {
        numPartitions: 2, maxIterations: 4, sampleRate: 2, ...options,
      });
    const pcaModel = name === 'rq-pca'
      ? await readLanceIvfRqPcaModel(storage, indexed.manifest, indexed.indices[0], embedding)
      : undefined;
      const result = await indexed.searchVector(embedding, vectors[7], { ...search, ef: 12 });
      assert.equal(result.numRows, 3);
      const ids = Array.from(result.getChild('id'));
      const distances = Array.from(result.getChild('_distance'));
      assert.equal(new Set(ids).size, 3);
      assert.ok(ids.every((value) => value >= 0 && value < vectors.length));
      assert.ok(distances.every(Number.isFinite));
      assert.deepEqual(distances, [...distances].sort((a, b) => a - b));
      if (name === 'flat' || name === 'hnsw-flat') assert.deepEqual(ids, Array.from(exact.getChild('id')));

      const batch = await indexed.searchVectorBatch(embedding, [vectors[7], vectors[19]], search);
      assert.deepEqual(Array.from(batch.getChild('query_index')), [0, 0, 0, 1, 1, 1]);
      const empty = await indexed.searchVectorBatch(embedding, [], search);
      assert.equal(empty.numRows, 0);
      assert.deepEqual(empty.schema.fields.map((field) => field.name), ['id', '_distance', 'query_index']);
      await assert.rejects(() => indexed.searchVector(embedding, [1], search), { lanceCode: 'INVALID_ARGUMENT' });
      const dotSearch = { ...search, metric: 'dot' };
      const dotExact = await initial.searchVector(embedding, vectors[7], dotSearch);
      const dotResult = await indexed.searchVector(embedding, vectors[7], dotSearch);
      assert.deepEqual([...dotResult.getChild('id')], [...dotExact.getChild('id')]);
      assert.deepEqual([...dotResult.getChild('_distance')], [...dotExact.getChild('_distance')]);

      await appendLanceDataset(storage, table.slice(0, 4));
      await deleteLanceRows(storage, [{ fragmentId: 0n, rowOffsets: [0] }]);
      const compacted = await compactLanceDataset(storage, { targetRowsPerFragment: 16 });
      assert.equal(await compacted.countRows(), 35n);
      assert.equal(compacted.indices.length, 1);
      assert.notDeepEqual(compacted.indices[0].uuid, indexed.indices[0].uuid);
      assert.deepEqual(compacted.indices[0].details, indexed.indices[0].details);
      assert.equal(compacted.indices[0].indexVersion, indexed.indices[0].indexVersion);
      if (pcaModel !== undefined) {
        assert.equal(compacted.indices[0].indexVersion, 4);
        assert.deepEqual(await readLanceIvfRqPcaModel(storage, compacted.manifest, compacted.indices[0], embedding), pcaModel);
      }
      const after = await compacted.searchVector(embedding, vectors[7], { ...search, ef: 12 });
      assert.equal(after.numRows, 3);
      assert.equal(after.getChild('id').get(0), 7);
    } finally {
      await rm(directory, { recursive: true, force: true });
    }
  });
}

test('preserves the PCA transform when compacting a 2.3 dataset', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-vector-pca-23-'));
  try {
    const storage = new NodeLanceStorage(directory);
    const fileVersion = { major: 2, minor: 3 };
    const readOptions = { enableUnstableFileVersion23: true };
    await createLanceDataset(storage, table, { fileVersion });
    const indexed = await createLanceIvfRqIndex(storage, 1, {
      ...readOptions, numPartitions: 2, numBits: 3, rotationType: 'matrix',
      pca: { dimension: 2, sampleSize: 20 }, maxIterations: 4, sampleRate: 2,
    });
    const model = await readLanceIvfRqPcaModel(storage, indexed.manifest, indexed.indices[0], 1, readOptions);
    await appendLanceDataset(storage, table.slice(0, 4), { fileVersion });
    await deleteLanceRows(storage, [{ fragmentId: 0n, rowOffsets: [0] }], readOptions);
    const compacted = await compactLanceDataset(storage, { ...readOptions, targetRowsPerFragment: 16 });
    assert.equal(await compacted.countRows(), 35n);
    assert.equal(compacted.indices[0].indexVersion, 4);
    assert.deepEqual(await readLanceIvfRqPcaModel(storage, compacted.manifest, compacted.indices[0], 1, readOptions), model);
    const result = await compacted.searchVector(1, vectors[7], { k: 3, nprobes: 2, fieldIds: [0] });
    assert.equal(result.getChild('id').get(0), 7);
    const historical = await LanceDataset.open(storage, { ...readOptions, version: indexed.version });
    assert.deepEqual(await readLanceIvfRqPcaModel(storage, historical.manifest, historical.indices[0], 1, readOptions), model);
  } finally { await rm(directory, { recursive: true, force: true }); }
});

test('falls back to a scan for unsupported vector indexes and propagates I/O failures', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-vector-fallback-'));
  try {
    const storage = new NodeLanceStorage(join(directory, 'table'));
    const initial = await createLanceDataset(storage, table);
    const id = initial.schema.find((field) => field.name === 'id').id;
    const embedding = initial.schema.find((field) => field.name === 'embedding').id;
    const options = { k: 3, nprobes: 2, fieldIds: [id] };
    const expected = await initial.searchVector(embedding, vectors[7], options);
    await createLanceIvfFlatIndex(storage, embedding, { numPartitions: 2, maxIterations: 4, sampleRate: 2 });
    for (const code of ['UNSUPPORTED_FEATURE', 'UNSUPPORTED_VERSION', 'IO_FAILURE']) {
      let attempted = false;
      const adapter = {
        list: storage.list.bind(storage),
        async open(path) {
          if (path.startsWith('_indices/')) {
            attempted = true;
            throw new LanceError(code, 'Index unavailable');
          }
          return storage.open(path);
        },
      };
      const dataset = await LanceDataset.open(adapter);
      if (code === 'IO_FAILURE') {
        await assert.rejects(() => dataset.searchVector(embedding, vectors[7], options), { lanceCode: code });
      } else {
        const result = await dataset.searchVector(embedding, vectors[7], options);
        assert.deepEqual(Array.from(result.getChild('id')), Array.from(expected.getChild('id')));
        assert.deepEqual(Array.from(result.getChild('_distance')), Array.from(expected.getChild('_distance')));
      }
      assert.equal(attempted, true, code);
    }
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});
