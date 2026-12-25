import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import * as arrow from 'arrow-typescript';
import {
  createLanceDataset, createLanceIvfFlatIndex, createLanceIvfHnswPqIndex, createLanceIvfPqIndex,
  createLanceIvfRqIndex, createLanceIvfSqIndex,
} from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

test('validates vector index parameters before opening storage', async () => {
  const unopened = new Proxy({}, { get() { throw new Error('Storage must not be opened'); } });
  const cases = [
    [createLanceIvfFlatIndex, { maxCommitRetries: -1 }, /retries/],
    [createLanceIvfFlatIndex, { metric: 'unknown' }, /metric/],
    [createLanceIvfFlatIndex, { numPartitions: 2, targetPartitionSize: 2 }, /either/],
    [createLanceIvfFlatIndex, { targetPartitionSize: 0 }, /partition size/],
    [createLanceIvfFlatIndex, { maxIterations: 1001 }, /iterations/],
    [createLanceIvfFlatIndex, { sampleRate: 0 }, /sample rate/],
    [createLanceIvfFlatIndex, { seed: -1 }, /seed/],
    [createLanceIvfPqIndex, { numBits: 3 }, /numBits/],
    [createLanceIvfPqIndex, { numSubVectors: 0 }, /numSubVectors/],
    [createLanceIvfPqIndex, { numBits: 4, numSubVectors: 3 }, /even/],
    [createLanceIvfRqIndex, { numBits: 10 }, /numBits/],
    [createLanceIvfRqIndex, { rotationType: 'unknown' }, /rotationType/],
    [createLanceIvfHnswPqIndex, { numBits: 5 }, /numBits/],
    [createLanceIvfHnswPqIndex, { numBits: 4, numSubVectors: 3 }, /numSubVectors/],
    [createLanceIvfHnswPqIndex, { hnsw: { maxConnections: 3 } }, /maxConnections/],
    [createLanceIvfHnswPqIndex, { hnsw: { constructionEf: 3 } }, /constructionEf/],
    [createLanceIvfHnswPqIndex, { hnsw: { maxLevel: 0 } }, /maxLevel/],
  ];
  for (const [create, options, message] of cases) {
    await assert.rejects(async () => create(unopened, 0, options), { lanceCode: 'INVALID_ARGUMENT', message });
  }
});

test('validates vector fields, partitions, and finite rows', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-vector-validation-'));
  try {
    const vector = arrow.fixedSizeList('float32', 2, true);
    const integers = arrow.fixedSizeList('int32', 2, true);
    const nested = arrow.struct([arrow.field('value', 'int32', true)]);
    const schema = arrow.schema([
      arrow.field('id', 'int32', false), arrow.field('vector', vector, true),
      arrow.field('integers', integers, true), arrow.field('nested', nested, true),
    ]);
    const table = arrow.tableFromArrays({
      id: arrow.vectorFromArray([1, 2], schema.fields[0].type),
      vector: arrow.vectorFromArray([null, [NaN, 1]], vector),
      integers: arrow.vectorFromArray([[1, 2], null], integers),
      nested: arrow.vectorFromArray([{ value: 1 }, null], nested),
    }, schema);
    const storage = new NodeLanceStorage(directory);
    const dataset = await createLanceDataset(storage, table);
    const id = (name) => dataset.schema.find((field) => field.name === name).id;
    for (const [field, options, code, message] of [
      [999, {}, 'INVALID_ARGUMENT', /no field/],
      [id('id'), {}, 'INVALID_ARGUMENT', /FixedSizeList/],
      [id('integers'), {}, 'INVALID_ARGUMENT', /floating-point/],
      [id('nested'), {}, 'UNSUPPORTED_FEATURE', /top-level/],
      [id('value'), {}, 'UNSUPPORTED_FEATURE', /top-level/],
      [id('vector'), { name: '' }, 'INVALID_ARGUMENT', /name/],
      [id('vector'), {}, 'INVALID_ARGUMENT', /finite non-null/],
    ]) {
      await assert.rejects(() => createLanceIvfFlatIndex(storage, field, options), { lanceCode: code, message });
    }
    await assert.rejects(() => createLanceIvfPqIndex(storage, id('vector'), { numSubVectors: 3 }),
      { lanceCode: 'INVALID_ARGUMENT', message: /evenly divide/ });
    await assert.rejects(() => createLanceIvfRqIndex(storage, id('vector'), {
      metric: 'cosine', pca: { dimension: 1 },
    }), { lanceCode: 'INVALID_ARGUMENT', message: /L2/ });
    await assert.rejects(() => createLanceIvfSqIndex(storage, id('vector'), { numPartitions: 0 }),
      { lanceCode: 'INVALID_ARGUMENT', message: /finite non-null/ });
  } finally { await rm(directory, { recursive: true, force: true }); }
});

test('validates single and batched vector search options before scanning', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-vector-search-validation-'));
  try {
    const vectorType = arrow.fixedSizeList('float32', 2, true);
    const schema = arrow.schema([arrow.field('id', 'int32', false), arrow.field('vector', vectorType, true),
      arrow.field('_distance', 'int32', true), arrow.field('query_index', 'int32', true)]);
    const input = arrow.tableFromArrays({
      id: arrow.vectorFromArray([1], schema.fields[0].type), vector: arrow.vectorFromArray([[1, 2]], vectorType),
      _distance: arrow.vectorFromArray([0], schema.fields[2].type), query_index: arrow.vectorFromArray([0], schema.fields[3].type),
    }, schema);
    const dataset = await createLanceDataset(new NodeLanceStorage(directory), input);
    const id = (name) => dataset.schema.find((field) => field.name === name).id;
    const vector = id('vector');
    const invalid = { lanceCode: 'INVALID_ARGUMENT' };
    await assert.rejects(() => dataset.searchVector(999, [1, 2]), invalid);
    await assert.rejects(() => dataset.searchVector(id('id'), [1, 2]), invalid);
    await assert.rejects(() => dataset.searchVector(vector, [1, NaN]), invalid);
    await assert.rejects(() => dataset.searchVector(vector, [1]), invalid);
    await assert.rejects(() => dataset.searchVectorBatch(vector, null), invalid);
    await assert.rejects(() => dataset.searchVectorBatch(999, []), invalid);
    await assert.rejects(() => dataset.searchVectorBatch(id('id'), []), invalid);
    await assert.rejects(() => dataset.searchVectorBatch(vector, [[1, Infinity]]), invalid);
    for (const options of [
      { k: 0 }, { k: 1_000_001 }, { k: 1.5 }, { nprobes: 0 }, { nprobes: 1.5 },
      { k: 2, ef: 1 }, { ef: 1_000_001 }, { metric: 'other' }, { fieldIds: [] }, { fieldIds: [id('_distance')] },
    ]) {
      await assert.rejects(() => dataset.searchVector(vector, [1, 2], options), invalid);
      await assert.rejects(() => dataset.searchVectorBatch(vector, [], options), invalid);
    }
    await assert.rejects(() => dataset.searchVectorBatch(vector, [], { fieldIds: [id('query_index')] }), invalid);
    const result = await dataset.searchVector(vector, [1, 2], { k: 1, fieldIds: [id('id')] });
    assert.equal(result.getChild('id').get(0), 1);
  } finally { await rm(directory, { recursive: true, force: true }); }
});
