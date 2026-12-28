import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { fixedSizeList, tableFromArrays, vectorFromArray } from 'arrow-typescript';
import {
  createLanceDataset, createLanceFtsIndex, createLanceIvfFlatIndex, deleteLanceRows,
} from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';
import { fuseLanceRanks } from '../dist/table/hybrid-search.js';

test('different rank pairs with equal relevance break ties by physical address at the cutoff', () => {
  const text = [2n, 1n, 0n].map((rowAddress, i) => ({ rowAddress, rowIndex: rowAddress, score: 3 - i }));
  const indices = [3n, 4n, 5n, 0n, 6n, 7n, 8n, 9n, 10n, 11n, 12n, 1n];
  const vectors = indices.map((rowAddress, distance) => ({ rowAddress, distance }));
  // Address 0 scores 1/3 + 1/4. Address 1 scores 1/2 + 1/12. Both equal 7/12.
  const hits = fuseLanceRanks(text, vectors, indices, 4, 0);
  assert.deepEqual(hits.map(hit => hit.rowAddress), [2n, 3n, 0n, 1n]);
  assert.deepEqual(hits.slice(2).map(hit => hit.relevance), [7 / 12, 7 / 12]);
  assert.equal(fuseLanceRanks(text, vectors, indices, 3, 0).at(-1).rowAddress, 0n);
});

test('an item ranked second by both searches wins over each individual leader', async t => {
  const root = await mkdtemp(join(tmpdir(), 'lance-hybrid-relevance-'));
  t.after(() => rm(root, { recursive: true, force: true }));
  const storage = new NodeLanceStorage(root);
  const rows = tableFromArrays({
    id: Int32Array.of(1, 2, 3, 4),
    title: ['apple', 'fresh apple from the orchard', 'fruit', 'apple'],
    embedding: vectorFromArray([[50, 1], [1, 1], [0, 1], [0, 1]], fixedSizeList('float32', 2, false)),
    tenant: Int32Array.of(7, 7, 7, 8),
  });
  const original = await createLanceDataset(storage, rows);
  const fields = new Map(original.schema.map(field => [field.name, field.id]));
  const text = { fieldId: fields.get('title'), query: { match: { terms: 'apple' } } };
  const vector = { fieldId: fields.get('embedding'), query: [0, 1] };
  const options = {
    fieldIds: [fields.get('id')], k: 2,
    predicate: { fieldId: fields.get('tenant'), operator: 'eq', value: 7 },
  };
  const search = dataset => dataset.searchHybrid({ text, vector }, { ...options, k: 1, candidateLimit: 2 });
  await createLanceIvfFlatIndex(storage, vector.fieldId, { numPartitions: 1, maxIterations: 2 });
  const indexed = await createLanceFtsIndex(storage, text.fieldId);
  for (const dataset of [original, indexed]) {
    const keywords = await dataset.searchFts(text.fieldId, text.query, options);
    const nearest = await dataset.searchVector(vector.fieldId, vector.query, options);
    assert.deepEqual([...keywords.getChild('id')], [1, 2]);
    assert.deepEqual([...nearest.getChild('id')], [3, 2]);
    const result = await search(dataset);
    assert.equal(result.numRows, 1);
    assert.equal(result.get(0).id, 2);
    assert.equal(result.get(0)._relevance_score, 2 / 62);
    assert.equal(result.get(0)._score, keywords.get(1)._score);
    assert.equal(result.get(0)._distance, nearest.get(1)._distance);
  }

  // Both retrievers must see the same snapshot when the winner is deleted.
  const current = await deleteLanceRows(storage, [{ fragmentId: 0n, rowOffsets: [1] }]);
  assert.equal((await search(current)).get(0).id, 1);
  assert.equal((await search(indexed)).get(0).id, 2);
});
