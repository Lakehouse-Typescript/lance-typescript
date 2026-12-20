import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Int32, Utf8, tableFromArrays, vectorFromArray } from 'apache-arrow';
import { createLanceDataset, LanceQueryEngine } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

test('evaluates outer comparisons and nullable predicates inside correlated queries', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-correlated-values-'));
  try {
    const docs = await createLanceDataset(new NodeLanceStorage(join(directory, 'docs')), tableFromArrays({
      id: vectorFromArray([1, 2, 3, 4, 5, 6], new Int32()),
      a: vectorFromArray([1, 3, null, 1, -1, 2], new Int32()),
      b: vectorFromArray([2, 2, 2, null, 0, 2], new Int32()),
      label: vectorFromArray(['a', 'b', null, 'd', 'e', 'f'], new Utf8()),
    }));
    const events = await createLanceDataset(new NodeLanceStorage(join(directory, 'events')), tableFromArrays({
      doc_id: vectorFromArray([1, 2, 3, 4, 5, 6], new Int32()),
      value: vectorFromArray([1, 2, null, 4, 5, 6], new Int32()),
    }));
    const engine = new LanceQueryEngine({ batchSize: 2 }).registerTable('docs', docs).registerTable('events', events);
    const ids = async (condition) => Array.from(await engine.query(`SELECT d.id FROM docs d
      WHERE EXISTS (SELECT 1 FROM events e WHERE e.doc_id = d.id AND (${condition})) ORDER BY d.id`), (row) => row.id);
    for (const [condition, expected] of [
      ['d.a < d.b', [1, 5]], ['d.a > d.b', [2]], ['d.a = d.b', [6]], ['d.a <> d.b', [1, 2, 5]],
      ['NOT (d.a < d.b)', [2, 6]], ['d.a IS NULL OR d.b IS NULL', [3, 4]],
      ['d.a IN (1, NULL)', [1, 4]], ['d.a NOT IN (1, NULL)', []],
      ['d.a IN (SELECT value FROM events WHERE doc_id <= 3)', [1, 4, 6]],
      ['e.value < d.b', [1]], ['d.b > e.value', [1]],
      ['e.doc_id = e.value', [1, 2, 4, 5, 6]],
    ]) assert.deepEqual(await ids(condition), expected, condition);
    for (const condition of ['d.a = d.label', 'd.a = d.missing', 'd.label = e.value',
      'e.value = d.label', 'e.value = d.missing', 'd.missing = e.value', 'd.missing IS NULL']) {
      await assert.rejects(() => ids(condition), { lanceCode: 'INVALID_ARGUMENT' }, condition);
    }
  } finally { await rm(directory, { recursive: true, force: true }); }
});
