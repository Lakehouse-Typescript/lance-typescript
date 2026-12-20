import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Int32, tableFromArrays, vectorFromArray } from 'apache-arrow';
import { appendLanceDataset, createLanceDataset, deleteLanceRows, LanceQueryEngine } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

function rows(ids, low, high, score) {
  const ints = (values) => vectorFromArray(values, new Int32());
  return tableFromArrays({ id: ints(ids), low: ints(low), high: ints(high), score: ints(score) });
}

test('orders and paginates field comparisons across deleted rows and fragments', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-row-aware-order-'));
  try {
    const storage = new NodeLanceStorage(directory);
    await createLanceDataset(storage, rows([1, 2, 3, 4], [1, 2, 4, null], [2, 3, 3, 8], [null, 10, 5, null]));
    await appendLanceDataset(storage, rows([5, 6, 7, 8], [5, 0, 9, 3], [5, 1, null, 4], [10, 10, 20, null]));
    const dataset = await deleteLanceRows(storage, [{ fragmentId: 0n, rowOffsets: [2] }]);
    const engine = new LanceQueryEngine({ batchSize: 2 }).registerTable('docs', dataset);
    const ids = async (sql) => Array.from(await engine.query(sql), (row) => row.id);
    const matches = 'EXISTS (SELECT 1 FROM docs x WHERE x.id = docs.id AND x.low < x.high)';
    const cases = [
      [`WHERE ${matches} ORDER BY score DESC NULLS LAST, id ASC`, [2, 6, 1, 8]],
      [`WHERE ${matches} ORDER BY score DESC NULLS LAST, id ASC LIMIT 2 OFFSET 1`, [6, 1]],
      [`WHERE ${matches} ORDER BY score ASC NULLS FIRST, id DESC`, [8, 1, 6, 2]],
      [`WHERE ${matches} ORDER BY score DESC`, [1, 8, 2, 6]],
      [`WHERE ${matches} ORDER BY score ASC`, [2, 6, 1, 8]],
      [`WHERE ${matches} LIMIT 3 OFFSET 1`, [2, 6, 8]],
      [`WHERE NOT ${matches} OR low IS NULL ORDER BY id`, [4, 5, 7]],
      [`WHERE ${matches} OR low = 5 ORDER BY id`, [1, 2, 5, 6, 8]],
      [`WHERE ${matches} ORDER BY score LIMIT 0`, []],
      [`WHERE ${matches} ORDER BY score LIMIT 2 OFFSET 20`, []],
    ];
    for (const [clause, expected] of cases) {
      assert.deepEqual(await ids(`SELECT id FROM docs ${clause}`), expected, clause);
    }
    assert.deepEqual(Array.from(await engine.query(
      `SELECT id + 10 AS value FROM docs WHERE ${matches} ORDER BY score DESC, id LIMIT 2`,
    ), (row) => row.toJSON()), [{ value: 11n }, { value: 18n }]);
  } finally { await rm(directory, { recursive: true, force: true }); }
});
