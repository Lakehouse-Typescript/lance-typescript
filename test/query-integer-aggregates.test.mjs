import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { tableFromArrays, vectorFromArray } from 'arrow-typescript';
import { createLanceDataset, LanceQueryEngine } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

async function dataset(t, columns) {
  const dir = await mkdtemp(join(tmpdir(), 'lance-integer-aggregates-'));
  t.after(() => rm(dir, { recursive: true, force: true }));
  return createLanceDataset(new NodeLanceStorage(dir), tableFromArrays(columns));
}

test('integer averages retain small balances across permutations, batches, and joins', async (t) => {
  const high = 1n << 62n;
  const entries = await dataset(t, {
    grp: vectorFromArray([1, 1, 1, 2, 2, 2, 3, 3, 3, 3, 3], 'int32'),
    amount: vectorFromArray([high, 1n, -high, high, -high, 1n, high, 1n, 1n, -high, null], 'int64'),
  });
  const groups = await dataset(t, { id: vectorFromArray([1, 2, 3, 4], 'int32') });
  for (const batchSize of [1, 2, 32]) {
    const engine = new LanceQueryEngine({ batchSize }).registerTable('entries', entries).registerTable('groups', groups);
    const result = await engine.query(`SELECT grp, SUM(amount) AS total, AVG(amount + 0) AS mean,
      AVG(DISTINCT amount) AS unique_mean FROM entries GROUP BY grp
      HAVING AVG(amount) > 0 ORDER BY AVG(amount) DESC, grp`);
    assert.deepEqual(Array.from(result), [
      { grp: 3, total: 2n, mean: 0.5, unique_mean: 1 / 3 },
      { grp: 1, total: 1n, mean: 1 / 3, unique_mean: 1 / 3 },
      { grp: 2, total: 1n, mean: 1 / 3, unique_mean: 1 / 3 },
    ]);
    const joined = await engine.query(`SELECT g.id, COUNT(e.amount) AS n, AVG(-e.amount) AS mean
      FROM groups g LEFT JOIN entries e ON g.id = e.grp GROUP BY g.id ORDER BY g.id`);
    assert.deepEqual(Array.from(joined), [
      { id: 1, n: 3n, mean: -1 / 3 }, { id: 2, n: 3n, mean: -1 / 3 },
      { id: 3, n: 4n, mean: -0.5 }, { id: 4, n: 0n, mean: null },
    ]);
  }
});

test('rounds the exact integer average once to the nearest Float64, with ties to even', async (t) => {
  const b = 1n << 53n;
  const a = 1n << 52n;
  const max = (1n << 64n) - 1n;
  const entries = await dataset(t, {
    grp: vectorFromArray([1, 1, 2, 2, 2, 3, 3, 4, 4, 4, 5, 5], 'int32'),
    amount: vectorFromArray([
      b + 1n, b + 2n,  // Mean b + 1.5 rounds up, even though the first input rounds down.
      b, b + 1n, b + 2n,  // Mean b + 1 rounds down, rounding the total first would round up.
      b + 2n, b + 4n,  // Mean b + 3 rounds up.
      a, a, a + 5n,  // Mean a + 5/3 rounds up, rounding the total first would round down.
      max, max,
    ], 'uint64'),
  });
  const engine = new LanceQueryEngine().registerTable('entries', entries);
  const result = await engine.query(`SELECT AVG(amount) AS mean, AVG(amount + 0) AS expression_mean
    FROM entries GROUP BY grp ORDER BY grp`);
  const expected = [b + 2n, b, b + 4n, a + 2n, 1n << 64n].map(Number);
  assert.deepEqual(result.schema.fields.map((field) => field.type), ['float64', 'float64']);
  for (const name of ['mean', 'expression_mean']) assert.deepEqual([...result.getChild(name)], expected);
});

test('checks integer SUM bounds after cancellation and preserves overflow errors for final results', async (t) => {
  const max = (1n << 63n) - 1n;
  const min = -max - 1n;
  const entries = await dataset(t, {
    id: vectorFromArray([1, 2, 3], 'int32'),
    positive: vectorFromArray([max, 1n, -1n], 'int64'),
    negative: vectorFromArray([min, -1n, 1n], 'int64'),
    unsigned: vectorFromArray([(1n << 64n) - 1n, 1n, null], 'uint64'),
    weight: vectorFromArray([1.25, 2.75, null], 'float64'),
  });
  const engine = new LanceQueryEngine({ batchSize: 1 }).registerTable('entries', entries);
  const result = await engine.query(`SELECT SUM(positive + 0) AS hi, SUM(negative) AS lo,
    SUM(weight) AS total, AVG(weight) AS mean FROM entries`);
  assert.deepEqual(Array.from(result), [{ hi: max, lo: min, total: 4, mean: 2 }]);
  for (const column of ['positive', 'negative', 'unsigned']) {
    await assert.rejects(() => engine.query(`SELECT SUM(${column}) FROM entries WHERE id <= 2`),
      { lanceCode: 'INVALID_ARGUMENT', message: /exceeds the U?Int64 range/ });
  }
  const empty = await engine.query('SELECT SUM(positive) AS total, AVG(unsigned) AS mean FROM entries WHERE id = 0');
  assert.deepEqual(Array.from(empty), [{ total: null, mean: null }]);
});
