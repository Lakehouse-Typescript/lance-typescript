import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import * as arrow from 'arrow-typescript';
import { createLanceDataset, LanceQueryEngine } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';


async function engineFor(directory, precision, scale, width, groups, amounts) {
  const decimal = arrow.decimal(precision, scale, width);
  const table = arrow.tableFromArrays({
    grp: arrow.vectorFromArray(groups, 'utf8'),
    amount: arrow.vectorFromArray(amounts, decimal),
  }, arrow.schema([arrow.field('grp', 'utf8', false), arrow.field('amount', decimal, true)]));
  const dataset = await createLanceDataset(new NodeLanceStorage(directory), table);
  return new LanceQueryEngine({ batchSize: 2 }).registerTable('amounts', dataset);
}

test('sums and averages decimals exactly with widened types and signed rounding', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-decimal-aggregates-'));
  try {
    for (const width of [128, 256]) {
      const engine = await engineFor(join(directory, String(width)), 5, 2, width,
        ['a', 'a', 'a', 'b', 'b', 'b', 'c'], [-500n, 0n, 0n, 500n, 0n, 0n, null]);
      const result = await engine.query(`SELECT grp, SUM(amount) AS total, AVG(amount) AS mean,
        AVG(DISTINCT amount) AS distinct_mean FROM amounts GROUP BY grp ORDER BY AVG(amount) DESC NULLS LAST`);
      assert.deepEqual(Array.from(result.getChild('grp')), ['b', 'a', 'c']);
      assert.deepEqual(Array.from(result.getChild('total')), [500n, -500n, null]);
      assert.deepEqual(Array.from(result.getChild('mean')), [1666667n, -1666667n, null]);
      assert.deepEqual(Array.from(result.getChild('distinct_mean')), [2500000n, -2500000n, null]);
      assert.equal(result.schema.fields[1].type.precision, 15);
      assert.equal(result.schema.fields[1].type.scale, 2);
      assert.equal(result.schema.fields[2].type.precision, 9);
      assert.equal(result.schema.fields[2].type.scale, 6);
      const filtered = await engine.query(`SELECT grp FROM amounts GROUP BY grp HAVING AVG(amount) > 1.666666`);
      assert.deepEqual(Array.from(filtered.getChild('grp')), ['b']);
      const empty = await engine.query('SELECT SUM(amount) AS total, AVG(amount) AS mean FROM amounts WHERE grp = \'missing\'');
      assert.deepEqual(Array.from(empty.getChild('total')), [null]);
      assert.deepEqual(Array.from(empty.getChild('mean')), [null]);
      await assert.rejects(() => engine.query('SELECT SUM(amount) + 1 FROM amounts'), { lanceCode: 'INVALID_ARGUMENT' });
    }
  } finally { await rm(directory, { recursive: true, force: true }); }
});

test('widens decimal averages and rejects sums beyond result precision', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-decimal-limits-'));
  try {
    const max = 10n ** 38n - 1n;
    const engine = await engineFor(directory, 38, 0, 128, ['a', 'a'], [max, max]);
    const average = await engine.query('SELECT AVG(amount) AS mean FROM amounts');
    assert.equal(average.schema.fields[0].type.bitWidth, 256);
    assert.equal(average.schema.fields[0].type.precision, 42);
    assert.deepEqual(Array.from(average.getChild('mean')), [max * 10000n]);
    await assert.rejects(() => engine.query('SELECT SUM(amount) FROM amounts'), { lanceCode: 'INVALID_ARGUMENT' });
  } finally { await rm(directory, { recursive: true, force: true }); }
});
