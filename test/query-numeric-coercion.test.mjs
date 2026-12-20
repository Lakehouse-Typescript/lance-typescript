import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Int32, Int64, Uint32, Uint64, tableFromArrays, vectorFromArray } from 'apache-arrow';
import { createLanceDataset, LanceQueryEngine } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

test('preserves numeric types through nested and grouped SQL expressions', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-sql-coercion-'));
  try {
    const high = 1n << 63n;
    const dataset = await createLanceDataset(new NodeLanceStorage(directory), tableFromArrays({
      id: vectorFromArray([0, 1, 2], new Int32()),
      wide: vectorFromArray([0n, 1n, high], new Uint64()),
      small: vectorFromArray([0, 1, 2], new Uint32()),
      signed: vectorFromArray([0n, -1n, 5n], new Int64()),
    }));
    const engine = new LanceQueryEngine().registerTable('numbers', dataset);
    const check = async (sql, types, expected) => {
      const result = await engine.query(sql);
      assert.deepEqual(result.schema.fields.map((field) => field.type.toString()), types, sql);
      assert.deepEqual(Array.from(result, (row) => row.toJSON()), expected, sql);
    };

    await check(`SELECT +wide + 1 AS a, 1 + +wide AS b, +(+wide) + 1 AS c,
      (wide + 0) + 1 AS d FROM numbers ORDER BY id`,
    Array(4).fill('Uint64'), [0n, 1n, high].map((value) => ({
      a: value + 1n, b: value + 1n, c: value + 1n, d: value + 1n,
    })));
    await check(`SELECT small + 1 AS a, 1 + small AS b, signed + 1 AS c,
      -(+signed) + 2 AS d FROM numbers ORDER BY id`,
    Array(4).fill('Int64'), [
      { a: 1n, b: 1n, c: 1n, d: 2n }, { a: 2n, b: 2n, c: 0n, d: 3n },
      { a: 3n, b: 3n, c: 6n, d: -3n },
    ]);
    await check(`SELECT (+SUM(wide)) + 1 AS a, 1 + (+SUM(wide)) AS b
      FROM numbers WHERE id < 2`, ['Uint64', 'Uint64'], [{ a: 2n, b: 2n }]);
    await check(`SELECT COUNT(*) + 1 AS a, +COUNT(*) + 1 AS b,
      (COUNT(*) + 1) + 1 AS c FROM numbers`,
    ['Uint64', 'Uint64', 'Uint64'], [{ a: 4n, b: 4n, c: 5n }]);
    for (const sql of [
      "SELECT MIN('x') AS value FROM numbers",
      "SELECT SUM('x') AS value FROM numbers",
      'SELECT +TRUE AS value FROM numbers',
    ]) await assert.rejects(() => engine.query(sql), { lanceCode: 'INVALID_ARGUMENT' }, sql);
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});
