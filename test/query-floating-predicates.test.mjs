import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Float32, Float64, Int32, tableFromArrays, vectorFromArray } from 'apache-arrow';
import { createLanceDataset, LanceQueryEngine } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

for (const Float of [Float32, Float64]) {
  test(`evaluates ${Float.name} SQL comparisons with NaN, infinities, and nulls`, async () => {
    const directory = await mkdtemp(join(tmpdir(), 'lance-floating-predicates-'));
    try {
      const dataset = await createLanceDataset(new NodeLanceStorage(directory), tableFromArrays({
        id: vectorFromArray([1, 2, 3, 4, 5, 6, 7, 8], new Int32()),
        a: vectorFromArray([NaN, 1, 2, Infinity, -Infinity, null, -0, 0], new Float()),
        b: vectorFromArray([1, 1, 1, Infinity, 2, null, 0, -0], new Float()),
      }));
      const engine = new LanceQueryEngine({ batchSize: 3 }).registerTable('samples', dataset);
      const ids = async (condition) => Array.from(await engine.query(
        `SELECT id FROM samples WHERE id IN (SELECT x.id FROM samples x WHERE ${condition}) ORDER BY id`,
      ), (row) => row.id);
      const cases = [
        ['x.a = x.b', [2, 4, 7, 8]],
        ['x.a <> x.b', [1, 3, 5]],
        ['x.a > x.b', [1, 3]],
        ['x.a >= x.b', [1, 2, 3, 4, 7, 8]],
        ['x.a < x.b', [5]],
        ['x.a <= x.b', [2, 4, 5, 7, 8]],
        ['NOT (x.a = x.b)', [1, 3, 5]],
        ['x.a = x.b OR x.a IS NULL', [2, 4, 6, 7, 8]],
        ['NOT (x.a = 1) AND (x.a = x.b OR x.a <> x.b)', [1, 3, 4, 5, 7, 8]],
        ['x.a IN (1, 2, NULL) AND x.a >= x.b', [2, 3]],
        ['NOT (x.a IN (1, 2, NULL)) AND x.a < x.b', []],
      ];
      for (const [condition, expected] of cases) {
        assert.deepEqual(await ids(condition), expected, condition);
      }
    } finally {
      await rm(directory, { recursive: true, force: true });
    }
  });
}
