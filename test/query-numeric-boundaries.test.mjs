import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Int64, Uint64, tableFromArrays, vectorFromArray } from 'apache-arrow';
import { createLanceDataset, LanceQueryEngine } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

test('preserves exact signed and unsigned SQL arithmetic at integer boundaries', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-sql-integers-'));
  try {
    const high = 1n << 63n;
    const max = (1n << 64n) - 1n;
    const dataset = await createLanceDataset(new NodeLanceStorage(join(directory, 'table')), tableFromArrays({
      u: vectorFromArray([0n, 1n, high, max, null], new Uint64()),
      s: vectorFromArray([0n, -1n, high - 1n, -high, null], new Int64()),
    }));
    const engine = new LanceQueryEngine().registerTable('numbers', dataset);
    const rows = async (sql) => Array.from(await engine.query(sql), (row) => row.toJSON());
    assert.deepEqual(await rows('SELECT +u AS u, u + 0 AS same, u % 3 AS remainder FROM numbers ORDER BY u'), [
      { u: 0n, same: 0n, remainder: 0n }, { u: 1n, same: 1n, remainder: 1n },
      { u: high, same: high, remainder: high % 3n }, { u: max, same: max, remainder: max % 3n },
      { u: null, same: null, remainder: null },
    ]);
    assert.deepEqual(await rows('SELECT -u AS negative FROM numbers WHERE u = 9223372036854775808'), [
      { negative: -high },
    ]);
    assert.deepEqual(await rows('SELECT s - 1 AS previous FROM numbers WHERE s = 0'), [{ previous: -1n }]);
    assert.deepEqual(await rows('SELECT 18446744073709551615 AS value FROM numbers LIMIT 1'), [{ value: max }]);
    for (const sql of [
      'SELECT u + 1 AS overflow FROM numbers WHERE u = 18446744073709551615',
      'SELECT -u AS overflow FROM numbers WHERE u = 18446744073709551615',
      'SELECT s - 1 AS overflow FROM numbers WHERE s = -9223372036854775808',
      'SELECT u % 0 AS invalid FROM numbers WHERE u = 1',
      'SELECT 18446744073709551616 AS overflow FROM numbers',
    ]) await assert.rejects(() => rows(sql), { lanceCode: 'INVALID_ARGUMENT' }, sql);
  } finally { await rm(directory, { recursive: true, force: true }); }
});
