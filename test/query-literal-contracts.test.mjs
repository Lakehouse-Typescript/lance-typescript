import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Bool, Float64, Int32, Int64, Uint32, Uint64, Utf8, tableFromArrays, vectorFromArray } from 'apache-arrow';
import { createLanceDataset, LanceQueryEngine } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

test('projects SQL literals and validates comparisons against field types', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-sql-literals-'));
  try {
    const dataset = await createLanceDataset(new NodeLanceStorage(directory), tableFromArrays({
      id: vectorFromArray([1, 2, 3], new Int32()),
      unsigned: vectorFromArray([0, 1, 2], new Uint32()),
      big: vectorFromArray([0n, 1n, 2n], new Int64()),
      big_unsigned: vectorFromArray([0n, 1n, 2n], new Uint64()),
      label: vectorFromArray(['A', 'B', null], new Utf8()),
      flag: vectorFromArray([true, false, null], new Bool()),
      fraction: vectorFromArray([0.5, 1.25, 2], new Float64()),
    }));
    const engine = new LanceQueryEngine().registerTable('samples', dataset);
    const rows = async (sql) => Array.from(await engine.query(sql), (row) => row.toJSON());

    assert.deepEqual(await rows(`SELECT 'it''s fine' AS text, TRUE AS yes, FALSE AS no, NULL AS missing
      FROM samples ORDER BY id LIMIT 1`), [{ text: "it's fine", yes: true, no: false, missing: null }]);
    assert.deepEqual(await rows(`SELECT +(+unsigned) AS u, -(-id) AS i, fraction + 0.5 AS f
      FROM samples ORDER BY id`), [
      { u: 0n, i: 1n, f: 1 }, { u: 1n, i: 2n, f: 1.75 }, { u: 2n, i: 3n, f: 2.5 },
    ]);
    for (const [condition, expected] of [
      ['flag = TRUE', [1]], ['flag = FALSE', [2]], ["label = 'A'", [1]],
      ['id = +1', [1]], ['id = NULL', []], ['id <> NULL', []],
    ]) {
      const result = await rows(`SELECT id FROM samples WHERE ${condition} ORDER BY id`);
      assert.deepEqual(result.map((row) => row.id), expected, condition);
    }
    for (const condition of [
      'flag = 1', 'id = TRUE', "id = '1'", 'id = 1.5', 'unsigned = -1',
      'big_unsigned = -1', 'big = 1.5', 'fraction = 1e999', 'label = 2',
      "id = +'1'", 'id = +TRUE',
    ]) {
      await assert.rejects(() => rows(`SELECT id FROM samples WHERE ${condition}`),
        { lanceCode: 'INVALID_ARGUMENT' }, condition);
    }
    await assert.rejects(() => rows("SELECT 'a' + 1 AS value FROM samples"), { lanceCode: 'INVALID_ARGUMENT' });
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});
