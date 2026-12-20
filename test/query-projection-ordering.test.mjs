import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Binary, Float64, Int32, Utf8, tableFromArrays, vectorFromArray } from 'apache-arrow';
import { createLanceDataset, LanceQueryEngine } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

const binary = (...bytes) => Uint8Array.from(bytes);

test('projects wildcards, empty ordered results, and constant expressions', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-query-projection-'));
  try {
    const dataset = await createLanceDataset(new NodeLanceStorage(directory), tableFromArrays({
      id: vectorFromArray([1, 2, 3], new Int32()),
      name: vectorFromArray(["it's", 'other', null], new Utf8()),
    }));
    const engine = new LanceQueryEngine({ batchSize: 2 }).registerTable('docs', dataset);
    const query = (sql) => engine.query(sql);
    const rows = async (sql) => Array.from(await query(sql), (row) => row.toJSON());
    const expected = [{ id: 1, name: "it's" }, { id: 2, name: 'other' }, { id: 3, name: null }];
    assert.deepEqual(await rows('SELECT * FROM docs'), expected);
    assert.deepEqual(await rows('SELECT d.* FROM docs d ORDER BY d.id DESC'), expected.toReversed());
    assert.deepEqual(await rows("SELECT id FROM docs WHERE name = 'it''s'"), [{ id: 1 }]);
    assert.deepEqual(await rows('SELECT 7 AS value FROM docs LIMIT 2'), [{ value: 7n }, { value: 7n }]);
    const empty = await query('SELECT d.* FROM docs d ORDER BY d.id LIMIT 0');
    assert.deepEqual(empty.schema.fields.map((field) => field.name), ['id', 'name']);
    assert.equal(empty.numRows, 0);
    await assert.rejects(() => query('SELECT missing.* FROM docs'), { lanceCode: 'INVALID_ARGUMENT' });
  } finally { await rm(directory, { recursive: true, force: true }); }
});

test('groups and joins binary keys and orders floating special values', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-query-scalars-'));
  try {
    const dataset = await createLanceDataset(new NodeLanceStorage(directory), tableFromArrays({
      id: vectorFromArray([1, 2, 3, 4, 5, 6, 7], new Int32()),
      grp: vectorFromArray([0, 0, 0, 1, 1, 2, 2], new Int32()),
      bytes: vectorFromArray([binary(1), binary(1, 2), binary(2), binary(3), binary(3), binary(), null], new Binary()),
      score: vectorFromArray([NaN, 2, -1, NaN, Infinity, -Infinity, null], new Float64()),
    }));
    const engine = new LanceQueryEngine().registerTable('docs', dataset).registerTable('other', dataset);
    const rows = async (sql) => Array.from(await engine.query(sql), (row) => row.toJSON());
    assert.deepEqual(await rows(`SELECT grp, COUNT(*) AS n FROM docs GROUP BY grp
      HAVING MIN(bytes) < MAX(bytes) ORDER BY grp`), [{ grp: 0, n: 3n }]);
    assert.deepEqual(await rows(`SELECT a.id AS left_id, b.id AS right_id FROM docs a
      INNER JOIN other b ON a.bytes = b.bytes WHERE a.id = 4 ORDER BY b.id`), [
      { left_id: 4, right_id: 4 }, { left_id: 4, right_id: 5 },
    ]);
    assert.deepEqual((await rows('SELECT id FROM docs ORDER BY score ASC NULLS LAST, id')).map((row) => row.id),
      [6, 3, 2, 5, 1, 4, 7]);
  } finally { await rm(directory, { recursive: true, force: true }); }
});
