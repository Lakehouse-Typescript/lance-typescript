import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { DateDay, Field, Int32, Schema, Table, TimestampNanosecond, Utf8, makeData, makeVector, vectorFromArray } from 'apache-arrow';
import { createLanceDataset, LanceQueryEngine } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

test('filters temporal literals and orders by aggregate expressions', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-sql-literals-'));
  try {
    const day = new DateDay();
    const stamp = new TimestampNanosecond('UTC');
    const fields = [new Field('id', new Int32(), false), new Field('day', day, true),
      new Field('stamp', stamp, true), new Field('category', new Utf8(), false)];
    const dataset = await createLanceDataset(new NodeLanceStorage(directory), new Table(new Schema(fields), {
      id: vectorFromArray([1, 2, 3, 4, 5], new Int32()),
      day: makeVector(makeData({ type: day, data: Int32Array.of(18262, 18263, 18264, 18265, 0),
        length: 5, nullBitmap: Uint8Array.of(15), nullCount: 1 })),
      stamp: makeVector(makeData({ type: stamp, data: BigInt64Array.of(1577836800000000001n, 1577836800000000002n,
        1577836801000000000n, -1n, 0n), length: 5, nullBitmap: Uint8Array.of(15), nullCount: 1 })),
      category: vectorFromArray(['a', 'b', 'b', 'a', 'b'], new Utf8()),
    }));
    const engine = new LanceQueryEngine({ batchSize: 2 }).registerTable('events', dataset);
    const ids = async (condition) => Array.from(await engine.query(`SELECT id FROM events WHERE ${condition} ORDER BY id`),
      (row) => row.id);
    assert.deepEqual(await ids("day BETWEEN DATE '2020-01-02' AND DATE '2020-01-03'"), [2, 3]);
    assert.deepEqual(await ids("day NOT BETWEEN '2020-01-02' AND '2020-01-03'"), [1, 4]);
    assert.deepEqual(await ids("day > '2020-01-02'"), [3, 4]);
    assert.deepEqual(await ids("stamp = TIMESTAMP '2020-01-01T01:00:00.000000002+01:00'"), [2]);
    assert.deepEqual(await ids("stamp < TIMESTAMP '1970-01-01 00:00:00Z'"), [4]);
    const nested = await engine.query("SELECT id FROM events WHERE id IN (SELECT e.id FROM events e WHERE e.day = DATE '2020-01-01')");
    assert.deepEqual(Array.from(nested, (row) => row.id), [1]);
    const grouped = await engine.query('SELECT category, COUNT(*) AS n FROM events GROUP BY category ORDER BY COUNT(*) DESC, category');
    assert.deepEqual(Array.from(grouped, (row) => row.toJSON()), [{ category: 'b', n: 3n }, { category: 'a', n: 2n }]);
    assert.deepEqual(Array.from(await engine.query('SELECT id FROM events ORDER BY id + 1 DESC LIMIT 2'),
      (row) => row.id), [5, 4]);
    for (const literal of ["DATE '2020-02-30'", "TIMESTAMP '2020-01-01 24:00:00Z'"]) {
      await assert.rejects(() => ids(`day = ${literal}`), { lanceCode: 'INVALID_ARGUMENT' });
    }
  } finally { await rm(directory, { recursive: true, force: true }); }
});
