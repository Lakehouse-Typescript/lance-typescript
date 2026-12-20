import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import {
  DateDay, DateMillisecond, DurationNanosecond, Field, Int32, Schema, Table, TimeMicrosecond,
  TimestampMicrosecond, makeData, makeVector, vectorFromArray,
} from 'apache-arrow';
import { createLanceDataset, LanceQueryEngine } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

test('orders temporal fields using their stored precision', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-temporal-order-'));
  try {
    const types = [
      ['day', new DateDay(), new Int32Array([3, -1, 0, 2, 4])],
      ['date', new DateMillisecond(), new BigInt64Array([259200000n, -86400000n, 0n, 172800000n, 345600000n])],
      ['stamp', new TimestampMicrosecond('UTC'), new BigInt64Array([
        9007199254740995n, 9007199254740991n, 9007199254740992n, 9007199254740994n, 9007199254740996n,
      ])],
      ['time', new TimeMicrosecond(), new BigInt64Array([3n, 1n, 2n, 4n, 5n])],
      ['duration', new DurationNanosecond(), new BigInt64Array([3n, -1n, 0n, 2n, 4n])],
    ];
    const fields = [new Field('id', new Int32(), false), ...types.map(([name, type]) => new Field(name, type, true))];
    const columns = { id: vectorFromArray([1, 2, 3, 4, 5], new Int32()) };
    for (const [name, type, data] of types) {
      columns[name] = makeVector(makeData({ type, data, length: 5, nullBitmap: Uint8Array.of(0b10111), nullCount: 1 }));
    }
    const dataset = await createLanceDataset(new NodeLanceStorage(directory), new Table(new Schema(fields), columns));
    const engine = new LanceQueryEngine({ batchSize: 2 }).registerTable('events', dataset);
    for (const [name] of types) {
      const ids = async (direction) => Array.from(await engine.query(
        `SELECT id FROM events ORDER BY ${name} ${direction} NULLS LAST`,
      ), (row) => row.id);
      assert.deepEqual(await ids('ASC'), [2, 3, 1, 5, 4], name);
      assert.deepEqual(await ids('DESC'), [5, 1, 3, 2, 4], name);
    }
  } finally { await rm(directory, { recursive: true, force: true }); }
});

test('compares date days in row-aware and scalar SQL filters', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-temporal-filters-'));
  try {
    const day = new DateDay();
    const dates = (values, bitmap) => makeVector(makeData({
      type: day, data: Int32Array.from(values), length: values.length,
      nullBitmap: Uint8Array.of(bitmap), nullCount: values.filter((_, index) => (bitmap & (1 << index)) === 0).length,
    }));
    const fields = [new Field('id', new Int32(), false), new Field('day', day, true), new Field('other', day, true)];
    const dataset = await createLanceDataset(new NodeLanceStorage(directory), new Table(new Schema(fields), {
      id: vectorFromArray([1, 2, 3, 4, 5], new Int32()),
      day: dates([-1, 0, 2, 0, 4], 0b10111),
      other: dates([-1, 1, 1, 3, 4], 0b11111),
    }));
    const engine = new LanceQueryEngine({ batchSize: 2 }).registerTable('days', dataset);
    const ids = async (condition) => Array.from(await engine.query(
      `SELECT id FROM days WHERE id IN (SELECT d.id FROM days d WHERE ${condition}) ORDER BY id`,
    ), (row) => row.id);
    for (const [condition, expected] of [
      ['day >= 2', [3, 5]], ['day = other', [1, 5]], ['day > other AND day >= 2', [3]],
      ['day < other OR day IS NULL', [2, 4]], ['NOT (day = other)', [2, 3]],
    ]) assert.deepEqual(await ids(condition), expected, condition);
    assert.deepEqual(Array.from(await engine.query('SELECT id FROM days WHERE day >= 2 ORDER BY id'),
      (row) => row.id), [3, 5]);
    assert.deepEqual(Array.from(await engine.query('SELECT COUNT(*) AS n FROM days HAVING MIN(day) < MAX(day)'),
      (row) => row.toJSON()), [{ n: 5n }]);
    assert.equal((await engine.query('SELECT COUNT(*) AS n FROM days HAVING MIN(day) = MAX(day)')).numRows, 0);
  } finally { await rm(directory, { recursive: true, force: true }); }
});
