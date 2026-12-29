import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { tableFromArrays, timestamp, vectorFromArray, vectorFromBuffers } from 'arrow-typescript';
import { createLanceBTreeIndex, createLanceDataset, LanceQueryEngine } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

async function events(t, unit, values = [-1n, 0n, 1n]) {
  const directory = await mkdtemp(join(tmpdir(), 'lance-timestamp-precision-'));
  t.after(() => rm(directory, { recursive: true, force: true }));
  const storage = new NodeLanceStorage(directory);
  const dataset = await createLanceDataset(storage, tableFromArrays({
    id: vectorFromArray([1, 2, 3, 4], 'int32'),
    stamp: vectorFromBuffers(timestamp(unit, 'UTC'), {
      data: BigInt64Array.of(...values, 0n), length: 4, nullBitmap: Uint8Array.of(7), nullCount: 1,
    }),
  }));
  const engine = new LanceQueryEngine({ batchSize: 2 }).registerTable('events', dataset);
  const ids = async (clause) => Array.from(await engine.query(
    `SELECT id FROM events ${clause} ORDER BY id`), (row) => row.id);
  return { storage, engine, ids };
}

const halfway = "TIMESTAMP '1970-01-01 00:00:00.000500Z'";
const before = "'1969-12-31T23:59:59.999500Z'";
const exact = "'1970-01-01 00:00:00.001000000'";

for (const unit of ['s', 'ms', 'us']) {
  test(`compares sub-${unit} literals on both sides of the epoch`, async (t) => {
    const { ids } = await events(t, unit);
    const afterEpoch = "TIMESTAMP '1970-01-01 01:30:00.000000001+01:30'";
    const beforeEpoch = "'1969-12-31T21:59:59.999999999-02:00'";
    for (const [op, afterIds, beforeIds] of [
      ['=', [], []], ['<>', [1, 2, 3], [1, 2, 3]],
      ['<', [1, 2], [1]], ['<=', [1, 2], [1]], ['>', [3], [2, 3]], ['>=', [3], [2, 3]],
    ]) {
      assert.deepEqual(await ids(`WHERE stamp ${op} ${afterEpoch}`), afterIds, op);
      assert.deepEqual(await ids(`WHERE stamp ${op} ${beforeEpoch}`), beforeIds, op);
    }
    assert.deepEqual(await ids("WHERE stamp = TIMESTAMP '1970-01-01 00:00:00.000000000Z'"), [2]);
  });
}

test('preserves nulls and exact membership in indexed and row-aware timestamp filters', async (t) => {
  const { storage, engine, ids } = await events(t, 'ms');
  const indexed = await createLanceBTreeIndex(storage, 1);
  engine.registerTable('indexed', indexed);
  for (const [condition, expected] of [
    [`stamp = ${halfway}`, []],
    [`stamp != ${halfway}`, [1, 2, 3]],
    [`stamp < ${halfway}`, [1, 2]],
    [`stamp >= ${halfway}`, [3]],
    [`stamp BETWEEN ${before} AND ${halfway}`, [2]],
    [`stamp NOT BETWEEN ${before} AND ${halfway}`, [1, 3]],
    [`stamp IN (${before}, ${halfway}, ${exact})`, [3]],
    [`stamp NOT IN (${before}, ${halfway})`, [1, 2, 3]],
    [`stamp IN (${halfway}, NULL, ${exact})`, [3]],
    [`stamp NOT IN (${halfway}, NULL)`, []],
    [`NOT (stamp = ${halfway} OR stamp = ${exact})`, [1, 2]],
    [`stamp IS NULL OR stamp IN (${halfway})`, [4]],
  ]) {
    assert.deepEqual(await ids(`WHERE id IN (SELECT id FROM indexed WHERE ${condition})`), expected, condition);
    assert.deepEqual(await ids(`WHERE EXISTS (SELECT 1 FROM indexed x WHERE x.id = events.id)
      AND (${condition})`), expected, condition);
  }
  assert.deepEqual(Array.from(await engine.query(`SELECT e.id FROM events e JOIN indexed i ON e.id = i.id
    WHERE i.stamp < ${halfway} ORDER BY e.id`), (row) => row.id), [1, 2]);
});

test('compares timestamp group keys and aggregates with the literal on either side', async (t) => {
  const { ids } = await events(t, 'ms');
  for (const [condition, expected] of [
    [`stamp = ${halfway}`, []],
    [`MAX(stamp) < ${halfway}`, [1, 2]],
    [`${halfway} > MAX(stamp)`, [1, 2]],
    [`${before} <= MIN(stamp)`, [2, 3]],
    [`NOT (MIN(stamp) = ${before})`, [1, 2, 3]],
    [`${exact} = MAX(stamp)`, [3]],
    [`MAX(stamp) >= ${halfway} OR MIN(stamp) IS NULL`, [3, 4]],
  ]) assert.deepEqual(await ids(`GROUP BY id, stamp HAVING ${condition}`), expected, condition);
});

test('preserves exact microseconds above the safe integer range and every nanosecond', async (t) => {
  const high = 9007199254740992n;
  const us = await events(t, 'us', [high - 1n, high, high + 1n]);
  const ns = await events(t, 'ns');
  assert.deepEqual(await us.ids("WHERE stamp < TIMESTAMP '2255-06-05T23:47:34.740992001Z'"), [1, 2]);
  assert.deepEqual(await us.ids("WHERE stamp = TIMESTAMP '2255-06-05T23:47:34.740992000Z'"), [2]);
  assert.deepEqual(await ns.ids("WHERE stamp = TIMESTAMP '1969-12-31T23:59:59.999999999Z'"), [1]);
  assert.deepEqual(await ns.ids("WHERE stamp = TIMESTAMP '1970-01-01T00:00:00.000000001Z'"), [3]);
  for (const literal of ["'1970-01-01T00:00:00.0000000001Z'", "'2300-01-01'", "'1970-01-01 00:00:00+24:00'"]) {
    await assert.rejects(ns.ids(`WHERE stamp = ${literal}`), { lanceCode: 'INVALID_ARGUMENT' });
  }
});
