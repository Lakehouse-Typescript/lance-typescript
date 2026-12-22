import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import {
  Bool, DateDay, Decimal, Field, Float64, Int32, Schema, Table, TimestampMicrosecond, Utf8,
  makeData, makeVector, vectorFromArray,
} from 'apache-arrow';
import { createLanceDataset, LanceQueryEngine } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

const decimalWords = (value, width) => {
  let bits = BigInt.asUintN(width, value);
  return Uint32Array.from({ length: width / 32 }, () => {
    const word = Number(bits & 0xffff_ffffn);
    bits >>= 32n;
    return word;
  });
};

for (const width of [128, 256]) {
  test(`compares and returns exact grouped Decimal${width} and temporal values`, async () => {
    const directory = await mkdtemp(join(tmpdir(), 'lance-having-types-'));
    try {
      const decimal = new Decimal(2, 10, width);
      const day = new DateDay();
      const stamp = new TimestampMicrosecond('UTC');
      const fields = [
        ['id', new Int32(), false], ['match_id', new Int32(), false], ['amount', decimal, true],
        ['day', day, true], ['stamp', stamp, true], ['label', new Utf8(), true],
        ['fraction', new Float64(), true], ['flag', new Bool(), true],
      ];
      const temporal = (type, data) => makeVector(makeData({
        type, data, length: 4, nullCount: 1, nullBitmap: Uint8Array.of(0b0111),
      }));
      const table = new Table(new Schema(fields.map(([name, type, nullable]) => new Field(name, type, nullable))), {
        id: vectorFromArray([1, 2, 3, 4], new Int32()),
        match_id: vectorFromArray([1, 2, 99, 4], new Int32()),
        amount: vectorFromArray([-125n, 0n, 125n, null].map((value) =>
          value === null ? null : decimalWords(value, width)), decimal),
        day: temporal(day, Int32Array.of(-1, 0, 2, 0)),
        stamp: temporal(stamp, BigInt64Array.of(9007199254740991n, 9007199254740992n, 9007199254740993n, 0n)),
        label: vectorFromArray(['a', 'b', 'c', null], new Utf8()),
        fraction: vectorFromArray([0.5, 1.25, NaN, null], new Float64()),
        flag: vectorFromArray([true, false, true, null], new Bool()),
      });
      const dataset = await createLanceDataset(new NodeLanceStorage(directory), table);
      const engine = new LanceQueryEngine({ batchSize: 2 }).registerTable('samples', dataset);
      const ids = async (condition) => Array.from(await engine.query(`
        SELECT id FROM samples GROUP BY id, amount, day, stamp, label, fraction, flag
        HAVING ${condition} ORDER BY id`), (row) => row.id);
      for (const [condition, expected] of [
        ['amount >= 2.00', []], ['amount >= 1.25', [3]], ['1.25 <= amount', [3]],
        ['amount < -1.20', [1]], ['amount = 0', [2]], ['amount = NULL', []],
        ['day >= 2', [3]], ['2 <= day', [3]], ['day = -1', [1]], ['day < -1', []],
        ['stamp = 9007199254740993', [3]], ["label > 'a'", [2, 3]], ['flag = TRUE', [1, 3]],
        ['fraction > 1', [2, 3]], ['NOT (fraction > 1)', [1]],
        ['amount IS NULL OR (flag = FALSE AND day = 0)', [2, 4]],
      ]) assert.deepEqual(await ids(condition), expected, condition);
      for (const condition of [
        "id > 'a'", "'a' < id", "fraction > 'a'", 'flag = 1', 'label = 2',
        "amount = '1.25'", 'amount = 0.001', 'amount = 1e513', 'day = 1.25',
        'amount = id', 'day = id', "COUNT(*) > 'a'", 'COUNT(*) = TRUE',
      ]) {
        await assert.rejects(() => engine.query(`SELECT COUNT(*) AS n FROM samples WHERE id < 0
          GROUP BY id, amount, day, label, fraction, flag HAVING ${condition}`),
        { lanceCode: 'INVALID_ARGUMENT' }, condition);
      }
      const count = async (having) => Array.from(await engine.query(
        `SELECT COUNT(*) AS n FROM samples HAVING ${having}`), (row) => row.n);
      assert.deepEqual(await count('MIN(amount) = -1.25 AND MAX(amount) = 1.25'), [4n]);
      assert.deepEqual(await count('MIN(day) = -1 AND MIN(day) < MAX(day)'), [4n]);
      assert.deepEqual(await count('MIN(day) < -1'), []);
      assert.deepEqual(await count('COUNT(*) > 2.5'), [4n]);

      const raw = (vector, decimalValues = false) => Array.from({ length: vector.length }, (_, index) => {
        if (!vector.isValid(index)) return null;
        if (!decimalValues) return vector.toArray()[index];
        const words = vector.get(index);
        let bits = 0n;
        for (let word = words.length - 1; word >= 0; word -= 1) bits = (bits << 32n) | BigInt(words[word]);
        return BigInt.asIntN(words.length * 32, bits);
      });
      const grouped = await engine.query('SELECT amount, stamp, COUNT(*) AS n FROM samples GROUP BY amount, stamp ORDER BY amount NULLS LAST');
      assert.deepEqual(raw(grouped.getChild('amount'), true), [-125n, 0n, 125n, null]);
      assert.deepEqual(raw(grouped.getChild('stamp')), [9007199254740991n, 9007199254740992n, 9007199254740993n, null]);
      const extremes = await engine.query('SELECT MIN(amount) AS lo, MAX(amount) AS hi, MIN(stamp) AS first, MAX(stamp) AS last, MIN(day) AS day FROM samples');
      assert.deepEqual(raw(extremes.getChild('lo'), true), [-125n]);
      assert.deepEqual(raw(extremes.getChild('hi'), true), [125n]);
      assert.deepEqual(raw(extremes.getChild('first')), [9007199254740991n]);
      assert.deepEqual(raw(extremes.getChild('last')), [9007199254740993n]);
      assert.equal(extremes.getChild('day').get(0), -86400000);
      const joined = await engine.query(`SELECT l.id, r.amount, r.stamp, r.day FROM samples l
        LEFT JOIN samples r ON l.id = r.match_id ORDER BY l.id`);
      assert.deepEqual(raw(joined.getChild('amount'), true), [-125n, 0n, null, null]);
      assert.deepEqual(raw(joined.getChild('stamp')), [9007199254740991n, 9007199254740992n, null, null]);
      assert.deepEqual(Array.from({ length: 4 }, (_, index) => joined.getChild('day').get(index)), [-86400000, 0, null, null]);
    } finally {
      await rm(directory, { recursive: true, force: true });
    }
  });
}
