import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Int32, tableFromArrays, vectorFromArray } from 'apache-arrow';
import {
  appendLanceDataset, createLanceBitmapIndex, createLanceDataset, createLanceZoneMapIndex, deleteLanceRows,
} from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

function table(rows) {
  return tableFromArrays(Object.fromEntries(['id', 'a', 'b', 'c'].map((name) =>
    [name, vectorFromArray(rows.map((row) => row[name]), new Int32())])));
}

const leaf = (fieldId, operator, value) => ({
  kind: 'predicate',
  predicate: { fieldId, operator, ...(operator === 'in' ? { values: value } : value === undefined ? {} : { value }) },
});
const and = (...children) => ({ kind: 'and', children });
const or = (...children) => ({ kind: 'or', children });
const not = (child) => ({ kind: 'not', child });

function evaluate(expression, row) {
  if (expression.kind === 'not') {
    const value = evaluate(expression.child, row);
    return value === null ? null : !value;
  }
  if (expression.kind === 'and' || expression.kind === 'or') {
    const values = expression.children.map((child) => evaluate(child, row));
    if (expression.kind === 'and') return values.includes(false) ? false : values.includes(null) ? null : true;
    return values.includes(true) ? true : values.includes(null) ? null : false;
  }
  const { fieldId, operator, value, values } = expression.predicate;
  const actual = row[['id', 'a', 'b', 'c'][fieldId]];
  if (operator === 'isNull') return actual === null;
  if (operator === 'isNotNull') return actual !== null;
  if (actual === null) return null;
  if (operator === 'in') return values.includes(actual) ? true : expression.inListContainsNull ? null : false;
  if (operator === 'eq') return actual === value;
  if (operator === 'lt') return actual < value;
  if (operator === 'gte') return actual >= value;
  throw new Error(`Unexpected operator ${operator}`);
}

test('combines indexed and unindexed predicates across fragments and deletions', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-predicate-scans-'));
  try {
    const storage = new NodeLanceStorage(join(directory, 'table'));
    const rows = Array.from({ length: 18 }, (_, id) => ({
      id, a: id % 5 === 0 ? null : id % 4, b: id % 6 === 0 ? null : id % 3, c: id % 4 === 0 ? null : id,
    }));
    await createLanceDataset(storage, table(rows.slice(0, 10)));
    await appendLanceDataset(storage, table(rows.slice(10)));
    await createLanceZoneMapIndex(storage, 1, { rowsPerZone: 2 });
    await createLanceBitmapIndex(storage, 2);
    const dataset = await deleteLanceRows(storage, [
      { fragmentId: 0n, rowOffsets: [1, 4, 8] }, { fragmentId: 1n, rowOffsets: [0, 5] },
    ]);
    const visible = rows.filter((row) => ![1, 4, 8, 10, 15].includes(row.id));
    const inWithNull = { ...leaf(1, 'in', [1, 3]), inListContainsNull: true };
    const filters = [
      and(leaf(1, 'eq', 2), leaf(2, 'eq', 1)),
      or(leaf(1, 'eq', 2), leaf(2, 'eq', 1)),
      and(or(leaf(1, 'eq', 1), leaf(2, 'isNull')), leaf(3, 'gte', 5)),
      or(leaf(1, 'isNull'), leaf(3, 'lt', 5)),
      and(leaf(1, 'gte', 1), not(leaf(2, 'eq', 2))),
      not(or(inWithNull, leaf(2, 'eq', 0))),
      or(and(leaf(1, 'eq', 0), leaf(2, 'eq', 0)), and(leaf(1, 'eq', 3), leaf(2, 'eq', 2))),
      and(leaf(1, 'eq', 99), leaf(2, 'isNotNull')),
      or(leaf(1, 'isNotNull'), leaf(1, 'isNull')),
    ];
    for (const filter of filters) {
      const expected = visible.flatMap((row, index) => evaluate(filter, row) === true ? [{ id: row.id, index: BigInt(index) }] : []);
      const actual = [];
      for await (const { batch, rowIndices } of dataset.scanBatchesWithRowIndices([0], {
        filter, batchSize: 3, batchSizeBytes: 12,
      })) {
        assert.equal(batch.numRows, rowIndices.length);
        actual.push(...Array.from(batch.getChildAt(0), (id, index) => ({ id, index: rowIndices[index] })));
      }
      assert.deepEqual(actual, expected);
    }
    const scan = async (options) => { for await (const _ of dataset.scanBatches([0], options)) { /* consume */ } };
    await assert.rejects(() => scan({ filter: leaf(99, 'isNull') }), { lanceCode: 'INVALID_ARGUMENT' });
    await assert.rejects(() => scan({ filter: leaf(1, 'eq', 'wrong') }), { lanceCode: 'INVALID_ARGUMENT' });
    await assert.rejects(() => scan({ filter: filters[0], predicate: { fieldId: 1, operator: 'isNull' } }),
      { lanceCode: 'INVALID_ARGUMENT' });
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});

test('reads row lineage with indexed filters after appends and deletions', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-filter-lineage-'));
  try {
    const storage = new NodeLanceStorage(join(directory, 'table'));
    const rows = Array.from({ length: 9 }, (_, id) => ({ id, a: id, b: id, c: id }));
    await createLanceDataset(storage, table(rows.slice(0, 6)), { enableStableRowIds: true });
    await appendLanceDataset(storage, table(rows.slice(6)));
    await createLanceZoneMapIndex(storage, 0, { rowsPerZone: 2 });
    const dataset = await deleteLanceRows(storage, [{ fragmentId: 0n, rowOffsets: [1, 4] }]);
    const actual = [];
    for await (const { batch, rowIndices } of dataset.scanBatchesWithRowIndices([0, -3, -4, -5], {
      filter: leaf(0, 'gte', 2), batchSize: 2,
    })) {
      for (let index = 0; index < batch.numRows; index += 1) {
        actual.push([batch.getChildAt(0).get(index), batch.getChildAt(1).get(index),
          batch.getChildAt(2).get(index), batch.getChildAt(3).get(index), rowIndices[index]]);
      }
    }
    assert.deepEqual(actual, [
      [2, 2n, 1n, 1n, 1n], [3, 3n, 1n, 1n, 2n], [5, 5n, 1n, 1n, 3n],
      [6, 6n, 2n, 2n, 4n], [7, 7n, 2n, 2n, 5n], [8, 8n, 2n, 2n, 6n],
    ]);
  } finally { await rm(directory, { recursive: true, force: true }); }
});

test('preserves visible indices for filtered fragments without deletions', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-filter-no-deletions-'));
  try {
    const storage = new NodeLanceStorage(join(directory, 'table'));
    const rows = Array.from({ length: 11 }, (_, id) => ({ id, a: id % 4, b: id, c: id }));
    await createLanceDataset(storage, table(rows.slice(0, 5)));
    await appendLanceDataset(storage, table(rows.slice(5)));
    const dataset = await createLanceZoneMapIndex(storage, 1, { rowsPerZone: 2 });
    for (const filter of [leaf(1, 'eq', 2), leaf(1, 'eq', 99),
      or(leaf(1, 'eq', 0), leaf(3, 'gte', 8))]) {
      const actual = [];
      for await (const { batch, rowIndices } of dataset.scanBatchesWithRowIndices([0], { filter, batchSize: 2 })) {
        actual.push(...Array.from(batch.getChildAt(0), (id, index) => [id, rowIndices[index]]));
      }
      const expected = rows.filter((row) => evaluate(filter, row) === true).map((row) => [row.id, BigInt(row.id)]);
      assert.deepEqual(actual, expected);
    }
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});
