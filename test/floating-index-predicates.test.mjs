import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Float64, Int32, tableFromArrays, vectorFromArray } from 'apache-arrow';
import {
  appendLanceDataset, createLanceBitmapIndex, createLanceBloomFilterIndex, createLanceBTreeIndex,
  createLanceDataset, createLanceZoneMapIndex, deleteLanceRows,
} from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

const values = [NaN, -Infinity, -1, -0, 0, 1, Infinity, null, 0, NaN];
const table = (ids) => tableFromArrays({
  id: vectorFromArray(ids, new Int32()),
  value: vectorFromArray(ids.map((id) => values[id]), new Float64()),
});

function matches(value, predicate) {
  if (predicate.operator === 'isNull') return value === null;
  if (predicate.operator === 'isNotNull') return value !== null;
  if (value === null) return false;
  const compare = (left, right) => Number.isNaN(left) ? (Number.isNaN(right) ? 0 : 1)
    : Number.isNaN(right) ? -1 : left === right ? 0 : left < right ? -1 : 1;
  if (predicate.operator === 'in') return predicate.values.some((candidate) => compare(value, candidate) === 0);
  const order = compare(value, predicate.value);
  if (predicate.operator === 'eq') return order === 0;
  if (predicate.operator === 'lt') return order < 0;
  if (predicate.operator === 'lte') return order <= 0;
  if (predicate.operator === 'gt') return order > 0;
  return order >= 0;
}

for (const [name, createIndex, options] of [
  ['BTree', createLanceBTreeIndex, {}],
  ['Bitmap', createLanceBitmapIndex, {}],
  ['Bloom', createLanceBloomFilterIndex, { numberOfItems: 10, probability: 0.01 }],
  ['Zone Map', createLanceZoneMapIndex, { rowsPerZone: 2 }],
]) {
  test(`${name} predicates agree with numeric comparisons for special floats`, async () => {
    const directory = await mkdtemp(join(tmpdir(), 'lance-floating-index-'));
    try {
      const storage = new NodeLanceStorage(directory);
      await createLanceDataset(storage, table([0, 1, 2, 3, 4, 5, 6, 7]));
      await createIndex(storage, 1, options);
      await appendLanceDataset(storage, table([8, 9]));
      const dataset = await deleteLanceRows(storage, [{ fragmentId: 0n, rowOffsets: [2] }]);
      const visible = [0, 1, 3, 4, 5, 6, 7, 8, 9];
      const predicates = [
        { operator: 'isNull' }, { operator: 'isNotNull' },
        ...['eq', 'lt', 'lte', 'gt', 'gte'].flatMap((operator) =>
          [-0, 0, 1, Infinity, NaN].map((value) => ({ operator, value }))),
        { operator: 'in', values: [NaN, -0, Infinity] },
      ];
      for (const predicate of predicates) {
        const actual = [];
        for await (const batch of dataset.scanBatches([0], { predicate: { fieldId: 1, ...predicate } })) {
          actual.push(...batch.getChildAt(0));
        }
        assert.deepEqual(actual, visible.filter((id) => matches(values[id], predicate)),
          `${predicate.operator} ${String(predicate.value ?? predicate.values)}`);
      }
    } finally {
      await rm(directory, { recursive: true, force: true });
    }
  });
}
