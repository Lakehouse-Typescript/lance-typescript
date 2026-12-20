import assert from 'node:assert/strict';
import { test } from 'node:test';
import { decodeListPage } from '../dist/table/dataset.js';

const list = { id: 0, parentId: -1, name: 'items', kind: 'repeated', logicalType: 'list', nullable: true };
const leaf = { id: 1, parentId: 0, name: 'value', kind: 'leaf', logicalType: 'int32', nullable: false };
const item = (repetitionLevel, definitionLevel, value) => ({ repetitionLevel, definitionLevel, value });
const page = { numRows: 4n, layers: [1, 6], items: [
  item(1, 0, 1), item(0, 0, 2), item(1, 1), item(1, 2), item(1, 0, 3),
] };

test('reconstructs dense Lists with null and empty rows', () => {
  assert.deepEqual(decodeListPage(page, [list], leaf), [[1, 2], null, [], [3]]);
  assert.deepEqual(decodeListPage({ numRows: 0n, layers: [1, 2], items: [] }, [list], leaf), []);
  assert.deepEqual(decodeListPage({ numRows: 2n, layers: [3, 5], items: [
    item(1, 0, 1), item(0, 1, null), item(1, 2),
  ] }, [list], { ...leaf, nullable: true }), [[1, null], []]);
});

test('rejects inconsistent dense List layers, levels, markers and row counts', () => {
  const withItems = (...items) => ({ ...page, items });
  const corrupt = [
    [{ ...page, layers: [2, 6] }, /child nullability/],
    [{ ...page, layers: [1, 1] }, /unknown structural layer/],
    [withItems(item(-1, 0, 1)), /invalid repetition level/],
    [withItems(item(2, 0, 1)), /invalid repetition level/],
    [withItems(item(1, -1, 1)), /invalid definition level/],
    [withItems(item(1, 3, 1)), /invalid definition level/],
    [withItems(item(1, 1, 1)), /does not identify a value or container marker/],
    [withItems(item(1, 0)), /does not identify a value or container marker/],
    [withItems(item(0, 0, 1)), /continuation has no parent row/],
    [withItems(item(1, 1), item(0, 0, 1)), /continuation has no parent row/],
    [{ ...page, numRows: 5n }, /count does not match/],
  ];
  for (const [input, message] of corrupt) {
    assert.throws(() => decodeListPage(input, [list], leaf), { lanceCode: 'CORRUPT_FILE', message });
  }
  assert.throws(() => decodeListPage(page, [list], leaf, { mapEntriesStruct: true }),
    { lanceCode: 'UNSUPPORTED_FEATURE' });
  assert.throws(() => decodeListPage({ ...page, layers: [1] }, [list], leaf),
    { lanceCode: 'UNSUPPORTED_FEATURE' });
  assert.throws(() => decodeListPage(page, [], leaf), { lanceCode: 'UNSUPPORTED_FEATURE' });
  assert.throws(() => decodeListPage(page, [{ ...list, nullable: false }], leaf),
    { lanceCode: 'CORRUPT_FILE', message: /Null list value/ });
  assert.throws(() => decodeListPage({ numRows: 1n, layers: [3, 6], items: [item(1, 1, null)] }, [list], leaf),
    { lanceCode: 'CORRUPT_FILE', message: /null for a non-nullable leaf/ });
});

test('reconstructs and validates nested dense Lists', () => {
  const inner = { ...list, id: 1, parentId: 0 };
  const child = { ...leaf, id: 2, parentId: 1 };
  const nested = { numRows: 3n, layers: [1, 6, 6], items: [
    item(2, 0, 1), item(1, 0, 2), item(0, 0, 3), item(1, 1), item(1, 2), item(2, 3), item(2, 4),
  ] };
  assert.deepEqual(decodeListPage(nested, [list, inner], child), [[[1], [2, 3], null, []], null, []]);
  for (const [items, message] of [
    [[item(2, 0, 1), item(0, 1)], /marker does not begin a list value/],
    [[item(2, 4), item(1, 1)], /marker has no parent list/],
    [[item(2, 2), item(0, 0, 1)], /no existing nested list/],
  ]) {
    assert.throws(() => decodeListPage({ ...nested, items }, [list, inner], child),
      { lanceCode: 'CORRUPT_FILE', message });
  }
});

test('preserves dense List rows inside nullable outer Structs', () => {
  const outer = { id: 2, parentId: -1, name: 'outer', kind: 'parent', logicalType: 'struct', nullable: true };
  const nested = { numRows: 3n, layers: [1, 6, 3], items: [item(1, 0, 1), item(1, 3), item(1, 2)] };
  assert.deepEqual(decodeListPage(nested, [list], leaf, { outerStructFields: [outer] }), [[1], null, []]);
  assert.throws(() => decodeListPage({ ...nested, items: [item(1, 0, 1), item(0, 3)] }, [list], leaf,
    { outerStructFields: [outer] }), { lanceCode: 'CORRUPT_FILE', message: /Null outer Struct row/ });
  assert.throws(() => decodeListPage(nested, [list], leaf, { outerStructFields: [{ ...outer, kind: 'leaf' }] }),
    { lanceCode: 'CORRUPT_FILE', message: /Outer Struct nullability/ });
});

test('reconstructs nullable Structs inside dense Lists', () => {
  const outer = { id: 1, parentId: 0, name: 'item', kind: 'parent', logicalType: 'struct', nullable: true };
  const inner = { id: 2, parentId: 1, name: 'inner', kind: 'parent', logicalType: 'struct', nullable: true };
  const child = { ...leaf, id: 3, parentId: 2, nullable: true };
  const structured = { numRows: 3n, layers: [3, 3, 3, 6], items: [
    item(1, 0, 7), item(0, 1, null), item(0, 2), item(0, 3), item(1, 4), item(1, 5),
  ] };
  const options = { structFields: [inner, outer] };
  assert.deepEqual(decodeListPage(structured, [list], child, options), [
    [{ inner: { value: 7 } }, { inner: { value: null } }, { inner: null }, null], null, [],
  ]);
  for (const [fields, field, message] of [
    [[{ ...inner, nullable: false }, outer], child, /non-nullable field/],
    [[inner, { ...outer, nullable: false }], child, /non-nullable field/],
    [[inner, outer], { ...child, nullable: false }, /non-nullable leaf/],
  ]) {
    assert.throws(() => decodeListPage(structured, [list], field, { structFields: fields }),
      { lanceCode: 'CORRUPT_FILE', message });
  }
  assert.throws(() => decodeListPage({ ...structured, layers: [3, 2, 3, 6] }, [list], child, options),
    { lanceCode: 'CORRUPT_FILE', message: /List Struct field nullability/ });
  assert.throws(() => decodeListPage({ ...structured, items: [item(1, 0)] }, [list], child, options),
    { lanceCode: 'CORRUPT_FILE' });
});

test('validates the entry Struct layer of dense Maps', () => {
  const map = { ...list, logicalType: 'map' };
  const input = { numRows: 2n, layers: [1, 1, 6], items: [item(1, 0, 10), item(1, 1)] };
  assert.deepEqual(decodeListPage(input, [map], leaf, { mapEntriesStruct: true }), [[10], null]);
  assert.throws(() => decodeListPage({ ...input, layers: [1, 3, 6] }, [map], leaf, { mapEntriesStruct: true }),
    { lanceCode: 'CORRUPT_FILE', message: /Map entry Struct/ });
});
