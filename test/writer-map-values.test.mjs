import assert from 'node:assert/strict';
import { test } from 'node:test';
import { LanceFileReader } from '../dist/file/reader.js';
import { writePrimitiveLanceFile } from '../dist/file/primitive-writer.js';

const field = (id, logicalType, kind, parentId, name, nullable = true) =>
  ({ id, logicalType, kind, parentId, name, nullable, metadata: new Map() });
const write = (fields, values, minor) => writePrimitiveLanceFile({
  version: { major: 2, minor },
  schema: { fields, metadata: new Map() },
  columns: [{ fieldId: 0, values }],
});
const rootMap = [
  field(0, 'map', 'repeated', -1, 'map'),
  field(1, 'struct', 'parent', 0, 'entries', false),
  field(2, 'string', 'leaf', 1, 'key', false),
  field(3, 'int32', 'leaf', 1, 'value', false),
];
const structuredMap = [
  ...rootMap.slice(0, 3),
  field(3, 'struct', 'parent', 1, 'value'),
  field(4, 'struct', 'parent', 3, 'nested', false),
  field(5, 'int32', 'leaf', 4, 'number', false),
];
const nestedMap = [
  field(0, 'struct', 'parent', -1, 'outer'),
  field(1, 'struct', 'parent', 0, 'inner', false),
  field(2, 'map', 'repeated', 1, 'map', false),
  field(3, 'struct', 'parent', 2, 'entries', false),
  field(4, 'string', 'leaf', 3, 'key', false),
  field(5, 'int32', 'leaf', 3, 'value', false),
];

async function leafValues(file, fields, leafId, minor) {
  const reader = await LanceFileReader.open(file, { enableUnstableFileVersion23: minor === 3 });
  const leaves = fields.filter((item) => item.kind === 'leaf');
  const index = leaves.findIndex((item) => item.id === leafId);
  const values = [];
  let rows = 0n;
  for await (const page of reader.streamPrimitiveColumnLevels(index, leaves[index].logicalType)) {
    rows += page.numRows;
    for (const item of page.items) if (item.definitionLevel === 0 && item.value !== undefined && item.value !== null) values.push(item.value);
  }
  return { rows, values };
}

for (const minor of [2, 3]) {
  test(`validates Map entries and values in Lance 2.${minor}`, async () => {
    const file = write(rootMap, [null, [], [['a', 1], { key: 'b', value: 2 }]], minor);
    assert.deepEqual(await leafValues(file, rootMap, 2, minor), { rows: 3n, values: ['a', 'b'] });
    assert.deepEqual(await leafValues(file, rootMap, 3, minor), { rows: 3n, values: [1, 2] });
    for (const value of [
      42, [42], [['a']], [{ key: 'a' }], [[null, 1]], [[{}, 1]], [['a', {}]], [['a', null]],
    ]) {
      assert.throws(() => write(rootMap, [value], minor), { lanceCode: 'INVALID_ARGUMENT' }, JSON.stringify(value));
    }
    assert.throws(() => write([{ ...rootMap[0], nullable: false }, ...rootMap.slice(1)], [null], minor),
      { lanceCode: 'INVALID_ARGUMENT' });
  });

  test(`validates nested Map Struct values in Lance 2.${minor}`, async () => {
    const file = write(structuredMap, [null, [], [['a', null], ['b', { nested: { number: 4 } }]]], minor);
    assert.deepEqual(await leafValues(file, structuredMap, 5, minor), { rows: 3n, values: [4] });
    for (const value of [
      1, {}, { nested: null }, { nested: 1 }, { nested: {} }, { nested: { number: {} } },
      { nested: { number: null } },
    ]) {
      assert.throws(() => write(structuredMap, [[['a', value]]], minor),
        { lanceCode: 'INVALID_ARGUMENT' }, JSON.stringify(value));
    }
  });

  test(`validates Maps inside Structs in Lance 2.${minor}`, async () => {
    const file = write(nestedMap, [null, { inner: { map: [] } },
      { inner: { map: [['a', 1], { key: 'b', value: 2 }] } }], minor);
    assert.deepEqual(await leafValues(file, nestedMap, 5, minor), { rows: 3n, values: [1, 2] });
    for (const value of [
      1, {}, { inner: null }, { inner: 1 }, { inner: {} }, { inner: { map: null } },
      { inner: { map: 1 } }, { inner: { map: [1] } }, { inner: { map: [['a']] } },
      { inner: { map: [{ key: 'a' }] } }, { inner: { map: [[null, 1]] } },
      { inner: { map: [['a', {}]] } }, { inner: { map: [['a', null]] } },
    ]) {
      assert.throws(() => write(nestedMap, [value], minor),
        { lanceCode: 'INVALID_ARGUMENT' }, JSON.stringify(value));
    }
  });
}
