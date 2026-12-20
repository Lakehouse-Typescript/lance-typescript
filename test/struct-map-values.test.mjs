import assert from 'node:assert/strict';
import { test } from 'node:test';
import { writePrimitiveLanceFile } from '../dist/file/primitive-writer.js';
import { LanceFileReader } from '../dist/file/reader.js';

const field = (id, parentId, name, kind, logicalType, nullable = true) =>
  ({ id, parentId, name, kind, logicalType, nullable, metadata: new Map() });
const prefix = [field(0, -1, 'root', 'parent', 'struct'), field(1, 0, 'inner', 'parent', 'struct'),
  field(2, 1, 'map', 'repeated', 'map'), field(3, 2, 'entries', 'parent', 'struct', false),
  field(4, 3, 'key', 'leaf', 'string', false)];

function write(fields, values, minor) {
  return writePrimitiveLanceFile({ version: { major: 2, minor }, schema: { fields, metadata: new Map() },
    columns: [{ fieldId: 0, values }] });
}

async function leafValues(file, fields, id) {
  const reader = await LanceFileReader.open(file, { enableUnstableFileVersion23: true });
  const leaves = fields.filter((item) => item.kind === 'leaf');
  const index = leaves.findIndex((item) => item.id === id);
  const values = [];
  for await (const page of reader.streamPrimitiveColumnLevels(index, leaves[index].logicalType)) {
    values.push(...page.items.filter((item) => item.definitionLevel === 0 && item.value != null)
      .map((item) => item.value));
  }
  return values;
}

for (const minor of [2, 3]) {
  test(`writes maps under nullable Struct ancestors in Lance 2.${minor}`, async () => {
    const cases = [
      [[field(5, 3, 'value', 'leaf', 'int32')], 7, [7]],
      [[field(5, 3, 'value', 'repeated', 'list'), field(6, 5, 'item', 'repeated', 'large_list'),
        field(7, 6, 'item', 'leaf', 'int32')], [[7, null], [], null], [7]],
      [[field(5, 3, 'value', 'parent', 'struct'), field(6, 5, 'nested', 'parent', 'struct'),
        field(7, 6, 'number', 'leaf', 'int32'), field(8, 5, 'label', 'leaf', 'string')],
      { nested: { number: 7 }, label: 'value' }, [7]],
    ];
    for (const [children, value, numbers] of cases) {
      const fields = [...prefix, ...children];
      const values = [null, { inner: null }, { inner: { map: null } }, { inner: { map: [] } },
        { inner: { map: [['a', value], { key: 'b', value: null }] } }];
      const file = write(fields, values, minor);
      assert.deepEqual(await leafValues(file, fields, 4), ['a', 'b']);
      const numericLeaf = children.find((item) => item.logicalType === 'int32');
      assert.deepEqual(await leafValues(file, fields, numericLeaf.id), numbers);
      if (children.some((item) => item.name === 'label')) {
        assert.deepEqual(await leafValues(file, fields, 8), ['value']);
      }
    }
  });

  test(`validates maps under Struct ancestors in Lance 2.${minor}`, () => {
    const fields = [...prefix, field(5, 3, 'value', 'parent', 'struct'),
      field(6, 5, 'nested', 'parent', 'struct', false), field(7, 6, 'number', 'leaf', 'int32', false)];
    for (const value of [42, {}, { inner: 42 }, { inner: {} }, { inner: { map: 42 } },
      { inner: { map: [42] } }, { inner: { map: [['a']] } }, { inner: { map: [[null, null]] } },
      { inner: { map: [['a', 42]] } }, { inner: { map: [['a', {}]] } },
      { inner: { map: [['a', { nested: null }]] } }, { inner: { map: [['a', { nested: {} }]] } },
      { inner: { map: [['a', { nested: { number: null } }]] } }]) {
      assert.throws(() => write(fields, [value], minor), { lanceCode: 'INVALID_ARGUMENT' }, JSON.stringify(value));
    }
  });
}
