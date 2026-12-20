import assert from 'node:assert/strict';
import { test } from 'node:test';
import { writePrimitiveLanceFile } from '../dist/file/primitive-writer.js';

const field = (id, parentId, name, kind, logicalType, nullable) =>
  ({ id, parentId, name, kind, logicalType, nullable, metadata: new Map() });
const fields = [
  field(0, -1, 'root', 'repeated', 'list', true),
  field(1, 0, 'item', 'parent', 'struct', true),
  field(2, 1, 'inner', 'parent', 'struct', false),
  field(3, 2, 'value', 'leaf', 'int32', false),
];

function write(values, minor) {
  return writePrimitiveLanceFile({ version: { major: 2, minor }, schema: { fields, metadata: new Map() },
    columns: [{ fieldId: 0, values }] });
}

for (const minor of [2, 3]) {
  test(`validates Structs inside Lists in Lance 2.${minor}`, () => {
    assert.doesNotThrow(() => write([null, [], [null, { inner: { value: 7 } }]], minor));
    for (const [value, message] of [
      [42, /List field 0 values/],
      [[42], /List Struct field 1 values/],
      [[{}], /missing child inner/],
      [[{ inner: null }], /List Struct field 2 is not nullable/],
      [[{ inner: 42 }], /List Struct field 2 values/],
      [[{ inner: {} }], /missing child value/],
      [[{ inner: { value: {} } }], /must contain primitive values/],
    ]) {
      assert.throws(() => write([value], minor), {
        lanceCode: 'INVALID_ARGUMENT', ...(minor === 2 ? { message } : {}),
      });
    }
  });
}
