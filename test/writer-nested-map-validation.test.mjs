import assert from 'node:assert/strict';
import { test } from 'node:test';
import { writePrimitiveLanceFile } from '../dist/file/primitive-writer.js';

const field = (id, parentId, name, kind, logicalType, nullable = false) =>
  ({ id, parentId, name, kind, logicalType, nullable, metadata: new Map() });
const map = (id, parent, name) => field(id, parent, name, 'repeated', 'map');
const entries = (id, parent) => [field(id, parent, 'entries', 'parent', 'struct'),
  field(id + 1, id, 'key', 'leaf', 'string')];
const list = (id, parent, name) => field(id, parent, name, 'repeated', 'list');
const scalar = (id, parent, name) => field(id, parent, name, 'leaf', 'int32');

function write(fields, value, minor) {
  return writePrimitiveLanceFile({ version: { major: 2, minor }, schema: { fields, metadata: new Map() },
    columns: [{ fieldId: 0, values: [value] }] });
}

for (const minor of [2, 3]) {
  test(`validates nested Map and List entries in Lance 2.${minor}`, () => {
    const cases = [
      {
        fields: [map(0, -1, 'root'), ...entries(1, 0), map(3, 1, 'value'), ...entries(4, 3), scalar(6, 4, 'value')],
        valid: [['a', [['b', 1]]]],
        invalid: [[['a', null]], [['a', 1]], [['a', [1]]], [['a', [['b']]]],
          [['a', [[null, 1]]]], [['a', [['b', {}]]]], [['a', [['b', null]]]]],
      },
      {
        fields: [list(0, -1, 'root'), map(1, 0, 'item'), ...entries(2, 1), scalar(4, 2, 'value')],
        valid: [[['a', 1]]],
        invalid: [1, [null], [1], [[1]], [[['a']]], [[[null, 1]]], [[['a', {}]]], [[['a', null]]]],
      },
      {
        fields: [map(0, -1, 'root'), ...entries(1, 0), list(3, 1, 'value'), scalar(4, 3, 'item')],
        valid: [['a', [1, 2]]],
        invalid: [[['a', null]], [['a', 1]], [['a', [null]]], [['a', [{}]]]],
      },
    ];
    for (const { fields, valid, invalid } of cases) {
      assert.doesNotThrow(() => write(fields, valid, minor));
      for (const value of invalid) {
        assert.throws(() => write(fields, value, minor), { lanceCode: 'INVALID_ARGUMENT' }, JSON.stringify(value));
      }
    }
  });
}
