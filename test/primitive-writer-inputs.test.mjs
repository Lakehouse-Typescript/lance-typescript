import assert from 'node:assert/strict';
import { test } from 'node:test';
import { writePrimitiveLanceFile } from '../dist/file/primitive-writer.js';
import { FIXED_SIZE_LIST_ITEM_NULLABILITY_METADATA_KEY } from '../dist/file/fixed-size-list.js';
import { LanceFileReader } from '../dist/file/reader.js';

const field = (id, logicalType, kind = 'leaf', parentId = -1, nullable = true, name = `field_${id}`) =>
  ({ id, parentId, name, kind, nullable, logicalType, metadata: new Map() });
const input = (fields, columns, minor = 2) => ({
  version: { major: 2, minor }, schema: { fields, metadata: new Map() }, columns,
});

test('validates column identities and row counts', () => {
  const fields = [field(0, 'int32'), field(1, 'string')];
  const column = (fieldId, values = []) => ({ fieldId, values });
  for (const [columns, message] of [
    [[column(0)], /one column for each/],
    [[column(0), column(0)], /Duplicate primitive column/],
    [[column(0), column(2)], /Missing primitive column/],
    [[column(0, [1]), column(1)], /different row count/],
  ]) {
    assert.throws(() => writePrimitiveLanceFile(input(fields, columns)), {
      lanceCode: 'INVALID_ARGUMENT', message,
    });
  }
  for (const version of [{ major: 1, minor: 2 }, { major: 2, minor: 0 }, { major: 2, minor: 2.5 }]) {
    assert.throws(() => writePrimitiveLanceFile({ ...input(fields, []), version }), {
      lanceCode: 'UNSUPPORTED_VERSION',
    });
  }
});

test('validates Lists of Maps with fixed-size values', () => {
  const fields = [
    field(0, 'list', 'repeated'),
    field(1, 'map', 'repeated', 0),
    field(2, 'struct', 'parent', 1, false, 'entries'),
    field(3, 'string', 'leaf', 2, false, 'key'),
    field(4, 'list', 'repeated', 2, true, 'value'),
    field(5, 'fixed_size_list:int32:2', 'leaf', 4, true, 'item'),
  ];
  const write = (value) => writePrimitiveLanceFile(input(fields, [{ fieldId: 0, values: [value] }], 3));
  assert.ok(write([[['a', [[1, 2], null]], ['b', []]], null, []]).length > 0);
  const invalid = [
    [42, /List field 0/],
    [[42], /List field 1/],
    [[[[1]]], /entries must contain key and value/],
    [[[[null, []]]], /field 3 is not nullable/],
    [[[[ 'a', 42 ]]], /List field 4/],
    [[[[ 'a', [42] ]]], /FixedSizeList field 5/],
  ];
  for (const [value, message] of invalid) {
    assert.throws(() => write(value), { lanceCode: 'INVALID_ARGUMENT', message });
  }
});

test('validates nested FixedSizeList shapes and item nullability in stable files', () => {
  const tensor = { ...field(0, 'fixed_size_list:fixed_size_list:int32:2:2', 'leaf', -1, false),
    metadata: new Map([[FIXED_SIZE_LIST_ITEM_NULLABILITY_METADATA_KEY, new TextEncoder().encode('1,0')]]) };
  const write = (value) => writePrimitiveLanceFile(input([tensor], [{ fieldId: 0, values: [value] }]));
  assert.ok(write([[1, 2], null]).length > 0);
  for (const [value, message] of [
    [null, /field 0 is not nullable/], [42, /values must be arrays or null/],
    [[[1, 2]], /rows must contain 2 items/], [[42, [1, 2]], /wrong nested shape/],
    [[[1], [2, 3]], /rows must contain 2 items/], [[[1, null], [2, 3]], /item field 0 is not nullable/],
    [[[{ value: 1 }, 2], [3, 4]], /wrong nested shape/],
  ]) assert.throws(() => write(value), { lanceCode: 'INVALID_ARGUMENT', message });
});

test('writes Null FixedSizeList items and rejects non-null values', async () => {
  const tensor = field(0, 'fixed_size_list:null:2');
  const write = (values) => writePrimitiveLanceFile(input([tensor], [{ fieldId: 0, values }]));
  const reader = await LanceFileReader.open(write([null, [null, null]]));
  const decoded = [];
  for await (const value of reader.streamFixedSizeListColumn(0, tensor.logicalType)) decoded.push(value);
  assert.deepEqual(decoded, [null, [null, null]]);
  assert.throws(() => write([[1, null]]), { lanceCode: 'INVALID_ARGUMENT', message: /Null items must all be null/ });
});
