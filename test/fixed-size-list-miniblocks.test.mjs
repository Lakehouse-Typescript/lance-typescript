import assert from 'node:assert/strict';
import { test } from 'node:test';
import { writePrimitiveLanceFile } from '../dist/file/primitive-writer.js';
import { LanceFileReader } from '../dist/file/reader.js';
import { asInteger, readProtoFields } from '../dist/protobuf/wire.js';

function write(logicalType, values, minor) {
  const field = { id: 0, parentId: -1, name: 'tensor', kind: 'leaf', logicalType, nullable: true, metadata: new Map() };
  return writePrimitiveLanceFile({
    version: { major: 2, minor }, schema: { fields: [field], metadata: new Map() },
    columns: [{ fieldId: 0, values }],
  });
}

function message(bytes, number) {
  return readProtoFields(bytes).find((entry) => entry.number === number).bytes;
}

async function assertFlatTensor(page) {
  const tensor = message(message(message(page.encoding.layoutPayload, 1), 3), 11);
  const leaf = message(tensor, 2);
  assert.equal(readProtoFields(tensor).find((entry) => entry.number === 3).wireType, 0);
  assert.equal(asInteger(readProtoFields(message(leaf, 1)).find((entry) => entry.number === 1), 'width'), 32n);
}

for (const minor of [1, 2]) {
  test(`writes all-null tensor items with their physical width in Lance 2.${minor}`, async () => {
    const type = 'fixed_size_list:int32:2';
    const values = [[null, null], null, [null, null]];
    const reader = await LanceFileReader.open(write(type, values, minor));
    await assertFlatTensor((await reader.readColumn(0)).pages[0]);
    const decoded = [];
    for await (const row of reader.streamFixedSizeListColumn(0, type)) decoded.push(row);
    assert.deepEqual(decoded, values);

    const fields = [
      { id: 0, parentId: -1, name: 'root', kind: 'repeated', logicalType: 'list', nullable: true },
      { id: 1, parentId: 0, name: 'item', kind: 'parent', logicalType: 'struct', nullable: false },
      { id: 2, parentId: 1, name: 'tensor', kind: 'leaf', logicalType: type, nullable: true },
    ].map((field) => ({ ...field, metadata: new Map() }));
    const file = writePrimitiveLanceFile({ version: { major: 2, minor }, schema: { fields, metadata: new Map() },
      columns: [{ fieldId: 0, values: [[{ tensor: null }], [{ tensor: [null, null] }]] }] });
    const nested = await LanceFileReader.open(file);
    await assertFlatTensor((await nested.readColumn(0)).pages[0]);
    const items = [];
    for await (const page of nested.streamPrimitiveColumnLevels(0, type)) {
      items.push(...page.items.map((item) => item.value));
    }
    assert.deepEqual(items, [null, [null, null]]);
  });

  test(`round-trips multi-chunk nullable tensors in Lance 2.${minor}`, async () => {
    const cases = [
      ['fixed_size_list:int32:32', Array.from({ length: 600 }, (_, row) => row % 19 === 0 ? null :
        Array.from({ length: 32 }, (_, item) => (row + item) % 17 === 0 ? null : row - item))],
      ['fixed_size_list:bool:7', Array.from({ length: 17001 }, (_, row) => row % 101 === 0 ? null :
        Array.from({ length: 7 }, (_, item) => (row + item) % 13 === 0 ? null : (row + item) % 3 === 0))],
    ];
    for (const [logicalType, values] of cases) {
      const reader = await LanceFileReader.open(write(logicalType, values, minor));
      const buffers = await reader.readPageBuffers(0, 0);
      assert.ok(buffers[0].byteLength > (minor === 1 ? 2 : 4), logicalType);
      let index = 0;
      for await (const value of reader.streamFixedSizeListColumn(0, logicalType)) {
        assert.deepEqual(value, values[index++], logicalType);
      }
      assert.equal(index, values.length);
    }
  });

  test(`writes wide nullable tensors with FullZip in Lance 2.${minor}`, async () => {
    const type = 'fixed_size_list:int32:8192';
    const row = new Array(8192).fill(1);
    const last = new Array(8192).fill(2);
    last[7] = null;
    const reader = await LanceFileReader.open(write(type, [row, null, last], minor));
    assert.equal((await reader.readColumn(0)).pages[0].encoding.layout, 'full-zip');
    const values = [];
    for await (const value of reader.streamFixedSizeListColumn(0, type)) values.push(value);
    assert.deepEqual(values, [row, null, last]);
  });
}
