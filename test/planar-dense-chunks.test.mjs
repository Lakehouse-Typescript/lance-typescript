import assert from 'node:assert/strict';
import { test } from 'node:test';
import { writePrimitiveLanceFile } from '../dist/file/primitive-writer.js';
import { LanceFileReader } from '../dist/file/reader.js';

test('round-trips large nested Lists across dense chunk size boundaries', async () => {
  const cases = [
    ['int32', Array.from({ length: 10003 }, (_, index) => (index * 104729) | 0), new Map()],
    ['fixed_size_list:int32:32', Array.from({ length: 321 }, (_, row) => row % 13 === 0 ? null :
      Array.from({ length: 32 }, (_, col) => (row + col) % 37 === 0 ? null : row * 1009 + col)),
    new Map([['lance:fixed-size-list-item-nullability', new TextEncoder().encode('1')]])],
  ];
  for (const [logicalType, items, metadata] of cases) {
    const fields = [
      { id: 0, parentId: -1, name: 'list', logicalType: 'list', kind: 'repeated', nullable: true, metadata: new Map() },
      { id: 1, parentId: 0, name: 'item', logicalType, kind: 'leaf', nullable: true, metadata },
    ];
    const file = writePrimitiveLanceFile({ version: { major: 2, minor: 3 },
      schema: { fields, metadata: new Map() }, columns: [{ fieldId: 0, values: [items, null, [], [items[1]]] }] });
    const reader = await LanceFileReader.open(file, { enableUnstableFileVersion23: true });
    const decoded = [];
    let rows = 0n;
    for await (const page of reader.streamPrimitiveColumnLevels(0, logicalType)) {
      rows += page.numRows;
      if (logicalType.startsWith('fixed_size_list:')) {
        assert.deepEqual(page.valueFixedSizeListDimensions, [32]);
      }
      for (const item of page.items) if (item.value !== undefined) decoded.push(item.value);
    }
    assert.equal(rows, 4n);
    const expected = [...items, items[1]];
    if (logicalType.startsWith('fixed_size_list:')) {
      assert.deepEqual(decoded, expected);
    } else {
      assert.equal(decoded.length, expected.length);
      for (let index = 0; index < expected.length; index += 1) assert.equal(decoded[index], expected[index], `item ${index}`);
    }
  }
});
