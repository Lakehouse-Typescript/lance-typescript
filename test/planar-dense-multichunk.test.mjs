import assert from 'node:assert/strict';
import { test } from 'node:test';
import { writePrimitiveLanceFile } from '../dist/file/primitive-writer.js';
import { LanceFileReader } from '../dist/file/reader.js';

for (const [logicalType, makeItem] of [
  ['int32', (index) => index % 251 === 0 ? null : (index * 104729) | 0],
  ['fixed_size_list:bool:5', (index) => index % 251 === 0 ? null :
    Array.from({ length: 5 }, (_, bit) => (index + bit) % 37 === 0 ? null : ((index >> bit) & 1) !== 0)],
]) {
  test(`round-trips ${logicalType} List values across dense chunk boundaries`, async () => {
    const items = Array.from({ length: 33003 }, (_, index) => makeItem(index));
    const fixed = logicalType.startsWith('fixed_size_list:');
    const fields = [
      { id: 0, parentId: -1, name: 'list', logicalType: 'list', kind: 'repeated', nullable: true, metadata: new Map() },
      { id: 1, parentId: 0, name: 'item', logicalType, kind: 'leaf', nullable: true,
        metadata: fixed ? new Map([['lance:fixed-size-list-item-nullability', new TextEncoder().encode('1')]]) : new Map() },
    ];
    const file = writePrimitiveLanceFile({ version: { major: 2, minor: 3 },
      schema: { fields, metadata: new Map() }, columns: [{ fieldId: 0, values: [null, [], items, [items[1]]] }] });
    const reader = await LanceFileReader.open(file, { enableUnstableFileVersion23: true });
    const expected = [...items, items[1]];
    let fixedIndex = 0;
    let rows = 0n;
    for await (const page of reader.streamPrimitiveColumnLevels(0, logicalType)) {
      rows += page.numRows;
      const layer = page.sparseStructure?.layers.find((candidate) => candidate.kind === 'fixed_size_list');
      let values = [];
      if (layer !== undefined) {
        const items = expected.slice(fixedIndex, fixedIndex + layer.valid.length);
        for (let index = 0; index < items.length; index += 1) assert.equal(layer.valid[index], items[index] !== null);
        values = items.flatMap((item) => item ?? new Array(5).fill(null));
        fixedIndex += items.length;
      }
      let valueIndex = 0;
      for (const item of page.items) {
        if (item.value === undefined) continue;
        if (layer === undefined) assert.deepEqual(item.value, expected[fixedIndex++]);
        else assert.equal(item.value, values[valueIndex++]);
      }
      if (layer !== undefined) assert.equal(valueIndex, values.length);
    }
    assert.equal(rows, 4n);
    assert.equal(fixedIndex, expected.length);
  });
}
