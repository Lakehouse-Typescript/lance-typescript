import assert from 'node:assert/strict';
import { test } from 'node:test';
import { LanceFileReader } from '../dist/file/reader.js';
import { writePrimitiveLanceFile } from '../dist/file/primitive-writer.js';
import { decodeListPage } from '../dist/table/dataset.js';

const list = { id: 0, parentId: -1, name: 'items', kind: 'repeated', logicalType: 'list',
  nullable: true, metadata: new Map() };

for (const minor of [1, 2]) {
  test(`writes large List rows in Lance 2.${minor}`, async () => {
    for (const [logicalType, length, value] of [
      ['int64', 4100, (index) => BigInt(index)],
      ['int32', 32768, (index) => index],
    ]) {
      const leaf = { id: 1, parentId: 0, name: 'value', kind: 'leaf', logicalType,
        nullable: true, metadata: new Map() };
      const values = [Array.from({ length }, (_, index) => index % 113 === 0 ? null : value(index)), null, [], [value(3)]];
      const file = writePrimitiveLanceFile({ version: { major: 2, minor },
        schema: { fields: [list, leaf], metadata: new Map() }, columns: [{ fieldId: 0, values }] });
      const reader = await LanceFileReader.open(file);
      if (length > 32767 || minor === 1) {
        assert.equal((await reader.readColumn(0)).pages[0].encoding.layout, 'full-zip');
      }
      const rows = [];
      for await (const page of reader.streamPrimitiveColumnLevels(0, logicalType)) {
        rows.push(...decodeListPage(page, [list], leaf));
      }
      assert.deepEqual(rows, values);
    }
  });
}
