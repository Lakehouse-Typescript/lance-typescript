import assert from 'node:assert/strict';
import { test } from 'node:test';
import { LanceFileReader } from '../dist/file/reader.js';
import { writePrimitiveLanceFile } from '../dist/file/primitive-writer.js';

const field = (id, parentId, name, kind, logicalType) => ({
  id, parentId, name, kind, logicalType, nullable: true, metadata: new Map(),
});

for (const minor of [1, 2]) {
  test(`writes wide fixed binary and nullable Struct leaves in Lance 2.${minor}`, async () => {
    for (const [type, value] of [
      ['fixed_size_binary:20000', (number) => new Uint8Array(20000).fill(number)],
      ['fixed_size_binary:40000', (number) => new Uint8Array(40000).fill(number)],
      ['fixed_size_list:float:4096', (number) => new Array(4096).fill(number)],
    ]) {
      const fields = [field(0, -1, 'root', 'parent', 'struct'), field(1, 0, 'value', 'leaf', type)];
      const values = [null, { value: null }, { value: value(1) }, { value: value(2) }];
      const file = writePrimitiveLanceFile({ version: { major: 2, minor },
        schema: { fields, metadata: new Map() }, columns: [{ fieldId: 0, values }] });
      const reader = await LanceFileReader.open(file);
      assert.equal((await reader.readColumn(0)).pages[0].encoding.layout, 'full-zip');
      const items = [];
      for await (const page of reader.streamPrimitiveColumnLevels(0, type)) items.push(...page.items);
      assert.deepEqual(items.map((item) => item.definitionLevel), [2, 1, 0, 0]);
      assert.deepEqual(items.slice(2).map((item) => item.value), [value(1), value(2)]);
    }
  });
}
