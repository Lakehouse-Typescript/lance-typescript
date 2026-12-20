import assert from 'node:assert/strict';
import { test } from 'node:test';
import { writePrimitiveLanceFile } from '../dist/file/primitive-writer.js';
import { LanceFileReader } from '../dist/file/reader.js';
import { readProtoFields } from '../dist/protobuf/wire.js';

const tag = (bytes, number) => readProtoFields(bytes).find((field) => field.number === number)?.bytes;
const field = (id, parentId, name, kind, logicalType, metadata = new Map()) =>
  ({ id, parentId, name, kind, logicalType, nullable: true, metadata });

test('round-trips Boolean tensors in sparse Lists and Structs', async () => {
  for (const dimensions of [[1], [3], [8], [13], [3, 5]]) {
    for (const nullable of [false, true]) {
      const logicalType = [...dimensions].reverse().reduce((type, size) => `fixed_size_list:${type}:${size}`, 'bool');
      const metadata = new Map([['lance:fixed-size-list-item-nullability',
        new TextEncoder().encode(dimensions.map(() => nullable ? '1' : '0').join(','))]]);
      const tensor = (sizes, row) => Array.from({ length: sizes[0] }, (_, column) => {
        if (nullable && (row + column) % 7 === 0) return null;
        return sizes.length === 1 ? (row + column) % 3 === 0 : tensor(sizes.slice(1), row + column);
      });
      const cases = [
        {
          fields: [field(0, -1, 'root', 'repeated', 'list'), field(1, 0, 'item', 'leaf', logicalType, metadata)],
          values: [Array.from({ length: 1031 }, (_, row) => row % 19 === 0 ? null : tensor(dimensions, row)), null, []],
          expected: (values) => values[0],
        },
        {
          fields: [field(0, -1, 'root', 'parent', 'struct'), field(1, 0, 'flags', 'leaf', logicalType, metadata)],
          values: Array.from({ length: 70 }, (_, row) => row % 11 === 0 ? null :
            { flags: row % 13 === 0 ? null : tensor(dimensions, row) }),
          expected: (values) => values.map((row) => row?.flags ?? null),
        },
      ];
      for (const { fields, values, expected } of cases) {
        const file = writePrimitiveLanceFile({ version: { major: 2, minor: 3 },
          schema: { fields, metadata: new Map() }, columns: [{ fieldId: 0, values }] });
        const reader = await LanceFileReader.open(file, { enableUnstableFileVersion23: true });
        const decoded = [];
        const pages = (await reader.readColumn(0)).pages;
        const plane = tag(pages[0].encoding.layoutPayload, 2);
        assert.ok(tag(plane, 1), `${logicalType} uses Chunked values`);
        for (const [index, page] of pages.entries()) {
          const result = await reader.decodePrimitiveColumnLevelsPage(0, index, page, logicalType);
          decoded.push(...result.items.filter((item) => item.value !== undefined).map((item) => item.value));
        }
        assert.deepEqual(decoded, expected(values), logicalType);
      }
    }
  }
});

test('writes all-null Boolean tensors below a Struct', async () => {
  const fields = [field(0, -1, 'root', 'parent', 'struct'),
    field(1, 0, 'flags', 'leaf', 'fixed_size_list:bool:3')];
  const values = [null, { flags: null }, { flags: null }];
  const file = writePrimitiveLanceFile({ version: { major: 2, minor: 3 },
    schema: { fields, metadata: new Map() }, columns: [{ fieldId: 0, values }] });
  const reader = await LanceFileReader.open(file, { enableUnstableFileVersion23: true });
  const page = (await reader.readColumn(0)).pages[0];
  assert.ok(tag(tag(page.encoding.layoutPayload, 2), 4));
  const decoded = await reader.decodePrimitiveColumnLevelsPage(0, 0, page, 'fixed_size_list:bool:3');
  assert.deepEqual(decoded.items.map((item) => item.value), [null, null, null]);
});
