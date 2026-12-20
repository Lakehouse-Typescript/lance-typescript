import assert from 'node:assert/strict';
import { test } from 'node:test';
import { writePrimitiveLanceFile } from '../dist/file/primitive-writer.js';
import { DEFAULT_MAX_MATERIALIZED_PAGE_ROWS, LanceFileReader } from '../dist/file/reader.js';
import { asInteger, readProtoFields } from '../dist/protobuf/wire.js';

const field = { id: 0, parentId: -1, name: 'value', kind: 'leaf', logicalType: 'null',
  nullable: true, metadata: new Map() };

test('records the null structural layer for stable constant pages', async () => {
  for (const minor of [1, 2]) {
    for (const logicalType of ['null', 'int32']) {
      const file = writePrimitiveLanceFile({ version: { major: 2, minor },
        schema: { fields: [{ ...field, logicalType }], metadata: new Map() },
        columns: [{ fieldId: 0, values: [null, null, null] }] });
      const reader = await LanceFileReader.open(file);
      const page = (await reader.readColumn(0)).pages[0];
      const constant = readProtoFields(page.encoding.layoutPayload).find((entry) => entry.number === 2);
      const layer = readProtoFields(constant.bytes).find((entry) => entry.number === 5);
      assert.equal(asInteger(layer, 'null layer'), 3n);
      assert.deepEqual(await reader.decodePrimitivePage(0, 0, page, logicalType), [null, null, null]);
    }
  }
});

test('splits constant Null pages at the materialization limit', async () => {
  for (const minor of [2, 3]) {
    const file = writePrimitiveLanceFile({ version: { major: 2, minor },
      schema: { fields: [field], metadata: new Map() },
      columns: [{ fieldId: 0, values: new Array(DEFAULT_MAX_MATERIALIZED_PAGE_ROWS + 1).fill(null) }] });
    const reader = await LanceFileReader.open(file, { enableUnstableFileVersion23: true });
    const { pages } = await reader.readColumn(0);
    assert.deepEqual(pages.map((page) => page.numRows), [BigInt(DEFAULT_MAX_MATERIALIZED_PAGE_ROWS), 1n]);
    assert.deepEqual(await reader.decodePrimitivePage(0, 1, pages[1], 'null'), [null]);
    assert.throws(() => writePrimitiveLanceFile({ version: { major: 2, minor },
      schema: { fields: [field], metadata: new Map() }, columns: [{ fieldId: 0, values: [null, 1] }] }),
    { lanceCode: 'INVALID_ARGUMENT', message: /only null values/u });
  }
});
