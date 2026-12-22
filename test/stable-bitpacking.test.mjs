import assert from 'node:assert/strict';
import { test } from 'node:test';
import { LanceFileReader } from '../dist/file/reader.js';
import { writePrimitiveLanceFile } from '../dist/file/primitive-writer.js';
import { readProtoFields } from '../dist/protobuf/wire.js';

for (const minor of [1, 2]) {
  test(`packs integer values and string dictionary indices in Lance 2.${minor}`, async () => {
    const count = 8192;
    const cases = [
      ['int64', Array.from({ length: count }, (_, index) => index % 113 === 0 ? null : BigInt(index))],
      ['string', Array.from({ length: count }, (_, index) => index % 113 === 0 ? null : `category ${index % 50}`)],
    ];
    const fields = cases.map(([logicalType], id) => ({ id, parentId: -1, name: `column${id}`,
      kind: 'leaf', logicalType, nullable: true, metadata: new Map() }));
    const file = writePrimitiveLanceFile({ version: { major: 2, minor },
      schema: { fields, metadata: new Map() },
      columns: cases.map(([, values], fieldId) => ({ fieldId, values })) });
    const reader = await LanceFileReader.open(file);
    for (const [index, [logicalType, values]] of cases.entries()) {
      const page = (await reader.readColumn(index)).pages[0];
      const layout = readProtoFields(page.encoding.layoutPayload)[0].bytes;
      const valueEncoding = readProtoFields(layout).find((field) => field.number === 3).bytes;
      assert.equal(readProtoFields(valueEncoding)[0].number, 5);
      const actual = [];
      for await (const value of reader.streamPrimitiveColumn(index, logicalType)) actual.push(value);
      assert.deepEqual(actual, values);
    }
  });
}
