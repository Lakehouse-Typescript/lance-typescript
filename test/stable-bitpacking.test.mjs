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

  test(`decodes integer FastLanes across word boundaries in Lance 2.${minor}`, async () => {
    const cases = [
      ['int8', 3], ['uint8', 7], ['int16', 9], ['uint16', 15],
      ['int32', 17], ['uint32', 23], ['date32:day', 27], ['uint32', 31],
    ];
    const fields = cases.map(([logicalType], id) => ({ id, parentId: -1, name: `column${id}`,
      kind: 'leaf', logicalType, nullable: true, metadata: new Map() }));
    const columns = cases.map(([, bits], fieldId) => ({ fieldId, values: Array.from({ length: 4096 }, (_, index) =>
      (Math.imul(index + 17, 2654435761) >>> 0) % (2 ** bits)) }));
    const file = writePrimitiveLanceFile({ version: { major: 2, minor },
      schema: { fields, metadata: new Map() }, columns });
    const reader = await LanceFileReader.open(file);
    let packedColumns = 0;
    for (const [index, [logicalType]] of cases.entries()) {
      const page = (await reader.readColumn(index)).pages[0];
      const layout = readProtoFields(page.encoding.layoutPayload)[0].bytes;
      const valueEncoding = readProtoFields(layout).find((field) => field.number === 3);
      if (valueEncoding !== undefined && readProtoFields(valueEncoding.bytes)[0].number === 5) packedColumns += 1;
      const decoded = [];
      for await (const value of reader.streamPrimitiveColumn(index, logicalType)) decoded.push(value);
      assert.deepEqual(decoded, columns[index].values);
    }
    assert.ok(packedColumns >= 6);
  });

  test(`decodes 64-bit FastLanes with narrow and wide values in Lance 2.${minor}`, async () => {
    const cases = [
      ['int64', (i) => BigInt((Math.imul(i + 1, 2654435761) >>> 0) % (2 ** 31))],
      ['uint64', (i) => BigInt(Math.imul(i + 1, 2654435761) >>> 0)],
      ['timestamp:us:UTC', (i) => BigInt(Math.imul(i + 1, 2654435761) >>> 0)],
      ['int64', (i) => (1n << 45n) + BigInt(i)],
    ];
    const fields = cases.map(([logicalType], id) => ({ id, parentId: -1, name: `column${id}`,
      kind: 'leaf', logicalType, nullable: true, metadata: new Map() }));
    const columns = cases.map(([, value], fieldId) => ({ fieldId,
      values: Array.from({ length: 4096 }, (_, index) => index % 113 === 0 ? null : value(index)) }));
    const reader = await LanceFileReader.open(writePrimitiveLanceFile({ version: { major: 2, minor },
      schema: { fields, metadata: new Map() }, columns }));
    for (const [index, [logicalType]] of cases.entries()) {
      if (index < 3) {
        const page = (await reader.readColumn(index)).pages[0];
        const layout = readProtoFields(page.encoding.layoutPayload)[0].bytes;
        const encoding = readProtoFields(layout).find((field) => field.number === 3).bytes;
        assert.equal(readProtoFields(encoding)[0].number, 5);
      }
      const decoded = [];
      for await (const value of reader.streamPrimitiveColumn(index, logicalType)) decoded.push(value);
      assert.deepEqual(decoded, columns[index].values);
    }
  });
}
