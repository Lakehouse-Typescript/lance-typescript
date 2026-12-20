import assert from 'node:assert/strict';
import { test } from 'node:test';
import { writePrimitiveLanceFile } from '../dist/file/primitive-writer.js';
import { LanceFileReader } from '../dist/file/reader.js';
import { readProtoFields } from '../dist/protobuf/wire.js';

const tag = (bytes, number) => readProtoFields(bytes).find((field) => field.number === number);

test('writes dense level metadata even when there are no level streams', async () => {
  const cases = [
    ['int32', [1, 2, 3]],
    ['int32', [1, null, 3]],
    ['string', ['abc', 'def', 'ghi']],
    ['string', ['abc', 'abc', 'abc']],
    ['string', ['abc', null, 'def']],
  ];
  for (const [logicalType, values] of cases) {
    const schema = { metadata: new Map(), fields: [
      { id: 0, parentId: -1, name: 'value', kind: 'leaf', nullable: true, logicalType, metadata: new Map() },
    ] };
    const reader = await LanceFileReader.open(writePrimitiveLanceFile({ version: { major: 2, minor: 3 },
      schema, columns: [{ fieldId: 0, values }] }), { enableUnstableFileVersion23: true });
    const layout = (await reader.readColumn(0)).pages[0].encoding.layoutPayload;
    const dense = tag(tag(layout, 1).bytes, 1).bytes;
    const hasNull = values.includes(null);
    assert.deepEqual(readProtoFields(dense).map((field) => field.integer), [hasNull ? 3n : 1n]);
    const plane = tag(layout, 2).bytes;
    const valueCodec = tag(plane, 2) ?? tag(plane, 1);
    const levels = tag(valueCodec.bytes, 2);
    assert.ok(levels);
    assert.equal(levels.bytes.length === 0, !hasNull);
    if (hasNull) assert.equal(tag(levels.bytes, 2).integer, 1n);
  }
});
