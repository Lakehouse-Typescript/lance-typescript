import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { test } from 'node:test';
import { writePrimitiveLanceFile } from '../dist/file/primitive-writer.js';
import { LanceFileReader } from '../dist/file/reader.js';
import { readProtoFields } from '../dist/protobuf/wire.js';

const encoder = new TextEncoder();
const field = (id, parentId, name, kind, logicalType) => ({
  id, parentId, name, kind, logicalType, nullable: true, metadata: new Map(),
});

async function roundTrip(type, values) {
  const fields = [field(0, -1, 'root', 'parent', 'struct'), field(1, 0, 'text', 'leaf', type)];
  const file = writePrimitiveLanceFile({ version: { major: 2, minor: 2 }, schema: { fields, metadata: new Map() },
    columns: [{ fieldId: 0, values }] });
  const reader = await LanceFileReader.open(file);
  const pages = (await reader.readColumn(0)).pages;
  const codecs = pages.map((page) => {
    const layout = readProtoFields(page.encoding.layoutPayload)[0];
    const descriptor = readProtoFields(layout.bytes);
    const compression = descriptor.find((entry) => entry.number === (layout.number === 3 ? 7 : 3));
    return [page.encoding.layout, readProtoFields(compression.bytes)[0].number];
  });
  const items = [];
  for await (const page of reader.streamPrimitiveColumnLevels(0, type)) items.push(...page.items);
  assert.equal(items.length, values.length);
  for (const [index, value] of values.entries()) {
    assert.equal(items[index].definitionLevel, value === null ? 2 : value.text === null ? 1 : 0);
    if (value !== null && value.text !== null) assert.deepEqual(items[index].value, value.text);
  }
  return codecs;
}

test('writes plain and FSST variable Struct leaves across page layouts', async () => {
  for (const type of ['string', 'large_string', 'binary', 'large_binary']) {
    const binary = type.includes('binary');
    const encode = (value) => binary ? encoder.encode(value) : value;
    const rows = (count, repeat) => Array.from({ length: count }, (_, index) =>
      index % 17 === 0 ? null : index % 19 === 0 ? { text: null } :
        { text: encode(`shared café prefix ${index % 7} forest `.repeat(repeat)) });
    assert.deepEqual(await roundTrip(type, rows(600, 2)), [['mini-block', 6]]);
    assert.deepEqual(await roundTrip(type, rows(24, 40)), [['full-zip', 6]]);
    assert.deepEqual(await roundTrip(type, [null, { text: null }, { text: encode('') }, { text: encode('x') }]),
      [['mini-block', 2]]);
  }
  const binary = (index) => new Uint8Array(Buffer.concat(Array.from({ length: 5 }, (_, part) =>
    createHash('sha256').update(`${index}:${part}`).digest())));
  assert.deepEqual(await roundTrip('binary', [null, { text: null }, { text: binary(1) }, { text: binary(2) }]),
    [['mini-block', 2]]);
  const large = (index) => new Uint8Array(Buffer.concat([binary(index), binary(index + 10)]));
  assert.deepEqual(await roundTrip('binary', [null, { text: null }, { text: large(1) }, { text: large(2) }]),
    [['full-zip', 2]]);
});
