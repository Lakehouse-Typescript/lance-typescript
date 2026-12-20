import assert from 'node:assert/strict';
import { test } from 'node:test';
import { writePrimitiveLanceFile } from '../dist/file/primitive-writer.js';
import { LanceFileReader } from '../dist/file/reader.js';
import { readProtoFields } from '../dist/protobuf/wire.js';

const encoder = new TextEncoder();
const metadata = new Map([
  ['lance-encoding:compression', encoder.encode('pcodec')],
  ['lance-encoding:compression-level', encoder.encode('4')],
]);
const field = (id, parentId, name, kind, logicalType, settings = new Map()) => ({
  id, parentId, name, kind, logicalType, nullable: true, metadata: settings,
});

async function roundTrip(type, tensors) {
  const fields = [
    field(0, -1, 'groups', 'repeated', 'list'),
    field(1, 0, 'item', 'parent', 'struct'),
    field(2, 1, 'tensor', 'leaf', type, metadata),
  ];
  const file = writePrimitiveLanceFile({ version: { major: 2, minor: 3 },
    schema: { fields, metadata: new Map() }, columns: [{ fieldId: 0, values: [tensors, null, []] }] });
  const reader = await LanceFileReader.open(file, { enableUnstableFileVersion23: true });
  const page = (await reader.readColumn(0)).pages[0];
  const layout = readProtoFields(page.encoding.layoutPayload);
  const structure = readProtoFields(layout.find((field) => field.number === 1).bytes)[0];
  const values = readProtoFields(layout.find((field) => field.number === 2).bytes)[0];
  const codec = [1, 2].includes(values.number)
    ? readProtoFields(readProtoFields(values.bytes).find((field) => field.number === 1).bytes)[0].number
    : undefined;
  const decoded = await reader.decodePrimitiveColumnLevelsPage(0, 0, page, type);
  assert.deepEqual(decoded.items.map((item) => item.value), tensors.map((item) => item?.tensor ?? null));
  return { structure: structure.number, values: values.number, codec };
}

test('writes Pcodec tensors under nullable sparse Struct and List ancestors', async () => {
  for (const type of ['fixed_size_list:float:4', 'fixed_size_list:fixed_size_list:double:3:2']) {
    const rows = Array.from({ length: 1025 }, (_, row) => {
      if (row % 7 === 0) return null;
      if (row % 17 === 0) return { tensor: null };
      const values = Array.from({ length: type.includes('double') ? 6 : 4 }, (_, col) =>
        type.includes('double') ? ((row + col) % 997) / 100 : Math.fround(((row + col) % 997) / 100));
      return { tensor: type.includes('double') ? [values.slice(0, 3), values.slice(3)] : values };
    });
    assert.deepEqual(await roundTrip(type, rows), { structure: 2, values: 1, codec: 18 });
  }
});

test('preserves nullable tensor children with sparse Pcodec metadata', async () => {
  const rows = Array.from({ length: 40 }, (_, row) => row % 7 === 0 ? null : {
    tensor: row % 11 === 0 ? null : [null, Math.fround(row / 4), null, Math.fround(row / 2)],
  });
  const result = await roundTrip('fixed_size_list:float:4', rows);
  assert.equal(result.structure, 2);
  assert.notEqual(result.codec, 18);
});
