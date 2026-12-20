import assert from 'node:assert/strict';
import { test } from 'node:test';
import { writePrimitiveLanceFile } from '../dist/file/primitive-writer.js';
import { LanceFileReader } from '../dist/file/reader.js';
import { readProtoFields } from '../dist/protobuf/wire.js';

test('round-trips 128-bit decimal blocks across value widths', async () => {
  const values = [
    Array.from({ length: 1025 }, (_, index) => (1n << 80n) + BigInt(index * 17)),
    Array.from({ length: 1025 }, (_, index) => index % 2 ? -(1n << 100n) - BigInt(index) : (1n << 120n) + BigInt(index)),
  ];
  const fields = values.map((_, id) => ({ id, parentId: -1, name: `decimal_${id}`,
    kind: 'leaf', logicalType: 'decimal:128:38:0', nullable: false, metadata: new Map() }));
  const file = writePrimitiveLanceFile({ version: { major: 2, minor: 3 },
    schema: { fields, metadata: new Map() }, columns: values.map((column, fieldId) => ({ fieldId, values: column })) });
  const reader = await LanceFileReader.open(file, { enableUnstableFileVersion23: true });
  for (let column = 0; column < values.length; column += 1) {
    const decoded = [];
    for await (const value of reader.streamPrimitiveColumn(column, 'decimal:128:38:0')) decoded.push(value);
    assert.deepEqual(decoded, values[column]);
  }
});

test('round-trips decimal dictionaries with narrow and wide packed entries', async () => {
  const field = { id: 0, parentId: -1, name: 'amount', kind: 'leaf',
    logicalType: 'decimal:128:38:0', nullable: false, metadata: new Map() };
  for (const base of [0n, 1n << 40n, 1n << 80n]) {
    const values = Array.from({ length: 2050 }, (_, index) => base + BigInt((index * 397) % 1025) * 17n);
    const file = writePrimitiveLanceFile({ version: { major: 2, minor: 3 },
      schema: { fields: [field], metadata: new Map() }, columns: [{ fieldId: 0, values }] });
    const reader = await LanceFileReader.open(file, { enableUnstableFileVersion23: true });
    const layout = readProtoFields((await reader.readColumn(0)).pages[0].encoding.layoutPayload);
    const descriptor = readProtoFields(readProtoFields(layout.find((entry) => entry.number === 2).bytes)[0].bytes);
    assert.ok(descriptor.some((entry) => entry.number === 3), `dictionary at ${base}`);
    const decoded = [];
    for await (const value of reader.streamPrimitiveColumn(0, field.logicalType)) decoded.push(value);
    assert.deepEqual(decoded, values, `base ${base}`);
  }
});

for (const minor of [1, 2, 3]) {
  test(`writes decimal dictionaries with fixed-width entries in Lance 2.${minor}`, async () => {
    const values = Array.from({ length: 2050 }, (_, index) => (1n << 80n) + BigInt(index % 1025) * 17n);
    const fields = [{ id: 0, parentId: -1, name: 'amount', kind: 'leaf',
      logicalType: 'decimal:128:38:0', nullable: false, metadata: new Map() }];
    const file = writePrimitiveLanceFile({ version: { major: 2, minor }, schema: { fields, metadata: new Map() },
      columns: [{ fieldId: 0, values }] });
    const reader = await LanceFileReader.open(file, { enableUnstableFileVersion23: minor === 3 });
    const page = (await reader.readColumn(0)).pages[0];
    const layout = readProtoFields(page.encoding.layoutPayload);
    const descriptor = minor === 3
      ? readProtoFields(readProtoFields(layout.find((field) => field.number === 2).bytes)[0].bytes)
      : readProtoFields(layout.find((field) => field.number === 1).bytes);
    const dictionary = descriptor.find((field) => field.number === (minor === 3 ? 3 : 4));
    assert.ok(dictionary);
    assert.ok((minor === 3 ? [1, 4, 5] : [1]).includes(readProtoFields(dictionary.bytes)[0].number));
    assert.equal(readProtoFields(descriptor.find((field) => field.number === (minor === 3 ? 1 : 3)).bytes)[0].number, 5);
    if (minor !== 3) {
      const buffers = await reader.readPageBuffers(0, 0);
      assert.equal(buffers[0].byteLength / (minor === 1 ? 2 : 4), 3);
    }
    const decoded = [];
    for await (const value of reader.streamPrimitiveColumn(0, 'decimal:128:38:0')) decoded.push(value);
    assert.deepEqual(decoded, values);
  });
}
