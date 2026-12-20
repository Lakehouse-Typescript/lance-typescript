import assert from 'node:assert/strict';
import { test } from 'node:test';
import { LanceFileReader } from '../dist/file/reader.js';
import { writePrimitiveLanceFile } from '../dist/file/primitive-writer.js';

const field = (id, parentId, name, kind, logicalType, nullable = true, metadata = new Map()) =>
  ({ id, parentId, name, kind, logicalType, nullable, metadata });
const root = field(0, -1, 'root', 'parent', 'struct');
const inner = field(1, 0, 'inner', 'parent', 'struct', false);
const write = (fields, values, minor) => writePrimitiveLanceFile({
  version: { major: 2, minor }, schema: { fields, metadata: new Map() },
  columns: [{ fieldId: 0, values }],
});

for (const minor of [2, 3]) {
  test(`validates nested scalar Struct values in Lance 2.${minor}`, async () => {
    const fields = [root, inner, field(2, 1, 'value', 'leaf', 'int32')];
    const file = write(fields, [null, { inner: { value: null } }, { inner: { value: 7 } }], minor);
    const reader = await LanceFileReader.open(file, { enableUnstableFileVersion23: minor === 3 });
    assert.equal(reader.numRows, 3n);
    for (const [value, message] of [
      [42, /Struct field 0 values/],
      [{}, /missing child inner/],
      [{ inner: null }, /Struct field 1 is not nullable/],
      [{ inner: 42 }, /Struct field 1 values/],
      [{ inner: {} }, /missing child value/],
      [{ inner: { value: {} } }, /must contain primitive values/],
    ]) {
      assert.throws(() => write(fields, [value], minor), { lanceCode: 'INVALID_ARGUMENT', message });
    }
    assert.throws(() => write([{ ...root, nullable: false }, ...fields.slice(1)], [null], minor),
      { lanceCode: 'INVALID_ARGUMENT', message: /Struct field 0 is not nullable/ });
  });

  test(`validates Lists under nested Structs in Lance 2.${minor}`, async () => {
    const fields = [root, inner, field(2, 1, 'items', 'repeated', 'list'), field(3, 2, 'item', 'leaf', 'int32')];
    const file = write(fields, [null, { inner: { items: null } }, { inner: { items: [1, null, 2] } }], minor);
    const reader = await LanceFileReader.open(file, { enableUnstableFileVersion23: minor === 3 });
    assert.equal(reader.numRows, 3n);
    for (const value of [42, {}, { inner: null }, { inner: 42 }, { inner: {} }, { inner: { items: 42 } }]) {
      assert.throws(() => write(fields, [value], minor), { lanceCode: 'INVALID_ARGUMENT' }, JSON.stringify(value));
    }
  });

  test(`validates Blob descriptors under nested Structs in Lance 2.${minor}`, async () => {
    const metadata = new Map([
      ['lance-encoding:blob', new TextEncoder().encode('true')],
      ['lance-encoding:packed', new TextEncoder().encode('true')],
    ]);
    const children = [['kind', 'uint8'], ['position', 'uint64'], ['size', 'uint64'],
      ['blob_id', 'uint32'], ['blob_uri', 'string']];
    const fields = [root, inner, field(2, 1, 'blob', 'parent', 'struct', false, metadata),
      ...children.map(([name, type], index) => field(index + 3, 2, name, 'leaf', type, false))];
    const descriptor = { kind: 3, position: 0n, size: 1n, blob_id: 0, blob_uri: 's3://bucket/object' };
    const file = write(fields, [null, { inner: { blob: descriptor } }], minor);
    const reader = await LanceFileReader.open(file, { enableUnstableFileVersion23: minor === 3 });
    assert.equal(reader.numRows, 2n);
    for (const [value, message] of [
      [42, /Struct field 0 values must be objects or null/],
      [{}, /missing child inner/],
      [{ inner: null }, /is not nullable/],
      [{ inner: 42 }, /must be a Struct or null/],
      [{ inner: {} }, /missing child blob/],
      [{ inner: { blob: undefined } }, /has no descriptor value/],
      [{ inner: { blob: null } }, /is not nullable/],
      [{ inner: { blob: 42 } }, /must be a Struct or null/],
    ]) {
      assert.throws(() => write(fields, [value], minor), { lanceCode: 'INVALID_ARGUMENT', message });
    }
  });
}
