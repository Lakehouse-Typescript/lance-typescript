import assert from 'node:assert/strict';
import { test } from 'node:test';
import { decodePackedStructPage } from '../dist/file/primitive-reader.js';
import { writePrimitiveLanceFile } from '../dist/file/primitive-writer.js';
import { LanceFileReader } from '../dist/file/reader.js';
import { readProtoFields } from '../dist/protobuf/wire.js';
import { concatBytes, encodeProtoBytes as bytes, encodeProtoUint as uint } from '../dist/protobuf/writer.js';

const get = (data, tag) => readProtoFields(data).find((field) => field.number === tag);
const replace = (data, tag, replacement) => concatBytes(readProtoFields(data).map((field) =>
  field.number === tag ? replacement : field.encoded));
const remove = (data, tag) => concatBytes(readProtoFields(data).filter((field) => field.number !== tag)
  .map((field) => field.encoded));

async function fixture(variable = false) {
  const field = (id, parentId, name, kind, logicalType) => ({
    id, parentId, name, kind, logicalType, nullable: false,
    metadata: new Map(id === 0 ? [['lance-encoding:packed', new TextEncoder().encode('true')]] : []),
  });
  const fields = [field(0, -1, 'packed', 'parent', 'struct'),
    field(1, 0, 'number', 'leaf', 'int32'), field(2, 0, 'text', 'leaf', 'string')];
  const values = Array.from({ length: 32 }, (_, i) => ({
    number: i, text: variable ? 'x'.repeat(i % 7 + 1) + 'é' : String(i).padStart(2, '0'),
  }));
  const reader = await LanceFileReader.open(writePrimitiveLanceFile({
    version: { major: 2, minor: 3 }, schema: { fields, metadata: new Map() },
    columns: [{ fieldId: 0, values }],
  }), { enableUnstableFileVersion23: true });
  const page = (await reader.readColumn(0)).pages[0];
  const buffers = await reader.readPageBuffers(0, 0);
  const schema = fields.slice(1).map(({ name, logicalType, nullable }) => ({ name, logicalType, nullable }));
  const layout = page.encoding.layoutPayload;
  const plane = get(layout, 2).bytes;
  const zipped = get(plane, 2).bytes;
  const compression = get(zipped, 1).bytes;
  const packed = get(compression, 13).bytes;
  const descriptors = readProtoFields(packed).map((entry) => entry.bytes);
  const changePacked = (changed) => replace(compression, 13, bytes(13, changed));
  const changeDescriptor = (index, changed) => concatBytes(descriptors.map((descriptor, i) =>
    bytes(1, index === i ? changed : descriptor)));
  const decode = (changed = zipped, data = buffers, expectedSchema = schema) => {
    const modified = { ...page, encoding: { ...page.encoding,
      layoutPayload: replace(layout, 2, bytes(2, replace(plane, 2, bytes(2, changed)))) } };
    return decodePackedStructPage({ version: reader.version, readPageBuffers: async () => data },
      0, 0, modified, expectedSchema);
  };
  return { values, schema, buffers, zipped, compression, packed, descriptors, changePacked, changeDescriptor, decode };
}

test('validates fixed-width packed Struct descriptors and buffers', async () => {
  const f = await fixture();
  assert.deepEqual(await f.decode(), f.values);
  const withCompression = (compression) => replace(f.zipped, 1, bytes(1, compression));
  const withDescriptor = (index, descriptor) => withCompression(f.changePacked(f.changeDescriptor(index, descriptor)));
  const text = f.descriptors[1];
  const rangeDescriptor = (changed) => concatBytes([
    bytes(1, bytes(2, bytes(1, bytes(14, changed)))), uint(2, 16n),
  ]);
  const withRange = (changed) => withDescriptor(1, rangeDescriptor(changed));
  const invalid = [
    [remove(f.zipped, 1), 'CORRUPT_FILE'],
    [remove(f.zipped, 5), 'CORRUPT_FILE'],
    [concatBytes([f.zipped, uint(3, 48n)]), 'CORRUPT_FILE'],
    [replace(f.zipped, 2, bytes(2, uint(1, 1n))), 'CORRUPT_FILE'],
    [replace(f.zipped, 4, uint(4, 16n)), 'CORRUPT_FILE'],
    [replace(f.zipped, 6, uint(6, 31n)), 'CORRUPT_FILE'],
    [withCompression(f.changePacked(bytes(1, f.descriptors[0]))), 'CORRUPT_FILE'],
    [withDescriptor(0, replace(f.descriptors[0], 2, uint(2, 16n))), 'CORRUPT_FILE'],
    [withDescriptor(1, replace(text, 1, bytes(1, bytes(1, uint(1, 16n))))), 'UNSUPPORTED_FEATURE'],
    [withRange(concatBytes([uint(1, 32n), uint(2, 1n), uint(3, 2n)])), 'CORRUPT_FILE'],
    [withRange(concatBytes([uint(1, 32n), uint(2, 0n), uint(3, 3n)])), 'CORRUPT_FILE'],
  ];
  for (const [index, [descriptor, code]] of invalid.entries()) {
    await assert.rejects(() => f.decode(descriptor), { lanceCode: code }, `Invalid descriptor ${index}`);
  }
  await assert.rejects(() => f.decode(f.zipped, f.buffers, [{ ...f.schema[0], nullable: true }, f.schema[1]]),
    { lanceCode: 'UNSUPPORTED_FEATURE' });
  await assert.rejects(() => f.decode(f.zipped, []), { lanceCode: 'CORRUPT_FILE' });
  await assert.rejects(() => f.decode(f.zipped, [f.buffers[0].subarray(1)]), { lanceCode: 'CORRUPT_FILE' });
  const range = concatBytes([uint(1, 32n), uint(3, 2n)]);
  const fixedCompression = f.changePacked(f.changeDescriptor(1, rangeDescriptor(range)));
  const fixedZipped = concatBytes([replace(remove(f.zipped, 4), 1, bytes(1, fixedCompression)), uint(3, 48n)]);
  const fixedData = concatBytes(f.values.map(({ number, text }) => {
    const row = new Uint8Array(6);
    new DataView(row.buffer).setInt32(0, number, true);
    row.set(new TextEncoder().encode(text), 4);
    return row;
  }));
  assert.deepEqual(await f.decode(fixedZipped, [fixedData]), f.values);
  const invalidUtf8 = fixedData.slice();
  invalidUtf8.set([0xc3, 0x28], 4);
  await assert.rejects(() => f.decode(fixedZipped, [invalidUtf8]), { lanceCode: 'CORRUPT_FILE' });

  const padded = concatBytes(f.values.map((_, i) => concatBytes([
    Uint8Array.of(0), fixedData.subarray(i * 6, i * 6 + 6),
  ])));
  assert.deepEqual(await f.decode(fixedZipped, [padded]), f.values);
  padded[0] = 1;
  await assert.rejects(() => f.decode(fixedZipped, [padded]), { lanceCode: 'CORRUPT_FILE' });
});

test('validates variable packed Struct row indexes and field lengths', async () => {
  const f = await fixture(true);
  assert.deepEqual(await f.decode(), f.values);
  const changeWord = (source, offset, value) => {
    const result = source.slice();
    new DataView(result.buffer).setUint32(offset, value, true);
    return result;
  };
  const [data, index] = f.buffers;
  const invalid = [
    [data, index.subarray(1)],
    [changeWord(data, 0, 0xffff_ffff), index],
    [changeWord(data, 8, 0xffff_ffff), index],
    [changeWord(data, 8, 2), index],
  ];
  const firstOffset = index.slice();
  firstOffset[0] = 1;
  invalid.push([data, firstOffset]);
  const finalOffset = index.slice();
  finalOffset[finalOffset.length - 1] = 255;
  invalid.push([data, finalOffset]);
  const badUtf8 = data.slice();
  badUtf8.set([0xc3, 0x28], 13);
  invalid.push([badUtf8, index]);
  for (const buffers of invalid) await assert.rejects(() => f.decode(f.zipped, buffers), { lanceCode: 'CORRUPT_FILE' });
});
