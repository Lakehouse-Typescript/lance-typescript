import assert from 'node:assert/strict';
import { test } from 'node:test';
import { decodePackedStructColumnLevelsPage, decodePackedStructPage } from '../dist/file/primitive-reader.js';
import { writePrimitiveLanceFile } from '../dist/file/primitive-writer.js';
import { LanceFileReader } from '../dist/file/reader.js';
import { readProtoFields } from '../dist/protobuf/wire.js';
import { concatBytes, encodeProtoBytes as bytes, encodeProtoUint as uint } from '../dist/protobuf/writer.js';

const get = (data, tag) => readProtoFields(data).find((field) => field.number === tag);
const replace = (data, tag, replacement) => concatBytes(readProtoFields(data).map((field) =>
  field.number === tag ? replacement : field.encoded));
const remove = (data, tag) => concatBytes(readProtoFields(data).filter((field) => field.number !== tag)
  .map((field) => field.encoded));

async function fixture() {
  const field = (id, parentId, name, kind, logicalType) => ({ id, parentId, name, kind, logicalType,
    nullable: id === 0, metadata: new Map(id === 0
      ? [['lance-encoding:packed', new TextEncoder().encode('true')]] : []) });
  const fields = [field(0, -1, 'packed', 'parent', 'struct'), field(1, 0, 'number', 'leaf', 'int32'),
    field(2, 0, 'text', 'leaf', 'string'), field(3, 0, 'nested', 'parent', 'struct'),
    field(4, 3, 'flag', 'leaf', 'bool'), field(5, 0, 'tensor', 'leaf', 'fixed_size_list:int32:3')];
  const schema = [{ name: 'number', logicalType: 'int32', nullable: false },
    { name: 'text', logicalType: 'string', nullable: false },
    { name: 'nested', logicalType: 'struct', nullable: false, children: [
      { name: 'flag', logicalType: 'bool', nullable: false },
    ] }, { name: 'tensor', logicalType: 'fixed_size_list:int32:3', nullable: false }];
  const values = [{ number: 1, text: 'first', nested: { flag: true }, tensor: [1, null, 3] }, null,
    { number: 2, text: 'second', nested: { flag: false }, tensor: [4, 5, 6] }];
  const reader = await LanceFileReader.open(writePrimitiveLanceFile({ version: { major: 2, minor: 2 },
    schema: { fields, metadata: new Map() }, columns: [{ fieldId: 0, values }] }));
  const page = (await reader.readColumn(0)).pages[0];
  const buffers = await reader.readPageBuffers(0, 0);
  const layout = get(page.encoding.layoutPayload, 3).bytes;
  const decode = (descriptor = layout, data = buffers, expectedLayers = [3], expectedSchema = schema) => {
    const modified = { ...page, encoding: { ...page.encoding, layoutPayload: bytes(3, descriptor) } };
    const source = { version: reader.version, readPageBuffers: async () => data };
    return decodePackedStructColumnLevelsPage(source, 0, 0, modified, expectedSchema, true, [true], expectedLayers);
  };
  return { reader, page, buffers, layout, schema, values, decode };
}

test('validates FullZip packed Struct layouts and structural layers', async () => {
  const f = await fixture();
  const result = await f.decode();
  assert.deepEqual(result.items.map((item) => item.value), f.values);
  assert.deepEqual(await decodePackedStructPage(f.reader, 0, 0, f.page, f.schema, true), f.values);
  for (const layout of [remove(f.layout, 8), replace(f.layout, 8, uint(8, 0n)),
    concatBytes([f.layout, uint(1, 1n)]), replace(f.layout, 2, uint(2, 0n)),
    remove(f.layout, 5), replace(f.layout, 6, uint(6, 99n)), remove(f.layout, 7),
    replace(f.layout, 4, uint(4, 16n))]) {
    await assert.rejects(() => f.decode(layout), { lanceCode: 'CORRUPT_FILE' });
  }
  await assert.rejects(() => f.decode(f.layout, f.buffers, [1]), { lanceCode: 'CORRUPT_FILE' });
  const packed = get(get(f.layout, 7).bytes, 13).bytes;
  const descriptors = readProtoFields(packed).map((entry) => entry.bytes);
  for (const descriptor of [remove(descriptors[0], 1), remove(descriptors[0], 2),
    concatBytes([descriptors[0], uint(3, 32n)]), replace(descriptors[0], 2, uint(2, 7n))]) {
    const changed = concatBytes([bytes(1, descriptor), ...descriptors.slice(1).map((item) => bytes(1, item))]);
    const layout = replace(f.layout, 7, bytes(7, bytes(13, changed)));
    await assert.rejects(() => f.decode(layout), { lanceCode: 'CORRUPT_FILE' });
  }
});

test('validates FullZip packed Struct row boundaries and index widths', async () => {
  const f = await fixture();
  const [data, index] = f.buffers;
  for (const width of [1, 2, 4, 8]) {
    const wide = new Uint8Array(index.length * width);
    const view = new DataView(wide.buffer);
    index.forEach((offset, i) => {
      if (width === 1) view.setUint8(i, offset);
      else if (width === 2) view.setUint16(i * width, offset, true);
      else if (width === 4) view.setUint32(i * width, offset, true);
      else view.setBigUint64(i * width, BigInt(offset), true);
    });
    assert.deepEqual((await f.decode(f.layout, [data, wide])).items.map((item) => item.value), f.values);
  }
  const change = (source, offset, value, word = false) => {
    const result = source.slice();
    const view = new DataView(result.buffer, result.byteOffset, result.byteLength);
    if (word) view.setUint32(offset, value, true);
    else view.setUint8(offset, value);
    return result;
  };
  const firstEnd = index[1];
  const padded = concatBytes([data.subarray(0, firstEnd), Uint8Array.of(0), data.subarray(firstEnd)]);
  new DataView(padded.buffer).setUint32(1, new DataView(data.buffer, data.byteOffset).getUint32(1, true) + 1, true);
  const paddedIndex = Uint8Array.from(index, (offset, i) => i === 0 ? offset : offset + 1);
  for (const buffers of [[data, index.subarray(1)], [data, change(index, 0, 1)],
    [data, change(index, 1, 255)], [data, change(index, index.length - 1, data.length - 1)],
    [data, change(index, 1, 2)], [change(data, 0, 255), index],
    [change(data, 1, 0xffff_ffff, true), index], [change(data, 9, 0xffff_ffff, true), index],
    [change(data, 13, 255), index], [padded, paddedIndex]]) {
    await assert.rejects(() => f.decode(f.layout, buffers), { lanceCode: 'CORRUPT_FILE' });
  }
});

test('reads 64-bit FullZip packed Struct row lengths', async () => {
  const f = await fixture();
  const [data, index] = f.buffers;
  const chunks = [];
  const offsets = [0];
  for (let row = 0; row < index.length - 1; row += 1) {
    const part = data.subarray(index[row], index[row + 1]);
    if (part[0] === 0) {
      const length = new Uint8Array(8);
      new DataView(length.buffer).setBigUint64(0, BigInt(new DataView(part.buffer, part.byteOffset).getUint32(1, true)), true);
      chunks.push(part.subarray(0, 1), length, part.subarray(5));
      offsets.push(offsets.at(-1) + part.length + 4);
    } else {
      chunks.push(part);
      offsets.push(offsets.at(-1) + part.length);
    }
  }
  const wide = concatBytes(chunks);
  const layout = replace(f.layout, 4, uint(4, 64n));
  const buffers = [wide, Uint8Array.from(offsets)];
  assert.deepEqual((await f.decode(layout, buffers)).items.map((item) => item.value), f.values);
  new DataView(wide.buffer, wide.byteOffset).setBigUint64(1, 1n << 63n, true);
  await assert.rejects(() => f.decode(layout, buffers), { lanceCode: 'CORRUPT_FILE' });
});

test('validates nested fixed PackedStruct widths', async () => {
  const f = await fixture();
  const outer = get(get(f.layout, 7).bytes, 13).bytes;
  const fields = readProtoFields(outer);
  const nested = get(fields[2].bytes, 1).bytes;
  const fixed = get(nested, 12).bytes;
  const invalid = replace(fixed, 1, uint(1, 16n));
  const nestedField = replace(fields[2].bytes, 1, bytes(1, bytes(12, invalid)));
  const restored = concatBytes(fields.map((field, index) => index === 2 ? bytes(1, nestedField) : field.encoded));
  const layout = replace(f.layout, 7, bytes(7, bytes(13, restored)));
  await assert.rejects(() => f.decode(layout), { lanceCode: 'CORRUPT_FILE' });
});
