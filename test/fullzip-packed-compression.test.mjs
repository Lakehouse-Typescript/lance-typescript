import assert from 'node:assert/strict';
import { test } from 'node:test';
import { zstdCompressSync, zstdDecompressSync } from 'node:zlib';
import { writePrimitiveLanceFile } from '../dist/file/primitive-writer.js';
import { LanceFileReader } from '../dist/file/reader.js';
import { readProtoFields } from '../dist/protobuf/wire.js';

const encoder = new TextEncoder();
const field = (id, parentId, name, kind, logicalType, metadata = {}) => ({
  id, parentId, name, kind, logicalType, nullable: id === 0,
  metadata: new Map(Object.entries(metadata).map(([key, value]) => [`lance-encoding:${key}`, encoder.encode(value)])),
});
const tag = (value, number) => readProtoFields(value).find((entry) => entry.number === number)?.bytes;

test('compresses FullZip packed Struct children and nested tensor frames', async () => {
  const fields = [
    field(0, -1, 'packed', 'parent', 'struct', { packed: 'true' }),
    field(1, 0, 'nested', 'parent', 'struct'),
    field(2, 1, 'text', 'leaf', 'string', { compression: 'zstd', 'compression-level': '3' }),
    field(3, 0, 'tensor', 'leaf', 'fixed_size_list:int32:64', { compression: 'zstd' }),
    field(4, 1, 'tensor', 'leaf', 'fixed_size_list:int32:32', { compression: 'zstd' }),
  ];
  const values = Array.from({ length: 32 }, (_, row) => row % 7 === 0 ? null : ({
    nested: { text: `row ${row} ${'repeated text '.repeat(80)}`,
      tensor: Array.from({ length: 32 }, (_, col) => row - col % 3) },
    tensor: Array.from({ length: 64 }, (_, col) => row % 4 + col % 2),
  }));
  const file = writePrimitiveLanceFile({ version: { major: 2, minor: 2 },
    schema: { fields, metadata: new Map() }, columns: [{ fieldId: 0, values }],
    compressionEncoders: { zstd: zstdCompressSync } });
  const reader = await LanceFileReader.open(file, { compressionCodecs: { zstd: (data, _size, maxOutputLength) =>
    zstdDecompressSync(data, maxOutputLength === undefined ? {} : { maxOutputLength }) } });
  const page = (await reader.readColumn(0)).pages[0];
  const packed = tag(tag(tag(page.encoding.layoutPayload, 3), 7), 13);
  const children = readProtoFields(packed).map((entry) => tag(entry.bytes, 1));
  const nested = tag(children[0], 13);
  const text = tag(readProtoFields(nested)[0].bytes, 1);
  const nestedTensor = tag(readProtoFields(nested)[1].bytes, 1);
  assert.ok(tag(text, 10), 'nested text uses General compression');
  assert.ok(tag(nestedTensor, 10), 'nested tensor uses General compression');
  assert.ok(tag(children[1], 10), 'tensor uses General compression');
  const decoded = [];
  for await (const value of reader.streamPackedStructColumn(0, [
    { name: 'nested', logicalType: 'struct', nullable: false, children: [
      { name: 'text', logicalType: 'string', nullable: false },
      { name: 'tensor', logicalType: 'fixed_size_list:int32:32', nullable: false },
    ] },
    { name: 'tensor', logicalType: 'fixed_size_list:int32:64', nullable: false },
  ], true)) decoded.push(value);
  assert.deepEqual(decoded, values);
});

test('indexes large packed Struct pages with 32-bit row offsets', async () => {
  const fields = [
    field(0, -1, 'packed', 'parent', 'struct', { packed: 'true' }),
    field(1, 0, 'payload', 'leaf', 'binary'),
  ];
  let seed = 12345678;
  const nextByte = () => {
    seed ^= seed << 13;
    seed ^= seed >>> 17;
    seed ^= seed << 5;
    return seed & 255;
  };
  const values = Array.from({ length: 80 }, (_, row) => row % 17 === 0 ? null :
    { payload: Uint8Array.from({ length: 1024 }, nextByte) });
  const file = writePrimitiveLanceFile({
    version: { major: 2, minor: 2 }, schema: { fields, metadata: new Map() },
    columns: [{ fieldId: 0, values }],
  });
  const reader = await LanceFileReader.open(file);
  const [data, offsets] = await reader.readPageBuffers(0, 0);
  assert.ok(data.length > 65535);
  assert.equal(offsets.length, (values.length + 1) * 4);
  const index = new DataView(offsets.buffer, offsets.byteOffset, offsets.byteLength);
  assert.equal(index.getUint32(0, true), 0);
  assert.equal(index.getUint32(values.length * 4, true), data.length);
  const decoded = [];
  for await (const value of reader.streamPackedStructColumn(0, [
    { name: 'payload', logicalType: 'binary', nullable: false },
  ], true)) decoded.push(value);
  assert.deepEqual(decoded, values);
});

test('rejects nullable Boolean tensor items in FullZip packed Structs', () => {
  const tensor = field(1, 0, 'flags', 'leaf', 'fixed_size_list:bool:16');
  tensor.metadata.set('lance:fixed-size-list-item-nullability', encoder.encode('1'));
  const fields = [field(0, -1, 'packed', 'parent', 'struct', { packed: 'true' }), tensor];
  const values = Array.from({ length: 32 }, (_, row) => row % 7 === 0 ? null : ({
    flags: Array.from({ length: 16 }, (_, column) => (row + column) % 5 === 0 ? null : (row + column) % 3 === 0),
  }));
  assert.throws(() => writePrimitiveLanceFile({ version: { major: 2, minor: 2 },
    schema: { fields, metadata: new Map() }, columns: [{ fieldId: 0, values }] }),
  { lanceCode: 'UNSUPPORTED_FEATURE' });
});
