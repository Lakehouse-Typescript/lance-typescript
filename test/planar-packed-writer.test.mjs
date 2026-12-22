import assert from 'node:assert/strict';
import { test } from 'node:test';
import { zstdCompressSync, zstdDecompressSync } from 'node:zlib';
import { writePrimitiveLanceFile } from '../dist/file/primitive-writer.js';
import { LanceFileReader } from '../dist/file/reader.js';
import { readProtoFields } from '../dist/protobuf/wire.js';
import { decodeLz4Block } from './helpers/lz4.mjs';

const encoder = new TextEncoder();
const metadata = (values) => new Map(Object.entries(values).map(([key, value]) =>
  [`lance-encoding:${key}`, encoder.encode(value)]));
const field = (id, parentId, name, kind, logicalType, settings = {}) =>
  ({ id, parentId, name, kind, logicalType, nullable: false, metadata: metadata(settings) });

function encodeRepeatedLz4(input) {
  assert.ok(input.length >= 25 && input.every((byte) => byte === input[0]));
  const bytes = [0x1f, input[0], 1, 0];
  let length = input.length - 25;
  while (length >= 255) { bytes.push(255); length -= 255; }
  bytes.push(length, 0x50, ...input.subarray(input.length - 5));
  return Uint8Array.from(bytes);
}

test('considers available codecs for large packed fields', async () => {
  const fields = [{ ...field(0, -1, 'packed', 'parent', 'struct', { packed: 'true' }), nullable: true },
    field(1, 0, 'text', 'leaf', 'string')];
  const values = [null, { text: 'a'.repeat(40000) }, { text: 'b'.repeat(40001) }];
  const calls = { lz4: 0, zstd: 0 };
  const file = writePrimitiveLanceFile({ version: { major: 2, minor: 3 },
    schema: { fields, metadata: new Map() }, columns: [{ fieldId: 0, values }],
    compressionEncoders: {
      lz4(input) { calls.lz4 += 1; return encodeRepeatedLz4(input); },
      zstd(input) { calls.zstd += 1; return zstdCompressSync(input); },
    } });
  assert.ok(calls.lz4 > 0 && calls.zstd > 0);
  const reader = await LanceFileReader.open(file, { enableUnstableFileVersion23: true,
    compressionCodecs: { lz4: decodeLz4Block, zstd: (data) => zstdDecompressSync(data) } });
  const decoded = [];
  for await (const value of reader.streamPackedStructColumn(0, [
    { name: 'text', logicalType: 'string', nullable: false },
  ], true)) decoded.push(value);
  assert.deepEqual(decoded, values);
});

test('writes planar packed Structs with nested tensors and variable fields', async () => {
  const fields = [
    { ...field(0, -1, 'packed', 'parent', 'struct', { packed: 'true' }), nullable: true },
    field(1, 0, 'constant', 'leaf', 'int32'),
    field(2, 0, 'nested', 'parent', 'struct'),
    field(3, 2, 'flag', 'leaf', 'bool'),
    field(4, 0, 'text', 'leaf', 'large_string', { compression: 'zstd' }),
    field(5, 0, 'bytes', 'leaf', 'binary'),
    field(6, 0, 'tensor', 'leaf', 'fixed_size_list:fixed_size_list:int32:4:2', { compression: 'zstd' }),
    field(7, 0, 'nulls', 'leaf', 'fixed_size_list:null:3'),
  ];
  const packedFields = [
    { name: 'constant', logicalType: 'int32', nullable: false },
    { name: 'nested', logicalType: 'struct', nullable: false, children: [
      { name: 'flag', logicalType: 'bool', nullable: false },
    ] },
    { name: 'text', logicalType: 'large_string', nullable: false },
    { name: 'bytes', logicalType: 'binary', nullable: false },
    { name: 'tensor', logicalType: 'fixed_size_list:fixed_size_list:int32:4:2', nullable: false },
    { name: 'nulls', logicalType: 'fixed_size_list:null:3', nullable: false },
  ];
  const row = (i) => ({
    constant: 42, nested: { flag: i % 2 === 0 },
    text: `shared words for compression ${'abc'.repeat(i % 9 + 1)} ${i % 5}`,
    bytes: Uint8Array.of(i % 5, 0, 255),
    tensor: [Array.from({ length: 4 }, (_, j) => i % 7 * 256 + j), [1, null, 3, 4]],
    nulls: [null, null, null],
  });
  for (const values of [
    [], [null, null], [row(0), null, row(1)],
    Array.from({ length: 64 }, (_, i) => i % 11 === 0 ? null : row(i)),
  ]) {
    const file = writePrimitiveLanceFile({
      version: { major: 2, minor: 3 }, schema: { fields, metadata: new Map() },
      columns: [{ fieldId: 0, values }], compressionEncoders: { zstd: zstdCompressSync },
    });
    const reader = await LanceFileReader.open(file, { enableUnstableFileVersion23: true,
      compressionCodecs: { zstd: (data, _size, maxOutputLength) =>
        zstdDecompressSync(data, maxOutputLength === undefined ? {} : { maxOutputLength }) } });
    const decoded = [];
    for await (const value of reader.streamPackedStructColumn(0, packedFields, true)) decoded.push(value);
    assert.deepEqual(decoded, values);
  }
});

test('writes packed tensors using their selected leaf codecs', async () => {
  const tag = (bytes, number) => readProtoFields(bytes).find((entry) => entry.number === number)?.bytes;
  const codecPath = (bytes) => {
    const variant = readProtoFields(bytes)[0];
    if (variant.number === 10) return [10, ...codecPath(tag(variant.bytes, 3))];
    if (variant.number === 11) return [11, ...codecPath(tag(variant.bytes, 2))];
    if (variant.number === 16) return [16, ...codecPath(tag(variant.bytes, 1))];
    return [variant.number];
  };
  const cases = [
    ['int32', [32], () => 42, [11, 3]],
    ['int32', [32], (i, j) => (i % 8 * 32 + j) * 256, [11, 20]],
    ['int32', [32], (i, j) => Math.floor((j + i % 3) / 8) * 100000, [11, 8]],
    ['null', [32], () => null, [11, 3]],
    ['int32', [4, 8], (i, j) => i * 32 + j + Math.floor(j / 8) * 100, [11, 11, 1]],
    ['int32', [32], (i, j) => i % 8 * 32 + j, [10, 16, 11, 1], true],
  ];
  for (const [scalar, dimensions, valueAt, expectedCodec, compressed] of cases) {
    const logicalType = [...dimensions].reverse().reduce((type, size) => `fixed_size_list:${type}:${size}`, scalar);
    const tensor = field(1, 0, 'tensor', 'leaf', logicalType, {
      'planar-codecs': 'current', ...(compressed ? { compression: 'zstd' } : {}),
    });
    tensor.metadata.set('lance:fixed-size-list-item-nullability',
      encoder.encode(dimensions.map(() => scalar === 'null' ? '1' : '0').join(',')));
    const shape = (row, sizes, offset = 0) => sizes.length === 1
      ? Array.from({ length: sizes[0] }, (_, index) => valueAt(row, offset + index))
      : Array.from({ length: sizes[0] }, (_, index) =>
        shape(row, sizes.slice(1), offset + index * sizes.slice(1).reduce((a, b) => a * b, 1)));
    const values = Array.from({ length: 32 }, (_, i) => i % 17 === 0 ? null : { tensor: shape(i, dimensions) });
    const fields = [
      { ...field(0, -1, 'packed', 'parent', 'struct', { packed: 'true' }), nullable: true }, tensor,
    ];
    const file = writePrimitiveLanceFile({ version: { major: 2, minor: 3 },
      schema: { fields, metadata: new Map() }, columns: [{ fieldId: 0, values }],
      compressionEncoders: { zstd: zstdCompressSync } });
    const reader = await LanceFileReader.open(file, { enableUnstableFileVersion23: true,
      compressionCodecs: { zstd: (data, _size, maxOutputLength) =>
        zstdDecompressSync(data, maxOutputLength === undefined ? {} : { maxOutputLength }) } });
    const page = (await reader.readColumn(0)).pages[0];
    const zipped = tag(tag(page.encoding.layoutPayload, 2), 2);
    const packed = tag(tag(zipped, 1), 13);
    const encoding = tag(tag(packed, 1), 1);
    assert.deepEqual(codecPath(encoding), expectedCodec, logicalType);
    const decoded = [];
    const itemNullability = dimensions.map(() => scalar === 'null');
    for await (const value of reader.streamPackedStructColumn(0, [
      { name: 'tensor', logicalType, nullable: false, fixedSizeListItemNullability: itemNullability },
    ], true)) decoded.push(value);
    assert.deepEqual(decoded, values, logicalType);
  }
});

test('round-trips bit-packed Boolean tensors inside nullable Structs', async () => {
  const fields = [
    { ...field(0, -1, 'packed', 'parent', 'struct', { packed: 'true' }), nullable: true },
    { ...field(1, 0, 'flags', 'leaf', 'fixed_size_list:bool:8'),
      metadata: new Map([['lance:fixed-size-list-item-nullability', encoder.encode('0')]]) },
  ];
  const values = Array.from({ length: 50 }, (_, row) => row % 9 === 0 ? null : {
    flags: Array.from({ length: 8 }, (_, column) => (row + column) % 3 === 0),
  });
  const file = writePrimitiveLanceFile({ version: { major: 2, minor: 3 },
    schema: { fields, metadata: new Map() }, columns: [{ fieldId: 0, values }] });
  const reader = await LanceFileReader.open(file, { enableUnstableFileVersion23: true });
  const actual = [];
  for await (const value of reader.streamPackedStructColumn(0, [
    { name: 'flags', logicalType: 'fixed_size_list:bool:8', nullable: false, fixedSizeListItemNullability: [false] },
  ], true)) actual.push(value);
  assert.deepEqual(actual, values);
});

test('reads fixed-width tensors alongside variable packed fields', async () => {
  const cases = [
    ['bool', 13, false, (row, col) => (row + col) % 3 === 0],
    ['bool', 13, true, (row, col) => (row + col) % 5 === 0 ? null : (row + col) % 3 === 0],
    ['int32', 8, false, (row, col) => row * 23457 + col * 9767],
    ['null', 8, true, () => null],
  ];
  for (const [scalar, size, nullable, valueAt] of cases) {
    const logicalType = `fixed_size_list:${scalar}:${size}`;
    const tensor = field(1, 0, 'tensor', 'leaf', logicalType);
    tensor.metadata.set('lance:fixed-size-list-item-nullability', encoder.encode(nullable ? '1' : '0'));
    const fields = [{ ...field(0, -1, 'packed', 'parent', 'struct', { packed: 'true' }), nullable: true },
      tensor, field(2, 0, 'text', 'leaf', 'string')];
    const values = Array.from({ length: 32 }, (_, row) => row % 17 === 0 ? null : {
      tensor: Array.from({ length: size }, (_, col) => valueAt(row, col)),
      text: `a${row}x`.repeat(row % 5 + 1),
    });
    const file = writePrimitiveLanceFile({ version: { major: 2, minor: 3 },
      schema: { fields, metadata: new Map() }, columns: [{ fieldId: 0, values }] });
    const reader = await LanceFileReader.open(file, { enableUnstableFileVersion23: true });
    const page = (await reader.readColumn(0)).pages[0];
    const tag = (bytes, number) => readProtoFields(bytes).find((entry) => entry.number === number)?.bytes;
    const packed = tag(tag(tag(tag(page.encoding.layoutPayload, 2), 2), 1), 13);
    assert.ok(readProtoFields(readProtoFields(packed)[0].bytes).some((entry) => entry.number === 2));
    const decoded = [];
    for await (const value of reader.streamPackedStructColumn(0, [
      { name: 'tensor', logicalType, nullable: false, fixedSizeListItemNullability: [nullable] },
      { name: 'text', logicalType: 'string', nullable: false },
    ], true)) decoded.push(value);
    assert.deepEqual(decoded, values, logicalType);
  }
});

test('round-trips fixed-length variable fields in packed Structs', async () => {
  const types = ['string', 'large_string', 'binary', 'large_binary'];
  const fields = [
    { ...field(0, -1, 'packed', 'parent', 'struct', { packed: 'true' }), nullable: true },
    ...types.map((type, i) => field(i + 1, 0, `value${i}`, 'leaf', type)),
  ];
  const values = Array.from({ length: 32 }, (_, i) => i % 13 === 0 ? null : ({
    value0: `é${String(i).padStart(4, '0')}`,
    value1: String(1000 + i),
    value2: Uint8Array.of(i, 0, 255),
    value3: Uint8Array.of(1, i, 2, 3),
  }));
  const file = writePrimitiveLanceFile({ version: { major: 2, minor: 3 },
    schema: { fields, metadata: new Map() }, columns: [{ fieldId: 0, values }] });
  const reader = await LanceFileReader.open(file, { enableUnstableFileVersion23: true });
  const tag = (bytes, number) => readProtoFields(bytes).find((entry) => entry.number === number)?.bytes;
  const page = (await reader.readColumn(0)).pages[0];
  const packed = tag(tag(tag(tag(page.encoding.layoutPayload, 2), 2), 1), 13);
  for (const [index, descriptor] of readProtoFields(packed).entries()) {
    const variable = tag(descriptor.bytes, 1);
    const offsets = tag(tag(variable, 2), 1);
    const flat = tag(offsets, 1);
    assert.equal(readProtoFields(flat)[0].integer, index === 1 || index === 3 ? 64n : 32n);
  }
  const actual = [];
  for await (const value of reader.streamPackedStructColumn(0, types.map((logicalType, i) =>
    ({ name: `value${i}`, logicalType, nullable: false })), true)) actual.push(value);
  assert.deepEqual(actual, values);
});

test('selects FSST for repeated text in packed Structs', async () => {
  const fields = [
    { ...field(0, -1, 'packed', 'parent', 'struct', { packed: 'true' }), nullable: true },
    field(1, 0, 'text', 'leaf', 'string'),
    field(2, 0, 'detail', 'leaf', 'large_string'),
  ];
  const values = Array.from({ length: 160 }, (_, i) => i % 23 === 0 ? null : ({
    text: `the quick brown fox jumps over the lazy dog ${i % 19} `.repeat(5),
    detail: `partition description for the current record ${i % 31} `.repeat(5),
  }));
  const file = writePrimitiveLanceFile({ version: { major: 2, minor: 3 },
    schema: { fields, metadata: new Map() }, columns: [{ fieldId: 0, values }] });
  const reader = await LanceFileReader.open(file, { enableUnstableFileVersion23: true });
  const tag = (bytes, number) => readProtoFields(bytes).find((entry) => entry.number === number)?.bytes;
  const page = (await reader.readColumn(0)).pages[0];
  const packed = tag(tag(tag(tag(page.encoding.layoutPayload, 2), 2), 1), 13);
  for (const descriptor of readProtoFields(packed)) {
    assert.equal(readProtoFields(tag(descriptor.bytes, 1))[0].number, 6);
  }
  const actual = [];
  for await (const value of reader.streamPackedStructColumn(0, [
    { name: 'text', logicalType: 'string', nullable: false },
    { name: 'detail', logicalType: 'large_string', nullable: false },
  ], true)) actual.push(value);
  assert.deepEqual(actual, values);
});

test('round-trips compressed scalar fields in packed Structs', async () => {
  const types = ['bool', 'int16', 'int32', 'int64', 'float', 'double'];
  const fields = [
    { ...field(0, -1, 'packed', 'parent', 'struct', { packed: 'true' }), nullable: true },
    ...types.map((type, i) => field(i + 1, 0, `value${i}`, 'leaf', type, { compression: 'zstd' })),
  ];
  const values = Array.from({ length: 32 }, (_, i) => i % 11 === 0 ? null : ({
    value0: i % 2 === 0, value1: i - 16, value2: i * 1000, value3: BigInt(i) << 40n,
    value4: i / 4, value5: i / 8,
  }));
  const file = writePrimitiveLanceFile({ version: { major: 2, minor: 3 },
    schema: { fields, metadata: new Map() }, columns: [{ fieldId: 0, values }],
    compressionEncoders: { zstd: zstdCompressSync } });
  const reader = await LanceFileReader.open(file, { enableUnstableFileVersion23: true,
    compressionCodecs: { zstd: (data, _size, maxOutputLength) =>
      zstdDecompressSync(data, maxOutputLength === undefined ? {} : { maxOutputLength }) } });
  const actual = [];
  for await (const value of reader.streamPackedStructColumn(0, types.map((logicalType, i) =>
    ({ name: `value${i}`, logicalType, nullable: false })), true)) actual.push(value);
  assert.deepEqual(actual, values);
});
