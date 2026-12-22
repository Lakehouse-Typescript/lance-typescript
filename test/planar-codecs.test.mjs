import assert from 'node:assert/strict';
import { test } from 'node:test';
import { zstdCompressSync, zstdDecompressSync, constants } from 'node:zlib';
import { writePrimitiveLanceFile } from '../dist/file/primitive-writer.js';
import { encodePcoFloatFile } from '../dist/file/pco-writer.js';
import { decodePrimitivePage } from '../dist/file/primitive-reader.js';
import { LanceFileReader } from '../dist/file/reader.js';
import { readProtoFields } from '../dist/protobuf/wire.js';
import { concatBytes, encodeProtoBytes, encodeProtoUint } from '../dist/protobuf/writer.js';

const encoder = new TextEncoder();
const encoders = { zstd: (input, level = 3) => zstdCompressSync(input, { params: { [constants.ZSTD_c_compressionLevel]: level } }) };
const codecs = { zstd: (input, _expected, maxOutputLength) => zstdDecompressSync(input, maxOutputLength === undefined ? {} : { maxOutputLength }) };

function input(cases, minor = 3) {
  return {
    version: { major: 2, minor }, compressionEncoders: encoders,
    schema: { metadata: new Map(), fields: cases.map(([type, , metadata = {}], id) => ({
      id, parentId: -1, name: `column_${id}`, kind: 'leaf', nullable: true, logicalType: type,
      metadata: new Map(Object.entries(metadata).map(([key, value]) => [`lance-encoding:${key}`, encoder.encode(value)])),
    })) },
    columns: cases.map(([, values], fieldId) => ({ fieldId, values })),
  };
}

async function collect(iterable) {
  const values = [];
  for await (const value of iterable) values.push(value);
  return values;
}

function valuePlane(page) {
  const plane = readProtoFields(page.encoding.layoutPayload).find((field) => field.number === 2).bytes;
  const variant = readProtoFields(plane)[0];
  if (variant.number !== 1) return { kind: variant.number };
  const compression = readProtoFields(variant.bytes).find((field) => field.number === 1)?.bytes;
  return { kind: 1, compression: compression === undefined ? undefined : readProtoFields(compression)[0].number };
}

async function roundTrip(cases, minor = 3) {
  const reader = await LanceFileReader.open(writePrimitiveLanceFile(input(cases, minor)), {
    enableUnstableFileVersion23: minor === 3, compressionCodecs: codecs,
  });
  for (const [index, [type, expected]] of cases.entries()) {
    const rows = type.startsWith('fixed_size_list:')
      ? reader.streamFixedSizeListColumn(index, type) : reader.streamPrimitiveColumn(index, type);
    assert.deepEqual(await collect(rows), expected, type);
  }
  return reader;
}

test('round-trips chunk boundaries, scalar compression, and repeated values', async () => {
  const count = 2057;
  const cases = [
    ['int32', Array.from({ length: count }, (_, i) => i % 29 === 0 ? null : i * 3 + (i % 4))],
    ['uint64', Array.from({ length: count }, (_, i) => BigInt(i) * 1001n)],
    ['int32', Array.from({ length: count }, (_, i) => Math.floor(i / 40) % 7)],
    ['float', Array.from({ length: count }, (_, i) => i % 31 === 0 ? null : Math.fround((i % 997) / 100)), { alp: 'on' }],
    ['double', Array.from({ length: count }, (_, i) => (i % 13) / 10), { bss: 'on', compression: 'zstd', 'compression-level': '4' }],
    ['string', Array.from({ length: count }, (_, i) => i % 17 === 0 ? null : `shared prefix ${i % 17} ${'abc'.repeat(i % 5)}`), { compression: 'fsst' }],
    ['large_binary', Array.from({ length: count }, (_, i) => Uint8Array.from(Buffer.from(`payload ${i % 11} ${'repeat'.repeat(i % 9)}`))), { compression: 'zstd' }],
  ];
  const reader = await roundTrip(cases);
  assert.equal(reader.numRows, BigInt(count));
  const planes = await Promise.all(cases.map(async (_, index) => valuePlane((await reader.readColumn(index)).pages[0])));
  assert.ok(planes.every((plane) => plane.kind >= 1 && plane.kind <= 4));
});

test('round-trips Pcodec scalar and tensor pages', async () => {
  const count = 1025;
  const cases = [
    ['float', Array.from({ length: count }, (_, i) => i % 37 === 0 ? null : Math.fround(Math.sin(i / 19) * 10)),
      { compression: 'pcodec', 'compression-level': '4' }],
    ['double', Array.from({ length: count }, (_, i) => Math.sin(i / 23) + i / 1000),
      { compression: 'pcodec', 'compression-level': '4' }],
    ['fixed_size_list:float:4', Array.from({ length: count }, (_, i) => i % 41 === 0 ? null :
      Array.from({ length: 4 }, (_, j) => Math.fround(Math.sin(i / 13 + j) / 3))),
    { compression: 'pcodec', 'compression-level': '4' }],
  ];
  const reader = await roundTrip(cases);
  assert.equal(valuePlane((await reader.readColumn(0)).pages[0]).compression, 18);
});

test('writes multiple Pcodec chunks across the byte limit', async () => {
  const values = Array.from({ length: 8193 }, (_, index) =>
    index % 79 === 0 ? null : Math.fround(Math.sin(index / 13)));
  const reader = await roundTrip([['float', values, { compression: 'pcodec', 'compression-level': '4' }]]);
  const page = (await reader.readColumn(0)).pages[0];
  assert.equal(valuePlane(page).compression, 18);
  const [metadata] = await reader.readPageBuffers(0, 0);
  const words = new DataView(metadata.buffer, metadata.byteOffset, metadata.byteLength);
  assert.equal(metadata.byteLength, 8);
  assert.equal(words.getUint32(0, true) & 15, 13);
  assert.equal(words.getUint32(4, true) & 15, 0);
});

test('writes constant floating-point pages with Pcodec metadata', async () => {
  const cases = ['halffloat', 'float', 'double'].map((type) => [
    type, Array(2049).fill(-1.25), { compression: 'pcodec' },
  ]);
  const reader = await roundTrip(cases);
  for (const [index] of cases.entries()) {
    const pages = (await reader.readColumn(index)).pages;
    assert.ok(pages.length > 0);
    for (const page of pages) {
      assert.equal(valuePlane(page).kind, 3);
      assert.equal(page.buffers.length, 0);
    }
  }
});

test('reads Pcodec dictionaries for scalar and tensor values', async () => {
  const count = 256;
  const cases = [
    ['float', Array.from({ length: count }, (_, i) => Math.fround(Math.sin(i % 7) * 10))],
    ['double', Array.from({ length: count }, (_, i) => Math.sin(i % 7) * 10)],
    ['fixed_size_list:float:4', Array.from({ length: count }, (_, i) =>
      Array.from({ length: 4 }, (_, j) => Math.fround(Math.sin(i % 7 + j) * 10)))],
  ];
  const fixture = input(cases.map(([type, values]) => [type, values,
    type.startsWith('fixed_size_list:') ? { 'planar-codecs': 'current' } : {}]));
  const reader = await LanceFileReader.open(writePrimitiveLanceFile(fixture), {
    enableUnstableFileVersion23: true, compressionCodecs: codecs,
  });
  const get = (bytes, tag) => readProtoFields(bytes).find((field) => field.number === tag);
  const replace = (bytes, tag, value) => concatBytes(readProtoFields(bytes).map((field) =>
    field.number === tag ? encodeProtoBytes(tag, value) : field.encoded));
  for (const [index, [type, expected]] of cases.entries()) {
    const page = (await reader.readColumn(index)).pages[0];
    const buffers = await reader.readPageBuffers(index, 0);
    const layout = page.encoding.layoutPayload;
    let plane = get(layout, 2).bytes;
    let chunked = get(plane, 1).bytes;
    const dictionary = get(chunked, 3).bytes;
    const valuesEncoding = dictionary;
    const items = Number(get(chunked, 4).integer);
    const width = type === 'double' ? 64 : 32;
    const dimension = index === 2 ? 4 : 1;
    assert.equal(buffers.at(-1).byteLength, items * dimension * width / 8);
    let encoded = encodePcoFloatFile(buffers.at(-1), width, items, dimension, 4);
    let compression = encodeProtoBytes(18, encodeProtoBytes(1, valuesEncoding));
    if (index === 1) {
      compression = encodeProtoBytes(10, concatBytes([
        encodeProtoBytes(1, encodeProtoUint(1, 2n)), encodeProtoBytes(3, compression),
      ]));
      const compressed = zstdCompressSync(encoded);
      const framed = new Uint8Array(8 + compressed.byteLength);
      new DataView(framed.buffer).setBigUint64(0, BigInt(encoded.byteLength), true);
      framed.set(compressed, 8);
      encoded = framed;
    }
    chunked = replace(chunked, 3, compression);
    plane = replace(plane, 1, chunked);
    const modified = { ...page, encoding: { ...page.encoding, layoutPayload: replace(layout, 2, plane) } };
    const dictionaryReader = {
      version: reader.version,
      materializedPageRowCount: reader.materializedPageRowCount.bind(reader),
      decompressBuffer: reader.decompressBuffer.bind(reader),
      readPageBuffers: async () => [...buffers.slice(0, -1), encoded],
    };
    assert.deepEqual(await decodePrimitivePage(dictionaryReader, index, 0, modified, type), expected);
  }
});

test('reads run-length encoded fixed-size list frames', async () => {
  const flat = (bits) => encodeProtoBytes(1, encodeProtoUint(1, BigInt(bits)));
  const decode = async (lengthBits, frames, type = 'fixed_size_list:int32:8') => {
    const rle = encodeProtoBytes(8, concatBytes([
      encodeProtoBytes(1, flat(32)), encodeProtoBytes(2, flat(lengthBits)),
    ]));
    const list = encodeProtoBytes(11, concatBytes([encodeProtoUint(1, 8n), encodeProtoBytes(2, rle)]));
    const zipped = concatBytes([
      encodeProtoBytes(1, list), encodeProtoUint(3, BigInt(frames[0].byteLength * 8)),
      encodeProtoUint(5, BigInt(frames.length)), encodeProtoUint(6, BigInt(frames.length)),
    ]);
    const layout = concatBytes([
      encodeProtoBytes(1, encodeProtoBytes(1, encodeProtoUint(1, 1n))),
      encodeProtoBytes(2, encodeProtoBytes(2, zipped)),
    ]);
    const page = { numRows: BigInt(frames.length), priority: 0n, buffers: [{}],
      encoding: { layout: 'planar', location: { kind: 'direct' }, layoutPayload: layout } };
    const reader = { version: { major: 2, minor: 3 }, materializedPageRowCount: Number,
      readPageBuffers: async () => [concatBytes(frames)] };
    return decodePrimitivePage(reader, 0, 0, page, type);
  };
  for (const bits of [8, 16, 32]) {
    const frames = [[1, 2, 3], [-4, 10, 4], [100, 200, 1]].map(([a, b, firstLength]) => {
      const width = bits / 8;
      const frame = new Uint8Array(16 + 2 * width);
      const view = new DataView(frame.buffer);
      view.setBigUint64(0, 8n, true);
      view.setInt32(8, a, true);
      view.setInt32(12, b, true);
      for (const [index, length] of [firstLength, 8 - firstLength].entries()) {
        const offset = 16 + index * width;
        if (bits === 8) view.setUint8(offset, length);
        else if (bits === 16) view.setUint16(offset, length, true);
        else view.setUint32(offset, length, true);
      }
      return frame;
    });
    assert.deepEqual(await decode(bits, frames), [
      [1, 1, 1, 2, 2, 2, 2, 2], [-4, -4, -4, -4, 10, 10, 10, 10], [100, 200, 200, 200, 200, 200, 200, 200],
    ]);
    const invalid = frames[0].slice();
    invalid.fill(0, 16, 16 + bits / 8);
    await assert.rejects(() => decode(bits, [invalid]), { lanceCode: 'CORRUPT_FILE' });
  }
});

test('reads sparse indexed strings and binary values', async () => {
  const bytes = (tag, value) => encodeProtoBytes(tag, value);
  const uint = (tag, value) => encodeProtoUint(tag, BigInt(value));
  const flat = (bits) => bytes(1, uint(1, bits));
  const words = (values, bits) => {
    const result = new Uint8Array(values.length * bits / 8);
    const view = new DataView(result.buffer);
    values.forEach((value, index) => bits === 32
      ? view.setUint32(index * 4, value, true) : view.setBigUint64(index * 8, BigInt(value), true));
    return result;
  };
  const variable = (bits) => bytes(2, bytes(1, bytes(1, uint(1, bits))));
  for (const [type, bits, binary] of [['string', 32, false], ['large_string', 64, false],
    ['binary', 32, true], ['large_binary', 64, true]]) {
    for (const meaning of [1, 2]) {
      const validity = concatBytes([uint(1, meaning), bytes(2, flat(64)), uint(3, 2)]);
      const structure = bytes(2, bytes(1, bytes(1, validity)));
      const items = concatBytes([bytes(1, variable(bits)), uint(4, bits), uint(5, 2), uint(6, 2)]);
      const indexed = concatBytes([bytes(1, flat(32)), bytes(2, items)]);
      const layout = concatBytes([bytes(1, structure), bytes(2, bytes(5, indexed))]);
      const strings = ['apple', 'pear'];
      const data = strings.map((value) => {
        const payload = encoder.encode(value);
        return concatBytes([words([payload.length], bits), payload]);
      });
      const indices = words([0, 0, 1, 0, 1], 32);
      const positions = meaning === 1 ? [1, 4] : [0, 2];
      const buffers = [indices, concatBytes(data), words([0, data[0].length, data[0].length + data[1].length], bits),
        words(positions, 64)];
      const page = { numRows: 5n, priority: 0n, buffers: buffers.map(() => ({})),
        encoding: { layout: 'planar', location: { kind: 'direct' }, layoutPayload: layout } };
      const reader = { version: { major: 2, minor: 3 }, materializedPageRowCount: Number,
        readPageBuffers: async () => buffers };
      const values = await decodePrimitivePage(reader, 0, 0, page, type);
      const expected = ['apple', null, 'pear', 'apple', null];
      if (meaning === 2) expected.splice(0, 5, 'apple', null, 'pear', null, null);
      assert.deepEqual(values, expected.map((value) => value === null || !binary ? value : encoder.encode(value)));
      indices[0] = 2;
      await assert.rejects(() => decodePrimitivePage(reader, 0, 0, page, type), { lanceCode: 'CORRUPT_FILE' });
    }
  }
});

test('round-trips integer axis deltas and nullable float tensors', async () => {
  const count = 1025;
  const cases = [
    ['fixed_size_list:fixed_size_list:int32:4:2', Array.from({ length: count }, (_, i) =>
      Array.from({ length: 2 }, (_, j) => Array.from({ length: 4 }, (_, k) => i * 8 + j * 4 + k))),
    { 'axis-delta': 'on:1', compression: 'zstd' }],
    ['fixed_size_list:float:4', Array.from({ length: count }, (_, i) => i % 19 === 0 ? null :
      Array.from({ length: 4 }, (_, j) => (i + j) % 13 === 0 ? null : Math.fround((i % 100 + j) / 10))),
    { alp: 'on', bss: 'on', compression: 'zstd' }],
  ];
  await roundTrip(cases);
});

test('round-trips dense tensors with byte-stream split enabled', async () => {
  const count = 513;
  const cases = ['halffloat', 'float', 'double', 'int32'].map((type) => [
    `fixed_size_list:${type}:8`,
    Array.from({ length: count }, (_, row) => Array.from({ length: 8 }, (_, column) => {
      const value = Math.sin(row / 17 + column) * 8;
      if (type === 'int32') return Math.round(value * 100);
      if (type === 'halffloat') return Math.round(value * 8) / 8;
      return type === 'float' ? Math.fround(value) : value;
    })),
    { bss: 'on', compression: 'zstd' },
  ]);
  await roundTrip(cases);
});

test('round-trips stable compressed variable and fixed-size rows', async () => {
  const cases = [
    ['string', Array.from({ length: 64 }, (_, i) => i % 7 === 0 ? null : `prefix ${i % 5} ${'abc'.repeat(20)}`), { compression: 'zstd' }],
    ['fixed_size_list:int32:16', Array.from({ length: 64 }, (_, i) => i % 7 === 0 ? null :
      Array.from({ length: 16 }, (_, j) => j === 5 ? null : i + j)), { compression: 'zstd' }],
  ];
  await roundTrip(cases, 2);
});

for (const minor of [1, 2]) {
  test(`round-trips stable ByteStreamSplit scalars in Lance 2.${minor}`, async () => {
    const count = 1025;
    const cases = [
      ['int32', Array.from({ length: count }, (_, i) => i % 13 === 0 ? null : i * 71 - 30000), { bss: 'on' }],
      ['float', Array.from({ length: count }, (_, i) => i % 19 === 0 ? null : Math.fround(Math.sin(i / 17))), { bss: 'on' }],
      ['double', Array.from({ length: count }, (_, i) => i % 23 === 0 ? null : Math.cos(i / 31)), { bss: 'on' }],
    ];
    const reader = await roundTrip(cases, minor);
    for (const [index] of cases.entries()) {
      const page = (await reader.readColumn(index)).pages[0];
      const miniBlock = readProtoFields(page.encoding.layoutPayload).find((field) => field.number === 1).bytes;
      const values = readProtoFields(miniBlock).find((field) => field.number === 3).bytes;
      assert.equal(readProtoFields(values)[0].number, 9);
    }
  });
}

test('round-trips compressed fixed-length variable values with sparse nulls', async () => {
  const values = Array.from({ length: 96 }, (_, index) => index % 11 === 0 ? null
    : 'shared text '.repeat(12) + String(index).padStart(3, '0'));
  const repeated = values.map((value, index) => value === null ? null : value.slice(0, -3) + String(index % 4).padStart(3, '0'));
  const binary = values.map((value) => value === null ? null : encoder.encode(value));
  await roundTrip([
    ['string', values, { compression: 'zstd' }],
    ['large_string', repeated, { compression: 'zstd' }],
    ['binary', binary, { compression: 'zstd' }],
  ], 3);
});

test('writes all-valid planar layers for non-nullable scalar columns', async () => {
  const count = 257;
  const cases = [
    ['int32', Array.from({ length: count }, (_, i) => i * 3 - 100)],
    ['bool', Array.from({ length: count }, (_, i) => i % 3 === 0)],
    ['string', Array.from({ length: count }, (_, i) => `value-${i % 11}`)],
    ['int64', new Array(count).fill(42n)],
    ['float', Array.from({ length: count }, (_, i) => Math.fround(Math.sin(i / 13))), { compression: 'pcodec' }],
  ];
  const base = input(cases);
  for (const field of base.schema.fields) field.nullable = false;
  const reader = await LanceFileReader.open(writePrimitiveLanceFile(base), {
    enableUnstableFileVersion23: true, compressionCodecs: codecs,
  });
  for (const [index, [type, expected]] of cases.entries()) {
    const page = (await reader.readColumn(index)).pages[0];
    const structure = readProtoFields(page.encoding.layoutPayload).find((field) => field.number === 1).bytes;
    const dense = readProtoFields(structure).find((field) => field.number === 1).bytes;
    assert.deepEqual(readProtoFields(dense).map((field) => field.integer), [1n], type);
    const values = readProtoFields(readProtoFields(page.encoding.layoutPayload)
      .find((field) => field.number === 2).bytes)[0];
    if (values.number === 1 || values.number === 2) {
      const levels = readProtoFields(values.bytes).find((field) => field.number === 2);
      assert.ok(levels, `${type} has dense levels`);
      assert.equal(levels.bytes.length, 0, `${type} has no level streams`);
    }
    assert.deepEqual(await collect(reader.streamPrimitiveColumn(index, type)), expected, type);
  }
});

test('validates codec metadata and tensor axes', () => {
  const invalid = [
    ['float', { compression: 'pcodec', 'compression-level': '13' }],
    ['int32', { compression: 'pcodec' }],
    ['float', { alp: 'sometimes' }],
    ['int32', { bss: 'sometimes' }],
    ['int32', { 'axis-delta': 'on:0' }],
    ['fixed_size_list:int32:4', { 'axis-delta': 'on:1' }],
    ['fixed_size_list:float:4', { 'axis-delta': 'on:0' }],
    ['string', { compression: 'lz4', 'compression-level': '2' }],
    ['string', { compression: 'zstd', 'compression-level': '23' }],
    ['int32', { 'dict-values-compression': 'none', 'dict-values-compression-level': '1' }],
  ];
  for (const [type, metadata] of invalid) {
    assert.throws(() => writePrimitiveLanceFile(input([[type, [null], metadata]])), { name: 'LanceError' }, type);
  }
});
