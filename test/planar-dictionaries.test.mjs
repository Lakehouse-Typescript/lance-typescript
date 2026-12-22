import assert from 'node:assert/strict';
import { test } from 'node:test';
import { zstdCompressSync, zstdDecompressSync } from 'node:zlib';
import { compressLanceBuffer, decompressLanceBuffer } from '../dist/file/compression.js';
import { createFsstEncoder } from '../dist/file/fsst.js';
import { decodePrimitivePage } from '../dist/file/primitive-reader.js';
import { writePrimitiveLanceFile } from '../dist/file/primitive-writer.js';
import { LanceFileReader } from '../dist/file/reader.js';
import { readProtoFields } from '../dist/protobuf/wire.js';
import { concatBytes, encodeProtoBytes as bytes, encodeProtoUint as uint } from '../dist/protobuf/writer.js';

const field = (data, tag) => readProtoFields(data).find((item) => item.number === tag);
const replace = (data, tag, value) => concatBytes(readProtoFields(data).map((item) =>
  item.number === tag ? bytes(tag, value) : item.encoded));
const flat = (width) => bytes(1, uint(1, BigInt(width)));
const compression = { zstd: (value, _expected, maxOutputLength) =>
  zstdDecompressSync(value, maxOutputLength === undefined ? {} : { maxOutputLength }) };

function ints(values, width = 32) {
  const result = new Uint8Array(values.length * width / 8);
  const view = new DataView(result.buffer);
  values.forEach((value, index) => {
    if (width === 8) view.setUint8(index, value);
    else if (width === 16) view.setUint16(index * 2, value, true);
    else view.setUint32(index * 4, value >>> 0, true);
  });
  return result;
}

async function dictionaryFixture(type, expected) {
  const input = {
    version: { major: 2, minor: 3 },
    schema: { metadata: new Map(), fields: [{ id: 0, parentId: -1, name: 'tensor', kind: 'leaf',
      nullable: true, logicalType: type, metadata: new Map(type.startsWith('fixed_size_list:') ? [
        ['lance-encoding:planar-codecs', new TextEncoder().encode('current')],
      ] : []) }] },
    columns: [{ fieldId: 0, values: expected }],
  };
  const reader = await LanceFileReader.open(writePrimitiveLanceFile(input), { enableUnstableFileVersion23: true });
  const page = (await reader.readColumn(0)).pages[0];
  const buffers = await reader.readPageBuffers(0, 0);
  const layout = page.encoding.layoutPayload;
  const plane = field(layout, 2).bytes;
  const chunked = field(plane, 1).bytes;
  const dictionary = field(chunked, 3).bytes;
  const count = Number(field(chunked, 4).integer);
  const indicesChunk = concatBytes(readProtoFields(chunked)
    .filter((item) => item.number !== 3 && item.number !== 4).map((item) => item.encoded));
  const indicesPage = { ...page, buffers: page.buffers.slice(0, -1),
    encoding: { ...page.encoding, layoutPayload: replace(layout, 2, bytes(1, indicesChunk)) } };
  const mock = (data) => ({ version: reader.version, materializedPageRowCount: reader.materializedPageRowCount.bind(reader),
    decompressBuffer: (scheme, value, size) => decompressLanceBuffer(compression, scheme, value, size),
    readPageBuffers: async () => data });
  const indices = await decodePrimitivePage(mock(buffers.slice(0, -1)), 0, 0, indicesPage, 'uint32');
  const items = new Array(count);
  indices.forEach((index, row) => {
    if (items[index] === undefined) items[index] = expected[row];
    else assert.deepEqual(items[index], expected[row]);
  });
  assert.ok(Array.from(items).every((item) => item !== undefined));
  const decode = async (encoding, itemBytes, modern = false, logicalType = type) => {
    const newChunk = modern
      ? concatBytes([
        ...readProtoFields(chunked).filter((item) => ![3, 4, 5, 6].includes(item.number)).map((item) => item.encoded),
        bytes(3, concatBytes([bytes(1, encoding), uint(2, BigInt(count))])),
        uint(4, field(chunked, 5).integer), uint(5, field(chunked, 6).integer),
      ])
      : replace(chunked, 3, encoding);
    const newPage = { ...page, encoding: { ...page.encoding, layoutPayload: replace(layout, 2, bytes(1, newChunk)) } };
    return decodePrimitivePage(mock([...buffers.slice(0, -1), itemBytes]), 0, 0, newPage, logicalType);
  };
  assert.deepEqual(await decode(dictionary, buffers.at(-1)), expected);
  assert.deepEqual(await decode(dictionary, buffers.at(-1), true), expected);
  return { items, decode };
}

test('reads small scalar dictionary values in flat and split encodings', async () => {
  const expected = Array.from({ length: 512 }, (_, index) => (index % 17) * 128);
  const { items, decode } = await dictionaryFixture('int32', expected);
  const general = (child) => bytes(10, concatBytes([bytes(1, uint(1, 2n)), bytes(3, child)]));
  const cases = [
    ['int8', 8, (value) => value - 8, (value) => value - 8],
    ['uint8', 8, (value) => value + 128, (value) => value + 128],
    ['int16', 16, (value) => value - 8, (value) => value - 8],
    ['uint16', 16, (value) => value + 32768, (value) => value + 32768],
    ['halffloat', 16, (value) => 0x3c00 + value, (value) => 1 + value / 1024],
  ];
  for (const [type, width, encode, convert] of cases) {
    const raw = ints(items.map((value) => encode(value / 128)), width);
    const variants = [[flat(width), raw]];
    if (width === 16) {
      const split = Uint8Array.from({ length: raw.length }, (_, i) => raw[(i % items.length) * 2 + Math.floor(i / items.length)]);
      variants.push([bytes(9, uint(1, 16n)), split]);
    }
    for (const [encoding, payload] of variants) {
      assert.deepEqual(await decode(encoding, payload, false, type), expected.map((value) => convert(value / 128)), type);
      const compressed = compressLanceBuffer({ zstd: zstdCompressSync }, 'zstd', payload);
      assert.deepEqual(await decode(general(encoding), compressed, true, type), expected.map((value) => convert(value / 128)), type);
    }
  }
  const booleanBytes = new Uint8Array(Math.ceil(items.length / 8));
  items.forEach((value, index) => { if ((value / 128) % 2) booleanBytes[index >> 3] |= 1 << (index & 7); });
  assert.deepEqual(await decode(flat(1), booleanBytes, false, 'bool'), expected.map((value) => (value / 128) % 2 !== 0));
  const constant = bytes(3, bytes(1, Uint8Array.of(1)));
  assert.deepEqual(await decode(constant, new Uint8Array(), false, 'bool'), expected.map(() => true));
});

test('reads constant variable dictionary values', async () => {
  const expected = Array.from({ length: 512 }, (_, index) => (index % 17) * 128);
  const { decode } = await dictionaryFixture('int32', expected);
  const value = new TextEncoder().encode('éclair');
  const constant = bytes(3, bytes(1, value));
  for (const [type, result] of [['string', 'éclair'], ['large_string', 'éclair'], ['binary', value], ['large_binary', value]]) {
    assert.deepEqual(await decode(constant, new Uint8Array(), false, type), expected.map(() => result), type);
  }
});

test('reads fixed-size dictionary items with several leaf encodings', async () => {
  const type = 'fixed_size_list:int32:8';
  const expected = Array.from({ length: 512 }, (_, i) =>
    [...new Array(4).fill((i % 17) * 128), ...new Array(4).fill((i % 17) * 128 + 100)]);
  const { items, decode } = await dictionaryFixture(type, expected);
  const list = (leaf) => bytes(11, concatBytes([uint(1, 8n), bytes(2, leaf)]));
  const split = (row) => {
    const raw = ints(row);
    return Uint8Array.from({ length: raw.length }, (_, i) => raw[(i % row.length) * 4 + Math.floor(i / row.length)]);
  };
  const rle = bytes(8, concatBytes([bytes(1, flat(32)), bytes(2, flat(8))]));
  const runValues = [];
  const runLengths = [];
  for (const value of items.flat()) {
    if (runValues.at(-1) === value) runLengths[runLengths.length - 1] += 1;
    else { runValues.push(value); runLengths.push(1); }
  }
  const runBytes = ints(runValues);
  const rleFrame = concatBytes([ints([runBytes.length, 0]), runBytes, ints(runLengths, 8)]);
  const delta = bytes(16, concatBytes([bytes(1, list(flat(32))), uint(2, 8n), uint(3, 1n)]));
  const variants = [
    [list(flat(32)), concatBytes(items.map((row) => ints(row)))],
    [list(bytes(9, uint(1, 32n))), concatBytes(items.map(split))],
    [list(rle), rleFrame],
    [delta, concatBytes(items.map((row) => ints(row.map((value, index) => index === 0 ? value : value - row[index - 1]))))],
  ];
  for (const [encoding, payload] of variants) {
    for (const compressed of [false, true]) {
      const itemEncoding = compressed
        ? bytes(10, concatBytes([bytes(1, uint(1, 2n)), bytes(3, encoding)])) : encoding;
      const itemBytes = compressed ? compressLanceBuffer({ zstd: zstdCompressSync }, 'zstd', payload) : payload;
      assert.deepEqual(await decode(itemEncoding, itemBytes), expected);
    }
  }
});

test('reads scalar dictionary items with flat, split, run-length, and constant encodings', async () => {
  const expected = Array.from({ length: 512 }, (_, i) => (i % 17) * 128);
  const { items, decode } = await dictionaryFixture('int32', expected);
  const raw = ints(items);
  const split = Uint8Array.from({ length: raw.length }, (_, i) => raw[(i % items.length) * 4 + Math.floor(i / items.length)]);
  const rle = bytes(8, concatBytes([bytes(1, flat(32)), bytes(2, flat(8))]));
  const rleBytes = concatBytes([ints([raw.length, 0]), raw, ints(new Array(items.length).fill(1), 8)]);
  for (const [encoding, payload] of [[flat(32), raw], [bytes(9, uint(1, 32n)), split], [rle, rleBytes]]) {
    assert.deepEqual(await decode(encoding, payload), expected);
  }
  assert.deepEqual(await decode(bytes(9, bytes(1, flat(32))), split), expected);
  await assert.rejects(() => decode(bytes(9, bytes(1, bytes(3, bytes(1, raw)))), split),
    (error) => error.lanceCode === 'UNSUPPORTED_FEATURE');
  assert.deepEqual(await decode(bytes(3, bytes(1, ints([42]))), new Uint8Array()), new Array(expected.length).fill(42));
});

test('reads framed runs with compressed and bitpacked children', async () => {
  const expected = Array.from({ length: 512 }, (_, i) => (i % 17) * 128);
  const { items, decode } = await dictionaryFixture('int32', expected);
  const runValues = ints(items);
  const runLengths = ints(new Array(items.length).fill(1), 8);
  const packed = (width, bits) => bytes(4, concatBytes([uint(1, BigInt(width)), uint(3, BigInt(bits))]));
  const general = (child) => bytes(10, concatBytes([bytes(1, uint(1, 2n)), bytes(3, child)]));
  for (const [packValues, compressValues, compressLengths] of [
    [true, false, false], [false, false, false], [true, true, true], [false, true, true],
  ]) {
    const values = compressValues ? compressLanceBuffer({ zstd: zstdCompressSync }, 'zstd', runValues) : runValues;
    const lengths = compressLengths ? compressLanceBuffer({ zstd: zstdCompressSync }, 'zstd', runLengths) : runLengths;
    const valuesCodec = packValues ? packed(32, 16) : flat(32);
    const lengthsCodec = packValues ? flat(8) : packed(8, 1);
    const rle = bytes(8, concatBytes([
      bytes(1, compressValues ? general(valuesCodec) : valuesCodec),
      bytes(2, compressLengths ? general(lengthsCodec) : lengthsCodec),
    ]));
    assert.deepEqual(await decode(rle, concatBytes([ints([values.length, 0]), values, lengths])), expected);
  }
  const bothPacked = bytes(8, concatBytes([bytes(1, packed(32, 16)), bytes(2, packed(8, 1))]));
  await assert.rejects(() => decode(bothPacked, new Uint8Array()), { lanceCode: 'CORRUPT_FILE' });
});

test('reads variable-width dictionary items with FSST and general compression', async () => {
  const expected = Array.from({ length: 512 }, (_, i) => `repeated words ${i % 17} repeated words é`);
  const { items, decode } = await dictionaryFixture('string', expected);
  const encoder = new TextEncoder();
  const encoded = items.map((item) => encoder.encode(item));
  const fsst = createFsstEncoder(encoded);
  assert.ok(fsst);
  const variable = bytes(2, bytes(1, flat(32)));
  const frame = (values) => {
    const offsets = [0];
    for (const value of values) offsets.push(offsets.at(-1) + value.length);
    const start = 8 + offsets.length * 4;
    return concatBytes([ints([32, start]), ints(offsets), ...values]);
  };
  const fsstEncoding = bytes(6, concatBytes([bytes(1, fsst.symbolTable), bytes(2, variable)]));
  const variants = [[variable, frame(encoded)], [fsstEncoding, frame(encoded.map((item) => fsst.encode(item)))]];
  for (const [encoding, payload] of variants) {
    assert.deepEqual(await decode(encoding, payload), expected);
    const wrapped = bytes(10, concatBytes([bytes(1, uint(1, 2n)), bytes(3, encoding)]));
    assert.deepEqual(await decode(wrapped, compressLanceBuffer({ zstd: zstdCompressSync }, 'zstd', payload)), expected);
  }
});

test('rejects direct compression in Planar dictionary variable descriptors', async () => {
  const expected = Array.from({ length: 512 }, (_, i) => `dictionary value ${i % 17} é`);
  const { items, decode } = await dictionaryFixture('string', expected);
  const strings = items.map((item) => new TextEncoder().encode(item));
  const scheme = uint(1, 2n);
  const compress = (data) => compressLanceBuffer({ zstd: zstdCompressSync }, 'zstd', data);
  for (const [type, bits] of [['string', 32], ['large_string', 64]]) {
    const width = bits / 8;
    const offsets = new Uint8Array((items.length + 1) * width);
    const view = new DataView(offsets.buffer);
    let offset = 0;
    const setOffset = (index, value) => bits === 32
      ? view.setInt32(index * width, value, true)
      : view.setBigInt64(index * width, BigInt(value), true);
    strings.forEach((value, index) => { offset += value.length; setOffset(index + 1, offset); });
    const data = concatBytes(strings);
    for (const [compressOffsets, compressValues] of [[false, false], [true, false], [false, true], [true, true]]) {
      const encodedOffsets = compressOffsets ? compress(offsets) : offsets;
      const encodedValues = compressValues ? compress(data) : data;
      const header = new Uint8Array(width * 2);
      const headerView = new DataView(header.buffer);
      const writeHeader = (index, value) => bits === 32
        ? headerView.setUint32(index * width, value, true)
        : headerView.setBigUint64(index * width, BigInt(value), true);
      writeHeader(0, bits);
      writeHeader(1, header.length + encodedOffsets.length);
      const offsetCodec = bytes(1, concatBytes([
        uint(1, BigInt(bits)), ...(compressOffsets ? [bytes(2, scheme)] : []),
      ]));
      const encoding = bytes(2, concatBytes([
        bytes(1, offsetCodec), ...(compressValues ? [bytes(2, scheme)] : []),
      ]));
      const payload = concatBytes([header, encodedOffsets, encodedValues]);
      if (compressOffsets || compressValues) {
        await assert.rejects(() => decode(encoding, payload, false, type), { lanceCode: 'CORRUPT_FILE' });
      } else {
        assert.deepEqual(await decode(encoding, payload, false, type), expected);
        await assert.rejects(() => decode(encoding, payload.subarray(0, width), false, type),
          { lanceCode: 'CORRUPT_FILE' });
      }
    }
  }
});

test('reads dictionary tensors with nullable children and alternate leaf encodings', async () => {
  const expected = Array.from({ length: 512 }, (_, row) =>
    Array.from({ length: 32 }, (_, col) => col % 17 === row % 17 ? null : 42));
  const { items, decode } = await dictionaryFixture('fixed_size_list:int32:32', expected);
  const list = (leaf) => bytes(11, concatBytes([uint(1, 32n), bytes(2, leaf), uint(3, 1n)]));
  const bitmap = (row) => {
    const result = new Uint8Array(4);
    row.forEach((value, index) => { if (value !== null) result[index >> 3] |= 1 << (index & 7); });
    return result;
  };
  const validity = items.map(bitmap);
  const raw = items.map((row) => ints(row.map((value) => value ?? 0)));
  const flatFrames = concatBytes(raw.map((frame, i) => concatBytes([validity[i], frame])));
  const splitFrames = concatBytes(raw.map((frame, i) => {
    const split = Uint8Array.from({ length: frame.length }, (_, j) => frame[(j % 32) * 4 + Math.floor(j / 32)]);
    return concatBytes([validity[i], split]);
  }));
  const constantFrames = concatBytes(validity);
  const variants = [
    [list(flat(32)), flatFrames],
    [list(bytes(9, uint(1, 32n))), splitFrames],
    [list(bytes(3, bytes(1, ints([42])))), constantFrames],
  ];

  const runValues = [];
  const runLengths = [];
  for (const value of items.flat().map((value) => value ?? 0)) {
    if (runValues.at(-1) === value && runLengths.at(-1) < 255) runLengths[runLengths.length - 1] += 1;
    else { runValues.push(value); runLengths.push(1); }
  }
  const valueBytes = ints(runValues);
  const runFrame = new Uint8Array(8);
  new DataView(runFrame.buffer).setBigUint64(0, BigInt(valueBytes.length), true);
  const rle = bytes(8, concatBytes([bytes(1, flat(32)), bytes(2, flat(8))]));
  variants.push([list(rle), concatBytes([constantFrames, runFrame, valueBytes, ints(runLengths, 8)])]);

  for (const [encoding, payload] of variants) {
    assert.deepEqual(await decode(encoding, payload), expected);
    const wrapped = bytes(10, concatBytes([bytes(1, uint(1, 2n)), bytes(3, encoding)]));
    assert.deepEqual(await decode(wrapped, compressLanceBuffer({ zstd: zstdCompressSync }, 'zstd', payload)), expected);
  }
});

test('reads bitpacked and shifted tensor dictionary rows', async () => {
  const type = 'fixed_size_list:int32:64';
  const bit = (row, col) => ((Math.imul(row + 1, 0x45d9f3b) >>> (col % 24)) ^ (col >>> 3)) & 1;
  const expected = Array.from({ length: 512 }, (_, row) =>
    Array.from({ length: 64 }, (_, col) => bit(row % 17, col)));
  const { items, decode } = await dictionaryFixture(type, expected);
  const list = (leaf) => bytes(11, concatBytes([uint(1, 64n), bytes(2, leaf)]));
  const packed = (row) => {
    const result = new Uint8Array(128);
    const order = [0, 4, 2, 6, 1, 5, 3, 7];
    for (let step = 0; step < 32; step += 1) {
      for (let lane = 0; lane < 32; lane += 1) {
        const index = order[Math.floor(step / 8)] * 16 + (step % 8) * 128 + lane;
        if (row[index]) result[lane * 4 + Math.floor(step / 8)] |= 1 << (step % 8);
      }
    }
    return result;
  };
  const blocks = items.map(packed);
  const outOfLine = bytes(4, concatBytes([uint(1, 32n), uint(3, 1n)]));
  const nativeOutOfLine = bytes(4, concatBytes([uint(1, 32n), bytes(3, flat(1))]));
  const inline = bytes(5, uint(1, 32n));
  assert.deepEqual(await decode(list(outOfLine), concatBytes(blocks)), expected);
  assert.deepEqual(await decode(list(nativeOutOfLine), concatBytes(blocks)), expected);
  const rawTail = bytes(4, concatBytes([uint(1, 32n), uint(3, 3n)]));
  assert.deepEqual(await decode(list(rawTail), concatBytes(items.map((row) => ints(row)))), expected);
  assert.deepEqual(await decode(list(inline), concatBytes(blocks.map((block) => concatBytes([ints([1]), block])))), expected);

  const shifted = expected.map((row) => row.map((value) => value * 256));
  const shiftedFixture = await dictionaryFixture(type, shifted);
  const shiftedEncoding = bytes(20, concatBytes([uint(1, 32n), uint(2, 1n), uint(3, 8n)]));
  assert.deepEqual(await shiftedFixture.decode(list(shiftedEncoding), concatBytes(shiftedFixture.items.map((row) => {
    const result = new Uint8Array(8);
    row.forEach((value, index) => { if (value !== 0) result[index >> 3] |= 1 << (index & 7); });
    return result;
  }))), shifted);
});
