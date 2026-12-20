import assert from 'node:assert/strict';
import { test } from 'node:test';
import { zstdCompressSync, zstdDecompressSync } from 'node:zlib';
import { numberToFloatBits } from '../dist/file/pco.js';
import { encodePcoFloatFile } from '../dist/file/pco-writer.js';
import { decompressLanceBuffer } from '../dist/file/compression.js';
import { LanceError } from '../dist/errors.js';
import { decodePrimitiveColumnLevelsPage } from '../dist/file/primitive-reader.js';
import { concatBytes as concat, encodeProtoBytes as bytes, encodeProtoUint as uint } from '../dist/protobuf/writer.js';
import { planarMessages } from './helpers/primitive-encoding-messages.mjs';
import { protobufMutations } from './helpers/protobuf-mutations.mjs';

const flat = (width) => bytes(1, uint(1, BigInt(width)));
const tensor = (size, child, nullable = false) => bytes(11, concat([
  uint(1, BigInt(size)), bytes(2, child), ...(nullable ? [uint(3, 1n)] : []),
]));
const pcodec = (child) => bytes(18, bytes(1, child));
const general = (child) => bytes(10, concat([bytes(1, uint(1, 2n)), bytes(3, child)]));

function fixture(dictionaryEncoding, dictionaryBytes) {
  const dictionary = concat([bytes(1, dictionaryEncoding), uint(2, 3n)]);
  const chunked = concat([bytes(1, flat(32)), bytes(3, dictionary), uint(4, 1n), uint(5, 4n)]);
  const layoutPayload = concat([bytes(1, bytes(1, uint(1, 1n))), bytes(2, bytes(1, chunked))]);
  const metadata = new Uint8Array(4);
  new DataView(metadata.buffer).setUint32(0, 32, true);
  const chunk = new Uint8Array(24);
  const view = new DataView(chunk.buffer);
  view.setUint32(2, 16, true);
  [0, 1, 0, 2].forEach((index, row) => view.setUint32(8 + row * 4, index, true));
  const buffers = [metadata, chunk, dictionaryBytes];
  const page = { numRows: 4n, priority: 0n, buffers: buffers.map(() => ({})),
    encoding: { layout: 'planar', location: { kind: 'direct' }, layoutPayload } };
  const reader = {
    version: { major: 2, minor: 3 }, materializedPageRowCount: Number,
    readPageBuffers: async () => buffers,
    async decompressBuffer(scheme, data) {
      if (scheme !== 'zstd') throw new LanceError('UNSUPPORTED_FEATURE', 'Codec is unavailable');
      return decompressLanceBuffer({ zstd: zstdDecompressSync }, scheme, data);
    },
  };
  return (logicalType) => decodePrimitiveColumnLevelsPage(reader, 0, 0, page, logicalType);
}

test('decodes Pcodec dictionaries for scalars and nested tensors', async () => {
  for (const [width, scalar, dimensions] of [[16, 'halffloat', []], [32, 'float', [3]], [64, 'double', [2, 3]]]) {
    const dimension = dimensions.reduce((count, size) => count * size, 1);
    const raw = new Uint8Array(3 * dimension * width / 8);
    const view = new DataView(raw.buffer);
    for (let index = 0; index < 3 * dimension; index += 1) {
      const value = index + 0.25;
      const offset = index * width / 8;
      if (width === 16) view.setUint16(offset, Number(numberToFloatBits(value, width)), true);
      else if (width === 32) view.setFloat32(offset, value, true);
      else view.setFloat64(offset, value, true);
    }
    const encoded = encodePcoFloatFile(raw, width, 3, dimension);
    const leaf = dimensions.reduceRight((child, size) => tensor(size, child), flat(width));
    const logicalType = dimensions.reduceRight((child, size) => `fixed_size_list:${child}:${size}`, scalar);
    const shape = (base, sizes) => sizes.length === 0 ? base + 0.25 :
      Array.from({ length: sizes[0] }, (_, index) =>
        shape(base + index * sizes.slice(1).reduce((count, size) => count * size, 1), sizes.slice(1)));
    const entries = [0, 1, 2].map((index) => shape(index * dimension, dimensions));
    for (const compressed of [false, true]) {
      const decode = fixture(compressed ? general(pcodec(leaf)) : pcodec(leaf),
        compressed ? zstdCompressSync(encoded) : encoded);
      const page = await decode(logicalType);
      assert.deepEqual(page.items.map((item) => item.value), [entries[0], entries[1], entries[0], entries[2]]);
    }
  }
});

test('reads variable dictionaries with generic offset encodings', async () => {
  const words = (values, width) => {
    const result = new Uint8Array(values.length * width / 8);
    const view = new DataView(result.buffer);
    values.forEach((value, index) => width === 32
      ? view.setUint32(index * 4, Number(value), true) : view.setBigUint64(index * 8, BigInt(value), true));
    return result;
  };
  const encode = new TextEncoder();
  for (const width of [32, 64]) {
    const range = bytes(14, concat([uint(1, BigInt(width)), uint(3, 2n)]));
    const delta = (child) => bytes(15, concat([uint(1, BigInt(width)), bytes(3, child)]));
    const constant = bytes(3, bytes(1, words([2], width)));
    const codecs = [
      [flat(width), words([0, 2, 4, 6], width)],
      [range, new Uint8Array()],
      [delta(constant), new Uint8Array()],
      [delta(flat(width)), words([2, 2, 2], width)],
      [general(flat(width)), zstdCompressSync(words([0, 2, 4, 6], width))],
    ];
    for (const [offsets, payload] of codecs) {
      const descriptor = bytes(2, bytes(1, offsets));
      const data = concat([words([width, width / 4 + payload.length], width), payload, encode.encode('aabbcc')]);
      const page = await fixture(descriptor, data)(width === 32 ? 'string' : 'large_string');
      assert.deepEqual(page.items.map((item) => item.value), ['aa', 'bb', 'aa', 'cc']);
    }

    const descriptor = bytes(2, bytes(1, range));
    const header = (offsetBytes) => words([width, width / 4 + offsetBytes.length], width);
    const extra = Uint8Array.of(0);
    const compressedValues = bytes(2, concat([bytes(1, range), bytes(2, uint(1, 2n))]));
    await assert.rejects(() => fixture(compressedValues, concat([header(new Uint8Array()), encode.encode('aabbcc')]))(
      width === 32 ? 'string' : 'large_string'), { lanceCode: 'CORRUPT_FILE', message: /incomplete or compressed/u });
    await assert.rejects(() => fixture(descriptor, concat([header(extra), extra, encode.encode('aabbcc')]))(
      width === 32 ? 'string' : 'large_string'), { lanceCode: 'CORRUPT_FILE', message: /offset payload/u });
    const shifted = bytes(14, concat([uint(1, BigInt(width)), uint(2, 1n), uint(3, 2n)]));
    await assert.rejects(() => fixture(bytes(2, bytes(1, shifted)), concat([
      header(new Uint8Array()), encode.encode('aabbcc'),
    ]))(width === 32 ? 'string' : 'large_string'), { lanceCode: 'CORRUPT_FILE', message: /first offset/u });

    for (const [offsets, values, code, message] of [
      [flat(width), [0, 3, 2, 6], 'CORRUPT_FILE', /not monotonic/u],
      [flat(width), [0, 2, -1, 6].map((value) => value < 0 ? (1n << BigInt(width)) - 1n : value),
        'CORRUPT_FILE', /negative offset/u],
      [general(flat(width)), [0, 2, 4, 1n << BigInt(width - 1)], 'CORRUPT_FILE', /signed Arrow width/u],
      ...(width === 64 ? [[general(flat(width)), [0, 2, 4, 1n << 53n],
        'UNSUPPORTED_FEATURE', /too large/u]] : []),
    ]) {
      const raw = words(values, width);
      const payload = offsets[0] >> 3 === 10 ? zstdCompressSync(raw) : raw;
      const data = concat([header(payload), payload, encode.encode('aabbcc')]);
      await assert.rejects(() => fixture(bytes(2, bytes(1, offsets)), data)(width === 32 ? 'string' : 'large_string'),
        { lanceCode: code, message });
    }
  }
});

test('rejects mismatched Pcodec dictionary descriptors and payloads', async () => {
  const encoded = encodePcoFloatFile(new Uint8Array(new Float32Array([1, 2, 3]).buffer), 32, 3);
  for (const [encoding, payload, logicalType, message] of [
    [pcodec(flat(64)), encoded, 'float', /Flat leaf/u],
    [pcodec(bytes(3, new Uint8Array())), encoded, 'float', /Flat leaf/u],
    [pcodec(tensor(3, flat(32), true)), encoded, 'fixed_size_list:float:3', /nullable|validity/u],
    [pcodec(flat(32)), encoded, 'int32', /float scalar/u],
    [pcodec(flat(32)), encoded.subarray(0, encoded.length - 1), 'float', /truncated/u],
  ]) {
    await assert.rejects(() => fixture(encoding, payload)(logicalType), { lanceCode: 'CORRUPT_FILE', message });
  }
});

test('decodes RLE tensor dictionaries with child validity and compressed runs', async () => {
  const words = (values, width) => {
    const result = new Uint8Array(values.length * width / 8);
    const view = new DataView(result.buffer);
    values.forEach((value, index) => {
      const offset = index * width / 8;
      if (width === 8) view.setUint8(offset, value);
      else if (width === 16) view.setUint16(offset, value, true);
      else view.setInt32(offset, value, true);
    });
    return result;
  };
  for (const width of [8, 16, 32]) {
    for (const compressed of [false, true]) {
      const values = words([1, 2, 0, 3, 4], 32);
      const lengths = words([3, 2, 1, 2, 4], width);
      const valuePayload = compressed ? zstdCompressSync(values) : values;
      const lengthPayload = compressed ? zstdCompressSync(lengths) : lengths;
      const size = new Uint8Array(8);
      new DataView(size.buffer).setBigUint64(0, BigInt(valuePayload.length), true);
      const frame = concat([Uint8Array.of(0xdf, 0x0f), size, valuePayload, lengthPayload]);
      const child = (bits) => compressed ? general(flat(bits)) : flat(bits);
      const rle = bytes(8, concat([bytes(1, child(32)), bytes(2, child(width))]));
      const encoding = tensor(4, rle, true);
      const page = await fixture(encoding, frame)('fixed_size_list:int32:4');
      assert.deepEqual(page.items.map((item) => item.value), [
        [1, 1, 1, 2], [2, null, 3, 3], [1, 1, 1, 2], [4, 4, 4, 4],
      ]);
      await assert.rejects(() => fixture(encoding, frame.subarray(0, 1))('fixed_size_list:int32:4'),
        { lanceCode: 'CORRUPT_FILE' });
    }
  }
});

test('decodes tensor dictionaries with fixed-width leaf codecs', async () => {
  const rows = [[0, 1, 2, 3], [3, 2, 1, 0], [1, 1, 2, 2]];
  const expected = [rows[0], rows[1], rows[0], rows[2]];
  const words = (values) => {
    const result = new Uint8Array(values.length * 4);
    const view = new DataView(result.buffer);
    values.forEach((value, index) => view.setInt32(index * 4, value, true));
    return result;
  };
  const split = (values) => {
    const raw = words(values);
    return Uint8Array.from({ length: raw.length }, (_, index) =>
      raw[(index % values.length) * 4 + Math.floor(index / values.length)]);
  };
  const packed = (values) => {
    const result = new Uint8Array(256);
    const view = new DataView(result.buffer);
    const order = [0, 4, 2, 6, 1, 5, 3, 7];
    for (let row = 0; row < 32; row++) {
      for (let lane = 0; lane < 32; lane++) {
        const index = order[Math.floor(row / 8)] * 16 + (row % 8) * 128 + lane;
        const value = values[index] ?? 0;
        const bit = row * 2;
        const offset = (Math.floor(bit / 32) * 32 + lane) * 4;
        view.setUint32(offset, view.getUint32(offset, true) | (value << (bit % 32)), true);
      }
    }
    return result;
  };
  const delta = (values) => words(values.map((value, index) => index ? value - values[index - 1] : value));
  const inline = bytes(5, uint(1, 32n));
  const bitpacked = bytes(4, concat([uint(1, 32n), uint(3, 2n)]));
  const shifted = bytes(20, concat([uint(1, 32n), uint(2, 2n), uint(3, 8n)]));
  const axisDelta = bytes(16, concat([bytes(1, tensor(4, flat(32))), uint(2, 4n), uint(3, 1n)]));
  const cases = [
    [tensor(4, flat(32)), concat(rows.map(words)), expected],
    [tensor(4, bytes(9, uint(1, 32n))), concat(rows.map(split)), expected],
    [tensor(4, bitpacked), concat(rows.map(words)), expected],
    [tensor(4, inline), concat(rows.map((row) => concat([words([2]), packed(row)]))), expected],
    [tensor(4, shifted), Uint8Array.from(rows.map((row) => row.reduce((word, value, index) => word | (value << (index * 2)), 0))),
      expected.map((row) => row.map((value) => value << 8))],
    [axisDelta, concat(rows.map(delta)), expected],
  ];
  for (const [encoding, payload, values] of cases) {
    for (const compressed of [false, true]) {
      if (compressed && encoding === cases[4][0]) continue;
      const decode = fixture(compressed ? general(encoding) : encoding,
        compressed ? zstdCompressSync(payload) : payload);
      const page = await decode('fixed_size_list:int32:4');
      assert.deepEqual(page.items.map((item) => item.value), values);
    }
    await assert.rejects(() => fixture(encoding, payload.subarray(0, payload.length - 1))('fixed_size_list:int32:4'),
      { lanceCode: 'CORRUPT_FILE' });
  }
  const constant = tensor(4, bytes(3, bytes(1, words([42]))));
  const page = await fixture(constant, new Uint8Array())('fixed_size_list:int32:4');
  assert.deepEqual(page.items.map((item) => item.value), Array.from({ length: 4 }, () => [42, 42, 42, 42]));
});

test('validates mutated tensor dictionary descriptors and frames', async () => {
  const data = new Uint8Array(new Int32Array([0, 1, 2, 3, 3, 2, 1, 0, 1, 1, 2, 2]).buffer);
  const axisDelta = bytes(16, concat([bytes(1, tensor(4, flat(32))), uint(2, 4n), uint(3, 1n)]));
  const cases = [
    [tensor(4, flat(32)), data, 'fixed_size_list:int32:4'],
    [tensor(2, tensor(2, flat(32))), data, 'fixed_size_list:fixed_size_list:int32:2:2'],
    [tensor(4, bytes(3, bytes(1, Uint8Array.of(42, 0, 0, 0)))), new Uint8Array(), 'fixed_size_list:int32:4'],
    [axisDelta, data, 'fixed_size_list:int32:4'],
    [general(tensor(4, flat(32))), zstdCompressSync(data), 'fixed_size_list:int32:4'],
  ];
  for (const [encoding, payload, type] of cases) {
    async function check(candidate, frame) {
      let result;
      try {
        result = await fixture(candidate, frame)(type);
      } catch (error) {
        assert.ok(error instanceof LanceError &&
          ['CORRUPT_FILE', 'UNSUPPORTED_FEATURE', 'UNSUPPORTED_VERSION'].includes(error.lanceCode),
        `${type}: ${error.name} ${error.message}`);
        return;
      }
      assert.equal(result.items.length, 4);
      for (const item of result.items) assert.ok(Array.isArray(item.value), type);
    }
    await check(encoding, payload);
    for (const changed of protobufMutations(encoding, 'Encoding', planarMessages)) await check(changed, payload);
    for (let end = 0; end < payload.length; end++) await check(encoding, payload.subarray(0, end));
  }
});
