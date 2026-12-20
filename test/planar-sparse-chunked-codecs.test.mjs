import assert from 'node:assert/strict';
import { test } from 'node:test';
import { zstdCompressSync, zstdDecompressSync } from 'node:zlib';
import { compressLanceBuffer, decompressLanceBuffer } from '../dist/file/compression.js';
import { decodePrimitiveColumnLevelsPage } from '../dist/file/primitive-reader.js';
import { concatBytes as concat, encodeProtoBytes as bytes, encodeProtoUint as uint } from '../dist/protobuf/writer.js';

const empty = new Uint8Array();
const flat = (width) => bytes(1, uint(1, BigInt(width)));
const constant = (value) => bytes(3, value === undefined ? empty : bytes(1, value));
const general = (value) => bytes(10, concat([bytes(1, uint(1, 2n)), bytes(3, value)]));
const tensor = (dimension, value, validity = false) => bytes(11, concat([
  uint(1, BigInt(dimension)), bytes(2, value), ...(validity ? [uint(3, 1n)] : []),
]));

function words(values, width) {
  const result = new Uint8Array(values.length * width / 8);
  const view = new DataView(result.buffer);
  values.forEach((value, index) => {
    if (width === 8) view.setUint8(index, value);
    else if (width === 16) view.setUint16(index * 2, value, true);
    else view.setUint32(index * 4, value >>> 0, true);
  });
  return result;
}

function denseBits(values, width) {
  const result = new Uint8Array(Math.ceil(values.length * width / 8));
  values.forEach((value, index) => {
    for (let bit = 0; bit < width; bit += 1) {
      if ((value & (1 << bit)) !== 0) result[(index * width + bit) >> 3] |= 1 << ((index * width + bit) & 7);
    }
  });
  return result;
}

function fastLanes(values, width) {
  const result = new Uint8Array(width * 128);
  const view = new DataView(result.buffer);
  const order = [0, 4, 2, 6, 1, 5, 3, 7];
  for (let row = 0; row < 32; row += 1) {
    for (let lane = 0; lane < 32; lane += 1) {
      const index = order[Math.floor(row / 8)] * 16 + (row % 8) * 128 + lane;
      const value = values[index] ?? 0;
      const bitOffset = row * width;
      const word = Math.floor(bitOffset / 32);
      const shift = bitOffset % 32;
      const offset = (word * 32 + lane) * 4;
      if (offset < result.length) view.setUint32(offset, view.getUint32(offset, true) | (value << shift), true);
      if (shift + width > 32) {
        const next = offset + 128;
        view.setUint32(next, view.getUint32(next, true) | (value >>> (32 - shift)), true);
      }
    }
  }
  return result;
}

function chunk(buffers) {
  const align = (size) => Math.ceil(size / 8) * 8;
  const header = align(2 + 4 * buffers.length);
  const result = new Uint8Array(header + buffers.reduce((sum, buffer) => sum + align(buffer.length), 0));
  const view = new DataView(result.buffer);
  let offset = header;
  buffers.forEach((buffer, index) => {
    view.setUint32(2 + index * 4, buffer.length, true);
    result.set(buffer, offset);
    offset += align(buffer.length);
  });
  return result;
}

async function decode(type, count, compression, buffers) {
  const block = chunk(buffers);
  const descriptor = concat([bytes(1, compression), uint(4, BigInt(buffers.length)), uint(5, 0n)]);
  const layout = concat([bytes(1, bytes(2, empty)), bytes(2, bytes(1, descriptor))]);
  const page = { numRows: BigInt(count), priority: 0n, buffers: [{}, {}],
    encoding: { layout: 'planar', location: { kind: 'direct' }, layoutPayload: layout } };
  const reader = { version: { major: 2, minor: 3 }, materializedPageRowCount: Number,
    readPageBuffers: async () => [words([(block.length / 8 - 1) * 16], 32), block],
    decompressBuffer: (scheme, value) => decompressLanceBuffer({ zstd: zstdDecompressSync }, scheme, value) };
  return (await decodePrimitiveColumnLevelsPage(reader, 0, 0, page, type)).items.map((item) => item.value);
}

test('reads zero-buffer constants and FixedSizeList child validity in chunks', async () => {
  assert.deepEqual(await decode('int32', 5, constant(words([-42], 32)), []), [-42, -42, -42, -42, -42]);
  assert.deepEqual(await decode('int32', 3, constant(), []), [null, null, null]);
  assert.deepEqual(await decode('fixed_size_list:int32:2', 2, tensor(2, flat(32), true),
    [Uint8Array.of(0b1101), words([10, 20, 30, 40], 32)]), [[10, null], [30, 40]]);
  assert.deepEqual(await decode('fixed_size_list:int32:2', 2, tensor(2, constant(words([42], 32)), true),
    [Uint8Array.of(0b1011)]), [[42, 42], [null, 42]]);
});

test('reads chunked run lengths at all supported widths with independent compression', async () => {
  for (const width of [8, 16, 32]) {
    for (const compressed of [false, true]) {
      const wrap = (value) => compressed ? general(value) : value;
      const pack = (value) => compressed ? compressLanceBuffer({ zstd: zstdCompressSync }, 'zstd', value) : value;
      const encoding = bytes(8, concat([bytes(1, wrap(flat(32))), bytes(2, wrap(flat(width)))]));
      assert.deepEqual(await decode('int32', 6, encoding, [pack(words([-7, 12, 3], 32)), pack(words([2, 3, 1], width))]),
        [-7, -7, 12, 12, 12, 3]);
    }
  }
  const encoding = bytes(8, concat([bytes(1, flat(32)), bytes(2, flat(8))]));
  await assert.rejects(() => decode('int32', 3, encoding, [words([2], 32), words([0], 8)]),
    { lanceCode: 'CORRUPT_FILE', message: /run lengths must be positive/ });
});

test('reads chunked split, bitpacked, delta, and shifted values', async () => {
  const values = [0, 1, 3, 2, 1, 0];
  const raw = words(values, 32);
  const split = Uint8Array.from({ length: raw.length }, (_, index) => raw[(index % values.length) * 4 + Math.floor(index / values.length)]);
  for (const encoding of [bytes(9, uint(1, 32n)), bytes(9, bytes(1, flat(32)))]) {
    assert.deepEqual(await decode('int32', values.length, encoding, [split]), values);
  }
  const packed = fastLanes(values, 2);
  const outline = bytes(4, concat([uint(1, 32n), uint(3, 2n)]));
  assert.deepEqual(await decode('int32', values.length, outline, [packed]), values);
  assert.deepEqual(await decode('int32', values.length, outline, [raw]), values);
  assert.deepEqual(await decode('int32', values.length, bytes(5, uint(1, 32n)), [concat([words([2], 32), packed])]), values);

  const integer = bytes(19, uint(1, 32n));
  assert.deepEqual(await decode('int32', 4, integer, [concat([words([12, -5], 32), denseBits([0, 1, 3, 2], 3)])]),
    [-5, -4, -2, -3]);
  assert.deepEqual(await decode('int32', 4, integer, [concat([words([13, -5, 2], 32), denseBits([0, 3, 1], 3)])]),
    [-5, -3, 2, 5]);
  assert.deepEqual(await decode('int32', 1024, integer, [words([1, 7, 2], 32)]),
    Array.from({ length: 1024 }, (_, index) => 7 + index * 2));

  const shifted = bytes(20, concat([uint(1, 32n), uint(2, 3n), uint(3, 8n)]));
  assert.deepEqual(await decode('fixed_size_list:int32:2', 2, tensor(2, shifted), [denseBits([1, 2, 3, 7], 3)]),
    [[256, 512], [768, 1792]]);
});

test('reads decimal and delta ALP chunks with packed blocks and exceptions', async () => {
  const count = 1031;
  const offsets = Array.from({ length: count - 1 }, (_, index) => index % 4);
  const packed = concat([fastLanes(offsets.slice(0, 1024), 2), fastLanes(offsets.slice(1024), 2)]);
  const header = concat([Uint8Array.of(3, 0, 0, 2), words([10, 2], 32)]);
  const exception = new Uint8Array(4);
  new DataView(exception.buffer).setFloat32(0, 99.5, true);
  let current = 10;
  const expected = Array.from({ length: count }, (_, index) => {
    const value = current;
    current += 2 + (offsets[index] ?? 0);
    return value;
  });
  expected[17] = 99.5;
  assert.deepEqual(await decode('float', count, bytes(17, uint(1, 32n)),
    [packed, header, words([17], 16), exception]), expected);

  const doubleHeader = new Uint8Array(12);
  doubleHeader.set([0, 1, 0, 2]);
  new DataView(doubleHeader.buffer).setBigInt64(4, -5n, true);
  const rawOffsets = new Uint8Array(32);
  const rawView = new DataView(rawOffsets.buffer);
  for (let index = 0; index < 4; index += 1) rawView.setBigUint64(index * 8, BigInt(index), true);
  assert.deepEqual(await decode('double', 4, bytes(17, uint(1, 64n)),
    [rawOffsets, doubleHeader, empty, empty]), [-0.5, -0.4, -3 * 0.1, -2 * 0.1]);
});
