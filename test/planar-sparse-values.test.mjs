import assert from 'node:assert/strict';
import { test } from 'node:test';
import { zstdCompressSync, zstdDecompressSync } from 'node:zlib';
import { compressLanceBuffer, decompressLanceBuffer } from '../dist/file/compression.js';
import { decodePrimitiveColumnLevelsPage } from '../dist/file/primitive-reader.js';
import { concatBytes, encodeProtoBytes as bytes, encodeProtoUint as uint } from '../dist/protobuf/writer.js';

const flat = (width) => bytes(1, uint(1, BigInt(width)));
const constant = (value) => bytes(3, bytes(1, value));
const general = (encoding) => bytes(10, concatBytes([bytes(1, uint(1, 2n)), bytes(3, encoding)]));
const variable = (width) => bytes(2, bytes(1, flat(width)));
const range = (width, size) => bytes(2, bytes(1, bytes(14,
  concatBytes([uint(1, BigInt(width)), uint(2, 0n), uint(3, BigInt(size))]))));

function words(values, width) {
  const data = new Uint8Array(values.length * width / 8);
  const view = new DataView(data.buffer);
  values.forEach((value, index) => {
    if (width === 8) view.setUint8(index, value);
    else if (width === 32) view.setUint32(index * 4, value >>> 0, true);
    else view.setBigUint64(index * 8, BigInt(value), true);
  });
  return data;
}

function indexed(frames, width) {
  const offsets = [0];
  for (const frame of frames) offsets.push(offsets.at(-1) + frame.length);
  return [concatBytes(frames), words(offsets, width)];
}

function validity(meaning, positions) {
  return {
    descriptor: bytes(1, concatBytes([uint(1, BigInt(meaning)),
      bytes(2, positions.length ? flat(64) : bytes(3, new Uint8Array())), uint(3, BigInt(positions.length))])),
    buffer: positions.length ? words(positions, 64) : undefined,
  };
}

async function decode(type, rows, layers, kind, encoding, valueBuffers) {
  const structure = bytes(2, concatBytes(layers.map(({ descriptor }) => bytes(1, descriptor))));
  const layout = concatBytes([bytes(1, structure), bytes(2, bytes(kind, encoding))]);
  const buffers = [...valueBuffers, ...layers.flatMap((layer) => layer.buffer === undefined ? [] : [layer.buffer])];
  const page = { numRows: BigInt(rows), priority: 0n, buffers: buffers.map(() => ({})),
    encoding: { layout: 'planar', location: { kind: 'direct' }, layoutPayload: layout } };
  const reader = { version: { major: 2, minor: 3 }, materializedPageRowCount: Number,
    readPageBuffers: async () => buffers,
    decompressBuffer: (scheme, data, size) => decompressLanceBuffer({ zstd: zstdDecompressSync }, scheme, data, size) };
  return decodePrimitiveColumnLevelsPage(reader, 0, 0, page, type);
}

const items = (page) => page.items.map((item) => item.value);
const zipped = (compression, count, { bits, offsets } = {}) => concatBytes([
  bytes(1, compression), ...(bits === undefined ? [] : [uint(3, BigInt(bits))]),
  ...(offsets === undefined ? [] : [uint(4, BigInt(offsets))]), uint(5, BigInt(count)), uint(6, BigInt(count)),
]);

test('reads sparse scalar values with layered validity and constant planes', async () => {
  const layers = [validity(1, [1]), validity(2, [0, 2, 4])];
  const expected = [10, null, 20, null, 30];
  const flatPage = await decode('int32', 5, layers, 2, zipped(flat(32), 3, { bits: 32 }), [words([10, 20, 30], 32)]);
  assert.deepEqual(items(flatPage), expected);
  assert.deepEqual(flatPage.sparseStructure.layers.map((layer) => layer.valid), [
    [true, false, true, true, true], [true, false, true, false, true],
  ]);

  for (const [kind, encoding, buffers] of [
    [3, bytes(1, words([42], 32)), []],
    [2, zipped(constant(words([42], 32)), 3, { bits: 0 }), [new Uint8Array()]],
    [2, zipped(general(flat(32)), 3, { offsets: 32 }), indexed(
      [10, 20, 30].map((value) => {
        const compressed = compressLanceBuffer({ zstd: zstdCompressSync }, 'zstd', words([value], 32));
        return concatBytes([words([compressed.length], 32), compressed]);
      }), 32)],
  ]) {
    const page = await decode('int32', 5, layers, kind, encoding, buffers);
    assert.deepEqual(items(page), kind === 2 && buffers.length === 2 ? expected : [42, null, 42, null, 42]);
  }
  const empty = await decode('int32', 3, [validity(2, [])], 4, new Uint8Array(), []);
  assert.deepEqual(items(empty), [null, null, null]);
  await assert.rejects(() => decode('int32', 5, [validity(1, [2, 2])], 4, new Uint8Array(), []),
    { lanceCode: 'CORRUPT_FILE' });
  await assert.rejects(() => decode('int32', 5, layers, 2, zipped(flat(32), 2, { bits: 32 }), [words([10, 20], 32)]),
    { lanceCode: 'CORRUPT_FILE' });
});

test('reads sparse variable values at both offset widths', async () => {
  const encoder = new TextEncoder();
  const layers = [validity(1, [1, 3])];
  for (const [type, width, binary] of [
    ['string', 32, false], ['large_string', 64, false], ['binary', 32, true], ['large_binary', 64, true],
  ]) {
    const values = ['é', '', 'abc'];
    const raw = values.map((value) => encoder.encode(value));
    const frames = raw.map((value) => concatBytes([words([value.length], width), value]));
    const expected = [values[0], null, values[1], null, values[2]].map((value) =>
      value === null || !binary ? value : encoder.encode(value));
    assert.deepEqual(items(await decode(type, 5, layers, 2, zipped(variable(width), 3, { offsets: width }),
      indexed(frames, width))), expected);
    const fixed = ['ab', 'é', 'xy'].map((value) => encoder.encode(value));
    assert.deepEqual(items(await decode(type, 5, layers, 2, zipped(range(width, 2), 3, { bits: 16 }),
      [concatBytes(fixed)])), [fixed[0], null, fixed[1], null, fixed[2]].map((value) =>
      value === null || binary ? value : new TextDecoder().decode(value)));
    const compressed = fixed.map((value) => {
      const data = compressLanceBuffer({ zstd: zstdCompressSync }, 'zstd', value);
      return concatBytes([words([data.length], width), data]);
    });
    assert.deepEqual(items(await decode(type, 5, layers, 2, zipped(general(range(width, 2)), 3, { offsets: width }),
      indexed(compressed, width))), [fixed[0], null, fixed[1], null, fixed[2]].map((value) =>
      value === null || binary ? value : new TextDecoder().decode(value)));
    const constantBytes = encoder.encode('é');
    assert.deepEqual(items(await decode(type, 5, layers, 2, zipped(constant(constantBytes), 3, { bits: 0 }),
      [new Uint8Array()])), [0, 1, 2, 3, 4].map((index) => index % 2 ? null : binary ? constantBytes : 'é'));
  }
  await assert.rejects(() => decode('string', 5, layers, 2, zipped(range(32, 2), 3, { bits: 8 }),
    [Uint8Array.of(1, 2, 3)]), { lanceCode: 'CORRUPT_FILE' });
  await assert.rejects(() => decode('string', 5, layers, 2, zipped(range(32, 2), 3, { bits: 16 }),
    [Uint8Array.of(255, 255, 1, 2, 3, 4)]), { lanceCode: 'CORRUPT_FILE' });
});

test('reads sparse scalar planes without structural layers', async () => {
  const values = [10, -20, 30];
  assert.deepEqual(items(await decode('int32', 3, [], 2, zipped(flat(32), 3, { bits: 32 }), [words(values, 32)])), values);
  assert.deepEqual(items(await decode('int32', 3, [], 3, bytes(1, words([42], 32)), [])), [42, 42, 42]);
  assert.deepEqual(items(await decode('int32', 3, [], 2, zipped(constant(words([42], 32)), 3, { bits: 0 }),
    [new Uint8Array()])), [42, 42, 42]);
  const encoded = ['ab', 'cd', 'ef'].map((value) => new TextEncoder().encode(value));
  assert.deepEqual(items(await decode('string', 3, [], 2, zipped(range(32, 2), 3, { bits: 16 }),
    [concatBytes(encoded)])), ['ab', 'cd', 'ef']);
  await assert.rejects(() => decode('int32', 3, [], 4, new Uint8Array(), []), { lanceCode: 'CORRUPT_FILE' });
});

test('reads sparse Chunked scalar values with and without structural layers', async () => {
  const align = (size) => Math.ceil(size / 8) * 8;
  const chunk = (data) => {
    const result = new Uint8Array(8 + align(data.length));
    new DataView(result.buffer).setUint32(2, data.length, true);
    result.set(data, 8);
    return result;
  };
  const values = [10, 20, -3, 4, 5];
  for (const compressed of [false, true]) {
    const data = words(values, 32);
    const payload = compressed ? compressLanceBuffer({ zstd: zstdCompressSync }, 'zstd', data) : data;
    const descriptor = concatBytes([bytes(1, compressed ? general(flat(32)) : flat(32)), uint(4, 1n), uint(5, 0n)]);
    const buffers = [words([(chunk(payload).length / 8 - 1) * 16], 32), chunk(payload)];
    assert.deepEqual(items(await decode('int32', 5, [], 1, descriptor, buffers)), values);
    assert.deepEqual(items(await decode('int32', 5, [validity(1, [1, 3])], 1, descriptor, buffers)),
      [10, null, -3, null, 5]);
  }
});
