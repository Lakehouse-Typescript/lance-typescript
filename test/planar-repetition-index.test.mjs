import assert from 'node:assert/strict';
import { test } from 'node:test';
import { decodePrimitiveColumnLevelsPage } from '../dist/file/primitive-reader.js';
import { concatBytes as concat, encodeProtoBytes as bytes, encodeProtoUint as uint } from '../dist/protobuf/writer.js';

const flat = (width) => bytes(1, uint(1, BigInt(width)));
const constant = (value) => bytes(3, bytes(1, value));
const align = (value) => Math.ceil(value / 8) * 8;

function words(values, width) {
  const result = new Uint8Array(values.length * width / 8);
  const view = new DataView(result.buffer);
  values.forEach((value, index) => {
    if (width === 16) view.setUint16(index * 2, value, true);
    else if (width === 32) view.setUint32(index * 4, value, true);
    else view.setBigUint64(index * 8, BigInt(value), true);
  });
  return result;
}

function chunk(repetitions, values) {
  const levels = words(repetitions, 16);
  const payload = words(values, 32);
  const result = new Uint8Array(8 + align(levels.length) + align(payload.length));
  const view = new DataView(result.buffer);
  view.setUint16(0, repetitions.length, true);
  view.setUint16(2, levels.length, true);
  view.setUint32(4, payload.length, true);
  result.set(levels, 8);
  result.set(payload, 8 + align(levels.length));
  return result;
}

function decode(chunks, layers, depth, indexEncoding, index, count) {
  const metadata = words(chunks.map((value, i) => (value.length / 8 - 1) * 16 + (i < chunks.length - 1 ? 1 : 0)), 32);
  const levels = concat([bytes(1, flat(16)), uint(3, BigInt(depth)),
    ...(indexEncoding === undefined ? [] : [bytes(4, indexEncoding)])]);
  const descriptor = concat([bytes(1, flat(32)), bytes(2, levels), uint(4, 1n), uint(5, BigInt(count))]);
  const structure = bytes(1, bytes(1, concat(layers.map((layer) => uint(1, BigInt(layer))))));
  const layout = concat([structure, bytes(2, bytes(1, descriptor))]);
  const buffers = [metadata, concat(chunks), index];
  const page = { numRows: 2n, priority: 0n, buffers: buffers.map(() => ({})),
    encoding: { layout: 'planar', location: { kind: 'direct' }, layoutPayload: layout } };
  const reader = { version: { major: 2, minor: 3 }, materializedPageRowCount: Number,
    readPageBuffers: async () => buffers };
  return decodePrimitiveColumnLevelsPage(reader, 0, 0, page, 'int32');
}

test('reads raw, packed, and metadata-only repetition indexes', async () => {
  const single = [chunk([1, 0, 1], [10, 20, 30])];
  for (const [encoding, index] of [
    [undefined, words([2, 0], 64)],
    [flat(32), words([2], 32)],
    [constant(words([2], 32)), new Uint8Array()],
  ]) {
    const page = await decode(single, [1, 2], 1, encoding, index, 3);
    assert.deepEqual(page.items.map(({ repetitionLevel, value }) => [repetitionLevel, value]), [[1, 10], [0, 20], [1, 30]]);
  }
  const continued = [chunk([1, 0], [10, 20]), chunk([0, 1], [30, 40])];
  const page = await decode(continued, [1, 2], 1, flat(32), words([2 << 16, 2], 32), 4);
  assert.deepEqual(page.items.map(({ repetitionLevel, value }) => [repetitionLevel, value]),
    [[1, 10], [0, 20], [0, 30], [1, 40]]);
  const nested = [chunk([2, 1, 2], [10, 20, 30])];
  assert.equal((await decode(nested, [1, 2, 2], 2, flat(32), words([2, 0], 32), 3)).items.length, 3);
  await assert.rejects(() => decode(nested, [1, 2, 2], 2, flat(32), words([2, 1 << 16], 32), 3),
    { lanceCode: 'CORRUPT_FILE', message: /unused half/ });
  await assert.rejects(() => decode(single, [1, 2], 1, undefined, words([1, 0], 64), 3),
    { lanceCode: 'CORRUPT_FILE', message: /does not match its chunk levels/ });
});
