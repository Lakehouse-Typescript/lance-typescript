import assert from 'node:assert/strict';
import { test } from 'node:test';
import { decodePrimitiveColumnLevelsPage } from '../dist/file/primitive-reader.js';
import { concatBytes as concat, encodeProtoBytes as bytes, encodeProtoUint as uint } from '../dist/protobuf/writer.js';

const empty = new Uint8Array();
const flat = (width) => bytes(1, uint(1, BigInt(width)));
const constant = (value) => bytes(3, bytes(1, value));
const range = (start, step) => bytes(14, concat([uint(1, 32n), uint(2, BigInt(start)), uint(3, BigInt(step))]));
const variable = (width) => bytes(2, bytes(1, flat(width)));

function words(values, width) {
  const result = new Uint8Array(values.length * width / 8);
  const view = new DataView(result.buffer);
  values.forEach((value, index) => width === 32
    ? view.setUint32(index * 4, value, true) : view.setBigUint64(index * 8, BigInt(value), true));
  return result;
}

function dictionary(values, width) {
  const frames = values.map((value) => concat([words([value.length], width), value]));
  const offsets = [0];
  for (const frame of frames) offsets.push(offsets.at(-1) + frame.length);
  return [concat(frames), words(offsets, width)];
}

function decode(type, rows, indices, width, count, buffers) {
  const items = concat([bytes(1, variable(width)), uint(4, BigInt(width)),
    uint(5, BigInt(count)), uint(6, BigInt(count))]);
  const indexed = concat([bytes(1, indices), bytes(2, items)]);
  const layout = concat([bytes(1, bytes(2, empty)), bytes(2, bytes(5, indexed))]);
  const page = { numRows: BigInt(rows), priority: 0n, buffers: buffers.map(() => ({})),
    encoding: { layout: 'planar', location: { kind: 'direct' }, layoutPayload: layout } };
  const reader = { version: { major: 2, minor: 3 }, materializedPageRowCount: Number,
    readPageBuffers: async () => buffers };
  return decodePrimitiveColumnLevelsPage(reader, 0, 0, page, type);
}

test('reads unstructured Indexed values with stored and metadata-only indices', async () => {
  const encoder = new TextEncoder();
  const entries = ['é', '', 'third'].map((value) => encoder.encode(value));
  for (const [type, width, binary] of [
    ['string', 32, false], ['large_string', 64, false], ['binary', 32, true], ['large_binary', 64, true],
  ]) {
    for (const [encoding, indexBuffer, order] of [
      [flat(32), words([2, 0, 2, 1], 32), [2, 0, 2, 1]],
      [constant(words([2], 32)), empty, [2, 2, 2, 2]],
      [range(0, 1), empty, [0, 1, 2]],
    ]) {
      const result = await decode(type, order.length, encoding, width, entries.length,
        [indexBuffer, ...dictionary(entries, width)]);
      assert.equal(result.sparseStructure, undefined);
      assert.deepEqual(result.items.map((item) => item.value), order.map((index) =>
        binary ? entries[index] : new TextDecoder().decode(entries[index])));
    }
  }
});

test('rejects invalid unstructured Indexed values and buffer slots', async () => {
  const values = [Uint8Array.of(65), Uint8Array.of(66)];
  const data = dictionary(values, 32);
  for (const [indices, buffers] of [
    [flat(32), [words([0, 2], 32), ...data]],
    [constant(words([0], 32)), [Uint8Array.of(0), ...data]],
    [flat(32), [words([0, 1], 32), ...data, empty]],
    [flat(32), [words([0, 1], 32), data[0]]],
  ]) {
    await assert.rejects(() => decode('string', 2, indices, 32, 2, buffers), { lanceCode: 'CORRUPT_FILE' });
  }
  await assert.rejects(() => decode('string', 1, flat(32), 32, 1,
    [words([0], 32), ...dictionary([Uint8Array.of(255)], 32)]), { lanceCode: 'CORRUPT_FILE' });
});
