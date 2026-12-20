import assert from 'node:assert/strict';
import { test } from 'node:test';
import { zstdCompressSync, zstdDecompressSync } from 'node:zlib';
import { compressLanceBuffer } from '../dist/file/compression.js';
import { LanceFileReader } from '../dist/file/reader.js';
import { writeLanceFile } from '../dist/file/writer.js';
import { concatBytes, encodeProtoBytes as bytes, encodeProtoUint as uint } from '../dist/protobuf/writer.js';

const flat = (width) => bytes(1, uint(1, BigInt(width)));
const word = (value) => {
  const result = new Uint8Array(4);
  new DataView(result.buffer).setInt32(0, value, true);
  return result;
};
const general = (value) => bytes(10, concatBytes([bytes(1, uint(1, 2n)), bytes(3, value)]));
const frame = (control, value) => concatBytes([Uint8Array.of(control), word(value.length), value]);

async function read(type, layers, widths, rows, data, offsets, { items = 3, visible = items } = {}) {
  const descriptor = concatBytes([
    ...widths.map(([field, value]) => uint(field, BigInt(value))), uint(5, BigInt(items)), uint(6, BigInt(visible)),
    bytes(7, type === 'string' ? bytes(2, bytes(1, flat(32))) :
      type === 'int32' && layers.length === 1 ? general(flat(32)) : flat(type === 'bool' ? 8 : 32)),
    ...layers.map((layer) => uint(8, BigInt(layer))),
  ]);
  const schema = { metadata: new Map(), fields: [{ id: 0, parentId: -1, name: 'value',
    kind: 'leaf', logicalType: type, nullable: true, metadata: new Map() }] };
  const file = writeLanceFile({ schema, numRows: BigInt(rows), version: { major: 2, minor: 2 }, columns: [{ pages: [{
    numRows: BigInt(rows), priority: 0n, typeUrl: 'type.googleapis.com/lance.encodings21.PageLayout',
    encoding: bytes(3, descriptor), buffers: offsets === undefined ? [data] : [data, Uint8Array.from(offsets)],
  }] }] });
  const reader = await LanceFileReader.open(file, { compressionCodecs: { zstd: zstdDecompressSync } });
  const values = [];
  for await (const value of reader.streamPrimitiveColumn(0, type)) values.push(value);
  return values;
}

test('streams FullZip variable, compressed scalar, and repeated scalar frames', async () => {
  const compressed = (value) => compressLanceBuffer({ zstd: zstdCompressSync }, 'zstd', word(value));
  const first = frame(0, compressed(10));
  const last = frame(0, compressed(-5));
  assert.deepEqual(await read('int32', [3], [[2, 1], [4, 32]], 3,
    concatBytes([first, Uint8Array.of(1), last]), [0, first.length, first.length + 1, first.length + 1 + last.length]),
  [10, null, -5]);

  const text = new TextEncoder();
  const a = frame(0, text.encode('café'));
  const b = frame(0, text.encode(''));
  assert.deepEqual(await read('string', [3], [[2, 1], [4, 32]], 3,
    concatBytes([a, Uint8Array.of(1), b]), [0, a.length, a.length + 1, a.length + 1 + b.length]), ['café', null, '']);

  const fixed = (repetition, value) => concatBytes([Uint8Array.of(repetition), word(value)]);
  const repeated = concatBytes([fixed(1, 5), fixed(0, 6), fixed(1, 7)]);
  assert.deepEqual(await read('int32', [1, 2], [[1, 1], [3, 32]], 2, repeated, [0, 10, 15]), [5, 6, 7]);
});

test('checks FullZip scalar row boundaries and item counts', async () => {
  const value = Uint8Array.of(65);
  const first = frame(0, value);
  const last = frame(0, value);
  const data = concatBytes([first, Uint8Array.of(1), last]);
  const offsets = Uint8Array.of(0, first.length, first.length + 1, data.length);
  const variable = (buffer, index = offsets, counts) => read('string', [3], [[2, 1], [4, 32]], 3, buffer, index, counts);
  assert.deepEqual(await variable(data), ['A', null, 'A']);
  for (const [buffer, index, counts, message] of [
    [data, undefined, {}, /data and row-offset buffers/u],
    [Uint8Array.of(0, 1), Uint8Array.of(0, 2, 2, 2), {}, /length prefix is truncated/u],
    [concatBytes([Uint8Array.of(0), word(20), value]), Uint8Array.of(0, 6, 6, 6), {}, /extends past its row/u],
    [concatBytes([Uint8Array.of(2), data.subarray(1)]), offsets, {}, /invalid repetition or definition/u],
    [data, Uint8Array.of(0, 0, 7, data.length), {}, /row offset does not match/u],
    [data, offsets, { items: 4 }, /item counts or data bytes/u],
    [data, offsets, { visible: 2 }, /item counts or data bytes/u],
  ]) {
    await assert.rejects(() => read('string', [3], [[2, 1], [4, 32]], 3, buffer, index, counts),
      { lanceCode: 'CORRUPT_FILE', message });
  }

  const fixed = (buffer, index) => read('bool', [3], [[2, 1], [3, 8]], 3, buffer, index);
  assert.deepEqual(await fixed(Uint8Array.of(0, 1, 1, 0, 0, 0), undefined), [true, null, false]);
  await assert.rejects(() => fixed(Uint8Array.of(0, 1), undefined), { lanceCode: 'CORRUPT_FILE' });
  for (const control of [0, 1]) {
    await assert.rejects(() => fixed(Uint8Array.of(control), Uint8Array.of(0, 1, 1, 1)),
      { lanceCode: 'CORRUPT_FILE', message: /fixed (value|placeholder) is truncated/u });
  }
});
