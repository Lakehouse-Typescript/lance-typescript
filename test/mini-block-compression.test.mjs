import assert from 'node:assert/strict';
import { test } from 'node:test';
import { zstdCompressSync, zstdDecompressSync } from 'node:zlib';
import { compressLanceBuffer, decompressLanceBuffer } from '../dist/file/compression.js';
import { decodePrimitivePage } from '../dist/file/primitive-reader.js';
import { concatBytes as concat, encodeProtoBytes as bytes, encodeProtoUint as uint } from '../dist/protobuf/writer.js';

const flat = (bits) => bytes(1, uint(1, BigInt(bits)));
const general = (child) => bytes(10, concat([bytes(1, uint(1, 2n)), bytes(3, child)]));
const wrap = (data, count) => {
  for (let index = 0; index < count; index += 1) data = compressLanceBuffer({ zstd: zstdCompressSync }, 'zstd', data);
  return data;
};
const aligned = (data) => {
  const result = new Uint8Array(Math.ceil(data.length / 8) * 8);
  result.set(data);
  return result;
};

test('reads nested compression around MiniBlock chunks and definition levels', async () => {
  const values = new Uint8Array(16);
  const valueView = new DataView(values.buffer);
  [10, 0, -20, 30].forEach((value, index) => valueView.setInt32(index * 4, value, true));
  const levels = new Uint8Array(8);
  new DataView(levels.buffer).setUint16(2, 1, true);
  for (const chunkDepth of [0, 1, 2]) {
    for (const levelDepth of [0, 1, 2]) {
      let valueEncoding = flat(32);
      let levelEncoding = flat(16);
      for (let index = 0; index < chunkDepth; index += 1) valueEncoding = general(valueEncoding);
      for (let index = 0; index < levelDepth; index += 1) levelEncoding = general(levelEncoding);
      const encodedLevels = wrap(levels, levelDepth);
      const header = new Uint8Array(8);
      const view = new DataView(header.buffer);
      view.setUint16(0, 4, true);
      view.setUint16(2, encodedLevels.length, true);
      view.setUint16(4, values.length, true);
      const chunk = aligned(wrap(concat([header, aligned(encodedLevels), values]), chunkDepth));
      const metadata = new Uint8Array(2);
      new DataView(metadata.buffer).setUint16(0, (chunk.length / 8 - 1) * 16, true);
      const descriptor = concat([bytes(2, levelEncoding), bytes(3, valueEncoding), uint(6, 3n), uint(7, 1n), uint(9, 4n)]);
      const page = { numRows: 4n, priority: 0n, buffers: [{}, {}], encoding: {
        layout: 'mini-block', typeUrl: 'type.googleapis.com/lance.encodings21.PageLayout',
        location: { kind: 'direct' }, layoutPayload: bytes(1, descriptor),
      } };
      const reader = { version: { major: 2, minor: 2 }, readPageBuffers: async () => [metadata, chunk],
        decompressBuffer: (scheme, data, size) => decompressLanceBuffer({
          zstd: (input, _expected, maxOutputLength) => zstdDecompressSync(input,
            maxOutputLength === undefined ? {} : { maxOutputLength }),
        }, scheme, data, size) };
      assert.deepEqual(await decodePrimitivePage(reader, 0, 0, page, 'int32'), [10, null, -20, 30],
        `chunk depth ${chunkDepth}, level depth ${levelDepth}`);
    }
  }
});
