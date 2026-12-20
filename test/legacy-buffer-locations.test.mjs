import assert from 'node:assert/strict';
import { test } from 'node:test';
import { zstdCompressSync, zstdDecompressSync } from 'node:zlib';
import { compressLanceBuffer, decompressLanceBuffer } from '../dist/file/compression.js';
import { decodePrimitivePage } from '../dist/file/primitive-reader.js';
import { concatBytes, encodeProtoBytes, encodeProtoUint } from '../dist/protobuf/writer.js';

const bytes = encodeProtoBytes;
const uint = (number, value) => encodeProtoUint(number, BigInt(value));
const values = new Uint8Array(12);
const view = new DataView(values.buffer);
[17, -3, 42].forEach((value, index) => view.setInt32(index * 4, value, true));

function decode(location, index, compressed = false) {
  const buffer = compressed ? compressLanceBuffer({ zstd: zstdCompressSync }, 'zstd', values) : values;
  const buffers = [Uint8Array.of(9), buffer];
  const calls = [];
  const reader = {
    async readPageBuffers(column, page) { calls.push(['page', column, page]); return buffers; },
    async readColumnBuffers(column) { calls.push(['column', column]); return buffers; },
    async readGlobalBuffer(bufferIndex) {
      calls.push(['global', bufferIndex]);
      if (buffers[bufferIndex] === undefined) throw new Error('Missing global buffer');
      return buffers[bufferIndex];
    },
    decompressBuffer: (scheme, input, size) => decompressLanceBuffer(
      { zstd: zstdDecompressSync }, scheme, input, size),
  };
  const reference = concatBytes([uint(1, index), uint(2, location)]);
  const flat = bytes(1, concatBytes([uint(1, 32), bytes(2, reference), ...(compressed
    ? [bytes(3, bytes(1, new TextEncoder().encode('zstd')))] : [])]));
  const page = { numRows: 3n, priority: 0n, buffers: [], encoding: {
    layout: 'legacy-array', location: { kind: 'direct' }, layoutPayload: flat,
  } };
  return { result: decodePrimitivePage(reader, 4, 2, page, 'int32'), calls };
}

test('reads legacy values from page, column, and global buffers', async () => {
  for (const [location, call] of [[0, ['page', 4, 2]], [1, ['column', 4]], [2, ['global', 1]]]) {
    for (const compressed of [false, true]) {
      const { result, calls } = decode(location, 1, compressed);
      assert.deepEqual(await result, [17, -3, 42]);
      assert.deepEqual(calls, [call]);
    }
  }
  for (const [location, index] of [[0, 2], [1, 2], [3, 0]]) {
    await assert.rejects(decode(location, index).result, { lanceCode: 'CORRUPT_FILE' });
  }
});
