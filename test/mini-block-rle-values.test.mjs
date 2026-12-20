import assert from 'node:assert/strict';
import { test } from 'node:test';
import { zstdCompressSync, zstdDecompressSync } from 'node:zlib';
import { compressLanceBuffer, decompressLanceBuffer } from '../dist/file/compression.js';
import { decodePrimitivePage } from '../dist/file/primitive-reader.js';
import { concatBytes as concat, encodeProtoBytes as bytes, encodeProtoUint as uint } from '../dist/protobuf/writer.js';

const flat = (bits) => bytes(1, uint(1, BigInt(bits)));
const general = (child) => bytes(10, concat([bytes(1, uint(1, 2n)), bytes(3, child)]));
const aligned = (data) => {
  const result = new Uint8Array(Math.ceil(data.length / 8) * 8);
  result.set(data);
  return result;
};

function words(values, bits) {
  const result = new Uint8Array(values.length * bits / 8);
  const view = new DataView(result.buffer);
  values.forEach((value, index) => {
    const offset = index * bits / 8;
    if (bits === 8) view.setInt8(offset, value);
    else if (bits === 16) view.setInt16(offset, value, true);
    else if (bits === 32) view.setInt32(offset, value, true);
    else view.setBigInt64(offset, BigInt(value), true);
  });
  return result;
}

function decode(values, lengths, { valueBits = 32, lengthBits = 8, compressValues = false,
  compressLengths = false, count = 6 } = {}) {
  const compress = (data) => compressLanceBuffer({ zstd: zstdCompressSync }, 'zstd', data);
  const valueBytes = compressValues ? compress(values) : values;
  const lengthBytes = compressLengths ? compress(lengths) : lengths;
  const header = new Uint8Array(8);
  const view = new DataView(header.buffer);
  view.setUint16(0, count, true);
  view.setUint16(2, valueBytes.length, true);
  view.setUint16(4, lengthBytes.length, true);
  const chunk = concat([header, aligned(valueBytes), aligned(lengthBytes)]);
  const metadata = new Uint8Array(2);
  new DataView(metadata.buffer).setUint16(0, (chunk.length / 8 - 1) * 16, true);
  const codec = (bits, compressed) => compressed ? general(flat(bits)) : flat(bits);
  const rle = bytes(8, concat([bytes(1, codec(valueBits, compressValues)), bytes(2, codec(lengthBits, compressLengths))]));
  const descriptor = concat([bytes(3, rle), uint(6, 1n), uint(7, 2n), uint(9, BigInt(count))]);
  const page = { numRows: BigInt(count), priority: 0n, buffers: [{}, {}], encoding: {
    layout: 'mini-block', typeUrl: 'type.googleapis.com/lance.encodings21.PageLayout',
    location: { kind: 'direct' }, layoutPayload: bytes(1, descriptor),
  } };
  const reader = { version: { major: 2, minor: 2 }, readPageBuffers: async () => [metadata, chunk],
    decompressBuffer: (scheme, data, size) => decompressLanceBuffer({ zstd: (input, _expected, limit) =>
      zstdDecompressSync(input, limit === undefined ? {} : { maxOutputLength: limit }) }, scheme, data, size) };
  return decodePrimitivePage(reader, 0, 0, page, `int${valueBits}`);
}

test('reads independently compressed MiniBlock RLE value and length buffers', async () => {
  for (const valueBits of [8, 16, 32, 64]) {
    for (const lengthBits of [8, 16, 32]) {
      for (const compressValues of [false, true]) {
        for (const compressLengths of [false, true]) {
          const result = await decode(words([10, -20, 30], valueBits), words([2, 3, 2], lengthBits),
            { valueBits, lengthBits, compressValues, compressLengths });
          const expected = [10, 10, -20, -20, -20, 30];
          assert.deepEqual(result, valueBits === 64 ? expected.map(BigInt) : expected);
        }
      }
    }
  }
});

test('rejects malformed MiniBlock RLE value runs', async () => {
  for (const [values, lengths, message] of [
    [Uint8Array.of(1), words([6], 8), /whole fixed-width values/u],
    [words([1, 2], 32), words([6], 8), /do not match the run values/u],
    [words([1, 2], 32), words([0, 6], 8), /must be positive/u],
    [words([1, 2], 32), words([7, 1], 8), /must be positive/u],
    [words([1, 2], 32), words([1, 2], 8), /do not cover the chunk/u],
  ]) {
    await assert.rejects(() => decode(values, lengths), { lanceCode: 'CORRUPT_FILE', message });
  }
});
