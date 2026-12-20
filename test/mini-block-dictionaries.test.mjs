import assert from 'node:assert/strict';
import { test } from 'node:test';
import { zstdCompressSync, zstdDecompressSync } from 'node:zlib';
import { compressLanceBuffer, decompressLanceBuffer } from '../dist/file/compression.js';
import { createFsstEncoder } from '../dist/file/fsst.js';
import { decodePrimitivePage } from '../dist/file/primitive-reader.js';
import { concatBytes, encodeProtoBytes as bytes, encodeProtoUint as uint } from '../dist/protobuf/writer.js';

const flat = (bits) => bytes(1, uint(1, BigInt(bits)));
const zstd = uint(1, 2n);
const general = (encoding) => bytes(10, concatBytes([bytes(1, zstd), bytes(3, encoding)]));
const codecs = {
  zstd: (data, _size, maxOutputLength) => zstdDecompressSync(data, maxOutputLength === undefined ? {} : { maxOutputLength }),
};
const words = (values, bits) => {
  const result = new Uint8Array(values.length * bits / 8);
  const view = new DataView(result.buffer);
  values.forEach((value, index) => {
    const offset = index * bits / 8;
    if (bits === 8) view.setUint8(offset, value);
    else if (bits === 32) view.setUint32(offset, value >>> 0, true);
    else view.setBigUint64(offset, BigInt(value), true);
  });
  return result;
};

async function decode(type, dictionaryEncoding, dictionaryData, dictionaryCount = 3, indices = [2, 0, 1, 2]) {
  const indexBytes = words(indices, 32);
  const chunk = new Uint8Array(8 + Math.ceil(indexBytes.length / 8) * 8);
  new DataView(chunk.buffer).setUint16(2, indexBytes.length, true);
  chunk.set(indexBytes, 8);
  const metadata = words([(chunk.length / 8 - 1) * 16], 32).subarray(0, 2);
  const layout = bytes(1, concatBytes([
    bytes(3, flat(32)), bytes(4, dictionaryEncoding), uint(5, BigInt(dictionaryCount)),
    uint(6, 1n), uint(7, 1n), uint(9, BigInt(indices.length)),
  ]));
  const page = { numRows: BigInt(indices.length), priority: 0n, buffers: [{}, {}, {}],
    encoding: { layout: 'mini-block', typeUrl: 'type.googleapis.com/lance.encodings21.PageLayout',
      location: { kind: 'direct' }, layoutPayload: layout } };
  const reader = { version: { major: 2, minor: 2 },
    readPageBuffers: async () => [metadata, chunk, dictionaryData],
    decompressBuffer: (scheme, data, size) => decompressLanceBuffer(codecs, scheme, data, size) };
  return decodePrimitivePage(reader, 0, 0, page, type);
}

function variableDictionary(values, bits = 32, valueCompression, offsetCompression = false) {
  const width = bits / 8;
  const offsets = [0];
  for (const value of values) offsets.push(offsets.at(-1) + value.length);
  const rawOffsets = words(offsets, bits);
  const encodedOffsets = offsetCompression
    ? compressLanceBuffer({ zstd: zstdCompressSync }, 'zstd', rawOffsets) : rawOffsets;
  const header = words([bits, 2 * width + encodedOffsets.length], bits);
  const payload = concatBytes(values);
  const data = valueCompression ? compressLanceBuffer({ zstd: zstdCompressSync }, 'zstd', payload) : payload;
  const offsetCodec = offsetCompression
    ? bytes(1, concatBytes([uint(1, BigInt(bits)), bytes(2, zstd)])) : flat(bits);
  const descriptor = bytes(2, concatBytes([
    bytes(1, offsetCodec), ...(valueCompression ? [bytes(2, zstd)] : []),
  ]));
  return [descriptor, concatBytes([header, encodedOffsets, data])];
}

test('reads mini-block dictionaries with fixed-width encodings', async () => {
  const values = [10, -20, 30];
  const raw = words(values, 32);
  const split = Uint8Array.from({ length: raw.length }, (_, i) => raw[(i % values.length) * 4 + Math.floor(i / values.length)]);
  const rle = bytes(8, concatBytes([bytes(1, flat(32)), bytes(2, flat(8))]));
  const rleData = concatBytes([words([raw.length], 64), raw, Uint8Array.of(1, 1, 1)]);
  const bitpacked = bytes(4, concatBytes([uint(1, 32n), uint(3, 8n)]));
  const variants = [[flat(32), raw], [bitpacked, raw], [bytes(9, uint(1, 32n)), split], [rle, rleData]];
  for (const [encoding, data] of variants) {
    assert.deepEqual(await decode('int32', encoding, data), [30, 10, -20, 30]);
    const compressed = compressLanceBuffer({ zstd: zstdCompressSync }, 'zstd', data);
    assert.deepEqual(await decode('int32', general(encoding), compressed), [30, 10, -20, 30]);
  }
  const constant = bytes(3, bytes(1, words([42], 32)));
  assert.deepEqual(await decode('int32', constant, new Uint8Array()), [42, 42, 42, 42]);
  await assert.rejects(() => decode('int32', constant, Uint8Array.of(1)), { lanceCode: 'CORRUPT_FILE' });
  await assert.rejects(() => decode('int32', flat(32), raw, 3, [3]), { lanceCode: 'CORRUPT_FILE' });
});

test('reads mini-block dictionaries with variable values and FSST', async () => {
  const encoder = new TextEncoder();
  const values = ['alpha', 'éclair', 'gamma'].map((value) => encoder.encode(value));
  for (const [type, bits, compressed] of [['string', 32, false], ['large_string', 64, true], ['binary', 32, true]]) {
    const [encoding, data] = variableDictionary(values, bits, compressed);
    const expected = [values[2], values[0], values[1], values[2]].map((value) =>
      type === 'binary' ? value : new TextDecoder().decode(value));
    assert.deepEqual(await decode(type, encoding, data), expected);
  }
  const repeated = ['repeated words for alpha alpha', 'repeated words for beta beta', 'repeated words for gamma gamma']
    .map((value) => encoder.encode(value));
  const fsst = createFsstEncoder([...repeated, ...repeated, ...repeated]);
  assert.ok(fsst);
  const [child, data] = variableDictionary(repeated.map((value) => fsst.encode(value)));
  const encoding = bytes(6, concatBytes([bytes(1, fsst.symbolTable), bytes(2, child)]));
  assert.deepEqual(await decode('string', encoding, data), [2, 0, 1, 2].map((index) => new TextDecoder().decode(repeated[index])));
});

test('reads independently compressed mini-block dictionary offsets and values', async () => {
  const encoder = new TextEncoder();
  const values = ['alpha', 'éclair', ''].map((value) => encoder.encode(value));
  for (const bits of [32, 64]) {
    for (const compressOffsets of [false, true]) {
      for (const compressValues of [false, true]) {
        const [encoding, data] = variableDictionary(values, bits, compressValues, compressOffsets);
        assert.deepEqual(await decode(bits === 32 ? 'string' : 'large_string', encoding, data),
          ['', 'alpha', 'éclair', '']);
      }
    }
  }
});
