import assert from 'node:assert/strict';
import { test } from 'node:test';
import { zstdCompressSync, zstdDecompressSync } from 'node:zlib';
import { compressLanceBuffer, decompressLanceBuffer } from '../dist/file/compression.js';
import { createFsstEncoder } from '../dist/file/fsst.js';
import { decodePrimitivePage } from '../dist/file/primitive-reader.js';
import { concatBytes, encodeProtoBytes as bytes, encodeProtoUint as uint } from '../dist/protobuf/writer.js';

const encoder = new TextEncoder();
const flat = (width) => bytes(1, uint(1, BigInt(width)));
const align = (size) => Math.ceil(size / 8) * 8;

function words(values, width) {
  const result = new Uint8Array(values.length * width / 8);
  const view = new DataView(result.buffer);
  values.forEach((value, index) => width === 32
    ? view.setUint32(index * 4, value, true) : view.setBigUint64(index * 8, BigInt(value), true));
  return result;
}

function chunk(buffers) {
  const header = align(2 + buffers.length * 4);
  const result = new Uint8Array(header + buffers.reduce((size, value) => size + align(value.length), 0));
  const view = new DataView(result.buffer);
  let offset = header;
  buffers.forEach((value, index) => {
    view.setUint32(2 + index * 4, value.length, true);
    result.set(value, offset);
    offset += align(value.length);
  });
  return result;
}

async function decode(values, { width = 32, offsetCodec = 'flat', fsst, compressed = false, corrupt = false, bufferCount } = {}) {
  const range = bytes(14, concatBytes([uint(1, BigInt(width)), uint(3, 5n)]));
  const constant = bytes(3, bytes(1, words([0], width)));
  const delta = (child) => bytes(15, concatBytes([uint(1, BigInt(width)), bytes(3, child)]));
  const offsetsEncoding = {
    flat: flat(width), range, constant, 'delta-constant': delta(bytes(3, bytes(1, words([5], width)))),
    'delta-flat': delta(flat(width)),
  }[offsetCodec];
  const variable = bytes(2, bytes(1, offsetsEncoding));
  let compression = fsst ? bytes(6, concatBytes([bytes(1, fsst.symbolTable), bytes(2, variable)])) : variable;
  if (compressed) compression = bytes(10, concatBytes([bytes(1, uint(1, 2n)), bytes(3, compression)]));
  const chunkBuffers = [];
  for (const group of [values.slice(0, 2), values.slice(2)]) {
    const encoded = group.map((value) => fsst ? fsst.encode(encoder.encode(value)) : encoder.encode(value));
    const payload = concatBytes(encoded);
    const offsets = [0, encoded[0].length, payload.length].slice(0, group.length + 1);
    let buffers;
    if (offsetCodec === 'delta-flat') {
      buffers = [words(encoded.map((value) => value.length), width), payload];
    } else if (offsetCodec !== 'flat') {
      buffers = [payload];
    } else {
      const tableBytes = offsets.length * width / 8;
      buffers = [concatBytes([words(offsets.map((offset) => offset + tableBytes), width), payload])];
    }
    if (compressed) buffers[0] = compressLanceBuffer({ zstd: zstdCompressSync }, 'zstd', buffers[0]);
    chunkBuffers.push(chunk(buffers));
  }
  const metadata = words(chunkBuffers.map((value, index) => (value.length / 8 - 1) * 16 + (index === 0 ? 1 : 0)), 32);
  if (corrupt) metadata[0] &= 0xf0;
  const descriptor = concatBytes([bytes(1, compression), uint(4, BigInt(bufferCount ?? (offsetCodec === 'delta-flat' ? 2 : 1))), uint(5, 0n)]);
  const layout = concatBytes([bytes(1, bytes(2, new Uint8Array())), bytes(2, bytes(1, descriptor))]);
  const page = { numRows: BigInt(values.length), priority: 0n, buffers: [{}, {}],
    encoding: { layout: 'planar', location: { kind: 'direct' }, layoutPayload: layout } };
  const reader = { version: { major: 2, minor: 3 }, materializedPageRowCount: Number,
    readPageBuffers: async () => [metadata, concatBytes(chunkBuffers)],
    decompressBuffer: (scheme, value) => decompressLanceBuffer({ zstd: zstdDecompressSync }, scheme, value) };
  return decodePrimitivePage(reader, 0, 0, page, width === 32 ? 'string' : 'large_string');
}

test('reads chunked variable values with buffered and metadata-only offsets', async () => {
  const values = ['apple', 'pears', 'lemon', 'world'];
  for (const width of [32, 64]) {
    for (const offsetCodec of ['flat', 'range', 'delta-constant', 'delta-flat']) {
      for (const compressed of [false, true]) {
        assert.deepEqual(await decode(values, { width, offsetCodec, compressed }), values);
      }
    }
    assert.deepEqual(await decode(['', '', '', ''], { width, offsetCodec: 'constant' }), ['', '', '', '']);
  }
  await assert.rejects(() => decode(values, { corrupt: true }), { lanceCode: 'CORRUPT_FILE' });
  await assert.rejects(() => decode(values, { offsetCodec: 'range', bufferCount: 2 }), { lanceCode: 'CORRUPT_FILE' });
  await assert.rejects(() => decode(values, { offsetCodec: 'delta-flat', bufferCount: 1 }), { lanceCode: 'CORRUPT_FILE' });
});

test('reads FSST-compressed chunked strings', async () => {
  const training = Array.from({ length: 64 }, (_, index) => encoder.encode(`repeated words ${index % 4} repeated words`));
  const fsst = createFsstEncoder(training);
  assert.ok(fsst);
  const values = ['repeated words 1 repeated words', 'repeated words 2 repeated words', 'é', ''];
  assert.deepEqual(await decode(values, { fsst }), values);
  assert.deepEqual(await decode(values, { fsst, compressed: true }), values);
});
