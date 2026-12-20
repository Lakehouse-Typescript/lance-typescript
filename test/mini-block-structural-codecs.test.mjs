import assert from 'node:assert/strict';
import { test } from 'node:test';
import { zstdCompressSync, zstdDecompressSync } from 'node:zlib';
import { compressLanceBuffer, decompressLanceBuffer } from '../dist/file/compression.js';
import { decodePrimitivePage } from '../dist/file/primitive-reader.js';
import { concatBytes as concat, encodeProtoBytes as bytes, encodeProtoUint as uint } from '../dist/protobuf/writer.js';

const flat = (width) => bytes(1, uint(1, BigInt(width)));
const inline = (width = 16) => bytes(5, uint(1, BigInt(width)));
const outline = (packed, width = 16) => bytes(4, concat([uint(1, BigInt(width)), bytes(3, flat(packed))]));
const rleOutline = (width, packed) => bytes(4, concat([uint(1, BigInt(width)), uint(3, BigInt(packed))]));
const general = (child) => bytes(10, concat([bytes(1, uint(1, 2n)), bytes(3, child)]));
const rle = (values, lengths) => bytes(8, concat([bytes(1, values), bytes(2, lengths)]));
const aligned = (size) => Math.ceil(size / 8) * 8;

function words(values, width) {
  const result = new Uint8Array(values.length * width / 8);
  const view = new DataView(result.buffer);
  values.forEach((value, index) => {
    if (width === 8) view.setUint8(index, value);
    else if (width === 16) view.setUint16(index * 2, value, true);
    else view.setInt32(index * 4, value, true);
  });
  return result;
}

function fastLanes16(values, width) {
  const result = new Uint8Array(width * 128);
  if (width === 0) return result;
  const view = new DataView(result.buffer);
  const order = [0, 4, 2, 6, 1, 5, 3, 7];
  for (let row = 0; row < 16; row += 1) {
    for (let lane = 0; lane < 64; lane += 1) {
      const index = order[Math.floor(row / 8)] * 16 + (row % 8) * 128 + lane;
      const value = values[index] ?? 0;
      const bit = row * width;
      const offset = (Math.floor(bit / 16) * 64 + lane) * 2;
      const shift = bit % 16;
      view.setUint16(offset, view.getUint16(offset, true) | (value << shift), true);
      if (shift + width > 16) {
        view.setUint16(offset + 128, view.getUint16(offset + 128, true) | (value >>> (16 - shift)), true);
      }
    }
  }
  return result;
}

function inlineLevels(levels, width) {
  const blocks = [];
  for (let offset = 0; offset < levels.length; offset += 1024) {
    blocks.push(words([width], 16), fastLanes16(levels.slice(offset, offset + 1024), width));
  }
  return concat(blocks);
}

function outlineLevels(levels, width, packedTail) {
  const blocks = [];
  for (let offset = 0; offset < levels.length; offset += 1024) {
    const block = levels.slice(offset, offset + 1024);
    blocks.push(block.length < 1024 && !packedTail ? words(block, 16) : fastLanes16(block, width));
  }
  return concat(blocks);
}

function rleLevels(levels, compressed) {
  const values = [];
  const lengths = [];
  for (const level of levels) {
    const last = lengths.length - 1;
    if (last >= 0 && values[last] === level && lengths[last] < 255) lengths[last] += 1;
    else { values.push(level); lengths.push(1); }
  }
  const pack = (data) => compressed ? compressLanceBuffer({ zstd: zstdCompressSync }, 'zstd', data) : data;
  const valueBytes = pack(words(values, 16));
  const lengthBytes = pack(words(lengths, 8));
  const header = new Uint8Array(8);
  new DataView(header.buffer).setBigUint64(0, BigInt(valueBytes.length), true);
  return concat([header, valueBytes, lengthBytes]);
}

function frame(values, lengths) {
  const header = new Uint8Array(8);
  new DataView(header.buffer).setBigUint64(0, BigInt(values.length), true);
  return concat([header, values, lengths]);
}

function decode(encoding, levels, values) {
  const header = 8;
  const block = new Uint8Array(header + aligned(levels.length) + aligned(values.length));
  const view = new DataView(block.buffer);
  view.setUint16(0, values.length / 4, true);
  view.setUint16(2, levels.length, true);
  view.setUint16(4, values.length, true);
  block.set(levels, header);
  block.set(values, header + aligned(levels.length));
  const metadata = words([(block.length / 8 - 1) * 16], 16);
  const descriptor = concat([bytes(2, encoding), bytes(3, flat(32)), uint(6, 3n), uint(7, 1n),
    uint(9, BigInt(values.length / 4))]);
  const page = { numRows: BigInt(values.length / 4), priority: 0n, buffers: [{}, {}], encoding: {
    layout: 'mini-block', typeUrl: 'type.googleapis.com/lance.encodings21.PageLayout',
    location: { kind: 'direct' }, layoutPayload: bytes(1, descriptor),
  } };
  const reader = { version: { major: 2, minor: 2 }, readPageBuffers: async () => [metadata, block],
    decompressBuffer: (scheme, data, size) => decompressLanceBuffer({
      zstd: (input, _expected, maxOutputLength) => zstdDecompressSync(input,
        maxOutputLength === undefined ? {} : { maxOutputLength }),
    }, scheme, data, size) };
  return decodePrimitivePage(reader, 0, 0, page, 'int32');
}

test('reads packed and run-length MiniBlock levels across block boundaries', async () => {
  for (const count of [1, 33, 1024, 1031]) {
    const levels = Array.from({ length: count }, (_, index) => Number(index % 7 === 2 || index % 11 === 0));
    const values = Array.from({ length: count }, (_, index) => index - 500);
    const expected = values.map((value, index) => levels[index] === 1 ? null : value);
    const cases = [
      [inline(), inlineLevels(levels, 1)],
      [inline(), inlineLevels(levels, 3)],
      [outline(3), outlineLevels(levels, 3, false)],
      [outline(3), outlineLevels(levels, 3, true)],
      [rle(flat(16), flat(8)), rleLevels(levels, false)],
      [rle(general(flat(16)), general(flat(8))), rleLevels(levels, true)],
    ];
    for (const [encoding, data] of cases) {
      for (const depth of [0, 1, 2]) {
        let wrapped = encoding;
        let encoded = data;
        for (let index = 0; index < depth; index += 1) {
          wrapped = general(wrapped);
          encoded = compressLanceBuffer({ zstd: zstdCompressSync }, 'zstd', encoded);
        }
        assert.deepEqual(await decode(wrapped, encoded, words(values, 32)), expected,
          `count ${count}, depth ${depth}`);
      }
    }
  }
  assert.deepEqual(await decode(inline(), inlineLevels([0, 0], 0), words([10, 20], 32)), [10, 20]);
  const values = words([10, 20, 30, 40, 50], 32);
  for (const [encoding, data] of [
    [rle(rleOutline(16, 1), flat(8)), frame(fastLanes16([0, 1, 0], 1), words([2, 2, 1], 8))],
    [rle(flat(16), rleOutline(8, 2)),
      frame(words([0, 1, 0], 16), words([2, 2, 1], 8))],
  ]) {
    assert.deepEqual(await decode(encoding, data, values), [10, 20, null, null, 50]);
  }
});

test('rejects malformed MiniBlock structural codecs and frames', async () => {
  const values = words([10, 20], 32);
  const cases = [
    [new Uint8Array(), new Uint8Array(), 'CORRUPT_FILE', /one encoding/],
    [concat([flat(16), inline()]), new Uint8Array(), 'CORRUPT_FILE', /one encoding/],
    [bytes(3, new Uint8Array()), new Uint8Array(), 'UNSUPPORTED_FEATURE', /not supported/],
    [bytes(10, new Uint8Array()), new Uint8Array(), 'CORRUPT_FILE', /General structural/],
    [inline(32), new Uint8Array(), 'CORRUPT_FILE', /bit width/],
    [inline(), Uint8Array.of(1), 'CORRUPT_FILE', /header is truncated/],
    [inline(), words([17], 16), 'CORRUPT_FILE', /width exceeds/],
    [inline(), words([1], 16), 'CORRUPT_FILE', /block is truncated/],
    [inline(), Uint8Array.of(0, 0, 1), 'CORRUPT_FILE', /trailing bytes/],
    [outline(17), new Uint8Array(), 'CORRUPT_FILE', /width exceeds/],
    [outline(3), Uint8Array.of(0), 'CORRUPT_FILE', /length does not match/],
    [bytes(4, uint(1, 16n)), new Uint8Array(), 'CORRUPT_FILE', /descriptor is incomplete/],
    [bytes(4, concat([uint(1, 16n), bytes(3, inline())])), new Uint8Array(), 'UNSUPPORTED_FEATURE', /must use Flat/],
    [rle(flat(16), flat(8)), new Uint8Array(), 'CORRUPT_FILE', /frame is missing or truncated/],
    [bytes(8, new Uint8Array()), new Uint8Array(8), 'CORRUPT_FILE', /descriptor is incomplete/],
    [rle(flat(8), flat(8)), new Uint8Array(8), 'CORRUPT_FILE', /widths do not match/],
    [rle(rleOutline(16, 1), rleOutline(8, 1)), new Uint8Array(8),
      'CORRUPT_FILE', /both require a run count/],
    [rle(flat(16), flat(8)), Uint8Array.of(1, 0, 0, 0, 0, 0, 0, 0), 'CORRUPT_FILE', /extends past/],
    [rle(flat(16), flat(8)), frame(Uint8Array.of(0), words([2], 8)), 'CORRUPT_FILE', /length does not match/],
    [rle(flat(16), flat(8)), frame(words([0], 16), words([0], 8)), 'CORRUPT_FILE', /must be positive/],
    [rle(flat(16), flat(8)), frame(words([0], 16), words([3], 8)), 'CORRUPT_FILE', /must be positive/],
    [rle(flat(16), flat(8)), frame(words([0], 16), words([1], 8)), 'CORRUPT_FILE', /do not sum/],
  ];
  for (const [encoding, data, lanceCode, message] of cases) {
    await assert.rejects(() => decode(encoding, data, values), { lanceCode, message });
  }
});
