import assert from 'node:assert/strict';
import { test } from 'node:test';
import * as zlib from 'node:zlib';
import { decodeLanceGenericUnsignedBlock, genericUnsignedBlockBufferCount } from '../dist/file/generic-unsigned.js';
import { compressLanceBuffer, decompressLanceBuffer } from '../dist/file/compression.js';
import { concatBytes, encodeProtoBytes, encodeProtoUint } from '../dist/protobuf/writer.js';

const variant = (number, body = new Uint8Array()) => encodeProtoBytes(number, body);
const flat = (width) => variant(1, encodeProtoUint(1, BigInt(width)));
function word(value, width) {
  const bytes = new Uint8Array(width / 8);
  const view = new DataView(bytes.buffer);
  if (width === 32) view.setUint32(0, Number(value), true);
  else view.setBigUint64(0, BigInt(value), true);
  return bytes;
}
const words = (values, width) => concatBytes(values.map((value) => word(value, width)));
const constant = (value, width) => variant(3, encodeProtoBytes(1, word(value, width)));
const range = (start, step, width) => variant(14, concatBytes([
  encodeProtoUint(1, BigInt(width)), encodeProtoUint(2, BigInt(start)), encodeProtoUint(3, BigInt(step)),
]));
const childPair = (tag, left, right, count) => variant(tag, concatBytes([
  encodeProtoBytes(1, left), encodeProtoBytes(2, right), ...(count === undefined ? [] : [encodeProtoUint(3, BigInt(count))]),
]));
function rle(values, lengths) {
  return variant(8, concatBytes([encodeProtoBytes(1, values), encodeProtoBytes(2, lengths)]));
}
function delta(base, width, deltas) {
  return variant(15, concatBytes([encodeProtoUint(1, BigInt(width)), encodeProtoUint(2, BigInt(base)), encodeProtoBytes(3, deltas)]));
}
function rleFrame(values, lengths = new Uint8Array()) { return concatBytes([word(values.length, 64), values, lengths]); }
function dictionaryFrame(indices, items) { return concatBytes([word(indices.length, 64), word(items.length, 64), indices, items]); }
const decode = (encoding, count, width, ...buffers) => decodeLanceGenericUnsignedBlock({}, encoding, BigInt(count), width, buffers);

// This bit-level reference writes individual bits into the FastLanes layout.
function packedBlock(values, width, bits) {
  const result = new Uint8Array(bits * 128);
  const lanes = 1024 / width;
  const order = [0, 4, 2, 6, 1, 5, 3, 7];
  for (let row = 0; row < width; row += 1) {
    for (let lane = 0; lane < lanes; lane += 1) {
      const index = order[Math.floor(row / 8)] * 16 + (row % 8) * 128 + lane;
      const value = values[index] ?? 0n;
      for (let bit = 0; bit < bits; bit += 1) {
        if ((value & (1n << BigInt(bit))) === 0n) continue;
        const position = row * bits + bit;
        const wordIndex = Math.floor(position / width);
        const inWord = position % width;
        const byte = (wordIndex * lanes + lane) * (width / 8) + Math.floor(inWord / 8);
        result[byte] |= 1 << (inWord % 8);
      }
    }
  }
  return result;
}

test('counts payload buffers for unsigned codecs and their children', async () => {
  const general = variant(10, concatBytes([
    encodeProtoBytes(1, encodeProtoUint(1, 2n)), encodeProtoBytes(3, flat(32)),
  ]));
  const cases = [
    [flat(32), 1], [constant(0, 32), 0], [range(0, 2, 32), 0],
    [variant(4), 1], [variant(5), 1], [general, 1],
    [delta(0, 32, constant(2, 32)), 0], [delta(0, 32, flat(32)), 1],
    [rle(constant(9, 32), constant(2, 32)), 0], [rle(flat(32), range(1, 1, 32)), 1],
    [childPair(7, constant(0, 32), constant(42, 32), 1), 0], [childPair(7, flat(32), range(0, 1, 32), 2), 1],
  ];
  for (const [encoding, count] of cases) assert.equal(genericUnsignedBlockBufferCount(encoding), count);
  for (const encoding of [constant(0, 32), range(0, 2, 32), delta(0, 32, constant(2, 32)),
    rle(constant(9, 32), constant(2, 32)), childPair(7, constant(0, 32), constant(42, 32), 1)]) {
    assert.equal((await decode(encoding, 4, 32)).buffersConsumed, genericUnsignedBlockBufferCount(encoding));
  }
  for (const encoding of [variant(15), variant(7), rle(variant(15), constant(1, 32)), variant(20)]) {
    assert.throws(() => genericUnsignedBlockBufferCount(encoding));
  }
  assert.throws(() => genericUnsignedBlockBufferCount(general, false), { lanceCode: 'UNSUPPORTED_FEATURE' });
});

test('decodes flat, constant, range, and monotonic delta unsigned blocks', async () => {
  for (const width of [32, 64]) {
    const high = (1n << BigInt(width)) - 1n;
    assert.deepEqual(await decode(flat(width), 3, width, words([0n, 17n, high], width)),
      { values: [0n, 17n, high], buffersConsumed: 1 });
    assert.deepEqual(await decode(constant(high, width), 3, width), { values: [high, high, high], buffersConsumed: 0 });
    assert.deepEqual(await decode(variant(3), 0, width), { values: [], buffersConsumed: 0 });
    assert.deepEqual(await decode(range(5, 3, width), 4, width), { values: [5n, 8n, 11n, 14n], buffersConsumed: 0 });
    assert.deepEqual(await decode(delta(10, width, flat(width)), 4, width, words([2n, 0n, 5n], width)),
      { values: [10n, 12n, 12n, 17n], buffersConsumed: 1 });
    await assert.rejects(decode(delta(high, width, constant(1, width)), 2, width), { lanceCode: 'CORRUPT_FILE' });
  }
});

test('accepts protobuf default zero bases and nested Flat bitpacking widths', async () => {
  for (const width of [32, 64]) {
    const zeroRange = variant(14, concatBytes([encodeProtoUint(1, BigInt(width)), encodeProtoUint(3, 2n)]));
    const zeroDelta = variant(15, concatBytes([
      encodeProtoUint(1, BigInt(width)), encodeProtoBytes(3, constant(2, width)),
    ]));
    assert.deepEqual((await decode(zeroRange, 4, width)).values, [0n, 2n, 4n, 6n]);
    assert.deepEqual((await decode(zeroDelta, 4, width)).values, [0n, 2n, 4n, 6n]);
    const values = Array.from({ length: 1030 }, (_, index) => BigInt(index % 4));
    const encoding = variant(4, concatBytes([
      encodeProtoUint(1, BigInt(width)), encodeProtoBytes(3, flat(2)),
    ]));
    const full = packedBlock(values.slice(0, 1024), width, 2);
    const tail = packedBlock(values.slice(1024), width, 2);
    assert.deepEqual((await decode(encoding, values.length, width, concatBytes([full, tail]))).values, values);
    assert.deepEqual((await decode(encoding, values.length, width,
      concatBytes([full, words(values.slice(1024), width)]))).values, values);
  }
});

test('decodes inline and out-of-line FastLanes blocks and both tail layouts', async () => {
  for (const [width, bits] of [[32, 0], [32, 3], [32, 17], [32, 31], [32, 32], [64, 7], [64, 33], [64, 63], [64, 64]]) {
    const mask = (1n << BigInt(bits)) - 1n;
    const values = Array.from({ length: 1024 + 19 }, (_, index) => (BigInt(index * 7919) ^ 0x91ab_cdefn) & mask);
    const first = packedBlock(values.slice(0, 1024), width, bits);
    const tail = packedBlock(values.slice(1024), width, bits);
    const inline = variant(5, encodeProtoUint(1, BigInt(width)));
    const payload = concatBytes([word(bits, width), first, word(bits, width), tail]);
    assert.deepEqual(await decode(inline, values.length, width, payload), { values, buffersConsumed: 1 });
    if (bits > 0 && bits < width) {
      const outOfLine = variant(4, concatBytes([encodeProtoUint(1, BigInt(width)), encodeProtoUint(3, BigInt(bits))]));
      for (const tailPayload of [tail, words(values.slice(1024), width)]) {
        assert.deepEqual(await decode(outOfLine, values.length, width, concatBytes([first, tailPayload])), { values, buffersConsumed: 1 });
      }
    }
  }
});

test('decodes RLE, dictionaries, and nested leaf encodings', async () => {
  const flatValues = words([7, 3, 8], 64);
  const byRange = rle(flat(64), range(1, 1, 32));
  assert.deepEqual(await decode(byRange, 6, 64, rleFrame(flatValues)), { values: [7n, 3n, 3n, 8n, 8n, 8n], buffersConsumed: 1 });
  const byConstant = rle(flat(64), constant(2, 32));
  assert.deepEqual((await decode(byConstant, 6, 64, rleFrame(flatValues))).values, [7n, 7n, 3n, 3n, 8n, 8n]);
  assert.deepEqual((await decode(rle(constant(9, 32), constant(2, 32)), 6, 32)).values, Array(6).fill(9n));
  const lengths = words([1, 2, 3], 32);
  assert.deepEqual((await decode(rle(constant(4, 32), flat(32)), 6, 32, rleFrame(new Uint8Array(), lengths))).values, Array(6).fill(4n));
  const dictionary = childPair(7, flat(32), flat(64), 3);
  const frame = dictionaryFrame(words([2, 0, 1, 2], 32), words([10, 20, 30], 64));
  assert.deepEqual(await decode(dictionary, 4, 64, frame), { values: [30n, 10n, 20n, 30n], buffersConsumed: 1 });
  assert.deepEqual((await decode(childPair(7, constant(1, 32), range(10, 2, 64), 3), 3, 64)).values, [12n, 12n, 12n]);
  await assert.rejects(decode(dictionary, 1, 64, dictionaryFrame(words([3], 32), words([10, 20, 30], 64))), { lanceCode: 'CORRUPT_FILE' });
  await assert.rejects(decode(byRange, 5, 64, rleFrame(flatValues)), { lanceCode: 'CORRUPT_FILE' });
  await assert.rejects(decodeLanceGenericUnsignedBlock({}, byRange, 6n, 64, [], false), { lanceCode: 'UNSUPPORTED_FEATURE' });
});

test('decodes bitpacked leaves inside runs and dictionaries', async () => {
  const inline = (width) => variant(5, encodeProtoUint(1, BigInt(width)));
  const outOfLine = (width, bits) => variant(4, concatBytes([
    encodeProtoUint(1, BigInt(width)), encodeProtoUint(3, BigInt(bits)),
  ]));
  const inlinePayload = (values, width, bits) => concatBytes([
    word(bits, width), packedBlock(values, width, bits),
  ]);
  const runs = [3n, 9n, 2n];
  for (const [encoding, payload] of [
    [inline(32), inlinePayload(runs, 32, 4)],
    [outOfLine(32, 4), packedBlock(runs, 32, 4)],
    [outOfLine(32, 4), words(runs, 32)],
  ]) {
    assert.deepEqual((await decode(rle(encoding, constant(2, 32)), 6, 32, rleFrame(payload))).values,
      [3n, 3n, 9n, 9n, 2n, 2n]);
  }
  const lengths = [1n, 2n, 3n];
  assert.deepEqual((await decode(rle(flat(32), inline(32)), 6, 32,
    rleFrame(words(runs, 32), inlinePayload(lengths, 32, 2)))).values, [3n, 9n, 9n, 2n, 2n, 2n]);

  const dictionary = childPair(7, inline(32), outOfLine(64, 4), 3);
  const frame = dictionaryFrame(inlinePayload([0n, 2n, 1n, 0n], 32, 2), packedBlock([4n, 9n, 3n], 64, 4));
  assert.deepEqual(await decode(dictionary, 4, 64, frame),
    { values: [4n, 3n, 9n, 4n], buffersConsumed: 1 });
  await assert.rejects(decode(rle(inline(32), outOfLine(32, 2)), 6, 32,
    rleFrame(inlinePayload(runs, 32, 4), packedBlock(lengths, 32, 2))),
  { lanceCode: 'CORRUPT_FILE', message: /consistent run count/ });
});

test('decodes General Flat blocks and checks malformed descriptors', async () => {
  const raw = words([1, 2, 3, 0xffff_ffff], 32);
  const scheme = encodeProtoUint(1, 2n);
  const general = variant(10, concatBytes([encodeProtoBytes(1, scheme), encodeProtoBytes(3, flat(32))]));
  const compressed = compressLanceBuffer({ zstd: (value) => zlib.zstdCompressSync(value) }, 'zstd', raw);
  const reader = { decompressBuffer: (type, bytes, length) => decompressLanceBuffer({ zstd: (value) => zlib.zstdDecompressSync(value) }, type, bytes, length) };
  assert.deepEqual(await decodeLanceGenericUnsignedBlock(reader, general, 4n, 32, [compressed]),
    { values: [1n, 2n, 3n, 0xffff_ffffn], buffersConsumed: 1 });
  for (const [encoding, count, width, buffers] of [
    [flat(32), 1, 64, [word(1, 64)]], [flat(32), 0, 32, []], [flat(32), 1, 32, [new Uint8Array()]],
    [variant(3), 1, 32, []], [constant(1, 32), 0, 32, []], [range(1, 0, 32), 2, 32, []],
    [range(0xffff_ffff, 1, 32), 2, 32, []], [variant(5, encodeProtoUint(1, 32n)), 1, 32, [word(33, 32)]],
    [variant(4, concatBytes([encodeProtoUint(1, 32n), encodeProtoUint(3, 32n)])), 1, 32, [new Uint8Array()]],
    [rle(flat(32), constant(1, 32)), 1, 32, [new Uint8Array(2)]],
    [childPair(7, flat(32), flat(32), 1), 1, 32, [new Uint8Array(8)]],
  ]) await assert.rejects(decodeLanceGenericUnsignedBlock({}, encoding, BigInt(count), width, buffers), { lanceCode: 'CORRUPT_FILE' });
});

test('decodes compressed General values within run-length blocks', async () => {
  const general = variant(10, concatBytes([
    encodeProtoBytes(1, encodeProtoUint(1, 2n)), encodeProtoBytes(3, flat(64)),
  ]));
  const compressed = compressLanceBuffer({ zstd: zlib.zstdCompressSync }, 'zstd', words([41, 89], 64));
  const reader = { decompressBuffer: (type, bytes, length) => decompressLanceBuffer(
    { zstd: zlib.zstdDecompressSync }, type, bytes, length,
  ) };
  assert.deepEqual(await decodeLanceGenericUnsignedBlock(
    reader, rle(general, constant(3, 32)), 6n, 64, [rleFrame(compressed)],
  ), { values: [41n, 41n, 41n, 89n, 89n, 89n], buffersConsumed: 1 });
  const incomplete = variant(10, encodeProtoBytes(1, encodeProtoUint(1, 2n)));
  await assert.rejects(decode(rle(incomplete, constant(1, 32)), 2, 64), { lanceCode: 'CORRUPT_FILE' });
  const wrappedRange = variant(10, concatBytes([
    encodeProtoBytes(1, encodeProtoUint(1, 2n)), encodeProtoBytes(3, range(1, 1, 64)),
  ]));
  await assert.rejects(decode(rle(wrappedRange, constant(1, 32)), 2, 64), { lanceCode: 'UNSUPPORTED_FEATURE' });
});

test('rejects inconsistent bitpacking and nested block frames', async () => {
  const outOfLine = (bits, width = 32) => variant(4, concatBytes([
    encodeProtoUint(1, BigInt(width)), encodeProtoUint(3, BigInt(bits)),
  ]));
  const inline = (width, compression = false) => variant(5, concatBytes([
    encodeProtoUint(1, BigInt(width)), ...(compression ? [encodeProtoBytes(2, new Uint8Array())] : []),
  ]));
  const dictionary = childPair(7, constant(0, 32), flat(64), 1);
  const cases = [
    [outOfLine(0), 1, 32, [word(0, 32)]],
    [outOfLine(32), 1, 32, [word(0, 32)]],
    [outOfLine(3, 64), 1, 32, [word(0, 32)]],
    [outOfLine(3), 1024, 32, [new Uint8Array(3 * 128 - 1)]],
    [outOfLine(3), 2, 32, [new Uint8Array(9)]],
    [inline(64), 1, 32, [word(1, 32)]],
    [inline(32, true), 1, 32, [word(1, 32)]],
    [inline(32), 1, 32, [word(3, 32)]],
    [inline(32), 1, 32, [concatBytes([word(0, 32), word(0, 32)])]],
    [dictionary, 1, 64, [new Uint8Array(15)]],
    [dictionary, 1, 64, [concatBytes([word(1, 64), word(0, 64), word(0, 32)])]],
    [rle(flat(64), flat(32)), 2, 64, [word(99, 64)]],
    [rle(constant(1, 32), constant(0, 32)), 2, 32, []],
    [rle(constant(1, 32), range(0, 1, 32)), 3, 32, []],
    [rle(flat(32), flat(32)), 3, 32, [rleFrame(words([1, 2], 32), words([3], 32))]],
  ];
  for (const [encoding, count, width, buffers] of cases) {
    await assert.rejects(decodeLanceGenericUnsignedBlock({}, encoding, BigInt(count), width, buffers),
      { lanceCode: 'CORRUPT_FILE' });
  }
  await assert.rejects(decodeLanceGenericUnsignedBlock({}, flat(32), BigInt(Number.MAX_SAFE_INTEGER) + 1n, 32, []),
    { lanceCode: 'UNSUPPORTED_FEATURE' });
});

test('validates run counts and dictionary child payloads', async () => {
  const empty = new Uint8Array();
  const dictionary = childPair(7, flat(32), flat(32), 2);
  const cases = [
    [rle(flat(32), flat(32)), 0, [], /empty generic unsigned block/],
    [variant(8, encodeProtoBytes(1, flat(32))), 2, [], /RLE descriptor is incomplete/],
    [rle(variant(7), constant(1, 32)), 2, [], /RLE children must use leaf/ , 'UNSUPPORTED_FEATURE'],
    [rle(flat(32), flat(32)), 2, [empty], /payload frame is missing/],
    [rle(flat(32), flat(32)), 2, [word(100, 64)], /values payload extends/],
    [rle(constant(1, 32), flat(32)), 2, [rleFrame(Uint8Array.of(0), words([2], 32))], /payload does not match/],
    [rle(flat(32), flat(32)), 2, [rleFrame(Uint8Array.of(1), words([2], 32))], /determine a valid run count/],
    [rle(flat(32), flat(32)), 3, [rleFrame(words([4, 5], 32), words([3], 32))], /consistent run count/],
    [rle(flat(32), flat(32)), 1, [rleFrame(words([4, 5], 32), words([1, 1], 32))], /outside the input cardinality/],
    [rle(flat(32), flat(32)), 2, [rleFrame(words([4, 5], 32), words([2, 0], 32))], /positive and sum/],
    [rle(flat(32), flat(32)), 3, [rleFrame(words([4, 5], 32), words([1, 1], 32))], /do not sum/],
    [rle(constant(1, 32), range(1, 1, 32)), 5, [], /Range run lengths do not sum/],
    [rle(constant(1, 32), variant(3, encodeProtoBytes(1, Uint8Array.of(1)))), 2, [], /must be a u32 scalar/],
    [dictionary, 0, [], /empty generic unsigned block/],
    [variant(7), 2, [], /Dictionary descriptor is incomplete/],
    [childPair(7, variant(8), flat(32), 2), 2, [], /Dictionary children must use leaf/, 'UNSUPPORTED_FEATURE'],
    [dictionary, 2, [new Uint8Array(15)], /Dictionary payload frame is missing/],
    [dictionary, 2, [concatBytes([word(1, 64), word(0, 64)])], /payload lengths do not match/],
    [childPair(7, constant(0, 32), flat(32), 2), 2,
      [dictionaryFrame(Uint8Array.of(0), words([1, 2], 32))], /payload does not match/],
  ];
  for (const [encoding, count, buffers, message, code = 'CORRUPT_FILE'] of cases) {
    await assert.rejects(decodeLanceGenericUnsignedBlock({}, encoding, BigInt(count), 32, buffers), {
      lanceCode: code, message,
    });
  }
});

test('validates General, delta, and bitpacking descriptors at their boundaries', async () => {
  const empty = new Uint8Array();
  const scheme = encodeProtoBytes(1, encodeProtoUint(1, 2n));
  const general = (child) => variant(10, concatBytes([scheme, encodeProtoBytes(3, child)]));
  const outOfLine = (child) => variant(4, concatBytes([encodeProtoUint(1, 32n), encodeProtoBytes(3, child)]));
  const cases = [
    [variant(10), 1, [], /General descriptor is incomplete/],
    [general(constant(1, 32)), 1, [], /must wrap plain Flat/, 'UNSUPPORTED_FEATURE'],
    [general(flat(32)), 0, [], /empty generic unsigned block/],
    [general(flat(32)), 1, [], /General block has no payload/],
    [delta(0x1_0000_0000n, 32, constant(0, 32)), 2, [], /base exceeds/],
    [variant(15), 1, [], /MonotonicDelta descriptor is invalid/],
    [outOfLine(constant(1, 32)), 1, [word(0, 32)], /must use Flat/, 'UNSUPPORTED_FEATURE'],
    [outOfLine(variant(1, concatBytes([encodeProtoUint(1, 3n), encodeProtoBytes(2, empty)]))),
      1, [word(0, 32)], /buffer compression is not supported/, 'UNSUPPORTED_FEATURE'],
    [variant(4, concatBytes([encodeProtoUint(1, 32n), encodeProtoUint(3, 3n)])), 0, [empty], /empty generic unsigned block/],
    [variant(5, encodeProtoUint(1, 32n)), 1, [empty], /header is truncated/],
    [variant(5, encodeProtoUint(1, 32n)), 1, [word(3, 32)], /payload is truncated/],
    [variant(20), 1, [], /codec 20 is not supported/, 'UNSUPPORTED_FEATURE'],
    [concatBytes([flat(32), constant(1, 32)]), 1, [], /exactly one compression variant/],
  ];
  for (const [encoding, count, buffers, message, code = 'CORRUPT_FILE'] of cases) {
    await assert.rejects(decodeLanceGenericUnsignedBlock({}, encoding, BigInt(count), 32, buffers), {
      lanceCode: code, message,
    });
  }
});
