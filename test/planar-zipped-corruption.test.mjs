import assert from 'node:assert/strict';
import { test } from 'node:test';
import { zstdCompressSync, zstdDecompressSync } from 'node:zlib';
import { compressLanceBuffer, decompressLanceBuffer } from '../dist/file/compression.js';
import { decodePrimitiveColumnLevelsPage } from '../dist/file/primitive-reader.js';
import { concatBytes as concat, encodeProtoBytes as bytes, encodeProtoUint as uint } from '../dist/protobuf/writer.js';

const flat = (bits) => bytes(1, uint(1, BigInt(bits)));
const variable = (bits) => bytes(2, bytes(1, flat(bits)));
const range = (bits, length) => bytes(2, bytes(1, bytes(14, concat([
  uint(1, BigInt(bits)), uint(2, 0n), uint(3, BigInt(length)),
]))));
const general = (child) => bytes(10, concat([bytes(1, uint(1, 2n)), bytes(3, child)]));
const constant = (value) => bytes(3, bytes(1, value));
const list = (length, child) => bytes(11, concat([uint(1, BigInt(length)), bytes(2, child)]));
const word = (value) => {
  const result = new Uint8Array(4);
  new DataView(result.buffer).setUint32(0, value, true);
  return result;
};

function indexed(rows) {
  const offsets = [0];
  for (const row of rows) offsets.push(offsets.at(-1) + row.length);
  return [concat(rows), Uint8Array.from(offsets)];
}

test('reads two-byte definition words for deeply nested Planar values', async () => {
  const definition = (value) => Uint8Array.of(value & 255, value >>> 8);
  const options = { layers: Array(256).fill(3), definitionBits: 9 };
  const compressed = compressLanceBuffer({ zstd: zstdCompressSync }, 'zstd', word(7));
  const cases = [
    [{ compression: flat(32), valueBits: 32, buffers: [concat([
      definition(0), word(7), definition(256), word(0),
    ])] }, 7],
    [{ compression: constant(word(7)), valueBits: 0, buffers: [concat([
      definition(0), definition(256),
    ])] }, 7],
    [{ type: 'string', compression: range(32, 2), valueBits: 16, buffers: [concat([
      definition(0), Uint8Array.of(97, 98), definition(256), Uint8Array.of(99, 100),
    ])] }, 'ab'],
    [{ type: 'string', compression: variable(32), offsetBits: 32, buffers: indexed([
      concat([definition(0), word(2), Uint8Array.of(97, 98)]), definition(256),
    ]) }, 'ab'],
    [{ type: 'fixed_size_list:int32:2', compression: list(2, flat(32)), valueBits: 64, buffers: [concat([
      definition(0), word(7), word(8), definition(256), word(0), word(0),
    ])] }, [7, 8]],
    [{ compression: general(flat(32)), offsetBits: 32, buffers: indexed([
      concat([definition(0), word(compressed.length), compressed]), definition(256),
    ]) }, 7],
  ];
  for (const [input, value] of cases) {
    const page = await decode({ ...options, ...input });
    assert.deepEqual(page.items.map((item) => [item.definitionLevel, item.value]), [[0, value], [256, undefined]]);
  }
});

function decode({ compression, type = 'int32', layers = [3], valueBits, offsetBits,
  repetitionBits = 0, definitionBits = 1, rows = 2, items = rows, visible = items, buffers }) {
  const structure = bytes(1, concat(layers.map((layer) => uint(1, BigInt(layer)))));
  const descriptor = concat([
    bytes(1, compression), bytes(2, concat([uint(1, BigInt(repetitionBits)), uint(2, BigInt(definitionBits))])),
    ...(valueBits === undefined ? [] : [uint(3, BigInt(valueBits))]),
    ...(offsetBits === undefined ? [] : [uint(4, BigInt(offsetBits))]),
    uint(5, BigInt(items)), uint(6, BigInt(visible)),
  ]);
  const page = { numRows: BigInt(rows), priority: 0n, buffers: buffers.map(() => ({})),
    encoding: { layout: 'planar', location: { kind: 'direct' },
      layoutPayload: concat([bytes(1, structure), bytes(2, bytes(2, descriptor))]) } };
  const reader = {
    version: { major: 2, minor: 3 }, materializedPageRowCount: Number,
    readPageBuffers: async () => buffers,
    decompressBuffer: (scheme, encoded, size) => decompressLanceBuffer(
      { zstd: (input) => zstdDecompressSync(input) }, scheme, encoded, size),
  };
  return decodePrimitiveColumnLevelsPage(reader, 0, 0, page, type);
}

test('rejects corrupt dense variable row boundaries and controls', async () => {
  const first = concat([Uint8Array.of(0), word(2), Uint8Array.of(97, 98)]);
  const second = Uint8Array.of(1);
  const options = { type: 'string', compression: variable(32), offsetBits: 32 };
  assert.deepEqual((await decode({ ...options, buffers: indexed([first, second]) })).items.map((item) => item.value), ['ab', null]);
  const cases = [
    [[concat([first, second]), Uint8Array.of(0, 8)], /offset index has an invalid length/],
    [[concat([first, second]), Uint8Array.of(1, 7, 8)], /do not span/],
    [[concat([first, second]), Uint8Array.of(0, 8, 7)], /out of order|outside/],
    [indexed([new Uint8Array(), first]), /control word is truncated/],
    [indexed([Uint8Array.of(0, 1), second]), /length prefix is truncated/],
    [indexed([concat([Uint8Array.of(0), word(3), Uint8Array.of(97, 98)]), second]), /length does not match/],
    [indexed([concat([Uint8Array.of(128), first.subarray(1)]), second]), /invalid definition/],
    [indexed([first, Uint8Array.of(1, 42)]), /null row contains/],
  ];
  for (const [buffers, message] of cases) {
    await assert.rejects(() => decode({ ...options, buffers }), { lanceCode: 'CORRUPT_FILE', message });
  }
});

test('rejects corrupt dense fixed, constant, and tensor value planes', async () => {
  const valid = concat([Uint8Array.of(0), word(7), Uint8Array.of(1), word(0)]);
  const flatOptions = { compression: flat(32), valueBits: 32 };
  assert.deepEqual((await decode({ ...flatOptions, buffers: [valid] })).items.map((item) => item.value), [7, null]);
  const badControl = valid.slice();
  badControl[0] = 128;
  const cases = [
    [{ ...flatOptions, buffers: [valid.subarray(1)] }, /buffer length/],
    [{ ...flatOptions, buffers: [badControl] }, /invalid definition/],
    [{ ...flatOptions, buffers: [] }, /one value buffer/],
    [{ ...flatOptions, valueBits: 16, buffers: [valid] }, /width does not match/],
    [{ compression: constant(word(7)), valueBits: 0, buffers: [Uint8Array.of(0)] }, /does not match its row count/],
    [{ compression: constant(word(7)), valueBits: 0, buffers: [Uint8Array.of(0, 2)] }, /invalid definition/],
    [{ type: 'string', compression: range(32, 2), valueBits: 16, buffers: [Uint8Array.of(0, 97)] }, /does not match its rows/],
    [{ type: 'string', compression: range(32, 2), valueBits: 16, buffers: [Uint8Array.of(0, 97, 98, 2, 0, 0)] }, /control word is invalid/],
    [{ type: 'fixed_size_list:int32:2', compression: list(2, flat(32)), valueBits: 64, buffers: [valid] }, /frames do not match/],
  ];
  for (const [options, message] of cases) {
    await assert.rejects(() => decode(options), { lanceCode: 'CORRUPT_FILE', message });
  }
});

test('validates dense fixed-length variable and repeated frame shapes', async () => {
  const repeated = { layers: [3, 6], repetitionBits: 1, definitionBits: 2, rows: 2 };
  const tensor = { type: 'fixed_size_list:int32:2', compression: list(2, flat(32)) };
  const shifted = bytes(20, concat([uint(1, 32n), uint(2, 3n), uint(3, 2n)]));
  const cases = [
    [{ ...repeated, compression: flat(32), offsetBits: 32, buffers: [] }, /require General frames/u],
    [{ ...repeated, compression: flat(32), valueBits: 16, buffers: indexed([new Uint8Array(), new Uint8Array()]) },
      /scalar frame does not match/u],
    [{ ...repeated, ...tensor, valueBits: 0, buffers: [] }, /Constant has an invalid value shape/u],
    [{ type: 'fixed_size_list:int32:2', compression: list(2, shifted), valueBits: 64, buffers: [] },
      /ShiftedBitpacking FixedSizeList values require offset addressing/u],
    [{ type: 'string', compression: range(32, 2), valueBits: 7, buffers: [] }, /invalid width or wrapper/u],
    [{ type: 'string', compression: range(32, 2), valueBits: 24, buffers: [] }, /does not match its row width/u],
    [{ ...repeated, type: 'string', compression: range(32, 2), valueBits: 16,
      buffers: indexed([Uint8Array.of(4, 97), Uint8Array.of(4, 97, 98)]) }, /frame is truncated/u],
    [{ ...repeated, type: 'string', compression: range(32, 2), valueBits: 16,
      buffers: indexed([Uint8Array.of(4, 255, 255), Uint8Array.of(4, 97, 98)]) }, /invalid UTF-8/u],
    [{ compression: general(flat(32)), valueBits: 32, buffers: [] }, /require 32-bit or 64-bit frame addressing/u],
    [{ compression: general(flat(32)), offsetBits: 32, buffers: [] }, /requires data and row-offset buffers/u],
    [{ ...tensor, valueBits: 64, buffers: [] }, /too large or has invalid buffers/u, 'UNSUPPORTED_FEATURE'],
    [{ compression: constant(word(7)), valueBits: 0, buffers: [] }, /Constant page requires one value buffer/u],
  ];
  for (const [options, message, lanceCode = 'CORRUPT_FILE'] of cases) {
    await assert.rejects(() => decode(options), { lanceCode, message }, String(message));
  }
});

test('rejects corrupt General and repeated zipped frames', async () => {
  const compressed = compressLanceBuffer({ zstd: zstdCompressSync }, 'zstd', word(42));
  const frame = concat([Uint8Array.of(0), word(compressed.length), compressed]);
  const options = { compression: general(flat(32)), offsetBits: 32 };
  assert.deepEqual((await decode({ ...options, buffers: indexed([frame, Uint8Array.of(1)]) }))
    .items.map((item) => item.value), [42, null]);
  for (const [buffers, message] of [
    [indexed([Uint8Array.of(), frame]), /control word is truncated/],
    [indexed([Uint8Array.of(0, 1), frame]), /length prefix is truncated/],
    [indexed([concat([Uint8Array.of(0), word(1), compressed]), frame]), /length does not match/],
    [indexed([Uint8Array.of(2), frame]), /invalid definition/],
    [indexed([Uint8Array.of(1, 0), frame]), /null row contains/],
  ]) await assert.rejects(() => decode({ ...options, buffers }), { lanceCode: 'CORRUPT_FILE', message });

  const repeated = { layers: [3, 6], repetitionBits: 1, definitionBits: 2, compression: flat(32),
    valueBits: 32, rows: 2, items: 3, visible: 2 };
  const event = (control, value) => concat([Uint8Array.of(control), ...(value === undefined ? [] : [word(value)])]);
  const good = indexed([concat([event(4, 10), event(0, 20)]), event(6)]);
  assert.deepEqual((await decode({ ...repeated, buffers: good })).items.map((item) => item.value), [10, 20, undefined]);
  for (const [buffers, message] of [
    [indexed([new Uint8Array(), event(6)]), /does not span its events/],
    [indexed([concat([event(4, 10), event(4, 20)]), event(6)]), /invalid repetition/],
    [indexed([Uint8Array.of(4, 1), event(6)]), /frame is truncated/],
  ]) await assert.rejects(() => decode({ ...repeated, buffers }), { lanceCode: 'CORRUPT_FILE', message });
});

test('validates repeated variable-width frames and event counts', async () => {
  const options = { type: 'string', layers: [1, 2], repetitionBits: 1, definitionBits: 0,
    compression: variable(32), offsetBits: 32, rows: 2, items: 3, visible: 3 };
  const event = (control, value) => concat([Uint8Array.of(control), word(value.length), new TextEncoder().encode(value)]);
  const rows = [concat([event(1, 'ab'), event(0, 'c')]), event(1, '')];
  assert.deepEqual((await decode({ ...options, buffers: indexed(rows) })).items.map((item) => item.value), ['ab', 'c', '']);
  for (const [change, buffers, message] of [
    [{}, indexed([Uint8Array.of(1, 0), rows[1]]), /length prefix is truncated/u],
    [{}, indexed([concat([Uint8Array.of(1), word(9), Uint8Array.of(97)]), rows[1]]), /frame extends past its row/u],
    [{}, indexed([concat([event(1, 'ab'), event(1, 'c')]), rows[1]]), /invalid repetition/u],
    [{ items: 4 }, indexed(rows), /event counts do not match/u],
    [{ visible: 2 }, indexed(rows), /event counts do not match/u],
    [{ offsetBits: 64 }, indexed(rows), /offset width does not match/u],
  ]) await assert.rejects(() => decode({ ...options, ...change, buffers }), { lanceCode: 'CORRUPT_FILE', message });
});

test('validates fixed-length variable descriptors and UTF-8', async () => {
  const options = { type: 'string', compression: range(32, 2), valueBits: 16 };
  const data = Uint8Array.of(0, 97, 98, 1, 99, 100);
  assert.deepEqual((await decode({ ...options, buffers: [data] })).items.map((item) => item.value), ['ab', null]);
  const invalidText = data.slice();
  invalidText[1] = 0xff;
  const invalidControl = data.slice();
  invalidControl[0] = 2;
  for (const [change, buffers, message] of [
    [{ valueBits: 8 }, [data], /descriptor does not match its row width/u],
    [{ valueBits: 15 }, [data], /invalid width or wrapper/u],
    [{ compression: variable(32) }, [data], /require Range offsets/u],
    [{}, [], /requires one value buffer/u],
    [{}, [data.subarray(1)], /buffer does not match/u],
    [{}, [invalidControl], /control word is invalid/u],
    [{}, [invalidText], /invalid UTF-8/u],
  ]) await assert.rejects(() => decode({ ...options, ...change, buffers }), { lanceCode: 'CORRUPT_FILE', message });
});

test('validates dense zipped addressing and structural counts', async () => {
  const base = { compression: flat(32), valueBits: 32, buffers: [new Uint8Array()] };
  for (const [changes, code, message] of [
    [{ repetitionBits: 1 }, 'CORRUPT_FILE', /repetition width/u],
    [{ definitionBits: 0 }, 'CORRUPT_FILE', /definition width/u],
    [{ items: 1, visible: 1 }, 'CORRUPT_FILE', /item counts/u],
    [{ visible: 3 }, 'CORRUPT_FILE', /item counts/u],
    [{ type: 'string', compression: variable(32), valueBits: undefined, offsetBits: 16,
      layers: [1, 2], repetitionBits: 1, definitionBits: 0 }, 'CORRUPT_FILE', /32-bit or 64-bit/u],
    [{ type: 'string', compression: variable(32), valueBits: undefined, offsetBits: 64 }, 'CORRUPT_FILE', /offset width/u],
    [{ valueBits: undefined, offsetBits: 32 }, 'CORRUPT_FILE', /variable-width addressing/u],
    [{ valueBits: undefined, offsetBits: 32, layers: [1, 2], repetitionBits: 1, definitionBits: 0 },
      'CORRUPT_FILE', /require General frames/u],
    [{ valueBits: 15, layers: [1, 2], repetitionBits: 1, definitionBits: 0 },
      'CORRUPT_FILE', /invalid frame width/u],
    [{ valueBits: 16 }, 'CORRUPT_FILE', /width does not match/u],
    [{ compression: general(flat(32)) }, 'CORRUPT_FILE', /frame addressing/u],
    [{ compression: general(flat(32)), valueBits: undefined, offsetBits: 32 }, 'CORRUPT_FILE', /data and row-offset/u],
  ]) {
    await assert.rejects(() => decode({ ...base, ...changes }), { lanceCode: code, message });
  }
  const tensor = { type: 'fixed_size_list:int32:2', compression: list(2, flat(32)), valueBits: 64 };
  const frames = concat([Uint8Array.of(0), word(7), word(8), Uint8Array.of(1), word(0), word(0)]);
  assert.deepEqual((await decode({ ...tensor, buffers: [frames] })).items.map((item) => item.value), [[7, 8], null]);
  const invalid = frames.slice();
  invalid[0] = 2;
  await assert.rejects(() => decode({ ...tensor, buffers: [invalid] }), { lanceCode: 'CORRUPT_FILE', message: /invalid definition/u });
});

test('validates dense General frame boundaries', async () => {
  const compressed = compressLanceBuffer({ zstd: zstdCompressSync }, 'zstd', word(42));
  const frame = concat([Uint8Array.of(0), word(compressed.length), compressed]);
  const options = { compression: general(flat(32)), offsetBits: 32 };
  assert.deepEqual((await decode({ ...options, buffers: indexed([frame, Uint8Array.of(1)]) }))
    .items.map((item) => item.value), [42, null]);
  for (const [rows, message] of [
    [[new Uint8Array(), frame], /control word is truncated/u],
    [[Uint8Array.of(0, 1), frame], /length prefix is truncated/u],
    [[concat([Uint8Array.of(0), word(1), compressed]), frame], /length does not match/u],
    [[frame, Uint8Array.of(1, 42)], /null row contains value bytes/u],
  ]) {
    await assert.rejects(() => decode({ ...options, buffers: indexed(rows) }), { lanceCode: 'CORRUPT_FILE', message });
  }
});
