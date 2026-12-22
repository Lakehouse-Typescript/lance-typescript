import assert from 'node:assert/strict';
import { test } from 'node:test';
import { zstdCompressSync, zstdDecompressSync } from 'node:zlib';
import { compressLanceBuffer, decompressLanceBuffer } from '../dist/file/compression.js';
import { createFsstEncoder } from '../dist/file/fsst.js';
import { decodePackedStructPage } from '../dist/file/primitive-reader.js';
import { concatBytes as concat, encodeProtoBytes as bytes, encodeProtoUint as uint } from '../dist/protobuf/writer.js';

const empty = new Uint8Array();
const flat = (width) => bytes(1, uint(1, BigInt(width)));
const tensor = (size, leaf) => bytes(11, concat([uint(1, BigInt(size)), bytes(2, leaf)]));
const general = (child) => bytes(10, concat([bytes(1, uint(1, 2n)), bytes(3, child)]));
const fixed = (codec, bits) => concat([bytes(1, codec), uint(2, BigInt(bits))]);
const variable = (codec, bits) => concat([bytes(1, codec), uint(3, BigInt(bits))]);
const packed = (...fields) => bytes(13, concat(fields.map((field) => bytes(1, field))));
const field = (logicalType, extra = {}) => ({ name: 'value', logicalType, nullable: false, ...extra });

test('reads dense chunked PackedStruct rows with nullable roots', async () => {
  const compression = bytes(12, concat([uint(1, 32n), uint(1, 32n), bytes(2, flat(64))]));
  const levels = bytes(2, flat(16));
  const chunked = concat([bytes(1, compression), bytes(2, levels), uint(4, 1n), uint(5, 4n)]);
  const layout = concat([bytes(1, bytes(1, uint(1, 3n))), bytes(2, bytes(1, chunked))]);
  const block = new Uint8Array(48);
  const view = new DataView(block.buffer);
  view.setUint16(0, 4, true);
  view.setUint16(2, 8, true);
  view.setUint32(4, 32, true);
  [0, 1, 0, 0].forEach((value, row) => view.setUint16(8 + row * 2, value, true));
  for (let row = 0; row < 4; row += 1) {
    view.setInt32(16 + row * 8, row, true);
    view.setFloat32(20 + row * 8, row / 8, true);
  }
  const metadata = new Uint8Array(4);
  new DataView(metadata.buffer).setUint32(0, 80, true);
  const page = { numRows: 4n, encoding: { layout: 'planar', location: { kind: 'direct' }, layoutPayload: layout } };
  const fields = [field('int32', { name: 'number' }), field('float', { name: 'score' })];
  const read = (buffers, nullable) => decodePackedStructPage({
    version: { major: 2, minor: 3 }, readPageBuffers: async () => buffers,
  }, 0, 0, page, fields, nullable);
  assert.deepEqual(await read([metadata, block], true), [
    { number: 0, score: 0 }, null, { number: 2, score: 0.25 }, { number: 3, score: 0.375 },
  ]);
  await assert.rejects(() => read([metadata, block], false), { lanceCode: 'CORRUPT_FILE' });
  await assert.rejects(() => read([metadata, block.subarray(0, 47)], true), { lanceCode: 'CORRUPT_FILE' });
});

function decode(compression, fields, {
  fixedBits = 32n, offsetBits, rows = 2n, buffers = [], layer = 1n, definitionBits = 0n, nullableRoot = false,
} = {}) {
  const descriptor = concat([
    bytes(1, compression), bytes(2, definitionBits === 0n ? empty : uint(2, definitionBits)),
    ...(fixedBits === null ? [] : [uint(3, fixedBits)]),
    ...(offsetBits === undefined ? [] : [uint(4, offsetBits)]),
    uint(5, rows), uint(6, rows),
  ]);
  const layout = concat([bytes(1, bytes(1, uint(1, layer))), bytes(2, bytes(2, descriptor))]);
  const page = { numRows: rows, encoding: { layout: 'planar', location: { kind: 'direct' }, layoutPayload: layout } };
  const reader = { version: { major: 2, minor: 3 }, readPageBuffers: async () => buffers,
    decompressBuffer: (scheme, data, size) => decompressLanceBuffer({ zstd: (value, _size, maxOutputLength) =>
      zstdDecompressSync(value, maxOutputLength === undefined ? {} : { maxOutputLength }) }, scheme, data, size) };
  return decodePackedStructPage(reader, 0, 0, page, fields, nullableRoot);
}

test('validates planar PackedStruct field layouts', async () => {
  const scalar = field('int32');
  const string = field('string');
  const struct = field('struct', { children: [field('int32')] });
  const list = field('fixed_size_list:int32:4');
  const cases = [
    [packed(), [scalar], 'CORRUPT_FILE', /field count/],
    [packed(uint(2, 32n)), [scalar], 'CORRUPT_FILE', /layout is incomplete/],
    [packed(concat([bytes(1, flat(32)), uint(2, 32n), uint(3, 32n)])), [scalar], 'CORRUPT_FILE', /layout is incomplete/],
    [packed(fixed(flat(32), 7)), [scalar], 'CORRUPT_FILE', /field width is invalid/],
    [packed(variable(flat(32), 16)), [string], 'CORRUPT_FILE', /field width is invalid/],
    [packed(fixed(flat(32), 32)), [field('int32', { nullable: true })], 'UNSUPPORTED_FEATURE', /fields must be non-nullable/],
    [packed(fixed(flat(32), 32)), [struct], 'UNSUPPORTED_FEATURE', /requires child fields and VariablePackedStruct/],
    [packed(fixed(packed(fixed(flat(32), 32)), 16)), [struct], 'CORRUPT_FILE', /Nested PackedStruct fixed width/],
    [packed(variable(packed(fixed(flat(32), 32)), 16)), [struct], 'CORRUPT_FILE', /field width is invalid/],
    [packed(fixed(general(tensor(4, flat(32))), 128)), [list], 'CORRUPT_FILE', /cannot use General compression/],
    [packed(fixed(flat(32), 0)), [scalar], 'CORRUPT_FILE', /Zero-width PackedStruct field/],
    [packed(fixed(flat(32), 32)), [string], 'UNSUPPORTED_FEATURE', /must use Variable\(Range\)/],
    [packed(fixed(flat(16), 16)), [scalar], 'CORRUPT_FILE', /width or codec does not match/],
    [packed(variable(bytes(2, bytes(1, flat(64))), 64)), [string], 'CORRUPT_FILE', /length width does not match/],
    [packed(variable(flat(32), 32)), [scalar], 'UNSUPPORTED_FEATURE', /requires a General encoding/],
  ];
  for (const [compression, fields, code, message] of cases) {
    await assert.rejects(() => decode(compression, fields), { lanceCode: code, message });
  }
});

test('reads fixed PackedStruct widths in packed and unpacked protobuf fields', async () => {
  const fixedPacked = (widths, values) => bytes(12, concat([
    ...widths.map((width) => uint(1, BigInt(width))), bytes(2, values),
  ]));
  const fields = [field('int16', { name: 'number' }), field('bool', { name: 'flag' })];
  const buffers = [Uint8Array.of(42, 0, 1, 7, 0, 0)];
  const packedWidths = bytes(1, Uint8Array.of(16, 8));
  const mixedWidths = concat([uint(1, 16n), bytes(1, Uint8Array.of(8))]);
  for (const widths of [packedWidths, mixedWidths, concat([uint(1, 16n), uint(1, 8n)])]) {
    const compression = bytes(12, concat([widths, bytes(2, flat(24))]));
    assert.deepEqual(await decode(compression, fields, { fixedBits: 24n, buffers }), [
      { number: 42, flag: true }, { number: 7, flag: false },
    ]);
  }
  const tensor = field('fixed_size_list:bool:3');
  assert.deepEqual(await decode(fixedPacked([8], flat(8)), [tensor], {
    fixedBits: 8n, buffers: [Uint8Array.of(5, 2)],
  }), [{ value: [true, false, true] }, { value: [false, true, false] }]);

  const invalid = [
    [fixedPacked([], flat(0)), fields, /fixed field widths/],
    [fixedPacked([16, 0], flat(16)), fields, /fixed field widths/],
    [fixedPacked([16, 7], flat(23)), fields, /fixed field widths/],
    [fixedPacked([16, 8], flat(16)), fields, /Flat value width does not match/],
    [fixedPacked([8, 16], flat(24)), fields, /width does not match field/],
    [fixedPacked([16, 8], bytes(3, empty)), fields, /matching uncompressed Flat/],
    [fixedPacked([8], flat(8)), [field('string')], /requires a fixed-width leaf/],
    [fixedPacked([8], flat(8)), [field('fixed_size_list:null:8')], /requires fixed-width items/],
  ];
  for (const [compression, schema, message] of invalid) {
    await assert.rejects(() => decode(compression, schema), { message });
  }
});

test('reads nested fixed fields inside a variable PackedStruct wrapper', async () => {
  const nested = packed(variable(packed(fixed(flat(32), 32)), 32));
  const fields = [field('struct', { children: [field('int32')] })];
  assert.deepEqual(await decode(nested, fields, {
    fixedBits: null, offsetBits: 32n, rows: 1n, buffers: variableFrame(Uint8Array.of(17, 0, 0, 0)),
  }), [{ value: { value: 17 } }]);
});

function variableFrame(value, bits = 32) {
  const width = bits / 8;
  const data = new Uint8Array(width * 2 + value.length);
  const view = new DataView(data.buffer);
  if (bits === 32) {
    view.setUint32(0, width + value.length, true);
    view.setUint32(width, value.length, true);
  } else {
    view.setBigUint64(0, BigInt(width + value.length), true);
    view.setBigUint64(width, BigInt(value.length), true);
  }
  data.set(value, width * 2);
  return [data, Uint8Array.of(0, data.length)];
}

test('validates and decodes variable PackedStruct field codecs', async () => {
  const text = field('string');
  const variableCodec = bytes(2, bytes(1, flat(32)));
  const options = (value) => ({ fixedBits: null, offsetBits: 32n, rows: 1n, buffers: variableFrame(value) });
  const encoded = new TextEncoder().encode('shared words shared words shared words');
  const fsst = createFsstEncoder([encoded, encoded, encoded]);
  assert.ok(fsst);
  const fsstCodec = bytes(6, concat([bytes(1, fsst.symbolTable), bytes(2, variableCodec)]));
  for (const [codec, data] of [
    [variableCodec, encoded],
    [fsstCodec, fsst.encode(encoded)],
    [general(variableCodec), compressLanceBuffer({ zstd: zstdCompressSync }, 'zstd', encoded)],
  ]) {
    const result = await decode(packed(variable(codec, 32)), [text], options(data));
    assert.deepEqual(result, [{ value: new TextDecoder().decode(encoded) }]);
  }
  const invalid = [
    [bytes(10, bytes(1, uint(1, 2n))), 'CORRUPT_FILE', /General encoding is incomplete/],
    [general(bytes(13, empty)), 'UNSUPPORTED_FEATURE', /unsupported General inner encoding/],
    [bytes(6, empty), 'CORRUPT_FILE', /FSST field.*incomplete/],
    [bytes(6, concat([bytes(1, fsst.symbolTable), bytes(2, flat(32))])), 'UNSUPPORTED_FEATURE', /needs Variable values/],
    [bytes(6, concat([bytes(1, fsst.symbolTable), bytes(2, bytes(2, empty))])), 'CORRUPT_FILE', /no offsets descriptor/],
    [bytes(6, concat([bytes(1, fsst.symbolTable), bytes(2, bytes(2, bytes(1, bytes(3, empty))))])),
      'UNSUPPORTED_FEATURE', /needs plain Flat offsets/],
    [bytes(2, empty), 'CORRUPT_FILE', /Variable encoding has no offsets/],
    [bytes(2, bytes(1, bytes(3, empty))), 'UNSUPPORTED_FEATURE', /offsets must use plain Flat/],
  ];
  for (const [codec, code, message] of invalid) {
    await assert.rejects(() => decode(packed(variable(codec, 32)), [text], options(encoded)), { lanceCode: code, message });
  }
  await assert.rejects(() => decode(packed(variable(variableCodec, 32)), [text], options(Uint8Array.of(0xc3, 0x28))),
    { lanceCode: 'CORRUPT_FILE', message: /invalid UTF-8/ });

  const wide = bytes(2, bytes(1, flat(64)));
  assert.deepEqual(await decode(packed(variable(wide, 64)), [field('large_string')], {
    fixedBits: null, offsetBits: 64n, rows: 1n, buffers: variableFrame(encoded, 64),
  }), [{ value: new TextDecoder().decode(encoded) }]);
  assert.deepEqual(await decode(packed(variable(variableCodec, 32)), [text], options(empty)), [{ value: '' }]);
  const compressed = compressLanceBuffer({ zstd: zstdCompressSync }, 'zstd', encoded);
  const twice = compressLanceBuffer({ zstd: zstdCompressSync }, 'zstd', compressed);
  assert.deepEqual(await decode(packed(variable(general(general(variableCodec)), 32)), [text], options(twice)),
    [{ value: new TextDecoder().decode(encoded) }]);
});

test('validates nullable PackedStruct row boundaries', async () => {
  const codec = packed(variable(bytes(2, bytes(1, flat(32))), 32));
  const fields = [field('string')];
  const data = Uint8Array.of(0, 5, 0, 0, 0, 1, 0, 0, 0, 97, 1);
  const options = (value, offsets) => ({
    fixedBits: null, offsetBits: 32n, rows: 2n, layer: 3n, definitionBits: 1n, nullableRoot: true,
    buffers: [value, Uint8Array.from(offsets)],
  });
  assert.deepEqual(await decode(codec, fields, options(data, [0, 10, 11])), [{ value: 'a' }, null]);
  const badDefinition = data.slice();
  badDefinition[0] = 2;
  const badLength = data.slice();
  badLength[1] = 99;
  for (const [value, offsets, message] of [
    [badDefinition, [0, 10, 11], /invalid definition level/],
    [badLength, [0, 10, 11], /row length does not match/],
    [data, [0, 3, 11], /length prefix is truncated/],
    [data, [0, 9, 11], /row length does not match/],
    [data, [0, 11, 11], /row length does not match/],
  ]) {
    await assert.rejects(() => decode(codec, fields, options(value, offsets)), { lanceCode: 'CORRUPT_FILE', message });
  }
  await assert.rejects(() => decode(codec, fields, { ...options(data, [0, 10, 11]), nullableRoot: false }),
    { lanceCode: 'CORRUPT_FILE', message: /Non-nullable PackedStruct root/ });
});
