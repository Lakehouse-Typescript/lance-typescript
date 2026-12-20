import assert from 'node:assert/strict';
import { test } from 'node:test';
import { zstdCompressSync, zstdDecompressSync } from 'node:zlib';
import { compressLanceBuffer, decompressLanceBuffer } from '../dist/file/compression.js';
import { decodePrimitiveColumnLevelsPage } from '../dist/file/primitive-reader.js';
import { concatBytes, encodeProtoBytes as bytes, encodeProtoUint as uint } from '../dist/protobuf/writer.js';

const flat = (bits) => bytes(1, uint(1, BigInt(bits)));
const variable = (bits) => bytes(2, bytes(1, flat(bits)));
const range = (bits, length) => bytes(2, bytes(1, bytes(14, concatBytes([
  uint(1, BigInt(bits)), uint(3, BigInt(length)),
]))));
const general = (encoding) => bytes(10, concatBytes([bytes(1, uint(1, 2n)), bytes(3, encoding)]));
const list = (size, child) => bytes(11, concatBytes([uint(1, BigInt(size)), bytes(2, child)]));
const constant = (value) => bytes(3, bytes(1, value));

function words(values, bits) {
  const result = new Uint8Array(values.length * bits / 8);
  const view = new DataView(result.buffer);
  values.forEach((value, index) => {
    if (bits === 8) view.setUint8(index, Number(value));
    else if (bits === 16) view.setUint16(index * 2, Number(value), true);
    else if (bits === 32) view.setUint32(index * 4, Number(value), true);
    else view.setBigUint64(index * 8, BigInt(value), true);
  });
  return result;
}

function framed(value, bits) {
  return concatBytes([words([value.byteLength], bits), value]);
}

function indexed(rows, width = 32) {
  const offsets = [0];
  for (const row of rows) offsets.push(offsets.at(-1) + row.byteLength);
  return [concatBytes(rows), words(offsets, width)];
}

function decode({ layers, compression, valueBits, offsetBits, repetitionBits = 0, definitionBits = 0,
  numRows, numItems = numRows, numVisible = numRows, buffers, type }) {
  const structure = bytes(1, concatBytes(layers.map((layer) => uint(1, BigInt(layer)))));
  const descriptor = concatBytes([
    bytes(1, compression),
    bytes(2, concatBytes([uint(1, BigInt(repetitionBits)), uint(2, BigInt(definitionBits))])),
    ...(valueBits === undefined ? [] : [uint(3, BigInt(valueBits))]),
    ...(offsetBits === undefined ? [] : [uint(4, BigInt(offsetBits))]),
    uint(5, BigInt(numItems)), uint(6, BigInt(numVisible)),
  ]);
  const page = {
    numRows: BigInt(numRows), priority: 0n, buffers: buffers.map(() => ({})),
    encoding: { layout: 'planar', location: { kind: 'direct' },
      layoutPayload: concatBytes([bytes(1, structure), bytes(2, bytes(2, descriptor))]) },
  };
  const reader = {
    version: { major: 2, minor: 3 }, materializedPageRowCount: Number,
    readPageBuffers: async () => buffers,
    decompressBuffer: (scheme, encoded, size) => decompressLanceBuffer(
      { zstd: (input, _size, maxOutputLength) => zstdDecompressSync(input,
        maxOutputLength === undefined ? {} : { maxOutputLength }) }, scheme, encoded, size),
  };
  return decodePrimitiveColumnLevelsPage(reader, 0, 0, page, type);
}

function item(repetitionLevel, definitionLevel, value) {
  return { repetitionLevel, definitionLevel, value };
}

test('reads dense fixed-width and constant values with null controls and legacy padding', async () => {
  const values = [42, -5, 0];
  const raw = concatBytes(values.map((value, i) => concatBytes([
    Uint8Array.of(i === 1 ? 1 : 0), words([value], 32),
  ])));
  const options = { layers: [3], compression: flat(32), valueBits: 32,
    definitionBits: 1, numRows: 3, type: 'int32', buffers: [raw] };
  assert.deepEqual((await decode(options)).items, [item(0, 0, 42), item(0, 1, null), item(0, 0, 0)]);

  const noNulls = { ...options, layers: [1], definitionBits: 0,
    buffers: [concatBytes(values.map((value) => words([value], 32)))] };
  const padded = concatBytes(values.map((value) => concatBytes([Uint8Array.of(0), words([value], 32)])));
  const expected = values.map((value) => item(0, 0, value));
  assert.deepEqual((await decode(noNulls)).items, expected);
  assert.deepEqual((await decode({ ...noNulls, buffers: [padded] })).items, expected);
  padded[0] = 1;
  await assert.rejects(() => decode({ ...noNulls, buffers: [padded] }), /padding/u);

  const constantOptions = { ...options, compression: constant(words([42], 32)), valueBits: 0,
    buffers: [Uint8Array.of(0, 1, 0)] };
  assert.deepEqual((await decode(constantOptions)).items, [item(0, 0, 42), item(0, 1, null), item(0, 0, 42)]);
  await assert.rejects(() => decode({ ...constantOptions, buffers: [Uint8Array.of(0, 2, 0)] }), /definition/u);
});

test('reads dense variable values and fixed-length ranges at both offset widths', async () => {
  const encoder = new TextEncoder();
  for (const [type, bits] of [['string', 32], ['large_string', 64], ['binary', 32], ['large_binary', 64]]) {
    const binary = type.includes('binary');
    const values = ['é', null, 'ab'];
    const encoded = values.map((value) => value === null ? null : encoder.encode(value));
    const expected = values.map((value, i) => item(0, Number(value === null),
      value === null ? null : binary ? encoded[i] : value));
    const rows = encoded.map((value) => value === null ? Uint8Array.of(1)
      : concatBytes([Uint8Array.of(0), framed(value, bits)]));
    const options = { layers: [3], compression: variable(bits), offsetBits: bits, definitionBits: 1,
      numRows: 3, type };
    for (const width of [16, 32, 64]) {
      assert.deepEqual((await decode({ ...options, buffers: indexed(rows, width) })).items, expected);
    }

    const fixedRows = encoded.map((value) => concatBytes([
      Uint8Array.of(Number(value === null)), value ?? new Uint8Array(2),
    ]));
    const fixedOptions = { ...options, compression: range(bits, 2), offsetBits: undefined,
      valueBits: 16, buffers: [concatBytes(fixedRows)] };
    assert.deepEqual((await decode(fixedOptions)).items, expected);

    const compressed = encoded.map((value) => value === null ? Uint8Array.of(1)
      : concatBytes([Uint8Array.of(0), framed(compressLanceBuffer({ zstd: zstdCompressSync }, 'zstd', value), bits)]));
    const generalOptions = { ...options, compression: general(range(bits, 2)), buffers: indexed(compressed, 32) };
    assert.deepEqual((await decode(generalOptions)).items, expected);
  }
});

test('rejects nonzero fixed-length range starts', async () => {
  const compression = bytes(2, bytes(1, bytes(14, concatBytes([uint(1, 32n), uint(2, 1n), uint(3, 2n)]))));
  await assert.rejects(() => decode({ layers: [1], compression, valueBits: 16, numRows: 2, type: 'string',
    buffers: [new TextEncoder().encode('abcd')] }), { lanceCode: 'CORRUPT_FILE', message: /descriptor is invalid/u });
});

test('reads dense repeated events with empty and null lists and nullable leaves', async () => {
  const row = (events, encode) => concatBytes(events.map(([control, value]) =>
    concatBytes([Uint8Array.of(control), ...(value === undefined ? [] : [encode(value)])])));
  const events = [
    [[4, 10], [1, null], [0, 20]], [[6]], [[7]], [[5, null]], [[4, -2]],
  ];
  const expected = [item(1, 0, 10), item(0, 1, null), item(0, 0, 20), item(1, 2, undefined),
    item(1, 3, undefined), item(1, 1, null), item(1, 0, -2)];
  const options = { layers: [3, 6], repetitionBits: 1, definitionBits: 2, numRows: 5,
    numItems: 7, numVisible: 5, type: 'int32' };
  const fixed = events.map((entries) => row(entries, (value) => words([value ?? 0], 32)));
  assert.deepEqual((await decode({ ...options, compression: flat(32), valueBits: 32,
    buffers: indexed(fixed, 8) })).items, expected);

  const generalRows = events.map((entries) => {
    const parts = entries.map(([control, value]) => {
      if (value === undefined || value === null) return Uint8Array.of(control);
      const compressed = compressLanceBuffer({ zstd: zstdCompressSync }, 'zstd', words([value], 32));
      return concatBytes([Uint8Array.of(control), framed(compressed, 32)]);
    });
    return concatBytes(parts);
  });
  assert.deepEqual((await decode({ ...options, compression: general(flat(32)), offsetBits: 32,
    buffers: indexed(generalRows, 16) })).items, expected);

  const constantRows = events.map((entries) => Uint8Array.from(entries.map(([control]) => control)));
  const constantExpected = expected.map((entry) => ({ ...entry, value: entry.definitionLevel === 0 ? 42 : entry.value }));
  assert.deepEqual((await decode({ ...options, compression: constant(words([42], 32)), valueBits: 0,
    buffers: indexed(constantRows, 8) })).items, constantExpected);

  const bad = fixed.map((value) => value.slice());
  bad[0][0] = 0;
  await assert.rejects(() => decode({ ...options, compression: flat(32), valueBits: 32,
    buffers: indexed(bad, 8) }), /repetition/u);
});

test('reads dense fixed-size list rows and compressed fixed-width frames', async () => {
  const frames = [words([1, -2, 3], 32), words([0, 0, 0], 32), words([4, 5, 6], 32)];
  const rows = frames.map((frame, i) => concatBytes([Uint8Array.of(Number(i === 1)), frame]));
  const options = { layers: [3], compression: list(3, flat(32)), valueBits: 96, definitionBits: 1,
    numRows: 3, type: 'fixed_size_list:int32:3', buffers: [concatBytes(rows)] };
  const expected = [item(0, 0, [1, -2, 3]), item(0, 1, null), item(0, 0, [4, 5, 6])];
  const result = await decode(options);
  assert.deepEqual(result.items, expected);
  assert.deepEqual(result.valueFixedSizeListDimensions, [3]);

  const compressed = frames.map((frame, i) => i === 1 ? Uint8Array.of(1) : concatBytes([
    Uint8Array.of(0), framed(compressLanceBuffer({ zstd: zstdCompressSync }, 'zstd', frame), 32),
  ]));
  const compressedResult = await decode({ ...options, compression: general(list(3, flat(32))),
    valueBits: undefined, offsetBits: 32, buffers: indexed(compressed, 16) });
  assert.deepEqual(compressedResult.items, expected);
});

test('reads fixed-length and compressed variable values in dense repeated pages', async () => {
  const encoder = new TextEncoder();
  const events = [
    [[4, 'ab'], [1, null], [0, 'é']], [[6]], [[7]], [[5, null]], [[4, 'xy']],
  ];
  const expected = [item(1, 0, 'ab'), item(0, 1, null), item(0, 0, 'é'), item(1, 2, undefined),
    item(1, 3, undefined), item(1, 1, null), item(1, 0, 'xy')];
  const options = { layers: [3, 6], repetitionBits: 1, definitionBits: 2, numRows: 5,
    numItems: 7, numVisible: 5 };
  for (const [type, bits, binary] of [['string', 32, false], ['large_string', 64, false],
    ['binary', 32, true], ['large_binary', 64, true]]) {
    const expectedItems = expected.map((entry) => ({ ...entry,
      value: binary && typeof entry.value === 'string' ? encoder.encode(entry.value) : entry.value,
    }));
    const fixed = events.map((entries) => concatBytes(entries.map(([control, value]) => concatBytes([
      Uint8Array.of(control), ...(value === undefined ? [] : [value === null ? new Uint8Array(2) : encoder.encode(value)]),
    ]))));
    assert.deepEqual((await decode({ ...options, type, compression: range(bits, 2), valueBits: 16,
      buffers: indexed(fixed, 16) })).items, expectedItems);

    const compressed = events.map((entries) => concatBytes(entries.map(([control, value]) => concatBytes([
      Uint8Array.of(control), ...(typeof value === 'string' ? [framed(compressLanceBuffer(
        { zstd: zstdCompressSync }, 'zstd', encoder.encode(value),
      ), bits)] : []),
    ]))));
    assert.deepEqual((await decode({ ...options, type, compression: general(range(bits, 2)), offsetBits: bits,
      buffers: indexed(compressed, 32) })).items, expectedItems);
  }
});
