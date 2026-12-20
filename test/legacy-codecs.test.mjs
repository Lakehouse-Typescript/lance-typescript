import assert from 'node:assert/strict';
import { test } from 'node:test';
import { createFsstEncoder } from '../dist/file/fsst.js';
import { decodePackedStructPage, decodePrimitivePage } from '../dist/file/primitive-reader.js';
import { concatBytes, encodeProtoBytes, encodeProtoUint } from '../dist/protobuf/writer.js';

const empty = new Uint8Array();
const variant = (tag, body = empty) => encodeProtoBytes(tag, body);
const uint = (tag, value) => encodeProtoUint(tag, BigInt(value));
const flat = (bits, index = 0) => variant(1, concatBytes([uint(1, bits), encodeProtoBytes(2, uint(1, index))]));

function words(values, width) {
  const result = new Uint8Array(values.length * width / 8);
  const view = new DataView(result.buffer);
  values.forEach((value, index) => {
    const offset = index * width / 8;
    if (width === 8) view.setUint8(offset, Number(value));
    else if (width === 16) view.setUint16(offset, Number(value), true);
    else if (width === 32) view.setUint32(offset, Number(value), true);
    else view.setBigUint64(offset, BigInt.asUintN(64, BigInt(value)), true);
  });
  return result;
}

async function decode(encoding, buffers, logicalType, count) {
  const reader = { async readPageBuffers() { return buffers; } };
  const page = { numRows: BigInt(count), priority: 0n, buffers: [], encoding: {
    location: { kind: 'direct', value: empty }, layout: 'legacy-array', layoutPayload: encoding,
  } };
  return decodePrimitivePage(reader, 0, 0, page, logicalType);
}

function packedBlock(values, width, bits) {
  const result = new Uint8Array(bits * 128);
  const lanes = 1024 / width;
  const order = [0, 4, 2, 6, 1, 5, 3, 7];
  for (let row = 0; row < width; row += 1) {
    for (let lane = 0; lane < lanes; lane += 1) {
      const value = BigInt(values[order[Math.floor(row / 8)] * 16 + (row % 8) * 128 + lane] ?? 0);
      for (let bit = 0; bit < bits; bit += 1) {
        if ((value & (1n << BigInt(bit))) === 0n) continue;
        const position = row * bits + bit;
        const byte = (Math.floor(position / width) * lanes + lane) * (width / 8) + Math.floor((position % width) / 8);
        result[byte] |= 1 << (position % 8);
      }
    }
  }
  return result;
}

function bitpacked(tag, bits, width, signed = false) {
  return variant(tag, concatBytes([uint(1, bits), uint(2, width), encodeProtoBytes(3, empty),
    ...(signed ? [uint(4, 1)] : [])]));
}

test('decodes signed and unsigned legacy bitpacked integers', async () => {
  const signed = [-4, -1, 0, 3, 2];
  const bytes = new Uint8Array(Math.ceil(signed.length * 3 / 8));
  signed.forEach((value, index) => {
    for (let bit = 0; bit < 3; bit += 1) {
      if ((value & (1 << bit)) !== 0) bytes[Math.floor((index * 3 + bit) / 8)] |= 1 << ((index * 3 + bit) % 8);
    }
  });
  assert.deepEqual(await decode(bitpacked(10, 3, 32, true), [bytes], 'int32', signed.length), signed);
  for (const [width, type, bits] of [[8, 'uint8', 3], [16, 'int16', 9], [32, 'uint32', 19], [64, 'uint64', 37]]) {
    const mask = (1n << BigInt(bits)) - 1n;
    const values = Array.from({ length: 1043 }, (_, index) => (BigInt(index * 137) & mask));
    const payload = concatBytes([packedBlock(values.slice(0, 1024), width, bits), packedBlock(values.slice(1024), width, bits)]);
    const expected = width === 64 ? values : values.map(Number);
    assert.deepEqual(await decode(bitpacked(12, bits, width), [payload], type, values.length), expected, type);
  }
  assert.deepEqual(await decode(bitpacked(12, 0, 32), [empty], 'int32', 5), [0, 0, 0, 0, 0]);
  await assert.rejects(() => decode(bitpacked(10, 0, 32), [empty], 'int32', 1), { lanceCode: 'CORRUPT_FILE' });
  await assert.rejects(() => decode(bitpacked(10, 3, 32, true), [bytes], 'uint32', signed.length), { lanceCode: 'CORRUPT_FILE' });
});

test('decodes legacy inline and out-of-line FastLanes blocks with both tail layouts', async () => {
  const values = Array.from({ length: 1031 }, (_, index) => index % 32);
  const first = packedBlock(values.slice(0, 1024), 32, 5);
  const tail = packedBlock(values.slice(1024), 32, 5);
  const inline = variant(14, uint(2, 32));
  const outOfLine = variant(15, concatBytes([uint(2, 32), uint(3, 5)]));
  const header = words([5], 32);
  assert.deepEqual(await decode(inline, [concatBytes([header, first, header, tail])], 'uint32', values.length), values);
  for (const suffix of [tail, words(values.slice(1024), 32)]) {
    assert.deepEqual(await decode(outOfLine, [concatBytes([first, suffix])], 'uint32', values.length), values);
  }
});

test('decodes legacy RLE, byte-stream splits, and fixed-size binary', async () => {
  assert.deepEqual(await decode(variant(19, uint(1, 16)), [words([3, 7, 65535], 16), Uint8Array.of(2, 1, 3)], 'int16', 6),
    [3, 3, 7, -1, -1, -1]);
  const values = [1.25, -2.5, 0, 123.5];
  const raw = new Uint8Array(values.length * 4);
  const view = new DataView(raw.buffer);
  values.forEach((value, index) => view.setFloat32(index * 4, value, true));
  const split = Uint8Array.from({ length: raw.length }, (_, index) => raw[(index % values.length) * 4 + Math.floor(index / values.length)]);
  assert.deepEqual(await decode(variant(21, uint(1, 32)), [split], 'float', values.length), values);
  const binary = variant(11, concatBytes([encodeProtoBytes(1, flat(8)), uint(2, 3)]));
  assert.deepEqual(await decode(binary, [Uint8Array.of(1, 2, 3, 4, 5, 6)], 'fixed_size_binary:3', 2),
    [Uint8Array.of(1, 2, 3), Uint8Array.of(4, 5, 6)]);
  await assert.rejects(() => decode(variant(19, uint(1, 16)), [words([1], 16), Uint8Array.of(0)], 'int16', 1),
    { lanceCode: 'CORRUPT_FILE' });
});

test('decodes fixed-size legacy UTF-8 values and rejects malformed text', async () => {
  const encoding = variant(11, concatBytes([encodeProtoBytes(1, flat(8)), uint(2, 3)]));
  const data = new TextEncoder().encode('éaéz');
  for (const type of ['string', 'large_string']) {
    assert.deepEqual(await decode(encoding, [data], type, 2), ['éa', 'éz']);
    await assert.rejects(() => decode(encoding, [Uint8Array.of(255, 97, 98)], type, 1),
      { lanceCode: 'CORRUPT_FILE', message: /invalid UTF-8/ });
  }
});

test('decodes legacy binary and FSST values from explicit buffers', async () => {
  const binary = variant(6, concatBytes([encodeProtoBytes(1, flat(64, 0)), encodeProtoBytes(2, flat(8, 1)), uint(3, 6)]));
  assert.deepEqual(await decode(binary, [words([3, 9, 5], 64), new TextEncoder().encode('abcde')], 'string', 3),
    ['abc', null, 'de']);
  const text = Array.from({ length: 20 }, (_, index) => new TextEncoder().encode(`repeated words ${index % 3} repeated words`));
  const fsst = createFsstEncoder(text);
  assert.ok(fsst);
  const encoded = text.map((value) => fsst.encode(value));
  let end = 0;
  const offsets = encoded.map((value) => end += value.byteLength);
  const child = variant(6, concatBytes([encodeProtoBytes(1, flat(64, 0)), encodeProtoBytes(2, flat(8, 1)), uint(3, end + 1)]));
  const encoding = variant(8, concatBytes([encodeProtoBytes(1, child), encodeProtoBytes(2, fsst.symbolTable)]));
  assert.deepEqual(await decode(encoding, [words(offsets, 64), concatBytes(encoded)], 'string', text.length),
    text.map((value) => new TextDecoder().decode(value)));
});

test('accepts the default null adjustment on an empty legacy binary page', async () => {
  const binary = variant(6, concatBytes([encodeProtoBytes(1, flat(64, 0)), encodeProtoBytes(2, flat(8, 1))]));
  assert.deepEqual(await decode(binary, [empty, empty], 'string', 0), []);
  await assert.rejects(() => decode(binary, [words([0], 64), empty], 'string', 1),
    { lanceCode: 'CORRUPT_FILE', message: /null adjustment must be positive/ });
});

test('decodes legacy constants for strings, binary, and null values', async () => {
  const text = new TextEncoder().encode('café');
  const constant = variant(13, encodeProtoBytes(1, text));
  assert.deepEqual(await decode(constant, [], 'string', 3), ['café', 'café', 'café']);
  assert.deepEqual(await decode(constant, [], 'large_string', 2), ['café', 'café']);
  assert.deepEqual(await decode(constant, [], 'binary', 2), [text, text]);
  assert.deepEqual(await decode(variant(13), [], 'null', 3), [null, null, null]);
  await assert.rejects(() => decode(variant(13, encodeProtoBytes(1, Uint8Array.of(255))), [], 'string', 1),
    { lanceCode: 'CORRUPT_FILE', message: /invalid UTF-8/ });
  await assert.rejects(() => decode(constant, [], 'int32', 1), { lanceCode: 'CORRUPT_FILE' });
});

test('decodes nullable legacy packed Structs with nested fixed-size lists', async () => {
  const nonNull = (child) => variant(2, variant(1, encodeProtoBytes(1, child)));
  const list = (size, child) => variant(3, concatBytes([uint(1, size), encodeProtoBytes(2, child), uint(3, 1)]));
  const children = [nonNull(flat(32)), flat(8), list(2, list(2, flat(16)))];
  const packed = variant(9, concatBytes([
    ...children.map((child) => encodeProtoBytes(1, child)), encodeProtoBytes(2, empty),
  ]));
  const nullable = variant(2, variant(2, concatBytes([
    encodeProtoBytes(1, flat(1, 1)), encodeProtoBytes(2, nonNull(packed)),
  ])));
  const row = (id, flag, outer, inner, items) => {
    const result = new Uint8Array(15);
    const view = new DataView(result.buffer);
    view.setInt32(0, id, true);
    result.set([Number(flag), outer, inner], 4);
    items.forEach((value, index) => view.setInt16(7 + index * 2, value, true));
    return result;
  };
  const data = concatBytes([
    row(1, true, 3, 13, [1, 0, 3, 4]), row(2, false, 3, 15, [0, 0, 0, 0]),
    row(3, false, 1, 3, [5, 6, 0, 0]),
  ]);
  const fields = [
    { name: 'id', logicalType: 'int32', nullable: false },
    { name: 'flag', logicalType: 'bool', nullable: false },
    { name: 'tensor', logicalType: 'fixed_size_list:fixed_size_list:int16:2:2', nullable: false,
      fixedSizeListItemNullability: [true, true] },
  ];
  const reader = { version: { major: 2, minor: 0 }, readPageBuffers: async () => [data, Uint8Array.of(5)] };
  const page = (encoding) => ({ numRows: 3n, priority: 0n, buffers: [{}, {}],
    encoding: { layout: 'legacy-array', location: { kind: 'direct' }, layoutPayload: encoding } });
  assert.deepEqual(await decodePackedStructPage(reader, 0, 0, page(nullable), fields, true), [
    { id: 1, flag: true, tensor: [[1, null], [3, 4]] }, null,
    { id: 3, flag: false, tensor: [[5, 6], null] },
  ]);
  const allNull = variant(2, variant(3));
  assert.deepEqual(await decodePackedStructPage(reader, 0, 0, page(allNull), fields, true), [null, null, null]);
  await assert.rejects(() => decodePackedStructPage(reader, 0, 0, page(allNull), fields), { lanceCode: 'CORRUPT_FILE' });
  await assert.rejects(() => decodePackedStructPage(reader, 0, 0, page(nullable), fields), { lanceCode: 'CORRUPT_FILE' });
});
