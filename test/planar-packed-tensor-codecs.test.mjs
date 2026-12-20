import assert from 'node:assert/strict';
import { test } from 'node:test';
import { decodePackedStructPage } from '../dist/file/primitive-reader.js';
import { concatBytes as concat, encodeProtoBytes as bytes, encodeProtoUint as uint } from '../dist/protobuf/writer.js';

const flat = (bits) => bytes(1, uint(1, BigInt(bits)));
const tensor = (dimension, leaf) => bytes(11, concat([uint(1, BigInt(dimension)), bytes(2, leaf)]));
const words = (values, width) => {
  const data = new Uint8Array(values.length * width / 8);
  const view = new DataView(data.buffer);
  values.forEach((value, index) => width === 8 ? view.setUint8(index, value) :
    width === 32 ? view.setUint32(index * 4, value >>> 0, true) : view.setBigUint64(index * 8, BigInt(value), true));
  return data;
};

function fastLanes(values, packedBits) {
  const result = new Uint8Array(packedBits * 128);
  const view = new DataView(result.buffer);
  const order = [0, 4, 2, 6, 1, 5, 3, 7];
  for (let row = 0; row < 32; row += 1) {
    for (let lane = 0; lane < 32; lane += 1) {
      const value = values[order[Math.floor(row / 8)] * 16 + (row % 8) * 128 + lane] ?? 0;
      const bitOffset = row * packedBits;
      const offset = (Math.floor(bitOffset / 32) * 32 + lane) * 4;
      const shift = bitOffset % 32;
      view.setUint32(offset, view.getUint32(offset, true) | (value << shift), true);
      if (shift + packedBits > 32) {
        view.setUint32(offset + 128, view.getUint32(offset + 128, true) | (value >>> (32 - shift)), true);
      }
    }
  }
  return result;
}

function denseBits(values, bits) {
  const result = new Uint8Array(Math.ceil(values.length * bits / 8));
  values.forEach((value, index) => {
    for (let bit = 0; bit < bits; bit += 1) {
      if (value & (1 << bit)) result[(index * bits + bit) >> 3] |= 1 << ((index * bits + bit) & 7);
    }
  });
  return result;
}

function decode(dimension, leaf, frames, variable = false, scalar = 'int32', compression) {
  const rowBytes = frames[0].length;
  const packed = bytes(13, bytes(1, concat([bytes(1, compression ?? tensor(dimension, leaf)),
    uint(variable ? 3 : 2, BigInt(variable ? 32 : rowBytes * 8))])));
  const values = concat([bytes(1, packed), uint(variable ? 4 : 3, BigInt(variable ? 32 : rowBytes * 8)),
    uint(5, BigInt(frames.length)), uint(6, BigInt(frames.length))]);
  const layout = concat([bytes(1, bytes(1, uint(1, 1n))), bytes(2, bytes(2, values))]);
  let buffers;
  if (variable) {
    const offsets = [0];
    const rows = frames.map((frame) => {
      const payload = concat([words([frame.length], 32), frame]);
      offsets.push(offsets.at(-1) + 4 + payload.length);
      return concat([words([payload.length], 32), payload]);
    });
    buffers = [concat(rows), words(offsets, 32)];
  } else {
    buffers = [concat(frames)];
  }
  const page = { numRows: BigInt(frames.length), priority: 0n, buffers: buffers.map(() => ({})),
    encoding: { layout: 'planar', location: { kind: 'direct' }, layoutPayload: layout } };
  const reader = { version: { major: 2, minor: 3 }, readPageBuffers: async () => buffers };
  return decodePackedStructPage(reader, 0, 0, page, [{ name: 'tensor',
    logicalType: `fixed_size_list:${scalar}:${dimension}`, nullable: false,
    fixedSizeListItemNullability: [scalar === 'null'] }]);
}

test('reads packed Boolean and constant tensor leaves', async () => {
  const booleanFrames = [Uint8Array.of(0x55, 0x15), Uint8Array.of(0xaa, 0x0a)];
  assert.deepEqual(await decode(13, flat(1), booleanFrames, false, 'bool'),
    booleanFrames.map((frame) => ({ tensor: Array.from({ length: 13 }, (_, index) =>
      (frame[index >> 3] & (1 << (index & 7))) !== 0) })));
  const constant = bytes(3, bytes(1, words([42], 32)));
  assert.deepEqual(await decode(4, constant, [new Uint8Array(), new Uint8Array()]),
    [{ tensor: [42, 42, 42, 42] }, { tensor: [42, 42, 42, 42] }]);
  assert.deepEqual(await decode(4, bytes(3, new Uint8Array()), [new Uint8Array()], false, 'null'),
    [{ tensor: [null, null, null, null] }]);
});

test('reads packed tensor axis deltas', async () => {
  const compression = bytes(16, concat([
    bytes(1, tensor(4, flat(32))), uint(2, 4n), uint(3, 1n),
  ]));
  const frames = [words([10, 2, -4, 7], 32), words([-3, 1, 1, 1], 32)];
  assert.deepEqual(await decode(4, flat(32), frames, false, 'int32', compression),
    [{ tensor: [10, 12, 8, 15] }, { tensor: [-3, -2, -1, 0] }]);
});

test('reads fixed-width packed tensors with alternate leaf codecs', async () => {
  const decodeFixed = (dimension, scalar, compression, frame, nullableItems = false, declaredBits = frame.length * 8) => {
    const descriptor = bytes(13, bytes(1, concat([bytes(1, compression), uint(2, BigInt(declaredBits))])));
    const zipped = concat([bytes(1, descriptor), uint(3, BigInt(declaredBits)), uint(5, 1n), uint(6, 1n)]);
    const layout = concat([bytes(1, bytes(1, uint(1, 1n))), bytes(2, bytes(2, zipped))]);
    const page = { numRows: 1n, priority: 0n, buffers: [{}],
      encoding: { layout: 'planar', location: { kind: 'direct' }, layoutPayload: layout } };
    const reader = { version: { major: 2, minor: 3 }, readPageBuffers: async () => [frame] };
    return decodePackedStructPage(reader, 0, 0, page, [{ name: 'tensor',
      logicalType: `fixed_size_list:${scalar}:${dimension}`, nullable: false,
      fixedSizeListItemNullability: [nullableItems] }]);
  };
  const values = Array.from({ length: 1024 }, (_, index) => index % 4);
  const packed = fastLanes(values, 2);
  const rle = bytes(8, concat([bytes(1, flat(32)), bytes(2, flat(8))]));
  const shifted = bytes(20, concat([uint(1, 32n), uint(2, 2n), uint(3, 8n)]));
  const shiftedValues = Array.from({ length: 1031 }, (_, index) => index % 4);
  const shiftedFrame = concat([fastLanes(shiftedValues.slice(0, 1024), 2), denseBits(shiftedValues.slice(1024), 2)]);
  const delta = bytes(16, concat([bytes(1, tensor(4, flat(32))), uint(2, 4n), uint(3, 1n)]));
  const nullableBool = bytes(11, concat([uint(1, 4n), bytes(2, flat(1)), uint(3, 1n)]));
  const cases = [
    [1024, 'int32', tensor(1024, bytes(4, concat([uint(1, 32n), uint(3, 2n)]))), packed, values],
    [1024, 'int32', tensor(1024, bytes(5, uint(1, 32n))), concat([words([2], 32), packed]), values],
    [8, 'int32', tensor(8, rle), concat([words([8], 64), words([42, -5], 32), Uint8Array.of(3, 5)]),
      [42, 42, 42, -5, -5, -5, -5, -5]],
    [4, 'int32', tensor(4, bytes(9, uint(1, 32n))), Uint8Array.of(10, 20, 30, 40,
      0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0), [10, 20, 30, 40]],
    [4, 'int32', tensor(4, shifted), denseBits([0, 1, 2, 3], 2), [0, 256, 512, 768]],
    [1031, 'int32', tensor(1031, shifted), shiftedFrame, shiftedValues.map((value) => value * 256)],
    [4, 'int32', delta, words([10, 2, -4, 7], 32), [10, 12, 8, 15]],
    [4, 'int32', tensor(4, bytes(3, bytes(1, words([42], 32)))), new Uint8Array(), [42, 42, 42, 42]],
    [4, 'bool', nullableBool, Uint8Array.of(0b1011, 0b1001), [true, false, null, true], true],
  ];
  for (const [dimension, scalar, encoding, frame, expected, nullable] of cases) {
    assert.deepEqual(await decodeFixed(dimension, scalar, encoding, frame, nullable), [{ tensor: expected }]);
    await assert.rejects(() => decodeFixed(dimension, scalar, encoding, frame, nullable, frame.length * 8 + 8),
      { lanceCode: 'CORRUPT_FILE' });
  }
});

test('reads packed Struct tensors with alternate fixed-width leaf codecs', async () => {
  const dimension = 512;
  const rows = [0, 1].map((row) => Array.from({ length: dimension }, (_, index) => (index + row) % 4));
  const expected = rows.map((tensor) => ({ tensor }));
  const packed = rows.map((row) => fastLanes(row, 2));
  assert.deepEqual(await decode(dimension, bytes(4, concat([uint(1, 32n), uint(3, 2n)])), packed), expected);
  assert.deepEqual(await decode(dimension, bytes(5, uint(1, 32n)),
    packed.map((frame) => concat([words([2], 32), frame]))), expected);
  assert.deepEqual(await decode(dimension, bytes(9, uint(1, 32n)), rows.map((row) => {
    const raw = words(row, 32);
    return Uint8Array.from({ length: raw.length }, (_, index) => raw[(index % dimension) * 4 + Math.floor(index / dimension)]);
  })), expected);

  const shifted = bytes(20, concat([uint(1, 32n), uint(2, 2n), uint(3, 8n)]));
  assert.deepEqual(await decode(dimension, shifted, rows.map((row) => denseBits(row, 2))),
    rows.map((row) => ({ tensor: row.map((value) => value * 256) })));
});

test('reads variable-length packed Struct tensor RLE frames', async () => {
  const leaf = bytes(8, concat([bytes(1, flat(32)), bytes(2, flat(16))]));
  const runs = [
    { values: [4, -7], lengths: [3, 5] },
    { values: [8, 9, 10], lengths: [1, 2, 5] },
  ];
  const frames = runs.map(({ values, lengths }) => concat([words([values.length * 4], 64), words(values, 32),
    Uint8Array.from(lengths.flatMap((length) => [length, 0]))]));
  const expected = runs.map(({ values, lengths }) => ({ tensor: values.flatMap((value, index) =>
    new Array(lengths[index]).fill(value)) }));
  assert.deepEqual(await decode(8, leaf, frames, true), expected);
  const corrupt = frames.map((frame) => frame.slice());
  corrupt[0][0] = 255;
  await assert.rejects(() => decode(8, leaf, corrupt, true), { lanceCode: 'CORRUPT_FILE' });
});

function packedDecimal128(values, bits) {
  const unsigned = values.map((value) => BigInt.asUintN(128, value));
  const rawWords = (words, width) => Uint8Array.from(words.flatMap((word) =>
    Array.from({ length: width }, (_, byte) => Number((word >> BigInt(byte * 8)) & 255n))));
  if (bits === 128) return rawWords(unsigned, 16);
  const pack64 = (words, width) => {
    const result = new Uint8Array(width * 128);
    if (width === 0) return result;
    const view = new DataView(result.buffer);
    const order = [0, 4, 2, 6, 1, 5, 3, 7];
    for (let row = 0; row < 64; row += 1) {
      for (let lane = 0; lane < 16; lane += 1) {
        const value = words[order[Math.floor(row / 8)] * 16 + (row % 8) * 128 + lane];
        const bit = row * width;
        const offset = (Math.floor(bit / 64) * 16 + lane) * 8;
        const shift = bit % 64;
        view.setBigUint64(offset, view.getBigUint64(offset, true) | BigInt.asUintN(64, value << BigInt(shift)), true);
        if (shift + width > 64) {
          view.setBigUint64(offset + 128, view.getBigUint64(offset + 128, true) | (value >> BigInt(64 - shift)), true);
        }
      }
    }
    return result;
  };
  return bits <= 64 ? pack64(unsigned, bits) : concat([
    rawWords(unsigned.map((value) => BigInt.asUintN(64, value)), 8),
    pack64(unsigned.map((value) => value >> 64n), bits - 64),
  ]);
}

test('reads 128-bit packed decimal tensor blocks at different widths', async () => {
  for (const [bits, makeValue] of [
    [0, () => 0n],
    [48, (index) => (1n << 47n) + BigInt(index)],
    [81, (index) => (1n << 80n) + BigInt(index)],
    [128, (index) => index % 2 ? -(1n << 100n) - BigInt(index) : (1n << 120n) + BigInt(index)],
  ]) {
    const tensorValues = Array.from({ length: 1024 }, (_, index) => makeValue(index));
    const leaf = bytes(4, concat([uint(1, 128n), uint(3, BigInt(bits))]));
    assert.deepEqual(await decode(1024, leaf, [packedDecimal128(tensorValues, bits)], false, 'decimal:128:38:0'),
      [{ tensor: tensorValues }], `packed width ${bits}`);
  }
});
