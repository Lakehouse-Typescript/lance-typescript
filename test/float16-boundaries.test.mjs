import assert from 'node:assert/strict';
import { test } from 'node:test';
import { makeArrowPrimitiveVector } from '../dist/table/dataset.js';
import { LanceFileReader } from '../dist/file/reader.js';
import { writePrimitiveLanceFile } from '../dist/file/primitive-writer.js';
import { encodeFloat16 } from '../dist/file/float16.js';
import { numberToFloatBits } from '../dist/file/pco.js';

function halfValue(bits) {
  const sign = bits & 0x8000 ? -1 : 1;
  const exponent = (bits >>> 10) & 31;
  const fraction = bits & 1023;
  if (exponent === 31) return fraction ? NaN : sign * Infinity;
  return sign * (exponent === 0 ? fraction * 2 ** -24 : (1024 + fraction) * 2 ** (exponent - 25));
}

test('Float16 rounds every finite value and midpoint to even', () => {
  for (let bits = 0; bits <= 0x7bff; bits += 1) {
    const value = halfValue(bits);
    assert.equal(encodeFloat16(value), bits);
    assert.equal(encodeFloat16(-value), bits | 0x8000);
    if (bits === 0x7bff) continue;
    const next = halfValue(bits + 1);
    const midpoint = (value + next) / 2;
    const even = bits % 2 === 0 ? bits : bits + 1;
    assert.equal(encodeFloat16(midpoint), even);
    assert.equal(encodeFloat16(-midpoint), even | 0x8000);
    assert.equal(encodeFloat16((value + midpoint) / 2), bits);
    assert.equal(encodeFloat16((midpoint + next) / 2), bits + 1);
  }
  for (const [value, bits] of [[Number.MIN_VALUE, 0], [-Number.MIN_VALUE, 0x8000],
    [65519, 0x7bff], [65520, 0x7c00], [-65520, 0xfc00], [Number.MAX_VALUE, 0x7c00],
    [Infinity, 0x7c00], [-Infinity, 0xfc00], [NaN, 0x7e00]]) {
    assert.equal(encodeFloat16(value), bits);
  }
});

test('Pcodec rounds Float16 directly at midpoint boundaries', () => {
  for (let bits = 0; bits < 0x7bff; bits += 1) {
    const lower = halfValue(bits);
    const upper = halfValue(bits + 1);
    const midpoint = (lower + upper) / 2;
    const delta = (upper - lower) * 2 ** -30;
    const even = bits % 2 === 0 ? bits : bits + 1;
    for (const [value, expected] of [
      [midpoint - delta, bits], [midpoint, even], [midpoint + delta, bits + 1],
    ]) {
      assert.equal(numberToFloatBits(value, 16), BigInt(expected));
      assert.equal(numberToFloatBits(-value, 16), BigInt(expected | 0x8000));
    }
  }
});

test('Arrow and Lance use the same Float16 rounding at boundaries', async () => {
  const values = [0, -0, 2 ** -25, 3 * 2 ** -26, -3 * 2 ** -26, 2 ** -14 - 2 ** -25,
    1 + 2 ** -11 - 2 ** -40, 1 + 2 ** -11, 1 + 2 ** -11 + 2 ** -40,
    65504, 65519, 65520, -65520, Infinity, -Infinity, NaN, null];
  const bits = [0, 0x8000, 0, 1, 0x8001, 0x0400, 0x3c00, 0x3c00, 0x3c01,
    0x7bff, 0x7bff, 0x7c00, 0xfc00, 0x7c00, 0xfc00, 0x7e00, 0];
  const vector = makeArrowPrimitiveVector(values, 'halffloat');
  assert.deepEqual(Array.from(new Uint16Array(vector.buffers[1].buffer, vector.buffers[1].byteOffset, values.length)), bits);
  const schema = { metadata: new Map(), fields: [{ id: 0, parentId: -1, name: 'value',
    kind: 'leaf', logicalType: 'halffloat', nullable: true, metadata: new Map() }] };
  for (const minor of [1, 2]) {
    const reader = await LanceFileReader.open(writePrimitiveLanceFile({ schema,
      columns: [{ fieldId: 0, values }], version: { major: 2, minor } }));
    const decoded = [];
    for await (const value of reader.streamPrimitiveColumn(0, 'halffloat')) decoded.push(value);
    assert.deepEqual(decoded, bits.map((value, index) => values[index] === null ? null : halfValue(value)));
  }
});
