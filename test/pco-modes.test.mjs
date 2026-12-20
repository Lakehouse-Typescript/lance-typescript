import assert from 'node:assert/strict';
import { test } from 'node:test';
import { decodePcoFloatFile, floatBitsToNumber, numberToFloatBits } from '../dist/file/pco.js';
import { encodePcoFloatFile } from '../dist/file/pco-writer.js';

class Bits {
  bytes = [];
  offset = 0;

  write(value, width) {
    const word = BigInt(value);
    for (let bit = 0; bit < width; bit += 1) {
      const index = this.offset >>> 3;
      if (index === this.bytes.length) this.bytes.push(0);
      this.bytes[index] |= Number((word >> BigInt(bit)) & 1n) << (this.offset & 7);
      this.offset += 1;
    }
  }

  align() {
    while ((this.offset & 7) !== 0) this.write(0, 1);
  }

  bin(width, lower) {
    this.write(0, 4);
    this.write(1, 15);
    this.write(lower, width);
    this.write(0, Math.log2(width) + 1);
  }
}

function header(width, count, hint = count) {
  const bits = new Bits();
  for (const byte of [112, 99, 111, 33, 3, { 16: 9, 32: 5, 64: 6 }[width]]) bits.write(byte, 8);
  const hintWidth = hint.toString(2).length;
  bits.write(hintWidth - 1, 6);
  bits.write(hint, hintWidth);
  bits.align();
  for (const byte of [4, 1, { 16: 9, 32: 5, 64: 6 }[width]]) bits.write(byte, 8);
  bits.write(count - 1, 24);
  return bits;
}

function finish(bits) {
  bits.align();
  bits.write(0, 8);
  return Uint8Array.from(bits.bytes);
}

function words(bytes, width) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  return Array.from({ length: bytes.byteLength / (width / 8) }, (_, index) => {
    if (width === 16) return BigInt(view.getUint16(index * 2, true));
    if (width === 32) return BigInt(view.getUint32(index * 4, true));
    return view.getBigUint64(index * 8, true);
  });
}

test('decodes lookback streams across batch boundaries at every float width', () => {
  for (const width of [16, 32, 64]) {
    const count = 257;
    const mid = 1n << BigInt(width - 1);
    const one = numberToFloatBits(1, width);
    const bits = header(width, count);
    bits.write(0, 4);
    bits.write(2, 4);
    bits.write(0, 5);
    bits.write(0, 4);
    bits.write(0, 1);
    bits.bin(32, 1n);
    bits.bin(width, mid + 1n);
    bits.align();
    bits.write(one ^ mid, width);
    const decoded = decodePcoFloatFile(finish(bits), width, count);
    assert.deepEqual(words(decoded, width), Array.from({ length: count }, (_, index) => one + BigInt(index)));
  }
});

test('decodes quantized streams with consecutive and lookback deltas on both latents', () => {
  for (const delta of [1, 2]) {
    for (const secondaryDelta of [false, true]) {
      const bits = header(16, 4);
      bits.write(3, 4);
      bits.write(2, 8);
      bits.write(delta, 4);
      if (delta === 1) bits.write(1, 3);
      else {
        bits.write(0, 5);
        bits.write(0, 4);
      }
      bits.write(secondaryDelta ? 1 : 0, 1);
      if (delta === 2) bits.bin(32, 1n);
      bits.bin(16, 0x8001n);
      bits.bin(16, secondaryDelta ? 0x8001n : 0n);
      bits.align();
      bits.write(0x2f00, 16);
      if (secondaryDelta) bits.write(0, 16);
      const decoded = decodePcoFloatFile(finish(bits), 16, 4);
      const expected = Array.from({ length: 4 }, (_, index) => BigInt(0x3c00 + index * (secondaryDelta ? 5 : 4)));
      assert.deepEqual(words(decoded, 16), expected, `delta ${delta}, secondary ${secondaryDelta}`);
    }
  }
});

test('decodes Conv1 streams with signed weights and checks accumulator limits', () => {
  for (const width of [16, 32]) {
    const sign = 1n << BigInt(width - 1);
    const one = numberToFloatBits(1, width);
    const initial = one ^ sign;
    const bits = header(width, 4);
    bits.write(0, 4);
    bits.write(3, 4);
    bits.write(0, 5);
    bits.write(1n << 63n, 64);
    bits.write(0, 5);
    bits.write((1n << 31n) + 1n, 32);
    bits.bin(width, sign + 1n);
    bits.align();
    bits.write(initial, width);
    const decoded = decodePcoFloatFile(finish(bits), width, 4);
    assert.deepEqual(words(decoded, width), Array.from({ length: 4 }, (_, index) => one + BigInt(index)));
  }

  for (const [width, weight, message] of [
    [16, (1n << 31n) + ((1n << 31n) - 1n), /accumulator width/u],
    [64, 1n << 31n, /64-bit latent/u],
  ]) {
    const bits = header(width, 1);
    bits.write(0, 4);
    bits.write(3, 4);
    bits.write(0, 5);
    bits.write(1n << 63n, 64);
    bits.write(0, 5);
    bits.write(weight, 32);
    bits.bin(width, 0n);
    assert.throws(() => decodePcoFloatFile(finish(bits), width, 1), { lanceCode: 'CORRUPT_FILE', message });
  }
});

test('decodes float multipliers, including NaN payloads', () => {
  for (const [latent, expected] of [[0x8001n, 0x3c00n], [0x9e01n, 0x7e01n]]) {
    const bits = header(16, 3);
    bits.write(2, 4);
    bits.write(0xbc00, 16);
    bits.write(0, 4);
    bits.bin(16, latent);
    bits.bin(16, 0x8000n);
    const decoded = decodePcoFloatFile(finish(bits), 16, 3);
    assert.deepEqual(words(decoded, 16), [expected, expected, expected]);
  }
});

test('round-trips correlated float series through the selected Pcodec modes', () => {
  const count = 256;
  for (const [width, values, level] of [
    [32, Array.from({ length: count }, (_, index) => Math.sin(index / 20)), 12],
    [64, Array.from({ length: count }, (_, index) => Math.round(Math.sin(index / 20) * 100) / 100), 8],
    [16, Array.from({ length: count }, (_, index) => [0, -0, NaN, Infinity, -Infinity, 1, -1, 0.125][index % 8]), 12],
  ]) {
    const input = new Uint8Array(count * width / 8);
    const view = new DataView(input.buffer);
    for (const [index, value] of values.entries()) {
      const bits = numberToFloatBits(value, width);
      assert.ok(Object.is(floatBitsToNumber(bits, width), Math.fround(value)) || width !== 32);
      if (width === 16) view.setUint16(index * 2, Number(bits), true);
      else if (width === 32) view.setUint32(index * 4, Number(bits), true);
      else view.setBigUint64(index * 8, bits, true);
    }
    assert.deepEqual(decodePcoFloatFile(encodePcoFloatFile(input, width, count, 1, level), width, count), input);
  }
});

test('round-trips float series across the Pcodec sampling boundary', () => {
  for (const count of [8192, 8193]) {
    const input = new Uint8Array(count * 4);
    const view = new DataView(input.buffer);
    for (let index = 0; index < count; index += 1) {
      view.setFloat32(index * 4, Math.sin(index / 31) + Math.cos(index / 117) / 8, true);
    }
    const encoded = encodePcoFloatFile(input, 32, count, 1, 1);
    assert.deepEqual(decodePcoFloatFile(encoded, 32, count), input);
  }
});

test('preserves multidimensional float streams across numeric distributions', () => {
  const patterns = [
    (index) => ((index * 73) % 251 - 125) / 100,
    (index) => ((index * 37) % 193 - 96) * Math.PI,
    (index) => ((index * 41) % 127 - 63) / 16,
    (index) => ((index * 29) % 113 - 56) * 1e-20,
    (index) => [0, -0, NaN, Infinity, -Infinity, 0.125][index % 6],
  ];
  const rows = 65;
  for (const width of [16, 32, 64]) {
    for (const [patternIndex, pattern] of patterns.entries()) {
      const dimensions = patternIndex % 2 === 0 ? 3 : 1;
      const bytesPerValue = width / 8;
      const input = new Uint8Array(rows * dimensions * bytesPerValue);
      const view = new DataView(input.buffer);
      for (let index = 0; index < rows * dimensions; index += 1) {
        const bits = numberToFloatBits(pattern(index), width);
        if (width === 16) view.setUint16(index * 2, Number(bits), true);
        else if (width === 32) view.setUint32(index * 4, Number(bits), true);
        else view.setBigUint64(index * 8, bits, true);
      }
      const expected = new Uint8Array(input.length);
      for (let dimension = 0; dimension < dimensions; dimension += 1) {
        for (let row = 0; row < rows; row += 1) {
          const source = (row * dimensions + dimension) * bytesPerValue;
          const target = (dimension * rows + row) * bytesPerValue;
          expected.set(input.subarray(source, source + bytesPerValue), target);
        }
      }
      const encoded = encodePcoFloatFile(input, width, rows, dimensions, patternIndex % 2 === 0 ? 12 : 8);
      assert.deepEqual(decodePcoFloatFile(encoded, width, rows * dimensions), expected, `${width}-bit pattern ${patternIndex}`);
    }
  }
});

test('rejects malformed Pcodec modes, deltas and latent tables', () => {
  const classic = (bits) => { bits.write(0, 4); bits.write(0, 4); };
  const meta = (bits, log, count) => { bits.write(log, 4); bits.write(count, 15); };
  const cases = [
    [(bits) => bits.write(7, 4), /unknown mode/u],
    [(bits) => { bits.write(1, 4); bits.write(0, 16); }, /integer multiplier/u],
    [(bits) => { bits.write(0, 4); bits.write(7, 4); }, /unknown delta/u],
    [(bits) => { bits.write(0, 4); bits.write(1, 4); bits.write(0, 4); }, /delta order/u],
    [(bits) => { bits.write(0, 4); bits.write(2, 4); bits.write(0, 5); bits.write(2, 4); bits.write(0, 1); },
      /lookback state/u],
    [(bits) => { classic(bits); meta(bits, 15, 0); }, /ANS table exceeds/u],
    [(bits) => { classic(bits); meta(bits, 0, 2); }, /ANS table size/u],
    [(bits) => { classic(bits); meta(bits, 1, 1); }, /ANS table size/u],
    [(bits) => { classic(bits); meta(bits, 0, 1); bits.write(0, 16); bits.write(17, 5); }, /bin offset width/u],
    [(bits) => {
      classic(bits); meta(bits, 2, 2);
      for (let index = 0; index < 2; index += 1) { bits.write(0, 2); bits.write(0, 16); bits.write(0, 5); }
    }, /bin weights/u],
    [(bits) => {
      bits.write(0, 4); bits.write(2, 4); bits.write(0, 5); bits.write(0, 4); bits.write(0, 1);
      meta(bits, 0, 1); bits.write(0, 32); bits.write(0, 6);
    }, /lookback bin lower bound/u],
    [(bits) => { bits.write(3, 4); bits.write(0, 8); bits.write(0, 4); meta(bits, 0, 0); meta(bits, 0, 0); },
      /quantization shift/u],
    [(bits) => {
      bits.write(2, 4); bits.write(0x8000, 16); bits.write(0, 4); meta(bits, 0, 0); meta(bits, 0, 0);
    }, /multiplier base/u],
    [(bits) => { classic(bits); meta(bits, 0, 0); }, /no bins/u],
  ];
  for (const [write, message] of cases) {
    const bits = header(16, 1);
    write(bits);
    assert.throws(() => decodePcoFloatFile(finish(bits), 16, 1), { lanceCode: 'CORRUPT_FILE', message });
  }
});

test('validates Pcodec framing and expected output counts', () => {
  const valid = encodePcoFloatFile(Uint8Array.of(0, 0), 16, 1);
  const changed = (index, value) => { const bytes = valid.slice(); bytes[index] = value; return bytes; };
  const wrongHint = header(16, 1, 2);
  wrongHint.write(0, 4); wrongHint.write(0, 4);
  wrongHint.write(0, 4); wrongHint.write(1, 15); wrongHint.write(0x8000, 16); wrongHint.write(0, 5);
  for (const [bytes, width, count, code, message] of [
    [valid, 16, -1, 'CORRUPT_FILE', /expected item count/u],
    [changed(0, 0), 16, 1, 'CORRUPT_FILE', /magic header/u],
    [changed(4, 2), 16, 1, 'UNSUPPORTED_VERSION', /standalone version/u],
    [changed(5, 5), 16, 1, 'CORRUPT_FILE', /uniform number type/u],
    [valid, 16, 0, 'CORRUPT_FILE', /chunk counts/u],
    [valid, 16, 2, 'CORRUPT_FILE', /file count/u],
    [finish(wrongHint), 16, 1, 'CORRUPT_FILE', /size hint/u],
    [Uint8Array.from([...valid, 0]), 16, 1, 'CORRUPT_FILE', /trailing bytes/u],
    [valid, 16, 2 ** 31, 'UNSUPPORTED_FEATURE', /byte limit/u],
  ]) assert.throws(() => decodePcoFloatFile(bytes, width, count), { lanceCode: code, message });
});
