import assert from 'node:assert/strict';
import { test } from 'node:test';
import {
  LanceRoaringDeletionVectorBuilder,
  parseLanceRoaringBitmap,
  writeLanceRoaringDeletionVector,
} from '../dist/table/deletion-vector.js';

function expand(ranges) {
  const values = [];
  for (const [start, end] of ranges) for (let value = start; value < end; value += 1n) values.push(value);
  return values;
}

test('encodes and reads mixed Roaring containers across uint32 boundaries', () => {
  const ranges = [[10n, 1000n], [65530n, 65542n]];
  for (let index = 0; index < 50; index += 1) {
    const offset = 65536n + BigInt(20 + index * 3);
    ranges.push([offset, offset + 1n]);
  }
  for (let index = 0; index < 5000; index += 1) {
    const offset = 131072n + BigInt(index * 2);
    ranges.push([offset, offset + 1n]);
  }
  ranges.push([0xffff_fff0n, 0x1_0000_0000n]);
  const builder = new LanceRoaringDeletionVectorBuilder();
  for (const [start, end] of ranges) builder.addRange(start, end);
  const encoded = builder.finish();
  const view = new DataView(encoded.buffer, encoded.byteOffset, encoded.byteLength);
  assert.equal(view.getUint16(0, true), 12347);
  assert.notEqual(encoded[4] & 1, 0);
  const expected = expand(ranges);
  const vector = parseLanceRoaringBitmap(encoded, 0x1_0000_0000n);
  assert.equal(vector.cardinality, BigInt(expected.length));
  assert.deepEqual([...vector.values()], expected);
  for (const value of [0n, 9n, 10n, 999n, 1000n, 65535n, 65536n, 131073n, 0xffff_ffffn, 0x1_0000_0000n, -1n]) {
    assert.equal(vector.has(value), expected.includes(value), String(value));
  }

  const uncompressedRuns = writeLanceRoaringDeletionVector([...expected].reverse().concat(expected.slice(0, 3)));
  const other = parseLanceRoaringBitmap(uncompressedRuns, 0x1_0000_0000n);
  assert.deepEqual([...other.values()], expected);
  assert.equal(other.has(131072n + 9998n), true);
  assert.throws(() => parseLanceRoaringBitmap(encoded, 0xffff_ffffn), { lanceCode: 'CORRUPT_FILE' });
  assert.throws(() => builder.addRange(0n, 1n), { lanceCode: 'INVALID_ARGUMENT' });
  assert.throws(() => builder.finish(), { lanceCode: 'INVALID_ARGUMENT' });
});

test('validates Roaring range ordering, size limits and empty vectors', () => {
  const empty = new LanceRoaringDeletionVectorBuilder().finish(8);
  const vector = parseLanceRoaringBitmap(empty, 0n);
  assert.equal(vector.cardinality, 0n);
  assert.equal(vector.has(0n), false);
  assert.equal(vector.has(-1n), false);
  assert.deepEqual([...parseLanceRoaringBitmap(writeLanceRoaringDeletionVector([]), 0n).values()], []);
  for (const [start, end] of [[-1n, 1n], [1n, 1n], [2n, 1n], [0n, 0x1_0000_0001n]]) {
    assert.throws(() => new LanceRoaringDeletionVectorBuilder().addRange(start, end), { lanceCode: 'INVALID_ARGUMENT' });
  }
  const builder = new LanceRoaringDeletionVectorBuilder();
  builder.addRange(5n, 10n);
  assert.throws(() => builder.addRange(9n, 11n), { lanceCode: 'INVALID_ARGUMENT' });
  assert.throws(() => builder.finish(8), { lanceCode: 'UNSUPPORTED_FEATURE' });
  assert.throws(() => new LanceRoaringDeletionVectorBuilder().finish(7), { lanceCode: 'INVALID_ARGUMENT' });
  assert.throws(() => writeLanceRoaringDeletionVector([0n], 8), { lanceCode: 'UNSUPPORTED_FEATURE' });
  assert.throws(() => writeLanceRoaringDeletionVector([-1n]), { lanceCode: 'INVALID_ARGUMENT' });
  assert.throws(() => writeLanceRoaringDeletionVector([0x1_0000_0000n]), { lanceCode: 'INVALID_ARGUMENT' });
});

test('validates portable Roaring run, array and bitmap payloads', () => {
  // A portable run container with two inclusive ranges and no offsets.
  const run = new Uint8Array(19);
  const runView = new DataView(run.buffer);
  runView.setUint32(0, 12347, true);
  run[4] = 1;
  runView.setUint16(5, 2, true);
  runView.setUint16(7, 5, true);
  runView.setUint16(9, 2, true);
  runView.setUint16(11, 4, true);
  runView.setUint16(13, 2, true);
  runView.setUint16(15, 20, true);
  runView.setUint16(17, 2, true);
  const vector = parseLanceRoaringBitmap(run, 3n << 16n);
  assert.deepEqual([...vector.values()], [4, 5, 6, 20, 21, 22].map((low) => (2n << 16n) + BigInt(low)));
  for (const change of [
    (bytes) => { bytes[4] = 0x81; },
    (bytes) => { new DataView(bytes.buffer).setUint16(15, 5, true); },
    (bytes) => { new DataView(bytes.buffer).setUint16(7, 4, true); },
  ]) {
    const corrupt = run.slice();
    change(corrupt);
    assert.throws(() => parseLanceRoaringBitmap(corrupt, 3n << 16n), { lanceCode: 'CORRUPT_FILE' });
  }
  const array = writeLanceRoaringDeletionVector([1n, 3n]);
  const badArray = array.slice();
  new DataView(badArray.buffer).setUint16(18, 1, true);
  assert.throws(() => parseLanceRoaringBitmap(badArray, 4n), { lanceCode: 'CORRUPT_FILE' });
  const badOffset = array.slice();
  new DataView(badOffset.buffer).setUint32(12, 0, true);
  assert.throws(() => parseLanceRoaringBitmap(badOffset, 4n), { lanceCode: 'CORRUPT_FILE' });
  const bitmap = writeLanceRoaringDeletionVector(Array.from({ length: 4097 }, (_, index) => BigInt(index * 2)));
  bitmap[16] ^= 1;
  assert.throws(() => parseLanceRoaringBitmap(bitmap, 10000n), { lanceCode: 'CORRUPT_FILE' });
});
