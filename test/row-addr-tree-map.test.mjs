import assert from 'node:assert/strict';
import { test } from 'node:test';
import { writeLanceRoaringDeletionVector } from '../dist/table/deletion-vector.js';
import {
  parseLanceRowAddrTreeMap,
  writeLanceRowAddrTreeMap,
  writeLanceRowAddrTreeMapFromBitmaps,
} from '../dist/table/row-addr-tree-map.js';

test('reads bitmap rows, whole fragments, and remapped fragment IDs', () => {
  const rows = new Map([[9n, 12n], [4n, 8n], [6n, 5n], [11n, 2n]]);
  const bytes = writeLanceRowAddrTreeMapFromBitmaps(new Map([
    [7n, writeLanceRoaringDeletionVector([0n, 1n, 2n, 4n, 7n, 8n])],
    [4n, new Uint8Array()],
    [6n, writeLanceRoaringDeletionVector([1n, 3n])],
    [11n, new Uint8Array()],
  ]));
  const padded = new Uint8Array(bytes.length + 4);
  padded.set(bytes, 2);
  const result = parseLanceRowAddrTreeMap(padded.subarray(2, -2), new Set([4n, 9n]), rows, new Map([[7, 9]]));
  assert.deepEqual(result, new Map([
    [4n, [{ start: 0n, end: 8n }]],
    [9n, [{ start: 0n, end: 3n }, { start: 4n, end: 5n }, { start: 7n, end: 9n }]],
  ]));
  assert.deepEqual(parseLanceRowAddrTreeMap(writeLanceRowAddrTreeMap(new Map([
    [4n, []], [9n, [3n, 2n, 2n, 10n]],
  ])), new Set([4n, 9n]), rows), new Map([
    [9n, [{ start: 2n, end: 4n }, { start: 10n, end: 11n }]],
  ]));
});

test('rejects malformed row maps and conflicting fragment aliases', () => {
  const covered = new Set([1n, 2n]);
  const rows = new Map([[1n, 5n], [2n, 5n]]);
  const valid = writeLanceRowAddrTreeMap(new Map([[1n, [1n, 4n]], [2n, [2n]]]));
  const mutate = (offset, value) => {
    const bytes = valid.slice();
    new DataView(bytes.buffer).setUint32(offset, value, true);
    return bytes;
  };
  for (const [bytes, aliases, message] of [
    [new Uint8Array(3), undefined, /truncated/],
    [mutate(0, 100), undefined, /fragment count/],
    [mutate(8, valid.length), undefined, /extends past/],
    [Uint8Array.from([...valid, 0]), undefined, /trailing bytes/],
    [valid, new Map([[1, 2]]), /duplicate fragments/],
  ]) {
    assert.throws(() => parseLanceRowAddrTreeMap(bytes, covered, rows, aliases), message);
  }
  const duplicate = writeLanceRowAddrTreeMapFromBitmaps(new Map([
    [1n, new Uint8Array()], [2n, new Uint8Array()],
  ]));
  new DataView(duplicate.buffer).setUint32(12, 1, true);
  assert.throws(() => parseLanceRowAddrTreeMap(duplicate, covered, rows), /duplicate fragments/);
  const outside = writeLanceRowAddrTreeMap(new Map([[1n, [5n]]]));
  assert.throws(() => parseLanceRowAddrTreeMap(outside, covered, rows), /outside|exceeds|range/i);
  assert.throws(() => writeLanceRowAddrTreeMap(new Map([[-1n, [0n]]])), { lanceCode: 'UNSUPPORTED_FEATURE' });
  assert.throws(() => writeLanceRowAddrTreeMapFromBitmaps(new Map([[0x1_0000_0000n, new Uint8Array()]])), {
    lanceCode: 'UNSUPPORTED_FEATURE',
  });
});

test('matches physical row intervals across sparse, dense, and remapped fragments', () => {
  let state = 123456789;
  const random = () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state;
  };
  const intervals = (selected, count) => {
    const result = [];
    for (let row = 0; row < count; row += 1) {
      if (!selected.has(row)) continue;
      const last = result.at(-1);
      if (last?.end === BigInt(row)) last.end += 1n;
      else result.push({ start: BigInt(row), end: BigInt(row + 1) });
    }
    return result;
  };
  for (let trial = 0; trial < 120; trial += 1) {
    const bitmaps = new Map();
    const expected = new Map();
    const covered = new Set([1n, 4n]);
    const rows = new Map([[1n, 300n], [4n, 300n], [8n, 300n]]);
    for (const [source, target] of [[1n, 1n], [17n, 4n], [8n, 8n]]) {
      const whole = (random() & 7) === 0;
      const offsets = Array.from({ length: 1 + random() % 450 }, () => BigInt(random() % 300));
      bitmaps.set(source, whole ? new Uint8Array() : writeLanceRoaringDeletionVector(offsets));
      if (covered.has(target)) {
        expected.set(target, whole ? [{ start: 0n, end: 300n }] : intervals(new Set(offsets.map(Number)), 300));
      }
    }
    assert.deepEqual(parseLanceRowAddrTreeMap(writeLanceRowAddrTreeMapFromBitmaps(bitmaps),
      covered, rows, new Map([[17, 4]])), expected);
  }
  const bytes = writeLanceRowAddrTreeMap(new Map([[2n, [0n, 1n, 65535n, 65536n, 65537n, 0xffff_ffffn]]]));
  assert.deepEqual(parseLanceRowAddrTreeMap(bytes, new Set([2n]), new Map([[2n, 0x1_0000_0000n]])),
    new Map([[2n, [{ start: 0n, end: 2n }, { start: 65535n, end: 65538n },
      { start: 0xffff_ffffn, end: 0x1_0000_0000n }]]]));
});
