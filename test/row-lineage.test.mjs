import assert from 'node:assert/strict';
import { test } from 'node:test';
import { concatBytes, encodeProtoBytes, encodeProtoUint } from '../dist/protobuf/writer.js';
import {
  parseLanceRowDatasetVersionSequence, parseLanceRowIdSequence, writeLanceRowDatasetVersionRunSequence,
  writeLanceRowDatasetVersionSequence, writeLanceRowIdRangeSequence, writeLanceRowIdSequence,
} from '../dist/table/row-lineage.js';

function values(sequence) {
  return Array.from({ length: Number(sequence.length) }, (_, index) => sequence.valueAt(BigInt(index)));
}

test('round-trips row IDs with ranges, packed offsets, and full-width values', () => {
  for (const ids of [[], [1n], [10n, 11n, 12n], [100n, 105n, 110n], [0n, 65536n, 100000n],
    [0n, 1n << 40n, (1n << 64n) - 1n], [5n, 1n, 5n], [(1n << 64n) - 1n]]) {
    const parsed = parseLanceRowIdSequence(writeLanceRowIdSequence(ids));
    assert.deepEqual(values(parsed), ids);
    assert.equal(parsed.maxValue, ids.length === 0 ? undefined : ids.reduce((a, b) => a > b ? a : b));
    assert.throws(() => parsed.valueAt(parsed.length), { lanceCode: 'INVALID_ARGUMENT' });
  }
  assert.deepEqual(values(parseLanceRowIdSequence(writeLanceRowIdRangeSequence(20n, 3n))), [20n, 21n, 22n]);
  assert.throws(() => writeLanceRowIdRangeSequence((1n << 64n) - 1n, 1n), { lanceCode: 'INVALID_ARGUMENT' });
});

test('reads ranges with holes and bitmaps across byte boundaries', () => {
  const offsets = new Uint8Array(6);
  const view = new DataView(offsets.buffer);
  [1, 4, 9].forEach((value, index) => view.setUint16(index * 2, value, true));
  const encodedArray = encodeProtoBytes(1, concatBytes([encodeProtoUint(1, 10n), encodeProtoBytes(2, offsets)]));
  const range = (kind, extra) => encodeProtoBytes(1, encodeProtoBytes(kind, concatBytes([
    encodeProtoUint(1, 10n), encodeProtoUint(2, 22n), encodeProtoBytes(3, extra),
  ])));
  const holes = parseLanceRowIdSequence(range(2, encodedArray));
  assert.deepEqual(values(holes), [10n, 12n, 13n, 15n, 16n, 17n, 18n, 20n, 21n]);
  assert.equal(holes.maxValue, 21n);
  const bitmap = parseLanceRowIdSequence(range(3, Uint8Array.of(0b10000101, 0b00000110)));
  assert.deepEqual(values(bitmap), [10n, 12n, 17n, 19n, 20n]);
  assert.equal(bitmap.maxValue, 20n);
  assert.throws(() => parseLanceRowIdSequence(range(3, Uint8Array.of(0, 0xf0))), { lanceCode: 'CORRUPT_FILE' });
});

test('round-trips version runs and validates sequence bounds', () => {
  const versions = [1n, 1n, 4n, 4n, 4n, 2n];
  const encoded = writeLanceRowDatasetVersionSequence(versions);
  assert.deepEqual(values(parseLanceRowDatasetVersionSequence(encoded, 6n)), versions);
  assert.deepEqual(values(parseLanceRowDatasetVersionSequence(writeLanceRowDatasetVersionRunSequence(3n, 8n))), [8n, 8n, 8n]);
  assert.throws(() => parseLanceRowDatasetVersionSequence(encoded, 5n), { lanceCode: 'CORRUPT_FILE' });
  assert.throws(() => writeLanceRowIdSequence([-1n]), { lanceCode: 'INVALID_ARGUMENT' });
  assert.throws(() => parseLanceRowIdSequence(writeLanceRowIdSequence([1n])).valueAt(-1), { lanceCode: 'INVALID_ARGUMENT' });
});

test('counts row-version spans in every encoded form', () => {
  const range = concatBytes([encodeProtoUint(1, 0n), encodeProtoUint(2, 4n)]);
  const array = (values) => {
    const bytes = new Uint8Array(values.length * 8);
    const view = new DataView(bytes.buffer);
    values.forEach((value, index) => view.setBigUint64(index * 8, BigInt(value), true));
    return encodeProtoBytes(3, encodeProtoBytes(2, bytes));
  };
  const span = (kind, extra) => encodeProtoBytes(kind, extra === undefined ? range
    : concatBytes([range, encodeProtoBytes(3, extra)]));
  const run = (segment) => encodeProtoBytes(1, concatBytes([encodeProtoBytes(1, segment), encodeProtoUint(2, 7n)]));
  for (const segment of [span(2, array([])), span(3, Uint8Array.of(15))]) {
    assert.deepEqual(values(parseLanceRowDatasetVersionSequence(run(segment), 4n)), [7n, 7n, 7n, 7n]);
  }
  for (const kind of [4, 5]) {
    const contiguous = encodeProtoBytes(kind, array([0, 1, 2, 3]));
    assert.deepEqual(values(parseLanceRowDatasetVersionSequence(run(contiguous), 4n)), [7n, 7n, 7n, 7n]);
  }
  for (const [segment, count] of [[span(2, array([1])), 3], [span(3, Uint8Array.of(13)), 3],
    [encodeProtoBytes(5, array([9, 2])), 2]]) {
    assert.deepEqual(values(parseLanceRowDatasetVersionSequence(run(segment), BigInt(count))), Array(count).fill(7n));
  }
});

test('validates row-lineage indexes and writer inputs', () => {
  const sequence = parseLanceRowIdSequence(writeLanceRowIdSequence([3n, 5n]));
  assert.equal(sequence.valueAt(0), 3n);
  assert.equal(sequence.valueAt(1n), 5n);
  for (const index of [-1n, -1, 0.5, Number.MAX_SAFE_INTEGER + 1, '0', 2n]) {
    assert.throws(() => sequence.valueAt(index), { lanceCode: 'INVALID_ARGUMENT' });
  }
  for (const operation of [
    () => writeLanceRowIdSequence(null),
    () => writeLanceRowDatasetVersionSequence(null),
    () => writeLanceRowDatasetVersionSequence([0n, -1n]),
    () => writeLanceRowIdRangeSequence(-1n, 1n),
    () => writeLanceRowDatasetVersionRunSequence(1n, 1n << 64n),
  ]) {
    assert.throws(operation, { lanceCode: 'INVALID_ARGUMENT' });
  }
  assert.equal(parseLanceRowIdSequence(writeLanceRowIdRangeSequence(4n, 0n)).length, 0n);
  assert.equal(parseLanceRowDatasetVersionSequence(writeLanceRowDatasetVersionRunSequence(0n, 1n), 0n).length, 0n);
});

test('rejects inconsistent row-lineage encodings', () => {
  const range = concatBytes([encodeProtoUint(1, 10n), encodeProtoUint(2, 14n)]);
  const segment = (kind, bytes) => encodeProtoBytes(1, encodeProtoBytes(kind, bytes));
  const array = (offsets, extra = []) => encodeProtoBytes(1, concatBytes([
    encodeProtoUint(1, 10n), ...extra, encodeProtoBytes(2, offsets),
  ]));
  const holeRange = (offsets, extra) => segment(2, concatBytes([
    range, encodeProtoBytes(3, array(offsets, extra)),
  ]));
  for (const bytes of [
    holeRange(Uint8Array.of(0, 0), [encodeProtoUint(1, 11n)]),
    holeRange(Uint8Array.of(2, 0, 1, 0)),
    holeRange(Uint8Array.of(4, 0)),
    segment(3, concatBytes([range, encodeProtoBytes(3, Uint8Array.of(0))])),
    segment(1, concatBytes([encodeProtoUint(1, 14n), encodeProtoUint(2, 10n)])),
  ]) {
    assert.throws(() => parseLanceRowIdSequence(bytes), { lanceCode: 'CORRUPT_FILE' });
  }
  const run = (span, version) => encodeProtoBytes(1, concatBytes([
    encodeProtoBytes(1, span), ...(version === undefined ? [] : [encodeProtoUint(2, version)]),
  ]));
  const span = (start, end) => encodeProtoBytes(1, concatBytes([
    encodeProtoUint(1, start), encodeProtoUint(2, end),
  ]));
  assert.throws(() => parseLanceRowDatasetVersionSequence(run(span(0n, 2n))), { lanceCode: 'CORRUPT_FILE' });
  const runs = concatBytes([run(span(7n, 9n), 1n), run(span(3n, 4n), 2n)]);
  assert.deepEqual(values(parseLanceRowDatasetVersionSequence(runs, 3n)), [1n, 1n, 2n]);
  assert.throws(() => parseLanceRowDatasetVersionSequence(runs, 4n), { lanceCode: 'CORRUPT_FILE' });
});
