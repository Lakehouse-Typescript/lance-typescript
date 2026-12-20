import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { test } from 'node:test';
import {
  compareLanceFtsSearchOrder,
  decodeLanceFtsSearchAfter,
  encodeLanceFtsSearchAfter,
  fingerprintLanceFtsSearch,
} from '../dist/table/fts-search-after.js';

const tokenFor = (value) => `lfts1.${Buffer.from(JSON.stringify(value)).toString('base64url')}`;

test('binds FTS cursors to the dataset, query, and projected fields', async () => {
  const input = {
    manifestPath: 'table/_versions/4.manifest', datasetVersion: 4n, fieldId: 1,
    query: { kind: 'match', terms: 'red apple' }, fieldIds: [0, 2],
  };
  const expected = createHash('sha256').update(JSON.stringify({ ...input, datasetVersion: '4' })).digest('hex');
  const fingerprint = await fingerprintLanceFtsSearch(input);
  assert.equal(fingerprint, expected);
  assert.equal(await fingerprintLanceFtsSearch(input), fingerprint);
  for (const change of [
    { manifestPath: 'other/_versions/4.manifest' }, { datasetVersion: 5n }, { fieldId: 2 },
    { query: { kind: 'match', terms: 'green apple' } }, { fieldIds: [2, 0] },
  ]) {
    const changed = await fingerprintLanceFtsSearch({ ...input, ...change });
    assert.notEqual(changed, fingerprint);
    const token = encodeLanceFtsSearchAfter({ score: 1.25, rowAddress: 7n }, fingerprint);
    assert.throws(() => decodeLanceFtsSearchAfter(token, changed), { lanceCode: 'INVALID_ARGUMENT' });
  }
});

test('preserves float32 scores and full-width row addresses in FTS cursors', () => {
  const fingerprint = 'query';
  assert.equal(decodeLanceFtsSearchAfter(undefined, fingerprint), undefined);
  for (const score of [-12.75, -0, 0, 2 ** -149, 1 / 3, 123456.75]) {
    for (const rowAddress of [0n, (1n << 64n) - 1n]) {
      const token = encodeLanceFtsSearchAfter({ score, rowAddress }, fingerprint);
      assert.deepEqual(decodeLanceFtsSearchAfter(token, fingerprint), {
        score: score === 0 ? 0 : Math.fround(score), rowAddress,
      });
    }
  }
  for (const rowAddress of [-1n, 1n << 64n]) {
    assert.throws(() => encodeLanceFtsSearchAfter({ score: 1, rowAddress }, fingerprint),
      { lanceCode: 'CORRUPT_FILE' });
  }
  assert.throws(() => encodeLanceFtsSearchAfter({ score: 1, rowAddress: 0n }, 'x'.repeat(4096)),
    { lanceCode: 'UNSUPPORTED_FEATURE' });
});

test('rejects malformed or mismatched FTS cursors consistently', () => {
  const valid = { v: 1, f: 'query', s: 0x3f800000, r: '9' };
  const invalid = [
    null, '', 'wrong.e30', 'lfts1.', 'lfts1.a', 'lfts1.e30=', 'lfts1.***', 'lfts1.Zh',
    `lfts1.${Buffer.from([0xff]).toString('base64url')}`,
    `lfts1.${Buffer.from('{').toString('base64url')}`, `lfts1.${'a'.repeat(4096)}`,
    ...[null, [], {}, { ...valid, extra: true }, { ...valid, v: 2 }, { ...valid, f: 'other' },
      { ...valid, s: -1 }, { ...valid, s: 2 ** 32 }, { ...valid, s: 1.5 }, { ...valid, s: 0x80000000 },
      { ...valid, r: '01' }, { ...valid, r: '-1' }, { ...valid, r: (1n << 64n).toString() }].map(tokenFor),
  ];
  for (const token of invalid) {
    assert.throws(() => decodeLanceFtsSearchAfter(token, 'query'), { lanceCode: 'INVALID_ARGUMENT' });
  }
  assert.deepEqual(decodeLanceFtsSearchAfter(tokenFor(valid), 'query'), { score: 1, rowAddress: 9n });
});

test('orders FTS results by float32 score and then by row address', () => {
  const compare = compareLanceFtsSearchOrder;
  assert.ok(compare(3, 9n, 2, 0n) < 0);
  assert.ok(compare(-2, 0n, -3, 9n) < 0);
  assert.ok(compare(1, 2n, 1, 3n) < 0);
  assert.ok(compare(1, 3n, 1, 2n) > 0);
  assert.equal(compare(-0, 4n, 0, 4n), 0);
  assert.equal(compare(1, 4n, 1 + 2 ** -30, 4n), 0);
});
