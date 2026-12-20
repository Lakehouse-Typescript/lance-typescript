import assert from 'node:assert/strict';
import { test } from 'node:test';
import { compareLanceBTreeValues } from '../dist/table/btree-index.js';
import { LanceSplitBlockBloomFilter, lanceBloomHashBytes, lanceBloomHashValue } from '../dist/table/bloomfilter.js';

// Seed-zero XXH64 vectors from libxxhash, including each block and tail boundary.
test('hashes physical scalar bytes with XXH64', () => {
  const vectors = [
    [0, 0xef46db3751d8e999n], [1, 0xe934a84adb052768n], [3, 0xe5c7bb4533bc65ddn],
    [4, 0xffced8604453cc1en], [7, 0x14cc643f630c72d2n], [8, 0x884a173614b81b8dn],
    [9, 0x67d85784a7c78c5bn], [12, 0x424af23f1f08dca5n], [15, 0xa948f5f0f6abac2dn],
    [16, 0x44b6ef2fb84169f7n], [31, 0xc346d2b59b4d8ee1n], [32, 0xcbf59c5116ff32b4n],
    [33, 0x0c535d1acafb8eadn], [63, 0xe26aa9e2a95f8e4fn], [64, 0xf7c67301db6713f0n],
    [65, 0xc31eb63b2ae4465bn], [127, 0x464d085810ce0199n],
  ];
  for (const [length, hash] of vectors) {
    const bytes = Uint8Array.from({ length: length + 2 }, (_, index) => (index - 1) & 255);
    assert.equal(lanceBloomHashBytes(bytes.subarray(1, -1)), hash, `length ${length}`);
  }
  const values = [
    ['int8', -128, 0x841226287060849fn], ['uint8', 255, 0x95634172a60b7544n],
    ['int16', -32768, 0x26aa0724c93a6eb0n], ['uint16', 65535, 0x5469c3f8a2463e8dn],
    ['int32', -1234567, 0xaafee8e34aacb1c6n], ['uint32', 4294967295, 0x7f78e4bda3addf93n],
    ['int64', -(1n << 63n), 0x3f425eacf01544e0n], ['uint64', (1n << 64n) - 1n, 0x85d136adb773c6c9n],
    ['float', -1.25, 0x84aa014baaef4547n], ['double', -1.25, 0xd56fab606cd271ecn],
    ['string', 'café 🦊', 0xf68ccf8eb37963a7n], ['large_string', '', 0xef46db3751d8e999n],
  ];
  for (const [type, value, hash] of values) assert.equal(lanceBloomHashValue(value, type), hash, type);
  for (const type of ['date32:day', 'time32:s', 'time32:ms']) {
    assert.equal(lanceBloomHashValue(-1234567, type), values[4][2]);
  }
  for (const type of ['timestamp:us:UTC', 'time64:us', 'time64:ns', 'date64:ms']) {
    assert.equal(lanceBloomHashValue(-(1n << 63n), type), values[6][2]);
  }
  assert.equal(lanceBloomHashValue(Uint8Array.of(97, 98, 99), 'binary'), 0x44bc2cf5ad770999n);
  for (const [value, type, code] of [[null, 'int32', 'INVALID_ARGUMENT'], [3, 'string', 'CORRUPT_FILE'],
    ['x', 'binary', 'CORRUPT_FILE'], [1.5, 'int32', 'CORRUPT_FILE'], [1, 'uint64', 'CORRUPT_FILE'],
    [1n, 'float', 'CORRUPT_FILE'], [true, 'bool', 'UNSUPPORTED_FEATURE']]) {
    assert.throws(() => lanceBloomHashValue(value, type), { lanceCode: code });
  }
});

test('round-trips split-block filters across block boundaries', () => {
  for (const [count, probability] of [[1, 0.5], [64, 0.01], [1000, 0.0001]]) {
    const filter = LanceSplitBlockBloomFilter.create(count, probability);
    const hashes = Array.from({ length: count }, (_, i) => lanceBloomHashValue(i * 17, 'int32'));
    assert.equal(filter.mightContainHash(hashes[0]), false);
    for (const hash of hashes) filter.addHash(hash);
    const bytes = filter.toBytes();
    assert.equal(bytes.length % 32, 0);
    const restored = LanceSplitBlockBloomFilter.fromBytes(bytes);
    assert.deepEqual(restored.toBytes(), bytes);
    for (const hash of hashes) assert.equal(restored.mightContainHash(hash), true);
    assert.equal(restored.mightContainHash(0x123456789abcdef0n), filter.mightContainHash(0x123456789abcdef0n));
  }
  for (const [count, probability] of [[0, 0.1], [1.5, 0.1], [1, 0], [1, 1], [1, NaN]]) {
    assert.throws(() => LanceSplitBlockBloomFilter.create(count, probability), { lanceCode: 'INVALID_ARGUMENT' });
  }
  for (const size of [0, 1, 31, 33]) {
    assert.throws(() => LanceSplitBlockBloomFilter.fromBytes(new Uint8Array(size)), { lanceCode: 'CORRUPT_FILE' });
  }
});

test('orders BTree keys including Unicode, binary, signed zero, and null', () => {
  const cases = [
    ['int32', [null, -2, 0, 3]], ['int64', [null, -2n, 0n, 3n]], ['bool', [null, false, true]],
    ['string', [null, '', 'a', 'aa', 'é', '\uffff', '🦊']],
    ['binary', [null, Uint8Array.of(), Uint8Array.of(0), Uint8Array.of(0, 1), Uint8Array.of(255)]],
    ['double', [null, -Infinity, -1, -0, 0, 1, Infinity, NaN]],
  ];
  for (const [type, values] of cases) {
    for (let i = 0; i < values.length; i += 1) {
      for (let j = 0; j < values.length; j += 1) {
        assert.equal(compareLanceBTreeValues(values[i], values[j], type), Math.sign(i - j), `${type} ${i},${j}`);
      }
    }
  }
  assert.throws(() => compareLanceBTreeValues(1, '1', 'int32'), { lanceCode: 'CORRUPT_FILE' });
});
