import assert from 'node:assert/strict';
import { test } from 'node:test';
import { LanceDataset } from '../dist/index.js';

const maxUint64 = (1n << 64n) - 1n;
const bytes = Uint8Array.of(10, 20, 30);
const file = (size = BigInt(bytes.length)) => ({
  size,
  async read(offset, length) { return bytes.slice(Number(offset), Number(offset) + length); },
});
const owner = { path: 'part.lance' };
const base = { id: 7, path: 'file:///base', isDatasetRoot: true };
const descriptor = (kind, values = {}) => ({ kind, position: 0n, size: 1n, blob_id: 0, blob_uri: '', ...values });

function context(storage = {}, basePaths = []) {
  return Object.assign(Object.create(LanceDataset.prototype), { storage, manifest: { basePaths } });
}

function read(dataset, value, dataFile = owner, ownerFile = file(), opened = []) {
  return dataset.readBlobPayload(value, dataFile, ownerFile, async (key, open) => {
    opened.push(key);
    return open();
  });
}

test('validates Blob descriptor ranges and required references', async () => {
  const dataset = context();
  const cases = [
    [descriptor(-1), /kind must be an unsigned/u],
    [descriptor(0, { position: maxUint64, size: 1n }), /overflows/u],
    [descriptor(0, { position: 4n, size: 0n }), /Inline Blob position/u],
    [descriptor(1), /non-zero sidecar/u],
    [descriptor(2, { blob_id: 1, position: 1n }), /start at offset zero/u],
    [descriptor(3, { blob_uri: null }), /no URI/u],
    [descriptor(3, { blob_uri: 'relative' }), /must be absolute/u],
    [descriptor(3, { blob_uri: 'file:///object' }), /cannot open absolute/u, 'UNSUPPORTED_FEATURE'],
    [descriptor(3, { blob_id: 7, blob_uri: '../object' }), /canonical relative/u],
    [descriptor(3, { blob_id: 7, blob_uri: 'object' }), /missing base path/u],
    [descriptor(4, { blob_uri: null }), /no URI/u],
    [descriptor(5, { blob_uri: null }), /no URI/u],
    [descriptor(5, { blob_id: 7, blob_uri: 'object' }), /missing base path/u],
    [descriptor(6), /Unknown Blob descriptor kind/u],
  ];
  for (const [value, message, lanceCode = 'CORRUPT_FILE'] of cases) {
    await assert.rejects(() => read(dataset, value), { lanceCode, message });
  }
  await assert.rejects(() => read(dataset, descriptor(0, { size: BigInt(Number.MAX_SAFE_INTEGER) + 1n }), owner, file(maxUint64)),
    { lanceCode: 'UNSUPPORTED_FEATURE', message: /too large/u });
  assert.deepEqual(await read(dataset, descriptor(0, { position: 3n, size: 0n })), new Uint8Array());
});

test('resolves Blob references using the appropriate storage capability', async () => {
  const paths = [];
  const storage = {
    async open(path) { paths.push(path); return file(); },
    async openExternalBlob(uri) { paths.push(uri); return file(); },
    async openBasePath(path, relative) { paths.push([path, relative]); return file(); },
  };
  const dataset = context(storage, [base]);
  const cases = [
    [descriptor(1, { blob_id: 1, position: 1n }), owner, Uint8Array.of(20)],
    [descriptor(2, { blob_id: 2 }), owner, Uint8Array.of(10)],
    [descriptor(3, { blob_uri: 'file:///object', size: 0n }), owner, bytes],
    [descriptor(3, { blob_id: 7, blob_uri: 'object' }), owner, Uint8Array.of(10)],
    [descriptor(4, { blob_uri: 'object' }), owner, Uint8Array.of(10)],
    [descriptor(4, { blob_uri: 'object' }), { ...owner, baseId: 7 }, Uint8Array.of(10)],
    [descriptor(5, { blob_id: 7, blob_uri: 'object' }), owner, Uint8Array.of(10)],
  ];
  for (const [value, dataFile, expected] of cases) assert.deepEqual(await read(dataset, value, dataFile), expected);
  assert.match(paths[0], /^data\/part\/[01]{32}\.blob$/u);
  assert.match(paths[1], /^data\/part\/[01]{32}\.blob$/u);
  assert.deepEqual(paths.slice(2), ['file:///object', [base.path, 'object'], 'object', [base.path, 'object'], [base.path, 'object']]);

  const limited = context({}, [base]);
  for (const [value, dataFile] of [
    [descriptor(3, { blob_id: 7, blob_uri: 'object' }), owner],
    [descriptor(4, { blob_uri: 'object' }), { ...owner, baseId: 7 }],
    [descriptor(5, { blob_id: 7, blob_uri: 'object' }), owner],
  ]) await assert.rejects(() => read(limited, value, dataFile), { lanceCode: 'UNSUPPORTED_FEATURE' });
  await assert.rejects(() => read(context(), descriptor(4, { blob_uri: 'object' }), { ...owner, baseId: 7 }),
    { lanceCode: 'CORRUPT_FILE', message: /missing data-file base/u });
  await assert.rejects(() => read(dataset, descriptor(1, { blob_id: 1 }), { path: 'wrong' }),
    { lanceCode: 'CORRUPT_FILE', message: /must end in/u });
  await assert.rejects(() => read(dataset, descriptor(1, { blob_id: 1 }), { ...owner, baseId: 8 }),
    { lanceCode: 'CORRUPT_FILE', message: /missing base path/u });
  await assert.rejects(() => read(limited, descriptor(1, { blob_id: 1 }), { ...owner, baseId: 7 }),
    { lanceCode: 'UNSUPPORTED_FEATURE' });
});
