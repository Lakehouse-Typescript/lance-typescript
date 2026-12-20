import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { test } from 'node:test';
import { asRandomAccessFile, readExact } from '../dist/io/random-access-file.js';
import { parseLanceManifestFileFooter, readLanceManifestFile } from '../dist/table/manifest-file.js';

const fixture = new URL('./fixtures/upstream-datasets/datasets/v2.2/_versions/18446744073709551614.manifest', import.meta.url);

test('reads manifest footers and enforces file and size boundaries', async () => {
  const data = new Uint8Array(await readFile(fixture));
  const footerOffset = data.length - 16;
  const footer = data.subarray(footerOffset);
  const parsed = parseLanceManifestFileFooter(footer, BigInt(data.length));
  const result = await readLanceManifestFile(data);
  assert.deepEqual(result.footer, parsed);
  assert.ok(result.manifest.version > 0n);
  assert.throws(() => parseLanceManifestFileFooter(footer.subarray(1), BigInt(data.length)), { lanceCode: 'CORRUPT_FILE' });
  await assert.rejects(() => readLanceManifestFile(new Uint8Array(19)), { lanceCode: 'CORRUPT_FILE' });
  const magic = data.slice();
  magic[magic.length - 1] = 0;
  await assert.rejects(() => readLanceManifestFile(magic), { lanceCode: 'CORRUPT_FILE' });
  const offset = data.slice();
  new DataView(offset.buffer).setBigUint64(footerOffset, BigInt(data.length), true);
  await assert.rejects(() => readLanceManifestFile(offset), { lanceCode: 'CORRUPT_FILE' });
  const length = data.slice();
  new DataView(length.buffer).setUint32(Number(parsed.manifestPosition), 0, true);
  await assert.rejects(() => readLanceManifestFile(length), { lanceCode: 'CORRUPT_FILE' });
  for (const maxManifestBytes of [-1, NaN, 0]) {
    await assert.rejects(() => readLanceManifestFile(data, { maxManifestBytes }), { lanceCode: 'UNSUPPORTED_FEATURE' });
  }
});

test('checks exact random-access reads and forwards cancellation', async () => {
  const data = new Uint8Array(await readFile(fixture));
  const file = asRandomAccessFile(data);
  assert.deepEqual(await readExact(file, 1n, 3), data.subarray(1, 4));
  for (const [offset, length, lanceCode] of [[-1n, 1, 'INVALID_ARGUMENT'], [0n, -1, 'INVALID_ARGUMENT'],
    [0n, 0.5, 'INVALID_ARGUMENT'], [file.size, 1, 'CORRUPT_FILE']]) {
    await assert.rejects(() => readExact(file, offset, length), { lanceCode });
  }
  const signal = new AbortController().signal;
  let reads = 0;
  const observed = { size: file.size, async read(offset, length, options) {
    assert.equal(options.signal, signal);
    reads += 1;
    return file.read(offset, length);
  } };
  await readLanceManifestFile(observed, { signal });
  assert.equal(reads, 3);
  await assert.rejects(() => readExact({ size: 4n, read: async () => Uint8Array.of(1) }, 0n, 4),
    { lanceCode: 'IO_FAILURE' });
});

test('cancels reads even when the storage adapter ignores the signal', async () => {
  const reason = new Error('cancelled');
  let reads = 0;
  const controller = new AbortController();
  const file = { size: 1n, async read() {
    reads += 1;
    controller.abort(reason);
    return Uint8Array.of(7);
  } };
  await assert.rejects(() => readExact(file, 0n, 1, AbortSignal.abort(reason)), (error) => error === reason);
  assert.equal(reads, 0);
  await assert.rejects(() => readExact(file, 0n, 1, controller.signal), (error) => error === reason);
  assert.equal(reads, 1);
  await assert.rejects(() => readExact(asRandomAccessFile(Uint8Array.of(7)), 0n, 1, controller.signal),
    (error) => error === reason);
});
