import assert from 'node:assert/strict';
import { mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { hostname, tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { NodeLanceStorage } from '../dist/node.js';

test('cleans up failed local writes and preserves other writers’ locks', async (context) => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-storage-failures-'));
  try {
    const storage = new NodeLanceStorage(directory);
    const value = Uint8Array.of(1);
    await storage.writeIfAbsent('file', value);
    await mkdir(join(directory, 'folder'));
    await assert.rejects(() => storage.writeIfAbsent('file/child', value), { lanceCode: 'IO_FAILURE' });
    await assert.rejects(() => storage.writeIfAbsentStream('stream', async (write) => {
      await write(value);
      throw new Error('source failed');
    }), { lanceCode: 'IO_FAILURE' });
    await assert.rejects(() => storage.mutateIfUnchanged('folder', value), { lanceCode: 'IO_FAILURE' });
    await assert.rejects(() => storage.deleteIfExists('folder'), { lanceCode: 'IO_FAILURE' });
    assert.deepEqual(await storage.listRecursive(''), ['file']);

    const lock = join(directory, 'file.lock');
    const owner = JSON.stringify({ pid: process.pid, host: `${hostname()}-remote` });
    await writeFile(lock, owner);
    const now = Date.now();
    let calls = 0;
    const clock = context.mock.method(Date, 'now', () => now + (calls++ === 0 ? 0 : 30_001));
    try {
      await assert.rejects(() => storage.mutateIfUnchanged('file', value, Uint8Array.of(2)), { lanceCode: 'CONFLICT' });
    } finally {
      clock.mock.restore();
    }
    assert.equal(await readFile(lock, 'utf8'), owner);
    assert.deepEqual(new Uint8Array(await readFile(join(directory, 'file'))), value);

    await assert.rejects(() => storage.openBasePath('file://%', 'file'), { lanceCode: 'INVALID_ARGUMENT' });
    assert.throws(() => new NodeLanceStorage(directory, { allowedExternalBasePaths: ['file://%'] }),
      { lanceCode: 'INVALID_ARGUMENT' });
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});
