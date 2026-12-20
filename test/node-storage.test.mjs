import assert from 'node:assert/strict';
import { mkdir, mkdtemp, readFile, rm, symlink, unlink, utimes, writeFile } from 'node:fs/promises';
import { hostname, tmpdir } from 'node:os';
import { join } from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';
import { test } from 'node:test';
import { pathToFileURL } from 'node:url';
import { NodeLanceStorage } from '../dist/node.js';

const data = (...values) => Uint8Array.of(...values);

async function withDirectory(run) {
  const directory = await mkdtemp(join(tmpdir(), 'lance-storage-'));
  try {
    const root = join(directory, 'root');
    const external = join(directory, 'external');
    await mkdir(root);
    await mkdir(external);
    await run(root, external);
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
}

test('lists, streams, and conditionally mutates local files', async () => {
  await withDirectory(async (root) => {
    const storage = new NodeLanceStorage(root);
    assert.equal(storage.getRootUri(), pathToFileURL(root + '/').href);
    assert.deepEqual(await storage.list('missing'), []);
    assert.deepEqual(await storage.listRecursive('missing'), []);
    assert.equal(await storage.writeIfAbsent('versions/1', data(1, 2)), true);
    assert.equal(await storage.writeIfAbsent('versions/1', data(9)), false);
    assert.equal(await storage.writeIfAbsentStream('versions/nested/2', async (write) => {
      await write(data());
      await write(data(3, 4));
      await write(data(5));
      return 3n;
    }), true);
    assert.equal(await storage.writeIfAbsentStream('versions/nested/2', async (write) => {
      await write(data(0)); return 1n;
    }), false);
    assert.deepEqual(await storage.list('versions'), ['versions/1']);
    assert.deepEqual(await storage.listRecursive(''), ['versions/1', 'versions/nested/2']);
    await assert.rejects(() => storage.list('versions/1'), { lanceCode: 'IO_FAILURE' });
    await assert.rejects(() => storage.listRecursive('versions/1'), { lanceCode: 'IO_FAILURE' });
    const file = await storage.open('versions/nested/2');
    try {
      assert.equal(file.size, 3n);
      assert.deepEqual(await file.read(1n, 9), data(4, 5));
      assert.deepEqual(await file.read(9n, 2), data());
      const controller = new AbortController();
      controller.abort();
      await assert.rejects(() => file.read(0n, 1, { signal: controller.signal }), { name: 'AbortError' });
    } finally { await file.close(); }
    const results = await Promise.all(Array.from({ length: 6 }, (_, i) =>
      storage.mutateIfUnchanged('versions/1', data(1, 2), data(i + 10))));
    assert.equal(results.filter(Boolean).length, 1);
    const current = await readFile(join(root, 'versions/1'));
    assert.equal(await storage.mutateIfUnchanged('versions/1', current), true);
    assert.equal(await storage.mutateIfUnchanged('versions/1', current), false);
    assert.equal(await storage.deleteIfExists('versions/nested/2'), true);
    assert.equal(await storage.deleteIfExists('versions/nested/2'), false);
    await assert.rejects(() => storage.writeIfAbsentStream('bad', async (write) => {
      await write(data(1)); return 2n;
    }), { lanceCode: 'INTERNAL_ERROR' });
    await assert.rejects(() => storage.writeIfAbsentStream('bad', async (write) => {
      await write('invalid'); return 0n;
    }), { lanceCode: 'INVALID_ARGUMENT' });
    assert.equal(await storage.deleteIfExists('bad'), false);
  });
});

test('resolves only permitted local roots and file URLs', async () => {
  await withDirectory(async (root, external) => {
    await writeFile(join(external, 'value'), data(7));
    await symlink(join(external, 'value'), join(root, 'link'));
    const storage = new NodeLanceStorage(root);
    for (const path of ['', '../external/value', '/absolute', 'a\\b']) {
      await assert.rejects(() => storage.open(path), { lanceCode: 'INVALID_ARGUMENT' });
    }
    await assert.rejects(() => storage.open('link'), { lanceCode: 'UNSUPPORTED_FEATURE' });
    await assert.rejects(() => storage.openBasePath(external, 'value'), { lanceCode: 'UNSUPPORTED_FEATURE' });
    await assert.rejects(() => storage.openBasePath('s3://bucket', 'value'), { lanceCode: 'UNSUPPORTED_FEATURE' });
    await assert.rejects(() => storage.openBasePath(root, '../value'), { lanceCode: 'INVALID_ARGUMENT' });
    await assert.rejects(() => storage.openExternalBlob('relative'), { lanceCode: 'INVALID_ARGUMENT' });
    await assert.rejects(() => storage.openExternalBlob('https://example.com/value'), { lanceCode: 'UNSUPPORTED_FEATURE' });
    await assert.rejects(() => storage.openExternalBlob(pathToFileURL(join(external, 'value')).href),
      { lanceCode: 'UNSUPPORTED_FEATURE' });
    for (const allowed of [{}, ['relative'], [''], [42]]) {
      assert.throws(() => new NodeLanceStorage(root, { allowedExternalBasePaths: allowed }), { lanceCode: 'INVALID_ARGUMENT' });
    }
    const permitted = new NodeLanceStorage(root, { allowedExternalBasePaths: [pathToFileURL(external).href] });
    for (const file of [await permitted.openBasePath(external, 'value'),
      await permitted.openExternalBlob(pathToFileURL(join(external, 'value')).href), await permitted.open('link')]) {
      try { assert.deepEqual(await file.read(0n, 1), data(7)); } finally { await file.close(); }
    }
    await assert.rejects(() => permitted.openExternalBlob(pathToFileURL(join(external, 'missing')).href),
      { lanceCode: 'IO_FAILURE' });
  });
});

test('recovers stale mutation locks and waits for active owners', async () => {
  await withDirectory(async (root) => {
    const storage = new NodeLanceStorage(root);
    await storage.writeIfAbsent('version', data(1));
    const lock = join(root, 'version.lock');
    await writeFile(lock, JSON.stringify({ pid: 2147483647, host: hostname() }));
    assert.equal(await storage.mutateIfUnchanged('version', data(1), data(2)), true);
    await writeFile(lock, 'incomplete');
    await utimes(lock, new Date(0), new Date(0));
    assert.equal(await storage.mutateIfUnchanged('version', data(2), data(3)), true);
    await writeFile(lock, 'null');
    await utimes(lock, new Date(0), new Date(0));
    assert.equal(await storage.mutateIfUnchanged('version', data(3), data(4)), true);
    await writeFile(lock, JSON.stringify({ pid: process.pid, host: hostname() }));
    const release = delay(50).then(() => unlink(lock));
    assert.equal(await storage.mutateIfUnchanged('version', data(4), data(5)), true);
    await release;
  });
});
