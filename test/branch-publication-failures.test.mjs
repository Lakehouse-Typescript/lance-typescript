import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Int32, tableFromArrays, vectorFromArray } from 'apache-arrow';
import { completeLanceBranch, createLanceBranch, createLanceDataset, reserveLanceBranch } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';
import { readExact } from '../dist/io/random-access-file.js';
import { formatLanceManifestPath } from '../dist/table/version-path.js';

async function withStorage(run) {
  const directory = await mkdtemp(join(tmpdir(), 'lance-branch-publication-'));
  const storage = new NodeLanceStorage(join(directory, 'table'));
  try {
    const table = tableFromArrays({ id: vectorFromArray([1, 2], new Int32()) });
    const dataset = await createLanceDataset(storage, table);
    await run(storage, dataset);
  } finally { await rm(directory, { recursive: true, force: true }); }
}

function adapter(storage, overrides = {}) {
  return { getRootUri: storage.getRootUri.bind(storage), list: storage.list.bind(storage),
    open: storage.open.bind(storage), openBasePath: storage.openBasePath.bind(storage),
    writeIfAbsent: storage.writeIfAbsent.bind(storage), mutateIfUnchanged: storage.mutateIfUnchanged.bind(storage),
    ...overrides };
}

async function bytesAt(storage, path) {
  const file = await storage.open(path);
  try { return await readExact(file, 0n, Number(file.size)); } finally { await file.close?.(); }
}

test('accepts identical branch files and cleans up after a disappearing path', async () => {
  await withStorage(async (storage) => {
    const reservation = await reserveLanceBranch(storage, 'same');
    const same = adapter(storage, { async writeIfAbsent(path, contents) {
      await storage.writeIfAbsent(path, contents);
      return false;
    } });
    assert.equal((await completeLanceBranch(same, reservation)).version, 1n);
  });
  await withStorage(async (storage) => {
    const reservation = await reserveLanceBranch(storage, 'gone');
    const missing = adapter(storage, { async writeIfAbsent(path, contents) {
      return path.includes('/_versions/') ? false : storage.writeIfAbsent(path, contents);
    } });
    await assert.rejects(() => completeLanceBranch(missing, reservation),
      { lanceCode: 'CONFLICT', message: /changed during creation/u });
    assert.deepEqual(await storage.list('tree/gone/_transactions'), []);
    assert.ok((await storage.list('_refs/branches')).includes('_refs/branches/gone.json'));
  });
});

test('preserves conflicting branch files and reports cleanup failures', async () => {
  await withStorage(async (storage) => {
    const reservation = await reserveLanceBranch(storage, 'different');
    let target;
    const different = adapter(storage, { async writeIfAbsent(path, contents) {
      if (!path.includes('/_versions/')) return storage.writeIfAbsent(path, contents);
      target = path;
      await storage.writeIfAbsent(path, Uint8Array.of(9));
      return false;
    } });
    await assert.rejects(() => completeLanceBranch(different, reservation),
      { lanceCode: 'CONFLICT', message: /different data/u });
    assert.deepEqual(await bytesAt(storage, target), Uint8Array.of(9));
    assert.deepEqual(await storage.list('tree/different/_transactions'), []);
  });
  await withStorage(async (storage) => {
    const reservation = await reserveLanceBranch(storage, 'cleanup');
    const failure = new Error('publication failed');
    const cleanup = new Error('cleanup failed');
    const broken = adapter(storage, {
      async writeIfAbsent(path, contents) {
        if (path.includes('/_versions/')) throw failure;
        return storage.writeIfAbsent(path, contents);
      },
      async mutateIfUnchanged() { throw cleanup; },
    });
    await assert.rejects(() => completeLanceBranch(broken, reservation), (error) => {
      assert.ok(error instanceof AggregateError);
      assert.equal(error.cause, failure);
      assert.deepEqual(error.errors, [failure, cleanup, cleanup]);
      return true;
    });
  });
});

test('cleans up failed branch reservations and validates storage capabilities', async () => {
  await withStorage(async (storage) => {
    const noMutation = adapter(storage);
    delete noMutation.mutateIfUnchanged;
    await assert.rejects(() => createLanceBranch(noMutation, 'feature'),
      { lanceCode: 'UNSUPPORTED_FEATURE', message: /conditional mutation/u });
    const noBase = adapter(storage);
    delete noBase.openBasePath;
    await assert.rejects(() => createLanceBranch(noBase, 'feature'),
      { lanceCode: 'UNSUPPORTED_FEATURE', message: /external base paths/u });
    const reservation = await reserveLanceBranch(storage, 'reserved');
    await assert.rejects(() => completeLanceBranch(noMutation, reservation),
      { lanceCode: 'UNSUPPORTED_FEATURE', message: /conditional mutation/u });
    const failure = new Error('publication failed');
    const cleanup = new Error('reservation cleanup failed');
    const broken = adapter(storage, {
      async writeIfAbsent(path, contents) {
        if (path.includes('/_versions/')) throw failure;
        return storage.writeIfAbsent(path, contents);
      },
      async mutateIfUnchanged(path, contents) {
        if (path.startsWith('_refs/')) throw cleanup;
        return storage.mutateIfUnchanged(path, contents);
      },
    });
    await assert.rejects(() => createLanceBranch(broken, 'failed'), (error) => {
      assert.ok(error instanceof AggregateError);
      assert.equal(error.cause, failure);
      assert.deepEqual(error.errors, [failure, cleanup]);
      return true;
    });
    assert.deepEqual(await storage.list('tree/failed/_transactions'), []);
  });
});

test('rejects branch destinations with unrelated version data', async () => {
  await withStorage(async (storage, dataset) => {
    const reservation = await reserveLanceBranch(storage, 'other');
    const target = `tree/other/${formatLanceManifestPath(2n)}`;
    await storage.writeIfAbsent(target, Uint8Array.of(1));
    await assert.rejects(() => completeLanceBranch(storage, reservation),
      { lanceCode: 'CONFLICT', message: /without its version 1 clone/u });
    const first = `tree/other/${formatLanceManifestPath(1n)}`;
    await storage.writeIfAbsent(first, await bytesAt(storage, dataset.manifestPath));
    const transaction = dataset.manifest.transactionFile;
    await storage.writeIfAbsent(`tree/other/_transactions/${transaction}`, await bytesAt(storage, `_transactions/${transaction}`));
    await assert.rejects(() => completeLanceBranch(storage, reservation),
      { lanceCode: 'CONFLICT', message: /different version 1 manifest/u });
  });
});
