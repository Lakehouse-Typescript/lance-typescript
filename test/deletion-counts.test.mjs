import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Int32, tableFromArrays, vectorFromArray } from 'apache-arrow';
import { appendLanceDataset, createLanceDataset, deleteLanceRows, LanceDataset } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';
import { writeLanceManifestFile } from '../dist/table/manifest-writer.js';
import { formatLanceManifestPath } from '../dist/table/version-path.js';

const table = (values) => tableFromArrays({ id: vectorFromArray(values, new Int32()) });

test('counts fragments with known and missing deletion counts', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-deletion-counts-'));
  try {
    const storage = new NodeLanceStorage(directory);
    await createLanceDataset(storage, table([1, 2, 3]));
    await appendLanceDataset(storage, table([4, 5]));
    await appendLanceDataset(storage, table([6, 7, 8]));
    const deleted = await deleteLanceRows(storage, [
      { fragmentId: 0n, rowOffsets: [1] },
      { fragmentId: 1n, rowOffsets: [0] },
    ]);
    const version = deleted.version + 1n;
    const fragments = deleted.manifest.fragments.map((fragment) => {
      if (fragment.id !== 1n) return fragment;
      const { numDeletedRows, ...deletionFile } = fragment.deletionFile;
      assert.equal(numDeletedRows, 1n);
      return { ...fragment, deletionFile };
    });
    assert.equal(await storage.writeIfAbsent(formatLanceManifestPath(version),
      writeLanceManifestFile({ ...deleted.manifest, version, fragments })), true);
    const reopened = await LanceDataset.open(storage);
    assert.equal(reopened.manifest.fragments[1].deletionFile.numDeletedRows, undefined);

    const open = storage.open.bind(storage);
    const deletionReads = [];
    storage.open = async (path) => {
      if (path.startsWith('_deletions/')) deletionReads.push(path);
      return open(path);
    };
    assert.equal(await reopened.countRows(), 6n);
    assert.equal(deletionReads.length, 1);
    assert.match(deletionReads[0], /^_deletions\/1-/u);
    const reason = new Error('cancelled');
    await assert.rejects(() => reopened.countRows({ signal: AbortSignal.abort(reason) }), (error) => error === reason);
    assert.equal(deletionReads.length, 1);
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});

test('enforces deletion file limits and verifies recorded counts', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-deletion-limits-'));
  try {
    const storage = new NodeLanceStorage(directory);
    await createLanceDataset(storage, table([1, 2, 3]));
    const deleted = await deleteLanceRows(storage, [{ fragmentId: 0n, rowOffsets: [1] }]);
    const fragment = deleted.manifest.fragments[0];
    const deletion = fragment.deletionFile;
    const limited = await LanceDataset.open(storage, { maxDeletionFileBytes: 0 });
    const open = storage.open.bind(storage);
    let closed = 0;
    let reads = 0;
    storage.open = async (path) => {
      const file = await open(path);
      if (!path.startsWith('_deletions/')) return file;
      return { size: file.size, async read(...args) { reads += 1; return file.read(...args); },
        async close() { await file.close?.(); closed += 1; } };
    };
    await assert.rejects(() => limited.getFragmentDeletionVector(0n), {
      lanceCode: 'UNSUPPORTED_FEATURE', message: /configured read limit/u,
    });
    assert.equal(reads, 0);
    assert.equal(closed, 1);

    const view = (changes) => LanceDataset.createWriterView(deleted, { ...deleted.manifest,
      fragments: [{ ...fragment, deletionFile: { ...deletion, ...changes } }] });
    await assert.rejects(() => view({ numDeletedRows: 2n }).getFragmentDeletionVector(0n), {
      lanceCode: 'CORRUPT_FILE', message: /count does not match/u,
    });
    assert.equal(closed, 2);
    for (const path of ['', '/_deletions/a.bin', '_deletions/../a.bin', '_deletions/a.arrow', '_deletions/a\\b.bin']) {
      await assert.rejects(() => view({ path }).getFragmentDeletionVector(0n), {
        lanceCode: 'CORRUPT_FILE', message: /not normalized/u,
      });
    }
    assert.equal(closed, 2);
  } finally { await rm(directory, { recursive: true, force: true }); }
});
