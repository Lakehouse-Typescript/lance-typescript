import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Int32, Table, Uint32, tableFromArrays, tableToIPC, vectorFromArray } from 'apache-arrow';
import { createLanceDataset, deleteLanceRows, LanceDataset } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';
import { writeLanceRoaringDeletionVector } from '../dist/table/deletion-vector.js';

test('honors cancellation for empty, inline, and stored deletion vectors', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-deletion-cancellation-'));
  try {
    const storage = new NodeLanceStorage(directory);
    const original = await createLanceDataset(storage, tableFromArrays({
      id: vectorFromArray([1, 2, 3], new Int32()),
    }));
    const fragment = original.manifest.fragments[0];
    const inline = LanceDataset.createWriterView(original, {
      ...original.manifest,
      fragments: [{ ...fragment, deletionFile: {
        fileType: 0, readVersion: original.version, id: 0n, numDeletedRows: 1n,
        inline: writeLanceRoaringDeletionVector([1n]),
      } }],
    });
    const arrowPath = '_deletions/arrow.arrow';
    assert.equal(await storage.writeIfAbsent(arrowPath,
      tableToIPC(new Table({ offset: vectorFromArray([1], new Uint32()) }), 'file')), true);
    const arrow = LanceDataset.createWriterView(original, {
      ...original.manifest,
      fragments: [{ ...fragment, deletionFile: {
        fileType: 0, readVersion: original.version, id: 0n, numDeletedRows: 1n,
        path: arrowPath,
      } }],
    });
    const stored = await deleteLanceRows(storage, [{ fragmentId: fragment.id, rowOffsets: [1] }]);
    const reason = new Error('cancelled');
    const aborted = AbortSignal.abort(reason);
    for (const dataset of [original, inline, arrow, stored]) {
      await assert.rejects(() => dataset.getFragmentDeletionVector(fragment.id, { signal: aborted }),
        (error) => error === reason);
    }
    assert.deepEqual([...(await original.getFragmentDeletionVector(fragment.id)).values()], []);
    for (const dataset of [inline, arrow, stored]) {
      assert.deepEqual([...(await dataset.getFragmentDeletionVector(fragment.id)).values()], [1n]);
    }

    const parsing = new AbortController();
    const parsed = arrow.getFragmentDeletionVector(fragment.id, { signal: parsing.signal });
    queueMicrotask(() => parsing.abort(reason));
    await assert.rejects(parsed, (error) => error === reason);

    const controller = new AbortController();
    const open = storage.open.bind(storage);
    let closed = false;
    storage.open = async (path) => {
      const file = await open(path);
      if (!path.startsWith('_deletions/')) return file;
      return {
        size: file.size,
        async read(offset, length, options) {
          const bytes = await file.read(offset, length, options);
          controller.abort(reason);
          return bytes;
        },
        async close() { await file.close?.(); closed = true; },
      };
    };
    await assert.rejects(() => stored.getFragmentDeletionVector(fragment.id, { signal: controller.signal }),
      (error) => error === reason);
    assert.equal(closed, true);
  } finally { await rm(directory, { recursive: true, force: true }); }
});
