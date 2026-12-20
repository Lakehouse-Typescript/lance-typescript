import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Field, Int32, Schema, tableFromArrays, vectorFromArray } from 'apache-arrow';
import {
  addLanceColumns, appendLanceDataset, compactLanceDataset, createLanceBTreeIndex, createLanceDataset,
  createLanceZoneMapIndex, deleteLanceRows, LanceDataset, migrateLanceStableRowIds, projectLanceSchema,
  replaceLanceColumns,
  updateLanceDatasetMetadata, updateLanceRows,
} from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';
import { formatLanceManifestPath } from '../dist/table/version-path.js';

const table = (values) => tableFromArrays({ id: vectorFromArray(values, new Int32()) });
const operations = [
  ['delete', (storage, options) => deleteLanceRows(storage, [{ fragmentId: 0n, rowOffsets: [1] }], options)],
  ['update', (storage, options) => updateLanceRows(storage, [{ fragmentId: 0n, rowOffsets: [1], rows: table([9]) }], options)],
  ['metadata', (storage, options) => updateLanceDatasetMetadata(storage, {
    config: { updates: new Map([['owner', 'analytics']]) },
  }, options)],
  ['columns', (storage, options) => addLanceColumns(storage, new Schema([new Field('extra', new Int32(), true)]), options)],
  ['index', (storage, options) => createLanceBTreeIndex(storage, 0, options)],
  ['zone index', (storage, options) => createLanceZoneMapIndex(storage, 0, options)],
  ['append', (storage, options) => appendLanceDataset(storage, table([4]), options)],
  ['project', (storage, options) => projectLanceSchema(storage, { renames: [{ fieldId: 0, name: 'key' }] }, options)],
  ['replace', (storage, options) => replaceLanceColumns(storage, [{ fragmentId: 0n, rows: table([1, 9, 3]) }], options)],
  ['stable IDs', (storage, options) => migrateLanceStableRowIds(storage, options)],
];

async function withStorage(run) {
  const directory = await mkdtemp(join(tmpdir(), 'lance-write-cancellation-'));
  const storage = new NodeLanceStorage(directory);
  try { await run(storage); } finally { await rm(directory, { recursive: true, force: true }); }
}

async function values(dataset) {
  const result = [];
  for await (const batch of dataset.scanBatches([0])) result.push(...batch.getChildAt(0));
  return result.sort((a, b) => a - b);
}

for (const [name, run] of operations) {
  test(`${name} respects cancellation before publication and returns a published version`, async () => {
    for (const boundary of ['transaction', 'manifest']) {
      await withStorage(async (storage) => {
        await createLanceDataset(storage, table([1, 2, 3]));
        const controller = new AbortController();
        const reason = new Error(`cancelled at ${boundary}`);
        const write = storage.writeIfAbsent.bind(storage);
        let reached = false;
        storage.writeIfAbsent = async (path, bytes) => {
          const created = await write(path, bytes);
          if (created && (boundary === 'transaction'
            ? path.startsWith('_transactions/')
            : path === formatLanceManifestPath(2n))) {
            reached = true;
            controller.abort(reason);
          }
          return created;
        };
        const result = run(storage, { signal: controller.signal });
        if (boundary === 'transaction') {
          await assert.rejects(result, (error) => error === reason);
          const current = await LanceDataset.open(storage);
          assert.equal(current.version, 1n);
          assert.deepEqual(await values(current), [1, 2, 3]);
        } else {
          const published = await result;
          assert.equal(published.version, 2n);
          assert.equal((await LanceDataset.open(storage)).version, 2n);
          const expected = { delete: [1, 3], update: [1, 3, 9], append: [1, 2, 3, 4], replace: [1, 3, 9] };
          assert.deepEqual(await values(published), expected[name] ?? [1, 2, 3]);
        }
        assert.equal(reached, true);
      });
    }
  });
}

test('compaction preserves rows if cancelled after reservation and returns a completed rewrite', async () => {
  for (const boundary of ['reservation', 'rewrite']) {
    await withStorage(async (storage) => {
      await createLanceDataset(storage, table([1, 2, 3]));
      await appendLanceDataset(storage, table([4]));
      const controller = new AbortController();
      const reason = new Error(`cancelled at ${boundary}`);
      const write = storage.writeIfAbsent.bind(storage);
      let reached = false;
      storage.writeIfAbsent = async (path, bytes) => {
        const created = await write(path, bytes);
        if (created && path === formatLanceManifestPath(boundary === 'reservation' ? 3n : 4n)) {
          reached = true;
          controller.abort(reason);
        }
        return created;
      };
      const result = compactLanceDataset(storage, { targetRowsPerFragment: 10, signal: controller.signal });
      if (boundary === 'reservation') {
        await assert.rejects(result, (error) => error === reason);
        const current = await LanceDataset.open(storage);
        assert.equal(current.version, 3n);
        assert.equal(current.manifest.fragments.length, 2);
        assert.deepEqual(await values(current), [1, 2, 3, 4]);
      } else {
        const published = await result;
        assert.equal(published.version, 4n);
        assert.equal(published.manifest.fragments.length, 1);
        assert.deepEqual(await values(published), [1, 2, 3, 4]);
      }
      assert.equal(reached, true);
    });
  }
});

test('cancels an external stage before catalog registration and finishes a registered version', async () => {
  for (const boundary of ['stage', 'stage-cleanup-fails', 'catalog']) {
    await withStorage(async (storage) => {
      const versions = new Map();
      const controller = new AbortController();
      const reason = new Error(`cancelled at ${boundary}`);
      let stage;
      const store = {
        async createVersion(request) {
          const record = { version: request.version, manifestPath: request.manifestPath, manifestSize: request.manifestSize };
          versions.set(request.version, record);
          if (request.version === 2n && boundary === 'catalog') controller.abort(reason);
          return record;
        },
        async getVersion(version) { return versions.get(version); },
        async getLatestVersion() { return [...versions.values()].at(-1); },
      };
      await createLanceDataset(storage, table([1, 2, 3]), { externalManifestStore: store });
      const write = storage.writeIfAbsent.bind(storage);
      storage.writeIfAbsent = async (path, bytes) => {
        const created = await write(path, bytes);
        if (created && path.startsWith(`${formatLanceManifestPath(2n)}-`)) {
          stage = path;
          if (boundary !== 'catalog') controller.abort(reason);
        }
        return created;
      };
      if (boundary === 'stage-cleanup-fails') {
        storage.deleteIfExists = async () => { throw new Error('cleanup failed'); };
      }
      const result = deleteLanceRows(storage, [{ fragmentId: 0n, rowOffsets: [1] }], {
        externalManifestStore: store, signal: controller.signal,
      });
      if (boundary !== 'catalog') {
        await assert.rejects(result, (error) => error === reason);
        assert.equal(versions.has(2n), false);
        assert.equal((await storage.list('_versions')).includes(stage), boundary === 'stage-cleanup-fails');
        assert.equal((await LanceDataset.open(storage, { externalManifestStore: store })).version, 1n);
      } else {
        const published = await result;
        assert.equal(published.version, 2n);
        assert.deepEqual(await values(published), [1, 3]);
        assert.equal(versions.has(2n), true);
      }
      assert.ok(stage);
    });
  }
});
