import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Int32, tableFromArrays, vectorFromArray } from 'apache-arrow';
import { createLanceBTreeIndex, createLanceDataset, LanceDataset, LanceError } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';
import { readLanceBTreeCandidateIntervals } from '../dist/table/btree-query.js';
import { formatLanceManifestPath } from '../dist/table/version-path.js';

const rows = tableFromArrays({ id: vectorFromArray([1, 2], new Int32()) });
const canonicalPath = formatLanceManifestPath(1n);

async function withStorage(run) {
  const directory = await mkdtemp(join(tmpdir(), 'lance-external-publication-'));
  const storage = new NodeLanceStorage(join(directory, 'table'));
  try { await run(storage); } finally { await rm(directory, { recursive: true, force: true }); }
}

function trackStages(storage) {
  const stages = new Map();
  const deleted = [];
  return { stages, deleted, storage: {
    list: storage.list.bind(storage), open: storage.open.bind(storage),
    async writeIfAbsent(path, bytes) {
      if (path.startsWith('_versions/') && path.includes('.manifest-')) stages.set(path, bytes);
      return storage.writeIfAbsent(path, bytes);
    },
    async deleteIfExists(path) {
      deleted.push(path);
      return storage.deleteIfExists(path);
    },
  } };
}

test('retains a stage owned by the catalog and removes only an unowned stage on conflict', async () => {
  for (const ownership of ['same', 'different', 'unknown']) {
    await withStorage(async (base) => {
      const { storage, stages, deleted } = trackStages(base);
      let staged;
      const store = {
        async createVersion(request) {
          staged = request.manifestPath;
          throw new LanceError('CONFLICT', 'Version already exists');
        },
        async getVersion(version) {
          if (ownership === 'unknown') throw new Error('Catalog unavailable');
          return { version, manifestPath: ownership === 'same' ? staged : canonicalPath };
        },
        async getLatestVersion() { return undefined; },
      };
      const create = () => createLanceDataset(storage, rows, { externalManifestStore: store });
      if (ownership === 'same') {
        const published = await create();
        assert.equal(published.version, 1n);
        assert.equal(published.manifestPath, staged);
      } else {
        await assert.rejects(create, ownership === 'unknown'
          ? { lanceCode: 'CONFLICT', message: /Version already exists/u }
          : { lanceCode: 'INVALID_ARGUMENT', message: /already has a version 1 manifest/u });
      }
      assert.ok(stages.has(staged));
      assert.deepEqual(deleted, ownership === 'different' ? [staged] : []);
      assert.equal((await base.list('_versions')).includes(staged), ownership !== 'different');
    });
  }
});

test('accepts identical published manifest bytes and rejects conflicting bytes', async () => {
  for (const difference of ['none', 'size', 'content']) {
    await withStorage(async (base) => {
      const { storage, stages, deleted } = trackStages(base);
      let record;
      const store = {
        async createVersion(request) {
          const contents = stages.get(request.manifestPath);
          const existing = difference === 'size' ? new Uint8Array(1) : contents.slice();
          if (difference === 'content') existing[0] ^= 1;
          await base.writeIfAbsent(canonicalPath, existing);
          record = { version: request.version, manifestPath: canonicalPath };
          return record;
        },
        async getVersion() { return record; },
        async getLatestVersion() { return record; },
      };
      const create = () => createLanceDataset(storage, rows, { externalManifestStore: store });
      if (difference === 'none') {
        assert.equal((await create()).version, 1n);
        assert.deepEqual(deleted, [...stages.keys()]);
      } else {
        await assert.rejects(create, { lanceCode: 'CORRUPT_FILE', message: /contains different bytes/u });
        assert.deepEqual(deleted, []);
      }
    });
  }
});

test('keeps index files when a catalog conflict follows registration', async () => {
  for (const lookupAvailable of [false, true]) {
    await withStorage(async (storage) => {
      const versions = new Map();
      let lookupFails = false;
      const store = {
        async createVersion(request) {
          const record = { version: request.version, manifestPath: request.manifestPath };
          versions.set(request.version, record);
          if (request.version === 2n) {
            lookupFails = !lookupAvailable;
            throw new LanceError('CONFLICT', 'Version already exists');
          }
          return record;
        },
        async getVersion(version) {
          if (lookupFails) throw new Error('Catalog unavailable');
          return versions.get(version);
        },
        async getLatestVersion() { return [...versions.values()].at(-1); },
      };
      await createLanceDataset(storage, rows, { externalManifestStore: store });
      const create = () => createLanceBTreeIndex(storage, 0, { externalManifestStore: store });
      if (lookupAvailable) assert.equal((await create()).version, 2n);
      else await assert.rejects(create, { lanceCode: 'CONFLICT' });
      lookupFails = false;
      const published = await LanceDataset.open(storage, { externalManifestStore: store });
      assert.equal(published.version, 2n);
      const candidates = await readLanceBTreeCandidateIntervals(published,
        { fieldId: 0, operator: 'eq', value: 2 }, 'int32');
      assert.equal(candidates.has(0n), true);
    });
  }
});

test('validates catalog reservations before publishing a manifest', async () => {
  for (const [response, message] of [
    [{ version: 2n, manifestPath: canonicalPath }, /reserved a different version/u],
    [{ version: 1n, manifestPath: '../outside' }, /outside the table root/u],
    [{ version: 1n, manifestPath: '_versions/2.manifest' }, /path for a different version/u],
  ]) {
    await withStorage(async (base) => {
      const { storage } = trackStages(base);
      const store = { async createVersion() { return response; } };
      await assert.rejects(() => createLanceDataset(storage, rows, { externalManifestStore: store }),
        { lanceCode: 'CORRUPT_FILE', message });
    });
  }
});

test('handles staged manifest collisions and cancellation before catalog registration', async () => {
  for (const outcome of ['collision', 'cancel', 'cancel-cleanup-failure']) {
    await withStorage(async (base) => {
      const { storage, stages, deleted } = trackStages(base);
      const write = storage.writeIfAbsent.bind(storage);
      const remove = storage.deleteIfExists.bind(storage);
      const controller = new AbortController();
      const reason = new Error('cancelled');
      let registered = false;
      storage.writeIfAbsent = async (path, bytes) => {
        if (!path.includes('.manifest-')) return write(path, bytes);
        if (outcome === 'collision') return false;
        const result = await write(path, bytes);
        controller.abort(reason);
        return result;
      };
      if (outcome === 'cancel-cleanup-failure') {
        storage.deleteIfExists = async (path) => { deleted.push(path); throw new Error('cleanup failed'); };
      } else {
        storage.deleteIfExists = remove;
      }
      const store = { async createVersion() { registered = true; throw new Error('unexpected registration'); } };
      const create = () => createLanceDataset(storage, rows, { externalManifestStore: store, signal: controller.signal });
      if (outcome === 'collision') {
        await assert.rejects(create, { lanceCode: 'IO_FAILURE', message: /staged Lance manifest path already exists/u });
        assert.equal(stages.size, 0);
        assert.deepEqual(deleted, []);
      } else {
        await assert.rejects(create, (error) => error === reason);
        assert.deepEqual(deleted, [...stages.keys()]);
        assert.equal((await base.list('_versions')).length, outcome === 'cancel' ? 0 : 1);
      }
      assert.equal(registered, false);
    });
  }
});

test('preserves a stage when catalog ownership cannot be determined', async () => {
  for (const failure of ['transport', 'wrong-version']) {
    await withStorage(async (base) => {
      const { storage, stages, deleted } = trackStages(base);
      const error = failure === 'transport' ? new Error('catalog unavailable') : new LanceError('CONFLICT', 'conflict');
      const store = {
        async createVersion() { throw error; },
        async getVersion() { return { version: 2n, manifestPath: canonicalPath }; },
      };
      await assert.rejects(() => createLanceDataset(storage, rows, { externalManifestStore: store }),
        (actual) => actual === error);
      assert.equal(stages.size, 1);
      assert.deepEqual(deleted, []);
    });
  }
});
