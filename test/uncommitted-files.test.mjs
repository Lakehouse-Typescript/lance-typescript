import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Int32, tableFromArrays, vectorFromArray } from 'apache-arrow';
import {
  appendLanceDataset, compactLanceDataset, createLanceDataset, deleteLanceRows, LanceDataset,
  replaceLanceColumns, updateLanceDatasetMetadata, updateLanceRows,
} from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

const table = (values) => tableFromArrays({ id: vectorFromArray(values, new Int32()) });
const operations = [
  ['append', (storage) => appendLanceDataset(storage, table([4]))],
  ['delete', (storage) => deleteLanceRows(storage, [{ fragmentId: 0n, rowOffsets: [1] }])],
  ['update', (storage) => updateLanceRows(storage, [{ fragmentId: 0n, rowOffsets: [1], rows: table([9]) }])],
];

async function withStorage(run) {
  const directory = await mkdtemp(join(tmpdir(), 'lance-staged-files-'));
  const storage = new NodeLanceStorage(directory);
  try {
    await createLanceDataset(storage, table([1, 2, 3]));
    await run(storage);
  } finally { await rm(directory, { recursive: true, force: true }); }
}

function adapter(storage, overrides) {
  return {
    list: storage.list.bind(storage), open: storage.open.bind(storage),
    writeIfAbsent: storage.writeIfAbsent.bind(storage),
    deleteIfExists: storage.deleteIfExists.bind(storage), ...overrides,
  };
}

const isManifest = (path) => path.startsWith('_versions/') && path.endsWith('.manifest');

for (const [name, mutate] of operations) {
  test(`${name} discards staged files after a rejected publication`, async () => {
    await withStorage(async (storage) => {
      const before = await storage.listRecursive('');
      const blocked = adapter(storage, { async writeIfAbsent(path, contents) {
        return isManifest(path) ? false : storage.writeIfAbsent(path, contents);
      } });
      await assert.rejects(() => mutate(blocked), { lanceCode: 'CONFLICT' });
      assert.deepEqual(await storage.listRecursive(''), before);
    });
  });

  test(`${name} discards failed attempts while retaining a successful retry`, async () => {
    await withStorage(async (storage) => {
      let armed = true;
      const deleted = [];
      const raced = adapter(storage, {
        async writeIfAbsent(path, contents) {
          if (armed && isManifest(path)) {
            armed = false;
            await updateLanceDatasetMetadata(storage, { config: { updates: new Map([['owner', 'other']]) } });
          }
          return storage.writeIfAbsent(path, contents);
        },
        async deleteIfExists(path) { deleted.push(path); return storage.deleteIfExists(path); },
      });
      const result = await mutate(raced);
      assert.equal(result.version, 3n);
      assert.ok(deleted.some((path) => path.startsWith('_transactions/')));
      const files = await storage.listRecursive('');
      assert.ok(deleted.every((path) => !files.includes(path)));
      assert.equal((await LanceDataset.open(storage)).version, 3n);
    });
  });

  test(`${name} preserves files when publication cannot be verified`, async () => {
    await withStorage(async (storage) => {
      const failure = new Error('response lost');
      let manifestPath;
      const deleted = [];
      const unavailable = adapter(storage, {
        async writeIfAbsent(path, contents) {
          const result = await storage.writeIfAbsent(path, contents);
          if (isManifest(path)) { manifestPath = path; throw failure; }
          return result;
        },
        async open(path) { if (path === manifestPath) throw failure; return storage.open(path); },
        async deleteIfExists(path) { deleted.push(path); return storage.deleteIfExists(path); },
      });
      await assert.rejects(() => mutate(unavailable), (error) => error === failure);
      assert.deepEqual(deleted, []);
      const committed = await LanceDataset.open(storage);
      assert.equal(committed.version, 2n);
      const values = [];
      for await (const value of committed.scanPrimitiveColumn(0)) values.push(value);
      assert.deepEqual(values, name === 'append' ? [1, 2, 3, 4] : name === 'delete' ? [1, 3] : [1, 3, 9]);
    });
  });
}

test('discards staged files when cancelled before publication', async () => {
  const mutations = [
    ['append', (storage, options) => appendLanceDataset(storage, table([4]), options)],
    ['delete', (storage, options) => deleteLanceRows(storage, [{ fragmentId: 0n, rowOffsets: [1] }], options)],
    ['update', (storage, options) => updateLanceRows(storage, [{ fragmentId: 0n, rowOffsets: [1], rows: table([9]) }], options)],
    ['replace', (storage, options) => replaceLanceColumns(storage, [{ fragmentId: 0n, rows: table([7, 8, 9]) }], options)],
    ['compact', (storage, options) => compactLanceDataset(storage, { ...options, targetRowsPerFragment: 10 })],
  ];
  for (const [name, mutate] of mutations) {
    await withStorage(async (storage) => {
      if (name === 'compact') await appendLanceDataset(storage, table([4]));
      const before = await storage.listRecursive('');
      const controller = new AbortController();
      const reason = new Error('cancelled');
      const interrupted = adapter(storage, { async writeIfAbsent(path, contents) {
        const created = await storage.writeIfAbsent(path, contents);
        if (created && path.startsWith('_transactions/')) controller.abort(reason);
        return created;
      } });
      await assert.rejects(() => mutate(interrupted, { signal: controller.signal }), (error) => error === reason, name);
      assert.deepEqual(await storage.listRecursive(''), before, name);
    });
  }
});
