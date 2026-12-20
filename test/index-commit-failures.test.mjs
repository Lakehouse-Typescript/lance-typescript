import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Field, FixedSizeList, Float32, Int32, Utf8, tableFromArrays, vectorFromArray } from 'apache-arrow';
import {
  createLanceBTreeIndex, createLanceBitmapIndex, createLanceBloomFilterIndex, createLanceDataset,
  createLanceFtsIndex, createLanceIvfFlatIndex, createLanceZoneMapIndex, LanceDataset, updateLanceDatasetMetadata,
} from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

const data = tableFromArrays({
  id: vectorFromArray([1, 2, 3, 4], new Int32()),
  text: vectorFromArray(['red apple', 'green pear', 'red pear', null], new Utf8()),
  vector: vectorFromArray([[1, 2], [2, 3], [3, 4], [4, 5]], new FixedSizeList(2, new Field('item', new Float32(), true))),
});

const indexes = [
  ['BTree', createLanceBTreeIndex, 'id', {}],
  ['Bitmap', createLanceBitmapIndex, 'id', {}],
  ['Bloom Filter', createLanceBloomFilterIndex, 'id', { numberOfItems: 4, probability: 0.01 }],
  ['Zone Map', createLanceZoneMapIndex, 'id', { rowsPerZone: 2 }],
  ['FTS', createLanceFtsIndex, 'text', {}],
  ['IVF_FLAT', createLanceIvfFlatIndex, 'vector', { numPartitions: 1, maxIterations: 2 }],
];

async function withDataset(run) {
  const directory = await mkdtemp(join(tmpdir(), 'lance-index-commit-'));
  const storage = new NodeLanceStorage(join(directory, 'table'));
  try {
    const dataset = await createLanceDataset(storage, data);
    await run(storage, dataset);
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
}

function recordingStorage(storage, intercept) {
  const written = [];
  const deleted = [];
  return {
    written, deleted,
    adapter: {
      list: storage.list.bind(storage), open: storage.open.bind(storage),
      async deleteIfExists(path) {
        deleted.push(path);
        return storage.deleteIfExists(path);
      },
      async writeIfAbsent(path, contents) {
        if (!await intercept(path)) return false;
        const result = await storage.writeIfAbsent(path, contents);
        if (result) written.push(path);
        return result;
      },
    },
  };
}

for (const [name, createIndex, fieldName, options] of indexes) {
  test(`${name} cleans up staged files after publication failures`, async () => {
    const failures = ['first index file', 'transaction', 'manifest', 'storage error'];
    if (name !== 'Bitmap' && name !== 'Bloom Filter' && name !== 'Zone Map') failures.push('second index file');
    for (const failure of failures) {
      await withDataset(async (storage, dataset) => {
        let indexFiles = 0;
        const recording = recordingStorage(storage, async (path) => {
          if (path.startsWith('_indices/')) {
            indexFiles += 1;
            if (failure === 'first index file' && indexFiles === 1) return false;
            if (failure === 'second index file' && indexFiles === 2) return false;
          }
          if (failure === 'transaction' && path.startsWith('_transactions/')) return false;
          if (failure === 'storage error' && path.startsWith('_transactions/')) throw new Error('storage unavailable');
          if (failure === 'manifest' && path.startsWith('_versions/') && path.endsWith('.manifest')) return false;
          return true;
        });
        const field = dataset.schema.find((candidate) => candidate.name === fieldName).id;
        const expected = failure === 'storage error' ? /storage unavailable/ :
          { lanceCode: failure === 'manifest' ? 'CONFLICT' : 'IO_FAILURE' };
        await assert.rejects(() => createIndex(recording.adapter, field, options), expected);
        assert.deepEqual([...recording.deleted].sort(), [...recording.written].sort());
        assert.deepEqual(await storage.listRecursive('_indices'), []);
        assert.equal((await LanceDataset.open(storage)).version, 1n);
      });
    }
  });

  test(`${name} cleans up and retries after a concurrent commit`, async () => {
    for (const maxCommitRetries of [0, 1]) {
      await withDataset(async (storage, dataset) => {
        let raced = false;
        const recording = recordingStorage(storage, async (path) => {
          if (!raced && path.startsWith('_versions/') && path.endsWith('.manifest')) {
            raced = true;
            await updateLanceDatasetMetadata(storage, { config: { updates: new Map([['owner', 'other']]) } });
          }
          return true;
        });
        const field = dataset.schema.find((candidate) => candidate.name === fieldName).id;
        const publish = () => createIndex(recording.adapter, field, { ...options, maxCommitRetries });
        if (maxCommitRetries === 0) {
          await assert.rejects(publish, { lanceCode: 'CONFLICT' });
          assert.deepEqual(await storage.listRecursive('_indices'), []);
          assert.equal((await LanceDataset.open(storage)).version, 2n);
        } else {
          const result = await publish();
          assert.equal(result.version, 3n);
          assert.equal(result.manifest.config.get('owner'), 'other');
          assert.equal(result.indices.length, 1);
          const remaining = await storage.listRecursive('_indices');
          assert.ok(remaining.length > 0);
          assert.ok(remaining.every((path) => !recording.deleted.includes(path)));
        }
        assert.ok(raced);
        assert.ok(recording.deleted.some((path) => path.startsWith('_indices/')));
        assert.ok(recording.deleted.some((path) => path.startsWith('_transactions/')));
      });
    }
  });
}
