import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Int32, tableFromArrays, vectorFromArray } from 'apache-arrow';
import {
  appendLanceDataset, compactLanceDataset, createLanceBTreeIndex, createLanceDataset, deleteLanceRows, LanceDataset,
  projectLanceSchema, replaceLanceColumns, updateLanceDatasetMetadata,
} from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

const table = (values) => tableFromArrays({ id: vectorFromArray(values, new Int32()) });

async function withStorage(run) {
  const directory = await mkdtemp(join(tmpdir(), 'lance-rewrite-rebase-'));
  const storage = new NodeLanceStorage(directory);
  try {
    await createLanceDataset(storage, table([1, 2, 3]));
    await run(storage);
  } finally { await rm(directory, { recursive: true, force: true }); }
}

function race(storage, occurrence, concurrent) {
  let manifests = 0;
  return {
    list: storage.list.bind(storage), open: storage.open.bind(storage),
    deleteIfExists: storage.deleteIfExists.bind(storage),
    async writeIfAbsent(path, contents) {
      if (path.startsWith('_versions/') && path.endsWith('.manifest') && ++manifests === occurrence) {
        await concurrent(storage);
      }
      return storage.writeIfAbsent(path, contents);
    },
  };
}

async function values(dataset) {
  const result = [];
  for await (const value of dataset.scanPrimitiveColumn(0)) result.push(value);
  return result.sort((a, b) => a - b);
}

test('column replacement rebases over an append and retains the new fragment', async () => {
  await withStorage(async (storage) => {
    const raced = race(storage, 1, (base) => appendLanceDataset(base, table([4])));
    const result = await replaceLanceColumns(raced, [{ fragmentId: 0n, rows: table([7, 8, 9]) }]);
    assert.equal(result.version, 3n);
    assert.deepEqual(await values(result), [4, 7, 8, 9]);
  });
});

test('column replacement preserves concurrent metadata and rejects changed source rows', async () => {
  await withStorage(async (storage) => {
    const raced = race(storage, 1, (base) => updateLanceDatasetMetadata(base, {
      config: { updates: new Map([['owner', 'other']]) },
    }));
    const result = await replaceLanceColumns(raced, [{ fragmentId: 0n, rows: table([7, 8, 9]) }]);
    assert.equal(result.manifest.config.get('owner'), 'other');
    assert.deepEqual(await values(result), [7, 8, 9]);
  });
  await withStorage(async (storage) => {
    const raced = race(storage, 1, (base) => deleteLanceRows(base, [{ fragmentId: 0n, rowOffsets: [1] }]));
    await assert.rejects(() => replaceLanceColumns(raced, [{ fragmentId: 0n, rows: table([7, 8, 9]) }]),
      { lanceCode: 'CONFLICT' });
    assert.deepEqual(await values(await LanceDataset.open(storage)), [1, 3]);
  });
});

for (const occurrence of [1, 2]) {
  test(`compaction rebases after a concurrent append at publication ${occurrence}`, async () => {
    await withStorage(async (storage) => {
      await appendLanceDataset(storage, table([4]));
      const raced = race(storage, occurrence, (base) => appendLanceDataset(base, table([5])));
      const result = await compactLanceDataset(raced, { targetRowsPerFragment: 10 });
      assert.equal(result.version, occurrence === 1 ? 5n : 6n);
      assert.deepEqual(await values(result), [1, 2, 3, 4, 5]);
      assert.equal(result.manifest.fragments.length, 2);
    });
  });

  test(`compaction rejects changed source rows at publication ${occurrence}`, async () => {
    await withStorage(async (storage) => {
      await appendLanceDataset(storage, table([4]));
      const raced = race(storage, occurrence, (base) => deleteLanceRows(base, [{ fragmentId: 0n, rowOffsets: [1] }]));
      await assert.rejects(() => compactLanceDataset(raced, { targetRowsPerFragment: 10 }), { lanceCode: 'CONFLICT' });
      assert.deepEqual(await values(await LanceDataset.open(storage)), [1, 3, 4]);
    });
  });
}

test('rewrite retry limits are validated and can disable retries', async () => {
  await withStorage(async (storage) => {
    for (const maxCommitRetries of [-1, 1.5, Infinity]) {
      await assert.rejects(() => compactLanceDataset(storage, { maxCommitRetries }), { lanceCode: 'INVALID_ARGUMENT' });
      await assert.rejects(() => replaceLanceColumns(storage, [], { maxCommitRetries }), { lanceCode: 'INVALID_ARGUMENT' });
    }
    const raced = race(storage, 1, (base) => appendLanceDataset(base, table([4])));
    await assert.rejects(() => replaceLanceColumns(raced, [{ fragmentId: 0n, rows: table([7, 8, 9]) }],
      { maxCommitRetries: 0 }), { lanceCode: 'CONFLICT' });
    const racedCompaction = race(storage, 1, (base) => updateLanceDatasetMetadata(base, {
      config: { updates: new Map([['owner', 'other']]) },
    }));
    await assert.rejects(() => compactLanceDataset(racedCompaction, { targetRowsPerFragment: 10, maxCommitRetries: 0 }),
      { lanceCode: 'CONFLICT' });
  });
});

test('compaction rebuilds an index created during the rewrite', async () => {
  await withStorage(async (storage) => {
    await appendLanceDataset(storage, table([4]));
    const raced = race(storage, 2, (base) => createLanceBTreeIndex(base, 0, { name: 'id_index' }));
    const result = await compactLanceDataset(raced, { targetRowsPerFragment: 10 });
    assert.equal(result.version, 6n);
    assert.deepEqual(result.indices.map((index) => index.name), ['id_index']);
    assert.deepEqual(await values(result), [1, 2, 3, 4]);
    const matches = [];
    for await (const batch of result.scanBatches([0], { predicate: { fieldId: 0, operator: 'eq', value: 3 } })) {
      matches.push(...batch.getChildAt(0));
    }
    assert.deepEqual(matches, [3]);
  });
});

test('column replacement rejects changed schemas and unreadable commit history', async () => {
  await withStorage(async (storage) => {
    const raced = race(storage, 1, (base) => projectLanceSchema(base, { renames: [{ fieldId: 0, name: 'key' }] }));
    await assert.rejects(() => replaceLanceColumns(raced, [{ fragmentId: 0n, rows: table([7, 8, 9]) }]),
      { lanceCode: 'CONFLICT' });
    assert.deepEqual(await values(await LanceDataset.open(storage)), [1, 2, 3]);
  });
  await withStorage(async (storage) => {
    let raced = false;
    const adapter = race(storage, 1, async (base) => { await appendLanceDataset(base, table([4])); raced = true; });
    const unavailable = { ...adapter, async open(path) {
      if (raced && path.startsWith('_transactions/')) throw new Error('Transaction unavailable');
      return adapter.open(path);
    } };
    await assert.rejects(() => replaceLanceColumns(unavailable, [{ fragmentId: 0n, rows: table([7, 8, 9]) }]),
      { lanceCode: 'CONFLICT' });
    assert.deepEqual(await values(await LanceDataset.open(storage)), [1, 2, 3, 4]);
  });
});
