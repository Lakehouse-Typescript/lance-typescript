import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Field, Int32, Schema, tableFromArrays, vectorFromArray } from 'apache-arrow';
import {
  addLanceColumns, appendLanceDataset, compactLanceDataset, createLanceDataset, deleteLanceRows,
  LanceDataset, migrateLanceStableRowIds, projectLanceSchema, replaceLanceColumns,
  updateLanceDatasetMetadata, updateLanceRows,
} from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

const table = (values, name = 'id') => tableFromArrays({ [name]: vectorFromArray(values, new Int32()) });
const rankSchema = new Schema([new Field('rank', new Int32(), true)]);

async function withDataset(run) {
  const directory = await mkdtemp(join(tmpdir(), 'lance-publication-'));
  const storage = new NodeLanceStorage(join(directory, 'table'));
  try {
    await createLanceDataset(storage, table([1, 2, 3]));
    await run(storage);
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
}

function failingStorage(storage, matches, { occurrence = 1, streamed = false, error } = {}) {
  let count = 0;
  const written = [];
  const deleted = [];
  function reject(path) {
    if (!matches(path) || ++count !== occurrence) return false;
    if (error) throw error;
    return true;
  }
  const adapter = {
    list: storage.list.bind(storage),
    open: storage.open.bind(storage),
    async deleteIfExists(path) {
      deleted.push(path);
      return storage.deleteIfExists(path);
    },
    async writeIfAbsent(path, contents) {
      if (reject(path)) return false;
      const created = await storage.writeIfAbsent(path, contents);
      if (created) written.push(path);
      return created;
    },
  };
  if (streamed) {
    adapter.writeIfAbsentStream = async (path, produce) => {
      if (reject(path)) return false;
      const created = await storage.writeIfAbsentStream(path, produce);
      if (created) written.push(path);
      return created;
    };
  }
  return { adapter, written, deleted, matched: () => count >= occurrence };
}

const phases = {
  data: (path) => path.startsWith('data/'),
  deletion: (path) => path.startsWith('_deletions/'),
  transaction: (path) => path.startsWith('_transactions/'),
  manifest: (path) => path.startsWith('_versions/') && path.endsWith('.manifest'),
};

const mutations = [
  ['append', (s) => appendLanceDataset(s, table([4])), ['data', 'transaction', 'manifest']],
  ['add columns', (s) => addLanceColumns(s, rankSchema, {
    backfills: [{ fragmentId: 0n, rows: table([10, 20, 30], 'rank') }],
  }), ['data', 'transaction', 'manifest']],
  ['replace columns', (s) => replaceLanceColumns(s, [{ fragmentId: 0n, rows: table([4, 5, 6]) }]),
    ['data', 'transaction', 'manifest']],
  ['project schema', (s) => projectLanceSchema(s, { renames: [{ fieldId: 0, name: 'key' }] }),
    ['transaction', 'manifest']],
  ['update metadata', (s) => updateLanceDatasetMetadata(s, { config: { updates: new Map([['owner', 'data']]) } }),
    ['transaction', 'manifest']],
  ['migrate row IDs', (s) => migrateLanceStableRowIds(s), ['transaction', 'manifest']],
  ['delete rows', (s) => deleteLanceRows(s, [{ fragmentId: 0n, rowOffsets: [1] }]),
    ['deletion', 'transaction', 'manifest']],
  ['update rows', (s) => updateLanceRows(s, [{ fragmentId: 0n, rowOffsets: [1], rows: table([9]) }]),
    ['data', 'deletion', 'transaction', 'manifest']],
];

for (const [name, mutate, failurePhases] of mutations) {
  test(`${name} keeps the previous version readable when publication fails`, async () => {
    for (const phase of failurePhases) {
      for (const streamed of phase === 'data' ? [false, true] : [false]) {
        await withDataset(async (storage) => {
          const failure = failingStorage(storage, phases[phase], { streamed });
          await assert.rejects(() => mutate(failure.adapter), {
            lanceCode: phase === 'manifest' ? 'CONFLICT' : 'IO_FAILURE',
          }, `${name}, ${phase}, streamed=${streamed}`);
          assert.ok(failure.matched(), `${name} did not reach ${phase}`);
          const latest = await LanceDataset.open(storage);
          assert.equal(latest.version, 1n);
          const values = [];
          for await (const value of latest.scanPrimitiveColumn(0)) values.push(value);
          assert.deepEqual(values, [1, 2, 3]);
        });
      }
    }
  });
}

test('compaction finishes reservation cleanup before reopening the dataset for a retry', async () => {
  await withDataset(async (storage) => {
    await appendLanceDataset(storage, table([4]));
    const failure = failingStorage(storage, phases.manifest);
    const events = [];
    const adapter = {
      ...failure.adapter,
      async deleteIfExists(path) {
        await failure.adapter.deleteIfExists(path);
        if (phases.transaction(path)) events.push('cleaned');
      },
      list(...args) {
        if (failure.matched()) events.push('reopened');
        return failure.adapter.list(...args);
      },
    };
    await assert.rejects(() => compactLanceDataset(adapter, { targetRowsPerFragment: 10 }), {
      lanceCode: 'CONFLICT',
    });
    assert.ok(events.includes('reopened'));
    assert.equal(events[0], 'cleaned');
  });
});

test('compaction cleans up a failed rewrite while retaining the reserved version', async () => {
  for (const [phase, occurrence, expectedVersion] of [
    ['transaction', 1, 2n], ['manifest', 1, 2n], ['data', 1, 3n],
    ['transaction', 2, 3n], ['manifest', 2, 3n],
  ]) {
    await withDataset(async (storage) => {
      await appendLanceDataset(storage, table([4]));
      const failure = failingStorage(storage, phases[phase], { occurrence, streamed: true });
      await assert.rejects(() => compactLanceDataset(failure.adapter, { targetRowsPerFragment: 10 }), {
        lanceCode: phase === 'manifest' ? 'CONFLICT' : 'IO_FAILURE',
      }, `${phase} ${occurrence}`);
      assert.ok(failure.matched());
      const latest = await LanceDataset.open(storage);
      assert.equal(latest.version, expectedVersion);
      const values = [];
      for await (const value of latest.scanPrimitiveColumn(0)) values.push(value);
      assert.deepEqual(values, [1, 2, 3, 4]);
      if (expectedVersion === 3n && phase !== 'data') {
        const stagedData = failure.written.filter(phases.data);
        assert.ok(stagedData.length > 0);
        assert.ok(stagedData.every((path) => failure.deleted.includes(path)));
      }
    });
  }
});

test('compaction preserves the storage error and removes staged data after a failed transaction', async () => {
  await withDataset(async (storage) => {
    await appendLanceDataset(storage, table([4]));
    const error = new Error('storage unavailable');
    const failure = failingStorage(storage, phases.transaction, { occurrence: 2, error });
    await assert.rejects(() => compactLanceDataset(failure.adapter, { targetRowsPerFragment: 10 }),
      (actual) => actual === error);
    assert.ok(failure.matched());
    const stagedData = failure.written.filter(phases.data);
    assert.ok(stagedData.length > 0);
    assert.ok(stagedData.every((path) => failure.deleted.includes(path)));
    assert.equal((await LanceDataset.open(storage)).version, 3n);
  });
});
