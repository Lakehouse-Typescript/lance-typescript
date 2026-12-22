import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Int32, tableFromArrays, vectorFromArray } from 'apache-arrow';
import {
  appendLanceDataset, compactLanceDataset, createLanceBTreeIndex, createLanceBitmapIndex,
  createLanceBloomFilterIndex, createLanceDataset, createLanceZoneMapIndex, deleteLanceRows, LanceDataset,
} from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';
import { writeLanceManifestFile } from '../dist/table/manifest-writer.js';
import { formatLanceManifestPath } from '../dist/table/version-path.js';

const table = (values) => tableFromArrays({ id: vectorFromArray(values, new Int32()) });

async function column(dataset, fieldId) {
  const values = [];
  for await (const value of dataset.scanPrimitiveColumn(fieldId)) values.push(value);
  return values;
}

test('compacts selected adjacent fragments while preserving metadata, lineage, and indexes', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-selected-compaction-'));
  const storage = new NodeLanceStorage(directory);
  try {
    await createLanceDataset(storage, table([0, 1]), { enableStableRowIds: true });
    for (let start = 2; start < 12; start += 2) await appendLanceDataset(storage, table([start, start + 1]));
    const base = await LanceDataset.open(storage);
    const version = base.version + 1n;
    const manifest = { ...base.manifest, version, fragments: base.manifest.fragments.map((fragment, index) => ({
      ...fragment, metadata: new Map([['group', ['a', 'b', 'c'][Math.floor(index / 2)]]]),
    })) };
    assert.equal(await storage.writeIfAbsent(formatLanceManifestPath(version), writeLanceManifestFile(manifest)), true);
    await createLanceBTreeIndex(storage, 0);
    const deleted = await deleteLanceRows(storage, [
      { fragmentId: 0n, rowOffsets: [1] }, { fragmentId: 4n, rowOffsets: [0, 1] },
    ]);
    const expectedIds = [0, 2, 3, 4, 5, 6, 7, 10, 11];
    const lineage = await Promise.all([-3, -4, -5].map((id) => column(deleted, id)));
    const compacted = await compactLanceDataset(storage, {
      fragmentIds: [0n, 2n, 3n, 4n, 5n], targetRowsPerFragment: 5,
    });
    assert.deepEqual(compacted.manifest.fragments.map((fragment) => fragment.id), [1n, 6n, 7n, 8n]);
    assert.deepEqual(compacted.manifest.fragments.map((fragment) => fragment.metadata.get('group')), ['a', 'a', 'b', 'c']);
    const compactedIds = await column(compacted, 0);
    assert.deepEqual(compactedIds, [2, 3, 0, 4, 5, 6, 7, 10, 11]);
    for (const [index, id] of [-3, -4, -5].entries()) {
      assert.deepEqual(await column(compacted, id), compactedIds.map((value) => lineage[index][expectedIds.indexOf(value)]));
    }
    for (const value of [0, 3, 6, 10, 11]) {
      const matches = [];
      for await (const batch of compacted.scanBatches([0], { predicate: { fieldId: 0, operator: 'eq', value } })) {
        matches.push(...batch.getChildAt(0));
      }
      assert.deepEqual(matches, [value]);
    }
    const unchanged = await compactLanceDataset(storage, { fragmentIds: [1n], targetRowsPerFragment: 5 });
    assert.equal(unchanged.version, compacted.version);
    const emptied = await deleteLanceRows(storage, [{ fragmentId: 1n, rowOffsets: [0, 1] }]);
    const removed = await compactLanceDataset(storage, { fragmentIds: [1n], targetRowsPerFragment: 5 });
    assert.equal(removed.version, emptied.version + 1n);
    assert.deepEqual(removed.manifest.fragments.map((fragment) => fragment.id), [6n, 7n, 8n]);
    assert.deepEqual(await column(removed, 0), [0, 4, 5, 6, 7, 10, 11]);
  } finally { await rm(directory, { recursive: true, force: true }); }
});

test('rebuilds index coverage when selected fragments mix indexed and appended data', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-partial-index-compaction-'));
  const storage = new NodeLanceStorage(directory);
  try {
    await createLanceDataset(storage, table([0, 1]));
    await createLanceBTreeIndex(storage, 0, { name: 'btree' });
    await createLanceBitmapIndex(storage, 0, { name: 'bitmap' });
    await createLanceBloomFilterIndex(storage, 0, { name: 'bloom', numberOfItems: 16, probability: 0.01 });
    const indexed = await createLanceZoneMapIndex(storage, 0, { name: 'zone', rowsPerZone: 2 });
    const ids = (dataset) => new Map(dataset.indices.map((index) => [index.name, Buffer.from(index.uuid).toString('hex')]));
    const original = ids(indexed);
    for (let start = 2; start < 8; start += 2) await appendLanceDataset(storage, table([start, start + 1]));
    const unindexed = await compactLanceDataset(storage, { fragmentIds: [1n, 2n], targetRowsPerFragment: 8 });
    assert.deepEqual(unindexed.manifest.fragments.map((fragment) => fragment.id), [0n, 3n, 4n]);
    assert.deepEqual(ids(unindexed), original);
    const mixed = await compactLanceDataset(storage, { fragmentIds: [0n, 3n, 4n], targetRowsPerFragment: 8 });
    assert.deepEqual(mixed.manifest.fragments.map((fragment) => fragment.id), [5n]);
    for (const [name, uuid] of ids(mixed)) assert.notEqual(uuid, original.get(name), name);
    assert.deepEqual(await column(mixed, 0), [0, 1, 6, 7, 2, 3, 4, 5]);
    for (let value = 0; value < 8; value += 1) {
      const rows = [];
      for await (const batch of mixed.scanBatches([0], { predicate: { fieldId: 0, operator: 'eq', value } })) {
        rows.push(...batch.getChildAt(0));
      }
      assert.deepEqual(rows, [value]);
    }
  } finally { await rm(directory, { recursive: true, force: true }); }
});
