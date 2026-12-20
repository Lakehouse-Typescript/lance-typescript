import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Field, Int32, Schema, Utf8, tableFromArrays, vectorFromArray } from 'apache-arrow';
import {
  addLanceColumns,
  appendLanceDataset,
  compactLanceDataset,
  countManifestRows,
  createLanceDataset,
  createLanceTag,
  deleteLanceRows,
  deleteLanceTag,
  dropLanceField,
  LanceDataset,
  listLanceTags,
  migrateLanceStableRowIds,
  projectLanceSchema,
  readLanceTag,
  renameLanceField,
  replaceLanceColumns,
  updateLanceDatasetMetadata,
  updateLanceDatasetConfig,
  updateLanceRows,
  updateLanceTag,
} from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

function table(ids, labels) {
  return tableFromArrays({ id: vectorFromArray(ids, new Int32()), label: vectorFromArray(labels, new Utf8()) });
}

function column(name, values) {
  return tableFromArrays({ [name]: vectorFromArray(values, new Int32()) });
}

async function readRows(dataset) {
  const ids = dataset.schema.filter((field) => field.parentId === -1).map((field) => field.id);
  const rows = [];
  for await (const batch of dataset.scanBatches(ids, { batchSize: 2 })) {
    for (const row of batch) rows.push(row.toJSON());
  }
  return rows;
}

async function withStorage(run) {
  const directory = await mkdtemp(join(tmpdir(), 'lance-mutations-'));
  try {
    await run(new NodeLanceStorage(join(directory, 'table')));
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
}

test('updates rows, merges deletions, and compacts fragments with stable row IDs', async () => {
  await withStorage(async (storage) => {
    const initial = await createLanceDataset(storage, table([1, 2, 3], ['a', 'b', 'c']));
    const emptyDeletions = await initial.getFragmentDeletionVector(0n);
    assert.equal(emptyDeletions.cardinality, 0n);
    assert.equal(emptyDeletions.has(0n), false);
    assert.deepEqual([...emptyDeletions.values()], []);
    await appendLanceDataset(storage, table([4, 5], ['d', 'e']));
    await updateLanceRows(storage, [{ fragmentId: 0n, rowOffsets: [1], rows: table([2], ['B']) }]);
    const deleted = await deleteLanceRows(storage, [{ fragmentId: 1n, rowOffsets: [1] }]);
    const migrated = await migrateLanceStableRowIds(storage);
    assert.equal((migrated.manifest.readerFeatureFlags & 2n) !== 0n, true);
    assert.equal((await migrateLanceStableRowIds(storage)).version, migrated.version);
    const created = [];
    for await (const version of migrated.scanPrimitiveColumn(-4)) created.push(version);
    assert.deepEqual(created, [1n, 1n, 1n, 1n]);
    assert.equal(await deleted.countRows(), 4n);
    const expected = [{ id: 1, label: 'a' }, { id: 3, label: 'c' }, { id: 4, label: 'd' }, { id: 2, label: 'B' }];
    assert.deepEqual(await readRows(deleted), expected);
    const compacted = await compactLanceDataset(storage, { targetRowsPerFragment: 2 });
    assert.equal(await compacted.countRows(), 4n);
    assert.deepEqual((await readRows(compacted)).sort((a, b) => a.id - b.id), expected.sort((a, b) => a.id - b.id));
    assert.equal(compacted.numFragments, 2);
    await assert.rejects(() => compactLanceDataset(storage, { targetRowsPerFragment: 0 }), { lanceCode: 'INVALID_ARGUMENT' });
    await assert.rejects(() => deleteLanceRows(storage, [{ fragmentId: 99n, rowOffsets: [0] }]));
  });
});

test('removes fully replaced fragments while retaining partial updates', async () => {
  await withStorage(async (storage) => {
    const original = await createLanceDataset(storage, table([1], ['a']));
    await appendLanceDataset(storage, table([2, 3, 4], ['b', 'c', 'd']));
    await appendLanceDataset(storage, table([5], ['e']));
    const updated = await updateLanceRows(storage, [
      { fragmentId: 0n, rowOffsets: [0], rows: table([10], ['A']) },
      { fragmentId: 1n, rowOffsets: [1], rows: table([30], ['C']) },
      { fragmentId: 2n, rowOffsets: [0], rows: table([50], ['E']) },
    ]);
    assert.deepEqual(updated.manifest.fragments.map((fragment) => fragment.id), [1n, 3n, 4n, 5n]);
    assert.deepEqual((await readRows(updated)).map((row) => row.id).sort((a, b) => a - b), [2, 4, 10, 30, 50]);
    assert.deepEqual(await readRows(await LanceDataset.open(storage, { version: original.version })), [{ id: 1, label: 'a' }]);
  });
});

test('backfills, replaces, and projects columns while preserving metadata', async () => {
  await withStorage(async (storage) => {
    const original = await createLanceDataset(storage, table([1, 2], ['a', 'b']), { enableStableRowIds: true });
    await appendLanceDataset(storage, table([3], ['c']));
    const added = await addLanceColumns(storage, new Schema([new Field('rank', new Int32(), true)]), {
      backfills: [{ fragmentId: 0n, rows: column('rank', [10, 20]) }],
    });
    assert.deepEqual(await readRows(added), [
      { id: 1, label: 'a', rank: 10 }, { id: 2, label: 'b', rank: 20 }, { id: 3, label: 'c', rank: null },
    ]);
    const replaced = await replaceLanceColumns(storage, [{ fragmentId: 0n, rows: column('rank', [11, 21]) }]);
    assert.deepEqual((await readRows(replaced)).map((row) => row.rank), [11, 21, null]);
    const id = original.schema.find((field) => field.name === 'id').id;
    const label = original.schema.find((field) => field.name === 'label').id;
    const metadata = await updateLanceDatasetMetadata(storage, {
      config: { updates: new Map([['example.setting', 'on']]) },
      tableMetadata: { updates: new Map([['owner', 'data']]) },
      schemaMetadata: { updates: new Map([['source', 'test']]) },
      fieldMetadata: new Map([[id, { updates: new Map([['description', 'identifier']]) }]]),
    });
    assert.equal(metadata.manifest.config.get('example.setting'), 'on');
    assert.equal(metadata.manifest.tableMetadata.get('owner'), 'data');
    assert.equal(new TextDecoder().decode(metadata.manifest.schemaMetadata.get('source')), 'test');
    const projected = await projectLanceSchema(storage, {
      renames: [{ fieldId: id, name: 'key' }], dropFieldIds: [label],
    });
    assert.deepEqual(await readRows(projected), [{ key: 1, rank: 11 }, { key: 2, rank: 21 }, { key: 3, rank: null }]);
    assert.equal(projected.schema.find((field) => field.name === 'key').id, id);
    await assert.rejects(() => replaceLanceColumns(storage, [{ fragmentId: 0n, rows: column('rank', [1]) }]));
  });
});

test('materializes a previously absent nullable column during replacement', async () => {
  await withStorage(async (storage) => {
    await createLanceDataset(storage, table([1, 2], ['a', 'b']));
    const added = await addLanceColumns(storage, new Schema([new Field('rank', new Int32(), true)]));
    assert.deepEqual((await readRows(added)).map((row) => row.rank), [null, null]);
    const replaced = await replaceLanceColumns(storage, [{ fragmentId: 0n, rows: column('rank', [10, 20]) }]);
    assert.equal(replaced.manifest.fragments[0].files.length, 2);
    assert.deepEqual(await readRows(replaced), [
      { id: 1, label: 'a', rank: 10 }, { id: 2, label: 'b', rank: 20 },
    ]);
    const updated = await replaceLanceColumns(storage, [
      { fragmentId: 0n, rows: column('id', [3, 4]) },
      { fragmentId: 0n, rows: column('rank', [30, null]) },
    ]);
    assert.deepEqual(await readRows(updated), [
      { id: 3, label: 'a', rank: 30 }, { id: 4, label: 'b', rank: null },
    ]);
  });
});

test('creates, promotes, reads, and removes version tags', async () => {
  await withStorage(async (storage) => {
    const initial = await createLanceDataset(storage, table([1], ['a']));
    const tag = await createLanceTag(storage, 'release', { version: initial.version, metadata: { owner: 'data' } });
    assert.equal(tag.version, initial.version);
    assert.equal((await readLanceTag(storage, 'release')).metadata.owner, 'data');
    assert.equal(await (await LanceDataset.open(storage, { tag: 'release' })).countRows(), 1n);
    assert.deepEqual((await listLanceTags(storage)).map((entry) => entry.name), ['release']);
    await assert.rejects(() => createLanceTag(storage, 'release'), { lanceCode: 'CONFLICT' });
    const current = await appendLanceDataset(storage, table([2], ['b']));
    assert.equal((await updateLanceTag(storage, 'release', { version: current.version })).version, current.version);
    assert.equal(await (await LanceDataset.open(storage, { tag: 'release' })).countRows(), 2n);
    assert.equal(await (await LanceDataset.open(storage, { version: initial.version })).countRows(), 1n);
    await deleteLanceTag(storage, 'release');
    assert.deepEqual(await listLanceTags(storage), []);
  });
});

test('updates config and projects fields through the convenience APIs', async () => {
  await withStorage(async (storage) => {
    const initial = await createLanceDataset(storage, table([1, 2, 3], ['a', 'b', 'c']));
    const id = initial.schema.find((field) => field.name === 'id').id;
    const label = initial.schema.find((field) => field.name === 'label').id;
    const configured = await updateLanceDatasetConfig(storage, new Map([['first', '1'], ['second', '2']]));
    assert.equal(configured.manifest.config.get('first'), '1');
    const replaced = await updateLanceDatasetConfig(storage, new Map([['third', '3']]), { replace: true });
    assert.deepEqual([...replaced.manifest.config], [['third', '3']]);
    const unchanged = await updateLanceDatasetConfig(storage, new Map([['missing', null]]));
    assert.equal(unchanged.version, replaced.version);
    const renamed = await renameLanceField(storage, id, 'key');
    assert.equal(renamed.schema.find((field) => field.name === 'key').id, id);
    const dropped = await dropLanceField(storage, label);
    assert.deepEqual(await readRows(dropped), [{ key: 1 }, { key: 2 }, { key: 3 }]);
    const deleted = await deleteLanceRows(storage, [{ fragmentId: 0n, rowOffsets: [1] }]);
    assert.equal(countManifestRows(deleted.manifest), 2n);
    assert.deepEqual(await readRows(initial), [{ id: 1, label: 'a' }, { id: 2, label: 'b' }, { id: 3, label: 'c' }]);
  });
});
