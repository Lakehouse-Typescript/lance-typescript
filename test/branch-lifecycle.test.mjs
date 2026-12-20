import assert from 'node:assert/strict';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Int32, tableFromArrays, vectorFromArray } from 'apache-arrow';
import {
  appendLanceDataset, completeLanceBranch, createLanceBranch, createLanceBTreeIndex, createLanceDataset,
  createLanceTag, deleteLanceBranch, deleteLanceRows, deleteLanceTag, LanceDataset, listLanceBranches,
  readLanceBranch, readLanceBranchMetadata, reserveLanceBranch,
} from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';
import { concatBytes, encodeProtoBytes, encodeProtoUint } from '../dist/protobuf/writer.js';
import { writeLanceRoaringDeletionVector } from '../dist/table/deletion-vector.js';
import { encodeLanceManifestDataFile, writeLanceManifestFile } from '../dist/table/manifest-writer.js';
import { formatLanceManifestPath } from '../dist/table/version-path.js';

function table(values) {
  return tableFromArrays({ id: vectorFromArray(values, new Int32()) });
}

async function ids(dataset) {
  const result = [];
  for await (const value of dataset.scanPrimitiveColumn(dataset.schema.find((field) => field.name === 'id').id)) {
    result.push(value);
  }
  return result;
}

test('creates, isolates, resumes, and removes shallow branches', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-branches-'));
  try {
    const storage = new NodeLanceStorage(join(directory, 'table'));
    const original = await createLanceDataset(storage, table([1, 2]));
    await appendLanceDataset(storage, table([3]));
    const reservation = await reserveLanceBranch(storage, 'feature', {
      version: original.version, metadata: { owner: 'data' },
    });
    const feature = await completeLanceBranch(storage, reservation);
    assert.deepEqual(await ids(feature), [1, 2]);
    assert.deepEqual(await ids(await completeLanceBranch(storage, reservation)), [1, 2]);
    assert.deepEqual((await readLanceBranchMetadata(storage, 'feature')).metadata, { owner: 'data' });
    assert.equal((await readLanceBranch(storage, 'feature')).name, 'feature');
    const changed = await appendLanceDataset(storage, table([4]), { branch: 'feature' });
    assert.deepEqual(await ids(changed), [1, 2, 4]);
    assert.deepEqual(await ids(await LanceDataset.open(storage)), [1, 2, 3]);

    const child = await createLanceBranch(storage, 'feature/nested', { fromBranch: 'feature' });
    assert.deepEqual(await ids(child), [1, 2, 4]);
    assert.deepEqual((await listLanceBranches(storage)).map((branch) => branch.name).sort(), ['feature', 'feature/nested']);
    await assert.rejects(() => deleteLanceBranch(storage, 'feature'), { lanceCode: 'CONFLICT' });
    await createLanceTag(storage, 'release', { branch: 'feature/nested' });
    await assert.rejects(() => deleteLanceBranch(storage, 'feature/nested'), { lanceCode: 'CONFLICT' });
    await deleteLanceTag(storage, 'release');
    await deleteLanceBranch(storage, 'feature/nested');
    await deleteLanceBranch(storage, 'feature');
    await deleteLanceBranch(storage, 'feature', { force: true });
    assert.deepEqual(await listLanceBranches(storage), []);
    assert.deepEqual(await ids(await LanceDataset.open(storage)), [1, 2, 3]);
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});

test('shares indexed data and deletion files across branches', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-branch-index-'));
  try {
    const storage = new NodeLanceStorage(join(directory, 'table'));
    const initial = await createLanceDataset(storage, table([1, 2, 3, 4]));
    const id = initial.schema.find((field) => field.name === 'id').id;
    await createLanceBTreeIndex(storage, id);
    await deleteLanceRows(storage, [{ fragmentId: 0n, rowOffsets: [1] }]);
    const branch = await createLanceBranch(storage, 'indexed');
    assert.equal(branch.indices.length, 1);
    assert.notEqual(branch.indices[0].baseId, undefined);
    const matches = [];
    for await (const batch of branch.scanBatches([id], { predicate: { fieldId: id, operator: 'gte', value: 3 } })) {
      matches.push(...batch.getChildAt(0));
    }
    assert.deepEqual(matches, [3, 4]);
    const child = await createLanceBranch(storage, 'indexed/child', { fromBranch: 'indexed' });
    assert.deepEqual(await ids(child), [1, 3, 4]);
    await deleteLanceBranch(storage, 'indexed/child');
    await deleteLanceBranch(storage, 'indexed');
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});

test('writes branches using their manifest roots when the adapter has no usable root URI', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-branch-root-'));
  try {
    const storage = new NodeLanceStorage(join(directory, 'table'));
    await createLanceDataset(storage, table([1, 2]));
    await createLanceBranch(storage, 'feature');
    const adapter = Object.fromEntries([
      'list', 'listRecursive', 'open', 'openBasePath', 'writeIfAbsent', 'writeIfAbsentStream',
      'mutateIfUnchanged', 'deleteIfExists',
    ].map((name) => [name, storage[name].bind(storage)]));
    const first = await appendLanceDataset(adapter, table([3]), { branch: 'feature' });
    const root = first.manifest.basePaths.find((base) => base.id === first.manifest.fragments.at(-1).files[0].baseId);
    assert.equal(root.isDatasetRoot, true);
    assert.ok(root.path.endsWith('/tree/feature/'));
    const second = await appendLanceDataset({ ...adapter, getRootUri: () => 'relative' }, table([4]), { branch: 'feature' });
    assert.deepEqual(await ids(second), [1, 2, 3, 4]);
    assert.deepEqual(await ids(await LanceDataset.open(storage)), [1, 2]);
  } finally { await rm(directory, { recursive: true, force: true }); }
});

test('selects the exact branch root when multiple manifest paths share a suffix', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-branch-roots-'));
  try {
    const storage = new NodeLanceStorage(join(directory, 'table'));
    await createLanceDataset(storage, table([1]));
    const branch = await createLanceBranch(storage, 'feature');
    const version = branch.version + 1n;
    const manifest = { ...branch.manifest, version, basePaths: [...branch.manifest.basePaths,
      { id: 99, isDatasetRoot: true, path: 'file:///other/tree/feature/' }] };
    assert.equal(await storage.writeIfAbsent(`tree/feature/${formatLanceManifestPath(version)}`,
      writeLanceManifestFile(manifest)), true);
    const adapter = Object.fromEntries(['list', 'open', 'openBasePath', 'writeIfAbsent', 'mutateIfUnchanged']
      .map((name) => [name, storage[name].bind(storage)]));
    await assert.rejects(() => appendLanceDataset(adapter, table([2]), { branch: 'feature' }),
      { lanceCode: 'UNSUPPORTED_FEATURE' });
    const updated = await appendLanceDataset(storage, table([2]), { branch: 'feature' });
    assert.deepEqual(await ids(updated), [1, 2]);
    assert.notEqual(updated.manifest.fragments.at(-1).files[0].baseId, 99);
  } finally { await rm(directory, { recursive: true, force: true }); }
});

test('shares experimental overlay files across branches with explicit opt-in', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-branch-overlays-'));
  try {
    const root = join(directory, 'table');
    const storage = new NodeLanceStorage(root);
    const base = await createLanceDataset(storage, table([1, 2, 3]));
    const sourceRoot = join(directory, 'overlay');
    const source = await createLanceDataset(new NodeLanceStorage(sourceRoot), table([20]));
    const file = source.manifest.fragments[0].files[0];
    const path = 'overlay.lance';
    assert.equal(await storage.writeIfAbsent(`data/${path}`, await readFile(join(sourceRoot, 'data', file.path))), true);
    const overlay = concatBytes([
      encodeProtoBytes(1, encodeLanceManifestDataFile({ ...file, path })),
      encodeProtoBytes(2, writeLanceRoaringDeletionVector([1n])), encodeProtoUint(3, 1n),
    ]);
    const manifest = { ...base.manifest, version: 2n,
      readerFeatureFlags: base.manifest.readerFeatureFlags | 64n,
      writerFeatureFlags: base.manifest.writerFeatureFlags | 64n,
      fragments: [{ ...base.manifest.fragments[0], overlays: [overlay] }] };
    assert.equal(await storage.writeIfAbsent(formatLanceManifestPath(2n), writeLanceManifestFile(manifest)), true);
    await assert.rejects(() => createLanceBranch(storage, 'overlay'), { lanceCode: 'UNSUPPORTED_FEATURE' });
    const optIn = { enableUnstableDataOverlayFiles: true };
    const reservation = await reserveLanceBranch(storage, 'overlay', optIn);
    const branch = await completeLanceBranch(storage, reservation);
    assert.deepEqual(await ids(branch), [1, 20, 3]);
    const overlayFile = branch.manifest.fragments[0].overlays[0];
    assert.ok(overlayFile.byteLength > 0);
    const child = await createLanceBranch(storage, 'overlay/child', { ...optIn, fromBranch: 'overlay' });
    assert.deepEqual(await ids(child), [1, 20, 3]);
    assert.deepEqual(await ids(await LanceDataset.open(storage, optIn)), [1, 20, 3]);
    await deleteLanceBranch(storage, 'overlay/child');
    await deleteLanceBranch(storage, 'overlay');
  } finally { await rm(directory, { recursive: true, force: true }); }
});

test('opens Lance 2.3 branches with the file-version opt-in', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-branch-v23-'));
  try {
    const storage = new NodeLanceStorage(join(directory, 'table'));
    const optIn = { enableUnstableFileVersion23: true };
    await createLanceDataset(storage, table([1, 2]), { ...optIn, fileVersion: { major: 2, minor: 3 } });
    const branch = await createLanceBranch(storage, 'v23', optIn);
    assert.deepEqual(await ids(branch), [1, 2]);
    assert.deepEqual(await ids(await LanceDataset.open(storage, { branch: 'v23', ...optIn })), [1, 2]);
    await deleteLanceBranch(storage, 'v23');
  } finally { await rm(directory, { recursive: true, force: true }); }
});

test('validates branch names, metadata, roots, and reservations', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-branch-validation-'));
  try {
    const storage = new NodeLanceStorage(join(directory, 'table'));
    await createLanceDataset(storage, table([1]));
    for (const name of ['main', '../escape', 'feature/data', 'feature/_versions']) {
      await assert.rejects(() => createLanceBranch(storage, name), { lanceCode: 'INVALID_ARGUMENT' });
    }
    await assert.rejects(() => createLanceBranch(storage, 'bad', { metadata: { owner: 1 } }), { lanceCode: 'INVALID_ARGUMENT' });
    await assert.rejects(() => createLanceBranch(storage, 'bad', { datasetRootUri: 'relative' }), { lanceCode: 'INVALID_ARGUMENT' });
    const reservation = await reserveLanceBranch(storage, 'reserved');
    await assert.rejects(() => reserveLanceBranch(storage, 'reserved'), { lanceCode: 'CONFLICT' });
    await assert.rejects(() => completeLanceBranch(storage, { ...reservation, sourceVersion: 2n }), { lanceCode: 'CONFLICT' });
    await completeLanceBranch(storage, reservation);
    await deleteLanceBranch(storage, 'reserved');
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});
