import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Int32, tableFromArrays, vectorFromArray } from 'apache-arrow';
import { appendLanceDataset, createLanceDataset, LanceDataset } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';
import { writeLanceRoaringDeletionVector } from '../dist/table/deletion-vector.js';
import { writeLanceFragmentTreeSnapshot } from '../dist/table/fragment-tree-writer.js';
import { writeLanceManifestFile } from '../dist/table/manifest-writer.js';
import { formatLanceManifestPath } from '../dist/table/version-path.js';

const inlineFlag = 1n << 19n;
const treeFlag = 1n << 12n;
const table = (values) => tableFromArrays({ id: vectorFromArray(values, new Int32()) });

async function values(dataset) {
  const result = [];
  for await (const batch of dataset.scanBatches([0])) result.push(...batch.getChildAt(0));
  return result;
}

test('reads inline Roaring deletions independently of the file type', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-inline-deletions-'));
  try {
    const storage = new NodeLanceStorage(directory);
    const base = await createLanceDataset(storage, table([1, 2, 3]));
    const fragment = base.manifest.fragments[0];
    const bitmap = writeLanceRoaringDeletionVector([1n]);
    const fragments = (fileType) => [{ ...fragment, deletionFile: {
      fileType, readVersion: base.version, id: 0n, numDeletedRows: 1n, inline: bitmap,
    } }];
    const save = async (manifest) => {
      assert.equal(await storage.writeIfAbsent(formatLanceManifestPath(manifest.version),
        writeLanceManifestFile(manifest)), true);
    };
    for (const fileType of [0, 1]) {
      const version = base.version + BigInt(fileType + 1);
      await save({ ...base.manifest, version, fragments: fragments(fileType),
        readerFeatureFlags: base.manifest.readerFeatureFlags | 1n | inlineFlag,
        writerFeatureFlags: base.manifest.writerFeatureFlags | 1n | inlineFlag });
      const opened = await LanceDataset.open(storage, { version });
      assert.equal(await opened.countRows(), 2n);
      assert.deepEqual(await values(opened), [1, 3]);
      assert.deepEqual(Array.from(await opened.take([1, 0], [0]), (row) => row.toJSON().id), [3, 1]);
    }
    const appended = await appendLanceDataset(storage, table([4]));
    assert.deepEqual(await values(appended), [1, 3, 4]);

    const snapshot = writeLanceFragmentTreeSnapshot(fragments(0), '_bt/leaf/inline.lance', { major: 2, minor: 2 });
    for (const object of snapshot.objects) assert.equal(await storage.writeIfAbsent(object.path, object.contents), true);
    const tree = { ...base.manifest, fragments: [], fragmentTreePresent: true, fragmentTree: snapshot.tree,
      readerFeatureFlags: base.manifest.readerFeatureFlags | 1n | treeFlag | inlineFlag,
      writerFeatureFlags: base.manifest.writerFeatureFlags | 1n | treeFlag | inlineFlag };
    const version = appended.version + 1n;
    await save({ ...tree, version });
    const options = { enableUnstableFragmentTrees: true };
    assert.deepEqual(await values(await LanceDataset.open(storage, options)), [1, 3]);
    await save({ ...tree, version: version + 1n,
      readerFeatureFlags: tree.readerFeatureFlags & ~inlineFlag,
      writerFeatureFlags: tree.writerFeatureFlags & ~inlineFlag });
    await assert.rejects(() => LanceDataset.open(storage, options), {
      lanceCode: 'CORRUPT_FILE', message: /inline deletion vectors require both feature flags/u,
    });
  } finally { await rm(directory, { recursive: true, force: true }); }
});
