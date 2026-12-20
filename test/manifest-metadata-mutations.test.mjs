import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Int32, tableFromArrays, vectorFromArray } from 'apache-arrow';
import { appendLanceDataset, createLanceDataset, deleteLanceRows, updateLanceDatasetMetadata } from '../dist/index.js';
import { LanceError } from '../dist/errors.js';
import { NodeLanceStorage } from '../dist/node.js';
import { writeLanceFragmentTreeSnapshot } from '../dist/table/fragment-tree-writer.js';
import { parseLanceManifest } from '../dist/table/manifest.js';
import { writeLanceManifestFile } from '../dist/table/manifest-writer.js';
import { protobufMutations } from './helpers/protobuf-mutations.mjs';

const messages = {
  Manifest: { 1: 'Field', 2: 'Fragment', 5: 'MapEntry', 15: 'Format', 16: 'MapEntry',
    18: 'BasePath', 19: 'MapEntry', 22: 'Tree' },
  Field: { 8: 'LegacyDictionary', 10: 'MapEntry' },
  Fragment: { 2: 'DataFile', 3: 'Deletion', 5: 'RowSequence', 7: 'VersionSequence',
    9: 'VersionSequence', 12: 'Marker', 13: 'Marker', 14: 'Marker', 16: 'MapEntry' },
  RowSequence: { 1: 'Segment' },
  VersionSequence: { 1: 'VersionRun' },
  VersionRun: { 1: 'Segment' },
  Segment: { 1: 'Range', 2: 'RangeHoles', 3: 'RangeBitmap', 4: 'EncodedArray', 5: 'EncodedArray' },
  RangeHoles: { 3: 'EncodedArray' },
  EncodedArray: { 1: 'PackedArray', 2: 'PackedArray', 3: 'ArrayValues' },
  Tree: { 1: 'TreeLayout' },
  TreeLayout: { 1: 'TreeRoot', 3: 'TreeMutation' },
  TreeRoot: { 1: 'TreeChild', 2: 'TreeMutation' },
  TreeMutation: { 2: 'TreeAction' },
  TreeAction: { 1: 'Fragment', 3: 'TreeAddFile', 4: 'TreeRemoveFile',
    5: 'TreeAddDeletion', 6: 'TreeClearDeletion', 7: 'TreeReplaceFile' },
  TreeAddFile: { 2: 'DataFile' },
  TreeAddDeletion: { 2: 'Deletion' },
};
const integers = {
  Manifest: [3, 6, 9, 10, 11, 14, 23, 24],
  Field: [1, 3, 4, 6, 7],
  Fragment: [1, 4],
  DataFile: [2, 3, 4, 5, 6, 7, 8],
  Deletion: [1, 2, 3, 4, 7],
  BasePath: [1, 3],
  LegacyDictionary: [1, 2],
  VersionRun: [2],
  Range: [1, 2],
  RangeHoles: [1, 2],
  RangeBitmap: [1, 2],
  PackedArray: [1],
  TreeLayout: [4],
  TreeRoot: [3],
  TreeChild: [2, 3, 4, 5, 6, 7, 8, 9, 10],
  TreeMutation: [1, 3, 4, 5],
  TreeAction: [2],
  TreeAddFile: [1],
  TreeRemoveFile: [1],
  TreeAddDeletion: [1],
  TreeClearDeletion: [1],
  TreeReplaceFile: [1, 4, 5],
};

test('validates mutated manifest metadata and nested descriptors', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-manifest-mutations-'));
  try {
    const storage = new NodeLanceStorage(directory);
    const table = (values) => tableFromArrays({ id: vectorFromArray(values, new Int32()) });
    await createLanceDataset(storage, table([1, 2, 3]), { enableStableRowIds: true });
    await appendLanceDataset(storage, table([4, 5]));
    await deleteLanceRows(storage, [{ fragmentId: 0n, rowOffsets: [1] }]);
    const dataset = await updateLanceDatasetMetadata(storage, {
      config: { updates: new Map([['setting', 'value']]) },
      tableMetadata: { updates: new Map([['owner', 'example']]) },
      schemaMetadata: { updates: new Map([['source', 'test']]) },
    });
    const base = { ...dataset.manifest,
      basePaths: [{ id: 7, path: 'external', isDatasetRoot: true, name: 'source' }] };
    const snapshot = writeLanceFragmentTreeSnapshot(base.fragments, '_bt/leaf/sample.lance', { major: 2, minor: 2 });
    const mutation = {
      actionSequence: 1n, action: { kind: 'remove_fragment', fragmentId: 0n },
      fragmentCountDelta: -1n, totalRowsDelta: -3n, visibleRowsDelta: -2n,
    };
    const tree = { ...snapshot.tree, nextActionSequence: 2n,
      root: { kind: 'inline', value: { ...snapshot.tree.root.value, buffer: [mutation], nextActionSequence: 2n } } };
    const treeManifest = { ...base, fragments: [], fragmentTreePresent: true, fragmentTree: tree,
      readerFeatureFlags: base.readerFeatureFlags | (1n << 12n),
      writerFeatureFlags: base.writerFeatureFlags | (1n << 12n) };
    for (const input of [base, treeManifest]) {
      const file = writeLanceManifestFile(input);
      const footer = new DataView(file.buffer, file.byteOffset + file.byteLength - 16, 16);
      const start = Number(footer.getBigUint64(0, true));
      const length = new DataView(file.buffer, file.byteOffset + start, 4).getUint32(0, true);
      const payload = file.subarray(start + 4, start + 4 + length);
      assert.equal(parseLanceManifest(payload).fragmentTreePresent, input.fragmentTreePresent);
      let accepted = 0;
      let rejected = 0;
      for (const changed of protobufMutations(payload, 'Manifest', messages, integers)) {
        let manifest;
        try {
          manifest = parseLanceManifest(changed);
        } catch (error) {
          assert.ok(error instanceof LanceError && ['CORRUPT_FILE', 'UNSUPPORTED_FEATURE', 'UNSUPPORTED_VERSION']
            .includes(error.lanceCode), `${error.name}: ${error.message}`);
          rejected += 1;
          continue;
        }
        assert.equal(typeof manifest.version, 'bigint');
        assert.equal(new Set(manifest.fields.map((field) => field.id)).size, manifest.fields.length);
        assert.equal(new Set(manifest.basePaths.map((base) => base.id)).size, manifest.basePaths.length);
        accepted += 1;
      }
      assert.ok(accepted > 0 && rejected > 0);
    }
  } finally { await rm(directory, { recursive: true, force: true }); }
});
