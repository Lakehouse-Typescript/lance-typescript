import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Int32, tableFromArrays, vectorFromArray } from 'apache-arrow';
import { appendLanceDataset, createLanceDataset, LanceDataset } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';
import { concatBytes, encodeProtoBytes, encodeProtoString, encodeProtoUint } from '../dist/protobuf/writer.js';
import { writeLanceManifestFile } from '../dist/table/manifest-writer.js';
import { formatLanceManifestPath } from '../dist/table/version-path.js';

const options = { enableUnstableFragmentTrees: true };
const table = (values) => tableFromArrays({ value: vectorFromArray(values, new Int32()) });

async function readValues(dataset) {
  const values = [];
  for await (const batch of dataset.scanBatches([0])) values.push(...batch.getChildAt(0));
  return values;
}

function encodeRoot(root) {
  const children = root.children.map((child) => encodeProtoBytes(1, concatBytes([
    encodeProtoString(1, child.path),
    ...(child.baseId === undefined ? [] : [encodeProtoUint(2, BigInt(child.baseId))]),
    encodeProtoUint(3, child.minKey), encodeProtoUint(4, child.numKeys),
    encodeProtoUint(5, BigInt(child.height)), encodeProtoUint(6, BigInt(child.numChildren)),
    encodeProtoUint(7, child.totalRows), encodeProtoUint(8, child.objectSize),
    encodeProtoUint(9, child.materializedThroughActionSequence), encodeProtoUint(10, child.visibleRows),
  ])));
  return concatBytes([...children, encodeProtoUint(3, root.nextActionSequence)]);
}

for (const kind of ['inline', 'external']) test(`rolls over an ${kind} fragment-tree root at the mutation limit`, async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-tree-rollover-'));
  const storage = new NodeLanceStorage(directory);
  try {
    const initial = await createLanceDataset(storage, table([1, 2]), options);
    const fragment = initial.manifest.fragments[0];
    const tree = initial.manifest.fragmentTree;
    const buffer = Array.from({ length: 511 }, (_, index) => ({
      actionSequence: BigInt(index + 1),
      action: { kind: 'upsert_fragment', fragment },
      fragmentCountDelta: 0n,
      totalRowsDelta: 0n,
      visibleRowsDelta: 0n,
    }));
    let bufferedTree;
    if (kind === 'inline') {
      bufferedTree = {
        ...tree,
        root: { kind, value: { ...tree.root.value, buffer, nextActionSequence: 512n } },
        nextActionSequence: 512n,
      };
    } else {
      const uuid = new Uint8Array(16);
      assert.equal(await storage.writeIfAbsent('_bt/root/00000000-0000-0000-0000-000000000000.root',
        encodeRoot(tree.root.value)), true);
      bufferedTree = { root: { kind, uuid }, mutationsSinceRoot: buffer, nextActionSequence: 512n };
    }
    const manifest = { ...initial.manifest, version: 2n, fragments: [], fragmentTree: bufferedTree };
    assert.equal(await storage.writeIfAbsent(formatLanceManifestPath(2n), writeLanceManifestFile(manifest)), true);

    const writeIfAbsent = storage.writeIfAbsent.bind(storage);
    let snapshotAttempted = false;
    storage.writeIfAbsent = async (path, contents) => {
      if (path.startsWith('_bt/leaf/')) {
        snapshotAttempted = true;
        return false;
      }
      return writeIfAbsent(path, contents);
    };
    await assert.rejects(appendLanceDataset(storage, table([3]), options), { lanceCode: 'IO_FAILURE' });
    assert.equal(snapshotAttempted, true);
    const unchanged = await LanceDataset.open(storage, options);
    assert.equal(unchanged.version, 2n);
    assert.deepEqual(await readValues(unchanged), [1, 2]);
    storage.writeIfAbsent = writeIfAbsent;

    const updated = await appendLanceDataset(storage, table([3]), options);
    assert.equal(updated.version, 3n);
    assert.equal(updated.manifest.fragmentTree.root.value.buffer.length, 0);
    assert.equal(updated.manifest.fragmentTree.nextActionSequence, 1n);
    assert.equal((await storage.listRecursive('_bt/leaf/')).length, 2);
    assert.deepEqual(await readValues(updated), [1, 2, 3]);
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});
