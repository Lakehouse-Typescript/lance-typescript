import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { pathToFileURL } from 'node:url';
import { Int32, tableFromArrays, vectorFromArray } from 'apache-arrow';
import {
  appendLanceDataset, compactLanceDataset, createLanceBTreeIndex, createLanceDataset,
  deleteLanceRows, LanceDataset, projectLanceSchema, updateLanceRows,
} from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';
import { readLanceFragmentTreeFragments } from '../dist/table/fragment-tree-reader.js';
import { writeLanceFragmentTreeSnapshot } from '../dist/table/fragment-tree-writer.js';
import { readLanceManifestFile } from '../dist/table/manifest-file.js';
import { encodeLanceManifestDataFile, encodeLanceManifestFragment, writeLanceManifestFile } from '../dist/table/manifest-writer.js';
import { getLanceManifestFragmentOverlays, parseLanceManifestDataOverlay } from '../dist/table/manifest.js';
import { writeLanceRoaringDeletionVector } from '../dist/table/deletion-vector.js';
import { readProtoFields } from '../dist/protobuf/wire.js';
import { concatBytes, encodeProtoBytes, encodeProtoString, encodeProtoUint } from '../dist/protobuf/writer.js';

const options = { enableUnstableFragmentTrees: true };
const table = (values) => tableFromArrays({ value: vectorFromArray(values, new Int32()) });

async function readValues(dataset) {
  const values = [];
  for await (const batch of dataset.scanBatches([0], { batchSize: 2 })) values.push(...batch.getChildAt(0));
  return values;
}

async function withStorage(run) {
  const directory = await mkdtemp(join(tmpdir(), 'lance-tree-'));
  try { await run(new NodeLanceStorage(join(directory, 'table'))); }
  finally { await rm(directory, { recursive: true, force: true }); }
}

function encodeChild(child) {
  return concatBytes([
    encodeProtoString(1, child.path), ...(child.baseId === undefined ? [] : [encodeProtoUint(2, BigInt(child.baseId))]),
    encodeProtoUint(3, child.minKey), encodeProtoUint(4, child.numKeys), encodeProtoUint(5, BigInt(child.height)),
    encodeProtoUint(6, BigInt(child.numChildren)), encodeProtoUint(7, child.totalRows), encodeProtoUint(8, child.objectSize),
    encodeProtoUint(9, child.materializedThroughActionSequence), encodeProtoUint(10, child.visibleRows),
  ]);
}

test('preserves fragment trees through appends, updates, deletes, indexes, and compaction', async () => {
  await withStorage(async (storage) => {
    const initial = await createLanceDataset(storage, table([1, 2, 3]), options);
    await assert.rejects(LanceDataset.open(storage), { lanceCode: 'UNSUPPORTED_FEATURE' });
    assert.deepEqual(await readValues(initial), [1, 2, 3]);
    await appendLanceDataset(storage, table([4, 5]), options);
    await updateLanceRows(storage, [{ fragmentId: 0n, rowOffsets: [1], rows: table([20]) }], options);
    const deleted = await deleteLanceRows(storage, [{ fragmentId: 1n, rowOffsets: [0] }], options);
    assert.deepEqual((await readValues(deleted)).sort((a, b) => a - b), [1, 3, 5, 20]);
    const indexed = await createLanceBTreeIndex(storage, 0, options);
    const matches = [];
    for await (const batch of indexed.scanBatches([0], { predicate: { fieldId: 0, operator: 'gte', value: 5 } })) {
      matches.push(...batch.getChildAt(0));
    }
    assert.deepEqual(matches.sort((a, b) => a - b), [5, 20]);
    const compacted = await compactLanceDataset(storage, { ...options, targetRowsPerFragment: 2 });
    assert.deepEqual((await readValues(compacted)).sort((a, b) => a - b), [1, 3, 5, 20]);
    const renamed = await projectLanceSchema(storage, { renames: [{ fieldId: 0, name: 'renamed' }] }, options);
    assert.equal(renamed.schema[0].name, 'renamed');
    const historical = await LanceDataset.open(storage, { ...options, version: initial.version });
    assert.deepEqual(await readValues(historical), [1, 2, 3]);
    assert.equal((await LanceDataset.open(storage, options)).manifest.fragmentTreePresent, true);
  });
});

test('reads balanced leaves, interior nodes, and buffered mutations', async () => {
  await withStorage(async (storage) => {
    const base = await createLanceDataset(storage, table([1, 2]));
    const fragment = base.manifest.fragments[0];
    const fragments = Array.from({ length: 257 }, (_, id) => ({ ...fragment, id: BigInt(id) }));
    const snapshot = writeLanceFragmentTreeSnapshot([...fragments].reverse(), '_bt/leaf/sample.lance', { major: 2, minor: 2 });
    assert.equal(snapshot.objects.length, 2);
    for (const object of snapshot.objects) assert.equal(await storage.writeIfAbsent(object.path, object.contents), true);
    const manifest = { ...base.manifest, fragments: [], fragmentTreePresent: true, fragmentTree: snapshot.tree, maxFragmentId: 256 };
    const result = await readLanceFragmentTreeFragments(storage, manifest);
    assert.deepEqual(result.map((item) => item.id), fragments.map((item) => item.id));
    const children = snapshot.tree.root.value.children;
    const nodeBytes = concatBytes(children.map((child) => encodeProtoBytes(1, encodeChild(child))));
    assert.equal(await storage.writeIfAbsent('_bt/node/sample.node', nodeBytes), true);
    const node = {
      path: '_bt/node/sample.node', minKey: 0n, numKeys: 257n, height: 1, numChildren: 2,
      totalRows: 514n, visibleRows: 514n, objectSize: BigInt(nodeBytes.length), materializedThroughActionSequence: 0n,
    };
    const mutation = {
      actionSequence: 1n, action: { kind: 'remove_fragment', fragmentId: 256n },
      fragmentCountDelta: -1n, totalRowsDelta: -2n, visibleRowsDelta: -2n,
    };
    const tree = { root: { kind: 'inline', value: { children: [node], buffer: [], nextActionSequence: 1n } },
      mutationsSinceRoot: [mutation], nextActionSequence: 2n };
    const updated = await readLanceFragmentTreeFragments(storage, { ...manifest, fragmentTree: tree });
    assert.equal(updated.length, 256);
    assert.equal(updated.at(-1).id, 255n);
    await assert.rejects(readLanceFragmentTreeFragments(storage, { ...manifest, fragmentTree: {
      ...tree, mutationsSinceRoot: [{ ...mutation, visibleRowsDelta: 0n }],
    } }), { lanceCode: 'CORRUPT_FILE' });
    await assert.rejects(readLanceFragmentTreeFragments(storage, { ...manifest, fragmentTree: {
      ...tree, root: { kind: 'inline', value: { ...tree.root.value, children: [{ ...node, objectSize: node.objectSize + 1n }] } },
    } }), { lanceCode: 'CORRUPT_FILE' });
    assert.throws(() => writeLanceFragmentTreeSnapshot([fragment, fragment], '_bt/leaf/x.lance', { major: 2, minor: 2 }), { lanceCode: 'INVALID_ARGUMENT' });
    assert.throws(() => writeLanceFragmentTreeSnapshot([], '../x', { major: 2, minor: 2 }), { lanceCode: 'INVALID_ARGUMENT' });
    assert.equal(writeLanceFragmentTreeSnapshot([], '_bt/leaf/x.lance', { major: 2, minor: 2 }).objects.length, 0);
  });
});

test('preserves overlay data files when tree fragments return to a manifest', async () => {
  await withStorage(async (storage) => {
    const base = await createLanceDataset(storage, table([1, 2]));
    const fragment = base.manifest.fragments[0];
    const file = { ...fragment.files[0], path: 'overlay.lance' };
    const overlay = concatBytes([
      encodeProtoBytes(1, encodeLanceManifestDataFile(file)),
      encodeProtoBytes(2, writeLanceRoaringDeletionVector([0n])),
      encodeProtoUint(3, base.version), encodeProtoUint(19, 123n),
    ]);
    const snapshot = writeLanceFragmentTreeSnapshot([{ ...fragment, overlays: [overlay] }],
      '_bt/leaf/overlays.lance', { major: 2, minor: 2 });
    for (const object of snapshot.objects) await storage.writeIfAbsent(object.path, object.contents);
    const [restored] = await readLanceFragmentTreeFragments(storage, {
      ...base.manifest, fragments: [], fragmentTreePresent: true, fragmentTree: snapshot.tree,
      readerFeatureFlags: base.manifest.readerFeatureFlags | 64n,
      writerFeatureFlags: base.manifest.writerFeatureFlags | 64n,
    });
    const expected = getLanceManifestFragmentOverlays(restored)[0];
    const summarize = (entry) => ({ ...entry, coverage: {
      kind: entry.coverage.kind, offsets: [...entry.coverage.offsets.values()],
    } });
    assert.equal(expected.dataFile.path, file.path);
    for (const bytes of [encodeLanceManifestFragment(restored), encodeLanceManifestFragment(restored, restored)]) {
      const encoded = readProtoFields(bytes).find((field) => field.number === 11).bytes;
      const decoded = parseLanceManifestDataOverlay(encoded, restored.physicalRows);
      assert.deepEqual(summarize(decoded), summarize(expected));
      assert.ok(readProtoFields(encoded).some((field) => field.number === 19));
    }
    assert.deepEqual(getLanceManifestFragmentOverlays({ ...restored }).map(summarize), [summarize(expected)]);
  });
});

test('replays each fragment mutation and validates its sequence and deltas', async () => {
  await withStorage(async (storage) => {
    const base = await createLanceDataset(storage, table([1, 2]));
    const fragment = base.manifest.fragments[0];
    const snapshot = writeLanceFragmentTreeSnapshot([fragment], '_bt/leaf/actions.lance', { major: 2, minor: 2 });
    for (const object of snapshot.objects) await storage.writeIfAbsent(object.path, object.contents);
    const file = { ...fragment.files[0], path: 'extra.lance' };
    const mutation = (actionSequence, action, fragmentCountDelta = 0n, totalRowsDelta = 0n, visibleRowsDelta = 0n) =>
      ({ actionSequence, action, fragmentCountDelta, totalRowsDelta, visibleRowsDelta });
    const buffered = [
      mutation(1n, { kind: 'add_data_file', fragmentId: 0n, file }),
      mutation(2n, { kind: 'replace_data_file', fragmentId: 0n, expectedPath: 'extra.lance', path: 'replacement.lance', fileSizeBytes: 10n }),
      mutation(3n, { kind: 'remove_data_file', fragmentId: 0n, path: 'replacement.lance' }),
      mutation(4n, { kind: 'add_deletion_file', fragmentId: 0n, deletionFile: { fileType: 0, readVersion: 1n, id: 0n, numDeletedRows: 1n } }, 0n, 0n, -1n),
      mutation(5n, { kind: 'clear_deletion_file', fragmentId: 0n }, 0n, 0n, 1n),
    ];
    const tree = {
      root: { kind: 'inline', value: { children: snapshot.tree.root.value.children, buffer: [...buffered].reverse(), nextActionSequence: 6n } },
      mutationsSinceRoot: [
        mutation(7n, { kind: 'remove_fragment', fragmentId: 1n }, -1n, -2n, -2n),
        mutation(6n, { kind: 'upsert_fragment', fragment: { ...fragment, id: 1n } }, 1n, 2n, 2n),
      ],
      nextActionSequence: 8n,
    };
    const manifest = { ...base.manifest, fragments: [], fragmentTreePresent: true, fragmentTree: tree, maxFragmentId: 1 };
    const result = await readLanceFragmentTreeFragments(storage, manifest);
    assert.equal(result.length, 1);
    assert.equal(result[0].files.length, 1);
    assert.equal(result[0].deletionFile, undefined);
    const treeManifest = {
      ...manifest,
      readerFeatureFlags: manifest.readerFeatureFlags | (1n << 12n),
      writerFeatureFlags: manifest.writerFeatureFlags | (1n << 12n),
    };
    const inlineTree = { ...tree, root: { ...tree.root, value: {
      ...tree.root.value, buffer: [...buffered].reverse().concat(tree.mutationsSinceRoot), nextActionSequence: 8n,
    } }, mutationsSinceRoot: [] };
    const { manifest: parsed } = await readLanceManifestFile(writeLanceManifestFile({ ...treeManifest, fragmentTree: inlineTree }));
    assert.deepEqual(parsed.fragmentTree, inlineTree);
    assert.deepEqual(await readLanceFragmentTreeFragments(storage, parsed), result);
    const externalTree = { ...tree, root: { kind: 'external', uuid: new Uint8Array(16) } };
    const { manifest: externalManifest } = await readLanceManifestFile(writeLanceManifestFile({
      ...treeManifest, fragmentTree: externalTree,
    }));
    assert.deepEqual(externalManifest.fragmentTree, externalTree);
    const replacement = buffered[1];
    const withBaseId = { ...inlineTree, root: { ...inlineTree.root, value: {
      ...inlineTree.root.value, buffer: [{ ...replacement, action: { ...replacement.action, baseId: 0 } }],
    } } };
    const { manifest: baseIdManifest } = await readLanceManifestFile(writeLanceManifestFile({
      ...treeManifest, fragmentTree: withBaseId,
    }));
    assert.equal(baseIdManifest.fragmentTree.root.value.buffer[0].action.baseId, 0);
    assert.throws(() => writeLanceManifestFile({ ...treeManifest, fragmentTree: {
      ...tree, mutationsSinceRoot: [mutation(8n, { kind: 'remove_fragment', fragmentId: 1n }, 1n << 63n)],
    } }), { lanceCode: 'INVALID_ARGUMENT' });
    await assert.rejects(readLanceFragmentTreeFragments(storage, { ...manifest, fragmentTree: {
      ...tree, mutationsSinceRoot: [mutation(6n, { kind: 'clear_deletion_file', fragmentId: 1n })],
    } }), { lanceCode: 'CORRUPT_FILE' });
    await assert.rejects(readLanceFragmentTreeFragments(storage, { ...manifest, fragmentTree: {
      ...tree, mutationsSinceRoot: [mutation(6n, { kind: 'remove_fragment', fragmentId: 1n }), mutation(6n, { kind: 'remove_fragment', fragmentId: 1n })],
    } }), { lanceCode: 'CORRUPT_FILE' });
  });
});

test('loads an external fragment-tree root', async () => {
  await withStorage(async (storage) => {
    const base = await createLanceDataset(storage, table([1]));
    const snapshot = writeLanceFragmentTreeSnapshot(base.manifest.fragments, '_bt/leaf/external.lance', { major: 2, minor: 2 });
    for (const object of snapshot.objects) await storage.writeIfAbsent(object.path, object.contents);
    const root = snapshot.tree.root.value;
    const rootBytes = concatBytes([...root.children.map((child) => encodeProtoBytes(1, encodeChild(child))), encodeProtoUint(3, 1n)]);
    await storage.writeIfAbsent('_bt/root/00000000-0000-0000-0000-000000000000.root', rootBytes);
    const tree = { root: { kind: 'external', uuid: new Uint8Array(16) }, mutationsSinceRoot: [], nextActionSequence: 1n };
    const manifest = { ...base.manifest, fragmentTreePresent: true, fragmentTree: tree };
    assert.deepEqual((await readLanceFragmentTreeFragments(storage, manifest)).map((fragment) => fragment.id), [0n]);
    await assert.rejects(readLanceFragmentTreeFragments(storage, { ...manifest, fragmentTree: {
      ...tree, root: { kind: 'external', uuid: new Uint8Array(15) },
    } }), { lanceCode: 'CORRUPT_FILE' });
  });
});

test('inherits and overrides external base paths through fragment-tree nodes', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-tree-bases-'));
  const root = join(directory, 'table');
  const first = join(directory, 'first');
  const second = join(directory, 'second');
  const storage = new NodeLanceStorage(root, { allowedExternalBasePaths: [first, second] });
  try {
    const base = await createLanceDataset(storage, table([1, 2]));
    const fragments = Array.from({ length: 257 }, (_, id) => ({ ...base.manifest.fragments[0], id: BigInt(id) }));
    const snapshot = writeLanceFragmentTreeSnapshot(fragments, '_bt/leaf/external-bases.lance', { major: 2, minor: 2 });
    const children = snapshot.tree.root.value.children;
    assert.equal(children.length, 2);
    for (const [index, child] of children.entries()) {
      const object = snapshot.objects.find((candidate) => candidate.path === child.path);
      assert.equal(await new NodeLanceStorage(index === 0 ? first : second).writeIfAbsent(object.path, object.contents), true);
    }
    const nodeBytes = concatBytes(children.map((child, index) => encodeProtoBytes(1, encodeChild(
      index === 0 ? child : { ...child, baseId: 8 },
    ))));
    const nodePath = '_bt/node/external-bases.node';
    await new NodeLanceStorage(first).writeIfAbsent(nodePath, nodeBytes);
    const node = {
      path: nodePath, baseId: 7, minKey: 0n, numKeys: 257n, height: 1, numChildren: 2,
      totalRows: 514n, visibleRows: 514n, objectSize: BigInt(nodeBytes.length), materializedThroughActionSequence: 0n,
    };
    const manifest = {
      ...base.manifest, fragments: [], maxFragmentId: 256, fragmentTreePresent: true,
      basePaths: [
        { id: 7, path: pathToFileURL(first).href, isDatasetRoot: true },
        { id: 8, path: second, isDatasetRoot: true },
      ],
      fragmentTree: {
        root: { kind: 'inline', value: { children: [node], buffer: [], nextActionSequence: 1n } },
        mutationsSinceRoot: [], nextActionSequence: 1n,
      },
    };
    const opened = [];
    const adapter = {
      open: storage.open.bind(storage),
      async openBasePath(basePath, path) {
        opened.push([basePath, path]);
        return storage.openBasePath(basePath, path);
      },
    };
    assert.deepEqual((await readLanceFragmentTreeFragments(adapter, manifest)).map((fragment) => fragment.id),
      fragments.map((fragment) => fragment.id));
    assert.deepEqual(opened, [
      [pathToFileURL(first).href, nodePath], [pathToFileURL(first).href, children[0].path], [second, children[1].path],
    ]);
    await assert.rejects(() => readLanceFragmentTreeFragments(new NodeLanceStorage(root), manifest),
      { lanceCode: 'UNSUPPORTED_FEATURE' });
    await assert.rejects(() => readLanceFragmentTreeFragments({ open: storage.open.bind(storage) }, manifest),
      { lanceCode: 'UNSUPPORTED_FEATURE' });
    for (const basePaths of [[], [{ id: 7, path: first, isDatasetRoot: false }]]) {
      await assert.rejects(() => readLanceFragmentTreeFragments(adapter, { ...manifest, basePaths }),
        { lanceCode: 'CORRUPT_FILE' });
    }
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});
