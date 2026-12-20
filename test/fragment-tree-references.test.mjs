import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Int32, tableFromArrays, vectorFromArray } from 'apache-arrow';
import { createLanceDataset } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';
import { readLanceFragmentTreeFragments } from '../dist/table/fragment-tree-reader.js';
import { writeLanceFragmentTreeSnapshot } from '../dist/table/fragment-tree-writer.js';

test('validates fragment-tree child references and routing', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-tree-references-'));
  try {
    const storage = new NodeLanceStorage(join(directory, 'table'));
    const base = await createLanceDataset(storage, tableFromArrays({ value: vectorFromArray([1, 2], new Int32()) }));
    const snapshot = writeLanceFragmentTreeSnapshot(base.manifest.fragments, '_bt/leaf/references.lance', { major: 2, minor: 2 });
    for (const object of snapshot.objects) await storage.writeIfAbsent(object.path, object.contents);
    const root = snapshot.tree.root.value;
    const child = root.children[0];
    const manifest = { ...base.manifest, fragments: [], fragmentTreePresent: true, fragmentTree: snapshot.tree };
    const read = (children, changes = {}) => readLanceFragmentTreeFragments(storage, {
      ...manifest, ...changes, fragmentTree: { ...snapshot.tree, root: { kind: 'inline', value: { ...root, children } } },
    });
    assert.equal((await read([child])).length, 1);
    const cases = [
      [[{ ...child, minKey: 1n }], /inherited range bound/],
      [[child, { ...child, minKey: 1n, height: 1 }], /different heights/],
      [[{ ...child, numKeys: 0n }], /invalid range or summary/],
      [[{ ...child, objectSize: 0n }], /invalid range or summary/],
      [[{ ...child, visibleRows: child.totalRows + 1n }], /invalid range or summary/],
      [[{ ...child, height: 33 }], /invalid range or summary/],
      [[{ ...child, numChildren: 1 }], /leaf reference has child nodes/],
      [[{ ...child, height: 1, path: '_bt/node/a.node', numChildren: 1 }], /interior reference has an invalid shape/],
      [[{ ...child, height: 1, path: '_bt/node/a.node', numChildren: 2, materializedThroughActionSequence: 1n }], /interior reference has an invalid shape/],
      [[{ ...child, path: '_bt/leaf/../bad.lance' }], /path is not normalized/],
      [[{ ...child, baseId: 42 }], /invalid dataset base path/],
      [[child, { ...child, minKey: 1n }], /same object/],
      [[{ ...child, materializedThroughActionSequence: root.nextActionSequence }], /watermark/],
      [[{ ...child, objectSize: child.objectSize + 1n }], /object size/],
      [[{ ...child, numKeys: child.numKeys + 1n }], /leaf row count/],
      [[{ ...child, totalRows: child.totalRows + 1n }], /summary does not match/],
    ];
    for (const [children, message] of cases) {
      await assert.rejects(() => read(children), { lanceCode: 'CORRUPT_FILE', message });
    }
    await assert.rejects(() => read([child], { maxFragmentId: undefined }),
      { lanceCode: 'CORRUPT_FILE', message: /outside its declared range/ });
    await assert.rejects(() => readLanceFragmentTreeFragments(storage, { ...manifest, fragmentTreePresent: false }),
      { lanceCode: 'CORRUPT_FILE', message: /no tree metadata/ });
    await assert.rejects(() => readLanceFragmentTreeFragments(storage, {
      ...manifest, fragmentTree: { ...snapshot.tree, nextActionSequence: 0n },
    }), { lanceCode: 'CORRUPT_FILE', message: /precedes its root/ });
  } finally { await rm(directory, { recursive: true, force: true }); }
});

test('validates fragment-tree mutations and data-file mappings', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-tree-mappings-'));
  try {
    const storage = new NodeLanceStorage(join(directory, 'table'));
    const base = await createLanceDataset(storage, tableFromArrays({ value: vectorFromArray([1, 2], new Int32()) }));
    const fragment = base.manifest.fragments[0];
    const snapshot = writeLanceFragmentTreeSnapshot([fragment], '_bt/leaf/mappings.lance', { major: 2, minor: 2 });
    for (const object of snapshot.objects) await storage.writeIfAbsent(object.path, object.contents);
    const manifest = { ...base.manifest, fragments: [], fragmentTreePresent: true };
    const mutation = (action, actionSequence = 1n) => ({ actionSequence, action, fragmentCountDelta: 0n,
      totalRowsDelta: 0n, visibleRowsDelta: 0n });
    const read = (mutations) => readLanceFragmentTreeFragments(storage, {
      ...manifest, fragmentTree: { ...snapshot.tree, mutationsSinceRoot: mutations, nextActionSequence: 3n },
    });
    const file = fragment.files[0];
    const badFiles = [
      [{ path: '../bad' }, /path is not normalized/],
      [{ fileMajorVersion: -1 }, /version is outside/],
      [{ baseId: 99 }, /unknown base path/],
      [{ fieldIds: [0, 0], columnIndices: [0, 1] }, /duplicate field mappings/],
      [{ fileMajorVersion: 0, fileMinorVersion: 2, fieldIds: [0], columnIndices: [0] }, /v1 data-file mapping/],
      [{ fileMajorVersion: 0, fileMinorVersion: 2, fieldIds: [2, 1], columnIndices: [] }, /v1 data-file mapping/],
      [{ fieldIds: [0, 1], columnIndices: [0] }, /different lengths/],
      [{ fieldIds: [0, 1], columnIndices: [0, 0] }, /column mapping is invalid/],
      [{ columnIndices: [-2] }, /column mapping is invalid/],
    ];
    for (const [changes, message] of badFiles) {
      await assert.rejects(() => read([mutation({ kind: 'add_data_file', fragmentId: 0n, file: { ...file, ...changes } })]),
        { lanceCode: 'CORRUPT_FILE', message });
    }
    const cases = [
      [[mutation({ kind: 'remove_fragment', fragmentId: -1n })], /outside uint32/],
      [[mutation({ kind: 'remove_fragment', fragmentId: 1n })], /exceeds max_fragment_id/],
      [[mutation({ kind: 'remove_fragment', fragmentId: 0n }, 0n)], /sequence is outside/],
      [[mutation({ kind: 'remove_fragment', fragmentId: 0n }, 3n)], /sequence is outside/],
      [[mutation({ kind: 'clear_deletion_file', fragmentId: 0n }), mutation({ kind: 'clear_deletion_file', fragmentId: 0n })], /sequence is duplicated/],
      [[mutation({ kind: 'replace_data_file', fragmentId: 0n, expectedPath: 'missing', path: 'new', fileSizeBytes: 1n })], /replacement path does not exist/],
      [[mutation({ kind: 'add_deletion_file', fragmentId: 0n, deletionFile: { fileType: 0, readVersion: 1n, id: 0n } })], /deleted-row count/],
      [[mutation({ kind: 'add_deletion_file', fragmentId: 0n, deletionFile: { fileType: 0, readVersion: 1n, id: 0n, numDeletedRows: 3n } })], /exceeds its physical row count/],
    ];
    for (const [mutations, message] of cases) {
      await assert.rejects(() => read(mutations), { lanceCode: 'CORRUPT_FILE', message });
    }
  } finally { await rm(directory, { recursive: true, force: true }); }
});
