import assert from 'node:assert/strict';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Field, FixedSizeList, Float32, Int32, Schema, Table, vectorFromArray } from 'apache-arrow';
import {
  appendLanceDataset, createLanceDataset, createLanceIvfFlatIndex, deleteLanceRows, LanceDataset,
} from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';
import { concatBytes, encodeProtoBytes, encodeProtoUint } from '../dist/protobuf/writer.js';
import { writeLanceRoaringDeletionVector } from '../dist/table/deletion-vector.js';
import { encodeLanceManifestDataFile, writeLanceManifestFile } from '../dist/table/manifest-writer.js';
import { formatLanceManifestPath } from '../dist/table/version-path.js';

const vectorType = new FixedSizeList(2, new Field('item', new Float32(), true));
const schema = new Schema([new Field('id', new Int32(), false), new Field('vector', vectorType, true)]);

function table(ids, vectors) {
  return new Table(schema, {
    id: vectorFromArray(ids, schema.fields[0].type),
    vector: vectorFromArray(vectors, vectorType),
  });
}

test('searches indexed, overlaid, deleted, and appended vector rows together', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-vector-overlay-'));
  try {
    const root = join(directory, 'base');
    const storage = new NodeLanceStorage(root);
    const ids = Array.from({ length: 12 }, (_, index) => index);
    await createLanceDataset(storage, table(ids, ids.map((id) => [id * 10, 0])));
    const indexed = await createLanceIvfFlatIndex(storage, 1, { numPartitions: 1, maxIterations: 3 });
    await deleteLanceRows(storage, [{ fragmentId: 0n, rowOffsets: [1, 4] }]);
    const base = await appendLanceDataset(storage, table([12], [[3, 0]]));
    assert.equal(base.indices.length, 1);
    assert.equal(indexed.indices.length, 1);

    const sourceRoot = join(directory, 'source');
    const source = await createLanceDataset(new NodeLanceStorage(sourceRoot),
      table([0, 1, 5, 9], [[1000, 0], [0, 0], [-1000, 0], [2, 0]]));
    const file = source.manifest.fragments[0].files[0];
    const vectorIndex = file.fieldIds.indexOf(1);
    assert.ok(vectorIndex >= 0);
    const path = 'vector-overlay.lance';
    assert.equal(await storage.writeIfAbsent(`data/${path}`, await readFile(join(sourceRoot, 'data', file.path))), true);
    const overlay = concatBytes([
      encodeProtoBytes(1, encodeLanceManifestDataFile({ ...file, path, fieldIds: [1], columnIndices: [file.columnIndices[vectorIndex]] })),
      encodeProtoBytes(2, writeLanceRoaringDeletionVector([0n, 1n, 5n, 9n])),
      encodeProtoUint(3, 1n),
    ]);
    const version = base.version + 1n;
    const manifest = { ...base.manifest, version,
      readerFeatureFlags: base.manifest.readerFeatureFlags | 64n,
      writerFeatureFlags: base.manifest.writerFeatureFlags | 64n,
      fragments: base.manifest.fragments.map((fragment) => fragment.id === 0n ? { ...fragment, overlays: [overlay] } : fragment),
    };
    const bytes = await readFile(join(root, base.manifestPath));
    const offset = Number(base.manifest.indexSectionPosition);
    const indexSection = bytes.subarray(offset, offset + 4 + bytes.readUInt32LE(offset));
    assert.equal(await storage.writeIfAbsent(formatLanceManifestPath(version), writeLanceManifestFile(manifest, { indexSection })), true);

    let indexReads = 0;
    const open = storage.open.bind(storage);
    storage.open = async (path, options) => {
      if (path.startsWith('_indices/')) indexReads += 1;
      return open(path, options);
    };
    const dataset = await LanceDataset.open(storage, { enableUnstableDataOverlayFiles: true });
    for (const [query, expected] of [[[0, 0], [9, 12, 2]], [[-1000, 0], [5, 9, 12]]]) {
      const result = await dataset.searchVector(1, query, { k: 3, nprobes: 1, fieldIds: [0] });
      assert.deepEqual(Array.from(result.getChild('id')), expected);
    }
    assert.ok(indexReads > 0);
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});
