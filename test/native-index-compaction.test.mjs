import assert from 'node:assert/strict';
import { cp, mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { test } from 'node:test';
import { Int32, tableFromArrays, vectorFromArray } from 'apache-arrow';
import {
  appendLanceDataset, compactLanceDataset, createLanceBTreeIndex, createLanceDataset,
} from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';
import { readProtoFields } from '../dist/protobuf/wire.js';
import { concatBytes, encodeProtoBytes, encodeProtoUint } from '../dist/protobuf/writer.js';
import { writeLanceManifestFile } from '../dist/table/manifest-writer.js';
import { formatLanceManifestPath } from '../dist/table/version-path.js';

test('compacts PyLance scalar, text and vector indexes with their coverage', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-native-compaction-'));
  try {
    const fixture = fileURLToPath(new URL('./fixtures/pylance-15-index-compaction/', import.meta.url));
    const path = join(directory, 'table');
    await cp(fixture, path, { recursive: true });
    const storage = new NodeLanceStorage(path);
    const dataset = await compactLanceDataset(storage, { targetRowsPerFragment: 1024 });
    assert.equal(await dataset.countRows(), 1024n);
    assert.equal(dataset.numFragments, 1);
    assert.deepEqual(dataset.indices.map((index) => [index.name, index.indexVersion]), [
      ['id_BTREE', 1], ['category_BITMAP', 1], ['body_INVERTED', 0], ['vector_pq', 3],
    ]);
    const ids = [];
    for await (const batch of dataset.scanBatches([0], { predicate: { fieldId: 1, operator: 'eq', value: 2 } })) {
      ids.push(...batch.getChildAt(0));
    }
    assert.deepEqual(ids, Array.from({ length: 256 }, (_, index) => index * 4 + 2));
    const text = await dataset.searchFts(2, { match: { terms: 'apple' } }, { k: 3, fieldIds: [0] });
    assert.equal(text.numRows, 3);
    assert.ok(Array.from(text.getChild('id')).every((id) => id % 2 === 1));
    const vectors = dataset.scanFixedSizeListColumn(3, {})[Symbol.asyncIterator]();
    const first = await vectors.next();
    await vectors.return?.();
    const nearest = await dataset.searchVector(3, first.value, { k: 2, nprobes: 2, fieldIds: [0] });
    assert.equal(nearest.getChild('id').get(0), 0);
  } finally { await rm(directory, { recursive: true, force: true }); }
});

test('requires an explicit choice before dropping an unsupported index', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-index-coverage-'));
  try {
    const storage = new NodeLanceStorage(directory);
    const table = (values) => tableFromArrays({ id: vectorFromArray(values, new Int32()) });
    await createLanceDataset(storage, table([1, 2]));
    await appendLanceDataset(storage, table([3, 4]));
    const indexed = await createLanceBTreeIndex(storage, 0, { name: 'id_index' });
    const bytes = await readFile(join(directory, indexed.manifestPath));
    const start = Number(indexed.manifest.indexSectionPosition);
    const length = bytes.readUInt32LE(start);
    const section = bytes.subarray(start + 4, start + 4 + length);
    const changed = concatBytes(readProtoFields(section).map((entry) => {
      if (entry.number !== 1) return entry.encoded;
      const metadata = concatBytes(readProtoFields(entry.bytes).map((field) =>
        field.number === 7 ? encodeProtoUint(7, 99n) : field.encoded));
      return encodeProtoBytes(1, metadata);
    }));
    const prefix = new Uint8Array(4);
    new DataView(prefix.buffer).setUint32(0, changed.length, true);
    const version = indexed.version + 1n;
    const manifest = { ...indexed.manifest, version };
    assert.equal(await storage.writeIfAbsent(formatLanceManifestPath(version),
      writeLanceManifestFile(manifest, { indexSection: concatBytes([prefix, changed]) })), true);
    await assert.rejects(() => compactLanceDataset(storage), {
      lanceCode: 'UNSUPPORTED_FEATURE', message: /allowIndexCoverageLoss/u,
    });
    const compacted = await compactLanceDataset(storage, { allowIndexCoverageLoss: true });
    assert.equal(await compacted.countRows(), 4n);
    await assert.rejects(() => compactLanceDataset(storage, { allowIndexCoverageLoss: 'yes' }), {
      lanceCode: 'INVALID_ARGUMENT',
    });
  } finally { await rm(directory, { recursive: true, force: true }); }
});
