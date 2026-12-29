import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { fixedSizeList, tableFromArrays, vectorFromArray } from 'arrow-typescript';
import {
  appendLanceDataset, compactLanceDataset, createLanceDataset, createLanceIvfFlatIndex,
  deleteLanceRows, LanceDataset, updateLanceRows,
} from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';
import { writePrimitiveLanceFile } from '../dist/file/primitive-writer.js';
import { LanceFileReader } from '../dist/file/reader.js';
import { asRandomAccessFile } from '../dist/io/random-access-file.js';
import { writeLanceManifestFile } from '../dist/table/manifest-writer.js';
import { formatLanceManifestPath } from '../dist/table/version-path.js';

const type = fixedSizeList('float32', 2);
const table = (values) => tableFromArrays({
  id: vectorFromArray(values, 'int32'),
  vector: vectorFromArray(values.map((id) => id === null ? null : [id, 1]), type),
});

async function storageFor(t) {
  const directory = await mkdtemp(join(tmpdir(), 'lance-vector-row-ids-'));
  t.after(() => rm(directory, { recursive: true, force: true }));
  return new NodeLanceStorage(directory);
}

async function auxiliary(dataset, read) {
  const uuid = Buffer.from(dataset.indices[0].uuid).toString('hex')
    .replace(/^(........)(....)(....)(....)(............)$/u, '$1-$2-$3-$4-$5');
  const file = await dataset.storage.open(`_indices/${uuid}/auxiliary.idx`);
  try {
    return await read(await LanceFileReader.open(file));
  } finally {
    await file.close();
  }
}

async function storedIds(dataset) {
  return auxiliary(dataset, async (reader) => {
    assert.equal(reader.schema.fields[0].name, '_rowid');
    return Array.fromAsync(reader.streamPrimitiveColumn(0, 'uint64'));
  });
}

async function nearest(dataset, value, options = {}) {
  const rows = await dataset.searchVector(1, [value, 1], { k: 2, fieldIds: [0, -3], ...options });
  return Array.from(rows, (row) => [row.id, row._rowid, row._distance]);
}

test('resolves native IVF row IDs before filtering and retains physical address indexes', async (t) => {
  const storage = await storageFor(t);
  await createLanceDataset(storage, table([0, 1, 2, 3]), { enableStableRowIds: true });
  await appendLanceDataset(storage, table([4, 5, 6, 7]));
  const base = await createLanceIvfFlatIndex(storage, 1, { numPartitions: 1, metric: 'dot' });
  const deleted = await deleteLanceRows(storage, [{ fragmentId: 1n, rowOffsets: [1] }]);
  const ids = Array.from({ length: 8 }, (_, i) => BigInt(i));
  const addresses = ids.map((id) => id < 4n ? id : (1n << 32n) + id - 4n);
  for (const [name, version, values] of [['_rowid', 1, ids], ['_rowaddr', 3, addresses], ['_rowid', 3, addresses]]) {
    const bytes = await auxiliary(base, async (reader) => writePrimitiveLanceFile({
      schema: { ...reader.schema, fields: [
        { ...reader.schema.fields[0], name, metadata: new Map() }, reader.schema.fields[1],
      ] },
      version: { major: 2, minor: 2 },
      globalBuffers: [await reader.readGlobalBuffer(1)],
      columns: [{ fieldId: 0, values }, { fieldId: 1, values: ids.map((id) => [Number(id), 1]) }],
    }));
    const view = LanceDataset.createWriterView(deleted, deleted.manifest);
    view.indices = [{ ...deleted.indices[0], indexVersion: version }];
    view.storage = { open: async (path) => path.endsWith('/auxiliary.idx') ? asRandomAccessFile(bytes) : storage.open(path) };
    if (version === 1 || name === '_rowaddr') {
      view.scanVectorFragment = () => assert.fail('A compatible index should answer both queries');
    }
    assert.deepEqual(await nearest(view, 6), [[7, 7n, -42], [6, 6n, -36]]);
    const predicate = { fieldId: 0, operator: 'gte', value: 4 };
    assert.deepEqual(await nearest(view, -1, { predicate }), [[4, 4n, 4], [6, 6n, 6]]);
  }
});

test('indexes live stable IDs across deletes, updates, appends and compaction', async (t) => {
  const storage = await storageFor(t);
  await createLanceDataset(storage, table([0, null, 2, 3]), { enableStableRowIds: true });
  await appendLanceDataset(storage, table([4, 5, 6, 7]));
  await deleteLanceRows(storage, [{ fragmentId: 0n, rowOffsets: [2] }]);
  const indexed = await createLanceIvfFlatIndex(storage, 1, { numPartitions: 1 });
  assert.deepEqual(await storedIds(indexed), [0n, 3n, 4n, 5n, 6n, 7n]);
  await updateLanceRows(storage, [{ fragmentId: 1n, rowOffsets: [2, 0], rows: table([60, 40]) }]);
  const appended = await appendLanceDataset(storage, table([50]));
  assert.deepEqual(await nearest(appended, 6), [[5, 5n, 1], [7, 7n, 1]]);
  assert.deepEqual(await nearest(appended, 60), [[60, 6n, 0], [50, 8n, 100]]);
  const rebuilt = await createLanceIvfFlatIndex(storage, 1, { numPartitions: 1 });
  const compacted = await compactLanceDataset(storage, { targetRowsPerFragment: 3 });
  for (const dataset of [rebuilt, compacted]) {
    assert.deepEqual(await storedIds(dataset), [0n, 3n, 4n, 5n, 6n, 7n, 8n]);
    dataset.scanVectorFragment = () => assert.fail('Rebuilt indexes should cover every live row');
    const hits = await dataset.searchVectorBatch(1, [[60, 1], [40, 1]], { k: 1, fieldIds: [0, -3] });
    assert.deepEqual(Array.from(hits, (row) => [row.id, row._rowid]), [[60, 6n], [40, 4n]]);
  }
  const historical = await LanceDataset.open(storage, { version: indexed.version });
  assert.deepEqual(await nearest(historical, 6), [[6, 6n, 0], [5, 5n, 1]]);
});

test('indexes spilled row IDs with deleted offsets and null vectors', async (t) => {
  const storage = await storageFor(t);
  const base = await createLanceDataset(storage, table([0, 1, null, 3]), { enableStableRowIds: true });
  const field = { id: -3, parentId: -1, name: '_rowid', kind: 'leaf', logicalType: 'uint64',
    nullable: false, metadata: new Map() };
  const file = writePrimitiveLanceFile({
    version: { major: 2, minor: 2 }, schema: { fields: [field], metadata: new Map() },
    columns: [{ fieldId: -3, values: [3n, 1n, 0n, 2n] }],
  });
  const fragment = base.manifest.fragments[0];
  const dataFile = { ...fragment.files[0], path: 'ids.lance', fieldIds: [-3], columnIndices: [0],
    fileSizeBytes: BigInt(file.length) };
  await storage.writeIfAbsent('data/ids.lance', file);
  const manifest = { ...base.manifest, version: 2n,
    readerFeatureFlags: base.manifest.readerFeatureFlags | (1n << 11n),
    writerFeatureFlags: base.manifest.writerFeatureFlags | (1n << 11n),
    fragments: [{ ...fragment, files: [...fragment.files, dataFile], rowIdSequence: { kind: 'column' } }],
  };
  await storage.writeIfAbsent(formatLanceManifestPath(2n), writeLanceManifestFile(manifest));
  await deleteLanceRows(storage, [{ fragmentId: 0n, rowOffsets: [1] }]);
  const indexed = await createLanceIvfFlatIndex(storage, 1, { numPartitions: 1 });
  assert.deepEqual(await storedIds(indexed), [2n, 3n]);
  indexed.scanVectorFragment = () => assert.fail('Spilled IDs should support indexed search');
  assert.deepEqual(await nearest(indexed, 3), [[3, 2n, 0], [0, 3n, 9]]);
});
