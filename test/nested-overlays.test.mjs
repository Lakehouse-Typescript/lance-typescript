import assert from 'node:assert/strict';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Field, Int32, List, Schema, Struct, Table, Utf8, vectorFromArray } from 'apache-arrow';
import { createLanceDataset, LanceDataset } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';
import { concatBytes, encodeProtoBytes, encodeProtoUint } from '../dist/protobuf/writer.js';
import { writeLanceRoaringDeletionVector } from '../dist/table/deletion-vector.js';
import { encodeLanceManifestDataFile, writeLanceManifestFile } from '../dist/table/manifest-writer.js';
import { formatLanceManifestPath } from '../dist/table/version-path.js';

const type = new Struct([
  new Field('name', new Utf8(), true),
  new Field('inner', new Struct([new Field('n', new Int32(), true)]), true),
  new Field('items', new List(new Field('item', new Int32(), true)), true),
]);
const schema = new Schema([new Field('value', type, true)]);
const table = (values) => new Table(schema, { value: vectorFromArray(values, type) });
function plain(value) {
  if (value === null || typeof value !== 'object') return value;
  if (typeof value.toJSON === 'function') return plain(value.toJSON());
  if (Array.isArray(value) || ArrayBuffer.isView(value) || typeof value[Symbol.iterator] === 'function') {
    return Array.from(value, plain);
  }
  return Object.fromEntries(Object.entries(value).map(([key, item]) => [key, plain(item)]));
}

test('applies atomic child overlays inside nullable Structs in scans and selections', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-nested-overlays-'));
  try {
    const storage = new NodeLanceStorage(join(directory, 'base'));
    const baseRows = [
      { name: 'a', inner: { n: 1 }, items: [1, null] }, null,
      { name: 'c', inner: null, items: [] }, { name: null, inner: { n: null }, items: null },
      { name: 'e', inner: { n: 5 }, items: [5] },
    ];
    const base = await createLanceDataset(storage, table(baseRows));
    const replacement = [{ name: 'new0', inner: { n: 10 }, items: null },
      { name: 'new2', inner: { n: 20 }, items: [2] }, { name: null, inner: { n: 50 }, items: [] }];
    const sourcePath = join(directory, 'source');
    const source = await createLanceDataset(new NodeLanceStorage(sourcePath), table(replacement));
    const dataFile = source.manifest.fragments[0].files[0];
    const atomicIds = new Set(source.schema.filter((field) => field.kind === 'leaf' &&
      (field.name === 'name' || field.name === 'n')).map((field) => field.id));
    const mapping = dataFile.fieldIds.map((id, index) => [id, dataFile.columnIndices[index]])
      .filter(([id]) => atomicIds.has(id));
    const overlayFile = { ...dataFile, fieldIds: mapping.map(([id]) => id), columnIndices: mapping.map(([, index]) => index) };
    const path = 'nested-overlay.lance';
    assert.equal(await storage.writeIfAbsent(`data/${path}`, await readFile(join(sourcePath, 'data', dataFile.path))), true);
    const overlay = concatBytes([
      encodeProtoBytes(1, encodeLanceManifestDataFile({ ...overlayFile, path })),
      encodeProtoBytes(2, writeLanceRoaringDeletionVector([0n, 2n, 4n])), encodeProtoUint(3, 1n),
    ]);
    const version = base.version + 1n;
    const manifest = { ...base.manifest, version, readerFeatureFlags: base.manifest.readerFeatureFlags | 64n,
      writerFeatureFlags: base.manifest.writerFeatureFlags | 64n,
      fragments: [{ ...base.manifest.fragments[0], overlays: [overlay] }] };
    assert.equal(await storage.writeIfAbsent(formatLanceManifestPath(version), writeLanceManifestFile(manifest)), true);
    const dataset = await LanceDataset.open(storage, { enableUnstableDataOverlayFiles: true });
    const expected = [{ ...baseRows[0], name: 'new0', inner: { n: 10 } }, baseRows[1],
      { ...baseRows[2], name: 'new2' }, baseRows[3], { ...baseRows[4], name: null, inner: { n: 50 } }];
    const scanned = [];
    for await (const batch of dataset.scanBatches([0], { batchSize: 2 })) scanned.push(...Array.from(batch.getChildAt(0), plain));
    assert.deepEqual(scanned, expected);
    const indices = [4, 2, 0, 3, 2];
    const selected = await dataset.take(indices.map(BigInt), [0]);
    assert.deepEqual(Array.from(selected.getChildAt(0), plain), indices.map((index) => expected[index]));
    for (const field of dataset.schema.filter((field) => field.kind === 'leaf' && field.name === 'n')) {
      const values = [];
      for await (const batch of dataset.scanBatches([field.id])) values.push(...batch.getChildAt(0));
      assert.deepEqual(values, expected.map((row) => row?.inner?.n ?? null));
      const taken = await dataset.take(indices.map(BigInt), [field.id]);
      assert.deepEqual(Array.from(taken.getChildAt(0)), indices.map((index) => expected[index]?.inner?.n ?? null));
    }
  } finally { await rm(directory, { recursive: true, force: true }); }
});
