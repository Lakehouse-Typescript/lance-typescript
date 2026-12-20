import assert from 'node:assert/strict';
import { cp, mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { LanceDataset } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';
import { concatBytes, encodeProtoBytes, encodeProtoUint } from '../dist/protobuf/writer.js';
import { writeLanceRoaringDeletionVector } from '../dist/table/deletion-vector.js';
import { encodeLanceManifestDataFile, writeLanceManifestFile } from '../dist/table/manifest-writer.js';
import { formatLanceManifestPath } from '../dist/table/version-path.js';

function plain(value) {
  if (value === null || typeof value !== 'object') return value;
  if (typeof value.toJSON === 'function') return plain(value.toJSON());
  if (Array.isArray(value) || ArrayBuffer.isView(value) || typeof value[Symbol.iterator] === 'function') {
    return Array.from(value, plain);
  }
  return Object.fromEntries(Object.entries(value).map(([key, item]) => [key, plain(item)]));
}

async function scan(dataset) {
  const rows = [];
  for await (const batch of dataset.scanBatches([0, 2], { batchSize: 2 })) {
    rows.push(...Array.from(batch, plain));
  }
  return rows;
}

test('reads legacy List overlays in scans and selections', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-legacy-overlay-'));
  try {
    const root = join(directory, 'table');
    const fixture = fileURLToPath(new URL('./fixtures/upstream-datasets/datasets/v2.0-fixed-lists/', import.meta.url));
    await cp(fixture, root, { recursive: true });
    const opened = [];
    class TrackingStorage extends NodeLanceStorage {
      open(path) { opened.push(path); return super.open(path); }
    }
    const storage = new TrackingStorage(root);
    const base = await LanceDataset.open(storage);
    const expected = await scan(base);
    const file = base.manifest.fragments[0].files[0];
    const path = 'legacy-overlay.lance';
    assert.equal(await storage.writeIfAbsent(`data/${path}`, await readFile(join(root, 'data', file.path))), true);
    const overlay = concatBytes([
      encodeProtoBytes(1, encodeLanceManifestDataFile({ ...file, path })),
      encodeProtoBytes(2, writeLanceRoaringDeletionVector(expected.map((_, index) => BigInt(index)))),
      encodeProtoUint(3, 1n),
    ]);
    const version = base.version + 1n;
    const manifest = { ...base.manifest, version, readerFeatureFlags: base.manifest.readerFeatureFlags | 64n,
      writerFeatureFlags: base.manifest.writerFeatureFlags | 64n,
      fragments: [{ ...base.manifest.fragments[0], overlays: [overlay] }] };
    assert.equal(await storage.writeIfAbsent(formatLanceManifestPath(version), writeLanceManifestFile(manifest)), true);
    const dataset = await LanceDataset.open(storage, { enableUnstableDataOverlayFiles: true });
    opened.length = 0;
    assert.deepEqual(await scan(dataset), expected);
    assert.ok(opened.includes(`data/${path}`));
    const indices = [4, 1, 0, 1];
    const selected = await dataset.take(indices.map(BigInt), [0, 2]);
    assert.deepEqual(Array.from(selected, plain), indices.map((index) => expected[index]));
  } finally { await rm(directory, { recursive: true, force: true }); }
});
