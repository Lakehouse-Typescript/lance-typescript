import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Int32, tableFromArrays, vectorFromArray } from 'apache-arrow';
import {
  appendLanceDataset, compactLanceDataset, createLanceBTreeIndex, createLanceBitmapIndex,
  createLanceBloomFilterIndex, createLanceDataset, createLanceFtsIndex, createLanceZoneMapIndex,
  LanceDataset, migrateLanceStableRowIds, projectLanceSchema, updateLanceDatasetMetadata,
} from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';
import { writeLanceManifestFile } from '../dist/table/manifest-writer.js';
import { formatLanceManifestPath } from '../dist/table/version-path.js';

const table = (values) => tableFromArrays({ id: vectorFromArray(values, new Int32()) });
const exhausted = { lanceCode: 'UNSUPPORTED_FEATURE', message: /version space is exhausted/u };
const maxVersion = 0xffff_ffff_ffff_ffffn;

test('protects the final manifest versions across write operations', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-version-limit-'));
  try {
    const storage = new NodeLanceStorage(directory);
    await createLanceDataset(storage, table([1, 2]));
    const base = await appendLanceDataset(storage, table([3, 4]));
    const publish = async (version) => {
      assert.equal(await storage.writeIfAbsent(formatLanceManifestPath(version),
        writeLanceManifestFile({ ...base.manifest, version })), true);
      assert.equal((await LanceDataset.open(storage)).version, version);
    };
    await publish(maxVersion - 1n);
    await assert.rejects(() => compactLanceDataset(storage, { targetRowsPerFragment: 10 }), exhausted);
    await publish(maxVersion);
    const manifests = await storage.list('_versions');
    for (const operation of [
      ...[createLanceBTreeIndex, createLanceBitmapIndex, createLanceBloomFilterIndex,
        createLanceFtsIndex, createLanceZoneMapIndex].map((create) => () => create(storage, 0)),
      () => projectLanceSchema(storage, { renames: [{ fieldId: 0, name: 'renamed' }] }),
      () => updateLanceDatasetMetadata(storage, { tableMetadata: { updates: new Map([['owner', 'example']]) } }),
      () => migrateLanceStableRowIds(storage),
      () => appendLanceDataset(storage, table([5])),
      () => compactLanceDataset(storage, { targetRowsPerFragment: 10 }),
    ]) await assert.rejects(operation, exhausted);
    assert.deepEqual(await storage.list('_versions'), manifests);
    assert.equal((await LanceDataset.open(storage)).version, maxVersion);
  } finally { await rm(directory, { recursive: true, force: true }); }
});
