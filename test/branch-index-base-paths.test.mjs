import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';
import { test } from 'node:test';
import { Int32, Utf8, tableFromArrays, vectorFromArray } from 'apache-arrow';
import {
  createLanceBitmapIndex, createLanceBloomFilterIndex, createLanceBranch, createLanceBTreeIndex,
  createLanceDataset, createLanceZoneMapIndex, LanceDataset,
} from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';
import { buildLanceBitmapIndexSegment } from '../dist/table/bitmap-index.js';
import { buildLanceBloomFilterIndexSegment, readLanceBloomFilterParameters } from '../dist/table/bloomfilter-index.js';
import { buildLanceBTreeIndexSegment } from '../dist/table/btree-index.js';

test('builds scalar indexes from shared branch data and reads shared Bloom parameters', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-index-bases-'));
  try {
    const root = join(directory, 'table');
    const storage = new NodeLanceStorage(root);
    await createLanceDataset(storage, tableFromArrays({
      id: vectorFromArray([1, 2, 3], new Int32()), label: vectorFromArray(['one', null, 'three'], new Utf8()),
    }));
    const options = { numberOfItems: 4, probability: 0.01 };
    await createLanceBloomFilterIndex(storage, 0, options);
    const branch = await createLanceBranch(storage, 'feature');
    const sharedIndex = branch.indices[0];
    assert.notEqual(sharedIndex.baseId, undefined);
    assert.deepEqual(await readLanceBloomFilterParameters(branch, sharedIndex), options);
    const indexRoot = pathToFileURL(join(root, '_indices')).href;
    const fileBase = LanceDataset.createWriterView(branch, { ...branch.manifest,
      basePaths: [...branch.manifest.basePaths, { id: 99, path: indexRoot, isDatasetRoot: false }],
    });
    assert.deepEqual(await readLanceBloomFilterParameters(fileBase, { ...sharedIndex, baseId: 99 }), options);
    await assert.rejects(() => readLanceBloomFilterParameters(fileBase, { ...sharedIndex, baseId: 100 }),
      { lanceCode: 'UNSUPPORTED_FEATURE' });

    for (const [createIndex, indexOptions] of [
      [createLanceBTreeIndex, {}], [createLanceBitmapIndex, {}],
      [createLanceBloomFilterIndex, { ...options, name: 'branch_bloom' }],
      [createLanceZoneMapIndex, { rowsPerZone: 2 }],
    ]) {
      const indexed = await createIndex(storage, 0, { ...indexOptions, branch: 'feature' });
      const ids = [];
      for await (const batch of indexed.scanBatches([0], { predicate: { fieldId: 0, operator: 'gte', value: 2 } })) {
        ids.push(...batch.getChildAt(0));
      }
      assert.deepEqual(ids, [2, 3]);
    }

    const field = branch.schema.find((item) => item.id === 0);
    const uuid = { text: '00000000-0000-0000-0000-000000000000', bytes: new Uint8Array(16) };
    const noBaseStorage = { open: storage.open.bind(storage) };
    const missingBase = LanceDataset.createWriterView(branch, { ...branch.manifest, basePaths: [] });
    for (const [build, parameters] of [
      [buildLanceBTreeIndexSegment, {}], [buildLanceBitmapIndexSegment, {}],
      [buildLanceBloomFilterIndexSegment, options],
    ]) {
      const input = { uuid, name: 'index', ...parameters };
      await assert.rejects(() => build(noBaseStorage, missingBase, field, input, {}), { lanceCode: 'CORRUPT_FILE' });
      await assert.rejects(() => build(noBaseStorage, branch, field, input, {}), { lanceCode: 'UNSUPPORTED_FEATURE' });
    }
  } finally { await rm(directory, { recursive: true, force: true }); }
});
