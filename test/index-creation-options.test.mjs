import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Int32, Utf8, tableFromArrays, vectorFromArray } from 'apache-arrow';
import {
  createLanceBitmapIndex, createLanceBloomFilterIndex, createLanceBTreeIndex, createLanceDataset,
  createLanceFtsIndex, createLanceZoneMapIndex, LanceDataset,
} from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

test('validates scalar and full-text index options before publishing', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-index-options-'));
  try {
    const storage = new NodeLanceStorage(directory);
    const initial = await createLanceDataset(storage, tableFromArrays({
      id: vectorFromArray([1, 2], new Int32()), text: vectorFromArray(['a', 'b'], new Utf8()),
    }));
    for (const [create, field, options, code] of [
      ...[{ rowsPerZone: 0 }, { rowsPerZone: 0x1_0000_0000 }, { maxCommitRetries: -1 },
        { useSeeds: 'yes' }, { storeNullBitmap: 1 }, { name: '' }]
        .map((options) => [createLanceZoneMapIndex, 0, options, 'INVALID_ARGUMENT']),
      ...[{ maxCommitRetries: -1 }, { withPosition: 'yes' }, { targetPartitionBytes: 0 },
        { tokenizer: { splitIdentifiers: true } }, { tokenizer: { minNgramLength: 2 } }, { name: '' }]
        .map((options) => [createLanceFtsIndex, 1, options, 'INVALID_ARGUMENT']),
      [createLanceFtsIndex, 0, {}, 'INVALID_ARGUMENT'],
      [createLanceFtsIndex, 99, {}, 'INVALID_ARGUMENT'],
      [createLanceZoneMapIndex, 99, {}, 'INVALID_ARGUMENT'],
      ...[createLanceBTreeIndex, createLanceBitmapIndex, createLanceBloomFilterIndex].flatMap((create) => [
        [create, 0, { maxCommitRetries: -1 }, 'INVALID_ARGUMENT'],
        [create, 0, { name: '' }, 'INVALID_ARGUMENT'],
        [create, 99, {}, 'INVALID_ARGUMENT'],
      ]),
      ...[{ numberOfItems: 0 }, { numberOfItems: 1.5 }, { probability: 0 },
        { probability: 1 }, { probability: NaN }]
        .map((options) => [createLanceBloomFilterIndex, 0, options, 'INVALID_ARGUMENT']),
    ]) {
      await assert.rejects(() => create(storage, field, options), { lanceCode: code }, JSON.stringify(options));
    }
    assert.equal((await LanceDataset.open(storage)).version, initial.version);
  } finally { await rm(directory, { recursive: true, force: true }); }
});
