import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Field, Int32, Schema, tableFromArrays, vectorFromArray } from 'apache-arrow';
import {
  addLanceColumns, appendLanceDataset, createLanceDataset, LanceDataset, migrateLanceStableRowIds,
  replaceLanceColumns,
} from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

const options = { enableUnstableFragmentTrees: true };
const column = (name, values) => tableFromArrays({ [name]: vectorFromArray(values, new Int32()) });

async function rows(dataset) {
  const ids = dataset.schema.filter((field) => field.parentId === -1).map((field) => field.id);
  const result = [];
  for await (const batch of dataset.scanBatches(ids)) {
    for (const row of batch) result.push(row.toJSON());
  }
  return result;
}

test('updates fragment-tree entries when columns and stable row IDs change', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-tree-columns-'));
  try {
    const storage = new NodeLanceStorage(directory);
    const initial = await createLanceDataset(storage, column('id', [1, 2]), options);
    await appendLanceDataset(storage, column('id', [3]), options);
    const added = await addLanceColumns(storage, new Schema([new Field('rank', new Int32(), true)]), {
      ...options, backfills: [{ fragmentId: 0n, rows: column('rank', [10, 20]) }],
    });
    assert.equal(added.manifest.fragmentTreePresent, true);
    assert.deepEqual(await rows(added), [{ id: 1, rank: 10 }, { id: 2, rank: 20 }, { id: 3, rank: null }]);

    const replaced = await replaceLanceColumns(storage, [{ fragmentId: 1n, rows: column('rank', [30]) }], options);
    assert.equal(replaced.manifest.fragmentTreePresent, true);
    assert.deepEqual(await rows(replaced), [{ id: 1, rank: 10 }, { id: 2, rank: 20 }, { id: 3, rank: 30 }]);

    const migrated = await migrateLanceStableRowIds(storage, options);
    assert.equal(migrated.manifest.fragmentTreePresent, true);
    assert.equal(migrated.manifest.readerFeatureFlags & 2n, 2n);
    assert.deepEqual(await rows(migrated), await rows(replaced));
    assert.deepEqual(await rows(await LanceDataset.open(storage, { ...options, version: initial.version })),
      [{ id: 1 }, { id: 2 }]);
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});
