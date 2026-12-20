import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Int32, tableFromArrays, vectorFromArray } from 'apache-arrow';
import { appendLanceDataset, createLanceDataset, deleteLanceRows, LanceDataset } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

test('scans an empty Struct in a schema view across fragments and deletions', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-empty-struct-'));
  try {
    const storage = new NodeLanceStorage(directory);
    const table = (ids) => tableFromArrays({ id: vectorFromArray(ids, new Int32()) });
    await createLanceDataset(storage, table([1, 2, 3]));
    await appendLanceDataset(storage, table([4, 5]));
    const dataset = await deleteLanceRows(storage, [{ fragmentId: 0n, rowOffsets: [1] }]);
    const empty = { id: 1, parentId: -1, name: 'empty', kind: 'parent', logicalType: 'struct',
      nullable: false, metadata: new Map() };
    const view = LanceDataset.createWriterView(dataset, { ...dataset.manifest, fields: [...dataset.schema, empty] });
    const values = [];
    for await (const batch of view.scanBatches([empty.id], { batchSize: 2 })) {
      values.push(...Array.from(batch.getChildAt(0), (value) => value.toJSON()));
    }
    assert.deepEqual(values, [{}, {}, {}, {}]);
    const selected = await view.take([3n, 0n, 2n, 0n], [empty.id]);
    assert.deepEqual(Array.from(selected.getChildAt(0), (value) => value.toJSON()), values);
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});
