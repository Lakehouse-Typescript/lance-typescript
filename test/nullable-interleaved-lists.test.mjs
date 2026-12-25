import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import * as arrow from 'arrow-typescript';
import { createLanceDataset, LanceDataset } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

function plain(value) {
  if (value === null || typeof value !== 'object') return value;
  if (Array.isArray(value) || typeof value[Symbol.iterator] === 'function') return Array.from(value, plain);
  return Object.fromEntries(Object.entries(value).map(([key, item]) => [key, plain(item)]));
}

for (const minor of [2, 3]) {
  test(`preserves null Structs above required Lists in Lance 2.${minor}`, async () => {
    const directory = await mkdtemp(join(tmpdir(), 'lance-masked-interleaved-'));
    try {
      const nested = arrow.struct([
        arrow.field('tags', arrow.largeList('utf8', true), false),
      ]);
      const item = arrow.struct([
        arrow.field('numbers', arrow.list('int32', true), false),
        arrow.field('nested', nested, true),
      ]);
      const type = arrow.list(item, true);
      const values = [
        [null, { numbers: [1, null, 2], nested: { tags: ['a', null] } },
          { numbers: [], nested: null }, null],
        null, [], [{ numbers: [3], nested: { tags: [] } }, null],
      ];
      const input = arrow.tableFromArrays({
        root: arrow.vectorFromArray(values, type),
      }, arrow.schema([arrow.field('root', type, true)]));
      const storage = new NodeLanceStorage(directory);
      await createLanceDataset(storage, input, { fileVersion: { major: 2, minor } });
      const dataset = await LanceDataset.open(storage, { enableUnstableFileVersion23: minor === 3 });
      const scanned = [];
      for await (const batch of dataset.scanBatches([0], { batchSize: 2 })) {
        scanned.push(...Array.from(batch.getChildAt(0), plain));
      }
      assert.deepEqual(scanned, values);
      const indices = [3, 0, 1, 2, 0];
      const selected = await dataset.take(indices, [0]);
      assert.deepEqual(Array.from(selected.getChildAt(0), plain), indices.map((index) => values[index]));
    } finally { await rm(directory, { recursive: true, force: true }); }
  });
}
