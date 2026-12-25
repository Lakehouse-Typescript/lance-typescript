import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import * as arrow from 'arrow-typescript';
import { createLanceDataset } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

test('round-trips fixed-size byte lists with nullable items and rows', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-byte-list-'));
  try {
    const type = arrow.fixedSizeList('uint8', 4, true);
    const expected = Array.from({ length: 1025 }, (_, row) => row % 7 === 0
      ? null : [row % 256, null, 255, 0]);
    const table = arrow.tableFromArrays({ codes: arrow.vectorFromArray(expected, type) });
    const dataset = await createLanceDataset(new NodeLanceStorage(directory), table);
    const actual = [];
    for await (const batch of dataset.scanBatches([0])) {
      for (const value of batch.getChildAt(0)) actual.push(value === null ? null : Array.from(value));
    }
    assert.deepEqual(actual, expected);
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});
