import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Field, FixedSizeList, Uint8, vectorFromArray, tableFromArrays } from 'apache-arrow';
import { createLanceDataset } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

test('round-trips fixed-size byte lists with nullable items and rows', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-byte-list-'));
  try {
    const type = new FixedSizeList(4, new Field('item', new Uint8(), true));
    const expected = Array.from({ length: 1025 }, (_, row) => row % 7 === 0
      ? null : [row % 256, null, 255, 0]);
    const table = tableFromArrays({ codes: vectorFromArray(expected, type) });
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
