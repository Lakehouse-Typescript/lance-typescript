import assert from 'node:assert/strict';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { LanceDataset } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

test('reads nullable dictionary strings from pylance 2.0', async () => {
  const directory = fileURLToPath(new URL('./fixtures/pylance-2.0-dictionary/', import.meta.url));
  const dataset = await LanceDataset.open(new NodeLanceStorage(directory));
  let index = 0;
  for await (const batch of dataset.scanBatches([0, 1], { batchSize: 73 })) {
    const strings = batch.getChildAt(0);
    const structs = batch.getChildAt(1);
    for (let row = 0; row < batch.numRows; row += 1, index += 1) {
      assert.equal(strings.get(row), index % 11 === 0 ? null : `b${index % 3}`);
      assert.equal(structs.get(row).toJSON().c, index % 7 === 0 ? null : `b${(index + 1) % 3}`);
    }
  }
  assert.equal(index, 1024);
});
