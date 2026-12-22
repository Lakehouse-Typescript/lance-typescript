import assert from 'node:assert/strict';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { LanceDataset } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

function plain(value) {
  return value?.toJSON?.() ?? value;
}

for (const version of ['2.0', '2.1', '2.2', '2.3']) {
  test(`reads nullable packed schemas written by PyLance in ${version}`, async () => {
    const directory = fileURLToPath(new URL(
      `./fixtures/upstream-datasets/datasets/v${version}-packed-nullable-schema/`, import.meta.url));
    const dataset = await LanceDataset.open(new NodeLanceStorage(directory), { enableUnstableFileVersion23: true });
    const expected = version === '2.0'
      ? [{ a: 1, b: 2.5 }, { a: 2, b: 4.5 }]
      : [{ a: 1, b: 2.5 }, null, { a: 3, b: 4.5 }];
    assert.ok(dataset.schema.every((field) => field.nullable));
    for (const field of dataset.schema) {
      const values = field.id === 0 ? expected : expected.map((row) => row?.[field.name] ?? null);
      const scanned = [];
      for await (const batch of dataset.scanBatches([field.id], { batchSize: 2 })) {
        scanned.push(...Array.from(batch.getChildAt(0), plain));
      }
      assert.deepEqual(scanned, values);
      const selected = await dataset.take([1n, 0n, 1n], [field.id]);
      assert.deepEqual(Array.from(selected.getChildAt(0), plain), [values[1], values[0], values[1]]);
    }
  });
}
