import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { tableFromIPC } from 'apache-arrow';
import { LanceDataset } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

function plain(value) {
  if (value === null || typeof value !== 'object') return value;
  if (typeof value.toJSON === 'function') return plain(value.toJSON());
  if (Array.isArray(value) || ArrayBuffer.isView(value) || typeof value[Symbol.iterator] === 'function') {
    return Array.from(value, plain);
  }
  return Object.fromEntries(Object.entries(value).map(([key, item]) => [key, plain(item)]));
}

for (const version of ['2.0', '2.1', '2.2']) {
  test(`reads upstream packed Structs with root-only mappings in Lance ${version}`, async () => {
    const name = `v${version}-packed`;
    const reference = tableFromIPC(await readFile(new URL(`./fixtures/upstream-datasets/datasets/${name}.arrow`, import.meta.url)));
    const path = fileURLToPath(new URL(`./fixtures/upstream-datasets/datasets/${name}/`, import.meta.url));
    const dataset = await LanceDataset.open(new NodeLanceStorage(path));
    const expected = Array.from(reference.getChildAt(0), plain);
    const actual = [];
    for await (const batch of dataset.scanBatches([0], { batchSize: 2 })) actual.push(...Array.from(batch.getChildAt(0), plain));
    assert.deepEqual(actual, expected);
    const indices = [2, 0, 2, 1].filter((index) => index < expected.length);
    const taken = await dataset.take(indices.map(BigInt), [0]);
    assert.deepEqual(Array.from(taken.getChildAt(0), plain), indices.map((index) => expected[index]));
    for (const field of dataset.schema.filter((field) => field.kind === 'leaf')) {
      const values = expected.map((row) => row?.[field.name] ?? null);
      const scanned = [];
      for await (const batch of dataset.scanBatches([field.id], { batchSize: 2 })) {
        scanned.push(...Array.from(batch.getChildAt(0), plain));
      }
      assert.deepEqual(scanned, values, field.name);
      const selected = await dataset.take(indices.map(BigInt), [field.id]);
      assert.deepEqual(Array.from(selected.getChildAt(0), plain), indices.map((index) => values[index]), field.name);
    }
  });
}
