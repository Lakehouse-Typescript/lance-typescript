import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { zstdDecompressSync } from 'node:zlib';
import { tableFromIPC } from 'apache-arrow';
import { LanceDataset } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';
import { decodeLz4Block } from './helpers/lz4.mjs';

function plain(value) {
  if (value === null || typeof value !== 'object') return value;
  if (typeof value.toJSON === 'function') return plain(value.toJSON());
  if (Array.isArray(value) || ArrayBuffer.isView(value) || typeof value[Symbol.iterator] === 'function') {
    return Array.from(value, plain);
  }
  return Object.fromEntries(Object.entries(value).map(([key, item]) => [key, plain(item)]));
}

test('reads upstream 2.3 chunked dictionaries, compressed levels, and tensors', async () => {
  const reference = tableFromIPC(await readFile(new URL('./fixtures/upstream-datasets/datasets/v2.3-planar.arrow', import.meta.url)));
  const root = fileURLToPath(new URL('./fixtures/upstream-datasets/datasets/v2.3-planar/', import.meta.url));
  const dataset = await LanceDataset.open(new NodeLanceStorage(root), {
    enableUnstableFileVersion23: true,
    compressionCodecs: { lz4: decodeLz4Block, zstd: (bytes) => zstdDecompressSync(bytes) },
  });
  for (const field of dataset.schema.filter((item) => item.parentId === -1)) {
    const expected = Array.from(reference.getChild(field.name), plain);
    const actual = [];
    for await (const batch of dataset.scanBatches([field.id], { batchSize: 257 })) {
      actual.push(...Array.from(batch.getChildAt(0), plain));
    }
    assert.deepEqual(actual, expected, field.name);
    const indices = [1152, 0, 17, 2, 17];
    const selected = await dataset.take(indices.map(BigInt), [field.id]);
    assert.deepEqual(Array.from(selected.getChildAt(0), plain), indices.map((index) => expected[index]), field.name);
  }
});
