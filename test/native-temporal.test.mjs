import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { zstdDecompressSync } from 'node:zlib';
import { tableFromIPC } from 'arrow-typescript';
import { LanceDataset } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';
import { decodeLz4Block } from './helpers/lz4.mjs';

function plain(value) {
  if (value === null || typeof value !== 'object') return value;
  if (value instanceof Date) return value.getTime();
  if (Array.isArray(value) || ArrayBuffer.isView(value) || typeof value[Symbol.iterator] === 'function') return Array.from(value, plain);
  return Object.fromEntries(Object.entries(value).map(([key, item]) => [key, plain(item)]));
}

for (const version of ['2.1', '2.2', '2.3']) {
  test(`reads upstream temporal, binary, and Null values in Lance ${version}`, async () => {
    const name = `v${version}-temporal`;
    const reference = tableFromIPC(await readFile(new URL(`./fixtures/upstream-datasets/datasets/${name}.arrow`, import.meta.url)));
    const path = fileURLToPath(new URL(`./fixtures/upstream-datasets/datasets/${name}/`, import.meta.url));
    const dataset = await LanceDataset.open(new NodeLanceStorage(path), {
      enableUnstableFileVersion23: version === '2.3',
      compressionCodecs: { lz4: decodeLz4Block, zstd: (data) => zstdDecompressSync(data) },
    });
    for (const field of dataset.schema.filter((item) => item.parentId === -1)) {
      const expected = Array.from(reference.getChild(field.name), plain);
      const scanned = [];
      for await (const batch of dataset.scanBatches([field.id], { batchSize: 71 })) {
        scanned.push(...Array.from(batch.getChildAt(0), plain));
      }
      assert.deepEqual(scanned, expected, field.name);
      const indices = [512, 0, 32, 511, 0];
      const taken = await dataset.take(indices.map(BigInt), [field.id]);
      assert.deepEqual(Array.from(taken.getChildAt(0), plain), indices.map((index) => expected[index]), field.name);
    }
  });
}
