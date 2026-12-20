import assert from 'node:assert/strict';
import { readFile, readdir } from 'node:fs/promises';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { zstdDecompressSync } from 'node:zlib';
import { tableFromIPC } from 'apache-arrow';
import { LanceDataset } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';
import { decodeLz4Block } from './helpers/lz4.mjs';

const fixtures = new URL('./fixtures/upstream-datasets/datasets/', import.meta.url);
const entries = await readdir(fixtures, { withFileTypes: true });
const directories = new Set(entries.filter((entry) => entry.isDirectory()).map((entry) => entry.name));
const names = entries.filter((entry) => entry.isFile() && entry.name.endsWith('.arrow') &&
  directories.has(entry.name.slice(0, -6))).map((entry) => entry.name.slice(0, -6)).sort();

function plain(value) {
  if (value === null || typeof value !== 'object') return value;
  if (typeof value.toJSON === 'function') return plain(value.toJSON());
  if (Array.isArray(value) || ArrayBuffer.isView(value) || typeof value[Symbol.iterator] === 'function') {
    return Array.from(value, plain);
  }
  return Object.fromEntries(Object.entries(value).map(([key, item]) => [key, plain(item)]));
}

function rows(batch, jsonText = false) {
  return Array.from({ length: batch.numRows }, (_, row) => Object.fromEntries(
    batch.schema.fields.map((field, column) => {
      const value = batch.getChildAt(column).get(row);
      return [field.name, jsonText && value !== null ? JSON.parse(value) : plain(value)];
    }),
  ));
}

for (const name of names) {
  test(`scans and projects upstream ${name} against its Arrow reference`, async () => {
    const reference = tableFromIPC(await readFile(new URL(`${name}.arrow`, fixtures)));
    const jsonText = name === 'v2.2-jsonb';
    const expected = rows(reference, jsonText);
    const dataset = await LanceDataset.open(new NodeLanceStorage(fileURLToPath(new URL(`${name}/`, fixtures))), {
      enableUnstableFileVersion23: true,
      compressionCodecs: { lz4: decodeLz4Block, zstd: (bytes) => zstdDecompressSync(bytes) },
    });
    const fields = dataset.schema.filter((field) => field.parentId === -1);
    const scanned = [];
    for await (const batch of dataset.scanBatches(fields.map((field) => field.id), { batchSize: 257 })) {
      scanned.push(...rows(batch, jsonText));
    }
    assert.deepEqual(scanned, expected);
    if (expected.length === 0) return;

    const indices = [expected.length - 1, 0, Math.floor(expected.length / 2), 0];
    for (const projection of [fields, fields.filter((_, index) => index % 2 === 0).reverse()]) {
      const selected = await dataset.take(indices.map(BigInt), projection.map((field) => field.id));
      const projected = indices.map((index) => Object.fromEntries(projection.map((field) =>
        [field.name, expected[index][field.name]])));
      assert.deepEqual(rows(selected, jsonText), projected);
    }
  });
}
