import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import * as arrow from 'arrow-typescript';
import { zstdCompressSync, zstdDecompressSync } from 'node:zlib';
import { createLanceDataset, LanceDataset } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

function plain(value) {
  if (value === null || typeof value !== 'object') return value;
  if (Array.isArray(value) || ArrayBuffer.isView(value) || typeof value[Symbol.iterator] === 'function') {
    return Array.from(value, plain);
  }
  return Object.fromEntries(Object.entries(value).map(([key, item]) => [key, plain(item)]));
}

test('round-trips repeated tensor rows with axis delta and dictionary compression', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-axis-dictionary-'));
  try {
    for (const [caseIndex, [axis, nested, scalar]] of [
      ['auto:0', false, 'int32'], ['auto:1', false, 'int16'], [undefined, true, 'int32'],
    ].entries()) {
      const inner = arrow.fixedSizeList(scalar, 8, false);
      const tensor = arrow.fixedSizeList(inner, 3, false);
      const metadata = new Map([
        ...(axis === undefined ? [] : [['lance-encoding:axis-delta', axis]]),
        ['lance-encoding:compression', 'zstd'],
        ['lance-encoding:dict-size-ratio', '1'],
        ['lance-encoding:dict-values-compression', 'zstd'],
      ]);
      const tensorField = arrow.field('tensor', tensor, true, Object.fromEntries(metadata ?? []));
      const type = nested ? arrow.struct([tensorField, arrow.field('id', 'int32', false)]) : tensor;
      const root = nested ? arrow.field('value', type, true) : tensorField;
      const values = Array.from({ length: 256 }, (_, i) => {
        if (i % 31 === 0) return null;
        const row = Array.from({ length: 3 }, (_, a) => Array.from({ length: 8 }, (_, b) =>
          (i % 7) * 100 + a * 8 + b));
        return nested ? { tensor: i % 17 === 0 ? null : row, id: i } : row;
      });
      const vector = arrow.vectorFromArray(values, type);
      const input = arrow.tableFromArrays({ [root.name]: vector }, arrow.schema([root]));
      const storage = new NodeLanceStorage(join(directory, String(caseIndex)));
      await createLanceDataset(storage, input, {
        fileVersion: { major: 2, minor: 3 }, compressionEncoders: { zstd: zstdCompressSync },
      });
      const dataset = await LanceDataset.open(storage, {
        enableUnstableFileVersion23: true,
        compressionCodecs: { zstd: (data, _size, maxOutputLength) =>
          zstdDecompressSync(data, maxOutputLength === undefined ? {} : { maxOutputLength }) },
      });
      const actual = [];
      for await (const batch of dataset.scanBatches([0], { batchSize: 63 })) {
        actual.push(...Array.from(batch.getChildAt(0), plain));
      }
      const expected = Array.from(vector, plain);
      assert.deepEqual(actual, expected, axis);
      const indices = [255, 1, 0, 17, 5, 255];
      const selected = await dataset.take(indices.map(BigInt), [0]);
      assert.deepEqual(Array.from(selected.getChildAt(0), plain), indices.map((index) => expected[index]), axis);
    }
  } finally { await rm(directory, { recursive: true, force: true }); }
});
