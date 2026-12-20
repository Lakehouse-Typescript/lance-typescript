import { readFile, readdir } from 'node:fs/promises';
import { join } from 'node:path';
import { isDeepStrictEqual } from 'node:util';
import { zstdDecompressSync } from 'node:zlib';
import { tableFromIPC } from 'apache-arrow';
import { LanceDataset } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';
import { decodeLz4Block } from '../test/helpers/lz4.mjs';

const [source, native] = process.argv.slice(2);
if (!source || !native) throw new Error('Expected Arrow source and native dataset directories');

function plain(value) {
  if (value === null || typeof value !== 'object') return value;
  if (typeof value.toJSON === 'function') return plain(value.toJSON());
  if (Array.isArray(value) || ArrayBuffer.isView(value) || typeof value[Symbol.iterator] === 'function') {
    return Array.from(value, plain);
  }
  return Object.fromEntries(Object.entries(value).map(([key, item]) => [key, plain(item)]));
}

function rows(table) {
  return Array.from({ length: table.numRows }, (_, row) => Object.fromEntries(
    table.schema.fields.map((field, column) => [field.name, plain(table.getChildAt(column).get(row))]),
  ));
}

for (const entry of (await readdir(native, { withFileTypes: true })).filter((item) => item.isDirectory()).sort(
  (left, right) => left.name.localeCompare(right.name),
)) {
  try {
    const expected = rows(tableFromIPC(await readFile(join(source, `${entry.name}.arrow`))));
    const dataset = await LanceDataset.open(new NodeLanceStorage(join(native, entry.name)), {
      enableUnstableFileVersion23: true,
      compressionCodecs: {
        lz4: decodeLz4Block,
        zstd: (data, _size, limit) => zstdDecompressSync(data, limit === undefined ? {} : { maxOutputLength: limit }),
      },
    });
    const fields = dataset.schema.filter((field) => field.parentId === -1).map((field) => field.id);
    let row = 0;
    for await (const batch of dataset.scanBatches(fields, { batchSize: 127 })) {
      for (const actual of rows(batch)) {
        if (!isDeepStrictEqual(actual, expected[row])) throw new Error(`Scan differs at row ${row}`);
        row += 1;
      }
    }
    if (row !== expected.length) throw new Error(`Scan returned ${row} rows, expected ${expected.length}`);
    if (row > 0) {
      const indices = [row - 1, 0, Math.floor(row / 2), 0];
      const selected = rows(await dataset.take(indices.map(BigInt), fields));
      if (!isDeepStrictEqual(selected, indices.map((index) => expected[index]))) {
        throw new Error('Selected rows differ');
      }
    }
  } catch (error) {
    throw new Error(`Failed reading native dataset ${entry.name}`, { cause: error });
  }
}
