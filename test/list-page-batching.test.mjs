import assert from 'node:assert/strict';
import { mkdtemp, readFile, readdir, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import * as arrow from 'arrow-typescript';
import { createLanceDataset, LanceDataset } from '../dist/index.js';
import { LanceFileReader } from '../dist/file/reader.js';
import { NodeLanceStorage } from '../dist/node.js';

const list = (type) => arrow.list(type, true);
const map = ({ kind: 'map', child: arrow.field('entries', arrow.struct([
  arrow.field('key', 'utf8', false), arrow.field('value', 'int32', true),
]), false), keysSorted: false });

function plain(value) {
  if (value === null || typeof value !== 'object') return value;
  if (Array.isArray(value) || typeof value[Symbol.iterator] === 'function') return Array.from(value, plain);
  return Object.fromEntries(Object.entries(value).map(([key, item]) => [key, plain(item)]));
}

for (const minor of [1, 2]) {
  test(`batches stable List and Map pages in Lance 2.${minor}`, async () => {
    const directory = await mkdtemp(join(tmpdir(), 'lance-list-pages-'));
    try {
      const cases = [
        ['numbers', list('int32'), (i) => [i, null, i + 1]],
        ['strings', list('utf8'), (i) => [`word-${i % 5}`, null]],
        ['records', list(arrow.struct([arrow.field('x', 'int32', true), arrow.field('s', 'utf8', true)])),
          (i) => [{ x: i, s: 'a' }, null, { x: null, s: 'b' }]],
        ...(minor === 2 ? [['map', map, (i) => new Map([['a', i], ['b', null]])]] : []),
      ];
      const vectors = Object.fromEntries(cases.map(([name, type, value]) => [name, arrow.vectorFromArray(
        Array.from({ length: 1025 }, (_, i) => i % 11 === 0 ? null : i % 7 === 0 ? (name === 'map' ? new Map() : []) : value(i)), type,
      )]));
      const input = arrow.tableFromArrays(vectors, arrow.schema(cases.map(([name, type]) => arrow.field(name, type, true))));
      const storage = new NodeLanceStorage(directory);
      await createLanceDataset(storage, input, { fileVersion: { major: 2, minor } });
      const [file] = await readdir(join(directory, 'data'));
      const reader = await LanceFileReader.open(await readFile(join(directory, 'data', file)));
      for (let column = 0; column < reader.footer.numColumns; column += 1) {
        assert.ok((await reader.readColumn(column)).pages.length <= 5);
      }
      const dataset = await LanceDataset.open(storage);
      const ids = dataset.schema.filter((field) => field.parentId === -1).map((field) => field.id);
      const rows = [];
      for await (const batch of dataset.scanBatches(ids, { batchSize: 113 })) {
        for (let index = 0; index < batch.numRows; index += 1) {
          rows.push(cases.map(([name]) => plain(batch.getChild(name).get(index))));
        }
      }
      const expected = Array.from({ length: 1025 }, (_, i) => cases.map(([name]) => plain(vectors[name].get(i))));
      assert.deepEqual(rows, expected);
      const indices = [1024, 255, 256, 0, 513, 255];
      const selected = await dataset.take(indices.map(BigInt), ids);
      for (let i = 0; i < cases.length; i += 1) {
        assert.deepEqual(Array.from(selected.getChildAt(i), plain), indices.map((index) => expected[index][i]));
      }
    } finally { await rm(directory, { recursive: true, force: true }); }
  });
}
