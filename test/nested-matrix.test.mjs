import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Bool, Field, Int32, LargeList, List, Map_, Schema, Struct, Table, Utf8, vectorFromArray } from 'apache-arrow';
import { createLanceDataset, LanceDataset } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

function plain(value) {
  if (value === null || typeof value !== 'object') return value;
  if (typeof value.toJSON === 'function') return plain(value.toJSON());
  if (Array.isArray(value) || ArrayBuffer.isView(value) || typeof value[Symbol.iterator] === 'function') {
    return Array.from(value, plain);
  }
  return Object.fromEntries(Object.entries(value).map(([key, item]) => [key, plain(item)]));
}

function shape(layers, leaf) {
  let type = leaf === 0 ? new Int32() : leaf === 1 ? new Utf8() : new Bool();
  let value = (seed) => leaf === 0 ? seed : leaf === 1 ? `value-${seed}` : seed % 2 === 0;
  for (const [depth, layer] of [...layers].reverse().entries()) {
    const childType = type;
    const childValue = value;
    if (layer === 'struct') {
      type = new Struct([
        new Field('label', new Utf8(), false),
        new Field('child', childType, true),
      ]);
      value = (seed) => ({ label: `level-${depth}-${seed}`, child: seed % 4 === 0 ? null : childValue(seed + 1) });
    } else if (layer === 'map') {
      type = new Map_(new Field('entries', new Struct([
        new Field('key', new Utf8(), false), new Field('value', childType, true),
      ]), false));
      value = (seed) => seed % 5 === 0 ? new Map() : new Map([
        ['first', childValue(seed + 1)], ['second', seed % 2 ? null : childValue(seed + 2)],
      ]);
    } else {
      const ListType = layer === 'large' ? LargeList : List;
      type = new ListType(new Field('item', childType, true));
      value = (seed) => seed % 5 === 0 ? [] : [childValue(seed + 1), seed % 2 ? null : childValue(seed + 2)];
    }
  }
  return { type, value };
}

const layers = ['struct', 'list', 'large', 'map'];
test('scans and selects nested Structs and Lists in Lance 2.1', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-legacy-nested-matrix-'));
  const paths = [
    ['struct', 'list', 'struct', 'large'], ['list', 'struct', 'list', 'struct'],
    ['large', 'struct', 'large', 'struct'], ['struct', 'struct', 'list', 'list'],
    ['list', 'large', 'list', 'large'], ['large', 'list', 'struct', 'list'],
    ['struct', 'struct', 'struct', 'struct'], ['list', 'list', 'list', 'list'],
    ['large', 'large', 'large', 'large'],
  ];
  try {
    for (const [index, path] of paths.entries()) {
      const { type, value } = shape(path, index % 3);
      const vector = vectorFromArray([value(1), null, value(5), value(8)], type);
      const input = new Table(new Schema([new Field('value', type, true)]), { value: vector });
      const expected = Array.from(vector, plain);
      const storage = new NodeLanceStorage(join(directory, String(index)));
      await createLanceDataset(storage, input, { fileVersion: { major: 2, minor: 1 } });
      const dataset = await LanceDataset.open(storage);
      const scanned = [];
      for await (const batch of dataset.scanBatches([0], { batchSize: 2 })) {
        scanned.push(...Array.from(batch.getChildAt(0), plain));
      }
      assert.deepEqual(scanned, expected, path.join('/'));
      const indices = [3, 0, 1, 3, 2];
      const selected = await dataset.take(indices.map(BigInt), [0]);
      assert.deepEqual(Array.from(selected.getChildAt(0), plain), indices.map((i) => expected[i]), path.join('/'));
    }
  } finally { await rm(directory, { recursive: true, force: true }); }
});

for (const minor of [2, 3]) {
  test(`scans and selects a matrix of nested shapes in Lance 2.${minor}`, async () => {
    const directory = await mkdtemp(join(tmpdir(), 'lance-nested-matrix-'));
    try {
      for (const [a, first] of layers.entries()) {
        for (const [b, second] of layers.entries()) {
          const path = [first, second, layers[(a + 2 * b) % layers.length]];
          const { type, value } = shape(path, (a + b) % 3);
          const vector = vectorFromArray([value(1), null, value(5), value(8)], type);
          const expected = Array.from(vector, plain);
          const table = new Table(new Schema([new Field('value', type, true)]), { value: vector });
          const storage = new NodeLanceStorage(join(directory, `${a}-${b}`));
          await createLanceDataset(storage, table, { fileVersion: { major: 2, minor } });
          const dataset = await LanceDataset.open(storage, { enableUnstableFileVersion23: minor === 3 });
          const scanned = [];
          for await (const batch of dataset.scanBatches([0], { batchSize: 2 })) {
            scanned.push(...Array.from(batch.getChildAt(0), plain));
          }
          assert.deepEqual(scanned, expected, path.join('/'));
          const indices = [3, 0, 1, 3, 2];
          const selected = await dataset.take(indices.map(BigInt), [0]);
          assert.deepEqual(Array.from(selected.getChildAt(0), plain), indices.map((index) => expected[index]), path.join('/'));
        }
      }
    } finally { await rm(directory, { recursive: true, force: true }); }
  });
}
