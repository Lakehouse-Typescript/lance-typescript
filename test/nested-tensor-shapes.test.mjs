import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Field, FixedSizeList, Int32, LargeList, List, Schema, Struct, Table, Utf8, vectorFromArray } from 'apache-arrow';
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

function shape(layers) {
  const inner = new FixedSizeList(3, new Field('item', new Int32(), true));
  let type = new FixedSizeList(2, new Field('item', inner, true));
  let make = (seed) => seed % 4 === 0 ? null : [[seed, null, seed + 1], seed % 2 ? null : [0, -seed, 2]];
  for (const layer of [...layers].reverse()) {
    const childType = type;
    const child = make;
    if (layer === 'struct') {
      type = new Struct([new Field('tag', new Utf8(), false), new Field('child', childType, true)]);
      make = (seed) => seed % 7 === 0 ? null : { tag: `tag-${seed}`, child: child(seed + 1) };
    } else {
      const ListType = layer === 'large' ? LargeList : List;
      type = new ListType(new Field('item', childType, true));
      make = (seed) => seed % 5 === 0 ? [] : [child(seed + 1), null, child(seed + 2)];
    }
  }
  return { type, make };
}

const paths = [
  ['struct', 'struct', 'list', 'struct'],
  ['list', 'struct', 'struct'],
  ['large', 'list', 'struct'],
  ['struct', 'large', 'list'],
];

for (const minor of [2, 3]) {
  test(`scans nested nullable tensors in Lance 2.${minor}`, async () => {
    const directory = await mkdtemp(join(tmpdir(), 'lance-interleaved-tensors-'));
    try {
      for (const [index, path] of paths.entries()) {
        if (minor === 2 && index === 3) continue;
        const { type, make } = shape(path);
        const vector = vectorFromArray([make(1), null, make(5), make(8)], type);
        const expected = Array.from(vector, plain);
        const table = new Table(new Schema([new Field('value', type, true)]), { value: vector });
        const storage = new NodeLanceStorage(join(directory, String(index)));
        await createLanceDataset(storage, table, { fileVersion: { major: 2, minor } });
        const dataset = await LanceDataset.open(storage, { enableUnstableFileVersion23: minor === 3 });
        const scanned = [];
        for await (const batch of dataset.scanBatches([0], { batchSize: 2 })) {
          scanned.push(...Array.from(batch.getChildAt(0), plain));
        }
        assert.deepEqual(scanned, expected, path.join('/'));
        const selected = await dataset.take([3n, 0n, 1n, 3n, 2n], [0]);
        assert.deepEqual(Array.from(selected.getChildAt(0), plain),
          [expected[3], expected[0], null, expected[3], expected[2]], path.join('/'));
      }
    } finally { await rm(directory, { recursive: true, force: true }); }
  });
}
