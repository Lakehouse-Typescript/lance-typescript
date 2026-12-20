import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Field, Int32, LargeList, List, Map_, Schema, Struct, Table, Utf8, vectorFromArray } from 'apache-arrow';
import { createLanceDataset, LanceDataset } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

function shape(layers) {
  let type = new Int32();
  let make = (seed) => seed;
  for (const layer of [...layers].reverse()) {
    const childType = type;
    const child = make;
    if (layer === 'struct') {
      type = new Struct([new Field('tag', new Utf8(), true), new Field('child', childType, true)]);
      make = (seed, varied) => ({ tag: varied ? null : `tag-${seed}`, child: child(seed + 1, varied) });
    } else if (layer === 'map') {
      type = new Map_(new Field('entries', new Struct([
        new Field('key', new Utf8(), false), new Field('value', childType, true),
      ]), false));
      make = (seed, varied) => new Map([['a', child(seed + 1, varied)], ['b', varied ? null : child(seed + 2, false)]]);
    } else {
      const ListType = layer === 'large' ? LargeList : List;
      type = new ListType(new Field('item', childType, true));
      make = (seed, varied) => [child(seed + 1, varied), varied ? null : child(seed + 2, false)];
    }
  }
  return { type, make };
}

function plain(value) {
  if (value === null || typeof value !== 'object') return value;
  if (typeof value.toJSON === 'function') return plain(value.toJSON());
  if (Array.isArray(value) || ArrayBuffer.isView(value) || typeof value[Symbol.iterator] === 'function') {
    return Array.from(value, plain);
  }
  return Object.fromEntries(Object.entries(value).map(([key, item]) => [key, plain(item)]));
}

const paths = [
  ['struct', 'list', 'struct', 'large', 'struct'],
  ['large', 'struct', 'list', 'struct', 'list'],
  ['map', 'struct', 'list', 'struct', 'map'],
  ['struct', 'list', 'map', 'struct', 'list'],
  ['list', 'map', 'large', 'struct', 'list'],
  ['struct', 'struct', 'list', 'struct', 'map'],
];

for (const minor of [2, 3]) {
  test(`round-trips interleaved nested shapes in Lance 2.${minor}`, async () => {
    const directory = await mkdtemp(join(tmpdir(), 'lance-interleaved-'));
    try {
      for (const [index, path] of paths.entries()) {
        const { type, make } = shape(path);
        const vector = vectorFromArray([make(1, false), null, make(10, true)], type);
        const expected = Array.from(vector, plain);
        const table = new Table(new Schema([new Field('value', type, true)]), { value: vector });
        const storage = new NodeLanceStorage(join(directory, String(index)));
        await createLanceDataset(storage, table, { fileVersion: { major: 2, minor } });
        const dataset = await LanceDataset.open(storage, { enableUnstableFileVersion23: minor === 3 });
        const actual = [];
        for await (const batch of dataset.scanBatches([0], { batchSize: 2 })) actual.push(...Array.from(batch.getChildAt(0), plain));
        assert.deepEqual(actual, expected, path.join('/'));
        const selected = await dataset.take([2n, 0n, 1n, 2n], [0]);
        assert.deepEqual(Array.from(selected.getChildAt(0), plain), [expected[2], expected[0], null, expected[2]], path.join('/'));
      }
    } finally { await rm(directory, { recursive: true, force: true }); }
  });
}
