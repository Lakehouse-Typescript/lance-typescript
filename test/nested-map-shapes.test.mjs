import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Field, FixedSizeList, Int32, LargeList, List, Map_, Schema, Struct, Table, Utf8, vectorFromArray } from 'apache-arrow';
import { createLanceDataset, LanceDataset } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

function shape(layers, withTags, tensor) {
  let type = tensor ? new FixedSizeList(2, new Field('item', new Int32(), true)) : new Int32();
  let make = (seed) => tensor ? [seed, null] : seed;
  let edge = () => tensor ? [null, null] : 0;
  for (const layer of [...layers].reverse()) {
    const childType = type;
    const child = make;
    const childEdge = edge;
    if (layer === 'struct') {
      type = new Struct([
        ...(withTags ? [new Field('tag', new Utf8(), true)] : []),
        new Field('child', childType, true),
      ]);
      make = (seed, varied) => ({
        ...(withTags ? { tag: varied ? null : `tag-${seed}` } : {}),
        child: child(seed + 1, varied),
      });
      edge = (mode) => mode === 'null' ? null : {
        ...(withTags ? { tag: null } : {}),
        child: childEdge(mode),
      };
    } else if (layer === 'map') {
      type = new Map_(new Field('entries', new Struct([
        new Field('key', new Utf8(), false), new Field('value', childType, true),
      ]), false));
      make = (seed, varied) => new Map([['a', child(seed + 1, varied)], ['b', varied ? null : child(seed + 2, false)]]);
      edge = (mode) => mode === 'null' ? new Map([['a', null]]) : new Map();
    } else {
      const ListType = layer === 'large' ? LargeList : List;
      type = new ListType(new Field('item', childType, true));
      make = (seed, varied) => [child(seed + 1, varied), varied ? null : child(seed + 2, false)];
      edge = (mode) => mode === 'null' ? [null] : [];
    }
  }
  return { type, make, edge };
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
  ['list', 'map', 'map'], ['large', 'map', 'map'], ['list', 'list', 'map', 'map'],
  ['list', 'map', 'list', 'struct'], ['struct', 'map', 'struct'], ['struct', 'map', 'list'],
  ['map', 'struct', 'map'], ['map', 'struct', 'list'], ['map', 'struct', 'list', 'map'],
  ['map', 'list', 'struct'], ['list', 'map', 'struct'], ['struct', 'list', 'map', 'map'],
  ['list', 'struct', 'map', 'map'], ['map', 'list', 'map', 'struct'], ['list', 'map', 'map', 'list'],
  ['struct', 'map', 'struct', 'list'],
  ['struct', 'list', 'struct', 'map'], ['map', 'struct', 'map', 'map'],
  ['struct', 'list', 'struct', 'list'], ['map', 'struct', 'list', 'struct'], ['list', 'struct', 'list', 'map'],
  ['map', 'list', 'struct', 'list', 'list'], ['map', 'list', 'struct', 'list', 'struct'],
  ['map', 'list', 'struct', 'large', 'map'], ['map', 'large', 'struct', 'large', 'large', 'struct'],
  ['map', 'list', 'struct', 'list'], ['map', 'list', 'struct', 'large'],
  ['map', 'list', 'struct', 'map'], ['map', 'list', 'struct', 'struct', 'list'],
  ['map', 'list', 'struct', 'list', 'map'], ['map', 'list', 'struct', 'list', 'struct', 'list'],
  ['map', 'list', 'struct', 'struct', 'list', 'struct'], ['map', 'list', 'struct', 'list', 'list', 'struct'],
  ['struct', 'map', 'map'], ['struct', 'map', 'list', 'struct'],
  ['struct', 'map', 'list', 'map'], ['struct', 'map', 'map', 'list', 'struct'],
  ['struct', 'struct', 'map', 'map', 'struct'], ['struct', 'map', 'list', 'list', 'struct'],
  ['list', 'map', 'struct', 'list'], ['list', 'map', 'struct', 'map'],
  ['list', 'map', 'struct', 'list', 'struct'], ['list', 'map', 'struct', 'list', 'map'],
  ['list', 'list', 'map', 'struct', 'list'], ['list', 'map', 'map', 'list', 'struct'],
  ['map', 'map', 'list', 'struct'], ['map', 'map', 'list', 'struct', 'list'],
  ['list', 'map', 'list', 'map', 'list'], ['list', 'map', 'list', 'map', 'map'],
];

for (const [minor, tensor] of [[2, false], [3, false], [3, true]]) {
  test(`round-trips nested Map shapes with ${tensor ? 'tensor' : 'scalar'} leaves in Lance 2.${minor}`, async () => {
    const directory = await mkdtemp(join(tmpdir(), 'lance-map-shapes-'));
    try {
      for (const [index, path] of paths.entries()) {
        for (const withTags of [true, false]) {
          const { type, make, edge } = shape(path, withTags, tensor);
          const vector = vectorFromArray([make(1, false), null, make(10, true), edge('empty'), edge('null')], type);
          const expected = Array.from(vector, plain);
          const table = new Table(new Schema([new Field('value', type, true)]), { value: vector });
          const storage = new NodeLanceStorage(join(directory, `${index}-${withTags}`));
          await createLanceDataset(storage, table, { fileVersion: { major: 2, minor } });
          const dataset = await LanceDataset.open(storage, { enableUnstableFileVersion23: minor === 3 });
          const scanned = [];
          for await (const batch of dataset.scanBatches([0], { batchSize: 2 })) {
            scanned.push(...Array.from(batch.getChildAt(0), plain));
          }
          assert.deepEqual(scanned, expected, path.join('/'));
          const taken = await dataset.take([4n, 2n, 0n, 1n, 3n, 2n], [0]);
          assert.deepEqual(Array.from(taken.getChildAt(0), plain),
            [expected[4], expected[2], expected[0], expected[1], expected[3], expected[2]], path.join('/'));
        }
      }
    } finally {
      await rm(directory, { recursive: true, force: true });
    }
  });
}
