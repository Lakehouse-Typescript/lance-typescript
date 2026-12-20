import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { Field, LargeBinary, LargeList, List, Schema, Struct, Table, Utf8, vectorFromArray } from 'apache-arrow';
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

function blobPath(path, mask) {
  const nullable = (index) => Boolean(mask & (1 << (index % 6)));
  let node = {
    type: new Struct([new Field('data', new LargeBinary(), true), new Field('uri', new Utf8(), true)]),
    metadata: new Map([['ARROW:extension:name', 'lance.blob.v2']]),
    nullable: nullable(path.length),
    make(mode, seed) {
      if (mode === 'null' && this.nullable) return [null, null];
      return [{ data: Uint8Array.of(seed), uri: null }, [seed]];
    },
  };
  for (let index = path.length - 1; index >= 0; index -= 1) {
    const child = node;
    const kind = path[index];
    const childField = new Field(kind === 'struct' ? 'child' : 'item', child.type, child.nullable, child.metadata);
    if (kind === 'struct') {
      node = {
        type: new Struct([childField, new Field('tag', new Utf8(), true)]),
        nullable: nullable(index),
        make(mode, seed) {
          if (mode === 'null' && this.nullable) return [null, null];
          const [input, output] = child.make(mode, seed + 1);
          const tag = mode === 'mixed' ? null : `tag-${seed}`;
          return [{ child: input, tag }, { child: output, tag }];
        },
      };
    } else {
      node = {
        type: new (kind === 'large' ? LargeList : List)(childField),
        nullable: nullable(index),
        make(mode, seed) {
          if (mode === 'null' && this.nullable) return [null, null];
          if (mode === 'empty') return [[], []];
          const first = child.make(mode, seed + 1);
          const second = child.make(mode === 'mixed' ? 'null' : 'full', seed + 2);
          return [[first[0], second[0]], [first[1], second[1]]];
        },
      };
    }
  }
  return node;
}

const paths = [
  [], ['struct'], ['list'], ['large'], ['struct', 'list'], ['list', 'struct'], ['struct', 'struct'],
  ['struct', 'list', 'struct'], ['list', 'struct', 'list'], ['struct', 'large', 'struct', 'list'],
  ['large', 'struct', 'list', 'struct'], ['list', 'list', 'struct'], ['struct', 'struct', 'large'],
  ['struct', 'list', 'struct', 'list', 'struct'],
];

test('reads required Blob Lists masked by nullable Structs from Lance 2.2', async () => {
  const path = fileURLToPath(new URL('./fixtures/upstream-datasets/datasets/v2.2-masked-blob/', import.meta.url));
  const dataset = await LanceDataset.open(new NodeLanceStorage(path));
  const expected = [
    [{ child: [[1], null], tag: 'a' }, null, { child: [], tag: null }],
    null, [], [{ child: [[2]], tag: 'b' }],
  ];
  const actual = [];
  for await (const batch of dataset.scanBatches([0], { batchSize: 2 })) {
    actual.push(...Array.from(batch.getChildAt(0), plain));
  }
  assert.deepEqual(actual, expected);
  const indices = [3, 0, 1, 2, 0];
  const selected = await dataset.take(indices, [0]);
  assert.deepEqual(Array.from(selected.getChildAt(0), plain), indices.map((index) => expected[index]));
});

for (const minor of [2, 3]) for (const path of paths) {
  test(`round-trips Blob path ${path.join('/') || 'root'} in Lance 2.${minor}`, async () => {
    const directory = await mkdtemp(join(tmpdir(), 'lance-blob-path-'));
    try {
      for (const mask of [0, 1, 2, 5, 21, 63]) {
        const node = blobPath(path, mask);
        const pairs = ['full', 'null', 'empty', 'mixed', 'full'].map((mode, index) => node.make(mode, index + 1));
        const field = new Field('group', node.type, node.nullable, node.metadata);
        const table = new Table(new Schema([field]), { group: vectorFromArray(pairs.map(([input]) => input), node.type) });
        const storage = new NodeLanceStorage(join(directory, String(mask)));
        await createLanceDataset(storage, table, { fileVersion: { major: 2, minor } });
        const dataset = await LanceDataset.open(storage, { enableUnstableFileVersion23: minor === 3 });
        const actual = [];
        for await (const batch of dataset.scanBatches([0], { batchSize: 2 })) {
          actual.push(...Array.from(batch.getChildAt(0), plain));
        }
        const expected = pairs.map(([, output]) => output);
        const context = `Lance 2.${minor}, ${path.join('/')}, nullability ${mask}`;
        assert.deepEqual(actual, expected, context);
        const indices = [4, 0, 3, 1, 0, 2];
        const selected = await dataset.take(indices, [0]);
        assert.deepEqual(Array.from(selected.getChildAt(0), plain), indices.map((index) => expected[index]), context);
      }
    } finally {
      await rm(directory, { recursive: true, force: true });
    }
  });
}
