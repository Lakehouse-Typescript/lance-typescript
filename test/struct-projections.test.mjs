import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Field, Int32, LargeList, List, Map_, Schema, Struct, Table, Utf8, vectorFromArray } from 'apache-arrow';
import { createLanceDataset, deleteLanceRows, LanceDataset } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

const field = (name, type, nullable = true) => new Field(name, type, nullable);
const struct = (...fields) => new Struct(fields);
const list = (type, ListType = List) => new ListType(field('item', type));
const map = (type) => new Map_(field('entries', struct(field('key', new Utf8(), false), field('value', type)), false));
const type = struct(
  field('branch', struct(field('number', new Int32()), field('deep', struct(
    field('text', new Utf8()), field('items', list(new Int32())),
  )))),
  field('listOnly', struct(field('items', list(new Int32(), LargeList)))),
  field('mapOnly', struct(field('attrs', map(new Int32())))),
  field('nestedOnly', struct(field('inside', struct(field('items', list(new Int32())), field('attrs', map(new Int32())))))),
);
const input = [
  { branch: { number: 1, deep: { text: 'a', items: [1, null] } }, listOnly: { items: [2] },
    mapOnly: { attrs: new Map([['a', 3]]) }, nestedOnly: { inside: { items: [], attrs: new Map([['b', 4]]) } } },
  null,
  { branch: null, listOnly: null, mapOnly: null, nestedOnly: null },
  { branch: { number: null, deep: null }, listOnly: { items: null },
    mapOnly: { attrs: new Map() }, nestedOnly: { inside: null } },
];

function plain(value) {
  if (value === null || typeof value !== 'object') return value;
  if (typeof value.toJSON === 'function') return plain(value.toJSON());
  if (Array.isArray(value) || ArrayBuffer.isView(value) || typeof value[Symbol.iterator] === 'function') {
    return Array.from(value, plain);
  }
  return Object.fromEntries(Object.entries(value).map(([key, item]) => [key, plain(item)]));
}

function projectionPath(schema, field) {
  const path = [field];
  while (field.parentId !== -1) {
    field = schema.find((candidate) => candidate.id === field.parentId);
    path.unshift(field);
  }
  return path;
}

for (const minor of [2, 3]) {
  test(`projects Struct fields with nullable ancestors in Lance 2.${minor}`, async () => {
    const directory = await mkdtemp(join(tmpdir(), 'lance-struct-projections-'));
    try {
      const storage = new NodeLanceStorage(join(directory, 'table'));
      const vector = vectorFromArray(input, type);
      await createLanceDataset(storage, new Table(new Schema([field('root', type)]), { root: vector }),
        { fileVersion: { major: 2, minor } });
      const dataset = await LanceDataset.open(storage, { enableUnstableFileVersion23: minor === 3 });
      const roots = Array.from(vector, plain);
      const indices = [3, 0, 1, 2, 0];
      for (const field of dataset.schema) {
        const path = projectionPath(dataset.schema, field);
        if (path.slice(0, -1).some((parent) => parent.kind !== 'parent')) continue;
        const values = roots.map((row) => path.slice(1).reduce((value, part) => value?.[part.name] ?? null, row));
        const scanned = [];
        for await (const batch of dataset.scanBatches([field.id], { batchSize: 2 })) {
          scanned.push(...Array.from(batch.getChildAt(0), plain));
        }
        assert.deepEqual(scanned, values, path.map((part) => part.name).join('/'));
        const taken = await dataset.take(indices, [field.id]);
        assert.deepEqual(Array.from(taken.getChildAt(0), plain), indices.map((index) => values[index]));
      }
      if (minor === 2) {
        const updated = await deleteLanceRows(storage, [{ fragmentId: 0n, rowOffsets: [1, 2] }]);
        const scanned = [];
        for await (const batch of updated.scanBatches([0])) scanned.push(...Array.from(batch.getChildAt(0), plain));
        assert.deepEqual(scanned, [roots[0], roots[3]]);
      }
    } finally {
      await rm(directory, { recursive: true, force: true });
    }
  });
}
