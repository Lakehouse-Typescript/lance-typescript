import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Field, FixedSizeList, LargeList, List, Map_, Null, Schema, Struct, Table, Utf8, vectorFromArray } from 'apache-arrow';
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

function wrap(value, depth) {
  return depth === 0 ? value : [wrap(value, depth - 1)];
}

const tensor = new FixedSizeList(2, new Field('item', new Null(), true));
const list = (type) => new List(new Field('item', type, true));
const struct = new Struct([new Field('tensor', tensor, true), new Field('label', new Utf8(), true)]);
const map = (type) => new Map_(new Field('entries', new Struct([
  new Field('key', new Utf8(), false), new Field('value', type, true),
]), false));

for (const minor of [1, 2, 3]) {
  test(`reads deeply nested Null tensors in Lance 2.${minor}`, async () => {
    const directory = await mkdtemp(join(tmpdir(), 'lance-deep-null-tensors-'));
    try {
      for (const depth of [8, 64]) {
        let type = tensor;
        for (let index = 0; index < depth; index += 1) {
          const ListType = index % 2 === 0 ? List : LargeList;
          type = new ListType(new Field('item', type, true));
        }
        const values = [wrap([null, null], depth), null, [], wrap(null, depth), wrap([], depth - 1)];
        const input = new Table(new Schema([new Field('value', type, true)]), {
          value: vectorFromArray(values, type),
        });
        const storage = new NodeLanceStorage(join(directory, String(depth)));
        const dataset = await createLanceDataset(storage, input, { fileVersion: { major: 2, minor } });
        const scanned = [];
        for await (const batch of dataset.scanBatches([0], { batchSize: 2 })) {
          scanned.push(...Array.from(batch.getChildAt(0), plain));
        }
        assert.deepEqual(scanned, values);
        const selected = await dataset.take([4n, 0n, 3n, 1n, 0n], [0]);
        assert.deepEqual(Array.from(selected.getChildAt(0), plain), [values[4], values[0], values[3], null, values[0]]);
      }
    } finally { await rm(directory, { recursive: true, force: true }); }
  });
}

for (const minor of [1, 2, 3]) {
  test(`round-trips Null tensors through nested values in Lance 2.${minor}`, async () => {
    const directory = await mkdtemp(join(tmpdir(), 'lance-null-tensors-'));
    try {
      const entries = new Map([
        ['a', { tensor: [null, null], label: 'a' }], ['b', null], ['c', { tensor: null, label: 'b' }],
      ]);
      const cases = [
        [tensor, [[null, null], null, [null, null]]],
        [new FixedSizeList(2, new Field('item', tensor, true)), [[[null, null], null], null, [null, [null, null]]]],
        [list(tensor), [[[null, null], null], null, []]],
        [struct, [{ tensor: [null, null], label: 'a' }, null, { tensor: null, label: 'b' }]],
        [list(struct), [[{ tensor: [null, null], label: 'a' }], [{ tensor: null, label: 'b' }], null, []]],
        ...(minor === 3 ? [
          [map(tensor), [new Map([['a', [null, null]], ['b', null]]), null, new Map()]],
          [map(struct), [entries, null, new Map()]],
          [list(map(struct)), [[entries, null], null, []]],
          [new Struct([new Field('maps', map(struct), true)]), [{ maps: entries }, null, { maps: null }]],
          [map(list(struct)), [new Map([['a', [{ tensor: [null, null], label: 'a' }, null]], ['b', null]]), null, new Map()]],
        ] : []),
      ];
      for (const [index, [type, values]] of cases.entries()) {
        const storage = new NodeLanceStorage(join(directory, String(index)));
        const vector = vectorFromArray(values, type);
        const expected = Array.from(vector, plain);
        const input = new Table(new Schema([new Field('value', type, true)]), { value: vector });
        await createLanceDataset(storage, input, { fileVersion: { major: 2, minor } });
        const dataset = await LanceDataset.open(storage, { enableUnstableFileVersion23: minor === 3 });
        const scanned = [];
        for await (const batch of dataset.scanBatches([0], { batchSize: 2 })) {
          scanned.push(...Array.from(batch.getChildAt(0), plain));
        }
        assert.deepEqual(scanned, expected, String(index));
        const indices = [expected.length - 1, 0, 1, 0];
        const selected = await dataset.take(indices.map(BigInt), [0]);
        assert.deepEqual(Array.from(selected.getChildAt(0), plain), indices.map((item) => expected[item]), String(index));
      }
    } finally { await rm(directory, { recursive: true, force: true }); }
  });
}
