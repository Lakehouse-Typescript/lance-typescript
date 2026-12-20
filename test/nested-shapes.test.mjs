import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { Field, Int32, LargeList, List, Map_, Null, Schema, Struct, Table, Utf8, vectorFromArray } from 'apache-arrow';
import { appendLanceDataset, createLanceDataset, LanceDataset } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

const struct = (fields) => new Struct(fields.map(([name, type, nullable = true]) => new Field(name, type, nullable)));
const list = (type, ListType = List) => new ListType(new Field('item', type, true));
const map = (type) => new Map_(new Field('entries', struct([
  ['key', new Utf8(), false], ['value', type],
]), false));

function plain(value) {
  if (value === null || typeof value !== 'object') return value;
  if (typeof value.toJSON === 'function') return plain(value.toJSON());
  if (Array.isArray(value) || ArrayBuffer.isView(value) || typeof value[Symbol.iterator] === 'function') {
    return Array.from(value, plain);
  }
  return Object.fromEntries(Object.entries(value).map(([key, item]) => [key, plain(item)]));
}

for (const minor of [1, 2, 3]) {
  test(`round-trips Null fields beneath nullable Structs in Lance 2.${minor}`, async () => {
    const directory = await mkdtemp(join(tmpdir(), 'lance-null-struct-'));
    try {
      const type = struct([['nothing', new Null()], ['number', new Int32()]]);
      const values = [
        { nothing: null, number: 1 }, null, { nothing: null, number: null }, { nothing: null, number: 2 },
      ];
      const input = new Table(new Schema([new Field('value', type, true)]), { value: vectorFromArray(values, type) });
      const dataset = await createLanceDataset(new NodeLanceStorage(directory), input, {
        fileVersion: { major: 2, minor },
      });
      const scanned = [];
      for await (const batch of dataset.scanBatches([0], { batchSize: 2 })) {
        scanned.push(...Array.from(batch.getChildAt(0), plain));
      }
      assert.deepEqual(scanned, values);
      const selected = await dataset.take([3n, 1n, 0n, 2n], [0]);
      assert.deepEqual(Array.from(selected.getChildAt(0), plain), [values[3], null, values[0], values[2]]);
    } finally { await rm(directory, { recursive: true, force: true }); }
  });
}

for (const version of ['2.1', '2.2']) {
  test(`reads native Null fields beneath nullable Structs in Lance ${version}`, async () => {
    const path = fileURLToPath(new URL(`./fixtures/upstream-datasets/datasets/v${version}-null-struct/`, import.meta.url));
    const dataset = await LanceDataset.open(new NodeLanceStorage(path));
    const expected = [{ nothing: null, number: 1 }, null, { nothing: null, number: null }, { nothing: null, number: 2 }];
    const scanned = [];
    for await (const batch of dataset.scanBatches([0], { batchSize: 2 })) {
      scanned.push(...Array.from(batch.getChildAt(0), plain));
    }
    assert.deepEqual(scanned, expected);
    const selected = await dataset.take([3n, 1n, 0n, 2n], [0]);
    assert.deepEqual(Array.from(selected.getChildAt(0), plain), [expected[3], null, expected[0], expected[2]]);
  });
}

for (const minor of [2, 3]) {
  test(`preserves nullable Struct and nested Map shapes in Lance 2.${minor}`, async () => {
    const directory = await mkdtemp(join(tmpdir(), 'lance-nested-shapes-'));
    try {
      const cases = [
        ...[List, LargeList].map((ListType) => [
          struct([['number', new Int32(), false], ['value', struct([
            ['number', new Int32(), false], ['value', list(new Int32(), ListType)],
          ])]]),
          [{ number: 1, value: { number: 2, value: [3, null] } }, null,
            { number: 4, value: null }, { number: 5, value: { number: 6, value: [] } }],
        ]),
        [
          struct([['number', new Int32(), false], ['value', struct([
            ['number', new Int32(), false], ['value', map(new Int32())],
          ])]]),
          [{ number: 1, value: { number: 2, value: new Map([['a', 3], ['b', null]]) } }, null,
            { number: 4, value: null }, { number: 5, value: { number: 6, value: new Map() } }],
        ],
        [
          map(struct([['number', new Int32(), false], ['value', map(new Int32())]])),
          [new Map([['a', { number: 1, value: new Map([['x', 2], ['y', null]]) }],
            ['b', { number: 3, value: new Map() }]]), null,
          new Map([['c', null], ['d', { number: 4, value: null }]]), new Map()],
        ],
        [
          map(map(struct([['number', new Int32(), false], ['value', new Int32()]]))),
          [new Map([['a', new Map([['x', { number: 1, value: 2 }], ['y', null]])],
            ['b', new Map([['z', { number: 3, value: null }]])]]), null,
          new Map([['c', null], ['d', new Map()]]), new Map()],
        ],
      ];
      for (const [index, [type, inputValues]] of cases.entries()) {
        const vector = vectorFromArray(inputValues, type);
        const input = new Table(new Schema([new Field('value', type, true)]), { value: vector });
        const expected = Array.from(vector, plain);
        const storage = new NodeLanceStorage(join(directory, String(index)));
        const options = { fileVersion: { major: 2, minor } };
        await createLanceDataset(storage, input, options);
        const dataset = await appendLanceDataset(storage, input, options);
        const scanned = [];
        for await (const batch of dataset.scanBatches([0], { batchSize: 2 })) {
          scanned.push(...Array.from(batch.getChildAt(0), plain));
        }
        assert.deepEqual(scanned, [...expected, ...expected], `case ${index}`);
        const reopened = await LanceDataset.open(storage, { enableUnstableFileVersion23: minor === 3 });
        const indices = [2, 0, 1, 3, 0];
        const selected = await reopened.take(indices.map(BigInt), [0]);
        assert.deepEqual(Array.from(selected.getChildAt(0), plain), indices.map((i) => expected[i]), `case ${index}`);
      }
    } finally { await rm(directory, { recursive: true, force: true }); }
  });
}
