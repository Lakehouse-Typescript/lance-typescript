import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Field, Int32, LargeList, List, Map_, Schema, Struct, Table, Utf8, vectorFromArray } from 'apache-arrow';
import { appendLanceDataset, createLanceDataset } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

const map = (value) => new Map_(new Field('entries', new Struct([
  new Field('key', new Utf8(), false), new Field('value', value, true),
]), false));
const list = (item, Type = List) => new Type(new Field('item', item, true));

function plain(value) {
  if (value === null || typeof value !== 'object') return value;
  if (typeof value.toJSON === 'function') return plain(value.toJSON());
  if (Array.isArray(value) || ArrayBuffer.isView(value) || typeof value[Symbol.iterator] === 'function') {
    return Array.from(value, plain);
  }
  return Object.fromEntries(Object.entries(value).map(([key, item]) => [key, plain(item)]));
}

for (const minor of [2, 3]) {
  test(`round-trips Maps with structured values in Lance 2.${minor}`, async () => {
    const directory = await mkdtemp(join(tmpdir(), 'lance-list-maps-'));
    try {
      const struct = new Struct([new Field('n', new Int32(), true), new Field('label', new Utf8(), true)]);
      const nestedStruct = new Struct([new Field('n', new Int32(), true), new Field('items', list(new Int32()), true)]);
      const mapValues = [new Map([['a', { n: 1, items: [2, null] }], ['b', null]]), null, new Map()];
      const cases = [
        [list(map(struct)), [[new Map([['a', { n: 1, label: 'a' }], ['b', null]]), null, new Map()], null, []]],
        [list(map(list(struct))), [[new Map([['a', [{ n: 2, label: null }, null]], ['b', []]])], null, []]],
        [list(map(list(list(new Int32(), LargeList)))),
          [[new Map([['a', [[1, null], [], null]], ['b', null]])], null, []]],
        [list(map(map(new Int32()))),
          [[new Map([['a', new Map([['x', 1], ['y', null]])], ['b', null]])], null, []]],
        [map(nestedStruct), mapValues],
        [map(list(struct)), [new Map([['a', [{ n: 1, label: 'a' }, null]], ['b', []]]), null, new Map()]],
        [new Struct([new Field('maps', map(nestedStruct), true)]),
          [{ maps: mapValues[0] }, null, { maps: mapValues[2] }]],
        [list(new Struct([new Field('maps', map(struct), true)])),
          [[{ maps: new Map([['a', { n: 1, label: null }]]) }, null], null, []]],
      ];
      for (const [index, [type, values]] of cases.entries()) {
        const storage = new NodeLanceStorage(join(directory, String(index)));
        const vector = vectorFromArray(values, type);
        const input = new Table(new Schema([new Field('value', type, true)]), { value: vector });
        const expected = Array.from(vector, plain);
        const options = { fileVersion: { major: 2, minor } };
        await createLanceDataset(storage, input, options);
        const dataset = await appendLanceDataset(storage, input, options);
        const scanned = [];
        for await (const batch of dataset.scanBatches([0], { batchSize: 2 })) {
          scanned.push(...Array.from(batch.getChildAt(0), plain));
        }
        assert.deepEqual(scanned, [...expected, ...expected], `case ${index}`);
        const taken = await dataset.take([5n, 0n, 2n, 3n, 0n], [0]);
        assert.deepEqual(Array.from(taken.getChildAt(0), plain),
          [expected[2], expected[0], expected[2], expected[0], expected[0]], `case ${index}`);
      }
    } finally { await rm(directory, { recursive: true, force: true }); }
  });
}
