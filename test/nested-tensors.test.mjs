import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Field, FixedSizeList, Float32, Int32, LargeList, List, Map_, Schema, Struct, Table, Utf8, vectorFromArray } from 'apache-arrow';
import { appendLanceDataset, createLanceDataset, LanceDataset } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

function plain(value) {
  if (value === null || typeof value !== 'object') return value;
  if (typeof value.toJSON === 'function') return plain(value.toJSON());
  if (Array.isArray(value) || ArrayBuffer.isView(value) || typeof value[Symbol.iterator] === 'function') {
    return Array.from(value, plain);
  }
  return Object.fromEntries(Object.entries(value).map(([key, item]) => [key, plain(item)]));
}

const tensor = new FixedSizeList(3, new Field('item', new Float32(), true));
const matrix = new FixedSizeList(2, new Field('item', tensor, true));
const list = (type) => new List(new Field('item', type, true));
const map = new Map_(new Field('entries', new Struct([
  new Field('key', new Utf8(), false), new Field('value', tensor, true),
]), false));
const cases = [
  ['list', list(tensor), [[[1, null, 3], null], null, [], [[4, 5, 6], null]]],
  ['large-list', new LargeList(new Field('item', matrix, true)), [
    [[[1, 2, 3], [4, null, 6]], null], null, [], [null, [[7, 8, 9], null]],
  ]],
  ['struct', new Struct([new Field('id', new Int32(), false), new Field('tensor', matrix, true)]), [
    { id: 1, tensor: [[1, null, 3], null] }, null, { id: 2, tensor: null }, { id: 3, tensor: [null, [4, 5, 6]] },
  ]],
  ['list-struct', list(new Struct([new Field('tensor', tensor, true), new Field('label', new Utf8(), true)])), [
    [{ tensor: [1, null, 3], label: 'a' }, null], null, [], [{ tensor: null, label: 'b' }],
  ]],
  ['map', map, [new Map([['a', [1, null, 3]], ['b', null]]), null, new Map(), new Map([['c', [4, 5, 6]]])]],
  ['struct-list', new Struct([new Field('value', list(tensor), true), new Field('number', new Int32(), false)]), [
    { value: [[1, null, 3], null], number: 1 }, null, { value: [], number: 2 },
    { value: [[4, 5, 6]], number: 3 },
  ]],
  ['list-map', list(map), [[new Map([['a', [1, null, 3]], ['b', null]]), null], null, [],
    [new Map([['c', [4, 5, 6]]])]]],
];

for (const minor of [1, 2, 3]) {
  test(`round-trips nested FixedSizeLists in Lance 2.${minor}`, async () => {
    const directory = await mkdtemp(join(tmpdir(), 'lance-nested-tensors-'));
    try {
      for (const [name, type, values] of cases) {
        if (['map', 'struct-list', 'list-map'].includes(name) && minor < 3) continue;
        const storage = new NodeLanceStorage(join(directory, name));
        const schema = new Schema([new Field('value', type, true)]);
        const vector = vectorFromArray(values, type);
        const input = new Table(schema, { value: vector });
        const expected = Array.from(vector, plain);
        const options = { fileVersion: { major: 2, minor } };
        await createLanceDataset(storage, input, options);
        const dataset = await appendLanceDataset(storage, input, options);
        const rows = [];
        for await (const batch of dataset.scanBatches([0], { batchSize: 2 })) rows.push(...Array.from(batch.getChildAt(0), plain));
        assert.deepEqual(rows, [...expected, ...expected], name);
        const reopened = await LanceDataset.open(storage, { enableUnstableFileVersion23: minor === 3 });
        const selected = await reopened.take([7n, 0n, 2n, 5n, 0n], [0]);
        assert.deepEqual(Array.from(selected.getChildAt(0), plain), [expected[3], expected[0], expected[2], expected[1], expected[0]], name);
      }
    } finally { await rm(directory, { recursive: true, force: true }); }
  });
}
