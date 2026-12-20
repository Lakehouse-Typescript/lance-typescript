import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Field, FixedSizeList, Int32, LargeList, List, Map_, Schema, Struct, Table, Utf8, vectorFromArray } from 'apache-arrow';
import { addLanceColumns, appendLanceDataset, createLanceDataset, deleteLanceRows, LanceDataset, replaceLanceColumns } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

const map = (value) => new Map_(new Field('entries', new Struct([
  new Field('key', new Utf8(), false), new Field('value', value, true),
]), false));
const list = (item, ListType = List) => new ListType(new Field('item', item, true));

function plain(value) {
  if (value === null || typeof value !== 'object') return value;
  if (typeof value.toJSON === 'function') return plain(value.toJSON());
  if (Array.isArray(value) || ArrayBuffer.isView(value) || typeof value[Symbol.iterator] === 'function') {
    return Array.from(value, plain);
  }
  return Object.fromEntries(Object.entries(value).map(([key, item]) => [key, plain(item)]));
}

for (const minor of [2, 3]) {
  test(`reads added recursive Maps across fragments in Lance 2.${minor}`, async () => {
    const directory = await mkdtemp(join(tmpdir(), 'lance-added-recursive-map-'));
    const options = { fileVersion: { major: 2, minor } };
    const ids = (values) => new Table(new Schema([new Field('id', new Int32(), false)]), {
      id: vectorFromArray(values, new Int32()),
    });
    const type = map(map(new Int32()));
    const schema = new Schema([new Field('value', type, true)]);
    const values = [new Map([['a', new Map([['x', 1], ['y', null]])], ['b', null]]), null, new Map()];
    const vector = vectorFromArray(values, type);
    const rows = new Table(schema, { value: vector });
    const expected = Array.from(vector, plain);
    const scan = async (dataset, fieldId) => {
      const result = [];
      for await (const batch of dataset.scanBatches([fieldId], { batchSize: 2 })) {
        result.push(...Array.from(batch.getChildAt(0), plain));
      }
      return result;
    };
    try {
      const storage = new NodeLanceStorage(directory);
      await createLanceDataset(storage, ids([1, 2]), options);
      await appendLanceDataset(storage, ids([3, 4, 5]), options);
      const added = await addLanceColumns(storage, schema, options);
      const fieldId = added.schema.find((field) => field.name === 'value').id;
      assert.deepEqual(await scan(added, fieldId), Array(5).fill(null));
      const filled = await replaceLanceColumns(storage, [{ fragmentId: 1n, rows }], options);
      assert.deepEqual(await scan(filled, fieldId), [null, null, ...expected]);
      const deleted = await deleteLanceRows(storage, [{ fragmentId: 0n, rowOffsets: [0] }], options);
      assert.deepEqual(await scan(deleted, fieldId), [null, ...expected]);
      const selected = await deleted.take([3, 1, 0, 2], [fieldId]);
      assert.deepEqual(Array.from(selected.getChildAt(0), plain), [expected[2], expected[0], null, expected[1]]);
    } finally { await rm(directory, { recursive: true, force: true }); }
  });
}

for (const minor of [2, 3]) {
  test(`handles fixed-size tensor values in nested Maps in Lance 2.${minor}`, async () => {
    const directory = await mkdtemp(join(tmpdir(), 'lance-map-tensors-'));
    try {
      const tensor = new FixedSizeList(2, new Field('item', new Int32(), true));
      const inner = map(tensor);
      const nested = new Map([['x', [1, null]], ['y', null]]);
      const wrapped = (type) => new Struct([new Field('entries', type, true)]);
      const structured = map(new Struct([new Field('tensor', tensor, true)]));
      const structuredEntries = new Map([
        ['a', { tensor: [2, null] }], ['b', null], ['c', { tensor: null }], ['d', { tensor: [4, 5] }],
      ]);
      const matrix = new FixedSizeList(2, new Field('item', tensor, true));
      const nestedStruct = new Struct([
        new Field('inner', new Struct([new Field('matrix', matrix, true)]), true),
      ]);
      const nestedEntries = new Map([
        ['a', { inner: { matrix: [[1, null], [2, 3]] } }], ['b', { inner: null }],
        ['c', { inner: { matrix: null } }], ['d', null],
      ]);
      const cases = [
        [map(inner), [new Map([['a', nested], ['b', null]]), null, new Map()]],
        [map(list(inner)), [new Map([['a', [nested, null, new Map()]]]), null, new Map()]],
        [list(map(inner)), [[new Map([['a', nested]]), null], null, []]],
        [map(list(tensor)), [new Map([['a', [[2, 3], null]], ['b', []]]), null, new Map()]],
        [structured, [structuredEntries, null, new Map()]],
        [wrapped(structured), [{ entries: structuredEntries }, null, { entries: null }]],
        [wrapped(map(nestedStruct)), [{ entries: nestedEntries }, null, { entries: new Map() }]],
      ];
      for (const [index, [type, values]] of cases.entries()) {
        const storage = new NodeLanceStorage(join(directory, String(index)));
        const vector = vectorFromArray(values, type);
        const input = new Table(new Schema([new Field('value', type, true)]), { value: vector });
        const expected = Array.from(vector, plain);
        if (minor === 2) {
          await assert.rejects(() => createLanceDataset(storage, input, { fileVersion: { major: 2, minor } }),
            { lanceCode: 'UNSUPPORTED_VERSION' });
          continue;
        }
        await createLanceDataset(storage, input, { fileVersion: { major: 2, minor } });
        const dataset = await LanceDataset.open(storage, { enableUnstableFileVersion23: minor === 3 });
        const scanned = [];
        for await (const batch of dataset.scanBatches([0], { batchSize: 2 })) scanned.push(...Array.from(batch.getChildAt(0), plain));
        assert.deepEqual(scanned, expected, String(index));
        const selected = await dataset.take([2n, 0n, 1n, 0n], [0]);
        assert.deepEqual(Array.from(selected.getChildAt(0), plain),
          [expected[2], expected[0], expected[1], expected[0]], String(index));
      }
    } finally { await rm(directory, { recursive: true, force: true }); }
  });
}

for (const minor of [2, 3]) {
  test(`round-trips Maps inside Map value Lists in Lance 2.${minor}`, async () => {
    const directory = await mkdtemp(join(tmpdir(), 'lance-recursive-maps-'));
    try {
      const inner = map(new Int32());
      const cases = [
        [map(inner), [new Map([['a', new Map([['x', 1], ['y', null]])], ['b', null]]), null, new Map()]],
        [map(list(inner)), [new Map([['a', [new Map([['x', 1]]), null, new Map()]], ['b', null], ['c', []]]), null, new Map()]],
        [map(list(list(inner, LargeList))), [new Map([['a', [[new Map([['x', 2]])], null, []]], ['b', null]]), null, new Map()]],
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
        assert.deepEqual(scanned, [...expected, ...expected]);
        const reopened = await LanceDataset.open(storage, { enableUnstableFileVersion23: minor === 3 });
        const selected = await reopened.take([4n, 0n, 2n, 3n, 0n], [0]);
        assert.deepEqual(Array.from(selected.getChildAt(0), plain), [expected[1], expected[0], expected[2], expected[0], expected[0]]);
      }
    } finally { await rm(directory, { recursive: true, force: true }); }
  });
}

for (const minor of [2, 3]) {
  test(`round-trips Lists inside nested Map Struct values in Lance 2.${minor}`, async () => {
    const directory = await mkdtemp(join(tmpdir(), 'lance-map-struct-lists-'));
    try {
      const value = new Struct([
        new Field('label', new Utf8(), true),
        new Field('items', list(new Int32()), true),
      ]);
      const inner = map(value);
      const entries = new Map([
        ['x', { label: 'first', items: [1, null, 3] }],
        ['y', { label: null, items: [] }],
        ['z', null],
      ]);
      const cases = [
        [map(inner), [new Map([['a', entries], ['b', null]]), null, new Map()]],
        [list(map(inner)), [[new Map([['a', entries]]), null], null, []]],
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
        assert.deepEqual(scanned, [...expected, ...expected], String(index));
        const selected = await dataset.take([4n, 0n, 2n, 3n], [0]);
        assert.deepEqual(Array.from(selected.getChildAt(0), plain),
          [expected[1], expected[0], expected[2], expected[0]], String(index));
      }
    } finally { await rm(directory, { recursive: true, force: true }); }
  });
}
