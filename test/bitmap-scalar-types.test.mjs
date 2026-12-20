import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Binary, Bool, Field, Float64, Int32, Int64, Schema, Table, Utf8, tableFromArrays, vectorFromArray } from 'apache-arrow';
import { appendLanceDataset, createLanceBitmapIndex, createLanceDataset, deleteLanceRows, LanceDataset } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';
import { LanceFileReader } from '../dist/file/reader.js';
import { buildLanceBitmapIndexSegment } from '../dist/table/bitmap-index.js';
import { parseLanceRowAddrTreeMap } from '../dist/table/row-addr-tree-map.js';
import { readLanceBitmapCandidateIntervals } from '../dist/table/bitmap-query.js';

const types = {
  id: new Int32(), flag: new Bool(), count: new Int64(), text: new Utf8(), bytes: new Binary(), score: new Float64(),
};

function table(columns) {
  return tableFromArrays(Object.fromEntries(Object.entries(columns).map(([name, values]) =>
    [name, vectorFromArray(values, types[name])])));
}

async function matchingIds(dataset, predicate) {
  const id = dataset.schema.find((field) => field.name === 'id').id;
  const ids = [];
  for await (const batch of dataset.scanBatches([id], { predicate, batchSize: 2 })) {
    ids.push(...batch.getChildAt(0));
  }
  return ids;
}

test('uses bitmap indexes for boolean, integer, text, binary, and floating keys', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-bitmap-scalars-'));
  try {
    const storage = new NodeLanceStorage(join(directory, 'table'));
    const initial = await createLanceDataset(storage, table({
      id: [1, 2, 3, 4], flag: [true, false, true, null], count: [5n, -2n, 5n, null],
      text: ['é', 'a', 'é', null], bytes: [Uint8Array.of(0, 255), Uint8Array.of(1), Uint8Array.of(0, 255), null],
      score: [0, -2, 0, null],
    }));
    await appendLanceDataset(storage, table({
      id: [5, 6], flag: [false, true], count: [9n, 5n], text: ['z', 'é'],
      bytes: [Uint8Array.of(2), Uint8Array.of(0, 255)], score: [4, 0],
    }));
    const field = (name) => initial.schema.find((entry) => entry.name === name).id;
    const cases = [
      ['flag', 'bool', true, [1, 3, 6]],
      ['count', 'int64', 5n, [1, 3, 6]],
      ['text', 'string', 'é', [1, 3, 6]],
      ['bytes', 'binary', Uint8Array.of(0, 255), [1, 3, 6]],
      ['score', 'double', 0, [1, 3, 6]],
    ];
    let indexed;
    for (const [name] of cases) indexed = await createLanceBitmapIndex(storage, field(name));
    for (const [name, logicalType, value, expected] of cases) {
      const predicate = { fieldId: field(name), operator: 'eq', value };
      const intervals = await readLanceBitmapCandidateIntervals(indexed, predicate, logicalType);
      assert.deepEqual(intervals, new Map([
        [0n, [{ start: 0n, end: 1n }, { start: 2n, end: 3n }]],
        [1n, [{ start: 1n, end: 2n }]],
      ]));
      assert.deepEqual(await matchingIds(indexed, predicate), expected);
      assert.deepEqual(await matchingIds(indexed, { fieldId: field(name), operator: 'isNull' }), [4]);
    }
    await appendLanceDataset(storage, table({
      id: [7, 8], flag: [true, null], count: [5n, null], text: ['é', null],
      bytes: [Uint8Array.of(0, 255), null], score: [0, null],
    }));
    const current = await deleteLanceRows(storage, [{ fragmentId: 0n, rowOffsets: [0] }]);
    for (const [name, , value] of cases) {
      assert.deepEqual(await matchingIds(current, { fieldId: field(name), operator: 'in', values: [value] }), [3, 6, 7]);
      assert.deepEqual(await matchingIds(current, { fieldId: field(name), operator: 'isNull' }), [4, 8]);
    }
    assert.deepEqual(await matchingIds(current, { fieldId: field('count'), operator: 'gt', value: 5n }), [5]);
    assert.deepEqual(await matchingIds(current, { fieldId: field('text'), operator: 'lt', value: 'z' }), [2]);
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});

test('indexes missing nullable fields and validates required fragment mappings', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-bitmap-missing-'));
  try {
    const storage = new NodeLanceStorage(directory);
    const schema = new Schema([new Field('required', new Int32(), false), new Field('optional', new Int32(), true)]);
    const dataset = await createLanceDataset(storage, new Table(schema, {
      required: vectorFromArray([1, 2, 3], new Int32()), optional: vectorFromArray([4, 5, 6], new Int32()),
    }));
    const [required, optional] = dataset.schema;
    const fragment = dataset.manifest.fragments[0];
    const view = (files) => LanceDataset.createWriterView(dataset, { ...dataset.manifest,
      fragments: [{ ...fragment, files }] });
    const input = { uuid: { text: '00000000-0000-0000-0000-000000000000', bytes: new Uint8Array(16) }, name: 'test' };
    const missing = view([]);
    await assert.rejects(() => buildLanceBitmapIndexSegment(storage, missing, required, input, {}),
      { lanceCode: 'CORRUPT_FILE', message: /no data for required field/ });
    await assert.rejects(() => buildLanceBitmapIndexSegment(storage, view([...fragment.files, ...fragment.files]), optional, input, {}),
      { lanceCode: 'CORRUPT_FILE', message: /more than once/ });
    const segment = await buildLanceBitmapIndexSegment(storage, missing, optional, input, {});
    const reader = await LanceFileReader.open(segment.fileContents);
    const keys = [];
    for await (const key of reader.streamPrimitiveColumn(0, 'int32')) keys.push(key);
    assert.deepEqual(keys, [null]);
    const bitmaps = [];
    for await (const bitmap of reader.streamPrimitiveColumn(1, 'binary')) bitmaps.push(bitmap);
    assert.deepEqual(parseLanceRowAddrTreeMap(bitmaps[0], new Set([0n]), new Map([[0n, 3n]])),
      new Map([[0n, [{ start: 0n, end: 3n }]]]));
  } finally { await rm(directory, { recursive: true, force: true }); }
});
