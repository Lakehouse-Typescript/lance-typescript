import assert from 'node:assert/strict';
import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Field, FixedSizeList, Int32, List, Map_, Schema, Struct, Table, Utf8, vectorFromArray } from 'apache-arrow';
import { createLanceDataset, LanceDataset, LanceFileReader } from '../dist/index.js';
import { writeLanceFile } from '../dist/file/writer.js';
import { NodeLanceStorage } from '../dist/node.js';
import { concatBytes as concat, encodeProtoBytes as bytes, encodeProtoUint as uint } from '../dist/protobuf/writer.js';

const empty = new Uint8Array();
const flat = (width) => bytes(1, uint(1, BigInt(width)));

function words(values, width) {
  const result = new Uint8Array(values.length * width / 8);
  const view = new DataView(result.buffer);
  values.forEach((value, index) => width === 32
    ? view.setInt32(index * 4, value, true) : view.setBigUint64(index * 8, BigInt(value), true));
  return result;
}

function validity(positions) {
  return concat([uint(1, 1n), bytes(2, positions.length ? flat(64) : bytes(3, empty)),
    uint(3, BigInt(positions.length))]);
}

function plain(value) {
  if (value === null || typeof value !== 'object') return value;
  if (typeof value.toJSON === 'function') return plain(value.toJSON());
  if (Array.isArray(value) || ArrayBuffer.isView(value) || typeof value[Symbol.iterator] === 'function') {
    return Array.from(value, plain);
  }
  return Object.fromEntries(Object.entries(value).map(([key, item]) => [key, plain(item)]));
}

test('scans and takes sparse Lists of Structs with structural FixedSizeLists', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-sparse-tensor-'));
  try {
    const root = join(directory, 'table');
    const storage = new NodeLanceStorage(root);
    const tensor = new FixedSizeList(2, new Field('item', new Int32(), true));
    const item = new Struct([new Field('tensor', tensor, true)]);
    const type = new List(new Field('item', item, true));
    const input = [[{ tensor: [10, null] }, null, { tensor: null }, { tensor: [20, 30] }], null, [],
      [{ tensor: [40, 50] }]];
    const vector = vectorFromArray(input, type);
    const expected = Array.from(vector, plain);
    const initial = await createLanceDataset(storage, new Table(new Schema([new Field('root', type, true)]),
      { root: vector }), { fileVersion: { major: 2, minor: 3 } });
    const path = initial.manifest.fragments[0].files[0].path;
    const reader = await LanceFileReader.open(await storage.open(`data/${path}`), { enableUnstableFileVersion23: true });
    const schema = reader.schema;
    await reader.file.close?.();

    const list = bytes(2, concat([uint(1, 5n), bytes(2, flat(64)), uint(3, 2n), bytes(4, flat(64)),
      bytes(5, validity([1]))]));
    const struct = bytes(1, validity([1]));
    const fixed = bytes(3, concat([uint(1, 2n), bytes(2, validity([2]))]));
    const leaf = bytes(1, validity([1]));
    const structure = bytes(1, bytes(2, concat([list, struct, fixed, leaf].map((layer) => bytes(1, layer)))));
    const values = bytes(2, bytes(2, concat([bytes(1, flat(32)), uint(3, 32n), uint(5, 5n), uint(6, 5n)])));
    const file = writeLanceFile({ schema, numRows: 4n, version: { major: 2, minor: 3 }, columns: [{ pages: [{
      numRows: 8n, priority: 0n, typeUrl: 'type.googleapis.com/lance.encodings23.PlanarLayout',
      encoding: concat([structure, values]), buffers: [words([10, 20, 30, 40, 50], 32), words([0, 3], 64),
        words([4, 1], 64), words([1], 64), words([1], 64), words([2], 64), words([1], 64)],
    }] }] });
    await writeFile(join(root, 'data', path), file);
    const dataset = await LanceDataset.open(storage, { enableUnstableFileVersion23: true });
    const scanned = [];
    for await (const batch of dataset.scanBatches([0], { batchSize: 2 })) {
      scanned.push(...Array.from(batch.getChildAt(0), plain));
    }
    assert.deepEqual(scanned, expected);
    const selected = await dataset.take([3, 0, 1, 0], [0]);
    assert.deepEqual(Array.from(selected.getChildAt(0), plain), [expected[3], expected[0], expected[1], expected[0]]);
  } finally { await rm(directory, { recursive: true, force: true }); }
});

test('round-trips FixedSizeLists in Maps and Lists of Maps', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-map-tensors-'));
  const field = (name, type, nullable = true) => new Field(name, type, nullable);
  const tensor = new FixedSizeList(2, field('item', new Int32()));
  const list = (type) => new List(field('item', type));
  const map = (type) => new Map_(field('entries', new Struct([
    field('key', new Utf8(), false), field('value', type),
  ]), false));
  const cases = [
    [map(tensor), [new Map([['a', [1, null]], ['b', null]]), null, new Map()]],
    [list(map(tensor)), [[new Map([['a', [1, null]]]), null], null, []]],
    [map(list(tensor)), [new Map([['a', [[1, null], null]]]), null, new Map()]],
    [list(map(list(tensor))), [[new Map([['a', [[1, null], null]]])], null, []]],
    [map(new Struct([field('tensor', tensor)])),
      [new Map([['a', { tensor: [1, null] }], ['b', null]]), null, new Map()]],
  ];
  try {
    for (const [index, [type, rows]] of cases.entries()) {
      const vector = vectorFromArray(rows, type);
      const expected = Array.from(vector, plain);
      const storage = new NodeLanceStorage(join(directory, String(index)));
      const dataset = await createLanceDataset(storage, new Table(new Schema([field('root', type)]), { root: vector }),
        { fileVersion: { major: 2, minor: 3 } });
      const scanned = [];
      for await (const batch of dataset.scanBatches([0], { batchSize: 2 })) {
        scanned.push(...Array.from(batch.getChildAt(0), plain));
      }
      assert.deepEqual(scanned, expected, String(index));
      const indices = [2, 0, 1, 0];
      const selected = await dataset.take(indices, [0]);
      assert.deepEqual(Array.from(selected.getChildAt(0), plain), indices.map((row) => expected[row]), String(index));
    }
  } finally { await rm(directory, { recursive: true, force: true }); }
});
