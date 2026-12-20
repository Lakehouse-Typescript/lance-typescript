import assert from 'node:assert/strict';
import { test } from 'node:test';
import { writePrimitiveLanceFile } from '../dist/file/primitive-writer.js';
import { LanceFileReader } from '../dist/file/reader.js';
import { lancePageLogicalRowCount } from '../dist/file/primitive-reader.js';
import { readProtoFields } from '../dist/protobuf/wire.js';

const field = (id, parentId, name, kind, logicalType, nullable) =>
  ({ id, parentId, name, kind, logicalType, nullable, metadata: new Map() });
const tag = (bytes, number) => readProtoFields(bytes).find((item) => item.number === number);
const layers = (page) => readProtoFields(tag(tag(page.encoding.layoutPayload, 1).bytes, 2).bytes)
  .map((layer) => readProtoFields(layer.bytes)[0]);

async function open(fields, values) {
  const file = writePrimitiveLanceFile({
    version: { major: 2, minor: 3 },
    schema: { fields, metadata: new Map() },
    columns: [{ fieldId: 0, values }],
  });
  return LanceFileReader.open(file, { enableUnstableFileVersion23: true });
}

test('writes map entries and primitive validity layers in schema order', async () => {
  const reader = await open([
    field(0, -1, 'map', 'repeated', 'map', true),
    field(1, 0, 'entries', 'parent', 'struct', false),
    field(2, 1, 'key', 'leaf', 'string', false),
    field(3, 1, 'value', 'parent', 'struct', true),
    field(4, 3, 'text', 'leaf', 'string', false),
  ], [[['a', { text: 'one' }], ['b', null], ['c', { text: 'two' }]], null, []]);
  const key = (await reader.readColumn(0)).pages[0];
  const value = (await reader.readColumn(1)).pages[0];
  assert.deepEqual(layers(key).map((layer) => layer.number), [2, 1, 1]);
  assert.deepEqual(layers(value).map((layer) => layer.number), [2, 1, 1, 1]);
  assert.ok(tag(layers(key)[0].bytes, 5));
  for (const page of [key, value]) {
    const zipped = tag(tag(page.encoding.layoutPayload, 2).bytes, 2).bytes;
    assert.equal(tag(zipped, 3), undefined);
    assert.equal(tag(zipped, 4).integer, 32n);
  }
});

test('writes validity for every Struct and primitive in a sparse path', async () => {
  const reader = await open([
    field(0, -1, 'outer', 'parent', 'struct', true),
    field(1, 0, 'inner', 'parent', 'struct', false),
    field(2, 1, 'number', 'leaf', 'int32', false),
  ], [{ inner: { number: 1 } }, null, { inner: { number: 2 } }]);
  const [page] = (await reader.readColumn(0)).pages;
  assert.deepEqual(layers(page).map((layer) => layer.number), [1, 1, 1]);
  const decoded = await reader.decodePrimitiveColumnLevelsPage(0, 0, page, 'int32');
  assert.equal(decoded.sparseStructure.layers[0].valid[1], false);
  assert.ok(decoded.sparseStructure.layers[1].valid.every(Boolean));
  assert.ok(decoded.sparseStructure.layers[2].valid.every(Boolean));
});

test('keeps nested FixedSizeLists in the value plane', async () => {
  const reader = await open([
    field(0, -1, 'list', 'repeated', 'list', true),
    field(1, 0, 'item', 'parent', 'struct', true),
    field(2, 1, 'tensor', 'leaf', 'fixed_size_list:int32:3', true),
  ], [[{ tensor: [1, 2, 3] }, null, { tensor: null }], null, []]);
  const pages = (await reader.readColumn(0)).pages;
  assert.deepEqual(pages.map((page) => page.numRows), [1n, 1n, 1n]);
  assert.deepEqual(pages.map(lancePageLogicalRowCount), [1n, 1n, 1n]);
  assert.ok(tag(layers(pages[0])[0].bytes, 5));
  const zipped = tag(tag(pages[0].encoding.layoutPayload, 2).bytes, 2).bytes;
  assert.ok(tag(tag(zipped, 1).bytes, 11));
  for (let index = 0; index < pages.length; index += 1) {
    const decoded = await reader.decodePrimitiveColumnLevelsPage(0, index, pages[index], 'fixed_size_list:int32:3');
    assert.equal(decoded.numRows, 1n);
    assert.equal(decoded.sparseStructure.outerDomainSize, 1);
  }
});

test('writes FixedSizeList pages in logical rows', async () => {
  const reader = await open([
    field(0, -1, 'struct', 'parent', 'struct', true),
    field(1, 0, 'tensor', 'leaf', 'fixed_size_list:int32:3', true),
  ], [{ tensor: [1, 2, 3] }, null, { tensor: null }]);
  const [page] = (await reader.readColumn(0)).pages;
  assert.equal(page.numRows, 3n);
  assert.equal(lancePageLogicalRowCount(page), 3n);
});

test('writes equivalent tuple and record Map entries under nullable Struct Lists', async () => {
  const fields = [
    field(0, -1, 'root', 'repeated', 'list', true),
    field(1, 0, 'item', 'parent', 'struct', true),
    field(2, 1, 'maps', 'repeated', 'map', true),
    field(3, 2, 'entries', 'parent', 'struct', false),
    field(4, 3, 'key', 'leaf', 'string', false),
    field(5, 3, 'value', 'leaf', 'int32', true),
  ];
  const tuples = [[{ maps: [['a', 2], ['b', null]] }, null], null, [], [{ maps: null }, { maps: [] }]];
  const records = tuples.map((row) => row?.map((item) => item === null ? null : {
    maps: item.maps?.map(([key, value]) => ({ key, value })) ?? null,
  }) ?? null);
  const results = [];
  for (const values of [tuples, records]) {
    const reader = await open(fields, values);
    const columns = [];
    for (const [index, leaf] of fields.filter((item) => item.kind === 'leaf').entries()) {
      const pages = [];
      for await (const page of reader.streamPrimitiveColumnLevels(index, leaf.logicalType)) {
        pages.push({ layers: page.sparseStructure.layers, values: page.items.map((item) => item.value) });
      }
      columns.push(pages);
    }
    results.push(columns);
  }
  assert.deepEqual(results[0], results[1]);
  assert.deepEqual(results[0][0].flatMap((page) => page.values), ['a', 'b']);
  assert.deepEqual(results[0][1].flatMap((page) => page.values), [2, null]);
});
