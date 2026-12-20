import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { zstdCompressSync, zstdDecompressSync } from 'node:zlib';
import { Field, FixedSizeList, Int32, List, Schema, Struct, Table, Uint64, Utf8, LargeBinary, vectorFromArray } from 'apache-arrow';
import { createLanceDataset } from '../dist/index.js';
import { LanceFileReader } from '../dist/file/reader.js';
import { decodePrimitiveColumnLevelsPage } from '../dist/file/primitive-reader.js';
import { writePrimitiveLanceFile } from '../dist/file/primitive-writer.js';
import { readProtoFields } from '../dist/protobuf/wire.js';
import { NodeLanceStorage } from '../dist/node.js';

async function collect(iterable) {
  const values = [];
  for await (const value of iterable) values.push(value);
  return values;
}

for (const minor of [1, 2]) {
  test(`compresses FullZip fixed-size lists in Lance 2.${minor}`, async () => {
    const type = 'fixed_size_list:int32:128';
    const values = Array.from({ length: 8 }, (_, row) =>
      Array.from({ length: 128 }, (_, col) => col % 11 === 0 ? null : row + col % 3));
    const metadata = new Map([['lance-encoding:compression', new TextEncoder().encode('zstd')]]);
    const file = writePrimitiveLanceFile({
      version: { major: 2, minor }, compressionEncoders: { zstd: zstdCompressSync },
      schema: { metadata: new Map(), fields: [{ id: 0, parentId: -1, name: 'tensor', logicalType: type,
        nullable: true, kind: 'leaf', metadata }] },
      columns: [{ fieldId: 0, values }],
    });
    const reader = await LanceFileReader.open(file, { compressionCodecs: { zstd: zstdDecompressSync } });
    const page = (await reader.readColumn(0)).pages[0];
    const fullZip = readProtoFields(readProtoFields(page.encoding.layoutPayload).find((field) => field.number === 3).bytes);
    const compression = fullZip.find((field) => field.number === 7).bytes;
    assert.equal(readProtoFields(compression)[0].number, 10);
    assert.deepEqual(await collect(reader.streamFixedSizeListColumn(0, type)), values);
  });
}

test('reads interleaved FullZip control words spanning two bytes', async () => {
  const structDepth = 23;
  const listDepth = 4;
  const field = (id, parentId, name, kind, logicalType) =>
    ({ id, parentId, name, kind, logicalType, nullable: true, metadata: new Map() });
  const fields = [field(0, -1, 'root', 'repeated', 'list')];
  for (let id = 1; id <= structDepth; id += 1) {
    fields.push(field(id, id - 1, id === 1 ? 'item' : 'child', 'parent', 'struct'));
  }
  for (let index = 0; index < listDepth; index += 1) {
    const id = structDepth + index + 1;
    fields.push(field(id, id - 1, index === 0 ? 'items' : 'item', 'repeated', 'list'));
  }
  const leaf = structDepth + listDepth + 1;
  fields.push(field(leaf, leaf - 1, 'item', 'leaf', 'int32'));
  const wrap = (depth, value) => {
    for (let index = depth; index > 0; index -= 1) value = { [index === structDepth ? 'items' : 'child']: value };
    return value;
  };
  const lists = (depth) => depth === 1 ? [null, 42] : [null, [], lists(depth - 1)];
  const row = Array.from({ length: structDepth }, (_, depth) => wrap(depth, null));
  row.push(wrap(structDepth, null), wrap(structDepth, []), wrap(structDepth, lists(listDepth)));
  const file = writePrimitiveLanceFile({ version: { major: 2, minor: 2 },
    schema: { fields, metadata: new Map() }, columns: [{ fieldId: 0, values: [row] }] });
  const reader = await LanceFileReader.open(file);
  const page = (await reader.readColumn(0)).pages[0];
  const fullZip = readProtoFields(readProtoFields(page.encoding.layoutPayload).find((item) => item.number === 3).bytes);
  const width = (tag) => Number(fullZip.find((item) => item.number === tag)?.integer ?? 0n);
  assert.ok(width(1) + width(2) > 8);
  const decoded = await decodePrimitiveColumnLevelsPage(reader, 0, 0, page, 'int32');
  assert.deepEqual(decoded.items.filter((item) => item.value !== undefined).map((item) => item.value), [null, 42]);
});

test('reads interleaved FullZip rows with 16-bit and 32-bit offsets', async () => {
  const field = (id, parentId, name, kind, logicalType, metadata = new Map()) =>
    ({ id, parentId, name, kind, logicalType, nullable: true, metadata });
  const fields = [
    field(0, -1, 'root', 'repeated', 'list'), field(1, 0, 'item', 'parent', 'struct'),
    field(2, 1, 'items', 'repeated', 'list'), field(3, 2, 'item', 'leaf', 'string',
      new Map([['lance-encoding:compression', new TextEncoder().encode('none')]])),
  ];
  const values = [[{ items: ['a'.repeat(300)] }], [{ items: ['b'.repeat(70000)] }]];
  const file = writePrimitiveLanceFile({ version: { major: 2, minor: 2 },
    schema: { fields, metadata: new Map() }, columns: [{ fieldId: 0, values }] });
  const reader = await LanceFileReader.open(file);
  const pages = (await reader.readColumn(0)).pages;
  assert.deepEqual(pages.map((page) => Number(page.buffers[1].length)), [4, 8]);
  for (const [index, page] of pages.entries()) {
    const decoded = await decodePrimitiveColumnLevelsPage(reader, 0, index, page, 'string');
    assert.deepEqual(decoded.items.map((item) => item.value), values[index][0].items);
  }
});

function plain(value) {
  if (value === null || typeof value !== 'object') return value;
  if (typeof value.toJSON === 'function') return plain(value.toJSON());
  if (Array.isArray(value) || ArrayBuffer.isView(value) || typeof value[Symbol.iterator] === 'function') {
    return Array.from(value, plain);
  }
  return Object.fromEntries(Object.entries(value).map(([key, item]) => [key, plain(item)]));
}

for (const minor of [1, 2]) {
  test(`compresses interleaved nested values in Lance 2.${minor}`, async () => {
    const field = (id, parentId, name, kind, logicalType, metadata = new Map()) =>
      ({ id, parentId, name, kind, logicalType, nullable: true, metadata });
    const metadata = new Map([['lance-encoding:compression', new TextEncoder().encode('zstd')]]);
    const fields = [
      field(0, -1, 'root', 'repeated', 'list'), field(1, 0, 'item', 'parent', 'struct'),
      field(2, 1, 'items', 'repeated', 'list'), field(3, 2, 'item', 'leaf', 'string', metadata),
    ];
    const first = 'abc'.repeat(1000);
    const second = 'xyz'.repeat(1000);
    const input = {
      version: { major: 2, minor }, schema: { fields, metadata: new Map() },
      columns: [{ fieldId: 0, values: [[{ items: [first, second] }, { items: [] }, null, { items: null }], null, []] }],
    };
    assert.throws(() => writePrimitiveLanceFile(input), { lanceCode: 'UNSUPPORTED_FEATURE', message: /compression encoder/u });
    const file = writePrimitiveLanceFile({ ...input, compressionEncoders: { zstd: zstdCompressSync } });
    const reader = await LanceFileReader.open(file, { compressionCodecs: { zstd: zstdDecompressSync } });
    const pages = (await reader.readColumn(0)).pages;
    const fullZip = readProtoFields(readProtoFields(pages[0].encoding.layoutPayload).find((item) => item.number === 3).bytes);
    assert.equal(readProtoFields(fullZip.find((item) => item.number === 7).bytes)[0].number, 10);
    const decoded = [];
    for (const [index, page] of pages.entries()) {
      decoded.push((await decodePrimitiveColumnLevelsPage(reader, 0, index, page, 'string')).items.map((item) => item.value ?? null));
    }
    assert.deepEqual(decoded, [[first, second, null, null, null], [null], [null]]);
  });

  test(`reads FullZip variable values and large tensors in Lance 2.${minor}`, async () => {
    const cases = [
      ['string', ['', null, 'é'.repeat(128), 'x'.repeat(65536), 'last']],
      ['large_binary', [new Uint8Array(), Uint8Array.of(0, 255), null, new Uint8Array(70000).fill(42), Uint8Array.of(1)]],
      ['fixed_size_list:int32:128', Array.from({ length: 5 }, (_, row) =>
        Array.from({ length: 128 }, (_, column) => (row + column) % 19 === 0 ? null : row * 128 + column))],
      ['fixed_size_list:fixed_size_list:float:16:8', Array.from({ length: 5 }, (_, row) =>
        Array.from({ length: 8 }, (_, group) => (row + group) % 5 === 0 ? null :
          Array.from({ length: 16 }, (_, column) => column % 7 === 0 ? null : Math.fround(row + group + column / 10))))],
    ];
    const file = writePrimitiveLanceFile({
      version: { major: 2, minor },
      schema: { metadata: new Map(), fields: cases.map(([logicalType], id) => ({
        id, parentId: -1, name: `value_${id}`, logicalType, nullable: true, kind: 'leaf', metadata: new Map(),
      })) },
      columns: cases.map(([, values], fieldId) => ({ fieldId, values })),
    });
    const reader = await LanceFileReader.open(file);
    for (const [index, [type, expected]] of cases.entries()) {
      const values = type.startsWith('fixed_size_list:')
        ? reader.streamFixedSizeListColumn(index, type) : reader.streamPrimitiveColumn(index, type);
      assert.deepEqual(await collect(values), expected, type);
    }
  });
}

test('reads packed structs and interleaved nested blobs in Lance 2.2', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-fullzip-'));
  try {
    const tensor = new FixedSizeList(4, new Field('item', new Int32(), true));
    const packedType = new Struct([
      new Field('label', new Utf8(), false), new Field('tensor', tensor, false),
    ]);
    const blobType = new Struct([
      new Field('data', new LargeBinary(), true), new Field('uri', new Utf8(), true),
      new Field('position', new Uint64(), true), new Field('size', new Uint64(), true),
    ]);
    const blobField = new Field('item', blobType, true, new Map([
      ['ARROW:extension:name', 'lance.blob.v2'], ['lance-encoding:blob-inline-size-threshold', '2'],
    ]));
    const blobList = new List(new Field('item', new List(blobField), true));
    const fields = [
      new Field('packed', packedType, true, new Map([['lance-encoding:packed', 'true']])),
      new Field('blobs', blobList, true),
    ];
    const packed = [{ label: 'first', tensor: [1, null, 3, 4] }, null, { label: 'last', tensor: [5, 6, 7, 8] }];
    const blob = (...bytes) => ({ data: Uint8Array.of(...bytes), uri: null, position: null, size: null });
    const blobs = [[[blob(1), null], [blob(2, 3, 4)]], null, [[], [blob(5, 6)]]];
    const table = new Table(new Schema(fields), {
      packed: vectorFromArray(packed, packedType), blobs: vectorFromArray(blobs, blobList),
    });
    const dataset = await createLanceDataset(new NodeLanceStorage(directory), table, { fileVersion: { major: 2, minor: 2 } });
    const rootIds = dataset.schema.filter((field) => field.parentId === -1).map((field) => field.id);
    const actual = [];
    for await (const batch of dataset.scanBatches(rootIds, { batchSize: 2 })) actual.push(...Array.from(batch, plain));
    assert.deepEqual(actual, [
      { packed: { label: 'first', tensor: [1, null, 3, 4] }, blobs: [[[1], null], [[2, 3, 4]]], },
      { packed: null, blobs: null },
      { packed: { label: 'last', tensor: [5, 6, 7, 8] }, blobs: [[], [[5, 6]]], },
    ]);
  } finally { await rm(directory, { recursive: true, force: true }); }
});
