import assert from 'node:assert/strict';
import { test } from 'node:test';
import { zstdCompressSync, zstdDecompressSync } from 'node:zlib';
import { writePrimitiveLanceFile } from '../dist/file/primitive-writer.js';
import { LanceFileReader } from '../dist/file/reader.js';
import { readProtoFields } from '../dist/protobuf/wire.js';

const field = (id, parentId, name, kind, logicalType, metadata = new Map()) =>
  ({ id, parentId, name, kind, logicalType, nullable: true, metadata });
const tag = (bytes, number) => readProtoFields(bytes).find((item) => item.number === number)?.bytes;
function leafKind(compression) {
  const node = readProtoFields(compression)[0];
  return node.number === 11 ? leafKind(tag(node.bytes, 2)) : node.number;
}

async function roundTrip(logicalType, tensors, compression) {
  const metadata = new Map([['lance-encoding:compression', new TextEncoder().encode(compression)]]);
  const fields = [field(0, -1, 'groups', 'repeated', 'list'), field(1, 0, 'item', 'parent', 'struct'),
    field(2, 1, 'tensor', 'leaf', logicalType, metadata)];
  const values = Array.from({ length: Math.ceil(tensors.length / 3) }, (_, index) =>
    index % 31 === 0 ? null : index % 37 === 0 ? [] :
      tensors.slice(index * 3, index * 3 + 3).map((tensor) => ({ tensor })));
  const file = writePrimitiveLanceFile({ version: { major: 2, minor: 3 }, schema: { fields, metadata: new Map() },
    columns: [{ fieldId: 0, values }],
    compressionEncoders: { zstd: zstdCompressSync } });
  const reader = await LanceFileReader.open(file, { enableUnstableFileVersion23: true, compressionCodecs: {
    zstd: (bytes, _size, maxOutputLength) => zstdDecompressSync(bytes,
      maxOutputLength === undefined ? {} : { maxOutputLength }),
  } });
  const pages = (await reader.readColumn(0)).pages;
  const items = [];
  for await (const page of reader.streamPrimitiveColumnLevels(0, logicalType)) {
    items.push(...page.items.map(({ repetitionLevel, definitionLevel, value }) =>
      ({ repetitionLevel, definitionLevel, value })));
  }
  assert.deepEqual(items.filter(({ value }) => value !== undefined).map(({ value }) => value),
    values.flatMap((group) => group === null ? [] : group.map(({ tensor }) => tensor)));
  const plane = tag(pages[0].encoding.layoutPayload, 2);
  const chunked = tag(plane, 1);
  return { items, pageCount: pages.length, leafKind: chunked === undefined ? undefined : leafKind(tag(chunked, 1)) };
}

test('round-trips compressed tensors in dense nested Lists', async () => {
  for (const [logicalType, make] of [
    ['fixed_size_list:int32:16', (row) => Array.from({ length: 16 }, (_, col) => (row % 11) * 100 + col)],
    ['fixed_size_list:fixed_size_list:float:4:2', (row) => Array.from({ length: 2 }, (_, part) =>
      Array.from({ length: 4 }, (_, col) => Math.fround(Math.sin(row / 11 + part + col))))],
  ]) {
    const tensors = Array.from({ length: 1200 }, (_, row) => row % 29 === 0 ? null : make(row));
    const plain = await roundTrip(logicalType, tensors, 'none');
    const compressed = await roundTrip(logicalType, tensors, 'zstd');
    assert.equal(plain.pageCount, 1);
    assert.equal(compressed.pageCount, 1);
    assert.deepEqual(compressed.items, plain.items, logicalType);
    assert.equal(compressed.leafKind, 10, logicalType);
  }
});
