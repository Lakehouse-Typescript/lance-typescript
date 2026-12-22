import assert from 'node:assert/strict';
import { test } from 'node:test';
import { zstdCompressSync, zstdDecompressSync } from 'node:zlib';
import { writePrimitiveLanceFile } from '../dist/file/primitive-writer.js';
import { LanceFileReader } from '../dist/file/reader.js';
import { readProtoFields } from '../dist/protobuf/wire.js';

const encoder = new TextEncoder();
const field = (bytes, tag) => readProtoFields(bytes).find((item) => item.number === tag);
const kind = (bytes) => readProtoFields(bytes)[0]?.number;

test('writes planar tensor dictionaries with varied leaf encodings', async () => {
  const cases = [
    ['fixed_size_list:int32:32', (i) => new Array(32).fill(i % 3 === 0 ? null : 42), [20]],
    ['fixed_size_list:int32:64', (i) => Array.from({ length: 64 }, (_, j) => i % 5 * 100 + Math.floor(j / 32) * 13), [8, 1]],
    ['fixed_size_list:int32:16', (i) => Array.from({ length: 16 }, (_, j) => (i % 7 * 16 + j) * 256), [20]],
    ['fixed_size_list:int32:16', (i) => Array.from({ length: 16 }, (_, j) => (i % 7 - 3) * 100 + j), [1, 9]],
    ['fixed_size_list:fixed_size_list:int32:8:4', (i) => Array.from({ length: 4 }, (_, j) =>
      j === 2 && i % 3 === 0 ? null : Array.from({ length: 8 }, (_, k) => i % 5 * 32 + j * 8 + k)), [11]],
    ['fixed_size_list:float:32', (i) => Array.from({ length: 32 }, (_, j) => Math.fround(i % 9 * 0.1 + j * 0.01)), [1]],
    ['fixed_size_list:bool:32', (i) => Array.from({ length: 32 }, (_, j) => (i % 5 + j) % 3 === 0), undefined],
    ['fixed_size_list:int32:32', (i) => Array.from({ length: 32 }, (_, j) => (j + i) % 11 === 0 ? null : i % 7 * 128 + j), [1, 9]],
  ];
  for (const [caseIndex, [logicalType, makeRow, expectedLeaf]] of cases.entries()) {
    const values = Array.from({ length: caseIndex === 7 ? 300 : 128 }, (_, i) => i % 41 === 0 ? null : makeRow(i));
    for (const compressed of [false, true]) {
      const metadata = compressed ? new Map([
        ['lance-encoding:dict-size-ratio', encoder.encode('1')],
        ['lance-encoding:dict-values-compression', encoder.encode('zstd')],
        ['lance-encoding:bss', encoder.encode('on')],
      ]) : new Map();
      metadata.set('lance-encoding:planar-codecs', encoder.encode('current'));
      const schema = { metadata: new Map(), fields: [
        { id: 0, parentId: -1, name: 'tensor', kind: 'leaf', nullable: true, logicalType, metadata },
      ] };
      const file = writePrimitiveLanceFile({ schema, version: { major: 2, minor: 3 },
        columns: [{ fieldId: 0, values }], compressionEncoders: { zstd: zstdCompressSync } });
      const reader = await LanceFileReader.open(file, { enableUnstableFileVersion23: true,
        compressionCodecs: { zstd: (data, _size, maxOutputLength) =>
          zstdDecompressSync(data, maxOutputLength === undefined ? {} : { maxOutputLength }) } });
      const page = (await reader.readColumn(0)).pages[0];
      const plane = field(page.encoding.layoutPayload, 2).bytes;
      assert.equal(kind(plane), 1, logicalType);
      const chunked = field(plane, 1).bytes;
      const dictionary = field(chunked, 3)?.bytes;
      if (expectedLeaf === undefined) {
        assert.equal(kind(field(chunked, 1).bytes), 11, logicalType);
      } else {
        assert.ok(dictionary, logicalType);
        let encoding = dictionary;
        if (kind(encoding) === 10) encoding = field(field(encoding, 10).bytes, 3).bytes;
        assert.equal(kind(encoding), 11, logicalType);
        assert.ok(expectedLeaf.includes(kind(field(field(encoding, 11).bytes, 2).bytes)), logicalType);
      }
      const decoded = [];
      for await (const value of reader.streamFixedSizeListColumn(0, logicalType)) decoded.push(value);
      assert.deepEqual(decoded, values, logicalType);
    }
  }
});

test('round trips constant and null tensor leaves with nullable rows', async () => {
  for (const [logicalType, makeRow] of [
    ['fixed_size_list:int32:32', () => new Array(32).fill(42)],
    ['fixed_size_list:bool:32', () => new Array(32).fill(true)],
    ['fixed_size_list:int32:32', () => new Array(32).fill(null)],
    ['fixed_size_list:fixed_size_list:int32:8:4', (index) =>
      Array.from({ length: 4 }, (_, child) => child === index % 4 ? null : new Array(8).fill(null))],
  ]) {
    const values = Array.from({ length: 128 }, (_, index) => index % 19 === 0 ? null : makeRow(index));
    const schema = { metadata: new Map(), fields: [
      { id: 0, parentId: -1, name: 'tensor', kind: 'leaf', nullable: true, logicalType, metadata: new Map() },
    ] };
    const file = writePrimitiveLanceFile({ schema, version: { major: 2, minor: 3 }, columns: [{ fieldId: 0, values }] });
    const reader = await LanceFileReader.open(file, { enableUnstableFileVersion23: true });
    const decoded = [];
    for await (const value of reader.streamFixedSizeListColumn(0, logicalType)) decoded.push(value);
    assert.deepEqual(decoded, values, logicalType);
  }
});

test('round-trips repeated tensor values in a dictionary', async () => {
  const logicalType = 'fixed_size_list:int32:320';
  const values = Array.from({ length: 100 }, (_, row) =>
    Array.from({ length: 320 }, (_, index) => (index < 280 ? 1000 : 2000) + row % 7));
  const schema = { metadata: new Map(), fields: [
    { id: 0, parentId: -1, name: 'tensor', kind: 'leaf', nullable: false, logicalType,
      metadata: new Map([['lance-encoding:planar-codecs', encoder.encode('current')]]) },
  ] };
  const file = writePrimitiveLanceFile({
    schema, version: { major: 2, minor: 3 }, columns: [{ fieldId: 0, values }],
  });
  const reader = await LanceFileReader.open(file, { enableUnstableFileVersion23: true });
  const page = (await reader.readColumn(0)).pages[0];
  const plane = field(page.encoding.layoutPayload, 2).bytes;
  const dictionary = field(field(plane, 1).bytes, 3).bytes;
  const leaf = field(field(dictionary, 11).bytes, 2).bytes;
  assert.ok([1, 3, 4, 5, 8, 9, 16, 20].includes(kind(leaf)));
  const decoded = [];
  for await (const value of reader.streamFixedSizeListColumn(0, logicalType)) decoded.push(value);
  assert.deepEqual(decoded, values);
});
