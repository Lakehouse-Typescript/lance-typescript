import assert from 'node:assert/strict';
import { test } from 'node:test';
import { zstdCompressSync, zstdDecompressSync } from 'node:zlib';
import { writePrimitiveLanceFile } from '../dist/file/primitive-writer.js';
import { LanceFileReader } from '../dist/file/reader.js';
import { readProtoFields } from '../dist/protobuf/wire.js';

const tag = (bytes, number) => readProtoFields(bytes).find((field) => field.number === number);
const encoder = new TextEncoder();

async function writeColumn(type, values, mode) {
  const metadata = new Map(mode === undefined ? [] : [
    ['lance-encoding:planar-codecs', encoder.encode(mode)],
  ]);
  const schema = { metadata: new Map(), fields: [
    { id: 0, parentId: -1, name: 'value', kind: 'leaf', nullable: true, logicalType: type, metadata },
  ] };
  const reader = await LanceFileReader.open(writePrimitiveLanceFile({
    version: { major: 2, minor: 3 }, schema, columns: [{ fieldId: 0, values }],
  }), { enableUnstableFileVersion23: true });
  const page = (await reader.readColumn(0)).pages[0];
  assert.equal(page.encoding.layout, 'planar');
  return { reader, plane: tag(page.encoding.layoutPayload, 2).bytes };
}

test('selects release-compatible Planar codecs by default and supports current codecs by request', async () => {
  const values = Array.from({ length: 12_000 }, (_, index) => BigInt(index));
  for (const mode of [undefined, 'pylance-15', 'current']) {
    const { reader, plane } = await writeColumn('int64', values, mode);
    const chunked = tag(plane, 1).bytes;
    const compression = tag(chunked, 1).bytes;
    assert.equal(readProtoFields(compression)[0].number === 19, mode === 'current');
    const actual = [];
    for await (const value of reader.streamPrimitiveColumn(0, 'int64')) actual.push(value);
    assert.deepEqual(actual, values);
  }
  await assert.rejects(() => writeColumn('int64', values, 'invalid'), { lanceCode: 'INVALID_ARGUMENT' });
});

test('writes variable values with Planar pages', async () => {
  const values = ['abc', 'def', null, 'ghi'];
  const { reader } = await writeColumn('string', values);
  const actual = [];
  for await (const value of reader.streamPrimitiveColumn(0, 'string')) actual.push(value);
  assert.deepEqual(actual, values);
});

test('honors configured compression for release-compatible tensor pages', async () => {
  const type = 'fixed_size_list:int32:128';
  const values = Array.from({ length: 40 }, (_, row) =>
    row % 11 === 0 ? null : Array.from({ length: 128 }, (_, col) => col % 4 + row));
  const schema = { metadata: new Map(), fields: [
    { id: 0, parentId: -1, name: 'value', kind: 'leaf', nullable: true, logicalType: type,
      metadata: new Map([['lance-encoding:compression', encoder.encode('zstd')]]) },
  ] };
  const reader = await LanceFileReader.open(writePrimitiveLanceFile({
    version: { major: 2, minor: 3 }, schema, columns: [{ fieldId: 0, values }],
    compressionEncoders: { zstd: zstdCompressSync },
  }), { enableUnstableFileVersion23: true, compressionCodecs: { zstd: zstdDecompressSync } });
  const page = (await reader.readColumn(0)).pages[0];
  const zipped = tag(tag(page.encoding.layoutPayload, 2).bytes, 2).bytes;
  assert.equal(readProtoFields(tag(zipped, 1).bytes)[0].number, 10);
  const actual = [];
  for await (const value of reader.streamFixedSizeListColumn(0, type)) actual.push(value);
  assert.deepEqual(actual, values);
});
