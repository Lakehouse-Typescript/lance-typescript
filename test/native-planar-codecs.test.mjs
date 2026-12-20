import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { test } from 'node:test';
import { zstdDecompressSync } from 'node:zlib';
import { LanceFileReader } from '../dist/file/reader.js';
import { readProtoFields } from '../dist/protobuf/wire.js';
import { decodeLz4Block } from './helpers/lz4.mjs';

const field = (data, tag) => readProtoFields(data).find((item) => item.number === tag);

for (const [name, type, expected] of [
  ['inline_integers', 'int32', (i) => i % 17 * 128],
  ['tensor_dictionary', 'fixed_size_list:int32:32', (i) =>
    Array.from({ length: 32 }, (_, j) => i % 7 * 100 + j)],
  ['nullable_tensor_dictionary', 'fixed_size_list:int32:32', (i) => i % 41 === 0 ? null :
    Array.from({ length: 32 }, (_, j) => i % 7 * 100 + j)],
]) {
  test(`reads Lance 15 planar ${name}`, async () => {
    const data = await readFile(new URL(`./fixtures/upstream-lance/v2_3_${name}.lance`, import.meta.url));
    const reader = await LanceFileReader.open(data, { enableUnstableFileVersion23: true,
      compressionCodecs: { lz4: decodeLz4Block, zstd: (bytes) => zstdDecompressSync(bytes) } });
    const layout = (await reader.readColumn(0)).pages[0].encoding.layoutPayload;
    const chunk = field(field(layout, 2).bytes, 1).bytes;
    assert.equal(field(field(chunk, 1).bytes, 5)?.number, 5);
    if (name !== 'inline_integers') assert.ok(field(chunk, 3));
    const values = type === 'int32'
      ? reader.streamPrimitiveColumn(0, type)
      : reader.streamFixedSizeListColumn(0, type);
    const actual = [];
    for await (const value of values) actual.push(value);
    assert.deepEqual(actual, Array.from({ length: 512 }, (_, index) => expected(index)));
  });
}
