import assert from 'node:assert/strict';
import { test } from 'node:test';
import { zstdCompressSync, zstdDecompressSync } from 'node:zlib';
import { compressLanceBuffer } from '../dist/file/compression.js';
import { createFsstEncoder } from '../dist/file/fsst.js';
import { LanceFileReader } from '../dist/file/reader.js';
import { writeLanceFile } from '../dist/file/writer.js';
import { concatBytes as concat, encodeProtoBytes as bytes, encodeProtoUint as uint } from '../dist/protobuf/writer.js';

const utf8 = new TextEncoder();
const flat = (width) => bytes(1, uint(1, BigInt(width)));
const variable = (width, compressed = false) => bytes(2, concat([
  bytes(1, flat(width)), ...(compressed ? [bytes(2, uint(1, 2n))] : []),
]));
const general = (child) => bytes(10, concat([bytes(1, uint(1, 2n)), bytes(3, child)]));
const fsst = (table, child) => bytes(6, concat([bytes(1, table), bytes(2, child)]));
const compress = (value) => compressLanceBuffer({ zstd: zstdCompressSync }, 'zstd', value);

async function read(type, encoding, values) {
  const width = type === 'large_string' ? 64 : 32;
  const frames = values.map((value) => {
    if (value === null) return Uint8Array.of(1);
    const prefix = new Uint8Array(1 + width / 8);
    const view = new DataView(prefix.buffer);
    if (width === 32) view.setUint32(1, value.length, true);
    else view.setBigUint64(1, BigInt(value.length), true);
    return concat([prefix, value]);
  });
  const offsets = [0];
  for (const frame of frames) offsets.push(offsets.at(-1) + frame.length);
  const descriptor = concat([uint(2, 1n), uint(4, BigInt(width)), uint(5, BigInt(values.length)),
    uint(6, BigInt(values.length)), bytes(7, encoding), uint(8, 3n)]);
  const schema = { metadata: new Map(), fields: [{ id: 0, parentId: -1, name: 'value',
    kind: 'leaf', logicalType: type, nullable: true, metadata: new Map() }] };
  const file = writeLanceFile({ schema, numRows: BigInt(values.length), version: { major: 2, minor: 2 },
    columns: [{ pages: [{ numRows: BigInt(values.length), priority: 0n,
      typeUrl: 'type.googleapis.com/lance.encodings21.PageLayout', encoding: bytes(3, descriptor),
      buffers: [concat(frames), Uint8Array.from(offsets)],
    }] }],
  });
  const reader = await LanceFileReader.open(file, { compressionCodecs: { zstd: zstdDecompressSync } });
  const output = [];
  for await (const value of reader.streamPrimitiveColumn(0, type)) output.push(value);
  return output;
}

test('reads FullZip variable values with FSST and general compression', async () => {
  const texts = ['shared prefix café', null, 'shared prefix forest'];
  const training = Array.from({ length: 100 }, (_, i) => utf8.encode(`shared prefix ${i % 5} café forest`));
  const encoder = createFsstEncoder(training);
  assert.ok(encoder);
  for (const type of ['string', 'large_string']) {
    const width = type === 'string' ? 32 : 64;
    for (const [encoding, transform] of [
      [general(variable(width)), compress],
      [fsst(encoder.symbolTable, variable(width)), (value) => encoder.encode(value)],
      [fsst(encoder.symbolTable, variable(width, true)), (value) => compress(encoder.encode(value))],
    ]) {
      const values = texts.map((text) => text === null ? null : transform(utf8.encode(text)));
      assert.deepEqual(await read(type, encoding, values), texts);
    }
  }
  const binary = Uint8Array.of(0, 255, 123);
  assert.deepEqual(await read('binary', fsst(encoder.symbolTable, variable(32)), [encoder.encode(binary)]), [binary]);
  await assert.rejects(() => read('string', fsst(encoder.symbolTable, variable(32)),
    [encoder.encode(Uint8Array.of(0xc3, 0x28))]), { lanceCode: 'CORRUPT_FILE' });
});

test('rejects incomplete and inconsistent FullZip variable encodings', async () => {
  const encoder = createFsstEncoder(Array.from({ length: 50 }, () => utf8.encode('repeated text')));
  assert.ok(encoder);
  for (const [encoding, code] of [
    [bytes(10, bytes(1, uint(1, 2n))), 'CORRUPT_FILE'],
    [bytes(2, new Uint8Array()), 'CORRUPT_FILE'],
    [bytes(6, bytes(1, encoder.symbolTable)), 'CORRUPT_FILE'],
    [fsst(encoder.symbolTable, flat(32)), 'UNSUPPORTED_FEATURE'],
    [fsst(new Uint8Array(4), variable(32)), 'CORRUPT_FILE'],
    [variable(64), 'CORRUPT_FILE'],
  ]) await assert.rejects(() => read('string', encoding, [utf8.encode('a')]), { lanceCode: code });
});
