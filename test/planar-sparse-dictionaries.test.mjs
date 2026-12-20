import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { test } from 'node:test';
import { zstdCompressSync, zstdDecompressSync } from 'node:zlib';
import { decompressLanceBuffer } from '../dist/file/compression.js';
import { decodePrimitiveColumnLevelsPage } from '../dist/file/primitive-reader.js';
import { writePrimitiveLanceFile } from '../dist/file/primitive-writer.js';
import { LanceFileReader } from '../dist/file/reader.js';
import { readProtoFields } from '../dist/protobuf/wire.js';

const encoder = new TextEncoder();
const metadata = (settings) => new Map(Object.entries(settings).map(([key, value]) =>
  [`lance-encoding:${key}`, encoder.encode(value)]));
const field = (id, parentId, name, kind, logicalType, metadata = new Map()) =>
  ({ id, parentId, name, kind, logicalType, metadata, nullable: true });

async function roundTrip(type, values, settings) {
  const fields = [
    field(0, -1, 'groups', 'repeated', 'list'), field(1, 0, 'item', 'parent', 'struct'),
    field(2, 1, 'terms', 'repeated', 'list'), field(3, 2, 'item', 'leaf', type, metadata(settings)),
  ];
  const file = writePrimitiveLanceFile({ version: { major: 2, minor: 3 }, schema: { fields, metadata: new Map() },
    columns: [{ fieldId: 0, values }], compressionEncoders: { zstd: zstdCompressSync } });
  const reader = await LanceFileReader.open(file, { enableUnstableFileVersion23: true,
    compressionCodecs: { zstd: (data, _size, maxOutputLength) =>
      zstdDecompressSync(data, maxOutputLength === undefined ? {} : { maxOutputLength }) } });
  const pages = (await reader.readColumn(0)).pages;
  const decoded = [];
  const kinds = [];
  const structures = [];
  const codecs = [];
  for (const [index, page] of pages.entries()) {
    const layout = readProtoFields(page.encoding.layoutPayload);
    structures.push(readProtoFields(layout.find((entry) => entry.number === 1).bytes)[0].number);
    const plane = readProtoFields(layout.find((entry) => entry.number === 2).bytes)[0];
    if (plane.number === 1 || plane.number === 2) {
      const levels = readProtoFields(plane.bytes).find((entry) => entry.number === 2);
      assert.equal(levels !== undefined, structures.at(-1) === 1, 'levels match the structural plane');
    }
    if (plane.number === 1) {
      const descriptor = readProtoFields(plane.bytes);
      assert.ok(descriptor.find((entry) => entry.number === 5)?.integer > 0n, 'chunk buffer count');
      assert.ok(descriptor.find((entry) => entry.number === 6), 'chunk item count');
    }
    if (plane.number === 5) {
      const items = readProtoFields(plane.bytes).find((entry) => entry.number === 2).bytes;
      assert.equal(readProtoFields(items).some((entry) => entry.number === 2), false, 'indexed items have no levels');
    }
    kinds.push(plane.number);
    const compression = plane.number === 1 || plane.number === 2
      ? readProtoFields(plane.bytes).find((entry) => entry.number === 1)?.bytes : undefined;
    codecs.push(compression === undefined ? undefined : readProtoFields(compression)[0]?.number);
    const result = await decodePrimitiveColumnLevelsPage(reader, 0, index, page, type);
    decoded.push(...result.items.map((item) => item.value));
  }
  return { decoded, kinds, structures, codecs };
}

test('writes sparse Indexed strings and binary values under Lists of Structs', async () => {
  const dictionary = Array.from({ length: 5 }, (_, i) => Array.from({ length: 5 }, (_, j) =>
    createHash('sha256').update(`${i}-${j}`).digest('hex')).join(''));
  for (const type of ['string', 'binary']) {
    const entries = dictionary.map((value) => type === 'string' ? value : encoder.encode(value));
    const terms = Array.from({ length: 120 }, (_, i) => [entries[i % 5], null, entries[(i + 1) % 5]]);
    const values = [terms.map((items) => ({ terms: items }))];
    for (const compression of [undefined, 'none', 'zstd']) {
      const result = await roundTrip(type, values, {
        ...(compression === undefined ? {} : { compression }), 'dict-size-ratio': '1',
      });
      assert.deepEqual(result.kinds, compression === 'zstd' ? [1] : [5]);
      assert.deepEqual(result.decoded, terms.flat());
    }
    const unindexed = await roundTrip(type, values, { compression: 'none', 'dict-size-ratio': '0' });
    assert.notDeepEqual(unindexed.kinds, [5]);
    assert.deepEqual(unindexed.structures, [1]);
    assert.deepEqual(unindexed.codecs, [6]);
    assert.deepEqual(unindexed.decoded, terms.flat());
  }
});

test('writes dense repeated variable values with General compression', async () => {
  const terms = Array.from({ length: 3 }, (_, i) => ['abc'.repeat(10) + (i % 3), 'z'.repeat(35) + (i % 5)]);
  const result = await roundTrip('string', [terms.map((items) => ({ terms: items }))], {
    compression: 'zstd', 'dict-size-ratio': '0',
  });
  assert.deepEqual(result.structures, [1]);
  assert.deepEqual(result.kinds, [2]);
  assert.deepEqual(result.codecs, [10]);
  assert.deepEqual(result.decoded, terms.flat());
});

test('writes Pcodec values in sparse nested Lists', async () => {
  for (const type of ['float', 'double']) {
    const terms = Array.from({ length: 1025 }, (_, index) => index % 37 === 0 ? null :
      type === 'float' ? Math.fround(Math.sin(index / 19)) : Math.sin(index / 19));
    const result = await roundTrip(type, [[{ terms }]], { compression: 'pcodec', 'compression-level': '4' });
    assert.deepEqual(result.kinds, [1]);
    assert.deepEqual(result.codecs, [18]);
    assert.deepEqual(result.decoded, terms);
  }
});

test('round-trips ALP float candidates in sparse nested Lists', async () => {
  for (const type of ['float', 'double']) {
    const terms = Array.from({ length: 1025 }, (_, index) => {
      if (index % 29 === 0) return null;
      const value = ((index * 17) % 1009) / 100;
      return type === 'float' ? Math.fround(value) : value;
    });
    const result = await roundTrip(type, [[{ terms }]], { alp: 'on', compression: 'zstd' });
    assert.deepEqual(result.decoded, terms, type);
    assert.ok(result.codecs.some((codec) => codec === 17 || codec === 10), type);
  }
});

test('writes Pcodec tensors in nested Lists', async () => {
  const tensors = Array.from({ length: 256 }, (_, index) => ({
    tensor: index % 17 === 0 ? null :
      Array.from({ length: 4 }, (_, item) => Math.fround(Math.sin(index / 19 + item))),
  }));
  const fields = [
    field(0, -1, 'groups', 'repeated', 'list'),
    field(1, 0, 'item', 'parent', 'struct'),
    field(2, 1, 'tensor', 'leaf', 'fixed_size_list:float:4',
      metadata({ compression: 'pcodec', 'compression-level': '4' })),
  ];
  const file = writePrimitiveLanceFile({ version: { major: 2, minor: 3 },
    schema: { fields, metadata: new Map() }, columns: [{ fieldId: 0, values: [tensors, null, []] }] });
  const reader = await LanceFileReader.open(file, { enableUnstableFileVersion23: true });
  const pages = (await reader.readColumn(0)).pages;
  const plane = readProtoFields(pages[0].encoding.layoutPayload).find((entry) => entry.number === 2).bytes;
  const chunked = readProtoFields(plane).find((entry) => entry.number === 1).bytes;
  const compression = readProtoFields(chunked).find((entry) => entry.number === 1).bytes;
  assert.equal(readProtoFields(compression)[0].number, 18);
  const decoded = await reader.decodePrimitiveColumnLevelsPage(0, 0, pages[0], 'fixed_size_list:float:4');
  assert.deepEqual(decoded.items.slice(0, tensors.length).map((item) => item.value),
    tensors.map((item) => item.tensor));
});

test('considers General compression for long sparse variable dictionaries', async () => {
  const entries = [`shared-${'abcd'.repeat(8192)}`, 'short', 'other'];
  const terms = Array.from({ length: 120 }, (_, index) => index === 0 ? entries[0] : entries[1 + index % 2]);
  const result = await roundTrip('string', [[{ terms }]], { 'dict-size-ratio': '1' });
  assert.deepEqual(result.decoded, terms);
});
