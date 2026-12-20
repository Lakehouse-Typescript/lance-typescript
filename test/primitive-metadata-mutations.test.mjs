import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { test } from 'node:test';
import { zstdCompressSync, zstdDecompressSync } from 'node:zlib';
import { LanceError } from '../dist/errors.js';
import { decodePrimitiveColumnLevelsPage } from '../dist/file/primitive-reader.js';
import { writePrimitiveLanceFile } from '../dist/file/primitive-writer.js';
import { LanceFileReader } from '../dist/file/reader.js';
import { planarIntegerFields, planarMessages, stableMessages } from './helpers/primitive-encoding-messages.mjs';
import { protobufMutations } from './helpers/protobuf-mutations.mjs';

const sequence = (length, value) => Array.from({ length }, (_, index) => value(index));
const field = (id, parentId, name, kind, logicalType, metadata = new Map()) =>
  ({ id, parentId, name, kind, logicalType, nullable: true, metadata });
const scalar = (type, values, settings = {}) => ({
  type, values, expected: values,
  fields: [field(0, -1, 'value', 'leaf', type, new Map(Object.entries(settings).map(([key, value]) =>
    [`lance-encoding:${key}`, new TextEncoder().encode(value)])))],
});
const planarScalar = (...args) => ({ ...scalar(...args), planarOnly: true });

function sparseTerms(type) {
  const words = Array.from({ length: 5 }, (_, index) => Array.from({ length: 5 }, (_, part) =>
    createHash('sha256').update(`${index}-${part}`).digest('hex')).join(''));
  const entries = type === 'string' ? words : words.map((word) => new TextEncoder().encode(word));
  const terms = Array.from({ length: 120 }, (_, index) => [entries[index % 5], null, entries[(index + 1) % 5]]);
  return {
    type, planarOnly: true, values: [terms.map((items) => ({ terms: items }))], expected: terms.flat(),
    fields: [field(0, -1, 'groups', 'repeated', 'list'), field(1, 0, 'item', 'parent', 'struct'),
      field(2, 1, 'terms', 'repeated', 'list'), field(3, 2, 'item', 'leaf', type,
        new Map([['lance-encoding:dict-size-ratio', new TextEncoder().encode('1')]]))],
  };
}

function bufferProbeOffsets(length) {
  const offsets = new Set();
  for (let index = 0; index < Math.min(length, 8); index += 1) {
    offsets.add(index);
    offsets.add(length - 1 - index);
  }
  for (let part = 1; part < 8; part += 1) offsets.add(Math.floor((length - 1) * part / 8));
  return [...offsets];
}

for (const minor of [1, 2, 3]) test(`validates Lance 2.${minor} page metadata and buffers after structured mutations`, async () => {
  const cases = [
    scalar('null', sequence(5, () => null)),
    scalar('bool', sequence(17, (i) => i % 5 === 0 ? null : i % 2 === 0)),
    scalar('int32', [0, -1, null, 1, 2]),
    scalar('int32', sequence(1025, (i) => i % 11 === 0 ? null : Math.floor(i / 3) % 17)),
    scalar('int32', sequence(1025, () => 42)),
    scalar('uint64', sequence(257, (i) => i % 13 === 0 ? null : BigInt(i % 5) << 40n)),
    scalar('float', sequence(257, (i) => i % 13 === 0 ? null : Math.fround(Math.sin(i / 3)))),
    scalar('double', sequence(1025, (i) => i % 11 === 0 ? null : Math.sin(i / 3)), { alp: 'on' }),
    scalar('double', sequence(1025, (i) => Math.sin(i / 3)), { compression: 'pcodec' }),
    scalar('float', sequence(1025, (i) => Math.fround(Math.sin(i / 3))), { bss: 'on' }),
    scalar('string', ['x', 'é', null, '', 'abc']),
    scalar('string', sequence(257, (i) => i % 11 === 0 ? null : `prefix-${i % 17}-value`),
      { 'dict-size-ratio': '1', compression: 'fsst' }),
    scalar('large_string', sequence(257, (i) => i % 11 === 0 ? null : `prefix-${i % 17}-value`),
      { compression: 'zstd' }),
    scalar('binary', sequence(9, (i) => i % 4 === 0 ? null : Uint8Array.of(i, 0, 255))),
    scalar('fixed_size_list:int32:2', sequence(7, (i) => i % 3 === 0 ? null : [i, i % 2 === 0 ? null : i + 1])),
    scalar('fixed_size_list:fixed_size_list:float:3:2', sequence(7, (i) => i % 3 === 0 ? null :
      [[i, i + 1, null], i % 2 === 0 ? null : [i + 2, i + 3, i + 4]])),
    planarScalar('fixed_size_list:int32:32', sequence(128, (i) => i % 41 === 0 ? null :
      sequence(32, (j) => (i % 7 * 16 + j) * 256))),
    planarScalar('fixed_size_list:int32:64', sequence(128, (i) => i % 41 === 0 ? null :
      sequence(64, (j) => Math.floor((j + i % 3) / 32) * 100000))),
    planarScalar('fixed_size_list:fixed_size_list:int32:8:4', sequence(128, (i) => i % 41 === 0 ? null :
      sequence(4, (j) => j === 2 && i % 3 === 0 ? null : sequence(8, (k) => i % 5 * 32 + j * 8 + k)))),
    planarScalar('fixed_size_list:float:32', sequence(128, (i) => i % 41 === 0 ? null :
      sequence(32, (j) => Math.fround(i % 9 * 0.1 + j * 0.01))),
    { bss: 'on', 'dict-size-ratio': '1', 'dict-values-compression': 'zstd' }),
    planarScalar('fixed_size_list:float:16', sequence(64, (i) =>
      sequence(16, (j) => Math.fround((i + j) / 100))), { compression: 'pcodec' }),
    sparseTerms('string'), sparseTerms('binary'),
    {
      type: 'int32', values: [[{ terms: [1, null, 2] }, { terms: [] }, null, { terms: null }, { terms: [3] }]],
      expected: [1, null, 2, 3],
      fields: [field(0, -1, 'groups', 'repeated', 'list'), field(1, 0, 'item', 'parent', 'struct'),
        field(2, 1, 'terms', 'repeated', 'list'), field(3, 2, 'item', 'leaf', 'int32')],
    },
  ];

  for (const { type, values, expected, fields, planarOnly } of cases) {
    const metadata = fields[0].metadata;
    if (minor < 3 && (planarOnly || type === 'null' || fields.length > 1 || metadata.has('lance-encoding:alp') ||
        metadata.has('lance-encoding:bss') ||
        new TextDecoder().decode(metadata.get('lance-encoding:compression')) === 'pcodec')) continue;
    const file = writePrimitiveLanceFile({ version: { major: 2, minor },
      schema: { fields, metadata: new Map() }, columns: [{ fieldId: 0, values }],
      compressionEncoders: { zstd: zstdCompressSync } });
    const reader = await LanceFileReader.open(file, { enableUnstableFileVersion23: minor === 3, compressionCodecs: {
      zstd: (data, _size, maxOutputLength) => zstdDecompressSync(data,
        maxOutputLength === undefined ? {} : { maxOutputLength }),
    } });
    const page = (await reader.readColumn(0)).pages[0];
    const buffers = await reader.readPageBuffers(0, 0);
    const source = { version: reader.version, materializedPageRowCount: reader.materializedPageRowCount.bind(reader),
      decompressBuffer: reader.decompressBuffer.bind(reader), readPageBuffers: async () => buffers };
    const decode = (inputPage, inputBuffers) => decodePrimitiveColumnLevelsPage(
      { ...source, readPageBuffers: async () => inputBuffers }, 0, 0, inputPage, type);
    const original = await decode(page, buffers);
    assert.deepEqual(original.items.map((item) => item.value ?? null), expected, type);

    async function check(inputPage, inputBuffers, context = type) {
      let decoded;
      try {
        decoded = await decode(inputPage, inputBuffers);
      } catch (error) {
        assert.ok(error instanceof LanceError && ['CORRUPT_FILE', 'UNSUPPORTED_FEATURE', 'UNSUPPORTED_VERSION']
          .includes(error.lanceCode), `${context} returned ${error.name} ${error.message}`);
        return;
      }
      assert.equal(decoded.numRows, page.numRows, context);
      if (decoded.sparseStructure !== undefined) {
        assert.equal(decoded.items.length, decoded.sparseStructure.terminalDomainSize, context);
      } else if (!decoded.layers.some((layer) => [2, 4, 5, 6].includes(layer))) {
        assert.equal(decoded.items.length, Number(page.numRows), context);
      }
      for (const item of decoded.items) {
        assert.ok(Number.isSafeInteger(item.repetitionLevel) && item.repetitionLevel >= 0, context);
        assert.ok(Number.isSafeInteger(item.definitionLevel) && item.definitionLevel >= 0, context);
      }
    }

    const root = minor === 3 ? 'PlanarLayout' : 'PageLayout';
    for (const layoutPayload of protobufMutations(
      page.encoding.layoutPayload, root, minor === 3 ? planarMessages : stableMessages,
      minor === 3 ? planarIntegerFields : {},
    )) {
      await check({ ...page, encoding: { ...page.encoding, layoutPayload } }, buffers);
    }
    for (const [index, buffer] of buffers.entries()) {
      if (buffer.length === 0) continue;
      const changes = [new Uint8Array(), buffer.subarray(0, buffer.length - 1)];
      for (const offset of bufferProbeOffsets(buffer.length)) {
        const flipped = buffer.slice();
        flipped[offset] ^= 1;
        changes.push(flipped);
      }
      for (const [probe, changed] of changes.entries()) {
        const changedBuffers = buffers.slice();
        changedBuffers[index] = changed;
        await check(page, changedBuffers, `${type}, buffer ${index}, probe ${probe}`);
      }
    }
  }
});
