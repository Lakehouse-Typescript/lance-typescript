import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { join } from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { zstdDecompressSync } from 'node:zlib';
import { LanceDataset } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';
import { LanceError } from '../dist/errors.js';
import { decodePrimitiveColumnLevelsPage } from '../dist/file/primitive-reader.js';
import { LanceFileReader } from '../dist/file/reader.js';
import { decodeLz4Block } from './helpers/lz4.mjs';
import { planarMessages, stableMessages } from './helpers/primitive-encoding-messages.mjs';
import { protobufMutations } from './helpers/protobuf-mutations.mjs';

function decodeCompressed(decode) {
  return (...args) => {
    try { return decode(...args); }
    catch (cause) { throw new LanceError('CORRUPT_FILE', 'Invalid compressed page', { cause }); }
  };
}

for (const name of ['v2.1-complex', 'v2.1-constant-tensors', 'v2.1-fixed', 'v2.1-null-struct', 'v2.1-null-tensors',
  'v2.1-temporal', 'v2.2-complex', 'v2.2-constant-levels', 'v2.2-constant-tensors', 'v2.2-fixed', 'v2.2-jsonb',
  'v2.2-masked-fields', 'v2.2-masked-list', 'v2.2-masked-struct', 'v2.2-nested', 'v2.2-nested-maps',
  'v2.2-null-struct', 'v2.2-null-tensors', 'v2.2-rle', 'v2.2-shapes', 'v2.2-temporal', 'v2.3-empty-lists',
  'v2.3-masked-fixed', 'v2.3-masked-struct', 'v2.3-planar', 'v2.3-shapes', 'v2.3-temporal']) {
  test(`validates mutated upstream ${name} page metadata`, async () => {
    const directory = fileURLToPath(new URL(`./fixtures/upstream-datasets/datasets/${name}/`, import.meta.url));
    const dataset = await LanceDataset.open(new NodeLanceStorage(directory), { enableUnstableFileVersion23: true });
    let checked = 0;
    for (const fragment of dataset.manifest.fragments) {
      for (const file of fragment.files) {
        const reader = await LanceFileReader.open(await readFile(join(directory, 'data', file.path)), {
          enableUnstableFileVersion23: true,
          compressionCodecs: { lz4: decodeCompressed(decodeLz4Block), zstd: decodeCompressed((bytes, _expected, limit) =>
            zstdDecompressSync(bytes, limit === undefined ? {} : { maxOutputLength: limit })) },
        });
        for (const [index, id] of file.fieldIds.entries()) {
          const field = dataset.schema.find((entry) => entry.id === id);
          const column = file.columnIndices[index];
          if (field?.kind !== 'leaf' || column < 0) continue;
          const pages = (await reader.readColumn(column)).pages;
          for (const [pageIndex, page] of pages.entries()) {
            const buffers = await reader.readPageBuffers(column, pageIndex);
            const source = { version: reader.version, materializedPageRowCount: reader.materializedPageRowCount.bind(reader),
              decompressBuffer: reader.decompressBuffer.bind(reader) };
            const decode = (input, pageBuffers = buffers) => decodePrimitiveColumnLevelsPage({ ...source,
              readPageBuffers: async () => pageBuffers }, column, pageIndex, input, field.logicalType);
            assert.equal((await decode(page)).numRows, page.numRows);
            async function check(input, pageBuffers = buffers) {
              let decoded;
              try {
                decoded = await decode(input, pageBuffers);
              } catch (error) {
                assert.ok(error instanceof LanceError && ['CORRUPT_FILE', 'UNSUPPORTED_FEATURE', 'UNSUPPORTED_VERSION']
                  .includes(error.lanceCode), `${name} ${field.name}: ${error.name} ${error.message}`);
              }
              if (decoded !== undefined) {
                assert.equal(decoded.numRows, page.numRows);
                if (decoded.sparseStructure !== undefined) {
                  assert.equal(decoded.items.length, decoded.sparseStructure.terminalDomainSize);
                }
              }
              checked += 1;
            }
            const planar = reader.version.minor === 3;
            for (const payload of protobufMutations(page.encoding.layoutPayload,
              planar ? 'PlanarLayout' : 'PageLayout', planar ? planarMessages : stableMessages)) {
              await check({ ...page, encoding: { ...page.encoding, layoutPayload: payload } });
            }
            for (const [index, buffer] of buffers.entries()) {
              if (buffer.length === 0) continue;
              const changes = [...new Set([0, Math.floor(buffer.length / 2), buffer.length - 1])].map((offset) => {
                const changed = Uint8Array.from(buffer);
                changed[offset] ^= 1;
                return changed;
              });
              for (const replacement of [new Uint8Array(), buffer.subarray(0, Math.floor(buffer.length / 2)),
                buffer.subarray(0, buffer.length - 1), ...changes]) {
                const pageBuffers = [...buffers];
                pageBuffers[index] = replacement;
                await check(page, pageBuffers);
              }
            }
          }
        }
      }
    }
    assert.ok(checked > 0);
  });
}
