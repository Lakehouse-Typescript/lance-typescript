import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { LanceDataset } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';
import { LanceError } from '../dist/errors.js';
import { decodeFixedSizeListPage, decodeLegacyListPageRanges, decodePackedStructPage,
  decodePrimitivePage } from '../dist/file/primitive-reader.js';
import { LanceFileReader } from '../dist/file/reader.js';
import { protobufMutations } from './helpers/protobuf-mutations.mjs';

const messages = {
  Array: { 1: 'Flat', 2: 'Nullable', 3: 'FixedList', 4: 'List', 6: 'Binary', 7: 'Dictionary', 8: 'Fsst',
    9: 'Packed', 10: 'Bitpack', 11: 'FixedBinary', 12: 'Bitpack', 13: 'Constant', 14: 'Inline',
    15: 'OutOfLine', 19: 'Rle', 21: 'Bss' },
  Flat: { 2: 'Buffer', 3: 'Compression' }, Nullable: { 1: 'NonNull', 2: 'SomeNull' },
  NonNull: { 1: 'Array' }, SomeNull: { 1: 'Array', 2: 'Array' }, FixedList: { 2: 'Array' },
  List: { 1: 'Array' }, Binary: { 1: 'Array', 2: 'Array' }, Dictionary: { 1: 'Array', 2: 'Array' },
  Fsst: { 1: 'Array' }, Packed: { 1: 'Array', 2: 'Buffer' },
  Bitpack: { 3: 'Buffer' }, FixedBinary: { 1: 'Array' }, Buffer: {}, Compression: {}, Constant: {},
  Inline: {}, OutOfLine: {}, Rle: {}, Bss: {},
};

const fixtures = new URL('./fixtures/upstream-datasets/datasets/', import.meta.url);

for (const name of ['v2.0', 'v2.0-fixed', 'v2.0-fixed-lists', 'v2.0-lists', 'v2.0-packed',
  'v2.0-struct-list', 'v2.0-nullable-struct-schema']) {
  test(`validates mutated ${name} page encodings`, async () => {
    const directory = new URL(`${name}/`, fixtures);
    const dataset = await LanceDataset.open(new NodeLanceStorage(fileURLToPath(directory)));
    let checked = 0;
    for (const file of dataset.manifest.fragments[0].files) {
      const reader = await LanceFileReader.open(new Uint8Array(await readFile(new URL(`data/${file.path}`, directory))));
      for (const [index, id] of file.fieldIds.entries()) {
        const field = dataset.schema.find((candidate) => candidate.id === id);
        if (field.kind === 'parent' && field.name !== 'packed') continue;
        const column = file.columnIndices[index];
        const fields = dataset.schema.filter((child) => child.parentId === id)
          .map(({ name, logicalType, nullable }) => ({ name, logicalType, nullable }));
        const pages = (await reader.readColumn(column)).pages;
        for (const [pageIndex, page] of pages.entries()) {
          const buffers = await reader.readPageBuffers(column, pageIndex);
          const source = { version: reader.version, readPageBuffers: async () => buffers,
            readColumnBuffers: reader.readColumnBuffers.bind(reader), readGlobalBuffer: reader.readGlobalBuffer.bind(reader),
            decompressBuffer: reader.decompressBuffer.bind(reader) };
          const decode = async (layoutPayload) => {
            const changed = { ...page, encoding: { ...page.encoding, layoutPayload } };
            if (field.kind === 'parent') return decodePackedStructPage(source, column, pageIndex, changed, fields, field.nullable);
            if (field.kind === 'repeated') return decodeLegacyListPageRanges(source, column, pageIndex, changed);
            if (field.logicalType.startsWith('fixed_size_list:')) {
              return decodeFixedSizeListPage(source, column, pageIndex, changed, field.logicalType);
            }
            return decodePrimitivePage(source, column, pageIndex, changed, field.logicalType);
          };
          function check(result) {
            if (Array.isArray(result)) assert.equal(BigInt(result.length), page.numRows);
            else {
              assert.equal(result.numRows, page.numRows);
              assert.equal(BigInt(result.rows.length), page.numRows);
              let end = 0n;
              for (const row of result.rows) {
                assert.equal(row.start, end);
                assert.ok(row.end >= row.start && row.end <= result.numItems);
                end = row.end;
              }
              assert.equal(end, result.numItems);
            }
          }
          check(await decode(page.encoding.layoutPayload));
          for (const mutation of protobufMutations(page.encoding.layoutPayload, 'Array', messages)) {
            let result;
            try {
              result = await decode(mutation);
            } catch (error) {
              assert.ok(error instanceof LanceError && ['CORRUPT_FILE', 'UNSUPPORTED_FEATURE', 'UNSUPPORTED_VERSION']
                .includes(error.lanceCode), `${name} field ${id}: ${error.name} ${error.message}`);
              checked += 1;
              continue;
            }
            check(result);
            checked += 1;
          }
        }
      }
    }
    assert.ok(checked > 0);
  });
}
