import assert from 'node:assert/strict';
import { test } from 'node:test';
import { LanceError } from '../dist/errors.js';
import { decodeFixedSizeListPage } from '../dist/file/primitive-reader.js';
import { writePrimitiveLanceFile } from '../dist/file/primitive-writer.js';
import { LanceFileReader } from '../dist/file/reader.js';
import { concatBytes as concat, encodeProtoBytes as bytes, encodeProtoUint as uint } from '../dist/protobuf/writer.js';
import { planarMessages, stableMessages } from './helpers/primitive-encoding-messages.mjs';
import { protobufMutations } from './helpers/protobuf-mutations.mjs';

const type = 'fixed_size_list:int32:2';
const field = (id, parentId, name, kind, logicalType) => ({
  id, parentId, name, kind, logicalType, nullable: true, metadata: new Map(),
});

async function open(minor, nested = false) {
  const fields = nested
    ? [field(0, -1, 'root', 'parent', 'struct'), field(1, 0, 'tensor', 'leaf', type)]
    : [field(0, -1, 'tensor', 'leaf', type)];
  const values = nested ? [{ tensor: [1, null] }, null, { tensor: null }, { tensor: [3, 4] }]
    : [[1, null], null, [3, 4], [5, 6]];
  const file = writePrimitiveLanceFile({ version: { major: 2, minor },
    schema: { fields, metadata: new Map() }, columns: [{ fieldId: 0, values }] });
  const reader = await LanceFileReader.open(file, { enableUnstableFileVersion23: minor === 3 });
  const page = (await reader.readColumn(0)).pages[0];
  const buffers = await reader.readPageBuffers(0, 0);
  const source = { version: reader.version, materializedPageRowCount: reader.materializedPageRowCount.bind(reader),
    decompressBuffer: reader.decompressBuffer.bind(reader), readPageBuffers: async () => buffers };
  return { reader, page, buffers, source, values };
}

for (const minor of [1, 2, 3]) {
  test(`validates mutated FixedSizeList pages in Lance 2.${minor}`, async () => {
    const { page, buffers, source, values } = await open(minor);
    assert.deepEqual(await decodeFixedSizeListPage(source, 0, 0, page, type), values);
    async function check(changed, data) {
      let result;
      try {
        result = await decodeFixedSizeListPage({ ...source, readPageBuffers: async () => data }, 0, 0, changed, type);
      } catch (error) {
        assert.ok(error instanceof LanceError && ['CORRUPT_FILE', 'UNSUPPORTED_FEATURE', 'UNSUPPORTED_VERSION']
          .includes(error.lanceCode), `${error.name}: ${error.message}`);
        return;
      }
      assert.equal(result.length, Number(page.numRows));
      for (const value of result) assert.ok(value === null || Array.isArray(value) && value.length === 2);
    }
    for (const layoutPayload of protobufMutations(page.encoding.layoutPayload,
      minor === 3 ? 'PlanarLayout' : 'PageLayout', minor === 3 ? planarMessages : stableMessages)) {
      await check({ ...page, encoding: { ...page.encoding, layoutPayload } }, buffers);
    }
    for (const [index, buffer] of buffers.entries()) {
      if (buffer.length === 0) continue;
      const changed = buffers.slice();
      changed[index] = buffer.subarray(0, buffer.length - 1);
      await check(page, changed);
    }
  });
}

test('validates outer validity counts for sparse tensors', async () => {
  const { reader, page } = await open(3, true);
  for (const count of [-1, 0.5, NaN, 100]) {
    await assert.rejects(() => decodeFixedSizeListPage(reader, 0, 0, page, type,
      { outerValidityLayerCount: count }), { lanceCode: 'CORRUPT_FILE', message: /leading validity layers/ });
  }
  assert.deepEqual(await decodeFixedSizeListPage(reader, 0, 0, page, type), [[1, null], null, null, [3, 4]]);
});

test('reads sparse tensors with validity around and between dimensions', async () => {
  const flat = (width) => bytes(1, uint(1, BigInt(width)));
  const validity = (positions) => concat([uint(1, 1n), bytes(2, flat(64)), uint(3, BigInt(positions.length))]);
  const fixed = (dimension, positions) => bytes(3, concat([
    uint(1, BigInt(dimension)), bytes(2, validity(positions)),
  ]));
  const words = (values, width) => {
    const data = new Uint8Array(values.length * width / 8);
    const view = new DataView(data.buffer);
    values.forEach((value, index) => width === 64
      ? view.setBigUint64(index * 8, BigInt(value), true) : view.setInt32(index * 4, value, true));
    return data;
  };
  const layers = [bytes(1, validity([1])), fixed(2, [3]), fixed(3, [1]), bytes(1, validity([1, 15]))];
  const structure = bytes(1, bytes(2, concat(layers.map((layer) => bytes(1, layer)))));
  const values = concat([bytes(1, flat(32)), uint(3, 32n), uint(5, 7n), uint(6, 7n)]);
  const buffers = [words([10, 12, 20, 21, 22, 24, 25], 32), words([1], 64), words([3], 64),
    words([1], 64), words([1, 15], 64)];
  const page = { numRows: 24n, priority: 0n, buffers: buffers.map(() => ({})),
    encoding: { layout: 'planar', location: { kind: 'direct' },
      layoutPayload: concat([structure, bytes(2, bytes(2, values))]) } };
  const reader = { version: { major: 2, minor: 3 }, materializedPageRowCount: Number,
    readPageBuffers: async () => buffers };
  const tensorType = 'fixed_size_list:fixed_size_list:int32:3:2';
  assert.deepEqual(await decodeFixedSizeListPage(reader, 0, 0, page, tensorType), [
    [[10, null, 12], null], null, [[20, 21, 22], [null, 24, 25]], null,
  ]);
  assert.deepEqual(await decodeFixedSizeListPage(reader, 0, 0, page, tensorType, { outerValidityLayerCount: 1 }), [
    [[10, null, 12], null], [[null, null, null], [null, null, null]], [[20, 21, 22], [null, 24, 25]], null,
  ]);
});
