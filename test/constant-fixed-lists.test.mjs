import assert from 'node:assert/strict';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { LanceDataset } from '../dist/index.js';
import { LanceFileReader } from '../dist/file/reader.js';
import { writeLanceFile } from '../dist/file/writer.js';
import { NodeLanceStorage } from '../dist/node.js';
import { concatBytes, encodeProtoBytes as bytes, encodeProtoUint as uint } from '../dist/protobuf/writer.js';

function plain(value) {
  if (value === null || typeof value !== 'object') return value;
  if (typeof value.toJSON === 'function') return plain(value.toJSON());
  if (Array.isArray(value) || ArrayBuffer.isView(value) || typeof value[Symbol.iterator] === 'function') {
    return Array.from(value, plain);
  }
  return Object.fromEntries(Object.entries(value).map(([key, item]) => [key, plain(item)]));
}

for (const minor of [1, 2]) {
  test(`reads Constant FixedSizeList pages from Lance 2.${minor}`, async () => {
    const path = fileURLToPath(new URL(`./fixtures/upstream-datasets/datasets/v2.${minor}-constant-tensors/`, import.meta.url));
    const dataset = await LanceDataset.open(new NodeLanceStorage(path));
    const fields = dataset.schema.filter((field) => field.parentId === -1).map((field) => field.id);
    const expected = [
      { vector: null, nested: null, masked: null, optional: null, lists: null, masked_lists: [null] },
      { vector: null, nested: null, masked: null, optional: { vector: null }, lists: [], masked_lists: null },
      { vector: null, nested: null, masked: null, optional: { vector: [1, null] }, lists: [null], masked_lists: [] },
      { vector: null, nested: null, masked: null, optional: null, lists: [[1, null], null], masked_lists: [null, null] },
      { vector: null, nested: null, masked: null, optional: { vector: [2, 3] }, lists: [], masked_lists: null },
    ];
    const rows = [];
    for await (const batch of dataset.scanBatches(fields, { batchSize: 2 })) {
      rows.push(...Array.from(batch, plain));
    }
    assert.deepEqual(rows, expected);
    const indices = [4, 0, 2, 1, 3, 0];
    assert.deepEqual(Array.from(await dataset.take(indices, fields), plain), indices.map((index) => expected[index]));
  });
}

async function readConstant(layout, buffers = []) {
  const schema = { metadata: new Map(), fields: [{ id: 0, parentId: -1, name: 'vector',
    kind: 'leaf', logicalType: 'fixed_size_list:int32:2', nullable: true, metadata: new Map() }] };
  const file = writeLanceFile({ schema, numRows: 3n, version: { major: 2, minor: 2 }, columns: [{ pages: [{
    numRows: 3n, priority: 0n, typeUrl: 'type.googleapis.com/lance.encodings21.PageLayout',
    encoding: bytes(2, layout), buffers,
  }] }] });
  const reader = await LanceFileReader.open(file);
  const values = [];
  for await (const value of reader.streamFixedSizeListColumn(0, 'fixed_size_list:int32:2')) values.push(value);
  return values;
}

test('validates Constant FixedSizeList layouts', async () => {
  assert.deepEqual(await readConstant(uint(5, 3n)), [null, null, null]);
  for (const layout of [uint(5, 1n), concatBytes([uint(5, 3n), uint(5, 2n)])]) {
    await assert.rejects(() => readConstant(layout), { lanceCode: 'CORRUPT_FILE' });
  }
  for (const [layout, buffers] of [
    [concatBytes([uint(5, 3n), bytes(6, Uint8Array.of(1))]), []],
    [uint(5, 3n), [Uint8Array.of(1)]],
    [uint(5, 3n), [Uint8Array.of(1), new Uint8Array(), new Uint8Array()]],
  ]) {
    await assert.rejects(() => readConstant(layout, buffers), { lanceCode: 'UNSUPPORTED_FEATURE' });
  }
});
