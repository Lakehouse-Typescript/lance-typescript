import assert from 'node:assert/strict';
import { test } from 'node:test';
import { LanceFileReader } from '../dist/file/reader.js';
import { writeLanceFile } from '../dist/file/writer.js';
import { concatBytes as concat, encodeProtoBytes as bytes, encodeProtoUint as uint } from '../dist/protobuf/writer.js';

const flat = (bits) => bytes(1, uint(1, BigInt(bits)));
const fixed = (dimension, child, validity = false) => bytes(11, concat([
  uint(1, BigInt(dimension)), bytes(2, child), ...(validity ? [uint(3, 1n)] : []),
]));
const words = (values) => {
  const result = new Uint8Array(values.length * 4);
  const view = new DataView(result.buffer);
  values.forEach((value, index) => view.setInt32(index * 4, value, true));
  return result;
};

async function read(type, encoding, bits, data, rows = 2, levels = false) {
  const descriptor = concat([uint(3, BigInt(bits)), uint(5, BigInt(rows)), uint(6, BigInt(rows)), bytes(7, encoding)]);
  const schema = { metadata: new Map(), fields: [{ id: 0, parentId: -1, name: 'tensor',
    kind: 'leaf', logicalType: type, nullable: false, metadata: new Map() }] };
  const file = writeLanceFile({ schema, numRows: BigInt(rows), version: { major: 2, minor: 2 }, columns: [{ pages: [{
    numRows: BigInt(rows), priority: 0n, typeUrl: 'type.googleapis.com/lance.encodings21.PageLayout',
    encoding: bytes(3, descriptor), buffers: [data],
  }] }] });
  const reader = await LanceFileReader.open(file);
  const result = [];
  if (levels) {
    for await (const page of reader.streamPrimitiveColumnLevels(0, type)) result.push(page);
    return result;
  }
  for await (const row of reader.streamFixedSizeListColumn(0, type)) result.push(row);
  return result;
}

test('reads flat FullZip tensors with validity at multiple dimensions', async () => {
  const encoding = fixed(2, fixed(3, flat(32), true), true);
  const data = concat([
    Uint8Array.of(0b11, 0b011101), words([10, 0, 12, 13, 14, 0]),
    Uint8Array.of(0b10, 0b111000), words([0, 0, 0, 23, 24, 25]),
  ]);
  assert.deepEqual(await read('fixed_size_list:fixed_size_list:int32:3:2', encoding, 208, data),
    [[[10, null, 12], [13, 14, null]], [null, [23, 24, 25]]]);
  const [page] = await read('fixed_size_list:fixed_size_list:int32:3:2', encoding, 208, data, 2, true);
  assert.deepEqual(page.layers, []);
  assert.deepEqual(page.items.map((item) => item.value), [[[10, null, 12], [13, 14, null]], [null, [23, 24, 25]]]);
  await assert.rejects(() => read('fixed_size_list:fixed_size_list:int32:3:2', encoding, 200, data),
    { lanceCode: 'CORRUPT_FILE' });
  await assert.rejects(() => read('fixed_size_list:fixed_size_list:int32:3:2', encoding, 208, data.subarray(1)),
    { lanceCode: 'CORRUPT_FILE' });
});

test('reads byte-aligned Boolean and constant-null FullZip tensors', async () => {
  assert.deepEqual(await read('fixed_size_list:bool:8', fixed(8, flat(1)), 8, Uint8Array.of(0b10101010, 1)),
    [[false, true, false, true, false, true, false, true], [true, false, false, false, false, false, false, false]]);
  assert.deepEqual(await read('fixed_size_list:null:3', fixed(3, bytes(3, new Uint8Array()), true), 8,
    Uint8Array.of(0, 0)), [[null, null, null], [null, null, null]]);
  await assert.rejects(() => read('fixed_size_list:null:3', fixed(3, bytes(3, new Uint8Array()), true), 8,
    Uint8Array.of(1, 0)), { lanceCode: 'CORRUPT_FILE' });
  await assert.rejects(() => read('fixed_size_list:bool:3', fixed(3, flat(1)), 8, Uint8Array.of(0, 0)),
    { lanceCode: 'CORRUPT_FILE' });
});
