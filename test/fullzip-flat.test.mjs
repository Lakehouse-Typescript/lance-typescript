import assert from 'node:assert/strict';
import { test } from 'node:test';
import { LanceFileReader } from '../dist/file/reader.js';
import { writeLanceFile } from '../dist/file/writer.js';
import { concatBytes as concat, encodeProtoBytes as bytes, encodeProtoUint as uint } from '../dist/protobuf/writer.js';

const word = (value) => {
  const result = new Uint8Array(4);
  new DataView(result.buffer).setInt32(0, value, true);
  return result;
};

async function read(type, data, {
  minor = 2, rows = 3, bits = 32, definitionBits = 0, items = rows, visible = items,
  layers = [], offsets, nullable = false, levels = false,
} = {}) {
  const descriptor = concat([
    uint(2, BigInt(definitionBits)), uint(3, BigInt(bits)), uint(5, BigInt(items)), uint(6, BigInt(visible)),
    bytes(7, bytes(1, uint(1, BigInt(bits)))), ...layers,
  ]);
  const schema = { metadata: new Map(), fields: [{ id: 0, parentId: -1, name: 'value',
    kind: 'leaf', logicalType: type, nullable, metadata: new Map() }] };
  const file = writeLanceFile({ schema, numRows: BigInt(rows), version: { major: 2, minor }, columns: [{ pages: [{
    numRows: BigInt(rows), priority: 0n, typeUrl: 'type.googleapis.com/lance.encodings21.PageLayout',
    encoding: bytes(3, descriptor), buffers: offsets === undefined ? [data] : [data, offsets],
  }] }] });
  const reader = await LanceFileReader.open(file);
  const values = [];
  if (levels) {
    for await (const page of reader.streamPrimitiveColumnLevels(0, type)) values.push(page);
    return values;
  }
  for await (const value of reader.streamPrimitiveColumn(0, type)) values.push(value);
  return values;
}

for (const minor of [1, 2]) {
  test(`reads flat FullZip values with optional all-valid layers in Lance 2.${minor}`, async () => {
    const data = concat([word(10), word(-5), word(1234)]);
    for (const [layers, expectedLayers] of [[[], []], [[uint(8, 1n)], [1]], [[bytes(8, Uint8Array.of(1, 1))], [1, 1]]]) {
      assert.deepEqual(await read('int32', data, { minor, layers }), [10, -5, 1234]);
      const [page] = await read('int32', data, { minor, layers, levels: true });
      assert.equal(page.numRows, 3n);
      assert.deepEqual(page.layers, expectedLayers);
      assert.deepEqual(page.items.map((item) => item.value), [10, -5, 1234]);
    }
    assert.deepEqual(await read('bool', Uint8Array.of(0b101), { minor, bits: 1 }), [true, false, true]);
    const padded = concat([Uint8Array.of(0), word(10), Uint8Array.of(0), word(-5), Uint8Array.of(0), word(1234)]);
    assert.deepEqual(await read('int32', padded, { minor }), [10, -5, 1234]);
    padded[5] = 1;
    await assert.rejects(() => read('int32', padded, { minor }), { lanceCode: 'CORRUPT_FILE' });
  });
}

test('rejects inconsistent flat FullZip descriptors and buffers', async () => {
  const data = concat([word(1), word(2), word(3)]);
  for (const options of [{ items: 2 }, { visible: 2 }, { bits: 16 }, { layers: [uint(8, 0n)] }]) {
    await assert.rejects(() => read('int32', data, options));
  }
  await assert.rejects(() => read('int32', data.subarray(0, 11)), { lanceCode: 'CORRUPT_FILE' });
});

test('reads fixed FullZip definition levels with and without a row index', async () => {
  const data = concat([Uint8Array.of(0), word(10), Uint8Array.of(1), word(0), Uint8Array.of(0), word(-5)]);
  const options = { definitionBits: 1, layers: [uint(8, 3n)], nullable: true };
  assert.deepEqual(await read('int32', data, options), [10, null, -5]);
  assert.deepEqual(await read('int32', data, { ...options, offsets: Uint8Array.of(0, 5, 10, 15) }), [10, null, -5]);
  assert.deepEqual(await read('int32', data, { ...options, levels: true }), [{ numRows: 3n, layers: [3], items: [
    { repetitionLevel: 0, definitionLevel: 0, value: 10 },
    { repetitionLevel: 0, definitionLevel: 1, value: null },
    { repetitionLevel: 0, definitionLevel: 0, value: -5 },
  ] }]);
  assert.deepEqual(await read('bool', Uint8Array.of(0, 1, 1, 0, 0, 0), { ...options, bits: 8 }), [true, null, false]);
  await assert.rejects(() => read('int32', data.subarray(0, 14), options), { lanceCode: 'CORRUPT_FILE' });
  data[0] = 2;
  await assert.rejects(() => read('int32', data, options), { lanceCode: 'CORRUPT_FILE' });
});
