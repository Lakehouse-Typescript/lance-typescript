import assert from 'node:assert/strict';
import { test } from 'node:test';
import { decodePackedStructColumnLevelsPage } from '../dist/file/primitive-reader.js';
import { concatBytes as concat, encodeProtoBytes as bytes, encodeProtoUint as uint } from '../dist/protobuf/writer.js';

const flat = (width) => bytes(1, uint(1, BigInt(width)));
const packed = bytes(13, bytes(1, concat([bytes(1, flat(32)), uint(2, 32n)])));
const fields = [{ name: 'number', logicalType: 'int32', nullable: false }];

function words(values, width) {
  const data = new Uint8Array(values.length * width / 8);
  const view = new DataView(data.buffer);
  values.forEach((value, index) => width === 32
    ? view.setInt32(index * 4, value, true)
    : view.setBigUint64(index * 8, BigInt(value), true));
  return data;
}

function validity(positions) {
  return concat([uint(1, 1n), bytes(2, flat(64)), uint(3, BigInt(positions.length))]);
}

function list(nullable = false) {
  return bytes(2, concat([uint(1, 3n), bytes(2, flat(64)), uint(3, 2n), bytes(4, flat(64)),
    ...(nullable ? [bytes(5, validity([1]))] : [])]));
}

function fixed(nullable = false) {
  return bytes(3, concat([uint(1, 1n), ...(nullable ? [bytes(2, validity([1]))] : [])]));
}

function decode(layer, rows, values, structuralBuffers, expectedLayers) {
  const descriptor = concat([bytes(1, packed), uint(3, 32n), uint(5, BigInt(values.length)),
    uint(6, BigInt(values.length))]);
  const layout = concat([bytes(1, bytes(2, bytes(1, layer))), bytes(2, bytes(2, descriptor))]);
  const buffers = [words(values, 32), ...structuralBuffers];
  const page = { numRows: BigInt(rows), priority: 0n, buffers: buffers.map(() => ({})),
    encoding: { layout: 'planar', location: { kind: 'direct' }, layoutPayload: layout } };
  return decodePackedStructColumnLevelsPage({ version: { major: 2, minor: 3 },
    readPageBuffers: async () => buffers }, 0, 0, page, fields, false, [], expectedLayers);
}

test('reads packed Structs under required and nullable sparse Lists', async () => {
  for (const [nullable, layer] of [[false, 2], [true, 4]]) {
    const buffers = [words([0, 3], 64), words([2, 1], 64), ...(nullable ? [words([1], 64)] : [])];
    const page = await decode(list(nullable), 4, [10, 20, 30], buffers, [1, layer]);
    assert.deepEqual(page.items.map((item) => item.value), [{ number: 10 }, { number: 20 }, { number: 30 }]);
    assert.deepEqual(page.sparseStructure.layers[0], { kind: 'list', parentDomainSize: 4, childDomainSize: 3,
      offsets: [0, 2, 2, 2, 3], valid: [true, !nullable, true, true] });
  }
  await assert.rejects(() => decode(list(true), 4, [10, 20, 30],
    [words([0, 3], 64), words([2, 1], 64), words([1], 64)], [1, 2]),
  { lanceCode: 'CORRUPT_FILE', message: /List layers do not match/ });
  await assert.rejects(() => decode(list(), 4, [10, 20, 30],
    [words([0, 3], 64), words([2, 1], 64)], [1, 5]),
  { lanceCode: 'CORRUPT_FILE', message: /FixedSizeList layers do not match/ });
});

test('validates required and nullable sparse FixedSizeList layers for packed Structs', async () => {
  for (const [nullable, layer] of [[false, 5], [true, 6]]) {
    const values = nullable ? [10, 30] : [10, 20, 30];
    const buffers = nullable ? [words([1], 64)] : [];
    const page = await decode(fixed(nullable), 3, values, buffers, [1, layer]);
    assert.deepEqual(page.items.map((item) => item.value), nullable
      ? [{ number: 10 }, null, { number: 30 }] : values.map((number) => ({ number })));
    assert.deepEqual(page.sparseStructure.layers[0].valid, [true, !nullable, true]);
  }
  await assert.rejects(() => decode(fixed(true), 3, [10, 30], [words([1], 64)], [1, 5]),
    { lanceCode: 'CORRUPT_FILE', message: /FixedSizeList layers do not match/ });
  await assert.rejects(() => decode(fixed(), 3, [10, 20, 30], [], [1, 2]),
    { lanceCode: 'CORRUPT_FILE', message: /List layers do not match/ });
});
