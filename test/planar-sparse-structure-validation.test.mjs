import assert from 'node:assert/strict';
import { test } from 'node:test';
import { decodePrimitiveColumnLevelsPage } from '../dist/file/primitive-reader.js';
import { concatBytes as concat, encodeProtoBytes as bytes, encodeProtoUint as uint } from '../dist/protobuf/writer.js';

const empty = new Uint8Array();
const flat = (width) => bytes(1, uint(1, BigInt(width)));

function words(values, width) {
  const result = new Uint8Array(values.length * width / 8);
  const view = new DataView(result.buffer);
  values.forEach((value, index) => width === 32
    ? view.setInt32(index * 4, value, true) : view.setBigUint64(index * 8, BigInt(value), true));
  return result;
}

function validity(meaning, positions) {
  const encoding = positions.length ? flat(64) : bytes(3, empty);
  return concat([uint(1, BigInt(meaning)), bytes(2, encoding), uint(3, BigInt(positions.length))]);
}

function list({ children = 3, positions = [0, 3], counts = [2, 1], valid } = {}) {
  return bytes(2, concat([uint(1, BigInt(children)), bytes(2, flat(64)),
    uint(3, BigInt(positions.length)), bytes(4, flat(64)),
    ...(valid === undefined ? [] : [bytes(5, validity(valid.meaning, valid.positions))])]));
}

function decode(layer, rows, count, buffers, type = 'int32') {
  const values = concat([bytes(1, flat(32)), uint(3, 32n), uint(5, BigInt(count)), uint(6, BigInt(count))]);
  const structure = bytes(1, bytes(2, bytes(1, layer)));
  const layout = concat([structure, bytes(2, bytes(2, values))]);
  const page = { numRows: BigInt(rows), priority: 0n, buffers: buffers.map(() => ({})),
    encoding: { layout: 'planar', location: { kind: 'direct' }, layoutPayload: layout } };
  return decodePrimitiveColumnLevelsPage({ version: { major: 2, minor: 3 }, materializedPageRowCount: Number,
    readPageBuffers: async () => buffers }, 0, 0, page, type);
}

test('reads sparse List domains with null and empty parents', async () => {
  const options = { valid: { meaning: 1, positions: [1] } };
  const result = await decode(list(options), 4, 3, [words([10, 20, 30], 32), words([0, 3], 64),
    words([2, 1], 64), words([1], 64)]);
  assert.deepEqual(result.sparseStructure.layers, [{ kind: 'list', parentDomainSize: 4, childDomainSize: 3,
    offsets: [0, 2, 2, 2, 3], valid: [true, false, true, true] }]);
  assert.deepEqual(result.items.map((item) => item.value), [10, 20, 30]);
});

test('reads empty sparse Lists with omitted zero counts', async () => {
  const noValues = bytes(3, empty);
  const layer = bytes(2, concat([bytes(2, noValues), bytes(4, noValues), bytes(5, validity(1, [1]))]));
  const result = await decode(layer, 3, 0, [empty, words([1], 64)]);
  assert.deepEqual(result.sparseStructure.layers, [{ kind: 'list', parentDomainSize: 3, childDomainSize: 0,
    offsets: [0, 0, 0, 0], valid: [true, false, true] }]);
  assert.deepEqual(result.items, []);
});

test('rejects inconsistent sparse List positions, counts, and validity', async () => {
  const cases = [
    [{ positions: [0, 1, 2, 3, 4], counts: [1, 1, 1, 1, 1], children: 5 }, /count exceeds its parent/],
    [{ positions: [0, 0], counts: [2, 1] }, /positions must be ordered/],
    [{ positions: [3, 2], counts: [2, 1] }, /positions must be ordered/],
    [{ positions: [0, 4], counts: [2, 1] }, /positions must be ordered/],
    [{ positions: [0, 3], counts: [0, 3] }, /counts must be positive/],
    [{ positions: [0, 3], counts: [2, 2] }, /counts exceed/],
    [{ positions: [0, 3], counts: [1, 1] }, /counts do not sum/],
    [{ positions: [0, 3], counts: [2, 1], valid: { meaning: 1, positions: [3] } }, /null parent/],
  ];
  for (const [options, message] of cases) {
    const positions = options.positions;
    const buffers = [words([10, 20, 30], 32), words(positions, 64), words(options.counts, 64),
      ...(options.valid === undefined ? [] : [words(options.valid.positions, 64)])];
    await assert.rejects(() => decode(list(options), 4, 3, buffers), { lanceCode: 'CORRUPT_FILE', message });
  }
});

test('checks sparse FixedSizeList dimensions against row counts and schema', async () => {
  const fixed = bytes(3, concat([uint(1, 2n), bytes(2, validity(1, [1]))]));
  const result = await decode(fixed, 4, 2, [words([10, 20], 32), words([1], 64)], 'fixed_size_list:int32:2');
  assert.deepEqual(result.sparseStructure.layers[0], {
    kind: 'fixed_size_list', parentDomainSize: 2, childDomainSize: 4, dimension: 2, valid: [true, false],
  });
  assert.deepEqual(result.items.map((item) => item.value), [10, 20, null, null]);
  await assert.rejects(() => decode(fixed, 5, 2, [words([10, 20], 32), words([1], 64)],
    'fixed_size_list:int32:2'), { lanceCode: 'CORRUPT_FILE', message: /dimensions do not divide/ });
  await assert.rejects(() => decode(fixed, 4, 2, [words([10, 20], 32), words([1], 64)],
    'fixed_size_list:int32:4'), { lanceCode: 'CORRUPT_FILE', message: /descriptors do not match/ });
});
