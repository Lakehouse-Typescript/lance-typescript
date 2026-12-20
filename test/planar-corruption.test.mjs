import assert from 'node:assert/strict';
import { test } from 'node:test';
import { decodePrimitiveColumnLevelsPage } from '../dist/file/primitive-reader.js';
import { concatBytes as concat, encodeProtoBytes as bytes, encodeProtoUint as uint } from '../dist/protobuf/writer.js';

const empty = new Uint8Array();
const flat = (width, compressed = false) => bytes(1, concat([
  uint(1, BigInt(width)), ...(compressed ? [bytes(2, empty)] : []),
]));
const dense = (layers) => bytes(1, bytes(1, concat(layers.map((layer) => uint(1, BigInt(layer))))));
const sparse = (...layers) => bytes(1, bytes(2, concat(layers.map((layer) => bytes(1, layer)))));
const layout = (structure, kind, descriptor = empty) => concat([structure, bytes(2, bytes(kind, descriptor))]);
const zipped = ({ compression = flat(32), levels = empty, valueBits = 32, offsetBits,
  count = 2, visible = count } = {}) => concat([
  bytes(1, compression), ...(levels === null ? [] : [bytes(2, levels)]),
  ...(valueBits === undefined ? [] : [uint(3, BigInt(valueBits))]),
  ...(offsetBits === undefined ? [] : [uint(4, BigInt(offsetBits))]),
  uint(5, BigInt(count)), uint(6, BigInt(visible)),
]);
const validity = (meaning, positions = empty) => bytes(1, concat([
  uint(1, BigInt(meaning)), bytes(2, positions), uint(3, 0n),
]));

function decode(payload, { type = 'int32', buffers = [], rows = 2n, minor = 3, location = 'direct' } = {}) {
  const page = { numRows: rows, priority: 0n, buffers: buffers.map(() => ({})),
    encoding: { layout: 'planar', location: { kind: location }, layoutPayload: payload } };
  const reader = { version: { major: 2, minor }, materializedPageRowCount: Number,
    readPageBuffers: async () => buffers };
  return decodePrimitiveColumnLevelsPage(reader, 0, 0, page, type);
}

test('rejects malformed Planar structure and value planes', async () => {
  const cases = [
    [empty, {}, /exactly one structure and value plane/],
    [concat([dense([1]), dense([1]), bytes(2, bytes(3, empty))]), {}, /exactly one structure/],
    [layout(bytes(1, empty), 3), {}, /exactly one codec/],
    [layout(dense([7]), 3), {}, /unknown dense structural layer/],
    [layout(dense([]), 3), {}, /layers are empty or invalid/],
    [layout(dense([4]), 3), {}, /layers are empty or invalid/],
    [concat([dense([1]), bytes(2, empty)]), {}, /value plane must contain exactly one codec/],
    [concat([dense([1]), bytes(2, concat([bytes(2, empty), bytes(3, empty)]))]), {}, /exactly one codec/],
    [layout(sparse(empty), 4), {}, /exactly one layer variant/],
    [layout(sparse(concat([validity(1), validity(2)])), 4), {}, /exactly one layer variant/],
    [layout(sparse(validity(3)), 4), {}, /validity descriptor is incomplete or invalid/],
    [layout(sparse(bytes(2, empty)), 4), {}, /Sparse List descriptor is incomplete/],
    [layout(sparse(bytes(3, uint(1, 0n))), 4), {}, /FixedSizeList descriptor/],
    [layout(dense([1]), 3, bytes(1, new Uint8Array(4))), { minor: 2 }, /requires Lance file version 2.3/],
    [layout(dense([1]), 3), { location: 'indirect' }, /inline encoding metadata/],
    [layout(dense([1]), 3), { rows: 1n << 54n, code: 'UNSUPPORTED_FEATURE' }, /too many rows/],
    [layout(sparse(), 3), { type: 'null' }, /require a None value plane/],
    [layout(dense([1]), 4), { type: 'null' }, /require a dense None page/],
    [layout(dense([1]), 5), { code: 'UNSUPPORTED_FEATURE' }, /require sparse structure/],
    [layout(dense([1]), 4), { code: 'UNSUPPORTED_FEATURE' }, /Dense planar None values/],
    [layout(dense([1]), 3), { type: 'string' }, /fixed-width scalar type/],
    [layout(dense([3]), 3), {}, /require all-valid structure/],
    [layout(dense([1]), 3), {}, /no scalar value/],
    [layout(dense([1]), 3, bytes(1, new Uint8Array(4))), { buffers: [empty] }, /must not have value buffers/],
    [layout(dense([1]), 3, bytes(1, Uint8Array.of(1))), {}, /scalar width/],
  ];
  for (const [payload, options, message] of cases) {
    await assert.rejects(() => decode(payload, options), { lanceCode: options.code ?? 'CORRUPT_FILE', message });
  }
});

test('rejects inconsistent Planar zipped descriptors and buffers', async () => {
  const levels = (repetition, definition) => concat([uint(1, BigInt(repetition)), uint(2, BigInt(definition))]);
  const cases = [
    [layout(dense([1]), 2), {}, /descriptor is incomplete/],
    [layout(dense([1]), 2, zipped({ offsetBits: 32 })), {}, /ambiguous addressing/],
    [layout(dense([1]), 2, zipped({ levels: levels(1, 0) })), {}, /repetition width/],
    [layout(dense([3]), 2, zipped({ levels: levels(0, 0) })), {}, /definition width/],
    [layout(dense([1]), 2, zipped({ count: 1 })), {}, /item counts/],
    [layout(dense([1]), 2, zipped({ visible: 3 })), {}, /item counts/],
    [layout(dense([1]), 2, zipped({ compression: flat(16) })), {}, /Flat value width/],
    [layout(dense([1]), 2, zipped({})), {}, /one value buffer/],
    [layout(dense([1]), 2, zipped({})), { buffers: [Uint8Array.of(1)] }, /buffer length/],
    [layout(dense([1]), 2, zipped({ compression: flat(32), valueBits: 16 })), {}, /Flat value width/],
    [layout(sparse(), 3), { type: 'string' }, /fixed-width scalar type/],
    [layout(sparse(), 3), {}, /no scalar value/],
    [layout(sparse(), 2, zipped({ levels: null })), {}, /value buffer is missing/],
    [layout(sparse(), 2, zipped({ levels: null, offsetBits: 32 })), {}, /descriptor is incomplete or dense/],
  ];
  for (const [payload, options, message] of cases) {
    await assert.rejects(() => decode(payload, options), { lanceCode: options.code ?? 'CORRUPT_FILE', message });
  }
  for (const payload of [
    layout(dense([1]), 2, zipped({ compression: flat(32, true) })),
    layout(sparse(), 2, zipped({ levels: null, compression: flat(32, true) })),
  ]) {
    await assert.rejects(() => decode(payload, { buffers: [new Uint8Array(8)] }),
      { lanceCode: 'UNSUPPORTED_FEATURE', message: /compression is not supported/ });
  }
});

test('checks sparse zipped addressing against materialized values', async () => {
  const descriptor = (codec, addressing, count = 2) => concat([
    bytes(1, codec), uint(addressing[0], BigInt(addressing[1])), uint(5, BigInt(count)), uint(6, BigInt(count)),
  ]);
  const variable = bytes(2, bytes(1, flat(32)));
  const tensor = bytes(11, concat([uint(1, 2n), bytes(2, flat(32))]));
  const general = (child) => bytes(10, concat([bytes(1, uint(1, 2n)), bytes(3, child)]));
  const cases = [
    [flat(32), [3, 16], {}, [new Uint8Array(8)], /width does not match the primitive type/u],
    [flat(32), [3, 32], {}, [new Uint8Array(7)], /buffer length does not match/u],
    [bytes(3, bytes(1, new Uint8Array(4))), [3, 32], {}, [new Uint8Array(8)], /plain Flat/u, 'UNSUPPORTED_FEATURE'],
    [general(flat(32)), [3, 32], {}, [new Uint8Array(8)], /require offset addressing/u],
    [variable, [4, 64], { type: 'string' }, [new Uint8Array(), new Uint8Array()], /offset width does not match/u],
    [variable, [4, 16], { type: 'string' }, [new Uint8Array(), new Uint8Array()], /32 or 64 bits/u],
    [tensor, [3, 15], { type: 'fixed_size_list:int32:2' }, [new Uint8Array(8)], /zipped width is invalid/u],
    [tensor, [3, 64], { type: 'fixed_size_list:int32:2' }, [new Uint8Array(8)], /frames do not match/u],
  ];
  for (const [codec, addressing, options, buffers, message, code = 'CORRUPT_FILE'] of cases) {
    const payload = layout(sparse(), 2, descriptor(codec, addressing));
    await assert.rejects(() => decode(payload, { ...options, buffers }), { lanceCode: code, message });
  }
  await assert.rejects(() => decode(layout(sparse(), 2, descriptor(flat(32), [3, 32], 1)), {
    buffers: [new Uint8Array(8)],
  }), { lanceCode: 'CORRUPT_FILE', message: /counts do not match materialized/u });
});
