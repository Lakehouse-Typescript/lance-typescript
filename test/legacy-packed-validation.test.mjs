import assert from 'node:assert/strict';
import { test } from 'node:test';
import { decodePackedStructPage } from '../dist/file/primitive-reader.js';
import { concatBytes as concat, encodeProtoBytes as bytes, encodeProtoUint as uint } from '../dist/protobuf/writer.js';

const empty = new Uint8Array();
const flat = (width, compression) => bytes(1, concat([
  uint(1, BigInt(width)), bytes(2, uint(1, 0n)),
  ...(compression === undefined ? [] : [bytes(3, bytes(1, new TextEncoder().encode(compression)))]),
]));
const list = (size, child, validity = 0) => bytes(3, concat([
  uint(1, BigInt(size)), ...(child === undefined ? [] : [bytes(2, child)]), uint(3, BigInt(validity)),
]));
const packed = (children, buffer = bytes(2, empty)) => bytes(9, concat([
  ...children.map((child) => bytes(1, child)), ...(buffer === undefined ? [] : [buffer]),
]));
const field = (logicalType, extra = {}) => ({ name: 'value', logicalType, nullable: false, ...extra });

function decode(encoding, fields, data = empty) {
  const page = { numRows: 1n, priority: 0n, buffers: [{}], encoding: {
    layout: 'legacy-array', location: { kind: 'direct' }, layoutPayload: encoding,
  } };
  const reader = { version: { major: 2, minor: 0 }, readPageBuffers: async () => [data] };
  return decodePackedStructPage(reader, 0, 0, page, fields);
}

test('validates legacy packed scalar and tensor descriptors', async () => {
  const scalar = field('int32');
  const tensor = field('fixed_size_list:int32:2');
  const cases = [
    [packed([]), [scalar], 'CORRUPT_FILE', /does not match/],
    [bytes(9, bytes(1, flat(32))), [scalar], 'CORRUPT_FILE', /does not match/],
    [packed([flat(32)]), [field('string')], 'UNSUPPORTED_FEATURE', /fixed-width child/],
    [packed([flat(32)]), [field('unknown')], 'UNSUPPORTED_FEATURE', /fixed-width primitive/],
    [packed([bytes(13, empty)]), [scalar], 'UNSUPPORTED_FEATURE', /must use Flat/],
    [packed([flat(16)]), [scalar], 'CORRUPT_FILE', /width does not match/],
    [packed([flat(32, 'zstd')]), [scalar], 'UNSUPPORTED_FEATURE', /without compression/],
    [packed([bytes(2, bytes(2, empty))]), [scalar], 'UNSUPPORTED_FEATURE', /non-null values/],
    [packed([bytes(2, bytes(1, empty))]), [scalar], 'CORRUPT_FILE', /has no values/],
    [packed([flat(32)]), [tensor], 'UNSUPPORTED_FEATURE', /must use FixedSizeList/],
    [packed([list(3, flat(32))]), [tensor], 'CORRUPT_FILE', /dimension does not match/],
    [packed([list(2)]), [tensor], 'CORRUPT_FILE', /no item encoding/],
    [packed([list(2, flat(32), 2)]), [tensor], 'CORRUPT_FILE', /validity flag/],
    [packed([list(2, flat(16))]), [tensor], 'CORRUPT_FILE', /width does not match/],
    [packed([list(2, flat(32, 'zstd'))]), [tensor], 'UNSUPPORTED_FEATURE', /without compression/],
    [packed([list(2, bytes(13, empty))]), [tensor], 'UNSUPPORTED_FEATURE', /must use Flat/],
    [packed([list(2, flat(32), 1)]), [field('fixed_size_list:int32:2', { fixedSizeListItemNullability: [] })],
      'CORRUPT_FILE', /nullability does not match/],
    [packed([list(2, flat(32), 1)]), [field('fixed_size_list:int32:2', { fixedSizeListItemNullability: [false] })],
      'CORRUPT_FILE', /null in a non-nullable item/],
  ];
  const data = new Uint8Array(9);
  data[0] = 1;
  new DataView(data.buffer).setInt32(1, 7, true);
  for (const [encoding, fields, code, message] of cases) {
    await assert.rejects(() => decode(encoding, fields, data), { lanceCode: code, message });
  }
  assert.deepEqual(await decode(packed([flat(32)]), [field('int32', { nullable: true })], Uint8Array.of(7, 0, 0, 0)), [{ value: 7 }]);
  assert.deepEqual(await decode(packed([list(2, flat(32), 1)]),
    [field('fixed_size_list:int32:2', { fixedSizeListItemNullability: [true] })], data), [{ value: [7, null] }]);
  await assert.rejects(() => decode(packed([flat(32)]), [scalar], empty),
    { lanceCode: 'CORRUPT_FILE', message: /buffer length/ });
});
