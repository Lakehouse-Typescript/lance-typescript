import assert from 'node:assert/strict';
import { test } from 'node:test';
import { decodePrimitiveColumnLevelsPage } from '../dist/file/primitive-reader.js';
import { concatBytes as concat, encodeProtoBytes as bytes, encodeProtoUint as uint } from '../dist/protobuf/writer.js';

const empty = new Uint8Array();
const flat = (width, compressed = false) => bytes(1, concat([
  uint(1, BigInt(width)), ...(compressed ? [bytes(2, uint(1, 2n))] : []),
]));
const width = (kind, bits) => bytes(kind, uint(1, BigInt(bits)));
const general = (child) => bytes(10, concat([bytes(1, uint(1, 2n)), bytes(3, child)]));
const rle = (values, lengths) => bytes(8, concat([bytes(1, values), bytes(2, lengths)]));
const tensor = (size, child, validity = false) => bytes(11, concat([
  uint(1, BigInt(size)), bytes(2, child), ...(validity ? [uint(3, 1n)] : []),
]));
const dictionary = (child, count) => bytes(3, concat([bytes(1, child), uint(2, BigInt(count))]));

function decode(compression, { type = 'int32', sparse = false, levels, dict, buffers = 1, omitCompression = false } = {}) {
  const descriptor = concat([
    ...(omitCompression ? [] : [bytes(1, compression)]),
    ...(levels === undefined ? [] : [bytes(2, levels)]),
    ...(dict === undefined ? [] : [dict]),
    uint(4, BigInt(buffers)), uint(5, 2n),
  ]);
  const structure = sparse ? bytes(1, bytes(2, empty)) : bytes(1, bytes(1, uint(1, 1n)));
  const layout = concat([structure, bytes(2, bytes(1, descriptor))]);
  const page = { numRows: 2n, priority: 0n, buffers: Array.from({ length: buffers + 1 }, () => ({})),
    encoding: { layout: 'planar', location: { kind: 'direct' }, layoutPayload: layout } };
  const reader = { version: { major: 2, minor: 3 }, materializedPageRowCount: Number,
    readPageBuffers: async () => [] };
  return decodePrimitiveColumnLevelsPage(reader, 0, 0, page, type);
}

test('rejects inconsistent Chunked codec descriptors', async () => {
  const cases = [
    [flat(32), { omitCompression: true }, 'CORRUPT_FILE', /descriptor is incomplete/],
    [flat(32), { dict: dictionary(flat(32), 0) }, 'CORRUPT_FILE', /dictionary descriptor/],
    [flat(32), { sparse: true, levels: empty }, 'CORRUPT_FILE', /cannot contain dense levels/],
    [flat(32), { levels: uint(3, 1n) }, 'CORRUPT_FILE', /repetition index metadata/],
    [flat(32), { levels: bytes(4, flat(32)) }, 'CORRUPT_FILE', /repetition index metadata/],
    [flat(32), { type: 'string' }, 'CORRUPT_FILE', /Flat values do not match/],
    [flat(32, true), {}, 'UNSUPPORTED_FEATURE', /direct buffer compression/],
    [bytes(2, empty), {}, 'CORRUPT_FILE', /Variable values do not match/],
    [bytes(2, empty), { type: 'string' }, 'CORRUPT_FILE', /Variable descriptor/],
    [bytes(6, empty), {}, 'CORRUPT_FILE', /FSST values do not match/],
    [bytes(6, empty), { type: 'string' }, 'CORRUPT_FILE', /FSST descriptor/],
    [bytes(9, uint(1, 32n)), { type: 'bool' }, 'CORRUPT_FILE', /ByteStreamSplit does not match/],
    [width(9, 16), {}, 'CORRUPT_FILE', /ByteStreamSplit width/],
    [bytes(9, bytes(1, bytes(3, empty))), {}, 'UNSUPPORTED_FEATURE', /must use Flat/],
    [width(5, 32), { type: 'string' }, 'CORRUPT_FILE', /InlineBitpacking does not match/],
    [width(5, 16), {}, 'CORRUPT_FILE', /InlineBitpacking descriptor/],
    [width(4, 32), { type: 'string' }, 'CORRUPT_FILE', /OutOfLineBitpacking does not match/],
    [width(4, 32), {}, 'CORRUPT_FILE', /OutOfLineBitpacking descriptor/],
    [width(17, 32), {}, 'CORRUPT_FILE', /ALP width/],
    [bytes(18, bytes(1, flat(32))), {}, 'CORRUPT_FILE', /Pcodec requires/],
    [bytes(18, bytes(1, width(3, 32))), { type: 'float' }, 'CORRUPT_FILE', /end in a Flat leaf/],
    [bytes(18, bytes(1, flat(64))), { type: 'float' }, 'CORRUPT_FILE', /Flat leaf does not match/],
    [width(19, 32), { type: 'float' }, 'CORRUPT_FILE', /IntegerBitpacking requires/],
    [width(19, 16), {}, 'CORRUPT_FILE', /IntegerBitpacking width/],
    [width(20, 32), {}, 'CORRUPT_FILE', /requires a FixedSizeList/],
    [bytes(8, empty), { type: 'bool' }, 'CORRUPT_FILE', /RLE does not match/],
    [bytes(8, empty), {}, 'CORRUPT_FILE', /RLE descriptor is incomplete/],
    [rle(bytes(3, empty), flat(8)), {}, 'UNSUPPORTED_FEATURE', /Flat or General/],
    [rle(bytes(10, empty), flat(8)), {}, 'CORRUPT_FILE', /General descriptor is incomplete/],
    [rle(general(bytes(3, empty)), flat(8)), {}, 'UNSUPPORTED_FEATURE', /General values must use Flat/],
    [rle(flat(0), flat(8)), {}, 'CORRUPT_FILE', /Flat width is invalid/],
    [rle(flat(32, true), flat(8)), {}, 'UNSUPPORTED_FEATURE', /direct buffer compression/],
    [rle(flat(16), flat(8)), {}, 'CORRUPT_FILE', /RLE value width/],
    [rle(flat(32), flat(64)), {}, 'CORRUPT_FILE', /run-length width/],
    [bytes(10, empty), {}, 'CORRUPT_FILE', /General descriptor is incomplete/],
    [general(bytes(3, bytes(1, new Uint8Array(4)))), {}, 'CORRUPT_FILE', /zero-buffer value codec/],
    [flat(32), { buffers: 2 }, 'CORRUPT_FILE', /buffer count/],
    [tensor(2, flat(32)), { dict: dictionary(flat(32), 1) }, 'CORRUPT_FILE', /dictionary indices/],
  ];
  for (const [index, [compression, options, code, message]] of cases.entries()) {
    await assert.rejects(() => decode(compression, options), { lanceCode: code, message }, `case ${index}`);
  }
});

test('validates nested Chunked codec descriptors', async () => {
  const axis = (values, length, stride) => bytes(16, concat([
    ...(values === undefined ? [] : [bytes(1, values)]),
    ...(length === undefined ? [] : [uint(2, BigInt(length))]),
    ...(stride === undefined ? [] : [uint(3, BigInt(stride))]),
  ]));
  const shifted = bytes(20, concat([uint(1, 32n), uint(2, 3n), uint(3, 2n)]));
  const nested = (wrap, count, value) => {
    for (let index = 0; index < count; index += 1) value = wrap(value);
    return value;
  };
  const tensorType = 'fixed_size_list:int32:4';
  const cases = [
    [tensor(0, flat(32)), {}, 'CORRUPT_FILE', /FixedSizeList value descriptor is incomplete/],
    [nested((value) => tensor(2, value), 9, flat(32)), {}, 'CORRUPT_FILE', /FixedSizeList value descriptor is too deeply nested/],
    [bytes(10, bytes(1, uint(1, 2n))), {}, 'CORRUPT_FILE', /General descriptor is incomplete/],
    [nested(general, 9, flat(32)), {}, 'CORRUPT_FILE', /General encoding is too deeply nested/],
    [flat(32), { type: tensorType, dict: dictionary(axis(undefined, 4, 1), 2) }, 'CORRUPT_FILE', /AxisDelta descriptor is incomplete/],
    [flat(32), { type: tensorType, dict: dictionary(axis(tensor(4, flat(32), true), 4, 1), 2) }, 'CORRUPT_FILE', /without child validity/],
    [flat(32), { type: tensorType, dict: dictionary(axis(tensor(4, flat(16)), 4, 1), 2) }, 'CORRUPT_FILE', /AxisDelta leaf must be plain Flat/],
    [flat(32), { type: tensorType, dict: dictionary(axis(tensor(4, flat(32)), 3, 1), 2) }, 'CORRUPT_FILE', /span does not divide/],
    [flat(32), { type: tensorType, dict: dictionary(general(tensor(4, shifted)), 2) }, 'CORRUPT_FILE', /General cannot wrap a ShiftedBitpacking/],
    [flat(32), { dict: dictionary(shifted, 2) }, 'CORRUPT_FILE', /dictionary items require a FixedSizeList/],
    [tensor(2, flat(32)), { type: 'string' }, 'UNSUPPORTED_FEATURE', /fixed-width child values/],
    [bytes(6, concat([bytes(1, empty), bytes(2, flat(32))])), { type: 'string' }, 'UNSUPPORTED_FEATURE', /FSST values must use Variable/],
    [bytes(2, bytes(1, flat(32, true))), { type: 'string' }, 'UNSUPPORTED_FEATURE', /offsets cannot use direct buffer compression/],
    [bytes(2, concat([bytes(1, flat(32)), bytes(2, uint(1, 2n))])), { type: 'string' }, 'CORRUPT_FILE', /Variable descriptor is incomplete or compressed/],
    [bytes(9, bytes(1, flat(32, true))), {}, 'CORRUPT_FILE', /ByteStreamSplit width/],
    [bytes(4, concat([uint(1, 32n), bytes(3, bytes(3, empty))])), {}, 'UNSUPPORTED_FEATURE', /packed values must use Flat/],
    [bytes(5, concat([uint(1, 32n), bytes(2, uint(1, 2n))])), {}, 'CORRUPT_FILE', /InlineBitpacking descriptor is invalid/],
    [bytes(18, bytes(1, tensor(4, flat(32), true))), { type: 'float' }, 'CORRUPT_FILE', /Pcodec FixedSizeList values cannot contain child validity/],
    [bytes(3, bytes(1, Uint8Array.of(1))), { type: 'string' }, 'CORRUPT_FILE', /Constant values must use fixed-width/],
    [general(bytes(3, bytes(1, new Uint8Array(4)))), {}, 'CORRUPT_FILE', /General cannot wrap a zero-buffer/],
    [general(width(19, 32)), {}, 'CORRUPT_FILE', /IntegerBitpacking must be the direct/],
  ];
  for (const [index, [compression, options, code, message]] of cases.entries()) {
    await assert.rejects(() => decode(compression, options), { lanceCode: code, message }, `nested case ${index}`);
  }
});
