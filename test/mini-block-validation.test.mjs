import assert from 'node:assert/strict';
import { test } from 'node:test';
import { LanceFileReader } from '../dist/file/reader.js';
import { writePrimitiveLanceFile } from '../dist/file/primitive-writer.js';
import { decodePackedStructPage, decodePrimitiveColumnLevelsPage } from '../dist/file/primitive-reader.js';
import { readProtoFields } from '../dist/protobuf/wire.js';
import { concatBytes as concat, encodeProtoBytes as bytes, encodeProtoUint as uint } from '../dist/protobuf/writer.js';

const empty = new Uint8Array();
const flat = (width) => bytes(1, uint(1, BigInt(width)));
const list = (width, child, valid = false) => bytes(11, concat([
  uint(1, BigInt(width)), bytes(2, child), ...(valid ? [uint(3, 1n)] : []),
]));
const rle = (values, lengths) => bytes(8, concat([bytes(1, values), bytes(2, lengths)]));
const general = (child) => bytes(10, concat([bytes(1, uint(1, 2n)), bytes(3, child)]));
function decode(compression, { type = 'int32', layers = [1], repetition, definition, depth, dict, dictCount,
  count = 2, rows = 2n, buffers = 1, data = [Uint8Array.of(0, 0), new Uint8Array(8)], omit = false } = {}) {
  const descriptor = concat([
    ...(repetition === undefined ? [] : [bytes(1, repetition)]),
    ...(definition === undefined ? [] : [bytes(2, definition)]),
    ...(omit ? [] : [bytes(3, compression)]),
    ...(dict === undefined ? [] : [bytes(4, dict)]),
    ...(dictCount === undefined ? [] : [uint(5, BigInt(dictCount))]),
    ...layers.map((layer) => uint(6, BigInt(layer))),
    uint(7, BigInt(buffers)), ...(depth === undefined ? [] : [uint(8, BigInt(depth))]),
    uint(9, BigInt(count)),
  ]);
  const page = { numRows: rows, priority: 0n, buffers: Array.from({ length: data.length }, () => ({})),
    encoding: { layout: 'mini-block', typeUrl: 'type.googleapis.com/lance.encodings21.PageLayout',
      location: { kind: 'direct' }, layoutPayload: bytes(1, descriptor) } };
  return decodePrimitiveColumnLevelsPage({ version: { major: 2, minor: 2 },
    readPageBuffers: async () => data }, 0, 0, page, type);
}

test('rejects malformed MiniBlock descriptors and chunks', async () => {
  const cases = [
    [flat(32), { layers: [7] }, 'CORRUPT_FILE', /unknown structural layer/],
    [flat(32), { layers: [1, 4] }, 'CORRUPT_FILE', /list layers and repetition/],
    [flat(32), { layers: [1, 4], repetition: flat(16) }, 'CORRUPT_FILE', /require a repetition index/],
    [flat(32), { depth: 1 }, 'CORRUPT_FILE', /index has no repetition/],
    [flat(32), { omit: true }, 'CORRUPT_FILE', /layout is incomplete/],
    [flat(32), { dictCount: 1 }, 'CORRUPT_FILE', /count has no dictionary/],
    [bytes(10, empty), {}, 'CORRUPT_FILE', /General mini-block encoding is incomplete/],
    [empty, {}, 'CORRUPT_FILE', /exactly one variant/],
    [list(0, flat(32)), {}, 'CORRUPT_FILE', /descriptor is incomplete/],
    [list(2, empty), {}, 'CORRUPT_FILE', /child encoding must contain exactly one/],
    [list(2, bytes(2, empty)), {}, 'UNSUPPORTED_FEATURE', /leaves must use Flat or Constant/],
    [list(2, flat(32), true), {}, 'CORRUPT_FILE', /buffer count/],
    [flat(32), { buffers: 2 }, 'CORRUPT_FILE', /require one buffer/],
    [bytes(6, empty), {}, 'CORRUPT_FILE', /FSST encoding is incomplete/],
    [bytes(6, concat([bytes(1, empty), bytes(2, flat(32))])), {}, 'UNSUPPORTED_FEATURE', /FSST values must use Variable/],
    [bytes(2, empty), { type: 'string' }, 'UNSUPPORTED_FEATURE', /Compressed variable-width/],
    [bytes(2, bytes(1, flat(16))), { type: 'string' }, 'UNSUPPORTED_FEATURE', /offsets must use 32-bit/],
    [bytes(5, empty), { buffers: 2 }, 'CORRUPT_FILE', /InlineBitpacking mini-block values require one buffer/],
    [bytes(5, empty), { type: 'float' }, 'UNSUPPORTED_FEATURE', /InlineBitpacking is not supported/],
    [bytes(8, empty), {}, 'CORRUPT_FILE', /RLE descriptor is incomplete/],
    [rle(bytes(3, empty), flat(8)), {}, 'UNSUPPORTED_FEATURE', /Flat or General/],
    [rle(general(bytes(3, empty)), flat(8)), {}, 'UNSUPPORTED_FEATURE', /General child must use Flat/],
    [rle(flat(0), flat(8)), {}, 'CORRUPT_FILE', /width is invalid/],
    [rle(flat(32), flat(64)), {}, 'CORRUPT_FILE', /run lengths must use/],
    [rle(flat(32), flat(8)), {}, 'CORRUPT_FILE', /require two buffers/],
    [bytes(9, uint(1, 16n)), {}, 'CORRUPT_FILE', /requires 32- or 64-bit/],
    [bytes(9, uint(1, 64n)), {}, 'CORRUPT_FILE', /width does not match/],
    [bytes(12, empty), {}, 'CORRUPT_FILE', /PackedStruct value layout is incomplete/],
    [bytes(12, concat([uint(1, 32n), bytes(2, bytes(3, empty))])), {}, 'UNSUPPORTED_FEATURE', /must use Flat/],
    [flat(32), { count: 1 }, 'CORRUPT_FILE', /item count does not match/],
    [flat(32), { data: [empty] }, 'CORRUPT_FILE', /unexpected number of buffers/],
    [flat(32), { data: [empty, empty] }, 'CORRUPT_FILE', /metadata has an invalid length/],
    [flat(32), { data: [Uint8Array.of(16, 0, 0, 0), empty] }, 'CORRUPT_FILE', /Non-final mini-block chunk/],
    [flat(32), { data: [Uint8Array.of(0, 0), empty] }, 'CORRUPT_FILE', /extends past its data buffer/],
    [flat(32), { data: [Uint8Array.of(16, 0), new Uint8Array(16)] }, 'CORRUPT_FILE', /cover their chunk/],
  ];
  for (const [index, [compression, options, code, message]] of cases.entries()) {
    await assert.rejects(() => decode(compression, options), { lanceCode: code, message }, `case ${index}`);
  }
});

test('checks MiniBlock value types and chunk boundaries', async () => {
  const variable = bytes(2, bytes(1, flat(32)));
  const split = bytes(9, uint(1, 32n));
  const cases = [
    [flat(32), { type: 'string' }, 'CORRUPT_FILE', /value encoding does not match/],
    [flat(32), { type: 'fixed_size_list:int32:2' }, 'CORRUPT_FILE', /value encoding does not match/],
    [variable, { type: 'large_string' }, 'CORRUPT_FILE', /offset width does not match/],
    [rle(flat(32), flat(8)), { type: 'bool', buffers: 2 }, 'CORRUPT_FILE', /fixed-width encoding/],
    [rle(flat(32), flat(8)), { type: 'int64', buffers: 2 }, 'CORRUPT_FILE', /RLE width/],
    [split, { type: 'int64' }, 'CORRUPT_FILE', /ByteStreamSplit width/],
    [flat(32), { data: [Uint8Array.of(1, 0), new Uint8Array(8)], count: 3, rows: 3n, layers: [1],
      definition: flat(16) }, 'CORRUPT_FILE', /Final mini-block count/],
    [flat(32), { data: [Uint8Array.of(1, 0, 0, 0), new Uint8Array(16)], count: 1, rows: 1n, layers: [1],
      definition: flat(16) }, 'CORRUPT_FILE', /chunk value counts exceed/],
    [flat(32), { data: [Uint8Array.of(0, 0), new Uint8Array(8)], count: 0, rows: 0n, layers: [1],
      definition: flat(16) }, 'CORRUPT_FILE', /chunk has no leaf values/],
    [flat(32), { data: [Uint8Array.of(0, 0), new Uint8Array(8)], layers: [1],
      repetition: flat(16), depth: 1 }, 'CORRUPT_FILE', /list layers and repetition/],
  ];
  for (const [compression, options, code, message] of cases) {
    await assert.rejects(() => decode(compression, options), { lanceCode: code, message });
  }
  const truncated = new Uint8Array(8);
  await assert.rejects(() => decode(rle(flat(32), flat(8)), { layers: [3, 4], repetition: flat(16), definition: flat(16),
    depth: 1, buffers: 2, data: [Uint8Array.of(0, 0), truncated, new Uint8Array(8)] }),
  { lanceCode: 'CORRUPT_FILE', message: /chunk header is truncated/ });

  const chunk = (definitions, valueSize = 8) => {
    const block = new Uint8Array(32);
    const view = new DataView(block.buffer);
    [2, 4, 4, valueSize].forEach((value, index) => view.setUint16(index * 2, value, true));
    [1, 1].forEach((value, index) => view.setUint16(8 + index * 2, value, true));
    definitions.forEach((value, index) => view.setUint16(16 + index * 2, value, true));
    return [Uint8Array.of(48, 0), block, new Uint8Array(8)];
  };
  for (const [data, message] of [
    [chunk([2, 0]), /structural level exceeds/],
    [chunk([1, 0]), /levels do not map/],
    [chunk([0, 0], 65535), /value buffer extends past/],
    [chunk([0, 0], 0), /value buffers do not cover/],
  ]) {
    await assert.rejects(() => decode(flat(32), { layers: [1, 4], repetition: flat(16),
      definition: flat(16), depth: 1, data }), { lanceCode: 'CORRUPT_FILE', message });
  }
});

test('reads constant-null MiniBlock tensor leaves and validates their buffers', async () => {
  const constant = bytes(3, empty);
  const tensor = list(2, constant, true);
  const block = (validity, valueSize = 0) => {
    const data = new Uint8Array(valueSize === 0 ? 16 : 24);
    const view = new DataView(data.buffer);
    view.setUint16(2, 1, true);
    view.setUint16(4, valueSize, true);
    data[8] = validity;
    return [Uint8Array.of((data.length / 8 - 1) * 16, 0), data];
  };
  const options = (data) => ({ type: 'fixed_size_list:int32:2', buffers: 2, data });
  const page = await decode(tensor, options(block(0)));
  assert.deepEqual(page.items.map((item) => item.value), [[null, null], [null, null]]);
  await assert.rejects(() => decode(tensor, options(block(1))),
    { lanceCode: 'CORRUPT_FILE', message: /Constant null FixedSizeList leaf has a valid item/ });
  await assert.rejects(() => decode(tensor, options(block(0, 1))),
    { lanceCode: 'CORRUPT_FILE', message: /unexpected value buffer/ });
  const noValidity = new Uint8Array(8);
  await assert.rejects(() => decode(list(2, constant), {
    type: 'fixed_size_list:int32:2', data: [Uint8Array.of(0, 0), noValidity],
  }), { lanceCode: 'CORRUPT_FILE', message: /require item validity/ });
});

test('checks MiniBlock PackedStruct field widths against the schema', async () => {
  const field = (id, parentId, name, kind, logicalType, metadata = new Map()) =>
    ({ id, parentId, name, kind, logicalType, nullable: false, metadata });
  const fields = [field(0, -1, 'packed', 'parent', 'struct',
    new Map([['lance-encoding:packed', new TextEncoder().encode('true')]])),
  field(1, 0, 'x', 'leaf', 'int32'), field(2, 0, 'y', 'leaf', 'int32')];
  const reader = await LanceFileReader.open(writePrimitiveLanceFile({ version: { major: 2, minor: 1 },
    schema: { fields, metadata: new Map() }, columns: [{ fieldId: 0, values: [{ x: 1, y: 2 }, { x: 3, y: 4 }] }] }));
  const page = (await reader.readColumn(0)).pages[0];
  const schema = [{ name: 'x', logicalType: 'int32', nullable: false },
    { name: 'y', logicalType: 'int32', nullable: false }];
  assert.deepEqual(await decodePackedStructPage(reader, 0, 0, page, schema), [{ x: 1, y: 2 }, { x: 3, y: 4 }]);
  await assert.rejects(() => decodePackedStructPage(reader, 0, 0, page, [{ ...schema[0], nullable: true }, schema[1]]),
    { lanceCode: 'UNSUPPORTED_FEATURE', message: /fields must be non-nullable/ });
  await assert.rejects(() => decodePackedStructPage(reader, 0, 0, page, schema.slice(0, 1)),
    { lanceCode: 'CORRUPT_FILE', message: /field metadata does not match/ });
  const layout = readProtoFields(page.encoding.layoutPayload)[0].bytes;
  const replace = (data, tag, replacement) => concat(readProtoFields(data)
    .map((entry) => entry.number === tag ? replacement : entry.encoded));
  const packed = readProtoFields(layout).find((entry) => entry.number === 3).bytes;
  const packedValue = readProtoFields(packed)[0].bytes;
  const packedFields = readProtoFields(packedValue);
  const firstWidth = packedFields.findIndex((entry) => entry.number === 1);
  const changed = concat(packedFields.map((entry, index) => index === firstWidth ? uint(1, 16n) : entry.encoded));
  const payload = bytes(1, replace(layout, 3, bytes(3, bytes(12, changed))));
  const modified = { ...page, encoding: { ...page.encoding, layoutPayload: payload } };
  await assert.rejects(() => decodePackedStructPage(reader, 0, 0, modified, schema),
    { lanceCode: 'CORRUPT_FILE', message: /width does not match field x/ });
});
