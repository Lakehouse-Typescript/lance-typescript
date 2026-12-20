import assert from 'node:assert/strict';
import { test } from 'node:test';
import { decodePrimitiveColumnLevelsPage } from '../dist/file/primitive-reader.js';
import { concatBytes as concat, encodeProtoBytes as bytes, encodeProtoUint as uint } from '../dist/protobuf/writer.js';

const empty = new Uint8Array();
const flat = (width) => bytes(1, uint(1, BigInt(width)));
const align = (n) => Math.ceil(n / 8) * 8;
function words(values, width = 32) {
  const result = new Uint8Array(values.length * width / 8);
  const view = new DataView(result.buffer);
  values.forEach((value, index) => width === 16
    ? view.setUint16(index * 2, value, true) : view.setUint32(index * 4, value, true));
  return result;
}

function chunk(buffers) {
  const headerSize = align(2 + buffers.length * 4);
  const result = new Uint8Array(headerSize + buffers.reduce((size, buffer) => size + align(buffer.length), 0));
  const view = new DataView(result.buffer);
  let offset = headerSize;
  buffers.forEach((buffer, index) => {
    view.setUint32(2 + index * 4, buffer.length, true);
    result.set(buffer, offset);
    offset += align(buffer.length);
  });
  return result;
}
const descriptor = (block) => words([(block.length / 8 - 1) * 16]);

function decode({ metadata, data, count = 2, rows = 2, compression = flat(32),
  bufferCount = 1, dictionary, dictionaryCount = 0, sparse = false, levels, layers = [1] } = {}) {
  const structure = sparse ? bytes(1, bytes(2, empty))
    : bytes(1, bytes(1, concat(layers.map((layer) => uint(1, BigInt(layer))))));
  const values = concat([bytes(1, compression), ...(levels === undefined ? [] : [bytes(2, levels)]),
    ...(dictionary === undefined ? [] : [bytes(3, concat([bytes(1, dictionary), uint(2, BigInt(dictionaryCount))]))]),
    uint(4, BigInt(bufferCount)), uint(5, BigInt(count))]);
  const page = { numRows: BigInt(rows), priority: 0n, buffers: Array.from({ length: dictionary ? 3 : 2 }, () => ({})),
    encoding: { layout: 'planar', location: { kind: 'direct' }, layoutPayload: concat([structure, bytes(2, bytes(1, values))]) } };
  const buffers = [metadata, data, ...(dictionary === undefined ? [] : [words([10, 20])])];
  return decodePrimitiveColumnLevelsPage({ version: { major: 2, minor: 3 }, materializedPageRowCount: Number,
    readPageBuffers: async () => buffers }, 0, 0, page, 'int32');
}

function levelChunk(values, repetitions, definitions) {
  const levelBuffers = [repetitions, definitions].filter((buffer) => buffer !== undefined);
  const headerSize = align(2 + levelBuffers.length * 2 + 4);
  const buffers = [...levelBuffers, values];
  const result = new Uint8Array(headerSize + buffers.reduce((size, buffer) => size + align(buffer.length), 0));
  const view = new DataView(result.buffer);
  view.setUint16(0, levelBuffers[0].length / 2, true);
  let headerOffset = 2, dataOffset = headerSize;
  for (const buffer of levelBuffers) {
    view.setUint16(headerOffset, buffer.length, true);
    headerOffset += 2;
  }
  view.setUint32(headerOffset, values.length, true);
  for (const buffer of buffers) {
    result.set(buffer, dataOffset);
    dataOffset += align(buffer.length);
  }
  return result;
}

test('validates Planar Chunked block boundaries and item counts', async () => {
  const block = chunk([words([7, 8])]);
  for (const sparse of [false, true]) {
    const options = { metadata: descriptor(block), data: block, sparse, count: sparse ? 0 : 2 };
    assert.deepEqual((await decode(options)).items.map((item) => item.value), [7, 8]);
    const tooLargeBuffer = block.slice();
    new DataView(tooLargeBuffer.buffer).setUint32(2, 100, true);
    const badPadding = block.slice();
    new DataView(badPadding.buffer).setUint32(2, 1, true);
    const cases = [
      [{ metadata: Uint8Array.of(1), data: block }, /32-bit chunk descriptors/u],
      [{ metadata: empty, data: block }, /32-bit chunk descriptors/u],
      [{ metadata: words([0, 16]), data: block }, /Non-final.*no value count/u],
      [{ metadata: words([18]), data: block }, /count does not match/u],
      [{ metadata: words([32]), data: block }, /extends past its data buffer/u],
      [{ metadata: descriptor(block), data: tooLargeBuffer }, /value buffer extends/u],
      [{ metadata: descriptor(block), data: badPadding }, /Flat buffer length/u],
      [{ metadata: descriptor(block), data: concat([block, new Uint8Array(8)]) }, /does not cover its items/u],
    ];
    for (const [change, message] of cases) {
      await assert.rejects(() => decode({ ...options, ...change }), { lanceCode: 'CORRUPT_FILE', message }, `${sparse}: ${message}`);
    }
  }
  const emptyPage = await decode({ metadata: empty, data: empty, count: 0, rows: 0 });
  assert.deepEqual(emptyPage.items, []);
  await assert.rejects(() => decode({ metadata: empty, data: empty, count: 0, rows: 2 }), {
    lanceCode: 'CORRUPT_FILE', message: /counts or page buffers/u,
  });
});

test('validates Planar Chunked dictionary indices and RLE buffers', async () => {
  const block = chunk([words([0, 2])]);
  await assert.rejects(() => decode({ metadata: descriptor(block), data: block, dictionary: flat(32), dictionaryCount: 2 }), {
    lanceCode: 'CORRUPT_FILE', message: /dictionary index is outside/u,
  });
  const rle = bytes(8, concat([bytes(1, flat(32)), bytes(2, flat(8))]));
  for (const [buffers, message] of [
    [[Uint8Array.of(1), Uint8Array.of(2)], /whole fixed-width values/u],
    [[words([7]), Uint8Array.of(1, 1)], /run lengths do not match/u],
    [[words([7]), Uint8Array.of(0)], /must be positive/u],
    [[words([7]), Uint8Array.of(3)], /must be positive/u],
    [[words([7]), Uint8Array.of(1)], /do not cover the scalar domain/u],
  ]) {
    const block = chunk(buffers);
    await assert.rejects(() => decode({ metadata: descriptor(block), data: block, compression: rle, bufferCount: 2 }), {
      lanceCode: 'CORRUPT_FILE', message,
    });
  }
});

test('validates Planar Chunked definition and repetition streams', async () => {
  const definitions = bytes(2, flat(16));
  const nullable = levelChunk(words([7, 8]), undefined, words([0, 1], 16));
  const options = { layers: [3], levels: definitions, metadata: descriptor(nullable), data: nullable };
  assert.deepEqual((await decode(options)).items.map((item) => item.value), [7, null]);
  const invalidLevel = levelChunk(words([7, 8]), undefined, words([0, 2], 16));
  await assert.rejects(() => decode({ ...options, metadata: descriptor(invalidLevel), data: invalidLevel }), {
    lanceCode: 'CORRUPT_FILE', message: /structural level exceeds/u,
  });
  await assert.rejects(() => decode({ ...options, levels: undefined }), {
    lanceCode: 'CORRUPT_FILE', message: /level streams do not match/u,
  });
  const truncated = nullable.slice();
  new DataView(truncated.buffer).setUint16(2, 100, true);
  await assert.rejects(() => decode({ ...options, data: truncated }), {
    lanceCode: 'CORRUPT_FILE', message: /definition buffer extends/u,
  });

  const repetitions = bytes(1, flat(16));
  const list = levelChunk(words([7, 8, 9]), words([1, 0, 1], 16));
  const listOptions = { layers: [1, 2], levels: repetitions, count: 3, metadata: descriptor(list), data: list };
  assert.deepEqual((await decode(listOptions)).items.map((item) => item.repetitionLevel), [1, 0, 1]);
  for (const [levels, message] of [[[1, 2, 1], /structural level exceeds/u], [[1, 0, 0], /do not match the page row count/u]]) {
    const data = levelChunk(words([7, 8, 9]), words(levels, 16));
    await assert.rejects(() => decode({ ...listOptions, metadata: descriptor(data), data }), { lanceCode: 'CORRUPT_FILE', message });
  }
  const badRepetition = list.slice();
  new DataView(badRepetition.buffer).setUint16(2, 100, true);
  await assert.rejects(() => decode({ ...listOptions, data: badRepetition }), {
    lanceCode: 'CORRUPT_FILE', message: /repetition buffer extends/u,
  });
});
