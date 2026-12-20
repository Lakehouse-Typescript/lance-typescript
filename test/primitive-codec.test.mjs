import assert from 'node:assert/strict';
import { test } from 'node:test';
import {
  writePrimitiveLanceFile,
  writePrimitiveLanceFileChunks,
  writePrimitiveLanceFileToSink,
} from '../dist/file/primitive-writer.js';
import { LanceFileReader } from '../dist/file/reader.js';
import { decodeScalar, primitiveBitWidth, primitiveByteWidth, variableOffsetBits } from '../dist/file/primitive-reader.js';
import { decodePcoFloatFile, floatBitsToNumber, numberToFloatBits } from '../dist/file/pco.js';
import { encodePcoFloatFile } from '../dist/file/pco-writer.js';
import { parseLanceDecimalType, lanceLogicalTypeUsesDecimal32Or64 } from '../dist/file/decimal.js';

function field(id, logicalType, nullable = true) {
  return { id, parentId: -1, name: `value_${id}`, logicalType, nullable, kind: 'leaf', metadata: new Map() };
}

function input(cases, minor) {
  return {
    schema: { fields: cases.map(([type], id) => field(id, type)), metadata: new Map() },
    columns: cases.map(([, values], fieldId) => ({ fieldId, values })),
    version: { major: 2, minor },
  };
}

async function collect(values) {
  const result = [];
  for await (const value of values) result.push(value);
  return result;
}

const bytes = (...values) => Uint8Array.of(...values);
const common = [
  ['bool', [true, false, null, true, null, false]],
  ['int8', [-128, -1, null, 0, 1, 127]],
  ['uint8', [0, 1, null, 127, 254, 255]],
  ['int16', [-32768, -17, null, 0, 15, 32767]],
  ['uint16', [0, 1, null, 255, 1024, 65535]],
  ['int32', [-2147483648, -123456, null, 0, 42, 2147483647]],
  ['uint32', [0, 1, null, 65536, 2147483648, 4294967295]],
  ['int64', [-(1n << 63n), -123456789n, null, 0n, 42n, (1n << 63n) - 1n]],
  ['uint64', [0n, 1n, null, 65536n, 1n << 63n, (1n << 64n) - 1n]],
  ['halffloat', [-2, -0.5, null, 0, 1.25, 65504]],
  ['float', [-2, -0.5, null, 0, 1.25, 123456]],
  ['double', [-2, -0.5, null, 0, 1.25, 123456.125]],
  ['date32:day', [-20000, -1, null, 0, 1, 20000]],
  ['date64:ms', [-86400000n, -1n, null, 0n, 1n, 86400000n]],
  ['time32:s', [0, 1, null, 30, 100, 86399]],
  ['time32:ms', [0, 1, null, 30000, 100000, 86399999]],
  ['time64:us', [0n, 1n, null, 30000n, 100000n, 86399999999n]],
  ['time64:ns', [0n, 1n, null, 30000n, 100000n, 86399999999999n]],
  ['timestamp:us:UTC', [-123n, -1n, null, 0n, 1n, 123n]],
  ['duration:ns', [-123n, -1n, null, 0n, 1n, 123n]],
  ['decimal:128:38:2', [-(10n ** 30n), -1n, null, 0n, 1n, 10n ** 30n]],
  ['decimal:256:76:9', [-(10n ** 60n), -1n, null, 0n, 1n, 10n ** 60n]],
  ['fixed_size_binary:3', [bytes(0, 1, 2), bytes(255, 1, 0), null, bytes(1, 2, 3), bytes(0, 0, 0), bytes(9, 8, 7)]],
  ['lance.bfloat16', [bytes(0, 1), bytes(255, 1), null, bytes(1, 2), bytes(0, 0), bytes(9, 8)]],
  ['string', ['', 'café', null, '🦊', 'a'.repeat(80), 'café']],
  ['large_string', ['', 'café', null, '🦊', 'a'.repeat(80), 'café']],
  ['binary', [bytes(), bytes(1, 2), null, bytes(255), bytes(0, 1, 2), bytes(1, 2)]],
  ['large_binary', [bytes(), bytes(1, 2), null, bytes(255), bytes(0, 1, 2), bytes(1, 2)]],
  ['json', [bytes(123, 125), bytes(91, 93), null, bytes(49), bytes(48), bytes(34, 34)]],
];

for (const minor of [1, 2, 3]) {
  test(`round-trips primitive types in Lance 2.${minor}`, async () => {
    const cases = minor === 3
      ? [...common, ['decimal:32:9:2', [-12345n, -1n, null, 0n, 1n, 12345n]],
        ['decimal:64:18:4', [-(10n ** 16n), -1n, null, 0n, 1n, 10n ** 16n]]]
      : common;
    const file = writePrimitiveLanceFile(input(cases, minor));
    const reader = await LanceFileReader.open(file, { enableUnstableFileVersion23: true });
    assert.equal(reader.numRows, 6n);
    for (const [index, [type, expected]] of cases.entries()) {
      assert.deepEqual(await collect(reader.streamPrimitiveColumn(index, type)), expected, type);
    }
  });
}

test('writes identical files as chunks and through an asynchronous sink', async () => {
  const spec = input([['int32', [1, null, 2, 3, 4, 5]], ['string', ['a', '', null, 'b', 'c', 'a']]], 2);
  spec.globalBuffers = [bytes(4, 5, 6)];
  const expected = writePrimitiveLanceFile(spec);
  const chunks = [...writePrimitiveLanceFileChunks(spec)];
  assert.deepEqual(Buffer.concat(chunks), Buffer.from(expected));
  const received = [];
  const size = await writePrimitiveLanceFileToSink(spec, async (chunk) => { received.push(chunk); });
  assert.equal(size, BigInt(expected.length));
  assert.deepEqual(Buffer.concat(received), Buffer.from(expected));
  const reader = await LanceFileReader.open(expected);
  assert.deepEqual(await reader.readGlobalBuffer(1), bytes(4, 5, 6));
  await assert.rejects(() => reader.readGlobalBuffer(2), /out of range/u);
});

test('handles empty, constant, all-null, sparse, and repeated columns', async () => {
  for (const minor of [1, 2, 3]) {
    const empty = writePrimitiveLanceFile(input([['int32', []], ['string', []]], minor));
    const emptyReader = await LanceFileReader.open(empty, { enableUnstableFileVersion23: true });
    assert.deepEqual(await collect(emptyReader.streamPrimitiveColumn(0, 'int32')), []);
    const size = 256;
    const cases = [
      ['int32', Array(size).fill(7)],
      ['int32', Array(size).fill(null)],
      ['int32', Array.from({ length: size }, (_, i) => i % 23 === 0 ? i : null)],
      ['uint16', Array.from({ length: size }, (_, i) => (i * 7) % 32)],
      ['string', Array.from({ length: size }, (_, i) => i % 11 === 0 ? null : `word-${i % 4}`)],
      ['string', Array(size).fill('same')],
    ];
    const reader = await LanceFileReader.open(writePrimitiveLanceFile(input(cases, minor)), {
      enableUnstableFileVersion23: true,
    });
    for (const [index, [type, expected]] of cases.entries()) {
      assert.deepEqual(await collect(reader.streamPrimitiveColumn(index, type)), expected, type);
    }
  }
});

test('validates primitive values, file options, and decimal types', async () => {
  assert.throws(() => writePrimitiveLanceFile(input([['bool', [1]]], 2)), /boolean values/u);
  assert.throws(() => writePrimitiveLanceFile(input([['uint8', [-1]]], 2)), /range/u);
  assert.throws(() => writePrimitiveLanceFile(input([['decimal:128:38:2', [1]]], 2)), /bigint/u);
  assert.throws(() => writePrimitiveLanceFile(input([['fixed_size_binary:3', [bytes(1)]]], 2)), /3 bytes/u);
  assert.throws(() => writePrimitiveLanceFile(input([['string', [5]]], 2)), /string values/u);
  const spec = input([['int32', [1]]], 2);
  spec.schema.fields[0].nullable = false;
  spec.columns[0].values = [null];
  assert.throws(() => writePrimitiveLanceFile(spec), /not nullable/u);
  await assert.rejects(() => LanceFileReader.open(bytes(1, 2, 3)), /too short/u);
  const valid = writePrimitiveLanceFile(input([['int32', [1]]], 3));
  await assert.rejects(() => LanceFileReader.open(valid), /opt-in/u);
  await assert.rejects(() => LanceFileReader.open(valid, { maxMaterializedPageRows: 0 }), /positive/u);
  await assert.rejects(() => LanceFileReader.open(valid, { maxDecompressedBufferBytes: -1 }), /positive/u);
  assert.deepEqual(parseLanceDecimalType('decimal:256:76:-3'), { bitWidth: 256, precision: 76, scale: -3 });
  assert.equal(lanceLogicalTypeUsesDecimal32Or64('fixed_size_list:decimal:64:18:2:3'), true);
  assert.throws(() => parseLanceDecimalType('decimal:32:10:0'), /precision or scale/u);
  assert.throws(() => parseLanceDecimalType('decimal:12:2:0'), /Invalid/u);
  assert.equal(primitiveBitWidth('bool'), 1);
  assert.equal(primitiveByteWidth('uint64'), 8);
  assert.equal(variableOffsetBits('large_string'), 64);
  assert.throws(() => decodeScalar(bytes(2), 0, 'bool'), /Invalid boolean/u);
  assert.throws(() => decodeScalar(bytes(1), 0, 'int32'), /past the page/u);
});

test('rounds half floats at subnormal and overflow boundaries', async () => {
  const values = [0, -0, 2 ** -26, 2 ** -25, 2 ** -25 + 2 ** -35, -(2 ** -25 + 2 ** -35),
    2 ** -24, 3 * 2 ** -25, 2 ** -14 - 2 ** -25, 2 ** -14,
    1 + 2 ** -11, 1 + 3 * 2 ** -11, 65519, 65520, -Infinity, Infinity, NaN];
  const expected = values.map((value) => floatBitsToNumber(numberToFloatBits(value, 16), 16));
  assert.equal(expected[4], 2 ** -24);
  for (const minor of [1, 2, 3]) {
    const reader = await LanceFileReader.open(writePrimitiveLanceFile(input([['halffloat', values]], minor)), {
      enableUnstableFileVersion23: true,
    });
    assert.deepEqual(await collect(reader.streamPrimitiveColumn(0, 'halffloat')), expected);
  }
});

test('preserves raw floating-point words through Pcodec at every width', () => {
  for (const width of [16, 32, 64]) {
    const byteWidth = width / 8;
    const values = Array.from({ length: 96 }, (_, i) => (i - 48) / 8);
    const raw = new Uint8Array(values.length * byteWidth);
    const view = new DataView(raw.buffer);
    for (const [index, value] of values.entries()) {
      const bits = numberToFloatBits(value, width);
      assert.equal(floatBitsToNumber(bits, width), value);
      if (width === 16) view.setUint16(index * byteWidth, Number(bits), true);
      else if (width === 32) view.setUint32(index * byteWidth, Number(bits), true);
      else view.setBigUint64(index * byteWidth, bits, true);
    }
    for (const level of [0, 4, 12]) {
      const encoded = encodePcoFloatFile(raw, width, 32, 3, level);
      const expected = new Uint8Array(raw.length);
      for (let position = 0; position < 3; position += 1) {
        for (let row = 0; row < 32; row += 1) {
          const start = (row * 3 + position) * byteWidth;
          expected.set(raw.subarray(start, start + byteWidth), (position * 32 + row) * byteWidth);
        }
      }
      assert.deepEqual(decodePcoFloatFile(encoded, width, values.length), expected);
    }
    assert.throws(() => encodePcoFloatFile(raw, width, 1), /count/u);
    assert.throws(() => decodePcoFloatFile(bytes(0, 0, 0, 0), width, 1), /magic/u);
  }
});
