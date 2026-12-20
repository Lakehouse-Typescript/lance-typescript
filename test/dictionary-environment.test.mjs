import assert from 'node:assert/strict';
import { test } from 'node:test';
import { zstdCompressSync, zstdDecompressSync } from 'node:zlib';
import { writePrimitiveLanceFile } from '../dist/file/primitive-writer.js';
import { LanceFileReader } from '../dist/file/reader.js';

const defaults = {
  LANCE_ENCODING_DICT_TOO_SMALL: '100',
  LANCE_ENCODING_DICT_DIVISOR: '2',
  LANCE_ENCODING_DICT_MAX_CARDINALITY: '100000',
  LANCE_ENCODING_DICT_SIZE_RATIO: '0.8',
  LANCE_ENCODING_DICT_VALUES_COMPRESSION: 'lz4',
  LANCE_ENCODING_DICT_VALUES_COMPRESSION_LEVEL: undefined,
};
const values = Array.from({ length: 2048 }, (_, index) => (index * 23) % 17);

function withEnvironment(overrides, run) {
  const previous = Object.fromEntries(Object.keys(defaults).map((key) => [key, process.env[key]]));
  const set = (entries) => {
    for (const [key, value] of Object.entries(entries)) {
      if (value === undefined) delete process.env[key];
      else process.env[key] = value;
    }
  };
  try {
    set({ ...defaults, ...overrides });
    return run();
  } finally {
    set(previous);
  }
}

function write(metadata = {}, encoders = {}) {
  const encoded = new Map(Object.entries(metadata).map(([key, value]) =>
    [`lance-encoding:${key}`, new TextEncoder().encode(value)]));
  return writePrimitiveLanceFile({ version: { major: 2, minor: 3 },
    schema: { metadata: new Map(), fields: [{ id: 0, parentId: -1, name: 'value', kind: 'leaf',
      logicalType: 'int32', nullable: false, metadata: encoded }] },
    columns: [{ fieldId: 0, values }], compressionEncoders: encoders });
}

test('validates dictionary environment settings', () => {
  for (const [key, value, message] of [
    ['LANCE_ENCODING_DICT_TOO_SMALL', '01', /LANCE_ENCODING_DICT_TOO_SMALL/u],
    ['LANCE_ENCODING_DICT_DIVISOR', '1', /dict-divisor must be at least 2/u],
    ['LANCE_ENCODING_DICT_MAX_CARDINALITY', '9007199254740992', /LANCE_ENCODING_DICT_MAX_CARDINALITY/u],
    ['LANCE_ENCODING_DICT_SIZE_RATIO', 'Infinity', /Dictionary size ratio/u],
    ['LANCE_ENCODING_DICT_VALUES_COMPRESSION', 'other', /Dictionary value compression/u],
    ['LANCE_ENCODING_DICT_VALUES_COMPRESSION_LEVEL', '3', /LZ4 dictionary value compression/u],
  ]) {
    withEnvironment({ [key]: value }, () => assert.throws(() => write(),
      { lanceCode: 'INVALID_ARGUMENT', message }, key));
  }
});

test('field metadata overrides dictionary environment settings', async () => {
  const levels = [];
  const file = withEnvironment({
    LANCE_ENCODING_DICT_DIVISOR: 'invalid', LANCE_ENCODING_DICT_SIZE_RATIO: 'invalid',
    LANCE_ENCODING_DICT_VALUES_COMPRESSION: 'invalid', LANCE_ENCODING_DICT_VALUES_COMPRESSION_LEVEL: 'invalid',
  }, () => write({ 'dict-divisor': '2', 'dict-size-ratio': '1', 'dict-values-compression': 'zstd',
    'dict-values-compression-level': '5' }, { zstd(input, level) {
    levels.push(level);
    return zstdCompressSync(input);
  } }));
  assert.ok(levels.length > 0);
  assert.ok(levels.every((level) => level === 5));
  const reader = await LanceFileReader.open(file, { enableUnstableFileVersion23: true,
    compressionCodecs: { zstd: (input) => zstdDecompressSync(input) } });
  const decoded = [];
  for await (const value of reader.streamPrimitiveColumn(0, 'int32')) decoded.push(value);
  assert.deepEqual(decoded, values);
});
