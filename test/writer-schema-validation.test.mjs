import assert from 'node:assert/strict';
import { test } from 'node:test';
import { writePrimitiveLanceFile } from '../dist/file/primitive-writer.js';

const encoder = new TextEncoder();
const metadata = (values) => new Map(Object.entries(values).map(([key, value]) =>
  [`lance-encoding:${key}`, encoder.encode(value)]));
const field = (id, logicalType, options = {}) => ({
  id, parentId: -1, name: `field_${id}`, kind: 'leaf', nullable: true, logicalType,
  metadata: new Map(), ...options,
});
const rootStruct = (values = {}) => field(0, 'struct', { kind: 'parent', metadata: metadata(values) });
const child = (id, type, options = {}) => field(id, type, { parentId: 0, nullable: false, ...options });

function write(fields, minor = 3, compressionEncoders) {
  return writePrimitiveLanceFile({
    version: { major: 2, minor }, compressionEncoders,
    schema: { fields, metadata: new Map() },
    columns: fields.filter((item) => item.parentId === -1).map((item) => ({ fieldId: item.id, values: [null] })),
  });
}

function fails(fields, code, minor = 3, codecs) {
  assert.throws(() => write(fields, minor, codecs), { lanceCode: code },
    fields.map((item) => `${item.name} ${item.logicalType}`).join(', '));
}

test('validates field relationships and packed struct schemas', () => {
  fails([field(0, 'int32'), field(0, 'int32')], 'INVALID_ARGUMENT');
  fails([field(0, 'int32'), field(1, 'int32', { parentId: 9 })], 'INVALID_ARGUMENT');
  fails([field(0, 'int32', { metadata: metadata({ packed: 'true' }) })], 'INVALID_ARGUMENT');
  fails([rootStruct({ blob: 'true' })], 'UNSUPPORTED_VERSION', 1);
  fails([rootStruct({ packed: 'true' })], 'UNSUPPORTED_FEATURE');
  fails([rootStruct({ packed: 'true' }), child(1, 'int32', { nullable: true })], 'UNSUPPORTED_FEATURE');
  fails([rootStruct({ packed: 'true' }), child(1, 'int32', { name: 'same' }),
    child(2, 'int32', { name: 'same' })], 'INVALID_ARGUMENT');
  fails([rootStruct({ packed: 'true' }), child(1, 'string')], 'UNSUPPORTED_FEATURE', 1);
  fails([rootStruct({ packed: 'true' }), child(1, 'struct', { kind: 'parent' }),
    field(2, 'int32', { parentId: 1, nullable: false })], 'UNSUPPORTED_FEATURE', 1);
  fails([field(0, 'list', { kind: 'repeated' })], 'UNSUPPORTED_FEATURE');
  fails([field(0, 'map', { kind: 'repeated' })], 'UNSUPPORTED_VERSION', 1);
  fails([field(0, 'map', { kind: 'repeated' })], 'INVALID_ARGUMENT');
});

test('validates codec metadata and version requirements before writing', () => {
  const scalar = (type, values) => [field(0, type, { metadata: metadata(values) })];
  const codecs = { zstd: (input) => input, lz4: (input) => input };
  const cases = [
    [scalar('int32', { compression: 'fsst' }), 'UNSUPPORTED_FEATURE'],
    [scalar('string', { compression: 'fsst', 'compression-level': '1' }), 'INVALID_ARGUMENT'],
    [scalar('float', { compression: 'pcodec' }), 'UNSUPPORTED_VERSION', 2],
    [scalar('float', { compression: 'pcodec', 'compression-level': 'x' }), 'INVALID_ARGUMENT'],
    [scalar('float', { compression: 'pcodec', 'compression-level': '-1' }), 'INVALID_ARGUMENT'],
    [scalar('int16', { bss: 'on' }), 'UNSUPPORTED_FEATURE', 2],
    [scalar('int32', { bss: 'other' }), 'INVALID_ARGUMENT'],
    [scalar('fixed_size_list:int32:4', { 'axis-delta': 'on:0' }), 'UNSUPPORTED_VERSION', 2],
    [scalar('int32', { 'axis-delta': 'on:0' }), 'INVALID_ARGUMENT'],
    [scalar('fixed_size_list:int32:4', { 'axis-delta': 'on:1' }), 'INVALID_ARGUMENT'],
    [scalar('fixed_size_list:int32:4', { 'axis-delta': 'invalid' }), 'INVALID_ARGUMENT'],
    [scalar('fixed_size_list:float:4', { 'axis-delta': 'on:0' }), 'UNSUPPORTED_FEATURE'],
    [scalar('string', { compression: 'unknown' }), 'UNSUPPORTED_FEATURE'],
    [scalar('string', { compression: 'none', 'compression-level': '1' }), 'INVALID_ARGUMENT'],
    [scalar('string', { compression: 'zstd', 'compression-level': 'x' }), 'INVALID_ARGUMENT'],
    [scalar('string', { compression: 'zstd', 'compression-level': '23' }), 'INVALID_ARGUMENT'],
    [scalar('string', { compression: 'lz4', 'compression-level': '1' }), 'INVALID_ARGUMENT'],
    [scalar('int32', { 'dict-values-compression': 'other' }), 'INVALID_ARGUMENT'],
    [scalar('int32', { 'dict-values-compression': 'none', 'dict-values-compression-level': '1' }), 'INVALID_ARGUMENT'],
    [scalar('int32', { 'dict-values-compression': 'lz4', 'dict-values-compression-level': '1' }), 'INVALID_ARGUMENT'],
    [scalar('int32', { 'dict-values-compression': 'zstd', 'dict-values-compression-level': '23' }), 'INVALID_ARGUMENT'],
  ];
  for (const [fields, code, minor = 3] of cases) fails(fields, code, minor, codecs);
  fails(scalar('int32', { compression: 'zstd' }), 'UNSUPPORTED_FEATURE');
  for (const [key, value, code] of [
    ['compression', 'pcodec', 'UNSUPPORTED_FEATURE'],
    ['compression', 'fsst', 'UNSUPPORTED_FEATURE'],
    ['bss', 'on', 'INVALID_ARGUMENT'],
  ]) {
    fails([rootStruct({ [key]: value }), child(1, 'int32')], code);
  }
});

test('validates codec metadata text, limits, and dictionary settings', () => {
  const cases = [
    ['float', { alp: Uint8Array.of(255) }, /alp must be valid UTF-8/u],
    ['float', { alp: 'invalid' }, /alp must be off, on, or auto/u],
    ['float', { bss: Uint8Array.of(255) }, /bss must be valid UTF-8/u],
    ['int32', { compression: Uint8Array.of(255) }, /compression must be valid UTF-8/u],
    ['fixed_size_list:int32:2', { 'axis-delta': 'on:9007199254740992' }, /axis must be a non-negative safe integer/u],
    ['int32', { 'dict-divisor': '1' }, /dict-divisor must be at least 2/u],
    ['int32', { 'dict-divisor': '2.2' }, /dict-divisor must be a non-negative integer/u],
    ['int32', { 'dict-size-ratio': '' }, /Dictionary size ratio/u],
    ['int32', { 'dict-size-ratio': 'NaN' }, /Dictionary size ratio/u],
    ['int32', { 'dict-size-ratio': '1.1' }, /Dictionary size ratio/u],
    ['int32', { compression: 'zstd', 'compression-level': '9007199254740992' }, /Compression level must fit/u],
    ['int32', { 'dict-values-compression': 'zstd', 'dict-values-compression-level': '1.1' }, /level must be an integer/u],
    ['int32', { 'dict-values-compression': 'zstd', 'dict-values-compression-level': '9007199254740992' }, /level must fit/u],
    ['int32', { 'dict-values-compression': 'zstd', 'dict-values-compression-level': '23' }, /level must be between/u],
  ];
  for (const [logicalType, settings, message] of cases) {
    const encoded = new Map(Object.entries(settings).map(([key, value]) => [
      `lance-encoding:${key}`, typeof value === 'string' ? encoder.encode(value) : value,
    ]));
    const schema = { metadata: new Map(), fields: [field(0, logicalType, { metadata: encoded })] };
    const values = Array.from({ length: 120 }, (_, index) =>
      logicalType.startsWith('fixed_size_list:') ? [index, index] : index % 3);
    assert.throws(() => writePrimitiveLanceFile({
      schema, version: { major: 2, minor: 3 }, columns: [{ fieldId: 0, values }],
      compressionEncoders: { zstd: (bytes) => bytes, lz4: (bytes) => bytes },
    }), { lanceCode: 'INVALID_ARGUMENT', message }, JSON.stringify(settings));
  }
});
