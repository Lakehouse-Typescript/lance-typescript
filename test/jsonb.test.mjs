import assert from 'node:assert/strict';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import * as arrow from 'arrow-typescript';
import { createLanceDataset, LanceDataset } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';
import { decodeLanceJsonText, encodeLanceJsonText } from '../dist/table/jsonb.js';

function scalar(type, payload = new Uint8Array()) {
  const bytes = new Uint8Array(8 + payload.length);
  const view = new DataView(bytes.buffer);
  view.setUint32(0, 0x20000000);
  view.setUint32(4, ((type << 28) | payload.length) >>> 0);
  bytes.set(payload, 8);
  return bytes;
}

function extension(tag, fields) {
  const bytes = new Uint8Array(1 + fields.reduce((size, [width]) => size + width, 0));
  const view = new DataView(bytes.buffer);
  bytes[0] = tag;
  let offset = 1;
  for (const [width, value] of fields) {
    if (width === 1) view.setInt8(offset, value);
    else if (width === 4) view.setInt32(offset, value);
    else if (width === 8) view.setBigInt64(offset, value);
    offset += width;
  }
  return scalar(6, bytes);
}

test('matches upstream JSONB bytes and reads JSON text from a Lance dataset', async () => {
  const path = fileURLToPath(new URL('./fixtures/upstream-datasets/datasets/v2.2-jsonb/', import.meta.url));
  const dataset = await LanceDataset.open(new NodeLanceStorage(path));
  const reference = arrow.tableFromIPC(await readFile(new URL('./fixtures/upstream-datasets/datasets/v2.2-jsonb.arrow', import.meta.url))).getChildAt(0);
  let index = 0;
  for await (const value of dataset.scanPrimitiveColumn(0)) {
    const text = reference.get(index++);
    if (value === null) {
      assert.equal(text, null);
    } else {
      assert.deepEqual(encodeLanceJsonText(text), value);
      assert.deepEqual(JSON.parse(decodeLanceJsonText(value)), JSON.parse(text));
    }
  }
  assert.equal(index, reference.length);
  const result = [];
  for await (const batch of dataset.scanBatches([0], { jsonOutput: 'large_text' })) {
    result.push(...batch.getChildAt(0));
  }
  assert.deepEqual(result.map((value) => value === null ? null : JSON.parse(value)),
    Array.from(reference, (value) => value === null ? null : JSON.parse(value)));
});

test('writes Arrow JSON text and reads it in text and binary modes', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-jsonb-'));
  try {
    const values = ['{"b":2,"a":[1,null,true]}', '"café 🦊"', null, '[]'];
    const field = arrow.field('value', 'utf8', true, Object.fromEntries([['ARROW:extension:name', 'arrow.json']]));
    const table = arrow.tableFromArrays({ value: arrow.vectorFromArray(values, 'utf8') }, arrow.schema([field]));
    const storage = new NodeLanceStorage(join(directory, 'table'));
    const dataset = await createLanceDataset(storage, table);
    const text = [];
    for await (const batch of dataset.scanBatches([0])) text.push(...batch.getChildAt(0));
    assert.deepEqual(text, ['{"a":[1,null,true],"b":2}', '"café 🦊"', null, '[]']);
    const binary = [];
    for await (const batch of dataset.scanBatches([0], { jsonOutput: 'binary' })) binary.push(...batch.getChildAt(0));
    assert.deepEqual(binary.map((value) => value === null ? null : decodeLanceJsonText(value)), text);
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});

test('writes Lance JSONB storage and large Arrow JSON text', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-jsonb-storage-'));
  try {
    const text = ['{"a":1}', null, '[true,"é"]'];
    const binary = text.map((value) => value === null ? null : encodeLanceJsonText(value));
    const fields = [
      arrow.field('binary', 'largeBinary', true, Object.fromEntries([['ARROW:extension:name', 'lance.json']])),
      arrow.field('text', 'largeUtf8', true, Object.fromEntries([['ARROW:extension:name', 'arrow.json']])),
    ];
    const table = arrow.tableFromArrays({
      binary: arrow.vectorFromArray(binary, 'largeBinary'),
      text: arrow.vectorFromArray(text, 'largeUtf8'),
    }, arrow.schema(fields));
    const dataset = await createLanceDataset(new NodeLanceStorage(join(directory, 'table')), table);
    const actual = [[], []];
    for await (const batch of dataset.scanBatches([0, 1], { jsonOutput: 'binary' })) {
      for (let index = 0; index < 2; index += 1) actual[index].push(...batch.getChildAt(index));
    }
    assert.deepEqual(actual, [binary, binary]);
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});

test('encodes extended JSON and preserves integer boundaries', () => {
  const cases = [
    ['', 'null'], ['  ', 'null'], ['FALSE', 'false'], ['+Infinity', 'null'], ['-inf', 'null'], ['NaN', 'null'],
    ['{z: 0x100, a: -0x80, $key: [1,,3,],}', '{"$key":[1,null,3,null],"a":-128,"z":256}'],
    ["'a\\x20b\\u{1f98a}\\u0041'", '"a b🦊A"'],
    ['"a\\n\\t\\b\\f\\r\\\\\\/\\\""', '"a\\n\\t\\b\\f\\r\\\\/\\\""'],
    ['[-128,-129,-32768,-32769,-2147483648,-2147483649,-9223372036854775808,0,255,256,65535,65536,4294967295,4294967296,18446744073709551615]',
      '[-128,-129,-32768,-32769,-2147483648,-2147483649,-9223372036854775808,0,255,256,65535,65536,4294967295,4294967296,18446744073709551615]'],
    ['[-0.0,1.25,1e-3]', '[-0.0,1.25,0.001]'],
  ];
  for (const [input, expected] of cases) assert.equal(decodeLanceJsonText(encodeLanceJsonText(input)), expected, input);
  for (const input of ['{a:1,a:2}', '{a 1}', '[1 2]', '"\\x0g"', '"\\u{110000}"', '"\\uD800"', '"unterminated', '0x100000000000000000000000000000000', 'nope']) {
    assert.throws(() => encodeLanceJsonText(input), { lanceCode: 'INVALID_ARGUMENT' }, input);
  }
});

test('reads JSONB extension dates, times, intervals, and decimal numbers', () => {
  const cases = [
    [extension(0, [[1, -1], [1, 16]]), '"FF10"'],
    [extension(0x10, [[4, -1]]), '"1969-12-31"'],
    [extension(0x10, [[4, 11016]]), '"2000-02-29"'],
    [extension(0x20, [[8, -1n]]), '"1969-12-31 23:59:59.999999"'],
    [extension(0x30, [[8, 0n], [4, 19800]]), '"1970-01-01 05:30:00.000000 +0530"'],
    [extension(0x30, [[8, 0n], [1, -5]]), '"1969-12-31 19:00:00.000000 -0500"'],
    [extension(0x40, [[4, -13], [4, 2], [8, -3661000001n]]), '"-1 year -1 month 2 days -01:01:01.000001"'],
    [extension(0x40, [[4, 0], [4, 0], [8, 0n]]), '"00:00:00"'],
    [scalar(2, Uint8Array.of(0x70, 0, 0, 0, 0, 0, 0, 0, 123, 2)), '1.23'],
  ];
  for (const [value, expected] of cases) assert.equal(decodeLanceJsonText(value), expected);
});

test('rejects truncated and malformed JSONB values', () => {
  const invalid = [
    new Uint8Array(), Uint8Array.of(0x80, 0, 0, 1), Uint8Array.of(0xe0, 0, 0, 0),
    scalar(0, Uint8Array.of(1)), scalar(3, Uint8Array.of(1)), scalar(1, Uint8Array.of(0xff)),
    scalar(2), scalar(2, Uint8Array.of(0x40, 1, 2, 3)), scalar(6), scalar(6, Uint8Array.of(0x10)),
    scalar(7), Uint8Array.of(0x20, 0, 0, 0, 0x80, 0, 0, 0),
    Uint8Array.of(0x80, 0, 0, 0, 1), Uint8Array.of(0x40, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0),
  ];
  for (const value of invalid) assert.throws(() => decodeLanceJsonText(value), { lanceCode: 'CORRUPT_FILE' });
});

test('handles extended JSON escapes, sparse arrays and large numbers', () => {
  for (const [input, expected] of [
    ['[,,]', [null, null, null]],
    ['"\\0\\v\\q"', '\0\vq'],
    ['"a\\\nb\\\r\nc"', 'abc'],
    ['"\\uD83E\\uDD8A"', '🦊'],
    ['[-9223372036854775809,18446744073709551616,0x10000000000000000,-0x8000000000000001]',
      [Number(-9223372036854775809n), Number(18446744073709551616n), Number(0x10000000000000000n), Number(-0x8000000000000001n)]],
    ['[+NaN,1e400,-1e400]', [null, null, null]],
  ]) assert.deepEqual(JSON.parse(decodeLanceJsonText(encodeLanceJsonText(input))), expected, input);
  for (const input of ['"\\01"', '"\\u{}"', '"\\u{d800}"', '"\\uDC00"', '"\\uD800x"',
    `"${String.fromCharCode(0xd800)}"`, '"a\nb"', '"abc\\', '[1 2]', '{a:}', '1 trailing']) {
    assert.throws(() => encodeLanceJsonText(input), { lanceCode: 'INVALID_ARGUMENT' }, input);
  }
  assert.throws(() => encodeLanceJsonText('['.repeat(514) + '0' + ']'.repeat(514)), {
    lanceCode: 'UNSUPPORTED_FEATURE',
  });
});

test('validates JSONB descriptors, object key ordering and nesting', () => {
  const object = encodeLanceJsonText('{a:1,b:2}');
  const changed = (offset, value) => { const result = object.slice(); result[offset] = value; return result; };
  const array = encodeLanceJsonText('[1]');
  const invalid = [
    changed(20, 0x63), changed(21, 0x61), changed(4, 0x20), changed(4, 0x90),
    Uint8Array.from([...object, 0]), Uint8Array.from([...array, 0]),
    Uint8Array.of(0x80, 0, 0, 1, 0x10, 0, 0, 2, 0x61),
    scalar(0, Uint8Array.of(1)), scalar(3, Uint8Array.of(1)), scalar(4, Uint8Array.of(1)),
    scalar(2, Uint8Array.of(0x40, 1, 2, 3)), scalar(2, Uint8Array.of(0x61)), scalar(6, Uint8Array.of(0x11)),
  ];
  for (const [index, value] of invalid.entries()) {
    assert.throws(() => decodeLanceJsonText(value), { lanceCode: 'CORRUPT_FILE' }, `case ${index}`);
  }
  let nested = scalar(0);
  for (let i = 0; i < 514; i += 1) {
    const wrapped = new Uint8Array(8 + nested.length);
    const view = new DataView(wrapped.buffer);
    view.setUint32(0, 0x80000001);
    view.setUint32(4, 0x50000000 | nested.length);
    wrapped.set(nested, 8);
    nested = wrapped;
  }
  assert.throws(() => decodeLanceJsonText(nested), { lanceCode: 'CORRUPT_FILE', message: /nesting depth/u });
});

test('JSONB keeps distinct keys and values with leading U+FEFF', () => {
  const input = { key: 'plain', '\ufeffkey': '\ufeffvalue', nested: ['\ufeff', ''] };
  assert.deepEqual(JSON.parse(decodeLanceJsonText(encodeLanceJsonText(JSON.stringify(input)))), input);
});
