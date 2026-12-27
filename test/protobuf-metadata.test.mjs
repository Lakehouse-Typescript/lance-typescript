import assert from 'node:assert/strict';
import { test } from 'node:test';
import { parseLanceColumnMetadata } from '../dist/file/column-metadata.js';
import { isSupportedStableFileVersion, parseLanceFileFooter } from '../dist/file/footer.js';
import { asBytes, asInteger, asString, readPackedVarints, readProtoFields } from '../dist/protobuf/wire.js';
import { concatBytes, encodePackedUint64, encodeProtoBytes as bytes, encodeProtoInt32, encodeProtoString as string,
  encodeProtoUint as uint } from '../dist/protobuf/writer.js';

const raw = (...values) => Uint8Array.of(...values);

test('round-trips protobuf integers, text, packed values, and fixed-width fields', () => {
  const integers = [0n, 127n, 128n, 16384n, (1n << 63n), (1n << 64n) - 1n];
  const encoded = concatBytes([
    ...integers.map((value) => uint(17, value)), encodeProtoInt32(2, -2147483648), string(3, 'café 🦊'),
    encodePackedUint64(4, integers), raw(0x29, 1, 2, 3, 4, 5, 6, 7, 8), raw(0x35, 9, 8, 7, 6),
  ]);
  const fields = readProtoFields(encoded);
  assert.deepEqual(fields.slice(0, integers.length).map((field) => asInteger(field, 'integer')), integers);
  assert.equal(BigInt.asIntN(32, asInteger(fields[6], 'signed')), -2147483648n);
  assert.equal(asString(fields[7], 'text'), 'café 🦊');
  assert.deepEqual(readPackedVarints(asBytes(fields[8], 'packed')), integers);
  assert.deepEqual(fields.slice(9).map(({ wireType, bytes: value }) => [wireType, [...value]]), [
    [1, [1, 2, 3, 4, 5, 6, 7, 8]], [5, [9, 8, 7, 6]],
  ]);
  assert.equal(encodePackedUint64(4, []).length, 0);
  for (const value of [-1n, 1n << 64n]) assert.throws(() => uint(1, value), { lanceCode: 'INVALID_ARGUMENT' });
  for (const value of [-2147483649, 2147483648, 0.5, NaN]) {
    assert.throws(() => encodeProtoInt32(1, value), { lanceCode: 'INVALID_ARGUMENT' });
  }
});

test('rejects malformed protobuf fields and mismatched accessors', () => {
  const corrupt = [raw(0), raw(0x80), raw(0x08, 0x80), raw(0x08, ...new Array(10).fill(0xff)),
    raw(0x09, 1), raw(0x0d, 1), raw(0x0a, 4, 1), raw(0x0a, ...new Array(9).fill(0xff), 1),
    uint(19000, 1n), uint(19999, 1n)];
  for (const value of corrupt) assert.throws(() => readProtoFields(value), { lanceCode: 'CORRUPT_FILE' });
  assert.throws(() => readProtoFields(raw(0x0b)), { lanceCode: 'UNSUPPORTED_FEATURE' });
  assert.throws(() => readPackedVarints(raw(0x80)), { lanceCode: 'CORRUPT_FILE' });
  const [integer, text] = readProtoFields(concatBytes([uint(1, 1n), bytes(2, raw(0xff))]));
  assert.throws(() => asBytes(integer, 'integer'), { lanceCode: 'CORRUPT_FILE' });
  assert.throws(() => asInteger(text, 'text'), { lanceCode: 'CORRUPT_FILE' });
  assert.throws(() => asString(text, 'text'), { lanceCode: 'CORRUPT_FILE' });
  assert.throws(() => asString(integer, 'integer'), { lanceCode: 'CORRUPT_FILE' });
  const [next] = readProtoFields(string(3, '\uFEFFhello'));
  assert.equal(asString(next, 'next'), '\uFEFFhello');
});

test('parses column ranges and page encoding variants', () => {
  const urls = [
    ['lance.encodings.ArrayEncoding', bytes(1, raw()), 'legacy-array'],
    ['lance.encodings23.PlanarLayout', bytes(1, raw()), 'planar'],
    ...[1, 2, 3, 4].map((tag, i) => ['lance.encodings21.PageLayout', bytes(tag, raw()),
      ['mini-block', 'constant', 'full-zip', 'blob'][i]]),
    ['other.Encoding', raw(), 'unknown'],
  ];
  const pages = urls.map(([url, payload]) => {
    const any = concatBytes([string(1, `type.googleapis.com/${url}`), bytes(2, payload)]);
    return bytes(2, concatBytes([uint(1, 12n), uint(2, 4n), uint(3, 7n),
      bytes(4, bytes(2, bytes(1, any))), uint(5, 9n)]));
  });
  const metadata = parseLanceColumnMetadata(concatBytes([
    bytes(1, bytes(1, concatBytes([uint(1, 50n), uint(2, 12n)]))), ...pages,
    encodePackedUint64(3, [10n, 20n]), uint(4, 2n), uint(4, 3n),
  ]));
  assert.deepEqual(metadata.encoding, { kind: 'deferred', location: 50n, length: 12n });
  assert.deepEqual(metadata.buffers, [{ offset: 10n, length: 2n }, { offset: 20n, length: 3n }]);
  assert.deepEqual(metadata.pages.map((page) => page.encoding.layout), urls.map((entry) => entry[2]));
  assert.ok(metadata.pages.every((page) => page.numRows === 7n && page.priority === 9n && page.buffers[0].length === 4n));
  assert.throws(() => parseLanceColumnMetadata(uint(3, 1n)), { lanceCode: 'CORRUPT_FILE' });
  assert.throws(() => parseLanceColumnMetadata(concatBytes([raw(0x19), new Uint8Array(8)])), { lanceCode: 'CORRUPT_FILE' });
});

test('retains unknown page layouts for incomplete encoding envelopes', () => {
  const direct = (value) => bytes(2, bytes(1, value));
  const page = (encoding) => bytes(2, bytes(4, encoding));
  const layoutUrl = 'type.googleapis.com/lance.encodings21.PageLayout';
  const envelopes = [
    bytes(3, raw()),
    bytes(1, concatBytes([uint(1, 12n), uint(2, 5n)])),
    direct(raw()),
    direct(string(1, layoutUrl)),
    direct(bytes(2, raw())),
    direct(bytes(1, raw(0xff))),
    direct(raw(0x80)),
    direct(concatBytes([string(1, layoutUrl), bytes(2, raw(0x80))])),
  ];
  const pages = parseLanceColumnMetadata(concatBytes(envelopes.map(page))).pages;
  assert.deepEqual(pages.map((entry) => entry.encoding.layout), envelopes.map(() => 'unknown'));
  assert.deepEqual(pages[0].encoding.location, { kind: 'none' });
  assert.deepEqual(pages[1].encoding.location, { kind: 'deferred', location: 12n, length: 5n });
  assert.throws(() => parseLanceColumnMetadata(page(direct(raw(0x0b)))), { lanceCode: 'UNSUPPORTED_FEATURE' });
  assert.throws(() => parseLanceColumnMetadata(page(direct(concatBytes([
    string(1, layoutUrl), bytes(2, raw(0x0b)),
  ])))), { lanceCode: 'UNSUPPORTED_FEATURE' });
});

test('validates footer offsets and recognizes the legacy version marker', () => {
  const footer = new Uint8Array(40);
  const view = new DataView(footer.buffer);
  view.setBigUint64(0, 10n, true);
  view.setBigUint64(8, 20n, true);
  view.setBigUint64(16, 36n, true);
  view.setUint32(24, 1, true);
  view.setUint32(28, 1, true);
  view.setUint16(34, 3, true);
  footer.set(new TextEncoder().encode('LANC'), 36);
  const parsed = parseLanceFileFooter(footer, 100n);
  assert.deepEqual(parsed.version, { major: 2, minor: 0 });
  assert.equal(parsed.footerOffset, 60n);
  assert.equal(isSupportedStableFileVersion(parsed.version), true);
  assert.equal(isSupportedStableFileVersion({ major: 2, minor: 3 }), false);
  assert.throws(() => parseLanceFileFooter(footer.subarray(1), 100n), { lanceCode: 'CORRUPT_FILE' });
  assert.throws(() => parseLanceFileFooter(footer, 39n), { lanceCode: 'CORRUPT_FILE' });
  for (const [offset, value] of [[0, 70n], [8, 5n], [16, 30n], [16, 50n]]) {
    const invalid = footer.slice();
    new DataView(invalid.buffer).setBigUint64(offset, value, true);
    assert.throws(() => parseLanceFileFooter(invalid, 100n), { lanceCode: 'CORRUPT_FILE' });
  }
  footer[36] = 0;
  assert.throws(() => parseLanceFileFooter(footer, 100n), { lanceCode: 'CORRUPT_FILE' });
});
