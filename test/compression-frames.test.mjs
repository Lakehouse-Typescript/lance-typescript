import assert from 'node:assert/strict';
import { test } from 'node:test';
import { zstdCompressSync, zstdDecompressSync } from 'node:zlib';
import { LanceError } from '../dist/errors.js';
import { compressLanceBuffer, decompressLanceBuffer, decompressLz4Block, parseLanceBufferCompression } from '../dist/file/compression.js';
import { concatBytes, encodeProtoUint } from '../dist/protobuf/writer.js';

test('reports codec failures as corrupt buffers and preserves their causes', async () => {
  const input = Uint8Array.of(1, 2, 3);
  for (const scheme of ['lz4', 'zstd']) {
    const frame = compressLanceBuffer({ [scheme]: (value) => value }, scheme, input);
    const failure = new Error('invalid compressed input');
    for (const decode of [() => { throw failure; }, async () => { throw failure; }]) {
      await assert.rejects(() => decompressLanceBuffer({ [scheme]: decode }, scheme, frame), (error) => {
        assert.equal(error.lanceCode, 'CORRUPT_FILE');
        assert.equal(error.cause, failure);
        return true;
      });
    }
    const unsupported = new LanceError('UNSUPPORTED_FEATURE', 'codec unavailable');
    await assert.rejects(() => decompressLanceBuffer({ [scheme]: () => { throw unsupported; } }, scheme, frame),
      (error) => error === unsupported);
  }
});

test('frames and decodes LZ4 and Zstandard blocks with bounded output', async () => {
  const original = Uint8Array.of(1, 2, 3, 4, 5, 6);
  let level;
  const lz4 = (input, requestedLevel) => {
    level = requestedLevel;
    input.reverse();
    return input;
  };
  const framed = compressLanceBuffer({ lz4 }, 'lz4', original, 3);
  assert.equal(level, 3);
  assert.deepEqual(original, Uint8Array.of(1, 2, 3, 4, 5, 6));
  assert.equal(new DataView(framed.buffer).getUint32(0, true), original.length);
  const decoded = await decompressLanceBuffer({
    async lz4(payload, expected, limit) {
      assert.equal(expected, original.length);
      assert.equal(limit, 20);
      return payload.reverse();
    },
  }, 'lz4', framed, original.length, 20);
  assert.deepEqual(decoded, original);

  const frame = zstdCompressSync(original);
  const codecs = { zstd: (payload, _expected, maxOutputLength) => zstdDecompressSync(payload, { maxOutputLength }) };
  const prefixed = compressLanceBuffer({ zstd: () => frame }, 'zstd', original);
  assert.equal(new DataView(prefixed.buffer).getBigUint64(0, true), BigInt(original.length));
  assert.deepEqual(await decompressLanceBuffer(codecs, 'zstd', prefixed, original.length), original);
  assert.deepEqual(await decompressLanceBuffer(codecs, 'zstd', frame, original.length), original);
  assert.deepEqual(await decompressLanceBuffer(codecs, 'zstd', frame), original);
  assert.deepEqual(await decompressLanceBuffer(undefined, 'zstd', prefixed, original.length), original);
  assert.deepEqual(await decompressLanceBuffer(undefined, 'zstd', frame), original);
});

test('decodes LZ4 blocks with literals, overlapping matches, and extended lengths', async () => {
  const block = Uint8Array.of(0x1f, 0x61, 1, 0, 0, 0x50, 0x77, 0x6f, 0x72, 0x6c, 0x64);
  const expected = new TextEncoder().encode('a'.repeat(20) + 'world');
  assert.deepEqual(decompressLz4Block(block, expected.length), expected);
  const framed = compressLanceBuffer({ lz4: () => block }, 'lz4', expected);
  assert.deepEqual(await decompressLanceBuffer(undefined, 'lz4', framed), expected);
  const literals = Uint8Array.from({ length: 20 }, (_, index) => index);
  assert.deepEqual(decompressLz4Block(Uint8Array.of(0xf0, 5, ...literals), 20), literals);
  for (const [input, length] of [
    [Uint8Array.of(0xf0), 15], [Uint8Array.of(0x10), 1], [Uint8Array.of(0x10, 1, 0), 1],
    [Uint8Array.of(0x10, 1, 0, 0), 5], [Uint8Array.of(0x10, 1, 2, 0), 5],
    [Uint8Array.of(0x1f, 1, 1, 0), 20], [block, 24], [block, 26],
  ]) assert.throws(() => decompressLz4Block(input, length), { lanceCode: 'CORRUPT_FILE' });
});

test('rejects malformed compression metadata and codec results', async () => {
  const bytes = Uint8Array.of(1, 2, 3);
  assert.equal(parseLanceBufferCompression(encodeProtoUint(1, 1n), 'page'), 'lz4');
  assert.equal(parseLanceBufferCompression(concatBytes([encodeProtoUint(2, 7n), encodeProtoUint(1, 2n)]), 'page'), 'zstd');
  assert.throws(() => parseLanceBufferCompression(encodeProtoUint(1, 9n), 'page'), { lanceCode: 'UNSUPPORTED_FEATURE' });
  assert.throws(() => parseLanceBufferCompression(new Uint8Array(), 'page'), { lanceCode: 'UNSUPPORTED_FEATURE' });
  assert.throws(() => compressLanceBuffer(undefined, 'lz4', bytes), { lanceCode: 'UNSUPPORTED_FEATURE' });
  assert.throws(() => compressLanceBuffer({ zstd: () => 'invalid' }, 'zstd', bytes), { lanceCode: 'INTERNAL_ERROR' });
  const lz4 = compressLanceBuffer({ lz4: (input) => input }, 'lz4', bytes);
  const zstd = compressLanceBuffer({ zstd: (input) => input }, 'zstd', bytes);
  const cases = [
    [undefined, 'lz4', lz4, -1, 20, 'INVALID_ARGUMENT'],
    [undefined, 'lz4', lz4, 3, 0, 'INVALID_ARGUMENT'],
    [undefined, 'lz4', lz4, 3, 2, 'UNSUPPORTED_FEATURE'],
    [undefined, 'lz4', bytes, undefined, 20, 'CORRUPT_FILE'],
    [undefined, 'zstd', bytes, undefined, 20, 'CORRUPT_FILE'],
    [undefined, 'lz4', Uint8Array.of(255, 255, 255, 255), undefined, 20, 'CORRUPT_FILE'],
    [undefined, 'lz4', lz4, 2, 20, 'CORRUPT_FILE'],
    [undefined, 'zstd', zstd, undefined, 20, 'CORRUPT_FILE'],
    [{ lz4: () => 'bad' }, 'lz4', lz4, 3, 20, 'INTERNAL_ERROR'],
    [{ lz4: () => new Uint8Array(21) }, 'lz4', lz4, 3, 20, 'UNSUPPORTED_FEATURE'],
    [{ zstd: () => bytes.subarray(0, 2) }, 'zstd', zstd, 3, 20, 'CORRUPT_FILE'],
  ];
  for (const [codecs, scheme, input, expected, limit, code] of cases) {
    await assert.rejects(() => decompressLanceBuffer(codecs, scheme, input, expected, limit), { lanceCode: code });
  }
  const huge = new Uint8Array(8);
  new DataView(huge.buffer).setBigUint64(0, 1n << 60n, true);
  await assert.rejects(() => decompressLanceBuffer(undefined, 'zstd', huge), { lanceCode: 'UNSUPPORTED_FEATURE' });
  const oversizedZstd = new Uint8Array(8);
  new DataView(oversizedZstd.buffer).setBigUint64(0, 1000n, true);
  const oversizedLz4 = new Uint8Array(5);
  new DataView(oversizedLz4.buffer).setUint32(0, 20, true);
  for (const [scheme, frame] of [['zstd', oversizedZstd], ['lz4', oversizedLz4]]) {
    await assert.rejects(() => decompressLanceBuffer(undefined, scheme, frame, undefined, 10),
      { lanceCode: 'UNSUPPORTED_FEATURE', message: /decompression limit/ });
  }
  await assert.rejects(() => decompressLanceBuffer(undefined, 'lz4', lz4), { lanceCode: 'CORRUPT_FILE' });
});

test('custom codecs receive the output ceiling and oversized results are rejected', async () => {
  for (const scheme of ['lz4', 'zstd']) {
    const encoded = new Uint8Array(scheme === 'lz4' ? 5 : 9);
    encoded[0] = 4;
    const decode = (length) => decompressLanceBuffer({
      [scheme]: async (_, expected, maximum) => {
        assert.equal(expected, 4);
        assert.equal(maximum, 4);
        return new Uint8Array(length);
      },
    }, scheme, encoded, 4, 4);
    assert.equal((await decode(4)).byteLength, 4);
    await assert.rejects(decode(5), { lanceCode: 'UNSUPPORTED_FEATURE' });
    await assert.rejects(decode(3), { lanceCode: 'CORRUPT_FILE' });
  }
});
