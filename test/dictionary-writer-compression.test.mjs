import assert from 'node:assert/strict';
import { test } from 'node:test';
import { zstdCompressSync, zstdDecompressSync } from 'node:zlib';
import { writePrimitiveLanceFile } from '../dist/file/primitive-writer.js';
import { LanceFileReader } from '../dist/file/reader.js';

const encode = new TextEncoder();
const metadata = new Map([
  ['lance-encoding:dict-size-ratio', encode.encode('1')],
  ['lance-encoding:dict-values-compression', encode.encode('zstd')],
  ['lance-encoding:dict-values-compression-level', encode.encode('3')],
]);

test('round-trips compressed dictionary candidates and monotonic offsets', async () => {
  for (const minor of [1, 2, 3]) {
    const types = minor === 3 ? ['string', 'large_string', 'int32', 'int64'] : ['string', 'large_string'];
    for (const type of types) {
      const values = Array.from({ length: 240 }, (_, index) => {
        const value = index % 24;
        if (type === 'int32') return value * (value + 1);
        if (type === 'int64') return BigInt(value * (value + 1));
        return String.fromCharCode(65 + value).repeat(value);
      });
      const levels = [];
      const file = writePrimitiveLanceFile({ version: { major: 2, minor },
        schema: { metadata: new Map(), fields: [{ id: 0, parentId: -1, name: 'value', kind: 'leaf',
          nullable: true, logicalType: type, metadata }] },
        columns: [{ fieldId: 0, values }], compressionEncoders: { zstd(input, level) {
          levels.push(level);
          return zstdCompressSync(input);
        } } });
      assert.ok(levels.length > 0, `${minor} ${type} should try dictionary compression`);
      assert.ok(levels.every((level) => level === 3));
      const reader = await LanceFileReader.open(file, { enableUnstableFileVersion23: true,
        compressionCodecs: { zstd: (input) => zstdDecompressSync(input) } });
      const decoded = [];
      for await (const value of reader.streamPrimitiveColumn(0, type)) decoded.push(value);
      assert.deepEqual(decoded, values, `${minor} ${type}`);
    }
  }
});
