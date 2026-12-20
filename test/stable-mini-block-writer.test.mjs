import assert from 'node:assert/strict';
import { test } from 'node:test';
import { zstdCompressSync, zstdDecompressSync } from 'node:zlib';
import { writePrimitiveLanceFile } from '../dist/file/primitive-writer.js';
import { LanceFileReader } from '../dist/file/reader.js';
import { readProtoFields } from '../dist/protobuf/wire.js';

const metadata = (entries) => new Map(entries.map(([key, value]) => [key, new TextEncoder().encode(value)]));
const field = (id, logicalType, entries = []) => ({ id, parentId: -1, name: `value${id}`,
  kind: 'leaf', nullable: true, logicalType, metadata: metadata(entries) });

for (const minor of [1, 2]) {
  test(`round-trips stable MiniBlock dictionary candidates in Lance 2.${minor}`, async () => {
    const cases = [
      ['bool', Array.from({ length: 513 }, (_, i) => i % 19 === 0 ? null : i % 3 === 0)],
      ['int32', Array.from({ length: 513 }, (_, i) => i % 23 === 0 ? null : [100, 200, 300, 400, 500][(i * 7 + (i >> 3)) % 5])],
      ['int64', Array.from({ length: 513 }, (_, i) => i % 17 === 0 ? null : BigInt(i % 7) * 123456789n)],
      ['int32', Array.from({ length: 513 }, (_, i) => i % 2 === 0 ? i : -i)],
    ];
    const fields = cases.map(([type], id) => field(id, type, id === 1 ? [
      ['lance-encoding:dict-values-compression', 'zstd'], ['lance-encoding:dict-values-compression-level', '3'],
    ] : []));
    const file = writePrimitiveLanceFile({ version: { major: 2, minor }, schema: { fields, metadata: new Map() },
      columns: cases.map(([, values], fieldId) => ({ fieldId, values })),
      compressionEncoders: { zstd: (data) => zstdCompressSync(data) } });
    const reader = await LanceFileReader.open(file, { compressionCodecs: {
      zstd: (data, _size, maxOutputLength) => zstdDecompressSync(data, maxOutputLength === undefined ? {} : { maxOutputLength }),
    } });
    for (const [index, [type, expected]] of cases.entries()) {
      const actual = [];
      for await (const value of reader.streamPrimitiveColumn(index, type)) actual.push(value);
      assert.deepEqual(actual, expected, type);
    }
    const layout = (await reader.readColumn(1)).pages[0].encoding.layoutPayload;
    const descriptor = readProtoFields(layout).find((item) => item.number === 1).bytes;
    assert.ok(readProtoFields(descriptor).some((item) => item.number === 4));
  });
}
