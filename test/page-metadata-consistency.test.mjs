import assert from 'node:assert/strict';
import { test } from 'node:test';
import { zstdCompressSync, zstdDecompressSync } from 'node:zlib';
import { LanceError } from '../dist/errors.js';
import { decodePrimitiveColumnLevelsPage } from '../dist/file/primitive-reader.js';
import { writePrimitiveLanceFile } from '../dist/file/primitive-writer.js';
import { LanceFileReader } from '../dist/file/reader.js';

const sequence = (length, value) => Array.from({ length }, (_, index) => value(index));
const cases = [
  ['int32', [1, null, 3, 4]],
  ['int32', sequence(1025, (i) => Math.floor(i / 3) % 20)],
  ['int32', [42, 42, 42], {}, true],
  ['bool', sequence(17, (i) => i % 4 === 0 ? null : i % 2 === 0)],
  ['uint64', [0n, 1n << 48n, null, 1n]],
  ['double', sequence(1025, (i) => Math.sin(i / 3)), { alp: 'on' }],
  ['double', sequence(1025, (i) => Math.sin(i / 3)), { compression: 'pcodec' }],
  ['float', sequence(1025, (i) => Math.fround(Math.sin(i / 3))), { bss: 'on' }],
  ['string', ['a', null, 'é', 'abc']],
  ['string', sequence(257, (i) => i % 11 === 0 ? null : `prefix-${i % 17}`),
    { 'dict-size-ratio': '1', compression: 'fsst' }],
  ['large_string', sequence(100, (i) => `row${i}`), { compression: 'zstd' }],
  ['binary', [Uint8Array.of(1), null, Uint8Array.of(3)]],
  ['fixed_size_list:int32:2', [[1, null], null, [3, 4]]],
  ['fixed_size_list:fixed_size_list:float:3:2', [[[1, 2, null], [3, 4, 5]], null]],
  ['null', [null, null, null], {}, true],
];

for (const minor of [1, 2, 3]) test(`checks page metadata against values in Lance 2.${minor}`, async () => {
  for (const [type, values, settings = {}, constant = false] of cases) {
    if (minor < 3 && (type === 'null' || 'alp' in settings || 'bss' in settings || settings.compression === 'pcodec')) continue;
    const metadata = new Map(Object.entries(settings).map(([key, value]) =>
      [`lance-encoding:${key}`, new TextEncoder().encode(value)]));
    const field = { id: 0, parentId: -1, name: 'value', kind: 'leaf', logicalType: type, nullable: true, metadata };
    const file = writePrimitiveLanceFile({ version: { major: 2, minor },
      schema: { fields: [field], metadata: new Map() }, columns: [{ fieldId: 0, values }],
      compressionEncoders: { zstd: zstdCompressSync } });
    const reader = await LanceFileReader.open(file, { enableUnstableFileVersion23: true,
      compressionCodecs: { zstd: (bytes) => zstdDecompressSync(bytes) } });
    const page = (await reader.readColumn(0)).pages[0];
    const buffers = await reader.readPageBuffers(0, 0);
    const decode = (changed, data = buffers) => decodePrimitiveColumnLevelsPage({
      version: reader.version, materializedPageRowCount: reader.materializedPageRowCount.bind(reader),
      decompressBuffer: reader.decompressBuffer.bind(reader), readPageBuffers: async () => data,
    }, 0, 0, changed, type);
    const original = await decode(page);
    assert.deepEqual(original.items.map((item) => item.value ?? null), values, type);
    const invalid = [
      [{ ...page, encoding: { ...page.encoding, layoutPayload: undefined } }, buffers],
      [{ ...page, encoding: { ...page.encoding, location: { kind: 'indirect' } } }, buffers],
      [{ ...page, buffers: [...page.buffers, {}] }, [...buffers, Uint8Array.of(0)]],
    ];
    if (!constant) {
      invalid.push([{ ...page, numRows: page.numRows + 1n }, buffers],
        [{ ...page, numRows: page.numRows - 1n }, buffers]);
    }
    if (buffers.some((buffer) => buffer.length > 0)) {
      invalid.push([{ ...page, buffers: page.buffers.slice(0, -1) }, buffers.slice(0, -1)],
        [page, buffers.map(() => new Uint8Array())],
        [page, buffers.map((buffer) => buffer.subarray(0, Math.max(0, buffer.length - 1)))]);
    }
    for (const [changed, data] of invalid) {
      await assert.rejects(() => decode(changed, data), (error) => error instanceof LanceError &&
        ['CORRUPT_FILE', 'UNSUPPORTED_FEATURE', 'UNSUPPORTED_VERSION'].includes(error.lanceCode),
      `${type} in 2.${minor}`);
    }
  }
});
