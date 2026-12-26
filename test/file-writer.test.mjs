import assert from 'node:assert/strict';
import { test } from 'node:test';
import { LanceFileReader } from '../dist/file/reader.js';
import { openLanceFile } from '../dist/index.js';
import { writeLanceFile, writeLanceFileChunks, writeLanceFileToSink } from '../dist/file/writer.js';

const empty = new Uint8Array();
const field = { id: 0, parentId: -1, name: 'value', kind: 'leaf', nullable: false,
  logicalType: 'int32', metadata: new Map() };
const input = (columns = []) => ({ schema: { fields: [field], metadata: new Map() }, numRows: 2n, columns });
const page = { numRows: 2n, priority: 0n, typeUrl: '/lance.encodings21.PageLayout',
  encoding: empty, buffers: [Uint8Array.of(1, 2, 3)] };

test('validates file headers and column encodings', async () => {
  for (const [spec, code, message] of [
    [{ ...input(), numRows: -1n }, 'INVALID_ARGUMENT', /Row count/],
    [{ ...input(), numRows: 1n << 64n }, 'INVALID_ARGUMENT', /Row count/],
    [{ ...input(), version: { major: 1, minor: 2 } }, 'UNSUPPORTED_VERSION', /versions/],
    [{ ...input(), version: { major: 2, minor: 4 } }, 'UNSUPPORTED_VERSION', /versions/],
    [{ ...input(), schema: { fields: [{ ...field, logicalType: 'decimal:32:9:2' }], metadata: new Map() } },
      'UNSUPPORTED_VERSION', /Decimal32/],
    [input([{ pages: [], typeUrl: '/example' }]), 'INVALID_ARGUMENT', /both typeUrl and encoding/],
    [input([{ pages: [], encoding: empty }]), 'INVALID_ARGUMENT', /both typeUrl and encoding/],
    [input([{ pages: [{ ...page, numRows: -1n }] }]), 'INVALID_ARGUMENT', /Page row count/],
    [input([{ pages: [{ ...page, priority: -1n }] }]), 'INVALID_ARGUMENT', /Page priority/],
  ]) {
    assert.throws(() => writeLanceFile(spec), { lanceCode: code, message });
    await assert.rejects(() => writeLanceFileToSink(spec, () => {}), { lanceCode: code, message });
  }
  await assert.rejects(() => writeLanceFileToSink(input(), null), { lanceCode: 'INVALID_ARGUMENT' });
});

test('writes aligned buffers and stops when the sink fails', async () => {
  let ranges;
  const spec = input([{
    pages: [], buffers: [Uint8Array.of(7, 8), Uint8Array.of(9)],
    pagesFromBuffers(bufferRanges) { ranges = bufferRanges; return [page]; },
  }]);
  spec.globalBuffers = [Uint8Array.of(4, 5)];
  const chunks = [...writeLanceFileChunks(spec)];
  assert.deepEqual(ranges.map(({ offset, length }) => [offset % 64n, length]), [[0n, 2n], [0n, 1n]]);
  const contents = Buffer.concat(chunks);
  assert.deepEqual(contents, Buffer.from(writeLanceFile(spec)));
  const reader = await openLanceFile(contents);
  assert.ok(reader instanceof LanceFileReader);
  assert.deepEqual(Uint8Array.from(await reader.readGlobalBuffer(1)), Uint8Array.of(4, 5));
  assert.deepEqual((await reader.readColumnBuffers(0)).map((buffer) => Uint8Array.from(buffer)), [
    Uint8Array.of(7, 8), Uint8Array.of(9),
  ]);
  assert.deepEqual((await reader.readPageBuffers(0, 0)).map((buffer) => Uint8Array.from(buffer)), [Uint8Array.of(1, 2, 3)]);
  await assert.rejects(() => reader.readColumnBuffers(1), { lanceCode: 'INVALID_ARGUMENT' });
  await assert.rejects(() => reader.readPageBuffers(0, 1), { lanceCode: 'INVALID_ARGUMENT' });
  assert.equal((await reader.readColumn(0)).pages[0].numRows, 2n);

  const failure = new Error('sink failed');
  let calls = 0;
  await assert.rejects(() => writeLanceFileToSink(spec, async () => {
    calls += 1;
    if (calls === 2) throw failure;
  }), (error) => error === failure);
  assert.equal(calls, 2);
});

test('checks each encoded page and column buffer before returning it', async () => {
  const spec = { ...input([{ pages: [page], buffers: [Uint8Array.of(4, 5, 6)] }]), bufferChecksums: true };
  const bytes = writeLanceFile(spec);
  const reader = await LanceFileReader.open(bytes);
  const column = await reader.readColumn(0);
  for (const [range, read] of [
    [column.buffers[0], () => reader.readColumnBuffers(0)],
    [column.pages[0].buffers[0], () => reader.readPageBuffers(0, 0)],
  ]) {
    await read();
    bytes[Number(range.offset)] ^= 0x80;
    await assert.rejects(read, { lanceCode: 'CORRUPT_FILE', message: /checksum mismatch/ });
    bytes[Number(range.offset)] ^= 0x80;
  }
});
