import assert from 'node:assert/strict';
import { test } from 'node:test';
import { LanceFileReader } from '../dist/file/reader.js';
import { writeLanceFile } from '../dist/file/writer.js';
import { concatBytes, encodeProtoBytes as bytes, encodeProtoUint as uint } from '../dist/protobuf/writer.js';

const empty = new Uint8Array();
const denseNone = concatBytes([bytes(1, bytes(1, empty)), bytes(2, bytes(4, empty))]);

async function open(layout = denseNone, buffers = [], options = {}) {
  const schema = { metadata: new Map(), fields: [{ id: 0, parentId: -1, name: 'nothing',
    kind: 'leaf', logicalType: 'null', nullable: true, metadata: new Map() }] };
  const file = writeLanceFile({ schema, numRows: 3n, version: { major: 2, minor: 3 },
    columns: [{ pages: [{ numRows: 3n, priority: 0n, typeUrl: 'type.googleapis.com/lance.encodings23.PlanarLayout',
      encoding: layout, buffers }] }] });
  return LanceFileReader.open(file, { enableUnstableFileVersion23: true, ...options });
}

test('reads a dense Planar None plane and enforces the materialization limit', async () => {
  const reader = await open();
  const pages = [];
  for await (const page of reader.streamPrimitiveColumnLevels(0, 'null')) pages.push(page);
  assert.deepEqual(pages, [{ numRows: 3n, layers: [], items: Array.from({ length: 3 }, () =>
    ({ repetitionLevel: 0, definitionLevel: 0, value: null })) }]);
  const limited = await open(denseNone, [], { maxMaterializedPageRows: 2 });
  await assert.rejects(async () => {
    for await (const _page of limited.streamPrimitiveColumnLevels(0, 'null')) {}
  }, { lanceCode: 'UNSUPPORTED_FEATURE' });
});

test('rejects dense Planar Null pages with values, layers, or buffers', async () => {
  const cases = [
    [concatBytes([bytes(1, bytes(1, uint(1, 3n))), bytes(2, bytes(4, empty))]), []],
    [concatBytes([bytes(1, bytes(1, empty)), bytes(2, bytes(2, empty))]), []],
    [concatBytes([bytes(1, bytes(1, empty)), bytes(2, bytes(4, uint(1, 1n)))]), []],
    [denseNone, [Uint8Array.of(0)]],
    [concatBytes([bytes(1, bytes(2, empty)), bytes(2, bytes(2, empty))]), []],
  ];
  for (const [layout, buffers] of cases) {
    const reader = await open(layout, buffers);
    await assert.rejects(async () => {
      for await (const _page of reader.streamPrimitiveColumnLevels(0, 'null')) {}
    }, { lanceCode: 'CORRUPT_FILE' });
  }
});
