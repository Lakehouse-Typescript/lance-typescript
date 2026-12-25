import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import * as arrow from 'arrow-typescript';
import { createLanceDataset } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

const data = arrow.field('data', 'largeBinary', true);
const uri = arrow.field('uri', 'utf8', true);
const position = arrow.field('position', 'uint64', true);
const size = arrow.field('size', 'uint64', true);

function input(children, value, metadata = [], schemaMetadata = []) {
  const field = arrow.field('image', arrow.struct(children), true, Object.fromEntries(new Map([
    ['ARROW:extension:name', 'lance.blob.v2'], ...metadata,
  ])));
  return arrow.tableFromArrays({
    image: arrow.vectorFromArray([value], field.type),
  }, arrow.schema([field], Object.fromEntries(schemaMetadata)));
}

test('validates Blob schemas, size thresholds, and placement options before writing', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-blob-schema-'));
  const value = { data: Uint8Array.of(1), uri: null, position: null, size: null };
  const inline = 'lance-encoding:blob-inline-size-threshold';
  const dedicated = 'lance-encoding:blob-dedicated-size-threshold';
  const cases = [
    [input([data], value), {}, /minimal or complete Blob v2 schema/u],
    [input([data, uri, position], value), {}, /minimal or complete Blob v2 schema/u],
    [input([uri, data], value), {}, /invalid data child/u],
    [input([arrow.field('data', 'binary', true), uri], value), {}, /invalid data child/u],
    [input([arrow.field('data', 'largeBinary', false), uri], value), {}, /invalid data child/u],
    [input([data, arrow.field('uri', 'utf8', false)], { ...value, uri: 'data.bin' }), {}, /invalid uri child/u],
    [input([data, uri, size, position], value), {}, /invalid position child/u],
    [input([data, uri], value, [[inline, '-1']]), {}, /invalid size threshold/u],
    [input([data, uri], value, [[inline, '9007199254740992']]), {}, /size threshold is out of range/u],
    [input([data, uri], value, [[dedicated, '0']]), {}, /size threshold is out of range/u],
    [input([data, uri], value, [], [['lance.blob.managed', 'sometimes']]), {}, /metadata must be true or false/u],
    [input([data, uri], value), { externalBlobMode: 'copy' }, /mode must be reference or ingest/u],
    [input([data, uri], value), { blobPackFileSizeThreshold: 1.5 }, /threshold must be a positive safe integer/u],
  ];
  try {
    for (const [index, [table, options, message]] of cases.entries()) {
      const storage = new NodeLanceStorage(join(directory, String(index)));
      await assert.rejects(() => createLanceDataset(storage, table, options),
        { lanceCode: 'INVALID_ARGUMENT', message }, `case ${index}`);
    }
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});
