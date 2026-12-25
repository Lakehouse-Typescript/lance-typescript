import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import * as arrow from 'arrow-typescript';
import { createLanceDataset, LanceDataset } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

const invalid = { lanceCode: 'INVALID_ARGUMENT' };
async function consume(values) {
  for await (const _value of values) { /* consume */ }
}

test('validates dataset open limits before accessing storage', async () => {
  for (const options of [
    { enableUnstableDataOverlayFiles: 1 }, { enableUnstableFragmentTrees: 'true' },
    { resolveFragmentTreeLeafSchema: true }, { enableUnstableFileVersion23: null },
    { maxDeletionFileBytes: -1 }, { maxDeletionFileBytes: 0.5 },
    { maxMaterializedPageRows: 0 }, { maxMaterializedPageRows: Infinity },
    { maxDecompressedBufferBytes: 0 }, { maxDecompressedBufferBytes: NaN },
  ]) await assert.rejects(() => LanceDataset.open({}, options), invalid);
});

test('validates scan and selection options and field kinds', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-dataset-options-'));
  try {
    const fields = [arrow.field('id', 'int32', false), arrow.field('items', arrow.list('int32', false), true),
      arrow.field('vector', arrow.fixedSizeList('float32', 2, false), true),
      arrow.field('mapping', ({ kind: 'map', child: arrow.field('entries', arrow.struct([
        arrow.field('key', 'utf8', false), arrow.field('value', 'int32', true),
      ]), false), keysSorted: false }), true)];
    const values = [[1, 2], [[1], null], [[1, 2], null], [new Map([['a', 1]]), null]];
    const input = arrow.tableFromArrays(Object.fromEntries(fields.map((field, index) =>
      [field.name, arrow.vectorFromArray(values[index], field.type)])), arrow.schema(fields));
    const dataset = await createLanceDataset(new NodeLanceStorage(directory), input);
    const id = (name) => dataset.schema.find((field) => field.name === name && field.parentId === -1).id;
    for (const options of [{ batchSize: 0 }, { batchSize: 1.5 }, { batchSizeBytes: 0 },
      { batchSizeBytes: Infinity }, { jsonOutput: 'unknown' }]) {
      await assert.rejects(() => consume(dataset.scanBatches([id('id')], options)), invalid);
    }
    for (const fields of [[], [id('id'), id('id')], [999]]) {
      await assert.rejects(() => consume(dataset.scanBatches(fields)), invalid);
      await assert.rejects(() => dataset.take([], fields), invalid);
    }
    await assert.rejects(() => dataset.take([], [id('id')], { jsonOutput: 'unknown' }), invalid);
    for (const index of [-1, -1n, 1.5, NaN, 2, 2n]) {
      await assert.rejects(() => dataset.take([index], [id('id')]), invalid);
    }
    await assert.rejects(() => dataset.getFragmentDeletionVector(99n), invalid);
    await assert.rejects(() => consume(dataset.scanPrimitiveColumn(id('vector'))), invalid);
    await assert.rejects(() => consume(dataset.scanBlobColumn(id('id'))), invalid);
    await assert.rejects(() => consume(dataset.scanBlobDescriptors(id('id'))), invalid);
    await assert.rejects(() => consume(dataset.scanMapColumn(id('id'))), invalid);
    await assert.rejects(() => consume(dataset.scanListColumn(999)), invalid);
    await assert.rejects(() => consume(dataset.scanPrimitiveColumn(id('items'))), { lanceCode: 'UNSUPPORTED_FEATURE' });
    const controller = new AbortController();
    const reason = new Error('scan cancelled');
    controller.abort(reason);
    await assert.rejects(() => consume(dataset.scanBatches([id('id')], { signal: controller.signal })), (error) => error === reason);
    await assert.rejects(() => dataset.take([0], [id('id')], { signal: controller.signal }), (error) => error === reason);
  } finally { await rm(directory, { recursive: true, force: true }); }
});
