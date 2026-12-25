import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import * as arrow from 'arrow-typescript';
import { createLanceDataset } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';
import { decodeLanceJsonText } from '../dist/table/jsonb.js';

test('sizes batches for nested fixed-size lists and preserves selected row indices', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-batch-size-'));
  try {
    const item = arrow.fixedSizeList('int32', 3, true);
    const tensor = arrow.fixedSizeList(item, 2, true);
    const schema = arrow.schema([arrow.field('id', 'int32', false), arrow.field('tensor', tensor, true)]);
    const values = [[[1, 2, null], [3, 4, 5]], null, [null, [6, 7, 8]], [[9, 10, 11], null]];
    const table = arrow.tableFromArrays({
      id: arrow.vectorFromArray([0, 1, 2, 3], 'int32'),
      tensor: arrow.vectorFromArray(values, tensor),
    }, schema);
    const dataset = await createLanceDataset(new NodeLanceStorage(directory), table, {
      fileVersion: { major: 2, minor: 3 },
    });
    const sizes = [];
    for await (const batch of dataset.scanBatches([1], { batchSizeBytes: 16 })) sizes.push(batch.numRows);
    assert.deepEqual(sizes, [1, 1, 1, 1]);
    const selected = [];
    for await (const { batch, rowIndices } of dataset.scanBatchesWithRowIndices([1], {
      batchSizeBytes: 16, predicate: { fieldId: 0, operator: 'gte', value: 2 },
    })) {
      assert.equal(batch.numRows, rowIndices.length);
      selected.push(...rowIndices);
    }
    assert.deepEqual(selected, [2n, 3n]);
    const whole = [];
    for await (const batch of dataset.scanBatches([0, 1], { batchSizeBytes: 1024 })) whole.push(batch.numRows);
    assert.deepEqual(whole, [4]);
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});

test('sizes JSON batches for each output mode with and without a filter', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-json-batch-size-'));
  try {
    const values = ['"é"', '{"x":1}', null, '[1,2,3]', '"🦊🦊"', 'true', '"a"'];
    const schema = arrow.schema([
      arrow.field('id', 'int32', false),
      arrow.field('json', 'utf8', true, Object.fromEntries([['ARROW:extension:name', 'arrow.json']])),
    ]);
    const table = arrow.tableFromArrays({
      id: arrow.vectorFromArray(values.map((_, index) => index), 'int32'),
      json: arrow.vectorFromArray(values, 'utf8'),
    }, schema);
    const dataset = await createLanceDataset(new NodeLanceStorage(directory), table);
    for (const [jsonOutput, expectedSizes] of [
      ['text', [4, 3]], ['large_text', [2, 3, 2]], ['binary', [2, 2, 2, 1]],
    ]) {
      for (const filtered of [false, true]) {
        const sizes = [];
        const rows = [];
        const indices = [];
        const options = { jsonOutput, batchSizeBytes: 25,
          ...(filtered ? { predicate: { fieldId: 0, operator: 'gte', value: 0 } } : {}) };
        for await (const { batch, rowIndices } of dataset.scanBatchesWithRowIndices([1], options)) {
          sizes.push(batch.numRows);
          indices.push(...rowIndices);
          rows.push(...Array.from(batch.getChildAt(0), (value) =>
            value instanceof Uint8Array ? decodeLanceJsonText(value) : value));
        }
        assert.deepEqual(sizes, expectedSizes, `${jsonOutput}, filtered: ${filtered}`);
        assert.deepEqual(rows, values);
        assert.deepEqual(indices, values.map((_, index) => BigInt(index)));
      }
    }
  } finally { await rm(directory, { recursive: true, force: true }); }
});
