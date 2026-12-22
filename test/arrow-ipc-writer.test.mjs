import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import * as arrow from 'apache-arrow';
import { createLanceDataset } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

test('writes numeric and temporal columns read from Arrow IPC', async () => {
  const dateValues = [new Date('2021-01-01T00:00:00Z'), null, new Date('2021-01-03T00:00:00Z')];
  const cases = [
    ['Int8', 'int8', [-2, null, 4]],
    ['Int16', 'int16', [-2, null, 4]],
    ['Int32', 'int32', [-2, null, 4]],
    ['Int64', 'int64', [-9007199254740993n, null, 4n]],
    ['Uint8', 'uint8', [2, null, 4]],
    ['Uint16', 'uint16', [2, null, 4]],
    ['Uint32', 'uint32', [2147483648, null, 4]],
    ['Uint64', 'uint64', [18446744073709551615n, null, 4n]],
    ['Float16', 'halffloat', [-2.5, null, 4.5]],
    ['Float32', 'float', [-2.5, null, 4.5]],
    ['Float64', 'double', [-2.5, null, 4.5]],
    ['DateDay', 'date32:day', dateValues],
    ['DateMillisecond', 'date64:ms', dateValues],
    ['TimeSecond', 'time32:s', [1, null, 4]],
    ['TimeMillisecond', 'time32:ms', [1, null, 4]],
    ['TimeMicrosecond', 'time64:us', [1n, null, 4n]],
    ['TimeNanosecond', 'time64:ns', [1n, null, 4n]],
    ['TimestampSecond', 'timestamp:s:UTC', dateValues, 'UTC'],
    ['TimestampMillisecond', 'timestamp:ms:-', dateValues],
    ['TimestampMicrosecond', 'timestamp:us:-', dateValues],
    ['TimestampNanosecond', 'timestamp:ns:-', dateValues],
    ['DurationSecond', 'duration:s', [1n, null, 4n]],
    ['DurationMillisecond', 'duration:ms', [1n, null, 4n]],
    ['DurationMicrosecond', 'duration:us', [1n, null, 4n]],
    ['DurationNanosecond', 'duration:ns', [1n, null, 4n]],
  ];
  const table = new arrow.Table(Object.fromEntries(cases.map(([name, _logical, values, timezone]) => [
    name, arrow.vectorFromArray(values, new arrow[name](timezone)),
  ])));
  const directory = await mkdtemp(join(tmpdir(), 'lance-arrow-ipc-'));
  try {
    let expected;
    for (const format of ['file', 'stream']) {
      const input = arrow.tableFromIPC(arrow.tableToIPC(table, format));
      const dataset = await createLanceDataset(new NodeLanceStorage(join(directory, format)), input);
      assert.deepEqual(dataset.schema.map((field) => field.logicalType), cases.map(([, logical]) => logical));
      const rows = [];
      for await (const batch of dataset.scanBatches(dataset.schema.map((field) => field.id))) {
        for (const row of batch) rows.push(row.toJSON());
      }
      assert.equal(rows.length, 3);
      assert.equal(rows[0].Int64, -9007199254740993n);
      assert.equal(rows[0].Uint64, 18446744073709551615n);
      assert.equal(rows[1].TimestampSecond, null);
      if (expected === undefined) expected = rows;
      else assert.deepEqual(rows, expected);
    }
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});

test('preserves nanoseconds and validity in sliced Arrow timestamp chunks', async () => {
  const type = new arrow.TimestampNanosecond('UTC');
  const values = BigInt64Array.from([1n, 1000000000123456789n, -123456789n, 0n, 42n]);
  const timestamps = arrow.makeVector(arrow.makeData({
    type, data: values, length: values.length, nullCount: 1, nullBitmap: Uint8Array.from([0b10111]),
  }));
  const decoded = arrow.tableFromIPC(arrow.tableToIPC(new arrow.Table({ ts: timestamps }))).getChildAt(0);
  const sliced = decoded.slice(1, 3).concat(decoded.slice(3, 5));
  const directory = await mkdtemp(join(tmpdir(), 'lance-timestamp-'));
  try {
    const dataset = await createLanceDataset(new NodeLanceStorage(directory), new arrow.Table({ ts: sliced }));
    const actual = [];
    for await (const batch of dataset.scanBatches([dataset.schema[0].id])) {
      for (const chunk of batch.getChildAt(0).data) {
        for (let index = 0; index < chunk.length; index += 1) {
          actual.push(chunk.getValid(index) ? chunk.values[index * chunk.stride] : null);
        }
      }
    }
    assert.deepEqual(actual, [1000000000123456789n, -123456789n, null, 42n]);
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});
