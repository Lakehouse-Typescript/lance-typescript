import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import * as arrow from 'arrow-typescript';
import { createLanceDataset } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

test('writes numeric and temporal columns read from Arrow IPC', async () => {
  const dateValues = [new Date('2021-01-01T00:00:00Z'), null, new Date('2021-01-03T00:00:00Z')];
  const cases = [
    ['Int8', 'int8', [-2, null, 4], 'int8'],
    ['Int16', 'int16', [-2, null, 4], 'int16'],
    ['Int32', 'int32', [-2, null, 4], 'int32'],
    ['Int64', 'int64', [-9007199254740993n, null, 4n], 'int64'],
    ['Uint8', 'uint8', [2, null, 4], 'uint8'],
    ['Uint16', 'uint16', [2, null, 4], 'uint16'],
    ['Uint32', 'uint32', [2147483648, null, 4], 'uint32'],
    ['Uint64', 'uint64', [18446744073709551615n, null, 4n], 'uint64'],
    ['Float16', 'halffloat', [-2.5, null, 4.5], 'float16'],
    ['Float32', 'float', [-2.5, null, 4.5], 'float32'],
    ['Float64', 'double', [-2.5, null, 4.5], 'float64'],
    ['DateDay', 'date32:day', dateValues.map(date => date === null ? null : date.getTime() / 86400000), 'date32'],
    ['DateMillisecond', 'date64:ms', dateValues.map(date => date === null ? null : BigInt(date.getTime())), 'date64'],
    ['TimeSecond', 'time32:s', [1, null, 4], { kind: 'time', unit: 's' }],
    ['TimeMillisecond', 'time32:ms', [1, null, 4], { kind: 'time', unit: 'ms' }],
    ['TimeMicrosecond', 'time64:us', [1n, null, 4n], { kind: 'time', unit: 'us' }],
    ['TimeNanosecond', 'time64:ns', [1n, null, 4n], { kind: 'time', unit: 'ns' }],
    ['TimestampSecond', 'timestamp:s:UTC', dateValues.map(date => date === null ? null : BigInt(date.getTime()) / 1000n), arrow.timestamp('s', 'UTC')],
    ['TimestampMillisecond', 'timestamp:ms:-', dateValues.map(date => date === null ? null : BigInt(date.getTime())), arrow.timestamp('ms')],
    ['TimestampMicrosecond', 'timestamp:us:-', dateValues.map(date => date === null ? null : BigInt(date.getTime()) * 1000n), arrow.timestamp('us')],
    ['TimestampNanosecond', 'timestamp:ns:-', dateValues.map(date => date === null ? null : BigInt(date.getTime()) * 1000000n), arrow.timestamp('ns')],
    ['DurationSecond', 'duration:s', [1n, null, 4n], { kind: 'duration', unit: 's' }],
    ['DurationMillisecond', 'duration:ms', [1n, null, 4n], { kind: 'duration', unit: 'ms' }],
    ['DurationMicrosecond', 'duration:us', [1n, null, 4n], { kind: 'duration', unit: 'us' }],
    ['DurationNanosecond', 'duration:ns', [1n, null, 4n], { kind: 'duration', unit: 'ns' }],
  ];
  const table = arrow.tableFromArrays(Object.fromEntries(cases.map(([name, _logical, values, type]) => [
    name, arrow.vectorFromArray(values, type),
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
        for (const row of batch) rows.push(row);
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
  const type = arrow.timestamp('ns', 'UTC');
  const values = BigInt64Array.from([1n, 1000000000123456789n, -123456789n, 0n, 42n]);
  const timestamps = arrow.vectorFromBuffers(type, { data: values, length: values.length, nullCount: 1, nullBitmap: Uint8Array.from([0b10111]) });
  const decoded = arrow.tableFromIPC(arrow.tableToIPC(arrow.tableFromArrays({ ts: timestamps }))).getChildAt(0);
  const sliced = new arrow.ChunkedVector(type, [decoded.slice(1, 3), decoded.slice(3, 5)]);
  const directory = await mkdtemp(join(tmpdir(), 'lance-timestamp-'));
  try {
    const dataset = await createLanceDataset(new NodeLanceStorage(directory), arrow.tableFromArrays({ ts: sliced }));
    const actual = [];
    for await (const batch of dataset.scanBatches([dataset.schema[0].id])) {
      actual.push(...batch.getChildAt(0));
    }
    assert.deepEqual(actual, [1000000000123456789n, -123456789n, null, 42n]);
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});
