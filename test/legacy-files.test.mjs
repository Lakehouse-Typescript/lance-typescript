import assert from 'node:assert/strict';
import { readFile, readdir } from 'node:fs/promises';
import { join } from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { tableFromIPC } from 'apache-arrow';
import { LanceDataset } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';
import { LanceV1FileReader, openLanceV1File } from '../dist/file/v1-reader.js';

const directory = fileURLToPath(new URL('./fixtures/upstream-datasets/datasets/v0.2-legacy/', import.meta.url));

function plain(value) {
  if (value === null || typeof value !== 'object') return value;
  if (typeof value.toJSON === 'function') return plain(value.toJSON());
  if (Array.isArray(value) || ArrayBuffer.isView(value) || typeof value[Symbol.iterator] === 'function') {
    return Array.from(value, plain);
  }
  return Object.fromEntries(Object.entries(value).map(([key, item]) => [key, plain(item)]));
}

function rows(batch) {
  return Array.from({ length: batch.numRows }, (_, row) => Object.fromEntries(
    batch.schema.fields.map((field, column) => [field.name, plain(batch.getChildAt(column).get(row))]),
  ));
}

async function fixtureFile() {
  const path = join(directory, 'data');
  return readFile(join(path, (await readdir(path))[0]));
}

test('reads legacy pages, nested values, and file-local dictionaries', async () => {
  const reference = tableFromIPC(await readFile(new URL('./fixtures/upstream-datasets/datasets/v0.2-legacy.arrow', import.meta.url)));
  const dataset = await LanceDataset.open(new NodeLanceStorage(directory));
  const fields = dataset.schema.filter((field) => field.parentId === -1).map((field) => field.id);
  const result = [];
  for await (const batch of dataset.scanBatches(fields, { batchSize: 2 })) result.push(...rows(batch));
  assert.deepEqual(result, rows(reference));
});

test('streams legacy primitive and fixed-size pages with explicit schemas', async () => {
  const bytes = await fixtureFile();
  const reader = await openLanceV1File(bytes);
  assert.deepEqual(reader.version, { major: 0, minor: 2 });
  assert.equal(reader.numRows, 6n);
  assert.deepEqual(reader.batchRowCounts, [2n, 2n, 2n]);
  const fieldIds = reader.schemaFields.map((field) => field.id);
  const explicit = await openLanceV1File(bytes, { schemaFields: reader.schemaFields, fileFieldIds: fieldIds });
  assert.equal(explicit.numBatches, 3);
  const dictionary = [];
  for await (const value of explicit.streamPrimitiveColumn(14)) dictionary.push(value);
  assert.deepEqual(dictionary, ['red', 'blue', 'red', 'red', 'green', 'blue']);
  const fixed = [];
  for await (const value of reader.streamFixedSizeListColumn(13)) fixed.push(value);
  assert.equal(fixed.length, 6);
  assert.deepEqual(fixed[0], [1, 2]);
  assert.equal(reader.listRowCount(4), 6n);
  assert.equal(reader.fieldValueCount(0), 6n);
  const ranges = await reader.readListPageRanges(4, 0, 2n);
  assert.equal(ranges.numRows, 2n);
  await assert.rejects(reader.readListPageRanges(4, 0, 3n), { lanceCode: 'CORRUPT_FILE' });
  await assert.rejects(async () => { for await (const _ of reader.streamPrimitiveColumn(13)) {} }, { lanceCode: 'INVALID_ARGUMENT' });
  await assert.rejects(async () => { for await (const _ of reader.streamPrimitiveColumn(5)) {} }, { lanceCode: 'UNSUPPORTED_FEATURE' });
  await assert.rejects(openLanceV1File(new Uint8Array(3)), { lanceCode: 'UNSUPPORTED_VERSION' });
  await assert.rejects(LanceV1FileReader.openFromFile({ size: BigInt(bytes.length), async read(offset, length) { return bytes.subarray(Number(offset), Number(offset) + length); } }, { schemaFields: [] }), { lanceCode: 'INVALID_ARGUMENT' });
});

for (const name of ['v0.2-fixed-lists', 'v2.0-fixed-lists']) {
  test(`reads nested FixedSizeLists from ${name}`, async () => {
    const root = new URL(`./fixtures/upstream-datasets/datasets/${name}`, import.meta.url);
    const reference = tableFromIPC(await readFile(new URL(`./fixtures/upstream-datasets/datasets/${name}.arrow`, import.meta.url)));
    const dataset = await LanceDataset.open(new NodeLanceStorage(fileURLToPath(root)));
    const fields = dataset.schema.filter((field) => field.parentId === -1).map((field) => field.id);
    const actual = [];
    for await (const batch of dataset.scanBatches(fields, { batchSize: 2 })) actual.push(...rows(batch));
    const expected = rows(reference);
    assert.deepEqual(actual, expected);
    const indices = [4, 1, 0, 3, 0];
    const selected = await dataset.take(indices.map(BigInt), fields);
    assert.deepEqual(rows(selected), indices.map((index) => expected[index]));
  });
}
