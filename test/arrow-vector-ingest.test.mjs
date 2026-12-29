import assert from 'node:assert/strict';
import { mkdtemp, readdir, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import * as arrow from 'arrow-typescript';
import {
  appendLanceDataset, createLanceDataset, createLanceIvfFlatIndex, LanceDataset,
} from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

async function fixture(t) {
  const dir = await mkdtemp(join(tmpdir(), 'lance-arrow-vectors-'));
  t.after(() => rm(dir, { recursive: true, force: true }));
  return { dir, storage: new NodeLanceStorage(dir) };
}

const options = { vectorDimensions: { embedding: 3 } };
const orders = [
  { id: 9007199254740993n, amount: 12345678901234567890n, label: 'Oslo', embedding: [1, 0, 0], created: 1767225600123456n },
  { id: 9007199254740994n, amount: -230001n, label: null, embedding: [0, 1, 0], created: -1n },
  { id: 9007199254740995n, amount: 1n, label: 'Lima', embedding: [0, 0, 1], created: 1767398400000000n },
];

function table(rows = orders, list = arrow.list('float32', false)) {
  const schema = arrow.schema([
    arrow.field('id', 'int64', false),
    arrow.field('amount', arrow.decimal(20, 4), false),
    arrow.field('label', 'utf8'),
    arrow.field('embedding', list, false, { model: 'orders' }),
    arrow.field('created', arrow.timestamp('us', 'UTC'), false),
  ], { source: 'orders' });
  const batch = arrow.tableFromRows(rows, schema);
  return new arrow.Table(schema, [...batch.slice(0, 2).batches, ...batch.slice(2).batches]);
}

async function scan(dataset) {
  const ids = dataset.schema.filter((f) => f.parentId === -1).map((f) => f.id);
  const rows = [];
  for await (const batch of dataset.scanBatches(ids)) rows.push(...batch);
  return rows;
}

for (const format of ['stream', 'file']) {
  test(`searches declared Arrow IPC ${format} vectors with exact projected values`, async (t) => {
    const { storage } = await fixture(t);
    const source = table();
    assert.equal(source.batches.length, 2);
    const bytes = arrow.tableToIPC(source, format);
    const view = Buffer.alloc(bytes.length + 6);
    view.set(bytes, 3);
    const input = format === 'stream' ? view.subarray(3, -3) : Uint8Array.from(bytes).buffer;
    await createLanceDataset(storage, input, options);
    const dataset = await LanceDataset.open(storage);
    assert.equal(dataset.manifest.fragments.length, 1);
    assert.deepEqual(await scan(dataset), orders);
    const embedding = dataset.schema.find((field) => field.name === 'embedding');
    assert.equal(embedding.logicalType, 'fixed_size_list:float:3');
    assert.equal(new TextDecoder().decode(embedding.metadata.get('model')), 'orders');
    assert.equal(new TextDecoder().decode(dataset.manifest.schemaMetadata.get('source')), 'orders');
    const nearest = await dataset.searchVector(embedding.id, [1, 0, 0], { k: 1 });
    assert.deepEqual(nearest.toArray(), [{ ...orders[0], _distance: 0 }]);
    const indexed = await createLanceIvfFlatIndex(storage, embedding.id, { numPartitions: 1 });
    indexed.scanVectorFragment = () => assert.fail('Expected an indexed lookup');
    const match = await indexed.searchVector(embedding.id, [0, 1, 0], { k: 1, nprobes: 1 });
    assert.deepEqual(match.toArray(), [{ ...orders[1], _distance: 0 }]);
  });
}

test('appends a declared vector from list, large list and fixed-size list batches', async (t) => {
  const { storage } = await fixture(t);
  const empty = new arrow.Table(table().schema, []);
  const dataset = await createLanceDataset(storage, empty, options);
  assert.equal(await dataset.countRows(), 0n);
  const first = table(orders.slice(0, 1)).batches[0];
  await appendLanceDataset(storage, first, options);
  const second = table(orders.slice(1, 2), arrow.largeList('float32'));
  await appendLanceDataset(storage, arrow.tableToIPC(second, 'stream'), options);
  const third = table(orders.slice(2), arrow.fixedSizeList('float32', 3));
  const final = await appendLanceDataset(storage, arrow.tableToIPC(third, 'file'), options);
  assert.deepEqual(await scan(final), orders);
  assert.equal(final.version, 4n);
});

test('uses list offsets directly and keeps null parent rows, metadata and ordinary lists', async (t) => {
  const { storage } = await fixture(t);
  const fields = {
    embedding: arrow.vectorFromArray([[9], [1, 0, 0], null, [0, 1, 0], []], arrow.largeList('float32')).slice(1, 4),
    sparse: arrow.vectorFromArray([null, [5], [1, 2]], arrow.list('int32')),
    smaller: arrow.vectorFromArray([[1, 0], [2, 0], [0, 1]], arrow.list('float64')),
  };
  const input = arrow.tableFromArrays(fields);
  const expected = input.toArray();
  fields.embedding.get = () => assert.fail('A declared vector should read the flat coordinate array');
  const ds = await createLanceDataset(storage, input, { vectorDimensions: { embedding: 3, smaller: 2 } });
  assert.equal(input.schema.fields[0].type.kind, 'largeList');
  assert.equal(ds.schema.find((f) => f.name === 'sparse').logicalType, 'list');
  assert.equal(ds.schema.find((f) => f.name === 'smaller').logicalType, 'fixed_size_list:double:2');
  assert.deepEqual(await scan(ds), expected);
  const hits = await ds.searchVector(0, [1, 0, 0], { k: 3, fieldIds: [0] });
  assert.deepEqual([...hits.getChild('embedding')], [[1, 0, 0], [0, 1, 0]]);
});

test('an invalid vector in a later batch leaves the manifest and data files unchanged', async (t) => {
  const { storage, dir } = await fixture(t);
  const initial = await createLanceDataset(storage, table(), options);
  const before = (await readdir(dir, { recursive: true })).sort();
  for (const embedding of [[], [1, 2], [1, 2, 3, 4], [0, null, 2], [1, NaN, 3], [1, 2, Infinity]]) {
    const rows = [orders[0], orders[1], { ...orders[2], embedding }];
    const input = arrow.tableToIPC(table(rows, arrow.list('float32')), 'stream');
    await assert.rejects(appendLanceDataset(storage, input, options), {
      lanceCode: 'INVALID_ARGUMENT', message: /embedding row 2/,
    });
  }
  const complete = arrow.tableToIPC(table(), 'stream');
  await assert.rejects(appendLanceDataset(storage, complete.subarray(0, -15), options), {
    lanceCode: 'INVALID_ARGUMENT', message: /Arrow IPC/,
  });
  assert.deepEqual((await readdir(dir, { recursive: true })).sort(), before);
  const reopened = await LanceDataset.open(storage);
  assert.equal(reopened.version, initial.version);
  assert.deepEqual(await scan(reopened), orders);
});

test('invalid declarations fail before any write and the default keeps variable lists', async (t) => {
  const { storage, dir } = await fixture(t);
  const input = table();
  for (const value of [null, 1, [], new Map(), { missing: 3 }, { id: 3 }, { label: 1 },
    ...[0, -1, 1.5, '3', NaN, 2 ** 31, undefined].map((embedding) => ({ embedding }))]) {
    await assert.rejects(createLanceDataset(storage, input, { vectorDimensions: value }), { lanceCode: 'INVALID_ARGUMENT' });
  }
  const fixed = table(orders, arrow.fixedSizeList('float32', 3));
  await assert.rejects(createLanceDataset(storage, fixed, { vectorDimensions: { embedding: 4 } }), { lanceCode: 'INVALID_ARGUMENT' });
  const integers = table(orders, arrow.list('int32'));
  await assert.rejects(createLanceDataset(storage, integers, options), { lanceCode: 'INVALID_ARGUMENT' });
  assert.deepEqual(await readdir(dir), []);
  const untyped = await createLanceDataset(storage, arrow.tableToIPC(input));
  assert.equal(untyped.schema.find((f) => f.name === 'embedding').logicalType, 'list');
  assert.deepEqual(await scan(untyped), orders);
});

test('captures binary columns before the caller reuses an IPC input buffer', async (t) => {
  const { storage } = await fixture(t);
  const payload = arrow.vectorFromArray([Uint8Array.of(10, 20, 30)], 'binary');
  const ipc = arrow.tableToIPC(arrow.tableFromArrays({ payload }), 'stream');
  const pending = createLanceDataset(storage, ipc);
  ipc.fill(1);
  const dataset = await pending;
  assert.deepEqual(await scan(dataset), [{ payload: Uint8Array.of(10, 20, 30) }]);
});
