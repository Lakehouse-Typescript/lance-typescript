import assert from 'node:assert/strict';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { Readable } from 'node:stream';
import test from 'node:test';
import * as arrow from 'arrow-typescript';
import { appendLanceDataset, createLanceDataset, LanceDataset } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';
import { readProtoFields } from '../dist/protobuf/wire.js';
import { parseLanceRowIdSequence } from '../dist/table/row-lineage.js';

const schema = arrow.schema([
  arrow.field('id', 'int64', false),
  arrow.field('amount', arrow.decimal(20, 4), false),
  arrow.field('label', 'utf8', true),
  arrow.field('embedding', arrow.list('float32', false), false, { model: 'orders' }),
], { source: 'orders' });
const options = { vectorDimensions: { embedding: 2 } };
const rows = [
  { id: 9007199254740993n, amount: 12345678901234567890n, label: 'Oslo', embedding: [1, 0] },
  { id: 9007199254740994n, amount: -230001n, label: null, embedding: [0, 1] },
  { id: 9007199254740995n, amount: 1n, label: '東京', embedding: [1, 1] },
];
const batch = (...rows) => arrow.tableFromRows(rows, schema).batches[0];
const first = batch(...rows.slice(0, 2));
const last = batch(rows[2]);
const empty = first.slice(0, 0);
const table = new arrow.Table(schema, [first, last]);
const bytes = arrow.tableToIPC(table, 'stream');

async function fixture(t) {
  const dir = await mkdtemp(join(tmpdir(), 'lance-stream-'));
  t.after(() => rm(dir, { recursive: true, force: true }));
  const storage = new NodeLanceStorage(dir);
  const files = async () => (await storage.listRecursive('')).sort();
  async function checkTransaction(dataset, operation, count) {
    const file = join(dir, '_transactions', dataset.manifest.transactionFile);
    const op = readProtoFields(await readFile(file)).find(f => f.number === operation);
    assert.equal(readProtoFields(op.bytes).filter(f => f.number === 1).length, count);
  }
  return { storage, files, checkTransaction };
}

async function scan(dataset) {
  const result = [];
  for await (const batch of dataset.scanBatches([0, 1, 2, 3])) result.push(...batch);
  return result;
}

async function* stream(...parts) {
  yield* parts;
}

test('stages a fragment per batch with backpressure and one visible version per stream', async (t) => {
  const { storage, files, checkTransaction } = await fixture(t);
  const dataFiles = async () => (await files()).filter(path => path.startsWith('data/'));
  async function* creating() {
    yield first;
    assert.equal((await dataFiles()).length, 1);
    assert.equal((await files()).some(path => path.startsWith('_versions/')), false);
    yield empty;
    yield last;
  }
  const created = await createLanceDataset(storage, creating(), { ...options, enableStableRowIds: true });
  assert.equal(created.version, 1n);
  assert.deepEqual(await scan(created), rows);
  await checkTransaction(created, 102, 2);
  async function* appending() {
    yield first;
    assert.equal((await dataFiles()).length, 3);
    const during = await LanceDataset.open(storage);
    assert.equal(during.version, 1n);
    assert.deepEqual(await scan(during), rows);
    yield last;
  }
  const updated = await appendLanceDataset(storage, appending(), options);
  assert.equal(updated.version, 2n);
  assert.deepEqual(await scan(updated), [...rows, ...rows]);
  assert.equal(updated.manifest.nextRowId, 6n);
  assert.equal(updated.manifest.maxFragmentId, 3);
  assert.deepEqual(updated.manifest.fragments.map(f => f.id), [0n, 1n, 2n, 3n]);
  assert.deepEqual(updated.manifest.fragments.map(f => parseLanceRowIdSequence(f.rowIdSequence.bytes).valueAt(0n)),
    [0n, 2n, 3n, 5n]);
  await checkTransaction(updated, 100, 2);
  assert.deepEqual(await scan(created), rows);
});

test('decodes one-byte chunks, reusable buffers, dictionaries and compressed batches', async (t) => {
  const { storage } = await fixture(t);
  async function* chunks() {
    const scratch = Buffer.alloc(3);
    for await (const chunk of arrow.writeIPCStream(schema, [first, last], {
      dictionaryColumns: ['label'], compression: 'lz4',
    })) {
      yield new Uint8Array();
      for (const byte of chunk) {
        scratch[1] = byte;
        yield scratch.subarray(1, 2);
      }
    }
  }
  const created = await createLanceDataset(storage, chunks(), options);
  assert.deepEqual(await scan(created), rows);
  const nearest = await created.searchVector(3, [1, 1], { k: 1 });
  assert.deepEqual(nearest.toArray(), [{ ...rows[2], _distance: 0 }]);
  const updated = await appendLanceDataset(storage, new Response(bytes).body, options);
  assert.deepEqual(await scan(updated), [...rows, ...rows]);
  const again = await appendLanceDataset(storage, Readable.from([bytes.subarray(0, -8)]), options);
  assert.deepEqual(await scan(again), [...rows, ...rows, ...rows]);
  assert.equal(again.version, 3n);
});

test('writes IPC batches before their producer completes and commits after EOF', async (t) => {
  const { storage, files } = await fixture(t);
  async function* batches() {
    yield first;
    assert.ok((await files()).some(path => path.startsWith('data/')));
    yield last;
  }
  async function* source() {
    yield* arrow.writeIPCStream(schema, batches());
    assert.equal((await files()).filter(path => path.startsWith('data/')).length, 2);
    assert.equal((await files()).some(path => path.startsWith('_versions/')), false);
  }
  const ds = await createLanceDataset(storage, source(), { ...options, enableUnstableFragmentTrees: true });
  assert.deepEqual(await scan(ds), rows);
  const next = await appendLanceDataset(storage, stream(first, last), { ...options, enableUnstableFragmentTrees: true });
  assert.deepEqual(await scan(next), [...rows, ...rows]);
});

test('accepts streams carrying just a schema and keeps empty appends at the same version', async (t) => {
  const { storage, files } = await fixture(t);
  await assert.rejects(createLanceDataset(storage, stream(), options), { lanceCode: 'INVALID_ARGUMENT', message: /schema/ });
  const ds = await createLanceDataset(storage, arrow.writeIPCStream(schema, []), options);
  assert.equal(await ds.countRows(), 0n);
  assert.equal(ds.schema[3].logicalType, 'fixed_size_list:float:2');
  const before = await files();
  for (const source of [stream(), stream(empty), arrow.writeIPCStream(schema, [])]) {
    assert.equal((await appendLanceDataset(storage, source, options)).version, 1n);
  }
  await assert.rejects(appendLanceDataset(storage, arrow.writeIPCStream(arrow.schema([schema.fields[0]]), [])),
    { lanceCode: 'INVALID_ARGUMENT' });
  assert.deepEqual(await files(), before);
  const other = await fixture(t);
  assert.equal(await (await createLanceDataset(other.storage, stream(empty), options)).countRows(), 0n);
});

test('discards every staged fragment on invalid IPC, schema drift, ragged vectors and source errors', async (t) => {
  const { storage, files } = await fixture(t);
  const drift = arrow.recordBatchFromArrays({ other: Int32Array.of(12) });
  const bad = batch({ ...rows[2], embedding: [1] });
  const large = arrow.field('embedding', arrow.largeList('float32', false), false, { model: 'orders' });
  const layout = arrow.schema([...schema.fields.slice(0, 3), large], schema.metadata);
  const changed = arrow.tableFromRows(rows, layout).batches[0];
  const failure = new Error('late network failure');
  async function* failed(chunk) {
    yield chunk;
    throw failure;
  }
  for (const write of [createLanceDataset, appendLanceDataset]) {
    if (write === appendLanceDataset) await createLanceDataset(storage, first, options);
    const before = await files();
    for (const input of [
      stream(first, bad), stream(first, changed), stream(first, drift), stream(first, drift.slice(0, 0)), stream(first, bytes),
      stream(bytes.subarray(0, -12)), stream(bytes.subarray(0, -3)), stream(bytes, first),
      stream(Buffer.concat([bytes, Buffer.of(1)])), stream(bytes, bytes), stream(arrow.tableToIPC(table, 'file')),
      stream(new Uint8Array()), stream(bytes.subarray(0, 75), first),
    ]) {
      await assert.rejects(write(storage, input, options), { lanceCode: 'INVALID_ARGUMENT' });
      assert.deepEqual(await files(), before);
    }
    for (const part of [first, bytes]) {
      await assert.rejects(write(storage, failed(part), options), error => error === failure);
      assert.deepEqual(await files(), before);
    }
  }
  assert.deepEqual(await scan(await LanceDataset.open(storage)), rows.slice(0, 2));
});

test('aborts blocked input and releases Web stream locks and staged files', { timeout: 5000 }, async (t) => {
  const { storage, files } = await fixture(t);
  const reason = new Error('cancel the transfer');
  const controller = new AbortController();
  let cancelled;
  const source = new ReadableStream({
    start(c) { c.enqueue(bytes.subarray(0, -8)); },
    pull() { controller.abort(reason); },
    cancel(value) { cancelled = value; },
  }, { highWaterMark: 0 });
  await assert.rejects(createLanceDataset(storage, source, { ...options, signal: controller.signal }), e => e === reason);
  assert.equal(cancelled, reason);
  assert.equal(source.locked, false);
  assert.deepEqual(await files(), []);
  const ready = Promise.withResolvers();
  const blocked = Promise.withResolvers();
  const pending = new AbortController();
  let returned = false;
  const iterator = {
    [Symbol.asyncIterator]() { return this; },
    next() { ready.resolve(); return blocked.promise; },
    async return() { returned = true; return blocked.promise; },
  };
  const write = createLanceDataset(storage, iterator, { signal: pending.signal });
  await ready.promise;
  pending.abort(reason);
  await assert.rejects(write, e => e === reason);
  assert.equal(returned, true);
  blocked.resolve({ done: true });
});

test('closes the producer on a late write failure and cleans up previous data files', async (t) => {
  const { storage, files } = await fixture(t);
  const original = storage.writeIfAbsentStream.bind(storage);
  let count = 0;
  const failure = new Error('simulated I/O failure');
  storage.writeIfAbsentStream = (...args) => {
    if (++count === 2) throw failure;
    return original(...args);
  };
  let closed = false;
  async function* batches() {
    try {
      yield first;
      yield last;
      assert.fail('unexpected pull after the failed write');
    } finally {
      closed = true;
    }
  }
  await assert.rejects(createLanceDataset(storage, batches(), options), e => e === failure);
  assert.ok(closed);
  assert.deepEqual(await files(), []);
});

test('rebases every staged fragment after a concurrent append without replaying the input', async (t) => {
  const { storage, files } = await fixture(t);
  await createLanceDataset(storage, empty, { ...options, enableStableRowIds: true });
  async function* concurrent() {
    yield first;
    await appendLanceDataset(storage, batch(rows[1]), options);
    yield last;
  }
  const result = await appendLanceDataset(storage, concurrent(), options);
  assert.deepEqual(await scan(result), [rows[1], ...rows]);
  assert.equal(result.version, 3n);
  assert.equal(result.manifest.nextRowId, 4n);
  assert.deepEqual(result.manifest.fragments.map(f => f.id), [0n, 1n, 2n]);
  const paths = await files();
  assert.equal(paths.filter(path => path.startsWith('_transactions/')).length, 3);
  assert.equal(paths.filter(path => path.startsWith('data/')).length, 3);
  await assert.rejects(appendLanceDataset(storage, concurrent(), { ...options, expectedVersion: 3n }),
    { lanceCode: 'CONFLICT' });
  assert.equal((await files()).filter(path => path.startsWith('data/')).length, 4);
  assert.deepEqual(await scan(await LanceDataset.open(storage)), [rows[1], ...rows, rows[1]]);
});

test('preserves publication boundaries on cancellation and removes unregistered stages', async (t) => {
  for (const boundary of ['before', 'transaction', 'catalog', 'manifest']) {
    const { storage, files } = await fixture(t);
    const controller = new AbortController();
    const reason = new Error(boundary);
    if (boundary === 'before') controller.abort(reason);
    let started = false;
    async function* input() {
      started = true;
      yield first;
      yield last;
    }
    const write = storage.writeIfAbsent.bind(storage);
    storage.writeIfAbsent = async (path, data) => {
      const created = await write(path, data);
      if (boundary === 'transaction' && path.startsWith('_transactions/') ||
          boundary === 'catalog' && path.includes('.manifest-') ||
          boundary === 'manifest' && path.endsWith('.manifest')) controller.abort(reason);
      return created;
    };
    const create = createLanceDataset(storage, input(), {
      ...options, signal: controller.signal,
      ...(boundary === 'catalog' ? { externalManifestStore: {
        async createVersion() { assert.fail('cancelled before registration'); },
      } } : {}),
    });
    if (boundary === 'manifest') {
      assert.deepEqual(await scan(await create), rows);
    } else {
      await assert.rejects(create, error => error === reason);
      assert.deepEqual(await files(), []);
    }
    assert.equal(started, boundary !== 'before');
  }
});

test('removes Blob sidecars after a producer fails between batches', async (t) => {
  const { storage, files } = await fixture(t);
  const type = arrow.struct([arrow.field('data', 'largeBinary'), arrow.field('uri', 'utf8')]);
  const field = arrow.field('payload', type, true, {
    'ARROW:extension:name': 'lance.blob.v2',
    'lance-encoding:blob-inline-size-threshold': '1',
    'lance-encoding:blob-dedicated-size-threshold': '4',
  });
  const input = arrow.tableFromRows([{ payload: { data: Uint8Array.of(1, 2, 3), uri: null } }], arrow.schema([field]));
  const reason = new Error('stop after the sidecar');
  async function* source() {
    yield input.batches[0];
    assert.equal((await files()).length, 2);
    throw reason;
  }
  await assert.rejects(createLanceDataset(storage, source()), error => error === reason);
  assert.deepEqual(await files(), []);
});
