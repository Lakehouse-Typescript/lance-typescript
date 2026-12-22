import assert from 'node:assert/strict';
import { test } from 'node:test';
import { isDeepStrictEqual } from 'node:util';
import { Field, FixedSizeList, Float32, Int32, Schema, Utf8, tableFromArrays, vectorFromArray } from 'apache-arrow';
import {
  addLanceColumns, appendLanceDataset, compactLanceDataset, createLanceBitmapIndex,
  createLanceBloomFilterIndex, createLanceBTreeIndex, createLanceDataset, createLanceFtsIndex,
  createLanceIvfFlatIndex, createLanceZoneMapIndex, deleteLanceRows, formatLanceManifestPath,
  LanceDataset, migrateLanceStableRowIds, projectLanceSchema, replaceLanceColumns,
  updateLanceDatasetMetadata, updateLanceRows,
} from '../dist/index.js';
import { asRandomAccessFile } from '../dist/io/random-access-file.js';

const table = (values, name = 'id') => tableFromArrays({ [name]: vectorFromArray(values, new Int32()) });

function memory(initial = new Map(), failAt = -1, streamed = true) {
  const files = new Map(initial);
  const events = [];
  const failure = new Error('storage unavailable');
  let failed = false;
  function hit(kind, path) {
    events.push([kind, path]);
    if (events.length === failAt) {
      failed = true;
      throw failure;
    }
  }
  const storage = {
    async list(prefix) {
      hit('list', prefix);
      const start = prefix ? `${prefix}/` : '';
      return [...files.keys()].filter((path) => path.startsWith(start) && !path.slice(start.length).includes('/')).sort();
    },
    async open(path) {
      hit('open', path);
      const bytes = files.get(path);
      if (!bytes) throw new Error(`Missing file ${path}`);
      const file = asRandomAccessFile(bytes);
      return {
        size: file.size,
        async read(offset, length, options) {
          hit('read', path);
          return file.read(offset, length, options);
        },
        async close() { hit('close', path); },
      };
    },
    async writeIfAbsent(path, bytes) {
      hit('write', path);
      if (files.has(path)) return false;
      files.set(path, bytes.slice());
      hit('write-completed', path);
      return true;
    },
    async deleteIfExists(path) {
      hit('delete', path);
      const deleted = files.delete(path);
      hit('delete-completed', path);
      return deleted;
    },
  };
  if (streamed) storage.writeIfAbsentStream = async (path, produce) => {
    hit('stream', path);
    if (files.has(path)) return false;
    const chunks = [];
    const size = await produce(async (chunk) => {
      hit('chunk', path);
      chunks.push(chunk.slice());
    });
    if (files.has(path)) return false;
    const length = chunks.reduce((sum, chunk) => sum + chunk.length, 0);
    assert.equal(size, BigInt(length));
    const bytes = new Uint8Array(length);
    let offset = 0;
    for (const chunk of chunks) {
      bytes.set(chunk, offset);
      offset += chunk.length;
    }
    files.set(path, bytes);
    hit('stream-completed', path);
    return true;
  };
  return { storage, files, events, failed: () => failed };
}

async function snapshot(storage, version) {
  const dataset = await LanceDataset.open(storage, version === undefined ? {} : { version });
  const names = dataset.schema.map((field) => field.name);
  const rows = [];
  for await (const batch of dataset.scanBatches(dataset.schema.map((field) => field.id))) {
    for (let row = 0; row < batch.numRows; row++) {
      rows.push(names.map((_, col) => batch.getChildAt(col).get(row)));
    }
  }
  return {
    version: dataset.version, names, rows,
    config: dataset.manifest.config, tableMetadata: dataset.manifest.tableMetadata,
    readerFeatureFlags: dataset.manifest.readerFeatureFlags, nextRowId: dataset.manifest.nextRowId,
    indices: dataset.indices.map(({ name, fields, details }) => ({ name, fields, type: details?.typeUrl })),
  };
}

const state = ({ version, ...visible }) => visible;
const mutations = [
  ['append', (s) => appendLanceDataset(s, table([6]))],
  ['delete', (s) => deleteLanceRows(s, [{ fragmentId: 0n, rowOffsets: [1] }])],
  ['update', (s) => updateLanceRows(s, [{ fragmentId: 0n, rowOffsets: [1], rows: table([9]) }])],
  ['add columns', (s) => addLanceColumns(s, new Schema([new Field('rank', new Int32(), true)]),
    { backfills: [{ fragmentId: 0n, rows: table([10, 20, 30], 'rank') }] })],
  ['replace columns', (s) => replaceLanceColumns(s, [{ fragmentId: 0n, rows: table([4, 5, 6]) }])],
  ['project schema', (s) => projectLanceSchema(s, { renames: [{ fieldId: 0, name: 'key' }] })],
  ['update metadata', (s) => updateLanceDatasetMetadata(s, { config: { updates: new Map([['owner', 'data']]) } })],
  ['migrate row IDs', (s) => migrateLanceStableRowIds(s)],
  ['compact', (s) => compactLanceDataset(s, { targetRowsPerFragment: 10 })],
  ['create Zone Map index', (s) => createLanceZoneMapIndex(s, 0, { rowsPerZone: 2 })],
  ['create BTree index', (s) => createLanceBTreeIndex(s, 0)],
];

for (const [name, mutate] of mutations) {
  test(`${name} keeps every visible version readable when storage fails`, async () => {
    const seed = memory();
    await createLanceDataset(seed.storage, table([1, 2, 3]));
    await appendLanceDataset(seed.storage, table([4]));
    const before = await snapshot(memory(seed.files).storage);
    for (const streamed of [false, true]) {
      const baseline = memory(seed.files, -1, streamed);
      await mutate(baseline.storage);
      const after = await snapshot(memory(baseline.files).storage);
      for (let failAt = 1; failAt <= baseline.events.length; failAt++) {
        const attempt = memory(seed.files, failAt, streamed);
        let result;
        try { result = await mutate(attempt.storage); } catch { /* The fault is expected. */ }
        const label = `${name}, streamed=${streamed}, ${failAt}: ${baseline.events[failAt - 1][0]}`;
        assert.equal(attempt.failed(), true, label);
        const recovered = memory(attempt.files).storage;
        const current = await snapshot(recovered);
        assert.ok(current.version >= before.version && current.version <= after.version, label);
        assert.ok(isDeepStrictEqual(state(current), state(before)) ||
          isDeepStrictEqual(state(current), state(after)), label);
        for (let version = before.version; version <= current.version; version++) {
          const visible = await snapshot(recovered, version);
          assert.ok(isDeepStrictEqual(state(visible), state(before)) ||
            isDeepStrictEqual(state(visible), state(after)), `${label}, version=${version}`);
        }
        if (result) assert.equal(current.version, after.version, label);
      }
    }
  });
}

test('acknowledges a published index and retains its files when the response is lost', async () => {
  const data = tableFromArrays({
    id: vectorFromArray([1, 2, 3, 4], new Int32()),
    text: vectorFromArray(['red apple', 'green pear', 'red pear', null], new Utf8()),
    vector: vectorFromArray([[1, 2], [2, 3], [3, 4], [4, 5]],
      new FixedSizeList(2, new Field('item', new Float32(), true))),
  });
  const indexes = [
    ['BTree', (s) => createLanceBTreeIndex(s, 0)],
    ['Bitmap', (s) => createLanceBitmapIndex(s, 0)],
    ['Bloom Filter', (s) => createLanceBloomFilterIndex(s, 0, { numberOfItems: 4, probability: 0.01 })],
    ['Zone Map', (s) => createLanceZoneMapIndex(s, 0, { rowsPerZone: 2 })],
    ['FTS', (s) => createLanceFtsIndex(s, 1)],
    ['IVF_FLAT', (s) => createLanceIvfFlatIndex(s, 2, { numPartitions: 1, maxIterations: 2 })],
  ];
  for (const [name, createIndex] of indexes) {
    const { storage, files } = memory();
    await createLanceDataset(storage, data);
    const write = storage.writeIfAbsent.bind(storage);
    const failure = new Error('manifest acknowledgement lost');
    let staged;
    storage.writeIfAbsent = async (path, bytes) => {
      const created = await write(path, bytes);
      if (created && path === formatLanceManifestPath(2n)) {
        staged = [...files.keys()].filter((key) => key.startsWith('_indices/') || key.startsWith('_transactions/'));
        throw failure;
      }
      return created;
    };
    const result = await createIndex(storage);
    assert.equal(result.version, 2n, name);
    assert.ok(staged.some((path) => path.startsWith('_indices/')), name);
    assert.ok(staged.every((path) => files.has(path)), name);
    const published = await LanceDataset.open(storage);
    assert.equal(published.version, 2n, name);
    assert.equal(published.indices.length, 1, name);
  }
});
