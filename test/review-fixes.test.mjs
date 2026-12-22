import assert from 'node:assert/strict';
import { mkdtemp, mkdir, readFile, rm, symlink, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Field, FixedSizeList, Float32, Int32, List, Utf8, tableFromArrays, vectorFromArray } from 'apache-arrow';
import {
  appendLanceDataset, compactLanceDataset, createLanceDataset, createLanceIvfHnswFlatIndex, deleteLanceRows, LanceDataset,
  LanceQueryEngine, tokenizeLanceBaseText, updateLanceRows,
} from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

const table = (ids) => tableFromArrays({ id: vectorFromArray(ids, new Int32()) });
async function column(dataset, id) {
  const result = [];
  for await (const value of dataset.scanPrimitiveColumn(id)) result.push(value);
  return result;
}

test('returns enough vector matches after nearby indexed rows are deleted', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-hnsw-deletions-'));
  try {
    const storage = new NodeLanceStorage(directory);
    const ids = Array.from({ length: 40 }, (_, index) => index);
    await createLanceDataset(storage, tableFromArrays({
      id: vectorFromArray(ids, new Int32()),
      embedding: vectorFromArray(ids.map((id) => [id, 0]), new FixedSizeList(2, new Field('item', new Float32(), true))),
    }));
    await createLanceIvfHnswFlatIndex(storage, 1, {
      numPartitions: 1, maxIterations: 4, sampleRate: 2,
      hnsw: { maxConnections: 4, constructionEf: 12, maxLevel: 3 },
    });
    const dataset = await deleteLanceRows(storage, [{ fragmentId: 0n, rowOffsets: ids.slice(0, 30) }]);
    const result = await dataset.searchVector(1, [0, 0], { k: 3, ef: 3, fieldIds: [0] });
    assert.deepEqual([...result.getChild('id')], [30, 31, 32]);
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});

test('preserves stable row lineage through updates and compaction', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-stable-update-'));
  const storage = new NodeLanceStorage(directory);
  try {
    await createLanceDataset(storage, table([10, 11, 12, 13]), { enableStableRowIds: true });
    await appendLanceDataset(storage, table([14, 15, 16]));
    await deleteLanceRows(storage, [{ fragmentId: 0n, rowOffsets: [1] }, { fragmentId: 1n, rowOffsets: [0] }]);
    const updated = await updateLanceRows(storage, [
      { fragmentId: 1n, rowOffsets: [2, 1], rows: table([160, 150]) },
      { fragmentId: 0n, rowOffsets: [2], rows: table([120]) },
    ]);
    assert.deepEqual(await column(updated, 0), [10, 13, 160, 150, 120]);
    assert.deepEqual(await column(updated, -3), [0n, 3n, 6n, 5n, 2n]);
    assert.deepEqual(await column(updated, -4), [1n, 1n, 2n, 2n, 1n]);
    assert.deepEqual(await column(updated, -5), [1n, 1n, 4n, 4n, 4n]);
    const compacted = await compactLanceDataset(storage, { targetRowsPerFragment: 10 });
    assert.deepEqual(await column(compacted, -3), await column(updated, -3));
    assert.deepEqual(await column(await LanceDataset.open(storage), -5), await column(updated, -5));
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});

test('keeps local mutations inside the storage root', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-storage-links-'));
  const root = join(directory, 'table');
  const outside = join(directory, 'outside');
  try {
    await mkdir(root);
    await mkdir(outside);
    await writeFile(join(outside, 'value'), Uint8Array.of(1));
    await symlink(outside, join(root, 'linked'));
    await symlink(join(outside, 'value'), join(root, 'value'));
    const storage = new NodeLanceStorage(root);
    for (const operation of [
      () => storage.writeIfAbsent('linked/new', Uint8Array.of(2)),
      () => storage.deleteIfExists('linked/value'),
      () => storage.mutateIfUnchanged('linked/value', Uint8Array.of(1), Uint8Array.of(2)),
      () => storage.listRecursive('linked'),
      () => storage.mutateIfUnchanged('value', Uint8Array.of(1), Uint8Array.of(2)),
    ]) await assert.rejects(operation, { lanceCode: 'UNSUPPORTED_FEATURE' });
    assert.deepEqual([...await readFile(join(outside, 'value'))], [1]);
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});

test('verifies immutable files when successful writes report a conflict', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-lost-response-'));
  const base = new NodeLanceStorage(directory);
  const storage = {
    list: base.list.bind(base), listRecursive: base.listRecursive.bind(base), open: base.open.bind(base),
    async writeIfAbsent(path, contents) {
      const created = await base.writeIfAbsent(path, contents);
      return created ? false : created;
    },
    async writeIfAbsentStream(path, produce) {
      const created = await base.writeIfAbsentStream(path, produce);
      return created ? false : created;
    },
  };
  try {
    await createLanceDataset(storage, table([1, 2]));
    const result = await appendLanceDataset(storage, table([3, 4]));
    assert.equal(result.version, 2n);
    assert.deepEqual(await column(result, 0), [1, 2, 3, 4]);
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});

test('reads only referenced fields for correlated queries', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-query-fields-'));
  try {
    const docs = await createLanceDataset(new NodeLanceStorage(join(directory, 'docs')), tableFromArrays({
      id: vectorFromArray([1, 2], new Int32()), score: vectorFromArray([3, 5], new Int32()),
      unused: vectorFromArray(['a', 'b'], new Utf8()),
    }));
    const events = await createLanceDataset(new NodeLanceStorage(join(directory, 'events')), tableFromArrays({
      id: vectorFromArray([1, 2], new Int32()), score: vectorFromArray([4, 4], new Int32()),
      unused: vectorFromArray(['c', 'd'], new Utf8()),
    }));
    const scanned = [];
    for (const dataset of [docs, events]) {
      const scan = dataset.scanBatchesWithRowIndices.bind(dataset);
      dataset.scanBatchesWithRowIndices = (ids, options) => {
        scanned.push([...ids]);
        return scan(ids, options);
      };
    }
    const engine = new LanceQueryEngine().registerTable('docs', docs).registerTable('events', events);
    const rows = await engine.query('SELECT d.id FROM docs d WHERE EXISTS (SELECT 1 FROM events e WHERE e.id = d.id AND e.score > d.score)');
    assert.deepEqual([...rows.getChildAt(0)], [1]);
    assert.ok(scanned.length > 0);
    assert.ok(scanned.every((ids) => !ids.includes(2)));
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});

test('keeps combining marks inside simple tokens', () => {
  const options = { baseTokenizer: 'simple', stem: false, removeStopWords: false, asciiFolding: false };
  for (const word of ['हिन्दी', 'தமிழ்', 'مُحَمَّد', 'ภาษาไทย']) {
    assert.deepEqual(tokenizeLanceBaseText(word, options).map((token) => token.text), [word]);
  }
});

test('uses Lance 15 stop words while retaining searchable negations and content', () => {
  for (const [language, stopWord, content] of [
    ['English', 'the', 'not no nor'], ['German', 'der', 'nicht ohne'],
    ['Spanish', 'el', 'no sin'], ['Russian', 'и', 'жизнь'], ['Hungarian', 'és', 'cikk'],
  ]) {
    const options = { language, stem: false, removeStopWords: true, asciiFolding: false };
    assert.deepEqual(tokenizeLanceBaseText(`${stopWord} ${content}`, options).map((token) => token.text), content.split(' '));
  }
});

for (const minor of [1, 2]) {
  test(`writes long runs with stable 2.${minor} encoding`, async () => {
    const directory = await mkdtemp(join(tmpdir(), 'lance-long-runs-'));
    try {
      const storage = new NodeLanceStorage(directory);
      const listType = new List(new Field('item', new Int32(), true));
      const values = Array.from({ length: 5000 }, (_, index) => Math.floor(index / 1000));
      const dataset = await createLanceDataset(storage, tableFromArrays({
        value: vectorFromArray(values, new Int32()),
      }), { fileVersion: { major: 2, minor } });
      assert.deepEqual(await column(dataset, 0), values);
      const list = await createLanceDataset(new NodeLanceStorage(join(directory, 'lists')), tableFromArrays({
        items: vectorFromArray([Array(5000).fill(0)], listType),
      }), { fileVersion: { major: 2, minor } });
      const first = await list.take([0], [0]);
      assert.deepEqual([...first.getChildAt(0).get(0)], Array(5000).fill(0));
    } finally {
      await rm(directory, { recursive: true, force: true });
    }
  });
}
