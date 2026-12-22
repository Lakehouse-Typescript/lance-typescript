import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Field, Int32, List, Schema, Struct, Table, Utf8, vectorFromArray } from 'apache-arrow';
import {
  addLanceColumns, compactLanceDataset, createLanceDataset, deleteLanceRows, LanceDataset, migrateLanceStableRowIds,
  replaceLanceColumns, updateLanceRows,
} from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

const schema = new Schema([new Field('id', new Int32(), false), new Field('name', new Utf8(), true)]);
const table = (ids, names) => new Table(schema, {
  id: vectorFromArray(ids, schema.fields[0].type), name: vectorFromArray(names, schema.fields[1].type),
});
const column = (field, values) => new Table(new Schema([field]), {
  [field.name]: vectorFromArray(values, field.type),
});
async function withStorage(run) {
  const directory = await mkdtemp(join(tmpdir(), 'lance-mutation-validation-'));
  try {
    const storage = new NodeLanceStorage(directory);
    await createLanceDataset(storage, table([1, 2, 3], ['a', 'b', 'c']));
    await run(storage);
  } finally { await rm(directory, { recursive: true, force: true }); }
}

test('rejects malformed row selections before opening storage', async () => {
  let accesses = 0;
  const unavailable = {
    async list() { accesses += 1; throw new Error('Unexpected storage access'); },
    async open() { accesses += 1; throw new Error('Unexpected storage access'); },
    async writeIfAbsent() { accesses += 1; throw new Error('Unexpected storage access'); },
  };
  const malformed = [undefined, null, {}, [null], [undefined], [{ fragmentId: -1n, rowOffsets: [] }],
    [{ fragmentId: 0n, rowOffsets: null }], [{ fragmentId: 0n, rowOffsets: '1' }]];
  for (const selections of malformed) {
    for (const operation of [deleteLanceRows, updateLanceRows]) {
      await assert.rejects(() => operation(unavailable, selections), { lanceCode: 'INVALID_ARGUMENT' });
    }
  }
  for (const rows of [undefined, null, {}, []]) {
    await assert.rejects(() => updateLanceRows(unavailable, [{ fragmentId: 0n, rowOffsets: [0], rows }]),
      { lanceCode: 'INVALID_ARGUMENT', message: /Arrow Table or RecordBatch/u });
  }
  assert.equal(accesses, 0);
  await withStorage(async (storage) => {
    const rows = table([4], ['d']).batches[0];
    const updated = await updateLanceRows(storage, [{ fragmentId: 0n, rowOffsets: [0], rows }]);
    assert.equal(updated.version, 2n);
    assert.equal(await updated.countRows(), 3n);
  });
});

test('exposes empty and populated fragment deletion vectors', async () => {
  await withStorage(async (storage) => {
    const initial = await LanceDataset.open(storage);
    const empty = await initial.getFragmentDeletionVector(0n);
    assert.equal(empty.cardinality, 0n);
    assert.equal(empty.has(0n), false);
    assert.deepEqual([...empty.values()], []);
    const updated = await deleteLanceRows(storage, [{ fragmentId: 0n, rowOffsets: [2, 0] }]);
    const deleted = await updated.getFragmentDeletionVector(0n);
    assert.equal(deleted.cardinality, 2n);
    assert.deepEqual([...deleted.values()], [0n, 2n]);
  });
});

test('validates deletion offsets and keeps repeated deletions idempotent', async () => {
  await withStorage(async (storage) => {
    const selection = (fragmentId, rowOffsets) => [{ fragmentId, rowOffsets }];
    for (const [fragmentId, offsets, message] of [
      [-1n, [0], /fragment ids/u], [0, [0], /fragment ids/u], [9n, [0], /no fragment/u],
      [0n, [-1], /non-negative safe integers/u], [0n, [1.5], /non-negative safe integers/u],
      [0n, [NaN], /non-negative safe integers/u], [0n, ['1'], /bigint values/u],
      [0n, [-1n], /fit in uint32/u], [0n, [1n << 32n], /fit in uint32/u],
      [0n, [3n], /exceeds fragment physical rows/u],
    ]) {
      await assert.rejects(() => deleteLanceRows(storage, selection(fragmentId, offsets)),
        { lanceCode: 'INVALID_ARGUMENT', message });
    }
    assert.equal((await LanceDataset.open(storage)).version, 1n);
    const deleted = await deleteLanceRows(storage, [
      { fragmentId: 0n, rowOffsets: [1, 1n] }, { fragmentId: 0n, rowOffsets: [1] },
    ]);
    assert.deepEqual([...(await deleted.getFragmentDeletionVector(0n)).values()], [1n]);
    assert.equal((await deleteLanceRows(storage, selection(0n, [1n]))).version, deleted.version);
  });
});

test('validates row update offsets and preserves the current version on failure', async () => {
  await withStorage(async (storage) => {
    const selection = (fragmentId, rowOffsets, rows = table([4], ['d'])) => ({ fragmentId, rowOffsets, rows });
    for (const [selections, message] of [
      [[selection(-1n, [0])], /fragment ids/],
      [[selection(0, [0])], /fragment ids/],
      [[selection(9n, [0])], /no fragment/],
      [[selection(0n, [0]), selection(0n, [1])], /one row update/],
      [[selection(0n, [])], /one replacement/],
      [[selection(0n, [-1])], /non-negative safe integers/],
      [[selection(0n, [1.5])], /non-negative safe integers/],
      [[selection(0n, ['1'])], /bigint values/],
      [[selection(0n, [-1n])], /fit in uint32/],
      [[selection(0n, [1n << 32n])], /fit in uint32/],
      [[selection(0n, [3])], /exceeds fragment/],
      [[selection(0n, [0, 0], table([4, 5], ['d', 'e']))], /unique/],
    ]) {
      await assert.rejects(() => updateLanceRows(storage, selections), { lanceCode: 'INVALID_ARGUMENT', message });
    }
    await assert.rejects(() => updateLanceRows(storage, [], { maxCommitRetries: -1 }), { lanceCode: 'INVALID_ARGUMENT' });
    const deleted = await deleteLanceRows(storage, [{ fragmentId: 0n, rowOffsets: [1] }]);
    await assert.rejects(() => updateLanceRows(storage, [selection(0n, [1])]), { lanceCode: 'CONFLICT' });
    const unchanged = await updateLanceRows(storage, [selection(0n, [], table([4], ['d']).slice(0, 0))]);
    assert.equal(unchanged.version, deleted.version);
    const migrated = await migrateLanceStableRowIds(storage);
    const updated = await updateLanceRows(storage, [selection(0n, [0])]);
    assert.equal(updated.version, migrated.version + 1n);
  });
});

test('validates column backfills and replacements', async () => {
  await withStorage(async (storage) => {
    const rank = new Field('rank', new Int32(), true);
    const required = new Field('required', new Int32(), false);
    const rankSchema = new Schema([rank]);
    const rows = column(rank, [1, 2, 3]);
    const backfill = (fragmentId, values = rows) => ({ fragmentId, rows: values });
    for (const [options, message] of [
      [{ maxCommitRetries: -1 }, /retries/],
      [{ backfills: 'invalid' }, /must be an array/],
      [{ backfills: [backfill(-1n)] }, /fragment ids/],
      [{ backfills: [backfill(0n), backfill(0n)] }, /more than one/],
      [{ backfills: [backfill(8n)] }, /no fragment/],
      [{ backfills: [backfill(0n, column(rank, [1]))] }, /row count/],
    ]) {
      await assert.rejects(() => addLanceColumns(storage, rankSchema, options), { lanceCode: 'INVALID_ARGUMENT', message });
    }
    await assert.rejects(() => addLanceColumns(storage, new Schema([required])), {
      lanceCode: 'INVALID_ARGUMENT', message: /need a backfill/,
    });
    for (const [selections, options, message] of [
      [null, {}, /must be an array/],
      [[], { dataChange: 'yes' }, /dataChange/],
      [[null], {}, /must name a fragment/],
      [[{ fragmentId: -1n, rows }], {}, /fragment ids/],
      [[{ fragmentId: 9n, rows }], {}, /no fragment/],
      [[{ fragmentId: 0n, rows: column(rank, [1]) }], {}, /row count/],
    ]) {
      await assert.rejects(() => replaceLanceColumns(storage, selections, options), { lanceCode: 'INVALID_ARGUMENT', message });
    }
    const ids = column(schema.fields[0], [4, 5, 6]);
    await assert.rejects(() => replaceLanceColumns(storage, [
      { fragmentId: 0n, rows: ids }, { fragmentId: 0n, rows: ids },
    ]), { lanceCode: 'INVALID_ARGUMENT', message: /more than once/ });
  });
});

test('rejects nulls in required fields and list items during replacement', async () => {
  await withStorage(async (storage) => {
    const items = new Field('items', new List(new Field('item', new Int32(), false)), true);
    const current = await addLanceColumns(storage, new Schema([items]));
    for (const [field, values, message] of [
      [schema.fields[0], [1, null, 3], /Non-nullable Lance field/u],
      [items, [[1, null], [], null], /Non-nullable Lance list items/u],
    ]) {
      await assert.rejects(() => replaceLanceColumns(storage, [{ fragmentId: 0n, rows: column(field, values) }]),
        { lanceCode: 'INVALID_ARGUMENT', message });
    }
    const replaced = await replaceLanceColumns(storage, [{ fragmentId: 0n, rows: column(items, [[1, 2], [], null]) }]);
    assert.equal(replaced.version, current.version + 1n);
  });
});

test('checks nested schemas before replacing columns', async () => {
  await withStorage(async (storage) => {
    const count = new Field('count', new Int32(), true);
    const label = new Field('label', new Utf8(), true);
    const nested = new Field('nested', new Struct([label]), true);
    const group = new Field('group', new Struct([count, nested]), true);
    const current = await addLanceColumns(storage, new Schema([group]));
    const candidates = [
      [new Field('missing', group.type, true), /no field named/u],
      [new Field('group', new Utf8(), true), /does not match/u],
      [new Field('group', group.type, false), /does not match/u],
      [new Field('group', new Struct([count]), true), /different nested schema/u],
      [new Field('group', new Struct([count, new Field('nested', new Struct([
        new Field('label', new Int32(), true),
      ]), true)]), true), /does not match/u],
    ];
    for (const [field, message] of candidates) {
      await assert.rejects(() => replaceLanceColumns(storage, [{ fragmentId: 0n, rows: column(field, [null, null, null]) }]),
        { lanceCode: 'INVALID_ARGUMENT', message });
    }
    assert.equal((await LanceDataset.open(storage)).version, current.version);
    const replaced = await replaceLanceColumns(storage, [{ fragmentId: 0n,
      rows: column(group, [{ count: 2, nested: { label: 'x' } }, null, { count: 3, nested: null }]) }]);
    assert.equal(replaced.version, current.version + 1n);
  });
});

test('validates compaction selections and retains no-op versions', async () => {
  await withStorage(async (storage) => {
    const original = await compactLanceDataset(storage, { targetRowsPerFragment: 10 });
    assert.equal(original.version, 1n);
    for (const [options, message] of [
      [{ targetRowsPerFragment: 0 }, /target rows/],
      [{ blobPackFileSizeThreshold: 0 }, /threshold/],
      [{ fragmentIds: [0n, 0n] }, /unique/],
      [{ fragmentIds: [99n] }, /no fragment/],
    ]) {
      await assert.rejects(() => compactLanceDataset(storage, options), { lanceCode: 'INVALID_ARGUMENT', message });
    }
    assert.equal((await compactLanceDataset(storage, { fragmentIds: [] })).version, original.version);
    const controller = new AbortController();
    controller.abort(new Error('cancelled'));
    await assert.rejects(() => compactLanceDataset(storage, { signal: controller.signal }), /cancelled/);
  });
});
