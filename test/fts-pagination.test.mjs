import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { tableFromArrays, vectorFromArray } from 'arrow-typescript';
import { appendLanceDataset, createLanceDataset, createLanceFtsIndex, deleteLanceRows } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

function table(ids, texts) {
  return tableFromArrays({
    id: vectorFromArray(ids, 'int32'),
    text: vectorFromArray(texts, 'utf8'),
  });
}

const rows = (batch) => Array.from(batch);

async function checkPages(dataset, query, pageSize) {
  const options = { fieldIds: [0] };
  const full = await dataset.searchFtsPage(1, query, { ...options, k: 100 });
  assert.equal(full.nextCursor, undefined);
  const expected = rows(full.batch);
  const actual = [];
  const cursors = new Set();
  let cursor;
  do {
    const page = await dataset.searchFtsPage(1, query, {
      ...options, k: pageSize, ...(cursor === undefined ? {} : { searchAfter: cursor }),
    });
    actual.push(...rows(page.batch));
    cursor = page.nextCursor;
    assert.equal(cursor !== undefined, actual.length < expected.length);
    if (cursor !== undefined) {
      assert.ok(!cursors.has(cursor));
      cursors.add(cursor);
    }
    assert.ok(actual.length <= expected.length);
  } while (cursor !== undefined);
  assert.deepEqual(actual, expected);
  return expected;
}

test('keeps late winners, tied scores and negative boosts across FTS page boundaries', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-fts-ranking-'));
  try {
    const storage = new NodeLanceStorage(directory);
    const initial = await createLanceDataset(storage, table(
      [0, 1, 2, 3, 4, 5], ['red blue', 'red pear', 'red blue', 'red red', 'red pear', 'red red'],
    ));
    const query = { boost: {
      positive: { match: { terms: 'red' } },
      negative: { match: { terms: 'blue' } },
      negativeBoost: 2,
    } };
    const indexed = await createLanceFtsIndex(storage, 1);
    for (const dataset of [initial, indexed]) {
      dataset.scanRowLineageColumn = () => assert.fail('Physical row addresses need no separate identity scan');
      for (const size of [1, 2, 3]) {
        const result = await checkPages(dataset, query, size);
        assert.deepEqual(result.map((row) => row.id), [3, 5, 1, 4, 0, 2]);
        assert.deepEqual(result.map((row) => row._score), [
          0.10189853608608246, 0.10189853608608246,
          0.07410802692174911, 0.07410802692174911,
          -1.9851309061050415, -1.9851309061050415,
        ]);
      }
    }
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});

test('paginates tied FTS scores across snapshots and uncovered fragments', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-fts-pages-'));
  try {
    const storage = new NodeLanceStorage(directory);
    const initial = await createLanceDataset(storage, table(
      [0, 1, 2, 3, 4, 5], ['red apple', 'red apple', 'red pear', null, 'red apple', 'green pear'],
    ));
    const query = { match: { terms: 'red' } };
    const first = await initial.searchFtsPage(1, query, { k: 1, fieldIds: [0] });
    assert.ok(first.nextCursor);
    for (const size of [1, 2, 4]) {
      const result = await checkPages(initial, query, size);
      assert.deepEqual(result.map((row) => row.id).sort((a, b) => a - b), [0, 1, 2, 4]);
    }
    const indexed = await createLanceFtsIndex(storage, 1, { withPosition: true });
    await assert.rejects(() => indexed.searchFtsPage(1, query, {
      k: 1, fieldIds: [0], searchAfter: first.nextCursor,
    }), { lanceCode: 'INVALID_ARGUMENT' });
    await appendLanceDataset(storage, table([6, 7, 8], ['red apple', 'red pear', 'blue apple']));
    const current = await deleteLanceRows(storage, [{ fragmentId: 0n, rowOffsets: [1] }]);
    for (const query of [{ match: { terms: 'red' } }, { phrase: { terms: 'red apple' } }]) {
      for (const size of [1, 3]) {
        const result = await checkPages(current, query, size);
        assert.deepEqual(result.map((row) => row.id).sort((a, b) => a - b),
          query.match ? [0, 2, 4, 6, 7] : [0, 4, 6]);
      }
    }
    assert.deepEqual(await checkPages(current, { match: { terms: 'absent' } }, 1), []);
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});
