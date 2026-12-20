import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Int32, Utf8, tableFromArrays, vectorFromArray } from 'apache-arrow';
import { appendLanceDataset, createLanceDataset, createLanceFtsIndex, deleteLanceRows } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

function table(ids, texts) {
  return tableFromArrays({
    id: vectorFromArray(ids, new Int32()),
    text: vectorFromArray(texts, new Utf8()),
  });
}

test('searches text across fallback batches, indexed fragments, and later appends', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-fts-batches-'));
  try {
    const storage = new NodeLanceStorage(directory);
    const ids = Array.from({ length: 1032 }, (_, i) => i);
    const special = new Map([
      [0, 'red apple'], [511, 'red red apple'], [512, 'apple red'],
      [1023, 'red apple red'], [1024, 'red pear'], [1030, 'red apple'],
    ]);
    const texts = ids.map((id) => special.get(id) ?? (id % 3 === 0 ? null : 'other words'));
    await createLanceDataset(storage, table(ids.slice(0, 520), texts.slice(0, 520)), { enableStableRowIds: true });
    await appendLanceDataset(storage, table(ids.slice(520), texts.slice(520)));
    const fallback = await deleteLanceRows(storage, [{ fragmentId: 0n, rowOffsets: [511] }]);
    const queries = [
      [{ match: { terms: 'red apple', operator: 'and' } }, [0, 512, 1023, 1030]],
      [{ phrase: { terms: 'red apple' } }, [0, 1023, 1030]],
      [{ phrase: { terms: 'red red', slop: 1 } }, [1023]],
    ];
    const search = async (dataset, query) => Array.from(
      await dataset.searchFts(1, query, { k: 20, fieldIds: [0] }),
      (row) => row.toJSON(),
    );
    const expected = [];
    for (const [query, matches] of queries) {
      const result = await search(fallback, query);
      assert.deepEqual(result.map((row) => row.id).sort((a, b) => a - b), matches);
      expected.push(result);
    }
    const indexed = await createLanceFtsIndex(storage, 1, { withPosition: true });
    for (const [index, [query]] of queries.entries()) {
      assert.deepEqual(await search(indexed, query), expected[index]);
    }
    const appended = await appendLanceDataset(storage, table([1032, 1033], ['red apple', 'red red']));
    const matches = await search(appended, queries[1][0]);
    assert.deepEqual(matches.map((row) => row.id).sort((a, b) => a - b), [0, 1023, 1030, 1032]);
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});
