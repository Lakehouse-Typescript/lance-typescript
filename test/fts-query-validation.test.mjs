import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Utf8, tableFromArrays, vectorFromArray } from 'apache-arrow';
import { createLanceDataset } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

test('validates FTS query shapes and bounds before searching', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-fts-query-'));
  try {
    const dataset = await createLanceDataset(new NodeLanceStorage(join(directory, 'table')),
      tableFromArrays({ text: vectorFromArray(['red apple'], new Utf8()) }));
    const match = { match: { terms: 'red' } };
    let deep = match;
    for (let i = 0; i < 66; i++) deep = { boolean: { must: [deep], should: [], mustNot: [] } };
    for (const query of [
      null, [], {}, { ...match, phrase: { terms: 'red' } }, { ...match, extra: true },
      { match: null }, { match: { terms: 1 } }, { match: { terms: 'red', operator: 1 } },
      { match: { terms: 'red', operator: 'xor' } }, { match: { terms: 'red', boost: Infinity } },
      { match: { terms: 'red', extra: true } }, { phrase: { terms: null } },
      { phrase: { terms: 'red', slop: -1 } }, { boolean: { must: [], should: [], mustNot: [match] } },
      { boolean: { must: [match], should: null, mustNot: [] } },
      { boost: { positive: match, negative: match, negativeBoost: -1 } },
      { boost: { positive: match } }, deep,
      { boolean: { must: Array(1024).fill(match), should: [], mustNot: [] } },
    ]) await assert.rejects(() => dataset.searchFts(0, query), { lanceCode: 'INVALID_ARGUMENT' });
    for (const options of [{ k: 0 }, { fieldIds: [] }, { fieldIds: [0, 0] }]) {
      await assert.rejects(() => dataset.searchFts(0, match, options), { lanceCode: 'INVALID_ARGUMENT' });
    }
    const result = await dataset.searchFts(0, { match: { terms: 'red', operator: 'AND' } });
    assert.equal(result.numRows, 1);
  } finally { await rm(directory, { recursive: true, force: true }); }
});
