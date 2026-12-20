import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Int32, Utf8, tableFromArrays, vectorFromArray } from 'apache-arrow';
import {
  appendLanceDataset, compactLanceDataset, createLanceBranch, createLanceDataset, createLanceFtsIndex,
  tokenizeLanceBaseText,
} from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';
import { readLanceFtsIndex } from '../dist/table/fts-index-search.js';

for (const prefixOnly of [false, true]) {
  test(`reads n-gram settings from a shared branch index with prefixOnly ${prefixOnly}`, async () => {
    const directory = await mkdtemp(join(tmpdir(), 'lance-fts-branch-'));
    try {
      const storage = new NodeLanceStorage(join(directory, 'table'));
      const texts = ['Café tree', 'Coffee tree', 'Café garden', null];
      await createLanceDataset(storage, tableFromArrays({
        id: vectorFromArray([0, 1, 2, 3], new Int32()), text: vectorFromArray(texts, new Utf8()),
      }));
      const indexed = await createLanceFtsIndex(storage, 1, {
        withPosition: true,
        tokenizer: { baseTokenizer: 'ngram', minNgramLength: 2, maxNgramLength: 3, prefixOnly },
      });
      const branch = await createLanceBranch(storage, 'search');
      const metadata = branch.indices[0];
      assert.notEqual(metadata.baseId, undefined);
      const data = await readLanceFtsIndex(storage, branch.manifest, metadata, ['Café'], { includePositions: true });
      assert.equal(data.tokenizer.baseTokenizer, 'ngram');
      assert.equal(data.tokenizer.minNgramLength, 2);
      assert.equal(data.tokenizer.maxNgramLength, 3);
      assert.equal(data.tokenizer.prefixOnly, prefixOnly);
      assert.deepEqual(data.queryTerms, [...new Set(tokenizeLanceBaseText('Café', data.tokenizer).map((token) => token.text))]);
      assert.ok(data.queryTerms.every((term) => data.postingsByToken.has(term)));
      const query = { match: { terms: 'Café', operator: 'and' } };
      const options = { k: 4, fieldIds: [0] };
      const original = await indexed.searchFts(1, query, options);
      const shared = await branch.searchFts(1, query, options);
      assert.deepEqual(Array.from(shared.getChild('id')).sort(), Array.from(original.getChild('id')).sort());
      assert.deepEqual(Array.from(shared.getChild('id')).sort(), [0, 2]);
    } finally {
      await rm(directory, { recursive: true, force: true });
    }
  });
}

for (const tokenizer of [
  { baseTokenizer: 'ngram', minNgramLength: 2, maxNgramLength: 4, prefixOnly: true },
  { baseTokenizer: 'code', splitIdentifiers: true, splitOnNumerics: false, preserveOriginal: true, indexOperators: true },
  { baseTokenizer: 'whitespace', language: 'English', customStopWords: ['the'], maxTokenLength: null, lowerCase: false },
]) {
  test(`rebuilds ${tokenizer.baseTokenizer} tokenizer settings during compaction`, async () => {
    const directory = await mkdtemp(join(tmpdir(), 'lance-fts-rebuild-'));
    try {
      const storage = new NodeLanceStorage(join(directory, 'table'));
      const table = (ids, texts) => tableFromArrays({
        id: vectorFromArray(ids, new Int32()), text: vectorFromArray(texts, new Utf8()),
      });
      await createLanceDataset(storage, table([0, 1], ['Café tree', 'parseValue42 + tree']));
      const indexed = await createLanceFtsIndex(storage, 1, { withPosition: true, tokenizer });
      const before = await readLanceFtsIndex(storage, indexed.manifest, indexed.indices[0], ['tree'], { includePositions: true });
      await appendLanceDataset(storage, table([2], ['Café tree']));
      const compacted = await compactLanceDataset(storage, { targetRowsPerFragment: 3 });
      const after = await readLanceFtsIndex(storage, compacted.manifest, compacted.indices[0], ['tree'], { includePositions: true });
      assert.deepEqual(after.tokenizer, before.tokenizer);
      assert.deepEqual(after.queryTerms, before.queryTerms);
      const query = tokenizer.baseTokenizer === 'ngram' ? 'Café' : 'tree';
      const result = await compacted.searchFts(1, { match: { terms: query } }, { k: 10, fieldIds: [0] });
      assert.deepEqual(Array.from(result.getChild('id')).sort(), query === 'Café' ? [0, 2] : [0, 1, 2]);
    } finally {
      await rm(directory, { recursive: true, force: true });
    }
  });
}

test('preserves shared tokenizer settings when compacting a branch', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-fts-branch-rebuild-'));
  try {
    const storage = new NodeLanceStorage(join(directory, 'table'));
    const table = (ids, texts) => tableFromArrays({
      id: vectorFromArray(ids, new Int32()), text: vectorFromArray(texts, new Utf8()),
    });
    await createLanceDataset(storage, table([0, 1], ['Café tree', 'Coffee tree']));
    const indexed = await createLanceFtsIndex(storage, 1, {
      withPosition: true,
      tokenizer: { baseTokenizer: 'ngram', minNgramLength: 2, maxNgramLength: 3, prefixOnly: true },
    });
    const before = await readLanceFtsIndex(storage, indexed.manifest, indexed.indices[0], ['Café'], { includePositions: true });
    const branch = await createLanceBranch(storage, 'search');
    assert.notEqual(branch.indices[0].baseId, undefined);
    await appendLanceDataset(storage, table([2], ['Café garden']), { branch: 'search' });
    const compacted = await compactLanceDataset(storage, { branch: 'search', targetRowsPerFragment: 3 });
    const after = await readLanceFtsIndex(storage, compacted.manifest, compacted.indices[0], ['Café'], { includePositions: true });
    assert.deepEqual(after.tokenizer, before.tokenizer);
    assert.deepEqual(after.queryTerms, before.queryTerms);
    const query = { match: { terms: 'Café', operator: 'and' } };
    const options = { k: 10, fieldIds: [0] };
    assert.deepEqual(Array.from((await compacted.searchFts(1, query, options)).getChild('id')).sort(), [0, 2]);
    assert.deepEqual(Array.from((await indexed.searchFts(1, query, options)).getChild('id')), [0]);
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});
