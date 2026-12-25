import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import * as arrow from 'arrow-typescript';
import {
  addLanceColumns,
  appendLanceDataset,
  createLanceBTreeIndex,
  createLanceBitmapIndex,
  createLanceBloomFilterIndex,
  createLanceDataset,
  createLanceFtsIndex,
  createLanceZoneMapIndex,
  deleteLanceRows,
  dropLanceField,
  replaceLanceColumns,
  tokenizeLanceBaseText,
} from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';
import { LanceFileReader } from '../dist/file/reader.js';
import { buildLanceBloomFilterIndexSegment } from '../dist/table/bloomfilter-index.js';
import { LanceSplitBlockBloomFilter, lanceBloomHashValue } from '../dist/table/bloomfilter.js';
import { parseLanceRoaringDeletionVector } from '../dist/table/deletion-vector.js';

function table(ids, categories, bodies) {
  return arrow.tableFromArrays({
    id: arrow.vectorFromArray(ids, 'int32'),
    category: arrow.vectorFromArray(categories, 'int32'),
    body: arrow.vectorFromArray(bodies, 'utf8'),
  });
}

test('indexes nullable columns that were added after older fragments', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-index-added-column-'));
  try {
    const storage = new NodeLanceStorage(join(directory, 'table'));
    await createLanceDataset(storage, table([1, 2, 3], [1, 2, 3], ['a', 'b', 'c']));
    await appendLanceDataset(storage, table([4, 5], [4, 5], ['d', 'e']));
    await deleteLanceRows(storage, [{ fragmentId: 0n, rowOffsets: [1] }]);
    const added = await addLanceColumns(storage, arrow.schema([arrow.field('rank', 'int32', true)]), {
      backfills: [{ fragmentId: 1n, rows: arrow.tableFromArrays({ rank: arrow.vectorFromArray([7, null], 'int32') }) }],
    });
    const rank = added.schema.find((field) => field.name === 'rank').id;
    const indexed = await createLanceBTreeIndex(storage, rank);
    assert.deepEqual(await idsMatching(indexed, { fieldId: rank, operator: 'isNull' }), [1, 3, 5]);
    assert.deepEqual(await idsMatching(indexed, { fieldId: rank, operator: 'eq', value: 7 }), [4]);
    const appended = await appendLanceDataset(storage, arrow.tableFromArrays({
      id: arrow.vectorFromArray([6], 'int32'), category: arrow.vectorFromArray([6], 'int32'),
      body: arrow.vectorFromArray(['f'], 'utf8'), rank: arrow.vectorFromArray([7], 'int32'),
    }));
    assert.deepEqual(await idsMatching(appended, { fieldId: rank, operator: 'eq', value: 7 }), [4, 6]);
  } finally { await rm(directory, { recursive: true, force: true }); }
});

const initial = table(
  [1, 2, 3, 4, 5, 6], [1, 2, 1, null, 2, 1],
  ['red apple tree', 'red apple pie', 'green apple tree', 'red pear tree', null, 'red apple tree grows'],
);

async function idsMatching(dataset, predicate) {
  const id = dataset.schema.find((field) => field.name === 'id').id;
  const ids = [];
  for await (const batch of dataset.scanBatches([id], { predicate, batchSize: 2 })) {
    ids.push(...batch.getChildAt(0));
  }
  return ids;
}

test('builds Bloom zones for missing, null, and populated column ranges', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-bloom-added-column-'));
  try {
    const storage = new NodeLanceStorage(join(directory, 'table'));
    await createLanceDataset(storage, table([1, 2, 3, 4, 5], [1, 2, 3, 4, 5], ['a', 'b', 'c', 'd', 'e']));
    await addLanceColumns(storage, arrow.schema([arrow.field('rank', 'int32', true)]));
    const dataset = await appendLanceDataset(storage, arrow.tableFromArrays({
      id: arrow.vectorFromArray([6, 7, 8, 9, 10], 'int32'),
      category: arrow.vectorFromArray([1, 2, 3, 4, 5], 'int32'),
      body: arrow.vectorFromArray(['f', 'g', 'h', 'i', 'j'], 'utf8'),
      rank: arrow.vectorFromArray([7, null, 8, null, 9], 'int32'),
    }));
    const rank = dataset.schema.find((field) => field.name === 'rank');
    const segment = await buildLanceBloomFilterIndexSegment(storage, dataset, rank, {
      uuid: { text: '00000000-0000-0000-0000-000000000000', bytes: new Uint8Array(16) },
      name: 'rank_bloom', numberOfItems: 2, probability: 0.01,
    }, {});
    const reader = await LanceFileReader.open(segment.fileContents);
    const columns = [];
    for (const [index, type] of ['uint64', 'uint64', 'uint64', 'bool', 'binary'].entries()) {
      const values = [];
      for await (const value of reader.streamPrimitiveColumn(index, type)) values.push(value);
      columns.push(values);
    }
    assert.deepEqual(columns[0], [0n, 0n, 0n, 1n, 1n, 1n]);
    assert.deepEqual(columns[1], [0n, 2n, 4n, 0n, 2n, 4n]);
    assert.deepEqual(columns[2], [2n, 2n, 1n, 2n, 2n, 1n]);
    assert.deepEqual(columns[3], [true, true, true, true, true, false]);
    for (const [zone, values] of [[], [], [], [7], [8], [9]].entries()) {
      const filter = LanceSplitBlockBloomFilter.fromBytes(columns[4][zone]);
      for (const value of values) assert.equal(filter.mightContainHash(lanceBloomHashValue(value, 'int32')), true);
    }
    const indexed = await createLanceBloomFilterIndex(storage, rank.id, { numberOfItems: 2, probability: 0.01 });
    assert.deepEqual(await idsMatching(indexed, { fieldId: rank.id, operator: 'isNull' }), [1, 2, 3, 4, 5, 7, 9]);
    assert.deepEqual(await idsMatching(indexed, { fieldId: rank.id, operator: 'eq', value: 8 }), [8]);
  } finally { await rm(directory, { recursive: true, force: true }); }
});

test('removes indexes on dropped fields and preserves other indexes', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-drop-index-'));
  try {
    const storage = new NodeLanceStorage(join(directory, 'table'));
    const dataset = await createLanceDataset(storage, initial);
    const field = (name) => dataset.schema.find((candidate) => candidate.name === name).id;
    const id = field('id');
    const category = field('category');
    await createLanceBTreeIndex(storage, id);
    await createLanceBTreeIndex(storage, category);
    const withoutBody = await dropLanceField(storage, field('body'));
    assert.deepEqual(withoutBody.indices.map((index) => index.fields[0]).sort((a, b) => a - b), [id, category]);
    const withoutCategory = await dropLanceField(storage, category);
    assert.deepEqual(withoutCategory.indices.map((index) => index.fields), [[id]]);
    assert.deepEqual(await idsMatching(withoutCategory, { fieldId: id, operator: 'gte', value: 4 }), [4, 5, 6]);
  } finally { await rm(directory, { recursive: true, force: true }); }
});

test('removes only replaced fragments from affected index coverage', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-replaced-index-'));
  try {
    const storage = new NodeLanceStorage(join(directory, 'table'));
    const dataset = await createLanceDataset(storage, table([1, 2], [1, 2], ['a', 'b']));
    await appendLanceDataset(storage, table([3, 4], [1, 2], ['c', 'd']));
    const id = dataset.schema.find((field) => field.name === 'id').id;
    const category = dataset.schema.find((field) => field.name === 'category').id;
    await createLanceBTreeIndex(storage, id);
    await createLanceBTreeIndex(storage, category);
    const updated = await replaceLanceColumns(storage, [{ fragmentId: 0n,
      rows: arrow.tableFromArrays({ category: arrow.vectorFromArray([9, null], 'int32') }) }]);
    const fragments = (field) => [...parseLanceRoaringDeletionVector(
      updated.indices.find((index) => index.fields.includes(field)).fragmentBitmap, 0x1_0000_0000n,
    ).values()];
    assert.deepEqual(fragments(id), [0n, 1n]);
    assert.deepEqual(fragments(category), [1n]);
    assert.deepEqual(await idsMatching(updated, { fieldId: category, operator: 'eq', value: 1 }), [3]);
    assert.deepEqual(await idsMatching(updated, { fieldId: category, operator: 'eq', value: 9 }), [1]);
    assert.deepEqual(await idsMatching(updated, { fieldId: category, operator: 'isNull' }), [2]);
    const replacedAgain = await replaceLanceColumns(storage, [{ fragmentId: 0n,
      rows: arrow.tableFromArrays({ category: arrow.vectorFromArray([7, 8], 'int32') }) }]);
    const rewritten = await replaceLanceColumns(storage, [{ fragmentId: 0n,
      rows: arrow.tableFromArrays({ category: arrow.vectorFromArray([7, 8], 'int32') }) }], { dataChange: false });
    for (const dataset of [replacedAgain, rewritten]) {
      const coverage = (field) => [...parseLanceRoaringDeletionVector(
        dataset.indices.find((index) => index.fields.includes(field)).fragmentBitmap, 0x1_0000_0000n,
      ).values()];
      assert.deepEqual(coverage(id), [0n, 1n]);
      assert.deepEqual(coverage(category), [1n]);
      assert.deepEqual(await idsMatching(dataset, { fieldId: category, operator: 'eq', value: 7 }), [1]);
    }
  } finally { await rm(directory, { recursive: true, force: true }); }
});

for (const [name, createIndex, options] of [
  ['btree', createLanceBTreeIndex, {}],
  ['bitmap', createLanceBitmapIndex, {}],
  ['bloom', createLanceBloomFilterIndex, { numberOfItems: 4, probability: 0.01 }],
  ['zone', createLanceZoneMapIndex, { rowsPerZone: 2 }],
]) {
  test(`scans ${name} index candidates and uncovered rows`, async () => {
    const directory = await mkdtemp(join(tmpdir(), 'lance-scalar-index-'));
    try {
      const storage = new NodeLanceStorage(join(directory, 'table'));
      const dataset = await createLanceDataset(storage, initial);
      const category = dataset.schema.find((field) => field.name === 'category').id;
      const indexed = await createIndex(storage, category, options);
      assert.equal(indexed.indices.length, 1);
      assert.deepEqual(await idsMatching(indexed, { fieldId: category, operator: 'eq', value: 1 }), [1, 3, 6]);
      assert.deepEqual(await idsMatching(indexed, { fieldId: category, operator: 'in', values: [2, 3] }), [2, 5]);
      assert.deepEqual(await idsMatching(indexed, { fieldId: category, operator: 'isNull' }), [4]);
      assert.deepEqual(await idsMatching(indexed, { fieldId: category, operator: 'isNotNull' }), [1, 2, 3, 5, 6]);
      assert.deepEqual(await idsMatching(indexed, { fieldId: category, operator: 'gte', value: 2 }), [2, 5]);

      await appendLanceDataset(storage, table([7, 8], [1, null], ['red apple', 'green pear']));
      const updated = await deleteLanceRows(storage, [{ fragmentId: 0n, rowOffsets: [0] }]);
      assert.deepEqual(await idsMatching(updated, { fieldId: category, operator: 'eq', value: 1 }), [3, 6, 7]);
      assert.deepEqual(await idsMatching(updated, { fieldId: category, operator: 'isNull' }), [4, 8]);
    } finally {
      await rm(directory, { recursive: true, force: true });
    }
  });
}

test('searches text indexes with phrases, booleans, boosts, and cursors', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-fts-index-'));
  try {
    const storage = new NodeLanceStorage(join(directory, 'table'));
    const dataset = await createLanceDataset(storage, initial);
    const body = dataset.schema.find((field) => field.name === 'body').id;
    const id = dataset.schema.find((field) => field.name === 'id').id;
    const indexed = await createLanceFtsIndex(storage, body, {
      withPosition: true, tokenizer: { baseTokenizer: 'simple', stem: false, removeStopWords: false },
    });
    const options = { k: 10, fieldIds: [id] };
    const matches = async (query) => Array.from((await indexed.searchFts(body, query, options)).getChild('id')).sort((a, b) => a - b);
    assert.deepEqual(await matches({ match: { terms: 'red apple', operator: 'and' } }), [1, 2, 6]);
    assert.deepEqual(await matches({ phrase: { terms: 'red apple' } }), [1, 2, 6]);
    assert.deepEqual(await matches({ phrase: { terms: 'apple red', slop: 2 } }), []);
    assert.deepEqual(await matches({ boolean: {
      must: [{ match: { terms: 'apple' } }], should: [{ match: { terms: 'tree' } }],
      mustNot: [{ match: { terms: 'pie' } }],
    } }), [1, 3, 6]);
    assert.deepEqual(await matches({ boost: {
      positive: { match: { terms: 'red' } }, negative: { match: { terms: 'pear' } }, negativeBoost: 0.5,
    } }), [1, 2, 4, 6]);

    const query = { match: { terms: 'red' } };
    const first = await indexed.searchFtsPage(body, query, { k: 2, fieldIds: [id] });
    assert.ok(first.nextCursor);
    const second = await indexed.searchFtsPage(body, query, { k: 2, fieldIds: [id], searchAfter: first.nextCursor });
    const pages = [...first.batch.getChild('id'), ...second.batch.getChild('id')];
    assert.deepEqual(pages.sort((a, b) => a - b), [1, 2, 4, 6]);
    await assert.rejects(() => indexed.searchFtsPage(body, { match: { terms: 'green' } }, {
      k: 2, fieldIds: [id], searchAfter: first.nextCursor,
    }), { lanceCode: 'INVALID_ARGUMENT' });

    await appendLanceDataset(storage, table([7], [1], ['red apple tree']));
    const current = await deleteLanceRows(storage, [{ fragmentId: 0n, rowOffsets: [1] }]);
    const result = await current.searchFts(body, query, options);
    assert.deepEqual(Array.from(result.getChild('id')).sort((a, b) => a - b), [1, 4, 6, 7]);
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});

test('tokenizes Unicode, code, and n-grams with byte offsets', () => {
  const text = 'CaféUser42 += 花束';
  const bytes = new TextEncoder().encode(text);
  for (const options of [
    { baseTokenizer: 'simple' }, { baseTokenizer: 'whitespace' }, { baseTokenizer: 'raw' },
    { baseTokenizer: 'ngram', minNgramLength: 2, maxNgramLength: 3, prefixOnly: true },
    { baseTokenizer: 'code', splitIdentifiers: true, splitOnNumerics: true, preserveOriginal: true, indexOperators: true },
    { baseTokenizer: 'simple', language: 'German', stem: true, removeStopWords: true, customStopWords: ['the'] },
  ]) {
    const tokens = tokenizeLanceBaseText(text, options);
    assert.ok(tokens.length > 0);
    for (const token of tokens) {
      assert.ok(token.offsetFrom >= 0 && token.offsetTo <= bytes.length && token.offsetFrom < token.offsetTo);
      assert.ok(token.position >= 0);
    }
  }
});

test('validates tokenizer options before processing text', () => {
  for (const [options, message] of [
    [{ baseTokenizer: 'unknown' }, /base tokenizer/u],
    [{ language: 'english' }, /FTS language/u],
    [{ stem: 1 }, /stem must be a boolean/u],
    [{ removeStopWords: 'yes' }, /removeStopWords must be a boolean/u],
    [{ customStopWords: ['the', 1] }, /array of strings/u],
    [{ customStopWords: 'the' }, /array of strings/u],
    [{ maxTokenLength: -1 }, /token length/u],
    [{ maxTokenLength: 1.5 }, /token length/u],
    [{ splitIdentifiers: false }, /Code tokenizer options/u],
    [{ baseTokenizer: 'raw', indexOperators: true }, /Code tokenizer options/u],
    [{ minNgramLength: 2 }, /N-gram options/u],
    [{ baseTokenizer: 'code', prefixOnly: false }, /N-gram options/u],
    [{ baseTokenizer: 'ngram', minNgramLength: 0 }, /N-gram lengths/u],
    [{ baseTokenizer: 'ngram', minNgramLength: 4, maxNgramLength: 3 }, /N-gram lengths/u],
    [{ baseTokenizer: 'ngram', maxNgramLength: 3.5 }, /N-gram lengths/u],
  ]) {
    assert.throws(() => tokenizeLanceBaseText('text', options), { lanceCode: 'INVALID_ARGUMENT', message });
  }
  assert.throws(() => tokenizeLanceBaseText(null), { lanceCode: 'INVALID_ARGUMENT', message: /input must be a string/u });
  assert.deepEqual(tokenizeLanceBaseText('a b', { maxTokenLength: 0 }), []);
});
