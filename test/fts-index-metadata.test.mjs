import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Int32, Utf8, tableFromArrays, vectorFromArray } from 'apache-arrow';
import { appendLanceDataset, compactLanceDataset, createLanceDataset, createLanceFtsIndex, LanceDataset } from '../dist/index.js';
import { LanceFileReader } from '../dist/file/reader.js';
import { writeLanceFile } from '../dist/file/writer.js';
import { NodeLanceStorage } from '../dist/node.js';
import { asRandomAccessFile } from '../dist/io/random-access-file.js';
import { encodeProtoBytes } from '../dist/protobuf/writer.js';
import { writeLanceRoaringDeletionVector } from '../dist/table/deletion-vector.js';
import { readLanceFtsIndex } from '../dist/table/fts-index-search.js';
import { buildLanceFtsIndexSegment } from '../dist/table/fts-index-writer.js';
import { parseLanceIndexSection } from '../dist/table/index-section.js';

const encoder = new TextEncoder();

test('validates FTS index configuration and tokenizer metadata before reading postings', async () => {
  const segment = buildLanceFtsIndexSegment({
    uuid: new Uint8Array(16), name: 'text', datasetVersion: 1n, fragmentBitmap: writeLanceRoaringDeletionVector([0n]),
    field: { id: 0 }, tokenizer: { baseTokenizer: 'simple' },
    documents: [{ rowId: 0n, text: 'red apple' }],
  });
  const metadata = parseLanceIndexSection(encodeProtoBytes(1, segment.metadata)).indices[0];
  const files = new Map(segment.files.map((file) => [file.path, file.contents]));
  const reader = await LanceFileReader.open(files.get('metadata.lance'));
  const original = reader.schema.metadata;
  const manifest = { basePaths: [] };
  const storage = (replacement) => ({ async open(path) {
    const name = path.split('/').at(-1);
    return asRandomAccessFile(name === 'metadata.lance' ? replacement : files.get(name));
  } });
  const modified = (key, value, numRows = 1n) => {
    const schemaMetadata = new Map(original);
    if (value === undefined) schemaMetadata.delete(key);
    else schemaMetadata.set(key, value instanceof Uint8Array ? value : encoder.encode(value));
    return writeLanceFile({ schema: { fields: [], metadata: schemaMetadata }, numRows, columns: [] });
  };
  const search = (replacement, index = metadata, basePaths = []) =>
    readLanceFtsIndex(storage(replacement), { basePaths }, index, ['red']);
  assert.equal((await search(files.get('metadata.lance'))).postingsByToken.get('red').get(0n), 1);

  for (const [key, value, code, message] of [
    ['format_version', undefined, 'CORRUPT_FILE', /missing format_version/u],
    ['format_version', Uint8Array.of(0xff), 'CORRUPT_FILE', /not valid UTF-8/u],
    ['format_version', '99', 'UNSUPPORTED_FEATURE', /format version/u],
    ['token_set_format', 'future', 'UNSUPPORTED_FEATURE', /token or posting format/u],
    ['posting_tail_codec', 'future', 'UNSUPPORTED_FEATURE', /token or posting format/u],
    ['posting_block_size', '256', 'CORRUPT_FILE', /block size/u],
    ['params', undefined, 'CORRUPT_FILE', /missing params/u],
    ['params', '{', 'CORRUPT_FILE', /not valid JSON/u],
    ['params', 'null', 'CORRUPT_FILE', /JSON object/u],
    ['params', '[]', 'CORRUPT_FILE', /JSON object/u],
    ['params', '{"with_position":"yes"}', 'CORRUPT_FILE', /with_position/u],
    ['params', '{"with_position":true}', 'CORRUPT_FILE', /missing positions_layout/u],
  ]) {
    await assert.rejects(search(modified(key, value)), { lanceCode: code, message });
  }
  for (const [params, code, message] of [
    [{ lance_tokenizer: 'image' }, 'UNSUPPORTED_FEATURE', /text documents/u],
    [{ base_tokenizer: 'future' }, 'UNSUPPORTED_FEATURE', /base tokenizer/u],
    [{ stem: 1 }, 'CORRUPT_FILE', /stem/u],
    [{ remove_stop_words: 1 }, 'CORRUPT_FILE', /remove_stop_words/u],
    [{ lower_case: 1 }, 'CORRUPT_FILE', /lower_case/u],
    [{ ascii_folding: 1 }, 'CORRUPT_FILE', /ascii_folding/u],
    [{ max_token_length: -1 }, 'CORRUPT_FILE', /max_token_length/u],
    [{ min_ngram_length: -1 }, 'CORRUPT_FILE', /min_ngram_length/u],
    [{ max_ngram_length: 2 ** 32 }, 'CORRUPT_FILE', /max_ngram_length/u],
    [{ prefix_only: 'yes' }, 'CORRUPT_FILE', /prefix_only/u],
    [{ language: 'Unknown' }, 'CORRUPT_FILE', /language/u],
    [{ custom_stop_words: [1] }, 'CORRUPT_FILE', /custom_stop_words/u],
    [{ split_identifiers: 'yes' }, 'CORRUPT_FILE', /split_identifiers/u],
    [{ split_on_numerics: 'yes' }, 'CORRUPT_FILE', /split_on_numerics/u],
    [{ preserve_original: 'yes' }, 'CORRUPT_FILE', /preserve_original/u],
    [{ index_operators: 'yes' }, 'CORRUPT_FILE', /index_operators/u],
  ]) await assert.rejects(search(modified('params', JSON.stringify(params))), { lanceCode: code, message });

  await assert.rejects(search(modified('params', '{}', 0n)), { lanceCode: 'CORRUPT_FILE', message: /one row/u });
  await assert.rejects(search(files.get('metadata.lance'), { ...metadata, indexFeatureFlags: 1n }), {
    lanceCode: 'UNSUPPORTED_FEATURE',
  });
  await assert.rejects(search(files.get('metadata.lance'), { ...metadata, baseId: 99 }), { lanceCode: 'CORRUPT_FILE' });
});

test('rejects corrupt tokenizer settings while rebuilding an FTS index', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-fts-corrupt-rebuild-'));
  try {
    const storage = new NodeLanceStorage(join(directory, 'table'));
    const table = (ids) => tableFromArrays({ id: vectorFromArray(ids, new Int32()),
      text: vectorFromArray(ids.map((id) => `apple ${id}`), new Utf8()) });
    await createLanceDataset(storage, table([0, 1]));
    await createLanceFtsIndex(storage, 1);
    await appendLanceDataset(storage, table([2]));
    const path = (await storage.listRecursive('_indices/')).find((name) => name.endsWith('/metadata.lance'));
    assert.ok(path);
    const file = await storage.open(path);
    const reader = await LanceFileReader.open(file);
    const original = reader.schema.metadata;
    await file.close?.();
    for (const [value, message] of [
      [undefined, /no tokenizer parameters/u], [Uint8Array.of(0xff), /not valid UTF-8/u],
      ['{', /not valid JSON/u], ['null', /JSON object/u],
      ['{"stem":1}', /stem must be boolean/u],
      ['{"max_token_length":-1}', /max_token_length/u],
      ['{"language":1}', /language/u], ['{"custom_stop_words":[1]}', /custom_stop_words/u],
      ['{"with_position":"yes"}', /with_position/u],
      ['{"base_tokenizer":"ngram","min_ngram_length":-1}', /min_ngram_length/u],
      ['{"base_tokenizer":"code","split_identifiers":"yes"}', /split_identifiers/u],
    ]) {
      const metadata = new Map(original);
      if (value === undefined) metadata.delete('params');
      else metadata.set('params', value instanceof Uint8Array ? value : encoder.encode(value));
      const replacement = writeLanceFile({ schema: { fields: [], metadata }, numRows: 1n, columns: [] });
      let opened = 0, closed = 0;
      const intercepted = new Proxy(storage, { get(target, property) {
        if (property === 'open') return async (name) => {
          if (name !== path) return target.open(name);
          opened += 1;
          return { ...asRandomAccessFile(replacement), async close() { closed += 1; } };
        };
        const result = Reflect.get(target, property);
        return typeof result === 'function' ? result.bind(target) : result;
      } });
      await assert.rejects(() => compactLanceDataset(intercepted, { targetRowsPerFragment: 3 }), {
        lanceCode: 'CORRUPT_FILE', message,
      });
      assert.equal(opened, 1);
      assert.equal(closed, opened);
      assert.equal(await (await LanceDataset.open(storage)).countRows(), 3n);
    }
    assert.equal((await compactLanceDataset(storage, { targetRowsPerFragment: 3 })).numIndices, 1);
  } finally { await rm(directory, { recursive: true, force: true }); }
});
