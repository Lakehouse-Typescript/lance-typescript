import assert from 'node:assert/strict';
import { cp, mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Int32, Utf8, tableFromArrays, vectorFromArray } from 'apache-arrow';
import { appendLanceDataset, compactLanceDataset, createLanceDataset, createLanceFtsIndex } from '../dist/index.js';
import { LanceFileReader } from '../dist/file/reader.js';
import { writeLanceFile } from '../dist/file/writer.js';
import { NodeLanceStorage } from '../dist/node.js';
import { parseLanceRoaringDeletionVector } from '../dist/table/deletion-vector.js';

const encoder = new TextEncoder();
const table = (ids) => tableFromArrays({
  id: vectorFromArray(ids, new Int32()),
  body: vectorFromArray(ids.map((id) => id % 2 ? 'red apple' : 'green pear'), new Utf8()),
});

function uuidPath(bytes) {
  const hex = Buffer.from(bytes).toString('hex');
  return [hex.slice(0, 8), hex.slice(8, 12), hex.slice(12, 16), hex.slice(16, 20), hex.slice(20)].join('-');
}

test('validates FTS tokenizer metadata during compaction', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-fts-rewrite-'));
  const source = join(directory, 'source');
  try {
    const storage = new NodeLanceStorage(source);
    await createLanceDataset(storage, table([0, 1, 2]));
    await appendLanceDataset(storage, table([3, 4, 5]));
    const indexed = await createLanceFtsIndex(storage, 1, { name: 'body', withPosition: true });
    const index = indexed.indices[0];
    const relative = join('_indices', uuidPath(index.uuid), 'metadata.lance');
    const handle = await storage.open(relative);
    const original = await LanceFileReader.open(handle);
    await handle.close?.();
    const params = JSON.parse(new TextDecoder().decode(original.schema.metadata.get('params')));
    const cases = [
      [undefined, 'CORRUPT_FILE', /no tokenizer parameters/u],
      [Uint8Array.of(255), 'CORRUPT_FILE', /not valid UTF-8/u],
      ['{', 'CORRUPT_FILE', /not valid JSON/u],
      ['null', 'CORRUPT_FILE', /JSON object/u],
      [{ lance_tokenizer: 'image' }, 'UNSUPPORTED_FEATURE', /text documents/u],
      [{ base_tokenizer: 'future' }, 'UNSUPPORTED_FEATURE', /unsupported/u],
      [{ stem: 1 }, 'CORRUPT_FILE', /stem must be boolean/u],
      [{ remove_stop_words: 1 }, 'CORRUPT_FILE', /remove_stop_words/u],
      [{ lower_case: 1 }, 'CORRUPT_FILE', /lower_case/u],
      [{ ascii_folding: 1 }, 'CORRUPT_FILE', /ascii_folding/u],
      [{ max_token_length: -1 }, 'CORRUPT_FILE', /max_token_length/u],
      [{ language: 1 }, 'CORRUPT_FILE', /language/u],
      [{ custom_stop_words: [1] }, 'CORRUPT_FILE', /custom_stop_words/u],
      [{ with_position: 'yes' }, 'CORRUPT_FILE', /with_position/u],
      [{ base_tokenizer: 'ngram', min_ngram_length: -1 }, 'CORRUPT_FILE', /min_ngram_length/u],
      [{ base_tokenizer: 'ngram', max_ngram_length: 2 ** 32 }, 'CORRUPT_FILE', /max_ngram_length/u],
      [{ base_tokenizer: 'ngram', prefix_only: 'yes' }, 'CORRUPT_FILE', /prefix_only/u],
      ...['split_identifiers', 'split_on_numerics', 'preserve_original', 'index_operators']
        .map((key) => [{ base_tokenizer: 'code', [key]: 'yes' }, 'CORRUPT_FILE', new RegExp(key, 'u')]),
    ];
    for (const [index, [change, lanceCode, message]] of cases.entries()) {
      const root = join(directory, `case-${index}`);
      await cp(source, root, { recursive: true });
      const metadata = new Map(original.schema.metadata);
      if (change === undefined) metadata.delete('params');
      else metadata.set('params', change instanceof Uint8Array ? change
        : encoder.encode(typeof change === 'string' ? change : JSON.stringify({ ...params, ...change })));
      const file = writeLanceFile({ schema: { ...original.schema, metadata }, numRows: original.numRows, columns: [] });
      await writeFile(join(root, relative), file);
      const compact = () => compactLanceDataset(new NodeLanceStorage(root), { targetRowsPerFragment: 20 });
      if (lanceCode === 'UNSUPPORTED_FEATURE') {
        await assert.rejects(compact, { lanceCode: 'UNSUPPORTED_FEATURE' });
        const compacted = await compactLanceDataset(new NodeLanceStorage(root), {
          targetRowsPerFragment: 20, allowIndexCoverageLoss: true,
        });
        assert.deepEqual(compacted.indices[0].uuid, indexed.indices[0].uuid);
        assert.equal(parseLanceRoaringDeletionVector(compacted.indices[0].fragmentBitmap, 0x1_0000_0000n).cardinality, 0n);
      } else {
        await assert.rejects(compact, { lanceCode, message }, `case ${index}`);
      }
    }
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});
