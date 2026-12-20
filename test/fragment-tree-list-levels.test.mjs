import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { test } from 'node:test';
import { LanceFileReader } from '../dist/file/reader.js';
import { readLanceFragmentTreeLeaf } from '../dist/table/fragment-tree-leaf-reader.js';

test('rejects inconsistent structural levels and missing List pages in a fragment-tree leaf', async () => {
  const reader = await LanceFileReader.open(await readFile(new URL(
    './fixtures/upstream-datasets/datasets/fragment-leaf-2.2.lance', import.meta.url)));
  for (const [modify, message] of [
    [(page) => ({ ...page, layers: [1, 5] }), /invalid Struct layers/u],
    [(page) => ({ ...page, layers: [1, 3, 5] }), /invalid Struct layers/u],
    [() => undefined, /list column row count does not match/u],
  ]) {
    const modified = Object.create(reader);
    Object.defineProperty(modified, 'streamPrimitiveColumnLevels', { value: async function* (column, type) {
      for await (const page of reader.streamPrimitiveColumnLevels(column, type)) {
        const result = column === 2 ? modify(page) : page;
        if (result !== undefined) yield result;
      }
    } });
    await assert.rejects(() => readLanceFragmentTreeLeaf(modified), { lanceCode: 'CORRUPT_FILE', message });
  }
});
