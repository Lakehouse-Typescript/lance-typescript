import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { test } from 'node:test';
import { LanceDataset } from '../dist/index.js';
import { LanceV1FileReader } from '../dist/file/v1-reader.js';
import { asRandomAccessFile } from '../dist/io/random-access-file.js';
import { NodeLanceStorage } from '../dist/node.js';
import { readLanceV1FragmentTreeLeaf } from '../dist/table/fragment-tree-leaf-reader.js';

async function fixture() {
  const root = new URL('./fixtures/upstream-datasets/datasets/fragment-leaf-legacy/', import.meta.url);
  const dataset = await LanceDataset.open(new NodeLanceStorage(fileURLToPath(root)));
  const file = dataset.manifest.fragments[0].files[0];
  return LanceV1FileReader.open(asRandomAccessFile(await readFile(new URL(`data/${file.path}`, root))),
    dataset.schema, file.fieldIds);
}

function view(reader, changes = {}) {
  return {
    numRows: reader.numRows, numBatches: reader.numBatches, batchRowCounts: reader.batchRowCounts,
    schemaFields: reader.schemaFields,
    readListPageRanges: (...args) => reader.readListPageRanges(...args),
    streamPrimitiveColumn: (...args) => reader.streamPrimitiveColumn(...args),
    ...changes,
  };
}

test('reads legacy fragment-tree leaves with explicit and flattened list items', async () => {
  const reader = await fixture();
  const expected = await readLanceV1FragmentTreeLeaf(reader);
  const itemIds = new Set(reader.schemaFields.filter((field) => field.name === 'item').map((field) => field.id));
  const parents = new Map(reader.schemaFields.filter((field) => itemIds.has(field.id))
    .map((field) => [field.id, field.parentId]));
  const schemaFields = reader.schemaFields.filter((field) => !itemIds.has(field.id))
    .map((field) => parents.has(field.parentId) ? { ...field, parentId: parents.get(field.parentId) } : field);
  assert.deepEqual(await readLanceV1FragmentTreeLeaf(view(reader, { schemaFields })), expected);

  const nullable = reader.schemaFields.map((field) => field.id === 3 ? { ...field, nullable: true } : field);
  await assert.rejects(() => readLanceV1FragmentTreeLeaf(view(reader, { schemaFields: nullable })),
    { lanceCode: 'CORRUPT_FILE', message: /nullable struct items/u });
  const noStruct = reader.schemaFields.map((field) => field.id === 2 ? { ...field, logicalType: 'list' } :
    field.id === 3 ? { ...field, name: 'unexpected' } : field);
  await assert.rejects(() => readLanceV1FragmentTreeLeaf(view(reader, { schemaFields: noStruct })),
    { lanceCode: 'CORRUPT_FILE', message: /no struct item/u });
});

test('rejects invalid legacy fragment-tree rows and list ranges', async () => {
  const reader = await fixture();
  const read = (changes) => readLanceV1FragmentTreeLeaf(view(reader, changes));
  await assert.rejects(() => read({ numRows: BigInt(Number.MAX_SAFE_INTEGER) + 1n }),
    { lanceCode: 'UNSUPPORTED_FEATURE', message: /too many rows/u });

  for (const [modify, code, message] of [
    [(page) => ({ ...page, rows: [{ ...page.rows[0], isNull: true }, ...page.rows.slice(1)] }),
      'CORRUPT_FILE', /Non-nullable legacy List files contains null/u],
    [(page) => ({ ...page, numRows: page.numRows - 1n }),
      'CORRUPT_FILE', /List files row count is invalid/u],
    [(page) => ({ ...page, numItems: BigInt(Number.MAX_SAFE_INTEGER) + 1n }),
      'UNSUPPORTED_FEATURE', /List has too many entries/u],
  ]) {
    await assert.rejects(() => read({
      readListPageRanges: async (column, ...args) => {
        const page = await reader.readListPageRanges(column, ...args);
        return column === 2 ? modify(page) : page;
      },
    }), { lanceCode: code, message });
  }

  for (const [target, modify, message] of [
    [0, () => [null], /id value is not uint64/u],
    [0, (values) => [0n, 0n, ...values.slice(2)], /ids are not strictly increasing/u],
    [0, (values) => [1n << 32n, ...values.slice(1)], /ids are not strictly increasing/u],
    [1, () => [null], /fragment_meta value is not binary/u],
    [1, (values) => values.slice(1), /different row counts/u],
    [4, (values) => values.slice(1), /List field path has an invalid entry count/u],
    [4, (values) => [123, ...values.slice(1)], /data-file path value is not a string/u],
    [5, (values) => [Uint8Array.of(1), ...values.slice(1)], /field_ids vector has an invalid byte length/u],
    [21, (values) => values.map(() => 'invalid'), /overlay_meta value is not binary/u],
  ]) {
    await assert.rejects(() => read({
      streamPrimitiveColumn: async function* (column, ...args) {
        const values = [];
        for await (const value of reader.streamPrimitiveColumn(column, ...args)) values.push(value);
        yield* column === target ? modify(values) : values;
      },
    }), { lanceCode: 'CORRUPT_FILE', message }, String(message));
  }
});
