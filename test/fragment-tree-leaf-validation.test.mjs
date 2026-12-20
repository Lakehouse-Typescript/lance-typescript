import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { LanceDataset } from '../dist/index.js';
import { LanceFileReader } from '../dist/file/reader.js';
import { NodeLanceStorage } from '../dist/node.js';
import { readLanceFragmentTreeLeaf, readLanceV1FragmentTreeLeaf } from '../dist/table/fragment-tree-leaf-reader.js';

const fixtures = new URL('./fixtures/upstream-datasets/datasets/', import.meta.url);

function override(reader, properties) {
  const result = Object.create(reader);
  for (const [name, value] of Object.entries(properties)) {
    Object.defineProperty(result, name, { value });
  }
  return result;
}

function changedField(fields, id, changes) {
  return fields.map((field) => field.id === id ? { ...field, ...changes } : field);
}

for (const version of ['2.0', '2.2']) {
  test(`rejects invalid fragment-tree leaf schemas in Lance ${version}`, async () => {
    const reader = await LanceFileReader.open(await readFile(new URL(`fragment-leaf-${version}.lance`, fixtures)));
    for (const field of reader.schema.fields) {
      for (const changes of [{ name: `${field.name}_invalid` }, { nullable: !field.nullable }, { logicalType: 'int32' }]) {
        const schema = { ...reader.schema, fields: changedField(reader.schema.fields, field.id, changes) };
        await assert.rejects(() => readLanceFragmentTreeLeaf(override(reader, { schema })),
          { lanceCode: 'CORRUPT_FILE' }, `${field.id} ${JSON.stringify(changes)}`);
      }
    }
    const footer = { ...reader.footer, numColumns: reader.footer.numColumns + 1 };
    await assert.rejects(() => readLanceFragmentTreeLeaf(override(reader, { footer })),
      { lanceCode: version === '2.0' ? 'CORRUPT_FILE' : 'UNSUPPORTED_FEATURE' });
    await assert.rejects(() => readLanceFragmentTreeLeaf(override(reader, { version: { major: 1, minor: 0 } })),
      { lanceCode: 'UNSUPPORTED_FEATURE' });
  });
}

test('rejects invalid legacy fragment-tree leaf schemas', async () => {
  const dataset = await LanceDataset.open(new NodeLanceStorage(fileURLToPath(new URL('fragment-leaf-legacy/', fixtures))));
  for (const field of dataset.schema) {
    for (const changes of [
      { name: `${field.name}_invalid` }, { logicalType: 'int32' }, { nullable: !field.nullable },
      { kind: field.kind === 'leaf' ? 'parent' : 'leaf' },
    ]) {
      const fields = changedField(dataset.schema, field.id, changes);
      await assert.rejects(() => readLanceV1FragmentTreeLeaf({ numRows: 0n, schemaFields: fields }),
        { lanceCode: 'CORRUPT_FILE' }, `${field.id} ${JSON.stringify(changes)}`);
    }
  }
});

test('validates fragment-tree leaf values and file mappings', async () => {
  const reader = await LanceFileReader.open(await readFile(new URL('fragment-leaf-2.2.lance', fixtures)));
  const integers = (...values) => {
    const bytes = new Uint8Array(values.length * 4);
    const view = new DataView(bytes.buffer);
    values.forEach((value, index) => view.setInt32(index * 4, value, true));
    return bytes;
  };
  const cases = [
    [0, 'scalar', (values) => [null, ...values.slice(1)], /id value is not uint64/u],
    [0, 'scalar', (values) => [0n, 0n, ...values.slice(2)], /ids are not strictly increasing/u],
    [0, 'scalar', (values) => [1n << 32n, ...values.slice(1)], /ids are not strictly increasing/u],
    [1, 'scalar', (values) => values.slice(1), /different row counts/u],
    [1, 'scalar', (values) => [null, ...values.slice(1)], /fragment_meta value is not binary/u],
    [2, 'list', () => 123, /data-file path value is not a string/u],
    [2, 'list', () => '', /path or field mapping is invalid/u],
    [3, 'list', () => Uint8Array.of(1), /field_ids vector has an invalid byte length/u],
    [3, 'list', () => integers(1, 1), /path or field mapping is invalid/u],
    [4, 'list', () => integers(0), /mapping vectors have different lengths/u],
    [4, 'list', () => integers(0, 0), /column mapping is invalid/u],
    [4, 'list', () => integers(0, -2), /column mapping is invalid/u],
    [5, 'list', () => -1, /major_version value is outside uint32/u],
    [7, 'list', () => 1, /file_size_bytes value is not uint64/u],
    [16, 'list', () => 'invalid', /overlay_meta value is not binary/u],
  ];
  for (const [target, kind, change, message] of cases) {
    const modified = override(reader, {
      streamPrimitiveColumn: async function* (column, type) {
        const values = [];
        for await (const value of reader.streamPrimitiveColumn(column, type)) values.push(value);
        yield* kind === 'scalar' && column === target ? change(values) : values;
      },
      streamPrimitiveColumnLevels: async function* (column, type) {
        for await (const page of reader.streamPrimitiveColumnLevels(column, type)) {
          let changed = false;
          yield kind !== 'list' || column !== target ? page : { ...page, items: page.items.map((item) => {
            if (changed || item.definitionLevel !== 0) return item;
            changed = true;
            return { ...item, value: change(item.value) };
          }) };
        }
      },
    });
    await assert.rejects(() => readLanceFragmentTreeLeaf(modified), { lanceCode: 'CORRUPT_FILE', message }, String(message));
  }
});

test('rejects inconsistent Lance 2.0 fragment-tree List columns', async () => {
  const reader = await LanceFileReader.open(await readFile(new URL('fragment-leaf-2.0.lance', fixtures)));
  for (const [column, message] of [
    [2, /List files row count does not match its leaf/u],
    [3, /SimpleStruct page count does not match/u],
  ]) {
    const modified = override(reader, {
      readColumn: async (index) => {
        const metadata = await reader.readColumn(index);
        return index === column ? { ...metadata, pages: [] } : metadata;
      },
    });
    await assert.rejects(() => readLanceFragmentTreeLeaf(modified), { lanceCode: 'CORRUPT_FILE', message });
  }

  const modified = override(reader, {
    streamPrimitiveColumn: async function* (column, type) {
      const values = [];
      for await (const value of reader.streamPrimitiveColumn(column, type)) values.push(value);
      yield* column === 4 ? values.slice(0, -1) : values;
    },
  });
  await assert.rejects(() => readLanceFragmentTreeLeaf(modified), {
    lanceCode: 'CORRUPT_FILE', message: /List field path has an invalid entry count/u,
  });
});
