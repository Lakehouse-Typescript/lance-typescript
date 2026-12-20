import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Float64, Int32, tableFromArrays, vectorFromArray } from 'apache-arrow';
import {
  createLanceBitmapIndex, createLanceBloomFilterIndex, createLanceBTreeIndex,
  createLanceDataset, createLanceZoneMapIndex, LanceDataset,
} from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';
import { LanceFileReader } from '../dist/file/reader.js';
import { writePrimitiveLanceFile } from '../dist/file/primitive-writer.js';
import { asRandomAccessFile } from '../dist/io/random-access-file.js';
import { readLanceBitmapCandidateIntervals } from '../dist/table/bitmap-query.js';
import { readLanceBloomFilterCandidateIntervals } from '../dist/table/bloomfilter-query.js';
import { readLanceBTreeCandidateIntervals } from '../dist/table/btree-query.js';
import { readLanceZoneMapCandidateIntervals } from '../dist/table/zone-map-query.js';

async function rewriteIndexFile(storage, metadata, filename, change) {
  const uuid = Buffer.from(metadata.uuid).toString('hex').replace(/^(........)(....)(....)(....)(............)$/u, '$1-$2-$3-$4-$5');
  const file = await storage.open(`_indices/${uuid}/${filename}`);
  try {
    const reader = await LanceFileReader.open(file);
    const schema = { ...reader.schema, fields: reader.schema.fields.map((field) => ({ ...field })),
      metadata: new Map(reader.schema.metadata) };
    const columns = [];
    for (const [index, field] of schema.fields.entries()) {
      const values = [];
      for await (const value of reader.streamPrimitiveColumn(index, field.logicalType)) values.push(value);
      columns.push({ fieldId: field.id, values });
    }
    change(schema, columns);
    return writePrimitiveLanceFile({ schema, columns });
  } finally {
    await file.close();
  }
}

test('falls back to a table scan when scalar index files are inconsistent', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-index-fallback-'));
  try {
    const storage = new NodeLanceStorage(directory);
    await createLanceDataset(storage, tableFromArrays({
      value: vectorFromArray([1, 2, null, 4], new Int32()),
      id: vectorFromArray([11, 12, 13, 14], new Int32()),
    }));
    const set = (name, values) => (schema, columns) => {
      const index = schema.fields.findIndex((field) => field.name === name);
      assert.notEqual(index, -1);
      columns[index].values = values;
    };
    const metadataValue = (key, value) => (schema) => schema.metadata.set(key, new TextEncoder().encode(value));
    const rename = (name) => (schema) => { schema.fields[0].name = name; };
    const cases = [
      [createLanceBTreeIndex, {}, readLanceBTreeCandidateIntervals, [
        ['page_data.lance', metadataValue('batch_size', '0')],
        ['page_data.lance', set('ids', [99n, 1n, 2n, 3n])],
        ['page_lookup.lance', set('page_idx', [99])],
        ['page_lookup.lance', set('null_count', [99])],
      ]],
      [createLanceBitmapIndex, {}, readLanceBitmapCandidateIntervals, [
        ['bitmap_page_lookup.lance', rename('wrong')],
        ['bitmap_page_lookup.lance', set('bitmaps', Array(4).fill(Uint8Array.of(1, 2)))],
      ]],
      [createLanceBloomFilterIndex, { numberOfItems: 4, probability: 0.01 }, readLanceBloomFilterCandidateIntervals, [
        ['bloomfilter.lance', set('fragment_id', [99n])],
        ['bloomfilter.lance', set('zone_length', [99n])],
      ]],
      [createLanceZoneMapIndex, { rowsPerZone: 2 }, readLanceZoneMapCandidateIntervals, [
        ['zonemap.lance', metadataValue('null_bitmap', '0')],
        ['zonemap.lance', metadataValue('null_bitmap', '999')],
        ['zonemap.lance', set('zone_length', [0n, 2n])],
      ]],
    ];
    for (const [createIndex, options, readCandidates, replacements] of cases) {
      const indexed = await createIndex(storage, 0, options);
      const index = indexed.indices.at(-1);
      const predicate = { fieldId: 0, operator: createIndex === createLanceZoneMapIndex ? 'isNull' : 'eq', value: 2 };
      const view = LanceDataset.createWriterView(indexed, indexed.manifest);
      view.indices = [index];
      assert.equal((await readCandidates(view, predicate, 'int32')).has(0n), true);
      for (const [filename, change] of replacements) {
        const bytes = await rewriteIndexFile(storage, index, filename, change);
        view.storage = {
          async open(path) {
            if (path.startsWith('_indices/') && path.endsWith(`/${filename}`)) return asRandomAccessFile(bytes);
            return storage.open(path);
          },
        };
        assert.equal((await readCandidates(view, predicate, 'int32')).size, 0, filename);
        const ids = [];
        for await (const batch of view.scanBatches([1], { predicate })) ids.push(...batch.getChildAt(0));
        assert.deepEqual(ids, [createIndex === createLanceZoneMapIndex ? 13 : 12], filename);
      }
    }
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});

test('keeps uncovered and legacy NaN zones in candidate scans', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-zone-candidates-'));
  try {
    const storage = new NodeLanceStorage(directory);
    await createLanceDataset(storage, tableFromArrays({
      value: vectorFromArray([0, 1, 2, 3, 4, 5], new Float64()),
    }));
    const indexed = await createLanceZoneMapIndex(storage, 0, { rowsPerZone: 2, storeNullBitmap: false });
    const index = indexed.indices.at(-1);
    const set = (schema, columns, name, values) => {
      const position = schema.fields.findIndex((field) => field.name === name);
      assert.notEqual(position, -1);
      columns[position].values = values;
    };
    const cases = [
      { version: 0, predicate: 3, intervals: [{ start: 0n, end: 4n }],
        change(schema, columns) {
          set(schema, columns, 'max', [NaN, 3, 5]);
          const position = schema.fields.findIndex((field) => field.name === 'negative_nan_count');
          schema.fields.splice(position, 1);
          columns.splice(position, 1);
        } },
      { version: 1, predicate: 3, intervals: undefined,
        change(schema, columns) { set(schema, columns, 'max', [NaN, 3, 5]); } },
      { version: 1, predicate: 2, intervals: [{ start: 2n, end: 4n }],
        change(schema, columns) {
          set(schema, columns, 'zone_start', [0n, 3n, 4n]);
          set(schema, columns, 'zone_length', [2n, 1n, 2n]);
        } },
      { version: 1, predicate: 3, intervals: undefined,
        change(schema, columns) { set(schema, columns, 'zone_start', [0n, 1n, 4n]); } },
    ];
    for (const { version, predicate, intervals, change } of cases) {
      const bytes = await rewriteIndexFile(storage, index, 'zonemap.lance', change);
      const view = LanceDataset.createWriterView(indexed, indexed.manifest);
      view.indices = [{ ...index, indexVersion: version }];
      view.storage = { async open(path) {
        return path.endsWith('/zonemap.lance') ? asRandomAccessFile(bytes) : storage.open(path);
      } };
      const filter = { fieldId: 0, operator: 'eq', value: predicate };
      assert.deepEqual((await readLanceZoneMapCandidateIntervals(view, filter, 'double')).get(0n), intervals);
      const values = [];
      for await (const batch of view.scanBatches([0], { predicate: filter })) values.push(...batch.getChildAt(0));
      assert.deepEqual(values, [predicate]);
    }
  } finally { await rm(directory, { recursive: true, force: true }); }
});
