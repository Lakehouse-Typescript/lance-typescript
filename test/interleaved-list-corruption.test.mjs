import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Field, Int32, List, Schema, Struct, Table, vectorFromArray } from 'apache-arrow';
import { createLanceDataset, LanceDataset } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

function override(object, properties) {
  const result = Object.create(object);
  for (const [name, value] of Object.entries(properties)) Object.defineProperty(result, name, { value });
  return result;
}

async function collect(dataset) {
  const rows = [];
  for await (const row of dataset.scanListColumn(0)) rows.push(row);
  return rows;
}

function changePage(dataset, change, requiredField) {
  const changeFields = (fields) => fields.map((field) => field.id === requiredField ? { ...field, nullable: false } : field);
  return override(dataset, {
    manifest: { ...dataset.manifest, fields: changeFields(dataset.schema) },
    openDataFileReader: async (...args) => {
      const reader = await dataset.openDataFileReader(...args);
      return override(reader, {
        schema: { ...reader.schema, fields: changeFields(reader.schema.fields) },
        streamPrimitiveColumnLevels: async function* (...parameters) {
          let first = true;
          for await (const page of reader.streamPrimitiveColumnLevels(...parameters)) {
            yield first ? change(page) : page;
            first = false;
          }
        },
      });
    },
  });
}

const replaceLayer = (index, patch) => (page) => ({ ...page, sparseStructure: { ...page.sparseStructure,
  layers: page.sparseStructure.layers.map((layer, position) => position === index ? { ...layer, ...patch } : layer),
} });
const replaceItems = (...items) => (page) => ({ ...page, items });
const item = (repetitionLevel, definitionLevel, value) => ({ repetitionLevel, definitionLevel, value });

for (const minor of [2, 3]) {
  test(`validates interleaved List pages in Lance 2.${minor}`, async () => {
    const directory = await mkdtemp(join(tmpdir(), 'lance-interleaved-pages-'));
    try {
      const type = new List(new Field('item', new Struct([
        new Field('items', new List(new Field('item', new Int32(), true)), true),
      ]), true));
      const values = [[{ items: [1, null, 2] }, null, { items: [] }], null, [{ items: null }]];
      const storage = new NodeLanceStorage(join(directory, 'table'));
      await createLanceDataset(storage, new Table(new Schema([new Field('root', type, true)]), {
        root: vectorFromArray(values, type),
      }), { fileVersion: { major: 2, minor } });
      const dataset = await LanceDataset.open(storage, { enableUnstableFileVersion23: minor === 3 });
      assert.deepEqual(await collect(dataset), values);

      const cases = minor === 2 ? [
        [(page) => ({ ...page, layers: [] }), /does not match its schema path/u],
        [(page) => ({ ...page, numRows: BigInt(Number.MAX_SAFE_INTEGER) + 1n }), /does not match its schema path/u],
        [(page) => ({ ...page, layers: [2, ...page.layers.slice(1)] }), /leaf nullability/u],
        [(page) => ({ ...page, layers: [...page.layers.slice(0, 2), 2, page.layers[3]] }), /Struct nullability/u],
        [(page) => ({ ...page, layers: [...page.layers.slice(0, 3), 1] }), /List nullability/u],
        [replaceItems(item(-1, 0, 1)), /invalid repetition or definition/u],
        [replaceItems(item(2, -1, 1)), /invalid repetition or definition/u],
        [replaceItems(item(0, 0, 1)), /continuation has no top-level row/u],
        [replaceItems(item(2, 0, {})), /value at an invalid definition level/u],
        [replaceItems(item(2, 0)), /does not identify a value or marker/u],
        [replaceItems(item(2, 4), item(0, 0, 1)), /no active parent value/u],
        [replaceItems(item(2, 0, 1), item(0, 4)), /marker does not begin a container/u],
        [(page) => ({ ...page, numRows: 2n }), /rows do not match the page row count/u],
        [replaceItems(item(2, 1, null)), /non-nullable field/u, 4],
        [replaceItems(item(2, 2)), /non-nullable List/u, 3],
        [replaceItems(item(2, 4)), /non-nullable Struct/u, 1],
      ] : [
        [(page) => ({ ...page, sparseStructure: { ...page.sparseStructure, outerDomainSize: 0 } }), /domains do not match/u],
        [(page) => ({ ...page, items: page.items.slice(1) }), /domains do not match/u],
        [replaceLayer(0, { kind: 'validity' }), /List structure does not match/u],
        [replaceLayer(0, { offsets: [1, 3] }), /List structure does not match/u],
        [replaceLayer(1, { kind: 'list' }), /Struct validity does not match/u],
        [replaceLayer(1, { valid: [] }), /Struct validity does not match/u],
        [replaceLayer(2, { offsets: [0, 2, 1, 3] }), /List child range is invalid/u],
        [replaceLayer(3, { kind: 'list' }), /primitive validity does not match/u],
        [(page) => ({ ...page, items: [{}, ...page.items.slice(1)] }), /no value at a materialized position/u],
        [(page) => ({ ...page, items: [{ value: null }, ...page.items.slice(1)] }), /null value for a non-nullable field/u],
        [replaceLayer(0, { valid: [false] }), /List contains nulls/u, 0],
        [replaceLayer(1, { valid: [true, false, true] }), /Struct contains nulls/u, 1],
        [replaceLayer(2, { valid: [false, true, true] }), /List contains nulls/u, 3],
        [replaceLayer(3, { valid: [true, false, true] }), /primitive validity does not match/u, 4],
      ];
      for (const [change, message, requiredField] of cases) {
        await assert.rejects(() => collect(changePage(dataset, change, requiredField)),
          { lanceCode: 'CORRUPT_FILE', message }, String(message));
      }
    } finally {
      await rm(directory, { recursive: true, force: true });
    }
  });
}
