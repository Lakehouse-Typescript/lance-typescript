import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Field, FixedSizeList, Int32, List, Map_, Schema, Struct, Table, Utf8, vectorFromArray } from 'apache-arrow';
import { createLanceDataset, LanceDataset } from '../dist/index.js';
import { LanceError } from '../dist/errors.js';
import { NodeLanceStorage } from '../dist/node.js';

const field = (name, type, nullable = true) => new Field(name, type, nullable);
const tensor = new FixedSizeList(2, field('item', new Int32(), false));
function schemaFor(minor) {
  const entries = new Map_(field('entries', new Struct([
    field('key', new Utf8(), false),
    field('value', new Struct([field('tensor', minor === 3 ? tensor : new Int32()), field('items', new List(field('item', new Int32())))])),
  ]), false));
  return new Schema([field('id', new Int32(), false),
    field('profile', new Struct([field('entries', entries), field('label', new Utf8(), false)]))]);
}
const rows = [
  { id: 0, profile: { label: 'a', entries: new Map([['a', { tensor: [1, 2], items: [1, null] }], ['b', null]]) } },
  { id: 1, profile: null },
  { id: 2, profile: { label: 'c', entries: new Map([['c', { tensor: null, items: [] }]]) } },
];

function plain(value) {
  if (value === null || typeof value !== 'object') return value;
  if (typeof value.toJSON === 'function') return plain(value.toJSON());
  if (Array.isArray(value) || ArrayBuffer.isView(value) || typeof value[Symbol.iterator] === 'function') {
    return Array.from(value, plain);
  }
  return Object.fromEntries(Object.entries(value).map(([key, item]) => [key, plain(item)]));
}

async function scan(dataset, fields) {
  const rows = [];
  for await (const batch of dataset.scanBatches(fields, { batchSize: 2 })) rows.push(...Array.from(batch, plain));
  return rows;
}

for (const minor of [2, 3]) test(`keeps scans and selections consistent for altered Lance 2.${minor} mappings`, async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-manifest-view-'));
  try {
    const schema = schemaFor(minor);
    const values = minor === 3 ? rows : rows.map((row) => row.profile === null ? row : ({ ...row,
      profile: { ...row.profile, entries: new Map([...row.profile.entries].map(([key, value]) =>
        [key, value === null ? null : { ...value, tensor: value.tensor?.[0] ?? null }])) },
    }));
    const input = new Table(schema, Object.fromEntries(schema.fields.map((item) =>
      [item.name, vectorFromArray(values.map((row) => row[item.name]), item.type)])));
    const dataset = await createLanceDataset(new NodeLanceStorage(directory), input, { fileVersion: { major: 2, minor } });
    const manifest = dataset.manifest;
    const fragment = manifest.fragments[0];
    const file = fragment.files[0];
    const withFile = (patch) => ({ ...manifest, fragments: [{ ...fragment, files: [{ ...file, ...patch }] }] });
    const changes = [];
    for (const key of ['fileMajorVersion', 'fileMinorVersion']) {
      for (const value of [0, 1, 2, 3, 4, 255]) {
        if (value !== file[key]) changes.push([`${key}=${value}`, withFile({ [key]: value })]);
      }
    }
    for (let index = 0; index < file.fieldIds.length; index += 1) {
      for (const value of [-1, 0, 999]) {
        const columnIndices = [...file.columnIndices];
        if (columnIndices[index] !== value) {
          columnIndices[index] = value;
          changes.push([`column ${index}=${value}`, withFile({ columnIndices })]);
        }
      }
      changes.push([`missing mapping ${index}`, withFile({
        fieldIds: file.fieldIds.filter((_, position) => position !== index),
        columnIndices: file.columnIndices.filter((_, position) => position !== index),
      })]);
    }
    for (const physicalRows of [0n, 1n, 2n, 4n, 20n]) {
      changes.push([`rows=${physicalRows}`, { ...manifest, fragments: [{ ...fragment, physicalRows }] }]);
    }
    for (const item of manifest.fields) {
      for (const patch of [{ nullable: !item.nullable }, { logicalType: 'int32' },
        { logicalType: 'string' }, { name: 'renamed' }]) {
        if (Object.entries(patch).every(([key, value]) => item[key] === value)) continue;
        changes.push([`field ${item.id} ${JSON.stringify(patch)}`, { ...manifest,
          fields: manifest.fields.map((field) => field.id === item.id ? { ...field, ...patch } : field) }]);
      }
    }
    let accepted = 0;
    let rejected = 0;
    const projections = [[0, 1], ...manifest.fields.filter((field) => {
      let parent = manifest.fields.find((candidate) => candidate.id === field.parentId);
      while (parent !== undefined) {
        if (parent.kind !== 'parent' || parent.logicalType !== 'struct') return false;
        parent = manifest.fields.find((candidate) => candidate.id === parent.parentId);
      }
      return true;
    }).map((field) => [field.id])];
    for (const [name, changed] of changes) {
      const view = LanceDataset.createWriterView(dataset, changed);
      for (const fields of projections) {
        const context = `${name}, fields ${fields}`;
        let scanned;
        let selected;
        let scanError;
        let takeError;
        try { scanned = await scan(view, fields); } catch (error) { scanError = error; }
        try { selected = Array.from(await view.take([2, 0, 1, 0], fields), plain); } catch (error) { takeError = error; }
        for (const error of [scanError, takeError].filter(Boolean)) {
          assert.ok(error instanceof LanceError, `${context}: ${error.name} ${error.message}`);
        }
        assert.equal(Boolean(scanError), Boolean(takeError),
          `${context}: scan ${scanError?.message ?? 'succeeded'}, take ${takeError?.message ?? 'succeeded'}`);
        if (scanError) rejected += 1;
        else {
          accepted += 1;
          assert.deepEqual(selected, [2, 0, 1, 0].map((index) => scanned[index]), context);
        }
      }
    }
    assert.ok(accepted > 0 && rejected > 0);
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});
