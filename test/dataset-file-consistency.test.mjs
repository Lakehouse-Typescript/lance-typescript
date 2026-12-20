import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Field, FixedSizeList, Float32, Int32, List, Map_, Schema, Struct, Table, Utf8, vectorFromArray } from 'apache-arrow';
import { createLanceDataset, deleteLanceRows, LanceDataset } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';
import { writeLanceManifestFile } from '../dist/table/manifest-writer.js';
import { formatLanceManifestPath } from '../dist/table/version-path.js';

const fields = [
  new Field('id', new Int32(), false),
  new Field('group', new Struct([new Field('value', new Int32(), true)]), true),
  new Field('items', new List(new Field('item', new Int32(), true)), true),
  new Field('map', new Map_(new Field('entries', new Struct([
    new Field('key', new Utf8(), false), new Field('value', new Int32(), true),
  ]), false)), true),
  new Field('vector', new FixedSizeList(2, new Field('item', new Float32(), true)), true),
];
const values = [[1, 2], [{ value: 3 }, null], [[4, 5], []], [new Map([['a', 6]]), null], [[1, 2], null]];
const input = new Table(new Schema(fields), Object.fromEntries(fields.map((field, index) =>
  [field.name, vectorFromArray(values[index], field.type)])));

async function scan(dataset, id) {
  for await (const _batch of dataset.scanBatches([id])) { /* consume the scan */ }
}

test('checks data-file row counts and field schemas against the manifest', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-file-consistency-'));
  try {
    const storage = new NodeLanceStorage(directory);
    const base = await createLanceDataset(storage, input);
    const fragment = base.manifest.fragments[0];
    const changedRows = { ...base.manifest, version: 2n, fragments: [{ ...fragment, physicalRows: 3n }] };
    assert.equal(await storage.writeIfAbsent(formatLanceManifestPath(2n), writeLanceManifestFile(changedRows)), true);
    const wrongRows = await LanceDataset.open(storage, { version: 2n });
    for (const field of base.schema.filter((candidate) => candidate.parentId === -1)) {
      await assert.rejects(() => scan(wrongRows, field.id), { lanceCode: 'CORRUPT_FILE', message: /row count does not match/ }, field.name);
    }

    for (const [index, name] of ['id', 'value'].entries()) {
      const field = base.schema.find((candidate) => candidate.name === name && candidate.logicalType === 'int32');
      const version = BigInt(index + 3);
      const changed = { ...base.manifest, version, fields: base.schema.map((candidate) => candidate.id === field.id
        ? { ...candidate, logicalType: 'int64' } : candidate) };
      assert.equal(await storage.writeIfAbsent(formatLanceManifestPath(version), writeLanceManifestFile(changed)), true);
      const wrongType = await LanceDataset.open(storage, { version });
      await assert.rejects(async () => {
        for await (const _value of wrongType.scanPrimitiveColumn(field.id)) { /* consume the scan */ }
      }, { lanceCode: 'CORRUPT_FILE', message: /schema does not match/ }, name);
    }
  } finally { await rm(directory, { recursive: true, force: true }); }
});

test('resolves external data and deletion files through their declared base paths', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-external-files-'));
  try {
    const storage = new NodeLanceStorage(directory);
    await createLanceDataset(storage, input);
    const dataset = await deleteLanceRows(storage, [{ fragmentId: 0n, rowOffsets: [1] }]);
    const fragment = dataset.manifest.fragments[0];
    const file = fragment.files[0];
    const deletion = fragment.deletionFile;
    const makeView = (basePaths, dataBaseId, deletionBaseId) => LanceDataset.createWriterView(dataset, {
      ...dataset.manifest, basePaths,
      fragments: [{ ...fragment, files: [{ ...file, ...(dataBaseId === undefined ? {} : { baseId: dataBaseId }) }],
        deletionFile: { ...deletion, ...(deletionBaseId === undefined ? {} : { baseId: deletionBaseId }) } }],
    });
    const readIds = async (view) => {
      const ids = [];
      for await (const value of view.scanPrimitiveColumn(dataset.schema.find((field) => field.name === 'id').id)) ids.push(value);
      return ids;
    };
    const open = storage.open.bind(storage);
    for (const isDatasetRoot of [false, true]) {
      const base = { id: 7, path: 'external-base', isDatasetRoot };
      const calls = [];
      storage.openBasePath = async (path, relative) => {
        calls.push([path, relative]);
        return open(relative.startsWith('_deletions/') || isDatasetRoot ? relative : 'data/' + relative);
      };
      const view = makeView([base], 7, 7);
      assert.deepEqual(await readIds(view), [1]);
      assert.ok(calls.some(([path, relative]) => path === base.path &&
        relative === (isDatasetRoot ? 'data/' : '') + file.path));
      assert.ok(calls.some(([path, relative]) => path === base.path && relative.startsWith('_deletions/')));
      storage.openBasePath = undefined;
      await assert.rejects(() => readIds(view), { lanceCode: 'UNSUPPORTED_FEATURE' });
      await assert.rejects(() => view.getFragmentDeletionVector(fragment.id), { lanceCode: 'UNSUPPORTED_FEATURE' });
    }
    await assert.rejects(() => readIds(makeView([], 99)), { lanceCode: 'CORRUPT_FILE', message: /missing base path/u });
    await assert.rejects(() => makeView([], undefined, 99).getFragmentDeletionVector(fragment.id),
      { lanceCode: 'CORRUPT_FILE', message: /missing base path/u });
  } finally { await rm(directory, { recursive: true, force: true }); }
});
