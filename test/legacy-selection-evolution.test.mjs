import assert from 'node:assert/strict';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { LanceDataset } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

const fixtures = new URL('./fixtures/upstream-datasets/datasets/', import.meta.url);

function plain(value) {
  if (value === null || typeof value !== 'object') return value;
  if (typeof value.toJSON === 'function') return plain(value.toJSON());
  if (Array.isArray(value) || ArrayBuffer.isView(value) || typeof value[Symbol.iterator] === 'function') {
    return Array.from(value, plain);
  }
  return Object.fromEntries(Object.entries(value).map(([name, child]) => [name, plain(child)]));
}

async function open(name) {
  const storage = new NodeLanceStorage(fileURLToPath(new URL(`${name}/`, fixtures)));
  const counts = { opened: 0, closed: 0 };
  const tracked = {
    list: storage.list.bind(storage),
    async open(path) {
      const file = await storage.open(path);
      if (!path.startsWith('data/')) return file;
      counts.opened += 1;
      return {
        size: file.size,
        read: file.read.bind(file),
        async close() { counts.closed += 1; await file.close?.(); },
      };
    },
  };
  return { dataset: await LanceDataset.open(tracked), counts };
}

function view(dataset, fields, files, physicalRows = dataset.manifest.fragments[0].physicalRows) {
  const fragment = dataset.manifest.fragments[0];
  return LanceDataset.createWriterView(dataset, { ...dataset.manifest, fields,
    fragments: [{ ...fragment, files, physicalRows }] });
}

async function selected(dataset, fieldId, indices) {
  const result = await dataset.take(indices, [fieldId]);
  return Array.from(result.getChildAt(0), plain);
}

for (const name of ['v2.0-lists', 'v2.0-nullable-struct-schema', 'v2.0-struct-list', 'v2.0-fixed-lists']) {
  test(`selects ${name} through independently mapped columns`, async () => {
    const { dataset, counts } = await open(name);
    const fragment = dataset.manifest.fragments[0];
    const file = fragment.files[0];
    const split = file.fieldIds.map((id, index) => ({ ...file, fieldIds: [id], columnIndices: [file.columnIndices[index]] }));
    const splitView = view(dataset, dataset.schema, split);
    const indices = [fragment.physicalRows - 1n, 0n, 2n, 0n];
    for (const field of dataset.schema.filter((item) => item.parentId === -1)) {
      assert.deepEqual(await selected(splitView, field.id, indices), await selected(dataset, field.id, indices), field.name);
    }
    assert.ok(counts.opened > 0);
    assert.equal(counts.closed, counts.opened);
  });
}

test('fills missing legacy List children while preserving parent rows', async () => {
  const { dataset, counts } = await open('v2.0-lists');
  const file = dataset.manifest.fragments[0].files[0];
  const indices = [4n, 0n, 2n, 1n, 0n];
  for (const [root, missing, project] of [
    [5, [7], (rows) => rows.map((row) => row?.map((item) => item === null ? null : { ...item, number: null }) ?? null)],
    [5, [8], (rows) => rows.map((row) => row?.map((item) => item === null ? null : { ...item, label: null }) ?? null)],
    [2, [3], (rows) => rows.map((row) => row?.map(() => null) ?? null)],
    [2, [4], (rows) => rows.map((row) => row?.map((items) => items?.map(() => null) ?? null) ?? null)],
    [9, [10], (rows) => rows.map((row) => row === null ? null : { items: null })],
  ]) {
    const positions = file.fieldIds.flatMap((id, index) => missing.includes(id) ? [] : [index]);
    const changed = { ...file, fieldIds: positions.map((index) => file.fieldIds[index]),
      columnIndices: positions.map((index) => file.columnIndices[index]) };
    const expected = project(await selected(dataset, root, indices));
    assert.deepEqual(await selected(view(dataset, dataset.schema, [changed]), root, indices), expected);
  }
  assert.equal(counts.closed, counts.opened);
});

test('closes legacy data files when manifest paths or row counts disagree', async () => {
  const { dataset, counts } = await open('v2.0-lists');
  const fragment = dataset.manifest.fragments[0];
  for (const id of [0, 1, 2, 3, 4, 5, 6, 7, 8]) {
    const fields = dataset.schema.map((field) => field.id === id ? { ...field, nullable: !field.nullable } : field);
    const root = id <= 1 ? 0 : id <= 4 ? 2 : 5;
    await assert.rejects(() => selected(view(dataset, fields, fragment.files), root, [0n]), {
      lanceCode: 'CORRUPT_FILE', message: /schema/,
    });
    assert.equal(counts.closed, counts.opened, `field ${id}`);
  }
  await assert.rejects(() => selected(view(dataset, dataset.schema, fragment.files, fragment.physicalRows + 1n), 0, [0n]), {
    lanceCode: 'CORRUPT_FILE', message: /row count/,
  });
  assert.equal(counts.closed, counts.opened);
});
