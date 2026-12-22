import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { tableFromIPC } from 'apache-arrow';
import { LanceDataset } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

const fixtures = new URL('./fixtures/upstream-datasets/datasets/', import.meta.url);
const storage = (name) => new NodeLanceStorage(fileURLToPath(new URL(`${name}/`, fixtures)));

function plain(value) {
  if (value === null || typeof value !== 'object') return value;
  if (typeof value.toJSON === 'function') return plain(value.toJSON());
  if (Array.isArray(value) || ArrayBuffer.isView(value) || typeof value[Symbol.iterator] === 'function') {
    return Array.from(value, plain);
  }
  return Object.fromEntries(Object.entries(value).map(([key, item]) => [key, plain(item)]));
}

async function scan(dataset, id) {
  const values = [];
  for await (const batch of dataset.scanBatches([id], { batchSize: 2 })) {
    values.push(...Array.from(batch.getChildAt(0), plain));
  }
  return values;
}

test('streams a Lance 2.0 Struct with a List through its marker column', async () => {
  const reference = tableFromIPC(await readFile(new URL('v2.0-lists.arrow', fixtures)));
  const dataset = await LanceDataset.open(storage('v2.0-lists'));
  const group = dataset.schema.find((field) => field.name === 'group' && field.parentId === -1);
  const expected = Array.from(reference.getChild('group'), plain);
  assert.deepEqual(await scan(dataset, group.id), expected);

  const fragment = dataset.manifest.fragments[0];
  const file = fragment.files[0];
  const withManifest = (manifest) => LanceDataset.createWriterView(dataset, manifest);
  const withFile = (changed) => ({ ...dataset.manifest, fragments: [{ ...fragment, files: [changed] }] });
  const columns = file.columnIndices.map((index, position) => file.fieldIds[position] === group.id ? -1 : index);
  await assert.rejects(() => scan(withManifest(withFile({ ...file, columnIndices: columns })), group.id),
    { lanceCode: 'CORRUPT_FILE' });
  const fields = dataset.schema.map((field) => field.id === group.id ? { ...field, nullable: true } : field);
  await assert.rejects(() => scan(withManifest({ ...dataset.manifest, fields }), group.id),
    { lanceCode: 'CORRUPT_FILE', message: /schema/ });
  await assert.rejects(() => scan(withManifest({ ...dataset.manifest,
    fragments: [{ ...fragment, physicalRows: fragment.physicalRows + 1n }] }), group.id), { lanceCode: 'CORRUPT_FILE' });
});

test('checks the stored schema of a Lance 2.0 packed Struct', async () => {
  const dataset = await LanceDataset.open(storage('v2.0-packed'));
  const fields = dataset.schema.map((field) => field.id === 1 ? { ...field, logicalType: 'uint32' } : field);
  await assert.rejects(() => scan(LanceDataset.createWriterView(dataset, { ...dataset.manifest, fields }), 0),
    { lanceCode: 'CORRUPT_FILE', message: /schema/ });
  const nullable = dataset.schema.map((field) => field.id === 1 ? { ...field, nullable: true } : field);
  await assert.rejects(() => scan(LanceDataset.createWriterView(dataset, { ...dataset.manifest, fields: nullable }), 0),
    { lanceCode: 'CORRUPT_FILE', message: /schema/ });
});

test('projects all-valid Lance 2.0 Structs with nullable schemas and empty Lists', async () => {
  const name = 'v2.0-nullable-struct-schema';
  const reference = tableFromIPC(await readFile(new URL(`${name}.arrow`, fixtures)));
  const dataset = await LanceDataset.open(storage(name));
  const indices = [3, 0, 2, 1, 0];
  for (const field of dataset.schema) {
    const path = [field];
    let parent = field;
    while (parent.parentId !== -1) {
      parent = dataset.schema.find((candidate) => candidate.id === parent.parentId);
      path.unshift(parent);
    }
    if (path.slice(0, -1).some((ancestor) => ancestor.kind !== 'parent')) continue;
    const expected = Array.from(reference.getChild(path[0].name), plain).map((root) =>
      path.slice(1).reduce((value, part) => value?.[part.name] ?? null, root));
    assert.deepEqual(await scan(dataset, field.id), expected, path.map((part) => part.name).join('/'));
    const selected = await dataset.take(indices, [field.id]);
    assert.deepEqual(Array.from(selected.getChildAt(0), plain), indices.map((index) => expected[index]));
  }
});

test('selects nullable-schema Lance 2.0 Structs and Lists by page', async () => {
  const name = 'v2.0-nullable-struct-schema';
  const reference = tableFromIPC(await readFile(new URL(`${name}.arrow`, fixtures)));
  const dataset = await LanceDataset.open(storage(name));
  const fragment = dataset.manifest.fragments[0];
  const file = fragment.files[0];
  const split = [true, false].map((markers) => {
    const positions = file.fieldIds.flatMap((id, index) =>
      (dataset.schema.find((field) => field.id === id)?.kind === 'parent') === markers ? [index] : []);
    return { ...file, fieldIds: positions.map((index) => file.fieldIds[index]),
      columnIndices: positions.map((index) => file.columnIndices[index]) };
  });
  const view = LanceDataset.createWriterView(dataset, { ...dataset.manifest,
    fragments: [{ ...fragment, files: split }] });
  const indices = [3, 0, 2, 1, 0];
  for (const source of [dataset, view]) {
    const scanFieldValues = source.scanFieldValues;
    source.scanFieldValues = () => { throw new Error('Selection should read physical pages'); };
    try {
      for (const path of [['group'], ['group', 'detail'], ['group', 'items'], ['entries']]) {
        const field = source.schema.find((candidate) => candidate.name === path.at(-1) &&
          (path.length === 1 ? candidate.parentId === -1 : candidate.parentId === 0));
        const expected = Array.from(reference.getChild(path[0]), plain).map((root) =>
          path.slice(1).reduce((value, part) => value?.[part] ?? null, root));
        const selected = await source.take(indices, [field.id]);
        assert.deepEqual(Array.from(selected.getChildAt(0), plain), indices.map((index) => expected[index]));
      }
    } finally {
      source.scanFieldValues = scanFieldValues;
    }
  }

  const wrongColumn = file.columnIndices[file.fieldIds.indexOf(2)];
  const damaged = { ...file, columnIndices: file.columnIndices.map((column, index) =>
    file.fieldIds[index] === 0 ? wrongColumn : column) };
  const invalid = LanceDataset.createWriterView(dataset, { ...dataset.manifest,
    fragments: [{ ...fragment, files: [damaged] }] });
  await assert.rejects(() => invalid.take([0], [0]), { lanceCode: 'CORRUPT_FILE', message: /SimpleStruct/ });
});

for (const name of ['v2.0-packed', 'v2.1-packed', 'v2.2-packed', 'v2.2-masked-struct']) {
  test(`projects each Struct field from ${name}`, async () => {
    const reference = tableFromIPC(await readFile(new URL(`${name}.arrow`, fixtures)));
    const dataset = await LanceDataset.open(storage(name));
    const indices = [reference.numRows - 1, 0, 1, 0];
    for (const field of dataset.schema) {
      const path = [field];
      let parent = field;
      while (parent.parentId !== -1) {
        parent = dataset.schema.find((candidate) => candidate.id === parent.parentId);
        path.unshift(parent);
      }
      if (path.slice(0, -1).some((ancestor) => ancestor.kind !== 'parent')) continue;
      const expected = Array.from(reference.getChild(path[0].name), plain).map((root) =>
        path.slice(1).reduce((value, part) => value?.[part.name] ?? null, root));
      assert.deepEqual(await scan(dataset, field.id), expected, path.map((part) => part.name).join('/'));
      const selected = await dataset.take(indices, [field.id]);
      assert.deepEqual(Array.from(selected.getChildAt(0), plain), indices.map((index) => expected[index]));
    }
  });
}

for (const name of ['v2.1-null-struct', 'v2.2-null-struct']) {
  test(`projects Null leaves under nullable Structs from ${name}`, async () => {
    const dataset = await LanceDataset.open(storage(name));
    const expected = [{ nothing: null, number: 1 }, null, { nothing: null, number: null }, { nothing: null, number: 2 }];
    const root = dataset.schema.find((field) => field.parentId === -1);
    const nothing = dataset.schema.find((field) => field.name === 'nothing');
    const number = dataset.schema.find((field) => field.name === 'number');
    for (const [field, values] of [[root, expected], [nothing, [null, null, null, null]],
      [number, [1, null, null, 2]]]) {
      assert.deepEqual(await scan(dataset, field.id), values);
      const selected = await dataset.take([3, 1, 0, 2, 0], [field.id]);
      assert.deepEqual(Array.from(selected.getChildAt(0), plain), [3, 1, 0, 2, 0].map((index) => values[index]));
    }
  });
}

for (const [fixture, rootId, structId, addedId] of [
  ['v2.0-lists', 5, 6, 12], ['v0.2-fixed-lists', 2, 3, 6],
]) {
  test(`fills a missing nullable Struct child in ${fixture}`, async () => {
    const dataset = await LanceDataset.open(storage(fixture));
    const fields = [...dataset.schema, { id: addedId, parentId: structId, name: 'added', kind: 'leaf',
      logicalType: 'int32', nullable: true, metadata: new Map() }];
    const view = LanceDataset.createWriterView(dataset, { ...dataset.manifest, fields });
    const original = await scan(dataset, rootId);
    const expected = original.map((row) => row === null ? null : row.map((item) =>
      item === null ? null : { ...item, added: null }));
    assert.deepEqual(await scan(view, rootId), expected);
    const indices = [expected.length - 1, 0, 1, 0];
    const selected = await view.take(indices.map(BigInt), [rootId]);
    assert.deepEqual(Array.from(selected.getChildAt(0), plain), indices.map((index) => expected[index]));
  });
}

test('fills a missing nested List in selected Lance 2.0 rows', async () => {
  const dataset = await LanceDataset.open(storage('v2.0-lists'));
  const fragment = dataset.manifest.fragments[0];
  const fields = dataset.schema.map((field) => field.id === 3 ? { ...field, id: 12 }
    : field.parentId === 3 ? { ...field, parentId: 12 } : field);
  const files = fragment.files.map((file) => {
    const positions = file.fieldIds.flatMap((id, index) => id === 3 || id === 4 ? [] : [index]);
    return { ...file, fieldIds: positions.map((index) => file.fieldIds[index]),
      columnIndices: positions.map((index) => file.columnIndices[index]) };
  });
  const view = LanceDataset.createWriterView(dataset, { ...dataset.manifest, fields,
    fragments: [{ ...fragment, files }] });
  const original = await scan(dataset, 2);
  const expected = original.map((row) => row === null ? null : row.map(() => null));
  const indices = [expected.length - 1, 0, 1, 0];
  const selected = await view.take(indices, [2]);
  assert.deepEqual(Array.from(selected.getChildAt(0), plain), indices.map((index) => expected[index]));
});

test('fills missing children under Lance 2.0 SimpleStruct markers', async () => {
  const dataset = await LanceDataset.open(storage('v2.0-nullable-struct-schema'));
  const field = (id, parentId, name, kind, logicalType, nullable = true) =>
    ({ id, parentId, name, kind, logicalType, nullable, metadata: new Map() });
  const fields = [...dataset.schema,
    field(12, 1, 'score', 'leaf', 'int32'),
    field(13, 1, 'tags', 'repeated', 'list'), field(14, 13, 'item', 'leaf', 'string'),
    field(15, 1, 'extra', 'parent', 'struct'), field(16, 15, 'number', 'leaf', 'int32')];
  const view = LanceDataset.createWriterView(dataset, { ...dataset.manifest, fields });
  const original = await scan(dataset, 0);
  const expected = original.map((row) => ({ ...row,
    detail: { ...row.detail, score: null, tags: null, extra: null } }));
  assert.deepEqual(await scan(view, 0), expected);
  const indices = [3, 0, 2, 1, 0];
  const scanFieldValues = view.scanFieldValues;
  view.scanFieldValues = () => { throw new Error('Selection should read physical pages'); };
  try {
    const selected = await view.take(indices, [0]);
    assert.deepEqual(Array.from(selected.getChildAt(0), plain), indices.map((index) => expected[index]));
  } finally { view.scanFieldValues = scanFieldValues; }
});
