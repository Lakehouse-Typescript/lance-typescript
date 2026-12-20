import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Field, Int32, LargeBinary, Schema, Struct, Table, Utf8, vectorFromArray } from 'apache-arrow';
import { createLanceDataset, LanceDataset } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

function override(object, properties) {
  const result = Object.create(object);
  for (const [name, value] of Object.entries(properties)) Object.defineProperty(result, name, { value });
  return result;
}

async function collect(dataset, field, leaf, fragment) {
  const result = [];
  for await (const value of dataset.scanStructParentValidityForFragment(field, leaf, fragment, {})) result.push(value);
  return result;
}

for (const minor of [2, 3]) {
  test(`validates Struct and Blob validity pages in Lance 2.${minor}`, async () => {
    const directory = await mkdtemp(join(tmpdir(), 'lance-struct-validity-'));
    try {
      const image = new Field('image', new Struct([
        new Field('data', new LargeBinary(), true), new Field('uri', new Utf8(), true),
      ]), true, new Map([['ARROW:extension:name', 'lance.blob.v2']]));
      const group = new Field('group', new Struct([new Field('number', new Int32(), true), image]), true);
      const values = [{ number: 1, image: { data: Uint8Array.of(1), uri: null } }, null,
        { number: null, image: null }];
      const storage = new NodeLanceStorage(join(directory, 'table'));
      await createLanceDataset(storage, new Table(new Schema([group]), {
        group: vectorFromArray(values, group.type),
      }), { fileVersion: { major: 2, minor } });
      const dataset = await LanceDataset.open(storage, { enableUnstableFileVersion23: minor === 3 });
      const [parent, number, blob, data] = dataset.schema;
      const fragment = dataset.manifest.fragments[0];
      assert.deepEqual(await collect(dataset, parent, number, fragment), [true, false, true]);
      assert.deepEqual(await collect(dataset, parent, data, fragment), [true, false, true]);
      assert.deepEqual(await collect(dataset, parent, number, { ...fragment, files: [] }), [false, false, false]);
      assert.deepEqual(await collect(dataset, parent, data, { ...fragment, files: [] }), [false, false, false]);

      const withReader = (change) => override(dataset, {
        openDataFileReader: async (...args) => change(await dataset.openDataFileReader(...args)),
      });
      const schemaWithout = (reader, id) => ({ ...reader.schema,
        fields: reader.schema.fields.filter((field) => field.id !== id) });
      const pageChange = (reader, method, change) => override(reader, {
        [method]: async function* (...args) {
          for await (const page of reader[method](...args)) {
            const changed = change(page);
            if (changed !== undefined) yield changed;
          }
        },
      });
      const cases = [
        [number, (reader) => override(reader, { numRows: 4n }), /row count does not match/u],
        [number, (reader) => override(reader, { schema: schemaWithout(reader, parent.id) }), /nullable Struct fields/u],
        [number, (reader) => override(reader, { schema: schemaWithout(reader, number.id) }), /nullable Struct fields/u],
        [number, (reader) => pageChange(reader, 'streamPrimitiveColumnLevels', (page) => ({ ...page,
          numRows: BigInt(Number.MAX_SAFE_INTEGER) + 1n })), /exceeds the supported row count/u, 'UNSUPPORTED_FEATURE'],
        [number, (reader) => pageChange(reader, 'streamPrimitiveColumnLevels', (page) => ({ ...page,
          sparseStructure: { outerDomainSize: 0, terminalDomainSize: 0, layers: [] } })), /child domains do not match/u],
        [number, (reader) => pageChange(reader, 'streamPrimitiveColumnLevels', () => undefined), /do not cover the fragment/u],
        [data, (reader) => override(reader, { numRows: 4n }), /row count does not match/u],
        [data, (reader) => override(reader, { schema: schemaWithout(reader, blob.id) }), /descriptor does not match/u],
        [data, (reader) => pageChange(reader, 'streamPackedStructColumnLevels', (page) => ({ ...page,
          items: page.items.slice(1) })), /page does not match its Struct path/u],
        [data, (reader) => pageChange(reader, 'streamPackedStructColumnLevels', (page) => ({ ...page,
          layers: [1, 3] })), /layers do not match their schema fields/u],
        [data, (reader) => pageChange(reader, 'streamPackedStructColumnLevels', (page) => ({ ...page,
          layers: [3, 1] })), /layers do not match their outer Struct field/u],
        [data, (reader) => pageChange(reader, 'streamPackedStructColumnLevels', () => undefined), /rows do not cover the fragment/u],
      ];
      for (const [leaf, change, message, lanceCode = 'CORRUPT_FILE'] of cases) {
        await assert.rejects(() => collect(withReader(change), parent, leaf, fragment), { lanceCode, message });
      }

      const file = fragment.files[0];
      for (const [id, column, leaf, message, lanceCode] of [
        [parent.id, -2, number, /invalid field-to-column mapping/u, 'CORRUPT_FILE'],
        [number.id, -1, number, /no physical primitive child column/u, 'UNSUPPORTED_FEATURE'],
        [blob.id, -1, data, /no physical descriptor column/u, 'CORRUPT_FILE'],
      ]) {
        const columns = file.columnIndices.map((value, index) => file.fieldIds[index] === id ? column : value);
        const changed = { ...fragment, files: [{ ...file, columnIndices: columns }] };
        await assert.rejects(() => collect(dataset, parent, leaf, changed), { lanceCode, message });
      }
    } finally {
      await rm(directory, { recursive: true, force: true });
    }
  });
}

test('checks alignment between Struct child and validity streams', async () => {
  const field = (id, parentId, name, kind, logicalType, nullable) => ({
    id, parentId, name, kind, logicalType, nullable, metadata: new Map(),
  });
  const parent = field(0, -1, 'group', 'parent', 'struct', true);
  const number = field(1, 0, 'number', 'leaf', 'int32', true);
  const tensor = field(2, 0, 'tensor', 'leaf', 'fixed_size_list:int32:2', false);
  function streams(children, validities) {
    const closed = [];
    async function* tracked(values, name) {
      try { yield* values; } finally { closed.push(name); }
    }
    const dataset = override(LanceDataset.prototype, {
      manifest: { fields: [parent, number, tensor], fragments: [] },
      validateStructFieldLayout: async () => {},
      scanFieldValues: (child) => tracked(children[child.id - 1], `child-${child.id}`),
      scanStructParentValidity: (_parent, child) => tracked(validities[child.id - 1], `validity-${child.id}`),
    });
    return { dataset, closed };
  }
  async function read(dataset) {
    const result = [];
    for await (const row of dataset.scanStructFieldValues(parent, {})) result.push(row);
    return result;
  }
  const valid = streams([[1, null], [[2, 3], null]], [[true, false], [true, false]]);
  assert.deepEqual(await read(valid.dataset), [{ number: 1, tensor: [2, 3] }, null]);
  for (const [children, validities, message] of [
    [[[], []], [[true], [true]], /more rows than its children/u],
    [[[1], []], [[true], [true]], /different row counts/u],
    [[[1], [[2, 3]]], [[], []], /fewer rows than its children/u],
    [[[1], [[2, 3]]], [[true], [false]], /different parent validity levels/u],
    [[[1], [null]], [[true], [true]], /Non-nullable FixedSizeList child/u],
  ]) {
    const { dataset, closed } = streams(children, validities);
    await assert.rejects(() => read(dataset), { lanceCode: 'CORRUPT_FILE', message });
    assert.deepEqual(closed.sort(), ['child-1', 'child-2', 'validity-1', 'validity-2']);
  }
  const interrupted = streams([[1, 2], [[2, 3], [4, 5]]], [[true, true], [true, true]]);
  for await (const _row of interrupted.dataset.scanStructFieldValues(parent, {})) break;
  assert.deepEqual(interrupted.closed.sort(), ['child-1', 'child-2', 'validity-1', 'validity-2']);
});
