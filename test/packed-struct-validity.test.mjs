import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Field, Int32, Schema, Struct, Table, vectorFromArray } from 'apache-arrow';
import { createLanceDataset } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

function override(object, properties) {
  const result = Object.create(object);
  for (const [name, value] of Object.entries(properties)) Object.defineProperty(result, name, { value });
  return result;
}

async function validity(dataset, field, leaf, fragment) {
  const values = [];
  for await (const value of dataset.scanStructParentValidityForFragment(field, leaf, fragment, {})) values.push(value);
  return values;
}

for (const minor of [2, 3]) {
  test(`validates nested packed Struct validity in Lance 2.${minor}`, async () => {
    const directory = await mkdtemp(join(tmpdir(), 'lance-packed-validity-'));
    try {
      const detail = new Struct([new Field('number', new Int32(), false)]);
      const inner = new Struct([new Field('detail', detail, false)]);
      const root = new Field('packed', new Struct([new Field('inner', inner, false)]), true,
        new Map([['lance-encoding:packed', 'true']]));
      const values = [{ inner: { detail: { number: 1 } } }, null, { inner: { detail: { number: 2 } } }];
      const dataset = await createLanceDataset(new NodeLanceStorage(directory),
        new Table(new Schema([root]), { packed: vectorFromArray(values, root.type) }),
        { fileVersion: { major: 2, minor } });
      const [, , field, leaf] = dataset.schema;
      const fragment = dataset.manifest.fragments[0];
      assert.deepEqual(await validity(dataset, field, leaf, fragment), [true, false, true]);

      const withReader = (change) => override(dataset, {
        openDataFileReader: async (...args) => change(await dataset.openDataFileReader(...args)),
      });
      const withRow = (row) => (reader) => override(reader, {
        streamPackedStructColumn: async function* () { yield row; },
      });
      for (const [view, message] of [
        [withReader((reader) => override(reader, { numRows: 4n })), /row count does not match/u],
        [withReader((reader) => override(reader, { schema: { ...reader.schema,
          fields: reader.schema.fields.filter((entry) => entry.id !== leaf.id) } })), /schema or field mapping/u],
        [withReader(withRow({ inner: 42 })), /non-Struct value/u],
        [withReader(withRow({ inner: {} })), /no value for field detail/u],
        [withReader(withRow(values[0])), /rows do not cover the fragment/u],
      ]) {
        await assert.rejects(() => validity(view, field, leaf, fragment), { lanceCode: 'CORRUPT_FILE', message });
      }
      const file = fragment.files[0];
      const unmapped = { ...fragment, files: [{ ...file, columnIndices: [-1] }] };
      await assert.rejects(() => validity(dataset, field, leaf, unmapped), {
        lanceCode: 'CORRUPT_FILE', message: /no encoded root column/u,
      });
    } finally {
      await rm(directory, { recursive: true, force: true });
    }
  });
}
