import assert from 'node:assert/strict';
import { mkdtemp, readdir, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Field, Int32, LargeBinary, List, Map_, Schema, Struct, Table, Uint64, Utf8, vectorFromArray } from 'apache-arrow';
import { appendLanceDataset, compactLanceDataset, createLanceDataset, LanceDataset, projectLanceSchema } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

const field = (name, type, nullable = true, metadata) => new Field(name, type, nullable, metadata);
const struct = (...fields) => new Struct(fields);

function plain(value) {
  if (value === null || typeof value !== 'object') return value;
  if (typeof value.toJSON === 'function') return plain(value.toJSON());
  if (Array.isArray(value) || ArrayBuffer.isView(value) || typeof value[Symbol.iterator] === 'function') {
    return Array.from(value, plain);
  }
  return Object.fromEntries(Object.entries(value).map(([key, item]) => [key, plain(item)]));
}

test('keeps structural fields readable during schema projection', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-projection-structure-'));
  try {
    const storage = new NodeLanceStorage(directory);
    const fields = [
      field('id', new Int32(), false),
      field('detail', struct(field('a', new Int32()), field('b', new Int32()))),
      field('items', new List(field('item', new Int32()))),
      field('labels', new Map_(field('entries', struct(field('key', new Utf8(), false), field('value', new Int32())), false))),
      field('packed', struct(field('a', new Int32(), false), field('b', new Int32(), false)), true,
        new Map([['lance-encoding:packed', 'true']])),
      field('image', struct(field('data', new LargeBinary()), field('uri', new Utf8())), true,
        new Map([['ARROW:extension:name', 'lance.blob.v2']])),
    ];
    const values = [
      [1, 2], [{ a: 1, b: 2 }, null], [[1, null], null], [new Map([['x', 1]]), null],
      [{ a: 3, b: 4 }, null], [{ data: Uint8Array.of(7), uri: null }, null],
    ];
    const dataset = await createLanceDataset(storage, new Table(new Schema(fields), Object.fromEntries(
      fields.map((item, index) => [item.name, vectorFromArray(values[index], item.type)]),
    )));
    const root = (name) => dataset.schema.find((item) => item.parentId === -1 && item.name === name).id;
    const child = (parent, name) => dataset.schema.find((item) => item.parentId === parent && item.name === name).id;
    const detail = root('detail');
    const items = root('items');
    const labels = root('labels');
    const entries = dataset.schema.find((item) => item.parentId === labels).id;
    const packed = root('packed');
    const image = root('image');
    const blobChild = dataset.schema.find((item) => item.parentId === image).id;
    const transactions = await readdir(join(directory, '_transactions'));
    const cases = [
      [{ dropFieldIds: [child(detail, 'a'), child(detail, 'b')] }, 'INVALID_ARGUMENT'],
      [{ dropFieldIds: [dataset.schema.find((item) => item.parentId === items).id] }, 'INVALID_ARGUMENT'],
      [{ dropFieldIds: [entries] }, 'INVALID_ARGUMENT'],
      [{ dropFieldIds: [child(entries, 'key')] }, 'INVALID_ARGUMENT'],
      [{ renames: [{ fieldId: entries, name: 'other' }] }, 'INVALID_ARGUMENT'],
      [{ renames: [{ fieldId: child(entries, 'value'), name: 'other' }] }, 'INVALID_ARGUMENT'],
      [{ dropFieldIds: [child(packed, 'a')] }, 'UNSUPPORTED_FEATURE'],
      [{ dropFieldIds: [blobChild] }, 'UNSUPPORTED_FEATURE'],
      [{ renames: [{ fieldId: blobChild, name: 'other' }] }, 'UNSUPPORTED_FEATURE'],
    ];
    for (const [projection, code] of cases) {
      await assert.rejects(() => projectLanceSchema(storage, projection), { lanceCode: code });
    }
    assert.equal((await LanceDataset.open(storage)).version, dataset.version);
    assert.deepEqual(await readdir(join(directory, '_transactions')), transactions);

    const updated = await projectLanceSchema(storage, {
      dropFieldIds: [child(detail, 'a')],
      renames: [{ fieldId: child(packed, 'a'), name: 'first' }],
    });
    async function scan(current, fieldId) {
      const result = [];
      for await (const batch of current.scanBatches([fieldId])) result.push(...Array.from(batch.getChildAt(0), plain));
      return result;
    }
    assert.deepEqual(await scan(updated, detail), [{ b: 2 }, null]);
    assert.deepEqual(await scan(updated, packed), [{ first: 3, b: 4 }, null]);
    const nextFields = fields.map((item) => item.name === 'detail'
      ? field('detail', struct(field('b', new Int32())))
      : item.name === 'packed'
        ? field('packed', struct(field('first', new Int32(), false), field('b', new Int32(), false)), true, item.metadata)
        : item);
    const nextValues = [[3], [{ b: 6 }], [[2]], [new Map([['y', 2]])], [{ first: 7, b: 8 }],
      [{ data: Uint8Array.of(9), uri: null }]];
    const appended = await appendLanceDataset(storage, new Table(new Schema(nextFields), Object.fromEntries(
      nextFields.map((item, index) => [item.name, vectorFromArray(nextValues[index], item.type)]),
    )));
    assert.deepEqual(await scan(appended, detail), [{ b: 2 }, null, { b: 6 }]);
    assert.deepEqual(await scan(appended, packed), [{ first: 3, b: 4 }, null, { first: 7, b: 8 }]);
    const blobs = [];
    for await (const value of appended.scanBlobColumn(image)) blobs.push(value);
    assert.deepEqual(blobs, [Uint8Array.of(7), null, Uint8Array.of(9)]);
    const removed = await projectLanceSchema(storage, { dropFieldIds: [packed, child(packed, 'b'), labels, image] });
    assert.deepEqual(removed.schema.filter((item) => item.parentId === -1).map((item) => item.name),
      ['id', 'detail', 'items']);
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});

for (const complete of [false, true]) {
  test(`appends nested Blobs after projection with ${complete ? 'complete' : 'minimal'} input`, async () => {
    const directory = await mkdtemp(join(tmpdir(), 'lance-projected-blob-'));
    try {
      const storage = new NodeLanceStorage(directory);
      const image = (full) => field('image', struct(field('data', new LargeBinary()), field('uri', new Utf8()),
        ...(full ? [field('position', new Uint64()), field('size', new Uint64())] : [])), true,
      new Map([['ARROW:extension:name', 'lance.blob.v2']]));
      const group = (full, discard) => field('group', struct(
        ...(discard ? [field('discard', new Int32())] : []), image(full), field('value', new Int32()),
      ));
      const make = (root, rows) => new Table(new Schema([root]), { group: vectorFromArray(rows, root.type) });
      const blob = (byte, full) => ({ data: Uint8Array.of(byte), uri: null,
        ...(full ? { position: null, size: null } : {}) });
      const original = await createLanceDataset(storage, make(group(!complete, true), [
        { discard: 1, image: blob(7, !complete), value: 2 }, null,
      ]));
      const discarded = original.schema.find((item) => item.name === 'discard').id;
      const groupId = original.schema.find((item) => item.name === 'group').id;
      await projectLanceSchema(storage, { dropFieldIds: [discarded] });
      const result = await appendLanceDataset(storage, make(group(complete, false), [
        { image: blob(9, complete), value: 3 },
      ]));
      const compacted = await compactLanceDataset(storage, { targetRowsPerFragment: 10 });
      for (const current of [result, compacted]) {
        const rows = [];
        for await (const batch of current.scanBatches([groupId])) rows.push(...Array.from(batch.getChildAt(0), plain));
        assert.deepEqual(rows, [{ image: [7], value: 2 }, null, { image: [9], value: 3 }]);
      }
    } finally {
      await rm(directory, { recursive: true, force: true });
    }
  });
}
