import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Field, Int32, List, Schema, Struct, Table, vectorFromArray } from 'apache-arrow';
import { createLanceDataset, LanceDataset } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

const field = (name, type, nullable = true) => new Field(name, type, nullable);
const list = (type) => new List(field('item', type));
const struct = (...fields) => new Struct(fields);

function plain(value) {
  if (value === null || typeof value !== 'object') return value;
  if (typeof value.toJSON === 'function') return plain(value.toJSON());
  if (Array.isArray(value) || ArrayBuffer.isView(value) || typeof value[Symbol.iterator] === 'function') {
    return Array.from(value, plain);
  }
  return Object.fromEntries(Object.entries(value).map(([key, item]) => [key, plain(item)]));
}

for (const minor of [2, 3]) {
  test(`projects nullable Struct ancestors of interleaved Lists in Lance 2.${minor}`, async () => {
    const directory = await mkdtemp(join(tmpdir(), 'lance-interleaved-projections-'));
    try {
      for (const rootNullable of [false, true]) for (const childNullable of [false, true]) {
        const values = list(struct(field('inner', list(new Int32()))));
        const payload = struct(field('values', values));
        const root = struct(field('payload', payload, childNullable));
        const rows = [
          { payload: { values: [{ inner: [1, null] }, null, { inner: null }, { inner: [] }] } },
          rootNullable ? null : { payload: childNullable ? null : { values: null } },
          { payload: childNullable ? null : { values: [] } },
          { payload: { values: [] } },
        ];
        const storage = new NodeLanceStorage(join(directory, `${rootNullable}-${childNullable}`));
        const input = new Table(new Schema([field('root', root, rootNullable)]), { root: vectorFromArray(rows, root) });
        await createLanceDataset(storage, input, { fileVersion: { major: 2, minor } });
        const dataset = await LanceDataset.open(storage, { enableUnstableFileVersion23: minor === 3 });
        const payloadId = dataset.schema.find((entry) => entry.name === 'payload').id;
        const valuesId = dataset.schema.find((entry) => entry.name === 'values').id;
        for (const [id, expected] of [
          [payloadId, rows.map((row) => row?.payload ?? null)],
          [valuesId, rows.map((row) => row?.payload?.values ?? null)],
        ]) {
          const scanned = [];
          for await (const batch of dataset.scanBatches([id], { batchSize: 2 })) {
            scanned.push(...Array.from(batch.getChildAt(0), plain));
          }
          assert.deepEqual(scanned, expected);
          const indices = [3, 0, 1, 2, 0];
          const selected = await dataset.take(indices.map(BigInt), [id]);
          assert.deepEqual(Array.from(selected.getChildAt(0), plain), indices.map((index) => expected[index]));
        }
      }
    } finally { await rm(directory, { recursive: true, force: true }); }
  });
}
