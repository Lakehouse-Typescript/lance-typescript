import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Field, LargeBinary, LargeList, List, Schema, Struct, Table, Utf8, vectorFromArray } from 'apache-arrow';
import { createLanceDataset, LanceDataset } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

const field = (name, type, nullable = true, metadata) => new Field(name, type, nullable, metadata);
const image = field('image', new Struct([field('data', new LargeBinary()), field('uri', new Utf8())]),
  true, new Map([['ARROW:extension:name', 'lance.blob.v2']]));
const blob = (value) => ({ data: Uint8Array.of(value), uri: null });

function plain(value) {
  if (value === null || typeof value !== 'object') return value;
  if (typeof value.toJSON === 'function') return plain(value.toJSON());
  if (Array.isArray(value) || ArrayBuffer.isView(value) || typeof value[Symbol.iterator] === 'function') {
    return Array.from(value, plain);
  }
  return Object.fromEntries(Object.entries(value).map(([name, child]) => [name, plain(child)]));
}

for (const minor of [2, 3]) {
  test(`preserves nullable Struct validity around Blobs in Lance 2.${minor}`, async () => {
    const directory = await mkdtemp(join(tmpdir(), 'lance-blob-validity-'));
    const cases = [
      [new Struct([image]), [{ image: blob(1) }, null, { image: null }],
        [{ image: [1] }, null, { image: null }]],
      ...[List, LargeList].map((ListType) => {
        const items = field('items', new ListType(image));
        return [new Struct([field('inner', new Struct([items]))]),
          [{ inner: { items: [blob(2), null] } }, null, { inner: null }, { inner: { items: [] } }],
          [{ inner: { items: [[2], null] } }, null, { inner: null }, { inner: { items: [] } }]];
      }),
    ];
    try {
      for (const [index, [type, values, expected]] of cases.entries()) {
        const group = field('group', type);
        const storage = new NodeLanceStorage(join(directory, String(index)));
        await createLanceDataset(storage, new Table(new Schema([group]), {
          group: vectorFromArray(values, type),
        }), { fileVersion: { major: 2, minor } });
        const dataset = await LanceDataset.open(storage, { enableUnstableFileVersion23: minor === 3 });
        const scanned = [];
        for await (const batch of dataset.scanBatches([0], { batchSize: 2 })) {
          scanned.push(...Array.from(batch.getChildAt(0), plain));
        }
        assert.deepEqual(scanned, expected);
        const taken = await dataset.take([2n, 0n, 1n], [0]);
        assert.deepEqual(Array.from(taken.getChildAt(0), plain), [expected[2], expected[0], expected[1]]);
      }
    } finally {
      await rm(directory, { recursive: true, force: true });
    }
  });
}
