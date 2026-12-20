import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Binary, Bool, Field, FixedSizeList, Float32, Int32, Schema, Struct, Table, Utf8, vectorFromArray } from 'apache-arrow';
import { appendLanceDataset, createLanceDataset, LanceDataset } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

function plain(value) {
  if (value === null || typeof value !== 'object') return value;
  if (typeof value.toJSON === 'function') return plain(value.toJSON());
  if (Array.isArray(value) || ArrayBuffer.isView(value) || typeof value[Symbol.iterator] === 'function') return Array.from(value, plain);
  return Object.fromEntries(Object.entries(value).map(([key, item]) => [key, plain(item)]));
}

function input(minor, values) {
  const fields = [new Field('number', new Int32(), false), new Field('flag', new Bool(), false)];
  if (minor >= 2) {
    fields.push(new Field('text', new Utf8(), false), new Field('bytes', new Binary(), false));
    fields.push(new Field('nested', new Struct([new Field('score', new Float32(), false)]), false));
  }
  if (minor === 3) {
    fields.push(new Field('tensor', new FixedSizeList(3, new Field('item', new Int32(), true)), false));
  }
  const type = new Struct(fields);
  const root = new Field('packed', type, true, new Map([['lance-encoding:packed', 'true']]));
  return new Table(new Schema([root]), { packed: vectorFromArray(values, type) });
}

function row(minor, n) {
  return { number: n, flag: n % 2 === 0,
    ...(minor >= 2 ? { text: `value-${'x'.repeat(n % 3)}`, bytes: Uint8Array.of(...[n % 255, 0, 255].slice(0, n % 3 + 1)), nested: { score: n / 2 } } : {}),
    ...(minor === 3 ? { tensor: [n, null, n + 2] } : {}),
  };
}

for (const minor of [1, 2, 3]) {
  test(`writes, appends, scans, and selects packed structs in Lance 2.${minor}`, async () => {
    const directory = await mkdtemp(join(tmpdir(), 'lance-packed-'));
    try {
      const storage = new NodeLanceStorage(join(directory, 'table'));
      const values = [row(minor, 1), null, row(minor, 2), row(minor, 3)];
      const version = { major: 2, minor };
      const first = await createLanceDataset(storage, input(minor, values), { fileVersion: version });
      const next = [row(minor, 4), null];
      const dataset = await appendLanceDataset(storage, input(minor, next), { fileVersion: version });
      const reopened = await LanceDataset.open(storage, { enableUnstableFileVersion23: minor === 3 });
      for (const fragment of dataset.manifest.fragments) {
        assert.deepEqual(fragment.files[0].fieldIds, [0]);
        assert.deepEqual(fragment.files[0].columnIndices, [0]);
      }
      for (const current of [first, dataset, reopened]) {
        const expected = current === first ? values : [...values, ...next];
        const scanned = [];
        for await (const batch of current.scanBatches([0], { batchSize: 2 })) scanned.push(...Array.from(batch.getChildAt(0), plain));
        assert.deepEqual(scanned, expected.map(plain));
        const indices = [expected.length - 1, 0, 1, 0];
        const taken = await current.take(indices.map(BigInt), [0]);
        assert.deepEqual(Array.from(taken.getChildAt(0), plain), indices.map((index) => plain(expected[index])));
      }
    } finally { await rm(directory, { recursive: true, force: true }); }
  });
}
