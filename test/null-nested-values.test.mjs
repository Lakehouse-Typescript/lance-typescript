import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Field, Int32, List, Map_, Null, Schema, Struct, Table, vectorFromArray } from 'apache-arrow';
import { createLanceDataset, LanceDataset } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';
import { writePrimitiveLanceFile } from '../dist/file/primitive-writer.js';

const list = (type) => new List(new Field('item', type, true));
const map = (type) => new Map_(new Field('entries', new Struct([
  new Field('key', new Int32(), false), new Field('value', type, true),
]), false));

function plain(value) {
  if (value === null || typeof value !== 'object') return value;
  if (typeof value.toJSON === 'function') return plain(value.toJSON());
  if (Array.isArray(value) || ArrayBuffer.isView(value) || typeof value[Symbol.iterator] === 'function') {
    return Array.from(value, plain);
  }
  return Object.fromEntries(Object.entries(value).map(([key, item]) => [key, plain(item)]));
}

test('round-trips Null leaves below Lists, Maps, and Structs in Lance 2.3', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-null-nested-'));
  try {
    const cases = [
      [list(new Null()), [[], [null, null], null, [null]]],
      [list(list(new Null())), [[[null, null], null, []], null, []]],
      [map(new Null()), [new Map([[1, null], [2, null]]), null, new Map()]],
      [list(new Struct([new Field('none', new Null(), true), new Field('number', new Int32(), true)])),
        [[{ none: null, number: 1 }, null, { none: null, number: null }], null, []]],
    ];
    for (const [index, [type, values]] of cases.entries()) {
      const storage = new NodeLanceStorage(join(directory, String(index)));
      const vector = vectorFromArray(values, type);
      const input = new Table(new Schema([new Field('value', type, true)]), { value: vector });
      await assert.rejects(() => createLanceDataset(storage, input, { fileVersion: { major: 2, minor: 2 } }),
        { lanceCode: 'UNSUPPORTED_VERSION', message: /Null leaves below List or Map/u });
      await createLanceDataset(storage, input, { fileVersion: { major: 2, minor: 3 } });
      const dataset = await LanceDataset.open(storage, { enableUnstableFileVersion23: true });
      const expected = Array.from(vector, plain);
      const scanned = [];
      for await (const batch of dataset.scanBatches([0], { batchSize: 2 })) {
        scanned.push(...Array.from(batch.getChildAt(0), plain));
      }
      assert.deepEqual(scanned, expected);
      const selected = await dataset.take([2n, 0n, 1n, 0n], [0]);
      assert.deepEqual(Array.from(selected.getChildAt(0), plain), [expected[2], expected[0], expected[1], expected[0]]);
    }
  } finally { await rm(directory, { recursive: true, force: true }); }
});

test('rejects Null Map keys in both supported file versions', () => {
  const field = (id, parentId, name, kind, logicalType, nullable) =>
    ({ id, parentId, name, kind, logicalType, nullable, metadata: new Map() });
  const fields = [field(0, -1, 'map', 'repeated', 'map', true), field(1, 0, 'entries', 'parent', 'struct', false),
    field(2, 1, 'key', 'leaf', 'null', false), field(3, 1, 'value', 'leaf', 'int32', true)];
  for (const minor of [2, 3]) {
    assert.throws(() => writePrimitiveLanceFile({ version: { major: 2, minor },
      schema: { fields, metadata: new Map() }, columns: [{ fieldId: 0, values: [null] }] }),
    { lanceCode: 'UNSUPPORTED_FEATURE', message: /Map keys require a supported scalar type/u });
  }
});
