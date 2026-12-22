import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import {
  Bool, DateDay, Dictionary, Field, FixedSizeList, Float32, Float64, Int8, Int32, makeData, makeVector,
  Schema, Table, TimestampNanosecond, Utf8, tableFromArrays, vectorFromArray,
} from 'apache-arrow';
import { appendLanceDataset, createLanceDataset, LanceDataset, LanceQueryEngine } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';
import { matchesLanceScalarPredicateExpression } from '../dist/table/scalar-predicate.js';

async function withDirectory(run) {
  const directory = await mkdtemp(join(tmpdir(), 'lance-regressions-'));
  try { await run(directory); } finally { await rm(directory, { recursive: true, force: true }); }
}

const ids = (values) => tableFromArrays({ id: vectorFromArray(values, new Int32()) });

for (const version of ['2.1', '2.2']) {
  test(`reads PyLance bitpacked floats and RLE dictionary indices in ${version}`, async () => {
    const path = fileURLToPath(new URL(`./fixtures/pylance-15-encoding/v${version}/`, import.meta.url));
    const dataset = await LanceDataset.open(new NodeLanceStorage(path));
    for (const field of dataset.schema.filter((candidate) => candidate.parentId === -1)) {
      let row = 0;
      for await (const value of dataset.scanPrimitiveColumn(field.id)) {
        assert.equal(value, field.name === 'float' ? row / 1000 : `category-${Math.floor(row / 30)}`);
        row++;
      }
      assert.equal(row, 1000);
    }
  });
}

test('writes dictionary temporal values and timezone-free timestamps', async () => withDirectory(async (directory) => {
  const timestamp = new TimestampNanosecond();
  const cases = [
    { type: new DateDay(), data: Int32Array.of(18262, 19000), expected: [19000, null, 18262], logical: 'date32:day' },
    { type: timestamp, data: BigInt64Array.of(1577836800123456789n, -123n),
      expected: [-123n, null, 1577836800123456789n], logical: 'timestamp:ns:-' },
  ];
  for (const [index, entry] of cases.entries()) {
    const dictionary = makeVector(makeData({ type: entry.type, length: 2, data: entry.data }));
    const type = new Dictionary(entry.type, new Int8());
    const vector = makeVector(makeData({
      type, length: 4, data: Int8Array.of(0, 1, 0, 0), dictionary,
      nullCount: 1, nullBitmap: Uint8Array.of(0b1011),
    })).slice(1, 4);
    const table = new Table(new Schema([new Field('value', type, true)]), { value: vector });
    const storage = new NodeLanceStorage(join(directory, String(index)));
    const dataset = await createLanceDataset(storage, table);
    assert.equal(dataset.schema[0].logicalType, entry.logical);
    const values = [];
    for await (const value of dataset.scanPrimitiveColumn(0)) values.push(value);
    assert.deepEqual(values, entry.expected);
    const appended = await appendLanceDataset(storage, table);
    assert.equal(await appended.countRows(), 6n);
    if (entry.type instanceof TimestampNanosecond) {
      const output = await appended.take([0n], [0]);
      assert.equal(output.getChildAt(0).type.timezone == null, true);
    }
  }
}));

for (const outcome of ['precondition', 'error']) {
  test(`acknowledges a published append after a lost ${outcome} response`, async () => withDirectory(async (directory) => {
    const base = new NodeLanceStorage(directory);
    await createLanceDataset(base, ids([1, 2, 3]));
    let lost = false;
    const storage = {
      list: base.list.bind(base), open: base.open.bind(base),
      async writeIfAbsent(path, contents) {
        const created = await base.writeIfAbsent(path, contents);
        if (!lost && created && path.startsWith('_versions/') && path.endsWith('.manifest')) {
          lost = true;
          if (outcome === 'error') throw new Error('Response lost');
          return false;
        }
        return created;
      },
    };
    const dataset = await appendLanceDataset(storage, ids([4, 5, 6]));
    assert.equal(dataset.version, 2n);
    assert.equal(await dataset.countRows(), 6n);
  }));
}

test('preserves vector values in SQL joins, including unmatched left rows', async () => withDirectory(async (directory) => {
  const type = new FixedSizeList(2, new Field('item', new Float32(), true));
  const docs = await createLanceDataset(new NodeLanceStorage(join(directory, 'docs')), tableFromArrays({
    id: vectorFromArray([1, 2, 3], new Int32()),
    embedding: vectorFromArray([[1, 2], [3, 4], null], type),
  }));
  const keys = await createLanceDataset(new NodeLanceStorage(join(directory, 'keys')), ids([1, 3]));
  const engine = new LanceQueryEngine().registerTable('docs', docs).registerTable('keys', keys);
  const result = await engine.query('SELECT d.embedding FROM docs d LEFT JOIN keys k ON d.id = k.id ORDER BY d.id');
  assert.deepEqual(Array.from(result.getChildAt(0), (value) => value === null ? null : Array.from(value)),
    [[1, 2], [3, 4], null]);
}));

test('streams unindexed predicates without reopening the data file for each batch', async () => withDirectory(async (directory) => {
  const base = new NodeLanceStorage(directory);
  await createLanceDataset(base, ids(Array.from({ length: 2000 }, (_, index) => index)));
  let dataOpens = 0;
  const storage = {
    list: base.list.bind(base),
    async open(path) {
      if (path.startsWith('data/')) dataOpens++;
      return base.open(path);
    },
  };
  const dataset = await LanceDataset.open(storage);
  const indices = [];
  for await (const result of dataset.scanBatchesWithRowIndices([0], {
    batchSize: 7, predicate: { fieldId: 0, operator: 'gte', value: 1997 },
  })) indices.push(...result.rowIndices);
  assert.deepEqual(indices, [1997n, 1998n, 1999n]);
  assert.ok(dataOpens <= 2, `Opened data ${dataOpens} times`);
}));

for (const minor of [1, 2, 3]) {
  test(`evaluates primitive page filters with nulls and expressions in Lance 2.${minor}`, async () => withDirectory(async (directory) => {
    const cases = [
      [new Int32(), [1, null, 2, 3, 2], 2],
      [new Float64(), [1, null, NaN, 3, 2], 2],
      [new Utf8(), ['a', null, 'é', 'b', 'é'], 'é'],
      [new Bool(), [true, null, false, true, false], true],
    ];
    for (const [index, [type, values, target]] of cases.entries()) {
      const storage = new NodeLanceStorage(join(directory, String(index)));
      const dataset = await createLanceDataset(storage, tableFromArrays({ value: vectorFromArray(values, type) }), {
        fileVersion: { major: 2, minor },
      });
      const leaf = (operator, value) => ({ kind: 'predicate', predicate: {
        fieldId: 0, operator, ...(value === undefined ? {} : { value }),
      } });
      const filters = [leaf('eq', target), { kind: 'or', children: [
        leaf('isNull'), { kind: 'not', child: leaf('eq', target) },
      ] }];
      for (const filter of filters) {
        const expected = values.flatMap((value, row) => matchesLanceScalarPredicateExpression(
          filter, () => value, () => dataset.schema[0].logicalType,
        ) ? [BigInt(row)] : []);
        const indices = [];
        for await (const result of dataset.scanBatchesWithRowIndices([0], { filter, batchSize: 2, batchSizeBytes: 8 })) {
          assert.equal(result.batch.numRows, result.rowIndices.length);
          indices.push(...result.rowIndices);
        }
        assert.deepEqual(indices, expected);
      }
    }
  }));
}
