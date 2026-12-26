import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { endianness, tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import * as arrow from 'arrow-typescript';
import { createLanceDataset, createLanceIvfFlatIndex, deleteLanceRows } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';
import { DenseFloatPage, readFixedSizeListPage } from '../dist/file/primitive-reader.js';
import { writePrimitiveLanceFile } from '../dist/file/primitive-writer.js';
import { LanceFileReader } from '../dist/file/reader.js';

const dimension = 96;
const vector = (id) => Array.from({ length: dimension }, (_, i) => (i % 5 + id) / 8);

for (const [type, logical] of [['float32', 'float'], ['float64', 'double']]) {
  test(`validates dense ${type} pages before exposing a typed view`, async () => {
    const logicalType = `fixed_size_list:${logical}:${dimension}`;
    const field = { id: 0, name: 'v', kind: 'leaf', parentId: -1, logicalType, nullable: false, metadata: new Map() };
    const values = [vector(3), vector(5)];
    const reader = await LanceFileReader.open(writePrimitiveLanceFile({
      version: { major: 2, minor: 2 }, schema: { fields: [field], metadata: new Map() },
      columns: [{ fieldId: 0, values }],
    }));
    const page = (await reader.readColumn(0)).pages[0];
    const [bytes] = await reader.readPageBuffers(0, 0);
    const read = (buffer) => readFixedSizeListPage({
      version: reader.version, readPageBuffers: async () => [buffer],
    }, 0, 0, page, logicalType);
    const aligned = new Uint8Array(bytes.length + 16);
    aligned.set(bytes, 8);
    const dense = await read(aligned.subarray(8, 8 + bytes.length));
    if (endianness() === 'LE') {
      assert.ok(dense instanceof DenseFloatPage);
      assert.equal(dense.values.buffer, aligned.buffer);
      assert.equal(dense.length, 2);
      assert.deepEqual(dense.row(1), values[1]);
    } else {
      assert.deepEqual(dense, values);
    }
    assert.deepEqual(await reader.decodeFixedSizeListPage(0, 0, page, logicalType), values);
    const unaligned = new Uint8Array(bytes.length + 1);
    unaligned.set(bytes, 1);
    assert.deepEqual(await read(unaligned.subarray(1)), values);
    await assert.rejects(() => read(bytes.subarray(1)), { lanceCode: 'CORRUPT_FILE' });
  });

  test(`searches dense ${type} pages and materializes only selected vectors`, async (t) => {
    const directory = await mkdtemp(join(tmpdir(), 'lance-dense-search-'));
    t.after(() => rm(directory, { recursive: true, force: true }));
    const storage = new NodeLanceStorage(directory);
    const ids = Array.from({ length: 32 }, (_, id) => id);
    const rows = ids.map(vector);
    rows[4][0] = NaN;
    rows[6][dimension - 1] = Infinity;
    rows[8] = vector(7);
    const list = arrow.fixedSizeList(type, dimension, false);
    await createLanceDataset(storage, arrow.tableFromArrays({
      id: arrow.vectorFromArray(ids, 'int32'),
      v: arrow.vectorFromArray(rows, list),
    }, arrow.schema([arrow.field('id', 'int32', false), arrow.field('v', list, false)])));
    const exact = await deleteLanceRows(storage, [{ fragmentId: 0n, rowOffsets: [0, 5] }]);
    const indexed = await createLanceIvfFlatIndex(storage, 1, { numPartitions: 3, maxIterations: 3 });
    const copies = t.mock.method(DenseFloatPage.prototype, 'row');
    const options = { k: 3, nprobes: 3, predicate: { fieldId: 0, operator: 'gte', value: 3 } };
    for (const dataset of [exact, indexed]) {
      copies.mock.resetCalls();
      const results = await dataset.searchVector(1, vector(5), options);
      assert.deepEqual([...results.getChild('id')], [3, 7, 8]);
      assert.deepEqual([...results.getChild('_distance')], [6, 6, 6]);
      assert.deepEqual([...results.getChild('v')], [rows[3], rows[7], rows[8]]);
      if (endianness() === 'LE') assert.equal(copies.mock.callCount(), 3);
    }
    copies.mock.resetCalls();
    const batch = await exact.searchVectorBatch(1, [vector(5), vector(31)], { ...options, fieldIds: [0] });
    assert.deepEqual([...batch.getChild('id')], [3, 7, 8, 31, 30, 29]);
    assert.equal(copies.mock.callCount(), 0);
    const taken = await exact.take([29n, 0n, 29n], [1]);
    assert.deepEqual([...taken.getChild('v')], [rows[31], rows[1], rows[31]]);
    if (endianness() === 'LE') assert.equal(copies.mock.callCount(), 2);
  });
}
