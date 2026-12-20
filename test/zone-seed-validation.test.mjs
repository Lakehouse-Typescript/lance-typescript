import assert from 'node:assert/strict';
import { test } from 'node:test';
import { Field, Float64, Int32, Schema, Table, Uint32, Uint64, tableFromIPC, tableToIPC, vectorFromArray } from 'apache-arrow';
import { writeLanceRoaringDeletionVector } from '../dist/table/deletion-vector.js';
import { prepareLanceZoneWriteSeeds, readLanceZoneWriteSeeds, readLanceZoneWriteSeedNullBitmap } from '../dist/table/zone-write-seeds.js';

const field = (logicalType) => ({
  id: 0, parentId: -1, name: 'value', logicalType, nullable: true, kind: 'leaf', metadata: new Map(),
});
const hex = (bytes) => Buffer.from(bytes).toString('hex');

function seedReader({ logicalType = 'int32', names, types, values, metadata, numRows = 4n } = {}) {
  const valueType = logicalType === 'double' ? new Float64() : new Int32();
  const columnTypes = types ?? [valueType, valueType, new Uint32(), new Uint32(), new Uint32(), new Uint64()];
  const columnNames = names ?? ['min', 'max', 'null_count', 'nan_count', 'negative_nan_count', 'zone_length'];
  const columnValues = values ?? [[1, 3], [2, 4], [0, 0], [0, 0], [0, 0], [2n, 2n]];
  const fields = columnNames.map((name, index) => new Field(name, columnTypes[index], index < 2));
  const schema = new Schema(fields, new Map(metadata ?? [['version', '1']]));
  const columns = Object.fromEntries(fields.map((column, index) =>
    [column.name, vectorFromArray(columnValues[index], column.type)]));
  const bytes = tableToIPC(new Table(schema, columns), 'file');
  return {
    schema: { fields: [field(logicalType)], metadata: new Map([['lance.seed.value', new TextEncoder().encode('1:2')]]) },
    footer: { numGlobalBuffers: 2 }, numRows,
    async readGlobalBuffer() { return bytes; },
  };
}

test('validates zone seed schemas, bounds, counts, and coverage', async () => {
  const valid = seedReader();
  assert.equal((await readLanceZoneWriteSeeds(valid, field('int32'), 2)).length, 2);
  const cases = [
    [{ names: ['wrong', 'max', 'null_count', 'nan_count', 'negative_nan_count', 'zone_length'] }, /schema/u],
    [{ types: [new Int32(), new Int32(), new Uint64(), new Uint32(), new Uint32(), new Uint64()],
      values: [[1, 3], [2, 4], [0n, 0n], [0, 0], [0, 0], [2n, 2n]] }, /field types/u],
    [{ values: [[1, 3], [2, 4], [3, 0], [0, 0], [0, 0], [2n, 2n]] }, /counts/u],
    [{ values: [[1, 3], [2, 4], [0, 0], [0, 0], [1, 0], [2n, 2n]] }, /counts/u],
    [{ values: [[1, 3], [2, 4], [0, 0], [1, 0], [0, 0], [2n, 2n]] }, /NaN counts/u],
    [{ values: [[3, 3], [2, 4], [0, 0], [0, 0], [0, 0], [2n, 2n]] }, /reversed/u],
    [{ values: [[1, 3], [2, 4], [0, 0], [0, 0], [0, 0], [1n, 2n]], numRows: 3n }, /short non-final/u],
    [{ numRows: 5n }, /coverage/u],
    [{ metadata: [['version', '1'], ['seed_null_bitmap', 'x']] }, /hexadecimal/u],
    [{ metadata: [['version', '1'], ['seed_null_bitmap', hex(writeLanceRoaringDeletionVector([0n]))]] }, /disagrees/u],
  ];
  for (const [options, message] of cases) {
    await assert.rejects(() => readLanceZoneWriteSeeds(seedReader(options), field('int32'), 2),
      { lanceCode: 'CORRUPT_FILE', message }, String(message));
  }
  const nan = seedReader({
    logicalType: 'double', values: [[NaN, 3], [2, 4], [0, 0], [0, 0], [0, 0], [2n, 2n]],
  });
  await assert.rejects(() => readLanceZoneWriteSeeds(nan, field('double'), 2),
    { lanceCode: 'CORRUPT_FILE', message: /contain NaN/u });
});

test('checks seed bitmap counts against each zone and the file', async () => {
  const bitmap = hex(writeLanceRoaringDeletionVector([0n]));
  const reader = seedReader({
    values: [[1, 3], [2, 4], [0, 1], [0, 0], [0, 0], [2n, 2n]],
    metadata: [['version', '1'], ['seed_null_bitmap', bitmap]],
  });
  await assert.rejects(() => readLanceZoneWriteSeeds(reader, field('int32'), 2),
    { lanceCode: 'CORRUPT_FILE', message: /disagrees with its zones/u });
  assert.equal((await readLanceZoneWriteSeedNullBitmap(reader, field('int32'), 1n)).length > 0, true);
  await assert.rejects(() => readLanceZoneWriteSeedNullBitmap(reader, field('int32'), 0n),
    { lanceCode: 'CORRUPT_FILE', message: /disagrees/u });
  const empty = seedReader({ metadata: [['version', '1'], ['seed_null_bitmap', '']] });
  assert.deepEqual(await readLanceZoneWriteSeedNullBitmap(empty, field('int32'), 0n), new Uint8Array());
});

test('reads temporal and decimal bounds across Arrow record batches', async () => {
  for (const [logicalType, values] of [
    ['date32:day', [2, null, -5, 7]],
    ['date64:ms', [9007199254740993n, null, -5n, 7n]],
    ['timestamp:us:UTC', [9007199254740993n, null, -5n, 7n]],
    ['decimal:32:9:2', [1234n, null, -5n, 7n]],
    ['decimal:64:18:2', [9007199254740993n, null, -5n, 7n]],
    ['decimal:128:38:2', [10n ** 25n, null, -5n, 7n]],
    ['decimal:256:76:2', [10n ** 50n, null, -5n, 7n]],
  ]) {
    const valueField = field(logicalType);
    const prepared = prepareLanceZoneWriteSeeds(
      { fields: [valueField], metadata: new Map() }, [{ fieldId: 0, values }], [],
      new Map([[0, { rowsPerZone: 1, storeNullBitmap: false }]]), 1,
    );
    const table = tableFromIPC(prepared.globalBuffers[0]);
    const batches = [...table.slice(0, 2).batches, ...table.slice(2).batches];
    const bytes = tableToIPC(new Table(table.schema, batches), 'file');
    assert.equal(tableFromIPC(bytes).getChildAt(0).data.length, 2);
    const reader = {
      schema: prepared.schema, footer: { numGlobalBuffers: 2 }, numRows: 4n,
      async readGlobalBuffer() { return bytes; },
    };
    const zones = await readLanceZoneWriteSeeds(reader, valueField, 1);
    assert.deepEqual(zones.map((zone) => zone.min), values, logicalType);
    assert.deepEqual(zones.map((zone) => zone.max), values, logicalType);
  }
});
