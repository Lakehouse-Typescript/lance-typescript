import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Int32, tableFromArrays, vectorFromArray } from 'apache-arrow';
import { appendLanceDataset, createLanceDataset, createLanceZoneMapIndex, updateLanceDatasetMetadata } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';
import { LanceFileReader } from '../dist/file/reader.js';
import { writePrimitiveLanceFile } from '../dist/file/primitive-writer.js';
import { parseLanceRoaringDeletionVector } from '../dist/table/deletion-vector.js';
import { prepareLanceZoneWriteSeeds, readLanceZoneWriteSeeds, readLanceZoneWriteSeedNullBitmap } from '../dist/table/zone-write-seeds.js';

function field(id, logicalType) {
  return { id, parentId: -1, name: `value_${id}`, logicalType, nullable: true, kind: 'leaf', metadata: new Map() };
}

function negativeNaN() {
  const view = new DataView(new ArrayBuffer(8));
  view.setBigUint64(0, 0xfff8000000000001n);
  return view.getFloat64(0);
}

async function makeReader(cases, version, storeNullBitmap) {
  const fields = cases.map(([type], id) => field(id, type));
  const columns = cases.map(([, values], fieldId) => ({ fieldId, values }));
  const schema = { fields, metadata: new Map([['lance.seed.old', new TextEncoder().encode('9:9')]]) };
  const settings = new Map(fields.map(({ id }) => [id, { rowsPerZone: 2, storeNullBitmap }]));
  const prepared = prepareLanceZoneWriteSeeds(schema, columns, [Uint8Array.of(1, 2)], settings, version);
  const bytes = writePrimitiveLanceFile({ schema: prepared.schema, columns, globalBuffers: prepared.globalBuffers, version: { major: 2, minor: 3 } });
  return { reader: await LanceFileReader.open(bytes, { enableUnstableFileVersion23: true }), fields, prepared };
}

for (const version of [0, 1]) {
  test(`reads version ${version} zone seeds across scalar types`, async () => {
    const cases = [
      ['bool', [true, null, false, true]],
      ['int32', [10, null, -4, 8]],
      ['int64', [10n, null, -4n, 8n]],
      ['string', ['🦊', null, 'é', 'a']],
      ['binary', [Uint8Array.of(1, 2), null, Uint8Array.of(2), Uint8Array.of(1)]],
      ['date32:day', [20000, null, -4, 8]],
      ['date64:ms', [9007199254740993n, null, -4n, 8n]],
      ['timestamp:us:UTC', [9007199254740993n, null, -4n, 8n]],
      ['time32:ms', [10, null, -4, 8]],
      ['time64:us', [10n, null, -4n, 8n]],
      ['duration:ns', [10n, null, -4n, 8n]],
      ['decimal:128:38:2', [12345678901234567890n, null, -4n, 8n]],
      ['fixed_size_binary:2', [Uint8Array.of(1, 2), null, Uint8Array.of(2, 0), Uint8Array.of(1, 0)]],
      ['null', [null, null, null, null]],
    ];
    const { reader, fields, prepared } = await makeReader(cases, version, true);
    assert.equal(prepared.schema.metadata.has('lance.seed.old'), false);
    assert.equal(prepared.globalBuffers.length, cases.length + 1);
    for (const [id, [, values]] of cases.entries()) {
      const zones = await readLanceZoneWriteSeeds(reader, fields[id], 2);
      assert.equal(zones.length, 2);
      assert.deepEqual(zones.map((zone) => zone.zoneLength), [2n, 2n]);
      assert.deepEqual(zones.map((zone) => zone.nullCount), id === cases.length - 1 ? [2, 2] : [1, 0]);
      assert.deepEqual(zones[0].min, values[0]);
      assert.deepEqual(zones[0].max, values[0]);
      const bitmap = await readLanceZoneWriteSeedNullBitmap(reader, fields[id], id === cases.length - 1 ? 4n : 1n);
      const offsets = parseLanceRoaringDeletionVector(bitmap, 4n);
      assert.deepEqual([...offsets.values()], id === cases.length - 1 ? [0n, 1n, 2n, 3n] : [1n]);
      assert.equal(await readLanceZoneWriteSeeds(reader, fields[id], 3), undefined);
    }
  });
}

test('records signed NaNs in version 1 and falls back for version 0', async () => {
  const cases = [['double', [-0, 0, NaN, negativeNaN(), null, 4]]];
  const modern = await makeReader(cases, 1, false);
  const zones = await readLanceZoneWriteSeeds(modern.reader, modern.fields[0], 2);
  assert.equal(Object.is(zones[0].min, -0), true);
  assert.equal(Object.is(zones[0].max, 0), true);
  assert.deepEqual(zones[1], { min: null, max: null, nullCount: 0, nanCount: 2, negativeNanCount: 1, zoneLength: 2n });
  assert.deepEqual(zones[2], { min: 4, max: 4, nullCount: 1, nanCount: 0, negativeNanCount: 0, zoneLength: 2n });
  assert.equal(await readLanceZoneWriteSeedNullBitmap(modern.reader, modern.fields[0], 1n), undefined);
  const legacy = await makeReader(cases, 0, true);
  assert.equal(await readLanceZoneWriteSeeds(legacy.reader, legacy.fields[0], 2), undefined);
  assert.deepEqual(await readLanceZoneWriteSeedNullBitmap(legacy.reader, legacy.fields[0], 0n), new Uint8Array());
});

test('validates seed settings, locators, and null counts', async () => {
  const { reader, fields } = await makeReader([['int32', [1, null, 3, 4]]], 1, true);
  const badReader = (locator) => ({
    schema: { ...reader.schema, metadata: new Map([['lance.seed.value_0', new TextEncoder().encode(locator)]]) },
    footer: reader.footer, numRows: reader.numRows, readGlobalBuffer: (index) => reader.readGlobalBuffer(index),
  });
  for (const locator of ['bad', '0:2', '99:2', '1:0']) {
    await assert.rejects(readLanceZoneWriteSeeds(badReader(locator), fields[0], 2), { lanceCode: 'CORRUPT_FILE' });
  }
  await assert.rejects(readLanceZoneWriteSeedNullBitmap(reader, fields[0], 2n), { lanceCode: 'CORRUPT_FILE' });
  const controller = new AbortController();
  controller.abort();
  await assert.rejects(readLanceZoneWriteSeeds(reader, fields[0], 2, controller.signal), { name: 'AbortError' });
  const schema = { fields, metadata: new Map() };
  assert.throws(() => prepareLanceZoneWriteSeeds(schema, [], [], new Map([[0, { rowsPerZone: 0, storeNullBitmap: true }]]), 1), { lanceCode: 'INVALID_ARGUMENT' });
});

test('builds and queries a zone index from seeds after append', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-zone-seeds-'));
  try {
    const storage = new NodeLanceStorage(join(directory, 'table'));
    const table = (values) => tableFromArrays({ value: vectorFromArray(values, new Int32()) });
    await createLanceDataset(storage, table([1, null, 3, 4]));
    await updateLanceDatasetMetadata(storage, { config: { updates: new Map([
      ['lance.zone_write_seeds.enabled', 'true'], ['lance.zone_write_seeds.rows_per_zone', '2'],
      ['lance.zone_write_seeds.store_null_bitmap', 'true'], ['lance.zone_write_seeds.version', '1'],
    ]) } });
    await appendLanceDataset(storage, table([5, null, 7]));
    const indexed = await createLanceZoneMapIndex(storage, 0, { rowsPerZone: 2, useSeeds: true, storeNullBitmap: true });
    const result = [];
    for await (const batch of indexed.scanBatches([0], { predicate: { fieldId: 0, operator: 'isNull' } })) result.push(...batch.getChildAt(0));
    assert.deepEqual(result, [null, null]);
    const high = [];
    for await (const batch of indexed.scanBatches([0], { predicate: { fieldId: 0, operator: 'gte', value: 5 } })) high.push(...batch.getChildAt(0));
    assert.deepEqual(high, [5, 7]);
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});

test('rebuilds null bitmaps when zone seeds omit them', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-zone-null-fallback-'));
  try {
    const storage = new NodeLanceStorage(join(directory, 'table'));
    const table = (values) => tableFromArrays({ value: vectorFromArray(values, new Int32()) });
    await createLanceDataset(storage, table([0]));
    await updateLanceDatasetMetadata(storage, { config: { updates: new Map([
      ['lance.zone_write_seeds.enabled', 'true'], ['lance.zone_write_seeds.rows_per_zone', '2'],
      ['lance.zone_write_seeds.store_null_bitmap', 'false'], ['lance.zone_write_seeds.version', '1'],
    ]) } });
    for (const values of [[null, null, 1, null, 2, null, null], [null, null], [3, 4]]) {
      await appendLanceDataset(storage, table(values));
    }
    const indexed = await createLanceZoneMapIndex(storage, 0, { rowsPerZone: 2, useSeeds: true, storeNullBitmap: true });
    for (const [operator, expected] of [['isNull', 7], ['isNotNull', 5]]) {
      const values = [];
      for await (const batch of indexed.scanBatches([0], { predicate: { fieldId: 0, operator } })) {
        values.push(...batch.getChildAt(0));
      }
      assert.equal(values.length, expected);
    }
  } finally { await rm(directory, { recursive: true, force: true }); }
});

test('validates reserved zone settings before opening storage', async () => {
  let accesses = 0;
  const unavailable = {
    async list() { accesses += 1; throw new Error('Unexpected storage access'); },
    async open() { accesses += 1; throw new Error('Unexpected storage access'); },
    async writeIfAbsent() { accesses += 1; throw new Error('Unexpected storage access'); },
  };
  const cases = [
    ['enabled', 'TRUE', /must be true or false/u], ['store_null_bitmap', '1', /must be true or false/u],
    ['rows_per_zone', '0', /between 1 and 4294967295/u], ['rows_per_zone', '4294967296', /between 1 and 4294967295/u],
    ['rows_per_zone', '1.5', /between 1 and 4294967295/u], ['version', '2', /must be 0 or 1/u],
  ];
  for (const [key, value, message] of cases) {
    await assert.rejects(() => updateLanceDatasetMetadata(unavailable, {
      config: { updates: new Map([[`lance.zone_write_seeds.${key}`, value]]) },
    }), { lanceCode: 'INVALID_ARGUMENT', message });
  }
  assert.equal(accesses, 0);
});
