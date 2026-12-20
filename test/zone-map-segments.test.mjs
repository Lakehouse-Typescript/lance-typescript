import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Binary, Bool, Field, Float64, Int32, Schema, Table, Utf8, vectorFromArray } from 'apache-arrow';
import { addLanceColumns, appendLanceDataset, createLanceDataset } from '../dist/index.js';
import { LanceFileReader } from '../dist/file/reader.js';
import { NodeLanceStorage } from '../dist/node.js';
import { readProtoFields } from '../dist/protobuf/wire.js';
import { parseLanceRoaringDeletionVector } from '../dist/table/deletion-vector.js';
import { parseLanceRowAddrTreeMap } from '../dist/table/row-addr-tree-map.js';
import { buildLanceZoneMapSegment } from '../dist/table/zone-map-index.js';

const uuid = { text: '00000000-0000-0000-0000-000000000000', bytes: new Uint8Array(16) };
const zoneSize = 3;

function table(fields, values) {
  return new Table(new Schema(fields), Object.fromEntries(fields.map((field, index) =>
    [field.name, vectorFromArray(values[index], field.type)])));
}

function compare(left, right) {
  if (typeof left === 'string' || left instanceof Uint8Array) return Buffer.compare(Buffer.from(left), Buffer.from(right));
  return Number(left) - Number(right);
}

async function column(reader, index, type) {
  const result = [];
  for await (const value of reader.streamPrimitiveColumn(index, type)) result.push(value);
  return result;
}

test('builds zone records and null bitmaps across scalar types and missing columns', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-zone-segments-'));
  try {
    const storage = new NodeLanceStorage(join(directory, 'table'));
    const fields = [new Int32(), new Bool(), new Utf8(), new Binary(), new Float64()]
      .map((type, index) => new Field(`value${index}`, type, true));
    const bytes = (...values) => Uint8Array.of(...values);
    const first = [
      [null, null, 8, 3, null, 5, null, null, 2],
      [true, false, null, true, false, null, null, null, null],
      ['🦊', null, '\ue000', 'é', '', 'a', null, 'z', '𐀀'],
      [bytes(255), null, bytes(0, 1), bytes(0), bytes(1), null, bytes(), bytes(2), null],
      [1, null, NaN, 3, 4, null, 7, 8, 9],
    ];
    const second = [
      [null, 6, null, null], [null, null, null, null], ['β', null, 'a', '𐀀'],
      [null, bytes(2), bytes(1), null], [null, -2, 0, 8],
    ];
    await createLanceDataset(storage, table(fields, first));
    const added = new Field('added', new Int32(), true);
    await addLanceColumns(storage, new Schema([added]));
    const dataset = await appendLanceDataset(storage, table([...fields, added], [...second, [1, null, 3, 4]]));
    const fragmentRows = new Map(dataset.manifest.fragments.map((fragment) => [fragment.id, fragment.physicalRows]));

    for (const [fieldIndex, field] of dataset.schema.entries()) {
      for (const storeNullBitmap of [true, false]) {
        const segment = await buildLanceZoneMapSegment(storage, dataset, field, {
          uuid, name: 'zones', rowsPerZone: zoneSize, useSeeds: false, storeNullBitmap,
        }, {});
        const reader = await LanceFileReader.open(segment.fileContents);
        const types = [field.logicalType, field.logicalType, 'uint32', 'uint32', 'uint32', 'uint64', 'uint64', 'uint64'];
        const columns = await Promise.all(types.map((type, index) => column(reader, index, type)));
        const expected = [];
        const nullIntervals = new Map();
        for (const [fragmentIndex, fragment] of dataset.manifest.fragments.entries()) {
          const values = fieldIndex === fields.length
            ? fragmentIndex === 0 ? new Array(9).fill(null) : [1, null, 3, 4]
            : (fragmentIndex === 0 ? first : second)[fieldIndex];
          if (values.some((value) => typeof value === 'number' && Number.isNaN(value))) continue;
          const intervals = [];
          for (let start = 0; start < values.length; start += zoneSize) {
            const zone = values.slice(start, start + zoneSize);
            const valid = zone.filter((value) => value !== null).sort(compare);
            expected.push([valid[0] ?? null, valid.at(-1) ?? null, zone.length - valid.length,
              0, 0, fragment.id, BigInt(start), BigInt(zone.length)]);
          }
          for (let row = 0; row < values.length; row += 1) {
            if (values[row] !== null) continue;
            const previous = intervals.at(-1);
            if (previous?.end === BigInt(row)) previous.end += 1n;
            else intervals.push({ start: BigInt(row), end: BigInt(row + 1) });
          }
          if (intervals.length > 0) nullIntervals.set(fragment.id, intervals);
        }
        assert.deepEqual(Array.from({ length: columns[0].length }, (_, row) =>
          columns.map((values) => values[row])), expected, field.name);
        const metadata = readProtoFields(segment.metadata);
        const covered = parseLanceRoaringDeletionVector(metadata.find((item) => item.number === 5).bytes, 2n);
        const coveredIds = new Set(fieldIndex === 4 ? [1n] : [0n, 1n]);
        assert.deepEqual(new Set(covered.values()), coveredIds);
        if (storeNullBitmap) {
          const bitmaps = parseLanceRowAddrTreeMap(await reader.readGlobalBuffer(1), coveredIds, fragmentRows);
          assert.deepEqual(bitmaps, nullIntervals, field.name);
        }
      }
    }
  } finally { await rm(directory, { recursive: true, force: true }); }
});
