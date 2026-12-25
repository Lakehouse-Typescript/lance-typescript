import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import * as arrow from 'arrow-typescript';
import { createLanceDataset, LanceDataset, LanceFileReader } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';
import { readProtoFields } from '../dist/protobuf/wire.js';

function plain(value) {
  if (value === null || typeof value !== 'object') return value;
  if (Array.isArray(value) || ArrayBuffer.isView(value) || typeof value[Symbol.iterator] === 'function') {
    return Array.from(value, plain);
  }
  return Object.fromEntries(Object.entries(value).map(([key, item]) => [key, plain(item)]));
}

test('round-trips nested Lists, Structs, and Maps with mixed empty and null values', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-dense-nested-'));
  const list = (type) => arrow.list(type, true);
  const map = (type) => ({ kind: 'map', child: arrow.field('entries', arrow.struct([
    arrow.field('key', 'utf8', false), arrow.field('value', type, true),
  ]), false), keysSorted: false });
  const cases = [
    [list(list('int32')), (i) => [null, [], [i, null, i + 1], [i + 2]]],
    [list(arrow.struct([arrow.field('text', 'utf8', true)])), (i) =>
      [{ text: `shared value ${i % 7}` }, { text: i % 2 ? null : 'é' }]],
    [map(list('int32')), (i) => new Map([['a', [i, null]], ['b', i % 2 ? [] : [i + 1]]])],
    [list(map('utf8')), (i) => [new Map(), new Map([['a', `value-${i % 5}`], ['b', null]])]],
  ];
  try {
    for (const [index, [type, make]] of cases.entries()) {
      const values = Array.from({ length: 96 }, (_, i) => i % 11 === 0 ? null : i % 13 === 0
        ? type.kind === 'map' ? new Map() : []
        : make(i));
      const vector = arrow.vectorFromArray(values, type);
      const expected = Array.from(vector, plain);
      const input = arrow.tableFromArrays({ value: vector }, arrow.schema([arrow.field('value', type, true)]));
      const storage = new NodeLanceStorage(join(directory, String(index)));
      await createLanceDataset(storage, input, { fileVersion: { major: 2, minor: 3 } });
      const dataset = await LanceDataset.open(storage, { enableUnstableFileVersion23: true });
      const scanned = [];
      for await (const batch of dataset.scanBatches([0], { batchSize: 17 })) {
        scanned.push(...Array.from(batch.getChildAt(0), plain));
      }
      assert.deepEqual(scanned, expected, String(index));
      const indices = [95, 0, 13, 1, 95];
      const selected = await dataset.take(indices.map(BigInt), [0]);
      assert.deepEqual(Array.from(selected.getChildAt(0), plain), indices.map((i) => expected[i]));

      const file = await storage.open('data/' + dataset.manifest.fragments[0].files[0].path);
      try {
        const reader = await LanceFileReader.open(file, { enableUnstableFileVersion23: true });
        const pages = (await reader.readColumn(0)).pages;
        assert.ok(pages.length > 0, String(index));
        const structure = readProtoFields(pages[0].encoding.layoutPayload).find((field) => field.number === 1);
        const structureKind = readProtoFields(structure.bytes)[0].number;
        assert.ok([1, 2].includes(structureKind), String(index));
        if (index < 2) {
          assert.equal(pages.length, 1, String(index));
          assert.equal(structureKind, 1, String(index));
        }
      } finally { await file.close?.(); }
    }
  } finally { await rm(directory, { recursive: true, force: true }); }
});
