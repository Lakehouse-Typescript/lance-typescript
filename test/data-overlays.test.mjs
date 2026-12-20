import assert from 'node:assert/strict';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Field, FixedSizeList, Int32, List, Schema, Table, Utf8, vectorFromArray } from 'apache-arrow';
import { createLanceDataset, createLanceZoneMapIndex, LanceDataset, replaceLanceColumns } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';
import { concatBytes, encodeProtoBytes, encodeProtoUint } from '../dist/protobuf/writer.js';
import { writeLanceRoaringDeletionVector } from '../dist/table/deletion-vector.js';
import { writeLanceManifestFile } from '../dist/table/manifest-writer.js';
import { encodeLanceManifestDataFile } from '../dist/table/manifest-writer.js';
import { formatLanceManifestPath } from '../dist/table/version-path.js';

const schema = new Schema([
  new Field('id', new Int32(), false),
  new Field('label', new Utf8(), true),
  new Field('tensor', new FixedSizeList(2, new Field('item', new Int32(), true)), true),
  new Field('list', new List(new Field('item', new Int32(), true)), true),
]);

function table(rows) {
  return new Table(schema, Object.fromEntries(schema.fields.map((field) => [
    field.name, vectorFromArray(rows.map((row) => row[field.name]), field.type),
  ])));
}

function plain(value) {
  if (value === null || typeof value !== 'object') return value;
  if (typeof value.toJSON === 'function') return plain(value.toJSON());
  return Array.from(value, plain);
}

async function scan(dataset) {
  const rows = [];
  for await (const batch of dataset.scanBatches([0, 1, 2, 3], { batchSize: 2 })) {
    for (let row = 0; row < batch.numRows; row += 1) {
      rows.push(Object.fromEntries(schema.fields.map((field, column) => [
        field.name, plain(batch.getChildAt(column).get(row)),
      ])));
    }
  }
  return rows;
}

for (const minor of [1, 2]) {
  test(`reads shared and per-field data overlays in Lance 2.${minor}`, async () => {
    const directory = await mkdtemp(join(tmpdir(), 'lance-overlays-'));
    try {
      const root = join(directory, 'base');
      const storage = new NodeLanceStorage(root);
      const options = { fileVersion: { major: 2, minor } };
      const baseRows = Array.from({ length: 6 }, (_, id) => ({
        id, label: `base${id}`, tensor: [id, id + 1], list: [id],
      }));
      await createLanceDataset(storage, table(baseRows), options);
      const base = await createLanceZoneMapIndex(storage, 0, { rowsPerZone: 2 });
      const first = [
        { id: 10, label: 'first0', tensor: [10, 11], list: [10] },
        { id: 12, label: null, tensor: null, list: [] },
        { id: 14, label: 'first4', tensor: [14, null], list: null },
      ];
      const second = [
        { id: 21, label: 'second1', tensor: [21, 22], list: [21] },
        { id: 22, label: 'second2', tensor: [22, 23], list: [22, null] },
      ];
      const third = [
        { id: 30, label: 'third1', tensor: [32, 33], list: [30] },
        { id: 35, label: 'third4', tensor: null, list: null },
      ];
      async function overlayFile(name, rows) {
        const sourceRoot = join(directory, name);
        const source = await createLanceDataset(new NodeLanceStorage(sourceRoot), table(rows), options);
        const file = source.manifest.fragments[0].files[0];
        const path = `${name}.lance`;
        assert.equal(await storage.writeIfAbsent(`data/${path}`, await readFile(join(sourceRoot, 'data', file.path))), true);
        return encodeLanceManifestDataFile({ ...file, path });
      }
      const shared = (file, offsets, version) => concatBytes([
        encodeProtoBytes(1, file),
        encodeProtoBytes(2, writeLanceRoaringDeletionVector(offsets.map(BigInt))),
        encodeProtoUint(3, version),
      ]);
      const firstFile = await overlayFile('first', first);
      const secondFile = await overlayFile('second', second);
      const thirdFile = await overlayFile('third', third);
      const coverage = [[0, 5], [1, 4], [2, 3], [0, 1], [0, 1]];
      const sparse = concatBytes([
        encodeProtoBytes(1, thirdFile),
        encodeProtoUint(3, 3n),
        encodeProtoBytes(4, concatBytes(coverage.map((offsets) =>
          encodeProtoBytes(1, writeLanceRoaringDeletionVector(offsets.map(BigInt)))))),
      ]);
      const fragment = { ...base.manifest.fragments[0], overlays: [
        shared(secondFile, [1, 2], 2n), shared(firstFile, [0, 2, 4], 1n), sparse,
        shared(firstFile, [], 3n),
      ] };
      const version = base.version + 1n;
      const manifest = {
        ...base.manifest, version, fragments: [fragment],
        readerFeatureFlags: base.manifest.readerFeatureFlags | 64n,
        writerFeatureFlags: base.manifest.writerFeatureFlags | 64n,
      };
      const manifestBytes = await readFile(join(root, base.manifestPath));
      const indexOffset = Number(base.manifest.indexSectionPosition);
      const indexLength = manifestBytes.readUInt32LE(indexOffset);
      const indexSection = manifestBytes.subarray(indexOffset, indexOffset + 4 + indexLength);
      assert.equal(await storage.writeIfAbsent(formatLanceManifestPath(version),
        writeLanceManifestFile(manifest, { indexSection })), true);
      await assert.rejects(LanceDataset.open(storage), { lanceCode: 'UNSUPPORTED_FEATURE' });
      const dataset = await LanceDataset.open(storage, { enableUnstableDataOverlayFiles: true });
      const expected = [
        { ...baseRows[0], id: 30, label: 'first0', tensor: [10, 11], list: [30] },
        { ...baseRows[1], ...second[0], label: 'third1', list: null },
        { ...baseRows[2], ...second[1], tensor: [32, 33] },
        { ...baseRows[3], tensor: null },
        { ...first[2], label: 'third4' },
        { ...baseRows[5], id: 35 },
      ];
      assert.deepEqual(await scan(dataset), expected);
      for (const value of [0, 1, 3, 10, 21, 30, 35]) {
        const matched = [];
        for await (const batch of dataset.scanBatches([0], { predicate: { fieldId: 0, operator: 'eq', value } })) {
          matched.push(...batch.getChildAt(0));
        }
        assert.deepEqual(matched, expected.filter((row) => row.id === value).map((row) => row.id));
      }
      const selected = await dataset.take([5n, 2n, 0n, 2n], [0, 1, 2, 3]);
      for (let column = 0; column < 4; column += 1) {
        assert.deepEqual(Array.from(selected.getChildAt(column), plain),
          [5, 2, 0, 2].map((row) => expected[row][schema.fields[column].name]));
      }

      const writeOptions = { ...options, enableUnstableDataOverlayFiles: true };
      const labels = expected.map((_, index) => `replacement-${index}`);
      const labelField = schema.fields[1];
      const labelTable = new Table(new Schema([labelField]), {
        label: vectorFromArray(labels, labelField.type),
      });
      const replaced = await replaceLanceColumns(storage, [{ fragmentId: 0n, rows: labelTable }], writeOptions);
      const updated = expected.map((row, index) => ({ ...row, label: labels[index] }));
      assert.deepEqual(await scan(replaced), updated);
      assert.equal(replaced.manifest.fragments[0].overlays.length, fragment.overlays.length);

      const unchanged = await replaceLanceColumns(storage, [{ fragmentId: 0n, rows: labelTable }], {
        ...writeOptions, dataChange: false,
      });
      assert.deepEqual(await scan(unchanged), updated);
      assert.deepEqual(unchanged.manifest.fragments[0].overlays, replaced.manifest.fragments[0].overlays);

      const rewritten = await replaceLanceColumns(storage, [{ fragmentId: 0n, rows: table(updated) }], writeOptions);
      assert.deepEqual(await scan(rewritten), updated);
      assert.equal(rewritten.manifest.fragments[0].overlays.length, 0);
    } finally {
      await rm(directory, { recursive: true, force: true });
    }
  });
}
