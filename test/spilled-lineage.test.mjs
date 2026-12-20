import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Int32, tableFromArrays, vectorFromArray } from 'apache-arrow';
import { compactLanceDataset, createLanceDataset, deleteLanceRows, LanceDataset } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';
import { writePrimitiveLanceFile } from '../dist/file/primitive-writer.js';
import { writeLanceManifestFile } from '../dist/table/manifest-writer.js';
import { formatLanceManifestPath } from '../dist/table/version-path.js';

async function collect(values) {
  const result = [];
  for await (const value of values) result.push(value);
  return result;
}

test('reads spilled row lineage from physical columns', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-spilled-lineage-'));
  try {
    const storage = new NodeLanceStorage(directory);
    const table = tableFromArrays({ value: vectorFromArray([10, 20, 30], new Int32()) });
    const base = await createLanceDataset(storage, table, { enableStableRowIds: true });
    const ids = [-3, -4, -5];
    const fields = ids.map((id) => ({ id, parentId: -1, name: `lineage${id}`, kind: 'leaf',
      logicalType: 'uint64', nullable: false, metadata: new Map() }));
    const values = [[2n, 0n, 1n], [1n, 1n, 1n], [1n, 2n, 2n]];
    const file = writePrimitiveLanceFile({ version: { major: 2, minor: 2 },
      schema: { fields, metadata: new Map() },
      columns: ids.map((fieldId, index) => ({ fieldId, values: values[index] })) });
    const path = 'lineage.lance';
    assert.equal(await storage.writeIfAbsent(`data/${path}`, file), true);
    const fragment = base.manifest.fragments[0];
    const dataFile = { ...fragment.files[0], path, fieldIds: ids, columnIndices: [0, 1, 2],
      fileSizeBytes: BigInt(file.length) };
    const version = base.version + 1n;
    const manifest = { ...base.manifest, version,
      readerFeatureFlags: base.manifest.readerFeatureFlags | (1n << 11n),
      writerFeatureFlags: base.manifest.writerFeatureFlags | (1n << 11n),
      fragments: [{ ...fragment, files: [...fragment.files, dataFile], rowIdSequence: { kind: 'column' },
        createdAtVersionSequence: { kind: 'column' }, lastUpdatedAtVersionSequence: { kind: 'column' } }] };
    assert.equal(await storage.writeIfAbsent(formatLanceManifestPath(version), writeLanceManifestFile(manifest)), true);
    const dataset = await LanceDataset.open(storage);
    for (const [index, id] of ids.entries()) assert.deepEqual(await collect(dataset.scanPrimitiveColumn(id)), values[index]);
    const selected = await dataset.take([2n, 0n, 2n], ids);
    for (const [index, expected] of values.entries()) {
      assert.deepEqual(Array.from(selected.getChildAt(index)), [expected[2], expected[0], expected[2]]);
    }
    const deleted = await deleteLanceRows(storage, [{ fragmentId: fragment.id, rowOffsets: [1] }]);
    for (const [index, id] of ids.entries()) {
      assert.deepEqual(await collect(deleted.scanPrimitiveColumn(id)), [values[index][0], values[index][2]]);
    }
    const compacted = await compactLanceDataset(storage, { targetRowsPerFragment: 2 });
    for (const [index, id] of ids.entries()) {
      assert.deepEqual(await collect(compacted.scanPrimitiveColumn(id)), [values[index][0], values[index][2]]);
    }
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});

test('rejects mismatched and out-of-range spilled row IDs', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-invalid-lineage-'));
  try {
    const storage = new NodeLanceStorage(directory);
    const table = tableFromArrays({ value: vectorFromArray([10, 20, 30], new Int32()) });
    const base = await createLanceDataset(storage, table, { enableStableRowIds: true });
    const fragment = base.manifest.fragments[0];
    const cases = [
      ['uint32', [0, 1, 2], /schema does not match/],
      ['uint64', [0n, 3n, 1n], /exceeds the next row ID/],
      ['uint64', [0n, 1n], /schema does not match/],
    ];
    for (const [index, [logicalType, values, message]] of cases.entries()) {
      const field = { id: -3, parentId: -1, name: '_rowid', kind: 'leaf', logicalType,
        nullable: false, metadata: new Map() };
      const file = writePrimitiveLanceFile({ version: { major: 2, minor: 2 },
        schema: { fields: [field], metadata: new Map() }, columns: [{ fieldId: -3, values }] });
      const path = `lineage-${index}.lance`;
      assert.equal(await storage.writeIfAbsent(`data/${path}`, file), true);
      const dataFile = { ...fragment.files[0], path, fieldIds: [-3], columnIndices: [0],
        fileSizeBytes: BigInt(file.length) };
      const version = base.version + BigInt(index + 1);
      const manifest = { ...base.manifest, version,
        readerFeatureFlags: base.manifest.readerFeatureFlags | (1n << 11n),
        writerFeatureFlags: base.manifest.writerFeatureFlags | (1n << 11n),
        fragments: [{ ...fragment, files: [...fragment.files, dataFile], rowIdSequence: { kind: 'column' } }] };
      assert.equal(await storage.writeIfAbsent(formatLanceManifestPath(version), writeLanceManifestFile(manifest)), true);
      const dataset = await LanceDataset.open(storage, { version });
      await assert.rejects(() => collect(dataset.scanPrimitiveColumn(-3)), { lanceCode: 'CORRUPT_FILE', message });
    }
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});
