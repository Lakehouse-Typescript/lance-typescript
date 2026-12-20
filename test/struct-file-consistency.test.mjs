import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Field, Int32, Schema, Struct, Table, vectorFromArray } from 'apache-arrow';
import { createLanceDataset, LanceDataset } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';
import { writeLanceManifestFile } from '../dist/table/manifest-writer.js';
import { formatLanceManifestPath } from '../dist/table/version-path.js';

for (const minor of [2, 3]) {
  test(`checks nullable Struct schemas against their data files in Lance 2.${minor}`, async () => {
    const directory = await mkdtemp(join(tmpdir(), 'lance-struct-consistency-'));
    try {
      const storage = new NodeLanceStorage(directory);
      const inner = new Struct([new Field('number', new Int32(), true)]);
      const root = new Struct([new Field('inner', inner, true)]);
      const field = new Field('root', root, true);
      const input = new Table(new Schema([field]), { root: vectorFromArray([
        null, { inner: null }, { inner: { number: 3 } },
      ], root) });
      const base = await createLanceDataset(storage, input, { fileVersion: { major: 2, minor } });
      const cases = [
        (field) => field.name === 'inner' ? { ...field, nullable: false } : field,
        (field) => field.name === 'number' ? { ...field, nullable: false } : field,
        (field) => field.name === 'number' ? { ...field, logicalType: 'int64' } : field,
      ];
      for (const [index, change] of cases.entries()) {
        const version = BigInt(index + 2);
        const manifest = { ...base.manifest, version, fields: base.schema.map(change) };
        assert.equal(await storage.writeIfAbsent(formatLanceManifestPath(version), writeLanceManifestFile(manifest)), true);
        const dataset = await LanceDataset.open(storage, { version, enableUnstableFileVersion23: minor === 3 });
        await assert.rejects(async () => {
          for await (const _batch of dataset.scanBatches([0])) { /* consume */ }
        }, { lanceCode: 'CORRUPT_FILE' });
        await assert.rejects(() => dataset.take([0n, 2n], [0]), { lanceCode: 'CORRUPT_FILE' });
      }
    } finally { await rm(directory, { recursive: true, force: true }); }
  });
}
