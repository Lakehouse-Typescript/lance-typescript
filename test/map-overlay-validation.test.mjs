import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Field, Int32, Map_, Schema, Struct, Table, Utf8, vectorFromArray } from 'apache-arrow';
import { createLanceDataset, LanceDataset } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';
import { concatBytes, encodeProtoBytes, encodeProtoUint } from '../dist/protobuf/writer.js';
import { writeLanceRoaringDeletionVector } from '../dist/table/deletion-vector.js';
import { encodeLanceManifestDataFile, writeLanceManifestFile } from '../dist/table/manifest-writer.js';
import { formatLanceManifestPath } from '../dist/table/version-path.js';

const map = (value) => new Map_(new Field('entries', new Struct([
  new Field('key', new Utf8(), false), new Field('value', value, true),
]), false));

test('rejects covered Map overlays while allowing empty coverage and unrelated fields', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-map-overlays-'));
  try {
    for (const [index, type] of [map(new Int32()), map(map(new Int32()))].entries()) {
      const storage = new NodeLanceStorage(join(directory, String(index)));
      const value = index === 0 ? new Map([['a', 1]]) : new Map([['a', new Map([['b', 1]])]]);
      const input = new Table(new Schema([new Field('id', new Int32(), false), new Field('map', type, true)]), {
        id: vectorFromArray([1, 2], new Int32()), map: vectorFromArray([value, null], type),
      });
      const base = await createLanceDataset(storage, input);
      const mapField = base.schema.find((field) => field.name === 'map');
      const keyField = base.schema.find((field) => field.name === 'key');
      const file = base.manifest.fragments[0].files[0];
      const mappingIndex = file.fieldIds.indexOf(keyField.id);
      const overlayFile = { ...file, fieldIds: [keyField.id], columnIndices: [file.columnIndices[mappingIndex]] };
      for (const [version, offsets] of [[2n, []], [3n, [0n]]]) {
        const overlay = concatBytes([encodeProtoBytes(1, encodeLanceManifestDataFile(overlayFile)),
          encodeProtoBytes(2, writeLanceRoaringDeletionVector(offsets)), encodeProtoUint(3, 1n)]);
        const manifest = { ...base.manifest, version, readerFeatureFlags: base.manifest.readerFeatureFlags | 64n,
          writerFeatureFlags: base.manifest.writerFeatureFlags | 64n,
          fragments: [{ ...base.manifest.fragments[0], overlays: [overlay] }] };
        assert.equal(await storage.writeIfAbsent(formatLanceManifestPath(version), writeLanceManifestFile(manifest)), true);
        const dataset = await LanceDataset.open(storage, { version, enableUnstableDataOverlayFiles: true });
        const scan = async (fields) => {
          const result = [];
          for await (const batch of dataset.scanBatches(fields)) result.push(...batch.getChildAt(0));
          return result;
        };
        assert.deepEqual(await scan([0]), [1, 2]);
        if (offsets.length === 0) {
          assert.equal((await scan([mapField.id])).length, 2);
          assert.equal((await dataset.take([0n, 1n], [mapField.id])).numRows, 2);
        } else {
          await assert.rejects(() => scan([mapField.id]), { lanceCode: 'UNSUPPORTED_FEATURE', message: /Map scans require/u });
          await assert.rejects(() => dataset.take([0n], [mapField.id]), { lanceCode: 'UNSUPPORTED_FEATURE' });
        }
      }
    }
  } finally { await rm(directory, { recursive: true, force: true }); }
});
