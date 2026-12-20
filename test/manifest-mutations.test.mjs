import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { test } from 'node:test';
import { LanceError } from '../dist/errors.js';
import { validateLanceFieldParentGraph } from '../dist/file/descriptor.js';
import { concatBytes, encodeProtoBytes, encodeProtoUint } from '../dist/protobuf/writer.js';
import { parseLanceManifestFileFooter } from '../dist/table/manifest-file.js';
import { getEncodedLanceManifestFields, parseLanceManifest } from '../dist/table/manifest.js';
import { protobufMutations } from './helpers/protobuf-mutations.mjs';

const messages = {
  Manifest: { 1: 'Field', 2: 'Fragment', 5: 'MapEntry', 15: 'Format', 16: 'MapEntry', 18: 'BasePath', 19: 'MapEntry' },
  Field: { 8: 'Dictionary', 10: 'MapEntry' },
  Fragment: { 2: 'DataFile', 3: 'Deletion', 11: 'Overlay', 16: 'MapEntry' },
  Overlay: { 1: 'DataFile', 4: 'Coverage' },
  Coverage: {}, DataFile: {}, Deletion: {}, MapEntry: {}, Dictionary: {}, Format: {}, BasePath: {},
};

for (const name of ['v2.3-shapes', 'v2.2-nested-maps', 'v2.2-deletions', 'v2.2-nested-blobs']) {
  test(`validates and preserves mutated ${name} manifest metadata`, async () => {
    const url = new URL(`./fixtures/upstream-datasets/datasets/${name}/_versions/18446744073709551614.manifest`, import.meta.url);
    const file = new Uint8Array(await readFile(url));
    const { manifestPosition } = parseLanceManifestFileFooter(file.subarray(file.length - 16), BigInt(file.length));
    const bytes = file.subarray(Number(manifestPosition) + 4, file.length - 16);
    assert.ok(parseLanceManifest(bytes).version > 0n);
    let accepted = 0;
    let rejected = 0;
    for (const mutation of protobufMutations(bytes, 'Manifest', messages)) {
      let manifest;
      try {
        manifest = parseLanceManifest(mutation);
      } catch (error) {
        assert.ok(error instanceof LanceError && ['CORRUPT_FILE', 'UNSUPPORTED_FEATURE', 'UNSUPPORTED_VERSION']
          .includes(error.lanceCode), `${name}: ${error.name} ${error.message}`);
        rejected += 1;
        continue;
      }
      accepted += 1;
      assert.ok(manifest.version >= 0n);
      assert.equal(new Set(manifest.fields.map((field) => field.id)).size, manifest.fields.length);
      assert.ok(manifest.fields.every((field) => field.id >= 0));
      validateLanceFieldParentGraph(manifest.fields);
      assert.deepEqual(concatBytes(getEncodedLanceManifestFields(manifest).map((field) => field.encoded)), mutation);
    }
    assert.ok(accepted > 0 && rejected > 0);
    for (const malformed of [Uint8Array.of(128), encodeProtoBytes(3, new Uint8Array()),
      concatBytes([bytes, encodeProtoUint(14, 1n), encodeProtoUint(14, 2n)])]) {
      assert.throws(() => parseLanceManifest(malformed), { lanceCode: 'CORRUPT_FILE' });
    }
  });
}
