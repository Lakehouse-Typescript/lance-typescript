import assert from 'node:assert/strict';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { Int32, tableFromArrays, vectorFromArray } from 'apache-arrow';
import { createLanceDataset, LanceDataset } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';
import { LanceFileReader } from '../dist/file/reader.js';
import { LanceV1FileReader } from '../dist/file/v1-reader.js';
import { asRandomAccessFile } from '../dist/io/random-access-file.js';
import { readProtoFields } from '../dist/protobuf/wire.js';
import { concatBytes, encodeProtoUint } from '../dist/protobuf/writer.js';
import { readLanceFragmentTreeLeaf, readLanceV1FragmentTreeLeaf } from '../dist/table/fragment-tree-leaf-reader.js';
import { readLanceFragmentTreeFragments } from '../dist/table/fragment-tree-reader.js';

const fixtures = fileURLToPath(new URL('./fixtures/upstream-datasets/datasets/', import.meta.url));

function withoutEmbeddedSchema(bytes) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const offset = Number(view.getBigUint64(bytes.length - 16, true));
  const length = view.getUint32(offset, true);
  const fields = readProtoFields(bytes.subarray(offset + 4, offset + 4 + length));
  const metadata = concatBytes(fields.map((field) => field.number === 1 ? encodeProtoUint(1, 0n) : field.encoded));
  const prefix = new Uint8Array(4);
  new DataView(prefix.buffer).setUint32(0, metadata.length, true);
  return concatBytes([bytes.subarray(0, offset), prefix, metadata, bytes.subarray(offset + 4 + length)]);
}

function verify(fragments) {
  assert.deepEqual(fragments.map((fragment) => [fragment.id, fragment.physicalRows, fragment.files.length, fragment.overlays.length]),
    [[0n, 3n, 1, 1], [3n, 1n, 2, 0], [9n, 0n, 0, 0]]);
  assert.deepEqual(fragments[0].files[0].fieldIds, [0, 1]);
  assert.deepEqual(fragments[0].files[0].columnIndices, [0, 1]);
  assert.equal(fragments[1].files[1].baseId, 7);
  assert.deepEqual(fragments[1].files[1].columnIndices, []);
  assert.equal(fragments[0].overlays[0].length > 0, true);
}

for (const version of ['2.0', '2.2', 'legacy']) {
  test(`reads a native ${version} fragment-tree leaf`, async () => {
    const directory = await mkdtemp(join(tmpdir(), 'lance-native-leaf-'));
    try {
      const storage = new NodeLanceStorage(join(directory, 'table'));
      const base = await createLanceDataset(storage, tableFromArrays({ id: vectorFromArray([1], new Int32()) }));
      let contents;
      let legacySchema;
      if (version === 'legacy') {
        const legacy = await LanceDataset.open(new NodeLanceStorage(join(fixtures, 'fragment-leaf-legacy')));
        const file = legacy.manifest.fragments[0].files[0];
        contents = withoutEmbeddedSchema(await readFile(join(fixtures, 'fragment-leaf-legacy', 'data', file.path)));
        legacySchema = { schemaFields: legacy.schema, fileFieldIds: file.fieldIds };
        const reader = await LanceV1FileReader.openFromFile(asRandomAccessFile(contents), legacySchema);
        verify(await readLanceV1FragmentTreeLeaf(reader));
      } else {
        contents = await readFile(join(fixtures, `fragment-leaf-${version}.lance`));
        verify(await readLanceFragmentTreeLeaf(await LanceFileReader.open(contents)));
      }
      const path = '_bt/leaf/native.lance';
      assert.equal(await storage.writeIfAbsent(path, contents), true);
      const child = {
        path, minKey: 0n, numKeys: 3n, height: 0, numChildren: 0,
        totalRows: 4n, visibleRows: 4n, objectSize: BigInt(contents.length), materializedThroughActionSequence: 0n,
      };
      const manifest = {
        ...base.manifest, fragments: [], maxFragmentId: 9, fragmentTreePresent: true,
        basePaths: [{ id: 7, path: 'file:///external', isDatasetRoot: false }],
        readerFeatureFlags: base.manifest.readerFeatureFlags | 64n,
        writerFeatureFlags: base.manifest.writerFeatureFlags | 64n,
        fragmentTree: {
          root: { kind: 'inline', value: { children: [child], buffer: [], nextActionSequence: 1n } },
          mutationsSinceRoot: [], nextActionSequence: 1n,
        },
      };
      let resolutions = 0;
      const resolve = legacySchema === undefined ? undefined : async (request) => {
        assert.equal(request.path, path);
        resolutions += 1;
        return legacySchema;
      };
      const fragments = await readLanceFragmentTreeFragments(storage, manifest, undefined, undefined, false, resolve);
      verify(fragments);
      assert.equal(resolutions, version === 'legacy' ? 1 : 0);
    } finally {
      await rm(directory, { recursive: true, force: true });
    }
  });
}
