import assert from 'node:assert/strict';
import { test } from 'node:test';
import { encodeLanceFieldDescriptor } from '../dist/file/writer.js';
import { concatBytes, encodeProtoBytes as bytes, encodeProtoInt32 as int32,
  encodeProtoString as string, encodeProtoUint as uint } from '../dist/protobuf/writer.js';
import { writeLanceRoaringDeletionVector } from '../dist/table/deletion-vector.js';
import { parseLanceFragmentTreeNode, parseLanceFragmentTreeRoot, parseLanceManifest,
  parseLanceManifestDataOverlay, parseLanceManifestTreeFragment } from '../dist/table/manifest.js';
import { encodeLanceManifestDataFile, encodeLanceManifestFragment } from '../dist/table/manifest-writer.js';

const version = uint(3, 3n);
const field = (id = 0, logicalType = 'int32', parentId = -1) => ({
  id, parentId, name: `field_${id}`, logicalType, kind: 'leaf', nullable: true, metadata: new Map(),
});
const schema = (...fields) => fields.map((item) => bytes(1, encodeLanceFieldDescriptor(item)));
const flags = (reader, writer) => [uint(9, reader), uint(10, writer)];
const manifest = (...parts) => parseLanceManifest(concatBytes(parts));
const metadata = (key, value) => bytes(5, concatBytes([string(1, key), bytes(2, new TextEncoder().encode(value))]));
const format = (value) => bytes(15, concatBytes([string(1, 'lance'), string(2, value)]));
const file = { path: 'data.lance', fieldIds: [0], columnIndices: [0], fileMajorVersion: 2,
  fileMinorVersion: 2, fileSizeBytes: 8n, fileMetadataSizeBytes: 0n };
const fileBytes = (overrides = {}) => encodeLanceManifestDataFile({ ...file, ...overrides });
const bitmap = (...offsets) => writeLanceRoaringDeletionVector(offsets.map(BigInt));
const overlay = (...parts) => concatBytes(parts);
const fragment = (overlays = []) => bytes(2, encodeLanceManifestFragment({
  id: 0n, physicalRows: 3n, files: [file], overlays, metadata: new Map(),
}));

function fails(parts, message, lanceCode = 'CORRUPT_FILE') {
  assert.throws(() => manifest(...parts), { lanceCode, message });
}

test('validates manifest versions, feature flags, and field allocation', () => {
  assert.equal(manifest(version, ...schema(field())).fields.length, 1);
  fails([], /no version/);
  fails([version, uint(14, 1n), uint(14, 2n)], /next row id is repeated/);
  fails([version, ...flags(1n << 30n, 0n)], /unknown reader feature/, 'UNSUPPORTED_FEATURE');
  fails([version, ...flags(1n << 9n, 0n)], /unsupported reader feature/, 'UNSUPPORTED_FEATURE');
  for (const bit of [6, 12, 14, 16, 19, 23]) {
    const flag = 1n << BigInt(bit);
    fails([version, ...flags(flag, 0n)], /feature flags must be paired/);
    fails([version, ...flags(0n, flag)], /feature flags must be paired/);
  }
  fails([version, ...schema(field(), field())], /duplicate field ids/);
  fails([version, ...schema(field(-1))], /reserved negative field id/);
  fails([version, ...schema(field(0, 'int32', 9))], /Missing parent field/);
  fails([version, ...schema(field(0, 'int32', 1), field(1, 'int32', 0))], /parents contain a cycle/);
  fails([version, uint(14, 1n)], /next row id requires stable row IDs/);
  fails([version, uint(10, 1n << 15n)], /allocator metadata/);
  fails([version, int32(24, 0)], /allocator metadata/);
  fails([version, uint(10, 1n << 15n), int32(24, -2)], /Maximum allocated field id/);
  fails([version, ...schema(field(2)), uint(10, 1n << 15n), int32(24, 1)], /allocator high-water mark/);
  assert.equal(manifest(version, ...schema(field(2)), uint(10, 1n << 15n), int32(24, 2)).maxAllocatedFieldId, 2);
});

test('validates decimal, managed Blob, and fragment-tree metadata', () => {
  const decimal = schema(field(0, 'decimal:32:9:2'));
  const decimalFlag = 1n << 23n;
  fails([version, ...decimal], /Decimal32\/64 schema requires both/);
  fails([version, ...decimal, ...flags(decimalFlag, decimalFlag), format('2.2')], /requires data storage version/);
  assert.equal(manifest(version, ...decimal, ...flags(decimalFlag, decimalFlag), format('2.3')).fields.length, 1);
  fails([version, metadata('lance.blob.managed', 'yes')], /metadata must be true or false/);
  fails([version, metadata('lance.blob.managed', 'true')], /requires both managed-Blob/);
  assert.equal(manifest(version, metadata('lance.blob.managed', 'false')).schemaMetadata.size, 1);
  fails([version, ...flags(1n << 12n, 1n << 12n)], /fragment-tree metadata and feature flags/);
  fails([version, bytes(22, new Uint8Array())], /unknown fragment-tree layout/, 'UNSUPPORTED_FEATURE');
  fails([version, bytes(22, bytes(1, new Uint8Array()))], /exactly one root/);
  fails([version, bytes(22, bytes(1, concatBytes([bytes(2, new Uint8Array(15)), uint(4, 1n)])))], /exactly 16 bytes/);
});

test('rejects duplicate base-path IDs in both manifest layouts', () => {
  const base = (id, path) => bytes(18, concatBytes([
    ...(id === undefined ? [] : [uint(1, id)]), string(4, path),
  ]));
  const tree = bytes(22, bytes(1, concatBytes([bytes(1, uint(3, 1n)), uint(4, 1n)])));
  for (const layout of [[], [...flags(1n << 12n, 1n << 12n), tree]]) {
    assert.equal(manifest(version, ...layout, base(undefined, 'first'), base(1n, 'second')).basePaths.length, 2);
    fails([version, ...layout, base(undefined, 'first'), base(0n, 'second')], /duplicate base-path ids/u);
    fails([version, ...layout, base(7n, 'first'), base(7n, 'second')], /duplicate base-path ids/u);
  }
});

test('validates overlay mappings, coverage, and manifest versions', () => {
  const shared = bytes(2, bitmap(0, 2));
  const filePart = bytes(1, fileBytes());
  const valid = overlay(filePart, shared, uint(3, 2n));
  const parsed = parseLanceManifestDataOverlay(valid, 3n);
  assert.deepEqual([...parsed.coverage.offsets.values()], [0n, 2n]);
  const cases = [
    [overlay(shared), /no mapped data fields/],
    [overlay(bytes(1, fileBytes({ fieldIds: [] })), shared), /no mapped data fields/],
    [overlay(bytes(1, fileBytes({ columnIndices: [] })), shared), /different lengths/],
    [overlay(bytes(1, fileBytes({ fieldIds: [0, 0], columnIndices: [0, 1] })), shared), /duplicate field mappings/],
    [overlay(filePart, filePart, shared), /more than one data file/],
    [overlay(filePart), /exactly one coverage/],
    [overlay(filePart, shared, bytes(4, new Uint8Array())), /exactly one coverage/],
    [overlay(filePart, bytes(4, new Uint8Array())), /coverage count/],
  ];
  for (const [data, message] of cases) {
    assert.throws(() => parseLanceManifestDataOverlay(data, 3n), { lanceCode: 'CORRUPT_FILE', message });
  }
  assert.equal(parseLanceManifestDataOverlay(overlay(shared), 3n, file).dataFile.path, file.path);
  fails([version, fragment([valid])], /overlays require the data-overlay/);
  fails([version, ...flags(64n, 64n), fragment([overlay(filePart, shared, uint(3, 4n))])], /committed version exceeds/);
  assert.equal(manifest(version, ...flags(64n, 64n), fragment([valid])).fragments.length, 1);
});

test('parses fragment-tree actions and validates their required fields', () => {
  const mutation = (sequence, action) => bytes(2, concatBytes([uint(1, sequence), bytes(2, action)]));
  const action = (tag, ...fields) => bytes(tag, concatBytes(fields));
  const deletion = concatBytes([uint(1, 1n), uint(2, 1n), uint(3, 4n), uint(4, 1n)]);
  const actions = [
    action(1, uint(1, 0n), uint(4, 3n)), uint(2, 0n),
    action(3, uint(1, 0n), bytes(2, fileBytes())),
    action(4, uint(1, 0n), string(2, 'data.lance')),
    action(5, uint(1, 0n), bytes(2, deletion)), action(6, uint(1, 0n)),
    action(7, uint(1, 0n), string(2, 'old.lance'), string(3, 'new.lance'), uint(4, 8n), uint(5, 2n)),
  ];
  const mutations = actions.map((entry, index) => mutation(BigInt(index + 1), entry));
  const root = parseLanceFragmentTreeRoot(concatBytes([...mutations, uint(3, 8n)]));
  assert.deepEqual(root.buffer.map(({ action: entry }) => entry.kind), [
    'upsert_fragment', 'remove_fragment', 'add_data_file', 'remove_data_file',
    'add_deletion_file', 'clear_deletion_file', 'replace_data_file',
  ]);
  assert.equal(root.buffer[6].action.baseId, 2);
  assert.equal(parseLanceFragmentTreeNode(concatBytes(mutations)).buffer.length, 7);

  for (const [entry, message] of [
    [new Uint8Array(), /exactly one action/], [action(3), /no data file/],
    [action(4), /no path/], [action(5), /no deletion file/], [action(6), /fragment id is missing/],
    [action(7, string(2, 'old')), /missing a path/],
  ]) {
    assert.throws(() => parseLanceFragmentTreeRoot(concatBytes([mutation(1n, entry), uint(3, 2n)])),
      { lanceCode: 'CORRUPT_FILE', message });
  }
  assert.throws(() => parseLanceFragmentTreeRoot(concatBytes([mutation(0n, actions[1]), uint(3, 1n)])),
    { lanceCode: 'CORRUPT_FILE', message: /must be nonzero/ });
  assert.throws(() => parseLanceFragmentTreeNode(uint(9, 1n)), { lanceCode: 'UNSUPPORTED_FEATURE' });
});

test('validates deletion files and fragment-tree leaf metadata', () => {
  const deletion = (...fields) => bytes(3, concatBytes(fields));
  const fragmentBytes = (...fields) => concatBytes([uint(1, 0n), uint(4, 3n), ...fields]);
  const wrap = (...fields) => bytes(2, fragmentBytes(...fields));
  fails([version, wrap(deletion(uint(1, 2n)))], /Unknown Lance deletion file type/, 'UNSUPPORTED_FEATURE');
  fails([version, wrap(deletion(uint(1, 1n), string(5, '_deletions/a.bin'), bytes(8, bitmap(1))))], /both path and inline/);
  const inlineFlags = 1n << 19n;
  fails([version, wrap(deletion(bytes(8, bitmap(1))))], /inline deletion vectors require both feature flags/);
  fails([version, wrap(deletion(string(5, '_deletions/../a.arrow')))], /not normalized/);
  fails([version, wrap(deletion(uint(4, 4n)))], /deleted row count exceeds/);
  for (const fileType of [0n, 1n]) {
    const parsed = manifest(version, ...flags(inlineFlags, inlineFlags),
      wrap(deletion(uint(1, fileType), uint(4, 1n), bytes(8, bitmap(1)))));
    assert.equal(parsed.fragments[0].deletionFile.numDeletedRows, 1n);
    assert.equal(parsed.fragments[0].deletionFile.fileType, Number(fileType));
  }
  assert.throws(() => parseLanceManifestTreeFragment(1n, uint(4, 3n), [], []), { lanceCode: 'CORRUPT_FILE' });
  assert.throws(() => parseLanceManifestTreeFragment(1n, fragmentBytes(bytes(2, fileBytes())), [], []),
    { lanceCode: 'CORRUPT_FILE', message: /omit id, files, and overlays/ });
  assert.throws(() => parseLanceManifestTreeFragment(1n, fragmentBytes(deletion()), [], []),
    { lanceCode: 'CORRUPT_FILE', message: /include a deleted-row count/ });
});
