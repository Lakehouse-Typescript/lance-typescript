import assert from 'node:assert/strict';
import { test } from 'node:test';
import { asRandomAccessFile } from '../dist/io/random-access-file.js';
import {
  parseLanceIndexSection, readLanceIndexSection, translateLanceIndexFragmentId,
  translateLanceIndexRowAddress, validateLanceIndexAliases, validateLanceIndexFeatures,
} from '../dist/table/index-section.js';
import {
  concatBytes, encodePackedUint64, encodeProtoBytes as bytes, encodeProtoInt32 as int32,
  encodeProtoString as string, encodeProtoUint as uint,
} from '../dist/protobuf/writer.js';

const uuid = Uint8Array.from({ length: 16 }, (_, i) => i);
const identity = bytes(1, bytes(1, uuid));
const alias = (local, committed) => bytes(14, concatBytes([uint(1, BigInt(local)), uint(2, BigInt(committed))]));
const section = (...fields) => bytes(1, concatBytes(fields));

test('reads index metadata, packed fields, and fragment aliases', async () => {
  const encoded = section(
    identity, int32(2, -1), encodePackedUint64(2, [3n, 7n]), string(3, 'name'), uint(4, 9n),
    bytes(5, Uint8Array.of(1, 2)), bytes(6, concatBytes([string(1, 'type.example/Index'), bytes(2, Uint8Array.of(8))])),
    int32(7, -2), uint(8, 100n), uint(9, 4n),
    bytes(10, concatBytes([string(1, 'index.lance'), uint(2, 17n), uint(3, 5n)])),
    encodePackedUint64(11, [4n, 6n]), bytes(13, concatBytes([string(1, 'key'), string(2, 'value')])),
    alias(1, 7), alias(2, 8), uint(15, 16n),
  );
  const parsed = parseLanceIndexSection(encoded);
  assert.deepEqual(parsed.indices[0], {
    uuid, fields: [-1, 3, 7], name: 'name', datasetVersion: 9n, fragmentBitmap: Uint8Array.of(1, 2),
    details: { typeUrl: 'type.example/Index', value: Uint8Array.of(8) }, indexVersion: -2, createdAt: 100n,
    baseId: 4, files: [{ path: 'index.lance', sizeBytes: 17n, fileMetadataSizeBytes: 5n }],
    coveringFields: [4, 6], metadata: new Map([['key', 'value']]),
    localFragmentAliases: new Map([[1, 7], [2, 8]]), indexFeatureFlags: 16n,
  });
  const aliases = parsed.indices[0].localFragmentAliases;
  assert.equal(translateLanceIndexFragmentId(aliases, 1n), 7n);
  assert.equal(translateLanceIndexFragmentId(aliases, 4n), 4n);
  assert.equal(translateLanceIndexFragmentId(aliases, 0xffff_ffffn), 0xffff_ffffn);
  assert.equal(translateLanceIndexRowAddress(aliases, (2n << 32n) | 19n), (8n << 32n) | 19n);
  const prefix = new Uint8Array(4);
  new DataView(prefix.buffer).setUint32(0, encoded.length, true);
  const file = asRandomAccessFile(concatBytes([prefix, encoded]));
  assert.deepEqual(await readLanceIndexSection(file, 0n), parsed);
  await assert.rejects(readLanceIndexSection(file, 0n, { maxBytes: encoded.length - 1 }), { lanceCode: 'UNSUPPORTED_FEATURE' });
  await assert.rejects(readLanceIndexSection(file, -1n), { lanceCode: 'CORRUPT_FILE' });
  await assert.rejects(readLanceIndexSection(asRandomAccessFile(prefix), 0n), { lanceCode: 'CORRUPT_FILE' });
});

test('validates index metadata and paired feature flags', () => {
  const bad = [
    section(string(3, 'missing UUID')), section(bytes(1, bytes(1, new Uint8Array(15)))),
    section(bytes(1, new Uint8Array())), section(identity, bytes(6, bytes(2, new Uint8Array()))),
    section(identity, alias(0xffff_ffff, 1)), section(identity, alias(1, 4), alias(2, 4)),
    section(identity, Uint8Array.of(0x15, 0, 0, 0, 0)),
  ];
  for (const encoded of bad) assert.throws(() => parseLanceIndexSection(encoded), { lanceCode: 'CORRUPT_FILE' });
  const index = (...fields) => parseLanceIndexSection(section(identity, ...fields)).indices;
  const aliases = index(alias(1, 2));
  const aliasFlag = 1n << 20n;
  validateLanceIndexAliases(aliases, aliasFlag, aliasFlag);
  assert.throws(() => validateLanceIndexAliases(aliases, aliasFlag, 0n), { lanceCode: 'CORRUPT_FILE' });
  const covering = index(int32(11, 3));
  const coveringFlag = 1n << 7n;
  assert.throws(() => validateLanceIndexFeatures(covering, 0n, 0n), { lanceCode: 'CORRUPT_FILE' });
  assert.throws(() => validateLanceIndexFeatures(covering, coveringFlag, coveringFlag), { lanceCode: 'UNSUPPORTED_FEATURE' });
  assert.throws(() => validateLanceIndexFeatures([], 1n << 13n, 0n), { lanceCode: 'CORRUPT_FILE' });
  const features = index(uint(15, 4n));
  assert.throws(() => validateLanceIndexFeatures(features, 0n, 0n), { lanceCode: 'CORRUPT_FILE' });
  assert.throws(() => validateLanceIndexFeatures(features, 1n << 24n, 1n << 24n), { lanceCode: 'UNSUPPORTED_FEATURE' });
  validateLanceIndexFeatures(index(), 0n, 0n);
});
