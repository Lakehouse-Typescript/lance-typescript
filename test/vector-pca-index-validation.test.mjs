import assert from 'node:assert/strict';
import { test } from 'node:test';
import { LanceFileReader } from '../dist/file/reader.js';
import { writeLanceFile } from '../dist/file/writer.js';
import { encodeProtoBytes } from '../dist/protobuf/writer.js';
import { writeLanceRoaringDeletionVector } from '../dist/table/deletion-vector.js';
import { parseLanceIndexSection } from '../dist/table/index-section.js';
import { readLanceIvfRqPcaModel } from '../dist/table/vector-index-search.js';
import { buildLanceIvfRqIndexSegment } from '../dist/table/vector-index-writer.js';

const field = { id: 0, parentId: -1, name: 'vector', kind: 'leaf', nullable: true,
  logicalType: 'fixed_size_list:float:4', metadata: new Map() };
const encode = new TextEncoder();

test('validates and closes PCA index files at local and external locations', async () => {
  const rows = Array.from({ length: 16 }, (_, index) => ({ rowAddress: BigInt(index),
    vector: [index, index % 3, Math.sin(index), Math.cos(index)] }));
  const segment = buildLanceIvfRqIndexSegment({ uuid: new Uint8Array(16), name: 'pca', datasetVersion: 1n,
    fragmentBitmap: writeLanceRoaringDeletionVector([0n]), field, rows, metric: 'l2', numPartitions: 2,
    targetPartitionSize: 8192, maxIterations: 3, sampleRate: 16, seed: 42,
    numBits: 3, rotationType: 'matrix', pca: { dimension: 2 } });
  const metadata = parseLanceIndexSection(encodeProtoBytes(1, segment.metadata)).indices[0];
  const manifest = { fields: [field], basePaths: [] };
  const reader = await LanceFileReader.open(segment.indexFileContents);
  const buffers = await Promise.all([reader.readGlobalBuffer(1), reader.readGlobalBuffer(2)]);
  const rewrite = (key, value) => {
    const properties = new Map(reader.schema.metadata);
    if (value === undefined) properties.delete(key);
    else properties.set(key, encode.encode(value));
    return writeLanceFile({ version: reader.version, schema: { ...reader.schema, metadata: properties },
      numRows: 0n, columns: [], globalBuffers: buffers });
  };
  let closed = 0;
  const open = (bytes) => ({ size: BigInt(bytes.length),
    async read(offset, length) { return bytes.subarray(Number(offset), Number(offset) + length); },
    async close() { closed += 1; },
  });
  const local = (bytes) => ({ async open() { return open(bytes); } });
  const model = await readLanceIvfRqPcaModel(local(segment.indexFileContents), manifest, metadata, 0);
  assert.equal(model.inputDimension, 4);
  assert.equal(model.outputDimension, 2);
  assert.equal(closed, 1);

  for (const [key, value, message] of [
    ['lance:index', undefined, /no physical index configuration/u],
    ['lance:index', '{', /not valid JSON/u],
    ['lance:index', 'null', /must be a JSON object/u],
    ['lance:index', '{"type":"IVF_RQ","distance_type":"cosine"}', /require IVF_RQ with the L2 metric/u],
    ['lance:index', '{"type":"IVF_FLAT","distance_type":"l2"}', /require IVF_RQ with the L2 metric/u],
    ['lance:pca', undefined, /invalid PCA global buffer reference/u],
    ['lance:pca', '0', /invalid PCA global buffer reference/u],
    ['lance:pca', '3', /out of range/u],
    ['lance:pca', '9007199254740992', /out of range/u],
  ]) {
    const before = closed;
    await assert.rejects(readLanceIvfRqPcaModel(local(rewrite(key, value)), manifest, metadata, 0),
      { lanceCode: 'CORRUPT_FILE', message });
    assert.equal(closed, before + 1);
  }
  await assert.rejects(readLanceIvfRqPcaModel(local(segment.indexFileContents), manifest, metadata, 9),
    { lanceCode: 'CORRUPT_FILE', message: /input dimension/u });
  await assert.rejects(readLanceIvfRqPcaModel(local(segment.indexFileContents),
    { ...manifest, fields: [{ ...field, logicalType: 'fixed_size_list:float:3' }] }, metadata, 0),
  { lanceCode: 'CORRUPT_FILE', message: /input dimension/u });
  for (const changes of [{ indexVersion: 3 }, { indexFeatureFlags: 1n }, { files: [] }]) {
    await assert.rejects(readLanceIvfRqPcaModel(local(segment.indexFileContents), manifest, { ...metadata, ...changes }, 0),
      { lanceCode: 'CORRUPT_FILE' });
  }
  const invalidPath = { ...metadata, files: [{ ...metadata.files[0], path: '../index.idx' }] };
  await assert.rejects(readLanceIvfRqPcaModel(local(segment.indexFileContents), manifest, invalidPath, 0),
    { lanceCode: 'IO_FAILURE' });

  const external = { ...metadata, baseId: 7 };
  const externalManifest = { ...manifest, basePaths: [{ id: 7, path: 's3://bucket/root', isDatasetRoot: true }] };
  const paths = [];
  const storage = { async openBasePath(base, path) { paths.push([base, path]); return open(segment.indexFileContents); } };
  assert.deepEqual(await readLanceIvfRqPcaModel(storage, externalManifest, external, 0), model);
  assert.equal(paths[0][0], 's3://bucket/root');
  assert.match(paths[0][1], /^_indices\/[^/]+\/index\.idx$/u);
  await assert.rejects(readLanceIvfRqPcaModel(storage, manifest, external, 0), { lanceCode: 'IO_FAILURE' });
  await assert.rejects(readLanceIvfRqPcaModel(local(segment.indexFileContents), externalManifest, external, 0),
    { lanceCode: 'IO_FAILURE' });
  const controller = new AbortController();
  controller.abort(new Error('cancelled'));
  const before = closed;
  await assert.rejects(readLanceIvfRqPcaModel(local(segment.indexFileContents), manifest, metadata, 0,
    { signal: controller.signal }), /cancelled/u);
  assert.equal(closed, before + 1);
});
