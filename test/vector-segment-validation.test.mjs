import assert from 'node:assert/strict';
import { test } from 'node:test';
import { asRandomAccessFile } from '../dist/io/random-access-file.js';
import { encodeProtoBytes } from '../dist/protobuf/writer.js';
import { writeLanceRoaringDeletionVector } from '../dist/table/deletion-vector.js';
import { parseLanceIndexSection } from '../dist/table/index-section.js';
import { LanceVectorTopK, readLanceIvfFlatCandidates } from '../dist/table/vector-index-search.js';
import {
  buildLanceIvfFlatIndexSegment, buildLanceIvfPqIndexSegment, buildLanceIvfRqIndexSegment,
  buildLanceIvfSqIndexSegment,
} from '../dist/table/vector-index-writer.js';

const field = { id: 0, parentId: -1, name: 'vector', kind: 'leaf', nullable: true,
  logicalType: 'fixed_size_list:float:4', metadata: new Map() };
const base = { uuid: new Uint8Array(16), name: 'vector', datasetVersion: 1n,
  fragmentBitmap: writeLanceRoaringDeletionVector([0n]), field,
  rows: Array.from({ length: 20 }, (_, index) => ({ rowAddress: BigInt(index), vector: [1, 2, 3, 4] })),
  metric: 'l2', numPartitions: 3, targetPartitionSize: 8192, maxIterations: 3, sampleRate: 8, seed: 42 };

test('validates vector segment inputs before training', () => {
  for (const [build, extra, name] of [
    [buildLanceIvfFlatIndexSegment, {}, 'IVF_FLAT'],
    [buildLanceIvfPqIndexSegment, { numBits: 4, numSubVectors: 2 }, 'IVF_PQ'],
    [buildLanceIvfSqIndexSegment, { numBits: 8 }, 'IVF_SQ'],
    [buildLanceIvfRqIndexSegment, { numBits: 3, rotationType: 'fast' }, 'IVF_RQ'],
  ]) {
    for (const [changes, message] of [
      [{ field: { ...field, logicalType: 'float' } }, /FixedSizeList/u],
      [{ rows: [] }, /at least one finite/u],
      [{ numPartitions: 0 }, /partition count/u],
      [{ numPartitions: 4097 }, /partition count/u],
      [{ rows: [{ rowAddress: 0n, vector: [1, 2] }] }, /finite vectors/u],
      [{ rows: [{ rowAddress: 0n, vector: [1, 2, 3, NaN] }] }, /finite vectors/u],
    ]) {
      assert.throws(() => build({ ...base, ...extra, ...changes }), { lanceCode: 'INVALID_ARGUMENT', message }, name);
    }
  }
  for (const [build, changes, message] of [
    [buildLanceIvfPqIndexSegment, { numBits: 3, numSubVectors: 2 }, /numBits/u],
    [buildLanceIvfPqIndexSegment, { numBits: 4, numSubVectors: 3 }, /evenly divide/u],
    [buildLanceIvfPqIndexSegment, { numBits: 4, numSubVectors: 1 }, /must be even/u],
    [buildLanceIvfSqIndexSegment, { numBits: 4 }, /8-bit/u],
    [buildLanceIvfRqIndexSegment, { numBits: 0, rotationType: 'fast' }, /numBits/u],
    [buildLanceIvfRqIndexSegment, { numBits: 3, rotationType: 'other' }, /rotationType/u],
    [buildLanceIvfRqIndexSegment, { numBits: 3, rotationType: 'fast', metric: 'cosine', pca: {} }, /L2 metric/u],
    [buildLanceIvfRqIndexSegment, { numBits: 3, rotationType: 'fast', pca: {}, trainedPcaModel: {} }, /not both/u],
    [buildLanceIvfRqIndexSegment, { numBits: 3, rotationType: 'fast', trainedPcaModel: {} }, /dimensions/u],
  ]) assert.throws(() => build({ ...base, ...changes }), { lanceCode: 'INVALID_ARGUMENT', message });
});

test('writes and searches HNSW indexes with empty IVF partitions', async () => {
  for (const [build, extra] of [
    [buildLanceIvfFlatIndexSegment, {}],
    [buildLanceIvfPqIndexSegment, { numBits: 4, numSubVectors: 2 }],
    [buildLanceIvfSqIndexSegment, { numBits: 8 }],
  ]) {
    const segment = build({ ...base, ...extra, hnsw: { maxConnections: 4, constructionEf: 8, maxLevel: 3 } });
    const metadata = parseLanceIndexSection(encodeProtoBytes(1, segment.metadata)).indices[0];
    const storage = { async open(path) {
      return asRandomAccessFile(path.endsWith('auxiliary.idx') ? segment.auxiliaryFileContents : segment.indexFileContents);
    } };
    const result = await readLanceIvfFlatCandidates(storage, { fields: [field], basePaths: [] }, metadata,
      0, [1, 2, 3, 4], 3, new LanceVectorTopK(5));
    assert.equal(result.candidates.length, 5);
    assert.equal(new Set(result.candidates.map((row) => row.rowAddress)).size, 5);
    assert.ok(result.candidates.every((row) => Number.isFinite(row.distance)));
  }
});
