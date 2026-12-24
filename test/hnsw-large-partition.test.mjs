import assert from 'node:assert/strict';
import { test } from 'node:test';
import { buildLanceIvfSqIndexSegment } from '../dist/table/vector-index-writer.js';

test('builds deterministic HNSW graphs above the dense cache threshold', () => {
  const rows = Array.from({ length: 2050 }, (_, id) => ({
    rowAddress: BigInt(id),
    vector: Array.from({ length: 16 }, (_, column) => Math.sin(id * 17 + column * 13)),
  }));
  const field = { id: 1, parentId: -1, name: 'vector', kind: 'leaf', nullable: false,
    logicalType: 'fixed_size_list:float:16', metadata: new Map() };
  const input = { uuid: new Uint8Array(16), name: 'vectors', datasetVersion: 1n,
    fragmentBitmap: new Uint8Array([0]), field, rows, metric: 'l2', numPartitions: 1,
    targetPartitionSize: 8192, maxIterations: 2, sampleRate: 1, numBits: 8, seed: 42,
    hnsw: { maxConnections: 4, constructionEf: 8, maxLevel: 4 } };
  const first = buildLanceIvfSqIndexSegment(input).indexFileContents;
  const second = buildLanceIvfSqIndexSegment(input).indexFileContents;
  assert.ok(first.length > 0);
  assert.deepEqual(first, second);
});
