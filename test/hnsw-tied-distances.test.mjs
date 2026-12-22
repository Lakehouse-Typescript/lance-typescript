import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { test } from 'node:test';

test('builds HNSW graphs with tied binary-vector distances', () => {
  const module = new URL('../dist/table/vector-index-writer.js', import.meta.url).href;
  const script = `
    import { buildLanceIvfSqIndexSegment } from ${JSON.stringify(module)};
    let seed = 7;
    const random = () => { seed ^= seed << 13; seed ^= seed >>> 17; seed ^= seed << 5; return (seed >>> 0) / 4294967296; };
    const rows = Array.from({ length: 100 }, (_, id) => ({
      rowAddress: BigInt(id), vector: Array.from({ length: 64 }, () => random() < 0.5 ? 0 : 1),
    }));
    const field = { id: 1, parentId: -1, name: 'vector', kind: 'leaf', nullable: false,
      logicalType: 'fixed_size_list:float:64', metadata: new Map() };
    const result = buildLanceIvfSqIndexSegment({ uuid: new Uint8Array(16), name: 'vectors', datasetVersion: 1n,
      fragmentBitmap: new Uint8Array([0]), field, rows, metric: 'l2', numPartitions: 1,
      targetPartitionSize: 8192, maxIterations: 2, sampleRate: 1, numBits: 8, seed: 42,
      hnsw: { maxConnections: 8, constructionEf: 20, maxLevel: 4 } });
    if (result.indexFileContents.length === 0) process.exit(1);
  `;
  const result = spawnSync(process.execPath, ['--input-type=module', '-e', script], { encoding: 'utf8', timeout: 10000 });
  assert.equal(result.status, 0, result.error?.message ?? result.stderr);
});
