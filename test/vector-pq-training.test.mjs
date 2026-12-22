import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { test } from 'node:test';
import { buildLanceIvfPqIndexSegment } from '../dist/table/vector-index-writer.js';

const cases = [
  [64, 8, 'l2', 'fb0be80faa95f9491ffce36a059d2bd2fc3f18040ed98716df39c54429cad715'],
  [128, 8, 'cosine', 'adb364b6e8614ec2292b92c35e97cf85e9a7d69fe63e05df047af401836ca3bb'],
  [64, 4, 'dot', '799962eb8fa6739b0ea3104773761fce82353f043f0e496360b433664c5b295c'],
  [80, 4, 'l2', '2e5f331b7126a52a1cb1af6c6ffba20f3faab2d6fa876b6a3b6aa442dd6ceda2'],
];

for (const [dimension, bits, metric, expected] of cases) {
  test(`PQ training preserves ${dimension}-dimensional ${bits}-bit ${metric} output`, () => {
    let seed = 74321;
    const random = () => {
      seed ^= seed << 13;
      seed ^= seed >>> 17;
      seed ^= seed << 5;
      return (seed >>> 0) / 0x1_0000_0000;
    };
    const rows = Array.from({ length: 384 }, (_, index) => ({
      rowAddress: BigInt(index),
      vector: Array.from({ length: dimension }, () => Math.fround(random())),
    }));
    const field = {
      id: 1, parentId: -1, name: 'vector', kind: 'leaf', nullable: false,
      logicalType: `fixed_size_list:float:${dimension}`, metadata: new Map(),
    };
    const segment = buildLanceIvfPqIndexSegment({
      uuid: new Uint8Array(16), name: 'bench', datasetVersion: 1n,
      fragmentBitmap: new Uint8Array([0]), field, rows, metric,
      numPartitions: 4, targetPartitionSize: 8192, maxIterations: 2,
      sampleRate: 1, seed: 42, numBits: bits, numSubVectors: 16,
    });
    const digest = createHash('sha256')
      .update(segment.indexFileContents)
      .update(segment.auxiliaryFileContents)
      .digest('hex');
    assert.equal(digest, expected);
  });
}
