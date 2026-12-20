import assert from 'node:assert/strict';
import { test } from 'node:test';
import { encodeFloat16 } from '../dist/file/float16.js';
import { LanceFileReader } from '../dist/file/reader.js';
import { readProtoFields } from '../dist/protobuf/wire.js';
import { buildLanceIvfRqIndexSegment } from '../dist/table/vector-index-writer.js';

test('rounds Float16 rotation matrices directly to the stored precision', async () => {
  const dimension = 101;
  const segment = buildLanceIvfRqIndexSegment({
    uuid: new Uint8Array(16), name: 'vector_idx', datasetVersion: 1n, fragmentBitmap: new Uint8Array(),
    field: { id: 0, parentId: -1, name: 'vector', kind: 'leaf', nullable: true,
      logicalType: `fixed_size_list:halffloat:${dimension}`, metadata: new Map() },
    rows: [{ rowAddress: 0n, vector: new Array(dimension).fill(0) }],
    metric: 'l2', numPartitions: 1, targetPartitionSize: 8192, maxIterations: 1,
    sampleRate: 1, seed: 42, numBits: 1, rotationType: 'matrix',
  });
  const reader = await LanceFileReader.open(segment.auxiliaryFileContents);
  const tensor = readProtoFields(await reader.readGlobalBuffer(1)).find((field) => field.number === 3).bytes;
  const bits = new DataView(tensor.buffer, tensor.byteOffset, tensor.byteLength);
  for (let row = 0; row < dimension; row += 1) {
    const actual = [];
    const expected = [];
    for (let column = 0; column < dimension; column += 1) {
      actual.push(bits.getUint16((row * dimension + column) * 2, true) & 0x7fff);
      const scale = row === 0 ? Math.sqrt(1 / dimension) : Math.sqrt(2 / dimension);
      const value = scale * Math.cos(Math.PI * row * (column + 0.5) / dimension);
      expected.push(encodeFloat16(value) & 0x7fff);
    }
    assert.deepEqual(actual.sort((a, b) => a - b), expected.sort((a, b) => a - b), `rotation row ${row}`);
  }
});
