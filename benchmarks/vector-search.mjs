import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { performance } from 'node:perf_hooks';
import {
  Field, FixedSizeList, Float32, Int32, makeData, makeVector, Schema, Table,
} from 'apache-arrow';
import { createLanceDataset, createLanceIvfPqIndex } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

const rows = Number(process.argv[2] ?? 100_000);
const dimension = Number(process.argv[3] ?? 128);
const buildIndex = process.argv.includes('--index');
if (!Number.isSafeInteger(rows) || rows < 256 ||
    !Number.isSafeInteger(dimension) || dimension < 16 || dimension % 16 !== 0) {
  throw new RangeError('Use at least 256 rows and a dimension divisible by 16');
}

let seed = 0x6d2b79f5;
function random() {
  seed ^= seed << 13;
  seed ^= seed >>> 17;
  seed ^= seed << 5;
  return (seed >>> 0) / 0x1_0000_0000;
}

function timed(work) {
  const start = performance.now();
  return Promise.resolve(work()).then((result) => ({
    result, milliseconds: Math.round(performance.now() - start),
  }));
}

const data = Float32Array.from({ length: rows * dimension }, random);
const query = data.slice(0, dimension);
const scalar = new Float32();
const vector = new FixedSizeList(dimension, new Field('item', scalar, false));
const ids = Int32Array.from({ length: rows }, (_, index) => index);
const table = new Table(new Schema([
  new Field('id', new Int32(), false), new Field('vector', vector, false),
]), {
  id: makeVector(makeData({ type: new Int32(), length: rows, data: ids })),
  vector: makeVector(makeData({
    type: vector, length: rows, child: makeData({ type: scalar, data }),
  })),
});

const directory = await mkdtemp(join(tmpdir(), 'lance-vector-benchmark-'));
try {
  const storage = new NodeLanceStorage(directory);
  const write = await timed(() => createLanceDataset(storage, table));
  const reference = await timed(() => {
    const nearest = [];
    for (let row = 0; row < rows; row++) {
      let distance = 0;
      for (let column = 0; column < dimension; column++) {
        const delta = data[row * dimension + column] - query[column];
        distance += delta * delta;
      }
      if (nearest.length < 10 || distance < nearest.at(-1).distance) {
        nearest.push({ row, distance });
        nearest.sort((left, right) => left.distance - right.distance);
        if (nearest.length > 10) nearest.pop();
      }
    }
    return nearest.map(({ row }) => row);
  });
  const exact = await timed(() => write.result.searchVector(1, [...query], {
    k: 10, fieldIds: [0],
  }));
  assert.deepEqual(Array.from(exact.result.getChild('id')), reference.result);
  const report = {
    rows, dimension, node: process.version,
    writeMs: write.milliseconds, referenceMs: reference.milliseconds,
    exactMs: exact.milliseconds, rssBytes: process.memoryUsage().rss,
  };
  if (buildIndex) {
    const numPartitions = Math.min(32, rows);
    const index = await timed(() => createLanceIvfPqIndex(storage, 1, {
      numPartitions, numBits: 8, numSubVectors: 16, sampleRate: 8, maxIterations: 8,
    }));
    const search = await timed(() => index.result.searchVector(1, [...query], {
      k: 10, nprobes: 4, fieldIds: [0],
    }));
    const found = Array.from(search.result.getChild('id'));
    report.index = {
      numPartitions, nprobes: 4, numBits: 8, numSubVectors: 16,
      sampleRate: 8, maxIterations: 8, buildMs: index.milliseconds,
      searchMs: search.milliseconds,
      recallAt10: found.filter((id) => reference.result.includes(id)).length / 10,
    };
  }
  console.log(JSON.stringify(report, null, 2));
} finally {
  await rm(directory, { recursive: true, force: true });
}
