import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { performance } from 'node:perf_hooks';
import * as arrow from 'arrow-typescript';
import { createLanceDataset, createLanceIvfFlatIndex, createLanceIvfHnswFlatIndex, createLanceIvfPqIndex } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

const positional = process.argv.slice(2).filter((arg) => !arg.startsWith('--'));
const rows = Number(positional[0] ?? 100_000);
const dimension = Number(positional[1] ?? 128);
const baseline = process.argv.find((arg) => arg.startsWith('--baseline='))?.slice('--baseline='.length);
if (baseline === '' || process.argv.includes('--baseline')) throw new RangeError('Use --baseline=<built checkout>');
const recall = process.argv.includes('--recall');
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
const scalar = 'float32';
const vector = arrow.fixedSizeList(scalar, dimension, false);
const ids = Int32Array.from({ length: rows }, (_, index) => index);
const table = arrow.tableFromArrays({
  id: arrow.vectorFromBuffers('int32', { length: rows, data: ids }),
  vector: arrow.vectorFromBuffers(vector, { length: rows, children: [arrow.vectorFromBuffers(scalar, { length: data.length, data })] }),
}, arrow.schema([
  arrow.field('id', 'int32', false), arrow.field('vector', vector, false),
]));

function nearestIds(query) {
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
}

async function measureExactBatch(dataset) {
  const queries = Array.from({ length: 8 }, () => Float32Array.from({ length: dimension }, random));
  const options = { k: 10, fieldIds: [0] };
  const single = async () => {
    const results = [];
    for (const q of queries) results.push(await dataset.searchVector(1, q, options));
    return results;
  };
  const batch = () => dataset.searchVectorBatch(1, queries, options);
  const expected = await single();
  const actual = await batch();
  for (const name of ['id', '_distance']) {
    assert.deepEqual([...actual.getChild(name)], expected.flatMap((result) => [...result.getChild(name)]));
  }
  assert.deepEqual([...actual.getChild('query_index')], queries.flatMap((_, i) => Array(options.k).fill(i)));

  const singleTimes = [];
  const batchTimes = [];
  for (let i = 0; i < 5; i++) {
    if (i % 2 === 0) singleTimes.push((await timed(single)).milliseconds);
    batchTimes.push((await timed(batch)).milliseconds);
    if (i % 2 === 1) singleTimes.push((await timed(single)).milliseconds);
  }
  const median = (times) => times.sort((a, b) => a - b)[2];
  return { queries: queries.length, sequentialMedianMs: median(singleTimes), batchMedianMs: median(batchTimes) };
}

async function compareReads(storage, baselineDirectory) {
  const previous = await import(pathToFileURL(resolve(baselineDirectory, 'dist/index.js')).href);
  const workload = process.argv.find((arg) => arg.startsWith('--case='))?.slice('--case='.length);
  const hnsw = workload === 'hnsw';
  const exact = await createLanceDataset(storage, table);
  const indexed = hnsw
    ? await createLanceIvfHnswFlatIndex(storage, 1, { numPartitions: 100, maxIterations: 4 })
    : await createLanceIvfFlatIndex(storage, 1, { numPartitions: 32, maxIterations: 8 });
  // Both builds open the same snapshots, including the same trained partitions.
  const datasets = [
    {
      exact: await previous.LanceDataset.open(storage, { version: exact.version }),
      indexed: await previous.LanceDataset.open(storage, { version: indexed.version }),
    },
    { exact, indexed },
  ];
  const warmups = hnsw ? 2 : 3;
  const rounds = Number(process.argv.find((arg) => arg.startsWith('--rounds='))?.slice('--rounds='.length) ?? 11);
  if (!Number.isSafeInteger(rounds) || rounds < 1 || rounds > 1000) throw new RangeError('Use 1 to 1000 rounds');
  let hits = 0;
  const queries = Array.from({ length: rounds + warmups + 7 }, () => Float32Array.from({ length: dimension }, random));
  const indices = Array.from({ length: 10 }, (_, i) => BigInt(rows - 1 - 13 * i));
  const options = { k: 10, fieldIds: [0] };
  const cases = hnsw ? [['hnsw', ({ indexed }, i) => indexed.searchVector(1, queries[i], options)]] : [
    ['exact', ({ exact }, i) => exact.searchVector(1, queries[i], options)],
    ['projected', ({ exact }, i) => exact.searchVector(1, queries[i], { k: 10 })],
    ['batch8', ({ exact }, i) => exact.searchVectorBatch(1, queries.slice(i, i + 8), options)],
    ['take10', ({ exact }) => exact.take(indices, [1])],
    ['ivf8', ({ indexed }, i) => indexed.searchVector(1, queries[i], { ...options, nprobes: 8 })],
    ['ivf32', ({ indexed }, i) => indexed.searchVector(1, queries[i], { ...options, nprobes: 32 })],
  ].filter(([name]) => workload === undefined || name === workload);
  if (!cases.length) throw new RangeError('Unknown comparison workload ' + workload);
  const measurements = Object.fromEntries(cases.map(([name]) => [name, [[], []]]));
  for (let round = 0; round < warmups + rounds; round++) {
    for (let j = 0; j < cases.length; j++) {
      const [name, run] = cases[(round + j) % cases.length];
      const results = [];
      for (const index of round % 2 === 0 ? [0, 1] : [1, 0]) {
        // With --expose-gc, collect the previous build's garbage outside the timed section.
        globalThis.gc?.();
        const cpu = process.cpuUsage();
        const start = performance.now();
        results[index] = await run(datasets[index], round);
        const ms = performance.now() - start;
        const { user, system } = process.cpuUsage(cpu);
        if (round >= warmups) measurements[name][index].push({ ms, cpuMs: (user + system) / 1000 });
      }
      for (const { name: field } of results[0].schema.fields) {
        assert.deepEqual([...results[1].getChild(field)], [...results[0].getChild(field)], name + ' ' + field);
      }
      if (hnsw) {
        const expected = new Set(nearestIds(queries[round]));
        hits += [...results[1].getChild('id')].filter((id) => expected.has(id)).length;
      }
    }
  }
  const median = (times) => {
    times.sort((a, b) => a - b);
    return (times[Math.floor((rounds - 1) / 2)] + times[Math.floor(rounds / 2)]) / 2;
  };
  const medians = Object.entries(measurements).map(([name, times]) => {
    const [baselineMs, currentMs] = times.map((runs) => median(runs.map(({ ms }) => ms)));
    const [baselineCpuMs, currentCpuMs] = times.map((runs) => median(runs.map(({ cpuMs }) => cpuMs)));
    const wins = times[1].filter(({ ms }, i) => ms < times[0][i].ms).length;
    return { name, baselineMs, currentMs, speedup: baselineMs / currentMs, baselineCpuMs, currentCpuMs, wins };
  });
  return { warmups, rounds, gcBeforeRun: typeof globalThis.gc === 'function', medians,
    ...(hnsw ? { recallAt10: hits / (10 * (warmups + rounds)) } : {}) };
}

async function measureRecall(storage) {
  const numPartitions = 32;
  const queries = Array.from({ length: 20 }, () => Float32Array.from({ length: dimension }, random));
  const expected = queries.map(nearestIds);
  const index = await timed(() => createLanceIvfFlatIndex(storage, 1, { numPartitions, maxIterations: 8 }));
  const probes = [1, 8, 20, numPartitions];
  const results = probes.map((nprobes) => ({ nprobes, hits: 0, first: 0, times: [] }));
  const search = (q, nprobes) => index.result.searchVector(1, q, { k: 10, nprobes, fieldIds: [0] });
  for (const nprobes of probes) await search(query, nprobes);
  for (const [i, q] of queries.entries()) {
    // Rotate the order so each probe count gets the same number of first runs.
    for (let j = 0; j < results.length; j++) {
      const result = results[(i + j) % results.length];
      const start = performance.now();
      const batch = await search(q, result.nprobes);
      result.times.push(performance.now() - start);
      const ids = Array.from(batch.getChild('id'));
      assert.equal(new Set(ids).size, ids.length);
      result.hits += ids.filter((id) => expected[i].includes(id)).length;
      result.first += Number(ids[0] === expected[i][0]);
      if (result.nprobes === numPartitions) assert.deepEqual(ids, expected[i]);
    }
  }
  return {
    numPartitions, queries: queries.length, buildMs: index.milliseconds,
    searches: results.map(({ nprobes, hits, first, times }) => {
      times.sort((a, b) => a - b);
      return {
        nprobes, recallAt10: hits / (queries.length * 10), recallAt1: first / queries.length,
        p50Ms: times[Math.ceil(times.length * 0.5) - 1],
        p95Ms: times[Math.ceil(times.length * 0.95) - 1],
      };
    }),
  };
}

const directory = await mkdtemp(join(tmpdir(), 'lance-vector-benchmark-'));
try {
  const storage = new NodeLanceStorage(directory);
  const write = await timed(() => createLanceDataset(storage, table));
  const reference = await timed(() => nearestIds(query));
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
  if (process.argv.includes('--hnsw')) {
    const graphStorage = new NodeLanceStorage(join(directory, 'hnsw'));
    await createLanceDataset(graphStorage, table);
    const numPartitions = 16;
    const index = await timed(() => createLanceIvfHnswFlatIndex(graphStorage, 1, {
      numPartitions, maxIterations: 4,
    }));
    const times = [];
    let hits = 0;
    for (let i = 0; i < 11; i++) {
      const q = i === 0 ? query : Float32Array.from({ length: dimension }, random);
      const expected = nearestIds(q);
      const search = await timed(() => index.result.searchVector(1, q, {
        k: 10, nprobes: numPartitions, fieldIds: [0],
      }));
      const ids = Array.from(search.result.getChild('id'));
      assert.equal(new Set(ids).size, 10);
      hits += ids.filter((id) => expected.includes(id)).length;
      times.push(search.milliseconds);
    }
    const [coldMs, ...warm] = times;
    warm.sort((a, b) => a - b);
    report.hnsw = {
      numPartitions, buildMs: index.milliseconds, coldMs,
      warmMedianMs: (warm[4] + warm[5]) / 2, recallAt10: hits / (times.length * 10),
    };
  }
  if (recall) {
    const flatStorage = new NodeLanceStorage(join(directory, 'flat'));
    await createLanceDataset(flatStorage, table);
    report.ivfFlat = await measureRecall(flatStorage);
  }
  if (process.argv.includes('--batch')) report.exactBatch = await measureExactBatch(write.result);
  if (baseline !== undefined) {
    report.comparison = await compareReads(new NodeLanceStorage(join(directory, 'comparison')), baseline);
  }
  console.log(JSON.stringify(report, null, 2));
} finally {
  await rm(directory, { recursive: true, force: true });
}
