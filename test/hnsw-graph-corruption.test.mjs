import assert from 'node:assert/strict';
import { test } from 'node:test';
import { LanceFileReader } from '../dist/file/reader.js';
import { writePrimitiveLanceFile } from '../dist/file/primitive-writer.js';
import { asRandomAccessFile } from '../dist/io/random-access-file.js';
import { encodeProtoBytes } from '../dist/protobuf/writer.js';
import { writeLanceRoaringDeletionVector } from '../dist/table/deletion-vector.js';
import { decodeListPage } from '../dist/table/dataset.js';
import { parseLanceIndexSection } from '../dist/table/index-section.js';
import { LanceVectorTopK, readLanceIvfFlatCandidates } from '../dist/table/vector-index-search.js';
import { VectorPageCache } from '../dist/table/vector-page-cache.js';
import {
  buildLanceIvfFlatIndexSegment, buildLanceIvfPqIndexSegment, buildLanceIvfSqIndexSegment,
} from '../dist/table/vector-index-writer.js';

const field = { id: 0, parentId: -1, name: 'vector', kind: 'leaf', nullable: true,
  logicalType: 'fixed_size_list:float:4', metadata: new Map() };
const rows = Array.from({ length: 24 }, (_, index) => ({ rowAddress: BigInt(index),
  vector: [index, index % 3, index % 5, index % 7] }));
const decoder = new TextDecoder();
const encoder = new TextEncoder();

async function graphFixture(build, options) {
  const segment = build({ uuid: new Uint8Array(16), name: 'vector', datasetVersion: 1n,
    fragmentBitmap: writeLanceRoaringDeletionVector([0n]), field, rows, metric: 'l2', numPartitions: 2,
    targetPartitionSize: 8192, maxIterations: 3, sampleRate: 8, seed: 42, ...options,
    hnsw: { maxConnections: 4, constructionEf: 8, maxLevel: 3 } });
  const metadata = parseLanceIndexSection(encodeProtoBytes(1, segment.metadata)).indices[0];
  const reader = await LanceFileReader.open(segment.indexFileContents);
  const [id, neighbors, neighborItem, distance, distanceItem] = reader.schema.fields;
  const ids = [];
  for await (const value of reader.streamPrimitiveColumn(0, id.logicalType)) ids.push(value);
  async function listValues(column, parent, leaf) {
    const values = [];
    for await (const page of reader.streamPrimitiveColumnLevels(column, leaf.logicalType)) {
      values.push(...decodeListPage(page, [parent], leaf));
    }
    return values;
  }
  const neighborValues = await listValues(1, neighbors, neighborItem);
  const distanceValues = await listValues(2, distance, distanceItem);
  const ivf = await reader.readGlobalBuffer(1);
  const partitions = JSON.parse(decoder.decode(reader.schema.metadata.get('lance:hnsw')));

  function graphFile(change = () => {}, changePartitions = () => {}) {
    const values = { ids: [...ids], neighbors: neighborValues.map((entry) => entry === null ? null : [...entry]) };
    change(values);
    const updated = partitions.map((entry) => JSON.parse(entry));
    changePartitions(updated);
    const schemaMetadata = new Map(reader.schema.metadata);
    schemaMetadata.set('lance:hnsw', encoder.encode(JSON.stringify(updated.map((entry) => JSON.stringify(entry)))));
    return writePrimitiveLanceFile({ version: reader.version, schema: { ...reader.schema, metadata: schemaMetadata },
      globalBuffers: [ivf], columns: [{ fieldId: id.id, values: values.ids },
        { fieldId: neighbors.id, values: values.neighbors }, { fieldId: distance.id, values: distanceValues }] });
  }
  async function search(indexBytes = segment.indexFileContents) {
    const storage = { async open(path) {
      return asRandomAccessFile(path.endsWith('auxiliary.idx') ? segment.auxiliaryFileContents : indexBytes);
    } };
    return readLanceIvfFlatCandidates(storage, { fields: [field], basePaths: [] }, metadata,
      0, rows[5].vector, 2, new LanceVectorTopK(3));
  }
  const storage = { async open(path) {
    return asRandomAccessFile(path.endsWith('auxiliary.idx') ? segment.auxiliaryFileContents : segment.indexFileContents);
  } };
  const query = (id, options, version = 1n) => readLanceIvfFlatCandidates(storage, { version, fields: [field], basePaths: [] },
    metadata, 0, rows[id].vector, 2, new LanceVectorTopK(3), options);
  return { graphFile, search, ids, partitions, query };
}

test('decoded pages evict by weight and recency, including replacement during concurrent reads', () => {
  const cache = new VectorPageCache(10);
  cache.set(1, 'a', 5);
  cache.set(2, 'b', 5);
  cache.set(2, 'b2', 4);
  assert.equal(cache.get(1), 'a');
  cache.set(3, 'c', 5);
  assert.equal(cache.get(2), undefined);
  cache.set(4, 'oversize', 11);
  assert.equal(cache.get(4), undefined);
  assert.equal(cache.get(1), 'a');
  assert.equal(cache.get(3), 'c');
});

test('reuses validated HNSW graphs and evaluates visibility for each query', async (t) => {
  const { query } = await graphFixture(buildLanceIvfFlatIndexSegment, {});
  const decode = t.mock.method(LanceFileReader.prototype, 'decodePrimitivePage');
  const graphReads = () => decode.mock.calls.filter((call) => call.arguments[3] === 'uint32').length;
  assert.equal((await query(5)).candidates[0].rowAddress, 5n);
  const reads = graphReads();
  const addressReads = () => decode.mock.calls.filter((call) => call.arguments[3] === 'uint64').length;
  const firstAddressReads = addressReads();
  assert.ok(firstAddressReads > 0);
  assert.ok(reads > 0);
  assert.equal((await query(17)).candidates[0].rowAddress, 17n);
  const filtered = await query(17, { includeRowAddress: (row) => row !== 17n });
  assert.ok(filtered.candidates.every((candidate) => candidate.rowAddress !== 17n));
  assert.equal(graphReads(), reads);
  assert.equal(addressReads(), firstAddressReads);
  assert.equal((await query(17, {}, 2n)).candidates[0].rowAddress, 17n);
  assert.ok(addressReads() > firstAddressReads);
  assert.ok(graphReads() > reads);
});

for (const [name, build, options] of [
  ['Flat', buildLanceIvfFlatIndexSegment, {}],
  ['PQ', buildLanceIvfPqIndexSegment, { numBits: 4, numSubVectors: 2 }],
  ['SQ', buildLanceIvfSqIndexSegment, { numBits: 8 }],
]) {
  test(`rejects corrupt HNSW ${name} graph rows and levels`, async () => {
    const { graphFile, search, ids, partitions } = await graphFixture(build, options);
    assert.deepEqual(await search(graphFile()), await search());
    for (const [change, message] of [
      [({ ids: values }) => { values[0] = 0xffff_ffff; }, /invalid graph row/u],
      [({ ids: values }) => { values[1] = values[0]; }, /repeats a node/u],
      [({ neighbors }) => { neighbors[0] = null; }, /invalid graph row/u],
      [({ neighbors }) => { neighbors[0] = [ids[0]]; }, /invalid neighbors/u],
      [({ neighbors }) => { neighbors[0] = [0xffff_ffff]; }, /invalid neighbors/u],
      [({ neighbors }) => { neighbors[0] = [1, 1]; }, /invalid neighbors/u],
    ]) {
      await assert.rejects(() => search(graphFile(change)), { lanceCode: 'CORRUPT_FILE', message });
    }
    const first = JSON.parse(partitions[0]);
    const offsets = first.level_offsets;
    const highest = offsets.findLastIndex((offset, index) => index > 0 && offset > offsets[index - 1]) - 1;
    const highestIds = new Set(ids.slice(offsets[highest], offsets[highest + 1]));
    const missing = ids.slice(0, offsets[1]).find((id) => !highestIds.has(id));
    assert.notEqual(missing, undefined);
    for (const [change, message] of [
      [(entries) => { entries[0].entry_point = 0xffff_ffff; }, /invalid entry point/u],
      [(entries) => { entries[0].entry_point = missing; }, /entry point is missing/u],
      [(entries) => { entries[0].level_offsets[entries[0].level_offsets.length - 1] += 1; }, /invalid graph ranges/u],
    ]) {
      await assert.rejects(() => search(graphFile(undefined, change)), { lanceCode: 'CORRUPT_FILE', message });
    }
  });
}
