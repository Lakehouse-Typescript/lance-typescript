import assert from 'node:assert/strict';
import { test } from 'node:test';
import { writePrimitiveLanceFile } from '../dist/file/primitive-writer.js';
import { LanceFileReader } from '../dist/file/reader.js';
import { writeLanceFile } from '../dist/file/writer.js';
import { asRandomAccessFile } from '../dist/io/random-access-file.js';
import { encodeProtoBytes } from '../dist/protobuf/writer.js';
import { writeLanceRoaringDeletionVector } from '../dist/table/deletion-vector.js';
import { parseLanceIndexSection } from '../dist/table/index-section.js';
import { LanceVectorTopK, readLanceIvfFlatCandidates } from '../dist/table/vector-index-search.js';
import {
  buildLanceIvfFlatIndexSegment, buildLanceIvfPqIndexSegment,
  buildLanceIvfRqIndexSegment, buildLanceIvfSqIndexSegment,
} from '../dist/table/vector-index-writer.js';

const field = { id: 0, parentId: -1, name: 'vector', kind: 'leaf', nullable: true,
  logicalType: 'fixed_size_list:float:4', metadata: new Map() };
const rows = Array.from({ length: 32 }, (_, i) => ({
  rowAddress: BigInt(i), vector: [Math.sin(i), Math.cos(i), i % 3, i % 5].map(Math.fround),
}));
const base = { uuid: new Uint8Array(16), name: 'vector', datasetVersion: 1n,
  fragmentBitmap: writeLanceRoaringDeletionVector([0n]), field, rows, metric: 'l2',
  numPartitions: 3, targetPartitionSize: 8192, maxIterations: 3, sampleRate: 8, seed: 42 };
const hnsw = { maxConnections: 4, constructionEf: 8, maxLevel: 3 };

async function repage(contents) {
  const reader = await LanceFileReader.open(contents);
  const columns = [];
  for (const [columnIndex, field] of reader.schema.fields.entries()) {
    const values = [];
    const stream = field.logicalType.startsWith('fixed_size_list:')
      ? reader.streamFixedSizeListColumn(columnIndex, field.logicalType)
      : reader.streamPrimitiveColumn(columnIndex, field.logicalType);
    for await (const value of stream) values.push(value);
    const pages = [];
    const stride = 5 + columnIndex % 4;
    for (let start = 0; start < values.length; start += stride) {
      const file = writePrimitiveLanceFile({
        version: reader.version, schema: { fields: [field], metadata: new Map() },
        columns: [{ fieldId: field.id, values: values.slice(start, start + stride) }],
      });
      const part = await LanceFileReader.open(file);
      for (const [pageIndex, page] of (await part.readColumn(0)).pages.entries()) {
        pages.push({ numRows: page.numRows, priority: page.priority, typeUrl: page.encoding.typeUrl,
          encoding: page.encoding.layoutPayload, buffers: await part.readPageBuffers(0, pageIndex) });
      }
    }
    columns.push({ pages });
  }
  const globalBuffers = [];
  for (let index = 1; index < reader.footer.numGlobalBuffers; index += 1) {
    globalBuffers.push(await reader.readGlobalBuffer(index));
  }
  return writeLanceFile({ version: reader.version, schema: reader.schema, numRows: reader.numRows,
    columns, globalBuffers });
}

for (const [name, build, options] of [
  ['flat', buildLanceIvfFlatIndexSegment, {}],
  ['pq', buildLanceIvfPqIndexSegment, { numBits: 4, numSubVectors: 2 }],
  ['sq', buildLanceIvfSqIndexSegment, { numBits: 8 }],
  ['rq', buildLanceIvfRqIndexSegment, { numBits: 3, rotationType: 'fast' }],
  ['hnsw-flat', buildLanceIvfFlatIndexSegment, { hnsw }],
  ['hnsw-pq', buildLanceIvfPqIndexSegment, { hnsw, numBits: 4, numSubVectors: 2 }],
  ['hnsw-sq', buildLanceIvfSqIndexSegment, { hnsw, numBits: 8 }],
]) {
  test(`searches ${name} indexes across independent auxiliary page boundaries`, async () => {
    const segment = build({ ...base, ...options });
    const metadata = parseLanceIndexSection(encodeProtoBytes(1, segment.metadata)).indices[0];
    const auxiliary = await repage(segment.auxiliaryFileContents);
    async function search(contents, query, nprobes) {
      const storage = { async open(path) {
        return asRandomAccessFile(path.endsWith('auxiliary.idx') ? contents : segment.indexFileContents);
      } };
      return readLanceIvfFlatCandidates(storage, { fields: [field], basePaths: [] }, metadata,
        0, query, nprobes, new LanceVectorTopK(8), { ef: 32 });
    }
    for (const [query, nprobes] of [[rows[7].vector, 3], [rows[23].vector, 2]]) {
      const original = await search(segment.auxiliaryFileContents, query, nprobes);
      assert.equal(original.candidates.length, 8);
      assert.deepEqual(await search(auxiliary, query, nprobes), original);
    }
  });
}

test('one IVF_FLAT probe decodes only the selected partition', async (t) => {
  const segment = buildLanceIvfFlatIndexSegment(base);
  const metadata = parseLanceIndexSection(encodeProtoBytes(1, segment.metadata)).indices[0];
  const reader = await LanceFileReader.open(segment.auxiliaryFileContents);
  const addresses = await reader.readColumn(0);
  const vectors = await reader.readColumn(1);
  assert.equal(vectors.pages.length, base.numPartitions);
  assert.deepEqual(addresses.pages.map((page) => page.numRows), vectors.pages.map((page) => page.numRows));
  const reads = t.mock.method(LanceFileReader.prototype, 'readPageBuffers');
  const storage = { async open(path) {
    return asRandomAccessFile(path.endsWith('auxiliary.idx') ? segment.auxiliaryFileContents : segment.indexFileContents);
  } };
  const found = await readLanceIvfFlatCandidates(storage, { fields: [field], basePaths: [] }, metadata,
    0, rows[7].vector, 1, new LanceVectorTopK(1), {});
  assert.equal(found.candidates[0].rowAddress, 7n);
  const vectorReads = reads.mock.calls.filter((call) => call.arguments[0] === 1);
  assert.equal(vectorReads.length, 1);
  assert.ok(vectors.pages[vectorReads[0].arguments[1]].numRows < reader.numRows);
});
