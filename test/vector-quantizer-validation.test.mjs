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
  buildLanceIvfFlatIndexSegment, buildLanceIvfPqIndexSegment, buildLanceIvfRqIndexSegment,
  buildLanceIvfSqIndexSegment,
} from '../dist/table/vector-index-writer.js';

const encoder = new TextEncoder();
const decoder = new TextDecoder();
const field = { id: 0, parentId: -1, name: 'vector', kind: 'leaf', nullable: true,
  logicalType: 'fixed_size_list:float:4', metadata: new Map() };
const rows = Array.from({ length: 24 }, (_, index) => ({ rowAddress: BigInt(index),
  vector: [index, index % 3, index % 5, index % 7] }));
const base = { uuid: new Uint8Array(16), name: 'vector', datasetVersion: 1n,
  fragmentBitmap: writeLanceRoaringDeletionVector([0n]), field, rows, metric: 'l2', numPartitions: 2,
  targetPartitionSize: 8192, maxIterations: 3, sampleRate: 8, seed: 42 };

async function fixture(build, options) {
  const segment = build({ ...base, ...options });
  const metadata = parseLanceIndexSection(encodeProtoBytes(1, segment.metadata)).indices[0];
  const index = await LanceFileReader.open(segment.indexFileContents);
  const auxiliary = await LanceFileReader.open(segment.auxiliaryFileContents);
  const globals = [];
  for (let position = 1; position < index.footer.numGlobalBuffers; position += 1) {
    globals.push(await index.readGlobalBuffer(position));
  }
  function metadataOnly(reader, key, value, globalBuffers = []) {
    const changed = new Map(reader.schema.metadata);
    if (value === undefined) changed.delete(key);
    else changed.set(key, encoder.encode(value));
    return writeLanceFile({ version: { major: 2, minor: 2 }, schema: { fields: [], metadata: changed },
      numRows: 0n, columns: [], globalBuffers });
  }
  async function rewriteAuxiliary(key, value) {
    const changed = new Map(auxiliary.schema.metadata);
    changed.set(key, encoder.encode(value));
    const columns = [];
    for (const [columnIndex, field] of auxiliary.schema.fields.entries()) {
      const stream = field.logicalType.startsWith('fixed_size_list:')
        ? auxiliary.streamFixedSizeListColumn(columnIndex, field.logicalType)
        : auxiliary.streamPrimitiveColumn(columnIndex, field.logicalType);
      const values = [];
      for await (const item of stream) values.push(item);
      columns.push({ fieldId: field.id, values });
    }
    const globalBuffers = [];
    for (let position = 1; position < auxiliary.footer.numGlobalBuffers; position += 1) {
      globalBuffers.push(await auxiliary.readGlobalBuffer(position));
    }
    return writePrimitiveLanceFile({ version: auxiliary.version, schema: { ...auxiliary.schema, metadata: changed },
      columns, globalBuffers });
  }
  function search(indexBytes = segment.indexFileContents, auxiliaryBytes = segment.auxiliaryFileContents) {
    const storage = { async open(path) {
      return asRandomAccessFile(path.endsWith('auxiliary.idx') ? auxiliaryBytes : indexBytes);
    } };
    return readLanceIvfFlatCandidates(storage, { fields: [field], basePaths: [] }, metadata,
      0, rows[5].vector, 2, new LanceVectorTopK(3));
  }
  return { index, auxiliary, globals, metadataOnly, rewriteAuxiliary, search };
}

test('validates scalar quantizer metadata and bounds', async () => {
  const f = await fixture(buildLanceIvfSqIndexSegment, { numBits: 8 });
  assert.equal((await f.search()).candidates.length, 3);
  const sq = (changes) => JSON.stringify([{ sq: { dim: 4, num_bits: 8, bounds: { start: -1, end: 1 }, ...changes } }]);
  for (const [value, message] of [
    ['{', /storage metadata is not valid JSON/], ['[]', /one quantizer entry/], ['["{"]', /quantizer metadata is not valid JSON/],
    ['[null]', /quantizer metadata must be an object/], [sq({ bounds: null }), /no bounds object/],
    [sq({ dim: 0 }), /invalid bounds or parameters/], [sq({ num_bits: 4 }), /invalid bounds or parameters/],
    [sq({ bounds: { start: 2, end: 1 } }), /invalid bounds or parameters/],
  ]) {
    const auxiliary = f.metadataOnly(f.auxiliary, 'storage_metadata', value);
    await assert.rejects(() => f.search(undefined, auxiliary), { lanceCode: 'CORRUPT_FILE', message });
  }
  assert.equal(await f.search(undefined, f.metadataOnly(f.auxiliary, 'storage_metadata', undefined)), undefined);
});

test('validates residual quantizer rotation metadata', async () => {
  const f = await fixture(buildLanceIvfRqIndexSegment, { numBits: 3, rotationType: 'fast' });
  assert.equal((await f.search()).candidates.length, 3);
  const rq = (changes) => JSON.stringify({ num_bits: 3, code_dim: 4, rotation_type: 'fast',
    query_estimator: 'raw_query', fast_rotation_signs: [0, 0, 0, 0], ...changes });
  for (const [value, message] of [
    ['{', /metadata is not valid JSON/], ['null', /metadata must be a JSON object/],
    [rq({ num_bits: 0 }), /invalid parameters/], [rq({ rotation_type: 'other' }), /invalid parameters/],
    [rq({ query_estimator: 'other' }), /invalid parameters/], [rq({ rotate_mat_position: 0 }), /invalid parameters/],
    [rq({ fast_rotation_signs: [256] }), /invalid byte/], [rq({ fast_rotation_signs: undefined }), /has no signs/],
  ]) {
    const auxiliary = f.metadataOnly(f.auxiliary, 'lance:rabit', value);
    await assert.rejects(() => f.search(undefined, auxiliary), { lanceCode: 'CORRUPT_FILE', message });
  }
  const badSigns = await f.rewriteAuxiliary('lance:rabit', rq({ fast_rotation_signs: [] }));
  await assert.rejects(() => f.search(undefined, badSigns), { lanceCode: 'CORRUPT_FILE', message: /invalid length/ });
  const original = JSON.parse(JSON.parse(
    decoder.decode(f.auxiliary.schema.metadata.get('storage_metadata')),
  )[0]);
  assert.equal(original.rotation_type, 'fast');
});

test('validates HNSW partition metadata for each index type', async () => {
  for (const [build, options] of [
    [buildLanceIvfFlatIndexSegment, {}], [buildLanceIvfPqIndexSegment, { numBits: 4, numSubVectors: 2 }],
    [buildLanceIvfSqIndexSegment, { numBits: 8 }],
  ]) {
    const f = await fixture(build, { ...options, hnsw: { maxConnections: 4, constructionEf: 8, maxLevel: 3 } });
    assert.equal((await f.search()).candidates.length, 3);
    const partitions = JSON.parse(decoder.decode(f.index.schema.metadata.get('lance:hnsw')));
    const first = JSON.parse(partitions[0]);
    const changed = (entry) => JSON.stringify([entry, ...partitions.slice(1)]);
    for (const [value, message] of [
      [undefined, /no HNSW partition metadata/], ['{', /metadata is not valid JSON/],
      ['[]', /does not match the partition count/], [changed(null), /must contain JSON strings/],
      [changed('{'), /partition metadata is not valid JSON/], [changed('null'), /must be an object/],
      [changed(JSON.stringify({ ...first, params: {} })), /invalid graph parameters/],
      [changed(JSON.stringify({ ...first, level_offsets: first.level_offsets.map((offset) => offset + 1) })), /level offsets are invalid/],
    ]) {
      const index = f.metadataOnly(f.index, 'lance:hnsw', value, f.globals);
      await assert.rejects(() => f.search(index), { lanceCode: 'CORRUPT_FILE', message });
    }
  }
});
