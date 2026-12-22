import assert from 'node:assert/strict';
import { test } from 'node:test';
import { LanceFileReader } from '../dist/file/reader.js';
import { writePrimitiveLanceFile } from '../dist/file/primitive-writer.js';
import { asRandomAccessFile } from '../dist/io/random-access-file.js';
import { encodeProtoBytes } from '../dist/protobuf/writer.js';
import { writeLanceRoaringDeletionVector } from '../dist/table/deletion-vector.js';
import { parseLanceIndexSection } from '../dist/table/index-section.js';
import { LanceVectorTopK, readLanceIvfFlatCandidates } from '../dist/table/vector-index-search.js';
import { buildLanceIvfRqIndexSegment, buildLanceIvfSqIndexSegment } from '../dist/table/vector-index-writer.js';

const field = { id: 0, parentId: -1, name: 'vector', kind: 'leaf', nullable: true,
  logicalType: 'fixed_size_list:float:4', metadata: new Map() };
const rows = Array.from({ length: 32 }, (_, index) => ({ rowAddress: BigInt(index),
  vector: [index, index % 3, index % 5, index % 7] }));
const encoder = new TextEncoder();
const decoder = new TextDecoder();

async function fixture(build, settings) {
  const segment = build({ uuid: new Uint8Array(16), name: 'vector', datasetVersion: 1n,
    fragmentBitmap: writeLanceRoaringDeletionVector([0n]), field, rows, metric: 'l2',
    numPartitions: 3, targetPartitionSize: 8192, maxIterations: 3, sampleRate: 8, seed: 42, ...settings });
  const metadata = parseLanceIndexSection(encodeProtoBytes(1, segment.metadata)).indices[0];
  const reader = await LanceFileReader.open(segment.auxiliaryFileContents);
  const columns = [];
  for (const [column, descriptor] of reader.schema.fields.entries()) {
    const values = [];
    for (const [pageIndex, page] of (await reader.readColumn(column)).pages.entries()) {
      const decode = descriptor.logicalType.startsWith('fixed_size_list:')
        ? reader.decodeFixedSizeListPage.bind(reader) : reader.decodePrimitivePage.bind(reader);
      values.push(...await decode(column, pageIndex, page, descriptor.logicalType));
    }
    columns.push({ fieldId: descriptor.id, values });
  }
  const globalBuffers = [];
  for (let index = 1; index < reader.footer.numGlobalBuffers; index += 1) {
    globalBuffers.push(await reader.readGlobalBuffer(index));
  }
  function auxiliary(key, value) {
    const schemaMetadata = new Map(reader.schema.metadata);
    if (key === 'lance:rabit') schemaMetadata.delete('storage_metadata');
    if (value === undefined) schemaMetadata.delete(key);
    else schemaMetadata.set(key, encoder.encode(value));
    return writePrimitiveLanceFile({ version: reader.version,
      schema: { ...reader.schema, metadata: schemaMetadata }, globalBuffers, columns });
  }
  async function search(auxiliaryBytes = segment.auxiliaryFileContents) {
    const storage = { async open(path) {
      return asRandomAccessFile(path.endsWith('auxiliary.idx') ? auxiliaryBytes : segment.indexFileContents);
    } };
    return readLanceIvfFlatCandidates(storage, { fields: [field], basePaths: [] }, metadata,
      0, rows[7].vector, 3, new LanceVectorTopK(5));
  }
  return { auxiliary, search, schemaMetadata: reader.schema.metadata };
}

test('validates scalar quantizer bounds and partition metadata', async () => {
  const { auxiliary, search } = await fixture(buildLanceIvfSqIndexSegment, { numBits: 8 });
  const key = 'storage_metadata';
  const sq = (changes = {}) => ({ dim: 4, num_bits: 8, bounds: { start: 0, end: 31 }, ...changes });
  for (const [value, message] of [
    ['{', /storage metadata is not valid JSON/u], ['[]', /one quantizer entry/u],
    ['["{"]', /quantizer metadata is not valid JSON/u], ['[null]', /must be an object/u],
    ['[{}]', /no bounds object/u], [JSON.stringify([sq({ num_bits: 7 })]), /invalid bounds or parameters/u],
    [JSON.stringify([sq({ bounds: { start: 4, end: 1 } })]), /invalid bounds or parameters/u],
    [JSON.stringify([sq({ bounds: { start: '0', end: 1 } })]), /invalid bounds or parameters/u],
  ]) {
    await assert.rejects(() => search(auxiliary(key, value)), { lanceCode: 'CORRUPT_FILE', message });
  }
  assert.equal(await search(auxiliary(key, undefined)), undefined);
  assert.equal(await search(auxiliary(key, JSON.stringify([sq({ dim: 3 })]))), undefined);
  const baseline = await search();
  assert.deepEqual(await search(auxiliary(key, JSON.stringify([sq()]))), baseline);
  await assert.rejects(() => search(auxiliary('lance:ivf', '{"offsets":[0],"lengths":[1]}')),
    { lanceCode: 'CORRUPT_FILE', message: /auxiliary partition metadata does not match/u });
});

test('validates residual quantizer rotation and code metadata', async () => {
  const { auxiliary, search, schemaMetadata } = await fixture(buildLanceIvfRqIndexSegment, { numBits: 3, rotationType: 'matrix' });
  const key = 'lance:rabit';
  const original = JSON.parse(JSON.parse(decoder.decode(schemaMetadata.get('storage_metadata')))[0]);
  const change = (values) => JSON.stringify({ ...original, ...values });
  for (const [value, message] of [
    ['{', /metadata is not valid JSON/u], ['null', /must be a JSON object/u],
    [change({ num_bits: 0 }), /invalid parameters/u], [change({ code_dim: 0 }), /invalid parameters/u],
    [change({ rotation_type: 'unknown' }), /invalid parameters/u],
    [change({ query_estimator: 'unknown' }), /invalid parameters/u],
    [change({ rotate_mat_position: 0 }), /invalid parameters/u],
    [change({ rotation_type: 'fast', fast_rotation_signs: [256] }), /invalid byte/u],
    [change({ rotation_type: 'fast' }), /has no signs/u],
    [change({ rotation_type: 'fast', fast_rotation_signs: [] }), /invalid length/u],
    [change({ rotate_mat_position: 999 }), /rotation matrix global buffer reference/u],
  ]) {
    await assert.rejects(() => search(auxiliary(key, value)), { lanceCode: 'CORRUPT_FILE', message });
  }
  assert.equal(await search(auxiliary(key, undefined)), undefined);
  assert.equal(await search(auxiliary(key, change({ query_estimator: 'residual_query' }))), undefined);
  assert.equal(await search(auxiliary(key, change({ code_dim: 5 }))), undefined);
  await assert.rejects(() => search(auxiliary('lance:ivf', '{"offsets":[0],"lengths":[1]}')),
    { lanceCode: 'CORRUPT_FILE', message: /auxiliary partition metadata does not match/u });
});
