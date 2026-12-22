import assert from 'node:assert/strict';
import { test } from 'node:test';
import { LanceFileReader } from '../dist/file/reader.js';
import { writePrimitiveLanceFile } from '../dist/file/primitive-writer.js';
import { writeLanceFile } from '../dist/file/writer.js';
import { asRandomAccessFile } from '../dist/io/random-access-file.js';
import { readProtoFields } from '../dist/protobuf/wire.js';
import { concatBytes, encodePackedUint64, encodeProtoBytes, encodeProtoUint } from '../dist/protobuf/writer.js';
import { writeLanceRoaringDeletionVector } from '../dist/table/deletion-vector.js';
import { parseLanceIndexSection } from '../dist/table/index-section.js';
import { LanceVectorTopK, readLanceIvfFlatCandidates } from '../dist/table/vector-index-search.js';
import { buildLanceIvfPqIndexSegment } from '../dist/table/vector-index-writer.js';

const encode = new TextEncoder();
const decode = new TextDecoder();
const field = { id: 0, parentId: -1, name: 'vector', kind: 'leaf', nullable: true,
  logicalType: 'fixed_size_list:float:4', metadata: new Map() };
const vectors = Array.from({ length: 32 }, (_, row) => [row, row % 3, row % 5, row % 7]);

async function readColumn(reader, column, type, fixed = false) {
  const values = [];
  for (const [index, page] of (await reader.readColumn(column)).pages.entries()) {
    values.push(...(fixed ? await reader.decodeFixedSizeListPage(column, index, page, type)
      : await reader.decodePrimitivePage(column, index, page, type)));
  }
  return values;
}

async function fixture() {
  const segment = buildLanceIvfPqIndexSegment({ uuid: new Uint8Array(16), name: 'pq', datasetVersion: 1n,
    fragmentBitmap: writeLanceRoaringDeletionVector([0n]), field,
    rows: vectors.map((vector, index) => ({ rowAddress: BigInt(index), vector })),
    metric: 'l2', numPartitions: 3, targetPartitionSize: 8192, maxIterations: 3,
    sampleRate: 16, seed: 42, numBits: 4, numSubVectors: 2 });
  const metadata = parseLanceIndexSection(encodeProtoBytes(1, segment.metadata)).indices[0];
  const index = await LanceFileReader.open(segment.indexFileContents);
  const auxiliary = await LanceFileReader.open(segment.auxiliaryFileContents);
  const ivf = await index.readGlobalBuffer(1);
  const auxiliaryIvf = await auxiliary.readGlobalBuffer(1);
  const codebook = await auxiliary.readGlobalBuffer(2);
  const addresses = await readColumn(auxiliary, 0, 'uint64');
  const codes = await readColumn(auxiliary, 1, 'fixed_size_list:uint8:1', true);

  function indexFile(key, value, buffer = ivf) {
    const schemaMetadata = new Map(index.schema.metadata);
    if (value === undefined) schemaMetadata.delete(key);
    else schemaMetadata.set(key, encode.encode(value));
    return writeLanceFile({ version: { major: 2, minor: 2 },
      schema: { ...index.schema, metadata: schemaMetadata }, numRows: 0n, columns: [], globalBuffers: [buffer] });
  }
  function auxiliaryFile(key, value, buffer = codebook) {
    const schemaMetadata = new Map(auxiliary.schema.metadata);
    if (value === undefined) schemaMetadata.delete(key);
    else schemaMetadata.set(key, encode.encode(value));
    return writePrimitiveLanceFile({ version: { major: 2, minor: 2 },
      schema: { ...auxiliary.schema, metadata: schemaMetadata }, globalBuffers: [auxiliaryIvf, buffer],
      columns: [{ fieldId: 0, values: addresses }, { fieldId: 1, values: codes }] });
  }
  async function search(indexBytes = segment.indexFileContents, auxiliaryBytes = segment.auxiliaryFileContents) {
    const storage = { async open(path) {
      return asRandomAccessFile(path.endsWith('auxiliary.idx') ? auxiliaryBytes : indexBytes);
    } };
    return readLanceIvfFlatCandidates(storage, { fields: [field], basePaths: [] }, metadata,
      0, vectors[7], 3, new LanceVectorTopK(5));
  }
  return { indexFile, auxiliaryFile, search, ivf, codebook, auxiliary };
}

test('rejects malformed IVF index configuration and partition buffers', async () => {
  const { indexFile, search, ivf } = await fixture();
  for (const [key, value, message] of [
    ['lance:index', '{', /configuration is not valid JSON/u],
    ['lance:index', 'null', /configuration must be a JSON object/u],
    ['lance:index', '{"type":"IVF_PQ","distance_type":"bad"}', /unsupported distance metric/u],
    ['lance:pca', '1', /PCA model metadata does not match/u],
    ['lance:ivf', '0', /IVF global buffer reference is out of range/u],
    ['lance:ivf', '2', /IVF global buffer reference is out of range/u],
  ]) {
    await assert.rejects(search(indexFile(key, value)), { lanceCode: 'CORRUPT_FILE', message });
  }
  assert.equal(await search(indexFile('lance:index', undefined)), undefined);
  assert.equal(await search(indexFile('lance:index', '{"type":"future"}')), undefined);
  assert.equal(await search(indexFile('lance:ivf', undefined)), undefined);

  const fields = readProtoFields(ivf);
  const tensor = readProtoFields(fields.find((entry) => entry.number === 4).bytes);
  const badShape = concatBytes(tensor.map((entry) => entry.number === 2
    ? encodePackedUint64(2, [2n, 6n]) : entry.encoded));
  const cases = [
    [new Uint8Array(), /partition lengths are empty/u],
    [concatBytes([encodePackedUint64(2, [0n]), encodePackedUint64(3, [1n, 1n])]), /different counts/u],
    [concatBytes([encodePackedUint64(2, [0n, 1n]), encodePackedUint64(3, [2n, 1n])]), /overlap/u],
    [concatBytes([...fields.filter((entry) => entry.number !== 4).map((entry) => entry.encoded),
      encodeProtoBytes(4, badShape)]), /centroid tensor shape/u],
    [concatBytes([encodeProtoUint(2, 0n), encodeProtoUint(3, 1n)]), /centroid count/u],
  ];
  for (const [buffer, message] of cases) {
    await assert.rejects(search(indexFile('lance:ivf', '1', buffer)), { lanceCode: 'CORRUPT_FILE', message });
  }
});

test('validates PQ quantizer and auxiliary partition metadata', async () => {
  const { auxiliaryFile, search, codebook, auxiliary } = await fixture();
  const quantizer = JSON.parse(JSON.parse(decode.decode(auxiliary.schema.metadata.get('storage_metadata')))[0]);
  const pq = (changes) => JSON.stringify([{ ...quantizer, ...changes }]);
  for (const [key, value, message] of [
    ['storage_metadata', '{', /storage metadata is not valid JSON/u],
    ['storage_metadata', '[]', /one quantizer entry/u],
    ['storage_metadata', '["{"]', /quantizer metadata is not valid JSON/u],
    ['storage_metadata', '[null]', /quantizer metadata must be an object/u],
    ['storage_metadata', pq({ nbits: 3 }), /invalid parameters/u],
    ['storage_metadata', pq({ num_sub_vectors: 1 }), /subvector count is not even/u],
    ['storage_metadata', pq({ codebook_position: 999 }), /codebook global buffer reference/u],
    ['lance:ivf', '{', /partition metadata is not valid JSON/u],
    ['lance:ivf', 'null', /partition metadata must be an object/u],
    ['lance:ivf', '{}', /must contain offsets and lengths/u],
    ['lance:ivf', '{"offsets":[-1],"lengths":[1]}', /offsets contain an invalid value/u],
    ['lance:ivf', '{"offsets":[0],"lengths":[]}', /offsets and lengths differ/u],
    ['lance:ivf', '{"offsets":[0],"lengths":[1]}', /does not match the IVF model/u],
  ]) {
    await assert.rejects(search(undefined, auxiliaryFile(key, value)), { lanceCode: 'CORRUPT_FILE', message });
  }
  assert.equal(await search(undefined, auxiliaryFile('storage_metadata', undefined)), undefined);
  assert.equal(await search(undefined, auxiliaryFile('storage_metadata', pq({ dimension: 3 }))), undefined);
  const tensor = readProtoFields(codebook);
  const wrongShape = concatBytes(tensor.map((entry) => entry.number === 2
    ? encodePackedUint64(2, [8n, 8n]) : entry.encoded));
  await assert.rejects(search(undefined, auxiliaryFile('storage_metadata', pq({}), wrongShape)),
    { lanceCode: 'CORRUPT_FILE', message: /codebook tensor shape or type/u });
});
