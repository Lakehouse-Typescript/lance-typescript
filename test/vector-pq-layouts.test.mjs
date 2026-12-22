import assert from 'node:assert/strict';
import { test } from 'node:test';
import { LanceFileReader } from '../dist/file/reader.js';
import { writePrimitiveLanceFile } from '../dist/file/primitive-writer.js';
import { asRandomAccessFile } from '../dist/io/random-access-file.js';
import { readPackedVarints, readProtoFields } from '../dist/protobuf/wire.js';
import { concatBytes, encodePackedUint64, encodeProtoBytes } from '../dist/protobuf/writer.js';
import { writeLanceRoaringDeletionVector } from '../dist/table/deletion-vector.js';
import { parseLanceIndexSection } from '../dist/table/index-section.js';
import { LanceVectorTopK, readLanceIvfFlatCandidates } from '../dist/table/vector-index-search.js';
import { buildLanceIvfPqIndexSegment } from '../dist/table/vector-index-writer.js';

const text = new TextEncoder();
const decode = new TextDecoder();
const field = { id: 0, parentId: -1, name: 'vector', kind: 'leaf', nullable: true,
  logicalType: 'fixed_size_list:float:8', metadata: new Map() };
const vectors = Array.from({ length: 32 }, (_, row) => Array.from({ length: 8 }, (_, col) =>
  Math.fround(Math.sin(row * 0.3 + col * 0.7) + row / 10)));

async function readColumn(reader, column, type, fixed = false) {
  const values = [];
  for (const [index, page] of (await reader.readColumn(column)).pages.entries()) {
    const part = fixed ? await reader.decodeFixedSizeListPage(column, index, page, type)
      : await reader.decodePrimitivePage(column, index, page, type);
    values.push(...part);
  }
  return values;
}

test('reads three-dimensional PQ codebooks and row-major codes', async () => {
  const segment = buildLanceIvfPqIndexSegment({ uuid: new Uint8Array(16), name: 'pq', datasetVersion: 1n,
    fragmentBitmap: writeLanceRoaringDeletionVector([0n]), field, rows: vectors.map((vector, index) =>
      ({ rowAddress: BigInt(index), vector })), metric: 'l2', numPartitions: 3, targetPartitionSize: 8192,
    maxIterations: 3, sampleRate: 16, seed: 42, numBits: 4, numSubVectors: 4 });
  const metadata = parseLanceIndexSection(encodeProtoBytes(1, segment.metadata)).indices[0];
  const reader = await LanceFileReader.open(segment.auxiliaryFileContents);
  const partitionBuffer = await reader.readGlobalBuffer(1);
  const tensor = readProtoFields(await reader.readGlobalBuffer(2));
  const tensor3d = concatBytes(tensor.map((entry) => entry.number === 2
    ? encodePackedUint64(2, [16n, 4n, 2n]) : entry.encoded));
  const addresses = await readColumn(reader, 0, 'uint64');
  const transposed = await readColumn(reader, 1, 'fixed_size_list:uint8:2', true);
  const partitionFields = readProtoFields(partitionBuffer);
  const values = (number) => partitionFields.filter((entry) => entry.number === number)
    .flatMap((entry) => entry.wireType === 2 ? readPackedVarints(entry.bytes) : [entry.integer])
    .map(Number);
  const partitions = { offsets: values(2), lengths: values(3) };
  const rowMajor = [];
  for (const [partition, count] of partitions.lengths.entries()) {
    const start = partitions.offsets[partition];
    const bytes = transposed.slice(start, start + count).flatMap((row) => [...row]);
    for (let row = 0; row < count; row += 1) rowMajor.push([bytes[row], bytes[count + row]]);
  }
  const schemaMetadata = new Map(reader.schema.metadata);
  const storageMetadata = JSON.parse(decode.decode(schemaMetadata.get('storage_metadata')));
  const quantizer = JSON.parse(storageMetadata[0]);
  quantizer.transposed = false;
  schemaMetadata.set('storage_metadata', text.encode(JSON.stringify([JSON.stringify(quantizer)])));
  const auxiliary = writePrimitiveLanceFile({ version: { major: 2, minor: 2 },
    schema: { ...reader.schema, metadata: schemaMetadata }, globalBuffers: [partitionBuffer, tensor3d],
    columns: [{ fieldId: 0, values: addresses }, { fieldId: 1, values: rowMajor }] });

  async function search(auxiliaryBytes) {
    const storage = { async open(path) {
      return asRandomAccessFile(path.endsWith('auxiliary.idx') ? auxiliaryBytes : segment.indexFileContents);
    } };
    const result = await readLanceIvfFlatCandidates(storage, { fields: [field], basePaths: [] }, metadata,
      0, vectors[7], 3, new LanceVectorTopK(5));
    assert.equal(result.metric, 'l2');
    return result.candidates;
  }
  const original = await search(segment.auxiliaryFileContents);
  assert.equal(original.length, 5);
  assert.deepEqual(await search(auxiliary), original);
});

test('samples PQ training rows reproducibly when the sample is smaller than the dataset', async () => {
  const input = { uuid: new Uint8Array(16), name: 'pq', datasetVersion: 1n,
    fragmentBitmap: writeLanceRoaringDeletionVector([0n]), field,
    rows: vectors.map((vector, index) => ({ rowAddress: BigInt(index), vector })),
    metric: 'l2', numPartitions: 1, targetPartitionSize: 8192, maxIterations: 3,
    sampleRate: 1, seed: 42, numBits: 4, numSubVectors: 2 };
  const codebook = async (seed) => {
    const segment = buildLanceIvfPqIndexSegment({ ...input, seed });
    const reader = await LanceFileReader.open(segment.auxiliaryFileContents);
    return reader.readGlobalBuffer(2);
  };
  const first = await codebook(42);
  assert.deepEqual(await codebook(42), first);
  assert.notDeepEqual(await codebook(43), first);
});
