import assert from 'node:assert/strict';
import { cp, mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Field, FixedSizeList, Float32, Int32, tableFromArrays, vectorFromArray } from 'apache-arrow';
import {
  appendLanceDataset, compactLanceDataset, createLanceDataset, createLanceIvfFlatIndex,
  createLanceIvfHnswFlatIndex, createLanceIvfHnswPqIndex, createLanceIvfHnswSqIndex,
  createLanceIvfPqIndex, createLanceIvfRqIndex, createLanceIvfSqIndex,
} from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';
import { readProtoFields } from '../dist/protobuf/wire.js';
import { concatBytes, encodeProtoBytes, encodeProtoUint } from '../dist/protobuf/writer.js';
import { writeLanceManifestFile } from '../dist/table/manifest-writer.js';
import { formatLanceManifestPath } from '../dist/table/version-path.js';

const uint = (tag, value) => encodeProtoUint(tag, BigInt(value));
const message = (tag, ...parts) => encodeProtoBytes(tag, concatBytes(parts));
const vectorType = new FixedSizeList(2, new Field('item', new Float32(), false));

function table(ids) {
  return tableFromArrays({
    id: vectorFromArray(ids, new Int32()),
    vector: vectorFromArray(ids.map((id) => [id, 1]), vectorType),
  });
}

function replaceDetails(section, details, version) {
  const fields = readProtoFields(section.subarray(4));
  const payload = concatBytes(fields.map((entry) => {
    if (entry.number !== 1) return entry.encoded;
    return encodeProtoBytes(1, concatBytes(readProtoFields(entry.bytes).map((field) => {
      if (field.number === 7 && version !== undefined) return uint(7, version);
      if (field.number !== 6) return field.encoded;
      return encodeProtoBytes(6, concatBytes(readProtoFields(field.bytes).map((part) =>
        part.number === 2 ? encodeProtoBytes(2, details) : part.encoded)));
    })));
  }));
  const prefix = new Uint8Array(4);
  new DataView(prefix.buffer).setUint32(0, payload.length, true);
  return concatBytes([prefix, payload]);
}

test('validates vector index details while rebuilding compacted fragments', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-vector-rewrite-'));
  const source = join(directory, 'source');
  try {
    const storage = new NodeLanceStorage(source);
    await createLanceDataset(storage, table([0, 1, 2, 3]));
    await appendLanceDataset(storage, table([4, 5]));
    const indexed = await createLanceIvfFlatIndex(storage, 1, { numPartitions: 2, maxIterations: 3 });
    const bytes = await readFile(join(source, indexed.manifestPath));
    const offset = Number(indexed.manifest.indexSectionPosition);
    const section = bytes.subarray(offset, offset + 4 + bytes.readUInt32LE(offset));
    const common = [uint(1, 0), uint(2, 8192)];
    const hnsw = message(3, uint(1, 4), uint(2, 10), uint(3, 2));
    const cases = [
      [[], /invalid metric or partition size/u],
      [[uint(1, 3), uint(2, 1)], /invalid metric or partition size/u],
      [[uint(1, 0), uint(2, 0)], /invalid metric or partition size/u],
      [[uint(1, 0x1_0000_0000), uint(2, 1)], /outside the uint32 range/u],
      [[...common, hnsw, hnsw], /multiple HNSW/u],
      [[...common, message(3, uint(1, 3), uint(2, 10), uint(3, 2))], /invalid construction parameters/u],
      [[...common, message(4, uint(1, 4), uint(2, 1)), message(5, uint(1, 8))], /multiple quantization/u],
      [common, /do not select an index layout/u],
      [[...common, message(4)], /no bit width/u],
      [[...common, message(4, uint(1, 3), uint(2, 1))], /IVF_PQ/u],
      [[...common, message(5, uint(1, 7))], /IVF_SQ/u],
      [[...common, message(6, uint(1, 10), uint(2, 0))], /IVF_RQ/u],
      [[...common, message(6, uint(1, 8), uint(2, 2))], /IVF_RQ/u],
      [[...common, message(8)], /V4 vector index details must select IVF_RQ/u, 4],
    ];
    for (const [index, [parts, messagePattern, version]] of cases.entries()) {
      const root = join(directory, `case-${index}`);
      await cp(source, root, { recursive: true });
      const caseStorage = new NodeLanceStorage(root);
      const manifest = { ...indexed.manifest, version: indexed.version + 1n };
      const indexSection = replaceDetails(section, concatBytes(parts), version);
      assert.equal(await caseStorage.writeIfAbsent(formatLanceManifestPath(manifest.version),
        writeLanceManifestFile(manifest, { indexSection })), true);
      await assert.rejects(() => compactLanceDataset(caseStorage, { targetRowsPerFragment: 20 }),
        { lanceCode: 'CORRUPT_FILE', message: messagePattern });
    }
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});

test('rebuilds each vector index layout during compaction', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-vector-layout-rewrite-'));
  const hnsw = { maxConnections: 4, constructionEf: 12, maxLevel: 3 };
  const layouts = [
    ['flat', createLanceIvfFlatIndex, {}],
    ['hnsw-flat', createLanceIvfHnswFlatIndex, { hnsw }],
    ['sq', createLanceIvfSqIndex, {}],
    ['hnsw-sq', createLanceIvfHnswSqIndex, { hnsw }],
    ['pq', createLanceIvfPqIndex, { numBits: 4, numSubVectors: 2 }],
    ['hnsw-pq', createLanceIvfHnswPqIndex, { hnsw, numBits: 4, numSubVectors: 2 }],
    ['rq', createLanceIvfRqIndex, { numBits: 3, rotationType: 'matrix' }],
  ];
  try {
    for (const [name, createIndex, settings] of layouts) {
      const storage = new NodeLanceStorage(join(directory, name));
      const ids = Array.from({ length: 32 }, (_, index) => index);
      await createLanceDataset(storage, table(ids.slice(0, 16)));
      await appendLanceDataset(storage, table(ids.slice(16)));
      const indexed = await createIndex(storage, 1, {
        name, numPartitions: 2, maxIterations: 3, sampleRate: 16, ...settings,
      });
      const compacted = await compactLanceDataset(storage, { targetRowsPerFragment: 40 });
      assert.equal(compacted.numRows, 32n, name);
      assert.equal(compacted.indices.length, 1, name);
      assert.notDeepEqual(compacted.indices[0].uuid, indexed.indices[0].uuid, name);
      assert.equal(compacted.indices[0].indexVersion, indexed.indices[0].indexVersion, name);
      const result = await compacted.searchVector(1, [4, 1], { k: 32, nprobes: 2, ef: 64, fieldIds: [0] });
      assert.deepEqual(Array.from(result.getChild('id')).sort((a, b) => a - b), ids, name);
    }
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});
