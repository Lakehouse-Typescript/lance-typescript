import assert from 'node:assert/strict';
import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Field, FixedSizeList, Float32, Int32, Schema, Table, vectorFromArray } from 'apache-arrow';
import { createLanceDataset, createLanceIvfRqIndex } from '../dist/index.js';
import { LanceFileReader } from '../dist/file/reader.js';
import { writePrimitiveLanceFile } from '../dist/file/primitive-writer.js';
import { NodeLanceStorage } from '../dist/node.js';

function blockedValue(bytes, index, bits) {
  const group = Math.floor(index / 16);
  const lane = index % 16;
  const top = (offset) => {
    const position = 8 * (lane % 8) + 2 * group + Math.floor(lane / 8);
    return (bytes[offset + Math.floor(position / 8)] >>> (position % 8)) & 1;
  };
  if (bits === 1) return (bytes[index >> 3] >>> (index % 8)) & 1;
  if (bits <= 3) return ((bytes[lane] >>> (2 * group)) & 3) | (bits === 3 ? top(16) << 2 : 0);
  if (bits === 4) return (bytes[8 * group + lane % 8] >>> (lane < 8 ? 0 : 4)) & 15;
  if (bits === 5) return ((bytes[16 * Math.floor(group / 2) + lane] >>> (group % 2 * 4)) & 15) | (top(32) << 4);
  if (bits <= 7) {
    const low = group < 3 ? bytes[index] & 63 :
      ((bytes[lane] >>> 6) & 3) | (((bytes[16 + lane] >>> 6) & 3) << 2) |
      (((bytes[32 + lane] >>> 6) & 3) << 4);
    return low | (bits === 7 ? top(48) << 6 : 0);
  }
  return bytes[index];
}

function sequentialCode(blocked, dimension, bits) {
  const output = new Uint8Array(Math.ceil(dimension * bits / 8));
  for (let index = 0; index < dimension; index += 1) {
    const start = Math.floor(index / 64) * 8 * bits;
    const value = blockedValue(blocked.slice(start, start + 8 * bits), index % 64, bits);
    const offset = index * bits;
    output[offset >> 3] |= (value << (offset % 8)) & 255;
    if (offset % 8 + bits > 8) output[(offset >> 3) + 1] |= value >>> (8 - offset % 8);
  }
  return [...output];
}

function uuidText(bytes) {
  const hex = Array.from(bytes, (byte) => byte.toString(16).padStart(2, '0')).join('');
  return [hex.slice(0, 8), hex.slice(8, 12), hex.slice(12, 16), hex.slice(16, 20), hex.slice(20)].join('-');
}

async function useSequentialCodes(storage, root, metadata, dimension, bits) {
  const path = `_indices/${uuidText(metadata.uuid)}/auxiliary.idx`;
  const reader = await LanceFileReader.open(await storage.open(path));
  const fields = reader.schema.fields.map(({ id, parentId, name, kind, nullable, logicalType, metadata }) => ({
    id, parentId, name: id === 5 ? '__ex_codes' : name, kind, nullable,
    logicalType: id === 5 ? `fixed_size_list:uint8:${Math.ceil(dimension * bits / 8)}` : logicalType, metadata,
  }));
  const columns = [];
  for (const field of reader.schema.fields) {
    const values = [];
    const stream = field.logicalType.startsWith('fixed_size_list:')
      ? reader.streamFixedSizeListColumn(field.id, field.logicalType)
      : reader.streamPrimitiveColumn(field.id, field.logicalType);
    for await (const value of stream) values.push(field.id === 5 ? sequentialCode(value, dimension, bits) : value);
    columns.push({ fieldId: field.id, values });
  }
  const globalBuffers = [];
  for (let index = 1; index < reader.footer.numGlobalBuffers; index += 1) {
    globalBuffers.push(await reader.readGlobalBuffer(index));
  }
  await reader.file.close?.();
  await writeFile(join(root, path), writePrimitiveLanceFile({
    schema: { fields, metadata: reader.schema.metadata }, columns, globalBuffers, version: { major: 2, minor: 2 },
  }));
}

test('searches sequential and blocked RQ codes identically', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-rq-layouts-'));
  try {
    for (const dimension of [5, 65, 128]) {
      for (let bits = 1; bits <= 8; bits += 1) {
        const root = join(directory, `${dimension}-${bits}`);
        const storage = new NodeLanceStorage(root);
        const vector = new FixedSizeList(dimension, new Field('item', new Float32(), true));
        const vectors = Array.from({ length: 8 }, (_, row) => Array.from({ length: dimension }, (_, col) =>
          Math.fround(Math.sin(row * 0.6 + col * 0.3) + row / 10)));
        await createLanceDataset(storage, new Table(new Schema([new Field('id', new Int32(), false), new Field('v', vector, true)]), {
          id: vectorFromArray(vectors.map((_, index) => index), new Int32()), v: vectorFromArray(vectors, vector),
        }));
        const indexed = await createLanceIvfRqIndex(storage, 1, {
          numBits: bits + 1, rotationType: 'fast', numPartitions: 1, maxIterations: 3,
        });
        const options = { k: 8, nprobes: 1, fieldIds: [0] };
        const scores = async () => {
          const result = await indexed.searchVector(1, vectors[3], options);
          return new Map(Array.from(result.getChild('id'), (id, index) => [id, result.getChild('_distance').get(index)]));
        };
        const blocked = await scores();
        await useSequentialCodes(storage, root, indexed.indices[0], dimension, bits);
        assert.deepEqual(await scores(), blocked, `${dimension} dimensions, ${bits} bits`);
      }
    }
  } finally { await rm(directory, { recursive: true, force: true }); }
});
