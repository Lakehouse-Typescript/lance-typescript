import assert from 'node:assert/strict';
import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Field, Int32, Schema, Struct, Table, vectorFromArray } from 'apache-arrow';
import { createLanceDataset, LanceDataset, LanceFileReader } from '../dist/index.js';
import { writeLanceFile } from '../dist/file/writer.js';
import { NodeLanceStorage } from '../dist/node.js';
import { concatBytes as concat, encodeProtoBytes as bytes, encodeProtoUint as uint } from '../dist/protobuf/writer.js';

function plain(value) {
  if (value === null || typeof value !== 'object') return value;
  if (typeof value.toJSON === 'function') return plain(value.toJSON());
  return Object.fromEntries(Object.entries(value).map(([key, item]) => [key, plain(item)]));
}

test('validates required sparse fields only where their parents are visible', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-masked-required-'));
  try {
    const storage = new NodeLanceStorage(directory);
    const type = new Struct([new Field('pair', new Struct([new Field('n', new Int32(), false)]), true)]);
    const schema = new Schema([new Field('root', type, true)]);
    const initial = await createLanceDataset(storage, new Table(schema, {
      root: vectorFromArray([{ pair: { n: 7 } }, null], type),
    }), { fileVersion: { major: 2, minor: 3 } });
    const path = initial.manifest.fragments[0].files[0].path;
    const reader = await LanceFileReader.open(await storage.open(`data/${path}`), { enableUnstableFileVersion23: true });
    const fileSchema = reader.schema;
    await reader.file.close?.();

    const flat = bytes(1, uint(1, 64n));
    const validity = (count) => bytes(1, concat([uint(1, 1n), bytes(2, flat), uint(3, BigInt(count))]));
    const position = (value) => {
      const result = new Uint8Array(8);
      new DataView(result.buffer).setBigUint64(0, BigInt(value), true);
      return result;
    };
    const scalar = new Uint8Array(4);
    new DataView(scalar.buffer).setInt32(0, 7, true);

    for (const invalid of [false, true]) {
      const layers = [validity(1), validity(1), validity(invalid ? 2 : 1)];
      const structure = bytes(1, bytes(2, concat(layers.map((layer) => bytes(1, layer)))));
      const values = invalid ? bytes(2, bytes(4, new Uint8Array())) : bytes(2, bytes(3, bytes(1, scalar)));
      const file = writeLanceFile({ schema: fileSchema, numRows: 2n, version: { major: 2, minor: 3 },
        columns: [{ pages: [{ numRows: 2n, priority: 0n, typeUrl: 'type.googleapis.com/lance.encodings23.PlanarLayout',
          encoding: concat([structure, values]), buffers: [position(1), position(1),
            invalid ? concat([position(0), position(1)]) : position(1)] }] }] });
      await writeFile(join(directory, 'data', path), file);
      const dataset = await LanceDataset.open(storage, { enableUnstableFileVersion23: true });
      const scan = async () => {
        const rows = [];
        for await (const batch of dataset.scanBatches([0])) rows.push(...Array.from(batch, (row) => plain(row)));
        return rows;
      };
      if (invalid) await assert.rejects(scan, { lanceCode: 'CORRUPT_FILE' });
      else assert.deepEqual(await scan(), [{ root: { pair: { n: 7 } } }, { root: null }]);
    }
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});
