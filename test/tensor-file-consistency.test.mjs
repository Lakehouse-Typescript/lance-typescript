import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { Field, FixedSizeList, Int32, Schema, Struct, Table, vectorFromArray } from 'apache-arrow';
import { test } from 'node:test';
import { createLanceDataset, LanceDataset } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

async function scan(dataset, fieldId) {
  for await (const _batch of dataset.scanBatches([fieldId])) { /* consume */ }
}

for (const packed of [false, true]) {
  test(`checks ${packed ? 'packed' : 'direct'} tensor schemas and mappings`, async () => {
    const directory = await mkdtemp(join(tmpdir(), 'lance-tensor-consistency-'));
    try {
      const tensor = new Field('tensor', new FixedSizeList(2, new Field('item', new Int32(), true)), false);
      const root = packed
        ? new Field('root', new Struct([tensor, new Field('number', new Int32(), false)]), true,
          new Map([['lance-encoding:packed', 'true']]))
        : tensor;
      const values = packed ? [{ tensor: [1, null], number: 2 }, null] : [[1, null], [3, 4]];
      const input = new Table(new Schema([root]), { [root.name]: vectorFromArray(values, root.type) });
      const dataset = await createLanceDataset(new NodeLanceStorage(directory), input, { fileVersion: { major: 2, minor: 3 } });
      const field = dataset.schema.find((candidate) => candidate.name === 'tensor');
      const fragment = dataset.manifest.fragments[0];
      const check = async (manifest, code = 'CORRUPT_FILE') => {
        const view = LanceDataset.createWriterView(dataset, manifest);
        await assert.rejects(() => scan(view, field.id), { lanceCode: code });
        await assert.rejects(() => view.take([0], [field.id]), { lanceCode: code });
      };
      for (const [change, code] of [
        [(value) => ({ ...value, logicalType: 'fixed_size_list:int64:2' })],
        [(value) => ({ ...value, nullable: true }), packed ? 'UNSUPPORTED_FEATURE' : 'CORRUPT_FILE'],
        [(value) => ({ ...value, metadata: new Map([...value.metadata,
          ['lance:fixed-size-list-item-nullability', new TextEncoder().encode('0')]]) })],
      ]) {
        await check({ ...dataset.manifest, fields: dataset.schema.map((value) => value.id === field.id ? change(value) : value) }, code);
      }
      const file = fragment.files[0];
      for (const column of [-1, -2]) {
        const files = [{ ...file, columnIndices: file.columnIndices.map(() => column) }];
        await check({ ...dataset.manifest, fragments: [{ ...fragment, files }] });
      }
      if (packed) {
        const number = dataset.schema.find((candidate) => candidate.name === 'number');
        const files = [{ ...file, fieldIds: [...file.fieldIds, number.id], columnIndices: [...file.columnIndices, 0] }];
        await check({ ...dataset.manifest, fragments: [{ ...fragment, files }] });
      }
    } finally { await rm(directory, { recursive: true, force: true }); }
  });
}
