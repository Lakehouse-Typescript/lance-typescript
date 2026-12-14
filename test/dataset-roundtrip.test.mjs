import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { tableFromArrays } from 'apache-arrow';
import { appendLanceDataset, createLanceDataset, LanceDataset } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';
import { FetchLanceStorage } from '../dist/web.js';

test('create, append, reopen, and scan a Lance dataset through the package entry points', async () => {
  const temporaryDirectory = await mkdtemp(join(tmpdir(), 'lance-typescript-'));
  try {
    const storage = new NodeLanceStorage(join(temporaryDirectory, 'table'));
    const initial = tableFromArrays({ id: [1, 2], label: ['oak', 'elm'] });
    const created = await createLanceDataset(storage, initial);
    assert.equal(await created.countRows(), 2n);

    const appended = await appendLanceDataset(storage, tableFromArrays({ id: [3], label: ['ash'] }));
    assert.equal(await appended.countRows(), 3n);

    const reopened = await LanceDataset.open(storage);
    assert.equal(await reopened.countRows(), 3n);
    const idField = reopened.schema.find((field) => field.name === 'id');
    assert.ok(idField);
    const ids = [];
    for await (const id of reopened.scanPrimitiveColumn(idField.id)) ids.push(id);
    assert.deepEqual(ids, [1, 2, 3]);

    const webStorage = new FetchLanceStorage('https://storage.example/table/', { list: async () => [] });
    assert.ok(webStorage instanceof FetchLanceStorage);
  } finally {
    await rm(temporaryDirectory, { recursive: true, force: true });
  }
});
