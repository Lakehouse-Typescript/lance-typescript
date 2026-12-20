import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Int32, Utf8, tableFromArrays, vectorFromArray } from 'apache-arrow';
import {
  appendLanceDataset, createLanceDataset, LanceDataset, projectLanceSchema, updateLanceDatasetMetadata,
} from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

const table = () => tableFromArrays({
  id: vectorFromArray([1, 2], new Int32()), name: vectorFromArray(['a', 'b'], new Utf8()),
});
const invalid = { lanceCode: 'INVALID_ARGUMENT' };

test('validates dataset creation options before writing', async () => {
  const unavailable = { list: async () => { throw new Error('Unexpected storage access'); },
    open: async () => { throw new Error('Unexpected storage access'); },
    writeIfAbsent: async () => { throw new Error('Unexpected storage access'); } };
  for (const options of [{ enableStableRowIds: 1 }, { enableUnstableFragmentTrees: 'true' }]) {
    await assert.rejects(() => createLanceDataset(unavailable, table(), options), invalid);
  }
  for (const fileVersion of [{ major: 2, minor: 0 }, { major: 2, minor: 4 }, { major: 3, minor: 1 }]) {
    await assert.rejects(() => createLanceDataset(unavailable, table(), { fileVersion }),
      { lanceCode: 'UNSUPPORTED_VERSION' });
  }
});

test('validates schema and metadata changes before publishing', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-write-options-'));
  try {
    const storage = new NodeLanceStorage(directory);
    const initial = await createLanceDataset(storage, table());
    for (const [projection, options] of [
      [null, {}], [{ renames: 'id' }, {}], [{ dropFieldIds: 1 }, {}], [{}, { maxCommitRetries: -1 }],
      [{ renames: [{ fieldId: -1, name: 'x' }] }, {}], [{ renames: [{ fieldId: 0, name: '' }] }, {}],
      [{ renames: [{ fieldId: 0, name: 'x' }, { fieldId: 0, name: 'y' }] }, {}],
      [{ renames: [{ fieldId: 9, name: 'x' }] }, {}], [{ dropFieldIds: [9] }, {}],
      [{ dropFieldIds: [0, 0] }, {}], [{ renames: [{ fieldId: 0, name: 'x' }], dropFieldIds: [0] }, {}],
      [{ renames: [{ fieldId: 0, name: 'name' }] }, {}],
    ]) await assert.rejects(() => projectLanceSchema(storage, projection, options), invalid);
    for (const updates of [null, { config: null }, { config: { updates: null } },
      { config: { updates: new Map(), replace: 'yes' } },
      { config: { updates: [['bad']] } }, { config: { updates: [[1, 'x']] } },
      { config: { updates: [['key', 1]] } }, { fieldMetadata: null },
      { fieldMetadata: new Map([[-1, { updates: new Map() }]]) },
      { fieldMetadata: new Map([[99, { updates: new Map([['x', 'y']]) }]]) },
    ]) await assert.rejects(() => updateLanceDatasetMetadata(storage, updates), invalid);
    await assert.rejects(() => updateLanceDatasetMetadata(storage, {}, { maxCommitRetries: -1 }), invalid);
    await assert.rejects(() => appendLanceDataset(storage, table(), { maxCommitRetries: -1 }), invalid);
    await assert.rejects(() => appendLanceDataset(storage, table(), { fileVersion: { major: 2, minor: 1 } }),
      { lanceCode: 'UNSUPPORTED_VERSION' });
    assert.equal((await LanceDataset.open(storage)).version, initial.version);
  } finally { await rm(directory, { recursive: true, force: true }); }
});
