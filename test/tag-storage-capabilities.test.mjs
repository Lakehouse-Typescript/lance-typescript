import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { tableFromArrays } from 'arrow-typescript';
import { appendLanceDataset, createLanceDataset, createLanceTag, deleteLanceTag, readLanceTag, updateLanceTag } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

test('tags respect storage capabilities and conditional writes', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-tag-capabilities-'));
  try {
    const storage = new NodeLanceStorage(directory);
    const initial = await createLanceDataset(storage, tableFromArrays({ id: [1] }));
    const current = await appendLanceDataset(storage, tableFromArrays({ id: [2] }));
    const basic = {
      list: storage.list.bind(storage),
      open: storage.open.bind(storage),
      writeIfAbsent: storage.writeIfAbsent.bind(storage),
    };
    for (const metadata of [null, [], 'owner', { owner: 1 }]) {
      await assert.rejects(() => createLanceTag(basic, 'release', { metadata }), { lanceCode: 'INVALID_ARGUMENT' });
    }
    const tag = await createLanceTag(basic, 'release', { version: initial.version, metadata: { owner: 'data' } });
    assert.equal(tag.version, initial.version);
    await assert.rejects(() => updateLanceTag(basic, 'release'), { lanceCode: 'UNSUPPORTED_FEATURE' });
    await assert.rejects(() => deleteLanceTag(basic, 'release'), { lanceCode: 'UNSUPPORTED_FEATURE' });

    const conflicting = { ...basic, mutateIfUnchanged: async () => false };
    await assert.rejects(() => updateLanceTag(conflicting, 'release', { version: current.version }), { lanceCode: 'CONFLICT' });
    await assert.rejects(() => deleteLanceTag(conflicting, 'release'), { lanceCode: 'CONFLICT' });
    assert.equal((await readLanceTag(storage, 'release')).version, initial.version);

    const deletable = { ...basic, deleteIfExists: storage.deleteIfExists.bind(storage) };
    await deleteLanceTag(deletable, 'release');
    await assert.rejects(() => deleteLanceTag(deletable, 'release'), { lanceCode: 'NOT_FOUND' });
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});
