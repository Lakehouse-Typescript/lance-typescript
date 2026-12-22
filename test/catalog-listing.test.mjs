import assert from 'node:assert/strict';
import { mkdtemp, mkdir, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { LanceDirectoryCatalogV1 } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

test('lists table directories without traversing table data', async () => {
  const root = await mkdtemp(join(tmpdir(), 'lance-catalog-listing-'));
  try {
    for (const name of ['alpha', 'beta', 'gamma']) {
      await mkdir(join(root, `${name}.lance`, '_versions'), { recursive: true });
      await writeFile(join(root, `${name}.lance`, '_versions', '1.manifest'), '');
      await mkdir(join(root, `${name}.lance`, 'data'));
      await writeFile(join(root, `${name}.lance`, 'data', 'file'), '');
    }
    await writeFile(join(root, 'beta.lance', '.lance-deregistered'), '');
    const storage = new NodeLanceStorage(root);
    const listed = [];
    const catalog = new LanceDirectoryCatalogV1({
      listDirectories: storage.listDirectories.bind(storage),
      async list(prefix) { listed.push(prefix); return storage.list(prefix); },
      async listRecursive() { throw new Error('Table data was traversed'); },
    });
    const page = await catalog.listTables({ limit: 1 });
    assert.deepEqual(page.tables, ['alpha']);
    assert.deepEqual(await catalog.listTables({ pageToken: page.pageToken }), { tables: ['gamma'] });
    assert.ok(listed.every((path) => !path.includes('/data')));
  } finally { await rm(root, { recursive: true, force: true }); }
});
