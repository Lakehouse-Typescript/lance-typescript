import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Int32, tableFromArrays, vectorFromArray } from 'apache-arrow';
import { appendLanceDataset, createLanceDataset, LanceDataset, LanceError, LanceNamespaceExternalManifestStore } from '../dist/index.js';
import { resolveExternalManifestPath } from '../dist/table/external-manifest-store.js';
import { writeLanceManifestFile } from '../dist/table/manifest-writer.js';
import { formatLanceManifestPath } from '../dist/table/version-path.js';
import { NodeLanceStorage } from '../dist/node.js';

test('publishes and opens versions through a namespace manifest store', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-external-manifests-'));
  try {
    const storage = new NodeLanceStorage(join(directory, 'table'));
    const versions = new Map();
    const calls = [];
    const namespace = {
      async createTableVersion(request) {
        calls.push(request);
        if (versions.has(request.version)) throw new LanceError('CONFLICT', 'Version already exists');
        const version = { version: request.version, manifestPath: request.manifestPath, manifestSize: request.manifestSize };
        versions.set(request.version, version);
        return { version };
      },
      async describeTableVersion({ version }) { return { version: versions.get(version) }; },
      async listTableVersions() { return { versions: [...versions.values()].reverse() }; },
      async getTableTagVersion({ tag }) { return { version: tag === 'first' ? 1n : 2n, branch: 'main' }; },
    };
    const externalManifestStore = new LanceNamespaceExternalManifestStore(namespace, ['analytics', 'events']);
    const table = (values) => tableFromArrays({ id: vectorFromArray(values, new Int32()) });
    await createLanceDataset(storage, table([1, 2]), { externalManifestStore });
    const latest = await appendLanceDataset(storage, table([3]), { externalManifestStore });
    assert.equal(await latest.countRows(), 3n);
    assert.deepEqual(calls.map(({ version, namingScheme }) => [version, namingScheme]), [[1n, 'V2'], [2n, 'V2']]);
    assert.ok(calls.every(({ id }) => id.join('/') === 'analytics/events'));
    assert.equal((await externalManifestStore.getLatestVersion()).version, 2n);
    assert.equal((await externalManifestStore.getVersion(1n)).version, 1n);
    assert.deepEqual(await externalManifestStore.getTagVersion('first'), { version: 1n, branch: 'main' });
    assert.equal(await (await LanceDataset.open(storage, { externalManifestStore, version: 1n })).countRows(), 2n);
    assert.equal(await (await LanceDataset.open(storage, { externalManifestStore })).countRows(), 3n);
  } finally { await rm(directory, { recursive: true, force: true }); }
});

test('validates external manifest paths and namespace capabilities', async () => {
  const storage = { getRootUri: () => 's3://bucket/table/' };
  assert.equal(resolveExternalManifestPath(storage, 's3://bucket/table/_versions/1.manifest'), '_versions/1.manifest');
  assert.equal(resolveExternalManifestPath(storage, '_versions/1.manifest'), '_versions/1.manifest');
  for (const path of ['', 's3://bucket/table', 's3://other/table/file', '/file', '../file', 'a//b', 'a\\b', 'a\0b']) {
    assert.throws(() => resolveExternalManifestPath(storage, path), { lanceCode: 'CORRUPT_FILE' }, path);
  }
  assert.throws(() => new LanceNamespaceExternalManifestStore({}, []), { lanceCode: 'INVALID_ARGUMENT' });
  const store = new LanceNamespaceExternalManifestStore({}, ['events']);
  await assert.rejects(() => store.getTagVersion('release'), { lanceCode: 'UNSUPPORTED_FEATURE' });
});

test('rejects inconsistent external manifest records and file versions', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-external-records-'));
  try {
    const storage = new NodeLanceStorage(directory);
    const data = tableFromArrays({ id: vectorFromArray([1, 2], new Int32()) });
    const base = await createLanceDataset(storage, data);
    const path = formatLanceManifestPath(2n);
    assert.equal(await storage.writeIfAbsent(path, writeLanceManifestFile(base.manifest)), true);
    const store = (record) => ({ async getLatestVersion() { return record; }, async getVersion() { return record; } });
    for (const [record, message] of [
      [{ version: 1n, manifestPath: path }, /path does not match its recorded version/u],
      [{ version: 1n, manifestPath: base.manifestPath, manifestSize: 1n }, /size does not match/u],
      [{ version: 2n, manifestPath: path }, /version does not match its path/u],
    ]) {
      await assert.rejects(() => LanceDataset.open(storage, { externalManifestStore: store(record) }), {
        lanceCode: 'CORRUPT_FILE', message,
      });
    }
    await assert.rejects(() => LanceDataset.open(storage, { externalManifestStore: store(undefined) }), {
      lanceCode: 'NOT_FOUND', message: /no readable manifest versions/u,
    });
  } finally { await rm(directory, { recursive: true, force: true }); }
});

test('opening an absent local dataset reports NOT_FOUND', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-absent-'));
  try {
    const storage = new NodeLanceStorage(join(directory, 'missing'));
    await assert.rejects(LanceDataset.open(storage), { lanceCode: 'NOT_FOUND' });
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});
