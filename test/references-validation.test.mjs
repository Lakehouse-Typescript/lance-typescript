import assert from 'node:assert/strict';
import { test } from 'node:test';
import { asRandomAccessFile } from '../dist/io/random-access-file.js';
import {
  listLanceBranches, listLanceTags, readLanceBranchSnapshot, readLanceTagSnapshot,
  resolveLanceDatasetReference,
} from '../dist/table/references.js';

const encoder = new TextEncoder();

function storageFor(entries, paths = Object.keys(entries)) {
  let closed = 0;
  return {
    get closed() { return closed; },
    async list() { return paths; },
    async open(path) {
      if (!(path in entries)) throw Object.assign(new Error('missing'), { code: 'ENOENT' });
      const value = entries[path];
      const file = typeof value === 'string' || value instanceof Uint8Array
        ? asRandomAccessFile(typeof value === 'string' ? encoder.encode(value) : value) : value;
      return { ...file, async close() { closed += 1; } };
    },
  };
}

test('reads exact reference versions and validates metadata fields', async () => {
  const tagPath = '_refs/tags/release.json';
  const branchPath = '_refs/branches/feature%2Fnested.json';
  const storage = storageFor({
    [tagPath]: '{"extra":{"version":1},"ver\\u0073ion":18446744073709551615,"branch":"feature/nested",' +
      '"createdAt":"2000-02-29T23:59:60Z","updatedAt":"2024-01-01T12:30:00+23:59","manifestSize":2,"metadata":{"owner":"data"}}',
    [branchPath]: '{"parentBranch":"main","parentVersion":9007199254740993,"createAt":0,"manifestSize":3}',
  });
  const tag = await readLanceTagSnapshot(storage, 'release');
  assert.equal(tag.metadata.version, 0xffff_ffff_ffff_ffffn);
  assert.equal(tag.metadata.branch, 'feature/nested');
  assert.deepEqual(tag.metadata.metadata, { owner: 'data' });
  const branch = await readLanceBranchSnapshot(storage, 'feature/nested');
  assert.equal(branch.metadata.parentVersion, 9007199254740993n);
  assert.equal(branch.metadata.parentBranch, undefined);
  assert.deepEqual(branch.metadata.metadata, {});
  assert.equal(storage.closed, 2);

  const valid = { version: 1, manifestSize: 1 };
  for (const changes of [
    { version: 0 }, { version: 1.5 }, { version: '1' }, { manifestSize: -1 },
    { branch: 1 }, { createdAt: 1 }, { updatedAt: '1900-02-29T00:00:00Z' },
    { createdAt: '2024-13-01T00:00:00Z' }, { createdAt: '2024-01-01T00:00:00+24:00' },
    { metadata: [] }, { metadata: { owner: 1 } },
  ]) {
    const invalid = storageFor({ [tagPath]: JSON.stringify({ ...valid, ...changes }) });
    await assert.rejects(readLanceTagSnapshot(invalid, 'release'), { lanceCode: 'CORRUPT_FILE' });
    assert.equal(invalid.closed, 1);
  }
  for (const text of [
    '{"version":1,"version":2,"manifestSize":1}',
    '{"version":18446744073709551616,"manifestSize":1}', '[]', '{', Uint8Array.of(0xff),
  ]) await assert.rejects(readLanceTagSnapshot(storageFor({ [tagPath]: text }), 'release'), { lanceCode: 'CORRUPT_FILE' });
  await assert.rejects(readLanceBranchSnapshot(storageFor({ [branchPath]:
    '{"parentBranch":1,"parentVersion":1,"createAt":0,"manifestSize":1}' }), 'feature/nested'), { lanceCode: 'CORRUPT_FILE' });
});

test('handles missing, oversized, incomplete and invalid reference listings', async () => {
  const tagPath = '_refs/tags/release.json';
  await assert.rejects(readLanceTagSnapshot(storageFor({}), 'release'), { lanceCode: 'NOT_FOUND' });
  for (const [file, code] of [
    [{ size: 1024n * 1024n + 1n, async read() { throw new Error('unexpected read'); } }, 'CORRUPT_FILE'],
    [{ size: 3n, async read() { return Uint8Array.of(1); } }, 'IO_FAILURE'],
  ]) {
    const storage = storageFor({ [tagPath]: file });
    await assert.rejects(readLanceTagSnapshot(storage, 'release'), { lanceCode: code });
    assert.equal(storage.closed, 1);
  }
  const missing = storageFor({}, ['_refs/branches/missing.json']);
  assert.deepEqual(await listLanceBranches(missing), []);
  for (const paths of [
    ['_refs/branches/%ZZ.json'],
    ['_refs/branches/a%2Fb.json', '_refs/branches/a%2fb.json'],
  ]) await assert.rejects(listLanceBranches(storageFor({}, paths)), { lanceCode: 'CORRUPT_FILE' });
  await assert.rejects(listLanceTags(storageFor({}, ['_refs/tags/.invalid.json'])), { lanceCode: 'CORRUPT_FILE' });
  for (const options of [{ tag: 'release', branch: 'main' }, { tag: 'release', version: 1n },
    { version: 0n }, { version: 1 }, { version: 1n << 64n }]) {
    await assert.rejects(resolveLanceDatasetReference(storageFor({}), options), { lanceCode: 'INVALID_ARGUMENT' });
  }
});
