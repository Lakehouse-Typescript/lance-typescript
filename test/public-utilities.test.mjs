import assert from 'node:assert/strict';
import { test } from 'node:test';
import { corruptFile, invalidArgument, LanceError } from '../dist/index.js';
import {
  findLatestLanceManifest,
  formatLanceManifestPath,
  parseLanceExternalManifestPath,
  parseLanceManifestPath,
} from '../dist/table/version-path.js';

test('exposes errors with their code, name, and cause', () => {
  const cause = new Error('read failed');
  const error = new LanceError('IO_FAILURE', 'Cannot read file', { cause });
  assert.equal(error.name, 'LanceError');
  assert.equal(error.cause, cause);
  assert.throws(() => corruptFile('Invalid file'), { lanceCode: 'CORRUPT_FILE', message: 'Invalid file' });
  assert.throws(() => invalidArgument('Invalid value'), { lanceCode: 'INVALID_ARGUMENT', message: 'Invalid value' });
});

test('formats and discovers committed and staged manifest versions', () => {
  const paths = [];
  for (const naming of ['direct', 'inverted']) {
    for (const version of [1n, 42n, 9_223_372_036_854_775_807n]) {
      const path = formatLanceManifestPath(version, naming);
      assert.deepEqual(parseLanceManifestPath(path), { path, version, naming });
      const staged = `${path}-01234567-89ab-cdef-0123-456789abcdef`;
      assert.equal(parseLanceManifestPath(staged), undefined);
      assert.deepEqual(parseLanceExternalManifestPath(staged), { path: staged, version, naming });
      paths.push(path, staged);
    }
  }
  for (const invalid of ['_versions/latest_version_hint.json', '0.manifest',
    '18446744073709551616.manifest', '1.manifest-bad', '99999999999999999999.manifest-01234567-89ab-cdef-0123-456789abcdef']) {
    assert.equal(parseLanceExternalManifestPath(invalid), undefined);
  }
  assert.equal(findLatestLanceManifest(['ignored', ...paths]).version, 9_223_372_036_854_775_807n);
  assert.equal(findLatestLanceManifest(['ignored']), undefined);
  for (const version of [0n, -1n, 1n << 64n]) {
    assert.throws(() => formatLanceManifestPath(version), { lanceCode: 'INVALID_ARGUMENT' });
  }
});
