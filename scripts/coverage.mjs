import { spawn } from 'node:child_process';
import { mkdtemp, readdir, rm } from 'node:fs/promises';
import { createRequire } from 'node:module';
import { availableParallelism, tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
const root = fileURLToPath(new URL('../', import.meta.url));
const temporary = await mkdtemp(join(tmpdir(), 'lance-coverage-'));

try {
  const tests = (await readdir(join(root, 'test')))
    .filter((name) => name.endsWith('.test.mjs'))
    .sort()
    .map((name) => join('test', name));
  const child = spawn(process.execPath, [
    require.resolve('c8/bin/c8.js'), '--all', '--src', 'dist',
    '--temp-directory', join(temporary, 'v8'),
    '--reporter=text', '--reporter=json-summary',
    process.execPath, '--test', `--test-concurrency=${Math.min(4, availableParallelism())}`, ...tests,
  ], { cwd: root, stdio: 'inherit' });
  const stop = (signal) => child.kill(signal);
  const interrupt = () => stop('SIGINT');
  const terminate = () => stop('SIGTERM');
  process.on('SIGINT', interrupt);
  process.on('SIGTERM', terminate);
  try {
    const code = await new Promise((resolve, reject) => {
      child.once('error', reject);
      child.once('close', (status, signal) => resolve(status ?? (signal === 'SIGINT' ? 130 : 1)));
    });
    process.exitCode = code;
  } finally {
    process.off('SIGINT', interrupt);
    process.off('SIGTERM', terminate);
  }
} finally {
  await rm(temporary, { recursive: true, force: true });
}
