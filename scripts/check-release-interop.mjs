import { readFile, readdir } from 'node:fs/promises';
import { join } from 'node:path';
import { tableFromIPC } from 'apache-arrow';
import { createLanceDataset } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

const [input, output, minor = '3'] = process.argv.slice(2);
if (!input || !output) throw new Error('Expected input and output directories');
if (!['1', '2', '3'].includes(minor)) throw new Error('Expected Lance version 2.1, 2.2, or 2.3');

for (const name of (await readdir(input)).filter((entry) => entry.endsWith('.arrow')).sort()) {
  const table = tableFromIPC(await readFile(join(input, name)));
  await createLanceDataset(new NodeLanceStorage(join(output, name.slice(0, -6))), table, {
    fileVersion: { major: 2, minor: Number(minor) },
  });
}
