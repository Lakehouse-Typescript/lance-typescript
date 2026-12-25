import { readFile, readdir } from 'node:fs/promises';
import { join } from 'node:path';
import { zstdCompressSync } from 'node:zlib';
import { tableFromIPC } from 'arrow-typescript';
import { appendLanceDataset, compactLanceDataset, createLanceDataset } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

const [input, output, minor = '3'] = process.argv.slice(2);
if (!input || !output) throw new Error('Expected input and output directories');
if (!['1', '2', '3'].includes(minor)) throw new Error('Expected Lance version 2.1, 2.2, or 2.3');

for (const name of (await readdir(input)).filter((entry) => entry.endsWith('.arrow')).sort()) {
  const table = tableFromIPC(await readFile(join(input, name)));
  const compressed = table.schema.fields.some((field) =>
    field.metadata.get('lance-encoding:compression') === 'zstd');
  const storage = new NodeLanceStorage(join(output, name.slice(0, -6)));
  const options = {
    fileVersion: { major: 2, minor: Number(minor) },
    ...(compressed ? { compressionEncoders: { zstd: zstdCompressSync } } : {}),
  };
  if (minor === '2' && name.startsWith('compaction-')) {
    const middle = Math.floor(table.numRows / 2);
    await createLanceDataset(storage, table.slice(0, middle), options);
    const before = await appendLanceDataset(storage, table.slice(middle), options);
    const after = await compactLanceDataset(storage, { targetRowsPerFragment: table.numRows * 2 });
    if (after.manifest.fragments.length >= before.manifest.fragments.length) {
      throw new Error(`Compaction did not rewrite ${name}`);
    }
  } else {
    await createLanceDataset(storage, table, options);
  }
}
