import assert from 'node:assert/strict';
import { readFile, readdir } from 'node:fs/promises';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { LanceDataset } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';
import { writePrimitiveLanceFile } from '../dist/file/primitive-writer.js';
import { asRandomAccessFile } from '../dist/io/random-access-file.js';
import { getLanceScalarIndexColumnMapping, openLanceScalarIndexColumnReader } from '../dist/table/scalar-index-reader.js';

async function collect(values) {
  const result = [];
  for await (const value of values) result.push(value);
  return result;
}

test('maps legacy and current scalar index columns', () => {
  const file = { fieldIds: [4, 7, 9], columnIndices: [1, -1], fileMajorVersion: 2, fileMinorVersion: 2 };
  assert.deepEqual(getLanceScalarIndexColumnMapping(file, 4), { kind: 'v2', columnIndex: 1 });
  assert.equal(getLanceScalarIndexColumnMapping(file, 7), undefined);
  assert.equal(getLanceScalarIndexColumnMapping(file, 9), undefined);
  assert.deepEqual(getLanceScalarIndexColumnMapping({ ...file, fileMajorVersion: 0, fileMinorVersion: 2 }, 7), { kind: 'v1' });
  assert.deepEqual(getLanceScalarIndexColumnMapping({ ...file, fileMajorVersion: 0, fileMinorVersion: 3 }, 4),
    { kind: 'v2', columnIndex: 1 });
  assert.throws(() => getLanceScalarIndexColumnMapping(file, 8), { lanceCode: 'CORRUPT_FILE' });
  assert.throws(() => getLanceScalarIndexColumnMapping({ ...file, fileMajorVersion: 1 }, 4),
    { lanceCode: 'UNSUPPORTED_FEATURE' });
});

test('opens scalar index readers for legacy and current files', async () => {
  const root = fileURLToPath(new URL('./fixtures/upstream-datasets/datasets/v0.2-legacy/', import.meta.url));
  const storage = new NodeLanceStorage(root);
  const dataset = await LanceDataset.open(storage);
  const dataFile = dataset.manifest.fragments[0].files[0];
  const legacyBytes = await readFile(`${root}/data/${(await readdir(`${root}/data`))[0]}`);
  const field = dataset.schema.find((item) => item.name === 'id');
  const legacy = await openLanceScalarIndexColumnReader(asRandomAccessFile(legacyBytes), dataFile,
    getLanceScalarIndexColumnMapping(dataFile, field.id), dataset.schema, field, {});
  assert.equal(legacy.kind, 'v1');
  assert.deepEqual(await collect(legacy.values), [1, 2, 3, 4, 5, 6]);
  await assert.rejects(() => openLanceScalarIndexColumnReader(asRandomAccessFile(legacyBytes), dataFile,
    { kind: 'v1' }, dataset.schema, { ...field, logicalType: 'int64' }, {}), { lanceCode: 'CORRUPT_FILE' });

  const currentField = { id: 0, parentId: -1, name: 'id', kind: 'leaf', nullable: false,
    logicalType: 'int32', metadata: new Map() };
  const currentBytes = writePrimitiveLanceFile({ version: { major: 2, minor: 2 },
    schema: { fields: [currentField], metadata: new Map() }, columns: [{ fieldId: 0, values: [7, 8, 9] }] });
  const current = await openLanceScalarIndexColumnReader(asRandomAccessFile(currentBytes), {},
    { kind: 'v2', columnIndex: 0 }, [currentField], currentField, {});
  assert.equal(current.kind, 'v2');
  assert.deepEqual(await collect(current.values), [7, 8, 9]);
  await assert.rejects(() => openLanceScalarIndexColumnReader(asRandomAccessFile(currentBytes), {},
    { kind: 'v2', columnIndex: 0 }, [currentField], { ...currentField, logicalType: 'int64' }, {}),
  { lanceCode: 'CORRUPT_FILE' });
});
