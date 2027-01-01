import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import * as arrow from 'arrow-typescript';
import { createLanceDataset, LanceDataset, LanceDirectoryCatalogV2 } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

async function withManifest(rows, run, fields, types = {}) {
  const root = await mkdtemp(join(tmpdir(), 'lance-catalog-manifest-'));
  try {
    const names = fields ?? ['object_id', 'object_type', 'location', 'metadata'];
    const columns = Object.fromEntries(names.map((name) => [name, arrow.vectorFromArray(
      rows.map((row) => row[name] ?? null), types[name] ?? 'utf8',
    )]));
    await createLanceDataset(new NodeLanceStorage(join(root, '__manifest')), arrow.tableFromArrays(columns));
    await run(new LanceDirectoryCatalogV2(new NodeLanceStorage(root), { directoryListingEnabled: false }));
  } finally { await rm(root, { recursive: true, force: true }); }
}

test('validates catalog manifest columns and namespace metadata', async () => {
  const namespace = { object_id: 'team', object_type: 'namespace', location: null, metadata: '{"owner":"data"}' };
  const cases = [
    [[{ ...namespace, object_id: null }], undefined, /object_id must be a string/],
    [[{ ...namespace, object_type: null }], undefined, /object_type must be a string/],
    [[{ ...namespace, object_type: 'table' }], undefined, /table entries must have a location/],
    [[{ ...namespace, object_id: 'team$' }], undefined, /invalid object_id/],
    [[{ ...namespace, object_id: '$team' }], undefined, /invalid object_id/],
    [[{ ...namespace, object_id: 'team$$child' }], undefined, /invalid object_id/],
    [[namespace, namespace], undefined, /duplicate object_id/],
    [[{ ...namespace, metadata: '{' }], undefined, /not valid JSON/],
    [[{ ...namespace, metadata: '[]' }], undefined, /must be a string map/],
    [[{ ...namespace, metadata: '{"owner":12}' }], undefined, /must contain string values/],
    [[namespace], ['object_id', 'object_type', 'location'], /metadata must be a string/],
    [[namespace], ['object_type', 'location', 'metadata'], /object_id must be a string/],
    [[namespace], ['object_id', 'location', 'metadata'], /object_type must be a string/],
    [[namespace], ['object_id', 'object_type', 'metadata'], /location must be a string/],
  ];
  for (const [rows, fields, message] of cases) {
    await withManifest(rows, async (catalog) => {
      await assert.rejects(() => catalog.listNamespaces(), { lanceCode: 'CORRUPT_FILE', message });
    }, fields);
  }
  await withManifest([namespace], async (catalog) => {
    assert.deepEqual(await catalog.describeNamespace({ id: ['team'] }), { properties: { owner: 'data' } });
  });
});

test('validates the entire catalog schema before starting column reads', async (t) => {
  const row = { object_id: 'team', object_type: 'namespace', location: null };
  await withManifest([row], async (catalog) => {
    const scan = t.mock.method(LanceDataset.prototype, 'scanPrimitiveColumn');
    await assert.rejects(() => catalog.listNamespaces(), {
      lanceCode: 'CORRUPT_FILE', message: /metadata must be a string/,
    });
    assert.equal(scan.mock.callCount(), 0);
  }, Object.keys(row));
});

test('requires string catalog columns', async () => {
  const row = { object_id: 'team', object_type: 'namespace', location: null, metadata: null };
  for (const name of ['object_id', 'object_type', 'location', 'metadata']) {
    await withManifest([{ ...row, [name]: 1 }], async (catalog) => {
      await assert.rejects(() => catalog.listNamespaces(), {
        lanceCode: 'CORRUPT_FILE', message: new RegExp(`${name} must be a string`),
      });
    }, undefined, { [name]: 'int32' });
  }
});

test('preserves catalog extension columns on updates and validates required extensions', async () => {
  const root = await mkdtemp(join(tmpdir(), 'lance-catalog-extensions-'));
  try {
    const schema = arrow.schema([
      arrow.field('object_id', 'utf8', false), arrow.field('object_type', 'utf8', false),
      arrow.field('location', 'utf8', true), arrow.field('metadata', 'utf8', true),
      arrow.field('extra', 'utf8', false),
    ]);
    const columns = Object.fromEntries(schema.fields.map((field, index) => [field.name,
      arrow.vectorFromArray([['team', 'namespace', null, '{"owner":"data"}', 'preserved'][index]], field.type)]));
    await createLanceDataset(new NodeLanceStorage(join(root, '__manifest')), arrow.tableFromArrays(columns, schema));
    const catalog = new LanceDirectoryCatalogV2(new NodeLanceStorage(root), { directoryListingEnabled: false });
    await assert.rejects(() => catalog.createNamespace({ id: ['another'] }), {
      lanceCode: 'UNSUPPORTED_FEATURE', message: /required manifest extension column extra/,
    });
    await catalog.createNamespace({ id: ['team'], mode: 'Overwrite', properties: { owner: 'updated' } });
    assert.deepEqual(await catalog.describeNamespace({ id: ['team'] }), { properties: { owner: 'updated' } });
    const manifest = await LanceDataset.open(new NodeLanceStorage(join(root, '__manifest')));
    const field = manifest.schema.find((entry) => entry.name === 'extra');
    const values = [];
    for await (const value of manifest.scanPrimitiveColumn(field.id)) values.push(value);
    assert.deepEqual(values, ['preserved']);
  } finally { await rm(root, { recursive: true, force: true }); }
});
