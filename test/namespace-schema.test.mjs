import assert from 'node:assert/strict';
import { test } from 'node:test';
import { directoryCatalogTableUri, scopedDirectoryCatalogStorage } from '../dist/catalog/directory-catalog-storage.js';
import { lanceDatasetBasicStats, lanceDatasetJsonArrowSchema } from '../dist/catalog/namespace-schema.js';

const bytes = (value) => new TextEncoder().encode(value);
function field(id, name, logicalType, parentId = -1, kind = 'leaf', nullable = true, metadata = new Map()) {
  return { id, name, logicalType, parentId, kind, nullable, metadata };
}

test('describes scalar and nested Arrow types in catalog schemas', () => {
  const scalars = [
    ['null', 'null'], ['bool', 'bool'], ['int32', 'int32'], ['uint64', 'uint64'],
    ['halffloat', 'float16'], ['float', 'float32'], ['double', 'float64'], ['string', 'utf8'],
    ['large_string', 'large_utf8'], ['binary', 'binary'], ['large_binary', 'large_binary'],
    ['date32:day', 'date32'], ['date64:ms', 'date64'], ['time32:s', 'time32'], ['time64:ns', 'time64'],
    ['timestamp:us', 'timestamp'], ['timestamp:s', 'timestamp:s'], ['timestamp:ns:UTC', 'timestamp:ns:UTC'],
    ['duration:s', 'duration:s'], ['duration:us', 'duration'], ['duration:ns', 'duration:ns'],
  ];
  const fields = scalars.map(([logicalType], id) => field(id, `value_${id}`, logicalType));
  for (const width of [32, 64, 128, 256]) {
    const id = fields.length;
    fields.push(field(id, `decimal_${width}`, `decimal:${width}:8:2`));
  }
  const base = fields.length;
  fields.push(
    field(base, 'binary', 'fixed_size_binary:8'),
    field(base + 1, 'tensor', 'fixed_size_list:float:3', -1, 'leaf', true, new Map([['label', bytes('vector')]])),
    field(base + 2, 'record', 'struct', -1, 'parent'),
    field(base + 3, 'list', 'large_list', base + 2, 'repeated'),
    field(base + 4, 'item', 'string', base + 3),
    field(base + 5, 'mapping', 'map', -1, 'repeated'),
    field(base + 6, 'entries', 'struct', base + 5, 'parent', false),
    field(base + 7, 'key', 'string', base + 6, 'leaf', false),
    field(base + 8, 'value', 'int32', base + 6),
  );
  const schema = lanceDatasetJsonArrowSchema({ schema: fields, manifest: { schemaMetadata: new Map([['owner', bytes('team')]]) } });
  assert.deepEqual(schema.metadata, { owner: 'team' });
  assert.deepEqual(schema.fields.slice(0, scalars.length).map((value) => value.type.type), scalars.map(([, type]) => type));
  assert.deepEqual(schema.fields.slice(scalars.length, base).map((value) => value.type),
    [32, 64, 128, 256].map((width) => ({ type: `decimal${width}`, length: 8002 })));
  const [binary, tensor, record, mapping] = schema.fields.slice(base);
  assert.deepEqual(binary.type, { type: 'fixed_size_binary', length: 8 });
  assert.equal(tensor.type.type, 'fixed_size_list');
  assert.equal(tensor.type.length, 3);
  assert.deepEqual(tensor.metadata, { label: 'vector' });
  assert.equal(record.type.fields[0].type.type, 'large_list');
  assert.equal(mapping.type.type, 'map');
  assert.deepEqual(mapping.type.fields[0].type.fields.map((value) => value.type.type), ['utf8', 'int32']);
});

test('checks catalog statistics and scoped storage paths', async () => {
  const dataset = { manifest: { fragments: [{ physicalRows: 5n }, { physicalRows: 3n }] }, numFragments: 2,
    countRows: async () => 6n };
  assert.deepEqual(await lanceDatasetBasicStats(dataset), { numDeletedRows: 2, numFragments: 2 });
  await assert.rejects(() => lanceDatasetBasicStats({ ...dataset, countRows: async () => 9n }), { lanceCode: 'CORRUPT_FILE' });
  await assert.rejects(() => lanceDatasetBasicStats({ ...dataset, countRows: async () => 0n,
    manifest: { fragments: [{ physicalRows: 1n << 54n }] } }), { lanceCode: 'UNSUPPORTED_FEATURE' });
  const calls = [];
  const storage = {
    getRootUri: () => 's3://bucket/root',
    list: async (path) => { calls.push(path); return ['team/sub/file', 'outside']; },
    listRecursive: async (path) => { calls.push(path); return ['team/sub/file']; },
    open: async (path) => { calls.push(path); return path; },
    openBasePath: async (...args) => args, openExternalBlob: async (uri) => uri,
    writeIfAbsent: async (path) => { calls.push(path); return true; },
    mutateIfUnchanged: async (path) => { calls.push(path); return true; },
    deleteIfExists: async (path) => { calls.push(path); return true; },
  };
  const scoped = scopedDirectoryCatalogStorage(storage, 'team/sub/');
  assert.equal(scoped.getRootUri(), 's3://bucket/root/team/sub/');
  assert.equal(directoryCatalogTableUri(scoped, 'events.lance'), 's3://bucket/root/team/sub/events.lance');
  assert.deepEqual(await scoped.list(''), ['file', 'outside']);
  assert.deepEqual(await scoped.listRecursive('events'), ['file']);
  assert.equal(await scoped.open('file'), 'team/sub/file');
  assert.deepEqual(await scoped.openBasePath('base', 'file'), ['base', 'file']);
  assert.equal(await scoped.openExternalBlob('s3://bucket/blob'), 's3://bucket/blob');
  assert.equal(await scoped.writeIfAbsent('new', bytes('a')), true);
  assert.equal(await scoped.mutateIfUnchanged('new', bytes('a')), true);
  assert.equal(await scoped.deleteIfExists('new'), true);
  assert.deepEqual(calls, ['team/sub', 'team/sub/events', 'team/sub/file', 'team/sub/new', 'team/sub/new', 'team/sub/new']);
  assert.throws(() => directoryCatalogTableUri({}, 'file'), { lanceCode: 'UNSUPPORTED_FEATURE' });
  assert.throws(() => directoryCatalogTableUri({ getRootUri: () => 'invalid' }, 'file'), { lanceCode: 'UNSUPPORTED_FEATURE' });
});
