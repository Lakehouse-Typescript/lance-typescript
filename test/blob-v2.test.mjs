import assert from 'node:assert/strict';
import { mkdir, mkdtemp, readdir, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { fileURLToPath, pathToFileURL } from 'node:url';
import * as arrow from 'arrow-typescript';
import { addLanceColumns, appendLanceDataset, compactLanceDataset, createLanceBranch, createLanceDataset, deleteLanceRows, LanceDataset, replaceLanceColumns, updateLanceDatasetMetadata, updateLanceRows } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';
import { concatBytes, encodeProtoBytes, encodeProtoUint } from '../dist/protobuf/writer.js';
import { writeLanceRoaringDeletionVector } from '../dist/table/deletion-vector.js';
import { encodeLanceManifestDataFile, writeLanceManifestFile } from '../dist/table/manifest-writer.js';
import { formatLanceManifestPath } from '../dist/table/version-path.js';

const bytes = (...values) => Uint8Array.of(...values);
const blob = (data = null, uri = null, position = null, size = null) => ({ data, uri, position, size });

function blobField(complete = true) {
  const children = [arrow.field('data', 'largeBinary', true), arrow.field('uri', 'utf8', true)];
  if (complete) children.push(arrow.field('position', 'uint64', true), arrow.field('size', 'uint64', true));
  return arrow.field('image', arrow.struct(children), true, Object.fromEntries(new Map([
    ['ARROW:extension:name', 'lance.blob.v2'],
    ['lance-encoding:blob-inline-size-threshold', '2'],
    ['lance-encoding:blob-dedicated-size-threshold', '8'],
  ])));
}

function table(values, { complete = true, managed = false } = {}) {
  const field = blobField(complete);
  const schema = arrow.schema([field], managed ? { 'lance.blob.managed': 'true' } : {});
  const normalized = complete ? values : values.map((value) => value === null ? null : { data: value.data, uri: value.uri });
  return arrow.tableFromArrays({ image: arrow.vectorFromArray(normalized, field.type) }, schema);
}

async function collect(iterable) {
  const values = [];
  for await (const value of iterable) values.push(value);
  return values;
}

function plain(value) {
  if (value === null || typeof value !== 'object') return value;
  if (Array.isArray(value) || ArrayBuffer.isView(value) || typeof value[Symbol.iterator] === 'function') return Array.from(value, plain);
  return Object.fromEntries(Object.entries(value).map(([key, item]) => [key, plain(item)]));
}

async function withStorage(run) {
  const directory = await mkdtemp(join(tmpdir(), 'lance-blobs-'));
  try { await run(new NodeLanceStorage(join(directory, 'table'), { allowedExternalBasePaths: [directory] }), directory); }
  finally { await rm(directory, { recursive: true, force: true }); }
}

test('rejects covered Blob overlays and reads empty overlay coverage', async () => {
  await withStorage(async (storage) => {
    const values = [blob(bytes(1)), null, blob(bytes(2, 3))];
    const base = await createLanceDataset(storage, table(values));
    const fieldId = base.schema.find((field) => field.name === 'image').id;
    const fragment = base.manifest.fragments[0];
    for (const [version, offsets] of [[2n, []], [3n, [0n]]]) {
      const overlay = concatBytes([
        encodeProtoBytes(1, encodeLanceManifestDataFile(fragment.files[0])),
        encodeProtoBytes(2, writeLanceRoaringDeletionVector(offsets)), encodeProtoUint(3, 1n),
      ]);
      const manifest = { ...base.manifest, version,
        readerFeatureFlags: base.manifest.readerFeatureFlags | 64n,
        writerFeatureFlags: base.manifest.writerFeatureFlags | 64n,
        fragments: [{ ...fragment, overlays: [overlay] }] };
      assert.equal(await storage.writeIfAbsent(formatLanceManifestPath(version), writeLanceManifestFile(manifest)), true);
      const dataset = await LanceDataset.open(storage, { version, enableUnstableDataOverlayFiles: true });
      if (offsets.length === 0) {
        assert.deepEqual(await collect(dataset.scanBlobColumn(fieldId)), [bytes(1), null, bytes(2, 3)]);
      } else {
        for (const scan of [() => dataset.scanBlobColumn(fieldId), () => dataset.scanBlobDescriptors(fieldId)]) {
          await assert.rejects(() => collect(scan()), { lanceCode: 'UNSUPPORTED_FEATURE', message: /Blob data overlays/u });
        }
      }
    }
  });
});

test('reads nullable Blobs across old and backfilled fragments', async () => {
  await withStorage(async (storage) => {
    const ids = (values) => arrow.tableFromArrays({ id: arrow.vectorFromArray(values, 'int32') });
    await createLanceDataset(storage, ids([1, 2, 3]));
    await appendLanceDataset(storage, ids([4, 5]));
    const added = await addLanceColumns(storage, arrow.schema([blobField()]));
    const fieldId = added.schema.find((field) => field.name === 'image').id;
    assert.deepEqual(await collect(added.scanBlobColumn(fieldId)), [null, null, null, null, null]);
    const replaced = await replaceLanceColumns(storage, [{ fragmentId: 1n, rows: table([blob(bytes(1, 2)), null]) }]);
    assert.deepEqual(await collect(replaced.scanBlobColumn(fieldId)), [null, null, null, bytes(1, 2), null]);
    const deleted = await deleteLanceRows(storage, [{ fragmentId: 0n, rowOffsets: [1] }]);
    assert.deepEqual(await collect(deleted.scanBlobColumn(fieldId)), [null, null, bytes(1, 2), null]);
    const descriptors = await collect(deleted.scanBlobDescriptors(fieldId));
    assert.deepEqual(descriptors.map((value) => value?.kind ?? null), [null, null, 0, null]);
  });
});

test('projects nullable Structs containing newly added Blobs', async () => {
  await withStorage(async (storage) => {
    const ids = (values) => arrow.tableFromArrays({ id: arrow.vectorFromArray(values, 'int32') });
    await createLanceDataset(storage, ids([1, 2]));
    await appendLanceDataset(storage, ids([3, 4, 5]));
    const profile = arrow.field('profile', arrow.struct([blobField()]), true);
    const group = arrow.field('group', arrow.struct([profile]), true);
    const added = await addLanceColumns(storage, arrow.schema([group]));
    const groupId = added.schema.find((field) => field.name === 'group').id;
    const input = [{ profile: { image: blob(bytes(7)) } }, { profile: null }, null];
    const replaced = await replaceLanceColumns(storage, [{ fragmentId: 1n, rows: arrow.tableFromArrays({
      group: arrow.vectorFromArray(input, group.type),
    }, arrow.schema([group])) }]);
    const scan = async (dataset) => {
      const result = [];
      for await (const batch of dataset.scanBatches([groupId], { batchSize: 2 })) {
        result.push(...Array.from(batch.getChildAt(0), plain));
      }
      return result;
    };
    const expected = [null, null, { profile: { image: [7] } }, { profile: null }, null];
    assert.deepEqual(await scan(added), [null, null, null, null, null]);
    assert.deepEqual(await scan(replaced), expected);
    const selected = await replaced.take([4, 2, 0, 3], [groupId]);
    assert.deepEqual(Array.from(selected.getChildAt(0), plain), [expected[4], expected[2], expected[0], expected[3]]);
  });
});

test('places and reads inline, packed, dedicated, and external blobs', async () => {
  await withStorage(async (storage, directory) => {
    const external = join(directory, 'external.bin');
    await writeFile(external, bytes(21, 22, 23, 24, 25));
    const uri = pathToFileURL(external).href;
    const values = [null, blob(bytes()), blob(bytes(1, 2)), blob(bytes(3, 4, 5)), blob(bytes(6, 7, 8, 9)),
      blob(bytes(10, 11, 12, 13)), blob(bytes(1, 2, 3, 4, 5, 6, 7, 8, 9)), blob(null, uri), blob(null, uri, 1n, 3n)];
    const dataset = await createLanceDataset(storage, table(values), { allowExternalBlobOutsideBases: true, blobPackFileSizeThreshold: 7 });
    const id = dataset.schema.find((field) => field.name === 'image').id;
    assert.deepEqual(dataset.manifest.fragments[0].files[0].fieldIds, [id]);
    const descriptors = await collect(dataset.scanBlobDescriptors(id));
    assert.deepEqual(descriptors.map((value) => value?.kind ?? null), [null, 0, 0, 1, 1, 1, 2, 3, 3]);
    const expected = [null, bytes(), bytes(1, 2), bytes(3, 4, 5), bytes(6, 7, 8, 9), bytes(10, 11, 12, 13),
      bytes(1, 2, 3, 4, 5, 6, 7, 8, 9), bytes(21, 22, 23, 24, 25), bytes(22, 23, 24)];
    assert.deepEqual(await collect(dataset.scanBlobColumn(id)), expected);
    const scanned = [];
    for await (const batch of dataset.scanBatches([id], { batchSize: 3 })) scanned.push(...batch.getChildAt(0));
    assert.deepEqual(scanned.map((value) => value === null ? null : Uint8Array.from(value)), expected);
    const taken = await dataset.take([8n, 2n, 0n, 4n], [id]);
    assert.deepEqual(Array.from(taken.getChildAt(0), (value) => value === null ? null : Uint8Array.from(value)),
      [expected[8], expected[2], null, expected[4]]);
    await assert.rejects(async () => collect(dataset.scanBlobColumn(9999)), { lanceCode: 'INVALID_ARGUMENT' });
  });
});

test('ingests URI ranges and preserves blobs through updates and compaction', async () => {
  await withStorage(async (storage, directory) => {
    const external = join(directory, 'source.bin');
    await writeFile(external, bytes(10, 20, 30, 40, 50));
    const uri = pathToFileURL(external).href;
    const options = { externalBlobMode: 'ingest', blobPackFileSizeThreshold: 7 };
    await createLanceDataset(storage, table([blob(bytes(1)), blob(null, uri, 1n, 3n), null]), options);
    await appendLanceDataset(storage, table([blob(bytes(2, 3, 4))]), options);
    await updateLanceRows(storage, [{ fragmentId: 0n, rowOffsets: [0], rows: table([blob(null, uri, 2n, 2n)]) }], options);
    await replaceLanceColumns(storage, [{ fragmentId: 1n, rows: table([blob(bytes(5, 6, 7, 8, 9))]) }], options);
    const dataset = await compactLanceDataset(storage, { targetRowsPerFragment: 2, blobPackFileSizeThreshold: 7 });
    const id = dataset.schema.find((field) => field.name === 'image').id;
    assert.deepEqual(await collect(dataset.scanBlobColumn(id)), [bytes(20, 30, 40), null, bytes(5, 6, 7, 8, 9), bytes(30, 40)]);
    assert.equal(await (await LanceDataset.open(storage)).countRows(), 4n);
  });
});

test('references and ingests blobs through the longest registered base path', async () => {
  await withStorage(async (storage, directory) => {
    const parent = join(directory, 'sources');
    const child = join(parent, 'nested');
    await mkdir(child, { recursive: true });
    const source = join(child, 'café image.bin');
    await writeFile(source, bytes(10, 20, 30, 40, 50));
    const uri = pathToFileURL(source).href;
    const basePaths = [
      { id: 1, isDatasetRoot: false, path: pathToFileURL(parent).href },
      { id: 2, isDatasetRoot: false, path: child },
    ];
    const dataset = await createLanceDataset(storage, table([blob(null, uri, 1n, 3n), blob(null, uri)]), { basePaths });
    const id = dataset.schema.find((field) => field.name === 'image').id;
    const descriptors = await collect(dataset.scanBlobDescriptors(id));
    assert.deepEqual(descriptors.map((value) => [value.kind, value.blob_id, value.blob_uri]), [
      [3, 2, 'café image.bin'], [3, 2, 'café image.bin'],
    ]);
    assert.deepEqual(await collect(dataset.scanBlobColumn(id)), [bytes(20, 30, 40), bytes(10, 20, 30, 40, 50)]);
    const appended = await appendLanceDataset(storage, table([blob(null, uri, 2n, 2n)]), { externalBlobMode: 'ingest' });
    assert.deepEqual(await collect(appended.scanBlobColumn(id)), [bytes(20, 30, 40), bytes(10, 20, 30, 40, 50), bytes(30, 40)]);
    await assert.rejects(() => appendLanceDataset(storage, table([blob(null, uri, 4n, 2n)]),
      { externalBlobMode: 'ingest' }), { lanceCode: 'INVALID_ARGUMENT' });
    await assert.rejects(() => appendLanceDataset(storage, table([blob(null, `${uri}?version=1`)])),
      { lanceCode: 'INVALID_ARGUMENT' });
  });
});

test('closes Blob sources after failed and successful ingestion', async () => {
  await withStorage(async (storage) => {
    const basePaths = [{ id: 7, isDatasetRoot: false, path: 'file:///registered' }];
    const original = await createLanceDataset(storage, table([null]), { basePaths });
    const registered = 'file:///registered/image';
    const external = 'file:///elsewhere/image';
    const ingest = (adapter, uri, position = null, size = null) => appendLanceDataset(
      adapter, table([blob(null, uri, position, size)]), { externalBlobMode: 'ingest' },
    );
    const limited = Object.create(storage);
    limited.openBasePath = undefined;
    limited.openExternalBlob = undefined;
    for (const uri of [registered, external]) {
      await assert.rejects(() => ingest(limited, uri), { lanceCode: 'UNSUPPORTED_FEATURE' });
    }

    const events = [];
    const payload = bytes(10, 20, 30, 40);
    let sourceSize = 4n;
    let readFailure;
    let shortRead = false;
    const source = () => ({
      size: sourceSize,
      async read(offset, length) {
        events.push(['read', offset, length]);
        if (readFailure) throw readFailure;
        return payload.subarray(Number(offset), Number(offset) + length - Number(shortRead));
      },
      async close() { events.push(['close']); },
    });
    const adapter = Object.create(storage);
    adapter.openBasePath = async (base, path) => { events.push(['base', base, path]); return source(); };
    adapter.openExternalBlob = async (uri) => { events.push(['external', uri]); return source(); };

    await assert.rejects(() => ingest(adapter, registered, 3n, 2n), { lanceCode: 'INVALID_ARGUMENT' });
    assert.deepEqual(events.splice(0), [['base', 'file:///registered', 'image'], ['close']]);
    shortRead = true;
    await assert.rejects(() => ingest(adapter, external, 1n, 2n), { lanceCode: 'IO_FAILURE' });
    assert.deepEqual(events.splice(0), [['external', external], ['read', 1n, 2], ['close']]);
    shortRead = false;
    readFailure = new Error('source unavailable');
    await assert.rejects(() => ingest(adapter, registered), (error) => error === readFailure);
    assert.deepEqual(events.splice(0), [['base', 'file:///registered', 'image'], ['read', 0n, 4], ['close']]);
    readFailure = undefined;
    sourceSize = BigInt(Number.MAX_SAFE_INTEGER) + 1n;
    await assert.rejects(() => ingest(adapter, external), { lanceCode: 'UNSUPPORTED_FEATURE' });
    assert.deepEqual(events.splice(0), [['external', external], ['close']]);
    assert.equal((await LanceDataset.open(storage)).version, original.version);

    sourceSize = 4n;
    const appended = await ingest(adapter, registered, 1n, 2n);
    assert.deepEqual(events, [['base', 'file:///registered', 'image'], ['read', 1n, 2], ['close']]);
    const id = appended.schema.find((field) => field.name === 'image').id;
    assert.deepEqual(await collect(appended.scanBlobColumn(id)), [null, bytes(20, 30)]);
  });
});

test('writes managed blobs and validates input and placement options', async () => {
  await withStorage(async (storage, directory) => {
    const values = [blob(bytes(1)), blob(bytes(2, 3, 4)), blob(bytes(5, 6, 7, 8, 9, 10, 11, 12, 13)), null];
    const dataset = await createLanceDataset(storage, table(values, { managed: true, complete: false }));
    const id = dataset.schema.find((field) => field.name === 'image').id;
    assert.deepEqual((await collect(dataset.scanBlobDescriptors(id))).map((value) => value?.kind ?? null), [0, 4, 4, null]);
    assert.deepEqual(await collect(dataset.scanBlobColumn(id)), [bytes(1), bytes(2, 3, 4), bytes(5, 6, 7, 8, 9, 10, 11, 12, 13), null]);
    assert.equal((await readdir(join(directory, 'table', '_blobs'))).length, 1);
    await appendLanceDataset(storage, table([blob(bytes(20, 21, 22))], { managed: true, complete: false }));
    const compacted = await compactLanceDataset(storage, { targetRowsPerFragment: 3 });
    assert.deepEqual(await collect(compacted.scanBlobColumn(id)), [...values.map((value) => value?.data ?? null), bytes(20, 21, 22)]);
    const invalid = [blob(), blob(bytes(1), 'file:///tmp/x'), blob(null, 'relative'), blob(bytes(1), null, 1n, 1n),
      blob(null, 'file:///tmp/x', 1n, null), blob(null, 'file:///tmp/x', 0n, 0n)];
    for (const value of invalid) {
      await assert.rejects(() => appendLanceDataset(storage, table([value], { managed: true })), { lanceCode: 'INVALID_ARGUMENT' });
    }
    await assert.rejects(() => appendLanceDataset(storage, table([blob(null, 'file:///tmp/x')], { managed: true })), { lanceCode: 'INVALID_ARGUMENT' });
    await assert.rejects(() => appendLanceDataset(storage, table([blob(bytes(1))], { managed: true }), { blobPackFileSizeThreshold: 0 }), { lanceCode: 'INVALID_ARGUMENT' });
  });
});

for (const managed of [false, true]) {
  test(`compacts ${managed ? 'managed' : 'packed and dedicated'} blobs across branch roots`, async () => {
    await withStorage(async (storage) => {
      const first = [blob(bytes(1)), blob(bytes(2, 3, 4)), blob(bytes(5, 6, 7, 8, 9, 10, 11, 12, 13)), null];
      const extra = [blob(bytes(14, 15, 16, 17)), blob(bytes(18, 19, 20, 21, 22, 23, 24, 25, 26))];
      const input = (values) => table(values, { managed, complete: !managed });
      const main = await createLanceDataset(storage, input(first), { blobPackFileSizeThreshold: 7 });
      const id = main.schema.find((field) => field.name === 'image').id;
      await createLanceBranch(storage, 'feature');
      await appendLanceDataset(storage, input(extra), { branch: 'feature', blobPackFileSizeThreshold: 7 });
      const compacted = await compactLanceDataset(storage, {
        branch: 'feature', targetRowsPerFragment: 20, blobPackFileSizeThreshold: 7,
      });
      assert.deepEqual(await collect(compacted.scanBlobColumn(id)), [...first, ...extra].map((value) => value?.data ?? null));
      const descriptors = await collect(compacted.scanBlobDescriptors(id));
      assert.deepEqual(descriptors.map((value) => value?.kind ?? null), managed
        ? [0, 5, 5, null, 4, 4] : [0, 1, 2, null, 1, 2]);
      if (managed) {
        const next = blob(bytes(31, 32, 33));
        await appendLanceDataset(storage, input([next]), { branch: 'feature' });
        const rewritten = await compactLanceDataset(storage, { branch: 'feature', targetRowsPerFragment: 20 });
        assert.deepEqual(await collect(rewritten.scanBlobColumn(id)),
          [...first, ...extra, next].map((value) => value?.data ?? null));
        assert.ok((await collect(rewritten.scanBlobDescriptors(id))).some((value) => value?.kind === 5));
      }
      assert.deepEqual(await collect((await LanceDataset.open(storage)).scanBlobColumn(id)),
        first.map((value) => value?.data ?? null));
    });
  });
}

test('preserves registered and absolute Blob references during compaction', async () => {
  await withStorage(async (storage, directory) => {
    const registered = join(directory, 'registered');
    await mkdir(registered);
    const relative = join(registered, 'source.bin');
    const absolute = join(directory, 'outside.bin');
    await writeFile(relative, bytes(1, 2, 3, 4));
    await writeFile(absolute, bytes(5, 6, 7, 8));
    const values = [blob(null, pathToFileURL(relative).href, 1n, 2n),
      blob(null, pathToFileURL(absolute).href, 2n, 2n)];
    await createLanceDataset(storage, table(values), {
      basePaths: [{ id: 2, isDatasetRoot: false, path: pathToFileURL(registered).href }],
      allowExternalBlobOutsideBases: true,
    });
    await appendLanceDataset(storage, table([null]));
    const compacted = await compactLanceDataset(storage, { targetRowsPerFragment: 10 });
    const id = compacted.schema.find((field) => field.name === 'image').id;
    const descriptors = await collect(compacted.scanBlobDescriptors(id));
    assert.deepEqual(descriptors.map((value) => value?.kind ?? null), [3, 3, null]);
    assert.deepEqual(descriptors.slice(0, 2).map((value) => value.blob_uri),
      ['source.bin', pathToFileURL(absolute).href]);
    assert.deepEqual(await collect(compacted.scanBlobColumn(id)), [bytes(2, 3), bytes(7, 8), null]);
  });
});

test('preserves existing sidecars when compacting into managed blobs', async () => {
  await withStorage(async (storage) => {
    const values = [blob(bytes(1, 2, 3)), blob(bytes(4, 5, 6, 7, 8, 9, 10, 11, 12)), null];
    const original = await createLanceDataset(storage, table(values), { blobPackFileSizeThreshold: 7 });
    const id = original.schema.find((field) => field.name === 'image').id;
    assert.deepEqual((await collect(original.scanBlobDescriptors(id))).map((value) => value?.kind ?? null), [1, 2, null]);
    const enabled = await updateLanceDatasetMetadata(storage, {
      schemaMetadata: { updates: new Map([['lance.blob.managed', 'true']]) },
    });
    assert.equal(enabled.manifest.readerFeatureFlags & (1n << 14n), 1n << 14n);
    assert.equal(enabled.manifest.writerFeatureFlags & (1n << 14n), 1n << 14n);
    const compacted = await compactLanceDataset(storage, { targetRowsPerFragment: 2 });
    const descriptors = await collect(compacted.scanBlobDescriptors(id));
    assert.deepEqual(descriptors.map((value) => value?.kind ?? null), [4, 4, null]);
    assert.ok(descriptors.slice(0, 2).every((value) => /^data\/[^/]+\/[01]{32}\.blob$/u.test(value.blob_uri)));
    assert.deepEqual(await collect(compacted.scanBlobColumn(id)), values.map((value) => value?.data ?? null));
    assert.deepEqual(await collect(original.scanBlobColumn(id)), values.map((value) => value?.data ?? null));
  });
});

test('validates managed Blob metadata changes before publishing', async () => {
  await withStorage(async (storage) => {
    const original = await createLanceDataset(storage, table([blob(bytes(1, 2, 3))]));
    const update = (value) => updateLanceDatasetMetadata(storage, {
      schemaMetadata: { updates: new Map([['lance.blob.managed', value]]) },
    });
    await assert.rejects(() => update('sometimes'), { lanceCode: 'INVALID_ARGUMENT' });
    assert.equal((await LanceDataset.open(storage)).version, original.version);
    await update('true');
    const disabled = await update('false');
    assert.equal(disabled.manifest.readerFeatureFlags & (1n << 14n), 1n << 14n);
    assert.equal(disabled.manifest.writerFeatureFlags & (1n << 14n), 1n << 14n);
    const id = disabled.schema.find((field) => field.name === 'image').id;
    assert.deepEqual(await collect(disabled.scanBlobColumn(id)), [bytes(1, 2, 3)]);
  });
  await withStorage(async (storage) => {
    const original = await createLanceDataset(storage, arrow.tableFromArrays({ id: arrow.vectorFromArray([1], 'int32') }),
      { fileVersion: { major: 2, minor: 1 } });
    await assert.rejects(() => updateLanceDatasetMetadata(storage, {
      schemaMetadata: { updates: new Map([['lance.blob.managed', 'true']]) },
    }), { lanceCode: 'UNSUPPORTED_VERSION' });
    assert.equal((await LanceDataset.open(storage)).version, original.version);
  });
});

test('reads packed and dedicated blobs written by Lance', async () => {
  const path = fileURLToPath(new URL('./fixtures/upstream-datasets/datasets/v2.2-blobs/', import.meta.url));
  const dataset = await LanceDataset.open(new NodeLanceStorage(path));
  const id = dataset.schema.find((field) => field.name === 'image').id;
  assert.deepEqual(await collect(dataset.scanBlobColumn(id)), [null, bytes(), bytes(97), bytes(97, 98),
    bytes(97, 98, 99), bytes(97, 98, 99, 100), bytes(49, 50, 51, 52, 53, 54, 55, 56, 57), bytes(97, 98, 99, 100, 101, 102)]);
});

test('reads nested blobs written by Lance in scans and selections', async () => {
  const path = fileURLToPath(new URL('./fixtures/upstream-datasets/datasets/v2.2-nested-blobs/', import.meta.url));
  const dataset = await LanceDataset.open(new NodeLanceStorage(path));
  const fields = dataset.schema.filter((field) => field.parentId === -1).map((field) => field.id);
  const rows = [];
  for await (const batch of dataset.scanBatches(fields, { batchSize: 2 })) {
    for (const row of batch) rows.push(plain(row));
  }
  assert.deepEqual(rows, [
    { group: { image: [97] }, list: [[97], null] },
    { group: { image: null }, list: null },
    { group: null, list: [[97, 98, 99], [49, 50, 51, 52, 53, 54, 55, 56, 57], [97, 98, 99, 100]] },
  ]);
  const selected = await dataset.take([2n, 0n, 2n], fields);
  assert.deepEqual(Array.from(selected, plain), [rows[2], rows[0], rows[2]]);
});

for (const minor of [2, 3]) {
  test(`projects Blob-only Struct ancestors in Lance 2.${minor}`, async () => {
    for (const rootNullable of [false, true]) for (const innerNullable of [false, true]) {
      await withStorage(async (storage) => {
        const image = blobField();
        const inner = arrow.field('inner', arrow.struct([image]), innerNullable);
        const root = arrow.field('group', arrow.struct([inner]), rootNullable);
        const values = [
          { inner: { image: blob(bytes(1)) } },
          rootNullable ? null : { inner: { image: null } },
          { inner: innerNullable ? null : { image: null } },
          { inner: { image: blob(bytes(2, 3, 4)) } },
        ];
        const expected = [
          { inner: { image: bytes(1) } },
          rootNullable ? null : { inner: { image: null } },
          { inner: innerNullable ? null : { image: null } },
          { inner: { image: bytes(2, 3, 4) } },
        ];
        const input = arrow.tableFromArrays({ group: arrow.vectorFromArray(values, root.type) }, arrow.schema([root]));
        const dataset = await createLanceDataset(storage, input, { fileVersion: { major: 2, minor } });
        const innerId = dataset.schema.find((field) => field.name === 'inner').id;
        const imageId = dataset.schema.find((field) => field.name === 'image').id;
        for (const [id, projected] of [
          [0, expected], [innerId, expected.map((row) => row?.inner ?? null)],
          [imageId, expected.map((row) => row?.inner?.image ?? null)],
        ]) {
          const scanned = [];
          for await (const batch of dataset.scanBatches([id], { batchSize: 2 })) {
            scanned.push(...Array.from(batch.getChildAt(0), plain));
          }
          assert.deepEqual(scanned, projected.map(plain));
          const indices = [3, 1, 0, 2, 0];
          const selected = await dataset.take(indices.map(BigInt), [id]);
          assert.deepEqual(Array.from(selected.getChildAt(0), plain), indices.map((index) => plain(projected[index])));
        }
      });
    }
  });

  test(`writes and reads nested Blob fields in Lance 2.${minor}`, async () => {
    const image = blobField();
    const item = arrow.field('item', image.type, true, image.metadata);
    const shapes = [
      { type: arrow.struct([image]), values: [{ image: blob(bytes(1)) }, null, { image: blob(bytes(2, 3, 4)) }],
        expected: [bytes(1), null, bytes(2, 3, 4)], batchExpected: [{ image: bytes(1) }, null, { image: bytes(2, 3, 4) }] },
      ...['list', 'largeList'].map((listKind) => ({ type: ({ kind: listKind, child: item }),
        values: [[blob(bytes(1)), null, blob(bytes(2, 3, 4))], null, []],
        expected: [[bytes(1), null, bytes(2, 3, 4)], null, []] })),
      { type: ({ kind: 'list', child: arrow.field('item', arrow.struct([image]), true) }),
        values: [[{ image: blob(bytes(1)) }, null, { image: blob(bytes(2, 3, 4)) }], null, []],
        expected: [[{ image: bytes(1) }, null, { image: bytes(2, 3, 4) }], null, []] },
    ];
    for (const { type, values, expected, batchExpected = expected } of shapes) {
      await withStorage(async (storage) => {
        const root = arrow.field('group', type, true);
        const input = arrow.tableFromArrays({ group: arrow.vectorFromArray(values, type) }, arrow.schema([root]));
        const dataset = await createLanceDataset(storage, input, { fileVersion: { major: 2, minor } });
        const id = dataset.schema.find((field) =>
          new TextDecoder().decode(field.metadata.get('ARROW:extension:name')) === 'lance.blob.v2').id;
        assert.deepEqual(await collect(dataset.scanBlobColumn(id)), expected);
        const scanned = [];
        for await (const batch of dataset.scanBatches([0], { batchSize: 2 })) scanned.push(...Array.from(batch.getChildAt(0), plain));
        assert.deepEqual(scanned, batchExpected.map(plain));
        const taken = await dataset.take([2n, 0n, 1n], [0]);
        assert.deepEqual(Array.from(taken.getChildAt(0), plain), [batchExpected[2], batchExpected[0], batchExpected[1]].map(plain));
        const appended = await appendLanceDataset(storage, input, { fileVersion: { major: 2, minor } });
        assert.deepEqual(await collect(appended.scanBlobColumn(id)), [...expected, ...expected]);
      });
    }
  });
}

for (const minor of [2, 3]) {
  test(`round-trips interleaved Lists, Structs, and Blobs in Lance 2.${minor}`, async () => {
    await withStorage(async (storage) => {
      const image = blobField();
      const images = ({ kind: 'list', child: arrow.field('item', image.type, true, image.metadata) });
      const group = arrow.struct([arrow.field('name', 'utf8', true), arrow.field('images', images, true)]);
      const type = arrow.list(group, true);
      const values = [
        [{ name: 'a', images: [blob(bytes(1)), null, blob(bytes(2, 3, 4))] }, null,
          { name: 'b', images: null }, { name: 'c', images: [] }],
        null, [], [{ name: null, images: [blob(bytes(5, 6, 7, 8, 9, 10, 11, 12, 13))] }],
      ];
      const expected = [
        [{ name: 'a', images: [bytes(1), null, bytes(2, 3, 4)] }, null,
          { name: 'b', images: null }, { name: 'c', images: [] }],
        null, [], [{ name: null, images: [bytes(5, 6, 7, 8, 9, 10, 11, 12, 13)] }],
      ];
      const root = arrow.field('groups', type, true);
      const input = arrow.tableFromArrays({ groups: arrow.vectorFromArray(values, type) }, arrow.schema([root]));
      const dataset = await createLanceDataset(storage, input, { fileVersion: { major: 2, minor } });
      const rows = [];
      for await (const batch of dataset.scanBatches([0], { batchSize: 2 })) {
        rows.push(...Array.from(batch.getChildAt(0), plain));
      }
      assert.deepEqual(rows, expected.map(plain));
      const selected = await dataset.take([3n, 0n, 1n, 3n], [0]);
      assert.deepEqual(Array.from(selected.getChildAt(0), plain),
        [expected[3], expected[0], expected[1], expected[3]].map(plain));

      const replacement = [[{ name: 'updated', images: [blob(bytes(20, 21, 22)), null] }]];
      const replacementTable = arrow.tableFromArrays({ groups: arrow.vectorFromArray(replacement, type) }, arrow.schema([root]));
      const updated = await updateLanceRows(storage, [{ fragmentId: 0n, rowOffsets: [0], rows: replacementTable }], {
        fileVersion: { major: 2, minor },
      });
      const scan = async (current) => {
        const result = [];
        for await (const batch of current.scanBatches([0], { batchSize: 2 })) {
          result.push(...Array.from(batch.getChildAt(0), plain));
        }
        return result;
      };
      const expectedUpdated = [...expected.slice(1), [{ name: 'updated', images: [bytes(20, 21, 22), null] }]].map(plain);
      assert.deepEqual(await scan(updated), expectedUpdated);
      const compacted = await compactLanceDataset(storage, { targetRowsPerFragment: 2, fileVersion: { major: 2, minor } });
      assert.deepEqual(await scan(compacted), expectedUpdated);
    });
  });
}

for (const minor of [2, 3]) {
  test(`reads Blobs in Struct Lists with nullable ancestors in Lance 2.${minor}`, async () => {
    await withStorage(async (storage) => {
      const image = blobField();
      const images = ({ kind: 'list', child: arrow.field('item', image.type, true, image.metadata) });
      const inner = arrow.struct([arrow.field('images', images, true)]);
      const type = arrow.struct([arrow.field('label', 'utf8', true), arrow.field('inner', inner, true)]);
      const values = [
        { label: 'a', inner: { images: [blob(bytes(1)), null, blob(bytes(2, 3, 4))] } },
        null, { label: 'b', inner: null }, { label: null, inner: { images: null } },
        { label: 'c', inner: { images: [] } },
      ];
      const expected = [
        { label: 'a', inner: { images: [bytes(1), null, bytes(2, 3, 4)] } },
        null, { label: 'b', inner: null }, { label: null, inner: { images: null } },
        { label: 'c', inner: { images: [] } },
      ].map(plain);
      const root = arrow.field('group', type, true);
      const input = arrow.tableFromArrays({ group: arrow.vectorFromArray(values, type) }, arrow.schema([root]));
      const dataset = await createLanceDataset(storage, input, { fileVersion: { major: 2, minor } });
      const rows = [];
      for await (const batch of dataset.scanBatches([0], { batchSize: 2 })) rows.push(...Array.from(batch.getChildAt(0), plain));
      assert.deepEqual(rows, expected);
      const selected = await dataset.take([4n, 0n, 2n, 1n], [0]);
      assert.deepEqual(Array.from(selected.getChildAt(0), plain), [expected[4], expected[0], expected[2], expected[1]]);
    });
  });
}

for (const minor of [2, 3]) {
  test(`rewrites nested Blobs through nullable Structs and Lists in Lance 2.${minor}`, async () => {
    await withStorage(async (storage) => {
      const image = blobField();
      const cover = arrow.field('cover', image.type, true, image.metadata);
      const profile = arrow.struct([image, cover]);
      const gallery = ({ kind: 'list', child: arrow.field('item', arrow.struct([image]), true) });
      const group = arrow.struct([
        arrow.field('label', 'utf8', true),
        arrow.field('profile', profile, true),
        arrow.field('gallery', gallery, true),
      ]);
      const root = arrow.field('group', group, true);
      const input = (values) => arrow.tableFromArrays({ group: arrow.vectorFromArray(values, group) }, arrow.schema([root]));
      const options = { fileVersion: { major: 2, minor }, blobPackFileSizeThreshold: 7 };
      const first = [
        { label: 'first', profile: { image: blob(bytes(1)), cover: blob(bytes(2, 3, 4)) },
          gallery: [{ image: blob(bytes(5, 6, 7, 8, 9, 10, 11, 12)) }, null, { image: null }] },
        null,
        { label: 'third', profile: null, gallery: null },
        { label: 'fourth', profile: { image: null, cover: null }, gallery: [] },
      ];
      const appended = [{ label: 'fifth', profile: { image: blob(bytes(13, 14, 15)), cover: null }, gallery: [] }];
      const replacement = [{ label: 'updated', profile: null, gallery: [{ image: blob(bytes(16, 17, 18)) }] }];
      await createLanceDataset(storage, input(first), options);
      await appendLanceDataset(storage, input(appended), options);
      const updated = await updateLanceRows(storage, [
        { fragmentId: 0n, rowOffsets: [0], rows: input(replacement) },
      ], options);
      const expected = [
        null,
        { label: 'third', profile: null, gallery: null },
        { label: 'fourth', profile: { image: null, cover: null }, gallery: [] },
        { label: 'fifth', profile: { image: bytes(13, 14, 15), cover: null }, gallery: [] },
        { label: 'updated', profile: null, gallery: [{ image: bytes(16, 17, 18) }] },
      ].map(plain);
      const scan = async (dataset) => {
        const rows = [];
        for await (const batch of dataset.scanBatches([0], { batchSize: 2 })) {
          rows.push(...Array.from(batch.getChildAt(0), plain));
        }
        return rows;
      };
      assert.deepEqual(await scan(updated), expected);
      const compacted = await compactLanceDataset(storage, { ...options, targetRowsPerFragment: 2 });
      assert.deepEqual(await scan(compacted), expected);
      const selected = await compacted.take([4n, 2n, 0n, 3n], [0]);
      assert.deepEqual(Array.from(selected.getChildAt(0), plain), [4, 2, 0, 3].map((i) => expected[i]));
    });
  });
}

for (const minor of [2, 3]) {
  test(`rejects unsupported Blob paths through Maps in Lance 2.${minor}`, async () => {
    const image = blobField();
    const blobItem = arrow.field('item', image.type, true, image.metadata);
    const mapType = (value) => ({ kind: 'map', child: arrow.field('entries', arrow.struct([
      arrow.field('key', 'utf8', false), value,
    ]), false), keysSorted: false });
    const direct = mapType(arrow.field('value', image.type, true, image.metadata));
    const lists = mapType(arrow.field('value', ({ kind: 'list', child: blobItem }), true));
    const cases = [
      {
        type: direct, values: [new Map([['a', blob(bytes(1))], ['b', null]]), null, new Map(), new Map([['c', blob(bytes(2, 3, 4))]])],
        expected: [{ a: bytes(1), b: null }, null, {}, { c: bytes(2, 3, 4) }],
      },
      {
        type: lists, values: [new Map([['a', [blob(bytes(1)), null]], ['b', []]]), null, new Map(), new Map([['c', null]])],
        expected: [{ a: [bytes(1), null], b: [] }, null, {}, { c: null }],
      },
      {
        type: arrow.list(direct, true),
        values: [[new Map([['a', blob(bytes(1))], ['b', null]]), null, new Map()], null, [], [new Map([['c', blob(bytes(2, 3, 4))]])]],
        expected: [[{ a: bytes(1), b: null }, null, {}], null, [], [{ c: bytes(2, 3, 4) }]],
      },
    ];
    for (const { type, values } of cases) {
      await withStorage(async (storage) => {
        const root = arrow.field('value', type, true);
        const input = arrow.tableFromArrays({ value: arrow.vectorFromArray(values, type) }, arrow.schema([root]));
        await assert.rejects(() => createLanceDataset(storage, input, { fileVersion: { major: 2, minor } }),
          { lanceCode: 'UNSUPPORTED_FEATURE' });
      });
    }
  });
}

test('rejects nulls in required ancestors and nested Blobs', async () => {
  const image = blobField();
  const requiredImage = arrow.field('image', image.type, false, image.metadata);
  const shapes = [
    { field: arrow.field('group', arrow.struct([image]), false), values: [null] },
    { field: arrow.field('group', ({ kind: 'list', child: arrow.field('item', image.type, true, image.metadata) }), false), values: [null] },
    { field: arrow.field('group', arrow.struct([requiredImage]), true), values: [{ image: null }] },
    { field: arrow.field('group', ({ kind: 'list', child: arrow.field('item', arrow.struct([image]), false) }), true), values: [[null]] },
  ];
  for (const { field, values } of shapes) {
    await withStorage(async (storage) => {
      // Model a foreign batch whose values violate its declared nullability.
      const type = field.type.kind === 'struct'
        ? arrow.struct(field.type.fields.map(child => ({ ...child, nullable: true })))
        : { ...field.type, child: { ...field.type.child, nullable: true } };
      const input = arrow.tableFromArrays({ group: arrow.vectorFromArray(values, type) });
      input.schema.fields[0] = field;
      await assert.rejects(() => createLanceDataset(storage, input), { lanceCode: 'INVALID_ARGUMENT' });
    });
  }
});
