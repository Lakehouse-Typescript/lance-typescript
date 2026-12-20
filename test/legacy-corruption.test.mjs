import assert from 'node:assert/strict';
import { readFile, readdir } from 'node:fs/promises';
import { test } from 'node:test';
import { LanceV1FileReader, openLanceV1File } from '../dist/file/v1-reader.js';
import { asRandomAccessFile } from '../dist/io/random-access-file.js';
import { readProtoFields } from '../dist/protobuf/wire.js';
import { concatBytes, encodeProtoBytes, encodeProtoUint } from '../dist/protobuf/writer.js';

const directory = new URL('./fixtures/upstream-datasets/datasets/v0.2-legacy/data/', import.meta.url);

async function fixture() {
  return Uint8Array.from(await readFile(new URL((await readdir(directory))[0], directory)));
}

function locations(data) {
  const view = new DataView(data.buffer, data.byteOffset, data.byteLength);
  const metadata = Number(view.getBigUint64(data.length - 16, true));
  const metadataLength = view.getUint32(metadata, true);
  const fields = readProtoFields(data.subarray(metadata + 4, metadata + 4 + metadataLength));
  const table = Number(fields.find((field) => field.number === 3).integer);
  return { view, metadata, fields, table };
}

function rebuildMetadata(data, fields, prefix = data.subarray(0, locations(data).metadata)) {
  const metadata = concatBytes(fields);
  const length = new Uint8Array(4);
  new DataView(length.buffer).setUint32(0, metadata.length, true);
  const footer = data.slice(-16);
  new DataView(footer.buffer, footer.byteOffset, footer.byteLength).setBigUint64(0, BigInt(prefix.length), true);
  return concatBytes([prefix, length, metadata, footer]);
}

async function collect(iterable) {
  const result = [];
  for await (const value of iterable) result.push(value);
  return result;
}

test('rejects damaged legacy footer and page-table ranges', async () => {
  const original = await fixture();
  for (const [damage, message] of [
    [(data, { view }) => view.setBigUint64(data.length - 16, BigInt(data.length), true), /metadata offset/],
    [(_data, { view, metadata }) => view.setUint32(metadata, 0xffff_ffff, true), /metadata extends/],
    [(_data, { view, table }) => view.setBigInt64(table, -1n, true), /negative page range/],
  ]) {
    const data = original.slice();
    damage(data, locations(data));
    await assert.rejects(() => openLanceV1File(data), { lanceCode: 'CORRUPT_FILE', message });
  }
});

test('rejects damaged legacy scalar, List, and dictionary pages', async () => {
  const original = await fixture();
  const batchCount = (await openLanceV1File(original)).numBatches;
  const damagePage = (fieldId, action) => {
    const data = original.slice();
    const { view, table } = locations(data);
    const entry = table + fieldId * batchCount * 16;
    const position = Number(view.getBigInt64(entry, true));
    action(view, position, entry);
    return data;
  };
  const cases = [
    [damagePage(0, (view, _position, entry) => view.setBigInt64(entry + 8, 3n, true)),
      (reader) => collect(reader.streamPrimitiveColumn(0)), /page length/],
    [damagePage(2, (view, position) => view.setBigInt64(position, -1n, true)),
      (reader) => collect(reader.streamPrimitiveColumn(2)), /offsets are invalid/],
    [damagePage(4, (view, position) => view.setInt32(position, -1, true)),
      (reader) => reader.readListPageRanges(4, 0), /List offsets are invalid/],
    [damagePage(14, (view, position) => view.setInt32(position, 999, true)),
      (reader) => collect(reader.streamPrimitiveColumn(14)), /dictionary index is out of range/],
  ];
  for (const [data, read, message] of cases) {
    const reader = await openLanceV1File(data);
    await assert.rejects(() => read(reader), { lanceCode: 'CORRUPT_FILE', message });
  }
});

test('opens legacy files with an external schema and validates the mapping', async () => {
  const data = await fixture();
  const embedded = await openLanceV1File(data);
  const { view, metadata, fields } = locations(data);
  const updated = concatBytes(fields.map((field) => field.number === 1 ? encodeProtoUint(1, 0n) : field.encoded));
  view.setUint32(metadata, updated.length, true);
  data.set(updated, metadata + 4);
  const file = asRandomAccessFile(data);
  const schemaFields = embedded.schemaFields;
  const fileFieldIds = schemaFields.map((field) => field.id);
  await assert.rejects(() => LanceV1FileReader.openFromFile(file), { lanceCode: 'UNSUPPORTED_FEATURE' });
  for (const ids of [[], [0, 0], [-1], [0x8000_0000]]) {
    await assert.rejects(() => LanceV1FileReader.openFromFile(file, { schemaFields, fileFieldIds: ids }),
      { lanceCode: 'CORRUPT_FILE' });
  }
  const reader = await LanceV1FileReader.openFromFile(file, {
    resolveExternalSchema: async () => ({ schemaFields, fileFieldIds }),
  });
  assert.deepEqual(await collect(reader.streamPrimitiveColumn(14)), ['red', 'blue', 'red', 'red', 'green', 'blue']);
});

test('validates legacy metadata variants and embedded file descriptors', async () => {
  const data = await fixture();
  const { metadata, fields } = locations(data);
  const without = (...numbers) => fields.filter((field) => !numbers.includes(field.number)).map((field) => field.encoded);
  const cases = [
    [without(3), /no page table position/],
    [[...without(3), encodeProtoUint(3, 0n), encodeProtoUint(3, 0n)], /position is repeated/],
    [[...without(2), Uint8Array.of(0x15, 0, 0, 0, 0)], /invalid protobuf wire type/],
    [[...without(2), encodeProtoUint(2, 1n)], /batch offsets are invalid/],
    [[...without(2), encodeProtoUint(2, 0n), encodeProtoUint(2, 4n), encodeProtoUint(2, 3n)], /batch offsets are invalid/],
    [[...without(1), encodeProtoUint(1, BigInt(metadata - 2))], /schema manifest extends into file metadata/],
  ];
  for (const [encoded, message] of cases) {
    await assert.rejects(() => openLanceV1File(rebuildMetadata(data, encoded)), { lanceCode: 'CORRUPT_FILE', message });
  }
  const manifestPosition = Number(fields.find((field) => field.number === 1).integer);
  const manifestLength = locations(data).view.getUint32(manifestPosition, true);
  const schema = data.subarray(manifestPosition + 4, manifestPosition + 4 + manifestLength);
  for (const rows of [6n, 5n]) {
    const descriptor = concatBytes([encodeProtoBytes(1, schema), encodeProtoUint(2, rows)]);
    const length = new Uint8Array(4);
    new DataView(length.buffer).setUint32(0, descriptor.length, true);
    const prefix = concatBytes([data.subarray(0, metadata), length, descriptor]);
    const file = rebuildMetadata(data, [...without(1), encodeProtoUint(1, BigInt(metadata))], prefix);
    if (rows === 6n) {
      const reader = await openLanceV1File(file);
      assert.equal(reader.numRows, rows);
      assert.deepEqual(await collect(reader.streamPrimitiveColumn(0)), [1, 2, 3, 4, 5, 6]);
    } else {
      await assert.rejects(() => openLanceV1File(file), { lanceCode: 'CORRUPT_FILE', message: /row count/ });
    }
  }
});

test('validates legacy field encodings and invalid UTF-8', async () => {
  const data = await fixture();
  const original = await openLanceV1File(data);
  const ids = original.schemaFields.map((field) => field.id);
  for (const [legacyEncoding, code, message] of [
    [4, 'UNSUPPORTED_FEATURE', /run-length/], [5, 'UNSUPPORTED_FEATURE', /not supported/],
    [2, 'CORRUPT_FILE', /does not match/],
  ]) {
    const fields = original.schemaFields.map((field) => field.id === 0 ? { ...field, legacyEncoding } : field);
    const reader = await LanceV1FileReader.open(asRandomAccessFile(data), fields, ids);
    await assert.rejects(() => collect(reader.streamPrimitiveColumn(0)), { lanceCode: code, message });
  }
  const damaged = data.slice();
  const { view, table } = locations(damaged);
  const namePage = Number(view.getBigInt64(table + 2 * original.numBatches * 16, true));
  const firstString = Number(view.getBigInt64(namePage, true));
  damaged[firstString] = 255;
  const reader = await openLanceV1File(damaged);
  await assert.rejects(() => collect(reader.streamPrimitiveColumn(2)),
    { lanceCode: 'CORRUPT_FILE', message: /invalid UTF-8/ });
});

test('reads nested fixed-size lists and fixed-width dictionaries with an external schema', async () => {
  const data = await fixture();
  const original = await openLanceV1File(data);
  const ids = original.schemaFields.map((field) => field.id);
  const fixedValues = await collect(original.streamFixedSizeListColumn(13));
  const nestedFields = original.schemaFields.map((field) => field.id === 13
    ? { ...field, logicalType: 'fixed_size_list:fixed_size_list:int32:2:1' } : field);
  const nested = await LanceV1FileReader.open(asRandomAccessFile(data), nestedFields, ids);
  assert.deepEqual(await collect(nested.streamFixedSizeListColumn(13)), fixedValues.map((value) => [value]));

  const { view, fields, table } = locations(data);
  const offset = view.getBigInt64(table, true);
  assert.ok(offset + 12n <= BigInt(table));
  for (let index = 0; index < 3; index += 1) view.setInt32(Number(offset) + index * 4, (index + 1) * 101, true);
  const withoutEmbeddedSchema = rebuildMetadata(data, fields.map((field) =>
    field.number === 1 ? encodeProtoUint(1, 0n) : field.encoded));
  const dictionaryFields = original.schemaFields.map((field) => field.id === 14 ? {
    ...field, logicalType: 'dict:int32:int32:false', legacyDictionary: { offset, length: 3n },
  } : field);
  const dictionary = await LanceV1FileReader.open(asRandomAccessFile(withoutEmbeddedSchema), dictionaryFields, ids);
  assert.deepEqual(await collect(dictionary.streamPrimitiveColumn(14)), [101, 202, 101, 101, 303, 202]);
});

test('validates legacy field paths and list selection before reading pages', async () => {
  const data = await fixture();
  const original = await openLanceV1File(data);
  const ids = original.schemaFields.map((field) => field.id);
  const open = (changes = new Map(), fileIds = ids) => LanceV1FileReader.open(asRandomAccessFile(data),
    original.schemaFields.map((field) => ({ ...field, ...changes.get(field.id) })), fileIds);
  const changed = (id, changes) => open(new Map([[id, changes]]));
  for (const [reader, read, code, message] of [
    [await open(), (r) => collect(r.streamPrimitiveColumn(99)), 'INVALID_ARGUMENT', /no primitive leaf/],
    [await open(), (r) => collect(r.streamPrimitiveColumn(13)), 'INVALID_ARGUMENT', /FixedSizeList, not a primitive/],
    [await changed(7, { parentId: 99 }), (r) => collect(r.streamPrimitiveColumn(7)), 'CORRUPT_FILE', /missing parent/],
    [await changed(6, { kind: 'leaf' }), (r) => collect(r.streamPrimitiveColumn(7)), 'UNSUPPORTED_FEATURE', /List or Struct ancestors/],
    [await open(), (r) => collect(r.streamPrimitiveColumn(5)), 'UNSUPPORTED_FEATURE', /repeated-field scan/],
    [await open(new Map(), ids.filter((id) => id !== 5)), (r) => collect(r.streamPrimitiveColumn(5, { allowRepeatedAncestors: true })),
      'CORRUPT_FILE', /does not contain field/],
    [await open(), (r) => collect(r.streamFixedSizeListColumn(0)), 'INVALID_ARGUMENT', /not a FixedSizeList/],
    [await open(), (r) => collect(r.streamFixedSizeListColumn(99)), 'INVALID_ARGUMENT', /no FixedSizeList leaf/],
    [await changed(13, { parentId: 99 }), (r) => collect(r.streamFixedSizeListColumn(13)), 'CORRUPT_FILE', /missing parent/],
    [await changed(13, { parentId: 4 }), (r) => collect(r.streamFixedSizeListColumn(13)), 'UNSUPPORTED_FEATURE', /repeated-field scan/],
    [await open(new Map([[13, { parentId: 6 }], [6, { kind: 'leaf' }]])), (r) => collect(r.streamFixedSizeListColumn(13)),
      'UNSUPPORTED_FEATURE', /List or Struct ancestors/],
    [await open(new Map(), ids.filter((id) => id !== 13)), (r) => collect(r.streamFixedSizeListColumn(13)),
      'CORRUPT_FILE', /does not contain field/],
    [await changed(13, { logicalType: 'fixed_size_list:int32:0' }), (r) => collect(r.streamFixedSizeListColumn(13)),
      'CORRUPT_FILE', /dimension is invalid/],
    [await changed(13, { logicalType: 'fixed_size_list:string:2' }), (r) => collect(r.streamFixedSizeListColumn(13)),
      'UNSUPPORTED_FEATURE', /fixed stride/],
    [await changed(13, { logicalType: 'fixed_size_list:fixed_size_list:int32:9007199254740991:2' }),
      (r) => collect(r.streamFixedSizeListColumn(13)), 'UNSUPPORTED_FEATURE', /dimensions exceed/],
    [await open(), (r) => r.readListPageRanges(0, 0), 'UNSUPPORTED_FEATURE', /require List or LargeList/],
    [await changed(4, { legacyEncoding: 4 }), (r) => r.readListPageRanges(4, 0), 'UNSUPPORTED_FEATURE', /run-length/],
    [await changed(4, { legacyEncoding: 2 }), (r) => r.readListPageRanges(4, 0), 'CORRUPT_FILE', /not plain encoded/],
    [await open(new Map(), ids.filter((id) => id !== 4)), (r) => r.readListPageRanges(4, 0), 'CORRUPT_FILE', /does not contain List/],
    [await open(), (r) => r.readListPageRanges(4, 99), 'CORRUPT_FILE', /no starting offset/],
    [await open(), (r) => r.readListPageRanges(4, 0, 1n), 'CORRUPT_FILE', /do not match their record batch/],
  ]) await assert.rejects(() => read(reader), { lanceCode: code, message });

  const repeated = await changed(13, { parentId: 4 });
  assert.deepEqual(await collect(repeated.streamFixedSizeListColumn(13, { allowRepeatedAncestors: true })),
    await collect(original.streamFixedSizeListColumn(13)));
  const reader = await open();
  assert.throws(() => reader.fieldValueCount(99), { lanceCode: 'CORRUPT_FILE' });
  assert.throws(() => reader.listPageRowCount(0, 0), { lanceCode: 'UNSUPPORTED_FEATURE' });
  assert.throws(() => reader.listPageRowCount(4, 99), { lanceCode: 'CORRUPT_FILE' });
  await assert.rejects(() => LanceV1FileReader.open(asRandomAccessFile(new Uint8Array(3)), [], []),
    { lanceCode: 'CORRUPT_FILE' });
  await assert.rejects(() => openLanceV1File(data, { schemaFields: original.schemaFields }),
    { lanceCode: 'INVALID_ARGUMENT' });
  await assert.rejects(() => openLanceV1File(data, { resolveExternalSchema: 1 }),
    { lanceCode: 'INVALID_ARGUMENT' });
  await assert.rejects(() => openLanceV1File(data, {
    schemaFields: original.schemaFields, fileFieldIds: ids, resolveExternalSchema: async () => undefined,
  }), { lanceCode: 'INVALID_ARGUMENT' });
});

test('validates legacy versions and fixed-size list dimensions', async () => {
  const data = await fixture();
  const original = await openLanceV1File(data);
  const ids = original.schemaFields.map((field) => field.id);
  const changed = (id, changes, fileIds = ids) => LanceV1FileReader.open(asRandomAccessFile(data),
    original.schemaFields.map((field) => field.id === id ? { ...field, ...changes } : field), fileIds);

  for (const [offset, value, code] of [[-1, 0, 'CORRUPT_FILE'], [-8, 1, 'UNSUPPORTED_VERSION'], [-6, 4, 'UNSUPPORTED_VERSION']]) {
    const damaged = data.slice();
    const view = new DataView(damaged.buffer, damaged.byteOffset, damaged.byteLength);
    if (offset === -1) view.setUint8(damaged.length + offset, value);
    else view.setUint16(damaged.length + offset, value, true);
    await assert.rejects(() => LanceV1FileReader.open(asRandomAccessFile(damaged), original.schemaFields, ids), { lanceCode: code });
  }
  assert.equal(await LanceV1FileReader.openFromFile(asRandomAccessFile(new Uint8Array(8))), undefined);
  for (const [logicalType, code, message] of [
    ['fixed_size_list:int32:0', 'CORRUPT_FILE', /dimension/u],
    ['fixed_size_list:int32:9007199254740992', 'CORRUPT_FILE', /dimension/u],
    ['fixed_size_list:string:2', 'UNSUPPORTED_FEATURE', /fixed stride/u],
    ['fixed_size_list:null:2', 'UNSUPPORTED_FEATURE', /fixed stride/u],
    ['fixed_size_list:fixed_size_list:int32:100000000:100000000', 'UNSUPPORTED_FEATURE', /runtime limit/u],
  ]) {
    const reader = await changed(13, { logicalType });
    await assert.rejects(() => collect(reader.streamFixedSizeListColumn(13)), { lanceCode: code, message });
  }
  for (const [changes, fileIds, code, message] of [
    [{ parentId: 99 }, ids, 'CORRUPT_FILE', /missing parent/u],
    [{ parentId: 0 }, ids, 'UNSUPPORTED_FEATURE', /List or Struct ancestors/u],
    [{}, ids.filter((id) => id !== 13), 'CORRUPT_FILE', /does not contain field/u],
  ]) {
    const reader = await changed(13, changes, fileIds);
    await assert.rejects(() => collect(reader.streamFixedSizeListColumn(13)), { lanceCode: code, message });
  }
  const unknown = await changed(0, { logicalType: 'unknown', legacyEncoding: undefined });
  await assert.rejects(() => collect(unknown.streamPrimitiveColumn(0)), {
    lanceCode: 'UNSUPPORTED_FEATURE', message: /field type unknown/u,
  });
});

test('rejects legacy page ranges that overlap their tables', async () => {
  const original = await fixture();
  const base = await openLanceV1File(original);
  const damage = (fieldId, update) => {
    const data = original.slice();
    const { view, table } = locations(data);
    const entry = table + fieldId * base.numBatches * 16;
    const position = Number(view.getBigInt64(entry, true));
    update(view, entry, position, table);
    return data;
  };
  for (const [data, read, message] of [
    [damage(0, (view, entry, _position, table) => view.setBigInt64(entry, BigInt(table - 1), true)),
      (reader) => collect(reader.streamPrimitiveColumn(0)), /fixed-width values extend/u],
    [damage(2, (view, entry, _position, table) => view.setBigInt64(entry, BigInt(table - 1), true)),
      (reader) => collect(reader.streamPrimitiveColumn(2)), /offsets extend/u],
    [damage(2, (view, _entry, position) => view.setBigInt64(position + 16, BigInt(position + 1), true)),
      (reader) => collect(reader.streamPrimitiveColumn(2)), /values overlap their offset table/u],
    [damage(4, (view, entry) => view.setBigInt64(entry + 8, 0n, true)),
      (reader) => reader.readListPageRanges(4, 0), /no starting offset/u],
  ]) {
    const reader = await openLanceV1File(data);
    await assert.rejects(() => read(reader), { lanceCode: 'CORRUPT_FILE', message });
  }
  const ids = base.schemaFields.map((field) => field.id);
  for (const [encoding, code, message] of [[4, 'UNSUPPORTED_FEATURE', /run-length/u], [2, 'CORRUPT_FILE', /not plain/u]]) {
    const fields = base.schemaFields.map((field) => field.id === 4 ? { ...field, legacyEncoding: encoding } : field);
    const reader = await LanceV1FileReader.open(asRandomAccessFile(original), fields, ids);
    await assert.rejects(() => reader.readListPageRanges(4, 0), { lanceCode: code, message });
  }
});
