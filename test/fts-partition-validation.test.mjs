import assert from 'node:assert/strict';
import { test } from 'node:test';
import { LanceFileReader } from '../dist/file/reader.js';
import { writePrimitiveLanceFile } from '../dist/file/primitive-writer.js';
import { writeLanceFile } from '../dist/file/writer.js';
import { asRandomAccessFile } from '../dist/io/random-access-file.js';
import { writeLanceRoaringDeletionVector } from '../dist/table/deletion-vector.js';
import { readLanceFtsIndex } from '../dist/table/fts-index-search.js';
import { buildLanceFtsIndexSegment } from '../dist/table/fts-index-writer.js';
import { encodeLanceFtsPostingList } from '../dist/table/fts-postings.js';
import { parseLanceIndexSection } from '../dist/table/index-section.js';
import { encodeProtoBytes } from '../dist/protobuf/writer.js';

const encoder = new TextEncoder();
const field = (id, name, logicalType, parentId = -1, kind = 'leaf', nullable = false) =>
  ({ id, name, logicalType, parentId, kind, nullable, metadata: new Map() });
const schemaMetadata = (values) => new Map(Object.entries(values).map(([key, value]) =>
  [key, value instanceof Uint8Array ? value : encoder.encode(value)]));

function writeFile(fields, columns, metadata = {}) {
  return writePrimitiveLanceFile({
    schema: { fields, metadata: schemaMetadata(metadata) },
    columns: columns.map(([fieldId, values]) => ({ fieldId, values })),
    version: { major: 2, minor: 2 },
  });
}

function fixture() {
  const segment = buildLanceFtsIndexSegment({
    uuid: new Uint8Array(16), name: 'text', datasetVersion: 1n, field: { id: 0 },
    fragmentBitmap: writeLanceRoaringDeletionVector([0n]),
    tokenizer: { baseTokenizer: 'simple', stem: false, removeStopWords: false }, withPosition: true,
    documents: [{ rowId: 0n, text: 'red apple red' }, { rowId: 1n, text: 'red pear' }],
  });
  const metadata = parseLanceIndexSection(encodeProtoBytes(1, segment.metadata)).indices[0];
  const files = new Map(segment.files.map(({ path, contents }) => [path, contents]));
  let opened = 0, closed = 0;
  const storage = { async open(path) {
    const contents = files.get(path.split('/').at(-1));
    assert.ok(contents, path);
    opened += 1;
    return { ...asRandomAccessFile(contents), async close() { closed += 1; } };
  } };
  const read = async (index = metadata, terms = ['red']) => {
    try {
      return await readLanceFtsIndex(storage, { basePaths: [] }, index, terms, { includePositions: true });
    } finally {
      assert.equal(closed, opened);
    }
  };
  return { files, metadata, read };
}

function tokens(names, ids, fields = [field(0, '_token', 'string'), field(1, '_token_id', 'uint32')]) {
  return writeFile(fields, [[0, names], [1, ids]]);
}

function docs(ids, counts, total = '5') {
  return writeFile([field(0, '_rowid', 'uint64'), field(1, '_num_tokens', 'uint32')],
    [[0, ids], [1, counts]], { total_tokens: total });
}

function invert({ metadata = {}, scores = [1, 1, 1], lengths = [1, 1, 2], entries, blocks, positions, offsets } = {}) {
  const postingEntries = entries ?? [
    [{ documentId: 0, frequency: 1, positions: [1] }],
    [{ documentId: 1, frequency: 1, positions: [1] }],
    [{ documentId: 0, frequency: 2, positions: [0, 2] }, { documentId: 1, frequency: 1, positions: [0] }],
  ];
  const encoded = postingEntries.map((list) => encodeLanceFtsPostingList(list, 2, 128, true));
  const fields = [field(0, '_posting', 'list', -1, 'repeated'), field(1, 'item', 'large_binary', 0, 'leaf', true),
    field(2, '_max_score', 'float'), field(3, '_length', 'uint32'), field(4, '_compressed_position', 'large_binary'),
    field(5, '_position_block_offset', 'list', -1, 'repeated'), field(6, 'item', 'uint32', 5, 'leaf', true)];
  return writeFile(fields, [
    [0, blocks ?? encoded.map((list) => [...list.blocks])], [2, scores], [3, lengths],
    [4, positions ?? encoded.map((list) => list.positions)],
    [5, offsets ?? encoded.map((list) => [...list.positionBlockOffsets])],
  ], { format_version: '2', posting_tail_codec: 'varint_delta_v1', posting_block_size: '128',
    positions_layout: 'shared_stream_v2', positions_codec: 'varint_doc_delta_v2', ...metadata });
}

test('validates modern FTS token dictionaries and document tables', async () => {
  const { files, read } = fixture();
  const tokenPath = 'part_0_tokens.lance', docsPath = 'part_0_docs.lance';
  assert.deepEqual([...((await read()).postingsByToken.get('red'))], [[0n, 2], [1n, 1]]);
  const originalTokens = files.get(tokenPath);
  for (const replacement of [
    tokens(['apple', 'apple', 'red'], [0, 1, 2]),
    tokens(['apple', 'pear', 'red'], [0, 0, 2]),
    tokens(['apple', 'pear', 'red'], [0, 1, 3]),
  ]) {
    files.set(tokenPath, replacement);
    await assert.rejects(read, { lanceCode: 'CORRUPT_FILE', message: /duplicate tokens or IDs/u });
  }
  files.set(tokenPath, tokens(['apple', 'pear', 'red'], [0, 1, 2],
    [field(0, '_token', 'string'), field(1, '_wrong', 'uint32')]));
  await assert.rejects(read, { lanceCode: 'CORRUPT_FILE', message: /_token_id.*schema/u });
  files.set(tokenPath, originalTokens);

  for (const [replacement, message] of [
    [docs([0n, 0n], [3, 2]), /row IDs are not unique/u],
    [docs([0n, 1n], [3, 2], '4'), /total_tokens/u],
    [docs([0n, 1n], [3, 2], '05'), /total_tokens/u],
    [docs([0n, 1n], [3, 2], Uint8Array.of(0xff)), /not valid UTF-8/u],
  ]) {
    files.set(docsPath, replacement);
    await assert.rejects(read, { lanceCode: 'CORRUPT_FILE', message });
  }
  files.set(docsPath, docs([0n, 1n], [3, 2]));
  assert.equal((await read()).documentLengths.size, 2);
});

test('validates modern FTS posting metadata and contents', async () => {
  const { files, read } = fixture();
  const path = 'part_0_invert.lance';
  files.set(path, invert());
  const data = await read();
  assert.deepEqual([...data.positionsByToken.get('red')], [[0n, [0, 2]], [1n, [0]]]);

  for (const [metadata, code, message] of [
    [{ format_version: '3' }, 'CORRUPT_FILE', /schema metadata/u],
    [{ posting_tail_codec: 'future' }, 'CORRUPT_FILE', /schema metadata/u],
    [{ posting_block_size: '256' }, 'CORRUPT_FILE', /schema metadata/u],
    [{ positions_layout: 'future' }, 'UNSUPPORTED_FEATURE', /layout or codec/u],
    [{ positions_codec: 'future' }, 'UNSUPPORTED_FEATURE', /layout or codec/u],
  ]) {
    files.set(path, invert({ metadata }));
    await assert.rejects(read, { lanceCode: code, message });
  }
  for (const [score, message] of [[-1, /maximum scores/u], [NaN, /maximum scores/u]]) {
    files.set(path, invert({ scores: [1, score, 1] }));
    await assert.rejects(read, { lanceCode: 'CORRUPT_FILE', message });
  }
  files.set(path, invert({ lengths: [1, 1, 1], entries: [
    [{ documentId: 0, frequency: 1, positions: [1] }],
    [{ documentId: 1, frequency: 1, positions: [1] }],
    [{ documentId: 2, frequency: 1, positions: [0] }],
  ] }));
  await assert.rejects(read, { lanceCode: 'CORRUPT_FILE', message: /missing document ordinal/u });
  files.set(path, invert({ positions: [new Uint8Array(), new Uint8Array(), new Uint8Array()] }));
  await assert.rejects(read, { lanceCode: 'CORRUPT_FILE' });
  files.set(path, invert({ offsets: [[0], [0], [1]] }));
  await assert.rejects(read, { lanceCode: 'CORRUPT_FILE' });
});

test('rejects missing posting blocks and invalid position offsets', async () => {
  const { files, read } = fixture();
  const path = 'part_0_invert.lance';
  const block = encodeLanceFtsPostingList([{ documentId: 0, frequency: 1, positions: [1] }], 2, 128, true).blocks[0];
  files.set(path, invert({ blocks: [[], [block], [block]] }));
  await assert.rejects(read, { lanceCode: 'CORRUPT_FILE', message: /non-binary block/u });
  files.set(path, invert({ offsets: [[0], [0], [null]] }));
  await assert.rejects(read, { lanceCode: 'CORRUPT_FILE', message: /invalid uint32 value/u });
  files.set(path, invert());
  assert.deepEqual([...(await read()).positionsByToken.get('red')], [[0n, [0, 2]], [1n, [0]]]);
});

test('validates modern FTS partition lists and index metadata', async () => {
  const { files, metadata, read } = fixture();
  const path = 'metadata.lance';
  const original = (await LanceFileReader.open(files.get(path))).schema.metadata;
  const replace = (key, value) => {
    const updated = new Map(original);
    if (value === undefined) updated.delete(key);
    else updated.set(key, value instanceof Uint8Array ? value : encoder.encode(value));
    return writeLanceFile({ schema: { fields: [], metadata: updated }, columns: [], numRows: 1n });
  };
  for (const [key, value, code, message] of [
    ['partitions', undefined, 'CORRUPT_FILE', /missing partitions/u],
    ['partitions', '{', 'CORRUPT_FILE', /not valid JSON/u],
    ['partitions', '{}', 'CORRUPT_FILE', /non-negative safe integers/u],
    ['partitions', '[0,-1]', 'CORRUPT_FILE', /non-negative safe integers/u],
    ['partitions', '[0,4294967296]', 'CORRUPT_FILE', /non-negative safe integers/u],
    ['partitions', '[0,0]', 'CORRUPT_FILE', /duplicates/u],
    ['partitions', '[1]', 'CORRUPT_FILE', /missing part_1_tokens/u],
    ['posting_block_size', '256', 'CORRUPT_FILE', /incompatible/u],
    ['posting_block_size', '32', 'CORRUPT_FILE', /incompatible/u],
    ['positions_layout', 'future', 'UNSUPPORTED_FEATURE', /layout or codec/u],
    ['positions_codec', 'future', 'UNSUPPORTED_FEATURE', /layout or codec/u],
    ['format_version', '3', 'CORRUPT_FILE', /version does not match/u],
  ]) {
    files.set(path, replace(key, value));
    await assert.rejects(read, { lanceCode: code, message });
  }
  files.set(path, replace('partitions', '[]'));
  assert.equal((await read()).documentLengths.size, 0);
  files.set(path, replace('partitions', '[0]'));
  assert.equal((await read(metadata, [])).documentLengths.size, 2);
  await assert.rejects(() => read({ ...metadata, details: undefined }), {
    lanceCode: 'INVALID_ARGUMENT', message: /not a Lance inverted index/u,
  });
  await assert.rejects(() => read({ ...metadata, indexVersion: 3 }), {
    lanceCode: 'CORRUPT_FILE', message: /version does not match/u,
  });
  await assert.rejects(() => read({ ...metadata, files: metadata.files.filter((file) => file.path !== path) }), {
    lanceCode: 'CORRUPT_FILE', message: /missing metadata.lance/u,
  });
});
