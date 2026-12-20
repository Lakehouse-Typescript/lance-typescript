import assert from 'node:assert/strict';
import { test } from 'node:test';
import { writePrimitiveLanceFile } from '../dist/file/primitive-writer.js';
import { asRandomAccessFile } from '../dist/io/random-access-file.js';
import { writeLanceRoaringDeletionVector } from '../dist/table/deletion-vector.js';
import { readLanceFtsIndex, readLanceFtsV1Index } from '../dist/table/fts-index-search.js';

const encoder = new TextEncoder();
const field = (id, name, logicalType, parentId = -1, kind = 'leaf', nullable = false) =>
  ({ id, name, logicalType, parentId, kind, nullable, metadata: new Map() });

function makeIndex(withPosition, duplicate = false) {
  const files = new Map();
  function write(path, fields, columns, metadata = {}) {
    files.set(path, writePrimitiveLanceFile({
      schema: { fields, metadata: new Map(Object.entries(metadata).map(([key, value]) => [key, encoder.encode(value)])) },
      columns: columns.map(([fieldId, values]) => ({ fieldId, values })),
      version: { major: 2, minor: 2 },
    }));
  }
  write('metadata.lance', [field(0, 'deleted_fragments', 'binary')], [[0, [new Uint8Array()]]], {
    partitions: '[0,1]', format_version: '1', token_set_format: 'arrow', posting_tail_codec: 'fixed32_v1',
    params: JSON.stringify({ base_tokenizer: 'simple', stem: false, remove_stop_words: false, with_position: withPosition }),
  });
  const partitions = [
    {
      docs: [0n, 1n], counts: [3, 1], tokens: ['apple', 'red'],
      rows: [0n, 1n, 0n], frequencies: [1, 1, 2], positions: [[1], [0], [0, 2]], offsets: '[0,2]',
    },
    {
      docs: [duplicate ? 0n : (1n << 32n) | 3n, 4n << 32n], counts: [2, 1], tokens: ['red', 'tree'],
      rows: [duplicate ? 0n : (1n << 32n) | 3n, 4n << 32n, duplicate ? 0n : (1n << 32n) | 3n],
      frequencies: [1, 1, 1], positions: [[0], [0], [1]], offsets: '[0,2]',
    },
  ];
  for (const [index, part] of partitions.entries()) {
    const prefix = `part_${index}`;
    write(`${prefix}_tokens.lance`, [field(0, '_token', 'string'), field(1, '_token_id', 'uint32')],
      [[0, part.tokens], [1, [0, 1]]]);
    write(`${prefix}_docs.lance`, [field(0, '_rowid', 'uint64'), field(1, '_num_tokens', 'uint32')],
      [[0, part.docs], [1, part.counts]], { total_tokens: String(part.counts.reduce((a, b) => a + b, 0)) });
    write(`${prefix}_invert.lance`, [
      field(0, '_rowid', 'uint64'), field(1, '_frequency', 'float'),
      ...(withPosition ? [field(2, '_position', 'list', -1, 'repeated'), field(3, 'item', 'int32', 2)] : []),
    ], [[0, part.rows], [1, part.frequencies], ...(withPosition ? [[2, part.positions]] : [])],
    { offsets: part.offsets });
  }
  const metadata = {
    uuid: new Uint8Array(16), fields: [0], name: 'text', datasetVersion: 1n,
    fragmentBitmap: writeLanceRoaringDeletionVector([0n, 2n]),
    details: { typeUrl: 'type.googleapis.com/lance.index.pb.InvertedIndexDetails', value: new Uint8Array() },
    indexVersion: 0, indexFeatureFlags: 0n, localFragmentAliases: new Map([[1, 2]]),
    files: [...files].map(([path, contents]) => ({ path, sizeBytes: BigInt(contents.length), fileMetadataSizeBytes: 0n })),
    coveringFields: [], metadata: new Map(),
  };
  const storage = {
    async open(path) {
      const name = path.split('/').at(-1);
      const contents = files.get(name);
      assert.ok(contents, path);
      return asRandomAccessFile(contents);
    },
  };
  return { storage, manifest: { basePaths: [] }, metadata, write, files };
}

for (const withPosition of [false, true]) {
  test(`reads V1 FTS partitions with positions ${withPosition}`, async () => {
    const { storage, manifest, metadata } = makeIndex(withPosition);
    const data = await readLanceFtsIndex(storage, manifest, metadata, ['red apple', 'missing'], { includePositions: true });
    const remapped = (2n << 32n) | 3n;
    assert.deepEqual([...data.documentLengths], [[0n, 3], [1n, 1], [remapped, 2]]);
    assert.deepEqual([...data.postingsByToken.get('red')], [[0n, 2], [remapped, 1]]);
    assert.deepEqual([...data.postingsByToken.get('apple')], [[0n, 1], [1n, 1]]);
    assert.equal(data.positionsAvailable, withPosition);
    if (withPosition) assert.deepEqual([...data.positionsByToken.get('red')], [[0n, [0, 2]], [remapped, [0]]]);
    else assert.equal(data.positionsByToken.size, 0);
    const empty = await readLanceFtsV1Index(storage, manifest, metadata, []);
    assert.equal(empty.documentLengths.size, 3);
    assert.equal(empty.postingsByToken.size, 0);
  });
}

test('rejects duplicate document addresses across V1 partitions', async () => {
  const { storage, manifest, metadata } = makeIndex(true, true);
  await assert.rejects(readLanceFtsIndex(storage, manifest, metadata, ['red'], { includePositions: true }), {
    lanceCode: 'CORRUPT_FILE',
  });
});

test('validates V1 FTS index format and tokenizer metadata', async () => {
  const { storage, manifest, metadata, write } = makeIndex(true);
  const read = (index = metadata) => readLanceFtsV1Index(storage, manifest, index, ['red']);
  await assert.rejects(() => read({ ...metadata, details: undefined }), { lanceCode: 'INVALID_ARGUMENT' });
  for (const patch of [{ indexVersion: 1 }, { indexFeatureFlags: 1n }]) {
    await assert.rejects(() => read({ ...metadata, ...patch }), { lanceCode: 'UNSUPPORTED_FEATURE' });
  }
  const format = { partitions: '[0,1]', format_version: '1', token_set_format: 'arrow',
    posting_tail_codec: 'fixed32_v1', params: '{"base_tokenizer":"simple","with_position":true}' };
  const fields = [field(0, 'deleted_fragments', 'binary')];
  for (const [values, metadataFields, lanceCode, message] of [
    [[new Uint8Array(), new Uint8Array()], format, 'CORRUPT_FILE', /one row/u],
    [[new Uint8Array()], { ...format, token_set_format: 'future' }, 'UNSUPPORTED_FEATURE', /V1 posting layout/u],
    [[new Uint8Array()], { ...format, params: '{"with_position":"yes"}' }, 'CORRUPT_FILE', /with_position/u],
  ]) {
    write('metadata.lance', fields, [[0, values]], metadataFields);
    await assert.rejects(read, { lanceCode, message });
  }
});

test('validates V1 posting offsets, row IDs, frequencies, and positions', async () => {
  const { storage, manifest, metadata, write, files } = makeIndex(true);
  const path = 'part_0_invert.lance';
  const original = files.get(path);
  const fields = [field(0, '_rowid', 'uint64'), field(1, '_frequency', 'float'),
    field(2, '_position', 'list', -1, 'repeated'), field(3, 'item', 'int32', 2)];
  const replace = ({ rows = [0n, 1n, 0n], frequencies = [1, 1, 2],
    positions = [[1], [0], [0, 2]], offsets = '[0,2]' } = {}) => {
    write(path, fields, [[0, rows], [1, frequencies], [2, positions]], { offsets });
  };
  const read = (term = 'red') => readLanceFtsIndex(storage, manifest, metadata, [term], { includePositions: true });
  assert.equal((await read()).postingsByToken.get('red').get(0n), 2);
  for (const [offsets, message] of [
    ['{', /not valid JSON/u], ['{}', /do not match/u], ['[0]', /do not match/u],
    ['[0,-1]', /non-negative safe integers/u], ['[1,2]', /first posting offset/u],
    ['[0,4]', /out of order/u], ['[2,1]', /out of order/u],
  ]) {
    replace({ offsets });
    await assert.rejects(read, { lanceCode: 'CORRUPT_FILE', message });
  }
  for (const [change, term, message] of [
    [{ rows: [0n, 1n, 99n] }, 'red', /missing document/u],
    [{ rows: [0n, 0n, 0n] }, 'apple', /duplicate row IDs/u],
    [{ frequencies: [1, 1, 0] }, 'red', /frequency/u],
    [{ frequencies: [1, 1, 1.5] }, 'red', /frequency/u],
    [{ positions: [[1], [0], [2, 0]] }, 'red', /frequency or order/u],
    [{ positions: [[1], [0], [0]] }, 'red', /frequency or order/u],
    [{ positions: [[1], [0], [-1, 2]] }, 'red', /invalid position/u],
    [{ positions: [[1], [0], []] }, 'red', /invalid position|empty posting|row count/u],
  ]) {
    replace(change);
    await assert.rejects(() => read(term), { lanceCode: 'CORRUPT_FILE', message });
  }
  files.set(path, original);
  assert.deepEqual([...(await read()).positionsByToken.get('red')], [[0n, [0, 2]], [(2n << 32n) | 3n, [0]]]);
});

test('rejects orphaned V1 postings and aliased document addresses', async () => {
  const { storage, manifest, metadata, write } = makeIndex(true);
  const read = () => readLanceFtsIndex(storage, manifest, metadata, ['red'], { includePositions: true });
  const tokenFields = [field(0, '_token', 'string'), field(1, '_token_id', 'uint32')];
  const invertFields = [field(0, '_rowid', 'uint64'), field(1, '_frequency', 'float'),
    field(2, '_position', 'list', -1, 'repeated'), field(3, 'item', 'int32', 2)];
  write('part_0_tokens.lance', tokenFields, [[0, []], [1, []]]);
  write('part_0_invert.lance', invertFields, [[0, [0n]], [1, [1]], [2, [[0]]]], { offsets: '[]' });
  await assert.rejects(read, { lanceCode: 'CORRUPT_FILE', message: /no token dictionary entries/u });

  write('part_0_tokens.lance', tokenFields, [[0, ['apple', 'red']], [1, [0, 1]]]);
  write('part_0_invert.lance', invertFields, [[0, [0n, 1n, 0n]], [1, [1, 1, 2]],
    [2, [[1], [0], [0, 2]]]], { offsets: '[0,2]' });
  write('part_1_docs.lance', [field(0, '_rowid', 'uint64'), field(1, '_num_tokens', 'uint32')],
    [[0, [1n << 32n, 4n << 32n]], [1, [2, 1]]], { total_tokens: '3' });
  await assert.rejects(() => readLanceFtsIndex(storage, manifest,
    { ...metadata, localFragmentAliases: new Map([[1, 0]]) }, []),
  { lanceCode: 'CORRUPT_FILE', message: /aliases map multiple FTS rows/u });
});
