import assert from 'node:assert/strict';
import { readFile, readdir } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { test } from 'node:test';
import * as zlib from 'node:zlib';
import { Int32, Table, Uint16, Uint32, tableToIPC, vectorFromArray } from 'apache-arrow';
import { LanceDataset } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';
import { parseLanceArrowDeletionVector } from '../dist/table/deletion-vector.js';

const directory = fileURLToPath(new URL('./fixtures/upstream-datasets/datasets/v2.2-deletions/', import.meta.url));
const codecs = {
  zstd: (frame, _expected, maxOutputLength) => zlib.zstdDecompressSync(frame, { maxOutputLength }),
};

function sortedValues(vector) {
  return [...vector.values()].sort((left, right) => Number(left - right));
}

async function upstreamDeletion(version) {
  const path = new URL('./fixtures/upstream-datasets/datasets/v2.2-deletions/_deletions/', import.meta.url);
  const name = (await readdir(path)).find((entry) => entry.startsWith(`0-${version}-`));
  assert.ok(name);
  return readFile(new URL(name, path));
}

test('reads upstream Arrow deletion buffers with and without compression', async () => {
  const raw = await upstreamDeletion(1);
  const compressed = await upstreamDeletion(2);
  assert.deepEqual(sortedValues(await parseLanceArrowDeletionVector(raw, 5003n)), [3n, 1001n, 5001n]);
  if (typeof zlib.zstdDecompressSync === 'function') {
    assert.deepEqual(sortedValues(await parseLanceArrowDeletionVector(compressed, 5003n)),
      sortedValues(await parseLanceArrowDeletionVector(compressed, 5003n, codecs)));
  } else {
    await assert.rejects(parseLanceArrowDeletionVector(compressed, 5003n), { lanceCode: 'UNSUPPORTED_FEATURE' });
    return;
  }
  await assert.rejects(parseLanceArrowDeletionVector(compressed, 5003n, codecs, 32), {
    lanceCode: 'UNSUPPORTED_FEATURE',
  });
  await assert.rejects(parseLanceArrowDeletionVector(compressed, 5003n, { zstd: () => new Uint8Array(1) }), {
    lanceCode: 'CORRUPT_FILE',
  });
  const vector = await parseLanceArrowDeletionVector(compressed, 5003n, codecs);
  const expected = [...Array.from({ length: 123 }, (_, index) => index * 41), 3, 1001, 5001]
    .sort((left, right) => left - right).map(BigInt);
  assert.equal(vector.cardinality, 126n);
  assert.deepEqual(sortedValues(vector), expected);
  assert.equal(vector.has(41n), true);
  assert.equal(vector.has(42n), false);
});

test('validates Arrow IPC deletion types, values, and bounds', async () => {
  const encode = (values, type, format) => tableToIPC(new Table({ offset: vectorFromArray(values, type) }), format);
  for (const format of ['file', 'stream']) {
    const unsigned = encode([0, 2147483648, 4294967294], new Uint32(), format);
    assert.deepEqual(sortedValues(await parseLanceArrowDeletionVector(unsigned, 4294967295n)), [
      0n, 2147483648n, 4294967294n,
    ]);
    const signed = encode([0, 2], new Int32(), format);
    assert.deepEqual(sortedValues(await parseLanceArrowDeletionVector(signed, 3n)), [0n, 2n]);
    for (const bytes of [
      encode([-1], new Int32(), format),
      encode([3], new Uint32(), format),
      encode([null], new Uint32(), format),
      encode([1], new Uint16(), format),
    ]) {
      await assert.rejects(parseLanceArrowDeletionVector(bytes, 3n), { lanceCode: 'CORRUPT_FILE' });
    }
  }
  await assert.rejects(parseLanceArrowDeletionVector(new Uint8Array(), 0n, undefined, 0), {
    lanceCode: 'INVALID_ARGUMENT',
  });
});

test('passes Arrow IPC LZ4 frames to the supplied decoder', async () => {
  const bytes = await readFile(new URL('./fixtures/upstream-datasets/datasets/lz4-deletions.arrow', import.meta.url));
  const raw = new Uint8Array(4096);
  const view = new DataView(raw.buffer);
  for (let index = 0; index < 1024; index += 1) view.setUint32(index * 4, index % 32, true);
  let calls = 0;
  const vector = await parseLanceArrowDeletionVector(bytes, 32n, {
    lz4Frame: (frame, expected, limit) => {
      calls += 1;
      assert.equal(Buffer.from(frame.subarray(0, 4)).toString('hex'), '04224d18');
      assert.equal(expected, raw.byteLength);
      assert.equal(limit, raw.byteLength);
      return raw;
    },
  }, raw.byteLength);
  assert.equal(calls, 1);
  assert.deepEqual(sortedValues(vector), Array.from({ length: 32 }, (_, index) => BigInt(index)));
  await assert.rejects(parseLanceArrowDeletionVector(bytes, 32n), { lanceCode: 'UNSUPPORTED_FEATURE' });
  await assert.rejects(parseLanceArrowDeletionVector(bytes, 32n, { lz4Frame: () => new Uint8Array(1) }), {
    lanceCode: 'CORRUPT_FILE',
  });
  const failure = new Error('invalid LZ4 frame');
  await assert.rejects(parseLanceArrowDeletionVector(bytes, 32n, { lz4Frame: async () => { throw failure; } }), (error) => {
    assert.equal(error.lanceCode, 'CORRUPT_FILE');
    assert.equal(error.cause, failure);
    return true;
  });
  await assert.rejects(parseLanceArrowDeletionVector(bytes, 32n, { lz4Frame: () => raw }, raw.byteLength - 1), {
    lanceCode: 'UNSUPPORTED_FEATURE',
  });
});

test('scans an upstream table with a compressed deletion file', {
  skip: typeof zlib.zstdDecompressSync !== 'function',
}, async () => {
  const storage = new NodeLanceStorage(directory);
  const withoutCodec = await LanceDataset.open(storage);
  const readWithoutCodec = async () => {
    let count = 0;
    for await (const batch of withoutCodec.scanBatches([0])) count += batch.numRows;
    return count;
  };
  if (typeof zlib.zstdDecompressSync === 'function') {
    assert.equal(await readWithoutCodec(), Number(await withoutCodec.countRows()));
  } else {
    await assert.rejects(readWithoutCodec, { lanceCode: 'UNSUPPORTED_FEATURE' });
  }

  const dataset = await LanceDataset.open(storage, { compressionCodecs: codecs });
  const ids = [];
  for await (const batch of dataset.scanBatches([0], { batchSize: 512 })) {
    for (const row of batch) ids.push(row.toJSON().id);
  }
  const expected = Array.from({ length: 5003 }, (_, index) => index)
    .filter((id) => id % 41 !== 0 && ![3, 1001, 5001].includes(id));
  assert.deepEqual(ids, expected);
  assert.equal(await dataset.countRows(), BigInt(expected.length));
});
