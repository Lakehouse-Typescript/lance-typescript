import assert from 'node:assert/strict';
import { test } from 'node:test';
import {
  decodeLanceFtsPositionBlocks, decodeLanceFtsPostingList, encodeLanceFtsPostingList,
} from '../dist/table/fts-postings.js';

for (const [version, size] of [[2, 128], [3, 128], [3, 256]]) {
  test(`round-trips FTS ${version} blocks of ${size} postings`, () => {
    for (const count of [1, size - 1, size, size + 1, size * 2 + 17]) {
      let documentId = 0;
      const entries = Array.from({ length: count }, (_, index) => {
        documentId += index % 31 === 0 ? 65537 : index % 7 + 1;
        const frequency = index % 23 + 1;
        return { documentId, frequency, positions: Array.from({ length: frequency }, (_, position) => position * 17 + index % 9) };
      });
      const encoded = encodeLanceFtsPostingList(entries, version, size, true);
      const decoded = decodeLanceFtsPostingList(encoded.blocks, count, version, size);
      assert.deepEqual(decoded, entries.map(({ documentId, frequency }) => ({ documentId, frequency })));
      assert.deepEqual(decodeLanceFtsPositionBlocks(encoded.positions, encoded.positionBlockOffsets,
        decoded.map((entry) => entry.frequency), size), entries.map((entry) => entry.positions));
    }
  });
}

test('encodes sparse frequency exceptions and wide document deltas', () => {
  const entries = Array.from({ length: 256 }, (_, index) => ({
    documentId: index === 0 ? 0 : 0x8000_0000 + index,
    frequency: index === 42 ? 0xffff_ffff : index === 99 ? 65536 : 1,
  }));
  const { blocks } = encodeLanceFtsPostingList(entries, 3, 256, false);
  assert.deepEqual(decodeLanceFtsPostingList(blocks, entries.length, 3, 256), entries);
});

test('validates posting blocks, positions, and input ranges', () => {
  const entry = { documentId: 1, frequency: 1, positions: [0] };
  assert.throws(() => encodeLanceFtsPostingList([entry], 2, 256, false), { lanceCode: 'INVALID_ARGUMENT' });
  for (const entries of [[entry, entry], [{ ...entry, documentId: -1 }], [{ ...entry, frequency: 0 }],
    [{ ...entry, positions: [] }], [{ ...entry, positions: [-1] }],
    [{ ...entry, frequency: 2, positions: [2, 1] }]]) {
    assert.throws(() => encodeLanceFtsPostingList(entries, 3, 256, true), { lanceCode: 'CORRUPT_FILE' });
  }
  const encoded = encodeLanceFtsPostingList([entry], 3, 256, true);
  assert.throws(() => decodeLanceFtsPostingList([], 1, 3, 256), { lanceCode: 'CORRUPT_FILE' });
  assert.throws(() => decodeLanceFtsPostingList([Uint8Array.of(0x80)], 1, 3, 256), { lanceCode: 'CORRUPT_FILE' });
  assert.throws(() => decodeLanceFtsPositionBlocks(encoded.positions, [1], [1], 256), { lanceCode: 'CORRUPT_FILE' });
  assert.throws(() => decodeLanceFtsPositionBlocks(Uint8Array.of(0, 0), [0], [1], 256), { lanceCode: 'CORRUPT_FILE' });
});
