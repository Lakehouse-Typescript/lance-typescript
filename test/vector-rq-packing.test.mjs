import assert from 'node:assert/strict';
import { test } from 'node:test';
import { unpackLanceRqSignBlock } from '../dist/table/vector-index-search.js';

test('unpacks FastScan sign blocks and transposed tails', () => {
  const order = [0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15];
  for (const count of [1, 7, 31, 32]) {
    const rows = Array.from({ length: count }, (_, row) =>
      [row * 7 & 255, (row * 19 + 35) & 255]);
    const bytes = new Uint8Array(count * 2);
    for (let column = 0; column < 2; column += 1) {
      if (count < 32) {
        for (let row = 0; row < count; row += 1) bytes[column * count + row] = rows[row][column];
      } else {
        for (let index = 0; index < 16; index += 1) {
          const low = rows[order[index]][column];
          const high = rows[order[index] + 16][column];
          bytes[column * 32 + index] = (low & 15) | ((high & 15) << 4);
          bytes[column * 32 + index + 16] = (low >>> 4) | (high & 0xf0);
        }
      }
    }
    assert.deepEqual(unpackLanceRqSignBlock(bytes, count, 2), rows);
  }
  assert.throws(() => unpackLanceRqSignBlock(new Uint8Array(1), 2, 1), { lanceCode: 'CORRUPT_FILE' });
});
