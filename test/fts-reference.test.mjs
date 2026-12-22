import assert from 'node:assert/strict';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { LanceDataset } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';
import { readLanceFtsIndex } from '../dist/table/fts-index-search.js';

test('reads Lance FST dictionaries, packed postings and positions', async () => {
  // Written with PyLance 15 using an inverted index with positions.
  const storage = new NodeLanceStorage(fileURLToPath(new URL('./fixtures/pylance-15-fts/', import.meta.url)));
  const dataset = await LanceDataset.open(storage);
  const index = await readLanceFtsIndex(storage, dataset.manifest, dataset.indices[0],
    ['red', 'green', 'apple', 'pear', 'missing'], { includePositions: true });
  assert.equal(index.documentLengths.size, 800);
  assert.equal(index.positionsAvailable, true);
  assert.equal(index.postingsByToken.has('missing'), false);
  const expected = [];
  for (let id = 0; id < 800; id += 1) {
    const text = id % 5 === 0 ? 'red apple red' : (id * 19) % 7 < 3 ? 'green red apple' : 'green pear';
    const words = text.split(' ');
    const positions = words.flatMap((word, position) => word === 'red' ? [position] : []);
    if (positions.length > 0) expected.push(id);
    assert.equal(index.documentLengths.get(BigInt(id)), words.length);
    assert.equal(index.postingsByToken.get('red')?.get(BigInt(id)), positions.length || undefined);
    assert.deepEqual(index.positionsByToken.get('red')?.get(BigInt(id)), positions.length ? positions : undefined);
  }
  const matches = await dataset.searchFts(1, { phrase: { terms: 'red apple' } }, { fieldIds: [0], k: 800 });
  assert.deepEqual([...matches.getChild('id')].map(Number).sort((a, b) => a - b), expected);
});
