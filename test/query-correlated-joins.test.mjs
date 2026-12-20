import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Int32, Utf8, tableFromArrays, vectorFromArray } from 'apache-arrow';
import { createLanceDataset, LanceQueryEngine } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

const integers = (values) => vectorFromArray(values, new Int32());
const strings = (values) => vectorFromArray(values, new Utf8());

test('evaluates correlated and uncorrelated joins inside EXISTS', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-correlated-joins-'));
  try {
    const create = (name, columns) => createLanceDataset(new NodeLanceStorage(join(directory, name)), tableFromArrays(columns));
    const docs = await create('docs', { id: integers([1, 2, 3, 4]) });
    const events = await create('events', { doc_id: integers([1, 1, 2, 3, 4]), tag_id: integers([10, 20, 20, 30, 40]) });
    const tags = await create('tags', { id: integers([10, 20, 30]), label: strings(['red', 'blue', 'red']) });
    const engine = new LanceQueryEngine({ batchSize: 2 })
      .registerTable('docs', docs).registerTable('events', events).registerTable('tags', tags);
    const cases = [
      ["EXISTS (SELECT 1 FROM events e JOIN tags t ON e.tag_id = t.id WHERE e.doc_id = d.id AND t.label = 'red')", [1, 3]],
      ["NOT EXISTS (SELECT 1 FROM events e JOIN tags t ON e.tag_id = t.id WHERE e.doc_id = d.id AND t.label = 'red')", [2, 4]],
      ["EXISTS (SELECT 1 FROM events e JOIN tags t ON e.tag_id = t.id WHERE t.label = 'blue')", [1, 2, 3, 4]],
      ['EXISTS (SELECT 1 FROM events e JOIN tags t ON e.tag_id = t.id WHERE d.id = e.doc_id AND t.id > 10)', [1, 2, 3]],
    ];
    for (const [condition, expected] of cases) {
      const result = await engine.query(`SELECT d.id FROM docs d WHERE ${condition} ORDER BY d.id`);
      assert.deepEqual(Array.from(result, (row) => row.id), expected, condition);
    }
  } finally { await rm(directory, { recursive: true, force: true }); }
});
