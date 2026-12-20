import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Int32, tableFromArrays, vectorFromArray } from 'apache-arrow';
import { createLanceDataset, LanceQueryEngine } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

test('resolves outer table names in correlated self-queries', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-self-correlation-'));
  try {
    const dataset = await createLanceDataset(new NodeLanceStorage(directory), tableFromArrays({
      id: vectorFromArray([1, 2, 3, 4], new Int32()),
      parent_id: vectorFromArray([null, 1, 1, 2], new Int32()),
      score: vectorFromArray([10, 20, null, 40], new Int32()),
    }));
    const engine = new LanceQueryEngine({ batchSize: 2 }).registerTable('nodes', dataset);
    const ids = async (condition) => Array.from(await engine.query(
      `SELECT id FROM nodes WHERE ${condition} ORDER BY id`,
    ), (row) => row.id);
    const cases = [
      ['EXISTS (SELECT 1 FROM nodes child WHERE child.parent_id = nodes.id)', [1, 2]],
      ['EXISTS (SELECT 1 FROM nodes child WHERE nodes.id = child.parent_id)', [1, 2]],
      ['NOT EXISTS (SELECT 1 FROM nodes child WHERE child.parent_id = nodes.id)', [3, 4]],
      ['EXISTS (SELECT 1 FROM nodes child WHERE child.parent_id = nodes.id AND nodes.score > 15)', [2]],
      ['EXISTS (SELECT 1 FROM nodes child WHERE child.parent_id = nodes.id AND nodes.id IN (1, 2))', [1, 2]],
      ['EXISTS (SELECT 1 FROM nodes child WHERE nodes.score > nodes.id)', [1, 2, 4]],
      ['EXISTS (SELECT 1 FROM nodes child WHERE nodes.score IS NULL)', [3]],
    ];
    for (const [condition, expected] of cases) assert.deepEqual(await ids(condition), expected, condition);
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});
