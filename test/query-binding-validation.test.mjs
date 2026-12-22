import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Field, Int32, List, Utf8, tableFromArrays, vectorFromArray } from 'apache-arrow';
import { createLanceDataset, LanceQueryEngine } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

test('validates SQL references, grouping, and join key types', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-query-binding-'));
  try {
    const dataset = await createLanceDataset(new NodeLanceStorage(directory), tableFromArrays({
      id: vectorFromArray([1, 2], new Int32()),
      name: vectorFromArray(['a', 'b'], new Utf8()),
      items: vectorFromArray([[1, 2], [3]], new List(new Field('item', new Int32(), true))),
    }));
    const engine = new LanceQueryEngine().registerTable('docs', dataset).registerTable('events', dataset);
    const cases = [
      ['SELECT id @ 1 FROM docs', 'INVALID_ARGUMENT', /unsupported character/],
      ['SELECT missing.id FROM docs', 'INVALID_ARGUMENT', /unknown table qualifier/],
      ['SELECT d.id FROM docs d JOIN events d ON d.id = d.id', 'INVALID_ARGUMENT', /ambiguous table qualifier/],
      ['SELECT id FROM docs d JOIN events e ON d.id = e.id', 'INVALID_ARGUMENT', /ambiguous field/],
      ['SELECT name, COUNT(*) FROM docs GROUP BY id', 'INVALID_ARGUMENT', /non-grouped field/],
      ['SELECT id, COUNT(*) FROM docs GROUP BY id ORDER BY name', 'INVALID_ARGUMENT', /ORDER BY references non-grouped field/],
      ['SELECT COUNT(*) FROM docs GROUP BY items', 'UNSUPPORTED_FEATURE', /GROUP BY requires/],
      ['SELECT id FROM docs ORDER BY items', 'UNSUPPORTED_FEATURE', /ORDER BY requires/],
      ['SELECT id, COUNT(*) FROM docs GROUP BY id ORDER BY items', 'UNSUPPORTED_FEATURE', /ORDER BY requires/],
      ['SELECT MIN(items) FROM docs', 'UNSUPPORTED_FEATURE', /MIN requires/],
      ['SELECT d.id FROM docs d JOIN events e ON d.items = e.items', 'UNSUPPORTED_FEATURE', /scalar key fields/],
      ['SELECT d.id FROM docs d JOIN events e ON d.id = d.id', 'INVALID_ARGUMENT', /both tables/],
      ['SELECT d.id FROM docs d JOIN events e ON d.id = e.name', 'INVALID_ARGUMENT', /matching types/],
      ['SELECT d.id FROM docs d WHERE EXISTS (SELECT 1 FROM events e WHERE e.id = d.name)', 'INVALID_ARGUMENT', /matching types/],
      ['SELECT d.id FROM docs d JOIN missing e ON d.id = e.id', 'INVALID_ARGUMENT', /unregistered table/],
      ['SELECT id FROM docs WHERE id < (SELECT items FROM events)', 'UNSUPPORTED_FEATURE', /scalar subqueries require/],
      ['SELECT id FROM docs WHERE id IN (SELECT items FROM events)', 'UNSUPPORTED_FEATURE', /IN subqueries require/],
    ];
    for (const [sql, lanceCode, message] of cases) {
      await assert.rejects(() => engine.query(sql), { lanceCode, message }, sql);
    }
    const aliased = await engine.query('SELECT docs.id FROM docs d JOIN events docs ON d.id = docs.id');
    assert.deepEqual([...aliased.getChildAt(0)], [1, 2]);
    await assert.rejects(() => engine.query('SELECT id FROM docs', { batchSize: 0 }), { lanceCode: 'INVALID_ARGUMENT' });
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});
