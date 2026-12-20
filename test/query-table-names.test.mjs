import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Int32, tableFromArrays, vectorFromArray } from 'apache-arrow';
import { createLanceDataset, LanceQueryEngine } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

test('resolves registered table names without regard to case in every query scope', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-table-names-'));
  try {
    const docs = await createLanceDataset(new NodeLanceStorage(join(directory, 'docs')), tableFromArrays({
      id: vectorFromArray([1, 2, 3], new Int32()),
    }));
    const events = await createLanceDataset(new NodeLanceStorage(join(directory, 'events')), tableFromArrays({
      doc_id: vectorFromArray([1, 3], new Int32()),
    }));
    const engine = new LanceQueryEngine().registerTable('DoCs', docs).registerTable('EvEnTs', events);
    const cases = [
      ['SELECT id FROM DOCS ORDER BY id', [1, 2, 3]],
      ['SELECT d.id FROM docs d JOIN EVENTS e ON d.id = e.doc_id ORDER BY d.id', [1, 3]],
      ['SELECT id FROM docs WHERE id IN (SELECT doc_id FROM EVENTS) ORDER BY id', [1, 3]],
      ['SELECT d.id FROM docs d WHERE EXISTS (SELECT 1 FROM EVENTS e WHERE e.doc_id = d.id) ORDER BY d.id', [1, 3]],
      ['SELECT d.id FROM docs d WHERE d.id = (SELECT doc_id FROM EVENTS ORDER BY doc_id DESC LIMIT 1) ORDER BY d.id', [3]],
    ];
    for (const [sql, expected] of cases) {
      const result = await engine.query(sql);
      assert.deepEqual(Array.from(result.getChildAt(0)), expected, sql);
    }
    assert.throws(() => engine.registerTable('docs', docs), { lanceCode: 'INVALID_ARGUMENT' });
    assert.equal(engine.unregisterTable('dOcS'), true);
    assert.equal(engine.unregisterTable('DOCS'), false);
    await assert.rejects(() => engine.query('SELECT id FROM docs'), { lanceCode: 'INVALID_ARGUMENT' });
  } finally { await rm(directory, { recursive: true, force: true }); }
});
