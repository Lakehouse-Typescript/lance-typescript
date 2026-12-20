import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { after, before, test } from 'node:test';
import { Bool, Decimal, Field, Int32, Schema, Table, Utf8, tableFromArrays, vectorFromArray } from 'apache-arrow';
import { createLanceDataset, LanceQueryEngine } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

let directory;
let engine;

before(async () => {
  directory = await mkdtemp(join(tmpdir(), 'lance-sql-'));
  const docs = await createLanceDataset(new NodeLanceStorage(join(directory, 'docs')), tableFromArrays({
    id: vectorFromArray([1, 2, 3, 4, 5], new Int32()),
    grp: vectorFromArray(['a', 'b', 'a', 'b', null], new Utf8()),
    score: vectorFromArray([10, 20, null, 40, 5], new Int32()),
    active: vectorFromArray([true, false, true, null, false], new Bool()),
  }));
  const events = await createLanceDataset(new NodeLanceStorage(join(directory, 'events')), tableFromArrays({
    doc_id: vectorFromArray([1, 1, 2, 4, 6], new Int32()),
    score: vectorFromArray([12, 10, 20, null, 1], new Int32()),
  }));
  engine = new LanceQueryEngine({ batchSize: 2 }).registerTable('docs', docs).registerTable('events', events);
});

after(async () => {
  if (directory !== undefined) await rm(directory, { recursive: true, force: true });
});

async function rows(sql, options) {
  const result = await engine.query(sql, options);
  return Array.from(result, (row) => row.toJSON());
}

test('filters, orders, and paginates with SQL null semantics', async () => {
  const cases = [
    ['SELECT id FROM docs WHERE score >= 20 ORDER BY id DESC', [4, 2]],
    ['SELECT id FROM docs WHERE score IS NULL', [3]],
    ['SELECT id FROM docs WHERE score IS NOT NULL ORDER BY id LIMIT 2 OFFSET 1', [2, 4]],
    ['SELECT id FROM docs WHERE score IN (10, 40, NULL) ORDER BY id', [1, 4]],
    ['SELECT id FROM docs WHERE score NOT IN (10, NULL) ORDER BY id', []],
    ['SELECT id FROM docs WHERE NOT (score < 20 OR active IS NULL) ORDER BY id', [2]],
    ['SELECT id FROM docs WHERE (active = TRUE AND score > 5) OR grp IS NULL ORDER BY id', [1, 5]],
    ['SELECT id FROM docs ORDER BY score ASC NULLS FIRST, id LIMIT 3', [3, 5, 1]],
    ['SELECT id FROM docs ORDER BY score DESC NULLS LAST OFFSET 2 LIMIT 2', [1, 5]],
    ['SELECT id FROM docs LIMIT 0', []],
  ];
  for (const [sql, expected] of cases) {
    assert.deepEqual((await rows(sql)).map((row) => row.id), expected, sql);
  }
});

test('projects arithmetic and aggregates grouped rows', async () => {
  assert.deepEqual(await rows('SELECT id * 2 + 1 AS value, -id AS negative FROM docs ORDER BY id LIMIT 2'), [
    { value: 3n, negative: -1n }, { value: 5n, negative: -2n },
  ]);
  assert.deepEqual(await rows(`SELECT grp, COUNT(*) AS n, COUNT(score) AS present,
    SUM(score) AS total, AVG(score) AS mean, MIN(score) AS lo, MAX(score) AS hi
    FROM docs GROUP BY grp ORDER BY grp NULLS LAST`), [
    { grp: 'a', n: 2n, present: 1n, total: 10n, mean: 10, lo: 10, hi: 10 },
    { grp: 'b', n: 2n, present: 2n, total: 60n, mean: 30, lo: 20, hi: 40 },
    { grp: null, n: 1n, present: 1n, total: 5n, mean: 5, lo: 5, hi: 5 },
  ]);
  assert.deepEqual(await rows(`SELECT grp, COUNT(DISTINCT score) AS n FROM docs
    GROUP BY grp HAVING (COUNT(*) > 1 AND SUM(score) >= 10) OR grp IS NULL
    ORDER BY grp DESC NULLS LAST`), [
    { grp: 'b', n: 2n }, { grp: 'a', n: 1n }, { grp: null, n: 1n },
  ]);
  assert.deepEqual(await rows('SELECT COUNT(*) AS n, SUM(score) AS total FROM docs WHERE id > 99'), [
    { n: 0n, total: null },
  ]);
  assert.deepEqual(await rows('SELECT 1 AS present FROM docs HAVING COUNT(*) > 0'), [{ present: 1n }]);
  assert.deepEqual(await rows('SELECT 1 AS present FROM docs HAVING NOT (COUNT(*) > 0)'), []);
});

test('joins and resolves scalar and correlated subqueries', async () => {
  assert.deepEqual(await rows(`SELECT d.id AS id, e.score AS event_score FROM docs AS d
    INNER JOIN events AS e ON d.id = e.doc_id ORDER BY d.id, e.score`), [
    { id: 1, event_score: 10 }, { id: 1, event_score: 12 },
    { id: 2, event_score: 20 }, { id: 4, event_score: null },
  ]);
  assert.deepEqual(await rows(`SELECT d.id AS id, e.score AS event_score FROM docs d
    LEFT JOIN events e ON e.doc_id = d.id WHERE e.score IS NULL ORDER BY d.id`), [
    { id: 3, event_score: null }, { id: 4, event_score: null }, { id: 5, event_score: null },
  ]);
  const cases = [
    ['SELECT id FROM docs WHERE id IN (SELECT doc_id FROM events WHERE score >= 12) ORDER BY id', [1, 2]],
    ['SELECT id FROM docs WHERE id NOT IN (SELECT doc_id FROM events WHERE score >= 12) ORDER BY id', [3, 4, 5]],
    ['SELECT d.id FROM docs d WHERE EXISTS (SELECT 1 FROM events e WHERE e.doc_id = d.id) ORDER BY d.id', [1, 2, 4]],
    ['SELECT d.id FROM docs d WHERE NOT EXISTS (SELECT 1 FROM events e WHERE d.id = e.doc_id) ORDER BY d.id', [3, 5]],
    ['SELECT d.id FROM docs d WHERE d.score = (SELECT e.score FROM events e WHERE e.doc_id = d.id ORDER BY e.score DESC LIMIT 1) ORDER BY d.id', [2]],
  ];
  for (const [sql, expected] of cases) assert.deepEqual((await rows(sql)).map((row) => row.id), expected, sql);
});

test('preserves aggregate HAVING clauses in correlated existence checks', async () => {
  const cases = [
    ['COUNT(*) > 1', [1]],
    ['1 < COUNT(*)', [1]],
    ['(COUNT(*) + 1) > 2', [1]],
    ['NOT (COUNT(*) = 0 OR SUM(score) < 15)', [1, 2]],
    ['COUNT(score) = 0 AND -SUM(score) IS NULL', [3, 4, 5]],
  ];
  for (const [having, expected] of cases) {
    const sql = `SELECT d.id FROM docs d WHERE EXISTS
      (SELECT 1 FROM events e WHERE e.doc_id = d.id HAVING ${having}) ORDER BY d.id`;
    assert.deepEqual((await rows(sql)).map((row) => row.id), expected, having);
  }
});

test('marks expressions from the right side of a left join nullable', async () => {
  const required = (values) => new Table(new Schema([new Field('id', new Int32(), false)]), {
    id: vectorFromArray(values, new Int32()),
  });
  const left = await createLanceDataset(new NodeLanceStorage(join(directory, 'required-left')), required([1, 2]));
  const right = await createLanceDataset(new NodeLanceStorage(join(directory, 'required-right')), required([1]));
  const query = new LanceQueryEngine().registerTable('l', left).registerTable('r', right);
  const result = await query.query(`SELECT -r.id AS negative, r.id + 1 AS incremented,
    l.id + r.id AS combined, l.id + 1 AS left_only, 7 AS constant
    FROM l LEFT JOIN r ON l.id = r.id ORDER BY l.id`);
  assert.deepEqual(result.schema.fields.map((field) => [field.name, field.nullable]), [
    ['negative', true], ['incremented', true], ['combined', true], ['left_only', false], ['constant', false],
  ]);
  assert.deepEqual(Array.from(result, (row) => row.toJSON()), [
    { negative: -1n, incremented: 2n, combined: 2n, left_only: 2n, constant: 7n },
    { negative: null, incremented: null, combined: null, left_only: 3n, constant: 7n },
  ]);
});

test('binds correlated comparisons and outer predicates with SQL nulls', async () => {
  const cases = [
    ['e.score > d.score', [1, 5]],
    ['d.score < e.score', [1, 5]],
    ['d.score > e.score', [1, 2, 4, 5]],
    ['e.score >= d.score AND d.active = TRUE', [1]],
    ['e.doc_id = d.id AND d.score > d.id', [1, 2, 4]],
    ['NOT (e.score < d.score OR d.active = FALSE)', [1]],
    ['e.doc_id > e.score OR d.score IS NULL', [1, 2, 3, 4, 5]],
    ['d.id IN (SELECT doc_id FROM events WHERE score >= 12) AND e.doc_id = d.id', [1, 2]],
  ];
  for (const [condition, expected] of cases) {
    const sql = `SELECT d.id FROM docs d WHERE EXISTS (SELECT 1 FROM events e WHERE ${condition}) ORDER BY d.id`;
    assert.deepEqual((await rows(sql)).map((row) => row.id), expected, condition);
  }
  await assert.rejects(() => rows(`SELECT d.id FROM docs d WHERE EXISTS
    (SELECT 1 FROM events e WHERE e.score = d.grp)`), { lanceCode: 'INVALID_ARGUMENT' });
});

test('groups joined rows with filters, nulls, and pagination', async () => {
  assert.deepEqual(await rows(`SELECT d.grp AS grp, COUNT(*) AS n, COUNT(e.score) AS scored,
    SUM(e.score) AS total, COUNT(DISTINCT e.score) AS unique_scores
    FROM docs d INNER JOIN events e ON e.doc_id = d.id
    GROUP BY d.grp ORDER BY d.grp`), [
    { grp: 'a', n: 2n, scored: 2n, total: 22n, unique_scores: 2n },
    { grp: 'b', n: 2n, scored: 1n, total: 20n, unique_scores: 1n },
  ]);
  assert.deepEqual(await rows(`SELECT d.grp AS grp, COUNT(*) AS n, SUM(e.score) AS total
    FROM docs d LEFT JOIN events e ON d.id = e.doc_id
    WHERE e.score >= 12 OR e.score IS NULL GROUP BY d.grp
    HAVING COUNT(*) >= 2 ORDER BY d.grp NULLS LAST LIMIT 2`), [
    { grp: 'a', n: 2n, total: 12n }, { grp: 'b', n: 2n, total: 20n },
  ]);
  assert.deepEqual(await rows(`SELECT COUNT(*) AS n, SUM(e.score) AS total
    FROM docs d LEFT JOIN events e ON d.id = e.doc_id WHERE d.id > 99`), [{ n: 0n, total: null }]);
  assert.deepEqual(await rows(`SELECT d.grp AS grp, COUNT(*) AS n FROM docs d
    LEFT JOIN events e ON d.id = e.doc_id GROUP BY d.grp ORDER BY d.grp LIMIT 0`), []);
  assert.deepEqual(await rows(`SELECT d.grp AS grp, COUNT(*) AS n FROM docs d
    LEFT JOIN events e ON d.id = e.doc_id
    WHERE EXISTS (SELECT 1 FROM events e2 WHERE e2.doc_id = d.id)
    GROUP BY d.grp ORDER BY d.grp`), [{ grp: 'a', n: 2n }, { grp: 'b', n: 2n }]);
});

test('projects and orders joined rows with aliases and empty results', async () => {
  const selected = await engine.query(`SELECT d.id AS doc, e.score AS event_score
    FROM docs d LEFT JOIN events e ON e.doc_id = d.id
    ORDER BY e.score ASC NULLS FIRST, d.id DESC`);
  assert.deepEqual(Array.from(selected, (row) => row.toJSON()), [
    { doc: 5, event_score: null }, { doc: 4, event_score: null },
    { doc: 3, event_score: null }, { doc: 1, event_score: 10 },
    { doc: 1, event_score: 12 }, { doc: 2, event_score: 20 },
  ]);
  const qualified = await engine.query(`SELECT d.* FROM docs d INNER JOIN events e
    ON d.id = e.doc_id WHERE e.score >= 12 ORDER BY d.id`);
  assert.deepEqual(qualified.schema.fields.map((field) => field.name), ['id', 'grp', 'score', 'active']);
  assert.deepEqual(Array.from(qualified.getChild('id')), [1, 2]);
  const other = await engine.query(`SELECT e.* FROM docs d LEFT JOIN events e
    ON d.id = e.doc_id WHERE d.id = 3`);
  assert.deepEqual(other.schema.fields.map((field) => field.name), ['doc_id', 'score']);
  assert.deepEqual(Array.from(other.getChild('doc_id')), [null]);
  const empty = await engine.query(`SELECT d.id AS doc, e.score AS event_score
    FROM docs d LEFT JOIN events e ON d.id = e.doc_id LIMIT 0`);
  assert.equal(empty.numRows, 0);
  assert.deepEqual(empty.schema.fields.map((field) => field.name), ['doc', 'event_score']);

  assert.deepEqual(await rows(`SELECT d.id AS doc, e.score AS event_score FROM docs d
    LEFT JOIN events e ON d.id = e.doc_id
    WHERE EXISTS (SELECT 1 FROM events x WHERE x.doc_id = d.id AND x.score > 10)
    ORDER BY d.id, e.score DESC`), [
    { doc: 1, event_score: 12 }, { doc: 1, event_score: 10 }, { doc: 2, event_score: 20 },
  ]);
  for (const sql of [
    'SELECT d.id FROM docs d JOIN events e ON d.id = d.score',
    'SELECT d.id FROM docs d JOIN events e ON d.id = e.score AND d.id = e.doc_id',
    'SELECT missing.* FROM docs d JOIN events e ON d.id = e.doc_id',
    'SELECT d.id FROM docs d JOIN events e ON d.grp = e.doc_id',
  ]) await assert.rejects(() => rows(sql), { lanceCode: 'INVALID_ARGUMENT' }, sql);
});

test('rejects invalid queries, registrations, and aborted requests', async () => {
  assert.throws(() => new LanceQueryEngine({ batchSize: 0 }), { lanceCode: 'INVALID_ARGUMENT' });
  assert.throws(() => engine.registerTable(' DOCS', {}), { lanceCode: 'INVALID_ARGUMENT' });
  assert.throws(() => engine.registerTable('DOCS', {}), { lanceCode: 'INVALID_ARGUMENT' });
  assert.equal(engine.unregisterTable('missing'), false);
  for (const sql of [
    'SELECT id FROM missing', 'SELECT missing FROM docs', 'SELECT id FROM docs RIGHT JOIN events ON id = doc_id',
    'SELECT COUNT(DISTINCT *) FROM docs', 'SELECT id FROM docs WHERE score IN ()',
    'SELECT id FROM docs WHERE score =', 'SELECT id FROM docs LIMIT -1',
    'SELECT id FROM docs; SELECT id FROM docs', 'SELECT id FROM docs /*', "SELECT 'unterminated FROM docs",
    'SELECT unknown(id) FROM docs', 'SELECT id FROM docs ORDER BY id NULLS MIDDLE',
  ]) await assert.rejects(() => rows(sql), { lanceCode: 'INVALID_ARGUMENT' }, sql);
  const controller = new AbortController();
  controller.abort();
  await assert.rejects(() => rows('SELECT id FROM docs', { signal: controller.signal }));
});

test('evaluates grouped arithmetic, unary expressions, and aggregate filters', async () => {
  assert.deepEqual(await rows(`SELECT grp, -(SUM(score) + 1) AS adjusted,
    +SUM(score) AS positive, -AVG(score) AS mean, SUM(id * 2) AS doubled
    FROM docs GROUP BY grp ORDER BY grp NULLS LAST`), [
    { grp: 'a', adjusted: -11n, positive: 10n, mean: -10, doubled: 8n },
    { grp: 'b', adjusted: -61n, positive: 60n, mean: -30, doubled: 12n },
    { grp: null, adjusted: -6n, positive: 5n, mean: -5, doubled: 10n },
  ]);
  assert.deepEqual(await rows(`SELECT grp, -SUM(score) AS total FROM docs GROUP BY grp
    HAVING NOT (-SUM(score) >= -10) ORDER BY grp`), [{ grp: 'b', total: -60n }]);
  assert.deepEqual(await rows(`SELECT -SUM(score) AS total, +AVG(score) AS mean
    FROM docs WHERE id > 99`), [{ total: null, mean: null }]);
  for (const sql of [
    'SELECT -SUM(grp) FROM docs',
    'SELECT -(COUNT(*) + grp) FROM docs GROUP BY grp',
    'SELECT -grp FROM docs GROUP BY grp',
    'SELECT SUM(COUNT(score)) FROM docs',
  ]) await assert.rejects(() => rows(sql), { lanceCode: 'INVALID_ARGUMENT' }, sql);
});

test('filters and sorts exact decimal values', async () => {
  const decimalWords = (value, width) => {
    let bits = BigInt.asUintN(width, value);
    return Uint32Array.from({ length: width / 32 }, () => {
      const word = Number(bits & 0xffff_ffffn);
      bits >>= 32n;
      return word;
    });
  };
  for (const width of [128, 256]) {
    const type = new Decimal(2, 10, width);
    const amounts = [-125n, 0n, 125n, 12345n, null];
    const table = new Table(new Schema([
      new Field('id', new Int32(), false), new Field('amount', type, true),
    ]), {
      id: vectorFromArray([1, 2, 3, 4, 5], new Int32()),
      amount: vectorFromArray(amounts.map((value) => value === null ? null : decimalWords(value, width)), type),
    });
    const dataset = await createLanceDataset(new NodeLanceStorage(join(directory, `decimal-${width}`)), table);
    const decimalEngine = new LanceQueryEngine().registerTable('amounts', dataset);
    const ids = async (sql) => Array.from(await decimalEngine.query(sql), (row) => row.toJSON().id);
    assert.deepEqual(await ids('SELECT id FROM amounts WHERE amount >= 1.25 ORDER BY id'), [3, 4]);
    assert.deepEqual(await ids('SELECT id FROM amounts WHERE amount < -1.2 ORDER BY id'), [1]);
    assert.deepEqual(await ids('SELECT id FROM amounts WHERE amount IN (0, 1.25, 1.2345e2) ORDER BY amount DESC'), [4, 3, 2]);
    assert.deepEqual(await ids('SELECT id FROM amounts ORDER BY amount'), [1, 2, 3, 4, 5]);
    for (const literal of ['0.001', '1e513', '999999999999.00', "'1.25'", 'TRUE']) {
      await assert.rejects(() => ids(`SELECT id FROM amounts WHERE amount = ${literal}`),
        { lanceCode: 'INVALID_ARGUMENT' }, literal);
    }
  }
});

test('evaluates field comparisons with three-valued logic', async () => {
  const cases = [
    ['e.doc_id = d.id AND (e.score > d.score OR e.score IS NULL)', [1, 4]],
    ['e.doc_id = d.id AND NOT (e.score < d.score OR e.score IS NULL)', [1, 2]],
    ['e.doc_id = d.id AND (e.score = d.score OR e.score IS NULL)', [1, 2, 4]],
    ['e.doc_id = d.id AND NOT (e.score = NULL)', []],
    ['e.doc_id = d.id AND (e.score = d.score OR e.score = NULL)', [1, 2]],
    ['e.doc_id = d.id AND NOT (e.score = d.score AND e.score IS NULL)', [1, 2]],
  ];
  for (const [condition, expected] of cases) {
    const sql = `SELECT d.id FROM docs d WHERE EXISTS
      (SELECT 1 FROM events e WHERE ${condition}) ORDER BY d.id`;
    assert.deepEqual((await rows(sql)).map((row) => row.id), expected, condition);
  }
  const exists = 'EXISTS (SELECT 1 FROM events e WHERE e.doc_id = d.id)';
  assert.deepEqual(await rows(`SELECT 1 AS n FROM docs d WHERE ${exists} ORDER BY d.id LIMIT 2 OFFSET 1`),
    [{ n: 1n }, { n: 1n }]);
  const selected = await engine.query(`SELECT d.* FROM docs d WHERE ${exists} ORDER BY d.id LIMIT 2 OFFSET 1`);
  assert.deepEqual(Array.from(selected.getChild('id')), [2, 4]);
  assert.deepEqual((await rows('SELECT "id" FROM docs -- filter\n WHERE grp = \'a\' /* sort */ ORDER BY id'))
    .map((row) => row.id), [1, 3]);
});

test('expands grouped wildcards from a table or join', async () => {
  const expected = [
    { id: 1, grp: 'a', score: 10, active: true },
    { id: 2, grp: 'b', score: 20, active: false },
    { id: 3, grp: 'a', score: null, active: true },
    { id: 4, grp: 'b', score: 40, active: null },
    { id: 5, grp: null, score: 5, active: false },
  ];
  assert.deepEqual(await rows('SELECT * FROM docs GROUP BY id, grp, score, active ORDER BY id'), expected);
  assert.deepEqual(await rows(`SELECT d.* FROM docs d LEFT JOIN events e ON d.id = e.doc_id
    GROUP BY d.id, d.grp, d.score, d.active ORDER BY d.id`), expected);
  for (const sql of [
    'SELECT * FROM docs GROUP BY id',
    'SELECT missing.* FROM docs GROUP BY id, grp, score, active',
  ]) await assert.rejects(() => rows(sql), { lanceCode: 'INVALID_ARGUMENT' }, sql);
});

test('binds inner and outer predicates in correlated subqueries', async () => {
  const cases = [
    ['e.doc_id = d.id AND d.score > d.id', [1, 2, 4]],
    ['e.doc_id = d.id AND d.score = d.id', []],
    ['e.doc_id = d.id AND e.score > e.doc_id', [1, 2]],
    ['d.id = e.doc_id AND d.score < e.score', [1]],
    ['e.doc_id = d.id AND d.score IS NOT NULL', [1, 2, 4]],
    ['e.doc_id = d.id AND d.score IN (SELECT score FROM events WHERE doc_id = 1)', [1]],
    ['e.doc_id = d.id AND d.score NOT IN (SELECT score FROM events WHERE doc_id = 1)', [2, 4]],
    ['e.doc_id = d.id AND (d.score > d.id OR d.score IS NULL)', [1, 2, 4]],
  ];
  for (const [condition, expected] of cases) {
    const sql = `SELECT d.id FROM docs d WHERE EXISTS
      (SELECT 1 FROM events e WHERE ${condition}) ORDER BY d.id`;
    assert.deepEqual((await rows(sql)).map((row) => row.id), expected, condition);
  }
  for (const condition of ['e.doc_id = d.grp', 'd.grp = e.doc_id', 'd.score = d.grp', 'e.doc_id = d.missing']) {
    await assert.rejects(() => rows(`SELECT d.id FROM docs d WHERE EXISTS
      (SELECT 1 FROM events e WHERE ${condition})`), { lanceCode: 'INVALID_ARGUMENT' }, condition);
  }
});

test('evaluates scalar predicates alongside correlated existence checks', async () => {
  const exists = 'EXISTS (SELECT 1 FROM events e WHERE e.doc_id = d.id)';
  const cases = [
    [`${exists} AND (d.score IN (10, NULL) OR d.id = 2)`, [1, 2]],
    [`${exists} AND NOT (d.score IN (10, NULL) AND d.active = FALSE)`, [1]],
    [`${exists} AND (d.active IS NULL OR d.score >= 20)`, [2, 4]],
    [`${exists} AND NOT (d.score <= 10 OR d.score > 30)`, [2]],
    [`${exists} AND (d.score = NULL AND d.active = TRUE)`, []],
    [`${exists} OR d.score IS NULL`, [1, 2, 3, 4]],
    [`${exists} AND d.score <> 10`, [2, 4]],
    [`${exists} AND d.score <> NULL`, []],
    [`${exists} AND d.score <> (SELECT score FROM events WHERE doc_id = 2)`, [1, 4]],
  ];
  for (const [condition, expected] of cases) {
    const result = await rows(`SELECT d.id FROM docs d WHERE ${condition} ORDER BY d.id`);
    assert.deepEqual(result.map((row) => row.id), expected, condition);
  }
});

test('applies SQL truth tables to correlated row filters', async () => {
  const data = [
    { id: 1, score: 10, active: true }, { id: 2, score: 20, active: false },
    { id: 3, score: null, active: true }, { id: 4, score: 40, active: null },
    { id: 5, score: 5, active: false },
  ];
  const predicates = [
    ['d.active = TRUE', (row) => row.active],
    ['d.score < 20', (row) => row.score === null ? null : row.score < 20],
    ['d.score IN (10, NULL)', (row) => row.score === 10 ? true : null],
  ];
  const not = (value) => value === null ? null : !value;
  const and = (a, b) => a === false || b === false ? false : a === null || b === null ? null : true;
  const or = (a, b) => a === true || b === true ? true : a === null || b === null ? null : false;
  const exists = 'EXISTS (SELECT 1 FROM events e WHERE e.doc_id = d.id)';
  for (const [leftSql, left] of predicates) {
    for (const [rightSql, right] of predicates) {
      for (const [operator, combine] of [['AND', and], ['OR', or]]) {
        const condition = `${exists} AND NOT (${leftSql} ${operator} ${rightSql})`;
        const expected = data.filter((row) => [1, 2, 4].includes(row.id) &&
          not(combine(left(row), right(row))) === true).map((row) => row.id);
        assert.deepEqual((await rows(`SELECT d.id FROM docs d WHERE ${condition} ORDER BY d.id`))
          .map((row) => row.id), expected, condition);
      }
    }
  }
});

test('groups rows after correlated filters and comparisons', async () => {
  const result = await rows(`SELECT d.grp AS grp, COUNT(*) AS n, SUM(d.score) AS total
    FROM docs d WHERE EXISTS (SELECT 1 FROM events e WHERE e.doc_id = d.id
      AND (e.score >= d.score OR e.score IS NULL))
    AND d.score >= 10 GROUP BY d.grp ORDER BY d.grp`);
  assert.deepEqual(result, [{ grp: 'a', n: 1n, total: 10n }, { grp: 'b', n: 2n, total: 60n }]);
  assert.deepEqual(await rows(`SELECT COUNT(*) AS n, SUM(d.score) AS total FROM docs d
    WHERE d.score IS NULL OR (d.score > 10 AND NOT EXISTS
      (SELECT 1 FROM events e WHERE e.doc_id = d.id))`), [{ n: 1n, total: null }]);
});

test('evaluates floating arithmetic and preserves nulls', async () => {
  assert.deepEqual(await rows(`SELECT score - 0.5 AS delta, score / 2 AS half,
    id % 2.5 AS remainder, -0.5 * id AS negative FROM docs ORDER BY id`), [
    { delta: 9.5, half: 5, remainder: 1, negative: -0.5 },
    { delta: 19.5, half: 10, remainder: 2, negative: -1 },
    { delta: null, half: null, remainder: 0.5, negative: -1.5 },
    { delta: 39.5, half: 20, remainder: 1.5, negative: -2 },
    { delta: 4.5, half: 2.5, remainder: 0, negative: -2.5 },
  ]);
});
