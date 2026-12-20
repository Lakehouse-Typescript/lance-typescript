import assert from 'node:assert/strict';
import { test } from 'node:test';
import {
  assertScalarPredicate,
  lanceScalarPredicateExpressionLeaves,
  lanceZoneMayMatch,
  matchesLanceScalarPredicate,
  matchesLanceScalarPredicateExpression,
} from '../dist/table/scalar-predicate.js';

const predicate = (operator, value) => ({ fieldId: 0, operator, ...(value === undefined ? {} : { value }) });
const leaf = (operator, value, extra = {}) => ({ kind: 'predicate', predicate: predicate(operator, value), ...extra });

test('compares scalar types and keeps zone pruning conservative', () => {
  const cases = [
    ['int32', [-3, 0, 4], -3, 4, [-4, 0, 4, 5]],
    ['int64', [-9n, 0n, 12n], -9n, 12n, [-10n, 0n, 12n, 13n]],
    ['bool', [false, true], false, true, [false, true]],
    ['string', ['a', 'é', '😀'], 'a', '😀', ['', 'a', 'é', '😀', '🦊']],
    ['binary', [Uint8Array.of(), Uint8Array.of(0, 2), Uint8Array.of(1)], Uint8Array.of(), Uint8Array.of(1),
      [Uint8Array.of(), Uint8Array.of(0), Uint8Array.of(0, 2), Uint8Array.of(2)]],
  ];
  for (const [type, values, min, max, candidates] of cases) {
    const zone = { min, max, nullCount: 1, nanCount: 0, zoneLength: BigInt(values.length + 1) };
    const predicates = [predicate('isNull'), predicate('isNotNull'),
      ...candidates.flatMap((value) => ['eq', 'lt', 'lte', 'gt', 'gte'].map((op) => predicate(op, value))),
      { fieldId: 0, operator: 'in', values: candidates.slice(0, 2) }];
    for (const filter of predicates) {
      assertScalarPredicate(filter, type);
      const matches = [...values, null].some((value) => matchesLanceScalarPredicate(value, filter, type));
      if (matches) assert.equal(lanceZoneMayMatch(zone, filter, type), true, `${type} ${filter.operator}`);
    }
  }
  const filter = predicate('eq', 5);
  assert.equal(lanceZoneMayMatch({ min: 1, max: 3, nullCount: 0, nanCount: 0, zoneLength: 3n }, filter, 'float'), false);
  for (const bounds of [{ min: null, max: null }, { min: 3, max: 1 }, { min: NaN, max: 3 }, { min: 'x', max: 3 }]) {
    assert.equal(lanceZoneMayMatch({ ...bounds, nullCount: 0, nanCount: 0, zoneLength: 3n }, filter, 'float'), true);
  }
  assert.equal(lanceZoneMayMatch({ min: 1, max: 3, nullCount: 0, nanCount: 1, zoneLength: 4n }, filter, 'float'), true);
  assert.equal(matchesLanceScalarPredicate(NaN, filter, 'float'), false);
});

test('evaluates SQL predicate groups and null membership', () => {
  const evaluate = (expression, value) => matchesLanceScalarPredicateExpression(expression, () => value, () => 'bool');
  const truth = leaf('eq', true);
  const not = (child) => ({ kind: 'not', child });
  const states = [true, false, null];
  for (const left of states) {
    for (const right of states) {
      const children = [truth, leaf('eq', right === null ? true : right)];
      const values = [left, right === null ? null : true];
      const evaluateGroup = (kind, negate = false) => {
        let next = 0;
        const group = { kind, children };
        return matchesLanceScalarPredicateExpression(negate ? not(group) : group,
          () => values[next++], () => 'bool');
      };
      const and = left === false || right === false ? false : left === null || right === null ? null : true;
      const or = left === true || right === true ? true : left === null || right === null ? null : false;
      assert.equal(evaluateGroup('and'), and === true);
      assert.equal(evaluateGroup('and', true), and === false);
      assert.equal(evaluateGroup('or'), or === true);
      assert.equal(evaluateGroup('or', true), or === false);
    }
  }
  const membership = { kind: 'predicate', predicate: { fieldId: 0, operator: 'in', values: [true] }, inListContainsNull: true };
  assert.equal(evaluate(membership, true), true);
  assert.equal(evaluate(not(membership), false), false);
  assert.equal(evaluate(not(membership), null), false);
  assert.equal(evaluate(leaf('isNull'), null), true);
  assert.equal(evaluate(leaf('isNotNull'), false), true);
  assert.deepEqual(lanceScalarPredicateExpressionLeaves({ kind: 'and', children: [truth, not(membership)] }), [truth, membership]);
});

test('rejects malformed predicates and expression graphs', () => {
  for (const filter of [null, {}, { fieldId: 0, operator: 'unknown' }, predicate('eq'),
    { fieldId: 0, operator: 'in' }, predicate('eq', 'wrong'), predicate('eq', null)]) {
    assert.throws(() => assertScalarPredicate(filter, 'int32'), { lanceCode: 'INVALID_ARGUMENT' });
  }
  const cycle = { kind: 'not' };
  cycle.child = cycle;
  let deep = leaf('isNull');
  for (let i = 0; i < 66; i += 1) deep = { kind: 'not', child: deep };
  for (const expression of [null, cycle, deep, { kind: 'and', children: [] }, { kind: 'other' },
    leaf('eq', 1, { inListContainsNull: true })]) {
    assert.throws(() => lanceScalarPredicateExpressionLeaves(expression), { lanceCode: 'INVALID_ARGUMENT' });
  }
});
