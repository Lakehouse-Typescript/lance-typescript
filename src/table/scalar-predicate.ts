import { LanceError } from '../errors.js';
import type { LancePrimitiveValue } from '../file/primitive-reader.js';
import { decodeFloat16, encodeFloat16 } from '../file/float16.js';

export type LanceNonNullPrimitiveValue = Exclude<LancePrimitiveValue, null>;

export type LanceScalarPredicate =
  | { readonly fieldId: number; readonly operator: 'isNull' | 'isNotNull' }
  | {
    readonly fieldId: number;
    readonly operator: 'eq' | 'lt' | 'lte' | 'gt' | 'gte';
    readonly value: LanceNonNullPrimitiveValue;
  }
  | {
    readonly fieldId: number;
    readonly operator: 'in';
    readonly values: readonly LanceNonNullPrimitiveValue[];
  };

export type LanceScalarPredicateExpression =
  | {
    readonly kind: 'predicate';
    readonly predicate: LanceScalarPredicate;
    readonly inListContainsNull?: boolean;
  }
  | { readonly kind: 'and' | 'or'; readonly children: readonly LanceScalarPredicateExpression[] }
  | { readonly kind: 'not'; readonly child: LanceScalarPredicateExpression };

export type LanceScalarPredicateExpressionLeaf = Extract<LanceScalarPredicateExpression, { readonly kind: 'predicate' }>;

export interface LanceZoneMapBounds {
  readonly min: LancePrimitiveValue;
  readonly max: LancePrimitiveValue;
  readonly nullCount: number;
  readonly nanCount: number;
  readonly zoneLength: bigint;
}

function isBigIntType(logicalType: string): boolean {
  return logicalType === 'int64' || logicalType === 'uint64' || logicalType === 'date64:ms' ||
    logicalType.startsWith('timestamp:') || logicalType.startsWith('duration:') ||
    logicalType === 'time64:us' || logicalType === 'time64:ns' || logicalType.startsWith('decimal:');
}

function isStringType(logicalType: string): boolean {
  return logicalType === 'string' || logicalType === 'large_string';
}

function isBinaryType(logicalType: string): boolean {
  return logicalType === 'binary' || logicalType === 'large_binary' ||
    logicalType.startsWith('fixed_size_binary:');
}

export function assertScalarPredicate(
  predicate: LanceScalarPredicate,
  logicalType: string,
): void {
  if (predicate === null || typeof predicate !== 'object' ||
      !Number.isSafeInteger(predicate.fieldId)) {
    throw new LanceError('INVALID_ARGUMENT', 'Scalar predicates require a safe integer field id');
  }
  if (predicate.operator !== 'isNull' && predicate.operator !== 'isNotNull' &&
      predicate.operator !== 'eq' && predicate.operator !== 'lt' && predicate.operator !== 'lte' &&
      predicate.operator !== 'gt' && predicate.operator !== 'gte' && predicate.operator !== 'in') {
    throw new LanceError('INVALID_ARGUMENT', 'Scalar predicate operator is not supported');
  }
  if (predicate.operator === 'in' && !Array.isArray(predicate.values)) {
    throw new LanceError('INVALID_ARGUMENT', 'The in predicate requires a values array');
  }
  if (predicate.operator !== 'in' && predicate.operator !== 'isNull' && predicate.operator !== 'isNotNull' &&
      !('value' in predicate)) {
    throw new LanceError('INVALID_ARGUMENT', 'Scalar predicate operator requires a comparison value');
  }
  const values = predicate.operator === 'in'
    ? predicate.values
    : 'value' in predicate
      ? [predicate.value]
      : [];
  for (const value of values) {
    const matchesType = isBigIntType(logicalType)
      ? typeof value === 'bigint'
      : logicalType === 'bool'
        ? typeof value === 'boolean'
        : isStringType(logicalType)
          ? typeof value === 'string'
          : isBinaryType(logicalType)
            ? value instanceof Uint8Array
            : logicalType !== 'null' && typeof value === 'number';
    if (!matchesType) {
      throw new LanceError('INVALID_ARGUMENT', `Predicate value does not match Lance field type ${logicalType}`);
    }
  }
}

function compareStrings(left: string, right: string): number {
  let leftOffset = 0;
  let rightOffset = 0;
  while (leftOffset < left.length && rightOffset < right.length) {
    const leftPoint = left.codePointAt(leftOffset)!;
    const rightPoint = right.codePointAt(rightOffset)!;
    if (leftPoint !== rightPoint) return leftPoint < rightPoint ? -1 : 1;
    leftOffset += leftPoint > 0xffff ? 2 : 1;
    rightOffset += rightPoint > 0xffff ? 2 : 1;
  }
  return leftOffset === left.length ? (rightOffset === right.length ? 0 : -1) : 1;
}

function compareBytes(left: Uint8Array, right: Uint8Array): number {
  const length = Math.min(left.byteLength, right.byteLength);
  for (let index = 0; index < length; index += 1) {
    if (left[index] !== right[index]) return left[index]! < right[index]! ? -1 : 1;
  }
  return left.byteLength === right.byteLength ? 0 : left.byteLength < right.byteLength ? -1 : 1;
}

function normalizeFloat(value: number, logicalType: string): number {
  if (logicalType === 'float16' || logicalType === 'halffloat') return decodeFloat16(encodeFloat16(value));
  if (logicalType === 'float' || logicalType === 'float32') return Math.fround(value);
  return value;
}

export function compareLanceScalarValues(
  left: LanceNonNullPrimitiveValue,
  right: LanceNonNullPrimitiveValue,
  logicalType: string,
): number | undefined {
  if (typeof left === 'number' && typeof right === 'number') {
    left = normalizeFloat(left, logicalType);
    right = normalizeFloat(right, logicalType);
    if (Number.isNaN(left)) return Number.isNaN(right) ? 0 : 1;
    if (Number.isNaN(right)) return -1;
    return left === right ? 0 : left < right ? -1 : 1;
  }
  if (typeof left === 'bigint' && typeof right === 'bigint') {
    return left === right ? 0 : left < right ? -1 : 1;
  }
  if (typeof left === 'boolean' && typeof right === 'boolean') {
    return left === right ? 0 : left ? 1 : -1;
  }
  if (typeof left === 'string' && typeof right === 'string') return compareStrings(left, right);
  if (left instanceof Uint8Array && right instanceof Uint8Array) return compareBytes(left, right);
  throw new LanceError('INVALID_ARGUMENT', `Predicate values do not match Lance field type ${logicalType}`);
}

function matchesValue(
  value: LancePrimitiveValue,
  predicate: LanceScalarPredicate,
  logicalType: string,
): boolean {
  if (predicate.operator === 'isNull') return value === null;
  if (predicate.operator === 'isNotNull') return value !== null;
  if (value === null) return false;
  if (predicate.operator === 'in') {
    return predicate.values.some((candidate) => compareLanceScalarValues(value, candidate, logicalType) === 0);
  }
  if (!('value' in predicate)) {
    throw new LanceError('INVALID_ARGUMENT', 'Scalar predicate operator requires a comparison value');
  }
  const comparison = compareLanceScalarValues(value, predicate.value, logicalType);
  if (comparison === undefined) return false;
  if (predicate.operator === 'eq') return comparison === 0;
  if (predicate.operator === 'lt') return comparison < 0;
  if (predicate.operator === 'lte') return comparison <= 0;
  if (predicate.operator === 'gt') return comparison > 0;
  return comparison >= 0;
}

export function matchesLanceScalarPredicate(
  value: LancePrimitiveValue,
  predicate: LanceScalarPredicate,
  logicalType: string,
): boolean {
  return matchesValue(value, predicate, logicalType);
}

export function lanceScalarPredicateExpressionLeaves(
  expression: LanceScalarPredicateExpression,
): readonly LanceScalarPredicateExpressionLeaf[] {
  const leaves: LanceScalarPredicateExpressionLeaf[] = [];
  const ancestors = new Set<object>();
  const visit = (node: LanceScalarPredicateExpression, depth: number): void => {
    if (node === null || typeof node !== 'object' || depth > 64 || ancestors.has(node)) {
      throw new LanceError('INVALID_ARGUMENT', 'Scalar predicate expression is invalid or too deeply nested');
    }
    ancestors.add(node);
    try {
      if (node.kind === 'predicate') {
        if (node.predicate === null || typeof node.predicate !== 'object' ||
            (node.inListContainsNull !== undefined && typeof node.inListContainsNull !== 'boolean') ||
            (node.inListContainsNull === true && node.predicate.operator !== 'in')) {
          throw new LanceError('INVALID_ARGUMENT', 'Scalar predicate expression leaf is invalid');
        }
        leaves.push(node);
      } else if (node.kind === 'and' || node.kind === 'or') {
        if (!Array.isArray(node.children) || node.children.length === 0) {
          throw new LanceError('INVALID_ARGUMENT', 'Scalar predicate groups require at least one child');
        }
        for (const child of node.children) visit(child, depth + 1);
      } else if (node.kind === 'not') {
        visit(node.child, depth + 1);
      } else {
        throw new LanceError('INVALID_ARGUMENT', 'Scalar predicate expression operator is not supported');
      }
    } finally {
      ancestors.delete(node);
    }
  };
  visit(expression, 0);
  return leaves;
}

type SqlTruthValue = boolean | undefined;

function predicateTruthValue(
  value: LancePrimitiveValue,
  predicate: LanceScalarPredicate,
  logicalType: string,
  inListContainsNull = false,
  membershipCache?: Map<LanceScalarPredicate, ReadonlySet<LanceNonNullPrimitiveValue>>,
): SqlTruthValue {
  if (predicate.operator === 'isNull') return value === null;
  if (predicate.operator === 'isNotNull') return value !== null;
  if (predicate.operator === 'in' && predicate.values.length === 0 && !inListContainsNull) return false;
  if (value === null) return undefined;
  if (predicate.operator === 'in') {
    if (membershipCache !== undefined && predicate.values.length > 32 && !(value instanceof Uint8Array)) {
      let members = membershipCache.get(predicate);
      if (members === undefined) {
        members = new Set(predicate.values.map((item) => typeof item === 'number' ? normalizeFloat(item, logicalType) : item));
        membershipCache.set(predicate, members);
      }
      const normalized = typeof value === 'number' ? normalizeFloat(value, logicalType) : value;
      return members.has(normalized) ? true : inListContainsNull ? undefined : false;
    }
    for (const candidate of predicate.values) {
      if (compareLanceScalarValues(value, candidate, logicalType) === 0) return true;
    }
    return inListContainsNull ? undefined : false;
  }
  if (!('value' in predicate)) {
    throw new LanceError('INVALID_ARGUMENT', 'Scalar predicate operator requires a comparison value');
  }
  const comparison = compareLanceScalarValues(value, predicate.value, logicalType);
  if (comparison === undefined) return undefined;
  if (predicate.operator === 'eq') return comparison === 0;
  if (predicate.operator === 'lt') return comparison < 0;
  if (predicate.operator === 'lte') return comparison <= 0;
  if (predicate.operator === 'gt') return comparison > 0;
  return comparison >= 0;
}

/** Evaluates a scalar filter with SQL three-valued boolean logic. */
export function matchesLanceScalarPredicateExpression(
  expression: LanceScalarPredicateExpression,
  valueForField: (fieldId: number) => LancePrimitiveValue,
  logicalTypeForField: (fieldId: number) => string,
  membershipCache?: Map<LanceScalarPredicate, ReadonlySet<LanceNonNullPrimitiveValue>>,
): boolean {
  const evaluate = (node: LanceScalarPredicateExpression): SqlTruthValue => {
    if (node.kind === 'predicate') {
      return predicateTruthValue(
        valueForField(node.predicate.fieldId),
        node.predicate,
        logicalTypeForField(node.predicate.fieldId),
        node.inListContainsNull === true,
        membershipCache,
      );
    }
    if (node.kind === 'not') {
      const value = evaluate(node.child);
      return value === undefined ? undefined : !value;
    }
    if (node.kind === 'and') {
      let unknown = false;
      for (const child of node.children) {
        const value = evaluate(child);
        if (value === false) return false;
        if (value === undefined) unknown = true;
      }
      return unknown ? undefined : true;
    }
    let unknown = false;
    for (const child of node.children) {
      const value = evaluate(child);
      if (value === true) return true;
      if (value === undefined) unknown = true;
    }
    return unknown ? undefined : false;
  };
  return evaluate(expression) === true;
}

export function lanceZoneMayMatch(
  zone: LanceZoneMapBounds,
  predicate: LanceScalarPredicate,
  logicalType: string,
): boolean {
  if (predicate.operator === 'isNull') return zone.nullCount > 0;
  if (predicate.operator === 'isNotNull') return BigInt(zone.nullCount) < zone.zoneLength;
  if (zone.nanCount > 0) return true;
  if (zone.min === null || zone.max === null) return true;
  let boundsOrder: number | undefined;
  try {
    boundsOrder = compareLanceScalarValues(
      zone.min as LanceNonNullPrimitiveValue,
      zone.max as LanceNonNullPrimitiveValue,
      logicalType,
    );
  } catch {
    return true;
  }
  if (boundsOrder === undefined || boundsOrder > 0) return true;
  if (predicate.operator === 'in') {
    return predicate.values.some((value) => {
      const lower = compareLanceScalarValues(zone.min as LanceNonNullPrimitiveValue, value, logicalType);
      const upper = compareLanceScalarValues(zone.max as LanceNonNullPrimitiveValue, value, logicalType);
      return lower !== undefined && upper !== undefined && lower <= 0 && upper >= 0;
    });
  }
  if (!('value' in predicate)) return true;
  const lower = compareLanceScalarValues(zone.min as LanceNonNullPrimitiveValue, predicate.value, logicalType);
  const upper = compareLanceScalarValues(zone.max as LanceNonNullPrimitiveValue, predicate.value, logicalType);
  if (lower === undefined || upper === undefined) return false;
  if (predicate.operator === 'eq') return lower <= 0 && upper >= 0;
  if (predicate.operator === 'lt') return lower < 0;
  if (predicate.operator === 'lte') return lower <= 0;
  if (predicate.operator === 'gt') return upper > 0;
  return upper >= 0;
}
