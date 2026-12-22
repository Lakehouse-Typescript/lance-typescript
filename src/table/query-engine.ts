import {
  Bool,
  Decimal,
  FixedSizeList,
  Field as ArrowField,
  Float64,
  Int64,
  LargeList,
  List,
  Map_,
  Null,
  RecordBatch,
  Schema as ArrowSchema,
  Struct,
  Table as ArrowTable,
  Uint64,
  Utf8,
  type DataType as ArrowDataType,
  Vector as ArrowVector,
  makeData,
  vectorFromArray,
} from 'apache-arrow';
import { LanceError } from '../errors.js';
import { parseLanceDecimalType } from '../file/decimal.js';
import type { LancePrimitiveValue } from '../file/primitive-reader.js';
import { compareLanceBTreeValues } from './btree-index.js';
import { makeArrowPrimitiveVector, type LanceDataset } from './dataset.js';
import {
  assertScalarPredicate,
  compareLanceScalarValues,
  matchesLanceScalarPredicateExpression,
  type LanceScalarPredicate,
  type LanceScalarPredicateExpression,
} from './scalar-predicate.js';

export interface LanceQueryOptions {
  readonly batchSize?: number;
  readonly signal?: AbortSignal;
}

export interface LanceQueryEngineOptions {
  readonly batchSize?: number;
}

type SqlTokenKind = 'word' | 'quotedIdentifier' | 'string' | 'number' | 'symbol';

interface SqlToken {
  readonly kind: SqlTokenKind;
  readonly value: string;
  readonly offset: number;
}

interface SqlFieldReference {
  readonly parts: readonly string[];
}

interface SqlOrderBy {
  readonly key: SqlExpression;
  readonly direction: 'asc' | 'desc';
  readonly nullsFirst?: boolean;
}

type SqlLiteral =
  | { readonly kind: 'string' | 'number' | 'date' | 'timestamp'; readonly value: string }
  | { readonly kind: 'boolean'; readonly value: boolean }
  | { readonly kind: 'null' };

type SqlExpression =
  | { readonly kind: 'field'; readonly reference: SqlFieldReference }
  | { readonly kind: 'literal'; readonly value: SqlLiteral }
  | {
    readonly kind: 'aggregate';
    readonly name: 'count' | 'sum' | 'avg' | 'min' | 'max';
    readonly distinct: boolean;
    readonly argument?: SqlExpression;
  }
  | { readonly kind: 'unary'; readonly operator: '+' | '-'; readonly expression: SqlExpression }
  | {
    readonly kind: 'binary';
    readonly operator: '+' | '-' | '*' | '/' | '%';
    readonly left: SqlExpression;
    readonly right: SqlExpression;
  };

type SqlSelection =
  | { readonly kind: 'all'; readonly qualifier?: string }
  | {
    readonly kind: 'expression';
    readonly expression: SqlExpression;
    readonly alias?: string;
    readonly source: string;
  };

interface SqlJoinClause {
  readonly kind: 'inner' | 'left';
  readonly tableName: string;
  readonly tableAlias?: string;
  readonly leftKey: SqlFieldReference;
  readonly rightKey: SqlFieldReference;
}

type SqlWhere =
  | {
    readonly kind: 'predicate';
    readonly field: SqlFieldReference;
    readonly operator: 'isNull' | 'isNotNull';
  }
  | {
    readonly kind: 'predicate';
    readonly field: SqlFieldReference;
    readonly operator: 'in';
    readonly values: readonly SqlLiteral[];
  }
  | {
    readonly kind: 'predicate';
    readonly field: SqlFieldReference;
    readonly operator: 'inQuery';
    readonly query: ParsedSelect;
  }
  | {
    readonly kind: 'scalarQuery';
    readonly field: SqlFieldReference;
    readonly operator: 'eq' | 'neq' | 'lt' | 'lte' | 'gt' | 'gte';
    readonly query: ParsedSelect;
  }
  | {
    readonly kind: 'predicate';
    readonly field: SqlFieldReference;
    readonly operator: 'inValues';
    readonly logicalType: string;
    readonly values: readonly LancePrimitiveValue[];
  }
  | {
    readonly kind: 'predicate';
    readonly field: SqlFieldReference;
    readonly operator: 'eq' | 'neq' | 'lt' | 'lte' | 'gt' | 'gte';
    readonly value: SqlLiteral;
  }
  | {
    readonly kind: 'fieldComparison';
    readonly left: SqlFieldReference;
    readonly operator: 'eq' | 'neq' | 'lt' | 'lte' | 'gt' | 'gte';
    readonly right: SqlFieldReference;
  }
  | {
    readonly kind: 'rawPredicate';
    readonly field: SqlFieldReference;
    readonly operator: 'eq' | 'neq' | 'lt' | 'lte' | 'gt' | 'gte';
    readonly logicalType: string;
    readonly value: LancePrimitiveValue;
  }
  | { readonly kind: 'constant'; readonly value: boolean | undefined }
  | { readonly kind: 'exists'; readonly query: ParsedSelect }
  | { readonly kind: 'and'; readonly children: readonly SqlWhere[] }
  | { readonly kind: 'or'; readonly children: readonly SqlWhere[] }
  | { readonly kind: 'not'; readonly child: SqlWhere };

type SqlHaving =
  | {
    readonly kind: 'predicate';
    readonly left: SqlExpression;
    readonly operator: 'isNull' | 'isNotNull' | 'eq' | 'neq' | 'lt' | 'lte' | 'gt' | 'gte';
    readonly right?: SqlExpression;
  }
  | { readonly kind: 'and'; readonly children: readonly SqlHaving[] }
  | { readonly kind: 'or'; readonly children: readonly SqlHaving[] }
  | { readonly kind: 'not'; readonly child: SqlHaving };

interface ParsedSelect {
  readonly columns: readonly SqlSelection[];
  readonly tableName: string;
  readonly tableAlias?: string;
  readonly join?: SqlJoinClause;
  readonly where?: SqlWhere;
  readonly groupBy?: readonly SqlFieldReference[];
  readonly having?: SqlHaving;
  readonly orderBy?: readonly SqlOrderBy[];
  readonly limit?: number;
  readonly offset: number;
}

function sqlError(message: string, offset?: number): LanceError {
  return new LanceError(
    'INVALID_ARGUMENT',
    offset === undefined ? `SQL query ${message}` : `SQL query ${message} at character ${offset}`,
  );
}

function tokenizeSql(sql: string): SqlToken[] {
  const tokens: SqlToken[] = [];
  let offset = 0;
  while (offset < sql.length) {
    const character = sql[offset]!;
    if (/\s/u.test(character)) {
      offset += 1;
      continue;
    }
    if (sql.startsWith('--', offset)) {
      const newline = sql.indexOf('\n', offset + 2);
      offset = newline < 0 ? sql.length : newline + 1;
      continue;
    }
    if (sql.startsWith('/*', offset)) {
      const end = sql.indexOf('*/', offset + 2);
      if (end < 0) throw sqlError('contains an unterminated comment', offset);
      offset = end + 2;
      continue;
    }
    if (character === '\'' || character === '"') {
      const quote = character;
      const start = offset;
      offset += 1;
      let value = '';
      let closed = false;
      while (offset < sql.length) {
        const current = sql[offset]!;
        if (current === quote) {
          if (sql[offset + 1] === quote) {
            value += quote;
            offset += 2;
            continue;
          }
          offset += 1;
          closed = true;
          break;
        }
        value += current;
        offset += 1;
      }
      if (!closed) throw sqlError('contains an unterminated quoted value', start);
      tokens.push({
        kind: quote === '\'' ? 'string' : 'quotedIdentifier',
        value,
        offset: start,
      });
      continue;
    }
    if (/[A-Za-z_]/u.test(character)) {
      const start = offset++;
      while (offset < sql.length && /[A-Za-z0-9_$]/u.test(sql[offset]!)) offset += 1;
      tokens.push({ kind: 'word', value: sql.slice(start, offset), offset: start });
      continue;
    }
    if (/[0-9]/u.test(character) || (character === '.' && /[0-9]/u.test(sql[offset + 1] ?? ''))) {
      const start = offset;
      const match = /^(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?/u.exec(sql.slice(offset));
      if (match === null) throw sqlError('contains an invalid number', start);
      offset += match[0].length;
      tokens.push({ kind: 'number', value: match[0], offset: start });
      continue;
    }
    const pair = sql.slice(offset, offset + 2);
    if (pair === '<=' || pair === '>=' || pair === '<>' || pair === '!=') {
      tokens.push({ kind: 'symbol', value: pair, offset });
      offset += 2;
      continue;
    }
    if (',.*()=<>;+-/%'.includes(character)) {
      tokens.push({ kind: 'symbol', value: character, offset });
      offset += 1;
      continue;
    }
    throw sqlError(`contains an unsupported character ${JSON.stringify(character)}`, offset);
  }
  return tokens;
}

function validateSqlDepth(tokens: readonly SqlToken[]): void {
  const scopes = [0];
  let prefix = 0;
  for (const token of tokens) {
    const symbol = token.kind === 'symbol' ? token.value : '';
    const word = token.kind === 'word' ? token.value.toLowerCase() : '';
    if (word === 'not' || symbol === '+' || symbol === '-') {
      prefix += 1;
      if (scopes.at(-1)! + prefix > 64) throw sqlError('exceeds the expression depth limit', token.offset);
    } else if (symbol === '(') {
      const depth = scopes.at(-1)! + prefix + 1;
      if (depth > 64) throw sqlError('exceeds the expression depth limit', token.offset);
      scopes.push(depth);
      prefix = 0;
    } else {
      if (symbol === ')' && scopes.length > 1) scopes.pop();
      prefix = 0;
    }
  }
}

function validateParsedSqlDepth(query: ParsedSelect): void {
  const pending: { value: object; depth: number }[] = [{ value: query, depth: 0 }];
  while (pending.length > 0) {
    const { value, depth } = pending.pop()!;
    if (depth > 128) throw sqlError('exceeds the expression depth limit');
    for (const child of Object.values(value) as unknown[]) {
      if (child !== null && typeof child === 'object') pending.push({ value: child, depth: depth + 1 });
    }
  }
}

const CLAUSE_WORDS = new Set([
  'where', 'limit', 'offset', 'group', 'order', 'having', 'join', 'inner', 'left', 'outer',
  'right', 'full', 'cross', 'on', 'union',
]);

class SelectParser {
  private position = 0;

  constructor(
    private readonly tokens: readonly SqlToken[],
    private readonly source: string,
    private readonly allowFieldComparisons = false,
  ) {}

  private current(): SqlToken | undefined {
    return this.tokens[this.position];
  }

  private isWord(value: string): boolean {
    const token = this.current();
    return token?.kind === 'word' && token.value.toLowerCase() === value;
  }

  private consumeWord(value: string): boolean {
    if (!this.isWord(value)) return false;
    this.position += 1;
    return true;
  }

  private expectWord(value: string): void {
    if (!this.consumeWord(value)) {
      throw sqlError(`expected ${value.toUpperCase()}`, this.current()?.offset);
    }
  }

  private consumeSymbol(value: string): boolean {
    if (this.current()?.kind !== 'symbol' || this.current()?.value !== value) return false;
    this.position += 1;
    return true;
  }

  private parseIdentifier(): string {
    const token = this.current();
    if (token?.kind !== 'word' && token?.kind !== 'quotedIdentifier') {
      throw sqlError('expected an identifier', token?.offset);
    }
    this.position += 1;
    return token.kind === 'word' ? token.value.toLowerCase() : token.value;
  }

  private parseFieldReference(): SqlFieldReference {
    const parts = [this.parseIdentifier()];
    while (this.consumeSymbol('.')) {
      if (this.consumeSymbol('*')) {
        if (parts.length !== 1) throw sqlError('contains an invalid wildcard reference');
        return { parts: [...parts, '*'] };
      }
      parts.push(this.parseIdentifier());
    }
    if (parts.length > 2) throw sqlError('field references can have at most one table qualifier');
    return { parts };
  }

  private parsePrimaryExpression(): SqlExpression {
    if (this.consumeSymbol('(')) {
      const expression = this.parseExpression();
      if (!this.consumeSymbol(')')) throw sqlError('expected ) after projection expression', this.current()?.offset);
      return expression;
    }
    const token = this.current();
    if (token?.kind === 'string') {
      this.position += 1;
      return { kind: 'literal', value: { kind: 'string', value: token.value } };
    }
    if (token?.kind === 'number') {
      this.position += 1;
      return { kind: 'literal', value: { kind: 'number', value: token.value } };
    }
    if (token?.kind === 'word' && this.tokens[this.position + 1]?.value === '(') {
      const name = token.value.toLowerCase();
      if (!['count', 'sum', 'avg', 'min', 'max'].includes(name)) {
        throw sqlError(`does not support scalar function ${JSON.stringify(token.value)}`, token.offset);
      }
      this.position += 1;
      this.consumeSymbol('(');
      const distinct = this.consumeWord('distinct');
      let argument: SqlExpression | undefined;
      if (name === 'count' && this.consumeSymbol('*')) {
        if (distinct) throw sqlError('COUNT(DISTINCT *) is invalid', token.offset);
        argument = undefined;
      } else {
        if (this.current()?.value === ')') throw sqlError(`${name.toUpperCase()} requires an argument`, token.offset);
        argument = this.parseExpression();
      }
      if (!this.consumeSymbol(')')) throw sqlError('expected ) after aggregate argument', this.current()?.offset);
      return {
        kind: 'aggregate',
        name: name as 'count' | 'sum' | 'avg' | 'min' | 'max',
        distinct,
        ...(argument === undefined ? {} : { argument }),
      };
    }
    if (this.consumeWord('true')) return { kind: 'literal', value: { kind: 'boolean', value: true } };
    if (this.consumeWord('false')) return { kind: 'literal', value: { kind: 'boolean', value: false } };
    if (this.consumeWord('null')) return { kind: 'literal', value: { kind: 'null' } };
    return { kind: 'field', reference: this.parseFieldReference() };
  }

  private parseUnaryExpression(): SqlExpression {
    if (this.consumeSymbol('+')) return { kind: 'unary', operator: '+', expression: this.parseUnaryExpression() };
    if (this.consumeSymbol('-')) return { kind: 'unary', operator: '-', expression: this.parseUnaryExpression() };
    return this.parsePrimaryExpression();
  }

  private parseMultiplicativeExpression(): SqlExpression {
    let expression = this.parseUnaryExpression();
    while (true) {
      const token = this.current();
      if (token?.kind !== 'symbol' || !['*', '/', '%'].includes(token.value)) return expression;
      this.position += 1;
      expression = {
        kind: 'binary',
        operator: token.value as '*' | '/' | '%',
        left: expression,
        right: this.parseUnaryExpression(),
      };
    }
  }

  private parseExpression(): SqlExpression {
    let expression = this.parseMultiplicativeExpression();
    while (true) {
      const token = this.current();
      if (token?.kind !== 'symbol' || (token.value !== '+' && token.value !== '-')) return expression;
      this.position += 1;
      expression = {
        kind: 'binary',
        operator: token.value,
        left: expression,
        right: this.parseMultiplicativeExpression(),
      };
    }
  }

  private parseProjection(): SqlSelection {
    if (this.consumeSymbol('*')) return { kind: 'all' };
    const first = this.current();
    const expression = this.parseExpression();
    const end = this.current()?.offset ?? this.source.length;
    const source = this.source.slice(first?.offset ?? end, end).trim();
    const alias = this.consumeWord('as') ? this.parseIdentifier() : undefined;
    if (expression.kind === 'field' && expression.reference.parts.at(-1) === '*') {
      return { kind: 'all', qualifier: expression.reference.parts[0]! };
    }
    return {
      kind: 'expression',
      expression,
      ...(alias === undefined ? {} : { alias }),
      source,
    };
  }

  private parseLiteral(): SqlLiteral {
    let sign = '';
    if (this.consumeSymbol('-')) sign = '-';
    else if (this.consumeSymbol('+')) sign = '+';
    const token = this.current();
    if (sign === '' && token?.kind === 'word' &&
        ['date', 'timestamp'].includes(token.value.toLowerCase()) && this.tokens[this.position + 1]?.kind === 'string') {
      const kind = token.value.toLowerCase() as 'date' | 'timestamp';
      const value = this.tokens[this.position + 1]!.value;
      this.position += 2;
      return { kind, value };
    }
    if (token?.kind === 'string') {
      if (sign !== '') throw sqlError('does not allow a sign on a string literal', token.offset);
      this.position += 1;
      return { kind: 'string', value: token.value };
    }
    if (token?.kind === 'number') {
      this.position += 1;
      return { kind: 'number', value: sign + token.value };
    }
    if (sign !== '') throw sqlError('expected a numeric literal after its sign', token?.offset);
    if (this.consumeWord('true')) return { kind: 'boolean', value: true };
    if (this.consumeWord('false')) return { kind: 'boolean', value: false };
    if (this.consumeWord('null')) return { kind: 'null' };
    throw sqlError('expected a scalar literal', token?.offset);
  }

  private parseWhere(): SqlWhere {
    return this.parseOr();
  }

  private parseOr(): SqlWhere {
    const children = [this.parseAnd()];
    while (this.consumeWord('or')) children.push(this.parseAnd());
    return children.length === 1 ? children[0]! : { kind: 'or', children };
  }

  private parseAnd(): SqlWhere {
    const children = [this.parseNot()];
    while (this.consumeWord('and')) children.push(this.parseNot());
    return children.length === 1 ? children[0]! : { kind: 'and', children };
  }

  private parseNot(): SqlWhere {
    if (this.consumeWord('not')) return { kind: 'not', child: this.parseNot() };
    if (this.consumeWord('exists')) {
      if (!this.consumeSymbol('(')) throw sqlError('expected ( after EXISTS', this.current()?.offset);
      if (!this.isWord('select')) throw sqlError('expected SELECT after EXISTS', this.current()?.offset);
      return { kind: 'exists', query: this.parseSubquery() };
    }
    if (this.consumeSymbol('(')) {
      const expression = this.parseOr();
      if (!this.consumeSymbol(')')) throw sqlError('expected ) after WHERE expression', this.current()?.offset);
      return expression;
    }
    return this.parsePredicate();
  }

  private parsePredicate(): SqlWhere {
    const field = this.parseFieldReference();
    if (this.consumeWord('is')) {
      const negate = this.consumeWord('not');
      this.expectWord('null');
      return { kind: 'predicate', field, operator: negate ? 'isNotNull' : 'isNull' };
    }
    const negateIn = this.consumeWord('not');
    if (this.consumeWord('between')) {
      const lower = this.parseLiteral();
      this.expectWord('and');
      const upper = this.parseLiteral();
      const expression: SqlWhere = { kind: 'and', children: [
        { kind: 'predicate', field, operator: 'gte', value: lower },
        { kind: 'predicate', field, operator: 'lte', value: upper },
      ] };
      return negateIn ? { kind: 'not', child: expression } : expression;
    }
    if (this.consumeWord('in')) {
      if (!this.consumeSymbol('(')) throw sqlError('expected ( after IN', this.current()?.offset);
      if (this.isWord('select')) {
        const expression: SqlWhere = { kind: 'predicate', field, operator: 'inQuery', query: this.parseSubquery() };
        return negateIn ? { kind: 'not', child: expression } : expression;
      }
      const values = [this.parseLiteral()];
      while (this.consumeSymbol(',')) values.push(this.parseLiteral());
      if (!this.consumeSymbol(')')) throw sqlError('expected ) after IN values', this.current()?.offset);
      const expression: SqlWhere = { kind: 'predicate', field, operator: 'in', values };
      return negateIn ? { kind: 'not', child: expression } : expression;
    }
    if (negateIn) throw sqlError('expected IN or BETWEEN after NOT', this.current()?.offset);
    const token = this.current();
    if (token?.kind !== 'symbol') throw sqlError('expected a scalar comparison operator', token?.offset);
    const operators: Readonly<Record<string, 'eq' | 'neq' | 'lt' | 'lte' | 'gt' | 'gte'>> = {
      '=': 'eq', '<>': 'neq', '!=': 'neq', '<': 'lt', '<=': 'lte', '>': 'gt', '>=': 'gte',
    };
    const operator = operators[token.value];
    if (operator === undefined) {
      throw sqlError('supports scalar comparisons, IN, IS NULL, and IS NOT NULL conditions', token.offset);
    }
    this.position += 1;
    const right = this.current();
    if (right?.value === '(' && this.tokens[this.position + 1]?.kind === 'word' &&
      this.tokens[this.position + 1]?.value.toLowerCase() === 'select') {
      this.position += 1;
      return { kind: 'scalarQuery', field, operator, query: this.parseSubquery() };
    }
    if (this.allowFieldComparisons &&
        (right?.kind === 'quotedIdentifier' ||
          (right?.kind === 'word' && !['true', 'false', 'null'].includes(right.value.toLowerCase()) &&
           !(['date', 'timestamp'].includes(right.value.toLowerCase()) && this.tokens[this.position + 1]?.kind === 'string')))) {
      return { kind: 'fieldComparison', left: field, operator, right: this.parseFieldReference() };
    }
    const value = this.parseLiteral();
    return { kind: 'predicate', field, operator, value };
  }

  private parseSubquery(): ParsedSelect {
    const startIndex = this.position;
    if (!this.isWord('select')) throw sqlError('expected SELECT in the subquery', this.current()?.offset);
    let nestedDepth = 0;
    let closingIndex = -1;
    for (let index = startIndex; index < this.tokens.length; index += 1) {
      const token = this.tokens[index]!;
      if (token.kind !== 'symbol') continue;
      if (token.value === '(') nestedDepth += 1;
      else if (token.value === ')') {
        if (nestedDepth === 0) {
          closingIndex = index;
          break;
        }
        nestedDepth -= 1;
      }
    }
    if (closingIndex < 0) throw sqlError('expected ) after the subquery', this.current()?.offset);
    const subqueryTokens = this.tokens.slice(startIndex, closingIndex);
    const startOffset = subqueryTokens[0]?.offset;
    if (startOffset === undefined) throw sqlError('requires a SELECT statement in the subquery');
    const sourceEnd = this.tokens[closingIndex]!.offset;
    const subquerySource = this.source.slice(startOffset, sourceEnd);
    const localTokens = subqueryTokens.map((token) => ({ ...token, offset: token.offset - startOffset }));
    this.position = closingIndex + 1;
    return new SelectParser(localTokens, subquerySource, true).parse();
  }

  private parseCount(label: string): number {
    const token = this.current();
    if (token?.kind !== 'number' || !/^\d+$/u.test(token.value)) {
      throw sqlError(`expected a non-negative integer ${label}`, token?.offset);
    }
    this.position += 1;
    const value = Number(token.value);
    if (!Number.isSafeInteger(value)) throw sqlError(`${label} exceeds the safe integer range`, token.offset);
    return value;
  }

  private parseOrderBy(): readonly SqlOrderBy[] {
    const orderBy: SqlOrderBy[] = [];
    do {
      const key = this.parseExpression();
      let direction: 'asc' | 'desc' = 'asc';
      if (this.consumeWord('desc')) direction = 'desc';
      else this.consumeWord('asc');
      let nullsFirst: boolean | undefined;
      if (this.consumeWord('nulls')) {
        if (this.consumeWord('first')) nullsFirst = true;
        else if (this.consumeWord('last')) nullsFirst = false;
        else throw sqlError('expected FIRST or LAST after NULLS', this.current()?.offset);
      }
      orderBy.push({
        key,
        direction,
        ...(nullsFirst === undefined ? {} : { nullsFirst }),
      });
    } while (this.consumeSymbol(','));
    return orderBy;
  }

  private parseHaving(): SqlHaving {
    return this.parseHavingOr();
  }

  private parseHavingOr(): SqlHaving {
    const children = [this.parseHavingAnd()];
    while (this.consumeWord('or')) children.push(this.parseHavingAnd());
    return children.length === 1 ? children[0]! : { kind: 'or', children };
  }

  private parseHavingAnd(): SqlHaving {
    const children = [this.parseHavingNot()];
    while (this.consumeWord('and')) children.push(this.parseHavingNot());
    return children.length === 1 ? children[0]! : { kind: 'and', children };
  }

  private parseHavingNot(): SqlHaving {
    if (this.consumeWord('not')) return { kind: 'not', child: this.parseHavingNot() };
    if (this.current()?.value === '(' && this.havingParenthesisIsBooleanGroup()) {
      this.consumeSymbol('(');
      const expression = this.parseHavingOr();
      if (!this.consumeSymbol(')')) throw sqlError('expected ) after HAVING expression', this.current()?.offset);
      return expression;
    }
    return this.parseHavingPredicate();
  }

  private havingParenthesisIsBooleanGroup(): boolean {
    let depth = 0;
    for (let index = this.position; index < this.tokens.length; index += 1) {
      const token = this.tokens[index]!;
      if (token.value === '(') depth += 1;
      else if (token.value === ')') {
        depth -= 1;
        if (depth === 0) {
          const after = this.tokens[index + 1];
          if (after?.kind === 'word' && after.value.toLowerCase() === 'is') return false;
          return after?.kind !== 'symbol' || !['=', '<>', '!=', '<', '<=', '>', '>='].includes(after.value);
        }
      } else if (depth === 1 && token.kind === 'word' && ['and', 'or', 'is'].includes(token.value.toLowerCase())) {
        return true;
      } else if (depth === 1 && token.kind === 'symbol' && ['=', '<>', '!=', '<', '<=', '>', '>='].includes(token.value)) {
        return true;
      }
    }
    return false;
  }

  private parseHavingPredicate(): SqlHaving {
    const left = this.parseExpression();
    if (this.consumeWord('is')) {
      const negate = this.consumeWord('not');
      this.expectWord('null');
      return { kind: 'predicate', left, operator: negate ? 'isNotNull' : 'isNull' };
    }
    const token = this.current();
    if (token?.kind !== 'symbol') throw sqlError('expected a HAVING comparison operator', token?.offset);
    const operators: Readonly<Record<string, 'eq' | 'neq' | 'lt' | 'lte' | 'gt' | 'gte'>> = {
      '=': 'eq', '<>': 'neq', '!=': 'neq', '<': 'lt', '<=': 'lte', '>': 'gt', '>=': 'gte',
    };
    const operator = operators[token.value];
    if (operator === undefined) throw sqlError('supports scalar comparisons and IS NULL in HAVING', token.offset);
    this.position += 1;
    return { kind: 'predicate', left, operator, right: this.parseExpression() };
  }

  private parseTableReference(): { readonly tableName: string; readonly tableAlias?: string } {
    const tableParts = [this.parseIdentifier()];
    while (this.consumeSymbol('.')) tableParts.push(this.parseIdentifier());
    const tableName = tableParts.join('.');
    let tableAlias: string | undefined;
    if (this.consumeWord('as')) tableAlias = this.parseIdentifier();
    else if (this.current()?.kind === 'word' && !CLAUSE_WORDS.has(this.current()!.value.toLowerCase())) {
      tableAlias = this.parseIdentifier();
    }
    return { tableName, ...(tableAlias === undefined ? {} : { tableAlias }) };
  }

  parse(): ParsedSelect {
    this.expectWord('select');
    const columns: SqlSelection[] = [];
    do columns.push(this.parseProjection());
    while (this.consumeSymbol(','));
    this.expectWord('from');
    const source = this.parseTableReference();
    let join: SqlJoinClause | undefined;
    let joinKind: 'inner' | 'left' | undefined;
    if (this.consumeWord('join')) joinKind = 'inner';
    else if (this.consumeWord('inner')) {
      this.expectWord('join');
      joinKind = 'inner';
    } else if (this.consumeWord('left')) {
      this.consumeWord('outer');
      this.expectWord('join');
      joinKind = 'left';
    } else if (this.isWord('right') || this.isWord('full') || this.isWord('cross')) {
      throw sqlError('supports INNER and LEFT joins', this.current()?.offset);
    }
    if (joinKind !== undefined) {
      const right = this.parseTableReference();
      this.expectWord('on');
      const leftKey = this.parseFieldReference();
      if (!this.consumeSymbol('=')) throw sqlError('JOIN ON currently requires equality', this.current()?.offset);
      const rightKey = this.parseFieldReference();
      join = {
        kind: joinKind,
        tableName: right.tableName,
        ...(right.tableAlias === undefined ? {} : { tableAlias: right.tableAlias }),
        leftKey,
        rightKey,
      };
    }

    let where: SqlWhere | undefined;
    let groupBy: readonly SqlFieldReference[] | undefined;
    let having: SqlHaving | undefined;
    let orderBy: readonly SqlOrderBy[] | undefined;
    let limit: number | undefined;
    let offset = 0;
    let sawOffset = false;
    if (this.consumeWord('where')) where = this.parseWhere();
    if (this.consumeWord('group')) {
      this.expectWord('by');
      const fields: SqlFieldReference[] = [];
      do fields.push(this.parseFieldReference());
      while (this.consumeSymbol(','));
      groupBy = fields;
    }
    if (this.consumeWord('having')) having = this.parseHaving();
    if (this.consumeWord('order')) {
      this.expectWord('by');
      orderBy = this.parseOrderBy();
    }
    while (this.current() !== undefined && this.current()!.value !== ';') {
      if (this.consumeWord('limit')) {
        if (limit !== undefined) throw sqlError('contains more than one LIMIT clause', this.current()?.offset);
        limit = this.parseCount('LIMIT');
      } else if (this.consumeWord('offset')) {
        if (sawOffset) throw sqlError('contains more than one OFFSET clause', this.current()?.offset);
        offset = this.parseCount('OFFSET');
        sawOffset = true;
      } else {
        const token = this.current()!;
        throw sqlError(`does not support clause or token ${JSON.stringify(token.value)} in this query`, token.offset);
      }
    }
    this.consumeSymbol(';');
    if (this.current() !== undefined) throw sqlError('contains more than one statement', this.current()!.offset);
    if (columns.length === 0) throw sqlError('requires at least one selected column');
    return {
      columns,
      tableName: source.tableName,
      ...(source.tableAlias === undefined ? {} : { tableAlias: source.tableAlias }),
      ...(join === undefined ? {} : { join }),
      ...(where === undefined ? {} : { where }),
      ...(groupBy === undefined ? {} : { groupBy }),
      ...(having === undefined ? {} : { having }),
      ...(orderBy === undefined ? {} : { orderBy }),
      ...(limit === undefined ? {} : { limit }),
      offset,
    };
  }
}

function resolveReference(
  reference: SqlFieldReference,
  tableName: string,
  tableAlias: string | undefined,
  fields: readonly LanceDataset['manifest']['fields'][number][],
): LanceDataset['manifest']['fields'][number] {
  let name: string;
  if (reference.parts.length === 1) name = reference.parts[0]!;
  else {
    const qualifier = reference.parts[0]!;
    const shortTableName = tableName.split('.').at(-1)!;
    if (qualifier !== (tableAlias ?? shortTableName)) {
      throw sqlError(`uses unknown table qualifier ${JSON.stringify(qualifier)}`);
    }
    name = reference.parts[1]!;
  }
  const matches = fields.filter((field) => field.parentId === -1 && field.id >= 0 && field.name === name);
  if (matches.length === 0) throw sqlError(`references unknown top-level field ${JSON.stringify(name)}`);
  if (matches.length > 1) throw sqlError(`references ambiguous field ${JSON.stringify(name)}`);
  return matches[0]!;
}

interface SqlRelation {
  readonly tableName: string;
  readonly tableAlias?: string;
  readonly dataset: LanceDataset;
}

interface ResolvedSqlRelationField {
  readonly sourceIndex: number;
  readonly field: LanceDataset['manifest']['fields'][number];
}

function resolveRelationField(
  reference: SqlFieldReference,
  relations: readonly SqlRelation[],
): ResolvedSqlRelationField {
  const name = reference.parts.at(-1)!;
  let sourceIndices: number[];
  if (reference.parts.length === 1) {
    sourceIndices = relations.map((_, index) => index);
  } else {
    const qualifier = reference.parts[0]!;
    sourceIndices = relations.flatMap((relation, index) => {
      const shortName = relation.tableName.split('.').at(-1)!;
      return qualifier === (relation.tableAlias ?? shortName) ? [index] : [];
    });
    if (sourceIndices.length === 0) {
      throw sqlError('uses unknown table qualifier ' + JSON.stringify(reference.parts[0]));
    }
    if (sourceIndices.length > 1) {
      throw sqlError('uses ambiguous table qualifier ' + JSON.stringify(reference.parts[0]));
    }
  }
  const matches = sourceIndices.flatMap((sourceIndex) => {
    const fields = relations[sourceIndex]!.dataset.schema;
    return fields
      .filter((field) => field.parentId === -1 && field.id >= 0 && field.name === name)
      .map((field) => ({ sourceIndex, field }));
  });
  if (matches.length === 0) throw sqlError('references unknown top-level field ' + JSON.stringify(name));
  if (matches.length > 1) throw sqlError('references ambiguous field ' + JSON.stringify(name));
  return matches[0]!;
}

function tryResolveRelationField(
  reference: SqlFieldReference,
  relations: readonly SqlRelation[],
  _outerScope: readonly SqlRelation[] = [],
): ResolvedSqlRelationField | undefined {
  const name = reference.parts.at(-1)!;
  let sourceIndices: number[];
  if (reference.parts.length === 1) {
    sourceIndices = relations.map((_, index) => index);
  } else {
    const qualifier = reference.parts[0]!;
    sourceIndices = relations.flatMap((relation, index) => {
      const shortName = relation.tableName.split('.').at(-1)!;
      return qualifier === (relation.tableAlias ?? shortName) ? [index] : [];
    });
    if (sourceIndices.length === 0) return undefined;
    if (sourceIndices.length > 1) {
      throw sqlError('uses ambiguous table qualifier ' + JSON.stringify(reference.parts[0]));
    }
  }
  const matches = sourceIndices.flatMap((sourceIndex) => relations[sourceIndex]!.dataset.schema
    .filter((field) => field.parentId === -1 && field.id >= 0 && field.name === name)
    .map((field) => ({ sourceIndex, field })));
  if (matches.length > 1) throw sqlError('references ambiguous field ' + JSON.stringify(name));
  return matches[0];
}

function inverseSqlComparison(
  operator: 'eq' | 'neq' | 'lt' | 'lte' | 'gt' | 'gte',
): 'eq' | 'neq' | 'lt' | 'lte' | 'gt' | 'gte' {
  if (operator === 'lt') return 'gt';
  if (operator === 'lte') return 'gte';
  if (operator === 'gt') return 'lt';
  if (operator === 'gte') return 'lte';
  return operator;
}

type SqlTruthValue = boolean | undefined;

function sqlWhereNeedsInMemoryEvaluation(where: SqlWhere | undefined): boolean {
  if (where === undefined) return false;
  if (where.kind === 'and' || where.kind === 'or') return where.children.some(sqlWhereNeedsInMemoryEvaluation);
  if (where.kind === 'not') return sqlWhereNeedsInMemoryEvaluation(where.child);
  return where.kind === 'exists' || where.kind === 'fieldComparison' ||
    where.kind === 'scalarQuery' || where.kind === 'constant';
}

type SqlValueKind = 'int64' | 'uint64' | 'float64' | 'decimal' | 'bool' | 'string' | 'null';
type SqlRuntimeValue = bigint | number | boolean | string | Uint8Array | Date | null;

type ResolvedSqlExpression =
  | {
    readonly kind: 'field';
    readonly field: LanceDataset['manifest']['fields'][number];
    readonly sourceIndex: number;
    readonly numericKind?: 'int64' | 'uint64' | 'float64';
    readonly nullable: boolean;
  }
  | {
    readonly kind: 'literal';
    readonly value: SqlLiteral;
    readonly valueKind: SqlValueKind;
    readonly nullable: boolean;
  }
  | {
    readonly kind: 'aggregate';
    readonly aggregateId: number;
    readonly argument?: ResolvedSqlExpression;
    readonly valueKind: SqlValueKind;
    readonly nullable: boolean;
  }
  | {
    readonly kind: 'unary';
    readonly operator: '+' | '-';
    readonly expression: ResolvedSqlExpression;
    readonly valueKind: 'int64' | 'uint64' | 'float64';
    readonly nullable: boolean;
  }
  | {
    readonly kind: 'binary';
    readonly operator: '+' | '-' | '*' | '/' | '%';
    readonly left: ResolvedSqlExpression;
    readonly right: ResolvedSqlExpression;
    readonly valueKind: 'int64' | 'uint64' | 'float64';
    readonly nullable: boolean;
  };

interface SqlAggregateDefinition {
  readonly id: number;
  readonly name: 'count' | 'sum' | 'avg' | 'min' | 'max';
  readonly distinct: boolean;
  readonly argument?: ResolvedSqlExpression;
  readonly valueKind: SqlValueKind;
  readonly resultField?: ResolvedSqlRelationField;
  readonly resultLogicalType?: string;
}

interface SqlHavingComparison {
  readonly logicalType: string;
  readonly leftValue?: Exclude<LancePrimitiveValue, null>;
  readonly rightValue?: Exclude<LancePrimitiveValue, null>;
}

type ResolvedSqlHaving =
  | {
    readonly kind: 'predicate';
    readonly left: ResolvedSqlExpression;
    readonly operator: 'isNull' | 'isNotNull' | 'eq' | 'neq' | 'lt' | 'lte' | 'gt' | 'gte';
    readonly right?: ResolvedSqlExpression;
    readonly comparison?: SqlHavingComparison;
  }
  | { readonly kind: 'and'; readonly children: readonly ResolvedSqlHaving[] }
  | { readonly kind: 'or'; readonly children: readonly ResolvedSqlHaving[] }
  | { readonly kind: 'not'; readonly child: ResolvedSqlHaving };

interface SqlGroupedPlan {
  readonly projections: readonly ResolvedSqlProjection[];
  readonly groupFields: readonly ResolvedSqlRelationField[];
  readonly aggregates: ReadonlyMap<number, SqlAggregateDefinition>;
  readonly having?: ResolvedSqlHaving;
  readonly orderBy: readonly ResolvedSqlOrderBy[];
}

interface ResolvedSqlProjection {
  readonly expression: ResolvedSqlExpression;
  readonly name: string;
}

function sqlOrderAlias(
  reference: SqlFieldReference,
  projections: readonly ResolvedSqlProjection[],
): ResolvedSqlExpression | undefined {
  if (reference.parts.length !== 1) return undefined;
  const matches = projections.filter((projection) => projection.name === reference.parts[0]);
  if (matches.length > 1) throw sqlError(`ORDER BY references ambiguous output name ${JSON.stringify(reference.parts[0])}`);
  return matches[0]?.expression;
}

function sqlOrderType(expression: ResolvedSqlExpression, aggregates?: ReadonlyMap<number, SqlAggregateDefinition>): string {
  if (expression.kind === 'field') {
    if (!isSqlSortableField(expression.field)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'SQL ORDER BY requires a scalar expression');
    }
    return expression.field.logicalType;
  }
  if (expression.kind === 'aggregate') {
    const definition = aggregates?.get(expression.aggregateId);
    if (definition?.resultLogicalType !== undefined) return definition.resultLogicalType;
    const field = definition?.resultField;
    if (field !== undefined) return field.field.logicalType;
  }
  const kind = sqlExpressionOutputKind(expression);
  return kind === 'float64' ? 'double' : kind;
}

function sqlDecimalAggregateType(logicalType: string, name: 'sum' | 'avg'): string {
  const decimal = parseLanceDecimalType(logicalType);
  if (decimal === undefined) throw new LanceError('INTERNAL_ERROR', 'SQL decimal aggregate lost its input type');
  const maxPrecision = (width: number) => width === 32 ? 9 : width === 64 ? 18 : width === 128 ? 38 : 76;
  let width: number = decimal.bitWidth;
  const precision = name === 'sum'
    ? Math.min(maxPrecision(width), decimal.precision + 10)
    : Math.min(76, decimal.precision + 4);
  const scale = name === 'sum' ? decimal.scale : Math.min(76, decimal.scale + 4);
  while (precision > maxPrecision(width) && width < 256) width *= 2;
  return `decimal:${width}:${precision}:${scale}`;
}

function sqlNumericKind(field: LanceDataset['manifest']['fields'][number]): 'int64' | 'uint64' | 'float64' | undefined {
  if (field.kind !== 'leaf') return undefined;
  const logicalType = field.logicalType;
  if (['float16', 'halffloat', 'float', 'float32', 'double', 'float64'].includes(logicalType)) {
    return 'float64';
  }
  if (['int8', 'int16', 'int32', 'int64'].includes(logicalType)) return 'int64';
  if (['uint8', 'uint16', 'uint32', 'uint64'].includes(logicalType)) return 'uint64';
  return undefined;
}

function sqlLiteralKind(value: SqlLiteral): SqlValueKind {
  if (value.kind === 'null') return 'null';
  if (value.kind === 'boolean') return 'bool';
  if (value.kind !== 'number') return 'string';
  if (/[.eE]/u.test(value.value)) return 'float64';
  let integer: bigint;
  try {
    integer = BigInt(value.value);
  } catch {
    throw sqlError(`contains an invalid integer literal ${JSON.stringify(value.value)}`);
  }
  if (integer <= SQL_INT64_MAX) return 'int64';
  if (integer <= SQL_UINT64_MAX) return 'uint64';
  throw sqlError('integer literal exceeds the UInt64 range');
}

function sqlExpressionNumericKind(expression: ResolvedSqlExpression): 'int64' | 'uint64' | 'float64' | undefined {
  if (expression.kind === 'field') return expression.numericKind;
  if (expression.kind === 'literal') {
    return expression.valueKind === 'int64' || expression.valueKind === 'uint64' || expression.valueKind === 'float64'
      ? expression.valueKind
      : undefined;
  }
  if (expression.kind === 'aggregate') {
    return expression.valueKind === 'int64' || expression.valueKind === 'uint64' || expression.valueKind === 'float64'
      ? expression.valueKind
      : undefined;
  }
  return expression.valueKind;
}

function sqlExpressionMayExceedInt64(expression: ResolvedSqlExpression): boolean {
  if (expression.kind === 'field') return expression.field.logicalType === 'uint64';
  if (expression.kind === 'literal') return expression.valueKind === 'uint64';
  if (expression.kind === 'aggregate') return expression.valueKind === 'uint64';
  if (expression.kind === 'unary') {
    return expression.valueKind === 'uint64' ||
      (expression.operator === '+' && sqlExpressionMayExceedInt64(expression.expression));
  }
  return expression.valueKind === 'uint64';
}

function sqlExpressionIsNonNegativeInteger(expression: ResolvedSqlExpression): boolean {
  if (expression.kind === 'field') return expression.field.logicalType.startsWith('uint');
  if (expression.kind === 'literal') {
    if (expression.value.kind !== 'number' || expression.valueKind === 'float64') return false;
    return BigInt(expression.value.value) >= 0n;
  }
  if (expression.kind === 'unary') {
    return expression.operator === '+' && sqlExpressionIsNonNegativeInteger(expression.expression);
  }
  return expression.valueKind === 'uint64';
}

function resolveSqlExpression(
  expression: SqlExpression,
  resolveField: (
    reference: SqlFieldReference,
  ) => { readonly field: LanceDataset['manifest']['fields'][number]; readonly sourceIndex: number },
): ResolvedSqlExpression {
  if (expression.kind === 'field') {
    const resolved = resolveField(expression.reference);
    const field = resolved.field;
    return {
      kind: 'field',
      field,
      sourceIndex: resolved.sourceIndex,
      ...(sqlNumericKind(field) === undefined ? {} : { numericKind: sqlNumericKind(field)! }),
      nullable: field.nullable,
    };
  }
  if (expression.kind === 'literal') {
    const valueKind = sqlLiteralKind(expression.value);
    return { kind: 'literal', value: expression.value, valueKind, nullable: expression.value.kind === 'null' };
  }
  if (expression.kind === 'aggregate') {
    throw sqlError('aggregate functions require GROUP BY or another aggregate expression');
  }
  if (expression.kind === 'unary') {
    const child = resolveSqlExpression(expression.expression, resolveField);
    const numericKind = sqlExpressionNumericKind(child);
    if (numericKind === undefined) throw sqlError('unary arithmetic requires a numeric field or literal');
    return {
      kind: 'unary',
      operator: expression.operator,
      expression: child,
      valueKind: expression.operator === '-' && numericKind !== 'float64' ? 'int64' : numericKind,
      nullable: child.nullable,
    };
  }

  const left = resolveSqlExpression(expression.left, resolveField);
  const right = resolveSqlExpression(expression.right, resolveField);
  const leftKind = sqlExpressionNumericKind(left);
  const rightKind = sqlExpressionNumericKind(right);
  if (leftKind === undefined || rightKind === undefined) {
    throw sqlError('arithmetic expressions require numeric fields and literals');
  }
  const valueKind = expression.operator === '/' || leftKind === 'float64' || rightKind === 'float64'
    ? 'float64'
    : expression.operator !== '-' &&
      sqlExpressionIsNonNegativeInteger(left) &&
      sqlExpressionIsNonNegativeInteger(right) &&
      (sqlExpressionMayExceedInt64(left) || sqlExpressionMayExceedInt64(right))
      ? 'uint64'
      : 'int64';
  return {
    kind: 'binary',
    operator: expression.operator,
    left,
    right,
    valueKind,
    nullable: left.nullable || right.nullable,
  };
}

function sqlRelationFieldKey(field: ResolvedSqlRelationField): string {
  return `${field.sourceIndex}:${field.field.id}`;
}

function sqlFieldAggregateKind(field: LanceDataset['manifest']['fields'][number]): SqlValueKind {
  const numericKind = sqlNumericKind(field);
  if (numericKind !== undefined) return numericKind;
  if (field.logicalType === 'bool') return 'bool';
  if (field.logicalType === 'string' || field.logicalType === 'large_string') return 'string';
  return 'null';
}

function resolveSqlGroupedExpression(
  expression: SqlExpression,
  resolveField: (reference: SqlFieldReference) => ResolvedSqlRelationField,
  groupFieldKeys: ReadonlySet<string>,
  aggregateDefinitions: Map<number, SqlAggregateDefinition>,
  aggregateIdsBySource: Map<string, number>,
  insideAggregate = false,
): ResolvedSqlExpression {
  if (expression.kind === 'field') {
    const resolved = resolveField(expression.reference);
    if (!insideAggregate && !groupFieldKeys.has(sqlRelationFieldKey(resolved))) {
      throw sqlError(`references non-grouped field ${JSON.stringify(resolved.field.name)} outside an aggregate`);
    }
    const field = resolved.field;
    return {
      kind: 'field',
      field,
      sourceIndex: resolved.sourceIndex,
      ...(sqlNumericKind(field) === undefined ? {} : { numericKind: sqlNumericKind(field)! }),
      nullable: field.nullable,
    };
  }
  if (expression.kind === 'literal') {
    const valueKind = sqlLiteralKind(expression.value);
    return { kind: 'literal', value: expression.value, valueKind, nullable: expression.value.kind === 'null' };
  }
  if (expression.kind === 'aggregate') {
    if (insideAggregate) throw sqlError('does not support nested aggregate functions');
    const source = JSON.stringify(expression);
    let aggregateId = aggregateIdsBySource.get(source);
    if (aggregateId === undefined) {
      const argument = expression.argument === undefined
        ? undefined
        : resolveSqlGroupedExpression(
          expression.argument,
          resolveField,
          groupFieldKeys,
          aggregateDefinitions,
          aggregateIdsBySource,
          true,
        );
      let valueKind: SqlValueKind;
      let resultField: ResolvedSqlRelationField | undefined;
      let resultLogicalType: string | undefined;
      if (expression.name === 'count') {
        valueKind = 'uint64';
      } else if (expression.name === 'sum' || expression.name === 'avg') {
        if (argument?.kind === 'field' && argument.field.logicalType.startsWith('decimal:')) {
          valueKind = 'decimal';
          resultLogicalType = sqlDecimalAggregateType(argument.field.logicalType, expression.name);
        } else {
          const numericKind = argument === undefined ? undefined : sqlExpressionNumericKind(argument);
          if (numericKind === undefined) {
            throw sqlError(`${expression.name.toUpperCase()} requires a numeric expression`);
          }
          valueKind = expression.name === 'avg' ? 'float64' : numericKind;
        }
      } else {
        if (argument === undefined) throw sqlError(`${expression.name.toUpperCase()} requires an expression`);
        if (argument.kind === 'field') {
          if (!isSqlSortableField(argument.field)) {
            throw new LanceError('UNSUPPORTED_FEATURE', `${expression.name.toUpperCase()} requires a top-level scalar field`);
          }
          valueKind = sqlFieldAggregateKind(argument.field);
          resultField = { sourceIndex: argument.sourceIndex, field: argument.field };
        } else {
          const numericKind = sqlExpressionNumericKind(argument);
          if (numericKind === undefined) {
            throw sqlError(`${expression.name.toUpperCase()} requires a sortable scalar expression`);
          }
          valueKind = numericKind;
        }
      }
      aggregateId = aggregateDefinitions.size;
      aggregateIdsBySource.set(source, aggregateId);
      aggregateDefinitions.set(aggregateId, {
        id: aggregateId,
        name: expression.name,
        distinct: expression.distinct,
        ...(argument === undefined ? {} : { argument }),
        valueKind,
        ...(resultField === undefined ? {} : { resultField }),
        ...(resultLogicalType === undefined ? {} : { resultLogicalType }),
      });
    }
    const definition = aggregateDefinitions.get(aggregateId)!;
    return {
      kind: 'aggregate',
      aggregateId,
      ...(definition.argument === undefined ? {} : { argument: definition.argument }),
      valueKind: definition.valueKind,
      nullable: definition.name !== 'count',
    };
  }
  if (expression.kind === 'unary') {
    const child = resolveSqlGroupedExpression(
      expression.expression,
      resolveField,
      groupFieldKeys,
      aggregateDefinitions,
      aggregateIdsBySource,
      insideAggregate,
    );
    const numericKind = sqlExpressionNumericKind(child);
    if (numericKind === undefined) throw sqlError('unary arithmetic requires a numeric field or literal');
    return {
      kind: 'unary',
      operator: expression.operator,
      expression: child,
      valueKind: expression.operator === '-' && numericKind !== 'float64' ? 'int64' : numericKind,
      nullable: child.nullable,
    };
  }
  const left = resolveSqlGroupedExpression(
    expression.left,
    resolveField,
    groupFieldKeys,
    aggregateDefinitions,
    aggregateIdsBySource,
    insideAggregate,
  );
  const right = resolveSqlGroupedExpression(
    expression.right,
    resolveField,
    groupFieldKeys,
    aggregateDefinitions,
    aggregateIdsBySource,
    insideAggregate,
  );
  const leftKind = sqlExpressionNumericKind(left);
  const rightKind = sqlExpressionNumericKind(right);
  if (leftKind === undefined || rightKind === undefined) {
    throw sqlError('arithmetic expressions require numeric fields and literals');
  }
  const valueKind = expression.operator === '/' || leftKind === 'float64' || rightKind === 'float64'
    ? 'float64'
    : expression.operator !== '-' &&
      sqlExpressionIsNonNegativeInteger(left) &&
      sqlExpressionIsNonNegativeInteger(right) &&
      (sqlExpressionMayExceedInt64(left) || sqlExpressionMayExceedInt64(right))
      ? 'uint64'
      : 'int64';
  return { kind: 'binary', operator: expression.operator, left, right, valueKind, nullable: left.nullable || right.nullable };
}

function resolveSqlHaving(
  having: SqlHaving,
  resolveField: (reference: SqlFieldReference) => ResolvedSqlRelationField,
  groupFieldKeys: ReadonlySet<string>,
  aggregateDefinitions: Map<number, SqlAggregateDefinition>,
  aggregateIdsBySource: Map<string, number>,
): ResolvedSqlHaving {
  if (having.kind === 'and' || having.kind === 'or') {
    return {
      kind: having.kind,
      children: having.children.map((child) =>
        resolveSqlHaving(child, resolveField, groupFieldKeys, aggregateDefinitions, aggregateIdsBySource)),
    };
  }
  if (having.kind === 'not') {
    return {
      kind: 'not',
      child: resolveSqlHaving(having.child, resolveField, groupFieldKeys, aggregateDefinitions, aggregateIdsBySource),
    };
  }
  const left = resolveSqlGroupedExpression(
    having.left,
    resolveField,
    groupFieldKeys,
    aggregateDefinitions,
    aggregateIdsBySource,
  );
  const right = having.right === undefined
    ? undefined
    : resolveSqlGroupedExpression(
      having.right,
      resolveField,
      groupFieldKeys,
      aggregateDefinitions,
      aggregateIdsBySource,
    );
  const comparison = right === undefined ? undefined : resolveSqlHavingComparison(left, right, aggregateDefinitions);
  return {
    kind: 'predicate', left, operator: having.operator,
    ...(right === undefined ? {} : { right }),
    ...(comparison === undefined ? {} : { comparison }),
  };
}

function sqlExpressionContainsAggregate(expression: SqlExpression): boolean {
  if (expression.kind === 'aggregate') return true;
  if (expression.kind === 'unary') return sqlExpressionContainsAggregate(expression.expression);
  if (expression.kind === 'binary') {
    return sqlExpressionContainsAggregate(expression.left) || sqlExpressionContainsAggregate(expression.right);
  }
  return false;
}

function sqlHavingContainsAggregate(having: SqlHaving): boolean {
  if (having.kind === 'and' || having.kind === 'or') return having.children.some(sqlHavingContainsAggregate);
  if (having.kind === 'not') return sqlHavingContainsAggregate(having.child);
  return sqlExpressionContainsAggregate(having.left) ||
    (having.right !== undefined && sqlExpressionContainsAggregate(having.right));
}

function sqlQueryContainsAggregate(query: ParsedSelect): boolean {
  return query.columns.some((column) => column.kind === 'expression' &&
      sqlExpressionContainsAggregate(column.expression)) ||
    (query.having !== undefined && sqlHavingContainsAggregate(query.having)) ||
    (query.orderBy?.some((item) => sqlExpressionContainsAggregate(item.key)) ?? false);
}

function buildSqlGroupedPlan(
  query: ParsedSelect,
  relations: readonly SqlRelation[],
): SqlGroupedPlan {
  const resolveField = (reference: SqlFieldReference) => resolveRelationField(reference, relations);
  const groupFields = (query.groupBy ?? []).map((reference) => {
    const resolved = resolveField(reference);
    if (!isSqlSortableField(resolved.field)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'SQL GROUP BY requires top-level scalar fields');
    }
    return resolved;
  });
  const groupFieldKeys = new Set(groupFields.map(sqlRelationFieldKey));
  const aggregateDefinitions = new Map<number, SqlAggregateDefinition>();
  const aggregateIdsBySource = new Map<string, number>();
  const resolveExpression = (expression: SqlExpression) => resolveSqlGroupedExpression(
    expression,
    resolveField,
    groupFieldKeys,
    aggregateDefinitions,
    aggregateIdsBySource,
  );
  const resolveDirectField = (field: ResolvedSqlRelationField): ResolvedSqlExpression => {
    if (!groupFieldKeys.has(sqlRelationFieldKey(field))) {
      throw sqlError(`references non-grouped field ${JSON.stringify(field.field.name)} outside an aggregate`);
    }
    return {
      kind: 'field',
      field: field.field,
      sourceIndex: field.sourceIndex,
      ...(sqlNumericKind(field.field) === undefined ? {} : { numericKind: sqlNumericKind(field.field)! }),
      nullable: field.field.nullable,
    };
  };
  const projections = query.columns.flatMap((column): ResolvedSqlProjection[] => {
    if (column.kind === 'expression') {
      const expression = resolveExpression(column.expression);
      return [{
        expression,
        name: column.alias ?? (expression.kind === 'field' ? expression.field.name : column.source),
      }];
    }
    let sourceIndices = relations.map((_, index) => index);
    if (column.qualifier !== undefined) {
      sourceIndices = relations.flatMap((relation, index) => {
        const shortName = relation.tableName.split('.').at(-1)!;
        return column.qualifier === (relation.tableAlias ?? shortName) ? [index] : [];
      });
      if (sourceIndices.length === 0) {
        throw sqlError('uses unknown table qualifier ' + JSON.stringify(column.qualifier));
      }
      if (sourceIndices.length > 1) {
        throw sqlError('uses ambiguous table qualifier ' + JSON.stringify(column.qualifier));
      }
    }
    return sourceIndices.flatMap((sourceIndex) => {
      const relation = relations[sourceIndex]!;
      return relation.dataset.schema
        .filter((field) => field.parentId === -1 && field.id >= 0)
        .map((field): ResolvedSqlProjection => {
          const expression = resolveDirectField({ sourceIndex, field });
          return { expression, name: field.name };
        });
    });
  });
  if (projections.length === 0) throw sqlError('selects no dataset fields');
  const having = query.having === undefined
    ? undefined
    : resolveSqlHaving(
      query.having,
      resolveField,
      groupFieldKeys,
      aggregateDefinitions,
      aggregateIdsBySource,
    );
  const orderBy = (query.orderBy ?? []).map((item): ResolvedSqlOrderBy => {
    let expression = item.key.kind === 'field' ? sqlOrderAlias(item.key.reference, projections) : undefined;
    if (expression === undefined) {
      if (item.key.kind === 'field') {
        const resolved = resolveField(item.key.reference);
        if (!isSqlSortableField(resolved.field)) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'SQL ORDER BY requires a top-level scalar field');
        }
        if (!groupFieldKeys.has(sqlRelationFieldKey(resolved))) {
          throw sqlError(`ORDER BY references non-grouped field ${JSON.stringify(resolved.field.name)}`);
        }
        expression = resolveDirectField(resolved);
      } else {
        expression = resolveExpression(item.key);
      }
    }
    return { ...item, expression, logicalType: sqlOrderType(expression, aggregateDefinitions) };
  });
  return {
    projections,
    groupFields,
    aggregates: aggregateDefinitions,
    ...(having === undefined ? {} : { having }),
    orderBy,
  };
}

function collectSqlExpressionFields(
  expression: ResolvedSqlExpression,
  fields: Map<number, LanceDataset['manifest']['fields'][number]>,
): void {
  if (expression.kind === 'field') {
    if (expression.sourceIndex !== 0) {
      throw new LanceError('INTERNAL_ERROR', 'Single-table SQL scans cannot resolve a joined field');
    }
    fields.set(expression.field.id, expression.field);
  } else if (expression.kind === 'unary') {
    collectSqlExpressionFields(expression.expression, fields);
  } else if (expression.kind === 'aggregate') {
    if (expression.argument !== undefined) collectSqlExpressionFields(expression.argument, fields);
  } else if (expression.kind === 'binary') {
    collectSqlExpressionFields(expression.left, fields);
    collectSqlExpressionFields(expression.right, fields);
  }
}

function sqlArrowType(valueKind: SqlValueKind): ArrowDataType {
  if (valueKind === 'int64') return new Int64();
  if (valueKind === 'uint64') return new Uint64();
  if (valueKind === 'float64') return new Float64();
  if (valueKind === 'bool') return new Bool();
  if (valueKind === 'string') return new Utf8();
  if (valueKind === 'decimal') throw new LanceError('INTERNAL_ERROR', 'SQL decimal output is missing its type');
  return new Null();
}

const SQL_INT64_MIN = -(1n << 63n);
const SQL_INT64_MAX = (1n << 63n) - 1n;
const SQL_UINT64_MAX = (1n << 64n) - 1n;

function sqlCheckedInteger(value: bigint, kind: 'int64' | 'uint64'): bigint {
  if (kind === 'int64' && (value < SQL_INT64_MIN || value > SQL_INT64_MAX)) {
    throw sqlError('integer projection exceeds the Int64 range');
  }
  if (kind === 'uint64' && (value < 0n || value > SQL_UINT64_MAX)) {
    throw sqlError('integer projection exceeds the UInt64 range');
  }
  return value;
}

function sqlIntegerValue(value: unknown): bigint {
  if (typeof value === 'bigint') return value;
  if (typeof value === 'number' && Number.isSafeInteger(value)) return BigInt(value);
  throw sqlError('integer arithmetic requires values that are exact in this runtime');
}

function sqlLiteralValue(value: SqlLiteral, valueKind: SqlValueKind): bigint | number | boolean | string | null {
  if (value.kind === 'null') return null;
  if (value.kind !== 'number') return value.value;
  if (/[.eE]/u.test(value.value)) {
    const numeric = Number(value.value);
    if (!Number.isFinite(numeric)) throw sqlError('contains a non-finite numeric literal');
    return numeric;
  }
  let integer: bigint;
  try {
    integer = BigInt(value.value);
  } catch {
    throw sqlError(`contains an invalid integer literal ${JSON.stringify(value.value)}`);
  }
  return sqlCheckedInteger(integer, valueKind === 'uint64' ? 'uint64' : 'int64');
}

function evaluateSqlExpressionFromField(
  expression: ResolvedSqlExpression,
  valueForField: (
    sourceIndex: number,
    field: LanceDataset['manifest']['fields'][number],
  ) => SqlRuntimeValue,
  valueForAggregate?: (aggregateId: number) => SqlRuntimeValue,
): SqlRuntimeValue {
  if (expression.kind === 'field') {
    return valueForField(expression.sourceIndex, expression.field);
  }
  if (expression.kind === 'literal') return sqlLiteralValue(expression.value, expression.valueKind);
  if (expression.kind === 'aggregate') {
    if (valueForAggregate === undefined) {
      throw new LanceError('INTERNAL_ERROR', 'SQL aggregate expression was evaluated before grouping');
    }
    return valueForAggregate(expression.aggregateId);
  }
  if (expression.kind === 'unary') {
    const value = evaluateSqlExpressionFromField(expression.expression, valueForField, valueForAggregate);
    if (value === null) return null;
    if (expression.valueKind === 'float64') return expression.operator === '+' ? Number(value) : -Number(value);
    const integer = sqlIntegerValue(value);
    return sqlCheckedInteger(expression.operator === '+' ? integer : -integer, expression.valueKind);
  }

  const left = evaluateSqlExpressionFromField(expression.left, valueForField, valueForAggregate);
  const right = evaluateSqlExpressionFromField(expression.right, valueForField, valueForAggregate);
  if (left === null || right === null) return null;
  if (expression.valueKind === 'float64') {
    const leftNumber = typeof left === 'bigint' ? Number(left) : Number(left);
    const rightNumber = typeof right === 'bigint' ? Number(right) : Number(right);
    if (expression.operator === '+') return leftNumber + rightNumber;
    if (expression.operator === '-') return leftNumber - rightNumber;
    if (expression.operator === '*') return leftNumber * rightNumber;
    if (expression.operator === '/') return leftNumber / rightNumber;
    return leftNumber % rightNumber;
  }

  const leftInteger = sqlIntegerValue(left);
  const rightInteger = sqlIntegerValue(right);
  if (expression.operator === '/' || (expression.operator === '%' && rightInteger === 0n)) {
    throw sqlError('integer modulo by zero is undefined');
  }
  let result: bigint;
  if (expression.operator === '+') result = leftInteger + rightInteger;
  else if (expression.operator === '-') result = leftInteger - rightInteger;
  else if (expression.operator === '*') result = leftInteger * rightInteger;
  else result = leftInteger % rightInteger;
  return sqlCheckedInteger(result, expression.valueKind);
}

function evaluateSqlExpression(
  expression: ResolvedSqlExpression,
  rowIndex: number,
  vectors: ReadonlyMap<number, ArrowVector<ArrowDataType>>,
): SqlRuntimeValue {
  return evaluateSqlExpressionFromField(expression, (sourceIndex, field) => {
    if (sourceIndex !== 0) throw new LanceError('INTERNAL_ERROR', 'Single-table SQL expression resolved a joined field');
    const vector = vectors.get(field.id);
    if (vector === undefined) throw new LanceError('INTERNAL_ERROR', 'SQL projection is missing an input field');
    return vector.get(rowIndex) as bigint | number | boolean | string | null;
  });
}

function sqlExpressionOutputKind(expression: ResolvedSqlExpression): SqlValueKind {
  if (expression.kind === 'field') return 'null';
  if (expression.kind === 'literal') return expression.valueKind;
  if (expression.kind === 'aggregate') return expression.valueKind;
  return expression.valueKind;
}

function sqlInputVectors(
  batch: RecordBatch,
  fieldIds: readonly number[],
): Map<number, ArrowVector<ArrowDataType>> {
  const vectors = new Map<number, ArrowVector<ArrowDataType>>();
  for (let index = 0; index < fieldIds.length; index += 1) {
    const vector = batch.getChildAt(index);
    if (vector === null) throw new LanceError('CORRUPT_FILE', 'SQL scan batch is missing an input field');
    vectors.set(fieldIds[index]!, vector as ArrowVector<ArrowDataType>);
  }
  return vectors;
}

function sqlProjectionSchema(
  inputSchema: ArrowSchema,
  inputFieldIds: readonly number[],
  projections: readonly ResolvedSqlProjection[],
): ArrowSchema {
  const fields = projections.map((projection) => {
    const expression = projection.expression;
    if (expression.kind === 'field') {
      if (expression.sourceIndex !== 0) {
        throw new LanceError('INTERNAL_ERROR', 'Single-table SQL output cannot resolve a joined field');
      }
      const sourceIndex = inputFieldIds.indexOf(expression.field.id);
      const sourceField = inputSchema.fields[sourceIndex];
      if (sourceField === undefined) {
        throw new LanceError('INTERNAL_ERROR', 'SQL projection schema is missing an input field');
      }
      return new ArrowField(
        projection.name,
        sourceField.type,
        sourceField.nullable,
        sourceField.metadata ?? undefined,
      );
    }
    return new ArrowField(
      projection.name,
      sqlArrowType(sqlExpressionOutputKind(expression)),
      expression.nullable,
    );
  });
  return new ArrowSchema(fields, inputSchema.metadata ?? undefined);
}

function projectSqlBatch(
  batch: RecordBatch,
  inputFieldIds: readonly number[],
  projections: readonly ResolvedSqlProjection[],
): RecordBatch {
  const inputVectors = sqlInputVectors(batch, inputFieldIds);
  const schema = sqlProjectionSchema(batch.schema, inputFieldIds, projections);
  const vectors = projections.map((projection) => {
    if (projection.expression.kind === 'field') {
      if (projection.expression.sourceIndex !== 0) {
        throw new LanceError('INTERNAL_ERROR', 'Single-table SQL output cannot read a joined field');
      }
      const vector = inputVectors.get(projection.expression.field.id);
      if (vector === undefined) throw new LanceError('INTERNAL_ERROR', 'SQL projection is missing an input vector');
      return vector;
    }
    const values = Array.from({ length: batch.numRows }, (_, rowIndex) =>
      evaluateSqlExpression(projection.expression, rowIndex, inputVectors));
    return vectorFromArray(
      values,
      sqlArrowType(sqlExpressionOutputKind(projection.expression)),
    ) as ArrowVector<ArrowDataType>;
  });
  const children = vectors.map((vector) => {
    const data = vector.data[0];
    if (data === undefined || vector.data.length !== 1 || data.length !== batch.numRows) {
      throw new LanceError('INTERNAL_ERROR', 'SQL output columns must align with their input batch');
    }
    return data;
  });
  return new RecordBatch(schema, makeData({
    type: new Struct([...schema.fields]),
    length: batch.numRows,
    nullCount: 0,
    children,
  }));
}

function isBigIntLogicalType(logicalType: string): boolean {
  return logicalType === 'int64' || logicalType === 'uint64' || logicalType === 'date64:ms' ||
    logicalType.startsWith('timestamp:') || logicalType.startsWith('duration:') ||
    logicalType === 'time64:us' || logicalType === 'time64:ns';
}

function decimalLiteralValue(value: string, logicalType: string): bigint {
  const decimalType = parseLanceDecimalType(logicalType, 'INVALID_ARGUMENT');
  if (decimalType === undefined) throw sqlError(`cannot convert ${value} to ${logicalType}`);
  const match = /^([+-]?)(?:(\d+)(?:\.(\d*))?|\.(\d+))(?:[eE]([+-]?\d+))?$/u.exec(value);
  if (match === null) throw sqlError(`contains an invalid decimal literal ${JSON.stringify(value)}`);
  const integer = match[2] ?? '0';
  const fraction = match[3] ?? match[4] ?? '';
  const exponent = Number(match[5] ?? '0');
  if (!Number.isSafeInteger(exponent) || Math.abs(exponent) > 512) {
    throw sqlError('decimal literal exponent is outside the supported range');
  }
  const digits = `${integer}${fraction}`.replace(/^0+(?=\d)/u, '');
  let unscaled = BigInt(digits || '0');
  const power = decimalType.scale - fraction.length + exponent;
  if (power >= 0) unscaled *= 10n ** BigInt(power);
  else {
    const divisor = 10n ** BigInt(-power);
    if (unscaled % divisor !== 0n) throw sqlError(`has more precision than ${logicalType}`);
    unscaled /= divisor;
  }
  if (match[1] === '-') unscaled = -unscaled;
  const precision = (unscaled < 0n ? -unscaled : unscaled).toString().replace(/^0+/u, '').length;
  if (precision > decimalType.precision) throw sqlError(`exceeds the precision of ${logicalType}`);
  return unscaled;
}

function temporalLiteralValue(value: string, logicalType: string, kind: SqlLiteral['kind']): number | bigint {
  const timestamp = /^timestamp:(s|ms|us|ns)(?::|$)/u.exec(logicalType);
  const dateType = logicalType === 'date32:day' || logicalType === 'date64:ms';
  if ((!dateType && timestamp === null) || (dateType && kind === 'timestamp')) {
    throw sqlError(`temporal literal does not match field type ${logicalType}`);
  }
  const match = /^(\d{4})-(\d{2})-(\d{2})(?:[ T](\d{2}):(\d{2}):(\d{2})(?:\.(\d{1,9}))?(Z|[+-]\d{2}:\d{2})?)?$/iu.exec(value);
  if (match === null || (dateType && match[4] !== undefined) || (kind === 'date' && match[4] !== undefined)) {
    throw sqlError(`contains an invalid temporal literal ${JSON.stringify(value)}`);
  }
  const year = Number(match[1]);
  const month = Number(match[2]);
  const day = Number(match[3]);
  const hour = Number(match[4] ?? 0);
  const minute = Number(match[5] ?? 0);
  const second = Number(match[6] ?? 0);
  const date = new Date(0);
  date.setUTCFullYear(year, month - 1, day);
  date.setUTCHours(hour, minute, second, 0);
  if (date.getUTCFullYear() !== year || date.getUTCMonth() !== month - 1 || date.getUTCDate() !== day ||
      hour > 23 || minute > 59 || second > 59) {
    throw sqlError(`contains an invalid temporal literal ${JSON.stringify(value)}`);
  }
  const zone = match[8];
  let offsetSeconds = 0;
  if (zone !== undefined && zone.toUpperCase() !== 'Z') {
    const zoneHours = Number(zone.slice(1, 3));
    const zoneMinutes = Number(zone.slice(4, 6));
    if (zoneHours > 23 || zoneMinutes > 59) throw sqlError('contains an invalid timestamp offset');
    offsetSeconds = (zone[0] === '-' ? -1 : 1) * (zoneHours * 3600 + zoneMinutes * 60);
  }
  const milliseconds = date.getTime();
  if (logicalType === 'date32:day') return milliseconds / 86_400_000;
  if (logicalType === 'date64:ms') return BigInt(milliseconds);
  const unit = timestamp![1]!;
  const digits = unit === 's' ? 0 : unit === 'ms' ? 3 : unit === 'us' ? 6 : 9;
  const scale = 10n ** BigInt(digits);
  const fraction = BigInt((match[7] ?? '').padEnd(digits, '0').slice(0, digits) || '0');
  const result = (BigInt(milliseconds / 1000) - BigInt(offsetSeconds)) * scale + fraction;
  if (result < SQL_INT64_MIN || result > SQL_INT64_MAX) throw sqlError(`timestamp exceeds the range of ${logicalType}`);
  return result;
}

function convertLiteral(literal: SqlLiteral, logicalType: string): bigint | number | boolean | string {
  if (literal.kind === 'null') throw sqlError('uses NULL only with IS NULL or IS NOT NULL');
  if (literal.kind === 'boolean') {
    if (logicalType !== 'bool') throw sqlError(`boolean literal does not match field type ${logicalType}`);
    return literal.value;
  }
  if (literal.kind === 'date' || literal.kind === 'timestamp' ||
      (literal.kind === 'string' && (logicalType.startsWith('date') || logicalType.startsWith('timestamp:')))) {
    return temporalLiteralValue(literal.value, logicalType, literal.kind);
  }
  if (literal.kind === 'string') {
    if (logicalType !== 'string' && logicalType !== 'large_string') {
      throw sqlError(`string literal does not match field type ${logicalType}`);
    }
    return literal.value;
  }
  if (logicalType.startsWith('decimal:')) return decimalLiteralValue(literal.value, logicalType);
  if (isBigIntLogicalType(logicalType)) {
    if (!/^[+-]?\d+$/u.test(literal.value)) throw sqlError(`integer field ${logicalType} requires an integer literal`);
    const result = BigInt(literal.value);
    if (logicalType === 'uint64' && result < 0n) throw sqlError('uint64 fields require a non-negative literal');
    return result;
  }
  const numericTypes = new Set([
    'int8', 'int16', 'int32', 'uint8', 'uint16', 'uint32', 'date32:day',
    'time32:s', 'time32:ms', 'float16', 'halffloat', 'float', 'float32', 'double', 'float64',
  ]);
  if (!numericTypes.has(logicalType)) throw sqlError(`numeric literal does not match field type ${logicalType}`);
  const result = Number(literal.value);
  if (!Number.isFinite(result)) throw sqlError('contains a non-finite numeric literal');
  if (logicalType.startsWith('int') || logicalType.startsWith('uint') ||
      logicalType.startsWith('date') || logicalType.startsWith('time')) {
    if (!Number.isInteger(result)) throw sqlError(`field type ${logicalType} requires an integer literal`);
    if (logicalType.startsWith('uint') && result < 0) throw sqlError(`field type ${logicalType} requires a non-negative literal`);
  }
  return result;
}

interface SqlResolvedPredicateField {
  readonly fieldId: number;
  readonly logicalType: string;
}

function toPredicateExpression(
  where: SqlWhere,
  resolveField: (reference: SqlFieldReference) => SqlResolvedPredicateField,
): LanceScalarPredicateExpression {
  if (where.kind === 'and' || where.kind === 'or') {
    return {
      kind: where.kind,
      children: where.children.map((child) => toPredicateExpression(child, resolveField)),
    };
  }
  if (where.kind === 'not') {
    return {
      kind: 'not',
      child: toPredicateExpression(where.child, resolveField),
    };
  }
  if (where.kind === 'constant' || where.kind === 'exists' || where.kind === 'fieldComparison' ||
      where.kind === 'scalarQuery') {
    throw new LanceError('INTERNAL_ERROR', 'SQL condition requires row-aware predicate evaluation');
  }
  if (where.kind === 'rawPredicate') {
    const field = resolveField(where.field);
    if (field.logicalType !== where.logicalType) {
      throw sqlError(`correlated value type ${where.logicalType} does not match ${field.logicalType}`);
    }
    if (where.value === null) {
      const unknown: LanceScalarPredicateExpression = {
        kind: 'predicate',
        predicate: { fieldId: field.fieldId, operator: 'in', values: [] },
        inListContainsNull: true,
      };
      assertScalarPredicate(unknown.predicate, field.logicalType);
      return where.operator === 'neq' ? { kind: 'not', child: unknown } : unknown;
    }
    const operator = where.operator === 'neq' ? 'eq' : where.operator;
    const predicate: LanceScalarPredicate = {
      fieldId: field.fieldId,
      operator,
      value: where.value,
    };
    assertScalarPredicate(predicate, field.logicalType);
    const expression: LanceScalarPredicateExpression = { kind: 'predicate', predicate };
    return where.operator === 'neq' ? { kind: 'not', child: expression } : expression;
  }

  const field = resolveField(where.field);
  if (where.operator === 'isNull' || where.operator === 'isNotNull') {
    return { kind: 'predicate', predicate: { fieldId: field.fieldId, operator: where.operator } };
  }
  if (where.operator === 'in') {
    const containsNull = where.values.some((value) => value.kind === 'null');
    const values = where.values
      .filter((value) => value.kind !== 'null')
      .map((value) => convertLiteral(value, field.logicalType));
    const predicate: LanceScalarPredicate = { fieldId: field.fieldId, operator: 'in', values };
    assertScalarPredicate(predicate, field.logicalType);
    return {
      kind: 'predicate',
      predicate,
      ...(containsNull ? { inListContainsNull: true } : {}),
    };
  }
  if (where.operator === 'inValues') {
    if (where.logicalType !== field.logicalType) {
      throw sqlError(`IN subquery returns ${where.logicalType}, which does not match ${field.logicalType}`);
    }
    const containsNull = where.values.some((value) => value === null);
    const predicate: LanceScalarPredicate = {
      fieldId: field.fieldId,
      operator: 'in',
      values: where.values.filter((value): value is Exclude<LancePrimitiveValue, null> => value !== null),
    };
    assertScalarPredicate(predicate, field.logicalType);
    return {
      kind: 'predicate',
      predicate,
      ...(containsNull ? { inListContainsNull: true } : {}),
    };
  }
  if (where.operator === 'inQuery') {
    throw new LanceError('INTERNAL_ERROR', 'SQL subquery values were not resolved before predicate planning');
  }

  if (!('value' in where)) throw sqlError('contains an incomplete scalar condition');
  if (where.value.kind === 'null') {
    const predicate: LanceScalarPredicate = { fieldId: field.fieldId, operator: 'in', values: [] };
    assertScalarPredicate(predicate, field.logicalType);
    const unknown: LanceScalarPredicateExpression = {
      kind: 'predicate',
      predicate,
      inListContainsNull: true,
    };
    return where.operator === 'neq' ? { kind: 'not', child: unknown } : unknown;
  }
  const operator = where.operator === 'neq' ? 'eq' : where.operator;
  const predicate: LanceScalarPredicate = {
    fieldId: field.fieldId,
    operator,
    value: convertLiteral(where.value, field.logicalType),
  };
  assertScalarPredicate(predicate, field.logicalType);
  const expression: LanceScalarPredicateExpression = { kind: 'predicate', predicate };
  return where.operator === 'neq' ? { kind: 'not', child: expression } : expression;
}

function sqlPredicateValueComparison(
  left: LancePrimitiveValue,
  right: LancePrimitiveValue,
  logicalType: string,
): number | undefined {
  if (isFloatLogicalType(logicalType) && typeof left === 'number' && typeof right === 'number') {
    return compareLanceScalarValues(left, right, logicalType);
  }
  return compareLanceBTreeValues(left, right, logicalType);
}

function isFloatLogicalType(logicalType: string): boolean {
  return logicalType === 'float16' || logicalType === 'halffloat' || logicalType === 'float' ||
    logicalType === 'float32' || logicalType === 'double' || logicalType === 'float64';
}

function sqlPredicateExpressionTruth(
  expression: LanceScalarPredicateExpression,
  valueForField: (fieldId: number) => LancePrimitiveValue,
  logicalTypeForField: (fieldId: number) => string,
): SqlTruthValue {
  if (expression.kind === 'not') {
    const value = sqlPredicateExpressionTruth(expression.child, valueForField, logicalTypeForField);
    return value === undefined ? undefined : !value;
  }
  if (expression.kind !== 'predicate') {
    throw new LanceError('INTERNAL_ERROR', 'SQL row filter has an unknown expression');
  }
  const predicate = expression.predicate;
  const value = valueForField(predicate.fieldId);
  const logicalType = logicalTypeForField(predicate.fieldId);
  if (predicate.operator === 'isNull') return value === null;
  if (predicate.operator === 'isNotNull') return value !== null;
  if (predicate.operator === 'in' && predicate.values.length === 0 && expression.inListContainsNull !== true) return false;
  if (value === null) return undefined;
  if (predicate.operator === 'in') {
    for (const candidate of predicate.values) {
      if (sqlPredicateValueComparison(value, candidate, logicalType) === 0) return true;
    }
    return expression.inListContainsNull === true ? undefined : false;
  }
  if (!('value' in predicate)) throw new LanceError('INTERNAL_ERROR', 'SQL scalar predicate has no comparison value');
  const comparison = sqlPredicateValueComparison(value, predicate.value, logicalType);
  if (comparison === undefined) return undefined;
  if (predicate.operator === 'eq') return comparison === 0;
  if (predicate.operator === 'lt') return comparison < 0;
  if (predicate.operator === 'lte') return comparison <= 0;
  if (predicate.operator === 'gt') return comparison > 0;
  return comparison >= 0;
}

interface ResolvedSqlOrderBy extends SqlOrderBy {
  readonly expression: ResolvedSqlExpression;
  readonly logicalType: string;
}

interface SqlSortRow {
  readonly keys: readonly unknown[];
  readonly visibleRowIndex: bigint;
  readonly ordinal: number;
}

function isSqlSortableField(field: LanceDataset['manifest']['fields'][number]): boolean {
  if (field.parentId !== -1 || field.kind !== 'leaf' || field.logicalType.startsWith('fixed_size_list:')) {
    return false;
  }
  const logicalType = field.logicalType;
  return new Set([
    'null', 'bool', 'int8', 'int16', 'int32', 'int64', 'uint8', 'uint16', 'uint32', 'uint64',
    'float16', 'halffloat', 'float', 'float32', 'double', 'float64', 'date32:day', 'date64:ms',
    'time32:s', 'time32:ms', 'time64:us', 'time64:ns', 'string', 'large_string', 'binary',
    'large_binary',
  ]).has(logicalType) || logicalType.startsWith('timestamp:') || logicalType.startsWith('duration:') ||
    logicalType.startsWith('decimal:') || /^fixed_size_binary:\d+$/u.test(logicalType);
}

function compareSqlOrderValues(left: unknown, right: unknown, logicalType: string): number {
  if (logicalType === 'float16' || logicalType === 'halffloat' || logicalType === 'float' ||
      logicalType === 'float32' || logicalType === 'double' || logicalType === 'float64') {
    const leftNumber = left as number;
    const rightNumber = right as number;
    if (Number.isNaN(leftNumber)) return Number.isNaN(rightNumber) ? 0 : 1;
    if (Number.isNaN(rightNumber)) return -1;
    return leftNumber === rightNumber ? 0 : leftNumber < rightNumber ? -1 : 1;
  }
  return compareLanceBTreeValues(
    left as LancePrimitiveValue,
    right as LancePrimitiveValue,
    logicalType,
  );
}

function sqlOrderValue(
  vector: ArrowVector<ArrowDataType>,
  rowIndex: number,
  logicalType: string,
): LancePrimitiveValue {
  if (!vector.isValid(rowIndex)) return null;
  let sourceOffset = 0;
  for (const data of vector.data) {
    if (rowIndex < sourceOffset + data.length) {
      const localIndex = rowIndex - sourceOffset;
      if (logicalType.startsWith('decimal:')) {
        const decimalType = parseLanceDecimalType(logicalType, 'CORRUPT_FILE');
        if (decimalType === undefined) throw new LanceError('CORRUPT_FILE', 'Decimal sort field has an invalid type');
        const wordsPerValue = decimalType.bitWidth / 32;
        const values = data.values as Uint32Array;
        const valueOffset = (data.offset + localIndex) * data.stride;
        let unscaled = 0n;
        for (let word = wordsPerValue - 1; word >= 0; word -= 1) {
          unscaled = (unscaled << 32n) | BigInt(values[valueOffset + word]!);
        }
        return BigInt.asIntN(decimalType.bitWidth, unscaled);
      }
      if (logicalType.startsWith('timestamp:') || logicalType.startsWith('duration:') ||
          logicalType === 'int64' || logicalType === 'uint64' || logicalType === 'date64:ms' ||
          logicalType === 'time64:us' || logicalType === 'time64:ns') {
        const value = data.values[data.offset + localIndex];
        if (typeof value === 'bigint') return value;
      }
      break;
    }
    sourceOffset += data.length;
  }
  return vector.get(rowIndex) as LancePrimitiveValue;
}

function sqlSubqueryPredicateValue(
  vector: ArrowVector<ArrowDataType>,
  rowIndex: number,
  logicalType: string,
): LancePrimitiveValue {
  const value = sqlOrderValue(vector, rowIndex, logicalType);
  return sqlPredicateLogicalValue(value, logicalType) as LancePrimitiveValue;
}

function sqlPredicateLogicalValue(value: SqlRuntimeValue, logicalType: string): SqlRuntimeValue {
  if (logicalType === 'date32:day' && typeof value === 'number') {
    return Math.trunc(value / 86_400_000);
  }
  return value;
}

function sqlArrowOutputValue(value: unknown, type: ArrowDataType): unknown {
  if (value === null || value === undefined) return null;
  if (type instanceof List || type instanceof LargeList || type instanceof FixedSizeList) {
    if (ArrowVector.isVector(value) || Array.isArray(value)) {
      return Array.from(value as Iterable<unknown>, (item) => sqlArrowOutputValue(item, type.valueType));
    }
  } else if (type instanceof Struct) {
    const row = value as Readonly<Record<string, unknown>>;
    return Object.fromEntries(type.children.map((field) =>
      [field.name, sqlArrowOutputValue(row[field.name], field.type)]));
  } else if (type instanceof Map_) {
    const entry = type.children[0]?.type;
    if (entry instanceof Struct && entry.children.length === 2) {
      const [key, item] = entry.children;
      return new Map(Array.from(value as Iterable<readonly [unknown, unknown]>, ([k, v]) => [
        sqlArrowOutputValue(k, key!.type), sqlArrowOutputValue(v, item!.type),
      ]));
    }
  }
  return value;
}

function sqlOutputVector(
  values: readonly unknown[],
  type: ArrowDataType,
  logicalType: string | undefined,
): ArrowVector<ArrowDataType> {
  if (logicalType !== undefined && (logicalType.startsWith('decimal:') ||
      logicalType.startsWith('timestamp:') || logicalType === 'date32:day' || logicalType === 'date64:ms')) {
    const logicalValues = values.map((value) =>
      sqlPredicateLogicalValue(value as SqlRuntimeValue, logicalType) as LancePrimitiveValue);
    return makeArrowPrimitiveVector(logicalValues, logicalType);
  }
  return vectorFromArray(values.map((value) => sqlArrowOutputValue(value, type)), type) as ArrowVector<ArrowDataType>;
}

interface SqlMaterializedRelation {
  readonly schema: ArrowSchema;
  readonly fieldIds: readonly number[];
  readonly rows: readonly { readonly values: ReadonlyMap<number, unknown> }[];
}

interface SqlJoinedRow {
  readonly left: SqlMaterializedRelation['rows'][number];
  readonly right?: SqlMaterializedRelation['rows'][number];
  readonly leftIndex: number;
  readonly rightIndex?: number;
  readonly ordinal: number;
}

interface SqlJoinedPredicatePlan {
  readonly expression: LanceScalarPredicateExpression;
  readonly fieldsById: ReadonlyMap<number, ResolvedSqlRelationField>;
}

function collectSqlJoinExpressionFields(
  expression: ResolvedSqlExpression,
  fieldsBySource: readonly [Map<number, LanceDataset['manifest']['fields'][number]>,
    Map<number, LanceDataset['manifest']['fields'][number]>],
): void {
  if (expression.kind === 'field') {
    fieldsBySource[expression.sourceIndex]!.set(expression.field.id, expression.field);
  } else if (expression.kind === 'unary') {
    collectSqlJoinExpressionFields(expression.expression, fieldsBySource);
  } else if (expression.kind === 'aggregate') {
    if (expression.argument !== undefined) collectSqlJoinExpressionFields(expression.argument, fieldsBySource);
  } else if (expression.kind === 'binary') {
    collectSqlJoinExpressionFields(expression.left, fieldsBySource);
    collectSqlJoinExpressionFields(expression.right, fieldsBySource);
  }
}

function sqlExpressionUsesSource(expression: ResolvedSqlExpression, sourceIndex: number): boolean {
  if (expression.kind === 'field') return expression.sourceIndex === sourceIndex;
  if (expression.kind === 'unary') return sqlExpressionUsesSource(expression.expression, sourceIndex);
  if (expression.kind === 'aggregate') {
    return expression.argument !== undefined && sqlExpressionUsesSource(expression.argument, sourceIndex);
  }
  if (expression.kind === 'binary') {
    return sqlExpressionUsesSource(expression.left, sourceIndex) ||
      sqlExpressionUsesSource(expression.right, sourceIndex);
  }
  return false;
}

function sqlJoinHashKey(value: unknown): string | undefined {
  if (value === null || value === undefined) return undefined;
  if (typeof value === 'bigint') return 'i:' + value.toString();
  if (typeof value === 'number') {
    if (Number.isNaN(value)) return 'n:NaN';
    return 'n:' + String(Object.is(value, -0) ? 0 : value);
  }
  if (typeof value === 'boolean') return value ? 'b:1' : 'b:0';
  if (typeof value === 'string') return 's:' + value;
  if (value instanceof Uint8Array) {
    let encoded = 'x:';
    for (const byte of value) encoded += byte.toString(16).padStart(2, '0');
    return encoded;
  }
  throw new LanceError('UNSUPPORTED_FEATURE', 'SQL equality joins require scalar key values');
}

async function materializeSqlRelation(
  relation: SqlRelation,
  fieldIds: readonly number[],
  batchSize: number,
  options: LanceQueryOptions,
): Promise<SqlMaterializedRelation> {
  const scanOptions = {
    batchSize,
    ...(options.signal === undefined ? {} : { signal: options.signal }),
  };
  const empty = await relation.dataset.take(
    [],
    fieldIds,
    options.signal === undefined ? {} : { signal: options.signal },
  );
  const fields = fieldIds.map((fieldId) => {
    const field = relation.dataset.schema.find((candidate) => candidate.id === fieldId);
    if (field === undefined) throw new LanceError('INTERNAL_ERROR', 'SQL join scan references a missing field');
    return field;
  });
  const rows: { values: ReadonlyMap<number, unknown> }[] = [];
  for await (const batch of relation.dataset.scanBatches(fieldIds, scanOptions)) {
    options.signal?.throwIfAborted();
    const vectors = fieldIds.map((_, index) => batch.getChildAt(index));
    if (vectors.some((vector) => vector === null)) {
      throw new LanceError('CORRUPT_FILE', 'SQL join scan is missing a selected field');
    }
    for (let row = 0; row < batch.numRows; row += 1) {
      const values = new Map<number, unknown>();
      for (let column = 0; column < fieldIds.length; column += 1) {
        const field = fields[column]!;
        const vector = vectors[column] as ArrowVector<ArrowDataType>;
        values.set(
          field.id,
          isSqlSortableField(field)
            ? sqlOrderValue(vector, row, field.logicalType)
            : vector.get(row),
        );
      }
      rows.push({ values });
    }
  }
  return { schema: empty.schema, fieldIds, rows };
}

function makeSqlJoinPredicatePlan(
  where: SqlWhere | undefined,
  relations: readonly SqlRelation[],
): SqlJoinedPredicatePlan | undefined {
  if (where === undefined) return undefined;
  const idsByField = new Map<string, number>();
  const fieldsById = new Map<number, ResolvedSqlRelationField>();
  const expression = toPredicateExpression(where, (reference) => {
    const resolved = resolveRelationField(reference, relations);
    const key = String(resolved.sourceIndex) + ':' + String(resolved.field.id);
    let fieldId = idsByField.get(key);
    if (fieldId === undefined) {
      fieldId = idsByField.size;
      idsByField.set(key, fieldId);
      fieldsById.set(fieldId, resolved);
    }
    return { fieldId, logicalType: resolved.field.logicalType };
  });
  return { expression, fieldsById };
}

function sqlJoinedPredicateMatches(
  plan: SqlJoinedPredicatePlan | undefined,
  row: SqlJoinedRow,
): boolean {
  if (plan === undefined) return true;
  return matchesLanceScalarPredicateExpression(
    plan.expression,
    (fieldId) => {
      const resolved = plan.fieldsById.get(fieldId);
      if (resolved === undefined) throw new LanceError('INTERNAL_ERROR', 'SQL join filter lost a resolved field');
      const sourceRow = resolved.sourceIndex === 0 ? row.left : row.right;
      return sqlPredicateLogicalValue(
        sourceRow?.values.get(resolved.field.id) as SqlRuntimeValue ?? null,
        resolved.field.logicalType,
      ) as LancePrimitiveValue;
    },
    (fieldId) => {
      const resolved = plan.fieldsById.get(fieldId);
      if (resolved === undefined) throw new LanceError('INTERNAL_ERROR', 'SQL join filter lost a resolved field');
      return resolved.field.logicalType;
    },
  );
}

function sqlJoinedProjectionSchema(
  projections: readonly ResolvedSqlProjection[],
  inputs: readonly [SqlMaterializedRelation, SqlMaterializedRelation],
  joinKind: 'inner' | 'left',
): ArrowSchema {
  const fields = projections.map((projection) => {
    const expression = projection.expression;
    if (expression.kind === 'field') {
      const input = inputs[expression.sourceIndex]!;
      const sourceField = input.schema.fields[input.fieldIds.indexOf(expression.field.id)];
      if (sourceField === undefined) {
        throw new LanceError('INTERNAL_ERROR', 'SQL join projection schema is missing an input field');
      }
      const nullable = sourceField.nullable || (joinKind === 'left' && expression.sourceIndex === 1);
      return new ArrowField(projection.name, sourceField.type, nullable, sourceField.metadata ?? undefined);
    }
    const nullable = expression.nullable || (joinKind === 'left' && sqlExpressionUsesSource(expression, 1));
    return new ArrowField(
      projection.name,
      sqlArrowType(sqlExpressionOutputKind(expression)),
      nullable,
    );
  });
  return new ArrowSchema(fields);
}

function makeSqlJoinedTable(
  rows: readonly SqlJoinedRow[],
  projections: readonly ResolvedSqlProjection[],
  inputs: readonly [SqlMaterializedRelation, SqlMaterializedRelation],
  joinKind: 'inner' | 'left',
): ArrowTable {
  const schema = sqlJoinedProjectionSchema(projections, inputs, joinKind);
  if (rows.length === 0) return new ArrowTable(schema, []);
  const vectors = projections.map((projection, index) => {
    const expression = projection.expression;
    const values = rows.map((row) => {
      if (expression.kind === 'field') {
        const sourceRow = expression.sourceIndex === 0 ? row.left : row.right;
        return sourceRow?.values.get(expression.field.id) ?? null;
      }
      return evaluateSqlExpressionFromField(expression, (sourceIndex, field) => {
        const sourceRow = sourceIndex === 0 ? row.left : row.right;
        return (sourceRow?.values.get(field.id) ?? null) as SqlRuntimeValue;
      });
    });
    const logicalType = expression.kind === 'field' ? expression.field.logicalType : undefined;
    return sqlOutputVector(values, schema.fields[index]!.type, logicalType);
  });
  const children = vectors.map((vector) => {
    const data = vector.data[0];
    if (data === undefined || vector.data.length !== 1 || data.length !== rows.length) {
      throw new LanceError('INTERNAL_ERROR', 'SQL join output columns do not align with the result rows');
    }
    return data;
  });
  const batch = new RecordBatch(schema, makeData({
    type: new Struct([...schema.fields]),
    length: rows.length,
    nullCount: 0,
    children,
  }));
  return new ArrowTable(schema, [batch]);
}

interface SqlAggregateState {
  count: bigint;
  distinctValues?: Set<string>;
  total?: bigint | number;
  extreme?: SqlRuntimeValue;
  hasValue: boolean;
}

interface SqlGroupedRow {
  readonly ordinal: number;
  readonly groupValues: ReadonlyMap<string, SqlRuntimeValue>;
  readonly aggregateStates: ReadonlyMap<number, SqlAggregateState>;
}

function createSqlGroupedRow(
  plan: SqlGroupedPlan,
  ordinal: number,
  groupValues: ReadonlyMap<string, SqlRuntimeValue>,
): SqlGroupedRow {
  const states = new Map<number, SqlAggregateState>();
  for (const definition of plan.aggregates.values()) {
    states.set(definition.id, { count: 0n, hasValue: false });
  }
  return { ordinal, groupValues, aggregateStates: states };
}

function ensureSqlUngroupedRow(groups: Map<string, SqlGroupedRow>, plan: SqlGroupedPlan): void {
  if (plan.groupFields.length === 0 && !groups.has('[]')) {
    groups.set('[]', createSqlGroupedRow(plan, 0, new Map()));
  }
}

function sqlGroupHashValue(value: SqlRuntimeValue): string {
  if (value instanceof Date) return `d:${value.getTime()}`;
  return sqlJoinHashKey(value) ?? 'null';
}

function compareSqlRuntimeValues(left: SqlRuntimeValue, right: SqlRuntimeValue): number {
  if (left instanceof Date && right instanceof Date) {
    return left.getTime() === right.getTime() ? 0 : left.getTime() < right.getTime() ? -1 : 1;
  }
  if ((typeof left === 'bigint' || typeof left === 'number') &&
      (typeof right === 'bigint' || typeof right === 'number')) {
    if (typeof left === 'number' && Number.isNaN(left)) return typeof right === 'number' && Number.isNaN(right) ? 0 : 1;
    if (typeof right === 'number' && Number.isNaN(right)) return -1;
    if (typeof left === 'number' && typeof right === 'bigint' && Number.isInteger(left) && BigInt(left) === right) return 0;
    if (typeof left === 'bigint' && typeof right === 'number' && Number.isInteger(right) && BigInt(right) === left) return 0;
    return left === right ? 0 : left < right ? -1 : 1;
  }
  if (typeof left === 'string' && typeof right === 'string') return left === right ? 0 : left < right ? -1 : 1;
  if (typeof left === 'boolean' && typeof right === 'boolean') return left === right ? 0 : left ? 1 : -1;
  if (left instanceof Uint8Array && right instanceof Uint8Array) {
    const length = Math.min(left.length, right.length);
    for (let index = 0; index < length; index += 1) {
      if (left[index] !== right[index]) return left[index]! < right[index]! ? -1 : 1;
    }
    return left.length === right.length ? 0 : left.length < right.length ? -1 : 1;
  }
  throw sqlError('HAVING comparisons require compatible scalar values');
}

function sqlAggregateValue(row: SqlGroupedRow, definition: SqlAggregateDefinition): SqlRuntimeValue {
  const state = row.aggregateStates.get(definition.id);
  if (state === undefined) throw new LanceError('INTERNAL_ERROR', 'SQL aggregation lost an aggregate state');
  if (definition.name === 'count') return state.count;
  if (!state.hasValue) return null;
  if (definition.resultLogicalType !== undefined) {
    const resultType = parseLanceDecimalType(definition.resultLogicalType);
    const argument = definition.argument;
    const inputType = argument?.kind === 'field' ? parseLanceDecimalType(argument.field.logicalType) : undefined;
    if (resultType === undefined || inputType === undefined || typeof state.total !== 'bigint') {
      throw new LanceError('INTERNAL_ERROR', 'SQL decimal aggregate lost its type or values');
    }
    let value = state.total;
    if (definition.name === 'avg') {
      const scaled = value * 10n ** BigInt(resultType.scale - inputType.scale);
      const quotient = scaled / state.count;
      const remainder = scaled % state.count;
      const magnitude = remainder < 0n ? -remainder : remainder;
      value = magnitude * 2n >= state.count ? quotient + (scaled < 0n ? -1n : 1n) : quotient;
    }
    const magnitude = value < 0n ? -value : value;
    if (magnitude >= 10n ** BigInt(resultType.precision)) {
      throw sqlError('decimal aggregate exceeds its result precision');
    }
    return value;
  }
  if (definition.name === 'avg') {
    const total = typeof state.total === 'bigint' ? Number(state.total) : state.total!;
    return total / Number(state.count);
  }
  if (definition.name === 'sum') return state.total ?? null;
  return state.extreme ?? null;
}

function addSqlGroupedRow(
  groups: Map<string, SqlGroupedRow>,
  plan: SqlGroupedPlan,
  valueForField: (sourceIndex: number, field: LanceDataset['manifest']['fields'][number]) => SqlRuntimeValue,
  ordinal: number,
): void {
  const groupValues = new Map<string, SqlRuntimeValue>();
  const keyValues = plan.groupFields.map((resolved) => {
    const value = valueForField(resolved.sourceIndex, resolved.field);
    groupValues.set(sqlRelationFieldKey(resolved), value);
    return sqlGroupHashValue(value);
  });
  const groupKey = JSON.stringify(keyValues);
  let row = groups.get(groupKey);
  if (row === undefined) {
    row = createSqlGroupedRow(plan, ordinal, groupValues);
    groups.set(groupKey, row);
  }
  for (const definition of plan.aggregates.values()) {
    const state = row.aggregateStates.get(definition.id)!;
    if (definition.name === 'count' && definition.argument === undefined) {
      state.count += 1n;
      state.hasValue = true;
      continue;
    }
    if (definition.argument === undefined) continue;
    const value = evaluateSqlExpressionFromField(definition.argument, valueForField);
    if (value === null) continue;
    if (definition.distinct) {
      const key = sqlGroupHashValue(value);
      if (state.distinctValues?.has(key)) continue;
      if (state.distinctValues === undefined) state.distinctValues = new Set();
      state.distinctValues.add(key);
    }
    if (definition.name === 'count') {
      state.count += 1n;
      state.hasValue = true;
      continue;
    }
    state.count += 1n;
    state.hasValue = true;
    if (definition.name === 'sum' || definition.name === 'avg') {
      if (definition.valueKind === 'decimal') {
        state.total = (state.total as bigint | undefined ?? 0n) + sqlIntegerValue(value);
      } else if (definition.name === 'avg' || definition.valueKind === 'float64') {
        const number = typeof value === 'bigint' ? Number(value) : Number(value);
        state.total = (state.total as number | undefined ?? 0) + number;
      } else {
        const total = (state.total as bigint | undefined ?? 0n) + sqlIntegerValue(value);
        state.total = sqlCheckedInteger(total, definition.valueKind as 'int64' | 'uint64');
      }
      continue;
    }
    if (!state.hasValue || state.extreme === undefined) {
      state.extreme = value;
    } else {
      const logicalType = definition.resultField?.field.logicalType;
      const comparison = logicalType === undefined
        ? compareSqlRuntimeValues(value, state.extreme)
        : compareSqlOrderValues(value, state.extreme, logicalType);
      if ((definition.name === 'min' && comparison < 0) ||
          (definition.name === 'max' && comparison > 0)) {
        state.extreme = value;
      }
    }
  }
}

function sqlGroupedExpressionValue(expression: ResolvedSqlExpression, row: SqlGroupedRow, plan: SqlGroupedPlan): SqlRuntimeValue {
  return evaluateSqlExpressionFromField(
    expression,
    (sourceIndex, field) => {
      const key = `${sourceIndex}:${field.id}`;
      if (!row.groupValues.has(key)) {
        throw new LanceError('INTERNAL_ERROR', 'SQL grouped expression references a missing grouping key');
      }
      return row.groupValues.get(key)!;
    },
    (aggregateId) => {
      const definition = plan.aggregates.get(aggregateId);
      if (definition === undefined) throw new LanceError('INTERNAL_ERROR', 'SQL grouped expression lost its aggregate');
      return sqlAggregateValue(row, definition);
    },
  );
}

function sqlExpressionLogicalType(
  expression: ResolvedSqlExpression,
  aggregates: ReadonlyMap<number, SqlAggregateDefinition>,
): string | undefined {
  if (expression.kind === 'field') return expression.field.logicalType;
  if (expression.kind === 'aggregate') {
    const definition = aggregates.get(expression.aggregateId);
    return definition?.resultLogicalType ?? definition?.resultField?.field.logicalType;
  }
  return undefined;
}

function sqlHavingLiteral(expression: ResolvedSqlExpression): SqlLiteral | undefined {
  if (expression.kind === 'literal') return expression.value;
  if (expression.kind !== 'unary') return undefined;
  const value = sqlHavingLiteral(expression.expression);
  if (value?.kind !== 'number' || expression.operator === '+') return value?.kind === 'number' ? value : undefined;
  return {
    kind: 'number',
    value: value.value.startsWith('-') ? value.value.slice(1) : `-${value.value.replace(/^\+/u, '')}`,
  };
}

function resolveSqlHavingComparison(
  left: ResolvedSqlExpression,
  right: ResolvedSqlExpression,
  aggregates: ReadonlyMap<number, SqlAggregateDefinition>,
): SqlHavingComparison | undefined {
  const leftType = sqlExpressionLogicalType(left, aggregates);
  const rightType = sqlExpressionLogicalType(right, aggregates);
  const leftLiteral = sqlHavingLiteral(left);
  const rightLiteral = sqlHavingLiteral(right);
  if (leftLiteral?.kind === 'null' || rightLiteral?.kind === 'null') return undefined;
  if (leftType !== undefined && rightLiteral !== undefined) {
    return { logicalType: leftType, rightValue: convertLiteral(rightLiteral, leftType) };
  }
  if (rightType !== undefined && leftLiteral !== undefined) {
    return { logicalType: rightType, leftValue: convertLiteral(leftLiteral, rightType) };
  }
  if (leftType !== undefined && rightType !== undefined) {
    if (leftType !== rightType) throw sqlError('field comparisons require matching types');
    return { logicalType: leftType };
  }
  for (const literal of [leftLiteral, rightLiteral]) {
    if (literal !== undefined) sqlLiteralValue(literal, sqlLiteralKind(literal));
  }
  const leftKind = left.kind === 'field' ? undefined : left.valueKind;
  const rightKind = right.kind === 'field' ? undefined : right.valueKind;
  if (leftKind === rightKind && leftKind !== undefined) return undefined;
  if (sqlExpressionNumericKind(left) !== undefined && sqlExpressionNumericKind(right) !== undefined) return undefined;
  throw sqlError('HAVING comparisons require compatible scalar values');
}

function sqlHavingOperandValue(
  expression: ResolvedSqlExpression,
  value: Exclude<LancePrimitiveValue, null> | undefined,
  row: SqlGroupedRow,
  plan: SqlGroupedPlan,
): SqlRuntimeValue {
  if (value !== undefined) return value;
  const result = sqlGroupedExpressionValue(expression, row, plan);
  const logicalType = sqlExpressionLogicalType(expression, plan.aggregates);
  return logicalType === undefined ? result : sqlPredicateLogicalValue(result, logicalType);
}

function sqlEvaluateHaving(
  having: ResolvedSqlHaving,
  row: SqlGroupedRow,
  plan: SqlGroupedPlan,
): boolean | null {
  if (having.kind === 'not') {
    const value = sqlEvaluateHaving(having.child, row, plan);
    return value === null ? null : !value;
  }
  if (having.kind === 'and' || having.kind === 'or') {
    const values = having.children.map((child) => sqlEvaluateHaving(child, row, plan));
    if (having.kind === 'and') {
      if (values.includes(false)) return false;
      return values.includes(null) ? null : true;
    }
    if (values.includes(true)) return true;
    return values.includes(null) ? null : false;
  }
  const left = sqlHavingOperandValue(having.left, having.comparison?.leftValue, row, plan);
  if (having.operator === 'isNull') return left === null;
  if (having.operator === 'isNotNull') return left !== null;
  const right = having.right === undefined ? null :
    sqlHavingOperandValue(having.right, having.comparison?.rightValue, row, plan);
  if (left === null || right === null) return null;
  const comparison = having.comparison === undefined
    ? compareSqlRuntimeValues(left, right)
    : sqlPredicateValueComparison(left as LancePrimitiveValue, right as LancePrimitiveValue, having.comparison.logicalType);
  if (comparison === undefined) return null;
  if (having.operator === 'eq') return comparison === 0;
  if (having.operator === 'neq') return comparison !== 0;
  if (having.operator === 'lt') return comparison < 0;
  if (having.operator === 'lte') return comparison <= 0;
  if (having.operator === 'gt') return comparison > 0;
  return comparison >= 0;
}

function sqlGroupedProjectionSchema(
  plan: SqlGroupedPlan,
  aggregates: ReadonlyMap<number, SqlAggregateDefinition>,
  inputs: readonly SqlMaterializedRelation[],
  leftJoin: boolean,
): ArrowSchema {
  const fields = plan.projections.map((projection) => {
    const expression = projection.expression;
    let source: ResolvedSqlRelationField | undefined;
    if (expression.kind === 'field') source = { sourceIndex: expression.sourceIndex, field: expression.field };
    else if (expression.kind === 'aggregate') {
      const definition = aggregates.get(expression.aggregateId);
      source = definition?.resultField;
      if (definition?.resultLogicalType !== undefined) {
        const decimal = parseLanceDecimalType(definition.resultLogicalType);
        if (decimal === undefined) throw new LanceError('INTERNAL_ERROR', 'SQL decimal output has an invalid type');
        return new ArrowField(projection.name, new Decimal(decimal.scale, decimal.precision, decimal.bitWidth), expression.nullable);
      }
    }
    if (source !== undefined) {
      const input = inputs[source.sourceIndex];
      const sourceField = input?.schema.fields[input.fieldIds.indexOf(source.field.id)];
      if (sourceField === undefined) {
        throw new LanceError('INTERNAL_ERROR', 'SQL grouped projection schema is missing an input field');
      }
      const nullable = sourceField.nullable || expression.nullable ||
        (leftJoin && source.sourceIndex === 1);
      return new ArrowField(projection.name, sourceField.type, nullable, sourceField.metadata ?? undefined);
    }
    return new ArrowField(
      projection.name,
      sqlArrowType(sqlExpressionOutputKind(expression)),
      expression.nullable,
    );
  });
  return new ArrowSchema(fields, inputs.length === 1 ? inputs[0]!.schema.metadata ?? undefined : undefined);
}

function makeSqlGroupedTable(
  groups: readonly SqlGroupedRow[],
  plan: SqlGroupedPlan,
  inputs: readonly SqlMaterializedRelation[],
  leftJoin: boolean,
  offset: number,
  limit: number | undefined,
): ArrowTable {
  const schema = sqlGroupedProjectionSchema(plan, plan.aggregates, inputs, leftJoin);
  let rows = plan.having === undefined
    ? [...groups]
    : groups.filter((row) => sqlEvaluateHaving(plan.having!, row, plan) === true);
  if (plan.orderBy.length > 0) {
    rows.sort((left, right) => {
      for (const item of plan.orderBy) {
        const leftValue = sqlGroupedExpressionValue(item.expression, left, plan);
        const rightValue = sqlGroupedExpressionValue(item.expression, right, plan);
        let comparison: number;
        if (leftValue === null || rightValue === null) {
          const nullsFirst = item.nullsFirst ?? item.direction === 'desc';
          comparison = leftValue === rightValue ? 0 : leftValue === null
            ? (nullsFirst ? -1 : 1)
            : (nullsFirst ? 1 : -1);
        } else {
          comparison = compareSqlOrderValues(leftValue, rightValue, item.logicalType);
          if (item.direction === 'desc') comparison = -comparison;
        }
        if (comparison !== 0) return comparison;
      }
      return left.ordinal - right.ordinal;
    });
  }
  const start = Math.min(offset, rows.length);
  const available = rows.length - start;
  const count = limit === undefined ? available : Math.min(available, limit);
  rows = rows.slice(start, start + count);
  if (rows.length === 0) return new ArrowTable(schema, []);
  const vectors = plan.projections.map((projection, index) => {
    const values = rows.map((row) => sqlGroupedExpressionValue(projection.expression, row, plan));
    return sqlOutputVector(values, schema.fields[index]!.type, sqlExpressionLogicalType(projection.expression, plan.aggregates));
  });
  const children = vectors.map((vector) => {
    const data = vector.data[0];
    if (data === undefined || vector.data.length !== 1 || data.length !== rows.length) {
      throw new LanceError('INTERNAL_ERROR', 'SQL grouped output columns do not align with result rows');
    }
    return data;
  });
  const batch = new RecordBatch(schema, makeData({
    type: new Struct([...schema.fields]),
    length: rows.length,
    nullCount: 0,
    children,
  }));
  return new ArrowTable(schema, [batch]);
}

function collectSqlGroupedPlanFields(
  plan: SqlGroupedPlan,
  fieldsBySource: readonly [Map<number, LanceDataset['manifest']['fields'][number]>,
    Map<number, LanceDataset['manifest']['fields'][number]>],
): void {
  for (const field of plan.groupFields) fieldsBySource[field.sourceIndex]!.set(field.field.id, field.field);
  for (const item of plan.orderBy) collectSqlJoinExpressionFields(item.expression, fieldsBySource);
  for (const projection of plan.projections) collectSqlJoinExpressionFields(projection.expression, fieldsBySource);
  for (const definition of plan.aggregates.values()) {
    if (definition.argument !== undefined) collectSqlJoinExpressionFields(definition.argument, fieldsBySource);
  }
  const collectHaving = (having: ResolvedSqlHaving): void => {
    if (having.kind === 'and' || having.kind === 'or') having.children.forEach(collectHaving);
    else if (having.kind === 'not') collectHaving(having.child);
    else {
      collectSqlJoinExpressionFields(having.left, fieldsBySource);
      if (having.right !== undefined) collectSqlJoinExpressionFields(having.right, fieldsBySource);
    }
  };
  if (plan.having !== undefined) collectHaving(plan.having);
}

interface BoundSqlWhere {
  readonly where?: SqlWhere;
  readonly correlated: boolean;
}

interface SqlScalarSubqueryResult {
  readonly logicalType: string;
  readonly value: LancePrimitiveValue;
}

function sqlComparisonTruth(
  operator: 'eq' | 'neq' | 'lt' | 'lte' | 'gt' | 'gte',
  comparison: number,
): boolean {
  if (operator === 'eq') return comparison === 0;
  if (operator === 'neq') return comparison !== 0;
  if (operator === 'lt') return comparison < 0;
  if (operator === 'lte') return comparison <= 0;
  if (operator === 'gt') return comparison > 0;
  return comparison >= 0;
}

/** Executes local SQL queries against registered Lance datasets. */
export class LanceQueryEngine {
  private readonly tables = new Map<string, LanceDataset>();
  private readonly defaultBatchSize: number;
  private readonly scalarSubqueryCache = new WeakMap<ParsedSelect, Promise<SqlScalarSubqueryResult>>();

  constructor(options: LanceQueryEngineOptions = {}) {
    const defaultBatchSize = options.batchSize ?? 1024;
    if (!Number.isSafeInteger(defaultBatchSize) || defaultBatchSize < 1) {
      throw new LanceError('INVALID_ARGUMENT', 'SQL query batch size must be a positive safe integer');
    }
    this.defaultBatchSize = defaultBatchSize;
  }

  registerTable(name: string, dataset: LanceDataset): this {
    if (typeof name !== 'string' || name.trim().length === 0 || name !== name.trim() ||
        /[\u0000-\u001f]/u.test(name)) {
      throw new LanceError('INVALID_ARGUMENT', 'SQL table names must be non-empty and contain no control characters');
    }
    if ([...this.tables.keys()].some((registered) => registered.toLowerCase() === name.toLowerCase())) {
      throw new LanceError('INVALID_ARGUMENT', `SQL table ${JSON.stringify(name)} is already registered`);
    }
    this.tables.set(name, dataset);
    return this;
  }

  unregisterTable(name: string): boolean {
    if (this.tables.delete(name)) return true;
    const registeredName = [...this.tables.keys()].find((candidate) => candidate.toLowerCase() === name.toLowerCase());
    return registeredName === undefined ? false : this.tables.delete(registeredName);
  }

  private findRegisteredTable(name: string): LanceDataset | undefined {
    return this.tables.get(name) ?? [...this.tables.entries()]
      .find(([registered]) => registered.toLowerCase() === name.toLowerCase())?.[1];
  }

  private relationsForQuery(query: ParsedSelect): readonly SqlRelation[] {
    const dataset = this.findRegisteredTable(query.tableName);
    if (dataset === undefined) throw sqlError(`references unregistered table ${JSON.stringify(query.tableName)}`);
    const first: SqlRelation = {
      tableName: query.tableName,
      ...(query.tableAlias === undefined ? {} : { tableAlias: query.tableAlias }),
      dataset,
    };
    if (query.join === undefined) return [first];
    const rightDataset = this.findRegisteredTable(query.join.tableName);
    if (rightDataset === undefined) {
      throw sqlError(`references unregistered table ${JSON.stringify(query.join.tableName)}`);
    }
    return [first, {
      tableName: query.join.tableName,
      ...(query.join.tableAlias === undefined ? {} : { tableAlias: query.join.tableAlias }),
      dataset: rightDataset,
    }];
  }

  private collectRowAwareFields(
    where: SqlWhere | undefined,
    relations: readonly SqlRelation[],
    fieldsBySource: readonly Map<number, LanceDataset['manifest']['fields'][number]>[],
  ): void {
    const collect = (reference: SqlFieldReference, scopes: readonly (readonly SqlRelation[])[]): void => {
      for (const scope of scopes) {
        const resolved = tryResolveRelationField(reference, scope);
        if (resolved === undefined) continue;
        if (scope === relations) fieldsBySource[resolved.sourceIndex]!.set(resolved.field.id, resolved.field);
        return;
      }
      throw sqlError('references unknown field ' + JSON.stringify(reference.parts.join('.')));
    };
    const visit = (node: SqlWhere | undefined, scopes: readonly (readonly SqlRelation[])[]): void => {
      if (node === undefined || node.kind === 'constant') return;
      if (node.kind === 'and' || node.kind === 'or') {
        for (const child of node.children) visit(child, scopes);
      } else if (node.kind === 'not') visit(node.child, scopes);
      else if (node.kind === 'fieldComparison') {
        collect(node.left, scopes);
        collect(node.right, scopes);
      } else if (node.kind === 'exists') {
        visit(node.query.where, [this.relationsForQuery(node.query), ...scopes]);
      } else {
        collect(node.field, scopes);
        if (node.kind === 'scalarQuery' || (node.kind === 'predicate' && node.operator === 'inQuery')) {
          visit(node.query.where, [this.relationsForQuery(node.query), ...scopes]);
        }
      }
    };
    visit(where, [relations]);
  }

  private async sqlWhereTruth(
    where: SqlWhere | undefined,
    relations: readonly SqlRelation[],
    valueForField: (sourceIndex: number, field: LanceDataset['manifest']['fields'][number]) => SqlRuntimeValue,
    options: LanceQueryOptions,
    existsCache: Map<ParsedSelect, Promise<boolean>>,
  ): Promise<SqlTruthValue> {
    if (where === undefined) return true;
    if (where.kind === 'constant') return where.value;
    if (where.kind === 'not') {
      const value = await this.sqlWhereTruth(where.child, relations, valueForField, options, existsCache);
      return value === undefined ? undefined : !value;
    }
    if (where.kind === 'and' || where.kind === 'or') {
      let unknown = false;
      for (const child of where.children) {
        const value = await this.sqlWhereTruth(child, relations, valueForField, options, existsCache);
        if (where.kind === 'and' && value === false) return false;
        if (where.kind === 'or' && value === true) return true;
        if (value === undefined) unknown = true;
      }
      if (unknown) return undefined;
      return where.kind === 'and';
    }
    if (where.kind === 'exists') {
      return this.sqlExistsMatches(where.query, relations, valueForField, options, existsCache);
    }
    if (where.kind === 'scalarQuery') {
      const scalar = await this.sqlScalarSubqueryValue(
        where.query,
        relations,
        valueForField,
        options,
        existsCache,
      );
      return this.sqlWhereTruth({
        kind: 'rawPredicate',
        field: where.field,
        operator: where.operator,
        logicalType: scalar.logicalType,
        value: scalar.value,
      }, relations, valueForField, options, existsCache);
    }
    if (where.kind === 'fieldComparison') {
      const left = resolveRelationField(where.left, relations);
      const right = resolveRelationField(where.right, relations);
      if (!isSqlSortableField(left.field) || !isSqlSortableField(right.field)) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'SQL field comparisons require top-level scalar fields');
      }
      if (left.field.logicalType !== right.field.logicalType) {
        throw sqlError('field comparisons require matching types');
      }
      const leftValue = sqlPredicateLogicalValue(valueForField(left.sourceIndex, left.field), left.field.logicalType);
      const rightValue = sqlPredicateLogicalValue(valueForField(right.sourceIndex, right.field), right.field.logicalType);
      if (leftValue === null || rightValue === null) return undefined;
      const comparison = sqlPredicateValueComparison(
        leftValue as LancePrimitiveValue,
        rightValue as LancePrimitiveValue,
        left.field.logicalType,
      );
      return comparison === undefined ? undefined : sqlComparisonTruth(where.operator, comparison);
    }

    const resolvedById = new Map<number, ResolvedSqlRelationField>();
    const idsByField = new Map<string, number>();
    const expression = toPredicateExpression(where, (reference) => {
      const resolved = resolveRelationField(reference, relations);
      const key = sqlRelationFieldKey(resolved);
      let fieldId = idsByField.get(key);
      if (fieldId === undefined) {
        fieldId = idsByField.size;
        idsByField.set(key, fieldId);
        resolvedById.set(fieldId, resolved);
      }
      return { fieldId, logicalType: resolved.field.logicalType };
    });
    return sqlPredicateExpressionTruth(
      expression,
      (fieldId) => {
        const resolved = resolvedById.get(fieldId);
        if (resolved === undefined) throw new LanceError('INTERNAL_ERROR', 'SQL row filter lost a resolved field');
        return sqlPredicateLogicalValue(
          valueForField(resolved.sourceIndex, resolved.field),
          resolved.field.logicalType,
        ) as LancePrimitiveValue;
      },
      (fieldId) => {
        const resolved = resolvedById.get(fieldId);
        if (resolved === undefined) throw new LanceError('INTERNAL_ERROR', 'SQL row filter lost a resolved field');
        return resolved.field.logicalType;
      },
    );
  }

  private async bindCorrelatedWhere(
    where: SqlWhere | undefined,
    innerRelations: readonly SqlRelation[],
    outerRelations: readonly SqlRelation[],
    valueForOuterField: (sourceIndex: number, field: LanceDataset['manifest']['fields'][number]) => SqlRuntimeValue,
    options: LanceQueryOptions,
    existsCache: Map<ParsedSelect, Promise<boolean>>,
  ): Promise<BoundSqlWhere> {
    if (where === undefined) return { correlated: false };
    if (where.kind === 'and' || where.kind === 'or') {
      const children = await Promise.all(where.children.map((child) =>
        this.bindCorrelatedWhere(child, innerRelations, outerRelations, valueForOuterField, options, existsCache)));
      return {
        where: { kind: where.kind, children: children.map((child) => child.where!) },
        correlated: children.some((child) => child.correlated),
      };
    }
    if (where.kind === 'not') {
      const child = await this.bindCorrelatedWhere(
        where.child,
        innerRelations,
        outerRelations,
        valueForOuterField,
        options,
        existsCache,
      );
      return { where: { kind: 'not', child: child.where! }, correlated: child.correlated };
    }
    if (where.kind === 'constant' || where.kind === 'exists' || where.kind === 'scalarQuery') {
      return { where, correlated: false };
    }
    if (where.kind === 'fieldComparison') {
      const leftInner = tryResolveRelationField(where.left, innerRelations, outerRelations);
      const rightInner = tryResolveRelationField(where.right, innerRelations, outerRelations);
      if (leftInner !== undefined && rightInner !== undefined) return { where, correlated: false };
      if (leftInner !== undefined) {
        const outerRight = tryResolveRelationField(where.right, outerRelations);
        if (outerRight === undefined) throw sqlError('correlated comparison references an unknown outer field');
        if (leftInner.field.logicalType !== outerRight.field.logicalType) {
          throw sqlError('correlated field comparisons require matching types');
        }
        const value = sqlPredicateLogicalValue(
          valueForOuterField(outerRight.sourceIndex, outerRight.field),
          outerRight.field.logicalType,
        ) as LancePrimitiveValue;
        return {
          where: {
            kind: 'rawPredicate',
            field: where.left,
            operator: where.operator,
            logicalType: leftInner.field.logicalType,
            value,
          },
          correlated: true,
        };
      }
      if (rightInner !== undefined) {
        const outerLeft = tryResolveRelationField(where.left, outerRelations);
        if (outerLeft === undefined) throw sqlError('correlated comparison references an unknown outer field');
        if (rightInner.field.logicalType !== outerLeft.field.logicalType) {
          throw sqlError('correlated field comparisons require matching types');
        }
        const value = sqlPredicateLogicalValue(
          valueForOuterField(outerLeft.sourceIndex, outerLeft.field),
          outerLeft.field.logicalType,
        ) as LancePrimitiveValue;
        return {
          where: {
            kind: 'rawPredicate',
            field: where.right,
            operator: inverseSqlComparison(where.operator),
            logicalType: rightInner.field.logicalType,
            value,
          },
          correlated: true,
        };
      }
      const outerLeft = tryResolveRelationField(where.left, outerRelations);
      const outerRight = tryResolveRelationField(where.right, outerRelations);
      if (outerLeft === undefined || outerRight === undefined) {
        throw sqlError('correlated comparison references an unknown field');
      }
      if (outerLeft.field.logicalType !== outerRight.field.logicalType) {
        throw sqlError('correlated field comparisons require matching types');
      }
      const leftValue = sqlPredicateLogicalValue(
        valueForOuterField(outerLeft.sourceIndex, outerLeft.field),
        outerLeft.field.logicalType,
      );
      const rightValue = sqlPredicateLogicalValue(
        valueForOuterField(outerRight.sourceIndex, outerRight.field),
        outerRight.field.logicalType,
      );
      const value = leftValue === null || rightValue === null
        ? undefined
        : sqlPredicateValueComparison(
          leftValue as LancePrimitiveValue,
          rightValue as LancePrimitiveValue,
          outerLeft.field.logicalType,
        );
      return {
        where: { kind: 'constant', value: value === undefined ? undefined : sqlComparisonTruth(where.operator, value) },
        correlated: true,
      };
    }
    if (where.kind === 'rawPredicate' || where.kind === 'predicate') {
      const innerField = tryResolveRelationField(where.field, innerRelations, outerRelations);
      if (innerField !== undefined) return { where, correlated: false };
      const outerField = tryResolveRelationField(where.field, outerRelations);
      if (outerField === undefined) throw sqlError('correlated predicate references an unknown field');
      let outerPredicate: SqlWhere = where;
      if (where.kind === 'predicate' && where.operator === 'inQuery') {
        const outerRelation = outerRelations[0];
        if (outerRelation === undefined) {
          throw new LanceError('INTERNAL_ERROR', 'Correlated SQL predicate has no outer relation');
        }
        const resolvedQuery = await this.resolveSqlSubqueries({
          columns: [{
            kind: 'expression',
            expression: { kind: 'literal', value: { kind: 'number', value: '1' } },
            source: '1',
          }],
          tableName: outerRelation.tableName,
          ...(outerRelation.tableAlias === undefined ? {} : { tableAlias: outerRelation.tableAlias }),
          where,
          offset: 0,
        }, options);
        if (resolvedQuery.where === undefined) {
          throw new LanceError('INTERNAL_ERROR', 'Correlated SQL IN condition was lost during resolution');
        }
        outerPredicate = resolvedQuery.where;
      }
      const truth = await this.sqlWhereTruth(
        outerPredicate,
        outerRelations,
        valueForOuterField,
        options,
        existsCache,
      );
      return { where: { kind: 'constant', value: truth }, correlated: true };
    }
    throw new LanceError('INTERNAL_ERROR', 'SQL subquery condition could not be bound');
  }

  private async sqlExistsMatches(
    query: ParsedSelect,
    outerRelations: readonly SqlRelation[],
    valueForOuterField: (sourceIndex: number, field: LanceDataset['manifest']['fields'][number]) => SqlRuntimeValue,
    options: LanceQueryOptions,
    existsCache: Map<ParsedSelect, Promise<boolean>>,
  ): Promise<boolean> {
    const innerRelations = this.relationsForQuery(query);
    const bound = await this.bindCorrelatedWhere(
      query.where,
      innerRelations,
      outerRelations,
      valueForOuterField,
      options,
      existsCache,
    );
    if (!bound.correlated) {
      const cached = existsCache.get(query);
      if (cached !== undefined) return cached;
    }
    const run = async (): Promise<boolean> => {
      options.signal?.throwIfAborted();
      const { where: _queryWhere, ...queryWithoutWhere } = query;
      const queryToResolve: ParsedSelect = {
        ...queryWithoutWhere,
        ...(bound.where === undefined ? {} : { where: bound.where }),
      };
      const resolvedQuery = await this.resolveSqlSubqueries(queryToResolve, options);
      const limit = resolvedQuery.limit === undefined ? 1 : Math.min(1, resolvedQuery.limit);
      const existsQuery: ParsedSelect = {
        ...resolvedQuery,
        limit,
        ...(sqlQueryContainsAggregate(resolvedQuery) ? {} : {
          columns: [{
            kind: 'expression' as const,
            expression: { kind: 'literal' as const, value: { kind: 'number' as const, value: '1' } },
            source: '1',
          }],
        }),
      };
      const result = await this.queryParsed(existsQuery, options);
      return result.batches.some((batch) => batch.numRows > 0);
    };
    if (bound.correlated) return run();
    const promise = run().catch((error: unknown) => {
      existsCache.delete(query);
      throw error;
    });
    existsCache.set(query, promise);
    return promise;
  }

  private async sqlScalarSubqueryValue(
    query: ParsedSelect,
    outerRelations: readonly SqlRelation[],
    valueForOuterField: (sourceIndex: number, field: LanceDataset['manifest']['fields'][number]) => SqlRuntimeValue,
    options: LanceQueryOptions,
    existsCache: Map<ParsedSelect, Promise<boolean>>,
  ): Promise<SqlScalarSubqueryResult> {
    const selectedField = this.sqlScalarSubqueryField(query);
    const innerRelations = this.relationsForQuery(query);
    const bound = await this.bindCorrelatedWhere(
      query.where,
      innerRelations,
      outerRelations,
      valueForOuterField,
      options,
      existsCache,
    );
    if (!bound.correlated) {
      const cached = this.scalarSubqueryCache.get(query);
      if (cached !== undefined) return cached;
    }

    const run = async (): Promise<SqlScalarSubqueryResult> => {
      options.signal?.throwIfAborted();
      const { where: _queryWhere, ...queryWithoutWhere } = query;
      const queryToRun: ParsedSelect = {
        ...queryWithoutWhere,
        ...(bound.where === undefined ? {} : { where: bound.where }),
      };
      const result = await this.queryParsed(queryToRun, options);
      if (result.schema.fields.length !== 1) {
        throw new LanceError('INTERNAL_ERROR', 'SQL scalar subquery returned more than one column');
      }
      let resultCount = 0;
      let scalarValue: LancePrimitiveValue = null;
      for (const batch of result.batches) {
        options.signal?.throwIfAborted();
        const vector = batch.getChildAt(0);
        if (vector === null && batch.numRows > 0) {
          throw new LanceError('CORRUPT_FILE', 'SQL scalar subquery result is missing its selected field');
        }
        for (let row = 0; row < batch.numRows; row += 1) {
          resultCount += 1;
          if (resultCount > 1) throw sqlError('scalar subquery returned more than one row');
          scalarValue = sqlSubqueryPredicateValue(
            vector as ArrowVector<ArrowDataType>,
            row,
            selectedField.field.logicalType,
          );
        }
      }
      return { logicalType: selectedField.field.logicalType, value: scalarValue };
    };

    if (bound.correlated) return run();
    const promise = run().catch((error: unknown) => {
      this.scalarSubqueryCache.delete(query);
      throw error;
    });
    this.scalarSubqueryCache.set(query, promise);
    return promise;
  }

  private sqlScalarSubqueryField(query: ParsedSelect): ResolvedSqlRelationField {
    const selection = query.columns[0];
    if (query.columns.length !== 1 || selection?.kind !== 'expression' ||
        selection.expression.kind !== 'field' || query.join !== undefined ||
        query.groupBy !== undefined || query.having !== undefined || sqlQueryContainsAggregate(query)) {
      throw new LanceError(
        'UNSUPPORTED_FEATURE',
        'SQL scalar subqueries require one top-level scalar field projection from a single table',
      );
    }
    const innerRelations = this.relationsForQuery(query);
    const selectedField = resolveRelationField(selection.expression.reference, innerRelations);
    if (!isSqlSortableField(selectedField.field)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'SQL scalar subqueries require a top-level scalar field');
    }
    return selectedField;
  }

  private async resolveSqlSubqueries(query: ParsedSelect, options: LanceQueryOptions): Promise<ParsedSelect> {
    if (query.where === undefined) return query;
    const resolveWhere = async (where: SqlWhere): Promise<SqlWhere> => {
      if (where.kind === 'and' || where.kind === 'or') {
        return { kind: where.kind, children: await Promise.all(where.children.map(resolveWhere)) };
      }
      if (where.kind === 'not') return { kind: 'not', child: await resolveWhere(where.child) };
      if (where.kind === 'exists') {
        const inner = where.query;
        const comparison = inner.where;
        if (comparison?.kind === 'fieldComparison' && comparison.operator === 'eq' &&
            inner.join === undefined && inner.groupBy === undefined && inner.having === undefined &&
            inner.limit === undefined && inner.offset === 0 && !sqlQueryContainsAggregate(inner)) {
          const innerRelations = this.relationsForQuery(inner);
          const outerRelations = this.relationsForQuery(query);
          const leftInner = tryResolveRelationField(comparison.left, innerRelations);
          const rightInner = tryResolveRelationField(comparison.right, innerRelations);
          const innerReference = leftInner === undefined && rightInner !== undefined ? comparison.right
            : rightInner === undefined && leftInner !== undefined ? comparison.left : undefined;
          const outerReference = innerReference === comparison.left ? comparison.right : comparison.left;
          const outerField = innerReference === undefined ? undefined : tryResolveRelationField(outerReference, outerRelations);
          const innerField = leftInner ?? rightInner;
          if (innerReference !== undefined && outerField !== undefined && innerField !== undefined &&
              innerField.field.logicalType === outerField.field.logicalType && isSqlSortableField(innerField.field)) {
            const semiJoin: SqlWhere = {
              kind: 'predicate', field: outerReference, operator: 'inQuery',
              query: {
                ...inner,
                columns: [{ kind: 'expression', expression: { kind: 'field', reference: innerReference },
                  source: innerReference.parts.join('.') }],
                where: { kind: 'predicate', field: innerReference, operator: 'isNotNull' },
              },
            };
            return resolveWhere({ kind: 'and', children: [
              { kind: 'predicate', field: outerReference, operator: 'isNotNull' }, semiJoin,
            ] });
          }
        }
        return { kind: 'exists', query: await this.resolveSqlSubqueries(where.query, options) };
      }
      if (where.kind === 'scalarQuery') {
        this.sqlScalarSubqueryField(where.query);
        return {
          kind: 'scalarQuery',
          field: where.field,
          operator: where.operator,
          query: await this.resolveSqlSubqueries(where.query, options),
        };
      }
      if (where.kind !== 'predicate' || where.operator !== 'inQuery') return where;
      const subquery = where.query;
      const selection = subquery.columns[0];
      if (subquery.columns.length !== 1 || selection?.kind !== 'expression' ||
          selection.expression.kind !== 'field' || subquery.join !== undefined ||
          subquery.groupBy !== undefined || subquery.having !== undefined || sqlQueryContainsAggregate(subquery)) {
        throw new LanceError(
          'UNSUPPORTED_FEATURE',
          'SQL IN subqueries require one top-level scalar field projection from a single table',
        );
      }
      const dataset = this.tables.get(subquery.tableName) ?? [...this.tables.entries()]
        .find(([name]) => name.toLowerCase() === subquery.tableName.toLowerCase())?.[1];
      if (dataset === undefined) {
        throw sqlError(`subquery references unregistered table ${JSON.stringify(subquery.tableName)}`);
      }
      const field = resolveReference(
        selection.expression.reference,
        subquery.tableName,
        subquery.tableAlias,
        dataset.schema,
      );
      if (!isSqlSortableField(field)) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'SQL IN subqueries require a top-level scalar field');
      }
      const result = await this.queryParsed(subquery, options);
      if (result.schema.fields.length !== 1) {
        throw new LanceError('INTERNAL_ERROR', 'SQL IN subquery returned more than one column');
      }
      const values: LancePrimitiveValue[] = [];
      for (const batch of result.batches) {
        options.signal?.throwIfAborted();
        const vector = batch.getChildAt(0);
        if (vector === null) throw new LanceError('CORRUPT_FILE', 'SQL IN subquery result is missing its selected field');
        for (let row = 0; row < batch.numRows; row += 1) {
          values.push(sqlSubqueryPredicateValue(vector as ArrowVector<ArrowDataType>, row, field.logicalType));
        }
      }
      return { kind: 'predicate', field: where.field, operator: 'inValues', logicalType: field.logicalType, values };
    };
    return { ...query, where: await resolveWhere(query.where) };
  }

  private async queryGroupedSingle(
    query: ParsedSelect,
    dataset: LanceDataset,
    batchSize: number,
    options: LanceQueryOptions,
  ): Promise<ArrowTable> {
    const relation: SqlRelation = {
      tableName: query.tableName,
      ...(query.tableAlias === undefined ? {} : { tableAlias: query.tableAlias }),
      dataset,
    };
    const plan = buildSqlGroupedPlan(query, [relation]);
    const rowAwareWhere = sqlWhereNeedsInMemoryEvaluation(query.where);
    const fieldsBySource: [Map<number, LanceDataset['manifest']['fields'][number]>,
      Map<number, LanceDataset['manifest']['fields'][number]>] = [new Map(), new Map()];
    collectSqlGroupedPlanFields(plan, fieldsBySource);
    if (rowAwareWhere) {
      this.collectRowAwareFields(query.where, [relation], fieldsBySource);
    }
    let fieldIds = [...fieldsBySource[0].keys()];
    if (fieldIds.length === 0) {
      const rowCarrier = dataset.schema.find((field) => field.parentId === -1 && field.id >= 0);
      if (rowCarrier === undefined) throw sqlError('requires at least one table field for a constant projection');
      fieldIds = [rowCarrier.id];
    }
    const empty = await dataset.take(
      [],
      fieldIds,
      options.signal === undefined ? {} : { signal: options.signal },
    );
    const input: SqlMaterializedRelation = { schema: empty.schema, fieldIds, rows: [] };
    const filter = query.where === undefined || rowAwareWhere
      ? undefined
      : toPredicateExpression(query.where, (reference) => {
        const field = resolveReference(reference, query.tableName, query.tableAlias, dataset.schema);
        return { fieldId: field.id, logicalType: field.logicalType };
      });
    const groups = new Map<string, SqlGroupedRow>();
    const existsCache = new Map<ParsedSelect, Promise<boolean>>();
    if (query.limit !== 0) ensureSqlUngroupedRow(groups, plan);
    if (query.limit !== 0) {
      const scanOptions = {
        batchSize,
        ...(filter === undefined ? {} : { filter }),
        ...(options.signal === undefined ? {} : { signal: options.signal }),
      };
      let ordinal = 0;
      for await (const batch of dataset.scanBatches(fieldIds, scanOptions)) {
        options.signal?.throwIfAborted();
        const vectors = sqlInputVectors(batch, fieldIds);
        for (let row = 0; row < batch.numRows; row += 1) {
          const valueForField = (sourceIndex: number, field: LanceDataset['manifest']['fields'][number]) => {
            if (sourceIndex !== 0) {
              throw new LanceError('INTERNAL_ERROR', 'Single-table SQL filter resolved a joined field');
            }
            const vector = vectors.get(field.id);
            if (vector === undefined) throw new LanceError('INTERNAL_ERROR', 'SQL filter is missing an input field');
            return isSqlSortableField(field)
              ? sqlOrderValue(vector, row, field.logicalType)
              : vector.get(row) as SqlRuntimeValue ?? null;
          };
          if (rowAwareWhere && await this.sqlWhereTruth(
            query.where,
            [relation],
            valueForField,
            options,
            existsCache,
          ) !== true) continue;
          addSqlGroupedRow(groups, plan, (sourceIndex, field) => {
            return valueForField(sourceIndex, field);
          }, ordinal++);
        }
      }
    }
    options.signal?.throwIfAborted();
    return makeSqlGroupedTable(
      [...groups.values()],
      plan,
      [input],
      false,
      query.offset,
      query.limit,
    );
  }

  private async queryGroupedJoined(
    query: ParsedSelect,
    relations: readonly [SqlRelation, SqlRelation],
    batchSize: number,
    options: LanceQueryOptions,
  ): Promise<ArrowTable> {
    const join = query.join;
    if (join === undefined) throw new LanceError('INTERNAL_ERROR', 'Grouped join plan has no join clause');
    const firstKey = resolveRelationField(join.leftKey, relations);
    const secondKey = resolveRelationField(join.rightKey, relations);
    if (firstKey.sourceIndex === secondKey.sourceIndex) {
      throw sqlError('JOIN ON must compare fields from both tables');
    }
    const leftKey = firstKey.sourceIndex === 0 ? firstKey : secondKey;
    const rightKey = firstKey.sourceIndex === 1 ? firstKey : secondKey;
    if (!isSqlSortableField(leftKey.field) || !isSqlSortableField(rightKey.field)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'SQL equality joins require top-level scalar key fields');
    }
    if (leftKey.field.logicalType !== rightKey.field.logicalType) {
      throw sqlError('JOIN key fields must have matching types');
    }
    const plan = buildSqlGroupedPlan(query, relations);
    const rowAwareWhere = sqlWhereNeedsInMemoryEvaluation(query.where);
    const fieldsBySource: [
      Map<number, LanceDataset['manifest']['fields'][number]>,
      Map<number, LanceDataset['manifest']['fields'][number]>,
    ] = [new Map(), new Map()];
    fieldsBySource[leftKey.sourceIndex]!.set(leftKey.field.id, leftKey.field);
    fieldsBySource[rightKey.sourceIndex]!.set(rightKey.field.id, rightKey.field);
    collectSqlGroupedPlanFields(plan, fieldsBySource);
    if (rowAwareWhere) {
      this.collectRowAwareFields(query.where, relations, fieldsBySource);
    }
    const predicatePlan = rowAwareWhere ? undefined : makeSqlJoinPredicatePlan(query.where, relations);
    if (predicatePlan !== undefined) {
      for (const resolved of predicatePlan.fieldsById.values()) {
        fieldsBySource[resolved.sourceIndex]!.set(resolved.field.id, resolved.field);
      }
    }
    const fieldIdsBySource: [number[], number[]] = [
      [...fieldsBySource[0].keys()],
      [...fieldsBySource[1].keys()],
    ];
    if (query.limit === 0) {
      const [leftEmpty, rightEmpty] = await Promise.all([
        relations[0].dataset.take(
          [],
          fieldIdsBySource[0],
          options.signal === undefined ? {} : { signal: options.signal },
        ),
        relations[1].dataset.take(
          [],
          fieldIdsBySource[1],
          options.signal === undefined ? {} : { signal: options.signal },
        ),
      ]);
      return makeSqlGroupedTable([], plan, [
        { schema: leftEmpty.schema, fieldIds: fieldIdsBySource[0], rows: [] },
        { schema: rightEmpty.schema, fieldIds: fieldIdsBySource[1], rows: [] },
      ], join.kind === 'left', query.offset, query.limit);
    }
    const [leftInput, rightInput] = await Promise.all([
      materializeSqlRelation(relations[0], fieldIdsBySource[0], batchSize, options),
      materializeSqlRelation(relations[1], fieldIdsBySource[1], batchSize, options),
    ]);
    options.signal?.throwIfAborted();
    const keyType = leftKey.field.logicalType;
    const rightRowsByKey = new Map<string, {
      readonly row: SqlMaterializedRelation['rows'][number];
      readonly index: number;
      readonly key: LancePrimitiveValue;
    }[]>();
    for (let index = 0; index < rightInput.rows.length; index += 1) {
      const row = rightInput.rows[index]!;
      const key = row.values.get(rightKey.field.id) as LancePrimitiveValue;
      const hash = sqlJoinHashKey(key);
      if (hash === undefined) continue;
      const bucket = rightRowsByKey.get(hash);
      const entry = { row, index, key };
      if (bucket === undefined) rightRowsByKey.set(hash, [entry]);
      else bucket.push(entry);
    }
    const groups = new Map<string, SqlGroupedRow>();
    ensureSqlUngroupedRow(groups, plan);
    const existsCache = new Map<ParsedSelect, Promise<boolean>>();
    const whereMatches = async (row: SqlJoinedRow): Promise<boolean> => {
      if (!rowAwareWhere) return sqlJoinedPredicateMatches(predicatePlan, row);
      return await this.sqlWhereTruth(query.where, relations, (sourceIndex, field) => {
        const sourceRow = sourceIndex === 0 ? row.left : row.right;
        return (sourceRow?.values.get(field.id) ?? null) as SqlRuntimeValue;
      }, options, existsCache) === true;
    };
    let ordinal = 0;
    for (let leftIndex = 0; leftIndex < leftInput.rows.length; leftIndex += 1) {
      options.signal?.throwIfAborted();
      const leftRow = leftInput.rows[leftIndex]!;
      const key = leftRow.values.get(leftKey.field.id) as LancePrimitiveValue;
      const hash = sqlJoinHashKey(key);
      let matched = false;
      if (hash !== undefined) {
        for (const candidate of rightRowsByKey.get(hash) ?? []) {
          if (compareSqlOrderValues(key, candidate.key, keyType) !== 0) continue;
          matched = true;
          const row: SqlJoinedRow = {
            left: leftRow,
            right: candidate.row,
            leftIndex,
            rightIndex: candidate.index,
            ordinal,
          };
          ordinal += 1;
          if (!await whereMatches(row)) continue;
          addSqlGroupedRow(groups, plan, (sourceIndex, field) => {
            const sourceRow = sourceIndex === 0 ? row.left : row.right;
            return (sourceRow?.values.get(field.id) ?? null) as SqlRuntimeValue;
          }, row.ordinal);
        }
      }
      if (!matched && join.kind === 'left') {
        const row: SqlJoinedRow = { left: leftRow, leftIndex, ordinal: ordinal++ };
        if (await whereMatches(row)) {
          addSqlGroupedRow(groups, plan, (sourceIndex, field) => {
            const sourceRow = sourceIndex === 0 ? row.left : row.right;
            return (sourceRow?.values.get(field.id) ?? null) as SqlRuntimeValue;
          }, row.ordinal);
        }
      }
    }
    options.signal?.throwIfAborted();
    return makeSqlGroupedTable(
      [...groups.values()],
      plan,
      [leftInput, rightInput],
      join.kind === 'left',
      query.offset,
      query.limit,
    );
  }

  private async queryJoined(
    query: ParsedSelect,
    relations: readonly [SqlRelation, SqlRelation],
    batchSize: number,
    options: LanceQueryOptions,
  ): Promise<ArrowTable> {
    const join = query.join;
    if (join === undefined) throw new LanceError('INTERNAL_ERROR', 'Joined SQL plan has no join clause');
    if (query.groupBy !== undefined || query.having !== undefined || sqlQueryContainsAggregate(query)) {
      return this.queryGroupedJoined(query, relations, batchSize, options);
    }
    const firstKey = resolveRelationField(join.leftKey, relations);
    const secondKey = resolveRelationField(join.rightKey, relations);
    if (firstKey.sourceIndex === secondKey.sourceIndex) {
      throw sqlError('JOIN ON must compare fields from both tables');
    }
    const leftKey = firstKey.sourceIndex === 0 ? firstKey : secondKey;
    const rightKey = firstKey.sourceIndex === 1 ? firstKey : secondKey;
    if (!isSqlSortableField(leftKey.field) || !isSqlSortableField(rightKey.field)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'SQL equality joins require top-level scalar key fields');
    }
    if (leftKey.field.logicalType !== rightKey.field.logicalType) {
      throw sqlError('JOIN key fields must have matching types');
    }

    const projections = query.columns.flatMap((column): ResolvedSqlProjection[] => {
      if (column.kind === 'expression') {
        const expression = resolveSqlExpression(
          column.expression,
          (reference) => resolveRelationField(reference, relations),
        );
        return [{
          expression,
          name: column.alias ?? (expression.kind === 'field' ? expression.field.name : column.source),
        }];
      }
      let sourceIndices = [0, 1];
      if (column.qualifier !== undefined) {
        sourceIndices = relations.flatMap((relation, index) => {
          const shortName = relation.tableName.split('.').at(-1)!;
          return column.qualifier === (relation.tableAlias ?? shortName) ? [index] : [];
        });
        if (sourceIndices.length === 0) {
          throw sqlError('uses unknown table qualifier ' + JSON.stringify(column.qualifier));
        }
        if (sourceIndices.length > 1) {
          throw sqlError('uses ambiguous table qualifier ' + JSON.stringify(column.qualifier));
        }
      }
      return sourceIndices.flatMap((sourceIndex) =>
        relations[sourceIndex]!.dataset.schema
          .filter((field) => field.parentId === -1 && field.id >= 0)
          .map((field): ResolvedSqlProjection => ({
            expression: {
              kind: 'field',
              field,
              sourceIndex,
              ...(sqlNumericKind(field) === undefined ? {} : { numericKind: sqlNumericKind(field)! }),
              nullable: field.nullable,
            },
            name: field.name,
          })));
    });
    if (projections.length === 0) throw sqlError('selects no dataset fields');

    const fieldsBySource: [
      Map<number, LanceDataset['manifest']['fields'][number]>,
      Map<number, LanceDataset['manifest']['fields'][number]>,
    ] = [new Map(), new Map()];
    fieldsBySource[leftKey.sourceIndex]!.set(leftKey.field.id, leftKey.field);
    fieldsBySource[rightKey.sourceIndex]!.set(rightKey.field.id, rightKey.field);
    for (const projection of projections) {
      collectSqlJoinExpressionFields(projection.expression, fieldsBySource);
    }
    const rowAwareWhere = sqlWhereNeedsInMemoryEvaluation(query.where);
    if (rowAwareWhere) {
      this.collectRowAwareFields(query.where, relations, fieldsBySource);
    }
    const predicatePlan = rowAwareWhere ? undefined : makeSqlJoinPredicatePlan(query.where, relations);
    if (predicatePlan !== undefined) {
      for (const resolved of predicatePlan.fieldsById.values()) {
        fieldsBySource[resolved.sourceIndex]!.set(resolved.field.id, resolved.field);
      }
    }
    const orderBy: ResolvedSqlOrderBy[] = (query.orderBy ?? []).map((item) => {
      const expression = (item.key.kind === 'field' ? sqlOrderAlias(item.key.reference, projections) : undefined) ?? resolveSqlExpression(
        item.key, (reference) => resolveRelationField(reference, relations),
      );
      collectSqlJoinExpressionFields(expression, fieldsBySource);
      return { ...item, expression, logicalType: sqlOrderType(expression) };
    });
    const fieldIdsBySource: [number[], number[]] = [
      [...fieldsBySource[0].keys()],
      [...fieldsBySource[1].keys()],
    ];
    if (query.limit === 0) {
      const [leftEmpty, rightEmpty] = await Promise.all([
        relations[0].dataset.take(
          [],
          fieldIdsBySource[0],
          options.signal === undefined ? {} : { signal: options.signal },
        ),
        relations[1].dataset.take(
          [],
          fieldIdsBySource[1],
          options.signal === undefined ? {} : { signal: options.signal },
        ),
      ]);
      const schema = sqlJoinedProjectionSchema(
        projections,
        [
          { schema: leftEmpty.schema, fieldIds: fieldIdsBySource[0], rows: [] },
          { schema: rightEmpty.schema, fieldIds: fieldIdsBySource[1], rows: [] },
        ],
        join.kind,
      );
      return new ArrowTable(schema, []);
    }
    const [leftInput, rightInput] = await Promise.all([
      materializeSqlRelation(relations[0], fieldIdsBySource[0], batchSize, options),
      materializeSqlRelation(relations[1], fieldIdsBySource[1], batchSize, options),
    ]);
    options.signal?.throwIfAborted();

    const keyType = leftKey.field.logicalType;
    const rightRowsByKey = new Map<string, { readonly row: SqlMaterializedRelation['rows'][number]; readonly index: number; readonly key: LancePrimitiveValue }[]>();
    for (let index = 0; index < rightInput.rows.length; index += 1) {
      const row = rightInput.rows[index]!;
      const key = row.values.get(rightKey.field.id) as LancePrimitiveValue;
      const hash = sqlJoinHashKey(key);
      if (hash === undefined) continue;
      const bucket = rightRowsByKey.get(hash);
      const entry = { row, index, key };
      if (bucket === undefined) rightRowsByKey.set(hash, [entry]);
      else bucket.push(entry);
    }

    const joinedRows: SqlJoinedRow[] = [];
    const existsCache = new Map<ParsedSelect, Promise<boolean>>();
    const whereMatches = async (row: SqlJoinedRow): Promise<boolean> => {
      if (!rowAwareWhere) return sqlJoinedPredicateMatches(predicatePlan, row);
      return await this.sqlWhereTruth(query.where, relations, (sourceIndex, field) => {
        const sourceRow = sourceIndex === 0 ? row.left : row.right;
        return (sourceRow?.values.get(field.id) ?? null) as SqlRuntimeValue;
      }, options, existsCache) === true;
    };
    let ordinal = 0;
    for (let leftIndex = 0; leftIndex < leftInput.rows.length; leftIndex += 1) {
      options.signal?.throwIfAborted();
      const leftRow = leftInput.rows[leftIndex]!;
      const key = leftRow.values.get(leftKey.field.id) as LancePrimitiveValue;
      const hash = sqlJoinHashKey(key);
      let matched = false;
      if (hash !== undefined) {
        const bucket = rightRowsByKey.get(hash) ?? [];
        for (const candidate of bucket) {
          if (compareSqlOrderValues(key, candidate.key, keyType) !== 0) continue;
          matched = true;
          const row: SqlJoinedRow = {
            left: leftRow,
            right: candidate.row,
            leftIndex,
            rightIndex: candidate.index,
            ordinal: ordinal++,
          };
          if (await whereMatches(row)) joinedRows.push(row);
        }
      }
      if (!matched && join.kind === 'left') {
        const row: SqlJoinedRow = { left: leftRow, leftIndex, ordinal: ordinal++ };
        if (await whereMatches(row)) joinedRows.push(row);
      }
    }

    if (orderBy.length > 0) {
      joinedRows.sort((left, right) => {
        for (const item of orderBy) {
          const valueForRow = (row: SqlJoinedRow) => evaluateSqlExpressionFromField(item.expression, (source, field) =>
            ((source === 0 ? row.left : row.right)?.values.get(field.id) ?? null) as SqlRuntimeValue);
          const leftValue = valueForRow(left);
          const rightValue = valueForRow(right);
          let comparison: number;
          if (leftValue === null || rightValue === null) {
            const nullsFirst = item.nullsFirst ?? item.direction === 'desc';
            comparison = leftValue === rightValue ? 0 : leftValue === null
              ? (nullsFirst ? -1 : 1)
              : (nullsFirst ? 1 : -1);
          } else {
            comparison = compareSqlOrderValues(leftValue, rightValue, item.logicalType);
            if (item.direction === 'desc') comparison = -comparison;
          }
          if (comparison !== 0) return comparison;
        }
        return left.ordinal - right.ordinal;
      });
    }

    const start = Math.min(query.offset, joinedRows.length);
    const available = joinedRows.length - start;
    const count = query.limit === undefined ? available : Math.min(available, query.limit);
    const resultRows = joinedRows.slice(start, start + count);
    return makeSqlJoinedTable(resultRows, projections, [leftInput, rightInput], join.kind);
  }

  private async queryOrdered(
    dataset: LanceDataset,
    inputFieldIds: readonly number[],
    projections: readonly ResolvedSqlProjection[],
    orderBy: readonly ResolvedSqlOrderBy[],
    filter: LanceScalarPredicateExpression | undefined,
    offset: number,
    limit: number | undefined,
    batchSize: number,
    options: LanceQueryOptions,
  ): Promise<ArrowTable> {
    if (limit === 0) {
      const empty = await dataset.take(
        [],
        inputFieldIds,
        options.signal === undefined ? {} : { signal: options.signal },
      );
      return new ArrowTable(sqlProjectionSchema(empty.schema, inputFieldIds, projections), []);
    }

    const orderFields = new Map<number, LanceDataset['manifest']['fields'][number]>();
    for (const item of orderBy) collectSqlExpressionFields(item.expression, orderFields);
    const scanFieldIds = orderFields.size === 0 ? inputFieldIds.slice(0, 1) : [...orderFields.keys()];
    const scanOptions = {
      batchSize,
      ...(filter === undefined ? {} : { filter }),
      ...(options.signal === undefined ? {} : { signal: options.signal }),
    };
    const rows: SqlSortRow[] = [];
    for await (const { batch, rowIndices } of dataset.scanBatchesWithRowIndices(scanFieldIds, scanOptions)) {
      options.signal?.throwIfAborted();
      const vectors = sqlInputVectors(batch, scanFieldIds);
      for (let row = 0; row < batch.numRows; row += 1) {
        const visibleRowIndex = rowIndices[row];
        if (visibleRowIndex === undefined) {
          throw new LanceError('INTERNAL_ERROR', 'Ordered SQL scan is missing a row index');
        }
        rows.push({
          keys: orderBy.map((item) => evaluateSqlExpressionFromField(item.expression, (_source, field) => {
            const vector = vectors.get(field.id);
            if (vector === undefined) throw new LanceError('INTERNAL_ERROR', 'SQL order key is missing an input field');
            return sqlOrderValue(vector, row, field.logicalType) as SqlRuntimeValue;
          })),
          visibleRowIndex,
          ordinal: rows.length,
        });
      }
    }

    options.signal?.throwIfAborted();
    rows.sort((left, right) => {
      for (let index = 0; index < orderBy.length; index += 1) {
        const item = orderBy[index]!;
        const leftValue = left.keys[index];
        const rightValue = right.keys[index];
        let comparison: number;
        if (leftValue === null || rightValue === null) {
          const nullsFirst = item.nullsFirst ?? item.direction === 'desc';
          comparison = leftValue === rightValue ? 0 : leftValue === null
            ? (nullsFirst ? -1 : 1)
            : (nullsFirst ? 1 : -1);
        } else {
          comparison = compareSqlOrderValues(leftValue, rightValue, item.logicalType);
          if (item.direction === 'desc') comparison = -comparison;
        }
        if (comparison !== 0) return comparison;
      }
      return left.ordinal - right.ordinal;
    });

    const start = Math.min(offset, rows.length);
    const available = rows.length - start;
    const count = limit === undefined ? available : Math.min(available, limit);
    const rowIndices = rows.slice(start, start + count).map((row) => row.visibleRowIndex);
    const result = await dataset.take(
      rowIndices,
      inputFieldIds,
      options.signal === undefined ? {} : { signal: options.signal },
    );
    if (rowIndices.length === 0) {
      return new ArrowTable(sqlProjectionSchema(result.schema, inputFieldIds, projections), []);
    }
    const projected = projectSqlBatch(result, inputFieldIds, projections);
    return new ArrowTable(projected.schema, [projected]);
  }

  private async querySingleWithRowAwareWhere(
    query: ParsedSelect,
    dataset: LanceDataset,
    batchSize: number,
    options: LanceQueryOptions,
  ): Promise<ArrowTable> {
    const relation: SqlRelation = {
      tableName: query.tableName,
      ...(query.tableAlias === undefined ? {} : { tableAlias: query.tableAlias }),
      dataset,
    };
    const rootFields = dataset.schema.filter((field) => field.parentId === -1 && field.id >= 0);
    const shortTableName = query.tableName.split('.').at(-1)!;
    const projections = query.columns.flatMap((column): ResolvedSqlProjection[] => {
      if (column.kind === 'expression') {
        const expression = resolveSqlExpression(
          column.expression,
          (reference) => ({
            field: resolveReference(reference, query.tableName, query.tableAlias, dataset.schema),
            sourceIndex: 0,
          }),
        );
        return [{
          expression,
          name: column.alias ?? (expression.kind === 'field' ? expression.field.name : column.source),
        }];
      }
      if (column.qualifier !== undefined && column.qualifier !== (query.tableAlias ?? shortTableName)) {
        throw sqlError(`uses unknown table qualifier ${JSON.stringify(column.qualifier)}`);
      }
      return rootFields.map((field): ResolvedSqlProjection => ({
        expression: {
          kind: 'field',
          field,
          sourceIndex: 0,
          ...(sqlNumericKind(field) === undefined ? {} : { numericKind: sqlNumericKind(field)! }),
          nullable: field.nullable,
        },
        name: field.name,
      }));
    });
    if (projections.length === 0) throw sqlError('selects no dataset fields');

    const inputFields = new Map<number, LanceDataset['manifest']['fields'][number]>();
    this.collectRowAwareFields(query.where, [relation], [inputFields]);
    for (const projection of projections) collectSqlExpressionFields(projection.expression, inputFields);
    const orderBy: ResolvedSqlOrderBy[] = (query.orderBy ?? []).map((item) => {
      const expression = (item.key.kind === 'field' ? sqlOrderAlias(item.key.reference, projections) : undefined) ?? resolveSqlExpression(
        item.key, (reference) => ({
          sourceIndex: 0, field: resolveReference(reference, query.tableName, query.tableAlias, dataset.schema),
        }),
      );
      collectSqlExpressionFields(expression, inputFields);
      return { ...item, expression, logicalType: sqlOrderType(expression) };
    });
    let inputFieldIds = [...inputFields.keys()];
    if (inputFieldIds.length === 0) {
      const rowCarrier = rootFields[0];
      if (rowCarrier === undefined) throw sqlError('requires at least one table field for a constant projection');
      inputFieldIds = [rowCarrier.id];
    }
    const empty = await dataset.take(
      [],
      inputFieldIds,
      options.signal === undefined ? {} : { signal: options.signal },
    );
    const outputSchema = sqlProjectionSchema(empty.schema, inputFieldIds, projections);
    if (query.limit === 0) return new ArrowTable(outputSchema, []);

    const rows: SqlSortRow[] = [];
    const existsCache = new Map<ParsedSelect, Promise<boolean>>();
    const scanOptions = {
      batchSize,
      ...(options.signal === undefined ? {} : { signal: options.signal }),
    };
    let ordinal = 0;
    const stopAfter = query.limit === undefined ? undefined : query.offset + query.limit;
    const mayStopAfterLimit = orderBy.length === 0 && stopAfter !== undefined && Number.isSafeInteger(stopAfter);
    scan: for await (const { batch, rowIndices } of dataset.scanBatchesWithRowIndices(inputFieldIds, scanOptions)) {
      options.signal?.throwIfAborted();
      const vectors = sqlInputVectors(batch, inputFieldIds);
      for (let rowIndex = 0; rowIndex < batch.numRows; rowIndex += 1) {
        const rowOrdinal = ordinal++;
        const visibleRowIndex = rowIndices[rowIndex];
        if (visibleRowIndex === undefined) {
          throw new LanceError('INTERNAL_ERROR', 'Row-aware SQL scan is missing a row index');
        }
        const valueForField = (sourceIndex: number, field: LanceDataset['manifest']['fields'][number]) => {
          if (sourceIndex !== 0) {
            throw new LanceError('INTERNAL_ERROR', 'Single-table SQL filter resolved a joined field');
          }
          const vector = vectors.get(field.id);
          if (vector === undefined) throw new LanceError('INTERNAL_ERROR', 'SQL filter is missing an input field');
          return isSqlSortableField(field)
            ? sqlOrderValue(vector, rowIndex, field.logicalType)
            : vector.get(rowIndex) as SqlRuntimeValue ?? null;
        };
        if (await this.sqlWhereTruth(query.where, [relation], valueForField, options, existsCache) !== true) continue;
        rows.push({
          keys: orderBy.map((item) => evaluateSqlExpressionFromField(item.expression, valueForField)),
          visibleRowIndex,
          ordinal: rowOrdinal,
        });
        if (mayStopAfterLimit && rows.length >= stopAfter!) break scan;
      }
    }

    if (orderBy.length > 0) {
      rows.sort((left, right) => {
        for (let index = 0; index < orderBy.length; index += 1) {
          const item = orderBy[index]!;
          const leftValue = left.keys[index] as LancePrimitiveValue;
          const rightValue = right.keys[index] as LancePrimitiveValue;
          let comparison: number;
          if (leftValue === null || rightValue === null) {
            const nullsFirst = item.nullsFirst ?? item.direction === 'desc';
            comparison = leftValue === rightValue ? 0 : leftValue === null
              ? (nullsFirst ? -1 : 1)
              : (nullsFirst ? 1 : -1);
          } else {
            comparison = compareSqlOrderValues(leftValue, rightValue, item.logicalType);
            if (item.direction === 'desc') comparison = -comparison;
          }
          if (comparison !== 0) return comparison;
        }
        return left.ordinal - right.ordinal;
      });
    }

    const start = Math.min(query.offset, rows.length);
    const available = rows.length - start;
    const count = query.limit === undefined ? available : Math.min(available, query.limit);
    const rowIndices = rows.slice(start, start + count).map((row) => row.visibleRowIndex);
    if (rowIndices.length === 0) return new ArrowTable(outputSchema, []);
    const result = await dataset.take(
      rowIndices,
      inputFieldIds,
      options.signal === undefined ? {} : { signal: options.signal },
    );
    const projected = projectSqlBatch(result, inputFieldIds, projections);
    return new ArrowTable(projected.schema, [projected]);
  }

  async query(sql: string, options: LanceQueryOptions = {}): Promise<ArrowTable> {
    if (typeof sql !== 'string' || sql.trim().length === 0) throw sqlError('must be a non-empty string');
    options.signal?.throwIfAborted();
    const tokens = tokenizeSql(sql);
    validateSqlDepth(tokens);
    const query = new SelectParser(tokens, sql).parse();
    validateParsedSqlDepth(query);
    return this.queryParsed(query, options);
  }

  private async queryParsed(parsedQuery: ParsedSelect, options: LanceQueryOptions): Promise<ArrowTable> {
    options.signal?.throwIfAborted();
    const query = await this.resolveSqlSubqueries(parsedQuery, options);
    const dataset = this.tables.get(query.tableName) ?? [...this.tables.entries()]
      .find(([name]) => name.toLowerCase() === query.tableName.toLowerCase())?.[1];
    if (dataset === undefined) throw sqlError(`references unregistered table ${JSON.stringify(query.tableName)}`);
    const batchSize = options.batchSize ?? this.defaultBatchSize;
    if (!Number.isSafeInteger(batchSize) || batchSize < 1) {
      throw new LanceError('INVALID_ARGUMENT', 'SQL query batch size must be a positive safe integer');
    }
    if (query.join !== undefined) {
      const rightDataset = this.tables.get(query.join.tableName) ?? [...this.tables.entries()]
        .find(([name]) => name.toLowerCase() === query.join!.tableName.toLowerCase())?.[1];
      if (rightDataset === undefined) {
        throw sqlError('references unregistered table ' + JSON.stringify(query.join.tableName));
      }
      const relations: [SqlRelation, SqlRelation] = [
        {
          tableName: query.tableName,
          ...(query.tableAlias === undefined ? {} : { tableAlias: query.tableAlias }),
          dataset,
        },
        {
          tableName: query.join.tableName,
          ...(query.join.tableAlias === undefined ? {} : { tableAlias: query.join.tableAlias }),
          dataset: rightDataset,
        },
      ];
      return this.queryJoined(query, relations, batchSize, options);
    }

    if (query.groupBy !== undefined || query.having !== undefined || sqlQueryContainsAggregate(query)) {
      return this.queryGroupedSingle(query, dataset, batchSize, options);
    }
    if (sqlWhereNeedsInMemoryEvaluation(query.where)) {
      return this.querySingleWithRowAwareWhere(query, dataset, batchSize, options);
    }

    const rootFields = dataset.schema.filter((field) => field.parentId === -1 && field.id >= 0);
    const shortTableName = query.tableName.split('.').at(-1)!;
    const projections = query.columns.flatMap((column): ResolvedSqlProjection[] => {
      if (column.kind === 'expression') {
        const expression = resolveSqlExpression(
          column.expression,
          (reference) => ({
            field: resolveReference(reference, query.tableName, query.tableAlias, dataset.schema),
            sourceIndex: 0,
          }),
        );
        return [{
          expression,
          name: column.alias ?? (expression.kind === 'field' ? expression.field.name : column.source),
        }];
      }
      if (column.qualifier !== undefined && column.qualifier !== (query.tableAlias ?? shortTableName)) {
        throw sqlError(`uses unknown table qualifier ${JSON.stringify(column.qualifier)}`);
      }
      return rootFields.map((field): ResolvedSqlProjection => ({
        expression: {
          kind: 'field',
          field,
          sourceIndex: 0,
          ...(sqlNumericKind(field) === undefined ? {} : { numericKind: sqlNumericKind(field)! }),
          nullable: field.nullable,
        },
        name: field.name,
      }));
    });
    if (projections.length === 0) throw sqlError('selects no dataset fields');
    const projectionFields = new Map<number, LanceDataset['manifest']['fields'][number]>();
    for (const projection of projections) collectSqlExpressionFields(projection.expression, projectionFields);
    let inputFieldIds = [...projectionFields.keys()];
    if (inputFieldIds.length === 0) {
      const rowCarrier = rootFields[0];
      if (rowCarrier === undefined) throw sqlError('requires at least one table field for a constant projection');
      inputFieldIds = [rowCarrier.id];
    }

    const filter = query.where === undefined
      ? undefined
      : toPredicateExpression(query.where, (reference) => {
        const field = resolveReference(reference, query.tableName, query.tableAlias, dataset.schema);
        return { fieldId: field.id, logicalType: field.logicalType };
      });
    const orderBy = (query.orderBy ?? []).map((item): ResolvedSqlOrderBy => {
      const expression = (item.key.kind === 'field' ? sqlOrderAlias(item.key.reference, projections) : undefined) ?? resolveSqlExpression(
        item.key, (reference) => ({
          sourceIndex: 0, field: resolveReference(reference, query.tableName, query.tableAlias, dataset.schema),
        }),
      );
      return { ...item, expression, logicalType: sqlOrderType(expression) };
    });
    if (orderBy.length > 0) {
      return this.queryOrdered(
        dataset,
        inputFieldIds,
        projections,
        orderBy,
        filter,
        query.offset,
        query.limit,
        batchSize,
        options,
      );
    }

    const batches: RecordBatch[] = [];
    let resultSchema: ArrowSchema | undefined;
    if (query.limit !== 0) {
      let rowsToSkip = query.offset;
      let rowsToTake = query.limit;
      const scanOptions = {
        batchSize,
        ...(filter === undefined ? {} : { filter }),
        ...(options.signal === undefined ? {} : { signal: options.signal }),
      };
      for await (const batch of dataset.scanBatches(inputFieldIds, scanOptions)) {
        options.signal?.throwIfAborted();
        if (rowsToSkip >= batch.numRows) {
          rowsToSkip -= batch.numRows;
          continue;
        }
        const start = rowsToSkip;
        rowsToSkip = 0;
        const available = batch.numRows - start;
        const count = rowsToTake === undefined ? available : Math.min(available, rowsToTake);
        if (count > 0) {
          const selected = batch.slice(start, start + count);
          const projected = projectSqlBatch(selected, inputFieldIds, projections);
          batches.push(projected);
          resultSchema ??= projected.schema;
          if (rowsToTake !== undefined) rowsToTake -= count;
        }
        if (rowsToTake === 0) break;
      }
    }

    if (resultSchema === undefined) {
      const empty = await dataset.take(
        [],
        inputFieldIds,
        options.signal === undefined ? {} : { signal: options.signal },
      );
      resultSchema = sqlProjectionSchema(empty.schema, inputFieldIds, projections);
    }
    return new ArrowTable(resultSchema, batches);
  }
}
