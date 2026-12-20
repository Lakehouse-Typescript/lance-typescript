import assert from 'node:assert/strict';
import { test } from 'node:test';
import { Field, FixedSizeList, Int32, IntervalDayTime, List, Map_, Null, Schema, Struct, Table, Utf8 } from 'apache-arrow';
import { createLanceDataset } from '../dist/index.js';

const field = (name, type, nullable = true, metadata) => new Field(name, type, nullable, metadata);
const list = (type) => new List(field('item', type));
const entries = (children, nullable = false) => field('entries', new Struct(children), nullable);
const key = (type = new Utf8(), nullable = false) => field('key', type, nullable);
const value = (type) => field('value', type);
const map = (children, nullable = false, sorted = false) => new Map_(entries(children, nullable), sorted);
const tensor = (type) => new FixedSizeList(2, field('item', type));
const json = (name) => new Map([['ARROW:extension:name', name]]);

test('validates Arrow schemas before accessing storage', async () => {
  const sorted = map([key(), value(new Int32())], false, true);
  const cases = [
    [new Struct([]), 'UNSUPPORTED_FEATURE', /Struct creation requires/],
    [new Struct([field('empty', new Struct([]))]), 'UNSUPPORTED_FEATURE', /Struct creation requires/],
    [tensor(new Utf8()), 'UNSUPPORTED_FEATURE', /FixedSizeList creation requires/],
    [list(tensor(new Utf8())), 'UNSUPPORTED_FEATURE', /FixedSizeList creation requires/],
    [new IntervalDayTime(), 'UNSUPPORTED_FEATURE', /does not support Interval/],
    [sorted, 'UNSUPPORTED_FEATURE', /unordered keys/],
    [new Struct([field('map', sorted)]), 'UNSUPPORTED_FEATURE', /unordered keys/],
    [list(sorted), 'UNSUPPORTED_FEATURE', /unordered keys/],
    [map([key(), value(new Int32())], true), 'INVALID_ARGUMENT', /non-nullable key\/value Struct/],
    [map([key(new Utf8(), true), value(new Int32())]), 'INVALID_ARGUMENT', /non-nullable key\/value Struct/],
    [map([key()]), 'INVALID_ARGUMENT', /key\/value Struct/],
    ...[new Null(), new Struct([field('x', new Int32())]), list(new Int32()), tensor(new Int32())].map((type) =>
      [map([key(type), value(new Int32())]), 'UNSUPPORTED_FEATURE', /keys currently require primitive scalar/]),
    [map([key(), value(new Struct([]))]), 'UNSUPPORTED_FEATURE', /Map Struct values require/],
    [map([key(), value(list(new Struct([])))]), 'UNSUPPORTED_FEATURE', /Map List Struct values require/],
    [map([key(), value(list(new Struct([field('nested', new Struct([]))])))]), 'UNSUPPORTED_FEATURE', /Map List Struct values require/],
    [map([key(), value(list(new Struct([field('tensor', tensor(new Utf8()))])))]), 'UNSUPPORTED_FEATURE', /FixedSizeList creation requires/],
  ];
  for (const [index, [type, code, message]] of cases.entries()) {
    const input = new Table(new Schema([field('value', type)]));
    await assert.rejects(() => createLanceDataset({}, input), { lanceCode: code, message }, `case ${index}`);
  }
  for (const extension of ['lance.json', 'arrow.json']) {
    const input = new Table(new Schema([field('value', new Int32(), true, json(extension))]));
    await assert.rejects(() => createLanceDataset({}, input), { lanceCode: 'INVALID_ARGUMENT', message: /JSON/ });
  }
});
