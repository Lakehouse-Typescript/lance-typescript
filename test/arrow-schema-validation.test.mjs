import assert from 'node:assert/strict';
import { test } from 'node:test';
import * as arrow from 'arrow-typescript';
import { createLanceDataset } from '../dist/index.js';

const field = (name, type, nullable = true, metadata) => ({ name, type, nullable, metadata: Object.fromEntries(metadata ?? []) });
const list = (type) => ({ kind: 'list', child: field('item', type) });
const entries = (children, nullable = false) => field('entries', arrow.struct(children), nullable);
const key = (type = 'utf8', nullable = false) => field('key', type, nullable);
const value = (type) => field('value', type);
const map = (children, nullable = false, sorted = false) => ({ kind: 'map', child: entries(children, nullable), keysSorted: sorted });
const tensor = (type) => ({ kind: 'fixedSizeList', size: 2, child: field('item', type) });
const json = (name) => new Map([['ARROW:extension:name', name]]);

test('validates Arrow schemas before accessing storage', async () => {
  const sorted = map([key(), value('int32')], false, true);
  const cases = [
    [arrow.struct([]), 'UNSUPPORTED_FEATURE', /Empty Arrow Struct/],
    [arrow.struct([field('empty', arrow.struct([]))]), 'UNSUPPORTED_FEATURE', /Empty Arrow Struct/],
    [tensor('utf8'), 'UNSUPPORTED_FEATURE', /FixedSizeList creation requires/],
    [list(tensor('utf8')), 'UNSUPPORTED_FEATURE', /FixedSizeList creation requires/],
    [({ kind: 'interval' }), 'UNSUPPORTED_FEATURE', /does not support interval/i],
    [sorted, 'UNSUPPORTED_FEATURE', /unordered keys/],
    [arrow.struct([field('map', sorted)]), 'UNSUPPORTED_FEATURE', /unordered keys/],
    [list(sorted), 'UNSUPPORTED_FEATURE', /unordered keys/],
    [map([key(), value('int32')], true), 'INVALID_ARGUMENT', /non-nullable key\/value Struct/],
    [map([key('utf8', true), value('int32')]), 'INVALID_ARGUMENT', /non-nullable key\/value Struct/],
    [map([key()]), 'INVALID_ARGUMENT', /key\/value Struct/],
    ...['null', arrow.struct([field('x', 'int32')]), list('int32'), tensor('int32')].map((type) =>
      [map([key(type), value('int32')]), 'UNSUPPORTED_FEATURE', /keys currently require primitive scalar/]),
    [map([key(), value(arrow.struct([]))]), 'UNSUPPORTED_FEATURE', /Map Struct values require/],
    [map([key(), value(list(arrow.struct([])))]), 'UNSUPPORTED_FEATURE', /Map List Struct values require/],
    [map([key(), value(list(arrow.struct([field('nested', arrow.struct([]))])))]), 'UNSUPPORTED_FEATURE', /Map List Struct values require/],
    [map([key(), value(list(arrow.struct([field('tensor', tensor('utf8'))])))]), 'UNSUPPORTED_FEATURE', /FixedSizeList creation requires/],
  ];
  for (const [index, [type, code, message]] of cases.entries()) {
    const input = new arrow.Table({ fields: [field('value', type)], metadata: {} }, []);
    await assert.rejects(() => createLanceDataset({}, input), { lanceCode: code, message }, `case ${index}`);
  }
  for (const extension of ['lance.json', 'arrow.json']) {
    const input = new arrow.Table(arrow.schema([field('value', 'int32', true, json(extension))]), []);
    await assert.rejects(() => createLanceDataset({}, input), { lanceCode: 'INVALID_ARGUMENT', message: /JSON/ });
  }
});
