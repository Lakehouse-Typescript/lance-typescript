import assert from 'node:assert/strict';
import { test } from 'node:test';
import { writePrimitiveLanceFile } from '../dist/file/primitive-writer.js';

const field = (id, logicalType, kind = 'leaf', parentId = -1, options = {}) => ({
  id, parentId, name: `f${id}`, logicalType, kind, nullable: false, metadata: new Map(), ...options,
});
const struct = (id, parent, options) => field(id, 'struct', 'parent', parent, options);
const list = (id, parent) => field(id, 'list', 'repeated', parent);
const map = (id, parent) => field(id, 'map', 'repeated', parent);
const packed = () => struct(0, -1, { metadata: new Map([['lance-encoding:packed', new TextEncoder().encode('true')]]) });
const key = (id, parent, options) => field(id, 'string', 'leaf', parent, { name: 'key', ...options });
const value = (id, parent, type = 'int32', kind = 'leaf') => field(id, type, kind, parent, { name: 'value' });

function check(fields, code, message, minor = 3) {
  const input = {
    version: { major: 2, minor },
    schema: { fields, metadata: new Map() },
    columns: fields.filter((item) => item.parentId === -1).map((item) => ({ fieldId: item.id, values: [null] })),
  };
  assert.throws(() => writePrimitiveLanceFile(input), { lanceCode: code, message }, fields.map((item) => item.logicalType).join('/'));
}

test('validates nested Struct and List schema shapes', () => {
  const cases = [
    [[field(0, 'int32'), field(1, 'int32', 'leaf', 0)], 'INVALID_ARGUMENT', /cannot have children/],
    [[struct(0, -1)], 'UNSUPPORTED_FEATURE', /at least one primitive child/],
    [[struct(0, -1), field(1, 'unknown', 'parent', 0)], 'UNSUPPORTED_FEATURE', /nested Structs/],
    [[field(0, 'unknown', 'parent')], 'UNSUPPORTED_FEATURE', /root fields/],
    [[field(0, 'unknown', 'repeated')], 'UNSUPPORTED_FEATURE', /list container/],
    [[list(0, -1)], 'UNSUPPORTED_FEATURE', /exactly one child/],
    [[list(0, -1), field(1, 'int32', 'leaf', 0), field(2, 'int32', 'leaf', 0)], 'UNSUPPORTED_FEATURE', /exactly one child/],
    [[list(0, -1), field(1, 'int32', 'leaf', 0), field(2, 'int32', 'leaf', 1)], 'INVALID_ARGUMENT', /cannot have children/],
    [[list(0, -1), field(1, 'unknown', 'parent', 0)], 'UNSUPPORTED_FEATURE', /Nested list children/],
    [[struct(0, -1), list(1, 0)], 'INVALID_ARGUMENT', /exactly one child/],
  ];
  for (const [fields, code, message] of cases) check(fields, code, message);
  assert.throws(() => writePrimitiveLanceFile({ version: { major: 2, minor: 2 },
    schema: { fields: [list(0, -1), field(1, 'null', 'leaf', 0, { nullable: true })], metadata: new Map() },
    columns: [{ fieldId: 0, values: [[1]] }],
  }), { lanceCode: 'INVALID_ARGUMENT', message: /only null values/ });
  const deep = Array.from({ length: 65 }, (_, id) => list(id, id === 0 ? -1 : id - 1));
  deep.push(field(65, 'int32', 'leaf', 64));
  check(deep, 'UNSUPPORTED_FEATURE', /64 levels/);
});

test('validates packed Struct children and version-specific encodings', () => {
  const cases = [
    [[packed()], 'UNSUPPORTED_FEATURE', /at least one child/],
    [[packed(), field(1, 'int32', 'leaf', 0, { nullable: true })], 'UNSUPPORTED_FEATURE', /non-nullable/],
    [[packed(), field(1, 'null', 'leaf', 0)], 'UNSUPPORTED_FEATURE', /supported primitive/],
    [[packed(), list(1, 0)], 'UNSUPPORTED_FEATURE', /primitive leaves or nested Structs/],
    [[packed(), struct(1, 0)], 'UNSUPPORTED_FEATURE', /at least one child/],
    [[packed(), field(1, 'fixed_size_list:string:2', 'leaf', 0)], 'UNSUPPORTED_FEATURE', /fixed-width primitive/],
  ];
  for (const [fields, code, message] of cases) check(fields, code, message);
  check([packed(), field(1, 'string', 'leaf', 0)], 'UNSUPPORTED_FEATURE', /fixed-width primitive/, 1);
  check([packed(), struct(1, 0), field(2, 'int32', 'leaf', 1)], 'UNSUPPORTED_FEATURE', /Nested Packed Struct/, 1);
  check([packed(), field(1, 'fixed_size_list:int32:2', 'leaf', 0)], 'UNSUPPORTED_FEATURE', /FixedSizeList children/, 1);
  const compressed = field(1, 'string', 'leaf', 0, {
    metadata: new Map([['lance-encoding:compression', new TextEncoder().encode('zstd')]]),
  });
  check([packed(), compressed], 'UNSUPPORTED_FEATURE', /requires a compression encoder/, 2);
});

test('validates Map entries, keys, values, and nested list shapes', () => {
  const root = map(0, -1);
  const entries = struct(1, 0);
  const k = key(2, 1);
  const v = value(3, 1);
  check([root, entries, k, v], 'UNSUPPORTED_VERSION', /Map fields require/, 1);
  check([root], 'INVALID_ARGUMENT', /entries Struct/);
  check([root, { ...entries, nullable: true }, k, v], 'INVALID_ARGUMENT', /entries Struct/);
  check([root, entries, { ...k, nullable: true }, v], 'UNSUPPORTED_FEATURE', /non-nullable primitive key/);
  check([root, entries, { ...k, logicalType: 'null' }, v], 'UNSUPPORTED_FEATURE', /supported scalar type/);
  check([root, entries, k, { ...v, name: 'wrong' }], 'UNSUPPORTED_FEATURE', /non-nullable primitive key/);
  check([root, entries, k, value(3, 1, 'unknown', 'parent')], 'UNSUPPORTED_FEATURE', /Map values support/);
  check([root, entries, k, value(3, 1, 'list', 'repeated')], 'UNSUPPORTED_FEATURE', /exactly one child/);
  check([root, entries, k, value(3, 1, 'struct', 'parent')], 'UNSUPPORTED_FEATURE', /at least one primitive child/);
  check([list(0, -1), map(1, 0)], 'UNSUPPORTED_FEATURE', /Lists of Maps require/);
});
