import assert from 'node:assert/strict';
import { test } from 'node:test';
import { writePrimitiveLanceFile } from '../dist/file/primitive-writer.js';

const encoder = new TextEncoder();
const field = (id, logicalType, kind = 'leaf', parentId = -1, options = {}) => ({
  id, parentId, name: `field_${id}`, logicalType, kind, nullable: false, metadata: new Map(), ...options,
});
const struct = (id, parent = -1, options) => field(id, 'struct', 'parent', parent, options);
const list = (id, parent, type = 'list') => field(id, type, 'repeated', parent);
const map = (id, parent) => list(id, parent, 'map');
const key = (id, parent, options) => field(id, 'string', 'leaf', parent, { name: 'key', ...options });
const value = (id, parent, type = 'int32', kind = 'leaf') => field(id, type, kind, parent, { name: 'value' });
const metadata = (key, value) => new Map([[`lance-encoding:${key}`, encoder.encode(value)]]);

function rejects(fields, code, message, minor = 3) {
  const input = { version: { major: 2, minor }, schema: { fields, metadata: new Map() },
    columns: fields.filter((item) => item.parentId === -1).map((item) => ({ fieldId: item.id, values: [null] })) };
  assert.throws(() => writePrimitiveLanceFile(input), { lanceCode: code, message },
    fields.map((item) => item.logicalType).join('/'));
}

test('validates nested Struct and Map schema limits', () => {
  const structMap = (child, extra = []) => [struct(0), map(1, 0), struct(2, 1), key(3, 2), child, ...extra];
  for (const [fields, code, message, minor] of [
    [[field(0, 'fixed_size_list:string:2')], 'UNSUPPORTED_FEATURE', /FixedSizeList writer/u, 2],
    [[struct(0), field(1, 'fixed_size_list:string:2', 'leaf', 0)], 'UNSUPPORTED_FEATURE', /Struct children/u, 2],
    [structMap(value(4, 2)), 'UNSUPPORTED_VERSION', /Map fields require/u, 1],
    [[struct(0), map(1, 0), struct(2, 1), key(3, 2, { nullable: true }), value(4, 2)],
      'INVALID_ARGUMENT', /non-nullable key\/value Struct/u],
    [structMap(value(4, 2, 'fixed_size_list:int32:2')), 'UNSUPPORTED_VERSION', /FixedSizeList Map values/u, 2],
    [structMap(value(4, 2, 'list', 'repeated'), [field(5, 'fixed_size_list:int32:2', 'leaf', 4)]),
      'UNSUPPORTED_FEATURE', /Nested Map values/u, 2],
    [structMap(value(4, 2, 'map', 'repeated'), [struct(5, 4), key(6, 5, { nullable: true }), value(7, 5)]),
      'INVALID_ARGUMENT', /Map field 4 must contain/u],
    [structMap(value(4, 2, 'unknown', 'repeated')), 'UNSUPPORTED_FEATURE', /Map values in Structs support/u],
    [[struct(0), list(1, 0), field(2, 'unknown', 'parent', 1)], 'UNSUPPORTED_FEATURE', /Struct Lists support/u],
    [[struct(0), ...Array.from({ length: 6 }, (_, i) => list(i + 1, i)), field(7, 'int32', 'leaf', 6)],
      'UNSUPPORTED_FEATURE', /through five levels/u],
  ]) rejects(fields, code, message, minor);
});

test('validates nested Map and List Map schemas', () => {
  const rootMap = (child, extra = []) => [map(0, -1), struct(1, 0), key(2, 1), child, ...extra];
  const listMap = (child, extra = []) => [list(0, -1), map(1, 0), struct(2, 1), key(3, 2), child, ...extra];
  for (const [fields, code, message] of [
    [[list(0, -1), map(1, 0), struct(2, 1), key(3, 2, { nullable: true }), value(4, 2)],
      'UNSUPPORTED_FEATURE', /Lists of Maps require/u],
    [listMap(value(4, 2, 'unknown', 'parent')), 'UNSUPPORTED_FEATURE', /List Map values require/u],
    [listMap(value(4, 2, 'list', 'repeated')), 'INVALID_ARGUMENT', /exactly one child/u],
    [rootMap(value(3, 1, 'map', 'repeated'), [struct(4, 3), key(5, 4, { nullable: true }), value(6, 4)]),
      'UNSUPPORTED_FEATURE', /Recursive Maps require/u],
    [rootMap(value(3, 1, 'unknown', 'repeated')), 'UNSUPPORTED_FEATURE', /Map values support nested primitive lists/u],
    [rootMap(value(3, 1, 'list', 'repeated'), [field(4, 'unknown', 'parent', 3)]),
      'UNSUPPORTED_FEATURE', /Map values exceed/u],
    [[field(0, 'int32'), struct(1, 2), struct(2, 1)], 'UNSUPPORTED_FEATURE', /unsupported nested field/u],
  ]) rejects(fields, code, message);
});

test('enforces packed Struct depth and tensor codec limits', () => {
  const packed = struct(0, -1, { metadata: metadata('packed', 'true') });
  const deep = [packed, ...Array.from({ length: 34 }, (_, i) => struct(i + 1, i)), field(35, 'int32', 'leaf', 34)];
  rejects(deep, 'UNSUPPORTED_FEATURE', /nesting exceeds/u);
  rejects([packed, field(1, 'fixed_size_list:float:8', 'leaf', 0, { metadata: metadata('compression', 'pcodec') })],
    'UNSUPPORTED_FEATURE', /Pcodec cannot encode/u);
  rejects([packed, field(1, 'fixed_size_list:int32:8', 'leaf', 0, { metadata: metadata('compression', 'zstd') })],
    'UNSUPPORTED_FEATURE', /requires a compression encoder/u, 2);
});

test('enforces the recursive Map depth limit', () => {
  const fields = [];
  for (let depth = 0; depth < 65; depth += 1) {
    const id = depth * 3;
    fields.push(field(id, 'map', 'repeated', depth === 0 ? -1 : id - 2,
      { name: depth === 0 ? 'root' : 'value' }), struct(id + 1, id), key(id + 2, id + 1));
  }
  fields.push(value(195, 193));
  rejects(fields, 'UNSUPPORTED_FEATURE', /Recursive Map nesting exceeds/u);
});
