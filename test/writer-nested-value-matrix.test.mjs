import assert from 'node:assert/strict';
import { test } from 'node:test';
import { primitivePhysicalColumnFields, writePrimitiveLanceFile } from '../dist/file/primitive-writer.js';
import { LanceFileReader } from '../dist/file/reader.js';

const containers = ['struct', 'list', 'large_list', 'map'];

function* paths(depth, prefix = []) {
  if (depth === 0) yield prefix;
  else for (const type of containers) yield* paths(depth - 1, [...prefix, type]);
}

function schemaFor(path) {
  const fields = [];
  function add(logicalType, kind, parentId, name) {
    const id = fields.length;
    fields.push({ id, parentId, name, logicalType, kind, nullable: false, metadata: new Map() });
    return id;
  }
  function visit(depth, parent, name) {
    if (depth === path.length) return add('int32', 'leaf', parent, name);
    const type = path[depth];
    const id = add(type, type === 'struct' ? 'parent' : 'repeated', parent, name);
    if (type === 'map') {
      const entries = add('struct', 'parent', id, 'entries');
      add('string', 'leaf', entries, 'key');
      visit(depth + 1, entries, 'value');
    } else {
      visit(depth + 1, id, type === 'struct' ? 'child' : 'item');
    }
    return id;
  }
  visit(0, -1, 'root');
  return { fields, metadata: new Map() };
}

function wrap(path, value, records = false) {
  for (const type of [...path].reverse()) {
    if (type === 'struct') value = { child: value };
    else if (type === 'map') value = records ? [{ key: 'key', value }] : [['key', value]];
    else value = [value];
  }
  return value;
}

test('round-trips nested values and rejects invalid values at each level', async () => {
  for (let depth = 1; depth <= 3; depth += 1) {
    for (const path of paths(depth)) {
      const schema = schemaFor(path);
      for (const minor of [2, 3]) {
        const write = (value) => writePrimitiveLanceFile({ version: { major: 2, minor }, schema,
          columns: [{ fieldId: 0, values: [value] }] });
        for (const records of [false, true]) {
          const reader = await LanceFileReader.open(write(wrap(path, 42, records)), { enableUnstableFileVersion23: true });
          for (const [column, field] of primitivePhysicalColumnFields(schema).entries()) {
            const values = [];
            for await (const page of reader.streamPrimitiveColumnLevels(column, field.logicalType)) {
              for (const item of page.items) if (item.value !== null && item.value !== undefined) values.push(item.value);
            }
            assert.deepEqual(values, [field.name === 'key' ? 'key' : 42], path.join('/'));
          }
        }
        for (let level = 0; level <= depth; level += 1) {
          const invalid = level === depth ? [{}, 'bad', null] : [42, null];
          for (const value of invalid) {
            assert.throws(() => write(wrap(path.slice(0, level), value)), { lanceCode: 'INVALID_ARGUMENT' },
              `${path.join('/')} at level ${level} in 2.${minor}`);
          }
        }
      }
    }
  }
});
