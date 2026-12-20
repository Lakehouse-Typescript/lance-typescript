import assert from 'node:assert/strict';
import { test } from 'node:test';
import { LanceError } from '../dist/errors.js';
import { writePrimitiveLanceFile } from '../dist/file/primitive-writer.js';
import { LanceFileReader } from '../dist/file/reader.js';

const containers = ['struct', 'list', 'large_list', 'map'];
const leaves = ['int32', 'string', 'null', 'fixed_size_list:int32:2', 'fixed_size_list:string:2',
  'empty-struct', 'empty-list', 'empty-map', 'unknown-parent', 'unknown-repeated', 'bad-leaf'];

function* paths(depth, prefix = []) {
  if (depth === 0) yield prefix;
  else for (const container of containers) yield* paths(depth - 1, [...prefix, container]);
}

function schemaFor(path, leaf) {
  const fields = [];
  function add(logicalType, kind, parentId, name, nullable = true) {
    const id = fields.length;
    fields.push({ id, parentId, name, logicalType, kind, nullable, metadata: new Map() });
    return id;
  }
  function visit(depth, parent, name) {
    if (depth === path.length) {
      if (leaf === 'empty-struct') return add('struct', 'parent', parent, name);
      if (leaf === 'empty-list') return add('list', 'repeated', parent, name);
      if (leaf === 'empty-map') return add('map', 'repeated', parent, name);
      if (leaf === 'unknown-parent') return add('unknown', 'parent', parent, name);
      if (leaf === 'unknown-repeated') return add('unknown', 'repeated', parent, name);
      if (leaf === 'bad-leaf') {
        const id = add('int32', 'leaf', parent, name);
        return add('int32', 'leaf', id, 'child');
      }
      return add(leaf, 'leaf', parent, name);
    }
    const type = path[depth];
    const id = add(type, type === 'struct' ? 'parent' : 'repeated', parent, name);
    if (type === 'map') {
      const entries = add('struct', 'parent', id, 'entries', false);
      add('string', 'leaf', entries, 'key', false);
      visit(depth + 1, entries, 'value');
    } else {
      visit(depth + 1, id, type === 'struct' ? 'child' : 'item');
    }
    return id;
  }
  visit(0, -1, 'root');
  return fields;
}

test('validates nested schema combinations across file versions', async () => {
  for (let depth = 1; depth <= 4; depth += 1) {
    for (const path of paths(depth)) {
      for (const leaf of leaves) {
        const fields = schemaFor(path, leaf);
        for (const minor of [1, 2, 3]) {
          const label = `${path.join('/')}/${leaf} in 2.${minor}`;
          const mustWrite = (leaf === 'int32' || leaf === 'string') && (minor > 1 || !path.includes('map')) ||
            leaf === 'null' && minor === 3;
          let file;
          try {
            file = writePrimitiveLanceFile({ version: { major: 2, minor },
              schema: { fields, metadata: new Map() }, columns: [{ fieldId: 0, values: [null] }] });
          } catch (error) {
            assert.ok(error instanceof LanceError && ['INVALID_ARGUMENT', 'UNSUPPORTED_FEATURE', 'UNSUPPORTED_VERSION']
              .includes(error.lanceCode), `${label}: ${error.message}`);
            assert.equal(mustWrite, false, `${label}: ${error.message}`);
            continue;
          }
          assert.ok(!leaf.startsWith('empty-') && !leaf.startsWith('unknown-') && leaf !== 'bad-leaf', label);
          assert.ok(!path.includes('map') || minor >= 2, label);
          const reader = await LanceFileReader.open(file, { enableUnstableFileVersion23: true });
          assert.equal(reader.numRows, 1n, label);
          assert.deepEqual(reader.schema.fields, fields, label);
        }
      }
    }
  }
});
