import assert from 'node:assert/strict';
import { test } from 'node:test';
import { writePrimitiveLanceFile } from '../dist/file/primitive-writer.js';
import { LanceFileReader } from '../dist/file/reader.js';

function schemaFor(path, nullable = true) {
  const fields = [];
  const add = (parentId, name, kind, logicalType, nullable) => {
    const id = fields.length;
    fields.push({ id, parentId, name, kind, logicalType, nullable, metadata: new Map() });
    return id;
  };
  function visit(index, parent, name) {
    const part = path[index];
    if (part === undefined) return add(parent, name, 'leaf', 'fixed_size_list:int32:2', nullable);
    if (part === 'map') {
      const map = add(parent, name, 'repeated', 'map', true);
      const entries = add(map, 'entries', 'parent', 'struct', false);
      add(entries, 'key', 'leaf', 'string', false);
      visit(index + 1, entries, 'value');
    } else {
      const id = add(parent, name, part === 'struct' ? 'parent' : 'repeated', part, true);
      visit(index + 1, id, part === 'struct' ? 'value' : 'item');
    }
  }
  visit(0, -1, 'root');
  return fields;
}

function wrap(path, value) {
  for (const part of [...path].reverse()) {
    if (part === 'map') value = [['key', value]];
    else if (part === 'struct') value = { value };
    else value = [value];
  }
  return value;
}

function write(fields, values) {
  return writePrimitiveLanceFile({ version: { major: 2, minor: 3 },
    schema: { fields, metadata: new Map() }, columns: [{ fieldId: 0, values }] });
}

for (const path of [
  ['map', 'struct'], ['map', 'list'], ['list', 'map'], ['map', 'map'],
  ['map', 'list', 'struct'], ['list', 'map', 'struct'], ['map', 'map', 'struct'],
]) {
  test(`validates FixedSizeList values under ${path.join('/')}`, async () => {
    const fields = schemaFor(path);
    const file = write(fields, [wrap(path, [1, null]), null, wrap(path, [2, 3])]);
    const reader = await LanceFileReader.open(file, { enableUnstableFileVersion23: true });
    assert.equal(reader.numRows, 3n);
    const leaves = fields.filter((field) => field.kind === 'leaf');
    const tensor = leaves.at(-1);
    assert.equal(reader.schema.fields.find((field) => field.id === tensor.id).logicalType, 'fixed_size_list:int32:2');
    const decoded = [];
    for await (const page of reader.streamPrimitiveColumnLevels(leaves.length - 1, tensor.logicalType)) {
      for (const item of page.items) if (item.value != null) decoded.push(item.value);
    }
    assert.deepEqual(decoded, [[1, null], [2, 3]]);
    for (const value of [42, [1], [1, 2, 3]]) {
      assert.throws(() => write(fields, [wrap(path, value)]), { lanceCode: 'INVALID_ARGUMENT' }, String(value));
    }
    assert.throws(() => write(schemaFor(path, false), [wrap(path, null)]), { lanceCode: 'INVALID_ARGUMENT' });
  });
}
