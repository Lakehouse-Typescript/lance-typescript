import assert from 'node:assert/strict';
import { test } from 'node:test';
import { writePrimitiveLanceFile } from '../dist/file/primitive-writer.js';
import { LanceFileReader } from '../dist/file/reader.js';
import { readProtoFields } from '../dist/protobuf/wire.js';

function fixture(depth, minor) {
  const fields = [];
  const add = (logicalType, kind, parentId, name) => {
    const id = fields.length;
    fields.push({ id, parentId, name, kind, logicalType, nullable: true, metadata: new Map() });
    return id;
  };
  let parent = add('list', 'repeated', -1, 'root');
  for (let index = 0; index < depth; index += 1) parent = add('struct', 'parent', parent, 'child');
  parent = add('list', 'repeated', parent, 'child');
  add('int32', 'leaf', parent, 'item');

  const item = (nullAt, level = 0) => level === nullAt ? null :
    level === depth ? [42] : { child: item(nullAt, level + 1) };
  const values = [[...Array.from({ length: depth + 1 }, (_, index) => item(index)), item(-1)]];
  return writePrimitiveLanceFile({ version: { major: 2, minor }, schema: { fields, metadata: new Map() },
    columns: [{ fieldId: 0, values }] });
}

for (const depth of [61, 62]) {
  for (const minor of [2, 3]) {
    test(`reads nested nullable structures at depth ${depth} in Lance 2.${minor}`, async () => {
      const reader = await LanceFileReader.open(fixture(depth, minor), { enableUnstableFileVersion23: true });
      const pages = [];
      for await (const page of reader.streamPrimitiveColumnLevels(0, 'int32')) pages.push(page);
      assert.equal(pages.length, 1);
      const [page] = pages;
      assert.equal(page.numRows, 1n);
      if (minor === 2) {
        const [metadata] = (await reader.readColumn(0)).pages;
        const fullZip = readProtoFields(readProtoFields(metadata.encoding.layoutPayload)
          .find((field) => field.number === 3).bytes);
        assert.equal(fullZip.find((field) => field.number === 1).integer, 2n);
        assert.equal(fullZip.find((field) => field.number === 2).integer, depth === 61 ? 6n : 7n);
        assert.equal(page.items.length, depth + 2);
        assert.equal(page.items[0].repetitionLevel, 2);
        assert.equal(page.items[0].definitionLevel, depth + 2);
        assert.deepEqual(page.items.at(-1), { repetitionLevel: 1, definitionLevel: 0, value: 42 });
      } else {
        assert.equal(page.sparseStructure.outerDomainSize, 1);
        assert.equal(page.sparseStructure.terminalDomainSize, 1);
        assert.equal(page.sparseStructure.layers.length, depth + 3);
        assert.deepEqual(page.items.map((item) => item.value), [42]);
      }
    });
  }
}


for (const depth of [61, 62]) {
  test(`reads nested Blob descriptors with nullable structures at depth ${depth}`, async () => {
    const fields = [];
    const add = (logicalType, kind, parentId, name, nullable = true, metadata = new Map()) => {
      const id = fields.length;
      fields.push({ id, parentId, name, kind, logicalType, nullable, metadata });
      return id;
    };
    let parent = add('list', 'repeated', -1, 'root');
    for (let index = 0; index < depth; index += 1) parent = add('struct', 'parent', parent, 'child');
    parent = add('list', 'repeated', parent, 'child');
    const encodedTrue = new TextEncoder().encode('true');
    const metadata = new Map([
      ['lance-encoding:blob', encodedTrue], ['lance-encoding:packed', encodedTrue],
    ]);
    parent = add('struct', 'parent', parent, 'item', true, metadata);
    const children = [
      ['kind', 'uint8'], ['position', 'uint64'], ['size', 'uint64'],
      ['blob_id', 'uint32'], ['blob_uri', 'string'],
    ].map(([name, logicalType]) => ({ name, logicalType, nullable: false }));
    for (const { name, logicalType } of children) add(logicalType, 'leaf', parent, name, false);
    const descriptor = { kind: 3, position: 0n, size: 1n, blob_id: 0, blob_uri: 's3://bucket/object' };
    const item = (nullAt, level = 0) => level === nullAt ? null :
      level === depth ? [descriptor, null, descriptor] : { child: item(nullAt, level + 1) };
    const values = [[...Array.from({ length: depth + 1 }, (_, index) => item(index)), item(-1)]];
    const file = writePrimitiveLanceFile({
      version: { major: 2, minor: 2 }, schema: { fields, metadata: new Map() },
      columns: [{ fieldId: 0, values }],
    });
    const reader = await LanceFileReader.open(file);
    const [page] = (await reader.readColumn(0)).pages;
    const layout = readProtoFields(readProtoFields(page.encoding.layoutPayload)
      .find((field) => field.number === 3).bytes);
    assert.equal(layout.find((field) => field.number === 1).integer, 2n);
    assert.equal(layout.find((field) => field.number === 2).integer, depth === 61 ? 6n : 7n);
    const layers = [3, 4, ...Array(depth).fill(3), 2];
    const nullableLayers = [true, ...Array(depth).fill(true)];
    const pages = [];
    for await (const decoded of reader.streamPackedStructColumnLevels(0, children, true, nullableLayers, layers)) {
      pages.push(decoded);
    }
    assert.equal(pages.length, 1);
    assert.deepEqual(pages[0].layers, layers);
    assert.equal(pages[0].items.length, depth + 4);
    assert.deepEqual(pages[0].items.slice(-3).map((item) => item.value), [descriptor, null, descriptor]);
  });
}
