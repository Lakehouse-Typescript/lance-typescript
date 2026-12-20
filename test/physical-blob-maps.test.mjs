import assert from 'node:assert/strict';
import { test } from 'node:test';
import { writePrimitiveLanceFile } from '../dist/file/primitive-writer.js';
import { LanceFileReader } from '../dist/file/reader.js';

const encoder = new TextEncoder();
const blobMetadata = new Map([
  ['lance-encoding:blob', encoder.encode('true')],
  ['lance-encoding:packed', encoder.encode('true')],
]);
const children = [['kind', 'uint8'], ['position', 'uint64'], ['size', 'uint64'],
  ['blob_id', 'uint32'], ['blob_uri', 'string']];
const descriptor = (position, external = false) => ({ kind: external ? 3 : 0, position: BigInt(position),
  size: 1n, blob_id: 0, blob_uri: external ? 's3://bucket/object' : '' });
const field = (id, parentId, name, kind, logicalType, nullable = true, metadata = new Map()) =>
  ({ id, parentId, name, kind, logicalType, nullable, metadata });

test('validates Blob values in Lists of Maps', () => {
  for (const valueList of [false, true]) {
    const blob = 4 + Number(valueList);
    const fields = [field(0, -1, 'list', 'repeated', 'list'), field(1, 0, 'item', 'repeated', 'map'),
      field(2, 1, 'entries', 'parent', 'struct', false), field(3, 2, 'key', 'leaf', 'string', false),
      ...(valueList ? [field(4, 2, 'value', 'repeated', 'list', false)] : []),
      field(blob, valueList ? 4 : 2, valueList ? 'item' : 'value', 'parent', 'struct', false, blobMetadata),
      ...children.map(([name, type], index) => field(blob + index + 1, blob, name, 'leaf', type, false))];
    const write = (value) => writePrimitiveLanceFile({ version: { major: 2, minor: 2 },
      schema: { fields, metadata: new Map() }, columns: [{ fieldId: 0, values: [value] }] });
    const wrap = (value) => [[['a', valueList ? [value] : value]]];
    assert.doesNotThrow(() => write(wrap(descriptor(0, true))));
    for (const value of [42, null]) {
      assert.throws(() => write(wrap(value)), { lanceCode: 'INVALID_ARGUMENT' });
    }
  }
});

for (const minor of [2, 3]) for (const inline of [true, false]) {
  test(`writes ${inline ? 'inline' : 'external'} Blob descriptors under Maps in Lance 2.${minor}`, async () => {
    for (const outerList of [false, true]) {
      for (const valueList of [false, true]) {
        const map = Number(outerList);
        const entries = map + 1;
        const key = map + 2;
        const value = map + 3;
        const blob = value + Number(valueList);
        const fields = [
          ...(outerList ? [field(0, -1, 'list', 'repeated', 'list')] : []),
          field(map, outerList ? 0 : -1, outerList ? 'item' : 'map', 'repeated', 'map'),
          field(entries, map, 'entries', 'parent', 'struct', false),
          field(key, entries, 'key', 'leaf', 'string', false),
          ...(valueList ? [field(value, entries, 'value', 'repeated', 'list')] : []),
          field(blob, valueList ? value : entries, valueList ? 'item' : 'value', 'parent', 'struct', true, blobMetadata),
          ...children.map(([name, type], index) => field(blob + index + 1, blob, name, 'leaf', type, false)),
        ];
        const first = descriptor(0, !inline);
        const second = descriptor(1, !inline);
        const mapRows = valueList
          ? [[['a', [first, null]], ['b', []]], null, [], [{ key: 'c', value: [second] }]]
          : [[['a', first], ['b', null]], null, [], [{ key: 'c', value: second }]];
        const values = outerList ? [[mapRows[0], null, []], null, [], [mapRows[3]]] : mapRows;
        const path = [
          ...(outerList ? ['0:list'] : []),
          outerList ? '0:item' : '0:map',
          '0:entries', '1:value', ...(valueList ? ['0:item'] : []),
        ];
        const file = writePrimitiveLanceFile({
          version: { major: 2, minor }, schema: { fields, metadata: new Map() },
          columns: [{ fieldId: 0, values, ...(inline ? { inlineBlobPayloadsByFieldPath: new Map([
            [JSON.stringify(path), Uint8Array.of(65, 66)],
          ]) } : {}) }],
        });
        const reader = await LanceFileReader.open(file, { enableUnstableFileVersion23: true });
        const packedFields = children.map(([name, logicalType]) => ({ name, logicalType, nullable: false }));
        const layers = minor === 2
          ? [3, ...(valueList ? [6] : []), 1, 6, ...(outerList ? [6] : [])]
          : [3, 4, ...(valueList ? [4] : []), ...(outerList ? [4] : [])];
        const decoded = [];
        for await (const page of reader.streamPackedStructColumnLevels(1, packedFields, true, minor === 2 ? [true, false] : [true], layers)) {
          decoded.push(...page.items.map((item) => item.value).filter((item) => item !== undefined));
        }
        assert.equal(decoded.length, 3);
        assert.equal(decoded[1], null);
        for (const [index, expected] of [[0, 65], [2, 66]]) {
          const item = decoded[index];
          assert.equal(item.kind, inline ? 0 : 3);
          assert.equal(item.size, 1n);
          if (inline) assert.equal(file[Number(item.position)], expected);
          else assert.equal(item.blob_uri, 's3://bucket/object');
        }
      }
    }
  });
}

for (const minor of [2, 3]) for (const inline of [true, false]) {
  test(`handles ${inline ? 'inline' : 'external'} Blob descriptors in recursive Maps in Lance 2.${minor}`, async () => {
    for (const outerList of [false, true]) {
      for (const valueList of [false, true]) {
        const fields = [];
        const add = (parent, name, kind, type, nullable = true, metadata = new Map()) => {
          const id = fields.length;
          fields.push(field(id, parent, name, kind, type, nullable, metadata));
          return id;
        };
        const addMap = (parent, name) => {
          const map = add(parent, name, 'repeated', 'map');
          const entries = add(map, 'entries', 'parent', 'struct', false);
          add(entries, 'key', 'leaf', 'string', false);
          return { map, entries };
        };
        const list = outerList ? add(-1, 'list', 'repeated', 'list') : -1;
        const outer = addMap(list, outerList ? 'item' : 'map');
        const intermediate = valueList ? add(outer.entries, 'value', 'repeated', 'list') : outer.entries;
        const inner = addMap(intermediate, valueList ? 'item' : 'value');
        const blob = add(inner.entries, 'value', 'parent', 'struct', true, blobMetadata);
        for (const [name, type] of children) add(blob, name, 'leaf', type, false);
        const innerRows = [['x', descriptor(0, !inline)], ['y', null], ['z', descriptor(1, !inline)]];
        const outerRow = [['a', valueList ? [innerRows, null, []] : innerRows], ['b', null]];
        const values = [outerList ? [outerRow, null, []] : outerRow, null, []];
        const path = [
          ...(outerList ? ['0:list'] : []), outerList ? '0:item' : '0:map',
          '0:entries', '1:value', ...(valueList ? ['0:item'] : []), '0:entries', '1:value',
        ];
        const write = () => writePrimitiveLanceFile({
          version: { major: 2, minor }, schema: { fields, metadata: new Map() },
          columns: [{ fieldId: 0, values, ...(inline ? { inlineBlobPayloadsByFieldPath: new Map([
            [JSON.stringify(path), Uint8Array.of(65, 66)],
          ]) } : {}) }],
        });
        if (outerList && valueList) {
          assert.throws(write, { lanceCode: 'UNSUPPORTED_FEATURE' });
          continue;
        }
        const file = write();
        const reader = await LanceFileReader.open(file, { enableUnstableFileVersion23: true });
        const packedFields = children.map(([name, logicalType]) => ({ name, logicalType, nullable: false }));
        const layers = minor === 2
          ? [3, 1, 6, ...(valueList ? [6] : []), 1, 6, ...(outerList ? [6] : [])]
          : [3, 4, ...(valueList ? [4] : []), 4, ...(outerList ? [4] : [])];
        const decoded = [];
        for await (const page of reader.streamPackedStructColumnLevels(2, packedFields, true,
          minor === 2 ? [true, false, false] : [true], layers)) {
          decoded.push(...page.items.map((item) => item.value).filter((item) => item !== undefined));
        }
        assert.equal(decoded.length, 3);
        assert.equal(decoded[1], null);
        for (const [index, expected] of [[0, 65], [2, 66]]) {
          assert.equal(decoded[index].kind, inline ? 0 : 3);
          assert.equal(decoded[index].size, 1n);
          if (inline) assert.equal(file[Number(decoded[index].position)], expected);
          else assert.equal(decoded[index].blob_uri, 's3://bucket/object');
        }
      }
    }
  });
}
