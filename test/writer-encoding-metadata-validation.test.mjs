import assert from 'node:assert/strict';
import { test } from 'node:test';
import { writePrimitiveLanceFile } from '../dist/file/primitive-writer.js';

const encoder = new TextEncoder();
const metadata = (name, value) => new Map([[name, encoder.encode(value)]]);
const field = (id, logicalType, kind = 'leaf', parentId = -1, options = {}) => ({
  id, name: `field_${id}`, logicalType, kind, parentId, nullable: false, metadata: new Map(), ...options,
});
const struct = (id, parentId = -1, options) => field(id, 'struct', 'parent', parentId, options);

function rejects(fields, minor, code, message) {
  assert.throws(() => writePrimitiveLanceFile({
    version: { major: 2, minor },
    schema: { fields, metadata: new Map() },
    columns: fields.filter((item) => item.parentId === -1).map((item) => ({
      fieldId: item.id, values: [null],
    })),
  }), { lanceCode: code, message });
}

test('validates encoding metadata on nested fields and versioned descriptors', () => {
  const options = (name, value) => ({ metadata: metadata(`lance-encoding:${name}`, value) });
  rejects([struct(0, -1, options('compression', 'pcodec')), field(1, 'float', 'leaf', 0)],
    3, 'UNSUPPORTED_FEATURE', /Pcodec requires a float scalar or FixedSizeList leaf/u);
  rejects([struct(0, -1, options('bss', 'on')), field(1, 'int32', 'leaf', 0)],
    3, 'INVALID_ARGUMENT', /ByteStreamSplit mode metadata requires a leaf/u);
  rejects([struct(0), field(1, 'fixed_size_list:int32:2', 'leaf', 0, options('axis-delta', 'on:0'))],
    3, 'INVALID_ARGUMENT', /requires a top-level FixedSizeList tensor/u);
  rejects([struct(0), struct(1, 0, options('packed', 'true')), field(2, 'int32', 'leaf', 1)],
    3, 'INVALID_ARGUMENT', /requires a root Struct field/u);
  rejects([struct(0, -1, options('blob', 'true'))],
    1, 'UNSUPPORTED_VERSION', /Blob v2 descriptors require Lance file version 2.2/u);
});

test('validates compression requirements on packed FixedSizeList children', () => {
  const packed = struct(0, -1, { metadata: metadata('lance-encoding:packed', 'true') });
  const compressed = field(1, 'fixed_size_list:int32:2', 'leaf', 0, {
    metadata: metadata('lance-encoding:compression', 'lz4'),
  });
  rejects([packed, compressed], 2, 'UNSUPPORTED_FEATURE', /PackedStruct FixedSizeList values requires a compression encoder/u);
  rejects([packed, compressed], 3, 'UNSUPPORTED_FEATURE', /Planar values requires a compression encoder/u);
});
