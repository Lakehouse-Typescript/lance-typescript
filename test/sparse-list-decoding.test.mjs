import assert from 'node:assert/strict';
import { test } from 'node:test';
import { decodeListPage } from '../dist/table/dataset.js';
import { FIXED_SIZE_LIST_ITEM_NULLABILITY_METADATA_KEY } from '../dist/file/fixed-size-list.js';

const list = { id: 0, parentId: -1, kind: 'repeated', logicalType: 'list', nullable: true };
const leaf = { id: 1, parentId: 0, kind: 'leaf', logicalType: 'fixed_size_list:fixed_size_list:int32:2:2',
  nullable: true, metadata: new Map([[FIXED_SIZE_LIST_ITEM_NULLABILITY_METADATA_KEY, new TextEncoder().encode('1,1')]]) };
const page = {
  numRows: 3n, layers: [],
  items: [1, undefined, undefined, undefined, undefined, undefined, undefined, undefined, 5, 6, 7, 8]
    .map((value) => value === undefined ? {} : { value }),
  sparseStructure: { outerDomainSize: 3, terminalDomainSize: 12, layers: [
    { kind: 'list', parentDomainSize: 3, childDomainSize: 3, offsets: [0, 2, 2, 3], valid: [true, false, true] },
    { kind: 'fixed_size_list', parentDomainSize: 3, childDomainSize: 6, dimension: 2, valid: [true, false, true] },
    { kind: 'fixed_size_list', parentDomainSize: 6, childDomainSize: 12, dimension: 2,
      valid: [true, false, true, true, true, true] },
    { kind: 'validity', parentDomainSize: 12, childDomainSize: 12,
      valid: [true, false, true, true, true, true, true, true, true, true, true, true] },
  ] },
};

test('reconstructs nested sparse FixedSizeLists within Lists', () => {
  assert.deepEqual(decodeListPage(page, [list], leaf), [
    [[[1, null], null], null], null, [[[5, 6], [7, 8]]],
  ]);
});

test('enforces nullability at every sparse FixedSizeList level', () => {
  const requiredItems = (flags) => ({ ...leaf, metadata: new Map([
    [FIXED_SIZE_LIST_ITEM_NULLABILITY_METADATA_KEY, new TextEncoder().encode(flags)],
  ]) });
  for (const required of [{ ...leaf, nullable: false }, requiredItems('0,1'), requiredItems('1,0')]) {
    assert.throws(() => decodeListPage(page, [list], required), { lanceCode: 'CORRUPT_FILE' });
  }
});

test('handles omitted and explicit all-valid Struct layers around sparse Lists', () => {
  const outer = { id: 0, parentId: -1, kind: 'parent', logicalType: 'struct', nullable: true };
  const inner = { id: 1, parentId: 0, kind: 'parent', logicalType: 'struct', nullable: false };
  const childList = { ...list, id: 2, parentId: 1 };
  const child = { ...leaf, id: 3, parentId: 2, logicalType: 'int32', metadata: new Map() };
  const validity = (valid) => ({ kind: 'validity', parentDomainSize: valid.length, childDomainSize: valid.length, valid });
  const listLayer = { kind: 'list', parentDomainSize: 3, childDomainSize: 3,
    offsets: [0, 2, 2, 3], valid: [true, true, true] };
  const outerValidity = validity([true, false, true]);
  const leafValidity = validity([true, false, true]);
  const makePage = (layers) => ({ numRows: 3n, layers: [], items: [{ value: 1 }, {}, { value: 3 }],
    sparseStructure: { outerDomainSize: 3, terminalDomainSize: 3, layers } });
  const options = { outerStructFields: [inner, outer] };
  for (const middle of [[], [validity([true, true, true])]]) {
    const input = makePage([outerValidity, ...middle, listLayer, leafValidity]);
    assert.deepEqual(decodeListPage(input, [childList], child, options), [[1, null], null, [3]]);
  }
  const masked = makePage([outerValidity, validity([true, false, true]), listLayer, leafValidity]);
  assert.deepEqual(decodeListPage(masked, [childList], child, options), [[1, null], null, [3]]);
  const invalid = makePage([outerValidity, validity([false, true, true]), listLayer, leafValidity]);
  assert.throws(() => decodeListPage(invalid, [childList], child, options), { lanceCode: 'CORRUPT_FILE' });
});

test('reconstructs sparse Map Struct values and validates their entry domains', () => {
  const map = { ...list, logicalType: 'map' };
  const value = { id: 3, parentId: 1, name: 'value', kind: 'parent', logicalType: 'struct', nullable: true };
  const nested = { id: 4, parentId: 3, name: 'nested', kind: 'parent', logicalType: 'struct', nullable: false };
  const number = { ...leaf, id: 5, parentId: 4, name: 'number', logicalType: 'int32', metadata: new Map() };
  const layers = [
    { kind: 'list', parentDomainSize: 3, childDomainSize: 3, offsets: [0, 2, 2, 3], valid: [true, false, true] },
    { kind: 'validity', parentDomainSize: 3, childDomainSize: 3, valid: [true, false, true] },
    { kind: 'validity', parentDomainSize: 3, childDomainSize: 3, valid: [true, true, false] },
  ];
  const input = { numRows: 3n, layers: [], items: [{ value: 10 }, {}, {}],
    sparseStructure: { outerDomainSize: 3, terminalDomainSize: 3, layers } };
  const options = { mapEntriesStruct: true, decodeStructItems: true, structFields: [nested, value] };
  assert.deepEqual(decodeListPage(input, [map], number, options), [
    [{ nested: { number: 10 } }, null], null, [{ nested: { number: null } }],
  ]);
  for (const index of [0, 1, 2]) {
    const invalid = layers.map((layer, position) => position === index ? { ...layer, childDomainSize: 4 } : layer);
    assert.throws(() => decodeListPage({ ...input, sparseStructure: { ...input.sparseStructure, layers: invalid } },
      [map], number, options), { lanceCode: 'CORRUPT_FILE' });
  }
});

test('keeps nullable tensor values distinct from Map entry validity', () => {
  const map = { ...list, logicalType: 'map' };
  const value = { id: 3, parentId: 1, name: 'value', kind: 'parent', logicalType: 'struct', nullable: true };
  const tensor = { ...leaf, id: 4, parentId: 3, name: 'tensor', logicalType: 'fixed_size_list:int32:2',
    metadata: new Map([[FIXED_SIZE_LIST_ITEM_NULLABILITY_METADATA_KEY, new TextEncoder().encode('1')]]) };
  const input = { numRows: 1n, layers: [], valueFixedSizeListDimensions: [2],
    items: [{ value: [1, null] }, {}, {}, { value: [4, 5] }], sparseStructure: {
      outerDomainSize: 1, terminalDomainSize: 4, layers: [
        { kind: 'list', parentDomainSize: 1, childDomainSize: 4, offsets: [0, 4], valid: [true] },
        { kind: 'validity', parentDomainSize: 4, childDomainSize: 4, valid: [true, false, true, true] },
        { kind: 'validity', parentDomainSize: 4, childDomainSize: 4, valid: [true, true, false, true] },
      ],
    } };
  assert.deepEqual(decodeListPage(input, [map], tensor, {
    mapEntriesStruct: true, decodeStructItems: true, structFields: [value],
  }), [[{ tensor: [1, null] }, null, { tensor: null }, { tensor: [4, 5] }]]);
});

test('reads structural tensor validity after non-nullable Map entries', () => {
  const map = { ...list, logicalType: 'map' };
  const tensor = { ...leaf, logicalType: 'fixed_size_list:int32:2',
    metadata: new Map([[FIXED_SIZE_LIST_ITEM_NULLABILITY_METADATA_KEY, new TextEncoder().encode('1')]]) };
  const layers = [
    { kind: 'list', parentDomainSize: 1, childDomainSize: 2, offsets: [0, 2], valid: [true] },
    { kind: 'validity', parentDomainSize: 2, childDomainSize: 2, valid: [true, true] },
    { kind: 'fixed_size_list', parentDomainSize: 2, childDomainSize: 4, dimension: 2, valid: [true, false] },
    { kind: 'validity', parentDomainSize: 4, childDomainSize: 4, valid: [true, false, false, false] },
  ];
  const input = { numRows: 1n, layers: [], items: [{ value: 7 }, {}, {}, {}],
    sparseStructure: { outerDomainSize: 1, terminalDomainSize: 4, layers } };
  assert.deepEqual(decodeListPage(input, [map], tensor), [[[7, null], null]]);
  const invalid = layers.map((layer, index) => index === 1 ? { ...layer, valid: [true, false] } : layer);
  assert.throws(() => decodeListPage({ ...input, sparseStructure: { ...input.sparseStructure, layers: invalid } },
    [map], tensor), { lanceCode: 'CORRUPT_FILE' });
});

test('rejects inconsistent sparse List domains and offsets', () => {
  const layers = page.sparseStructure.layers;
  const withLayers = (changed) => ({ ...page, sparseStructure: { ...page.sparseStructure, layers: changed } });
  const replace = (index, patch) => withLayers(layers.map((layer, position) =>
    position === index ? { ...layer, ...patch } : layer));
  for (const [input, message] of [
    [{ ...page, numRows: 2n }, /domains do not match/],
    [{ ...page, items: page.items.slice(1) }, /domains do not match/],
    [replace(0, { offsets: [0, 2, 1, 3] }), /List child range is invalid/],
    [replace(0, { offsets: [0, 2, 3] }), /List offsets do not match/],
    [replace(0, { valid: [true] }), /List offsets do not match/],
    [replace(1, { dimension: 3 }), /FixedSizeList layers do not match/],
    [replace(1, { childDomainSize: 5 }), /structural domains do not join/],
    [withLayers([...layers, layers.at(-1)]), /one terminal leaf validity layer/],
  ]) assert.throws(() => decodeListPage(input, [list], leaf), { lanceCode: /CORRUPT_FILE|UNSUPPORTED_FEATURE/, message });
  assert.throws(() => decodeListPage(page, [{ ...list, nullable: false }], leaf),
    { lanceCode: 'CORRUPT_FILE', message: /null for a non-nullable field/ });
});
