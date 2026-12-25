import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import * as arrow from 'arrow-typescript';
import { createLanceDataset, LanceDataset } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

function plain(value) {
  if (value === null || typeof value !== 'object') return value;
  if (Array.isArray(value) || ArrayBuffer.isView(value) || typeof value[Symbol.iterator] === 'function') {
    return Array.from(value, plain);
  }
  return Object.fromEntries(Object.entries(value).map(([key, item]) => [key, plain(item)]));
}

function shape(path, leaf, mask) {
  const nullable = (index) => Boolean(mask & (1 << index));
  let type = leaf === 'tensor' ? ({ kind: 'fixedSizeList', size: 2, child: arrow.field('item', 'int32', nullable(5)) })
    : leaf === 'null' ? 'null' : leaf === 'bool' ? 'bool' : 'int32';
  let value = (mode, seed) => leaf === 'tensor' ? [seed, nullable(5) && mode !== 'full' ? null : seed + 1]
    : leaf === 'null' ? null : leaf === 'bool' ? Boolean(seed % 2) : seed;
  for (let index = path.length - 1; index >= 0; index -= 1) {
    const kind = path[index];
    const childType = type;
    const child = value;
    const childNullable = nullable(index + 1) || (leaf === 'null' && index === path.length - 1);
    const childValue = (mode, seed) => childNullable && mode === 'null' ? null : child(mode, seed);
    if (kind === 'struct') {
      const tagNullable = nullable((index + 3) % 6);
      type = arrow.struct([arrow.field('child', childType, childNullable), arrow.field('tag', 'utf8', tagNullable)]);
      value = (mode, seed) => ({ child: childValue(mode, seed),
        tag: tagNullable && mode !== 'full' ? null : `tag-${seed}` });
    } else if (kind === 'map') {
      const numericKey = Boolean(mask & 2);
      type = ({ kind: 'map', child: arrow.field('entries', arrow.struct([
        arrow.field('key', numericKey ? 'int32' : 'utf8', false), arrow.field('value', childType, childNullable),
      ]), false), keysSorted: false });
      value = (mode, seed) => mode === 'empty' ? new Map() : new Map([
        [numericKey ? 1 : 'a', childValue(mode, seed)],
        [numericKey ? 2 : 'b', childNullable && mode === 'mixed' ? null : childValue('full', seed + 1)],
      ]);
    } else {
      const listKind = kind === 'large' ? 'largeList' : 'list';
      type = ({ kind: listKind, child: arrow.field('item', childType, childNullable) });
      value = (mode, seed) => mode === 'empty' ? [] : [childValue(mode, seed),
        childNullable && mode === 'mixed' ? null : childValue('full', seed + 1)];
    }
  }
  return { type, value, rootNullable: nullable(0) || leaf === 'null' };
}

const paths = [
  [], ['struct'], ['list'], ['map'], ['struct', 'map'], ['list', 'map'], ['map', 'list'],
  ['map', 'struct', 'list'], ['list', 'struct', 'map'], ['map', 'map', 'struct'],
  ['struct', 'list', 'struct', 'map'], ['list', 'map', 'struct', 'list'],
];

for (const path of paths) test(`round-trips nullable ${path.join('/') || 'root'} values`, async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-nested-nullability-'));
  try {
    for (const mask of [0, 1, 3, 5, 10, 21, 31, 63]) {
      for (const leaf of ['int', 'tensor', 'null', 'bool']) {
        const { type, value, rootNullable } = shape(path, leaf, mask);
        const values = ['full', 'null', 'empty', 'mixed', 'full'].map((mode, index) =>
          index === 1 && rootNullable ? null : value(mode, index + 1));
        const vector = arrow.vectorFromArray(values, type);
        const expected = Array.from(vector, plain);
        const table = arrow.tableFromArrays({ value: vector }, arrow.schema([arrow.field('value', type, rootNullable)]));
        const storage = new NodeLanceStorage(join(directory, `${mask}-${leaf}`));
        await createLanceDataset(storage, table, { fileVersion: { major: 2, minor: 3 } });
        const dataset = await LanceDataset.open(storage, { enableUnstableFileVersion23: true });
        const actual = [];
        for await (const batch of dataset.scanBatches([0], { batchSize: 2 })) {
          actual.push(...Array.from(batch.getChildAt(0), plain));
        }
        const context = `${path.join('/')}: ${mask}, ${leaf}`;
        assert.deepEqual(actual, expected, context);
        const indices = [4, 0, 3, 1, 0, 2];
        const selected = await dataset.take(indices, [0]);
        assert.deepEqual(Array.from(selected.getChildAt(0), plain), indices.map((index) => expected[index]), context);
      }
    }
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});
