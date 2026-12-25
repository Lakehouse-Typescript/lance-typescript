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

function shape(layers) {
  const inner = arrow.fixedSizeList('int32', 3, true);
  let type = arrow.fixedSizeList(inner, 2, true);
  let make = (seed) => seed % 4 === 0 ? null : [[seed, null, seed + 1], seed % 2 ? null : [0, -seed, 2]];
  for (const layer of [...layers].reverse()) {
    const childType = type;
    const child = make;
    if (layer === 'struct') {
      type = arrow.struct([arrow.field('tag', 'utf8', false), arrow.field('child', childType, true)]);
      make = (seed) => seed % 7 === 0 ? null : { tag: `tag-${seed}`, child: child(seed + 1) };
    } else {
      const listKind = layer === 'large' ? 'largeList' : 'list';
      type = ({ kind: listKind, child: arrow.field('item', childType, true) });
      make = (seed) => seed % 5 === 0 ? [] : [child(seed + 1), null, child(seed + 2)];
    }
  }
  return { type, make };
}

const paths = [
  ['struct', 'struct', 'list', 'struct'],
  ['list', 'struct', 'struct'],
  ['large', 'list', 'struct'],
  ['struct', 'large', 'list'],
];

for (const minor of [2, 3]) {
  test(`scans nested nullable tensors in Lance 2.${minor}`, async () => {
    const directory = await mkdtemp(join(tmpdir(), 'lance-interleaved-tensors-'));
    try {
      for (const [index, path] of paths.entries()) {
        if (minor === 2 && index === 3) continue;
        const { type, make } = shape(path);
        const vector = arrow.vectorFromArray([make(1), null, make(5), make(8)], type);
        const expected = Array.from(vector, plain);
        const table = arrow.tableFromArrays({ value: vector }, arrow.schema([arrow.field('value', type, true)]));
        const storage = new NodeLanceStorage(join(directory, String(index)));
        await createLanceDataset(storage, table, { fileVersion: { major: 2, minor } });
        const dataset = await LanceDataset.open(storage, { enableUnstableFileVersion23: minor === 3 });
        const scanned = [];
        for await (const batch of dataset.scanBatches([0], { batchSize: 2 })) {
          scanned.push(...Array.from(batch.getChildAt(0), plain));
        }
        assert.deepEqual(scanned, expected, path.join('/'));
        const selected = await dataset.take([3n, 0n, 1n, 3n, 2n], [0]);
        assert.deepEqual(Array.from(selected.getChildAt(0), plain),
          [expected[3], expected[0], null, expected[3], expected[2]], path.join('/'));
      }
    } finally { await rm(directory, { recursive: true, force: true }); }
  });
}
