import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import * as arrow from 'arrow-typescript';
import { createLanceDataset, LanceDataset } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

for (const minor of [1, 2, 3]) {
  test(`writes sliced and chunked numeric Arrow vectors in Lance 2.${minor}`, async () => {
    const directory = await mkdtemp(join(tmpdir(), 'lance-numeric-arrow-'));
    try {
      for (const [index, [scalar, numbers]] of [
        ['float32', [0, 1.25, -2.5, 3.75, 4]],
        ['float64', [0, 1.25, -2.5, 3.75, 4]],
        ['int8', [0, -7, 4, 127, -128]],
        ['uint32', [0, 1, 4, 4294967295, 10]],
        ['int64', [0n, -9007199254740995n, 4n, 9007199254740995n, 10n]],
      ].entries()) {
        const tensor = arrow.fixedSizeList(scalar, 2, true);
        const numeric = arrow.vectorFromArray(numbers, scalar);
        const tensors = arrow.vectorFromArray([[numbers[0], numbers[1]], null, [null, numbers[2]],
          [numbers[3], null], [numbers[4], numbers[0]]], tensor);
        const slicedNumeric = new arrow.ChunkedVector(numeric.type, [numeric.slice(1, 3), numeric.slice(3, 5)]);
        const slicedTensors = new arrow.ChunkedVector(tensors.type, [tensors.slice(1, 3), tensors.slice(3, 5)]);
        const expectedNumbers = Array.from(slicedNumeric);
        const expectedTensors = Array.from(slicedTensors, (row) => row === null ? null : Array.from(row));
        const input = arrow.tableFromArrays({
          number: slicedNumeric, tensor: slicedTensors,
        }, arrow.schema([arrow.field('number', scalar, true), arrow.field('tensor', tensor, true)]));
        const storage = new NodeLanceStorage(join(directory, String(index)));
        await createLanceDataset(storage, input, { fileVersion: { major: 2, minor } });
        const dataset = await LanceDataset.open(storage, { enableUnstableFileVersion23: minor === 3 });
        const numbersRead = [], tensorsRead = [];
        for await (const batch of dataset.scanBatches([0, 1])) {
          numbersRead.push(...batch.getChildAt(0));
          tensorsRead.push(...Array.from(batch.getChildAt(1), (row) => row === null ? null : Array.from(row)));
        }
        assert.deepEqual(numbersRead, expectedNumbers, scalar.toString());
        assert.deepEqual(tensorsRead, expectedTensors, scalar.toString());
      }
    } finally { await rm(directory, { recursive: true, force: true }); }
  });
}
