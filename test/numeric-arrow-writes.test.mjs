import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Field, FixedSizeList, Float32, Float64, Int8, Int64, Schema, Table, Uint32, vectorFromArray } from 'apache-arrow';
import { createLanceDataset, LanceDataset } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';

for (const minor of [1, 2, 3]) {
  test(`writes sliced and chunked numeric Arrow vectors in Lance 2.${minor}`, async () => {
    const directory = await mkdtemp(join(tmpdir(), 'lance-numeric-arrow-'));
    try {
      for (const [index, [scalar, numbers]] of [
        [new Float32(), [0, 1.25, -2.5, 3.75, 4]],
        [new Float64(), [0, 1.25, -2.5, 3.75, 4]],
        [new Int8(), [0, -7, 4, 127, -128]],
        [new Uint32(), [0, 1, 4, 4294967295, 10]],
        [new Int64(), [0n, -9007199254740995n, 4n, 9007199254740995n, 10n]],
      ].entries()) {
        const tensor = new FixedSizeList(2, new Field('item', scalar, true));
        const numeric = vectorFromArray(numbers, scalar);
        const tensors = vectorFromArray([[numbers[0], numbers[1]], null, [null, numbers[2]],
          [numbers[3], null], [numbers[4], numbers[0]]], tensor);
        const slicedNumeric = numeric.slice(1, 3).concat(numeric.slice(3, 5));
        const slicedTensors = tensors.slice(1, 3).concat(tensors.slice(3, 5));
        const expectedNumbers = Array.from(slicedNumeric);
        const expectedTensors = Array.from(slicedTensors, (row) => row === null ? null : Array.from(row));
        const input = new Table(new Schema([new Field('number', scalar, true), new Field('tensor', tensor, true)]), {
          number: slicedNumeric, tensor: slicedTensors,
        });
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
