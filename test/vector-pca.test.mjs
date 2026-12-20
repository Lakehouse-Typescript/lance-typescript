import assert from 'node:assert/strict';
import { test } from 'node:test';
import { readLancePcaModel } from '../dist/table/vector-index-search.js';
import {
  encodeLancePcaModel, normalizeLancePcaParams, projectLancePcaVector, trainLancePcaModel,
} from '../dist/table/vector-pca.js';
import { concatBytes, encodeProtoBytes as bytes, encodeProtoUint as uint } from '../dist/protobuf/writer.js';

const rows = (vectors) => vectors.map((vector) => ({ vector }));
const close = (actual, expected, tolerance = 1e-5) => assert.ok(Math.abs(actual - expected) < tolerance,
  `${actual} differs from ${expected}`);

test('trains stable principal components and round-trips their tensors', () => {
  const model = trainLancePcaModel(rows([[-4, 0, 0], [4, 0, 0], [0, -2, 0], [0, 2, 0]]), 3, { dimension: 2 });
  assert.deepEqual(model.mean, [0, 0, 0]);
  assert.deepEqual(model.transformMatrix, [1, 0, 0, 0, 1, 0]);
  assert.deepEqual(readLancePcaModel(encodeLancePcaModel(model)), model);
  assert.deepEqual(projectLancePcaVector([3, 5, 7], model), [3, 5]);

  const rotated = trainLancePcaModel(rows([[-3, -6, 0], [0, 0, 0], [3, 6, 0]]), 3, { dimension: 1 });
  close(rotated.transformMatrix[0], 1 / Math.sqrt(5));
  close(rotated.transformMatrix[1], 2 / Math.sqrt(5));
  close(projectLancePcaVector([1, 2, 0], rotated)[0], Math.sqrt(5));
  const samples = rows(Array.from({ length: 50 }, (_, i) => [i, i % 7, i % 3]));
  const options = { dimension: 2, sampleSize: 10, samplingSeed: 0 };
  assert.deepEqual(trainLancePcaModel(samples, 3, options), trainLancePcaModel(samples, 3, options));
  assert.notDeepEqual(trainLancePcaModel(samples, 3, options), trainLancePcaModel(samples, 3, { ...options, samplingSeed: 2 ** 32 }));
});

test('validates PCA training, model encoding, and projection boundaries', () => {
  for (const [options, dimension, count, code] of [
    [{ dimension: 0 }, 3, 5, 'INVALID_ARGUMENT'], [{ dimension: 3 }, 3, 5, 'INVALID_ARGUMENT'],
    [{ dimension: 1, sampleSize: 1 }, 3, 5, 'INVALID_ARGUMENT'],
    [{ dimension: 1, samplingSeed: -1 }, 3, 5, 'INVALID_ARGUMENT'],
    [{ dimension: 2 }, 3, 2, 'INVALID_ARGUMENT'], [{ dimension: 1 }, 100_000, 5, 'UNSUPPORTED_FEATURE'],
  ]) assert.throws(() => normalizeLancePcaParams(options, dimension, count), { lanceCode: code });
  for (const vectors of [
    [[1, 2], [3]], [[1, 2], [Infinity, 3]], [[1, 2], [1e100, 3]], [[1, 2], [1, 2]],
    [[1, 2], [NaN, 3]],
  ]) assert.throws(() => trainLancePcaModel(rows(vectors), 2, { dimension: 1 }), { lanceCode: 'INVALID_ARGUMENT' });
  assert.throws(() => trainLancePcaModel(rows([[1, 2, 3], [2, 4, 6], [3, 6, 9]]), 3, { dimension: 2 }),
    { lanceCode: 'INVALID_ARGUMENT', message: /effective rank/ });
  const model = { inputDimension: 2, outputDimension: 1, transformMatrix: [2, 0], mean: [0, 0] };
  assert.throws(() => encodeLancePcaModel({ ...model, mean: [0] }), { lanceCode: 'INVALID_ARGUMENT' });
  assert.throws(() => encodeLancePcaModel({ ...model, transformMatrix: [NaN, 0] }), { lanceCode: 'INVALID_ARGUMENT' });
  for (const [query, inputModel] of [
    [[1], model], [[Infinity, 0], model], [[1e100, 0], model], [[3e38, 0], model],
    [[3e38, 0], { ...model, mean: [-3e38, 0] }],
  ]) assert.throws(() => projectLancePcaVector(query, inputModel), { lanceCode: 'INVALID_ARGUMENT' });
});

test('rejects malformed PCA model tensors', () => {
  const tensor = (type, shape, data) => concatBytes([
    uint(1, BigInt(type)), ...shape.map((dimension) => uint(2, BigInt(dimension))), bytes(3, data),
  ]);
  const floats = (...values) => new Uint8Array(new Float32Array(values).buffer);
  const model = (matrix, mean) => concatBytes([uint(1, 1n), bytes(2, matrix), bytes(3, mean)]);
  const matrix = tensor(2, [1, 2], floats(1, 0));
  const mean = tensor(2, [2], floats(0, 0));
  assert.deepEqual(readLancePcaModel(model(matrix, mean)).transformMatrix, [1, 0]);
  for (const value of [
    concatBytes([model(matrix, mean), uint(1, 1n)]),
    concatBytes([model(matrix, mean), bytes(2, matrix)]),
    concatBytes([model(matrix, mean), bytes(3, mean)]),
    model(tensor(2, [1, 2], floats(1)), mean),
    model(tensor(2, [1, 2], floats(Infinity, 0)), mean),
    model(tensor(1, [1, 2], new Uint8Array(4)), mean),
    model(matrix, tensor(2, [3], floats(0, 0, 0))),
    model(tensor(2, [2, 1], floats(1, 0)), mean),
  ]) assert.throws(() => readLancePcaModel(value), { lanceCode: 'CORRUPT_FILE' });
});
