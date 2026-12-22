import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  Field, FixedSizeList, Float32, Int32, tableFromArrays, vectorFromArray,
} from 'apache-arrow';
import { createLanceDataset, createLanceIvfPqIndex, LanceDataset } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';
import { LanceVectorTopK, readLanceIvfFlatCandidates } from '../dist/table/vector-index-search.js';

const directory = await mkdtemp(join(tmpdir(), 'lance-vector-interop-'));
try {
  let seed = 42;
  const random = () => {
    seed ^= seed << 13;
    seed ^= seed >>> 17;
    seed ^= seed << 5;
    return (seed >>> 0) / 0x1_0000_0000;
  };
  const vectors = Array.from({ length: 2048 }, () =>
    Array.from({ length: 16 }, () => Math.fround(random())));
  const type = new FixedSizeList(16, new Field('item', new Float32(), false));
  const table = tableFromArrays({
    id: vectorFromArray(vectors.map((_, index) => index), new Int32()),
    vector: vectorFromArray(vectors, type),
  });
  const storage = new NodeLanceStorage(join(directory, 'typescript'));
  const dataset = await createLanceDataset(storage, table);
  const vectorId = dataset.schema.find((field) => field.name === 'vector').id;
  await createLanceIvfPqIndex(storage, vectorId, {
    numPartitions: 4, numBits: 8, numSubVectors: 4,
    sampleRate: 128, maxIterations: 4,
  });

  const script = fileURLToPath(new URL('./check-vector-interop.py', import.meta.url));
  const referencePath = join(directory, 'python');
  const processResult = spawnSync(process.env.PYTHON ?? 'python3', [
    script, join(directory, 'typescript'), referencePath,
  ], { stdio: 'inherit' });
  if (processResult.error) throw processResult.error;
  assert.equal(processResult.status, 0, 'Python vector interop failed');

  const reference = await LanceDataset.open(new NodeLanceStorage(referencePath));
  const referenceVector = reference.schema.find((field) => field.name === 'vector').id;
  const referenceId = reference.schema.find((field) => field.name === 'id').id;
  const index = reference.indices[0];
  assert.ok(index, 'Python dataset has no index');
  assert.ok(index.indexVersion >= 1 && index.indexVersion <= 4,
    `Public search must use the Python index version ${index.indexVersion}`);
  assert.ok(index.datasetVersion <= reference.version && index.indexFeatureFlags === 0n &&
    index.fields.includes(referenceVector), 'Python index is unavailable to public search');
  const candidates = await readLanceIvfFlatCandidates(
    reference.storage, reference.manifest, index, referenceVector, vectors[7], 4,
    new LanceVectorTopK(5),
  );
  assert.ok(candidates?.coveredFragments.size, 'Python index could not be searched');
  reference.scanFixedSizeListColumn = () => {
    throw new Error('Public search fell back to a vector scan');
  };
  const result = await reference.searchVector(referenceVector, vectors[7], {
    k: 5, nprobes: 4, fieldIds: [referenceId],
  });
  assert.ok(Array.from(result.getChild('id')).includes(7), 'Python index missed the query vector');
  console.log('TypeScript searched the Python IVF_PQ index');
} finally {
  await rm(directory, { recursive: true, force: true });
}
