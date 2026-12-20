import assert from 'node:assert/strict';
import { test } from 'node:test';
import { validateLanceRowLineageMetadata } from '../dist/table/manifest.js';
import { writeLanceRowIdSequence, writeLanceRowDatasetVersionRunSequence } from '../dist/table/row-lineage.js';

const stable = 2n;
const spilled = 1n << 11n;
const inline = { kind: 'inline', bytes: writeLanceRowIdSequence([5n, 6n]) };
const version = { kind: 'inline', bytes: writeLanceRowDatasetVersionRunSequence(2n, 1n) };
const column = { kind: 'column' };
const fragment = (sequences = {}, files = []) => ({ id: 0n, physicalRows: 2n, files, ...sequences });
const file = (fieldIds, columnIndices, fileMajorVersion = 2) => ({ fieldIds, columnIndices, fileMajorVersion });

test('validates paired row-lineage flags and inline row IDs', () => {
  const check = (reader, writer, fragments, nextRowId) =>
    validateLanceRowLineageMetadata(reader, writer, fragments, nextRowId);
  assert.doesNotThrow(() => check(0n, 0n, [fragment()]));
  assert.doesNotThrow(() => check(stable, stable, [fragment({ rowIdSequence: inline,
    createdAtVersionSequence: version })], 7n));
  for (const [reader, writer, fragments, next, message] of [
    [stable, 0n, [], undefined, /stable-row-ID.*paired/u],
    [0n, stable, [], undefined, /stable-row-ID.*paired/u],
    [spilled, 0n, [], undefined, /spilled row-lineage.*paired/u],
    [0n, spilled, [], undefined, /spilled row-lineage.*paired/u],
    [0n, 0n, [fragment({ rowIdSequence: inline })], undefined, /requires stable row IDs/u],
    [stable, stable, [fragment()], undefined, /no row ID sequence/u],
    [stable, stable, [fragment({ rowIdSequence: inline })], 6n, /next row id/u],
    [stable, stable, [fragment({ rowIdSequence: column })], undefined, /require both feature flags/u],
  ]) assert.throws(() => check(reader, writer, fragments, next), { lanceCode: 'CORRUPT_FILE', message });
});

test('validates physical mappings for spilled row-lineage columns', () => {
  const flags = stable | spilled;
  const check = (files) => validateLanceRowLineageMetadata(flags, flags, [fragment({
    rowIdSequence: column, createdAtVersionSequence: column, lastUpdatedAtVersionSequence: column,
  }, files)]);
  assert.doesNotThrow(() => check([file([-3, -4, -5], [0, 1, 2])]));
  for (const [files, message] of [
    [[], /exactly one matching data file/u],
    [[file([-3, -3], [0, 1])], /exactly one matching data file/u],
    [[file([-3, -4, -5], [0, -1, 2])], /must map to a Lance v2 physical column/u],
    [[file([-3, -4, -5], [0, 1])], /must map to a Lance v2 physical column/u],
    [[file([-3, -4, -5], [0, 1, 2], 0)], /must map to a Lance v2 physical column/u],
  ]) assert.throws(() => check(files), { lanceCode: 'CORRUPT_FILE', message });
});
