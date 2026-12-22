import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Int32, tableFromArrays, vectorFromArray } from 'apache-arrow';
import { appendLanceDataset, createLanceDataset } from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';
import { readProtoFields } from '../dist/protobuf/wire.js';
import { concatBytes, encodeProtoBytes, encodeProtoUint } from '../dist/protobuf/writer.js';
import { readLanceManifestFile } from '../dist/table/manifest-file.js';
import { encodeLanceManifestFragment, writeLanceManifestFile } from '../dist/table/manifest-writer.js';

const table = (id) => tableFromArrays({ id: vectorFromArray([id], new Int32()) });
const invalid = (message) => ({ lanceCode: 'INVALID_ARGUMENT', message });

test('preserves parsed manifest fields and validates fragment rewrite plans', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-manifest-preserve-'));
  try {
    const storage = new NodeLanceStorage(directory);
    await createLanceDataset(storage, table(0));
    await appendLanceDataset(storage, table(1));
    const dataset = await appendLanceDataset(storage, table(2));
    const base = dataset.manifest;
    const [first, second, third] = base.fragments;
    const next = { ...base, version: base.version + 1n };
    const options = { preserveExistingManifest: base };
    const parsed = (await readLanceManifestFile(writeLanceManifestFile(next, options))).manifest;
    assert.equal(parsed.version, next.version);
    assert.deepEqual(parsed.fragments.map((fragment) => fragment.id), [first.id, second.id, third.id]);

    assert.throws(() => writeLanceManifestFile({ ...next, dataFormat: undefined }, options),
      invalid(/requires a data format/u));
    assert.throws(() => writeLanceManifestFile(next, { preserveExistingManifest: { ...base } }),
      invalid(/parsed base manifest/u));
    assert.throws(() => writeLanceManifestFile({ ...next, indexSectionPosition: 0n }, options),
      invalid(/index metadata/u));
    assert.throws(() => writeLanceManifestFile(next, { ...options, indexSection: Uint8Array.of(1) }),
      invalid(/index metadata/u));

    const group = (oldFragments, newFragments = []) => ({ oldFragments, newFragments });
    for (const groups of [[group([])], [group([first, third])], [group([third, second])],
      [group([{ ...first, id: 99n }])]]) {
      assert.throws(() => writeLanceManifestFile(next, { ...options, rewrittenFragmentGroups: groups }),
        invalid(/rewrite group/u));
    }
    assert.throws(() => writeLanceManifestFile(next, { ...options,
      rewrittenFragmentGroups: [group([first]), group([first])],
    }), invalid(/updated and rewritten/u));
    assert.throws(() => writeLanceManifestFile(next, { ...options,
      updatedFragments: [{ fragment: first, preserveFrom: first }], rewrittenFragmentGroups: [group([first])],
    }), invalid(/updated and rewritten/u));
    assert.throws(() => writeLanceManifestFile(next, { ...options,
      appendedFragments: [third], rewrittenFragmentGroups: [group([first], [first])],
    }), invalid(/rewrite cannot be combined/u));
    assert.throws(() => writeLanceManifestFile(next, { ...options,
      updatedFragments: [{ fragment: { ...first, id: 99n }, preserveFrom: { ...first, id: 99n } }],
    }), invalid(/absent from the base manifest/u));

    const replacement = { ...first, id: 99n };
    const rewritten = (await readLanceManifestFile(writeLanceManifestFile(next, { ...options,
      rewrittenFragmentGroups: [group([first, second], [replacement])],
    }))).manifest;
    assert.deepEqual(rewritten.fragments.map((fragment) => fragment.id), [third.id, 99n]);
  } finally { await rm(directory, { recursive: true, force: true }); }
});

test('preserves fragment files only when their parsed origins match', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-fragment-preserve-'));
  try {
    const dataset = await createLanceDataset(new NodeLanceStorage(directory), table(1));
    const fragment = dataset.manifest.fragments[0];
    const file = fragment.files[0];
    assert.throws(() => encodeLanceManifestFragment({ ...fragment, id: 99n }, fragment),
      invalid(/matching fragment id/u));
    assert.throws(() => encodeLanceManifestFragment(fragment, { ...fragment }), invalid(/parsed base fragment/u));
    assert.throws(() => encodeLanceManifestFragment(fragment, fragment, [], [
      { index: 0, file, preserveFrom: { ...file } },
    ]), invalid(/matching base file/u));
    assert.throws(() => encodeLanceManifestFragment(fragment, fragment, [], [
      { index: 1, file, preserveFrom: file },
    ]), invalid(/absent from the base fragment/u));
    const updated = { ...file, path: 'replacement.lance' };
    const bytes = writeLanceManifestFile({ ...dataset.manifest, version: 2n }, {
      preserveExistingManifest: dataset.manifest,
      updatedFragments: [{ fragment, preserveFrom: fragment, updatedFiles: [{ index: 0, file: updated, preserveFrom: file }] }],
    });
    assert.equal((await readLanceManifestFile(bytes)).manifest.fragments[0].files[0].path, updated.path);
  } finally { await rm(directory, { recursive: true, force: true }); }
});

test('keeps future manifest, fragment, and data file fields when updating a file', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'lance-manifest-extensions-'));
  try {
    const dataset = await createLanceDataset(new NodeLanceStorage(directory), table(1));
    const bytes = writeLanceManifestFile(dataset.manifest);
    const footer = bytes.subarray(bytes.length - 16);
    const offset = Number(new DataView(footer.buffer, footer.byteOffset, footer.byteLength).getBigUint64(0, true));
    const length = new DataView(bytes.buffer, bytes.byteOffset + offset, 4).getUint32(0, true);
    const payload = bytes.subarray(offset + 4, offset + 4 + length);
    const extend = (message, fieldNumber, transform) => concatBytes(readProtoFields(message).map((field) =>
      field.number === fieldNumber ? encodeProtoBytes(field.number, transform(field.bytes)) : field.encoded));
    const extended = concatBytes([
      extend(payload, 2, (fragment) => concatBytes([
        extend(fragment, 2, (file) => concatBytes([file, encodeProtoUint(102, 12n)])),
        encodeProtoUint(101, 11n),
      ])),
      encodeProtoUint(100, 10n),
    ]);
    const size = new Uint8Array(4);
    new DataView(size.buffer).setUint32(0, extended.length, true);
    const original = (await readLanceManifestFile(concatBytes([
      bytes.subarray(0, offset), size, extended, footer,
    ]))).manifest;
    const fragment = original.fragments[0];
    const file = fragment.files[0];
    const replacement = { ...file, path: 'replacement.lance' };
    const written = writeLanceManifestFile({ ...original, version: 2n }, {
      preserveExistingManifest: original,
      updatedFragments: [{ fragment, preserveFrom: fragment,
        updatedFiles: [{ index: 0, file: replacement, preserveFrom: file }] }],
    });
    const newOffset = Number(new DataView(written.buffer, written.byteOffset + written.length - 16, 8).getBigUint64(0, true));
    const newLength = new DataView(written.buffer, written.byteOffset + newOffset, 4).getUint32(0, true);
    const fields = readProtoFields(written.subarray(newOffset + 4, newOffset + 4 + newLength));
    const fragmentFields = readProtoFields(fields.find((field) => field.number === 2).bytes);
    const fileFields = readProtoFields(fragmentFields.find((field) => field.number === 2).bytes);
    assert.equal(fields.find((field) => field.number === 100).integer, 10n);
    assert.equal(fragmentFields.find((field) => field.number === 101).integer, 11n);
    assert.equal(fileFields.find((field) => field.number === 102).integer, 12n);
    assert.equal((await readLanceManifestFile(written)).manifest.fragments[0].files[0].path, replacement.path);
  } finally { await rm(directory, { recursive: true, force: true }); }
});
