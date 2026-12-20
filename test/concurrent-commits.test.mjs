import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { Field, Int32, Schema, Table, tableFromArrays, vectorFromArray } from 'apache-arrow';
import {
  addLanceColumns, appendLanceDataset, compactLanceDataset, createLanceDataset, createLanceZoneMapIndex, deleteLanceRows, LanceDataset, projectLanceSchema, replaceLanceColumns,
  updateLanceDatasetMetadata, updateLanceRows,
} from '../dist/index.js';
import { NodeLanceStorage } from '../dist/node.js';
import { readExact } from '../dist/io/random-access-file.js';
import { readProtoFields } from '../dist/protobuf/wire.js';
import { concatBytes, encodeProtoBytes, encodeProtoString, encodeProtoUint } from '../dist/protobuf/writer.js';
import { writeLanceManifestFile } from '../dist/table/manifest-writer.js';
import { formatLanceManifestPath } from '../dist/table/version-path.js';

const table = (values) => tableFromArrays({ id: vectorFromArray(values, new Int32()) });
const update = (entries, replace = false) => ({ updates: new Map(entries), replace });

async function withStorage(run) {
  const directory = await mkdtemp(join(tmpdir(), 'lance-races-'));
  const storage = new NodeLanceStorage(join(directory, 'table'));
  try {
    await createLanceDataset(storage, table([1, 2]));
    await run(storage);
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
}

function raceAtPublish(storage, concurrent) {
  let armed = true;
  return {
    list: storage.list.bind(storage),
    open: storage.open.bind(storage),
    async writeIfAbsent(path, contents) {
      if (armed && path.startsWith('_versions/') && path.endsWith('.manifest')) {
        armed = false;
        await concurrent(storage);
      }
      return storage.writeIfAbsent(path, contents);
    },
  };
}

test('protects required backfills when concurrent appends or compaction change fragments', async () => {
  const rank = new Field('rank', new Int32(), false);
  const schema = new Schema([rank]);
  const backfill = (fragmentId) => ({ fragmentId, rows: new Table(schema, {
    rank: vectorFromArray([10, 20], rank.type),
  }) });
  await withStorage(async (storage) => {
    const raced = raceAtPublish(storage, (base) => appendLanceDataset(base, table([3, 4])));
    await assert.rejects(() => addLanceColumns(raced, schema, { backfills: [backfill(0n)] }),
      { lanceCode: 'CONFLICT', message: /backfill for concurrent fragment/u });
    assert.equal((await LanceDataset.open(storage)).version, 2n);
  });
  await withStorage(async (storage) => {
    await appendLanceDataset(storage, table([3, 4]));
    const raced = raceAtPublish(storage, (base) => compactLanceDataset(base, { targetRowsPerFragment: 10 }));
    await assert.rejects(() => addLanceColumns(raced, schema, { backfills: [backfill(0n), backfill(1n)] }),
      { lanceCode: 'CONFLICT', message: /Backfill row offsets/u });
    assert.equal((await LanceDataset.open(storage)).version, 4n);
  });
});

test('rebases independent metadata changes across a concurrent update', async () => {
  await withStorage(async (storage) => {
    const raced = raceAtPublish(storage, (base) => updateLanceDatasetMetadata(base, {
      config: update([['first', '1']]), tableMetadata: update([['first', '1']]),
      schemaMetadata: update([['first', '1']]), fieldMetadata: new Map([[0, update([['first', '1']])]]),
    }));
    const result = await updateLanceDatasetMetadata(raced, {
      config: update([['second', '2']]), tableMetadata: update([['second', '2']]),
      schemaMetadata: update([['second', '2']]), fieldMetadata: new Map([[0, update([['second', '2']])]]),
    });
    assert.equal(result.version, 3n);
    assert.equal(result.manifest.config.get('first'), '1');
    assert.equal(result.manifest.config.get('second'), '2');
    assert.deepEqual([...result.manifest.tableMetadata].sort(), [['first', '1'], ['second', '2']]);
    for (const metadata of [result.manifest.schemaMetadata, result.schema[0].metadata]) {
      assert.equal(new TextDecoder().decode(metadata.get('first')), '1');
      assert.equal(new TextDecoder().decode(metadata.get('second')), '2');
    }
  });
});

test('keeps the committed version when a concurrent metadata transaction cannot be read', async () => {
  for (const failOnRead of [1, 2]) {
    await withStorage(async (storage) => {
      const raced = raceAtPublish(storage, (base) => updateLanceDatasetMetadata(base, {
        config: update([['committed', 'yes']]),
      }));
      let transactionReads = 0;
      const unavailable = {
        ...raced,
        async open(path) {
          if (path.startsWith('_transactions/') && ++transactionReads === failOnRead) {
            throw new Error('Transaction storage unavailable');
          }
          return raced.open(path);
        },
      };
      await assert.rejects(() => updateLanceDatasetMetadata(unavailable, {
        config: update([['pending', 'yes']]),
      }), (error) => error.lanceCode === 'CONFLICT' &&
        (failOnRead === 1 ? /cannot read the transaction/u : /cannot read changes/u).test(error.message));
      const committed = await LanceDataset.open(storage);
      assert.equal(committed.version, 2n);
      assert.equal(committed.manifest.config.get('committed'), 'yes');
      assert.equal(committed.manifest.config.has('pending'), false);
    });
  }
});

test('handles metadata rebases across external restores and overwrites', async () => {
  for (const operation of ['restore', 'overwrite']) for (const target of ['config', 'tableMetadata']) {
    await withStorage(async (storage) => {
      const raced = raceAtPublish(storage, async (base) => {
        const current = await LanceDataset.open(base);
        const uuid = '11111111-1111-4111-8111-111111111111';
        const transactionFile = `${current.version}-${uuid}.txn`;
        let operationBytes;
        if (operation === 'restore') {
          operationBytes = encodeProtoBytes(106, encodeProtoUint(1, current.version));
        } else {
          const file = await base.open(`_transactions/${current.manifest.transactionFile}`);
          try {
            const transaction = await readExact(file, 0n, Number(file.size));
            operationBytes = readProtoFields(transaction).find((field) => field.number === 102).encoded;
          } finally { await file.close?.(); }
        }
        const transaction = concatBytes([encodeProtoUint(1, current.version), encodeProtoString(2, uuid), operationBytes]);
        const version = current.version + 1n;
        const manifest = { ...current.manifest, version, transactionFile, transactionSectionPosition: 0n };
        assert.equal(await base.writeIfAbsent(`_transactions/${transactionFile}`, transaction), true);
        assert.equal(await base.writeIfAbsent(formatLanceManifestPath(version), writeLanceManifestFile(manifest, {
          transactionFile, inlineTransaction: transaction, preserveExistingManifest: current.manifest,
        })), true);
      });
      const run = () => updateLanceDatasetMetadata(raced, { [target]: update([['pending', 'yes']]) });
      if (operation === 'restore' && target === 'config') {
        const result = await run();
        assert.equal(result.version, 3n);
        assert.equal(result.manifest.config.get('pending'), 'yes');
      } else {
        await assert.rejects(run, (error) => error.lanceCode === 'CONFLICT' &&
          (operation === 'restore' ? /across restore/u : /across overwrite/u).test(error.message));
        assert.equal((await LanceDataset.open(storage)).version, 2n);
      }
    });
  }
});

test('enforces version preconditions for append, delete, and update', async () => {
  const operations = [
    (storage, options) => appendLanceDataset(storage, table([3]), options),
    (storage, options) => deleteLanceRows(storage, [{ fragmentId: 0n, rowOffsets: [0n] }], options),
    (storage, options) => updateLanceRows(storage, [{ fragmentId: 0n, rowOffsets: [0n], rows: table([9]) }], options),
  ];
  for (const operation of operations) {
    await withStorage(async (storage) => {
      for (const expectedVersion of [0n, -1n, 1, '1']) {
        await assert.rejects(() => operation(storage, { expectedVersion }), { lanceCode: 'INVALID_ARGUMENT' });
      }
      const raced = raceAtPublish(storage, (base) => appendLanceDataset(base, table([4])));
      await assert.rejects(() => operation(raced, { expectedVersion: 1n }), { lanceCode: 'CONFLICT' });
      assert.equal((await LanceDataset.open(storage)).version, 2n);
      await assert.rejects(() => operation(storage, { expectedVersion: 1n }), { lanceCode: 'CONFLICT' });
      assert.equal((await operation(storage, { expectedVersion: 2n })).version, 3n);
    });
  }
});

test('rejects overlapping and replacement metadata changes', async () => {
  for (const [first, second] of [
    [update([['key', 'first']]), update([['key', 'second']])],
    [update([['first', '1']], true), update([['second', '2']])],
    [update([['first', '1']]), update([['second', '2']], true)],
  ]) {
    await withStorage(async (storage) => {
      const raced = raceAtPublish(storage, (base) => updateLanceDatasetMetadata(base, { config: first }));
      await assert.rejects(() => updateLanceDatasetMetadata(raced, { config: second }), { lanceCode: 'CONFLICT' });
      assert.equal((await LanceDataset.open(storage)).version, 2n);
    });
  }
});

function legacyMetadataTransactions(storage) {
  const encodeLegacy = (transaction) => concatBytes(readProtoFields(transaction).map((field) => {
    if (field.number !== 110) return field.encoded;
    const updates = readProtoFields(field.bytes).flatMap((entry) => {
      if (entry.number === 6 || entry.number === 8) {
        return readProtoFields(entry.bytes).filter((item) => item.number === 1)
          .map((item) => encodeProtoBytes(entry.number === 6 ? 1 : 3, item.bytes));
      }
      if (entry.number !== 9) return [entry.encoded];
      const mapping = readProtoFields(entry.bytes);
      const id = mapping.find((item) => item.number === 1);
      const changes = mapping.find((item) => item.number === 2);
      const entries = readProtoFields(changes.bytes).filter((item) => item.number === 1)
        .map((item) => encodeProtoBytes(5, item.bytes));
      return [encodeProtoBytes(4, concatBytes([id.encoded, encodeProtoBytes(2, concatBytes(entries))]))];
    });
    return encodeProtoBytes(110, concatBytes(updates));
  }));
  return {
    list: storage.list.bind(storage),
    open: storage.open.bind(storage),
    writeIfAbsent(path, contents) {
      return storage.writeIfAbsent(path, path.startsWith('_transactions/') ? encodeLegacy(contents) : contents);
    },
  };
}

test('preserves conflict detection for legacy metadata transactions', async () => {
  for (const target of ['config', 'schemaMetadata', 'fieldMetadata', 'independent']) {
    await withStorage(async (storage) => {
      await updateLanceDatasetMetadata(storage, {
        config: update([['shared', 'same']]), schemaMetadata: update([['shared', 'same']]),
        fieldMetadata: new Map([[0, update([['shared', 'same']])]]),
      });
      const raced = raceAtPublish(storage, (base) => updateLanceDatasetMetadata(legacyMetadataTransactions(base), {
        config: update([['shared', 'same']]), schemaMetadata: update([['shared', 'same']]),
        fieldMetadata: new Map([[0, update([['shared', 'same']])]]), tableMetadata: update([['changed', 'yes']]),
      }));
      const changes = target === 'independent' ? {
        config: update([['independent', 'new']]), schemaMetadata: update([['independent', 'new']]),
        fieldMetadata: new Map([[0, update([['independent', 'new']])]]),
      } : target === 'fieldMetadata'
        ? { fieldMetadata: new Map([[0, update([['shared', 'new']])]]) }
        : { [target]: update([['shared', 'new']]) };
      const run = () => updateLanceDatasetMetadata(raced, changes);
      if (target !== 'independent') await assert.rejects(run, { lanceCode: 'CONFLICT' });
      else {
        const result = await run();
        assert.equal(result.manifest.config.get('independent'), 'new');
        assert.equal(new TextDecoder().decode(result.schema[0].metadata.get('independent')), 'new');
      }
    });
  }
});

test('rebases schema projections and protects concurrently replaced fields', async () => {
  await withStorage(async (storage) => {
    const raced = raceAtPublish(storage, (base) => updateLanceDatasetMetadata(base, { config: update([['key', 'value']]) }));
    const result = await projectLanceSchema(raced, { renames: [{ fieldId: 0, name: 'key' }] });
    assert.equal(result.version, 3n);
    assert.equal(result.schema[0].name, 'key');
    assert.equal(result.manifest.config.get('key'), 'value');
  });
  await withStorage(async (storage) => {
    const raced = raceAtPublish(storage, (base) => replaceLanceColumns(base, [{ fragmentId: 0n, rows: table([3, 4]) }]));
    await assert.rejects(() => projectLanceSchema(raced, { dropFieldIds: [0] }), { lanceCode: 'CONFLICT' });
    assert.equal((await LanceDataset.open(storage)).version, 2n);
  });
});

test('rebases table metadata across schema projections and protects schema metadata', async () => {
  await withStorage(async (storage) => {
    await addLanceColumns(storage, new Schema([new Field('rank', new Int32(), true)]));
    const raced = raceAtPublish(storage, (base) => projectLanceSchema(base, {
      renames: [{ fieldId: 0, name: 'key' }],
    }));
    const result = await updateLanceDatasetMetadata(raced, {
      tableMetadata: update([['owner', 'data']]),
    });
    assert.equal(result.schema[0].name, 'key');
    assert.equal(result.manifest.tableMetadata.get('owner'), 'data');
  });
  for (const changes of [
    { schemaMetadata: update([['source', 'events']]) },
    { fieldMetadata: new Map([[0, update([['description', 'identifier']])]]) },
  ]) {
    await withStorage(async (storage) => {
      const raced = raceAtPublish(storage, (base) => projectLanceSchema(base, {
        renames: [{ fieldId: 0, name: 'key' }],
      }));
      await assert.rejects(() => updateLanceDatasetMetadata(raced, changes), { lanceCode: 'CONFLICT' });
      assert.equal((await LanceDataset.open(storage)).schema[0].name, 'key');
    });
  }
});

async function ids(dataset) {
  const values = [];
  for await (const value of dataset.scanPrimitiveColumn(0)) values.push(value);
  return values;
}

test('rebases concurrent appends and preserves both fragments', async () => {
  await withStorage(async (storage) => {
    const raced = raceAtPublish(storage, (base) => appendLanceDataset(base, table([3])));
    const result = await appendLanceDataset(raced, table([4]));
    assert.equal(result.version, 3n);
    assert.deepEqual(await ids(result), [1, 2, 3, 4]);
    assert.deepEqual(result.manifest.fragments.map((fragment) => fragment.id), [0n, 1n, 2n]);
  });
});

test('rebases deletes across appends and merges concurrent deletion vectors', async () => {
  await withStorage(async (storage) => {
    const raced = raceAtPublish(storage, (base) => appendLanceDataset(base, table([3])));
    const result = await deleteLanceRows(raced, [{ fragmentId: 0n, rowOffsets: [0] }]);
    assert.equal(result.version, 3n);
    assert.deepEqual(await ids(result), [2, 3]);
  });
  await withStorage(async (storage) => {
    const raced = raceAtPublish(storage, (base) => deleteLanceRows(base, [{ fragmentId: 0n, rowOffsets: [0] }]));
    const result = await deleteLanceRows(raced, [{ fragmentId: 0n, rowOffsets: [1] }]);
    assert.equal(result.version, 3n);
    assert.deepEqual(await ids(result), []);
    assert.equal((await result.getFragmentDeletionVector(0n)).cardinality, 2n);
  });
});

test('rejects append rebasing across an incompatible deletion', async () => {
  await withStorage(async (storage) => {
    const raced = raceAtPublish(storage, (base) => deleteLanceRows(base, [{ fragmentId: 0n, rowOffsets: [0] }]));
    await assert.rejects(() => appendLanceDataset(raced, table([3])), { lanceCode: 'CONFLICT' });
    assert.deepEqual(await ids(await LanceDataset.open(storage)), [2]);
  });
});

test('rebases row updates across appends and independent deletions', async () => {
  await withStorage(async (storage) => {
    const raced = raceAtPublish(storage, (base) => appendLanceDataset(base, table([3])));
    const result = await updateLanceRows(raced, [{ fragmentId: 0n, rowOffsets: [0], rows: table([10]) }]);
    assert.equal(result.version, 3n);
    assert.deepEqual(await ids(result), [2, 3, 10]);
  });
  await withStorage(async (storage) => {
    const raced = raceAtPublish(storage, (base) => deleteLanceRows(base, [{ fragmentId: 0n, rowOffsets: [0] }]));
    const result = await updateLanceRows(raced, [{ fragmentId: 0n, rowOffsets: [1], rows: table([20]) }]);
    assert.equal(result.version, 3n);
    assert.deepEqual(await ids(result), [20]);
    assert.deepEqual(result.manifest.fragments.map((fragment) => fragment.id), [1n]);
  });
});

test('rejects row updates when their target changes or retries are exhausted', async () => {
  const selection = [{ fragmentId: 0n, rowOffsets: [0], rows: table([10]) }];
  for (const [concurrent, options, message] of [
    [(base) => deleteLanceRows(base, [{ fragmentId: 0n, rowOffsets: [0] }]), {}, /deleted during a concurrent commit/u],
    [(base) => replaceLanceColumns(base, [{ fragmentId: 0n, rows: table([3, 4]) }]), {}, /cannot automatically rebase/u],
    [(base) => appendLanceDataset(base, table([3])), { maxCommitRetries: 0 }, /retry limit/u],
  ]) {
    await withStorage(async (storage) => {
      const raced = raceAtPublish(storage, concurrent);
      await assert.rejects(() => updateLanceRows(raced, selection, options), (error) =>
        error.lanceCode === 'CONFLICT' && message.test(error.message));
      assert.equal((await LanceDataset.open(storage)).version, 2n);
    });
  }
  await withStorage(async (storage) => {
    const blocked = {
      list: storage.list.bind(storage), open: storage.open.bind(storage),
      writeIfAbsent(path, contents) {
        return path.startsWith('_versions/') ? Promise.resolve(false) : storage.writeIfAbsent(path, contents);
      },
    };
    await assert.rejects(() => updateLanceRows(blocked, selection), (error) =>
      error.lanceCode === 'CONFLICT' && /next Lance manifest version already exists/u.test(error.message));
    assert.equal((await LanceDataset.open(storage)).version, 1n);
  });
});

test('rebases nullable column additions across appends and other additions', async () => {
  const schema = (name) => new Schema([new Field(name, new Int32(), true)]);
  await withStorage(async (storage) => {
    const raced = raceAtPublish(storage, (base) => appendLanceDataset(base, table([3])));
    const result = await addLanceColumns(raced, schema('rank'));
    assert.equal(result.version, 3n);
    assert.deepEqual(await ids(result), [1, 2, 3]);
    const rank = result.schema.find((field) => field.name === 'rank');
    const values = [];
    for await (const value of result.scanPrimitiveColumn(rank.id)) values.push(value);
    assert.deepEqual(values, [null, null, null]);
  });
  await withStorage(async (storage) => {
    const raced = raceAtPublish(storage, (base) => addLanceColumns(base, schema('first')));
    const result = await addLanceColumns(raced, schema('second'));
    assert.equal(result.version, 3n);
    assert.deepEqual(result.schema.map((field) => field.name), ['id', 'first', 'second']);
    assert.equal(new Set(result.schema.map((field) => field.id)).size, 3);
  });
});

test('rebases config across column merges and protects schema metadata', async () => {
  const added = new Schema([new Field('rank', new Int32(), true)]);
  await withStorage(async (storage) => {
    const raced = raceAtPublish(storage, (base) => addLanceColumns(base, added));
    const result = await updateLanceDatasetMetadata(raced, { config: update([['owner', 'table']]) });
    assert.equal(result.version, 3n);
    assert.equal(result.manifest.config.get('owner'), 'table');
    assert.deepEqual(result.schema.map((field) => field.name), ['id', 'rank']);
  });
  for (const changes of [
    { schemaMetadata: update([['owner', 'schema']]) },
    { fieldMetadata: new Map([[0, update([['owner', 'field']])]]) },
  ]) {
    await withStorage(async (storage) => {
      const raced = raceAtPublish(storage, (base) => addLanceColumns(base, added));
      await assert.rejects(() => updateLanceDatasetMetadata(raced, changes),
        { lanceCode: 'CONFLICT', message: /across merge/u });
      assert.equal((await LanceDataset.open(storage)).version, 2n);
    });
  }
});

test('rejects concurrent column additions with the same name', async () => {
  await withStorage(async (storage) => {
    const schema = new Schema([new Field('rank', new Int32(), true)]);
    const raced = raceAtPublish(storage, (base) => addLanceColumns(base, schema));
    await assert.rejects(() => addLanceColumns(raced, schema), { lanceCode: 'CONFLICT' });
    assert.equal((await LanceDataset.open(storage)).version, 2n);
  });
});

test('cleans up staged Zone Map files when the transaction cannot be written', async () => {
  await withStorage(async (storage) => {
    const staged = [];
    const failing = {
      list: storage.list.bind(storage), open: storage.open.bind(storage),
      deleteIfExists: storage.deleteIfExists.bind(storage),
      async writeIfAbsent(path, contents) {
        if (path.startsWith('_transactions/')) return false;
        const written = await storage.writeIfAbsent(path, contents);
        if (written && path.startsWith('_indices/')) staged.push(path);
        return written;
      },
    };
    await assert.rejects(() => createLanceZoneMapIndex(failing, 0, { rowsPerZone: 2 }), { lanceCode: 'IO_FAILURE' });
    assert.equal(staged.length, 1);
    assert.deepEqual(await storage.listRecursive('_indices'), []);
    assert.equal((await LanceDataset.open(storage)).version, 1n);
  });
});
