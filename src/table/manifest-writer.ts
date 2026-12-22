import { LanceError } from '../errors.js';
import {
  concatBytes,
  encodeProtoBytes,
  encodeProtoInt32,
  encodeProtoString,
  encodeProtoUint,
} from '../protobuf/writer.js';
import { encodeLanceFieldDescriptor } from '../file/writer.js';
import {
  assertLanceWritableManifest,
  getEncodedLanceManifestDataFileFields,
  getEncodedLanceManifestFields,
  getEncodedLanceManifestFragmentFields,
} from './manifest.js';
import type {
  LanceFragmentTreeChild,
  LanceFragmentTreeMutation,
  LanceFragmentTreeRoot,
  LanceManifest,
  LanceManifestDataFile,
  LanceManifestDeletionFile,
  LanceManifestFragment,
  LanceManifestFragmentTree,
} from './manifest.js';

function encodeBytesMapEntry(key: string, value: Uint8Array): Uint8Array {
  return concatBytes([encodeProtoString(1, key), encodeProtoBytes(2, value)]);
}

function encodeStringMapEntry(key: string, value: string): Uint8Array {
  return concatBytes([encodeProtoString(1, key), encodeProtoString(2, value)]);
}

function encodeCommitMetadata(manifest: LanceManifest): readonly Uint8Array[] {
  const now = Date.now();
  const seconds = Math.floor(now / 1000);
  const nanos = (now - seconds * 1000) * 1_000_000;
  return [
    encodeProtoBytes(7, concatBytes([
      encodeProtoUint(1, BigInt(seconds)),
      encodeProtoUint(2, BigInt(nanos)),
    ])),
    encodeProtoBytes(13, concatBytes([
      encodeProtoString(1, 'lance-typescript'),
      encodeProtoString(2, '0.2.0'),
    ])),
    ...(manifest.branch === undefined ? [] : [encodeProtoString(20, manifest.branch)]),
  ];
}

function encodeDataFile(
  file: LanceManifestDataFile,
  preserveFrom?: LanceManifestDataFile,
): Uint8Array {
  const replacements = new Map<number, readonly Uint8Array[]>([
    [1, [encodeProtoString(1, file.path)]],
    [2, file.fieldIds.map((fieldId) => encodeProtoInt32(2, fieldId))],
    [3, file.columnIndices.map((columnIndex) => encodeProtoInt32(3, columnIndex))],
    [4, [encodeProtoUint(4, BigInt(file.fileMajorVersion))]],
    [5, [encodeProtoUint(5, BigInt(file.fileMinorVersion))]],
    [6, [encodeProtoUint(6, file.fileSizeBytes)]],
    [7, file.baseId === undefined ? [] : [encodeProtoUint(7, BigInt(file.baseId))]],
    [8, file.fileMetadataSizeBytes === 0n ? [] : [encodeProtoUint(8, file.fileMetadataSizeBytes)]],
  ]);
  const encodedFields = preserveFrom === undefined
    ? undefined
    : getEncodedLanceManifestDataFileFields(preserveFrom);
  if (encodedFields === undefined) {
    return concatBytes([...replacements.values()].flat());
  }
  const written = new Set<number>();
  const chunks: Uint8Array[] = [];
  for (const field of encodedFields) {
    const replacement = replacements.get(field.number);
    if (replacement === undefined) chunks.push(field.encoded);
    else if (!written.has(field.number)) {
      chunks.push(...replacement);
      written.add(field.number);
    }
  }
  for (const [number, replacement] of replacements) {
    if (!written.has(number)) chunks.push(...replacement);
  }
  return concatBytes(chunks);
}

export function encodeLanceManifestDataFile(
  file: LanceManifestDataFile,
  preserveFrom?: LanceManifestDataFile,
): Uint8Array {
  return encodeDataFile(file, preserveFrom);
}

function encodeDeletionFileValue(deletion: LanceManifestDeletionFile): Uint8Array {
  const chunks: Uint8Array[] = [
    encodeProtoUint(1, BigInt(deletion.fileType)),
    encodeProtoUint(2, deletion.readVersion),
    encodeProtoUint(3, deletion.id),
  ];
  if (deletion.numDeletedRows !== undefined) {
    chunks.push(encodeProtoUint(4, deletion.numDeletedRows));
  }
  if (deletion.path !== undefined) chunks.push(encodeProtoString(5, deletion.path));
  if (deletion.baseId !== undefined) chunks.push(encodeProtoUint(7, BigInt(deletion.baseId)));
  if (deletion.inline !== undefined) chunks.push(encodeProtoBytes(8, deletion.inline));
  return concatBytes(chunks);
}

function encodeDeletionFile(fragment: LanceManifestFragment): Uint8Array | undefined {
  const deletion = fragment.deletionFile;
  return deletion === undefined ? undefined : encodeDeletionFileValue(deletion);
}

function encodeLineageSequence(
  sequence: LanceManifestFragment['rowIdSequence'],
  inlineField: number,
  columnField: number,
): readonly Uint8Array[] {
  if (sequence === undefined) return [];
  if (sequence.kind === 'inline') return [encodeProtoBytes(inlineField, sequence.bytes)];
  return [encodeProtoBytes(columnField, new Uint8Array(0))];
}

function encodeFragment(
  fragment: LanceManifestFragment,
  preserveExistingFragment?: LanceManifestFragment,
  appendedFiles: readonly LanceManifestDataFile[] = [],
  updatedFiles: readonly {
    readonly index: number;
    readonly file: LanceManifestDataFile;
    readonly preserveFrom: LanceManifestDataFile;
  }[] = [],
  removedFiles: readonly { readonly index: number }[] = [],
  replaceOverlays = false,
): Uint8Array {
  if (preserveExistingFragment !== undefined) {
    if (preserveExistingFragment.id !== fragment.id) {
      throw new LanceError('INVALID_ARGUMENT', 'Fragment preservation requires a matching fragment id');
    }
    const encodedFields = getEncodedLanceManifestFragmentFields(preserveExistingFragment);
    if (encodedFields === undefined) {
      throw new LanceError('INVALID_ARGUMENT', 'Fragment preservation requires a parsed base fragment');
    }
    const preservesDeletion = fragment.deletionFile === preserveExistingFragment.deletionFile;
    const lineageReplacements = [
      {
        fieldNumbers: [5, 12],
        current: fragment.rowIdSequence,
        previous: preserveExistingFragment.rowIdSequence,
        inlineField: 5,
        columnField: 12,
      },
      {
        fieldNumbers: [7, 13],
        current: fragment.lastUpdatedAtVersionSequence,
        previous: preserveExistingFragment.lastUpdatedAtVersionSequence,
        inlineField: 7,
        columnField: 13,
      },
      {
        fieldNumbers: [9, 14],
        current: fragment.createdAtVersionSequence,
        previous: preserveExistingFragment.createdAtVersionSequence,
        inlineField: 9,
        columnField: 14,
      },
    ].filter((lineage) => lineage.current !== lineage.previous);
    const replacedLineageFields = new Set(lineageReplacements.flatMap((lineage) => lineage.fieldNumbers));
    const updatedFilesByIndex = new Map(updatedFiles.map((update) => [update.index, update]));
    const removedFileIndexes = new Set(removedFiles.map((file) => file.index));
    const chunks: Uint8Array[] = [];
    let fileIndex = 0;
    for (const field of encodedFields) {
      if (field.number === 2) {
        const baseFile = preserveExistingFragment.files[fileIndex];
        if (baseFile === undefined) {
          throw new LanceError('CORRUPT_FILE', 'Fragment data file bytes do not match parsed files');
        }
        if (removedFileIndexes.has(fileIndex)) {
          updatedFilesByIndex.delete(fileIndex);
          fileIndex += 1;
          continue;
        }
        const update = updatedFilesByIndex.get(fileIndex);
        if (update === undefined) chunks.push(field.encoded);
        else {
          if (update.preserveFrom !== baseFile) {
            throw new LanceError('INVALID_ARGUMENT', 'Data file preservation requires a matching base file');
          }
          chunks.push(encodeProtoBytes(2, encodeLanceManifestDataFile(update.file, update.preserveFrom)));
          updatedFilesByIndex.delete(fileIndex);
        }
        fileIndex += 1;
        continue;
      }
      if (field.number === 3 && !preservesDeletion) continue;
      if (field.number === 11 && replaceOverlays) continue;
      if (replacedLineageFields.has(field.number)) continue;
      chunks.push(field.encoded);
    }
    if (fileIndex !== preserveExistingFragment.files.length) {
      throw new LanceError('CORRUPT_FILE', 'Fragment data file bytes do not match parsed files');
    }
    if (updatedFilesByIndex.size !== 0) {
      throw new LanceError('INVALID_ARGUMENT', 'Cannot update a data file that is absent from the base fragment');
    }
    for (const file of appendedFiles) chunks.push(encodeProtoBytes(2, encodeDataFile(file)));
    for (const lineage of lineageReplacements) {
      chunks.push(...encodeLineageSequence(lineage.current, lineage.inlineField, lineage.columnField));
    }
    if (!preservesDeletion) {
      const deletion = encodeDeletionFile(fragment);
      if (deletion !== undefined) chunks.push(encodeProtoBytes(3, deletion));
    }
    if (replaceOverlays) {
      for (const overlay of fragment.overlays) chunks.push(encodeProtoBytes(11, overlay));
    }
    return concatBytes(chunks);
  }
  const chunks: Uint8Array[] = [];
  if (fragment.id !== 0n) chunks.push(encodeProtoUint(1, fragment.id));
  for (const file of fragment.files) chunks.push(encodeProtoBytes(2, encodeDataFile(file)));
  const deletion = encodeDeletionFile(fragment);
  if (deletion !== undefined) chunks.push(encodeProtoBytes(3, deletion));
  if (fragment.physicalRows !== 0n) chunks.push(encodeProtoUint(4, fragment.physicalRows));
  chunks.push(...encodeLineageSequence(fragment.rowIdSequence, 5, 12));
  chunks.push(...encodeLineageSequence(fragment.lastUpdatedAtVersionSequence, 7, 13));
  chunks.push(...encodeLineageSequence(fragment.createdAtVersionSequence, 9, 14));
  for (const overlay of fragment.overlays) chunks.push(encodeProtoBytes(11, overlay));
  for (const [key, value] of fragment.metadata) {
    chunks.push(encodeProtoBytes(16, encodeStringMapEntry(key, value)));
  }
  return concatBytes(chunks);
}

export function encodeLanceManifestFragment(
  fragment: LanceManifestFragment,
  preserveExistingFragment?: LanceManifestFragment,
  appendedFiles: readonly LanceManifestDataFile[] = [],
  updatedFiles: readonly {
    readonly index: number;
    readonly file: LanceManifestDataFile;
    readonly preserveFrom: LanceManifestDataFile;
  }[] = [],
  removedFiles: readonly { readonly index: number }[] = [],
  replaceOverlays = false,
): Uint8Array {
  return encodeFragment(
    fragment,
    preserveExistingFragment,
    appendedFiles,
    updatedFiles,
    removedFiles,
    replaceOverlays,
  );
}

function encodeBasePath(base: LanceManifest['basePaths'][number]): Uint8Array {
  const chunks: Uint8Array[] = [];
  if (base.id !== 0) chunks.push(encodeProtoUint(1, BigInt(base.id)));
  if (base.name !== undefined) chunks.push(encodeProtoString(2, base.name));
  if (base.isDatasetRoot) chunks.push(encodeProtoUint(3, 1n));
  chunks.push(encodeProtoString(4, base.path));
  return concatBytes(chunks);
}

function encodeFragmentTreeChild(child: LanceFragmentTreeChild): Uint8Array {
  const chunks = [
    encodeProtoString(1, child.path),
    ...(child.baseId === undefined ? [] : [encodeProtoUint(2, BigInt(child.baseId))]),
    encodeProtoUint(3, child.minKey),
    encodeProtoUint(4, child.numKeys),
    encodeProtoUint(5, BigInt(child.height)),
    encodeProtoUint(6, BigInt(child.numChildren)),
    encodeProtoUint(7, child.totalRows),
    encodeProtoUint(8, child.objectSize),
    encodeProtoUint(9, child.materializedThroughActionSequence),
    encodeProtoUint(10, child.visibleRows),
  ];
  return concatBytes(chunks);
}

function encodeProtoSInt64(field: number, value: bigint): Uint8Array {
  if (value < -0x8000_0000_0000_0000n || value > 0x7fff_ffff_ffff_ffffn) {
    throw new LanceError('INVALID_ARGUMENT', 'Fragment-tree mutation delta exceeds sint64');
  }
  const encoded = BigInt.asUintN(64, (value << 1n) ^ (value >> 63n));
  return encodeProtoUint(field, encoded);
}

function encodeFragmentTreeMutationAction(mutation: LanceFragmentTreeMutation): Uint8Array {
  const action = mutation.action;
  let variant: Uint8Array;
  if (action.kind === 'upsert_fragment') {
    variant = encodeProtoBytes(1, encodeFragment(action.fragment));
  } else if (action.kind === 'remove_fragment') {
    variant = encodeProtoUint(2, action.fragmentId);
  } else if (action.kind === 'add_data_file') {
    variant = encodeProtoBytes(3, concatBytes([
      encodeProtoUint(1, action.fragmentId),
      encodeProtoBytes(2, encodeDataFile(action.file)),
    ]));
  } else if (action.kind === 'remove_data_file') {
    variant = encodeProtoBytes(4, concatBytes([
      encodeProtoUint(1, action.fragmentId),
      encodeProtoString(2, action.path),
    ]));
  } else if (action.kind === 'add_deletion_file') {
    variant = encodeProtoBytes(5, concatBytes([
      encodeProtoUint(1, action.fragmentId),
      encodeProtoBytes(2, encodeDeletionFileValue(action.deletionFile)),
    ]));
  } else if (action.kind === 'clear_deletion_file') {
    variant = encodeProtoBytes(6, encodeProtoUint(1, action.fragmentId));
  } else {
    variant = encodeProtoBytes(7, concatBytes([
      encodeProtoUint(1, action.fragmentId),
      encodeProtoString(2, action.expectedPath),
      encodeProtoString(3, action.path),
      encodeProtoUint(4, action.fileSizeBytes),
      ...(action.baseId === undefined ? [] : [encodeProtoUint(5, BigInt(action.baseId))]),
    ]));
  }
  return concatBytes([
    encodeProtoUint(1, mutation.actionSequence),
    encodeProtoBytes(2, variant),
    encodeProtoSInt64(3, mutation.fragmentCountDelta),
    encodeProtoSInt64(4, mutation.totalRowsDelta),
    encodeProtoSInt64(5, mutation.visibleRowsDelta),
  ]);
}

function encodeFragmentTreeRoot(root: LanceFragmentTreeRoot): Uint8Array {
  return concatBytes([
    ...root.children.map((child) => encodeProtoBytes(1, encodeFragmentTreeChild(child))),
    ...root.buffer.map((mutation) => encodeProtoBytes(2, encodeFragmentTreeMutationAction(mutation))),
    encodeProtoUint(3, root.nextActionSequence),
  ]);
}

function encodeFragmentTreeMetadata(tree: LanceManifestFragmentTree): Uint8Array {
  const chunks = tree.root.kind === 'inline'
    ? [encodeProtoBytes(1, encodeFragmentTreeRoot(tree.root.value))]
    : [encodeProtoBytes(2, tree.root.uuid)];
  chunks.push(...tree.mutationsSinceRoot.map((mutation) =>
    encodeProtoBytes(3, encodeFragmentTreeMutationAction(mutation))));
  chunks.push(encodeProtoUint(4, tree.nextActionSequence));
  return encodeProtoBytes(1, concatBytes(chunks));
}

function encodeManifestProto(
  manifest: LanceManifest,
  transactionFile: string | undefined,
  transactionSectionPosition: bigint | undefined,
  indexSectionPosition: bigint | undefined,
  preserveExistingManifest: LanceManifest | undefined,
  replaceSchema: boolean,
  replaceSchemaMetadata: boolean,
  replaceConfig: boolean,
  replaceTableMetadata: boolean,
  replaceMaxAllocatedFieldId: boolean,
  replaceBasePaths: boolean,
  appendedFragments: readonly LanceManifestFragment[],
  updatedFragments: readonly {
    readonly fragment: LanceManifestFragment;
    readonly preserveFrom: LanceManifestFragment;
    readonly appendedFiles?: readonly LanceManifestDataFile[];
    readonly updatedFiles?: readonly {
      readonly index: number;
      readonly file: LanceManifestDataFile;
      readonly preserveFrom: LanceManifestDataFile;
    }[];
    readonly removedFiles?: readonly { readonly index: number }[];
    readonly replaceOverlays?: boolean;
  }[],
  rewrittenFragmentGroups: readonly {
    readonly oldFragments: readonly LanceManifestFragment[];
    readonly newFragments: readonly LanceManifestFragment[];
  }[],
): Uint8Array {
  if (manifest.dataFormat === undefined) {
    throw new LanceError('INVALID_ARGUMENT', 'A writable Lance manifest requires a data format');
  }
  if (manifest.fragmentTreePresent && (manifest.fragmentTree === undefined || manifest.fragments.length !== 0 ||
      (preserveExistingManifest !== undefined && !preserveExistingManifest.fragmentTreePresent))) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Fragment-tree updates require the fragment-tree transaction writer');
  }
  if (preserveExistingManifest !== undefined) {
    const encodedFields = getEncodedLanceManifestFields(preserveExistingManifest);
    if (encodedFields === undefined) {
      throw new LanceError('INVALID_ARGUMENT', 'Manifest preservation requires a parsed base manifest');
    }
    const replacedFields = new Set([3, 6, 7, 9, 10, 11, 12, 13, 20, 21, 23]);
    if (manifest.fragmentTreePresent || preserveExistingManifest.fragmentTreePresent) {
      replacedFields.add(22);
    }
    const replaceNextRowId = manifest.nextRowId !== undefined &&
      manifest.nextRowId !== preserveExistingManifest.nextRowId;
    if (replaceNextRowId) replacedFields.add(14);
    if (replaceSchemaMetadata) replacedFields.add(5);
    if (replaceConfig) replacedFields.add(16);
    if (replaceTableMetadata) replacedFields.add(19);
    if (replaceMaxAllocatedFieldId) replacedFields.add(24);
    if (replaceBasePaths) replacedFields.add(18);
    const updates = new Map(updatedFragments.map((update) => [update.preserveFrom.id, update]));
    const rewrites = new Map<bigint, {
      readonly firstFragmentId: bigint;
      readonly newFragments: readonly LanceManifestFragment[];
    }>();
    for (const group of rewrittenFragmentGroups) {
      if (group.oldFragments.length === 0) {
        throw new LanceError('INVALID_ARGUMENT', 'A fragment rewrite group must replace at least one fragment');
      }
      const positions = group.oldFragments.map((fragment) =>
        preserveExistingManifest.fragments.findIndex((candidate) => candidate.id === fragment.id));
      if (positions.some((position) => position < 0) ||
          positions.some((position, index) => index > 0 && position !== positions[index - 1]! + 1)) {
        throw new LanceError('INVALID_ARGUMENT', 'A fragment rewrite group must contain existing contiguous fragments');
      }
      const firstFragmentId = group.oldFragments[0]!.id;
      for (const fragment of group.oldFragments) {
        if (rewrites.has(fragment.id) || updates.has(fragment.id)) {
          throw new LanceError('INVALID_ARGUMENT', 'A fragment cannot be updated and rewritten in the same manifest');
        }
        rewrites.set(fragment.id, { firstFragmentId, newFragments: group.newFragments });
      }
    }
    if (rewrittenFragmentGroups.some((group) => group.newFragments.length > 0) && appendedFragments.length > 0) {
      throw new LanceError('INVALID_ARGUMENT', 'A fragment rewrite cannot be combined with appended fragments');
    }
    const chunks: Uint8Array[] = [];
    const fragmentChunks: { readonly id: bigint; readonly bytes: Uint8Array }[] = [];
    let fragmentIndex = 0;
    let schemaWritten = false;
    for (const field of encodedFields) {
      if (field.number === 1 && replaceSchema) {
        if (!schemaWritten) {
          for (const schemaField of manifest.fields) {
            chunks.push(encodeProtoBytes(1, encodeLanceFieldDescriptor(schemaField)));
          }
          schemaWritten = true;
        }
        continue;
      }
      if (field.number === 2) {
        const baseFragment = preserveExistingManifest.fragments[fragmentIndex++];
        if (baseFragment === undefined) {
          throw new LanceError('CORRUPT_FILE', 'Manifest fragment bytes do not match parsed fragments');
        }
        const rewrite = rewrites.get(baseFragment.id);
        if (rewrite !== undefined) {
          if (baseFragment.id === rewrite.firstFragmentId) {
            for (const fragment of rewrite.newFragments) {
              fragmentChunks.push({ id: fragment.id, bytes: encodeProtoBytes(2, encodeFragment(fragment)) });
            }
          }
          rewrites.delete(baseFragment.id);
          continue;
        }
        const update = updates.get(baseFragment.id);
        if (update === undefined) fragmentChunks.push({ id: baseFragment.id, bytes: field.encoded });
        else {
          fragmentChunks.push({ id: update.fragment.id, bytes: encodeProtoBytes(2, encodeFragment(
            update.fragment,
            update.preserveFrom,
            update.appendedFiles,
            update.updatedFiles,
            update.removedFiles,
            update.replaceOverlays,
          )) });
          updates.delete(baseFragment.id);
        }
        continue;
      }
      if (!replacedFields.has(field.number)) chunks.push(field.encoded);
    }
    if (!preserveExistingManifest.fragmentTreePresent && fragmentIndex !== preserveExistingManifest.fragments.length) {
      throw new LanceError('CORRUPT_FILE', 'Manifest fragment bytes do not match parsed fragments');
    }
    if (replaceSchema && !schemaWritten) {
      for (const schemaField of manifest.fields) {
        chunks.push(encodeProtoBytes(1, encodeLanceFieldDescriptor(schemaField)));
      }
    }
    if (replaceSchemaMetadata) {
      for (const [key, value] of manifest.schemaMetadata) {
        chunks.push(encodeProtoBytes(5, encodeBytesMapEntry(key, value)));
      }
    }
    if (replaceConfig) {
      for (const [key, value] of manifest.config) {
        chunks.push(encodeProtoBytes(16, encodeStringMapEntry(key, value)));
      }
    }
    if (replaceTableMetadata) {
      for (const [key, value] of manifest.tableMetadata) {
        chunks.push(encodeProtoBytes(19, encodeStringMapEntry(key, value)));
      }
    }
    if (replaceMaxAllocatedFieldId && manifest.maxAllocatedFieldId !== undefined) {
      chunks.push(encodeProtoInt32(24, manifest.maxAllocatedFieldId));
    }
    if (replaceBasePaths) {
      for (const base of manifest.basePaths) chunks.push(encodeProtoBytes(18, encodeBasePath(base)));
    }
    if (updates.size !== 0) {
      throw new LanceError('INVALID_ARGUMENT', 'Cannot update a fragment that is absent from the base manifest');
    }
    if (rewrites.size !== 0) {
      throw new LanceError('INVALID_ARGUMENT', 'Cannot rewrite a fragment that is absent from the base manifest');
    }
    for (const fragment of appendedFragments) {
      fragmentChunks.push({ id: fragment.id, bytes: encodeProtoBytes(2, encodeFragment(fragment)) });
    }
    fragmentChunks.sort((left, right) => left.id < right.id ? -1 : left.id > right.id ? 1 : 0);
    for (let index = 0; index < fragmentChunks.length; index += 1) {
      if (index > 0 && fragmentChunks[index - 1]!.id === fragmentChunks[index]!.id) {
        throw new LanceError('INVALID_ARGUMENT', 'Manifest fragment IDs must be unique');
      }
      chunks.push(fragmentChunks[index]!.bytes);
    }
    chunks.push(encodeProtoUint(3, manifest.version));
    if (indexSectionPosition !== undefined) {
      chunks.push(encodeProtoUint(6, indexSectionPosition));
    }
    if (manifest.readerFeatureFlags !== 0n) {
      chunks.push(encodeProtoUint(9, manifest.readerFeatureFlags));
    }
    if (manifest.writerFeatureFlags !== 0n) {
      chunks.push(encodeProtoUint(10, manifest.writerFeatureFlags));
    }
    if (manifest.maxFragmentId !== undefined) {
      chunks.push(encodeProtoUint(11, BigInt(manifest.maxFragmentId)));
    }
    if (replaceNextRowId) chunks.push(encodeProtoUint(14, manifest.nextRowId!));
    if (transactionFile !== undefined) chunks.push(encodeProtoString(12, transactionFile));
    if (transactionSectionPosition !== undefined) {
      chunks.push(encodeProtoUint(23, transactionSectionPosition));
    }
    if (manifest.fragmentTreePresent) {
      chunks.push(encodeProtoBytes(22, encodeFragmentTreeMetadata(manifest.fragmentTree!)));
    }
    chunks.push(...encodeCommitMetadata(manifest));
    return concatBytes(chunks);
  }
  const chunks: Uint8Array[] = [];
  for (const field of manifest.fields) {
    chunks.push(encodeProtoBytes(1, encodeLanceFieldDescriptor(field)));
  }
  const fragments = [...manifest.fragments].sort((left, right) => left.id < right.id ? -1 : left.id > right.id ? 1 : 0);
  for (let index = 0; index < fragments.length; index += 1) {
    if (index > 0 && fragments[index - 1]!.id === fragments[index]!.id) {
      throw new LanceError('INVALID_ARGUMENT', 'Manifest fragment IDs must be unique');
    }
    chunks.push(encodeProtoBytes(2, encodeFragment(fragments[index]!)));
  }
  chunks.push(encodeProtoUint(3, manifest.version));
  for (const [key, value] of manifest.schemaMetadata) {
    chunks.push(encodeProtoBytes(5, encodeBytesMapEntry(key, value)));
  }
  if (indexSectionPosition !== undefined) {
    chunks.push(encodeProtoUint(6, indexSectionPosition));
  }
  if (manifest.readerFeatureFlags !== 0n) chunks.push(encodeProtoUint(9, manifest.readerFeatureFlags));
  if (manifest.writerFeatureFlags !== 0n) chunks.push(encodeProtoUint(10, manifest.writerFeatureFlags));
  if (manifest.maxFragmentId !== undefined) {
    chunks.push(encodeProtoUint(11, BigInt(manifest.maxFragmentId)));
  }
  if (manifest.nextRowId !== undefined && manifest.nextRowId !== 0n) {
    chunks.push(encodeProtoUint(14, manifest.nextRowId));
  }
  if (manifest.maxAllocatedFieldId !== undefined) {
    chunks.push(encodeProtoInt32(24, manifest.maxAllocatedFieldId));
  }
  if (transactionFile !== undefined) chunks.push(encodeProtoString(12, transactionFile));
  chunks.push(encodeProtoBytes(15, concatBytes([
    encodeProtoString(1, manifest.dataFormat.fileFormat),
    encodeProtoString(2, manifest.dataFormat.version),
  ])));
  for (const [key, value] of manifest.config) {
    chunks.push(encodeProtoBytes(16, encodeStringMapEntry(key, value)));
  }
  for (const base of manifest.basePaths) chunks.push(encodeProtoBytes(18, encodeBasePath(base)));
  for (const [key, value] of manifest.tableMetadata) {
    chunks.push(encodeProtoBytes(19, encodeStringMapEntry(key, value)));
  }
  if (transactionSectionPosition !== undefined) {
    chunks.push(encodeProtoUint(23, transactionSectionPosition));
  }
  if (manifest.fragmentTreePresent) {
    chunks.push(encodeProtoBytes(22, encodeFragmentTreeMetadata(manifest.fragmentTree!)));
  }
  chunks.push(...encodeCommitMetadata(manifest));
  return concatBytes(chunks);
}

function lengthPrefix(bytes: Uint8Array, label: string): Uint8Array {
  if (bytes.byteLength > 0xffff_ffff) {
    throw new LanceError('UNSUPPORTED_FEATURE', `${label} exceeds its uint32 length prefix`);
  }
  const prefix = new Uint8Array(4);
  new DataView(prefix.buffer).setUint32(0, bytes.byteLength, true);
  return concatBytes([prefix, bytes]);
}

/** Encode a Lance manifest file with its transaction and index sections. */
export function writeLanceManifestFile(
  manifest: LanceManifest,
  options: {
    readonly transactionFile?: string;
    readonly inlineTransaction?: Uint8Array;
    readonly indexSection?: Uint8Array;
    readonly preserveExistingManifest?: LanceManifest;
    readonly replaceSchema?: boolean;
    readonly replaceSchemaMetadata?: boolean;
    readonly replaceConfig?: boolean;
    readonly replaceTableMetadata?: boolean;
    readonly replaceMaxAllocatedFieldId?: boolean;
    readonly replaceBasePaths?: boolean;
    readonly appendedFragments?: readonly LanceManifestFragment[];
    readonly updatedFragments?: readonly {
      readonly fragment: LanceManifestFragment;
      readonly preserveFrom: LanceManifestFragment;
      readonly appendedFiles?: readonly LanceManifestDataFile[];
      readonly updatedFiles?: readonly {
        readonly index: number;
        readonly file: LanceManifestDataFile;
        readonly preserveFrom: LanceManifestDataFile;
      }[];
      readonly removedFiles?: readonly { readonly index: number }[];
      readonly replaceOverlays?: boolean;
    }[];
    readonly rewrittenFragmentGroups?: readonly {
      readonly oldFragments: readonly LanceManifestFragment[];
      readonly newFragments: readonly LanceManifestFragment[];
    }[];
  } = {},
): Uint8Array {
  assertLanceWritableManifest(manifest);
  if ((manifest.indexSectionPosition !== undefined) !== (options.indexSection !== undefined)) {
    throw new LanceError('INVALID_ARGUMENT', 'Manifest index metadata must be preserved when writing a new version');
  }
  const transactionSection = options.inlineTransaction === undefined
    ? new Uint8Array(0)
    : lengthPrefix(options.inlineTransaction, 'Inline transaction');
  const indexSectionPosition = options.indexSection === undefined
    ? undefined
    : BigInt(transactionSection.byteLength);
  const manifestBytes = encodeManifestProto(
    manifest,
    options.transactionFile,
    options.inlineTransaction === undefined ? undefined : 0n,
    indexSectionPosition,
    options.preserveExistingManifest,
    options.replaceSchema ?? false,
    options.replaceSchemaMetadata ?? false,
    options.replaceConfig ?? false,
    options.replaceTableMetadata ?? false,
    options.replaceMaxAllocatedFieldId ?? false,
    options.replaceBasePaths ?? false,
    options.appendedFragments ?? [],
    options.updatedFragments ?? [],
    options.rewrittenFragmentGroups ?? [],
  );
  const indexSection = options.indexSection ?? new Uint8Array(0);
  const manifestPosition = BigInt(transactionSection.byteLength + indexSection.byteLength);
  const manifestSection = lengthPrefix(manifestBytes, 'Manifest');
  const footer = new Uint8Array(16);
  const view = new DataView(footer.buffer);
  view.setBigUint64(0, manifestPosition, true);
  view.setUint16(8, 0, true);
  view.setUint16(10, 2, true);
  footer.set([0x4c, 0x41, 0x4e, 0x43], 12);
  return concatBytes([transactionSection, indexSection, manifestSection, footer]);
}
