import { LanceError } from '../errors.js';
import type { LanceFieldDescriptor, LanceSchemaDescriptor } from '../file/descriptor.js';
import type { LanceFileVersion } from '../file/footer.js';
import {
  writePrimitiveLanceFile,
  type LancePrimitiveColumnInput,
  type LancePrimitiveColumnValue,
} from '../file/primitive-writer.js';
import {
  concatBytes,
  encodeProtoBytes,
  encodeProtoString,
  encodeProtoUint,
} from '../protobuf/writer.js';
import { readProtoFields } from '../protobuf/wire.js';
import {
  getEncodedLanceManifestFragmentFields,
  getLanceManifestFragmentOverlays,
  type LanceFragmentTreeChild,
  type LanceManifestFragment,
  type LanceManifestFragmentTree,
} from './manifest.js';
import { encodeLanceManifestFragment } from './manifest-writer.js';

export interface LanceFragmentTreeObjectFile {
  readonly path: string;
  readonly contents: Uint8Array;
}

export interface LanceFragmentTreeSnapshot {
  readonly tree: LanceManifestFragmentTree;
  readonly objects: readonly LanceFragmentTreeObjectFile[];
}

function field(
  id: number,
  parentId: number,
  name: string,
  logicalType: string,
  kind: LanceFieldDescriptor['kind'],
  nullable = false,
): LanceFieldDescriptor {
  return { id, parentId, name, logicalType, nullable, kind, metadata: new Map() };
}

const fragmentTreeLeafSchema: LanceSchemaDescriptor = {
  fields: [
    field(0, -1, 'id', 'uint64', 'leaf'),
    field(1, -1, 'fragment_meta', 'binary', 'leaf'),
    field(2, -1, 'files', 'list', 'repeated'),
    field(3, 2, 'item', 'struct', 'parent'),
    field(4, 3, 'path', 'string', 'leaf'),
    field(5, 3, 'field_ids', 'binary', 'leaf'),
    field(6, 3, 'column_indices', 'binary', 'leaf'),
    field(7, 3, 'major_version', 'uint32', 'leaf'),
    field(8, 3, 'minor_version', 'uint32', 'leaf'),
    field(9, 3, 'file_size_bytes', 'uint64', 'leaf'),
    field(10, 3, 'base_id', 'uint32', 'leaf', true),
    field(11, -1, 'overlays', 'list', 'repeated'),
    field(12, 11, 'item', 'struct', 'parent'),
    field(13, 12, 'data_file', 'struct', 'parent'),
    field(14, 13, 'path', 'string', 'leaf'),
    field(15, 13, 'field_ids', 'binary', 'leaf'),
    field(16, 13, 'column_indices', 'binary', 'leaf'),
    field(17, 13, 'major_version', 'uint32', 'leaf'),
    field(18, 13, 'minor_version', 'uint32', 'leaf'),
    field(19, 13, 'file_size_bytes', 'uint64', 'leaf'),
    field(20, 13, 'base_id', 'uint32', 'leaf', true),
    field(21, 12, 'overlay_meta', 'binary', 'leaf'),
  ],
  metadata: new Map(),
};

function encodeMapping(values: readonly number[]): Uint8Array {
  const bytes = new Uint8Array(values.length * 4);
  const view = new DataView(bytes.buffer);
  for (let index = 0; index < values.length; index += 1) {
    const value = values[index]!;
    if (!Number.isInteger(value) || value < -0x8000_0000 || value > 0x7fff_ffff) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Fragment-tree file mappings require signed int32 values');
    }
    view.setInt32(index * 4, value, true);
  }
  return bytes;
}

function encodeFragmentMetadata(fragment: LanceManifestFragment): Uint8Array {
  const encoded = getEncodedLanceManifestFragmentFields(fragment);
  if (encoded === undefined) {
    const metadata = encodeLanceManifestFragment({ ...fragment, id: 0n, files: [], overlays: [] });
    return concatBytes([encodeProtoUint(1, 0n), metadata]);
  }
  return concatBytes([
    encodeProtoUint(1, 0n),
    ...encoded
      .filter((field) => field.number !== 1 && field.number !== 2 && field.number !== 11)
      .map((field) => field.encoded),
  ]);
}

function dataFileValue(file: LanceManifestFragment['files'][number]): LancePrimitiveColumnValue {
  return {
    path: file.path,
    field_ids: encodeMapping(file.fieldIds),
    column_indices: encodeMapping(file.columnIndices),
    major_version: BigInt(file.fileMajorVersion),
    minor_version: BigInt(file.fileMinorVersion),
    file_size_bytes: file.fileSizeBytes,
    base_id: file.baseId === undefined ? null : BigInt(file.baseId),
  };
}

function encodeOverlayMetadata(bytes: Uint8Array): Uint8Array {
  return concatBytes(readProtoFields(bytes)
    .filter((field) => field.number !== 1)
    .map((field) => field.encoded));
}

function fragmentTreeLeafValues(
  fragments: readonly LanceManifestFragment[],
): readonly LancePrimitiveColumnInput[] {
  const overlaysByFragment = fragments.map((fragment) => {
    const overlays = getLanceManifestFragmentOverlays(fragment);
    if (overlays.length !== fragment.overlays.length) {
      throw new LanceError('CORRUPT_FILE', 'Fragment-tree overlay metadata does not match its data files');
    }
    return overlays.map((overlay, index) => ({
      data_file: dataFileValue(overlay.dataFile),
      overlay_meta: encodeOverlayMetadata(fragment.overlays[index]!),
    }));
  });
  return [
    { fieldId: 0, values: fragments.map((fragment) => fragment.id) },
    { fieldId: 1, values: fragments.map(encodeFragmentMetadata) },
    { fieldId: 2, values: fragments.map((fragment) => fragment.files.map(dataFileValue)) },
    { fieldId: 11, values: overlaysByFragment },
  ];
}

function fragmentTreeLeafStats(fragments: readonly LanceManifestFragment[]): {
  readonly totalRows: bigint;
  readonly visibleRows: bigint;
} {
  return fragments.reduce((stats, fragment) => {
    const deletedRows = fragment.deletionFile?.numDeletedRows ?? 0n;
    if (deletedRows > fragment.physicalRows) {
      throw new LanceError('CORRUPT_FILE', 'Fragment deletion count exceeds its physical row count');
    }
    if (fragment.deletionFile !== undefined && fragment.deletionFile.numDeletedRows === undefined) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Fragment-tree leaves require a known deletion count');
    }
    return {
      totalRows: stats.totalRows + fragment.physicalRows,
      visibleRows: stats.visibleRows + fragment.physicalRows - deletedRows,
    };
  }, { totalRows: 0n, visibleRows: 0n });
}

const MAX_FRAGMENT_TREE_LEAF_FRAGMENTS = 256;
const MAX_FRAGMENT_TREE_NODE_CHILDREN = 128;
const FRAGMENT_TREE_PATH_PREFIX = '_bt/leaf/';

function encodeFragmentTreeChild(child: LanceFragmentTreeChild): Uint8Array {
  return concatBytes([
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
  ]);
}

function partitionTreeChildren<T>(children: readonly T[], maxChildren: number): readonly (readonly T[])[] {
  if (children.length <= maxChildren) return [children];
  const groupCount = Math.ceil(children.length / maxChildren);
  const baseSize = Math.floor(children.length / groupCount);
  const largerGroupCount = children.length % groupCount;
  const groups: T[][] = [];
  let offset = 0;
  for (let index = 0; index < groupCount; index += 1) {
    const size = baseSize + (index < largerGroupCount ? 1 : 0);
    groups.push(children.slice(offset, offset + size));
    offset += size;
  }
  return groups;
}

function fragmentTreeObjectToken(leafPath: string): string {
  return leafPath.slice(FRAGMENT_TREE_PATH_PREFIX.length, -'.lance'.length);
}

/** Builds the interior levels above already-written fragment-tree leaves. */
export function buildLanceFragmentTreeInteriorNodes(
  leaves: readonly LanceFragmentTreeChild[],
  token: string,
): { readonly children: readonly LanceFragmentTreeChild[]; readonly objects: readonly LanceFragmentTreeObjectFile[] } {
  const objects: LanceFragmentTreeObjectFile[] = [];
  let nextLevel = leaves;
  let nextNodeIndex = 0;
  while (nextLevel.length > MAX_FRAGMENT_TREE_NODE_CHILDREN) {
    const parentLevel: LanceFragmentTreeChild[] = [];
    for (const children of partitionTreeChildren(nextLevel, MAX_FRAGMENT_TREE_NODE_CHILDREN)) {
      if (children.length < 2) {
        throw new LanceError('INTERNAL_ERROR', 'Fragment-tree interior nodes require at least two children');
      }
      const path = `_bt/node/${token}-${nextNodeIndex++}.node`;
      const contents = concatBytes(children.map((child) => encodeProtoBytes(1, encodeFragmentTreeChild(child))));
      const child: LanceFragmentTreeChild = {
        path,
        minKey: children[0]!.minKey,
        numKeys: children.reduce((total, entry) => total + entry.numKeys, 0n),
        height: children[0]!.height + 1,
        numChildren: children.length,
        totalRows: children.reduce((total, entry) => total + entry.totalRows, 0n),
        objectSize: BigInt(contents.byteLength),
        materializedThroughActionSequence: 0n,
        visibleRows: children.reduce((total, entry) => total + entry.visibleRows, 0n),
      };
      parentLevel.push(child);
      objects.push({ path, contents });
    }
    nextLevel = parentLevel;
  }
  return { children: nextLevel, objects };
}

/** Builds a balanced immutable fragment-tree snapshot with bounded leaves and nodes. */
export function writeLanceFragmentTreeSnapshot(
  fragmentsInput: readonly LanceManifestFragment[],
  leafPath: string,
  version: LanceFileVersion,
): LanceFragmentTreeSnapshot {
  if (!leafPath.startsWith(FRAGMENT_TREE_PATH_PREFIX) || !leafPath.endsWith('.lance') ||
      leafPath.includes('\\') || leafPath.split('/').some((part) =>
        part.length === 0 || part === '.' || part === '..')) {
    throw new LanceError('INVALID_ARGUMENT', 'Fragment-tree leaf paths must be under _bt/leaf');
  }
  const fragments = [...fragmentsInput].sort((left, right) =>
    left.id < right.id ? -1 : left.id > right.id ? 1 : 0);
  for (let index = 0; index < fragments.length; index += 1) {
    const fragment = fragments[index]!;
    if (fragment.id < 0n || fragment.id > 0xffff_ffffn ||
        (index > 0 && fragment.id === fragments[index - 1]!.id)) {
      throw new LanceError('INVALID_ARGUMENT', 'Fragment-tree snapshot IDs must be unique uint32 values');
    }
  }

  if (fragments.length === 0) {
    return {
      tree: {
        root: { kind: 'inline', value: { children: [], buffer: [], nextActionSequence: 1n } },
        mutationsSinceRoot: [],
        nextActionSequence: 1n,
      },
      objects: [],
    };
  }

  const token = fragmentTreeObjectToken(leafPath);
  const objects: LanceFragmentTreeObjectFile[] = [];
  const leafChildren: LanceFragmentTreeChild[] = [];
  for (let offset = 0; offset < fragments.length; offset += MAX_FRAGMENT_TREE_LEAF_FRAGMENTS) {
    const chunk = fragments.slice(offset, offset + MAX_FRAGMENT_TREE_LEAF_FRAGMENTS);
    const path = offset === 0 ? leafPath : `${FRAGMENT_TREE_PATH_PREFIX}${token}-${offset}.lance`;
    const contents = writePrimitiveLanceFile({
      schema: fragmentTreeLeafSchema,
      columns: fragmentTreeLeafValues(chunk),
      version,
    });
    const stats = fragmentTreeLeafStats(chunk);
    const child: LanceFragmentTreeChild = {
      path,
      minKey: offset === 0 ? 0n : chunk[0]!.id,
      numKeys: BigInt(chunk.length),
      height: 0,
      numChildren: 0,
      totalRows: stats.totalRows,
      objectSize: BigInt(contents.byteLength),
      materializedThroughActionSequence: 0n,
      visibleRows: stats.visibleRows,
    };
    leafChildren.push(child);
    objects.push({ path, contents });
  }

  const interior = buildLanceFragmentTreeInteriorNodes(leafChildren, token);
  for (const object of interior.objects) objects.push(object);

  return {
    tree: {
      root: { kind: 'inline', value: { children: interior.children, buffer: [], nextActionSequence: 1n } },
      mutationsSinceRoot: [],
      nextActionSequence: 1n,
    },
    objects,
  };
}
