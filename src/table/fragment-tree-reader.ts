import { appendValues } from '../append-values.js';
import { LanceError } from '../errors.js';
import { LanceFileReader } from '../file/reader.js';
import { LanceV1FileReader } from '../file/v1-reader.js';
import type { LanceV1FileSchema } from '../file/v1-reader.js';
import type { LanceCompressionCodecs } from '../file/compression.js';
import type { LanceStorage } from '../io/storage.js';
import { readExact, type RandomAccessFile } from '../io/random-access-file.js';
import {
  parseLanceFragmentTreeNode,
  parseLanceFragmentTreeRoot,
  getLanceManifestFragmentOverlays,
  copyLanceManifestFragmentOverlays,
  type LanceFragmentTreeAction,
  type LanceFragmentTreeChild,
  type LanceFragmentTreeMutation,
  type LanceManifest,
  type LanceManifestFragment,
} from './manifest.js';
import {
  readLanceFragmentTreeLeaf,
  readLanceV1FragmentTreeLeaf,
} from './fragment-tree-leaf-reader.js';

const MAX_FRAGMENT_ID = 0xffff_ffffn;

interface FragmentStats {
  readonly count: bigint;
  readonly totalRows: bigint;
  readonly visibleRows: bigint;
}

interface DatasetContext {
  readonly basePath?: string;
}

interface ChildRange {
  readonly child: import('./manifest.js').LanceFragmentTreeChild;
  readonly lower: bigint;
  readonly upper: bigint;
  readonly context: DatasetContext;
  readonly locationKey: string;
}

export interface ResolveLanceV1FragmentTreeLeafSchemaRequest {
  readonly path: string;
  readonly resolvedBasePath?: string;
  readonly file: RandomAccessFile;
  readonly manifest: LanceManifest;
  readonly signal?: AbortSignal;
}

export type LanceV1FragmentTreeLeafSchemaResolver = (
  request: ResolveLanceV1FragmentTreeLeafSchemaRequest,
) => Promise<LanceV1FileSchema | undefined>;

interface LeafRange {
  readonly lower: bigint;
  readonly upper: bigint;
  readonly materializedThroughActionSequence: bigint;
}

interface TreeReadState {
  readonly fragments: Map<bigint, LanceManifestFragment>;
  readonly internalMutations: LanceFragmentTreeMutation[];
  readonly leafRanges: LeafRange[];
  readonly seenSequences: Set<bigint>;
}

const END_FRAGMENT_RANGE = 0x1_0000_0000n;

function fragmentStats(fragment: LanceManifestFragment | undefined): FragmentStats {
  if (fragment === undefined) return { count: 0n, totalRows: 0n, visibleRows: 0n };
  if (fragment.deletionFile !== undefined && fragment.deletionFile.numDeletedRows === undefined) {
    throw new LanceError('CORRUPT_FILE', 'Fragment-tree deletion files must include a deleted-row count');
  }
  const deletedRows = fragment.deletionFile?.numDeletedRows ?? 0n;
  if (deletedRows > fragment.physicalRows) {
    throw new LanceError('CORRUPT_FILE', 'Fragment deletion count exceeds its physical row count');
  }
  return {
    count: 1n,
    totalRows: fragment.physicalRows,
    visibleRows: fragment.physicalRows - deletedRows,
  };
}

function actionFragmentId(action: LanceFragmentTreeAction): bigint {
  return action.kind === 'upsert_fragment' ? action.fragment.id : action.fragmentId;
}

function validateFragmentId(fragmentId: bigint, maxFragmentId: number | undefined): void {
  if (fragmentId < 0n || fragmentId > MAX_FRAGMENT_ID) {
    throw new LanceError('CORRUPT_FILE', 'Fragment-tree mutation targets an id outside uint32');
  }
  if (maxFragmentId === undefined || fragmentId > BigInt(maxFragmentId)) {
    throw new LanceError('CORRUPT_FILE', 'Fragment-tree mutation exceeds max_fragment_id');
  }
}

function applyAction(
  fragments: Map<bigint, LanceManifestFragment>,
  action: LanceFragmentTreeAction,
): void {
  const fragmentId = actionFragmentId(action);
  const previous = fragments.get(fragmentId);
  if (action.kind === 'upsert_fragment') {
    const fragment = action.fragment;
    if (fragment.id !== fragmentId) {
      throw new LanceError('CORRUPT_FILE', 'Fragment-tree upsert id does not match its record');
    }
    fragments.set(fragmentId, fragment);
    return;
  }
  if (action.kind === 'remove_fragment') {
    fragments.delete(fragmentId);
    return;
  }
  if (previous === undefined) {
    throw new LanceError('CORRUPT_FILE', 'Fragment-tree mutation requires a fragment that is absent');
  }
  const storeUpdated = (fragment: LanceManifestFragment): void => {
    copyLanceManifestFragmentOverlays(fragment, previous);
    fragments.set(fragmentId, fragment);
  };
  if (action.kind === 'add_data_file') {
    storeUpdated({ ...previous, files: [...previous.files, action.file] });
  } else if (action.kind === 'remove_data_file') {
    storeUpdated({
      ...previous,
      files: previous.files.filter((file) => file.path !== action.path),
    });
  } else if (action.kind === 'add_deletion_file') {
    storeUpdated({ ...previous, deletionFile: action.deletionFile });
  } else if (action.kind === 'clear_deletion_file') {
    const { deletionFile: _deletionFile, ...fragment } = previous;
    storeUpdated(fragment);
  } else {
    let replaced = false;
    const files = previous.files.map((file) => {
      if (replaced || file.path !== action.expectedPath) return file;
      replaced = true;
      const { baseId: _baseId, ...preserved } = file;
      return {
        ...preserved,
        path: action.path,
        fileSizeBytes: action.fileSizeBytes,
        ...(action.baseId === undefined ? {} : { baseId: action.baseId }),
      };
    });
    if (!replaced) {
      throw new LanceError('CORRUPT_FILE', 'Fragment-tree replacement path does not exist');
    }
    storeUpdated({ ...previous, files });
  }
}

function applyMutations(
  fragments: Map<bigint, LanceManifestFragment>,
  mutations: readonly LanceFragmentTreeMutation[],
  maxFragmentId: number | undefined,
): FragmentStats {
  for (const mutation of [...mutations].sort((left, right) =>
    left.actionSequence < right.actionSequence ? -1 : left.actionSequence > right.actionSequence ? 1 : 0)) {
    const fragmentId = actionFragmentId(mutation.action);
    validateFragmentId(fragmentId, maxFragmentId);
    const before = fragments.get(fragmentId);
    const beforeStats = fragmentStats(before);
    applyAction(fragments, mutation.action);
    const after = fragments.get(fragmentId);
    const afterStats = fragmentStats(after);
    if (
      afterStats.count - beforeStats.count !== mutation.fragmentCountDelta ||
      afterStats.totalRows - beforeStats.totalRows !== mutation.totalRowsDelta ||
      afterStats.visibleRows - beforeStats.visibleRows !== mutation.visibleRowsDelta
    ) {
      throw new LanceError('CORRUPT_FILE', 'Fragment-tree mutation deltas do not match the action');
    }
  }
  const stats = [...fragments.values()].reduce<FragmentStats>((total, fragment) => {
    const current = fragmentStats(fragment);
    return {
      count: total.count + current.count,
      totalRows: total.totalRows + current.totalRows,
      visibleRows: total.visibleRows + current.visibleRows,
    };
  }, { count: 0n, totalRows: 0n, visibleRows: 0n });
  if (stats.visibleRows > stats.totalRows) {
    throw new LanceError('CORRUPT_FILE', 'Fragment-tree visible rows exceed physical rows');
  }
  return stats;
}

function uuidPath(uuid: Uint8Array): string {
  if (uuid.byteLength !== 16) {
    throw new LanceError('CORRUPT_FILE', 'Fragment-tree root UUID must contain exactly 16 bytes');
  }
  const hex = Array.from(uuid, (byte) => byte.toString(16).padStart(2, '0')).join('');
  return `_bt/root/${hex.slice(0, 8)}-${hex.slice(8, 12)}-${hex.slice(12, 16)}-${hex.slice(16, 20)}-${hex.slice(20)}.root`;
}

function normalizedBasePath(path: string): string {
  return path.replace(/\/+$/u, '');
}

function childContext(
  child: LanceFragmentTreeChild,
  parent: DatasetContext,
  manifest: LanceManifest,
): DatasetContext {
  if (child.baseId === undefined) return parent;
  const basePath = manifest.basePaths.find((candidate) => candidate.id === child.baseId);
  if (basePath === undefined || !basePath.isDatasetRoot || basePath.path.length === 0) {
    throw new LanceError('CORRUPT_FILE', 'Fragment-tree child references an invalid dataset base path');
  }
  return { basePath: basePath.path };
}

function validateChildPath(child: LanceFragmentTreeChild): void {
  const expectedPrefix = child.height === 0 ? '_bt/leaf/' : '_bt/node/';
  const expectedSuffix = child.height === 0 ? '.lance' : '.node';
  if (
    !child.path.startsWith(expectedPrefix) || !child.path.endsWith(expectedSuffix) ||
    child.path.startsWith('/') || child.path.includes('\\') ||
    child.path.split('/').some((part) => part.length === 0 || part === '.' || part === '..')
  ) {
    throw new LanceError('CORRUPT_FILE', 'Fragment-tree child path is not normalized under its object directory');
  }
}

function childRanges(
  children: readonly LanceFragmentTreeChild[],
  lower: bigint,
  upper: bigint,
  parentContext: DatasetContext,
  manifest: LanceManifest,
  options: { readonly root: boolean; readonly childHeight?: number },
): readonly ChildRange[] {
  if (children.length === 0) {
    if (!options.root) throw new LanceError('CORRUPT_FILE', 'Fragment-tree interior node has no children');
    return [];
  }
  if (!options.root && children.length < 2) {
    throw new LanceError('CORRUPT_FILE', 'Fragment-tree interior nodes must have at least two children');
  }
  if (children[0]!.minKey !== lower || (options.root && children[0]!.minKey !== 0n)) {
    throw new LanceError('CORRUPT_FILE', 'Fragment-tree children do not begin at their inherited range bound');
  }
  if (options.root && children.some((child) => child.height !== children[0]!.height)) {
    throw new LanceError('CORRUPT_FILE', 'Fragment-tree root children have different heights');
  }
  const locations = new Set<string>();
  const ranges = children.map((child, index): ChildRange => {
    const next = children[index + 1];
    const childUpper = next?.minKey ?? upper;
    if (
      child.minKey < lower || child.minKey >= upper || childUpper <= child.minKey ||
      childUpper > upper || child.numKeys === 0n || child.objectSize === 0n ||
      child.visibleRows > child.totalRows || child.height > 32
    ) {
      throw new LanceError('CORRUPT_FILE', 'Fragment-tree child has an invalid range or summary');
    }
    if (options.childHeight !== undefined && child.height !== options.childHeight) {
      throw new LanceError('CORRUPT_FILE', 'Fragment-tree child height does not match its parent');
    }
    if (child.height === 0) {
      if (child.numChildren !== 0) {
        throw new LanceError('CORRUPT_FILE', 'Fragment-tree leaf reference has child nodes');
      }
    } else if (child.numChildren < 2 || child.materializedThroughActionSequence !== 0n) {
      throw new LanceError('CORRUPT_FILE', 'Fragment-tree interior reference has an invalid shape');
    }
    validateChildPath(child);
    const context = childContext(child, parentContext, manifest);
    const locationKey = `${normalizedBasePath(context.basePath ?? '<dataset-root>')}\u0000${child.path}`;
    if (locations.has(locationKey)) {
      throw new LanceError('CORRUPT_FILE', 'Fragment-tree sibling references resolve to the same object');
    }
    locations.add(locationKey);
    return { child, lower: child.minKey, upper: childUpper, context, locationKey };
  });
  return ranges;
}

function rangeForId(ranges: readonly ChildRange[], fragmentId: bigint): ChildRange | undefined {
  for (let index = ranges.length - 1; index >= 0; index -= 1) {
    const range = ranges[index]!;
    if (range.lower <= fragmentId) return fragmentId < range.upper ? range : undefined;
  }
  return undefined;
}

function mutationDeltas(mutations: readonly LanceFragmentTreeMutation[]): FragmentStats {
  return mutations.reduce<FragmentStats>((total, mutation) => ({
    count: total.count + mutation.fragmentCountDelta,
    totalRows: total.totalRows + mutation.totalRowsDelta,
    visibleRows: total.visibleRows + mutation.visibleRowsDelta,
  }), { count: 0n, totalRows: 0n, visibleRows: 0n });
}

function addStats(left: FragmentStats, right: FragmentStats): FragmentStats {
  return {
    count: left.count + right.count,
    totalRows: left.totalRows + right.totalRows,
    visibleRows: left.visibleRows + right.visibleRows,
  };
}

function applyStatsDelta(base: FragmentStats, delta: FragmentStats): FragmentStats {
  const result = addStats(base, delta);
  if (
    result.count < 0n || result.totalRows < 0n || result.visibleRows < 0n ||
    result.visibleRows > result.totalRows
  ) {
    throw new LanceError('CORRUPT_FILE', 'Fragment-tree aggregate counts are out of range');
  }
  return result;
}

function assertStatsMatchChild(stats: FragmentStats, child: LanceFragmentTreeChild): void {
  if (
    stats.count !== child.numKeys || stats.totalRows !== child.totalRows ||
    stats.visibleRows !== child.visibleRows
  ) {
    throw new LanceError('CORRUPT_FILE', 'Fragment-tree child summary does not match its contents');
  }
}

async function openChildObject(
  storage: LanceStorage,
  range: ChildRange,
): Promise<RandomAccessFile> {
  let file: RandomAccessFile;
  if (range.context.basePath === undefined) {
    file = await storage.open(range.child.path);
  } else if (storage.openBasePath === undefined) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Storage adapter does not support external Lance base paths');
  } else {
    file = await storage.openBasePath(range.context.basePath, range.child.path);
  }
  if (file.size !== range.child.objectSize) {
    await file.close?.();
    throw new LanceError('CORRUPT_FILE', 'Fragment-tree child object size does not match its reference');
  }
  return file;
}

function validateMutationTargets(
  mutations: readonly LanceFragmentTreeMutation[],
  ranges: readonly ChildRange[],
  maxFragmentId: number | undefined,
  requireRoutedChild: boolean,
): void {
  for (const mutation of mutations) {
    const fragmentId = actionFragmentId(mutation.action);
    validateFragmentId(fragmentId, maxFragmentId);
    if (requireRoutedChild && rangeForId(ranges, fragmentId) === undefined) {
      throw new LanceError('CORRUPT_FILE', 'Fragment-tree mutation is outside its routing range');
    }
  }
}

async function readChildContents(
  storage: LanceStorage,
  manifest: LanceManifest,
  range: ChildRange,
  rootNextActionSequence: bigint,
  compressionCodecs: LanceCompressionCodecs | undefined,
  enableUnstableFileVersion23: boolean,
  signal: AbortSignal | undefined,
  state: TreeReadState,
  resolveV1LeafSchema: LanceV1FragmentTreeLeafSchemaResolver | undefined,
): Promise<FragmentStats> {
  const { child } = range;
  if (child.height === 0) {
    if (child.materializedThroughActionSequence >= rootNextActionSequence) {
      throw new LanceError('CORRUPT_FILE', 'Fragment-tree leaf watermark is not below the root sequence');
    }
    const file = await openChildObject(storage, range);
    try {
      const legacyReader = await LanceV1FileReader.openFromFile(
        file,
        {
          ...(signal === undefined ? {} : { signal }),
          ...(resolveV1LeafSchema === undefined ? {} : {
            resolveExternalSchema: (sourceFile: RandomAccessFile) => resolveV1LeafSchema({
              path: child.path,
              ...(range.context.basePath === undefined
                ? {}
                : { resolvedBasePath: range.context.basePath }),
              file: sourceFile,
              manifest,
              ...(signal === undefined ? {} : { signal }),
            }),
          }),
        },
      );
      const fragments = legacyReader === undefined
        ? await readLanceFragmentTreeLeaf(await LanceFileReader.open(file, {
          ...(signal === undefined ? {} : { signal }),
          ...(compressionCodecs === undefined ? {} : { compressionCodecs }),
          ...(enableUnstableFileVersion23 ? { enableUnstableFileVersion23: true } : {}),
        }))
        : await readLanceV1FragmentTreeLeaf(legacyReader);
      if (fragments.length === 0 || BigInt(fragments.length) !== child.numKeys) {
        throw new LanceError('CORRUPT_FILE', 'Fragment-tree leaf row count does not match its reference');
      }
      for (const fragment of fragments) {
        if (
          fragment.id < range.lower || fragment.id >= range.upper ||
          manifest.maxFragmentId === undefined || fragment.id > BigInt(manifest.maxFragmentId)
        ) {
          throw new LanceError('CORRUPT_FILE', 'Fragment-tree leaf record is outside its declared range');
        }
        if (state.fragments.has(fragment.id)) {
          throw new LanceError('CORRUPT_FILE', 'Fragment-tree leaf contains a duplicate fragment id');
        }
        if (
          fragment.deletionFile !== undefined &&
          fragment.deletionFile.numDeletedRows === undefined
        ) {
          throw new LanceError('CORRUPT_FILE', 'Fragment-tree deletion files must include a deleted-row count');
        }
        state.fragments.set(fragment.id, fragment);
      }
      const stats = fragments.reduce<FragmentStats>((total, fragment) =>
        addStats(total, fragmentStats(fragment)), { count: 0n, totalRows: 0n, visibleRows: 0n });
      assertStatsMatchChild(stats, child);
      state.leafRanges.push({
        lower: range.lower,
        upper: range.upper,
        materializedThroughActionSequence: child.materializedThroughActionSequence,
      });
      return stats;
    } finally {
      await file.close?.();
    }
  }

  const file = await openChildObject(storage, range);
  try {
    if (file.size > BigInt(Number.MAX_SAFE_INTEGER)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Fragment-tree node is too large for this runtime');
    }
    const bytes = await readExact(file, 0n, Number(file.size), signal);
    const node = parseLanceFragmentTreeNode(bytes);
    if (node.children.length !== child.numChildren) {
      throw new LanceError('CORRUPT_FILE', 'Fragment-tree node child count does not match its reference');
    }
    const ranges = childRanges(
      node.children,
      range.lower,
      range.upper,
      range.context,
      manifest,
      { root: false, childHeight: child.height - 1 },
    );
    validateSequences(node.buffer, 1n, rootNextActionSequence, state.seenSequences);
    validateMutationTargets(node.buffer, ranges, manifest.maxFragmentId, true);
    appendValues(state.internalMutations, node.buffer);
    const childStats: FragmentStats[] = [];
    for (const nestedRange of ranges) {
      childStats.push(await readChildContents(
        storage,
        manifest,
        nestedRange,
        rootNextActionSequence,
        compressionCodecs,
        enableUnstableFileVersion23,
        signal,
        state,
        resolveV1LeafSchema,
      ));
    }
    const aggregate = childStats.reduce(addStats, { count: 0n, totalRows: 0n, visibleRows: 0n });
    const stats = applyStatsDelta(aggregate, mutationDeltas(node.buffer));
    assertStatsMatchChild(stats, child);
    return stats;
  } finally {
    await file.close?.();
  }
}

function leafRangeForId(ranges: readonly LeafRange[], fragmentId: bigint): LeafRange | undefined {
  return ranges.find((range) => range.lower <= fragmentId && fragmentId < range.upper);
}

function assertStatsEqual(actual: FragmentStats, expected: FragmentStats, name: string): void {
  if (
    actual.count !== expected.count || actual.totalRows !== expected.totalRows ||
    actual.visibleRows !== expected.visibleRows
  ) {
    throw new LanceError('CORRUPT_FILE', `Fragment-tree ${name} do not match the materialized fragments`);
  }
}

function validateTreeDataFile(
  dataFile: LanceManifestFragment['files'][number],
  manifest: LanceManifest,
): void {
  if (
    dataFile.path.length === 0 || dataFile.path.startsWith('/') || dataFile.path.includes('\\') ||
    dataFile.path.split('/').some((part) => part.length === 0 || part === '.' || part === '..')
  ) {
    throw new LanceError('CORRUPT_FILE', 'Fragment-tree data-file path is not normalized');
  }
  if (
    !Number.isInteger(dataFile.fileMajorVersion) || dataFile.fileMajorVersion < 0 ||
    dataFile.fileMajorVersion > 0xffff_ffff || !Number.isInteger(dataFile.fileMinorVersion) ||
    dataFile.fileMinorVersion < 0 || dataFile.fileMinorVersion > 0xffff_ffff
  ) {
    throw new LanceError('CORRUPT_FILE', 'Fragment-tree data-file version is outside uint32');
  }
  if (dataFile.baseId !== undefined && !manifest.basePaths.some((basePath) => basePath.id === dataFile.baseId)) {
    throw new LanceError('CORRUPT_FILE', 'Fragment-tree data file references an unknown base path');
  }
  if (new Set(dataFile.fieldIds).size !== dataFile.fieldIds.length) {
    throw new LanceError('CORRUPT_FILE', 'Fragment-tree data file contains duplicate field mappings');
  }
  if (dataFile.fileMajorVersion === 0 && dataFile.fileMinorVersion <= 2) {
    if (
      dataFile.columnIndices.length !== 0 ||
      dataFile.fieldIds.some((fieldId, index) => index > 0 && fieldId <= dataFile.fieldIds[index - 1]!)
    ) {
      throw new LanceError('CORRUPT_FILE', 'Fragment-tree Lance v1 data-file mapping is invalid');
    }
    return;
  }
  if (dataFile.columnIndices.length !== dataFile.fieldIds.length) {
    throw new LanceError('CORRUPT_FILE', 'Fragment-tree data-file mapping vectors have different lengths');
  }
  const physicalColumns = dataFile.columnIndices.filter((columnIndex) => columnIndex !== -1);
  if (
    physicalColumns.some((columnIndex) => columnIndex < 0) ||
    new Set(physicalColumns).size !== physicalColumns.length
  ) {
    throw new LanceError('CORRUPT_FILE', 'Fragment-tree data-file column mapping is invalid');
  }
}

async function readExternalRoot(
  storage: LanceStorage,
  uuid: Uint8Array,
  signal?: AbortSignal,
) {
  const file = await storage.open(uuidPath(uuid));
  try {
    if (file.size > BigInt(Number.MAX_SAFE_INTEGER)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Fragment-tree root is too large for this runtime');
    }
    const bytes = await readExact(file, 0n, Number(file.size), signal);
    return parseLanceFragmentTreeRoot(bytes);
  } finally {
    await file.close?.();
  }
}

function validateSequences(
  mutations: readonly LanceFragmentTreeMutation[],
  lowerBound: bigint,
  upperBound: bigint,
  seen: Set<bigint>,
): void {
  for (const mutation of mutations) {
    if (mutation.actionSequence < lowerBound || mutation.actionSequence >= upperBound) {
      throw new LanceError('CORRUPT_FILE', 'Fragment-tree action sequence is outside its declared range');
    }
    if (seen.has(mutation.actionSequence)) {
      throw new LanceError('CORRUPT_FILE', 'Fragment-tree action sequence is duplicated');
    }
    seen.add(mutation.actionSequence);
  }
}

/** Reads and validates the fragment state represented by an experimental fragment tree. */
export async function readLanceFragmentTreeFragments(
  storage: LanceStorage,
  manifest: LanceManifest,
  signal?: AbortSignal,
  compressionCodecs?: LanceCompressionCodecs,
  enableUnstableFileVersion23 = false,
  resolveV1LeafSchema?: LanceV1FragmentTreeLeafSchemaResolver,
): Promise<readonly LanceManifestFragment[]> {
  const tree = manifest.fragmentTree;
  if (tree === undefined || !manifest.fragmentTreePresent) {
    throw new LanceError('CORRUPT_FILE', 'Fragment-tree feature flag has no tree metadata');
  }
  const root = tree.root.kind === 'inline'
    ? tree.root.value
    : await readExternalRoot(storage, tree.root.uuid, signal);
  if (tree.nextActionSequence < root.nextActionSequence) {
    throw new LanceError('CORRUPT_FILE', 'Fragment-tree next action sequence precedes its root');
  }
  const rootRanges = childRanges(
    root.children,
    0n,
    END_FRAGMENT_RANGE,
    {},
    manifest,
    { root: true },
  );
  const state: TreeReadState = {
    fragments: new Map(),
    internalMutations: [...root.buffer],
    leafRanges: [],
    seenSequences: new Set(),
  };
  validateSequences(root.buffer, 1n, root.nextActionSequence, state.seenSequences);
  validateMutationTargets(root.buffer, rootRanges, manifest.maxFragmentId, rootRanges.length > 0);
  validateSequences(
    tree.mutationsSinceRoot,
    root.nextActionSequence,
    tree.nextActionSequence,
    state.seenSequences,
  );
  validateMutationTargets(
    tree.mutationsSinceRoot,
    rootRanges,
    manifest.maxFragmentId,
    rootRanges.length > 0,
  );

  const rootChildStats: FragmentStats[] = [];
  for (const range of rootRanges) {
    rootChildStats.push(await readChildContents(
      storage,
      manifest,
      range,
      root.nextActionSequence,
      compressionCodecs,
      enableUnstableFileVersion23,
      signal,
      state,
      resolveV1LeafSchema,
    ));
  }
  const rootChildrenStats = rootChildStats.reduce(addStats, { count: 0n, totalRows: 0n, visibleRows: 0n });
  const expectedRootStats = applyStatsDelta(rootChildrenStats, mutationDeltas(root.buffer));
  const actualRootStats = applyMutations(state.fragments, state.internalMutations, manifest.maxFragmentId);
  assertStatsEqual(actualRootStats, expectedRootStats, 'root summary');

  if (rootRanges.length > 0) {
    for (const mutation of [...state.internalMutations, ...tree.mutationsSinceRoot]) {
      const fragmentId = actionFragmentId(mutation.action);
      const leafRange = leafRangeForId(state.leafRanges, fragmentId);
      if (
        leafRange === undefined ||
        mutation.actionSequence <= leafRange.materializedThroughActionSequence
      ) {
        throw new LanceError('CORRUPT_FILE', 'Fragment-tree mutation conflicts with a leaf watermark');
      }
    }
  }

  const actualFinalStats = applyMutations(
    state.fragments,
    tree.mutationsSinceRoot,
    manifest.maxFragmentId,
  );
  const expectedFinalStats = applyStatsDelta(expectedRootStats, mutationDeltas(tree.mutationsSinceRoot));
  assertStatsEqual(actualFinalStats, expectedFinalStats, 'version summary');
  const ordered = [...state.fragments.values()].sort((left, right) =>
    left.id < right.id ? -1 : left.id > right.id ? 1 : 0);
  const overlayFlagSet = (manifest.readerFeatureFlags & (1n << 6n)) !== 0n;
  for (const fragment of ordered) {
    const overlays = getLanceManifestFragmentOverlays(fragment);
    if (!overlayFlagSet && overlays.length > 0) {
      throw new LanceError('CORRUPT_FILE', 'Fragment-tree overlays require the data-overlay feature flag');
    }
    if (overlays.some((overlay) => overlay.committedVersion > manifest.version)) {
      throw new LanceError('CORRUPT_FILE', 'Fragment-tree overlay version exceeds the manifest version');
    }
    for (const dataFile of fragment.files) validateTreeDataFile(dataFile, manifest);
    for (const overlay of overlays) validateTreeDataFile(overlay.dataFile, manifest);
    if (manifest.maxAllocatedFieldId !== undefined) {
      for (const fieldId of [
        ...fragment.files.flatMap((file) => file.fieldIds),
        ...overlays.flatMap((overlay) => overlay.dataFile.fieldIds),
      ]) {
        if (fieldId >= 0 && fieldId > manifest.maxAllocatedFieldId) {
          throw new LanceError('CORRUPT_FILE', 'Fragment-tree field id exceeds its allocator high-water mark');
        }
      }
    }
  }
  return ordered;
}
