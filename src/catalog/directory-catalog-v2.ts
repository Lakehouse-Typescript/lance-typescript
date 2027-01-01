import {
  field as makeField, schema as makeSchema, RecordBatch, Table, vectorFromArray,
  type Schema as ArrowSchema, type DataType as ArrowDataType,
  type Vector as ArrowVector,
} from 'arrow-typescript';
import { LanceError } from '../errors.js';
import type { LanceWritableStorage } from '../io/storage.js';
import {
  appendLanceDataset,
  createLanceDataset,
  deleteLanceRows,
  updateLanceDatasetMetadata,
  updateLanceRows,
} from '../table/dataset-writer.js';
import { LanceDataset, arrowFieldType } from '../table/dataset.js';
import type { LanceManifest } from '../table/manifest.js';
import { parseLanceManifestPath } from '../table/version-path.js';
import { directoryCatalogTableUri, scopedDirectoryCatalogStorage } from './directory-catalog-storage.js';
import { lanceDatasetBasicStats, lanceDatasetJsonArrowSchema } from './namespace-schema.js';
import {
  LanceDirectoryCatalogV1,
  type LanceDirectoryCatalogDeclareTableRequest,
  type LanceDirectoryCatalogDeclareTableResponse,
  type LanceDirectoryCatalogDeregisterTableRequest,
  type LanceDirectoryCatalogDeregisterTableResponse,
  type LanceDirectoryCatalogDropTableRequest,
  type LanceDirectoryCatalogDropTableResponse,
  type LanceDirectoryCatalogDescribeTableRequest,
  type LanceDirectoryCatalogDescribeTableResponse,
  type LanceDirectoryCatalogListTablesRequest,
  type LanceDirectoryCatalogListTablesResponse,
  type LanceDirectoryCatalogRegisterTableRequest,
  type LanceDirectoryCatalogRegisterTableResponse,
  type LanceDirectoryCatalogTableExistsRequest,
  type LanceDirectoryCatalogTableExistsResponse,
} from './directory-catalog-v1.js';

const MANIFEST_DIRECTORY = '__manifest';
const MANIFEST_PRIMARY_KEY_POSITION = 'lance-schema:unenforced-primary-key:position';
const RESERVED_MARKER = '.lance-reserved';
const DEREGISTERED_MARKER = '.lance-deregistered';
const TABLE_DIRECTORY_SUFFIX = '.lance';
const MAX_MUTATION_RETRIES = 20;
const READER_FLAGS_KEY = 'lance.namespace.manifest.reader_feature_flags';
const WRITER_FLAGS_KEY = 'lance.namespace.manifest.writer_feature_flags';
const ESCAPED_IDS_FLAG = 1n;

export interface LanceDirectoryCatalogV2Options {
  /** Use V1 root-directory discovery alongside manifest metadata. Defaults to true. */
  readonly directoryListingEnabled?: boolean;
}

export interface LanceDirectoryCatalogCreateNamespaceRequest {
  readonly id?: readonly string[];
  readonly mode?: string;
  readonly properties?: Readonly<Record<string, string>>;
}

export interface LanceDirectoryCatalogCreateNamespaceResponse {
  readonly properties?: Readonly<Record<string, string>> | null;
}

export interface LanceDirectoryCatalogListNamespacesRequest {
  readonly id?: readonly string[];
  readonly pageToken?: string;
  readonly limit?: number;
}

export interface LanceDirectoryCatalogListNamespacesResponse {
  readonly namespaces: readonly string[];
  readonly pageToken?: string;
}

export interface LanceDirectoryCatalogDescribeNamespaceRequest {
  readonly id?: readonly string[];
}

export interface LanceDirectoryCatalogDescribeNamespaceResponse {
  readonly properties: Readonly<Record<string, string>> | null;
}

export interface LanceDirectoryCatalogNamespaceExistsRequest {
  readonly id?: readonly string[];
}

export interface LanceDirectoryCatalogNamespaceExistsResponse {
  readonly exists: boolean;
}

export interface LanceDirectoryCatalogDropNamespaceRequest {
  readonly id?: readonly string[];
  /** Fail when the namespace is missing, or skip the missing namespace. Defaults to fail. */
  readonly mode?: string;
  /** Restrict deletion to empty namespaces, or cascade to children. Defaults to restrict. */
  readonly behavior?: string;
}

export interface LanceDirectoryCatalogDropNamespaceResponse {}

interface CatalogObject {
  readonly objectId: string;
  readonly objectType: string;
  readonly location?: string;
  readonly metadata?: string;
  readonly properties?: Readonly<Record<string, string>>;
  readonly fragmentId: bigint;
  readonly rowOffset: bigint;
  readonly visibleRow: number;
}

interface ManifestSnapshot {
  readonly dataset?: LanceDataset;
  readonly escapedIds: boolean;
  readonly objects: readonly CatalogObject[];
  readonly byId: ReadonlyMap<string, CatalogObject>;
}

interface TableIdentifier {
  readonly id: readonly string[];
  readonly namespace: readonly string[];
  readonly name: string;
  readonly objectId: string;
}

interface TableStatus {
  readonly reserved: boolean;
  readonly deregistered: boolean;
  readonly hasData: boolean;
}

function invalidArgument(message: string): never {
  throw new LanceError('INVALID_ARGUMENT', message);
}

function failNotFound(message: string): never {
  throw new LanceError('NOT_FOUND', message);
}

function validateSegment(value: string, label: string): string {
  if (
    typeof value !== 'string' || value.length === 0 || value === '.' || value === '..' ||
    value.includes('/') || value.includes('\\') || value.includes('\0')
  ) {
    invalidArgument(`${label} must be a non-empty path-safe name`);
  }
  return value;
}

function namespaceId(id: readonly string[] | undefined): readonly string[] {
  if (id !== undefined && !Array.isArray(id)) invalidArgument('Namespace identifier must be an array');
  const parts = (id ?? []).map((segment) => validateSegment(segment, 'Namespace names'));
  if (parts[0] === MANIFEST_DIRECTORY) invalidArgument(`Namespace name ${MANIFEST_DIRECTORY} is reserved`);
  return parts;
}

function tableIdentifier(id: readonly string[] | undefined): TableIdentifier {
  if (id === undefined || !Array.isArray(id) || id.length === 0) {
    invalidArgument('A table identifier must contain a table name');
  }
  const parts = id.map((segment) => validateSegment(segment, 'Table and namespace names'));
  if (parts[0] === MANIFEST_DIRECTORY) invalidArgument(`Table name ${MANIFEST_DIRECTORY} is reserved`);
  return {
    id: parts,
    namespace: parts.slice(0, -1),
    name: parts[parts.length - 1]!,
    objectId: namespaceObjectId(parts),
  };
}

function namespaceObjectId(id: readonly string[]): string {
  return id.map((part) => part.replaceAll('%', '%25').replaceAll('$', '%24')).join('$');
}

function relativeLocation(value: string): string {
  const normalized = value.endsWith('/') ? value.slice(0, -1) : value;
  if (
    normalized.length === 0 || normalized.startsWith('/') || normalized.includes('\\') ||
    normalized.includes('\0') ||
    normalized.split('/').some((segment) => segment.length === 0 || segment === '.' || segment === '..')
  ) {
    invalidArgument('Table location must be a normalized relative path within the catalog root');
  }
  if (normalized === MANIFEST_DIRECTORY || normalized.startsWith(MANIFEST_DIRECTORY + '/')) {
    invalidArgument(`Table location cannot use the reserved ${MANIFEST_DIRECTORY} directory`);
  }
  return normalized;
}

function objectIdParts(id: string): readonly string[] {
  const parts = id.split('$');
  if (parts.some((part) => part.length === 0)) {
    throw new LanceError('CORRUPT_FILE', 'Directory Catalog manifest contains an invalid object_id');
  }
  return parts.map((part) => part.replaceAll('%24', '$').replaceAll('%25', '%'));
}

function catalogFeatureFlags(metadata: ReadonlyMap<string, string>, key: string): bigint {
  const raw = metadata.get(key);
  if (raw === undefined) return 0n;
  if (raw.length > 20 || !/^\d+$/.test(raw) || BigInt(raw) > 0xffff_ffff_ffff_ffffn) {
    throw new LanceError('UNSUPPORTED_FEATURE', `Directory Catalog has an invalid feature flag value for ${key}`);
  }
  const flags = BigInt(raw);
  if ((flags & ~ESCAPED_IDS_FLAG) !== 0n) {
    throw new LanceError('UNSUPPORTED_FEATURE', `Directory Catalog has unsupported feature flags ${flags} for ${key}`);
  }
  return flags;
}

function normalizeMode(mode: string | undefined): 'create' | 'exist_ok' | 'overwrite' {
  const normalized = mode?.replaceAll('_', '').toLowerCase() ?? 'create';
  if (normalized === 'create') return 'create';
  if (normalized === 'existok') return 'exist_ok';
  if (normalized === 'overwrite') return 'overwrite';
  invalidArgument('CreateNamespace mode must be Create, ExistOk, or Overwrite');
}

function registerMode(mode: string | undefined): 'create' | 'overwrite' {
  const normalized = mode?.replaceAll('_', '').toLowerCase() ?? 'create';
  if (normalized === 'create') return 'create';
  if (normalized === 'overwrite') return 'overwrite';
  invalidArgument('RegisterTable mode must be Create or Overwrite');
}

function dropNamespaceMode(mode: string | undefined): 'fail' | 'skip' {
  const normalized = mode?.toLowerCase() ?? 'fail';
  if (normalized === 'fail' || normalized === 'skip') return normalized;
  invalidArgument('DropNamespace mode must be Fail or Skip');
}

function dropNamespaceBehavior(behavior: string | undefined): 'restrict' | 'cascade' {
  const normalized = behavior?.toLowerCase() ?? 'restrict';
  if (normalized === 'restrict' || normalized === 'cascade') return normalized;
  invalidArgument('DropNamespace behavior must be Restrict or Cascade');
}

function namespaceProperties(properties: Readonly<Record<string, string>> | undefined): string | undefined {
  if (properties === undefined) return undefined;
  if (typeof properties !== 'object' || properties === null || Array.isArray(properties)) {
    invalidArgument('Namespace properties must be a string map');
  }
  for (const [key, value] of Object.entries(properties)) {
    if (typeof key !== 'string' || typeof value !== 'string') {
      invalidArgument('Namespace properties must contain only string keys and values');
    }
  }
  return JSON.stringify(properties);
}

function parseProperties(metadata: string | undefined): Readonly<Record<string, string>> {
  if (metadata === undefined || metadata.length === 0) return {};
  let parsed: unknown;
  try {
    parsed = JSON.parse(metadata) as unknown;
  } catch (error) {
    throw new LanceError('CORRUPT_FILE', 'Directory Catalog namespace metadata is not valid JSON', { cause: error });
  }
  if (typeof parsed !== 'object' || parsed === null || Array.isArray(parsed)) {
    throw new LanceError('CORRUPT_FILE', 'Directory Catalog namespace metadata must be a string map');
  }
  const output: Record<string, string> = {};
  for (const [key, value] of Object.entries(parsed)) {
    if (typeof value !== 'string') {
      throw new LanceError('CORRUPT_FILE', 'Directory Catalog namespace metadata must contain string values');
    }
    output[key] = value;
  }
  return output;
}

function manifestArrowSchema(): ArrowSchema {
  return makeSchema([
    makeField(
      'object_id',
      'utf8',
      false,
      { [MANIFEST_PRIMARY_KEY_POSITION]: '0' },
    ),
    makeField('object_type', 'utf8', false),
    makeField('location', 'utf8', true),
    makeField('metadata', 'utf8', true),
    makeField('base_objects', { kind: 'list', child: makeField('object_id', 'utf8', true) }, true),
  ]);
}

function manifestSchemaMetadata(manifest: LanceManifest): Map<string, string> {
  return new Map(
    [...manifest.schemaMetadata].map(([key, value]) => [key, new TextDecoder().decode(value)]),
  );
}

function arrowFieldMetadata(field: LanceManifest['fields'][number]): Map<string, string> {
  return new Map(
    [...field.metadata].map(([key, value]) => [key, new TextDecoder().decode(value)]),
  );
}

function manifestArrowSchemaFor(dataset?: LanceDataset): ArrowSchema {
  if (dataset === undefined) return manifestArrowSchema();
  const fields = dataset.manifest.fields;
  const roots = fields.filter((field) => field.parentId === -1);
  for (const name of ['object_id', 'object_type', 'location', 'metadata']) {
    if (!roots.some((field) => field.name === name)) {
      throw new LanceError('CORRUPT_FILE', `Directory Catalog manifest is missing the ${name} column`);
    }
  }
  return makeSchema(
    roots.map((field) => makeField(
      field.name,
      arrowFieldType(field, fields),
      field.nullable,
      Object.fromEntries(arrowFieldMetadata(field)),
    )),
    Object.fromEntries(manifestSchemaMetadata(dataset.manifest)),
  );
}

function makeManifestTable(
  dataset: LanceDataset | undefined,
  rows: readonly {
    readonly objectId: string;
    readonly objectType: string;
    readonly location?: string;
    readonly metadata?: string;
  }[],
): Table {
  const schema = manifestArrowSchemaFor(dataset);
  const columns: Record<string, ArrowVector<ArrowDataType>> = {};
  for (const field of schema.fields) {
    const values = rows.map((row): unknown => {
      switch (field.name) {
        case 'object_id': return row.objectId;
        case 'object_type': return row.objectType;
        case 'location': return row.location ?? null;
        case 'metadata': return row.metadata ?? null;
        case 'base_objects': return null;
        default:
          if (!field.nullable && rows.length > 0) {
            throw new LanceError(
              'UNSUPPORTED_FEATURE',
              `Directory Catalog cannot populate required manifest extension column ${field.name}`,
            );
          }
          return null;
      }
    });
    columns[field.name] = vectorFromArray(values, field.type) as ArrowVector<ArrowDataType>;
  }
  return tableFromColumns(schema, columns, rows.length);
}

function makeManifestRowTable(
  dataset: LanceDataset,
  values: Readonly<Record<string, unknown>>,
): Table {
  const schema = manifestArrowSchemaFor(dataset);
  const columns: Record<string, ArrowVector<ArrowDataType>> = {};
  for (const field of schema.fields) {
    const value = values[field.name];
    if (value === undefined && !field.nullable) {
      throw new LanceError(
        'CORRUPT_FILE',
        `Directory Catalog manifest row is missing required column ${field.name}`,
      );
    }
    columns[field.name] = vectorFromArray([value ?? null], field.type) as ArrowVector<ArrowDataType>;
  }
  return tableFromColumns(schema, columns, 1);
}

function tableFromColumns(
  schema: ArrowSchema,
  columns: Readonly<Record<string, ArrowVector<ArrowDataType>>>,
  length: number,
): Table {
  const children = schema.fields.map((field) => {
    const vector = columns[field.name];
    const data = vector;
    if (data === undefined) {
      throw new LanceError('CORRUPT_FILE', `Directory Catalog cannot build column ${field.name}`);
    }
    return data;
  });
  return new Table(schema, [new RecordBatch(schema, children, length)]);
}

function stringColumnId(dataset: LanceDataset, name: string) {
  const field = dataset.manifest.fields.find((candidate) =>
    candidate.parentId === -1 && candidate.name === name,
  );
  if (field === undefined || field.kind !== 'leaf' ||
      (field.logicalType !== 'string' && field.logicalType !== 'large_string')) {
    throw new LanceError('CORRUPT_FILE', `Directory Catalog manifest column ${name} must be a string`);
  }
  return field.id;
}

function requiredString(value: unknown, label: string): string {
  if (typeof value !== 'string') {
    throw new LanceError('CORRUPT_FILE', `Directory Catalog manifest ${label} must be a string`);
  }
  return value;
}

function pageCursor(token: string | undefined): string | undefined {
  if (token === undefined || token.length === 0) return undefined;
  if (!token.startsWith('v2:')) invalidArgument('Invalid Directory Catalog V2 page token');
  try {
    return decodeURIComponent(token.slice(3));
  } catch (error) {
    throw new LanceError('INVALID_ARGUMENT', 'Invalid Directory Catalog V2 page token', { cause: error });
  }
}

function pageNames(
  names: readonly string[],
  pageToken: string | undefined,
  limit: number | undefined,
): { readonly names: readonly string[]; readonly pageToken?: string } {
  if (limit !== undefined && (!Number.isSafeInteger(limit) || limit < 1)) {
    invalidArgument('List limit must be a positive safe integer');
  }
  const cursor = pageCursor(pageToken);
  const remaining = cursor === undefined ? names : names.filter((name) => name > cursor);
  if (limit === undefined || remaining.length <= limit) return { names: remaining };
  const page = remaining.slice(0, limit);
  return { names: page, pageToken: 'v2:' + encodeURIComponent(page[page.length - 1]!) };
}

function randomHashPrefix(): string {
  const cryptoApi = globalThis.crypto;
  if (cryptoApi === undefined || typeof cryptoApi.getRandomValues !== 'function') {
    throw new LanceError('UNSUPPORTED_FEATURE', 'A cryptographic random source is required for V2 table locations');
  }
  const bytes = cryptoApi.getRandomValues(new Uint8Array(4));
  return [...bytes].map((byte) => byte.toString(16).padStart(2, '0')).join('');
}

function manifestTableLocation(
  identifier: TableIdentifier,
  directoryListingEnabled: boolean,
): string {
  if (directoryListingEnabled && identifier.namespace.length === 0) {
    return identifier.name + TABLE_DIRECTORY_SUFFIX;
  }
  return randomHashPrefix() + '_' + identifier.objectId;
}

function isConflict(error: unknown): boolean {
  return error instanceof LanceError && error.lanceCode === 'CONFLICT';
}

async function collectTableStatus(
  storage: LanceWritableStorage,
  location: string,
): Promise<TableStatus> {
  if (storage.listRecursive === undefined) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Directory Catalog requires recursive file listing to inspect table storage');
  }
  const prefix = location + '/';
  const files = (await storage.listRecursive(location))
    .filter((path) => path.startsWith(prefix))
    .map((path) => path.slice(prefix.length));
  const reserved = files.includes(RESERVED_MARKER);
  const deregistered = files.includes(DEREGISTERED_MARKER);
  const hasData = files.some((path) => path !== RESERVED_MARKER && path !== DEREGISTERED_MARKER);
  return { reserved, deregistered, hasData };
}

function isDirectChild(objectId: string, namespace: readonly string[]): string | undefined {
  const parts = objectIdParts(objectId);
  if (parts.length !== namespace.length + 1) return undefined;
  for (let index = 0; index < namespace.length; index += 1) {
    if (parts[index] !== namespace[index]) return undefined;
  }
  return parts[parts.length - 1];
}

/**
 * Provides nested namespace and manifest-backed table metadata operations.
 * Root directory discovery remains enabled by default for V1 compatibility.
 */
export class LanceDirectoryCatalogV2 {
  private readonly manifestStorage: LanceWritableStorage;
  private readonly v1Catalog: LanceDirectoryCatalogV1;
  private readonly directoryListingEnabled: boolean;

  constructor(
    private readonly storage: LanceWritableStorage,
    options: LanceDirectoryCatalogV2Options = {},
  ) {
    if (options.directoryListingEnabled !== undefined && typeof options.directoryListingEnabled !== 'boolean') {
      invalidArgument('The directoryListingEnabled option must be a boolean');
    }
    this.directoryListingEnabled = options.directoryListingEnabled ?? true;
    this.manifestStorage = scopedDirectoryCatalogStorage(storage, MANIFEST_DIRECTORY);
    this.v1Catalog = new LanceDirectoryCatalogV1(storage);
  }

  private async openManifest(create: boolean): Promise<LanceDataset | undefined> {
    let versions = await this.manifestStorage.list('_versions');
    if (versions.length === 0 && !create) return undefined;
    if (versions.length === 0) {
      try {
        await createLanceDataset(
          this.manifestStorage,
          makeManifestTable(undefined, []),
          { fileVersion: { major: 2, minor: 2 } },
        );
      } catch (error) {
        versions = await this.manifestStorage.list('_versions');
        if (versions.length === 0) throw error;
      }
    }
    return LanceDataset.open(this.manifestStorage);
  }

  private async snapshot(create = false, writable = false): Promise<ManifestSnapshot> {
    const dataset = await this.openManifest(create);
    if (dataset === undefined) return { escapedIds: false, objects: [], byId: new Map() };
    const escapedIds = (catalogFeatureFlags(dataset.manifest.tableMetadata, READER_FLAGS_KEY) & ESCAPED_IDS_FLAG) !== 0n;
    if (writable) catalogFeatureFlags(dataset.manifest.tableMetadata, WRITER_FLAGS_KEY);
    const objectId = stringColumnId(dataset, 'object_id');
    const objectType = stringColumnId(dataset, 'object_type');
    const location = stringColumnId(dataset, 'location');
    const metadataId = stringColumnId(dataset, 'metadata');
    const read = async (id: typeof objectId) => {
      const values: unknown[] = [];
      for await (const value of dataset.scanPrimitiveColumn(id)) values.push(value);
      return values;
    };
    const [objectIds, objectTypes, locations, metadata] = await Promise.all([
      read(objectId), read(objectType), read(location), read(metadataId),
    ]);
    if (objectIds.length !== objectTypes.length || objectIds.length !== locations.length ||
        objectIds.length !== metadata.length) {
      throw new LanceError('CORRUPT_FILE', 'Directory Catalog manifest columns have different row counts');
    }

    const objects: CatalogObject[] = [];
    const byId = new Map<string, CatalogObject>();
    let visibleRow = 0;
    for (const fragment of dataset.manifest.fragments) {
      const deletions = await dataset.getFragmentDeletionVector(fragment.id);
      for (let rowOffset = 0n; rowOffset < fragment.physicalRows; rowOffset += 1n) {
        if (deletions.has(rowOffset)) continue;
        const storedId = requiredString(objectIds[visibleRow], 'object_id');
        if (escapedIds && /%(?!24|25)/u.test(storedId)) {
          throw new LanceError('CORRUPT_FILE', 'Directory Catalog manifest contains an invalid escaped object_id');
        }
        const objectId = escapedIds ? storedId : storedId.replaceAll('%', '%25');
        objectIdParts(objectId);
        const objectType = requiredString(objectTypes[visibleRow], 'object_type');
        const locationValue = locations[visibleRow];
        const metadataValue = metadata[visibleRow];
        if (locationValue !== null && typeof locationValue !== 'string') {
          throw new LanceError('CORRUPT_FILE', 'Directory Catalog manifest location must be a string or null');
        }
        if (metadataValue !== null && typeof metadataValue !== 'string') {
          throw new LanceError('CORRUPT_FILE', 'Directory Catalog manifest metadata must be a string or null');
        }
        const location = typeof locationValue === 'string'
          ? relativeLocation(locationValue)
          : undefined;
        if (objectType === 'table' && location === undefined) {
          throw new LanceError('CORRUPT_FILE', 'Directory Catalog table entries must have a location');
        }
        const object: CatalogObject = {
          objectId,
          objectType,
          ...(location === undefined ? {} : { location }),
          ...(typeof metadataValue === 'string' ? { metadata: metadataValue } : {}),
          ...(objectType === 'namespace' ? { properties: parseProperties(
            typeof metadataValue === 'string' ? metadataValue : undefined,
          ) } : {}),
          fragmentId: fragment.id,
          rowOffset,
          visibleRow,
        };
        if (byId.has(objectId)) {
          throw new LanceError('CORRUPT_FILE', `Directory Catalog manifest contains duplicate object_id ${objectId}`);
        }
        byId.set(objectId, object);
        objects.push(object);
        visibleRow += 1;
      }
    }
    if (visibleRow !== objectIds.length) {
      throw new LanceError('CORRUPT_FILE', 'Directory Catalog manifest row count does not match its fragments');
    }
    return { dataset, escapedIds, objects, byId };
  }

  private async prepareEscapedIds(snapshot: ManifestSnapshot, id: readonly string[]): Promise<boolean> {
    if (snapshot.escapedIds || !id.some((part) => part.includes('%') || part.includes('$'))) return false;
    const dataset = snapshot.dataset;
    if (dataset === undefined) throw new LanceError('INTERNAL_ERROR', 'Directory Catalog manifest was not initialized');
    // A flag-only upgrade is safe when legacy IDs and references contain no percent signs.
    const cannotUpgrade = (): never => {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Directory Catalog contains legacy percent signs and requires a manifest rewrite before adding escaped names');
    };
    if (snapshot.objects.some((object) => object.objectId.includes('%'))) cannotUpgrade();
    const references = dataset.manifest.fields.find((field) => field.parentId === -1 && field.name === 'base_objects');
    if (references !== undefined) {
      for await (const batch of dataset.scanBatches([references.id])) {
        const column = batch.getChildAt(0);
        if (column === null) throw new LanceError('CORRUPT_FILE', 'Directory Catalog base_objects column is missing');
        for (let row = 0; row < batch.numRows; row += 1) {
          const values: unknown = column.get(row);
          if (values === null) continue;
          if (typeof values !== 'object' || values === null || !(Symbol.iterator in values)) {
            throw new LanceError('CORRUPT_FILE', 'Directory Catalog base_objects must contain lists');
          }
          for (const value of values as Iterable<unknown>) {
            if (typeof value === 'string' && value.includes('%')) cannotUpgrade();
          }
        }
      }
    }
    await updateLanceDatasetMetadata(this.manifestStorage, { tableMetadata: { updates: new Map([
      [READER_FLAGS_KEY, '1'], [WRITER_FLAGS_KEY, '1'],
    ]) } }, { expectedVersion: dataset.version, maxCommitRetries: 0 });
    return true;
  }

  private requireExistingNamespace(snapshot: ManifestSnapshot, id: readonly string[]): void {
    for (let depth = 1; depth <= id.length; depth += 1) {
      const objectId = namespaceObjectId(id.slice(0, depth));
      if (snapshot.byId.get(objectId)?.objectType !== 'namespace') {
        failNotFound(`Lance namespace ${objectId} was not found`);
      }
    }
  }

  private async appendObject(
    snapshot: ManifestSnapshot,
    row: {
      readonly objectId: string;
      readonly objectType: string;
      readonly location?: string;
      readonly metadata?: string;
    },
  ): Promise<void> {
    if (snapshot.dataset === undefined) {
      throw new LanceError('INTERNAL_ERROR', 'Directory Catalog manifest was not initialized');
    }
    await appendLanceDataset(
      this.manifestStorage,
      makeManifestTable(snapshot.dataset, [row]),
      { expectedVersion: snapshot.dataset.version, maxCommitRetries: 0 },
    );
  }

  private namespaceDescendants(
    snapshot: ManifestSnapshot,
    id: readonly string[],
  ): readonly CatalogObject[] {
    return snapshot.objects.filter((object) => {
      const parts = objectIdParts(object.objectId);
      return parts.length > id.length && id.every((part, index) => parts[index] === part);
    });
  }

  private async tableDataPaths(tables: readonly CatalogObject[]): Promise<readonly string[]> {
    const listRecursive = this.storage.listRecursive;
    if (listRecursive === undefined) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Directory Catalog namespace deletion requires recursive file listing');
    }
    const locations = new Set<string>();
    for (const table of tables) {
      if (table.location === undefined) {
        throw new LanceError('CORRUPT_FILE', `Directory Catalog table ${table.objectId} has no location`);
      }
      locations.add(table.location);
    }

    const paths = new Set<string>();
    for (const location of locations) {
      const prefix = location + '/';
      const listed = await listRecursive.call(this.storage, location);
      for (const path of listed) {
        if (!path.startsWith(prefix)) continue;
        try {
          relativeLocation(path);
        } catch (error) {
          throw new LanceError('IO_FAILURE', 'Storage returned an invalid table path during namespace deletion', {
            cause: error,
          });
        }
        paths.add(path);
      }
    }
    return [...paths];
  }

  private async ensureTableDataCanBeDeleted(
    tables: readonly CatalogObject[],
    snapshot: ManifestSnapshot,
  ): Promise<void> {
    if (tables.length === 0) return;
    if (this.storage.deleteIfExists === undefined) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Directory Catalog namespace deletion requires file deletion support');
    }
    const deleting = new Set(tables.map((table) => table.objectId));
    for (const table of tables) {
      const location = table.location;
      if (location === undefined) {
        throw new LanceError('CORRUPT_FILE', `Directory Catalog table ${table.objectId} has no location`);
      }
      const shared = snapshot.objects.find((other) =>
        other.objectType === 'table' && !deleting.has(other.objectId) && other.location !== undefined &&
        (other.location === location || other.location.startsWith(location + '/') ||
          location.startsWith(other.location + '/')),
      );
      if (shared !== undefined) {
        throw new LanceError(
          'CONFLICT',
          `Directory Catalog location ${location} overlaps table ${shared.objectId}`,
        );
      }
      const rootDirectory = location.split('/')[0]!;
      if (this.directoryListingEnabled && rootDirectory.endsWith(TABLE_DIRECTORY_SUFFIX)) {
        const rootName = rootDirectory.slice(0, -TABLE_DIRECTORY_SUFFIX.length);
        const isRootTable = table.objectId === namespaceObjectId([rootName]) && location === rootDirectory;
        if (rootName.length > 0 && !isRootTable &&
            (await this.v1Catalog.tableExists({ id: [rootName] })).exists) {
          throw new LanceError(
            'CONFLICT',
            `Directory Catalog location ${location} is also exposed as root table ${rootName}`,
          );
        }
      }
    }
    await this.tableDataPaths(tables);
  }

  private async deleteTableData(tables: readonly CatalogObject[]): Promise<void> {
    if (tables.length === 0) return;
    const deleteIfExists = this.storage.deleteIfExists;
    if (deleteIfExists === undefined) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Directory Catalog namespace deletion requires file deletion support');
    }
    try {
      for (const path of await this.tableDataPaths(tables)) {
        await deleteIfExists.call(this.storage, path);
      }
    } catch (error) {
      throw new LanceError(
        'IO_FAILURE',
        'Directory Catalog removed the namespace entries but could not finish deleting its table data',
        { cause: error },
      );
    }
  }

  private async deleteObjects(snapshot: ManifestSnapshot, objects: readonly CatalogObject[]): Promise<void> {
    if (objects.length === 0) return;
    if (snapshot.dataset === undefined) {
      throw new LanceError('INTERNAL_ERROR', 'Directory Catalog manifest was not initialized');
    }
    const offsetsByFragment = new Map<bigint, bigint[]>();
    for (const object of objects) {
      const offsets = offsetsByFragment.get(object.fragmentId) ?? [];
      offsets.push(object.rowOffset);
      offsetsByFragment.set(object.fragmentId, offsets);
    }
    await deleteLanceRows(
      this.manifestStorage,
      [...offsetsByFragment].map(([fragmentId, rowOffsets]) => ({ fragmentId, rowOffsets })),
      { expectedVersion: snapshot.dataset.version, maxCommitRetries: 0 },
    );
  }

  private async updateObject(
    snapshot: ManifestSnapshot,
    object: CatalogObject,
    row: {
      readonly objectId: string;
      readonly objectType: string;
      readonly location?: string;
      readonly metadata?: string;
    },
  ): Promise<void> {
    if (snapshot.dataset === undefined) {
      throw new LanceError('INTERNAL_ERROR', 'Directory Catalog manifest was not initialized');
    }
    const fieldIds = snapshot.dataset.manifest.fields
      .filter((field) => field.parentId === -1)
      .map((field) => field.id);
    let start = 0;
    let preserved: Record<string, unknown> | undefined;
    for await (const batch of snapshot.dataset.scanBatches(fieldIds)) {
      const end = start + batch.numRows;
      if (object.visibleRow >= start && object.visibleRow < end) {
        const raw = batch.get(object.visibleRow - start) as unknown as Record<string, unknown> | null;
        if (raw === null) throw new LanceError('CORRUPT_FILE', 'Directory Catalog manifest contains a null row');
        preserved = {};
        for (const fieldId of fieldIds) {
          const field = snapshot.dataset.manifest.fields.find((candidate) => candidate.id === fieldId)!;
          preserved[field.name] = raw[field.name] ?? null;
        }
        break;
      }
      start = end;
    }
    if (preserved === undefined) {
      throw new LanceError('CORRUPT_FILE', 'Directory Catalog manifest row could not be read for update');
    }
    preserved.object_id = snapshot.escapedIds ? row.objectId : row.objectId.replaceAll('%25', '%');
    preserved.object_type = row.objectType;
    preserved.location = row.location ?? null;
    preserved.metadata = row.metadata ?? null;
    await updateLanceRows(
      this.manifestStorage,
      [{
        fragmentId: object.fragmentId,
        rowOffsets: [object.rowOffset],
        rows: makeManifestRowTable(snapshot.dataset, preserved),
      }],
      { expectedVersion: snapshot.dataset.version, maxCommitRetries: 0 },
    );
  }

  private async tableStatus(location: string): Promise<TableStatus> {
    return collectTableStatus(this.storage, location);
  }

  private async namespacePropertiesFor(
    snapshot: ManifestSnapshot,
    id: readonly string[],
  ): Promise<Readonly<Record<string, string>>> {
    if (id.length === 0) {
      return snapshot.dataset === undefined
        ? {}
        : Object.fromEntries(
          [...snapshot.dataset.manifest.tableMetadata].map(([key, value]) => [key, value]),
        );
    }
    const object = snapshot.byId.get(namespaceObjectId(id));
    if (object?.objectType !== 'namespace') failNotFound('Lance namespace ' + namespaceObjectId(id) + ' was not found');
    return object.properties ?? {};
  }

  async createNamespace(
    request: LanceDirectoryCatalogCreateNamespaceRequest,
  ): Promise<LanceDirectoryCatalogCreateNamespaceResponse> {
    const id = namespaceId(request.id);
    if (id.length === 0) invalidArgument('The root namespace already exists');
    const mode = normalizeMode(request.mode);
    const metadata = namespaceProperties(request.properties);
    const objectId = namespaceObjectId(id);

    for (let attempt = 0; attempt < MAX_MUTATION_RETRIES; attempt += 1) {
      const snapshot = await this.snapshot(true, true);
      this.requireExistingNamespace(snapshot, id.slice(0, -1));
      const existing = snapshot.byId.get(objectId);
      if (existing !== undefined) {
        if (existing.objectType !== 'namespace') {
          throw new LanceError('CONFLICT', `Directory Catalog object ${objectId} already exists as a table`);
        }
        if (mode === 'exist_ok') return { properties: existing.properties ?? {} };
        if (mode === 'create') throw new LanceError('CONFLICT', `Lance namespace ${objectId} already exists`);
        const descendants = this.namespaceDescendants(snapshot, id);
        const tables = descendants.filter((candidate) => candidate.objectType === 'table');
        await this.ensureTableDataCanBeDeleted(tables, snapshot);
        try {
          let deletionSnapshot = snapshot;
          if (existing.metadata !== metadata) {
            await this.updateObject(snapshot, existing, {
              objectId,
              objectType: 'namespace',
              ...(metadata === undefined ? {} : { metadata }),
            });
            deletionSnapshot = await this.snapshot(false, true);
          }
          const currentNamespace = deletionSnapshot.byId.get(objectId);
          if (currentNamespace?.objectType !== 'namespace' || currentNamespace.metadata !== metadata) {
            continue;
          }
          const currentDescendants = this.namespaceDescendants(deletionSnapshot, id);
          const currentTables = currentDescendants.filter((candidate) => candidate.objectType === 'table');
          await this.ensureTableDataCanBeDeleted(currentTables, deletionSnapshot);
          await this.deleteObjects(deletionSnapshot, currentDescendants);
          await this.deleteTableData(currentTables);
          return { properties: request.properties ?? {} };
        } catch (error) {
          if (!isConflict(error) || attempt + 1 === MAX_MUTATION_RETRIES) throw error;
          continue;
        }
      }
      try {
        if (await this.prepareEscapedIds(snapshot, id)) continue;
        await this.appendObject(snapshot, {
          objectId,
          objectType: 'namespace',
          ...(metadata === undefined ? {} : { metadata }),
        });
        return { properties: request.properties ?? {} };
      } catch (error) {
        if (!isConflict(error) || attempt + 1 === MAX_MUTATION_RETRIES) throw error;
      }
    }
    throw new LanceError('CONFLICT', `Lance namespace ${objectId} could not be created`);
  }

  async listNamespaces(
    request: LanceDirectoryCatalogListNamespacesRequest = {},
  ): Promise<LanceDirectoryCatalogListNamespacesResponse> {
    const id = namespaceId(request.id);
    const snapshot = await this.snapshot();
    this.requireExistingNamespace(snapshot, id);
    const names = snapshot.objects
      .filter((object) => object.objectType === 'namespace')
      .map((object) => isDirectChild(object.objectId, id))
      .filter((name): name is string => name !== undefined)
      .sort();
    const page = pageNames(names, request.pageToken, request.limit);
    return { namespaces: page.names, ...(page.pageToken === undefined ? {} : { pageToken: page.pageToken }) };
  }

  async describeNamespace(
    request: LanceDirectoryCatalogDescribeNamespaceRequest,
  ): Promise<LanceDirectoryCatalogDescribeNamespaceResponse> {
    const id = namespaceId(request.id);
    const snapshot = await this.snapshot();
    this.requireExistingNamespace(snapshot, id);
    return { properties: await this.namespacePropertiesFor(snapshot, id) };
  }

  async namespaceExists(
    request: LanceDirectoryCatalogNamespaceExistsRequest,
  ): Promise<LanceDirectoryCatalogNamespaceExistsResponse> {
    const id = namespaceId(request.id);
    if (id.length === 0) return { exists: true };
    const snapshot = await this.snapshot();
    return { exists: snapshot.byId.get(namespaceObjectId(id))?.objectType === 'namespace' };
  }

  async dropNamespace(
    request: LanceDirectoryCatalogDropNamespaceRequest,
  ): Promise<LanceDirectoryCatalogDropNamespaceResponse> {
    const id = namespaceId(request.id);
    if (id.length === 0) invalidArgument('The root namespace cannot be dropped');
    const mode = dropNamespaceMode(request.mode);
    const behavior = dropNamespaceBehavior(request.behavior);
    const objectId = namespaceObjectId(id);
    for (let attempt = 0; attempt < MAX_MUTATION_RETRIES; attempt += 1) {
      const snapshot = await this.snapshot(false, true);
      const object = snapshot.byId.get(objectId);
      if (object?.objectType !== 'namespace') {
        if (mode === 'skip') return {};
        failNotFound(`Lance namespace ${objectId} was not found`);
      }
      this.requireExistingNamespace(snapshot, id);
      const descendants = this.namespaceDescendants(snapshot, id);
      if (behavior === 'restrict' && descendants.length > 0) {
        throw new LanceError('CONFLICT', `Lance namespace ${objectId} is not empty`);
      }
      const tables = descendants.filter((candidate) => candidate.objectType === 'table');
      await this.ensureTableDataCanBeDeleted(tables, snapshot);
      try {
        await this.deleteObjects(snapshot, [object, ...descendants]);
        await this.deleteTableData(tables);
        return {};
      } catch (error) {
        if (!isConflict(error) || attempt + 1 === MAX_MUTATION_RETRIES) throw error;
      }
    }
    throw new LanceError('CONFLICT', `Lance namespace ${objectId} could not be dropped`);
  }

  async listTables(
    request: LanceDirectoryCatalogListTablesRequest = {},
  ): Promise<LanceDirectoryCatalogListTablesResponse> {
    const namespace = namespaceId(request.id);
    const snapshot = await this.snapshot();
    this.requireExistingNamespace(snapshot, namespace);
    const names = new Set<string>();
    for (const object of snapshot.objects) {
      if (object.objectType !== 'table') continue;
      const name = isDirectChild(object.objectId, namespace);
      if (name === undefined) continue;
      if (request.includeDeclared === false) {
        const status = await this.tableStatus(object.location!);
        if (!status.hasData) continue;
      }
      names.add(name);
    }
    if (namespace.length === 0 && this.directoryListingEnabled) {
      const legacy = await this.v1Catalog.listTables({
        id: [],
        ...(request.includeDeclared === undefined ? {} : { includeDeclared: request.includeDeclared }),
      });
      for (const name of legacy.tables) names.add(name);
    }
    const page = pageNames([...names].sort(), request.pageToken, request.limit);
    return { tables: page.names, ...(page.pageToken === undefined ? {} : { pageToken: page.pageToken }) };
  }

  async tableExists(
    request: LanceDirectoryCatalogTableExistsRequest,
  ): Promise<LanceDirectoryCatalogTableExistsResponse> {
    const identifier = tableIdentifier(request.id);
    if (request.version !== undefined && request.version < 1n) invalidArgument('Table version must be positive');
    const snapshot = await this.snapshot();
    if (identifier.namespace.length > 0) {
      for (let depth = 1; depth <= identifier.namespace.length; depth += 1) {
        if (snapshot.byId.get(namespaceObjectId(identifier.namespace.slice(0, depth)))?.objectType !== 'namespace') {
          return { exists: false };
        }
      }
    }
    const object = snapshot.byId.get(identifier.objectId);
    if (object?.objectType === 'table') {
      if (request.version === undefined) return { exists: true };
      const versions = await this.storage.list(object.location + '/_versions');
      return {
        exists: versions.some((path) => parseLanceManifestPath(path)?.version === request.version),
      };
    }
    if (identifier.namespace.length === 0 && this.directoryListingEnabled) {
      return this.v1Catalog.tableExists({
        id: [identifier.name],
        ...(request.version === undefined ? {} : { version: request.version }),
      });
    }
    return { exists: false };
  }

  async describeTable(
    request: LanceDirectoryCatalogDescribeTableRequest,
  ): Promise<LanceDirectoryCatalogDescribeTableResponse> {
    const identifier = tableIdentifier(request.id);
    if (request.version !== undefined && request.version < 1n) {
      invalidArgument('Table version must be positive');
    }
    const snapshot = await this.snapshot();
    if (identifier.namespace.length > 0) this.requireExistingNamespace(snapshot, identifier.namespace);
    const object = snapshot.byId.get(identifier.objectId);
    if (object?.objectType !== 'table') {
      if (identifier.namespace.length === 0 && this.directoryListingEnabled) {
        return this.v1Catalog.describeTable(request);
      }
      failNotFound('Lance table ' + identifier.objectId + ' was not found');
    }
    if (request.version !== undefined) {
      const versions = await this.storage.list(object.location! + '/_versions');
      if (!versions.some((path) => parseLanceManifestPath(path)?.version === request.version)) {
        failNotFound(`Lance table ${identifier.objectId} has no version ${request.version}`);
      }
    }
    const status = await this.tableStatus(object.location!);
    if ((request.checkDeclared !== true || request.loadDetailedMetadata === true) && !status.hasData) {
      failNotFound('Lance table ' + identifier.objectId + ' was not found');
    }
    const response = {
      location: object.location!,
      ...(request.withTableUri === true
        ? { tableUri: directoryCatalogTableUri(this.storage, object.location!) }
        : {}),
      ...(request.checkDeclared === true || request.loadDetailedMetadata === true
        ? { isOnlyDeclared: !status.hasData }
        : {}),
    };
    if (request.loadDetailedMetadata !== true) return response;

    const dataset = await LanceDataset.open(
      scopedDirectoryCatalogStorage(this.storage, object.location!),
      request.version === undefined ? {} : { version: request.version },
    );
    return {
      ...response,
      table: identifier.name,
      namespace: identifier.namespace,
      version: dataset.version,
      schema: lanceDatasetJsonArrowSchema(dataset),
      stats: await lanceDatasetBasicStats(dataset),
      metadata: Object.fromEntries(dataset.manifest.tableMetadata),
      properties: null,
      managedVersioning: false,
    };
  }

  async declareTable(
    request: LanceDirectoryCatalogDeclareTableRequest,
  ): Promise<LanceDirectoryCatalogDeclareTableResponse> {
    const identifier = tableIdentifier(request.id);
    const location = manifestTableLocation(identifier, this.directoryListingEnabled);
    if (request.location !== undefined && relativeLocation(request.location) !== location) {
      invalidArgument('Directory Catalog V2 table location must use ' + location);
    }

    for (let attempt = 0; attempt < MAX_MUTATION_RETRIES; attempt += 1) {
      const snapshot = await this.snapshot(true, true);
      if (identifier.namespace.length > 0) this.requireExistingNamespace(snapshot, identifier.namespace);
      if (snapshot.byId.has(identifier.objectId)) {
        throw new LanceError('CONFLICT', `Lance table ${identifier.objectId} already exists`);
      }
      try {
        if (await this.prepareEscapedIds(snapshot, identifier.id)) continue;
      } catch (error) {
        if (!isConflict(error) || attempt + 1 === MAX_MUTATION_RETRIES) throw error;
        continue;
      }
      if (identifier.namespace.length === 0 && this.directoryListingEnabled) {
        const status = await this.tableStatus(location);
        if (status.hasData || status.deregistered) {
          throw new LanceError('CONFLICT', `Lance table ${identifier.objectId} already has storage`);
        }
      }
      const reserved = await this.storage.writeIfAbsent(location + '/' + RESERVED_MARKER, new Uint8Array());
      if (!reserved && identifier.namespace.length > 0) {
        const status = await this.tableStatus(location);
        if (!status.reserved || status.hasData || status.deregistered) {
          throw new LanceError('CONFLICT', `Lance table ${identifier.objectId} could not be reserved`);
        }
      }
      try {
        await this.appendObject(snapshot, {
          objectId: identifier.objectId,
          objectType: 'table',
          location,
        });
        return { location };
      } catch (error) {
        if (!isConflict(error) || attempt + 1 === MAX_MUTATION_RETRIES) throw error;
      }
    }
    throw new LanceError('CONFLICT', `Lance table ${identifier.objectId} could not be declared`);
  }

  async deregisterTable(
    request: LanceDirectoryCatalogDeregisterTableRequest,
  ): Promise<LanceDirectoryCatalogDeregisterTableResponse> {
    const identifier = tableIdentifier(request.id);
    for (let attempt = 0; attempt < MAX_MUTATION_RETRIES; attempt += 1) {
      const snapshot = await this.snapshot(false, true);
      if (identifier.namespace.length > 0) this.requireExistingNamespace(snapshot, identifier.namespace);
      const object = snapshot.byId.get(identifier.objectId);
      if (object?.objectType !== 'table') {
        if (identifier.namespace.length === 0 && this.directoryListingEnabled) {
          return this.v1Catalog.deregisterTable({ id: [identifier.name] });
        }
        failNotFound('Lance table ' + identifier.objectId + ' was not found');
      }
      if (identifier.namespace.length === 0 && this.directoryListingEnabled) {
        await this.storage.writeIfAbsent(object.location! + '/' + DEREGISTERED_MARKER, new Uint8Array());
      }
      try {
        await this.deleteObjects(snapshot, [object]);
        return {};
      } catch (error) {
        if (!isConflict(error) || attempt + 1 === MAX_MUTATION_RETRIES) throw error;
      }
    }
    throw new LanceError('CONFLICT', `Lance table ${identifier.objectId} could not be deregistered`);
  }

  async dropTable(
    request: LanceDirectoryCatalogDropTableRequest,
  ): Promise<LanceDirectoryCatalogDropTableResponse> {
    const identifier = tableIdentifier(request.id);
    for (let attempt = 0; attempt < MAX_MUTATION_RETRIES; attempt += 1) {
      const snapshot = await this.snapshot(false, true);
      if (identifier.namespace.length > 0) this.requireExistingNamespace(snapshot, identifier.namespace);
      const object = snapshot.byId.get(identifier.objectId);
      if (object?.objectType !== 'table') {
        if (identifier.namespace.length === 0 && this.directoryListingEnabled) {
          return this.v1Catalog.dropTable({ id: [identifier.name] });
        }
        failNotFound('Lance table ' + identifier.objectId + ' was not found');
      }
      if (object.location === undefined) {
        throw new LanceError('CORRUPT_FILE', `Directory Catalog table ${identifier.objectId} has no location`);
      }
      await this.ensureTableDataCanBeDeleted([object], snapshot);
      const tableUri = this.storage.getRootUri === undefined
        ? undefined
        : directoryCatalogTableUri(this.storage, object.location);
      try {
        await this.deleteObjects(snapshot, [object]);
      } catch (error) {
        if (!isConflict(error) || attempt + 1 === MAX_MUTATION_RETRIES) throw error;
        continue;
      }
      await this.deleteTableData([object]);
      return {
        id: identifier.id,
        ...(tableUri === undefined ? {} : { location: tableUri }),
        properties: null,
      };
    }
    throw new LanceError('CONFLICT', `Lance table ${identifier.objectId} could not be dropped`);
  }

  async registerTable(
    request: LanceDirectoryCatalogRegisterTableRequest,
  ): Promise<LanceDirectoryCatalogRegisterTableResponse> {
    const identifier = tableIdentifier(request.id);
    const location = relativeLocation(request.location);
    const mode = registerMode(request.mode);
    const status = await this.tableStatus(location);
    if (!status.hasData) {
      throw new LanceError('NOT_FOUND', 'Lance table data for ' + identifier.objectId + ' was not found');
    }

    for (let attempt = 0; attempt < MAX_MUTATION_RETRIES; attempt += 1) {
      const snapshot = await this.snapshot(true, true);
      if (identifier.namespace.length > 0) this.requireExistingNamespace(snapshot, identifier.namespace);
      const existing = snapshot.byId.get(identifier.objectId);
      if (existing !== undefined && mode === 'create') {
        throw new LanceError('CONFLICT', `Lance table ${identifier.objectId} is already registered`);
      }
      if (existing !== undefined && existing.objectType !== 'table') {
        throw new LanceError('CONFLICT', `Directory Catalog object ${identifier.objectId} already exists`);
      }
      if (existing !== undefined) {
        if (existing.location === location) return { location, properties: null };
        try {
          await this.updateObject(snapshot, existing, {
            objectId: identifier.objectId,
            objectType: 'table',
            location,
            ...(existing.metadata === undefined ? {} : { metadata: existing.metadata }),
          });
          return { location, properties: null };
        } catch (error) {
          if (!isConflict(error) || attempt + 1 === MAX_MUTATION_RETRIES) throw error;
          continue;
        }
      }
      try {
        if (await this.prepareEscapedIds(snapshot, identifier.id)) continue;
      } catch (error) {
        if (!isConflict(error) || attempt + 1 === MAX_MUTATION_RETRIES) throw error;
        continue;
      }
      if (identifier.namespace.length === 0 && this.directoryListingEnabled) {
        const activeLegacy = await this.tableStatus(identifier.name + TABLE_DIRECTORY_SUFFIX);
        if (activeLegacy.hasData && !activeLegacy.deregistered && location !== identifier.name + TABLE_DIRECTORY_SUFFIX) {
          throw new LanceError('CONFLICT', `Lance table ${identifier.objectId} already has storage`);
        }
      }
      try {
        await this.appendObject(snapshot, {
          objectId: identifier.objectId,
          objectType: 'table',
          location,
        });
        if (identifier.namespace.length === 0 && this.directoryListingEnabled && this.storage.deleteIfExists !== undefined) {
          await this.storage.deleteIfExists(location + '/' + DEREGISTERED_MARKER);
        }
        return { location, properties: null };
      } catch (error) {
        if (!isConflict(error) || attempt + 1 === MAX_MUTATION_RETRIES) throw error;
      }
    }
    throw new LanceError('CONFLICT', `Lance table ${identifier.objectId} could not be registered`);
  }
}
