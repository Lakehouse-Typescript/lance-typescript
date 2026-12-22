import { LanceError } from '../errors.js';
import type { LanceWritableStorage } from '../io/storage.js';
import { LanceDataset } from '../table/dataset.js';
import { parseLanceManifestPath } from '../table/version-path.js';
import { directoryCatalogTableUri, scopedDirectoryCatalogStorage } from './directory-catalog-storage.js';
import { lanceDatasetBasicStats, lanceDatasetJsonArrowSchema, type LanceJsonArrowSchema } from './namespace-schema.js';

const TABLE_DIRECTORY_SUFFIX = '.lance';
const RESERVED_MARKER = '.lance-reserved';
const DEREGISTERED_MARKER = '.lance-deregistered';

export interface LanceDirectoryCatalogListTablesRequest {
  readonly id?: readonly string[];
  readonly pageToken?: string;
  readonly limit?: number;
  readonly includeDeclared?: boolean;
}

export interface LanceDirectoryCatalogListTablesResponse {
  readonly tables: readonly string[];
  readonly pageToken?: string;
}

export interface LanceDirectoryCatalogTableExistsRequest {
  readonly id?: readonly string[];
  readonly version?: bigint;
}

export interface LanceDirectoryCatalogTableExistsResponse {
  readonly exists: boolean;
}

export interface LanceDirectoryCatalogDescribeTableRequest {
  readonly id?: readonly string[];
  readonly version?: bigint;
  readonly withTableUri?: boolean;
  readonly loadDetailedMetadata?: boolean;
  readonly checkDeclared?: boolean;
}

export interface LanceDirectoryCatalogDescribeTableResponse {
  readonly location: string;
  readonly tableUri?: string;
  readonly table?: string;
  readonly namespace?: readonly string[];
  readonly version?: bigint;
  readonly schema?: LanceJsonArrowSchema;
  readonly stats?: LanceDirectoryCatalogTableBasicStats;
  readonly metadata?: Readonly<Record<string, string>>;
  readonly properties?: Readonly<Record<string, string>> | null;
  readonly managedVersioning?: boolean;
  readonly isOnlyDeclared?: boolean;
}

export interface LanceDirectoryCatalogTableBasicStats {
  readonly numDeletedRows: number;
  readonly numFragments: number;
}

export interface LanceDirectoryCatalogDeclareTableRequest {
  readonly id?: readonly string[];
  readonly location?: string;
}

export interface LanceDirectoryCatalogDeclareTableResponse {
  readonly location?: string;
}

export interface LanceDirectoryCatalogDeregisterTableRequest {
  readonly id?: readonly string[];
}

export interface LanceDirectoryCatalogDeregisterTableResponse {}

export interface LanceDirectoryCatalogDropTableRequest {
  readonly id?: readonly string[];
}

export interface LanceDirectoryCatalogDropTableResponse {
  readonly id?: readonly string[];
  readonly location?: string;
  readonly properties?: Readonly<Record<string, string>> | null;
}

export interface LanceDirectoryCatalogRegisterTableRequest {
  readonly id?: readonly string[];
  readonly location: string;
  readonly mode?: string;
  readonly properties?: Readonly<Record<string, string>>;
}

export interface LanceDirectoryCatalogRegisterTableResponse {
  readonly location?: string;
  readonly properties?: Readonly<Record<string, string>> | null;
}

interface TableStatus {
  readonly exists: boolean;
  readonly deregistered: boolean;
  readonly reserved: boolean;
  readonly hasData: boolean;
}

function invalidArgument(message: string): never {
  throw new LanceError('INVALID_ARGUMENT', message);
}

function requireRootNamespace(id: readonly string[] | undefined): void {
  if (id !== undefined && id.length !== 0) {
    invalidArgument('Directory Catalog V1 supports only its root namespace');
  }
}

function requireTableName(id: readonly string[] | undefined): string {
  if (id === undefined || id.length !== 1) {
    invalidArgument('A table identifier must contain exactly one name');
  }
  const name = id[0]!;
  if (
    name.length === 0 ||
    name === '.' ||
    name === '..' ||
    name.includes('/') ||
    name.includes('\\') ||
    name.includes('\0')
  ) {
    invalidArgument('Table names must be non-empty single path segments');
  }
  return name;
}

function pageCursor(token: string | undefined): string | undefined {
  if (token === undefined || token.length === 0) return undefined;
  if (!token.startsWith('v1:')) invalidArgument('Invalid Directory Catalog page token');
  try {
    return decodeURIComponent(token.slice(3));
  } catch (error) {
    throw new LanceError('INVALID_ARGUMENT', 'Invalid Directory Catalog page token', { cause: error });
  }
}

function registerMode(mode: string | undefined): 'create' | 'overwrite' {
  const normalized = mode?.replaceAll('_', '').toLowerCase() ?? 'create';
  if (normalized === 'create' || normalized === 'overwrite') return normalized;
  invalidArgument('RegisterTable mode must be Create or Overwrite');
}

function tableStatus(directory: string, paths: readonly string[]): TableStatus {
  const prefix = directory + '/';
  const files = paths
    .filter((path) => path.startsWith(prefix))
    .map((path) => path.slice(prefix.length));
  const deregistered = files.includes(DEREGISTERED_MARKER);
  const reserved = files.includes(RESERVED_MARKER);
  const hasData = files.some((path) => path !== RESERVED_MARKER && path !== DEREGISTERED_MARKER);
  return {
    exists: files.length > 0 && !deregistered,
    deregistered,
    reserved,
    hasData,
  };
}

/** Provides table metadata operations for a V1 Directory Catalog root. */
export class LanceDirectoryCatalogV1 {
  constructor(private readonly storage: LanceWritableStorage) {}

  private async listFiles(prefix: string): Promise<readonly string[]> {
    const listRecursive = this.storage.listRecursive;
    if (listRecursive === undefined) {
      throw new LanceError(
        'UNSUPPORTED_FEATURE',
        'Directory Catalog V1 requires storage with recursive file listing',
      );
    }
    return listRecursive.call(this.storage, prefix);
  }

  private tableDirectory(name: string): string {
    return name + TABLE_DIRECTORY_SUFFIX;
  }

  private async inspectTable(name: string): Promise<TableStatus> {
    const directory = this.tableDirectory(name);
    return tableStatus(directory, await this.listFiles(directory));
  }

  async listTables(
    request: LanceDirectoryCatalogListTablesRequest = {},
  ): Promise<LanceDirectoryCatalogListTablesResponse> {
    requireRootNamespace(request.id);
    const cursor = pageCursor(request.pageToken);
    if (request.limit !== undefined && (!Number.isSafeInteger(request.limit) || request.limit < 1)) {
      invalidArgument('ListTables limit must be a positive safe integer');
    }
    if (this.storage.listDirectories !== undefined) {
      const directories = await this.storage.listDirectories('');
      const candidates = [...new Set(directories.filter((directory) =>
        !directory.includes('/') && directory.endsWith(TABLE_DIRECTORY_SUFFIX) &&
        directory.length > TABLE_DIRECTORY_SUFFIX.length,
      ))].map((directory) => directory.slice(0, -TABLE_DIRECTORY_SUFFIX.length))
        .filter((name) => cursor === undefined || name > cursor).sort();
      const names: string[] = [];
      const isTable = async (name: string): Promise<boolean> => {
        const directory = this.tableDirectory(name);
        const [rootFiles, versions] = await Promise.all([
          this.storage.list(directory), this.storage.list(directory + '/_versions'),
        ]);
        if (rootFiles.includes(directory + '/' + DEREGISTERED_MARKER)) return false;
        if (request.includeDeclared !== false && (rootFiles.length > 0 || versions.length > 0)) return true;
        if (versions.length > 0 || rootFiles.some((path) => path !== directory + '/' + RESERVED_MARKER)) return true;
        if (this.storage.listRecursive === undefined) return false;
        const files = await this.storage.listRecursive(directory);
        const status = tableStatus(directory, files);
        return status.exists && (request.includeDeclared !== false || status.hasData);
      };
      for (let start = 0; start < candidates.length; start += 16) {
        const batch = candidates.slice(start, start + 16);
        const matches = await Promise.all(batch.map(isTable));
        for (let index = 0; index < batch.length; index += 1) {
          if (matches[index]) names.push(batch[index]!);
        }
        if (request.limit !== undefined && names.length > request.limit) break;
      }
      if (request.limit === undefined || names.length <= request.limit) return { tables: names };
      const tables = names.slice(0, request.limit);
      return { tables, pageToken: 'v1:' + encodeURIComponent(tables[tables.length - 1]!) };
    }
    const allPaths = await this.listFiles('');
    const tablePaths = new Map<string, string[]>();
    for (const path of allPaths) {
      const segments = path.split('/');
      if (segments.length < 2) continue;
      const directory = segments[0]!;
      if (!directory.endsWith(TABLE_DIRECTORY_SUFFIX)) continue;
      const name = directory.slice(0, -TABLE_DIRECTORY_SUFFIX.length);
      if (name.length === 0) continue;
      const files = tablePaths.get(name) ?? [];
      files.push(segments.slice(1).join('/'));
      tablePaths.set(name, files);
    }
    let names = [...tablePaths.entries()]
      .filter(([, files]) => !files.includes(DEREGISTERED_MARKER))
      .filter(([, files]) =>
        request.includeDeclared !== false ||
        files.some((path) => path !== RESERVED_MARKER && path !== DEREGISTERED_MARKER),
      )
      .map(([name]) => name)
      .sort();

    if (cursor !== undefined) names = names.filter((name) => name > cursor);
    if (request.limit === undefined || names.length <= request.limit) {
      return { tables: names };
    }
    const tables = names.slice(0, request.limit);
    const last = tables[tables.length - 1]!;
    return { tables, pageToken: 'v1:' + encodeURIComponent(last) };
  }

  async tableExists(
    request: LanceDirectoryCatalogTableExistsRequest,
  ): Promise<LanceDirectoryCatalogTableExistsResponse> {
    const name = requireTableName(request.id);
    const status = await this.inspectTable(name);
    if (!status.exists) return { exists: false };
    if (request.version === undefined) return { exists: true };
    if (request.version < 1n) invalidArgument('Table version must be positive');
    const versions = await this.storage.list(this.tableDirectory(name) + '/_versions');
    return {
      exists: versions.some((path) => parseLanceManifestPath(path)?.version === request.version),
    };
  }

  async describeTable(
    request: LanceDirectoryCatalogDescribeTableRequest,
  ): Promise<LanceDirectoryCatalogDescribeTableResponse> {
    const name = requireTableName(request.id);
    const location = this.tableDirectory(name);
    if (request.version !== undefined && request.version < 1n) {
      invalidArgument('Table version must be positive');
    }
    const status = await this.inspectTable(name);
    if (!status.exists || (request.checkDeclared !== true && !status.hasData)) {
      throw new LanceError('NOT_FOUND', 'Lance table ' + name + ' was not found');
    }
    if (request.version !== undefined) {
      const versions = await this.storage.list(location + '/_versions');
      if (!versions.some((path) => parseLanceManifestPath(path)?.version === request.version)) {
        throw new LanceError('NOT_FOUND', `Lance table ${name} has no version ${request.version}`);
      }
    }
    if (request.loadDetailedMetadata === true && !status.hasData) {
      throw new LanceError('NOT_FOUND', 'Lance table ' + name + ' was declared but has no table data');
    }

    const response = {
      location,
      ...(request.withTableUri === true ? { tableUri: directoryCatalogTableUri(this.storage, location) } : {}),
      ...(request.checkDeclared === true || request.loadDetailedMetadata === true
        ? { isOnlyDeclared: !status.hasData }
        : {}),
    };
    if (request.loadDetailedMetadata !== true) return response;

    const dataset = await LanceDataset.open(
      scopedDirectoryCatalogStorage(this.storage, location),
      request.version === undefined ? {} : { version: request.version },
    );
    return {
      ...response,
      table: name,
      namespace: [],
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
    const name = requireTableName(request.id);
    const location = this.tableDirectory(name);
    if (request.location !== undefined && request.location !== location) {
      invalidArgument('Directory Catalog V1 table locations must use ' + location);
    }
    const status = await this.inspectTable(name);
    if (status.deregistered || status.hasData) {
      throw new LanceError('CONFLICT', 'Lance table ' + name + ' already has storage');
    }
    const reserved = await this.storage.writeIfAbsent(
      location + '/' + RESERVED_MARKER,
      new Uint8Array(),
    );
    if (!reserved) {
      const current = await this.inspectTable(name);
      if (!current.reserved || current.deregistered || current.hasData) {
        throw new LanceError('CONFLICT', 'Lance table ' + name + ' could not be reserved');
      }
    }
    return { location };
  }

  async deregisterTable(
    request: LanceDirectoryCatalogDeregisterTableRequest,
  ): Promise<LanceDirectoryCatalogDeregisterTableResponse> {
    const name = requireTableName(request.id);
    const status = await this.inspectTable(name);
    if (!status.exists) throw new LanceError('NOT_FOUND', 'Lance table ' + name + ' was not found');
    await this.storage.writeIfAbsent(
      this.tableDirectory(name) + '/' + DEREGISTERED_MARKER,
      new Uint8Array(),
    );
    return {};
  }

  async dropTable(
    request: LanceDirectoryCatalogDropTableRequest,
  ): Promise<LanceDirectoryCatalogDropTableResponse> {
    const name = requireTableName(request.id);
    const location = this.tableDirectory(name);
    const tableUri = this.storage.getRootUri === undefined
      ? undefined
      : directoryCatalogTableUri(this.storage, location);
    const status = await this.inspectTable(name);
    if (!status.exists && !status.deregistered) {
      throw new LanceError('NOT_FOUND', 'Lance table ' + name + ' was not found');
    }

    const deleteIfExists = this.storage.deleteIfExists;
    if (deleteIfExists === undefined) {
      throw new LanceError(
        'UNSUPPORTED_FEATURE',
        'DropTable requires storage with file deletion support',
      );
    }
    const prefix = location + '/';
    const paths = (await this.listFiles(location)).filter((path) => {
      if (!path.startsWith(prefix)) return false;
      const relative = path.slice(prefix.length);
      if (
        relative.length === 0 || path.includes('\\') || path.includes('\0') ||
        relative.split('/').some((segment) => segment.length === 0 || segment === '.' || segment === '..')
      ) {
        throw new LanceError('IO_FAILURE', 'Storage returned an invalid table path during DropTable');
      }
      return true;
    });

    try {
      for (const path of paths) await deleteIfExists.call(this.storage, path);
    } catch (error) {
      throw new LanceError('IO_FAILURE', 'DropTable could not finish deleting table data', { cause: error });
    }

    return {
      id: [name],
      ...(tableUri === undefined ? {} : { location: tableUri }),
      properties: null,
    };
  }

  async registerTable(
    request: LanceDirectoryCatalogRegisterTableRequest,
  ): Promise<LanceDirectoryCatalogRegisterTableResponse> {
    const name = requireTableName(request.id);
    const location = this.tableDirectory(name);
    if (request.location !== location) {
      invalidArgument('Directory Catalog V1 table locations must use ' + location);
    }
    const mode = registerMode(request.mode);
    const status = await this.inspectTable(name);
    if (!status.hasData) {
      throw new LanceError('NOT_FOUND', 'Lance table data for ' + name + ' was not found');
    }
    if (!status.deregistered && mode === 'create') {
      throw new LanceError('CONFLICT', 'Lance table ' + name + ' is already registered');
    }
    if (status.deregistered) {
      const deleteIfExists = this.storage.deleteIfExists;
      if (deleteIfExists === undefined) {
        throw new LanceError(
          'UNSUPPORTED_FEATURE',
          'RegisterTable requires storage with marker-file deletion support',
        );
      }
      const removed = await deleteIfExists.call(
        this.storage,
        location + '/' + DEREGISTERED_MARKER,
      );
      const current = await this.inspectTable(name);
      if (current.deregistered || !current.hasData || (!removed && mode === 'create')) {
        throw new LanceError('CONFLICT', 'Lance table ' + name + ' could not be registered');
      }
    }
    return { location, properties: null };
  }
}
