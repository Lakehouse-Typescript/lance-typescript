import { LanceError } from '../errors.js';
import type { LanceStorage } from '../io/storage.js';
import type {
  LanceRestCreateTableVersionRequest,
  LanceTableVersionNamespace,
} from '../catalog/rest-catalog.js';

export type LanceExternalManifestNamingScheme = 'V1' | 'V2';

export interface LanceExternalManifestVersion {
  readonly version: bigint;
  readonly manifestPath: string;
  readonly manifestSize?: bigint;
}

export interface LanceExternalManifestTagVersion {
  readonly version: bigint;
  readonly branch?: string;
}

export interface LanceExternalManifestCreateRequest {
  readonly version: bigint;
  readonly manifestPath: string;
  readonly branch?: string;
  readonly manifestSize?: bigint;
  readonly namingScheme?: LanceExternalManifestNamingScheme;
}

export interface LanceExternalManifestStore {
  getVersion(version: bigint, branch?: string): Promise<LanceExternalManifestVersion>;
  getLatestVersion(branch?: string): Promise<LanceExternalManifestVersion | undefined>;
  getTagVersion?(tag: string): Promise<LanceExternalManifestTagVersion>;
  createVersion(request: LanceExternalManifestCreateRequest): Promise<LanceExternalManifestVersion>;
}

/** Adapts a Lance Namespace version API to the table manifest-store contract. */
export class LanceNamespaceExternalManifestStore implements LanceExternalManifestStore {
  private readonly namespace: LanceTableVersionNamespace;
  private readonly tableId: readonly string[];

  constructor(namespace: LanceTableVersionNamespace, tableId: readonly string[]) {
    if (tableId.length === 0 || tableId.some((part) => part.length === 0)) {
      throw new LanceError('INVALID_ARGUMENT', 'External manifest store requires a table identifier');
    }
    this.namespace = namespace;
    this.tableId = [...tableId];
  }

  async getVersion(version: bigint, branch?: string): Promise<LanceExternalManifestVersion> {
    const response = await this.namespace.describeTableVersion({
      id: this.tableId,
      version,
      ...(branch === undefined ? {} : { branch }),
    });
    return response.version;
  }

  async getLatestVersion(branch?: string): Promise<LanceExternalManifestVersion | undefined> {
    const response = await this.namespace.listTableVersions({
      id: this.tableId,
      descending: true,
      limit: 1,
      ...(branch === undefined ? {} : { branch }),
    });
    return response.versions[0];
  }

  async getTagVersion(tag: string): Promise<LanceExternalManifestTagVersion> {
    if (this.namespace.getTableTagVersion === undefined) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Namespace does not support external table tag lookups');
    }
    const response = await this.namespace.getTableTagVersion({ id: this.tableId, tag });
    return response;
  }

  async createVersion(
    request: LanceExternalManifestCreateRequest,
  ): Promise<LanceExternalManifestVersion> {
    const restRequest: Omit<LanceRestCreateTableVersionRequest, 'id'> = request;
    const response = await this.namespace.createTableVersion({ id: this.tableId, ...restRequest });
    return response.version;
  }
}

export function manifestNamingSchemeForStore(naming: 'direct' | 'inverted'): LanceExternalManifestNamingScheme {
  return naming === 'direct' ? 'V1' : 'V2';
}

export function resolveExternalManifestPath(storage: LanceStorage, path: string): string {
  if (typeof path !== 'string' || path.length === 0) {
    throw new LanceError('CORRUPT_FILE', 'External manifest store returned an empty manifest path');
  }
  let relativePath = path;
  const rootUri = storage.getRootUri?.();
  if (rootUri !== undefined) {
    const root = rootUri.replace(/\/+$/u, '');
    if (path.startsWith(`${root}/`)) relativePath = path.slice(root.length + 1);
    else if (path === root) {
      throw new LanceError('CORRUPT_FILE', 'External manifest path resolves to the table root');
    }
  }
  if (
    relativePath.startsWith('/') || relativePath.includes('\\') || relativePath.includes('\0') ||
    relativePath.includes('://') || relativePath.split('/').some((part) => part === '' || part === '.' || part === '..')
  ) {
    throw new LanceError('CORRUPT_FILE', 'External manifest store returned a path outside the table root');
  }
  return relativePath;
}
