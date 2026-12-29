import { tableFromIPC, tableToIPC, type Table as ArrowTable } from 'arrow-typescript';
import { LanceError, type LanceErrorCode } from '../errors.js';
import type {
  LanceDirectoryCatalogDeclareTableRequest,
  LanceDirectoryCatalogDeclareTableResponse,
  LanceDirectoryCatalogDeregisterTableRequest,
  LanceDirectoryCatalogDeregisterTableResponse,
  LanceDirectoryCatalogDescribeTableRequest,
  LanceDirectoryCatalogDescribeTableResponse,
  LanceDirectoryCatalogListTablesRequest,
  LanceDirectoryCatalogListTablesResponse,
  LanceDirectoryCatalogRegisterTableRequest,
  LanceDirectoryCatalogRegisterTableResponse,
  LanceDirectoryCatalogTableExistsRequest,
  LanceDirectoryCatalogTableExistsResponse,
  LanceDirectoryCatalogTableBasicStats,
} from './directory-catalog-v1.js';
import type {
  LanceDirectoryCatalogCreateNamespaceRequest,
  LanceDirectoryCatalogCreateNamespaceResponse,
  LanceDirectoryCatalogDescribeNamespaceRequest,
  LanceDirectoryCatalogDescribeNamespaceResponse,
  LanceDirectoryCatalogDropNamespaceRequest,
  LanceDirectoryCatalogDropNamespaceResponse,
  LanceDirectoryCatalogListNamespacesRequest,
  LanceDirectoryCatalogListNamespacesResponse,
  LanceDirectoryCatalogNamespaceExistsRequest,
  LanceDirectoryCatalogNamespaceExistsResponse,
} from './directory-catalog-v2.js';
import type { LanceJsonArrowDataType, LanceJsonArrowSchema } from './namespace-schema.js';

export interface LanceRestCatalogOptions {
  readonly delimiter?: string;
  readonly apiKey?: string;
  readonly authToken?: string;
  readonly context?: Readonly<Record<string, string>>;
  readonly legacyContextHeaders?: boolean;
  readonly headers?: NonNullable<RequestInit['headers']>;
  readonly fetch?: typeof fetch;
  readonly signal?: AbortSignal;
  readonly timeoutMs?: number;
}

export interface LanceRestListAllTablesRequest {
  readonly pageToken?: string;
  readonly limit?: number;
  readonly includeDeclared?: boolean;
  readonly delimiter?: string;
}

export interface LanceRestListAllTablesResponse {
  readonly tables: readonly string[];
  readonly pageToken?: string;
}

export interface LanceRestCreateTableRequest {
  readonly id: readonly string[];
  readonly data: ArrowTable;
  readonly mode?: string;
  readonly location?: string;
  readonly properties?: Readonly<Record<string, string>>;
  readonly storageOptions?: Readonly<Record<string, string>>;
}

export interface LanceRestDescribeTableRequest extends LanceDirectoryCatalogDescribeTableRequest {
  readonly vendCredentials?: boolean;
  readonly branch?: string;
  readonly tag?: string;
}

export interface LanceRestDescribeTableResponse extends LanceDirectoryCatalogDescribeTableResponse {
  readonly storageOptions?: Readonly<Record<string, string>>;
}

export interface LanceRestDeclareTableRequest extends LanceDirectoryCatalogDeclareTableRequest {
  readonly vendCredentials?: boolean;
  readonly properties?: Readonly<Record<string, string>>;
}

export interface LanceRestDeclareTableResponse extends LanceDirectoryCatalogDeclareTableResponse {
  readonly storageOptions?: Readonly<Record<string, string>>;
  readonly properties?: Readonly<Record<string, string>> | null;
  readonly transactionId?: string;
  readonly managedVersioning?: boolean;
}

export interface LanceRestCreateTableResponse {
  readonly location?: string;
  readonly version?: bigint;
  readonly properties?: Readonly<Record<string, string>> | null;
  readonly storageOptions?: Readonly<Record<string, string>>;
  readonly transactionId?: string;
}

export interface LanceRestDropTableRequest {
  readonly id: readonly string[];
}

export interface LanceRestDropTableResponse {
  readonly transactionId?: string;
  readonly id?: readonly string[];
  readonly location?: string;
  readonly properties?: Readonly<Record<string, string>> | null;
}

export type LanceRestTransactionStatus =
  | 'Queued' | 'Running' | 'Succeeded' | 'Failed' | 'Canceled'
  | 'queued' | 'running' | 'succeeded' | 'failed' | 'canceled';

export type LanceRestSetPropertyMode = 'Overwrite' | 'Fail' | 'Skip' | 'overwrite' | 'fail' | 'skip';
export type LanceRestUnsetPropertyMode = 'Fail' | 'Skip' | 'fail' | 'skip';

export interface LanceRestAlterTransactionSetStatus {
  readonly status: LanceRestTransactionStatus;
}

export interface LanceRestAlterTransactionSetProperty {
  readonly key: string;
  readonly value: string;
  readonly mode?: LanceRestSetPropertyMode;
}

export interface LanceRestAlterTransactionUnsetProperty {
  readonly key: string;
  readonly mode?: LanceRestUnsetPropertyMode;
}

export type LanceRestAlterTransactionAction =
  | {
      readonly setStatusAction: LanceRestAlterTransactionSetStatus;
      readonly setPropertyAction?: never;
      readonly unsetPropertyAction?: never;
    }
  | {
      readonly setStatusAction?: never;
      readonly setPropertyAction: LanceRestAlterTransactionSetProperty;
      readonly unsetPropertyAction?: never;
    }
  | {
      readonly setStatusAction?: never;
      readonly setPropertyAction?: never;
      readonly unsetPropertyAction: LanceRestAlterTransactionUnsetProperty;
    };

export interface LanceRestDescribeTransactionRequest {
  readonly id: readonly string[];
}

export interface LanceRestDescribeTransactionResponse {
  readonly status: LanceRestTransactionStatus;
  readonly properties?: Readonly<Record<string, string>>;
}

export interface LanceRestAlterTransactionRequest {
  readonly id: readonly string[];
  readonly actions: readonly LanceRestAlterTransactionAction[];
}

export interface LanceRestAlterTransactionResponse {
  readonly status: LanceRestTransactionStatus;
  readonly properties?: Readonly<Record<string, string>>;
}

export interface LanceRestInsertIntoTableRequest {
  readonly id: readonly string[];
  readonly data: ArrowTable;
  readonly mode?: 'append' | 'overwrite';
  readonly branch?: string;
}

export interface LanceRestInsertIntoTableResponse {
  readonly numInsertedRows?: number;
  readonly version?: bigint;
}

export interface LanceRestMergeInsertIntoTableRequest {
  readonly id: readonly string[];
  readonly data: ArrowTable;
  readonly on: string | readonly string[];
  readonly branch?: string;
  readonly whenMatchedUpdateAll?: boolean;
  readonly whenMatchedUpdateAllFilt?: string;
  readonly whenNotMatchedInsertAll?: boolean;
  readonly whenNotMatchedBySourceDelete?: boolean;
  readonly whenNotMatchedBySourceDeleteFilt?: string;
  readonly timeout?: string;
  readonly useIndex?: boolean;
}

export interface LanceRestMergeInsertIntoTableResponse {
  readonly numUpdatedRows?: bigint;
  readonly numInsertedRows?: bigint;
  readonly numDeletedRows?: bigint;
  readonly version?: bigint;
}

export interface LanceRestDeleteFromTableRequest {
  readonly id: readonly string[];
  readonly predicate: string;
  readonly branch?: string;
}

export interface LanceRestDeleteFromTableResponse {
  readonly transactionId?: string;
  readonly version?: bigint;
}

export type LanceRestColumnUpdate = readonly [columnPath: string, expression: string];

export interface LanceRestUpdateTableRequest {
  readonly id: readonly string[];
  readonly updates: readonly LanceRestColumnUpdate[];
  readonly predicate?: string | null;
  readonly branch?: string;
  readonly properties?: Readonly<Record<string, string>>;
}

export interface LanceRestUpdateTableResponse {
  readonly updatedRows: bigint;
  readonly version: bigint;
  readonly transactionId?: string;
  readonly properties?: Readonly<Record<string, string>> | null;
}

export interface LanceRestTableVersion {
  readonly version: bigint;
  readonly manifestPath: string;
  readonly manifestSize?: bigint;
  readonly eTag?: string;
  readonly timestampMillis?: bigint;
  readonly metadata?: Readonly<Record<string, string>> | null;
}

export interface LanceRestListTableVersionsRequest {
  readonly id: readonly string[];
  readonly branch?: string;
  readonly pageToken?: string;
  readonly limit?: number;
  readonly descending?: boolean;
}

export interface LanceRestListTableVersionsResponse {
  readonly versions: readonly LanceRestTableVersion[];
  readonly pageToken?: string;
}

export type LanceManifestNamingScheme = 'V1' | 'V2';

export interface LanceRestCreateTableVersionRequest {
  readonly id: readonly string[];
  readonly version: bigint;
  readonly manifestPath: string;
  readonly branch?: string;
  readonly manifestSize?: bigint;
  readonly eTag?: string;
  readonly metadata?: Readonly<Record<string, string>>;
  readonly namingScheme?: LanceManifestNamingScheme;
}

export interface LanceRestCreateTableVersionResponse {
  readonly version: LanceRestTableVersion;
  readonly transactionId?: string;
}

export interface LanceRestDescribeTableVersionRequest {
  readonly id: readonly string[];
  readonly version: bigint;
  readonly branch?: string;
}

export interface LanceRestDescribeTableVersionResponse {
  readonly version: LanceRestTableVersion;
}

export interface LanceRestVersionRange {
  readonly startVersion: bigint;
  readonly endVersion: bigint;
}

export interface LanceRestBatchDeleteTableVersionsRequest {
  readonly id: readonly string[];
  readonly ranges: readonly LanceRestVersionRange[];
  readonly branch?: string;
}

export interface LanceRestBatchDeleteTableVersionsResponse {
  readonly deletedCount?: bigint;
  readonly transactionId?: string;
}

export interface LanceRestCreateTableVersionEntry extends Omit<LanceRestCreateTableVersionRequest, 'id'> {
  readonly id: readonly string[];
}

export interface LanceRestBatchCreateTableVersionsRequest {
  readonly entries: readonly LanceRestCreateTableVersionEntry[];
}

export interface LanceRestBatchCreateTableVersionsResponse {
  readonly versions: readonly LanceRestTableVersion[];
  readonly transactionId?: string;
}

export interface LanceRestBatchCommitDeclareTableRequest {
  readonly id: readonly string[];
  readonly location?: string;
  readonly vendCredentials?: boolean;
  readonly properties?: Readonly<Record<string, string>>;
}

export interface LanceRestBatchCommitDeregisterTableRequest {
  readonly id: readonly string[];
}

export type LanceRestBatchCommitOperation =
  | {
      readonly declareTable: LanceRestBatchCommitDeclareTableRequest;
      readonly createTableVersion?: never;
      readonly deleteTableVersions?: never;
      readonly deregisterTable?: never;
    }
  | {
      readonly declareTable?: never;
      readonly createTableVersion: LanceRestCreateTableVersionRequest;
      readonly deleteTableVersions?: never;
      readonly deregisterTable?: never;
    }
  | {
      readonly declareTable?: never;
      readonly createTableVersion?: never;
      readonly deleteTableVersions: LanceRestBatchDeleteTableVersionsRequest;
      readonly deregisterTable?: never;
    }
  | {
      readonly declareTable?: never;
      readonly createTableVersion?: never;
      readonly deleteTableVersions?: never;
      readonly deregisterTable: LanceRestBatchCommitDeregisterTableRequest;
    };

export interface LanceRestBatchCommitTablesRequest {
  readonly operations: readonly LanceRestBatchCommitOperation[];
}

export interface LanceRestBatchCommitDeclareTableResponse {
  readonly transactionId?: string;
  readonly location?: string;
  readonly storageOptions?: Readonly<Record<string, string>>;
  readonly properties?: Readonly<Record<string, string>> | null;
  readonly managedVersioning?: boolean;
}

export type LanceRestBatchCommitResult =
  | { readonly declareTable: LanceRestBatchCommitDeclareTableResponse }
  | { readonly createTableVersion: LanceRestCreateTableVersionResponse }
  | { readonly deleteTableVersions: LanceRestBatchDeleteTableVersionsResponse }
  | { readonly deregisterTable: LanceRestDropTableResponse };

export interface LanceRestBatchCommitTablesResponse {
  readonly results: readonly LanceRestBatchCommitResult[];
  readonly transactionId?: string;
}

export interface LanceTableVersionNamespace {
  listTableVersions(request: LanceRestListTableVersionsRequest): Promise<LanceRestListTableVersionsResponse>;
  createTableVersion(request: LanceRestCreateTableVersionRequest): Promise<LanceRestCreateTableVersionResponse>;
  describeTableVersion(request: LanceRestDescribeTableVersionRequest): Promise<LanceRestDescribeTableVersionResponse>;
  getTableTagVersion?(
    request: LanceRestGetTableTagVersionRequest,
  ): Promise<LanceRestGetTableTagVersionResponse>;
  batchCreateTableVersions(
    request: LanceRestBatchCreateTableVersionsRequest,
  ): Promise<LanceRestBatchCreateTableVersionsResponse>;
  batchDeleteTableVersions(
    request: LanceRestBatchDeleteTableVersionsRequest,
  ): Promise<LanceRestBatchDeleteTableVersionsResponse>;
}

export interface LanceRestTableTagContents {
  readonly version: bigint;
  readonly manifestSize: bigint;
  readonly branch?: string;
}

export interface LanceRestListTableTagsRequest {
  readonly id: readonly string[];
  readonly pageToken?: string;
  readonly limit?: number;
}

export interface LanceRestListTableTagsResponse {
  readonly tags: Readonly<Record<string, LanceRestTableTagContents>>;
  readonly pageToken?: string;
}

export interface LanceRestCreateTableTagRequest {
  readonly id: readonly string[];
  readonly tag: string;
  readonly version: bigint;
  readonly branch?: string;
}

export interface LanceRestCreateTableTagResponse {
  readonly transactionId?: string;
}

export interface LanceRestDeleteTableTagRequest {
  readonly id: readonly string[];
  readonly tag: string;
}

export interface LanceRestDeleteTableTagResponse {
  readonly transactionId?: string;
}

export interface LanceRestUpdateTableTagRequest {
  readonly id: readonly string[];
  readonly tag: string;
  readonly version: bigint;
  readonly branch?: string;
}

export interface LanceRestUpdateTableTagResponse {
  readonly transactionId?: string;
}

export interface LanceRestGetTableTagVersionRequest {
  readonly id: readonly string[];
  readonly tag: string;
}

export interface LanceRestGetTableTagVersionResponse {
  readonly version: bigint;
  readonly branch?: string;
}

export interface LanceRestCreateTableIndexRequest {
  readonly id: readonly string[];
  readonly column: string;
  readonly indexType: string;
  readonly branch?: string;
  readonly name?: string;
  readonly distanceType?: string;
  readonly numPartitions?: number;
  readonly numSubVectors?: number;
  readonly numBits?: number;
  readonly sampleRate?: number;
  readonly maxIterations?: number;
  readonly targetPartitionSize?: number;
  readonly m?: number;
  readonly efConstruction?: number;
  readonly withPosition?: boolean;
  readonly baseTokenizer?: string;
  readonly language?: string;
  readonly maxTokenLength?: number;
  readonly lowerCase?: boolean;
  readonly stem?: boolean;
  readonly removeStopWords?: boolean;
  readonly asciiFolding?: boolean;
}

export interface LanceRestCreateTableIndexResponse {
  readonly transactionId?: string;
}

export type LanceRestCreateTableScalarIndexRequest = LanceRestCreateTableIndexRequest;
export type LanceRestCreateTableScalarIndexResponse = LanceRestCreateTableIndexResponse;

export interface LanceRestIndexContent {
  readonly indexName: string;
  readonly indexUuid: string;
  readonly columns: readonly string[];
  readonly status: string;
  readonly indexType?: string;
  readonly typeUrl?: string;
  readonly numIndexedRows?: bigint;
  readonly numUnindexedRows?: bigint;
  readonly sizeBytes?: bigint;
  readonly numSegments?: bigint;
  readonly createdAt?: string;
  readonly indexVersion?: bigint;
  readonly indexDetails?: string;
}

export interface LanceRestListTableIndicesRequest {
  readonly id: readonly string[];
  readonly version?: bigint;
  readonly branch?: string;
  readonly pageToken?: string;
  readonly limit?: number;
}

export interface LanceRestListTableIndicesResponse {
  readonly indexes: readonly LanceRestIndexContent[];
  readonly pageToken?: string;
}

export interface LanceRestDescribeTableIndexStatsRequest {
  readonly id: readonly string[];
  readonly indexName: string;
  readonly version?: bigint;
  readonly branch?: string;
}

export interface LanceRestDescribeTableIndexStatsResponse {
  readonly distanceType?: string;
  readonly indexType?: string;
  readonly numIndexedRows?: bigint;
  readonly numUnindexedRows?: bigint;
  readonly numIndices?: bigint;
}

export interface LanceRestDropTableIndexRequest {
  readonly id: readonly string[];
  readonly indexName: string;
  readonly branch?: string;
}

export interface LanceRestDropTableIndexResponse {
  readonly transactionId?: string;
}

export interface LanceRestBranchContents {
  readonly parentBranch?: string;
  readonly parentVersion: bigint;
  readonly createAt: bigint;
  readonly manifestSize: bigint;
  readonly metadata?: Readonly<Record<string, string>> | null;
}

export interface LanceRestCreateTableBranchRequest {
  readonly id: readonly string[];
  readonly name: string;
  readonly fromBranch?: string;
  readonly fromVersion?: bigint;
}

export interface LanceRestCreateTableBranchResponse {
  readonly transactionId?: string;
}

export interface LanceRestListTableBranchesRequest {
  readonly id: readonly string[];
  readonly pageToken?: string;
  readonly limit?: number;
}

export interface LanceRestListTableBranchesResponse {
  readonly branches: Readonly<Record<string, LanceRestBranchContents>>;
  readonly pageToken?: string;
}

export interface LanceRestDeleteTableBranchRequest {
  readonly id: readonly string[];
  readonly name: string;
}

export interface LanceRestDeleteTableBranchResponse {
  readonly transactionId?: string;
}

export interface LanceRestRenameTableRequest {
  readonly id: readonly string[];
  readonly newTableName: string;
  readonly newNamespaceId?: readonly string[];
}

export interface LanceRestRenameTableResponse {
  readonly transactionId?: string;
}

export interface LanceRestRestoreTableRequest {
  readonly id: readonly string[];
  readonly version: bigint;
  readonly branch?: string;
}

export interface LanceRestRestoreTableResponse {
  readonly transactionId?: string;
}

export interface LanceRestGetTableStatsRequest {
  readonly id: readonly string[];
  readonly branch?: string;
}

export interface LanceRestGetTableStatsResponse {
  readonly totalBytes: number;
  readonly numRows: number;
  readonly numIndices: number;
  readonly fragmentStats: {
    readonly numFragments: number;
    readonly numSmallFragments: number;
    readonly lengths: Readonly<Record<'min' | 'max' | 'mean' | 'p25' | 'p50' | 'p75' | 'p99', number>>;
  };
}

export interface LanceRestUpdateTableSchemaMetadataRequest {
  readonly id: readonly string[];
  readonly metadata: Readonly<Record<string, string>>;
  readonly branch?: string;
}

export type LanceRestUpdateTableSchemaMetadataResponse = Readonly<Record<string, string>>;

export interface LanceRestAddVirtualColumnOutput {
  readonly column: string;
  readonly structField: string;
  readonly dataType: LanceJsonArrowDataType;
  readonly nullable: boolean;
  readonly metadata?: Readonly<Record<string, string>>;
}

export interface LanceRestAddVirtualColumn {
  readonly inputColumns: readonly string[];
  readonly outputs: readonly LanceRestAddVirtualColumnOutput[];
  readonly image: string;
  readonly udf: string;
  readonly udfName: string;
  readonly udfVersion: string;
  readonly udfBackend?: string | null;
  readonly autoBackfill?: boolean | null;
  readonly manifest?: string | null;
  readonly manifestChecksum?: string | null;
  readonly fieldMetadata?: Readonly<Record<string, string>>;
}

export interface LanceRestNewColumnTransform {
  readonly name: string;
  readonly expression?: string | null;
  readonly computed?: string | null;
  readonly virtualColumn?: LanceRestAddVirtualColumn | null;
}

export interface LanceRestAlterTableAddColumnsRequest {
  readonly id: readonly string[];
  readonly newColumns: readonly LanceRestNewColumnTransform[];
  readonly branch?: string;
}

export interface LanceRestAlterTableAddColumnsResponse {
  readonly version: bigint;
}

export interface LanceRestAlterVirtualColumn {
  readonly inputColumns?: readonly string[] | null;
  readonly image?: string | null;
  readonly udf?: string | null;
  readonly udfName?: string | null;
  readonly udfVersion?: string | null;
  readonly udfBackend?: string | null;
  readonly autoBackfill?: boolean | null;
  readonly manifest?: string | null;
  readonly manifestChecksum?: string | null;
  readonly fieldMetadata?: Readonly<Record<string, string>>;
}

export interface LanceRestColumnAlteration {
  readonly path: string;
  readonly dataType?: LanceJsonArrowDataType;
  readonly rename?: string | null;
  readonly nullable?: boolean | null;
  readonly virtualColumn?: LanceRestAlterVirtualColumn | null;
}

export interface LanceRestAlterTableAlterColumnsRequest {
  readonly id: readonly string[];
  readonly alterations: readonly LanceRestColumnAlteration[];
  readonly branch?: string;
}

export interface LanceRestAlterTableAlterColumnsResponse {
  readonly version: bigint;
}

export interface LanceRestUpdateFieldMetadataEntry {
  readonly path: string;
  readonly metadata: Readonly<Record<string, string | null>>;
  readonly replace?: boolean | null;
}

export interface LanceRestUpdateFieldMetadataRequest {
  readonly id: readonly string[];
  readonly updates: readonly LanceRestUpdateFieldMetadataEntry[];
  readonly branch?: string;
}

export interface LanceRestUpdateFieldMetadataResponse {
  readonly version: bigint;
  readonly fields?: Readonly<Record<string, Readonly<Record<string, string>>>>;
}

export interface LanceRestAlterTableDropColumnsRequest {
  readonly id: readonly string[];
  readonly columns: readonly string[];
  readonly branch?: string;
}

export interface LanceRestAlterTableDropColumnsResponse {
  readonly version: bigint;
  readonly transactionId?: string;
}

export interface LanceRestAlterTableBackfillColumnsRequest {
  readonly id: readonly string[];
  readonly column: string;
  readonly branch?: string;
  readonly where?: string | null;
  readonly concurrency?: number | null;
  readonly intraApplierConcurrency?: number | null;
  readonly minCheckpointSize?: number | null;
  readonly maxCheckpointSize?: number | null;
  readonly batchCheckpointFlushIntervalSeconds?: number | null;
  readonly readVersion?: bigint | null;
  readonly taskSize?: number | null;
  readonly numFrags?: number | null;
  readonly checkpointSize?: number | null;
  readonly commitGranularity?: number | null;
  readonly cluster?: string | null;
  readonly manifest?: string | null;
}

export interface LanceRestAlterTableBackfillColumnsResponse {
  readonly jobId: string;
}

export interface LanceRestRefreshMaterializedViewRequest {
  readonly id: readonly string[];
  readonly srcVersion?: bigint | null;
  readonly maxRowsPerFragment?: number | null;
  readonly concurrency?: number | null;
  readonly intraApplierConcurrency?: number | null;
  readonly sourceTaskSize?: number | null;
  readonly cluster?: string | null;
  readonly outputLimit?: number | null;
  readonly manifest?: string | null;
}

export interface LanceRestRefreshMaterializedViewResponse {
  readonly jobId: string;
}

export interface LanceRestMaterializedViewUdtfEntry {
  readonly kind: 'udtf' | 'chunker';
  readonly udtf: string;
  readonly udtfSha: string;
  readonly udtfName: string;
  readonly udtfVersion: string;
  readonly inputColumns?: readonly string[] | null;
  readonly partitionBy?: string | null;
  readonly partitionByIndexedColumn?: string | null;
  readonly numCpus?: number | null;
  readonly numGpus?: number | null;
  readonly memory?: number | null;
  readonly errorHandling?: Readonly<Record<string, unknown>> | null;
  readonly batch?: boolean | null;
  readonly manifest?: string | null;
  readonly manifestChecksum?: string | null;
}

export interface LanceRestCreateMaterializedViewRequestBase {
  readonly id: readonly string[];
  readonly sourceQuery: string;
  readonly outputSchema: string;
  readonly withNoData?: boolean;
  readonly autoRefresh?: boolean | null;
}

export type LanceRestCreateMaterializedViewRequest =
  | (LanceRestCreateMaterializedViewRequestBase & {
      readonly kind: 'query';
      readonly udtfSpec?: null;
    })
  | (LanceRestCreateMaterializedViewRequestBase & {
      readonly kind: 'udtf';
      readonly udtfSpec: LanceRestMaterializedViewUdtfEntry & { readonly kind: 'udtf' };
    })
  | (LanceRestCreateMaterializedViewRequestBase & {
      readonly kind: 'chunker';
      readonly udtfSpec: LanceRestMaterializedViewUdtfEntry & { readonly kind: 'chunker' };
    });

export interface LanceRestCreateMaterializedViewResponse {
  readonly version: bigint;
  readonly jobId?: string | null;
}

export interface LanceRestCountRowsRequest {
  readonly id: readonly string[];
  readonly version?: bigint;
  readonly branch?: string;
  readonly predicate?: string;
}

export type LanceRestCountTableRowsRequest = LanceRestCountRowsRequest;

export interface LanceRestQueryColumns {
  readonly columnNames?: readonly string[];
  readonly columnAliases?: Readonly<Record<string, string>>;
}

export type LanceRestQueryVector =
  | { readonly singleVector: readonly number[] | Float32Array | Float64Array; readonly multiVector?: never }
  | { readonly multiVector: readonly (readonly number[] | Float32Array | Float64Array)[]; readonly singleVector?: never };

export type LanceRestFtsQuery =
  | { readonly match: LanceRestFtsMatch }
  | { readonly phrase: LanceRestFtsPhrase }
  | { readonly boost: LanceRestFtsBoost }
  | { readonly multiMatch: { readonly matchQueries: readonly LanceRestFtsMatch[] } }
  | { readonly boolean: LanceRestFtsBoolean };

export interface LanceRestFtsMatch {
  readonly terms: string;
  readonly boost?: number;
  readonly column?: string;
  readonly fuzziness?: number;
  readonly maxExpansions?: number;
  readonly operator?: 'And' | 'Or' | 'and' | 'or';
  readonly prefixLength?: number;
}

export interface LanceRestFtsPhrase {
  readonly terms: string;
  readonly column?: string;
  readonly slop?: number;
}

export interface LanceRestFtsBoost {
  readonly positive: LanceRestFtsQuery;
  readonly negative: LanceRestFtsQuery;
  readonly negativeBoost?: number;
}

export interface LanceRestFtsBoolean {
  readonly must: readonly LanceRestFtsQuery[];
  readonly should: readonly LanceRestFtsQuery[];
  readonly mustNot: readonly LanceRestFtsQuery[];
}

export type LanceRestFullTextQuery =
  | { readonly stringQuery: { readonly query: string; readonly columns?: readonly string[] }; readonly structuredQuery?: never }
  | { readonly structuredQuery: { readonly query: LanceRestFtsQuery }; readonly stringQuery?: never };

export interface LanceRestQueryTableRequest {
  readonly id: readonly string[];
  readonly vector: LanceRestQueryVector | null;
  readonly k: number;
  readonly branch?: string;
  readonly bypassVectorIndex?: boolean;
  readonly columns?: LanceRestQueryColumns | null;
  readonly distanceType?: string;
  readonly ef?: number;
  readonly fastSearch?: boolean;
  readonly filter?: string;
  readonly fullTextQuery?: LanceRestFullTextQuery | null;
  readonly lowerBound?: number;
  readonly maximumNprobes?: number;
  readonly minimumNprobes?: number;
  readonly nprobes?: number;
  readonly offset?: number;
  readonly prefilter?: boolean;
  readonly refineFactor?: number;
  readonly upperBound?: number;
  readonly vectorColumn?: string;
  readonly version?: bigint;
  readonly withRowId?: boolean;
}

export interface LanceRestExplainTableQueryPlanRequest {
  readonly id: readonly string[];
  readonly query: Omit<LanceRestQueryTableRequest, 'id'>;
  readonly verbose?: boolean;
}

export interface LanceRestExplainTableQueryPlanResponse {
  readonly plan: string;
}

export interface LanceRestAnalyzeTableQueryPlanRequest {
  readonly id: readonly string[];
  readonly query: Omit<LanceRestQueryTableRequest, 'id'>;
}

export interface LanceRestAnalyzeTableQueryPlanResponse {
  readonly analysis: string;
}

interface RestRequestOptions {
  readonly allowNotFound?: boolean;
  readonly accept?: string;
  readonly contentType?: string;
  readonly bodyFormat?: 'json' | 'raw';
  readonly headers?: NonNullable<RequestInit['headers']>;
}

export interface LanceRestErrorDetails {
  readonly namespaceCode?: number;
  readonly context?: Readonly<Record<string, string>>;
  readonly instance?: string;
  readonly cause?: unknown;
  readonly retryAfter?: string;
}

/** Carries the remote HTTP and Lance Namespace error details. */
export class LanceRestError extends LanceError {
  readonly httpStatus: number;
  readonly namespaceCode: number | undefined;
  readonly context: Readonly<Record<string, string>> | undefined;
  readonly instance: string | undefined;
  readonly retryAfter: string | undefined;

  constructor(
    code: LanceErrorCode,
    message: string,
    httpStatus: number,
    details: LanceRestErrorDetails = {},
  ) {
    super(code, message, details.cause === undefined ? undefined : { cause: details.cause });
    this.name = 'LanceRestError';
    this.httpStatus = httpStatus;
    this.namespaceCode = details.namespaceCode;
    this.context = details.context;
    this.instance = details.instance;
    this.retryAfter = details.retryAfter;
  }
}

type JsonObject = Record<string, unknown>;

interface RemoteError extends JsonObject {
  readonly code?: unknown;
  readonly error?: unknown;
  readonly detail?: unknown;
  readonly instance?: unknown;
  readonly context?: unknown;
}

function invalidArgument(message: string): never {
  throw new LanceError('INVALID_ARGUMENT', message);
}

function isObject(value: unknown): value is JsonObject {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function stringMap(value: unknown, label: string): Readonly<Record<string, string>> | undefined | null {
  if (value === undefined) return undefined;
  if (value === null) return null;
  if (!isObject(value)) throw new LanceError('CORRUPT_FILE', `${label} must be an object`);
  const output: Record<string, string> = {};
  for (const [key, entry] of Object.entries(value)) {
    if (typeof entry !== 'string') {
      throw new LanceError('CORRUPT_FILE', `${label} must contain only string values`);
    }
    output[key] = entry;
  }
  return output;
}

function fieldMetadataMap(
  value: unknown,
  label: string,
): Readonly<Record<string, Readonly<Record<string, string>>>> | undefined {
  if (value === undefined) return undefined;
  if (!isObject(value)) throw new LanceError('CORRUPT_FILE', `${label} must be an object`);
  const output: Record<string, Readonly<Record<string, string>>> = {};
  for (const [path, metadata] of Object.entries(value)) {
    const parsed = stringMap(metadata, `${label}.${path}`);
    if (parsed === undefined || parsed === null) {
      throw new LanceError('CORRUPT_FILE', `${label}.${path} must be an object`);
    }
    output[path] = parsed;
  }
  return output;
}

function requiredString(value: unknown, label: string): string {
  if (typeof value !== 'string') throw new LanceError('CORRUPT_FILE', `${label} must be a string`);
  return value;
}

function transactionStatusForRequest(value: string, label: string): LanceRestTransactionStatus {
  const normalized = value.toLowerCase();
  if (!['queued', 'running', 'succeeded', 'failed', 'canceled'].includes(normalized)) {
    invalidArgument(`${label} is not a supported transaction status`);
  }
  return value as LanceRestTransactionStatus;
}

function parseTransactionStatus(value: unknown, label: string): LanceRestTransactionStatus {
  const status = requiredString(value, label);
  const normalized = status.toLowerCase();
  if (!['queued', 'running', 'succeeded', 'failed', 'canceled'].includes(normalized)) {
    throw new LanceError('CORRUPT_FILE', `${label} is not a supported transaction status`);
  }
  return normalized as LanceRestTransactionStatus;
}

function restAlterTransactionAction(action: LanceRestAlterTransactionAction): JsonObject {
  const setStatusAction = action.setStatusAction;
  const setPropertyAction = action.setPropertyAction;
  const unsetPropertyAction = action.unsetPropertyAction;
  const actionCount = [setStatusAction, setPropertyAction, unsetPropertyAction]
    .filter((value) => value !== undefined && value !== null).length;
  if (actionCount !== 1) invalidArgument('An alter transaction action must select exactly one operation');
  if (setStatusAction !== undefined) {
    return {
      setStatusAction: {
        status: transactionStatusForRequest(setStatusAction.status, 'Transaction status'),
      },
    };
  }
  if (setPropertyAction !== undefined) {
    return {
      setPropertyAction: {
        key: setPropertyAction.key,
        value: setPropertyAction.value,
        ...(setPropertyAction.mode === undefined ? {} : { mode: setPropertyAction.mode }),
      },
    };
  }
  if (unsetPropertyAction !== undefined) {
    return {
      unsetPropertyAction: {
        key: unsetPropertyAction.key,
        ...(unsetPropertyAction.mode === undefined ? {} : { mode: unsetPropertyAction.mode }),
      },
    };
  }
  invalidArgument('An alter transaction action must select exactly one operation');
}

function parseTableVersion(value: unknown, label: string): LanceRestTableVersion {
  if (!isObject(value)) throw new LanceError('CORRUPT_FILE', `${label} must be an object`);
  const version = requiredBigIntCount(value.version, `${label}.version`);
  const manifestPath = requiredString(value.manifest_path, `${label}.manifest_path`);
  const manifestSize = optionalBigIntCount(value.manifest_size, `${label}.manifest_size`);
  const eTag = optionalString(value.e_tag, `${label}.e_tag`);
  const timestampMillis = optionalInt64(value.timestamp_millis, `${label}.timestamp_millis`);
  const metadata = stringMap(value.metadata, `${label}.metadata`);
  return {
    version,
    manifestPath,
    ...(manifestSize === undefined ? {} : { manifestSize }),
    ...(eTag === undefined ? {} : { eTag }),
    ...(timestampMillis === undefined ? {} : { timestampMillis }),
    ...(metadata === undefined ? {} : { metadata }),
  };
}

function batchCommitOperationType(
  operation: LanceRestBatchCommitOperation,
): 'declare_table' | 'create_table_version' | 'delete_table_versions' | 'deregister_table' {
  if (operation.declareTable !== undefined) return 'declare_table';
  if (operation.createTableVersion !== undefined) return 'create_table_version';
  if (operation.deleteTableVersions !== undefined) return 'delete_table_versions';
  if (operation.deregisterTable !== undefined) return 'deregister_table';
  return invalidArgument('A batch commit operation must select exactly one operation');
}

function parseBatchCommitDeclareTableResponse(
  value: JsonObject,
  label: string,
): LanceRestBatchCommitDeclareTableResponse {
  const transactionId = optionalString(value.transaction_id, `${label}.transaction_id`);
  const location = optionalString(value.location, `${label}.location`);
  const storageOptions = stringMap(value.storage_options, `${label}.storage_options`);
  if (storageOptions === null) {
    throw new LanceError('CORRUPT_FILE', `${label}.storage_options must be an object`);
  }
  const properties = stringMap(value.properties, `${label}.properties`);
  const managedVersioning = optionalBoolean(value.managed_versioning, `${label}.managed_versioning`);
  return {
    ...(transactionId === undefined ? {} : { transactionId }),
    ...(location === undefined ? {} : { location }),
    ...(storageOptions === undefined ? {} : { storageOptions }),
    ...(properties === undefined ? {} : { properties }),
    ...(managedVersioning === undefined ? {} : { managedVersioning }),
  };
}

function parseBatchCommitDeregisterTableResponse(
  value: JsonObject,
  label: string,
): LanceRestDropTableResponse {
  const transactionId = optionalString(value.transaction_id, `${label}.transaction_id`);
  const id = value.id === undefined ? undefined : stringList(value.id, `${label}.id`);
  const location = optionalString(value.location, `${label}.location`);
  const properties = stringMap(value.properties, `${label}.properties`);
  return {
    ...(transactionId === undefined ? {} : { transactionId }),
    ...(id === undefined ? {} : { id }),
    ...(location === undefined ? {} : { location }),
    ...(properties === undefined ? {} : { properties }),
  };
}

function parseBatchCommitResult(
  value: unknown,
  expectedOperation: LanceRestBatchCommitOperation,
  index: number,
): LanceRestBatchCommitResult {
  const label = `BatchCommitTables results[${index}]`;
  if (!isObject(value)) throw new LanceError('CORRUPT_FILE', `${label} must be an object`);
  const expectedType = batchCommitOperationType(expectedOperation);
  const resultTypes = ['declare_table', 'create_table_version', 'delete_table_versions', 'deregister_table'] as const;
  const resultType = resultTypes.filter((key) => value[key] !== undefined && value[key] !== null);
  if (resultType.length !== 1 || resultType[0] !== expectedType) {
    throw new LanceError('CORRUPT_FILE', `${label} does not match its batch operation`);
  }
  const result = value[expectedType];
  if (!isObject(result)) throw new LanceError('CORRUPT_FILE', `${label}.${expectedType} must be an object`);
  if (expectedType === 'declare_table') {
    return { declareTable: parseBatchCommitDeclareTableResponse(result, `${label}.declare_table`) };
  }
  if (expectedType === 'create_table_version') {
    const version = parseTableVersion(result.version, `${label}.create_table_version.version`);
    const transactionId = optionalString(result.transaction_id, `${label}.create_table_version.transaction_id`);
    return {
      createTableVersion: { version, ...(transactionId === undefined ? {} : { transactionId }) },
    };
  }
  if (expectedType === 'delete_table_versions') {
    const deletedCount = optionalBigIntCount(result.deleted_count, `${label}.delete_table_versions.deleted_count`);
    const transactionId = optionalString(result.transaction_id, `${label}.delete_table_versions.transaction_id`);
    return {
      deleteTableVersions: {
        ...(deletedCount === undefined ? {} : { deletedCount }),
        ...(transactionId === undefined ? {} : { transactionId }),
      },
    };
  }
  return { deregisterTable: parseBatchCommitDeregisterTableResponse(result, `${label}.deregister_table`) };
}

function parseTableTagContents(value: unknown, tag: string): LanceRestTableTagContents {
  const label = `ListTableTags tags.${tag}`;
  if (!isObject(value)) throw new LanceError('CORRUPT_FILE', `${label} must be an object`);
  const version = requiredBigIntCount(value.version, `${label}.version`);
  const manifestSize = requiredBigIntCount(value.manifestSize, `${label}.manifestSize`);
  const branch = optionalString(value.branch, `${label}.branch`);
  return { version, manifestSize, ...(branch === undefined ? {} : { branch }) };
}

function parseTableTags(value: unknown): Readonly<Record<string, LanceRestTableTagContents>> {
  if (!isObject(value)) throw new LanceError('CORRUPT_FILE', 'ListTableTags tags must be an object');
  const output: Record<string, LanceRestTableTagContents> = {};
  for (const [tag, contents] of Object.entries(value)) {
    output[tag] = parseTableTagContents(contents, tag);
  }
  return output;
}

function parseBranchContents(value: unknown, branch: string): LanceRestBranchContents {
  const label = `ListTableBranches branches.${branch}`;
  if (!isObject(value)) throw new LanceError('CORRUPT_FILE', `${label} must be an object`);
  const parentBranch = optionalString(value.parentBranch, `${label}.parentBranch`);
  const parentVersion = requiredBigIntCount(value.parentVersion, `${label}.parentVersion`);
  const createAt = optionalInt64(value.createAt, `${label}.createAt`);
  if (createAt === undefined) throw new LanceError('CORRUPT_FILE', `${label}.createAt is missing`);
  const manifestSize = requiredBigIntCount(value.manifestSize, `${label}.manifestSize`);
  const metadata = stringMap(value.metadata, `${label}.metadata`);
  return {
    ...(parentBranch === undefined ? {} : { parentBranch }),
    parentVersion,
    createAt,
    manifestSize,
    ...(metadata === undefined ? {} : { metadata }),
  };
}

function parseBranches(value: unknown): Readonly<Record<string, LanceRestBranchContents>> {
  if (!isObject(value)) throw new LanceError('CORRUPT_FILE', 'ListTableBranches branches must be an object');
  const output: Record<string, LanceRestBranchContents> = {};
  for (const [branch, contents] of Object.entries(value)) {
    output[branch] = parseBranchContents(contents, branch);
  }
  return output;
}

function parseIndexContent(value: unknown, index: number): LanceRestIndexContent {
  const label = `ListTableIndices indexes[${index}]`;
  if (!isObject(value)) throw new LanceError('CORRUPT_FILE', `${label} must be an object`);
  const indexName = requiredString(value.index_name, `${label}.index_name`);
  const indexUuid = requiredString(value.index_uuid, `${label}.index_uuid`);
  const columns = stringList(value.columns, `${label}.columns`);
  const status = requiredString(value.status, `${label}.status`);
  const indexType = optionalString(value.index_type, `${label}.index_type`);
  const typeUrl = optionalString(value.type_url, `${label}.type_url`);
  const numIndexedRows = optionalBigIntCount(value.num_indexed_rows, `${label}.num_indexed_rows`);
  const numUnindexedRows = optionalBigIntCount(value.num_unindexed_rows, `${label}.num_unindexed_rows`);
  const sizeBytes = optionalBigIntCount(value.size_bytes, `${label}.size_bytes`);
  const numSegments = optionalBigIntCount(value.num_segments, `${label}.num_segments`);
  const createdAt = optionalString(value.created_at, `${label}.created_at`);
  const indexVersion = optionalBigIntCount(value.index_version, `${label}.index_version`);
  const indexDetails = optionalString(value.index_details, `${label}.index_details`);
  return {
    indexName,
    indexUuid,
    columns,
    status,
    ...(indexType === undefined ? {} : { indexType }),
    ...(typeUrl === undefined ? {} : { typeUrl }),
    ...(numIndexedRows === undefined ? {} : { numIndexedRows }),
    ...(numUnindexedRows === undefined ? {} : { numUnindexedRows }),
    ...(sizeBytes === undefined ? {} : { sizeBytes }),
    ...(numSegments === undefined ? {} : { numSegments }),
    ...(createdAt === undefined ? {} : { createdAt }),
    ...(indexVersion === undefined ? {} : { indexVersion }),
    ...(indexDetails === undefined ? {} : { indexDetails }),
  };
}

function stringList(value: unknown, label: string): readonly string[] {
  if (!Array.isArray(value) || !value.every((entry) => typeof entry === 'string')) {
    throw new LanceError('CORRUPT_FILE', `${label} must be an array of strings`);
  }
  return value;
}

function optionalString(value: unknown, label: string): string | undefined {
  if (value === undefined || value === null || value === '') return undefined;
  if (typeof value !== 'string') throw new LanceError('CORRUPT_FILE', `${label} must be a string`);
  return value;
}

function optionalBoolean(value: unknown, label: string): boolean | undefined {
  if (value === undefined || value === null) return undefined;
  if (typeof value !== 'boolean') throw new LanceError('CORRUPT_FILE', `${label} must be a boolean`);
  return value;
}

function optionalCount(value: unknown, label: string): number | undefined {
  if (value === undefined || value === null) return undefined;
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < 0) {
    throw new LanceError('CORRUPT_FILE', `${label} must be a non-negative safe integer`);
  }
  return value;
}

function optionalBigIntCount(value: unknown, label: string): bigint | undefined {
  if (value === undefined || value === null) return undefined;
  let count: bigint;
  if (typeof value === 'bigint') {
    count = value;
  } else if (typeof value === 'number' && Number.isSafeInteger(value)) {
    count = BigInt(value);
  } else if (typeof value === 'string' && /^(0|[1-9][0-9]*)$/u.test(value)) {
    count = BigInt(value);
  } else {
    throw new LanceError('CORRUPT_FILE', `${label} must be a non-negative int64`);
  }
  if (count < 0n || count > 0x7fff_ffff_ffff_ffffn) {
    throw new LanceError('CORRUPT_FILE', `${label} is outside the non-negative int64 range`);
  }
  return count;
}

function optionalInt64(value: unknown, label: string): bigint | undefined {
  if (value === undefined || value === null) return undefined;
  let integer: bigint;
  if (typeof value === 'bigint') {
    integer = value;
  } else if (typeof value === 'number' && Number.isSafeInteger(value)) {
    integer = BigInt(value);
  } else if (typeof value === 'string' && /^-?(0|[1-9][0-9]*)$/u.test(value)) {
    integer = BigInt(value);
  } else {
    throw new LanceError('CORRUPT_FILE', `${label} must be an int64`);
  }
  if (integer < -0x8000_0000_0000_0000n || integer > 0x7fff_ffff_ffff_ffffn) {
    throw new LanceError('CORRUPT_FILE', `${label} is outside the int64 range`);
  }
  return integer;
}

function requiredBigIntCount(value: unknown, label: string): bigint {
  const count = optionalBigIntCount(value, label);
  if (count === undefined) throw new LanceError('CORRUPT_FILE', `${label} is missing`);
  return count;
}

function validateRestVersion(version: bigint, label: string): bigint {
  if (version < 0n || version > 0x7fff_ffff_ffff_ffffn) {
    invalidArgument(`${label} must be in the non-negative int64 range`);
  }
  return version;
}

function serializeRestJson(value: unknown): string {
  const ancestors = new Set<object>();
  const serialize = (entry: unknown, inArray = false): string | undefined => {
    if (entry === null) return 'null';
    if (typeof entry === 'bigint') return entry.toString();
    if (typeof entry === 'string' || typeof entry === 'number' || typeof entry === 'boolean') {
      return JSON.stringify(entry) ?? 'null';
    }
    if (ArrayBuffer.isView(entry)) {
      const values = entry instanceof DataView
        ? new Uint8Array(entry.buffer, entry.byteOffset, entry.byteLength)
        : entry as unknown as ArrayLike<unknown>;
      return serialize(Array.from(values), inArray);
    }
    if (Array.isArray(entry)) {
      if (ancestors.has(entry)) invalidArgument('REST request body must not contain circular values');
      ancestors.add(entry);
      const items = entry.map((item) => serialize(item, true) ?? 'null');
      ancestors.delete(entry);
      return `[${items.join(',')}]`;
    }
    if (typeof entry === 'object') {
      if (ancestors.has(entry)) invalidArgument('REST request body must not contain circular values');
      ancestors.add(entry);
      const properties: string[] = [];
      for (const [key, item] of Object.entries(entry)) {
        const serialized = serialize(item);
        if (serialized !== undefined) properties.push(`${JSON.stringify(key)}:${serialized}`);
      }
      ancestors.delete(entry);
      return `{${properties.join(',')}}`;
    }
    return inArray ? 'null' : undefined;
  };
  const result = serialize(value);
  if (result === undefined) invalidArgument('REST request body must be JSON serializable');
  return result;
}

function preserveJsonInt64Fields(text: string, fields: readonly string[]): string {
  const names = new Set(fields);
  const output: string[] = [];
  let sourcePosition = 0;
  let cursor = 0;
  while (cursor < text.length) {
    if (text.charCodeAt(cursor) !== 34) {
      cursor += 1;
      continue;
    }
    const keyStart = cursor;
    cursor += 1;
    while (cursor < text.length) {
      if (text.charCodeAt(cursor) === 92) {
        cursor += 2;
        continue;
      }
      if (text.charCodeAt(cursor) === 34) break;
      cursor += 1;
    }
    if (cursor >= text.length) break;
    const keyEnd = cursor + 1;
    let colon = keyEnd;
    while (colon < text.length && /\s/u.test(text[colon]!)) colon += 1;
    if (text[colon] !== ':') {
      cursor = keyEnd;
      continue;
    }
    const key = JSON.parse(text.slice(keyStart, keyEnd)) as unknown;
    if (typeof key !== 'string' || !names.has(key)) {
      cursor = keyEnd;
      continue;
    }
    let valueStart = colon + 1;
    while (valueStart < text.length && /\s/u.test(text[valueStart]!)) valueStart += 1;
    let valueEnd = valueStart;
    if (text[valueEnd] === '-') valueEnd += 1;
    const digitsStart = valueEnd;
    while (valueEnd < text.length && text.charCodeAt(valueEnd) >= 48 && text.charCodeAt(valueEnd) <= 57) {
      valueEnd += 1;
    }
    const boundary = text[valueEnd];
    if (valueEnd === digitsStart ||
        (boundary !== undefined && !/[\s,}\]]/u.test(boundary))) {
      cursor = keyEnd;
      continue;
    }
    const integer = text.slice(valueStart, valueEnd);
    if (!/^-?(0|[1-9][0-9]*)$/u.test(integer)) {
      cursor = keyEnd;
      continue;
    }
    output.push(text.slice(sourcePosition, valueStart), `"${integer}"`);
    sourcePosition = valueEnd;
    cursor = valueEnd;
  }
  output.push(text.slice(sourcePosition));
  return output.join('');
}

function versionAsJsonNumber(version: bigint): number {
  if (version < 0n) invalidArgument('Table version must not be negative');
  if (version > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Table version cannot be represented exactly in a REST JSON integer');
  }
  return Number(version);
}

function responseVersion(value: unknown): bigint | undefined {
  if (value === undefined || value === null) return undefined;
  if (typeof value === 'number' && Number.isSafeInteger(value) && value >= 0) return BigInt(value);
  if (typeof value === 'string' && /^(0|[1-9][0-9]*)$/u.test(value)) return BigInt(value);
  throw new LanceError('CORRUPT_FILE', 'REST catalog returned an invalid table version');
}

function namespaceErrorCode(value: unknown): number | undefined {
  return typeof value === 'number' && Number.isInteger(value) && value >= 0 ? value : undefined;
}

function errorCodeFromRemote(code: number | undefined, status: number): LanceErrorCode {
  switch (code) {
    case 0: return 'UNSUPPORTED_FEATURE';
    case 1:
    case 4:
    case 6:
    case 8:
    case 10:
    case 11:
    case 12:
    case 22:
      return 'NOT_FOUND';
    case 2:
    case 3:
    case 5:
    case 7:
    case 9:
    case 14:
    case 23:
      return 'CONFLICT';
    case 13:
    case 19:
    case 20:
      return 'INVALID_ARGUMENT';
    case 17:
    case 21:
      return 'IO_FAILURE';
    case 18:
      return 'INTERNAL_ERROR';
    case 15:
    case 16:
      return 'IO_FAILURE';
    default:
      if (status === 400) return 'INVALID_ARGUMENT';
      if (status === 404) return 'NOT_FOUND';
      if (status === 409) return 'CONFLICT';
      if (status === 406) return 'UNSUPPORTED_FEATURE';
      if (status === 429 || status === 502 || status === 503 || status === 504) return 'IO_FAILURE';
      if (status >= 500) return 'INTERNAL_ERROR';
      return 'IO_FAILURE';
  }
}

function responseContext(value: unknown): Readonly<Record<string, string>> | undefined {
  const context = stringMap(value, 'REST error context');
  return context === null ? undefined : context;
}

function tableStats(value: unknown): LanceDirectoryCatalogTableBasicStats | undefined {
  if (value === undefined || value === null) return undefined;
  if (!isObject(value)) throw new LanceError('CORRUPT_FILE', 'REST table stats must be an object');
  const deleted = value.num_deleted_rows;
  const fragments = value.num_fragments;
  if (
    typeof deleted !== 'number' || !Number.isSafeInteger(deleted) || deleted < 0 ||
    typeof fragments !== 'number' || !Number.isSafeInteger(fragments) || fragments < 0
  ) {
    throw new LanceError('CORRUPT_FILE', 'REST table stats contain invalid counts');
  }
  return { numDeletedRows: deleted, numFragments: fragments };
}

function parseGetTableStats(value: JsonObject): LanceRestGetTableStatsResponse {
  const count = (item: unknown, label: string): number => {
    if (typeof item !== 'number' || !Number.isSafeInteger(item) || item < 0) {
      throw new LanceError('CORRUPT_FILE', `GetTableStats ${label} must be a non-negative safe integer`);
    }
    return item;
  };
  const fragments = value.fragment_stats;
  if (!isObject(fragments) || !isObject(fragments.lengths)) {
    throw new LanceError('CORRUPT_FILE', 'GetTableStats fragment_stats is invalid');
  }
  const lengths = fragments.lengths;
  return {
    totalBytes: count(value.total_bytes, 'total_bytes'),
    numRows: count(value.num_rows, 'num_rows'),
    numIndices: count(value.num_indices, 'num_indices'),
    fragmentStats: {
      numFragments: count(fragments.num_fragments, 'num_fragments'),
      numSmallFragments: count(fragments.num_small_fragments, 'num_small_fragments'),
      lengths: {
        min: count(lengths.min, 'lengths.min'), max: count(lengths.max, 'lengths.max'),
        mean: count(lengths.mean, 'lengths.mean'), p25: count(lengths.p25, 'lengths.p25'),
        p50: count(lengths.p50, 'lengths.p50'), p75: count(lengths.p75, 'lengths.p75'),
        p99: count(lengths.p99, 'lengths.p99'),
      },
    },
  };
}

function validateJsonSchema(value: unknown): LanceJsonArrowSchema | undefined {
  if (value === undefined || value === null) return undefined;
  if (!isObject(value) || !Array.isArray(value.fields)) {
    throw new LanceError('CORRUPT_FILE', 'REST table schema is not a JSON Arrow schema');
  }
  return value as unknown as LanceJsonArrowSchema;
}

function restFtsQuery(query: LanceRestFtsQuery): JsonObject {
  if ('match' in query) {
    const match = query.match;
    return { match: {
      terms: match.terms,
      ...(match.boost === undefined ? {} : { boost: match.boost }),
      ...(match.column === undefined ? {} : { column: match.column }),
      ...(match.fuzziness === undefined ? {} : { fuzziness: match.fuzziness }),
      ...(match.maxExpansions === undefined ? {} : { max_expansions: match.maxExpansions }),
      ...(match.operator === undefined ? {} : { operator: match.operator }),
      ...(match.prefixLength === undefined ? {} : { prefix_length: match.prefixLength }),
    } };
  }
  if ('phrase' in query) {
    const phrase = query.phrase;
    return { phrase: {
      terms: phrase.terms,
      ...(phrase.column === undefined ? {} : { column: phrase.column }),
      ...(phrase.slop === undefined ? {} : { slop: phrase.slop }),
    } };
  }
  if ('boost' in query) {
    const boost = query.boost;
    return { boost: {
      positive: restFtsQuery(boost.positive),
      negative: restFtsQuery(boost.negative),
      ...(boost.negativeBoost === undefined ? {} : { negative_boost: boost.negativeBoost }),
    } };
  }
  if ('multiMatch' in query) {
    return {
      multi_match: {
        match_queries: query.multiMatch.matchQueries.map((match) => restFtsQuery({ match })),
      },
    };
  }
  return { boolean: {
    must: query.boolean.must.map(restFtsQuery),
    should: query.boolean.should.map(restFtsQuery),
    must_not: query.boolean.mustNot.map(restFtsQuery),
  } };
}

function restQueryTableBody(request: Omit<LanceRestQueryTableRequest, 'id'>): JsonObject {
  if (!Number.isSafeInteger(request.k) || request.k < 0) {
    invalidArgument('QueryTable k must be a non-negative safe integer');
  }
  if (
    request.columns !== undefined && request.columns !== null &&
    request.columns.columnNames !== undefined && request.columns.columnAliases !== undefined
  ) {
    invalidArgument('QueryTable columns must use either columnNames or columnAliases');
  }

  let vector: unknown;
  if (request.vector === null) {
    vector = { single_vector: [] };
  } else if ('singleVector' in request.vector) {
    if (request.vector.multiVector !== undefined) invalidArgument('QueryTable vector accepts one vector form');
    vector = { single_vector: request.vector.singleVector };
  } else {
    if (request.vector.singleVector !== undefined) invalidArgument('QueryTable vector accepts one vector form');
    vector = { multi_vector: request.vector.multiVector };
  }

  const columns = request.columns === undefined || request.columns === null
    ? request.columns
    : {
      ...(request.columns.columnNames === undefined ? {} : { column_names: request.columns.columnNames }),
      ...(request.columns.columnAliases === undefined ? {} : { column_aliases: request.columns.columnAliases }),
    };
  let fullTextQuery: unknown;
  if (request.fullTextQuery === null) {
    fullTextQuery = null;
  } else if (request.fullTextQuery !== undefined && 'stringQuery' in request.fullTextQuery) {
    fullTextQuery = {
      string_query: {
        query: request.fullTextQuery.stringQuery.query,
        ...(request.fullTextQuery.stringQuery.columns === undefined
          ? {} : { columns: request.fullTextQuery.stringQuery.columns }),
      },
    };
  } else if (request.fullTextQuery !== undefined) {
    fullTextQuery = {
      structured_query: { query: restFtsQuery(request.fullTextQuery.structuredQuery.query) },
    };
  }

  return {
    vector,
    k: request.k,
    ...(request.branch === undefined ? {} : { branch: request.branch }),
    ...(request.bypassVectorIndex === undefined ? {} : { bypass_vector_index: request.bypassVectorIndex }),
    ...(columns === undefined ? {} : { columns }),
    ...(request.distanceType === undefined ? {} : { distance_type: request.distanceType }),
    ...(request.ef === undefined ? {} : { ef: request.ef }),
    ...(request.fastSearch === undefined ? {} : { fast_search: request.fastSearch }),
    ...(request.filter === undefined ? {} : { filter: request.filter }),
    ...(fullTextQuery === undefined ? {} : { full_text_query: fullTextQuery }),
    ...(request.lowerBound === undefined ? {} : { lower_bound: request.lowerBound }),
    ...(request.maximumNprobes === undefined ? {} : { maximum_nprobes: request.maximumNprobes }),
    ...(request.minimumNprobes === undefined ? {} : { minimum_nprobes: request.minimumNprobes }),
    ...(request.nprobes === undefined ? {} : { nprobes: request.nprobes }),
    ...(request.offset === undefined ? {} : { offset: request.offset }),
    ...(request.prefilter === undefined ? {} : { prefilter: request.prefilter }),
    ...(request.refineFactor === undefined ? {} : { refine_factor: request.refineFactor }),
    ...(request.upperBound === undefined ? {} : { upper_bound: request.upperBound }),
    ...(request.vectorColumn === undefined ? {} : { vector_column: request.vectorColumn }),
    ...(request.version === undefined ? {} : { version: versionAsJsonNumber(request.version) }),
    ...(request.withRowId === undefined ? {} : { with_row_id: request.withRowId }),
  };
}

function restAddVirtualColumn(value: LanceRestAddVirtualColumn | null): JsonObject | null {
  if (value === null) return null;
  return {
    input_columns: value.inputColumns,
    outputs: value.outputs.map((output) => ({
      column: output.column,
      struct_field: output.structField,
      data_type: output.dataType,
      nullable: output.nullable,
      ...(output.metadata === undefined ? {} : { metadata: output.metadata }),
    })),
    image: value.image,
    udf: value.udf,
    udf_name: value.udfName,
    udf_version: value.udfVersion,
    ...(value.udfBackend === undefined ? {} : { udf_backend: value.udfBackend }),
    ...(value.autoBackfill === undefined ? {} : { auto_backfill: value.autoBackfill }),
    ...(value.manifest === undefined ? {} : { manifest: value.manifest }),
    ...(value.manifestChecksum === undefined ? {} : { manifest_checksum: value.manifestChecksum }),
    ...(value.fieldMetadata === undefined ? {} : { field_metadata: value.fieldMetadata }),
  };
}

function restAlterVirtualColumn(value: LanceRestAlterVirtualColumn | null): JsonObject | null {
  if (value === null) return null;
  return {
    ...(value.inputColumns === undefined ? {} : { input_columns: value.inputColumns }),
    ...(value.image === undefined ? {} : { image: value.image }),
    ...(value.udf === undefined ? {} : { udf: value.udf }),
    ...(value.udfName === undefined ? {} : { udf_name: value.udfName }),
    ...(value.udfVersion === undefined ? {} : { udf_version: value.udfVersion }),
    ...(value.udfBackend === undefined ? {} : { udf_backend: value.udfBackend }),
    ...(value.autoBackfill === undefined ? {} : { auto_backfill: value.autoBackfill }),
    ...(value.manifest === undefined ? {} : { manifest: value.manifest }),
    ...(value.manifestChecksum === undefined ? {} : { manifest_checksum: value.manifestChecksum }),
    ...(value.fieldMetadata === undefined ? {} : { field_metadata: value.fieldMetadata }),
  };
}

function restNewColumnTransform(value: LanceRestNewColumnTransform): JsonObject {
  return {
    name: value.name,
    ...(value.expression === undefined ? {} : { expression: value.expression }),
    ...(value.computed === undefined ? {} : { computed: value.computed }),
    ...(value.virtualColumn === undefined
      ? {}
      : { virtual_column: restAddVirtualColumn(value.virtualColumn) }),
  };
}

function restColumnAlteration(value: LanceRestColumnAlteration): JsonObject {
  return {
    path: value.path,
    ...(value.dataType === undefined ? {} : { data_type: value.dataType }),
    ...(value.rename === undefined ? {} : { rename: value.rename }),
    ...(value.nullable === undefined ? {} : { nullable: value.nullable }),
    ...(value.virtualColumn === undefined
      ? {}
      : { virtual_column: restAlterVirtualColumn(value.virtualColumn) }),
  };
}

function restMaterializedViewUdtfEntry(value: LanceRestMaterializedViewUdtfEntry): JsonObject {
  return {
    kind: value.kind,
    udtf: value.udtf,
    udtf_sha: value.udtfSha,
    udtf_name: value.udtfName,
    udtf_version: value.udtfVersion,
    ...(value.inputColumns === undefined ? {} : { input_columns: value.inputColumns }),
    ...(value.partitionBy === undefined ? {} : { partition_by: value.partitionBy }),
    ...(value.partitionByIndexedColumn === undefined
      ? {}
      : { partition_by_indexed_column: value.partitionByIndexedColumn }),
    ...(value.numCpus === undefined ? {} : { num_cpus: value.numCpus }),
    ...(value.numGpus === undefined ? {} : { num_gpus: value.numGpus }),
    ...(value.memory === undefined ? {} : { memory: value.memory }),
    ...(value.errorHandling === undefined ? {} : { error_handling: value.errorHandling }),
    ...(value.batch === undefined ? {} : { batch: value.batch }),
    ...(value.manifest === undefined ? {} : { manifest: value.manifest }),
    ...(value.manifestChecksum === undefined ? {} : { manifest_checksum: value.manifestChecksum }),
  };
}

function pathIdentifier(id: readonly string[] | undefined, delimiter: string, allowRoot: boolean): string {
  if (id === undefined && !allowRoot) invalidArgument('A table identifier must contain a table name');
  if (id !== undefined && !Array.isArray(id)) invalidArgument('Catalog identifiers must be arrays');
  const parts = id ?? [];
  if (parts.length === 0) {
    if (allowRoot) return delimiter;
    invalidArgument('A table identifier must contain a table name');
  }
  for (const part of parts) {
    if (
      typeof part !== 'string' || part.length === 0 || part === '.' || part === '..' ||
      part.includes(delimiter) || part.includes('/') || part.includes('\\') || part.includes('\0')
    ) {
      invalidArgument('Catalog identifier segments must be non-empty path-safe names');
    }
  }
  return parts.join(delimiter);
}

function normalizeBaseUrl(value: string): string {
  let parsed: URL;
  try {
    parsed = new URL(value);
  } catch (error) {
    throw new LanceError('INVALID_ARGUMENT', 'REST catalog base URL must be an absolute URL', { cause: error });
  }
  if ((parsed.protocol !== 'http:' && parsed.protocol !== 'https:') || parsed.search || parsed.hash) {
    invalidArgument('REST catalog base URL must use HTTP or HTTPS without a query or fragment');
  }
  return parsed.href.replace(/\/+$/u, '');
}

function addQuery(url: URL, key: string, value: string | number | boolean | undefined): void {
  if (value !== undefined) url.searchParams.set(key, String(value));
}

function addQueryValues(url: URL, key: string, values: readonly string[]): void {
  for (const value of values) url.searchParams.append(key, value);
}

/** Connects the typed namespace and table metadata operations to a Lance REST Catalog. */
export class LanceRestCatalog implements LanceTableVersionNamespace {
  private readonly baseUrl: string;
  private readonly delimiter: string;
  readonly #headers: Headers;
  private readonly fetchImpl: typeof fetch;
  private readonly signal: AbortSignal | undefined;
  private readonly timeoutMs: number | undefined;

  constructor(baseUrl: string, options: LanceRestCatalogOptions = {}) {
    this.baseUrl = normalizeBaseUrl(baseUrl);
    this.delimiter = options.delimiter ?? '$';
    if (
      this.delimiter.length === 0 || this.delimiter.includes('/') ||
      this.delimiter.includes('\\') || this.delimiter.includes('\0')
    ) {
      invalidArgument('REST catalog delimiter must be a non-empty path-safe string');
    }
    const fetchImpl = options.fetch ?? globalThis.fetch;
    if (typeof fetchImpl !== 'function') {
      throw new LanceError('UNSUPPORTED_FEATURE', 'This runtime does not provide fetch; pass a fetch implementation');
    }
    this.fetchImpl = fetchImpl;
    this.signal = options.signal;
    if (options.timeoutMs !== undefined && (!Number.isSafeInteger(options.timeoutMs) || options.timeoutMs < 1 || options.timeoutMs > 2_147_483_647)) {
      invalidArgument('REST catalog timeoutMs must be a positive integer within the timer range');
    }
    this.timeoutMs = options.timeoutMs;
    this.#headers = new Headers(options.headers);
    this.#headers.set('accept', 'application/json');
    if (options.apiKey !== undefined) this.#headers.set('x-api-key', options.apiKey);
    if (options.authToken !== undefined) this.#headers.set('authorization', `Bearer ${options.authToken}`);
    for (const [key, value] of Object.entries(options.context ?? {})) {
      if (key.startsWith('header.')) this.#headers.set(key.slice('header.'.length), value);
      else if (options.legacyContextHeaders === true) this.#headers.set(`x-lance-ctx-${key}`, value);
    }
  }

  private url(path: string, hasIdentifier = true): URL {
    const url = new URL(`v1/${path}`, this.baseUrl + '/');
    if (hasIdentifier && this.delimiter !== '$') url.searchParams.set('delimiter', this.delimiter);
    return url;
  }

  private async request(
    method: 'GET' | 'POST',
    url: URL,
    body?: unknown,
    options: RestRequestOptions = {},
  ): Promise<Response> {
    const headers = new Headers(this.#headers);
    for (const [key, value] of new Headers(options.headers)) headers.set(key, value);
    headers.set('accept', options.accept ?? 'application/json');
    const timeout = this.timeoutMs === undefined ? undefined : AbortSignal.timeout(this.timeoutMs);
    const signal = timeout === undefined ? this.signal : this.signal === undefined
      ? timeout : AbortSignal.any([this.signal, timeout]);
    const init: RequestInit = {
      method,
      headers,
      redirect: 'error',
      ...(signal === undefined ? {} : { signal }),
    };
    if (body !== undefined) {
      headers.set('content-type', options.contentType ?? 'application/json');
      init.body = options.bodyFormat === 'raw' ? body as BodyInit : serializeRestJson(body);
    }
    let response: Response;
    try {
      response = await this.fetchImpl(url, init);
    } catch (error) {
      throw new LanceRestError('IO_FAILURE', 'REST catalog request failed before receiving a response', 0, { cause: error });
    }
    if (!response.ok) {
      const error = await this.remoteError(response);
      if (!(options.allowNotFound === true && response.status === 404 &&
        error.namespaceCode !== undefined && [1, 4, 11, 22].includes(error.namespaceCode))) throw error;
    }
    return response;
  }

  private async remoteError(response: Response): Promise<LanceRestError> {
    const text = await response.text();
    let payload: RemoteError = {};
    if (text.length > 0) {
      try {
        const parsed: unknown = JSON.parse(text);
        if (isObject(parsed)) payload = parsed;
      } catch {
        payload = {};
      }
    }
    const namespaceCode = namespaceErrorCode(payload.code);
    const error = typeof payload.error === 'string' ? payload.error : undefined;
    const detail = typeof payload.detail === 'string' ? payload.detail : undefined;
    const context = responseContext(payload.context);
    const message = [error, detail].filter((part) => part !== undefined && part.length > 0).join(': ') ||
      `REST catalog request failed with HTTP ${response.status}${response.statusText ? ` ${response.statusText}` : ''}`;
    return new LanceRestError(
      errorCodeFromRemote(namespaceCode, response.status),
      message,
      response.status,
      {
        ...(namespaceCode === undefined ? {} : { namespaceCode }),
        ...(context === undefined ? {} : { context }),
        ...(typeof payload.instance === 'string' ? { instance: payload.instance } : {}),
        ...(response.headers.get('retry-after') === null ? {} : { retryAfter: response.headers.get('retry-after')! }),
      },
    );
  }

  private async readObject(
    response: Response,
    operation: string,
    int64Fields: readonly string[] = [],
  ): Promise<JsonObject> {
    const text = await response.text();
    if (text.length === 0) return {};
    let value: unknown;
    try {
      value = JSON.parse(preserveJsonInt64Fields(text, int64Fields)) as unknown;
    } catch (error) {
      throw new LanceRestError('CORRUPT_FILE', `${operation} returned invalid JSON`, response.status, { cause: error });
    }
    if (!isObject(value)) {
      throw new LanceRestError('CORRUPT_FILE', `${operation} returned a non-object JSON response`, response.status);
    }
    return value;
  }

  private namespaceUrl(id: readonly string[] | undefined, action: string, allowRoot: boolean): URL {
    const identifier = pathIdentifier(id, this.delimiter, allowRoot);
    return this.url(`namespace/${encodeURIComponent(identifier)}/${action}`);
  }

  private tableUrl(id: readonly string[] | undefined, action: string): URL {
    const identifier = pathIdentifier(id, this.delimiter, false);
    return this.url(`table/${encodeURIComponent(identifier)}/${action}`);
  }

  private materializedViewUrl(id: readonly string[] | undefined, action: string): URL {
    const identifier = pathIdentifier(id, this.delimiter, false);
    return this.url(`materialized_view/${encodeURIComponent(identifier)}/${action}`);
  }

  private transactionUrl(id: readonly string[] | undefined, action: string): URL {
    const identifier = pathIdentifier(id, this.delimiter, false);
    return this.url(`transaction/${encodeURIComponent(identifier)}/${action}`);
  }

  async createNamespace(
    request: LanceDirectoryCatalogCreateNamespaceRequest,
  ): Promise<LanceDirectoryCatalogCreateNamespaceResponse> {
    const response = await this.request('POST', this.namespaceUrl(request.id, 'create', false), {
      ...(request.mode === undefined ? {} : { mode: request.mode }),
      ...(request.properties === undefined ? {} : { properties: request.properties }),
    });
    const value = await this.readObject(response, 'CreateNamespace');
    const properties = stringMap(value.properties, 'CreateNamespace properties');
    return properties === undefined ? {} : { properties };
  }

  async listNamespaces(
    request: LanceDirectoryCatalogListNamespacesRequest = {},
  ): Promise<LanceDirectoryCatalogListNamespacesResponse> {
    const url = this.namespaceUrl(request.id, 'list', true);
    addQuery(url, 'page_token', request.pageToken);
    addQuery(url, 'limit', request.limit);
    const response = await this.request('GET', url);
    const value = await this.readObject(response, 'ListNamespaces');
    const pageToken = optionalString(value.page_token, 'ListNamespaces page_token');
    return {
      namespaces: stringList(value.namespaces, 'ListNamespaces namespaces'),
      ...(pageToken === undefined ? {} : { pageToken }),
    };
  }

  async describeNamespace(
    request: LanceDirectoryCatalogDescribeNamespaceRequest,
  ): Promise<LanceDirectoryCatalogDescribeNamespaceResponse> {
    const response = await this.request('POST', this.namespaceUrl(request.id, 'describe', true), {});
    const value = await this.readObject(response, 'DescribeNamespace');
    const properties = stringMap(value.properties, 'DescribeNamespace properties');
    return { properties: properties ?? null };
  }

  async namespaceExists(
    request: LanceDirectoryCatalogNamespaceExistsRequest,
  ): Promise<LanceDirectoryCatalogNamespaceExistsResponse> {
    const response = await this.request(
      'POST',
      this.namespaceUrl(request.id, 'exists', true),
      {},
      { allowNotFound: true },
    );
    return { exists: response.status !== 404 };
  }

  async dropNamespace(
    request: LanceDirectoryCatalogDropNamespaceRequest,
  ): Promise<LanceDirectoryCatalogDropNamespaceResponse> {
    await this.request('POST', this.namespaceUrl(request.id, 'drop', false), {
      ...(request.mode === undefined ? {} : { mode: request.mode }),
      ...(request.behavior === undefined ? {} : { behavior: request.behavior }),
    });
    return {};
  }

  async listTables(
    request: LanceDirectoryCatalogListTablesRequest = {},
  ): Promise<LanceDirectoryCatalogListTablesResponse> {
    const url = this.namespaceUrl(request.id, 'table/list', true);
    addQuery(url, 'page_token', request.pageToken);
    addQuery(url, 'limit', request.limit);
    addQuery(url, 'include_declared', request.includeDeclared);
    const response = await this.request('GET', url);
    const value = await this.readObject(response, 'ListTables');
    const pageToken = optionalString(value.page_token, 'ListTables page_token');
    return {
      tables: stringList(value.tables, 'ListTables tables'),
      ...(pageToken === undefined ? {} : { pageToken }),
    };
  }

  async listAllTables(
    request: LanceRestListAllTablesRequest = {},
  ): Promise<LanceRestListAllTablesResponse> {
    const url = this.url('table/', false);
    addQuery(url, 'page_token', request.pageToken);
    addQuery(url, 'limit', request.limit);
    addQuery(url, 'include_declared', request.includeDeclared);
    addQuery(url, 'delimiter', request.delimiter ?? this.delimiter);
    const response = await this.request('GET', url);
    const value = await this.readObject(response, 'ListAllTables');
    const pageToken = optionalString(value.page_token, 'ListAllTables page_token');
    return {
      tables: stringList(value.tables, 'ListAllTables tables'),
      ...(pageToken === undefined ? {} : { pageToken }),
    };
  }

  async createTable(request: LanceRestCreateTableRequest): Promise<LanceRestCreateTableResponse> {
    if (request.location !== undefined) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'REST CreateTable does not support a location; declare the table first');
    }
    const url = this.tableUrl(request.id, 'create');
    addQuery(url, 'mode', request.mode);
    if (request.properties !== undefined) addQuery(url, 'properties', JSON.stringify(request.properties));
    if (request.storageOptions !== undefined) addQuery(url, 'storage_options', JSON.stringify(request.storageOptions));
    const response = await this.request('POST', url, tableToIPC(request.data, 'stream'), {
      bodyFormat: 'raw',
      contentType: 'application/vnd.apache.arrow.stream',
    });
    const value = await this.readObject(response, 'CreateTable');
    const location = optionalString(value.location, 'CreateTable location');
    const version = responseVersion(value.version);
    const properties = stringMap(value.properties, 'CreateTable properties');
    const storageOptions = stringMap(value.storage_options, 'CreateTable storage_options');
    const transactionId = optionalString(value.transaction_id, 'CreateTable transaction_id');
    return {
      ...(location === undefined ? {} : { location }),
      ...(version === undefined ? {} : { version }),
      ...(properties === undefined ? {} : { properties }),
      ...(storageOptions === undefined || storageOptions === null ? {} : { storageOptions }),
      ...(transactionId === undefined ? {} : { transactionId }),
    };
  }

  async insertIntoTable(
    request: LanceRestInsertIntoTableRequest,
  ): Promise<LanceRestInsertIntoTableResponse> {
    const url = this.tableUrl(request.id, 'insert');
    addQuery(url, 'mode', request.mode);
    addQuery(url, 'branch', request.branch);
    const response = await this.request('POST', url, tableToIPC(request.data, 'stream'), {
      bodyFormat: 'raw',
      contentType: 'application/vnd.apache.arrow.stream',
    });
    const value = await this.readObject(response, 'InsertIntoTable');
    const numInsertedRows = optionalCount(value.num_inserted_rows, 'InsertIntoTable num_inserted_rows');
    const version = responseVersion(value.version);
    return {
      ...(numInsertedRows === undefined ? {} : { numInsertedRows }),
      ...(version === undefined ? {} : { version }),
    };
  }

  async mergeInsertIntoTable(
    request: LanceRestMergeInsertIntoTableRequest,
  ): Promise<LanceRestMergeInsertIntoTableResponse> {
    const on = typeof request.on === 'string' ? [request.on] : request.on;
    if (!Array.isArray(on) || on.length === 0 || on.some((column) => typeof column !== 'string' || column.length === 0)) {
      invalidArgument('MergeInsertIntoTable requires at least one non-empty match column');
    }
    const url = this.tableUrl(request.id, 'merge_insert');
    addQueryValues(url, 'on', on);
    addQuery(url, 'branch', request.branch);
    addQuery(url, 'when_matched_update_all', request.whenMatchedUpdateAll);
    addQuery(url, 'when_matched_update_all_filt', request.whenMatchedUpdateAllFilt);
    addQuery(url, 'when_not_matched_insert_all', request.whenNotMatchedInsertAll);
    addQuery(url, 'when_not_matched_by_source_delete', request.whenNotMatchedBySourceDelete);
    addQuery(url, 'when_not_matched_by_source_delete_filt', request.whenNotMatchedBySourceDeleteFilt);
    addQuery(url, 'timeout', request.timeout);
    addQuery(url, 'use_index', request.useIndex);
    const response = await this.request('POST', url, tableToIPC(request.data, 'stream'), {
      bodyFormat: 'raw',
      contentType: 'application/vnd.apache.arrow.stream',
    });
    const value = await this.readObject(response, 'MergeInsertIntoTable', [
      'num_updated_rows',
      'num_inserted_rows',
      'num_deleted_rows',
      'version',
    ]);
    const numUpdatedRows = optionalBigIntCount(value.num_updated_rows, 'MergeInsertIntoTable num_updated_rows');
    const numInsertedRows = optionalBigIntCount(value.num_inserted_rows, 'MergeInsertIntoTable num_inserted_rows');
    const numDeletedRows = optionalBigIntCount(value.num_deleted_rows, 'MergeInsertIntoTable num_deleted_rows');
    const version = responseVersion(value.version);
    return {
      ...(numUpdatedRows === undefined ? {} : { numUpdatedRows }),
      ...(numInsertedRows === undefined ? {} : { numInsertedRows }),
      ...(numDeletedRows === undefined ? {} : { numDeletedRows }),
      ...(version === undefined ? {} : { version }),
    };
  }

  async deleteFromTable(
    request: LanceRestDeleteFromTableRequest,
  ): Promise<LanceRestDeleteFromTableResponse> {
    if (request.predicate.length === 0) invalidArgument('DeleteFromTable requires a predicate');
    const url = this.tableUrl(request.id, 'delete');
    const response = await this.request('POST', url, {
      id: request.id,
      ...(request.branch === undefined ? {} : { branch: request.branch }),
      predicate: request.predicate,
    });
    const value = await this.readObject(response, 'DeleteFromTable', ['version']);
    const version = responseVersion(value.version);
    const transactionId = optionalString(value.transaction_id, 'DeleteFromTable transaction_id');
    return {
      ...(version === undefined ? {} : { version }),
      ...(transactionId === undefined ? {} : { transactionId }),
    };
  }

  async updateTable(request: LanceRestUpdateTableRequest): Promise<LanceRestUpdateTableResponse> {
    if (request.updates.length === 0) invalidArgument('UpdateTable requires at least one column update');
    for (const [index, update] of request.updates.entries()) {
      if (update.length !== 2 || update[0].length === 0 || update[1].length === 0) {
        invalidArgument(`UpdateTable update ${index} requires a column path and expression`);
      }
    }
    const url = this.tableUrl(request.id, 'update');
    const response = await this.request('POST', url, {
      id: request.id,
      ...(request.branch === undefined ? {} : { branch: request.branch }),
      ...(request.predicate === undefined ? {} : { predicate: request.predicate }),
      updates: request.updates,
      ...(request.properties === undefined ? {} : { properties: request.properties }),
    });
    const value = await this.readObject(response, 'UpdateTable', ['updated_rows', 'version']);
    const updatedRows = optionalBigIntCount(value.updated_rows, 'UpdateTable updated_rows');
    const version = responseVersion(value.version);
    if (updatedRows === undefined || version === undefined) {
      throw new LanceError('CORRUPT_FILE', 'UpdateTable response is missing its row count or version');
    }
    const transactionId = optionalString(value.transaction_id, 'UpdateTable transaction_id');
    const properties = stringMap(value.properties, 'UpdateTable properties');
    return {
      updatedRows,
      version,
      ...(transactionId === undefined ? {} : { transactionId }),
      ...(properties === undefined ? {} : { properties }),
    };
  }

  async listTableVersions(
    request: LanceRestListTableVersionsRequest,
  ): Promise<LanceRestListTableVersionsResponse> {
    const url = this.tableUrl(request.id, 'version/list');
    addQuery(url, 'branch', request.branch);
    addQuery(url, 'page_token', request.pageToken);
    addQuery(url, 'limit', request.limit);
    addQuery(url, 'descending', request.descending);
    const response = await this.request('POST', url);
    const value = await this.readObject(response, 'ListTableVersions', [
      'version',
      'manifest_size',
      'timestamp_millis',
    ]);
    if (!Array.isArray(value.versions)) {
      throw new LanceError('CORRUPT_FILE', 'ListTableVersions versions must be an array');
    }
    const versions = value.versions.map((version, index) =>
      parseTableVersion(version, `ListTableVersions versions[${index}]`));
    const pageToken = optionalString(value.page_token, 'ListTableVersions page_token');
    return { versions, ...(pageToken === undefined ? {} : { pageToken }) };
  }

  async createTableVersion(
    request: LanceRestCreateTableVersionRequest,
  ): Promise<LanceRestCreateTableVersionResponse> {
    pathIdentifier(request.id, this.delimiter, false);
    validateRestVersion(request.version, 'CreateTableVersion version');
    if (request.manifestPath.length === 0) invalidArgument('CreateTableVersion requires a manifest path');
    if (request.manifestSize !== undefined) {
      validateRestVersion(request.manifestSize, 'CreateTableVersion manifest size');
    }
    if (request.namingScheme !== undefined && request.namingScheme !== 'V1' && request.namingScheme !== 'V2') {
      invalidArgument('CreateTableVersion naming scheme must be V1 or V2');
    }
    const response = await this.request('POST', this.tableUrl(request.id, 'version/create'), {
      id: request.id,
      version: request.version,
      ...(request.branch === undefined ? {} : { branch: request.branch }),
      manifest_path: request.manifestPath,
      ...(request.manifestSize === undefined ? {} : { manifest_size: request.manifestSize }),
      ...(request.eTag === undefined ? {} : { e_tag: request.eTag }),
      ...(request.metadata === undefined ? {} : { metadata: request.metadata }),
      ...(request.namingScheme === undefined ? {} : { naming_scheme: request.namingScheme }),
    });
    const value = await this.readObject(response, 'CreateTableVersion', [
      'version', 'manifest_size', 'timestamp_millis',
    ]);
    const version = parseTableVersion(value.version, 'CreateTableVersion version');
    const transactionId = optionalString(value.transaction_id, 'CreateTableVersion transaction_id');
    return { version, ...(transactionId === undefined ? {} : { transactionId }) };
  }

  async describeTableVersion(
    request: LanceRestDescribeTableVersionRequest,
  ): Promise<LanceRestDescribeTableVersionResponse> {
    validateRestVersion(request.version, 'DescribeTableVersion version');
    const response = await this.request('POST', this.tableUrl(request.id, 'version/describe'), {
      id: request.id,
      version: request.version,
      ...(request.branch === undefined ? {} : { branch: request.branch }),
    });
    const value = await this.readObject(response, 'DescribeTableVersion', [
      'version', 'manifest_size', 'timestamp_millis',
    ]);
    return { version: parseTableVersion(value.version, 'DescribeTableVersion version') };
  }

  async batchCreateTableVersions(
    request: LanceRestBatchCreateTableVersionsRequest,
  ): Promise<LanceRestBatchCreateTableVersionsResponse> {
    if (!Array.isArray(request.entries) || request.entries.length === 0) {
      invalidArgument('BatchCreateTableVersions requires at least one entry');
    }
    const entries = request.entries.map((entry, index) => {
      pathIdentifier(entry.id, this.delimiter, false);
      validateRestVersion(entry.version, `BatchCreateTableVersions entries[${index}] version`);
      if (entry.manifestPath.length === 0) {
        invalidArgument(`BatchCreateTableVersions entries[${index}] requires a manifest path`);
      }
      if (entry.manifestSize !== undefined) {
        validateRestVersion(entry.manifestSize, `BatchCreateTableVersions entries[${index}] manifest size`);
      }
      if (entry.namingScheme !== undefined && entry.namingScheme !== 'V1' && entry.namingScheme !== 'V2') {
        invalidArgument(`BatchCreateTableVersions entries[${index}] naming scheme must be V1 or V2`);
      }
      return {
        id: entry.id,
        version: entry.version,
        ...(entry.branch === undefined ? {} : { branch: entry.branch }),
        manifest_path: entry.manifestPath,
        ...(entry.manifestSize === undefined ? {} : { manifest_size: entry.manifestSize }),
        ...(entry.eTag === undefined ? {} : { e_tag: entry.eTag }),
        ...(entry.metadata === undefined ? {} : { metadata: entry.metadata }),
        ...(entry.namingScheme === undefined ? {} : { naming_scheme: entry.namingScheme }),
      };
    });
    const url = this.url('table/version/batch-create', false);
    if (this.delimiter !== '$') addQuery(url, 'delimiter', this.delimiter);
    const response = await this.request('POST', url, { entries });
    const value = await this.readObject(response, 'BatchCreateTableVersions', [
      'version', 'manifest_size', 'timestamp_millis',
    ]);
    if (!Array.isArray(value.versions)) {
      throw new LanceError('CORRUPT_FILE', 'BatchCreateTableVersions versions must be an array');
    }
    if (value.versions.length !== request.entries.length) {
      throw new LanceError('CORRUPT_FILE', 'BatchCreateTableVersions must return one version for each entry');
    }
    const versions = value.versions.map((version, index) =>
      parseTableVersion(version, `BatchCreateTableVersions versions[${index}]`));
    const transactionId = optionalString(value.transaction_id, 'BatchCreateTableVersions transaction_id');
    return { versions, ...(transactionId === undefined ? {} : { transactionId }) };
  }

  async batchDeleteTableVersions(
    request: LanceRestBatchDeleteTableVersionsRequest,
  ): Promise<LanceRestBatchDeleteTableVersionsResponse> {
    if (!Array.isArray(request.ranges) || request.ranges.length === 0) {
      invalidArgument('BatchDeleteTableVersions requires at least one version range');
    }
    for (const [index, range] of request.ranges.entries()) {
      if (range.startVersion < 0n || range.startVersion > 0x7fff_ffff_ffff_ffffn) {
        invalidArgument(`BatchDeleteTableVersions ranges[${index}] start version must be a non-negative int64`);
      }
      if (range.endVersion < -1n || range.endVersion > 0x7fff_ffff_ffff_ffffn) {
        invalidArgument(`BatchDeleteTableVersions ranges[${index}] end version must be an int64`);
      }
      if (range.endVersion === -1n ? range.startVersion !== 0n : range.startVersion >= range.endVersion) {
        invalidArgument(`BatchDeleteTableVersions ranges[${index}] must have an increasing range or use 0 to -1 for all versions`);
      }
    }
    const response = await this.request('POST', this.tableUrl(request.id, 'version/delete'), {
      id: request.id,
      ...(request.branch === undefined ? {} : { branch: request.branch }),
      ranges: request.ranges.map((range) => ({
        start_version: range.startVersion,
        end_version: range.endVersion,
      })),
    });
    const value = await this.readObject(response, 'BatchDeleteTableVersions', ['deleted_count']);
    const deletedCount = optionalBigIntCount(value.deleted_count, 'BatchDeleteTableVersions deleted_count');
    const transactionId = optionalString(value.transaction_id, 'BatchDeleteTableVersions transaction_id');
    return {
      ...(deletedCount === undefined ? {} : { deletedCount }),
      ...(transactionId === undefined ? {} : { transactionId }),
    };
  }

  async batchCommitTables(
    request: LanceRestBatchCommitTablesRequest,
  ): Promise<LanceRestBatchCommitTablesResponse> {
    if (!Array.isArray(request.operations) || request.operations.length === 0) {
      invalidArgument('BatchCommitTables requires at least one operation');
    }
    const operations = request.operations.map((operation, index) => {
      const operationFields = [
        operation.declareTable,
        operation.createTableVersion,
        operation.deleteTableVersions,
        operation.deregisterTable,
      ];
      if (operationFields.filter((value) => value !== undefined && value !== null).length !== 1) {
        invalidArgument(`BatchCommitTables operations[${index}] must select exactly one operation`);
      }
      if (operation.declareTable !== undefined) {
        const entry = operation.declareTable;
        pathIdentifier(entry.id, this.delimiter, false);
        return {
          declare_table: {
            id: entry.id,
            ...(entry.location === undefined ? {} : { location: entry.location }),
            ...(entry.vendCredentials === undefined ? {} : { vend_credentials: entry.vendCredentials }),
            ...(entry.properties === undefined ? {} : { properties: entry.properties }),
          },
        };
      }
      if (operation.createTableVersion !== undefined) {
        const entry = operation.createTableVersion;
        pathIdentifier(entry.id, this.delimiter, false);
        validateRestVersion(entry.version, `BatchCommitTables operations[${index}] version`);
        if (entry.manifestPath.length === 0) {
          invalidArgument(`BatchCommitTables operations[${index}] requires a manifest path`);
        }
        if (entry.manifestSize !== undefined) {
          validateRestVersion(entry.manifestSize, `BatchCommitTables operations[${index}] manifest size`);
        }
        if (entry.namingScheme !== undefined && entry.namingScheme !== 'V1' && entry.namingScheme !== 'V2') {
          invalidArgument(`BatchCommitTables operations[${index}] naming scheme must be V1 or V2`);
        }
        return {
          create_table_version: {
            id: entry.id,
            version: entry.version,
            ...(entry.branch === undefined ? {} : { branch: entry.branch }),
            manifest_path: entry.manifestPath,
            ...(entry.manifestSize === undefined ? {} : { manifest_size: entry.manifestSize }),
            ...(entry.eTag === undefined ? {} : { e_tag: entry.eTag }),
            ...(entry.metadata === undefined ? {} : { metadata: entry.metadata }),
            ...(entry.namingScheme === undefined ? {} : { naming_scheme: entry.namingScheme }),
          },
        };
      }
      if (operation.deleteTableVersions !== undefined) {
        const entry = operation.deleteTableVersions;
        pathIdentifier(entry.id, this.delimiter, false);
        if (!Array.isArray(entry.ranges) || entry.ranges.length === 0) {
          invalidArgument(`BatchCommitTables operations[${index}] requires at least one version range`);
        }
        for (const [rangeIndex, range] of entry.ranges.entries()) {
          if (range.startVersion < 0n || range.startVersion > 0x7fff_ffff_ffff_ffffn) {
            invalidArgument(`BatchCommitTables operations[${index}] ranges[${rangeIndex}] start version must be a non-negative int64`);
          }
          if (range.endVersion < -1n || range.endVersion > 0x7fff_ffff_ffff_ffffn) {
            invalidArgument(`BatchCommitTables operations[${index}] ranges[${rangeIndex}] end version must be an int64`);
          }
          if (range.endVersion === -1n ? range.startVersion !== 0n : range.startVersion >= range.endVersion) {
            invalidArgument(`BatchCommitTables operations[${index}] ranges[${rangeIndex}] must have an increasing range or use 0 to -1 for all versions`);
          }
        }
        return {
          delete_table_versions: {
            id: entry.id,
            ...(entry.branch === undefined ? {} : { branch: entry.branch }),
            ranges: entry.ranges.map((range: LanceRestVersionRange) => ({
              start_version: range.startVersion,
              end_version: range.endVersion,
            })),
          },
        };
      }
      if (operation.deregisterTable !== undefined) {
        pathIdentifier(operation.deregisterTable.id, this.delimiter, false);
        return { deregister_table: { id: operation.deregisterTable.id } };
      }
      invalidArgument(`BatchCommitTables operations[${index}] must select exactly one operation`);
    });
    const url = this.url('table/batch-commit', false);
    if (this.delimiter !== '$') addQuery(url, 'delimiter', this.delimiter);
    const response = await this.request('POST', url, { operations });
    const value = await this.readObject(response, 'BatchCommitTables', [
      'version',
      'manifest_size',
      'timestamp_millis',
      'deleted_count',
    ]);
    if (!Array.isArray(value.results)) {
      throw new LanceError('CORRUPT_FILE', 'BatchCommitTables results must be an array');
    }
    if (value.results.length !== request.operations.length) {
      throw new LanceError('CORRUPT_FILE', 'BatchCommitTables must return one result for each operation');
    }
    const results = value.results.map((result, index) =>
      parseBatchCommitResult(result, request.operations[index]!, index));
    const transactionId = optionalString(value.transaction_id, 'BatchCommitTables transaction_id');
    return { results, ...(transactionId === undefined ? {} : { transactionId }) };
  }

  async listTableTags(request: LanceRestListTableTagsRequest): Promise<LanceRestListTableTagsResponse> {
    const url = this.tableUrl(request.id, 'tags/list');
    addQuery(url, 'page_token', request.pageToken);
    addQuery(url, 'limit', request.limit);
    const response = await this.request('POST', url);
    const value = await this.readObject(response, 'ListTableTags', ['version', 'manifest_size']);
    const tags = parseTableTags(value.tags);
    const pageToken = optionalString(value.page_token, 'ListTableTags page_token');
    return { tags, ...(pageToken === undefined ? {} : { pageToken }) };
  }

  async getTableTagVersion(
    request: LanceRestGetTableTagVersionRequest,
  ): Promise<LanceRestGetTableTagVersionResponse> {
    if (request.tag.length === 0) invalidArgument('GetTableTagVersion requires a tag name');
    const url = this.tableUrl(request.id, 'tags/version');
    const response = await this.request('POST', url, { id: request.id, tag: request.tag });
    const value = await this.readObject(response, 'GetTableTagVersion', ['version']);
    const version = requiredBigIntCount(value.version, 'GetTableTagVersion version');
    const branch = optionalString(value.branch, 'GetTableTagVersion branch');
    return { version, ...(branch === undefined ? {} : { branch }) };
  }

  async createTableTag(request: LanceRestCreateTableTagRequest): Promise<LanceRestCreateTableTagResponse> {
    if (request.tag.length === 0) invalidArgument('CreateTableTag requires a tag name');
    validateRestVersion(request.version, 'Tag version');
    const url = this.tableUrl(request.id, 'tags/create');
    const response = await this.request('POST', url, {
      id: request.id,
      tag: request.tag,
      version: request.version,
      ...(request.branch === undefined ? {} : { branch: request.branch }),
    });
    const value = await this.readObject(response, 'CreateTableTag');
    const transactionId = optionalString(value.transaction_id, 'CreateTableTag transaction_id');
    return { ...(transactionId === undefined ? {} : { transactionId }) };
  }

  async deleteTableTag(request: LanceRestDeleteTableTagRequest): Promise<LanceRestDeleteTableTagResponse> {
    if (request.tag.length === 0) invalidArgument('DeleteTableTag requires a tag name');
    const url = this.tableUrl(request.id, 'tags/delete');
    const response = await this.request('POST', url, { id: request.id, tag: request.tag });
    const value = await this.readObject(response, 'DeleteTableTag');
    const transactionId = optionalString(value.transaction_id, 'DeleteTableTag transaction_id');
    return { ...(transactionId === undefined ? {} : { transactionId }) };
  }

  async updateTableTag(request: LanceRestUpdateTableTagRequest): Promise<LanceRestUpdateTableTagResponse> {
    if (request.tag.length === 0) invalidArgument('UpdateTableTag requires a tag name');
    validateRestVersion(request.version, 'Tag version');
    const url = this.tableUrl(request.id, 'tags/update');
    const response = await this.request('POST', url, {
      id: request.id,
      tag: request.tag,
      version: request.version,
      ...(request.branch === undefined ? {} : { branch: request.branch }),
    });
    const value = await this.readObject(response, 'UpdateTableTag');
    const transactionId = optionalString(value.transaction_id, 'UpdateTableTag transaction_id');
    return { ...(transactionId === undefined ? {} : { transactionId }) };
  }

  async createTableBranch(
    request: LanceRestCreateTableBranchRequest,
  ): Promise<LanceRestCreateTableBranchResponse> {
    if (request.name.length === 0 || request.name === 'main') {
      invalidArgument('CreateTableBranch requires a non-reserved branch name');
    }
    if (request.fromBranch !== undefined && request.fromBranch.length === 0) {
      invalidArgument('CreateTableBranch fromBranch must not be empty');
    }
    if (request.fromVersion !== undefined) validateRestVersion(request.fromVersion, 'Branch source version');
    const response = await this.request('POST', this.tableUrl(request.id, 'branches/create'), {
      id: request.id,
      name: request.name,
      ...(request.fromBranch === undefined ? {} : { from_branch: request.fromBranch }),
      ...(request.fromVersion === undefined ? {} : { from_version: request.fromVersion }),
    });
    const value = await this.readObject(response, 'CreateTableBranch');
    const transactionId = optionalString(value.transaction_id, 'CreateTableBranch transaction_id');
    return { ...(transactionId === undefined ? {} : { transactionId }) };
  }

  async listTableBranches(
    request: LanceRestListTableBranchesRequest,
  ): Promise<LanceRestListTableBranchesResponse> {
    const response = await this.request('POST', this.tableUrl(request.id, 'branches/list'), {
      id: request.id,
      ...(request.pageToken === undefined ? {} : { page_token: request.pageToken }),
      ...(request.limit === undefined ? {} : { limit: request.limit }),
    });
    const value = await this.readObject(response, 'ListTableBranches', [
      'parentVersion',
      'createAt',
      'manifestSize',
    ]);
    const branches = parseBranches(value.branches);
    const pageToken = optionalString(value.page_token, 'ListTableBranches page_token');
    return { branches, ...(pageToken === undefined ? {} : { pageToken }) };
  }

  async deleteTableBranch(
    request: LanceRestDeleteTableBranchRequest,
  ): Promise<LanceRestDeleteTableBranchResponse> {
    if (request.name.length === 0 || request.name === 'main') {
      invalidArgument('DeleteTableBranch requires a non-reserved branch name');
    }
    const response = await this.request('POST', this.tableUrl(request.id, 'branches/delete'), {
      id: request.id,
      name: request.name,
    });
    const value = await this.readObject(response, 'DeleteTableBranch');
    const transactionId = optionalString(value.transaction_id, 'DeleteTableBranch transaction_id');
    return { ...(transactionId === undefined ? {} : { transactionId }) };
  }

  async getTableStats(request: LanceRestGetTableStatsRequest): Promise<LanceRestGetTableStatsResponse> {
    const response = await this.request('POST', this.tableUrl(request.id, 'stats'), {
      id: request.id,
      ...(request.branch === undefined ? {} : { branch: request.branch }),
    });
    const value = await this.readObject(response, 'GetTableStats');
    return parseGetTableStats(value);
  }

  async renameTable(request: LanceRestRenameTableRequest): Promise<LanceRestRenameTableResponse> {
    pathIdentifier([request.newTableName], this.delimiter, false);
    if (request.newNamespaceId !== undefined) {
      pathIdentifier(request.newNamespaceId, this.delimiter, true);
    }
    const response = await this.request('POST', this.tableUrl(request.id, 'rename'), {
      id: request.id,
      new_table_name: request.newTableName,
      ...(request.newNamespaceId === undefined ? {} : { new_namespace_id: request.newNamespaceId }),
    });
    const value = await this.readObject(response, 'RenameTable');
    const transactionId = optionalString(value.transaction_id, 'RenameTable transaction_id');
    return { ...(transactionId === undefined ? {} : { transactionId }) };
  }

  async restoreTable(request: LanceRestRestoreTableRequest): Promise<LanceRestRestoreTableResponse> {
    validateRestVersion(request.version, 'Restore version');
    const response = await this.request('POST', this.tableUrl(request.id, 'restore'), {
      id: request.id,
      version: request.version,
      ...(request.branch === undefined ? {} : { branch: request.branch }),
    });
    const value = await this.readObject(response, 'RestoreTable');
    const transactionId = optionalString(value.transaction_id, 'RestoreTable transaction_id');
    return { ...(transactionId === undefined ? {} : { transactionId }) };
  }

  async createTableIndex(
    request: LanceRestCreateTableIndexRequest,
  ): Promise<LanceRestCreateTableIndexResponse> {
    return this.createTableIndexAtRoute(request, 'create_index', 'CreateTableIndex');
  }

  async createTableScalarIndex(
    request: LanceRestCreateTableScalarIndexRequest,
  ): Promise<LanceRestCreateTableScalarIndexResponse> {
    return this.createTableIndexAtRoute(request, 'create_scalar_index', 'CreateTableScalarIndex');
  }

  private async createTableIndexAtRoute(
    request: LanceRestCreateTableIndexRequest,
    route: string,
    operation: string,
  ): Promise<LanceRestCreateTableIndexResponse> {
    if (request.column.length === 0 || request.indexType.length === 0) {
      invalidArgument(`${operation} requires a column and index type`);
    }
    const positiveIntegerOptions: readonly [string, number | undefined][] = [
      ['numPartitions', request.numPartitions],
      ['numSubVectors', request.numSubVectors],
      ['numBits', request.numBits],
      ['sampleRate', request.sampleRate],
      ['maxIterations', request.maxIterations],
      ['targetPartitionSize', request.targetPartitionSize],
      ['m', request.m],
      ['efConstruction', request.efConstruction],
    ];
    for (const [name, value] of positiveIntegerOptions) {
      if (value !== undefined && (!Number.isSafeInteger(value) || value < 1)) {
        invalidArgument(`${operation} ${name} must be a positive safe integer`);
      }
    }
    if (request.maxTokenLength !== undefined &&
        (!Number.isSafeInteger(request.maxTokenLength) || request.maxTokenLength < 0)) {
      invalidArgument(`${operation} maxTokenLength must be a non-negative safe integer`);
    }
    const url = this.tableUrl(request.id, route);
    const response = await this.request('POST', url, {
      id: request.id,
      branch: request.branch,
      column: request.column,
      index_type: request.indexType,
      name: request.name,
      distance_type: request.distanceType,
      num_partitions: request.numPartitions,
      num_sub_vectors: request.numSubVectors,
      num_bits: request.numBits,
      sample_rate: request.sampleRate,
      max_iterations: request.maxIterations,
      target_partition_size: request.targetPartitionSize,
      m: request.m,
      ef_construction: request.efConstruction,
      with_position: request.withPosition,
      base_tokenizer: request.baseTokenizer,
      language: request.language,
      max_token_length: request.maxTokenLength,
      lower_case: request.lowerCase,
      stem: request.stem,
      remove_stop_words: request.removeStopWords,
      ascii_folding: request.asciiFolding,
    });
    const value = await this.readObject(response, operation);
    const transactionId = optionalString(value.transaction_id, `${operation} transaction_id`);
    return { ...(transactionId === undefined ? {} : { transactionId }) };
  }

  async listTableIndices(
    request: LanceRestListTableIndicesRequest,
  ): Promise<LanceRestListTableIndicesResponse> {
    if (request.version !== undefined) validateRestVersion(request.version, 'Table version');
    const url = this.tableUrl(request.id, 'index/list');
    const response = await this.request('POST', url, {
      id: request.id,
      version: request.version,
      branch: request.branch,
      page_token: request.pageToken,
      limit: request.limit,
    });
    const value = await this.readObject(response, 'ListTableIndices', [
      'num_indexed_rows',
      'num_unindexed_rows',
      'size_bytes',
      'num_segments',
      'index_version',
    ]);
    if (!Array.isArray(value.indexes)) {
      throw new LanceError('CORRUPT_FILE', 'ListTableIndices indexes must be an array');
    }
    const indexes = value.indexes.map(parseIndexContent);
    const pageToken = optionalString(value.page_token, 'ListTableIndices page_token');
    return { indexes, ...(pageToken === undefined ? {} : { pageToken }) };
  }

  async describeTableIndexStats(
    request: LanceRestDescribeTableIndexStatsRequest,
  ): Promise<LanceRestDescribeTableIndexStatsResponse> {
    if (request.indexName.length === 0) invalidArgument('DescribeTableIndexStats requires an index name');
    if (request.version !== undefined) validateRestVersion(request.version, 'Table version');
    const url = this.tableUrl(request.id, `index/${encodeURIComponent(request.indexName)}/stats`);
    const response = await this.request('POST', url, {
      id: request.id,
      version: request.version,
      branch: request.branch,
      index_name: request.indexName,
    });
    const value = await this.readObject(response, 'DescribeTableIndexStats', [
      'num_indexed_rows',
      'num_unindexed_rows',
      'num_indices',
    ]);
    const distanceType = optionalString(value.distance_type, 'DescribeTableIndexStats distance_type');
    const indexType = optionalString(value.index_type, 'DescribeTableIndexStats index_type');
    const numIndexedRows = optionalBigIntCount(value.num_indexed_rows, 'DescribeTableIndexStats num_indexed_rows');
    const numUnindexedRows = optionalBigIntCount(value.num_unindexed_rows, 'DescribeTableIndexStats num_unindexed_rows');
    const numIndices = optionalBigIntCount(value.num_indices, 'DescribeTableIndexStats num_indices');
    return {
      ...(distanceType === undefined ? {} : { distanceType }),
      ...(indexType === undefined ? {} : { indexType }),
      ...(numIndexedRows === undefined ? {} : { numIndexedRows }),
      ...(numUnindexedRows === undefined ? {} : { numUnindexedRows }),
      ...(numIndices === undefined ? {} : { numIndices }),
    };
  }

  async dropTableIndex(
    request: LanceRestDropTableIndexRequest,
  ): Promise<LanceRestDropTableIndexResponse> {
    if (request.indexName.length === 0) invalidArgument('DropTableIndex requires an index name');
    const url = this.tableUrl(request.id, `index/${encodeURIComponent(request.indexName)}/drop`);
    addQuery(url, 'branch', request.branch);
    const response = await this.request('POST', url);
    const value = await this.readObject(response, 'DropTableIndex');
    const transactionId = optionalString(value.transaction_id, 'DropTableIndex transaction_id');
    return { ...(transactionId === undefined ? {} : { transactionId }) };
  }

  async alterTableAddColumns(
    request: LanceRestAlterTableAddColumnsRequest,
  ): Promise<LanceRestAlterTableAddColumnsResponse> {
    if (!Array.isArray(request.newColumns) || request.newColumns.length === 0) {
      invalidArgument('AlterTableAddColumns requires at least one new column');
    }
    const newColumns = request.newColumns.map((column, index) => {
      if (typeof column.name !== 'string' || column.name.length === 0) {
        invalidArgument(`AlterTableAddColumns newColumns[${index}] requires a name`);
      }
      const hasExpression = column.expression !== undefined && column.expression !== null && column.expression.length > 0;
      const hasComputed = column.computed !== undefined && column.computed !== null && column.computed.length > 0;
      const hasVirtualColumn = column.virtualColumn !== undefined && column.virtualColumn !== null;
      if (!hasExpression && !hasComputed && !hasVirtualColumn) {
        invalidArgument(`AlterTableAddColumns newColumns[${index}] requires an expression, computed value, or virtual column`);
      }
      if (column.expression !== undefined && column.expression !== null && column.expression.length === 0) {
        invalidArgument(`AlterTableAddColumns newColumns[${index}] expression must not be empty`);
      }
      if (column.computed !== undefined && column.computed !== null && column.computed.length === 0) {
        invalidArgument(`AlterTableAddColumns newColumns[${index}] computed value must not be empty`);
      }
      if (hasVirtualColumn) {
        const virtualColumn = column.virtualColumn!;
        if (
          virtualColumn.inputColumns.length === 0 || virtualColumn.outputs.length === 0 ||
          virtualColumn.image.length === 0 || virtualColumn.udf.length === 0 ||
          virtualColumn.udfName.length === 0 || virtualColumn.udfVersion.length === 0
        ) {
          invalidArgument(`AlterTableAddColumns newColumns[${index}] virtual column requires inputs, outputs, image, UDF, UDF name, and UDF version`);
        }
        for (const [outputIndex, output] of virtualColumn.outputs.entries()) {
          if (output.column.length === 0 || output.structField.length === 0) {
            invalidArgument(`AlterTableAddColumns newColumns[${index}] outputs[${outputIndex}] requires a column and struct field`);
          }
        }
      }
      return restNewColumnTransform(column);
    });
    const response = await this.request('POST', this.tableUrl(request.id, 'add_columns'), {
      id: request.id,
      ...(request.branch === undefined ? {} : { branch: request.branch }),
      new_columns: newColumns,
    });
    const value = await this.readObject(response, 'AlterTableAddColumns', ['version']);
    return { version: requiredBigIntCount(value.version, 'AlterTableAddColumns version') };
  }

  async alterTableAlterColumns(
    request: LanceRestAlterTableAlterColumnsRequest,
  ): Promise<LanceRestAlterTableAlterColumnsResponse> {
    if (!Array.isArray(request.alterations) || request.alterations.length === 0) {
      invalidArgument('AlterTableAlterColumns requires at least one column alteration');
    }
    const alterations = request.alterations.map((alteration, index) => {
      if (typeof alteration.path !== 'string' || alteration.path.length === 0) {
        invalidArgument(`AlterTableAlterColumns alterations[${index}] requires a path`);
      }
      if (
        alteration.dataType === undefined && alteration.rename === undefined &&
        alteration.nullable === undefined && alteration.virtualColumn === undefined
      ) {
        invalidArgument(`AlterTableAlterColumns alterations[${index}] requires at least one change`);
      }
      if (alteration.rename !== undefined && alteration.rename !== null && alteration.rename.length === 0) {
        invalidArgument(`AlterTableAlterColumns alterations[${index}] rename must not be empty`);
      }
      return restColumnAlteration(alteration);
    });
    const response = await this.request('POST', this.tableUrl(request.id, 'alter_columns'), {
      id: request.id,
      ...(request.branch === undefined ? {} : { branch: request.branch }),
      alterations,
    });
    const value = await this.readObject(response, 'AlterTableAlterColumns', ['version']);
    return { version: requiredBigIntCount(value.version, 'AlterTableAlterColumns version') };
  }

  async updateFieldMetadata(
    request: LanceRestUpdateFieldMetadataRequest,
  ): Promise<LanceRestUpdateFieldMetadataResponse> {
    if (!Array.isArray(request.updates) || request.updates.length === 0) {
      invalidArgument('UpdateFieldMetadata requires at least one field update');
    }
    for (const [index, update] of request.updates.entries()) {
      if (typeof update.path !== 'string' || update.path.length === 0) {
        invalidArgument(`UpdateFieldMetadata updates[${index}] requires a path`);
      }
      if (update.metadata === null || typeof update.metadata !== 'object' || Array.isArray(update.metadata)) {
        invalidArgument(`UpdateFieldMetadata updates[${index}] requires a metadata object`);
      }
      for (const [key, value] of Object.entries(update.metadata)) {
        if (typeof value !== 'string' && value !== null) {
          invalidArgument(`UpdateFieldMetadata updates[${index}] metadata.${key} must be a string or null`);
        }
      }
      if (update.replace !== undefined && update.replace !== null && typeof update.replace !== 'boolean') {
        invalidArgument(`UpdateFieldMetadata updates[${index}] replace must be a boolean or null`);
      }
    }
    const response = await this.request('POST', this.tableUrl(request.id, 'update_field_metadata'), {
      id: request.id,
      ...(request.branch === undefined ? {} : { branch: request.branch }),
      updates: request.updates.map((update) => ({
        path: update.path,
        metadata: update.metadata,
        ...(update.replace === undefined ? {} : { replace: update.replace }),
      })),
    });
    const value = await this.readObject(response, 'UpdateFieldMetadata', ['version']);
    const fields = fieldMetadataMap(value.fields, 'UpdateFieldMetadata fields');
    return {
      version: requiredBigIntCount(value.version, 'UpdateFieldMetadata version'),
      ...(fields === undefined ? {} : { fields }),
    };
  }

  async alterTableDropColumns(
    request: LanceRestAlterTableDropColumnsRequest,
  ): Promise<LanceRestAlterTableDropColumnsResponse> {
    if (!Array.isArray(request.columns) || request.columns.length === 0) {
      invalidArgument('AlterTableDropColumns requires at least one column');
    }
    for (const [index, column] of request.columns.entries()) {
      if (typeof column !== 'string' || column.length === 0) {
        invalidArgument(`AlterTableDropColumns columns[${index}] must be a non-empty string`);
      }
    }
    const response = await this.request('POST', this.tableUrl(request.id, 'drop_columns'), {
      id: request.id,
      ...(request.branch === undefined ? {} : { branch: request.branch }),
      columns: request.columns,
    });
    const value = await this.readObject(response, 'AlterTableDropColumns', ['version']);
    const version = requiredBigIntCount(value.version, 'AlterTableDropColumns version');
    const transactionId = optionalString(value.transaction_id, 'AlterTableDropColumns transaction_id');
    return { version, ...(transactionId === undefined ? {} : { transactionId }) };
  }

  async alterTableBackfillColumns(
    request: LanceRestAlterTableBackfillColumnsRequest,
  ): Promise<LanceRestAlterTableBackfillColumnsResponse> {
    if (typeof request.column !== 'string' || request.column.length === 0) {
      invalidArgument('AlterTableBackfillColumns requires a column');
    }
    if (request.readVersion !== undefined && request.readVersion !== null) {
      validateRestVersion(request.readVersion, 'Backfill read version');
    }
    const response = await this.request('POST', this.tableUrl(request.id, 'backfill_column'), {
      id: request.id,
      ...(request.branch === undefined ? {} : { branch: request.branch }),
      column: request.column,
      ...(request.where === undefined ? {} : { where: request.where }),
      ...(request.concurrency === undefined ? {} : { concurrency: request.concurrency }),
      ...(request.intraApplierConcurrency === undefined
        ? {}
        : { intra_applier_concurrency: request.intraApplierConcurrency }),
      ...(request.minCheckpointSize === undefined ? {} : { min_checkpoint_size: request.minCheckpointSize }),
      ...(request.maxCheckpointSize === undefined ? {} : { max_checkpoint_size: request.maxCheckpointSize }),
      ...(request.batchCheckpointFlushIntervalSeconds === undefined
        ? {}
        : { batch_checkpoint_flush_interval_seconds: request.batchCheckpointFlushIntervalSeconds }),
      ...(request.readVersion === undefined ? {} : { read_version: request.readVersion }),
      ...(request.taskSize === undefined ? {} : { task_size: request.taskSize }),
      ...(request.numFrags === undefined ? {} : { num_frags: request.numFrags }),
      ...(request.checkpointSize === undefined ? {} : { checkpoint_size: request.checkpointSize }),
      ...(request.commitGranularity === undefined ? {} : { commit_granularity: request.commitGranularity }),
      ...(request.cluster === undefined ? {} : { cluster: request.cluster }),
      ...(request.manifest === undefined ? {} : { manifest: request.manifest }),
    });
    const value = await this.readObject(response, 'AlterTableBackfillColumns');
    return { jobId: requiredString(value.job_id, 'AlterTableBackfillColumns job_id') };
  }

  async refreshMaterializedView(
    request: LanceRestRefreshMaterializedViewRequest,
  ): Promise<LanceRestRefreshMaterializedViewResponse> {
    if (request.srcVersion !== undefined && request.srcVersion !== null) {
      validateRestVersion(request.srcVersion, 'Materialized view source version');
    }
    const response = await this.request('POST', this.materializedViewUrl(request.id, 'refresh'), {
      id: request.id,
      ...(request.srcVersion === undefined ? {} : { src_version: request.srcVersion }),
      ...(request.maxRowsPerFragment === undefined ? {} : { max_rows_per_fragment: request.maxRowsPerFragment }),
      ...(request.concurrency === undefined ? {} : { concurrency: request.concurrency }),
      ...(request.intraApplierConcurrency === undefined
        ? {}
        : { intra_applier_concurrency: request.intraApplierConcurrency }),
      ...(request.sourceTaskSize === undefined ? {} : { source_task_size: request.sourceTaskSize }),
      ...(request.cluster === undefined ? {} : { cluster: request.cluster }),
      ...(request.outputLimit === undefined ? {} : { output_limit: request.outputLimit }),
      ...(request.manifest === undefined ? {} : { manifest: request.manifest }),
    });
    const value = await this.readObject(response, 'RefreshMaterializedView');
    return { jobId: requiredString(value.job_id, 'RefreshMaterializedView job_id') };
  }

  async createMaterializedView(
    request: LanceRestCreateMaterializedViewRequest,
  ): Promise<LanceRestCreateMaterializedViewResponse> {
    if (
      typeof request.sourceQuery !== 'string' || typeof request.outputSchema !== 'string' ||
      (request.kind !== 'query' && request.kind !== 'udtf' && request.kind !== 'chunker')
    ) {
      invalidArgument('CreateMaterializedView requires a supported kind, source query, and output schema');
    }
    if (request.kind === 'query') {
      if (request.udtfSpec !== undefined && request.udtfSpec !== null) {
        invalidArgument('CreateMaterializedView query kind requires a null UDTF specification');
      }
    } else if (request.udtfSpec === undefined || request.udtfSpec === null || request.udtfSpec.kind !== request.kind) {
      invalidArgument(`CreateMaterializedView ${request.kind} kind requires a matching UDTF specification`);
    }
    const response = await this.request('POST', this.materializedViewUrl(request.id, 'create'), {
      id: request.id,
      kind: request.kind,
      source_query: request.sourceQuery,
      output_schema: request.outputSchema,
      udtf_spec: request.kind === 'query' ? null : restMaterializedViewUdtfEntry(request.udtfSpec),
      ...(request.withNoData === undefined ? {} : { with_no_data: request.withNoData }),
      ...(request.autoRefresh === undefined ? {} : { auto_refresh: request.autoRefresh }),
    });
    const value = await this.readObject(response, 'CreateMaterializedView', ['version']);
    const version = requiredBigIntCount(value.version, 'CreateMaterializedView version');
    if (value.job_id === null) return { version, jobId: null };
    const jobId = optionalString(value.job_id, 'CreateMaterializedView job_id');
    return { version, ...(jobId === undefined ? {} : { jobId }) };
  }

  async updateTableSchemaMetadata(
    request: LanceRestUpdateTableSchemaMetadataRequest,
  ): Promise<LanceRestUpdateTableSchemaMetadataResponse> {
    const url = this.tableUrl(request.id, 'schema_metadata/update');
    addQuery(url, 'branch', request.branch);
    const response = await this.request('POST', url, request.metadata);
    const value = await this.readObject(response, 'UpdateTableSchemaMetadata');
    const metadata = stringMap(value, 'UpdateTableSchemaMetadata');
    return metadata ?? {};
  }

  async explainTableQueryPlan(
    request: LanceRestExplainTableQueryPlanRequest,
  ): Promise<LanceRestExplainTableQueryPlanResponse> {
    const response = await this.request('POST', this.tableUrl(request.id, 'explain_plan'), {
      query: restQueryTableBody(request.query),
      ...(request.verbose === undefined ? {} : { verbose: request.verbose }),
    }, { accept: 'text/plain' });
    return { plan: await response.text() };
  }

  async analyzeTableQueryPlan(
    request: LanceRestAnalyzeTableQueryPlanRequest,
  ): Promise<LanceRestAnalyzeTableQueryPlanResponse> {
    const response = await this.request('POST', this.tableUrl(request.id, 'analyze_plan'), {
      query: restQueryTableBody(request.query),
    }, { accept: 'text/plain' });
    return { analysis: await response.text() };
  }

  async queryTable(request: LanceRestQueryTableRequest): Promise<ArrowTable> {
    const { id, ...query } = request;
    const response = await this.request('POST', this.tableUrl(id, 'query'), restQueryTableBody(query), {
      accept: 'application/vnd.apache.arrow.file',
    });
    try {
      return tableFromIPC(new Uint8Array(await response.arrayBuffer()));
    } catch (error) {
      throw new LanceRestError('CORRUPT_FILE', 'QueryTable returned invalid Arrow IPC data', response.status, { cause: error });
    }
  }

  async countRows(request: LanceRestCountRowsRequest): Promise<bigint> {
    const response = await this.request('POST', this.tableUrl(request.id, 'count_rows'), {
      ...(request.version === undefined ? {} : { version: versionAsJsonNumber(request.version) }),
      ...(request.branch === undefined ? {} : { branch: request.branch }),
      ...(request.predicate === undefined ? {} : { predicate: request.predicate }),
    });
    const count = (await response.text()).trim();
    if (!/^(0|[1-9][0-9]*)$/u.test(count)) {
      throw new LanceRestError('CORRUPT_FILE', 'CountTableRows returned an invalid integer', response.status);
    }
    return BigInt(count);
  }

  async countTableRows(request: LanceRestCountTableRowsRequest): Promise<bigint> {
    return this.countRows(request);
  }

  async tableExists(
    request: LanceDirectoryCatalogTableExistsRequest,
  ): Promise<LanceDirectoryCatalogTableExistsResponse> {
    const response = await this.request(
      'POST',
      this.tableUrl(request.id, 'exists'),
      request.version === undefined ? {} : { version: versionAsJsonNumber(request.version) },
      { allowNotFound: true },
    );
    return { exists: response.status !== 404 };
  }

  async describeTable(
    request: LanceRestDescribeTableRequest,
  ): Promise<LanceRestDescribeTableResponse> {
    const url = this.tableUrl(request.id, 'describe');
    addQuery(url, 'with_table_uri', request.withTableUri);
    addQuery(url, 'load_detailed_metadata', request.loadDetailedMetadata);
    addQuery(url, 'check_declared', request.checkDeclared);
    const response = await this.request('POST', url, {
      ...(request.version === undefined ? {} : { version: versionAsJsonNumber(request.version) }),
      ...(request.vendCredentials === undefined ? {} : { vend_credentials: request.vendCredentials }),
      ...(request.branch === undefined ? {} : { branch: request.branch }),
      ...(request.tag === undefined ? {} : { tag: request.tag }),
    });
    const value = await this.readObject(response, 'DescribeTable');
    const location = optionalString(value.location, 'DescribeTable location');
    if (location === undefined) {
      throw new LanceRestError('CORRUPT_FILE', 'DescribeTable response is missing location', response.status);
    }
    const stats = tableStats(value.stats);
    const metadata = stringMap(value.metadata, 'DescribeTable metadata');
    const properties = stringMap(value.properties, 'DescribeTable properties');
    const namespace = value.namespace === undefined || value.namespace === null
      ? undefined : stringList(value.namespace, 'DescribeTable namespace');
    const tableUri = optionalString(value.table_uri, 'DescribeTable table_uri');
    const table = optionalString(value.table, 'DescribeTable table');
    const version = responseVersion(value.version);
    const schema = validateJsonSchema(value.schema);
    const managedVersioning = optionalBoolean(value.managed_versioning, 'DescribeTable managed_versioning');
    const isOnlyDeclared = optionalBoolean(value.is_only_declared, 'DescribeTable is_only_declared');
    const storageOptions = stringMap(value.storage_options, 'DescribeTable storage_options');
    return {
      location,
      ...(tableUri === undefined ? {} : { tableUri }),
      ...(table === undefined ? {} : { table }),
      ...(namespace === undefined ? {} : { namespace }),
      ...(version === undefined ? {} : { version }),
      ...(schema === undefined ? {} : { schema }),
      ...(stats === undefined ? {} : { stats }),
      ...(metadata === undefined || metadata === null ? {} : { metadata }),
      ...(properties === undefined ? {} : { properties }),
      ...(managedVersioning === undefined ? {} : { managedVersioning }),
      ...(isOnlyDeclared === undefined ? {} : { isOnlyDeclared }),
      ...(storageOptions === undefined || storageOptions === null ? {} : { storageOptions }),
    };
  }

  async declareTable(
    request: LanceRestDeclareTableRequest,
  ): Promise<LanceRestDeclareTableResponse> {
    const response = await this.request('POST', this.tableUrl(request.id, 'declare'), {
      ...(request.location === undefined ? {} : { location: request.location }),
      ...(request.vendCredentials === undefined ? {} : { vend_credentials: request.vendCredentials }),
      ...(request.properties === undefined ? {} : { properties: request.properties }),
    });
    const value = await this.readObject(response, 'DeclareTable');
    const location = optionalString(value.location, 'DeclareTable location') ?? request.location;
    const storageOptions = stringMap(value.storage_options, 'DeclareTable storage_options');
    const properties = stringMap(value.properties, 'DeclareTable properties');
    const transactionId = optionalString(value.transaction_id, 'DeclareTable transaction_id');
    const managedVersioning = optionalBoolean(value.managed_versioning, 'DeclareTable managed_versioning');
    return {
      ...(location === undefined ? {} : { location }),
      ...(storageOptions === undefined || storageOptions === null ? {} : { storageOptions }),
      ...(properties === undefined ? {} : { properties }),
      ...(transactionId === undefined ? {} : { transactionId }),
      ...(managedVersioning === undefined ? {} : { managedVersioning }),
    };
  }

  async dropTable(request: LanceRestDropTableRequest): Promise<LanceRestDropTableResponse> {
    const response = await this.request('POST', this.tableUrl(request.id, 'drop'));
    const value = await this.readObject(response, 'DropTable');
    const transactionId = optionalString(value.transaction_id, 'DropTable transaction_id');
    const id = value.id === undefined ? undefined : stringList(value.id, 'DropTable id');
    const location = optionalString(value.location, 'DropTable location');
    const properties = stringMap(value.properties, 'DropTable properties');
    return {
      ...(transactionId === undefined ? {} : { transactionId }),
      ...(id === undefined ? {} : { id }),
      ...(location === undefined ? {} : { location }),
      ...(properties === undefined ? {} : { properties }),
    };
  }

  async describeTransaction(
    request: LanceRestDescribeTransactionRequest,
  ): Promise<LanceRestDescribeTransactionResponse> {
    const response = await this.request('POST', this.transactionUrl(request.id, 'describe'), {
      id: request.id,
    });
    const value = await this.readObject(response, 'DescribeTransaction');
    const status = parseTransactionStatus(value.status, 'DescribeTransaction status');
    const properties = stringMap(value.properties, 'DescribeTransaction properties');
    if (properties === null) throw new LanceError('CORRUPT_FILE', 'DescribeTransaction properties must be an object');
    return { status, ...(properties === undefined ? {} : { properties }) };
  }

  async alterTransaction(
    request: LanceRestAlterTransactionRequest,
  ): Promise<LanceRestAlterTransactionResponse> {
    if (!Array.isArray(request.actions) || request.actions.length === 0) {
      invalidArgument('AlterTransaction requires at least one action');
    }
    const response = await this.request('POST', this.transactionUrl(request.id, 'alter'), {
      id: request.id,
      actions: request.actions.map(restAlterTransactionAction),
    });
    const value = await this.readObject(response, 'AlterTransaction');
    const status = parseTransactionStatus(value.status, 'AlterTransaction status');
    const properties = stringMap(value.properties, 'AlterTransaction properties');
    if (properties === null) throw new LanceError('CORRUPT_FILE', 'AlterTransaction properties must be an object');
    return { status, ...(properties === undefined ? {} : { properties }) };
  }

  async deregisterTable(
    request: LanceDirectoryCatalogDeregisterTableRequest,
  ): Promise<LanceDirectoryCatalogDeregisterTableResponse> {
    await this.request('POST', this.tableUrl(request.id, 'deregister'), {});
    return {};
  }

  async registerTable(
    request: LanceDirectoryCatalogRegisterTableRequest,
  ): Promise<LanceDirectoryCatalogRegisterTableResponse> {
    const response = await this.request('POST', this.tableUrl(request.id, 'register'), {
      location: request.location,
      ...(request.mode === undefined ? {} : { mode: request.mode }),
      ...(request.properties === undefined ? {} : { properties: request.properties }),
    });
    const value = await this.readObject(response, 'RegisterTable');
    const location = optionalString(value.location, 'RegisterTable location');
    const properties = stringMap(value.properties, 'RegisterTable properties');
    return {
      ...(location === undefined ? {} : { location }),
      ...(properties === undefined ? {} : { properties }),
    };
  }
}
