export { LanceError, getLanceErrorCode, corruptFile, invalidArgument } from './errors.js';
export type { LanceErrorCode } from './errors.js';
export * from './file-api.js';
export type {
  LanceStorage,
  LanceStorageChunkWriter,
  LanceStorageStreamProducer,
  LanceWritableStorage,
} from './io/storage.js';
export { ObjectStoreLanceStorage } from './io/object-store-storage.js';
export type {
  ObjectStoreLanceList,
  ObjectStoreLanceLocation,
  ObjectStoreLanceReadRange,
  ObjectStoreLanceSize,
  ObjectStoreLanceStorageOptions,
} from './io/object-store-storage.js';

export {
  countManifestRows,
  parseLanceManifest,
} from './table/manifest.js';
export type {
  LanceManifest,
  LanceManifestBasePath,
  LanceManifestDataFile,
  LanceManifestDataFormat,
  LanceManifestDeletionFile,
  LanceManifestFragment,
  LanceManifestRowLineageSequence,
  LanceManifestFragmentTree,
  LanceFragmentTreeAction,
  LanceFragmentTreeChild,
  LanceFragmentTreeMutation,
  LanceFragmentTreeRoot,
} from './table/manifest.js';
export {
  DEFAULT_MAX_MANIFEST_BYTES,
  LANCE_MANIFEST_FOOTER_SIZE,
  parseLanceManifestFileFooter,
  readLanceManifestFile,
} from './table/manifest-file.js';
export type {
  LanceManifestFileFooter,
  ReadLanceManifestOptions,
} from './table/manifest-file.js';
export {
  findLatestLanceManifest,
  formatLanceManifestPath,
  parseLanceManifestPath,
} from './table/version-path.js';
export type { LanceManifestPath } from './table/version-path.js';
export { LanceNamespaceExternalManifestStore } from './table/external-manifest-store.js';
export type {
  LanceExternalManifestCreateRequest,
  LanceExternalManifestNamingScheme,
  LanceExternalManifestStore,
  LanceExternalManifestTagVersion,
  LanceExternalManifestVersion,
} from './table/external-manifest-store.js';
export { LanceDataset, type LanceScanValue } from './table/dataset.js';
export { lanceEmbeddingTable, type LanceEmbeddingMatrix } from './table/embeddings.js';
export { LanceQueryEngine } from './table/query-engine.js';
export type { LanceQueryEngineOptions, LanceQueryOptions } from './table/query-engine.js';
export { DEFAULT_MAX_DELETION_FILE_BYTES } from './table/dataset.js';
export type { LanceHybridQuery, LanceHybridSearchOptions } from './table/hybrid-search.js';
export type { LanceVectorMetric, LanceVectorQuery, LanceVectorSearchOptions } from './table/vector-index-search.js';
export type {
  LanceFtsBooleanQuery,
  LanceFtsBoostQuery,
  LanceFtsMatchQuery,
  LanceFtsPhraseQuery,
  LanceFtsQuery,
  LanceFtsSearchOptions,
  LanceFtsSearchPage,
  LanceFtsSearchPageOptions,
} from './table/fts-index-search.js';
export { tokenizeLanceBaseText } from './table/fts-tokenizer.js';
export type {
  LanceFtsBaseTokenizer,
  LanceFtsLanguage,
  LanceFtsToken,
  LanceFtsTokenizerOptions,
} from './table/fts-tokenizer.js';
export { listLanceTags, readLanceTag } from './table/references.js';
export type { LanceTag, LanceTagMetadata } from './table/references.js';
export { createLanceTag, deleteLanceTag, updateLanceTag } from './table/tag-writer.js';
export type { CreateLanceTagOptions, UpdateLanceTagOptions } from './table/tag-writer.js';
export {
  completeLanceBranch,
  createLanceBranch,
  deleteLanceBranch,
  reserveLanceBranch,
} from './table/branch-writer.js';
export type {
  CreateLanceBranchOptions,
  DeleteLanceBranchOptions,
  LanceBranchReservation,
} from './table/branch-writer.js';
export {
  listLanceBranches,
  readLanceBranch,
  readLanceBranchMetadata,
} from './table/references.js';
export type { LanceBranch, LanceBranchMetadata } from './table/references.js';
export { LanceDirectoryCatalogV1 } from './catalog/directory-catalog-v1.js';
export type {
  LanceDirectoryCatalogDeclareTableRequest,
  LanceDirectoryCatalogDeclareTableResponse,
  LanceDirectoryCatalogDeregisterTableRequest,
  LanceDirectoryCatalogDeregisterTableResponse,
  LanceDirectoryCatalogDropTableRequest,
  LanceDirectoryCatalogDropTableResponse,
  LanceDirectoryCatalogDescribeTableRequest,
  LanceDirectoryCatalogDescribeTableResponse,
  LanceDirectoryCatalogListTablesRequest,
  LanceDirectoryCatalogListTablesResponse,
  LanceDirectoryCatalogRegisterTableRequest,
  LanceDirectoryCatalogRegisterTableResponse,
  LanceDirectoryCatalogTableExistsRequest,
  LanceDirectoryCatalogTableExistsResponse,
  LanceDirectoryCatalogTableBasicStats,
} from './catalog/directory-catalog-v1.js';
export type {
  LanceJsonArrowDataType,
  LanceJsonArrowField,
  LanceJsonArrowSchema,
} from './catalog/namespace-schema.js';
export { LanceDirectoryCatalogV2 } from './catalog/directory-catalog-v2.js';
export type {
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
  LanceDirectoryCatalogV2Options,
} from './catalog/directory-catalog-v2.js';
export { LanceRestCatalog, LanceRestError } from './catalog/rest-catalog.js';
export type {
  LanceRestAnalyzeTableQueryPlanRequest,
  LanceRestAnalyzeTableQueryPlanResponse,
  LanceRestAddVirtualColumn,
  LanceRestAddVirtualColumnOutput,
  LanceRestAlterTableAddColumnsRequest,
  LanceRestAlterTableAddColumnsResponse,
  LanceRestAlterTableAlterColumnsRequest,
  LanceRestAlterTableAlterColumnsResponse,
  LanceRestAlterTableBackfillColumnsRequest,
  LanceRestAlterTableBackfillColumnsResponse,
  LanceRestAlterTableDropColumnsRequest,
  LanceRestAlterTableDropColumnsResponse,
  LanceRestAlterVirtualColumn,
  LanceRestColumnAlteration,
  LanceRestBranchContents,
  LanceRestCountRowsRequest,
  LanceRestCountTableRowsRequest,
  LanceRestCatalogOptions,
  LanceRestCreateMaterializedViewRequest,
  LanceRestCreateMaterializedViewRequestBase,
  LanceRestCreateMaterializedViewResponse,
  LanceRestCreateTableRequest,
  LanceRestCreateTableResponse,
  LanceRestDescribeTableRequest,
  LanceRestDescribeTableResponse,
  LanceRestDeclareTableRequest,
  LanceRestDeclareTableResponse,
  LanceRestDropTableRequest,
  LanceRestDropTableResponse,
  LanceRestTransactionStatus,
  LanceRestSetPropertyMode,
  LanceRestUnsetPropertyMode,
  LanceRestAlterTransactionSetStatus,
  LanceRestAlterTransactionSetProperty,
  LanceRestAlterTransactionUnsetProperty,
  LanceRestAlterTransactionAction,
  LanceRestAlterTransactionRequest,
  LanceRestAlterTransactionResponse,
  LanceRestDescribeTransactionRequest,
  LanceRestDescribeTransactionResponse,
  LanceRestCreateTableIndexRequest,
  LanceRestCreateTableIndexResponse,
  LanceRestCreateTableScalarIndexRequest,
  LanceRestCreateTableScalarIndexResponse,
  LanceRestDescribeTableIndexStatsRequest,
  LanceRestDescribeTableIndexStatsResponse,
  LanceRestDeleteFromTableRequest,
  LanceRestDeleteFromTableResponse,
  LanceRestDeleteTableBranchRequest,
  LanceRestDeleteTableBranchResponse,
  LanceRestDeleteTableTagRequest,
  LanceRestDeleteTableTagResponse,
  LanceRestBatchCreateTableVersionsRequest,
  LanceRestBatchCreateTableVersionsResponse,
  LanceRestBatchCommitDeclareTableRequest,
  LanceRestBatchCommitDeregisterTableRequest,
  LanceRestBatchCommitOperation,
  LanceRestBatchCommitTablesRequest,
  LanceRestBatchCommitDeclareTableResponse,
  LanceRestBatchCommitResult,
  LanceRestBatchCommitTablesResponse,
  LanceRestBatchDeleteTableVersionsRequest,
  LanceRestBatchDeleteTableVersionsResponse,
  LanceRestDropTableIndexRequest,
  LanceRestDropTableIndexResponse,
  LanceRestExplainTableQueryPlanRequest,
  LanceRestExplainTableQueryPlanResponse,
  LanceRestFtsBoolean,
  LanceRestFtsBoost,
  LanceRestFtsMatch,
  LanceRestFtsPhrase,
  LanceRestFtsQuery,
  LanceRestFullTextQuery,
  LanceRestCreateTableVersionEntry,
  LanceRestCreateTableVersionRequest,
  LanceRestCreateTableVersionResponse,
  LanceRestDescribeTableVersionRequest,
  LanceRestDescribeTableVersionResponse,
  LanceRestGetTableTagVersionRequest,
  LanceRestGetTableTagVersionResponse,
  LanceRestGetTableStatsRequest,
  LanceRestGetTableStatsResponse,
  LanceRestInsertIntoTableRequest,
  LanceRestInsertIntoTableResponse,
  LanceRestIndexContent,
  LanceRestListTableIndicesRequest,
  LanceRestListTableIndicesResponse,
  LanceRestListTableBranchesRequest,
  LanceRestListTableBranchesResponse,
  LanceRestListAllTablesRequest,
  LanceRestListAllTablesResponse,
  LanceRestListTableTagsRequest,
  LanceRestListTableTagsResponse,
  LanceRestListTableVersionsRequest,
  LanceRestListTableVersionsResponse,
  LanceRestMergeInsertIntoTableRequest,
  LanceRestMergeInsertIntoTableResponse,
  LanceRestNewColumnTransform,
  LanceRestColumnUpdate,
  LanceRestUpdateTableRequest,
  LanceRestUpdateTableResponse,
  LanceRestCreateTableTagRequest,
  LanceRestCreateTableTagResponse,
  LanceRestCreateTableBranchRequest,
  LanceRestCreateTableBranchResponse,
  LanceRestTableTagContents,
  LanceRestTableVersion,
  LanceRestVersionRange,
  LanceManifestNamingScheme,
  LanceTableVersionNamespace,
  LanceRestUpdateTableTagRequest,
  LanceRestUpdateTableTagResponse,
  LanceRestUpdateTableSchemaMetadataRequest,
  LanceRestUpdateTableSchemaMetadataResponse,
  LanceRestUpdateFieldMetadataEntry,
  LanceRestUpdateFieldMetadataRequest,
  LanceRestUpdateFieldMetadataResponse,
  LanceRestQueryColumns,
  LanceRestQueryTableRequest,
  LanceRestQueryVector,
  LanceRestErrorDetails,
  LanceRestRenameTableRequest,
  LanceRestRenameTableResponse,
  LanceRestRestoreTableRequest,
  LanceRestRestoreTableResponse,
  LanceRestMaterializedViewUdtfEntry,
  LanceRestRefreshMaterializedViewRequest,
  LanceRestRefreshMaterializedViewResponse,
} from './catalog/rest-catalog.js';
export { createLanceDataset } from './table/dataset-writer.js';
export { appendLanceDataset } from './table/dataset-writer.js';
export { compactLanceDataset } from './table/dataset-writer.js';
export { migrateLanceStableRowIds } from './table/dataset-writer.js';
export { deleteLanceRows } from './table/dataset-writer.js';
export { updateLanceRows } from './table/dataset-writer.js';
export { projectLanceSchema } from './table/dataset-writer.js';
export { updateLanceDatasetMetadata } from './table/dataset-writer.js';
export { updateLanceDatasetConfig } from './table/dataset-writer.js';
export { renameLanceField } from './table/dataset-writer.js';
export { dropLanceField } from './table/dataset-writer.js';
export { addLanceColumns } from './table/dataset-writer.js';
export { replaceLanceColumns } from './table/dataset-writer.js';
export { createLanceBTreeIndex } from './table/dataset-writer.js';
export { createLanceBitmapIndex } from './table/dataset-writer.js';
export { createLanceBloomFilterIndex } from './table/dataset-writer.js';
export { createLanceZoneMapIndex } from './table/dataset-writer.js';
export { createLanceFtsIndex } from './table/dataset-writer.js';
export { createLanceIvfFlatIndex } from './table/dataset-writer.js';
export { createLanceIvfPqIndex } from './table/dataset-writer.js';
export { createLanceIvfSqIndex } from './table/dataset-writer.js';
export { createLanceIvfRqIndex, createLanceIvfHnswFlatIndex } from './table/dataset-writer.js';
export { createLanceIvfHnswPqIndex, createLanceIvfHnswSqIndex } from './table/dataset-writer.js';
export type { LanceRqRotationType } from './table/vector-index-writer.js';
export type { LanceHnswBuildParams } from './table/vector-index-writer.js';
export type { LancePcaParams } from './table/vector-pca.js';
export type {
  AppendLanceDatasetOptions,
  LanceArrowInput,
  CompactLanceDatasetOptions,
  AddLanceColumnsBackfill,
  AddLanceColumnsOptions,
  CreateLanceDatasetOptions,
  CreateLanceBitmapIndexOptions,
  CreateLanceBloomFilterIndexOptions,
  CreateLanceBTreeIndexOptions,
  CreateLanceFtsIndexOptions,
  CreateLanceZoneMapIndexOptions,
  CreateLanceIvfFlatIndexOptions,
  CreateLanceIvfPqIndexOptions,
  CreateLanceIvfSqIndexOptions,
  CreateLanceIvfRqIndexOptions,
  CreateLanceIvfHnswFlatIndexOptions,
  CreateLanceIvfHnswPqIndexOptions,
  CreateLanceIvfHnswSqIndexOptions,
  MigrateLanceStableRowIdsOptions,
  DeleteLanceRowsOptions,
  DeleteLanceRowsSelection,
  LanceExternalManifestOptions,
  LanceDatasetWriteOptions,
  LanceStringMapUpdate,
  LanceSchemaProjection,
  ProjectLanceSchemaOptions,
  UpdateLanceDatasetMetadata,
  UpdateLanceDatasetMetadataOptions,
  UpdateLanceDatasetConfigOptions,
  ReplaceLanceColumnsOptions,
  ReplaceLanceColumnsSelection,
  UpdateLanceRowsOptions,
  UpdateLanceRowsSelection,
} from './table/dataset-writer.js';
export type {
  LanceScanBatchWithRowIndices,
  OpenLanceDatasetOptions,
  ScanBatchesOptions,
  ScanPrimitiveColumnOptions,
} from './table/dataset.js';
export type {
  LanceScalarPredicate,
  LanceScalarPredicateExpression,
  LanceNonNullPrimitiveValue,
} from './table/scalar-predicate.js';
export {
  parseLanceIndexSection,
  readLanceIndexSection,
} from './table/index-section.js';
export type {
  LanceIndexDetails,
  LanceIndexFile,
  LanceIndexMetadata,
  LanceIndexSection,
} from './table/index-section.js';

export type {
  LanceV1FragmentTreeLeafSchemaResolver,
  ResolveLanceV1FragmentTreeLeafSchemaRequest,
} from './table/fragment-tree-reader.js';
export { isLanceError } from './error-catalog.js';
export type { LanceDeletionVector } from './table/deletion-vector.js';
export type { ArrowStreamInput } from './table/arrow-stream.js';
export type { LanceFixedSizeListDecodeOptions, LanceLegacyListPageRanges } from './file/primitive-reader/types.js';
export type { LanceBufferRange } from './file/writer.js';
