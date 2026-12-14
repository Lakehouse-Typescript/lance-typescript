# Implementation plan

Lance is a set of interoperable specifications. This project implements the
storage-facing layers in TypeScript, with each layer built on shared protobuf
and random-access I/O primitives.

## Available now

- Scalar predicate expressions on Arrow batch scans for top-level primitive
  fields, with SQL Boolean and null semantics, exact row checks, and candidate
  pruning through covered Bloom Filter v0, Bitmap v1, BTree v1, and Zone Map v0
  and v1 index segments. Bloom Filter zones accelerate equality, `IN`, and
  `IS NULL` candidates, with exact checks against current row values. Zone Map
  global null maps provide exact `IS NULL` and `IS NOT NULL` candidate rows,
  with zone counts as the fallback. Bitmap key lookups union serialized
  row-address maps; BTree page lookups narrow row-address reads.
  Field-aware overlay updates add touched rows back to scans so current values
  receive the same exact check.
- Arrow batch scans accept independent row-count and approximate output-buffer
  byte targets. Sizing estimates selected primitives, JSON output, Blob payloads,
  and nested lists, maps, structs, and FixedSizeLists; filtered batches preserve
  their visible row indices.
- `LanceDataset.searchVector` for floating-point and `lance.bfloat16`
  FixedSizeList vectors, with V3
  IVF_FLAT, IVF_PQ, IVF_SQ, IVF_RQ, IVF_HNSW_FLAT, IVF_HNSW_PQ, and
  IVF_HNSW_SQ partition probing, plus V4 L2 IVF_RQ PCA pre-transform creation
  and search with deterministic sample training, validated Float32 model
  storage, and original-dimension query projection. V3 vector indices rank with
  L2/cosine/dot distance; all paths apply deletion filtering, exact scans for
  fragments without index coverage, and exact rescoring of live overlay-updated
  vectors in indexed fragments. Results are projected Arrow batches containing
  `_distance`.
- `LanceDataset.searchVectorBatch` for grouped multi-query vector results with
  an `int32` `query_index`, preserving input query order and each query's
  existing index, deletion, and ranking behavior. Compatible IVF requests can
  build on this API with shared partition reads.
- `LanceQueryEngine` for local, pure TypeScript SQL execution over registered
  Lance datasets, with field and wildcard projection, arithmetic expressions
  and `AS` aliases, INNER and LEFT equality joins, indexed scalar comparisons,
  `IN` and `NOT IN`, `IS NULL` and `IS NOT NULL`, Boolean `AND`, `OR`, and
  `NOT` filters, scalar `GROUP BY` keys, `COUNT`, `SUM`, `AVG`, `MIN`, `MAX`,
  `DISTINCT` aggregate arguments, boolean `HAVING`, scalar-field `IN`/`NOT IN`
  subqueries, scalar comparisons against single-field subqueries including
  correlated subqueries, `EXISTS` and
  `NOT EXISTS` subqueries with correlated top-level scalar field comparisons,
  grouped ordering, top-level scalar `ORDER BY`, `LIMIT`, and `OFFSET`, returning
  Arrow tables.
- `ObjectStoreLanceStorage` maps cloud SDK callbacks for key listing, object
  metadata, random byte-range reads, conditional creation, and optional atomic
  mutation onto Lance storage. Root files, external base paths, and absolute
  Blob URIs share the same configured client.
- `S3LanceStorage` binds AWS SDK v3 to S3 and compatible endpoints, with
  paginated key listing, random range reads, conditional immutable creation,
  ETag-guarded updates and deletes, and S3 URI support for external base paths
  and Blob values.
- `GoogleCloudStorageLanceStorage` binds the Google Cloud Storage SDK to Lance
  with paginated object listing, streaming byte-range reads, generation-guarded
  creation and mutation, and `gs://` support for table roots, external base
  paths, and Blob values.
- `AzureBlobLanceStorage` binds a configured Azure Blob `BlobServiceClient` to
  Lance with paginated listings, ranged reads, ETag-guarded writes and deletes,
  streamed block uploads, and `az://` support for table roots and external Blob
  values across containers in the configured account.
- Arrow schema conversion preserves `lance.bfloat16` extension metadata through
  nested FixedSizeLists; table reads and writes retain its raw 16-bit values,
  and vector index paths decode those values for numeric ranking.
- Arrow `Utf8View` and `BinaryView` arrays map to Lance `string` and `binary`
  logical types for root and nested fields. Arrow JSON text accepts `Utf8View`,
  while scans keep the existing Utf8 and Binary output types.
- Lance `json` fields preserve raw `lance.json` LargeBinary values and convert
  `arrow.json` Utf8, Utf8View, or LargeUtf8 text to JSONB on write. Scans return compact
  Utf8 `arrow.json` values, including JSON fields nested in Arrow structs, lists,
  fixed-size lists, and maps; storage-oriented reads retain the original JSONB
  bytes through the existing 64-bit variable-width file encodings. Scan callers
  can also select decoded LargeUtf8 output.
- `tokenizeLanceBaseText` for Lance's `simple`, `whitespace`, `raw`, `ngram`, and
  `code` tokenizers, including token positions, UTF-8 byte offsets, code
  identifier splitting, operator tokens, lowercasing, stemming, language-aware
  stop-word removal, ASCII folding, and maximum token length.
- `createLanceFtsIndex` for top-level Utf8 and LargeUtf8 fields, with a
  Lance-compatible Arrow token dictionary, compressed V2 text and V3 code
  posting files across partitions sized by an estimated byte target, streams
  rows into the builder and stages each completed partition, persists analyzer
  profiles and language filters, supports custom stop-word lists and optional
  shared compressed positions, and publishes the index section atomically.
- `createLanceBloomFilterIndex` for supported top-level scalar fields, with
  Lance-compatible xxHash64 values and Split Block Bloom Filter bytes, per-zone
  null tracking, configurable rows per block and false-positive probability,
  and transactional v0 index publication.
- `LanceDataset.searchFts` and `searchFtsPage` for structured match, phrase,
  Boolean, and boost queries, with positional slop matching, V1 through V3
  posting reads, BM25 ranking, current-row visibility, scans for uncovered or
  updated rows, and exact cursor pagination ordered by score and row address.
- `createLanceIvfFlatIndex` for top-level floating-point or `lance.bfloat16`
  FixedSizeList fields,
  with seeded Lloyd training, target-size or explicit partition selection,
  Float32 and Float64 centroids, auxiliary flat vectors, and atomic V3 index
  publication.
- `createLanceIvfPqIndex` for top-level floating-point or `lance.bfloat16`
  FixedSizeList fields,
  with residual PQ training, 4-bit and 8-bit codes, Float16/Float32/Float64
  and BFloat16 codebooks, transposed partition codes, and atomic V3 index
  publication.
- `createLanceIvfSqIndex` for top-level floating-point or `lance.bfloat16`
  FixedSizeList fields,
  with 8-bit scalar encoding, cosine-normalized training bounds, L2/cosine/dot
  scoring, and atomic V3 index publication.
- `createLanceIvfRqIndex` for top-level floating-point or `lance.bfloat16`
  FixedSizeList fields,
  with 1–9-bit RabitQ codes, fast or matrix rotation, blocked multi-bit ex-codes,
  raw-query distance factors, and atomic V3 index publication. Optional PCA
  training projects L2 vectors before IVF/RQ encoding and publishes the V4
  `lance:pca` model buffer. Vector search validates the model, rotation, and
  code columns and ranks selected partitions in the projected space.
- `createLanceIvfHnswFlatIndex` for top-level floating-point or `lance.bfloat16`
  FixedSizeList fields,
  with per-partition HNSW graphs, configurable connection count, construction
  effort, and graph levels. Vector search traverses selected partition graphs
  with configurable `ef`, returns exact vector distances for reached candidates,
  and applies the same deletion and row-coverage filtering as the other indexes.
- `createLanceIvfHnswPqIndex` and `createLanceIvfHnswSqIndex` compose per-partition
  HNSW graphs with product or scalar quantization. Vector search traverses the
  graph using compressed distances and returns ranked candidates from the
  selected partitions.
- REST Catalog metadata requests for namespace and table operations, including
  path identifiers, table deletion, pagination, auth and context headers,
  detailed table descriptions, branch lifecycle, rename and restore operations,
  schema and field metadata updates, table statistics, remote error mapping, and
  table-version creation, lookup, atomic batch creation, mixed-operation
  commits, range deletion, and transaction inspection and updates.
- Namespace-managed manifest reads and writes through a generic external
  manifest-store interface. The REST adapter resolves versions and tags, stages
  commits before version reservation, and supports table branches while keeping
  local manifest commits on their existing atomic paths.
- REST Catalog table creation, insert, merge insert, update, delete, table
  version listing, tag management, index lifecycle, and schema add, alter, and
  drop operations; asynchronous computed-column backfill and materialized-view
  creation for query, UDTF, and chunker kinds with version and optional initial
  refresh job results, plus refresh requests with job IDs; Arrow file query
  results with vector and full-text search options; explain and analyze query
  plans; and exact bigint row counts, versions, and index statistics.
- Arrow Decimal32 and Decimal64 reads and writes in Lance 2.3 file and table
  schemas, including nested FixedSizeLists, decimal precision/scale validation,
  and paired manifest feature flags.
- Stable Lance file footer parsing for versions 2.0, 2.1, and 2.2.
- Stable Lance 2.1 and 2.2 List pages support primitive and Null-item
  FixedSizeList leaves, including fields inside `List<Struct>` values, nested dimensions, nullable
  FixedSizeList rows, and nullable nested items. MiniBlock repetition and
  definition levels retain List and Struct boundaries while FixedSizeList
  validity buffers preserve child nulls.
- Stable FullZip FixedSizeList reads preserve compatibility with older 2.1+
  pages whose all-null child values use zero-width Constant frames, including
  Null-typed items, and decode per-value General-compressed rows.
- Direct Lance 0.x file reads through `openLanceV1File`, using embedded schema
  descriptors or explicit schema fields and file field IDs.
- Primitive dataset scans read top-level columns from legacy Lance 0.x data
  files using the manifest schema, including fixed-width values, strings and
  binary values, and scalar dictionaries, while retaining deletion filtering
  and overlay values.
- Legacy Lance 0.x List scans read top-level Lists, nested Lists, and `List<Struct>`
  values from their offset and child-field pages.
- Lance 2.0 List scans and selected-row reads compose FixedSizeList child values
  with nested List and Struct paths, including nested FixedSizeList dimensions.
- Legacy Lance 0.x FixedSizeList scans decode fixed-width primitive items,
  including nested dimensions and packed boolean items.
- Recursive Map scans preserve FixedSizeList values on direct and nested
  List/Map value paths as nested JavaScript arrays and Arrow FixedSizeList
  vectors, using Lance 2.3 data files.
- Legacy Lance 0.x Struct scans assemble recursive Struct and List values from
  child-field pages, including Struct items inside Lists and Lists inside Structs.
  V1 Struct parents follow the all-valid behavior of the legacy reader.
- Explicitly opted-in Lance 2.3 file reads and writes for dense and sparse
  fixed-width and variable-width string/binary primitive scalar pages. The
  reader supports nullable zipped values, sparse validity positions, fixed-width
  and repeated variable-width Constant values, sparse Indexed string/binary
  leaves across recursive List, Struct, Map, and FixedSizeList structures,
  variable-width leaves beneath sparse FixedSizeList layers with General and
  FSST candidates, sparse None values, and dense or sparse Chunked values
  using Flat, Variable, FSST, ByteStreamSplit, InlineBitpacking, and
  OutOfLineBitpacking. Variable string/binary writers compare FSST forms for
  Zipped values, Chunked values, dictionary items, and sparse Indexed values by
  complete serialized page size. Variable Chunked pages read interleaved offsets
  and generic unsigned offset blocks. The writer considers dense Chunked Flat and
  Variable pages, plus fixed-length Variable(Range) frames for equal-length
  string/binary values in dense and sparse Zipped pages when they reduce complete
  serialized page size. It also considers OutOfLineBitpacking, RLE for
  8/16/32/64-bit fixed-width
  scalars, and IntegerBitpacking for integer and temporal scalars in independent
  1,024-value chunks, plus first-seen shared dictionaries with Flat fixed-width or
  Variable string/binary items. Monotonic 32/64-bit scalar dictionaries also
  compare MonotonicDelta when first-seen item words are already
  non-decreasing. Single-item dictionaries
  for every fixed-width scalar and variable-width string/binary item also
  compare Constant.
  Planar Chunked string/binary dictionary items compare Flat, Constant, Range,
  MonotonicDelta, InlineBitpacking, OutOfLineBitpacking, and RLE generic offset
  codecs for plain and FSST values by complete serialized page size.
  Integer items use InlineBitpacking or OutOfLineBitpacking at 8/16/32/64 bits,
  and temporal items at 32/64 bits; 32/64-bit scalar item words also
  compare Range. Candidate item and index encodings are selected
  by complete serialized page size. Fixed-width scalar dictionaries with
  8/16/32/64/128-bit values compare unsigned-sorted item order with remapped
  indices, and string/binary dictionaries compare bytewise-sorted item order.
  Sorted 32/64-bit dictionaries also enable Range and MonotonicDelta candidates
  when they reduce complete page size.
  RLE preserves null definition levels and
  competes with Flat, bitpacked, dictionary, sparse, and zipped candidates by
  complete serialized page size. Page selection compares complete
  serialized size against sparse and zipped candidates. Sparse structured
  string/binary pages also compare IndexedValues with zipped values by complete
  serialized size across recursive List, Struct, Map, and FixedSizeList
  structures.
- Lance 2.3 Planar Zipped string and binary scalar writing supports per-value
  General(Variable) frames in dense and sparse pages, including sparse indexed
  dictionary items. Field metadata selects LZ4 or Zstandard candidates for
  smaller values; supplied callbacks also enable automatic candidates at 32 KiB.
  General candidates compete with Variable, FSST, fixed-length Range, sparse
  Indexed, and Chunked pages by complete serialized page size. Equal-length
  string and binary values also compare General-wrapped fixed-length
  Variable(Range) frames in dense and sparse scalar pages, using per-frame
  lengths and row indexes for the compressed payloads. Sparse structured pages
  also compare and decode these frames for string and binary leaves.
- Lance 2.3 dense and sparse Chunked dictionary reads for primitive scalar
  values. UInt32 index chunks map to fixed-width or variable-width dictionary
  items, with General wrappers, FSST string values, and block RLE for 8-, 16-,
  32-, and 64-bit scalar items plus Decimal128 and Decimal256 dictionary values.
  Dictionary RLE value children use Flat or General(Flat) at 128/256 bits, and
  Decimal128 also supports OutOfLineBitpacking. Run lengths use 8-, 16-, or
  32-bit values. The writer emits first-seen scalar dictionaries
  with Flat fixed-width or Variable string/binary items, plus Constant for
  single-item fixed-width dictionaries. Fixed-width scalar dictionary items
  compare ByteStreamSplit at 16/32/64 bits, InlineBitpacking at
  8/16/32/64/128 bits, and OutOfLineBitpacking at 8/16/32/64/128 bits.
  Thirty-two- and 64-bit dictionary item words also compare Range and
  MonotonicDelta; MonotonicDelta candidates try Flat, Constant,
  Range, InlineBitpacking, and OutOfLineBitpacking deltas when they reduce
  complete page size. Dictionary values also compare compatible
  General-compressed candidates selected through `dict-values-compression`
  metadata or environment settings, alongside uncompressed candidates.
  General-wrapped InlineBitpacking and OutOfLineBitpacking dictionary values
  are supported at 8-, 16-, 32-, 64-, and 128-bit widths. Dense and
  sparse dictionary pages also compare RLE for UInt32 index chunks by complete
  serialized page size. Float16, float32, and float64 fields configured with
  `lance-encoding:compression=pcodec` compare standalone Pcodec pages against
  ordinary Chunked pages by complete serialized size. Dictionary selection
  remains available for fields using other codecs. The reader also decodes
  direct and General-wrapped Pcodec dictionary item buffers for interoperability.
  Range latent candidates across Classic, FloatMult, FloatQuant, and Dict compare
  single-bin ranges with multi-bin tANS streams by complete serialized size,
  including consecutive-delta streams.
  Fixed-width scalar pages also compare
  Chunked RLE with Flat run values and 8-, 16-, or 32-bit run lengths.
  Dictionary selection follows the Lance page-size and cardinality controls:
  field metadata supports `dict-divisor` and `dict-size-ratio`, while runtime
  environment settings control the minimum page size, default divisor, maximum
  cardinality, and default size ratio. These settings apply to variable MiniBlock
  dictionaries, Planar scalar and FixedSizeList Chunked dictionaries, and sparse
  Indexed string/binary values.
- Lance 2.3 dense Planar Chunked repetition and definition reads for primitive
  scalar and FixedSizeList leaves. The reader maps per-chunk structural events
  to visible value-plane slots, validates page row counts, and checks raw u64
  or packed u32 repetition indexes.
- Lance 2.3 dense Planar Chunked writing for nested List and Struct paths,
  including Map key/value paths through recursive Maps, nested value Lists, and
  nullable Struct ancestors, for primitive scalar and FixedSizeList leaves.
  Per-chunk repetition and definition levels map structural events to visible
  value slots, and FixedSizeList leaves retain per-layer child validity. Flat
  values, FSST for variable-width scalars, and configured General compression
  compete by complete page size; the selected dense page also competes with
  dense Zipped and sparse pages.
- Lance 2.3 dense Planar Zipped repetition and definition reads and writes for
  nested List and Struct paths, plus Map key/value paths through recursive Map
  chains, nested value Lists, Struct/List-of-Struct leaves, and nullable Struct
  ancestors, through 64 repeated levels with primitive scalar and FixedSizeList
  leaves. The writer
  compares dense pages with the existing sparse pages by complete serialized
  size, and considers FSST and configured General compression for string and
  binary values. The reader processes multiple control events per top-level row
  and validates row-offset boundaries, repetition/definition levels, and event
  and visible-slot counts.
- Lance 2.3 MiniBlock variable-width dictionary entries decode generic unsigned
  offset codecs, including RLE children with General(Flat) compression. The
  writer compares Flat, Constant, Range, InlineBitpacking, OutOfLineBitpacking,
  and MonotonicDelta dictionary offsets, then selects among plain, FSST, and
  dictionary MiniBlock pages alongside Planar candidates by complete serialized
  size.
- Sparse Lance 2.3 scans and writing for primitive List columns through five
  List layers, including Arrow Null leaves encoded with `None` value planes and
  FixedSizeList leaves with primitive or Null items. List columns nested beneath
  nullable or non-nullable Struct ancestors preserve parent validity alongside
  List structure for primitive scalar leaves. Top-level primitive FixedSizeList
  columns support nested dimensions, nullable rows, nullable scalar items, and
  Null-typed items across stable and 2.3 layouts.
  These scans read FixedSizeList dimensions from sparse structure and value-plane
  descriptors in Chunked and fixed-width Zipped pages, including nested
  child-validity bitmaps.
  These scans share the sparse Chunked, Zipped, Constant, None, and Indexed
  scalar value decoders.
- Lance 2.3 writing for primitive Lists through five layers and top-level
  primitive FixedSizeLists with nested dimensions and Null items. Sparse structural planes include Flat 64-bit
  position/count sequences and nullable List, FixedSizeList, and scalar slots;
  fixed-width value planes compare zipped, Constant, None, and applicable Chunked
  Flat, OutOfLineBitpacking, RLE, IntegerBitpacking, shared-dictionary, and ALP
  candidates by complete serialized page size, including structural buffers.
  Top-level Arrow Null fields use dense None pages and read back as null values.
- Lance 2.3 Planar sparse writing and scans for primitive leaves through
  interleaved List and Struct paths, preserving null Structs, null Lists, and
  empty Lists across up to five List layers.
- Lance 2.3 Blob v2 descriptor pages under List and LargeList paths use sparse
  structure planes with PackedStruct descriptor values. Scans preserve List
  boundaries, null Structs, null Lists, empty Lists, and null Blob values.
- Lance 2.3 sparse Struct scans and writing for top-level Struct roots with
  nested primitive leaves. Sparse validity layers follow the nullable schema
  path from outer Structs to leaf fields.
- Lance 2.3 sparse Map scans and writing for top-level Maps with primitive
  scalar, primitive-list, recursive Struct, or recursively nested Map values
  with primitive, Arrow Null, or FixedSizeList leaves, including Null items in
  FixedSizeList values. FixedSizeList leaves in Map value
  Structs work through direct Map and Map/List paths, preserving Struct, List,
  vector, and scalar item validity.
- Lance 2.3 generic unsigned position decoding for Flat, Constant, Range,
  InlineBitpacking, OutOfLineBitpacking, MonotonicDelta, General(Flat), RLE,
  and Dictionary codecs.
- Lance 2.3 Planar Chunked RLE reads for 8-, 16-, 32-, and 64-bit primitive
  scalars plus Decimal128/256, with Flat or General(Flat) run values and run
  lengths, including General compression around the RLE chunk.
- Lance 2.3 Planar Chunked RLE writing for 8-, 16-, 32-, and 64-bit scalar
  values plus Decimal128/256, selected by complete serialized page size,
  comparing 8-, 16-, and 32-bit run lengths, including General around RLE and
  independent General(Flat) compression for run values and run lengths.
- Lance 2.3 Planar Chunked ByteStreamSplit reads and writing for 16-, 32-, and
  64-bit scalar values, including sparse scalar leaves. The writer honors
  `lance-encoding:bss` modes `off`, `on`, and `auto`; `auto` samples up to 64
  float values and uses ByteStreamSplit when average byte-position entropy is
  below four bits. Explicit `on` also considers eligible integer and temporal
  values. Sixteen-bit candidates apply to Float16 and `lance.bfloat16`. The
  candidate requires General compression and competes by complete serialized
  page size.
- Lance 2.3 Planar Chunked General writing honors field compression metadata
  across eligible primitive and codec candidates, including Flat,
  OutOfLineBitpacking, Variable, FSST, ALP, and RLE. General variants compete
  by complete serialized page size.
- Variable-width leaf fields accept `lance-encoding:compression=fsst`. FSST
  candidates compare with plain values by complete serialized page size, while
  field-configured LZ4 and Zstandard candidates follow the existing selection
  policy.
- Lance 2.3 Planar Chunked IntegerBitpacking reads for integer and temporal
  primitive scalars, with frame-of-reference and delta modes.
- Lance 2.3 Planar Chunked IntegerBitpacking writing for integer and temporal
  scalars, with frame-of-reference and delta candidates selected by complete
  serialized page size.
- Lance 2.3 Planar Chunked ALP writing for nullable f32/f64 scalar pages and
  sparse structured float leaves, with decimal ALP exception restoration and
  ALP-RD candidates for f64 chunks. Field metadata supports `off`, `on`, and
  entropy-gated `auto` selection.
- Lance 2.3 ShiftedBitpacking reads for nested FixedSizeList leaves in Chunked
  values and offset-addressed Zipped pages.
- Lance 2.3 Planar Zipped per-value General frames for fixed-width scalars and
  FixedSizeList rows, plus offset-addressed ShiftedBitpacking FixedSizeList rows
  in dense and sparse pages, including row-offset validation, dense null control
  words, and Flat, ByteStreamSplit, or OutOfLineBitpacking
  FixedSizeList leaves. The writer compares direct Flat and OutOfLineBitpacking
  rows, offset-addressed ShiftedBitpacking rows, plus General-wrapped Flat,
  InlineBitpacking, and OutOfLineBitpacking rows, by complete serialized page
  size. Nullable child rows also compare Constant frames when all valid leaves
  share one value, with each row's child validity frames preserved. Configured
  General compression also compares ByteStreamSplit
  frames for eligible 16-, 32-, and 64-bit leaves when `lance-encoding:bss`
  mode allows them, preserving child validity. FixedSizeList RLE leaves compare
  per-row 8-, 16-, and 32-bit run-length widths, with direct uniform frames plus
  General-compressed frames with varying run counts by complete serialized size.
- Dense nested Lance 2.3 List, Struct, and Map pages also compare
  offset-addressed ShiftedBitpacking FixedSizeList frames by complete serialized
  page size, preserving child validity and repetition/definition levels.
- Lance 2.3 Planar Zipped AxisDelta reading and writing for integer
  FixedSizeList tensors, including direct and General-wrapped per-value frames,
  modular prediction along configured axes, and page-size selection for
  `auto` modes.
- Lance 2.3 Planar Chunked ALP reads for f32/f64 scalars and FixedSizeList
  leaves, including decimal ALP, ALP-RD, exception restoration, packed tails,
  and General compression.
- Lance 2.3 Planar Chunked ALP writing for top-level f32/f64 FixedSizeList
  tensors, with sparse root validity, per-layer child-validity buffers, and
  direct or General-compressed candidates selected by complete page size.
- Lance 2.3 Planar Chunked Pcodec reads and explicit writes for float16/32/64
  scalars and FixedSizeList leaves, with a TypeScript Pco standalone v3 / format
  4.1 encoder and decoder, Classic range and multi-bin tANS, FloatMult,
  FloatQuant, and Dict-mode candidates, three bounded FloatMult base heuristics
  with plain, Consecutive,
  and Lookback latent layouts, level-bounded Conv1 prediction candidates for
  16- and 32-bit primary latents, including sparse orders 8, 16, 24, and 32 at
  compression levels 10–12, first-seen and sorted/remapped dictionaries,
  level-bounded dictionary and FloatQuant shift candidates, with Consecutive,
  Conv1, and Lookback delta candidates evaluated across each sampled FloatQuant
  shift. Classic latent and Dict index Lookback candidates use chunk-capped
  search windows through log size 24, with up to two additional window sizes
  selected from repeated-value distances in a bounded latent sample,
  decoding the complete five-bit Lookback window range, null-row
  support,
  item-major top-level FixedSizeList ordering, nested scalar and FixedSizeList
  leaves in sparse List/Struct/Map pages, and serialized page-size selection
  against raw Chunked pages.
- Dense Lance 2.3 Planar Chunked List/Struct/Map paths preserve repetition and
  definition streams while using Pcodec for nested float scalar leaves and
  FixedSizeList leaves without nullable child items. Null value slots retain
  their structural levels, and Pcodec candidates compete by complete serialized
  page size.
- Lance 2.3 Planar Chunked shared-dictionary reads for nested FixedSizeList
  rows, per-layer child validity, Flat boolean leaves with row-local byte
  padding, all-null and repeated-value Constant, RLE leaves for 8/16/32/64-bit
  and Decimal128/Decimal256 scalar values, InlineBitpacking,
  OutOfLineBitpacking, ByteStreamSplit for 16-, 32-, and 64-bit leaves,
  ShiftedBitpacking, and AxisDelta values, with UInt32 index and schema-shape
  validation.
- Lance 2.3 Planar Chunked shared-dictionary writing for top-level and sparse
  nested FixedSizeList rows beneath List, Struct, and Map paths, preserving
  parent and nested child validity and comparing Flat, including
  non-byte-aligned boolean leaves with row-local byte padding, Constant, RLE
  for 8/16/32/64-bit and Decimal128/Decimal256 leaves with 8/16/32-bit run
  lengths,
  InlineBitpacking, OutOfLineBitpacking, ByteStreamSplit for 16-, 32-, and
  64-bit leaves, ShiftedBitpacking, and AxisDelta candidates in `auto` mode
  when General compression is configured and in explicit `on:<axis>` mode.
  Repeated valid scalar leaves also compare a Constant leaf, and dictionary
  data also compares eligible General-compressed codecs by complete serialized
  page size.
- Lance 2.3 shared-dictionary reads for fixed-width scalar ByteStreamSplit
  values at 16-, 32-, and 64-bit widths, including General-wrapped dictionary
  buffers, plus General-wrapped InlineBitpacking and OutOfLineBitpacking
  dictionary values at 32- and 64-bit widths. Variable-width Planar dictionary
  items also decode generic unsigned offset codecs within their shared buffer.
- Schema, field, global-buffer, column-metadata, and page-metadata decoding.
- Primitive streaming for Lance 2.0 Flat, Constant, Binary and FixedSizeBinary
  string/binary pages, dictionary-encoded and FSST-compressed strings/binary,
  RLE pages for 8-, 16-, 32-, 64-, and 128-bit fixed-width scalars,
  bitpacked integer pages with basic nullable wrappers, one-buffer
  InlineBitpacking pages for 8-, 16-, 32-, and 64-bit fixed-width scalars,
  OutOfLineBitpacking pages for 8-, 16-, 32-, and 64-bit integer-like scalars,
  and 32- or 64-bit ByteStreamSplit scalar pages, including nullable
  compositions and runtime-compressed Flat buffers.
- Primitive value streaming for fixed-width values in constant pages, fixed and
  variable-width FullZip scalars with per-value General and FSST compression,
  including nullable variable-width string and binary values,
  FullZip FixedSizeList values, and fixed-width, string, and binary MiniBlocks
  with packed booleans and nullable values.
- Runtime-provided LZ4 and Zstandard decoding for stable MiniBlock chunk wrappers
  and flat value, repetition, definition, and dictionary buffers.
- Repetition and definition level decoding for stable MiniBlocks, plus typed
  Arrow batch scans for primitives, nested primitive-list MiniBlocks, primitive
  FixedSizeList values, and Struct values assembled from child columns.
- Stable Lance 2.1/2.2 PackedStruct reads for root Structs with non-nullable
  primitive children and nullable root rows, including fixed-width MiniBlock
  pages and Lance 2.2 FullZip pages with recursively nested VariablePackedStruct
  values, fixed or variable-width scalar values, nested FixedSizeList child
  fields with item validity, per-value General-compressed FixedSizeList frames,
  FSST decoding, and validated repetition offsets.
- Lance 2.0 PackedStruct reads for root Structs with non-nullable fixed-width
  primitive and FixedSizeList children, including nested dimensions, row-major
  page buffers, per-layer FixedSizeList child validity, and typed table scans.
- Stable PackedStruct writing for explicitly opted-in root Structs with
  non-nullable fixed-width primitive children in Lance 2.1 MiniBlock pages, and
  variable-width primitive children plus recursively nested non-nullable
  Structs and FixedSizeList children with primitive or Null items in Lance 2.2
  FullZip pages. FixedSizeList
  children retain nested dimensions and nullable item validity, with boolean
  vectors byte-aligned for FullZip. General-compressed FixedSizeList child rows
  honor field metadata and evaluate available codecs for values of at least
  32 KiB by complete serialized page size. Variable-width scalar children
  support FSST and General compression metadata, comparing FSST and available
  General candidates by complete serialized page size and trying automatic
  General compression for values of at least 32 KiB. Nullable root rows retain
  their validity through dataset creation, append, and typed scans.
- Lance 2.3 Planar PackedStruct reads for dense and sparse Zipped pages with
  recursively nested non-nullable Structs and primitive leaves, including
  nullable root rows, fixed-width and variable-width rows, Constant fields, fixed-length
  Variable(Range) fields, and General or FSST compression for variable-length
  fields. FixedSizeList children support nested dimensions, per-layer nullable
  items, Null-typed Constant leaves, and Flat, Constant, RLE, InlineBitpacking, OutOfLineBitpacking,
  ByteStreamSplit, ShiftedBitpacking, and AxisDelta codecs, including
  variable-width child frames when RLE run counts differ. RLE accepts 8-, 16-,
  and 32-bit run lengths.
- Sparse Planar PackedStruct level reads retain terminal value slots across
  List and FixedSizeList parent layers and validate their structural order and
  nullable Struct layers against the supplied schema path.
- Lance 2.3 Planar PackedStruct writing for explicitly opted-in root Structs
  with nullable root rows, recursively nested non-nullable Structs, and primitive
  leaves, plus primitive or Null-item FixedSizeList children with nested dimensions and
  per-layer nullable items. FixedSizeList child rows compare Flat, Constant,
  RLE with 8-, 16-, and 32-bit run lengths, InlineBitpacking,
  OutOfLineBitpacking, ByteStreamSplit, ShiftedBitpacking, and AxisDelta frames.
  FixedSizeList children of Null values retain their schema shape with a zero-byte
  row width when every packed child field is zero-width.
  Eligible child codecs also compare General-compressed frames by complete
  serialized page size across dense and sparse row layouts.
  Repeated fixed-width scalars use Constant;
  repeated variable-width values use Constant through 256 bytes; and equal-length
  variable-width values use Range through 64 bytes when the complete row can be
  promoted to fixed-width ZippedValues. Variable rows use per-field lengths and
  compare FSST with plain values. Nullable root pages compare dense
  definition levels and sparse validity using complete serialized page size.
  Variable string and binary fields compare FSST encodings against plain values
  using complete serialized page size.
  Child fields support per-value General compression through field metadata, and
  values of at least 32 KiB consider available compression callbacks
  automatically. General candidates compete by complete serialized page size.
  Dataset creation, append, and scans preserve root validity and packed root
  and descendant column mappings.
- Stable Lance 2.1/2.2 MiniBlock FixedSizeList reads with primitive or Null
  items, including nullable rows and item validity bitmaps.
- Stable Lance 2.1/2.2 MiniBlock dictionary reads for primitive scalar columns,
  with Flat or InlineBitpacking 32-bit indices, fixed-width or variable-width
  entries, FSST-compressed string/binary entries, nullable values, and optional
  General compression.
- Stable Lance 2.1/2.2 MiniBlock scalar and nested primitive-list reads using
  RLE or ByteStreamSplit value encoding, including per-buffer General
  compression for RLE runs.
- Stable Lance 2.1/2.2 scalar MiniBlock writes for top-level fields, Struct
  leaves, and nested primitive List values compare Flat, RLE, and deterministic
  first-seen dictionary candidates by complete serialized page size. Fixed-width
  dictionary pages compare Flat and InlineBitpacking 32-bit indices, plus Flat
  or OutOfLineBitpacking dictionary values and callback-backed General-compressed
  variants, by complete serialized page size, subject to the dictionary
  cardinality and size-ratio controls.
  Stable variable-width dictionary buffers also compare callback-backed General
  compression. Dictionary value compression follows the field metadata and
  environment settings. Fixed-width 32- and 64-bit scalars can select
  ByteStreamSplit through field metadata.
- Stable Lance 2.1/2.2 FullZip FixedSizeList reads with primitive or Null
  items, including nullable item validity bitmaps, all-null item values, and
  per-value General-compressed rows.
- Low-level Lance file assembly from encoded page and metadata payloads.
- Flat primitive, primitive Struct, FixedSizeList with primitive or Null items,
  and nested primitive list file writing through five levels for stable versions 2.1 and 2.2, using
  MiniBlock pages for fixed-width and compact variable-width values, inline
  Constant pages for fixed-width values, and FullZip pages for long variable-
  width values and large non-null FixedSizeList rows. FixedSizeList FullZip
  rows compare plain and per-value General-compressed LZ4/Zstandard candidates
  when a compression callback is configured. Short variable-width
  columns automatically use dictionary MiniBlocks when their aligned buffers
  and serialized page metadata are smaller. Variable string/binary FullZip and
  MiniBlock values compare FSST candidates by complete serialized page size,
  including dictionary entries, List MiniBlocks, and Struct leaves. Nested
  primitive FullZip leaves compare plain values with eligible FSST and
  configured or automatically selected LZ4/Zstandard per-value candidates by
  complete serialized page size, with automatic General compression for values
  at least 32 KiB. Struct values use unpacked child columns, with recursive
  Struct paths, nullable primitive children, and
  nullable Struct parents represented through definition levels. Stable 2.2
  Map fields write unordered primitive scalar keys with primitive, nested
  primitive-list, recursive Struct, or List-of-Struct values with primitive
  leaves through Map and List repetition/definition levels. Map values can
  contain Lists of recursively nested Maps, preserving nullable Map and List
  rows. Recursive Map chains can also end in Struct values with direct primitive
  leaves or nested Struct/List/Map primitive paths, preserving nullable Struct
  values in stable 2.2 and Planar 2.3 pages. Map value Structs support recursive Struct and List paths to primitive
  leaves through 64 repeated layers, preserving nullable
  Structs and Lists and empty Lists. Map value Structs can also contain nested
  Maps through Struct and List paths with primitive key and value leaves.
  Maps with primitive
  scalar keys and values can also be nested under nullable or non-nullable Struct
  ancestors, and Map values can use nested primitive Lists under nullable and
  non-nullable Struct ancestors. Maps beneath Struct ancestors also write
  Struct values with direct primitive leaves and deeper Struct/List/Map paths
  through 64 repeated fields, including nullable Struct ancestors; Lance 2.3
  writes these paths with Planar sparse pages and selects a dense page when it
  saves space. Lists beneath Structs also write Maps with primitive key/value
  leaves through 64 repeated fields, using Planar sparse pages with a dense
  page candidate in Lance 2.3. Stable 2.2 Lists write unordered Maps with
  primitive scalar keys, primitive or nested primitive-List values, recursive
  Struct values with primitive leaves, List-of-Struct values with primitive
  leaves, or recursively nested Map values through nested List layers,
  preserving nullable List and Map rows. Struct fields write nested primitive Lists through five levels
  beneath nullable and non-nullable Struct ancestors. Struct fields support
  FixedSizeList children with primitive or Null items and nested dimensions beneath nullable and
  non-nullable Struct ancestors. Stable 2.1/2.2 pages use MiniBlock or FullZip
  value encodings with Rep/Def levels; Lance 2.3 pages use Planar sparse
  validity layers. Arrow schema conversion preserves nested FixedSizeList
  dimensions across these encodings. Stable 2.1/2.2
  Lists also support recursive Struct items with primitive leaves. Lance 2.3
  sparse List pages and stable 2.1/2.2 Rep/Def pages preserve nullable Struct
  ancestor validity alongside List structure.
- Table snapshot discovery, version selection, manifest decoding, fragment and
  data-file metadata, deletion counts, and index-section metadata, including
  named branch snapshots, tag resolution, and tag metadata read, list, create,
  promotion, and delete operations. Manifest opening validates recognized reader
  feature flags and index metadata feature contracts before scans.
- Stable Zone Map index creation for top-level primitive fields, with v1
  min/max, null, and NaN statistics, per-fragment coverage, index files, and
  atomic CreateIndex publication. Versioned zone write seeds are emitted by
  supported dataset rewrites and reused by Zone Map builds according to each
  index's seed setting and the indexed field type.
- Chunked Lance container and primitive file writers with aligned output,
  64-bit offsets, ordered chunk iteration, and backpressure-aware sink callbacks
  that report the exact file size. Dataset data files stream through atomic
  Node, Google Cloud Storage, and S3 writes, with exact sizes recorded in the
  manifest.
- Stable BTree v1 index creation for top-level primitive fields, with sorted
  value and physical row-address pages, 4,096-row page lookups, fragment
  coverage, and atomic CreateIndex publication.
- Stable Bitmap v1 index creation for top-level primitive fields, with distinct
  keys, serialized RowAddrTreeMap values, per-fragment coverage, and atomic
  CreateIndex publication.
- Scalar index builders stream top-level primitive values from legacy V1 and
  supported V2 data files through shared version-aware field validation.
- Branch reservations, shallow branch creation, deletion guards and cleanup,
  plus branch-scoped append, schema projection, column add and replace, row
  delete, and row update writes.
- Directory Catalog V1 root-level table discovery and metadata operations,
  including registration, reservation, deregistration markers, and table file
  deletion. Directory Catalog V2 adds nested namespaces, namespace properties,
  manifest-backed table metadata, namespace overwrite, recursive namespace
  deletion with child table data cleanup, and table deletion for manifest-backed
  and V1-discovered tables while retaining V1 root discovery by default. DescribeTable
  supports absolute table URIs, declaration checks, and version-specific
  detailed metadata with JSON Arrow schemas and table statistics.
- Primitive leaf-column scans across live fragments, including field-to-column
  mapping, deletion filtering for inline and external Roaring/Arrow deletion
  vectors, manifest base-path resolution, and exact row counts when manifest
  deletion counts are omitted.
- Blob v2 descriptor scans for top-level fields and fields nested beneath
  nullable or non-nullable Structs, Lists, LargeLists, and Maps, including
  values within Lists of Maps. Map value descriptors retain entry order.
  Materialization returns LargeBinary values for Inline, Packed, Dedicated, External, Managed, and
  ManagedWithBase payloads, with sidecar naming, base-path resolution, external
  URI storage hooks, range validation, null handling, and deletion filtering.
- Arrow RecordBatch row selection by zero-based visible table indices, with
  projected primitive, FixedSizeList, List, Map, and Struct fields, deletion
  filtering, overlays, request-order and duplicate preservation, and
  page-directed decoding for direct primitive, FixedSizeList, and List
  projections, plus stable Map projections with primitive, Struct,
  List-of-Struct, recursive Struct/List, or recursive Map values, plus Struct projections with
  scalar leaves and stable List children. Scalar-valued Map children work
  beneath nullable or non-nullable Struct ancestors. Struct-valued Map children
  also scan beneath nullable Struct ancestors, including direct leaves and
  nested Struct/List/Map primitive paths. Struct projections also assemble
  Maps nested inside Lists through 64 repeated fields. Lance 2.0 primitive Lists
  and recursive all-valid Struct items with primitive leaves work beneath
  non-nullable Struct ancestors.
- Overlay-aware scans for primitive, FixedSizeList, and List fields, including
  Lance 2.0 List paths through non-nullable Structs and nested Lists, with Struct
  values resolved through their atomic child fields and explicit opt-in for
  Lance's unstable overlay feature flag.
- Opt-in fragment-tree reads with inline and external roots, recursive node
  traversal, Lance 0.x and Lance 2.0–2.2 leaves using version-specific column
  layouts, dictionary-encoded mapping vectors, per-leaf external V1 schema
  resolution, external base-path resolution, action-sequence replay, and
  summary validation.
- Explicitly opted-in append, schema, delete, update, and replacement workflows
  preserve or supersede overlay metadata according to the affected row offsets
  and field IDs.
- Lance 2.0 multi-column List scans across page-local offsets and child columns,
  including nested primitive lists, recursive all-valid Struct items with
  primitive leaves, and deletion filtering.
- Lance 2.0 `SimpleStruct` marker validation and Arrow Struct scans across child
  columns, including nested Struct values and deletion filtering.
- Lance 2.0 FixedSizeList reads with primitive items, including nullable rows
  and typed Arrow batches.
- Stable 2.2 Map scans for unordered primitive scalar keys and primitive,
  nested primitive-list, recursive Struct, or List-of-Struct values with
  primitive leaves, recursive Struct/List paths through 64 repeated layers,
  plus recursive Map chains whose terminal values can be primitive scalars,
  primitive Lists, or recursive Struct values with primitive leaves through
  64 repeated fields, including Map values with Lists of recursively nested Maps,
  and Maps nested inside Map value Structs through Struct and List paths, including
  null maps, empty maps, nullable values and Struct parents, and typed
  Arrow batches. Map fields with primitive scalar keys and values also scan under
  nullable or non-nullable Struct ancestors, and nested primitive-list values scan
  beneath nullable or non-nullable Struct ancestors. Struct fields also scan nested primitive Lists
  through five levels beneath nullable and non-nullable Struct ancestors. Stable
  2.2 List scans also assemble unordered Maps with primitive scalar keys,
  primitive or nested primitive-List values, recursive Struct values with
  primitive leaves, List-of-Struct values with primitive leaves, recursive
  Struct/List paths through 64 repeated fields, and recursively
  nested Map values through nested List layers, preserving nullable List and Map
  rows in scans and typed Arrow batches. Recursive Map chains can also end in
  primitive Lists within 64 repeated fields.
  Stable 2.1/2.2 List scans also support recursive Struct items with primitive
  leaves and nullable Struct values.
- Runtime-neutral random-access file and storage interfaces with a Node.js
  adapter.
- A read-only Fetch storage adapter for HTTP range reads, with caller-provided
  file listing for manifest discovery and external HTTP base paths.
- Arrow-based creation of version 1 Lance datasets with a version 1 overwrite
  transaction, atomic manifest publication, and stable 2.1/2.2 data files for
  primitive columns, Struct fields with recursive Struct nesting and
  primitive leaves, one-level primitive lists, fixed-size lists with fixed-
  width primitive items, and stable 2.2 Maps with unordered primitive scalar
  keys and primitive, nested primitive-list, recursive Struct, or
  List-of-Struct values with primitive leaves, recursive Struct/List paths
  through 64 repeated layers, plus recursive Map chains whose terminal values
  can be primitive scalars, primitive Lists, or recursive Struct values with
  primitive leaves within 64 repeated fields,
  including Lists of recursive Maps inside
  Map values. Stable 2.2 Lists
  also support Maps with primitive scalar keys, primitive or nested
  primitive-List values, recursive Struct or List-of-Struct values with
  primitive leaves, and recursively nested Map values through nested List
  layers, including terminal primitive Lists within 64 repeated fields. Map fields with
  primitive scalar keys and values can also be nested under nullable or
  non-nullable Struct ancestors, as can Struct values with direct primitive
  leaves and nested Struct/List/Map paths through 64 repeated fields. Lists
  beneath Structs can also contain Maps with primitive key/value paths through
  64 repeated fields.
  Struct fields also support nested primitive Lists through five levels beneath
  nullable and non-nullable Struct ancestors. Stable 2.1/2.2 Lists also support recursive Struct items with
  primitive leaves.
- Opt-in fragment-tree snapshots during Lance dataset creation,
  with sorted immutable leaves, balanced interior nodes, and inline root
  metadata. All referenced objects are written before manifest publication.
- Arrow-based table append with fragment ID assignment during manifest creation,
  manifest field preservation, atomic version publication, and retries across
  concurrent append and index-creation transactions with index-section
  preservation. Tree-backed appends, row deletes, row updates, column merges,
  column replacements, compaction, stable row ID migration, and schema
  projections publish delta-checked mutations or preserve the tree while
  reusing immutable leaves. A 512-action buffer threshold writes a fresh
  balanced snapshot before manifest publication.
  Zone Map, FTS, BTree, Bitmap, and IVF index creation preserve tree-backed
  manifests and fragment coverage.
- Fragment compaction with reserved fragment IDs, Rewrite transactions,
  manifest-order replacement groups, deletion and overlay materialization,
  stable row-lineage preservation, and Blob descriptor semantics. Inline payloads
  move into replacement files; Managed compaction adopts Packed and Dedicated
  sidecars as Managed references. Supported BTree v1, Bitmap v1, Zone Map v0/v1,
  IVF v3/v4, and FTS v0/v3 segments are rebuilt and recorded in the Rewrite
  transaction, with V4 IVF_RQ reusing its stored PCA transform and untouched
  fragment coverage remaining available. Index readers
  translate local fragment aliases for BTree, Bitmap, Zone Map, IVF, and FTS data;
  retained files keep their alias metadata as coverage changes, while rebuilt files
  use committed fragment IDs. External-base segments preserve their locations and
  scans serve rewritten fragments outside their coverage.
- Blob v2 create, append, complete-row update, and column replacement for
  top-level fields and fields nested beneath nullable or non-nullable Structs,
  Lists, LargeLists, and Maps, including Blob values in Map value Lists,
  Maps nested in Lists, and recursive Map chains ending in Blob descriptors or
  Lists of Blob descriptors. Inline payload positions are carried into both
  stable 2.2 FullZip and opt-in 2.3 Planar descriptor pages. Byte and URI
  inputs support threshold-based Inline, Packed, and Dedicated payload
  placement, Managed storage, external-base references and ingest, stable 2.2
  FullZip descriptors, and 2.3 Planar descriptors.
- Physical row-offset deletion with merged portable Roaring vectors, Delete
  transactions, atomic manifest publication, and compatible append/delete/index
  creation rebasing.
- Complete-row updates from same-schema Arrow rows with new fragments,
  source-row deletion vectors, Update transactions, and compatible append/delete/index
  creation rebasing.
- Schema projections with stable-ID field renames, cascading field drops,
  Project transactions, schema descriptor preservation, and compatible commit
  rebasing.
- Table config, table metadata, schema metadata, and field metadata updates
  through metadata-only UpdateConfig transactions, with independent merge and
  replace modes, null-based key deletion, preserved field descriptor details,
  validated zone-write-seed settings, writer feature-flag updates, and
  key-aware conflict handling across metadata maps.
- Arrow column additions through Merge transactions, optional per-fragment
  physical-row backfills, schema metadata merging, field-ID allocation, and
  compatible commit retries.
- Arrow column replacements through DataReplacement transactions, field-ID
  tombstones, index-coverage pruning, overlay supersession, and same-value
  rewrites for stable-row-ID tables.
- Manifest support for inline row-ID and row-version sequences, spilled
  row-lineage column markers, `next_row_id` preservation, and validation of
  sequence lengths, reserved field mappings, and paired feature flags. Row-ID
  and row-version columns scan from inline metadata or spilled data columns.
- Stable row IDs can be enabled during table creation; initial and appended
  fragments receive sequential IDs and commit-version lineage metadata. The
  reserved lineage fields project through batch scans and row selection.
- Existing tables can migrate to stable row IDs with a single atomic Merge
  commit that assigns IDs to every physical row position and advances
  `next_row_id`.
- Value-changing DataReplacement transactions update every physical row in an
  affected stable-row-ID fragment to the new last-updated version.

## Development path

### File format

- Next 2.3 milestones: more Zipped leaf compositions and additional nested
  page coverage across schema shapes.
- Add more Pco mode and delta candidates and broader nested page compositions.
- Continue PackedStruct child-codec coverage across additional schema shapes.
- Continue Lance 2.0 encoding-tree coverage across more array variants,
  nullable compositions across additional array variants, remaining V1
  nested-type reads, and broader dictionary compression trees.
- Extend recursive Map page coverage across additional nested array
  compositions and compression trees.
- Extend eager compaction index remapping to remaining index families and
  additional segment versions.
- Extend chunked output into index storage writes, and add page sizing and
  Arrow-compatible schema extensions.

### Table format

- Extend local SQL planning and execution with broader subquery forms and
  aggregate expression coverage.
- Additional Lance 0.x fragment-tree leaf metadata variants.
- Unify index-specific overlay invalidation masks and rechecks across scalar,
  vector, and FTS scan paths.
- Broader manifest commit workflows.
- Optimistic conflicts and broader metadata commit workflows, including retryable
  fragment rewrite publication.

### Indices and catalogs

- Extend posting-format readers and incremental index-build workflows, and add
  system and additional vector index families.
- Complete branch-aware REST operations and the remaining namespace APIs.

### Runtime adapters

- Bun storage adapter.

Stable format versions remain the compatibility baseline, with explicit
opt-in support for evolving experimental features.
