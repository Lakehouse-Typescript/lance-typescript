import { LanceError } from '../errors.js';
import type { LanceFileReader } from './reader.js';
import type { LancePageMetadata } from './column-metadata.js';
import {
  decodeScalar, isVariableWidthType, primitiveBitWidth, primitiveByteWidth,
  primitiveValueType,
} from './primitive-reader/scalar.js';
import type {
  LancePackedStructField, LancePackedStructValue, LancePrimitiveLevelPage,
  LancePrimitiveValue, LanceRepDefLayer,
} from './primitive-reader/types.js';
import { isListRepDefLayer, pageLayout } from './primitive-reader/page-layout.js';
import { decodeMiniBlockPage, miniBlockValues } from './primitive-reader/mini-block/page.js';
import { decodeConstantPageLevels } from './primitive-reader/constant-page.js';
import { decodePlanarPrimitivePage } from './primitive-reader/planar/page.js';
import { fullZipValueLayout } from './primitive-reader/full-zip/layout.js';
import { decodeFullZipFixedSizeListPage } from './primitive-reader/full-zip/fixed-size-list.js';
import {
  fullZipFlatScalarLayout, fullZipGeneralScalarLayout, fullZipVariableScalarLayout,
} from './primitive-reader/full-zip/scalar.js';
import { decodeFullZipPerValueScalarPage } from './primitive-reader/full-zip/scalar-page.js';
import { decodeFullZipVariablePackedStructPage } from './primitive-reader/full-zip/packed-struct.js';
import { fixedSizeListLogicalType } from './primitive-reader/fixed-size-list-shape.js';
import {
  decodePlanarPackedStructColumnLevelsPageValues, decodePlanarPackedStructPage,
} from './primitive-reader/planar/packed-struct.js';
import { materializeFixedSizeListPage } from './primitive-reader/fixed-size-list.js';
import { decodeLegacyArrayEncoding } from './primitive-reader/legacy/array.js';
import { decodeLegacyPackedStructEncoding } from './primitive-reader/legacy/packed-struct.js';

export {
  type LancePrimitiveValue, type LanceFixedSizeListValue,
  type LanceFixedSizeListDecodeOptions, type LancePackedStructValue,
  type LancePackedStructField, type LanceRepDefLayer, type LancePrimitiveLevelItem,
  type LancePrimitiveLevelPage, type LanceSparseStructurePageLayer,
  type LanceSparseStructurePage, type LanceLegacyListRowRange,
  type LanceLegacyListPageRanges, DenseFloatPage, type FixedSizeListPage,
} from './primitive-reader/types.js';
export {
  isVariableWidthType, variableOffsetBits, primitiveByteWidth, primitiveBitWidth,
  decodeScalar,
} from './primitive-reader/scalar.js';
export { lancePageLogicalRowCount } from './primitive-reader/planar/layout.js';
export {
  decodeFixedSizeListPage, readFixedSizeListPage, streamFixedSizeListColumn,
} from './primitive-reader/fixed-size-list.js';
export {
  decodeLegacyListPageRanges, legacyListPageItemCount, validateLegacySimpleStructColumn,
} from './primitive-reader/legacy/list.js';

function* primitiveLevelValues(decoded: LancePrimitiveLevelPage): Iterable<LancePrimitiveValue> {
  for (const item of decoded.items) yield item.value === undefined ? null : item.value as LancePrimitiveValue;
}

// Only fetching and decoding the page is asynchronous. Keep iteration lazy for
// streams, and let materializing callers consume values without per-row promises.
async function decodePage(
  reader: LanceFileReader,
  columnIndex: number,
  pageIndex: number,
  page: LancePageMetadata,
  logicalType: string,
): Promise<Iterable<LancePrimitiveValue>> {
  if (page.encoding.layout === 'legacy-array') {
    const payload = page.encoding.layoutPayload;
    if (page.encoding.location.kind !== 'direct' || payload === undefined) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Legacy array encoding must be inline');
    }
    return decodeLegacyArrayEncoding(reader, columnIndex, pageIndex, payload, logicalType, page.numRows);
  }
  const valueType = primitiveValueType(logicalType);
  if (page.encoding.layout === 'planar') {
    const decoded = await decodePlanarPrimitivePage(reader, columnIndex, pageIndex, page, valueType);
    if (decoded.layers.some(isListRepDefLayer)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Dense list values require a List scan');
    }
    if (decoded.sparseStructure?.layers.some((layer) => layer.kind !== 'validity')) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Sparse structural values require a List or FixedSizeList scan');
    }
    return primitiveLevelValues(decoded);
  }
  const width = valueType === 'null' || isVariableWidthType(valueType)
    ? undefined
    : primitiveByteWidth(valueType);
  const layout = pageLayout(page);
  if (layout.kind === 1) {
    return miniBlockValues(await decodeMiniBlockPage(reader, columnIndex, pageIndex, page, logicalType));
  }
  if (layout.kind === 2) {
    const decoded = await decodeConstantPageLevels(
      reader, columnIndex, pageIndex, page, valueType, layout.value,
    );
    return primitiveLevelValues(decoded);
  }
  if (layout.kind !== 3) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Page layout needs a decoder that is not available');
  }
  const generalScalarLayout = fullZipGeneralScalarLayout(layout.value, valueType);
  if (generalScalarLayout !== undefined) {
    const decoded = await decodeFullZipPerValueScalarPage(
      reader,
      columnIndex,
      pageIndex,
      page,
      valueType,
      generalScalarLayout,
      'fixed',
    );
    return primitiveLevelValues(decoded);
  }
  const variableScalarLayout = fullZipVariableScalarLayout(layout.value, valueType);
  if (variableScalarLayout !== undefined) {
    const decoded = await decodeFullZipPerValueScalarPage(
      reader,
      columnIndex,
      pageIndex,
      page,
      valueType,
      variableScalarLayout,
      'variable',
    );
    return primitiveLevelValues(decoded);
  }
  const repeatedFixedScalarLayout = fullZipFlatScalarLayout(layout.value, valueType);
  if (repeatedFixedScalarLayout !== undefined) {
    const decoded = await decodeFullZipPerValueScalarPage(
      reader,
      columnIndex,
      pageIndex,
      page,
      valueType,
      repeatedFixedScalarLayout,
      'flat',
    );
    return primitiveLevelValues(decoded);
  }
  const valueLayout = fullZipValueLayout(layout.value);
  if (valueLayout.fixedSizeList !== undefined) {
    throw new LanceError('CORRUPT_FILE', 'Primitive field has a FixedSizeList full-zip value encoding');
  }
  if (valueLayout.bitsPerValue !== primitiveBitWidth(valueType)) {
    throw new LanceError('CORRUPT_FILE', 'Full-zip value width does not match the field type');
  }
  if (valueLayout.numItems !== page.numRows) {
    throw new LanceError('CORRUPT_FILE', 'Full-zip item count does not match the page row count');
  }
  if (page.buffers.length !== 1) {
    throw new LanceError('CORRUPT_FILE', 'Flat full-zip page must contain one buffer');
  }
  const buffers = await reader.readPageBuffers(columnIndex, pageIndex);
  const bytes = buffers[0]!;
  const expectedLength = valueType === 'bool'
    ? (page.numRows + 7n) / 8n
    : page.numRows * BigInt(width!);
  // Older writers could include a zero control byte before each fixed-width value.
  const padded = page.numRows > 0n && valueLayout.bitsPerValue % 8 === 0 &&
    valueType !== 'bool' && BigInt(bytes.byteLength) === page.numRows * BigInt(width! + 1);
  if (expectedLength !== BigInt(bytes.byteLength) && !padded) {
    throw new LanceError('CORRUPT_FILE', 'Full-zip buffer length does not match its row count');
  }
  return fullZipScalarValues(bytes, valueType, Number(page.numRows), width, padded);
}

function* fullZipScalarValues(
  bytes: Uint8Array,
  valueType: string,
  rows: number,
  width: number | undefined,
  padded: boolean,
): Iterable<LancePrimitiveValue> {
  // The byte length check above bounds the row count, including packed booleans.
  for (let row = 0; row < rows; row += 1) {
    if (valueType === 'bool') {
      yield (bytes[Math.floor(row / 8)]! & (1 << (row % 8))) !== 0;
    } else {
      const offset = row * (width! + Number(padded));
      if (padded && bytes[offset] !== 0) {
        throw new LanceError('CORRUPT_FILE', 'Full-zip padding byte must be zero');
      }
      yield decodeScalar(bytes, offset + Number(padded), valueType);
    }
  }
}

export async function decodePrimitivePage(
  reader: LanceFileReader,
  columnIndex: number,
  pageIndex: number,
  page: LancePageMetadata,
  logicalType: string,
): Promise<readonly LancePrimitiveValue[]> {
  const values = await decodePage(reader, columnIndex, pageIndex, page, logicalType);
  return Array.isArray(values) ? values : Array.from(values);
}

function validatePrimitiveLevelLogicalType(logicalType: string): void {
  const valueType = primitiveValueType(logicalType);
  if (valueType === 'null' || isVariableWidthType(valueType)) return;
  let scalarType = valueType;
  while (scalarType.startsWith('fixed_size_list:')) {
    scalarType = fixedSizeListLogicalType(scalarType).itemType;
  }
  if (scalarType !== 'null' && !isVariableWidthType(scalarType)) primitiveByteWidth(scalarType);
}

export async function* streamPrimitiveColumn(
  reader: LanceFileReader,
  columnIndex: number,
  logicalType: string,
): AsyncIterable<LancePrimitiveValue> {
  const valueType = primitiveValueType(logicalType);
  if (valueType !== 'null' && !isVariableWidthType(valueType)) primitiveByteWidth(valueType);
  const column = await reader.readColumn(columnIndex);
  for (let pageIndex = 0; pageIndex < column.pages.length; pageIndex += 1) {
    yield* await decodePage(
      reader,
      columnIndex,
      pageIndex,
      column.pages[pageIndex]!,
      logicalType,
    );
  }
}

export async function decodePrimitiveColumnLevelsPage(
  reader: LanceFileReader,
  columnIndex: number,
  pageIndex: number,
  page: LancePageMetadata,
  logicalType: string,
): Promise<LancePrimitiveLevelPage> {
  validatePrimitiveLevelLogicalType(logicalType);
  const valueType = primitiveValueType(logicalType);
  if (page.encoding.layout === 'planar') {
    return decodePlanarPrimitivePage(reader, columnIndex, pageIndex, page, valueType);
  }
  const layout = pageLayout(page);
  if (layout.kind === 1) {
    return decodeMiniBlockPage(reader, columnIndex, pageIndex, page, logicalType);
  }
  if (layout.kind === 2) {
    return decodeConstantPageLevels(
      reader, columnIndex, pageIndex, page, valueType, layout.value,
    );
  }
  if (layout.kind !== 3) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Nested primitive scans require MiniBlock or scalar FullZip pages');
  }
  const general = fullZipGeneralScalarLayout(layout.value, valueType);
  if (general !== undefined) {
    return decodeFullZipPerValueScalarPage(
      reader, columnIndex, pageIndex, page, valueType, general, 'fixed',
    );
  }
  const variable = fullZipVariableScalarLayout(layout.value, valueType);
  if (variable !== undefined) {
    return decodeFullZipPerValueScalarPage(
      reader, columnIndex, pageIndex, page, valueType, variable, 'variable',
    );
  }
  const repeatedFixed = fullZipFlatScalarLayout(layout.value, valueType);
  if (repeatedFixed !== undefined) {
    return decodeFullZipPerValueScalarPage(
      reader, columnIndex, pageIndex, page, valueType, repeatedFixed, 'flat',
    );
  }
  const dense = fullZipValueLayout(layout.value);
  const values = dense.fixedSizeList === undefined
    ? await decodePrimitivePage(reader, columnIndex, pageIndex, page, valueType)
    : materializeFixedSizeListPage(await decodeFullZipFixedSizeListPage(
      reader, columnIndex, pageIndex, page, valueType, dense,
    ));
  return {
    numRows: page.numRows,
    layers: dense.layers,
    items: values.map((value) => ({ repetitionLevel: 0, definitionLevel: 0, value })),
  };
}

export async function* streamPrimitiveColumnLevels(
  reader: LanceFileReader,
  columnIndex: number,
  logicalType: string,
): AsyncIterable<LancePrimitiveLevelPage> {
  validatePrimitiveLevelLogicalType(logicalType);
  const column = await reader.readColumn(columnIndex);
  for (let pageIndex = 0; pageIndex < column.pages.length; pageIndex += 1) {
    yield await decodePrimitiveColumnLevelsPage(
      reader,
      columnIndex,
      pageIndex,
      column.pages[pageIndex]!,
      logicalType,
    );
  }
}

export async function decodePackedStructPage(
  reader: LanceFileReader,
  columnIndex: number,
  pageIndex: number,
  page: LancePageMetadata,
  fields: readonly LancePackedStructField[],
  nullableRoot = false,
  nullableLayers?: readonly boolean[],
): Promise<readonly (LancePackedStructValue | null)[]> {
  if (reader.version.major !== 2 || reader.version.minor > 3) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'PackedStruct columns support Lance 2.0–2.3 pages');
  }
  if (fields.length === 0) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'PackedStruct columns need at least one child field');
  }
  if (new Set(fields.map((field) => field.name)).size !== fields.length) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'PackedStruct columns need unique child field names');
  }
  if (reader.version.minor === 0) {
    const payload = page.encoding.layoutPayload;
    if (page.encoding.layout !== 'legacy-array' ||
        page.encoding.location.kind !== 'direct' || payload === undefined) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Lance 2.0 PackedStruct pages must use inline array encodings');
    }
    const values = await decodeLegacyPackedStructEncoding(
      reader, columnIndex, pageIndex, payload, page.numRows, fields, nullableRoot,
    );
    if (!nullableRoot && values.some((value) => value === null)) {
      throw new LanceError('CORRUPT_FILE', 'Non-nullable PackedStruct root contains null rows');
    }
    return values;
  }
  if (reader.version.minor === 3) {
    if (page.encoding.layout === 'planar') {
      return decodePlanarPackedStructPage(
        reader,
        columnIndex,
        pageIndex,
        page,
        fields,
        nullableRoot,
        nullableLayers ?? [nullableRoot],
      );
    }
    if (page.encoding.layout === 'full-zip' && nullableLayers !== undefined) {
      const layout = pageLayout(page);
      if (layout.kind !== 3) {
        throw new LanceError('CORRUPT_FILE', 'PackedStruct FullZip page has an inconsistent layout descriptor');
      }
      const decoded = await decodeFullZipVariablePackedStructPage(
        reader, columnIndex, pageIndex, page, fields, layout.value, nullableRoot, nullableLayers,
      );
      if (decoded.layers.some(isListRepDefLayer)) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'PackedStruct value scans cannot decode repeated parent layers');
      }
      return decoded.values;
    }
    throw new LanceError('UNSUPPORTED_FEATURE', `Lance 2.3 PackedStruct page layout ${page.encoding.layout} is not supported`);
  }
  if (page.encoding.layout === 'mini-block') {
    const decoded = await decodeMiniBlockPage(reader, columnIndex, pageIndex, page, 'struct', fields);
    if (decoded.layers.some(isListRepDefLayer)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'PackedStruct scans cannot decode repeated parent layers');
    }
    if (BigInt(decoded.items.length) !== page.numRows) {
      throw new LanceError('CORRUPT_FILE', 'PackedStruct item count does not match the page row count');
    }
    return decoded.items.map((item) => {
      if (item.value === null) {
        if (!nullableRoot) {
          throw new LanceError('CORRUPT_FILE', 'Non-nullable PackedStruct root contains a null row');
        }
        return null;
      }
      if (item.value === undefined || Array.isArray(item.value) ||
        item.value instanceof Uint8Array || typeof item.value !== 'object') {
        throw new LanceError('CORRUPT_FILE', 'PackedStruct item has no Struct row value');
      }
      return item.value as LancePackedStructValue;
    });
  }
  if (page.encoding.layout === 'full-zip' && reader.version.minor >= 2) {
    const layout = pageLayout(page);
    if (layout.kind !== 3) {
      throw new LanceError('CORRUPT_FILE', 'PackedStruct FullZip page has an inconsistent layout descriptor');
    }
    const decoded = await decodeFullZipVariablePackedStructPage(
      reader,
      columnIndex,
      pageIndex,
      page,
      fields,
      layout.value,
      nullableRoot,
      nullableLayers,
    );
    if (decoded.layers.some(isListRepDefLayer)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'PackedStruct value scans cannot decode repeated parent layers');
    }
    return decoded.values;
  }
  throw new LanceError('UNSUPPORTED_FEATURE', `PackedStruct page layout ${page.encoding.layout} is not supported`);
}

export async function* streamPackedStructColumn(
  reader: LanceFileReader,
  columnIndex: number,
  fields: readonly LancePackedStructField[],
  nullableRoot = false,
  nullableLayers?: readonly boolean[],
): AsyncIterable<LancePackedStructValue | null> {
  if (reader.version.major !== 2 || reader.version.minor > 3) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'PackedStruct columns support Lance 2.0–2.3 pages');
  }
  if (fields.length === 0) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'PackedStruct columns need at least one child field');
  }
  if (new Set(fields.map((field) => field.name)).size !== fields.length) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'PackedStruct columns need unique child field names');
  }
  const column = await reader.readColumn(columnIndex);
  for (let pageIndex = 0; pageIndex < column.pages.length; pageIndex += 1) {
    yield* await decodePackedStructPage(
      reader,
      columnIndex,
      pageIndex,
      column.pages[pageIndex]!,
      fields,
      nullableRoot,
      nullableLayers,
    );
  }
}

export async function decodePackedStructColumnLevelsPage(
  reader: LanceFileReader,
  columnIndex: number,
  pageIndex: number,
  page: LancePageMetadata,
  fields: readonly LancePackedStructField[],
  nullableRoot: boolean,
  nullableLayers: readonly boolean[],
  expectedStructuralLayers?: readonly LanceRepDefLayer[],
): Promise<LancePrimitiveLevelPage> {
  if (reader.version.major !== 2 || reader.version.minor < 2 || reader.version.minor > 3) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'PackedStruct definition levels require Lance 2.2 or later');
  }
  if (page.encoding.layout === 'planar' && page.encoding.layoutPayload !== undefined) {
    return decodePlanarPackedStructColumnLevelsPageValues(
      reader,
      columnIndex,
      pageIndex,
      page,
      fields,
      nullableRoot,
      nullableLayers,
      expectedStructuralLayers,
    );
  }
  if (page.encoding.layout !== 'full-zip' || page.encoding.layoutPayload === undefined) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'PackedStruct definition-level scans require FullZip pages');
  }
  const layout = pageLayout(page);
  if (layout.kind !== 3) {
    throw new LanceError('CORRUPT_FILE', 'PackedStruct FullZip page has an inconsistent layout descriptor');
  }
  const decoded = await decodeFullZipVariablePackedStructPage(
    reader,
    columnIndex,
    pageIndex,
    page,
    fields,
    layout.value,
    nullableRoot,
    nullableLayers,
    expectedStructuralLayers,
  );
  return { numRows: decoded.numRows, layers: decoded.layers, items: decoded.items };
}

export async function* streamPackedStructColumnLevels(
  reader: LanceFileReader,
  columnIndex: number,
  fields: readonly LancePackedStructField[],
  nullableRoot: boolean,
  nullableLayers: readonly boolean[],
  expectedStructuralLayers?: readonly LanceRepDefLayer[],
): AsyncIterable<LancePrimitiveLevelPage> {
  if (reader.version.major !== 2 || reader.version.minor < 2 || reader.version.minor > 3) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'PackedStruct definition levels require Lance 2.2 or later');
  }
  const column = await reader.readColumn(columnIndex);
  for (let pageIndex = 0; pageIndex < column.pages.length; pageIndex += 1) {
    const page = column.pages[pageIndex]!;
    yield await decodePackedStructColumnLevelsPage(
      reader,
      columnIndex,
      pageIndex,
      page,
      fields,
      nullableRoot,
      nullableLayers,
      expectedStructuralLayers,
    );
  }
}
