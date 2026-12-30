import { LanceError } from '../../errors.js';
import type { LanceFileReader } from '../reader.js';
import type { LancePageMetadata } from '../column-metadata.js';
import { readProtoFields } from '../../protobuf/wire.js';
import {
  DenseFloatPage, type FixedSizeListPage, type LanceFixedSizeListDecodeOptions,
  type LanceFixedSizeListValue,
} from './types.js';
import { isListRepDefLayer, pageLayout } from './page-layout.js';
import { decodeMiniBlockPage } from './mini-block/page.js';
import { decodeConstantPageLevels } from './constant-page.js';
import { decodePlanarPrimitivePage } from './planar/page.js';
import { fullZipValueLayout } from './full-zip/layout.js';
import { decodeFullZipFixedSizeListPage } from './full-zip/fixed-size-list.js';
import { fullZipFlatScalarLayout, fullZipGeneralScalarLayout } from './full-zip/scalar.js';
import { decodeFullZipPerValueScalarPage } from './full-zip/scalar-page.js';
import { fixedSizeListLogicalType } from './fixed-size-list-shape.js';
import { decodeLegacyFixedSizeListEncoding } from './legacy/array.js';

export function materializeFixedSizeListPage(page: FixedSizeListPage): readonly LanceFixedSizeListValue[] {
  if (!(page instanceof DenseFloatPage)) return page;
  const rows = new Array<number[]>(page.length);
  for (let index = 0; index < rows.length; index += 1) rows[index] = page.row(index);
  return rows;
}

export async function decodeFixedSizeListPage(
  reader: LanceFileReader,
  columnIndex: number,
  pageIndex: number,
  page: LancePageMetadata,
  logicalType: string,
  options: LanceFixedSizeListDecodeOptions = {},
): Promise<readonly LanceFixedSizeListValue[]> {
  return materializeFixedSizeListPage(await readFixedSizeListPage(
    reader, columnIndex, pageIndex, page, logicalType, options,
  ));
}

export async function readFixedSizeListPage(
  reader: LanceFileReader,
  columnIndex: number,
  pageIndex: number,
  page: LancePageMetadata,
  logicalType: string,
  options: LanceFixedSizeListDecodeOptions = {},
): Promise<FixedSizeListPage> {
  const expected = fixedSizeListLogicalType(logicalType);
  if (reader.version.major !== 2 || reader.version.minor < 0 || reader.version.minor > 3) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'FixedSizeList columns currently support Lance 2.0–2.3 pages');
  }
  if (reader.version.minor === 3) {
    if (page.encoding.layout !== 'planar') {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Lance 2.3 FixedSizeList pages require planar sparse structure');
    }
    const expectedDimensions = [expected.dimension];
    let scalarType = expected.itemType;
    while (scalarType.startsWith('fixed_size_list:')) {
      const fixedSizeList = fixedSizeListLogicalType(scalarType);
      expectedDimensions.push(fixedSizeList.dimension);
      scalarType = fixedSizeList.itemType;
    }
    const decoded = await decodePlanarPrimitivePage(
      reader,
      columnIndex,
      pageIndex,
      page,
      logicalType,
    );
    const structure = decoded.sparseStructure;
    if (structure === undefined) {
      const valueDimensions = decoded.valueFixedSizeListDimensions ?? [];
      if (decoded.items.length !== Number(decoded.numRows) ||
        valueDimensions.length !== expectedDimensions.length ||
        valueDimensions.some((dimension, index) => dimension !== expectedDimensions[index])) {
        throw new LanceError('CORRUPT_FILE', 'Dense Lance 2.3 FixedSizeList values do not match the schema');
      }
      return decoded.items.map((item) => item.value === undefined ? null : item.value as LanceFixedSizeListValue);
    }
    if (structure.layers.some((layer) => layer.kind === 'list')) {
      throw new LanceError('CORRUPT_FILE', 'FixedSizeList page contains a variable-size List layer');
    }
    const firstFixedLayerIndex = structure.layers.findIndex((layer) => layer.kind === 'fixed_size_list');
    const fixedLayers = structure.layers.filter((layer) => layer.kind === 'fixed_size_list');
    const leadingLayerCount = firstFixedLayerIndex < 0 ? structure.layers.length : firstFixedLayerIndex;
    const leadingLayers = structure.layers.slice(0, leadingLayerCount);
    if (leadingLayers.some((layer) => layer.kind !== 'validity') ||
        options.outerValidityLayerCount !== undefined &&
          (!Number.isInteger(options.outerValidityLayerCount) || options.outerValidityLayerCount < 0 ||
            options.outerValidityLayerCount > leadingLayers.length)) {
      throw new LanceError('CORRUPT_FILE', 'Lance 2.3 FixedSizeList leading validity layers are invalid');
    }
    if (leadingLayers.some((layer) => layer.parentDomainSize !== structure.outerDomainSize ||
        layer.childDomainSize !== structure.outerDomainSize ||
        layer.valid.length !== structure.outerDomainSize)) {
      throw new LanceError('CORRUPT_FILE', 'Lance 2.3 FixedSizeList leading validity has an invalid row domain');
    }
    const fixedLayerEnd = firstFixedLayerIndex < 0
      ? structure.layers.length
      : firstFixedLayerIndex + fixedLayers.length;
    if (fixedLayers.some((layer, index) => structure.layers[firstFixedLayerIndex + index] !== layer)) {
      throw new LanceError('CORRUPT_FILE', 'Lance 2.3 FixedSizeList dimensions are not contiguous');
    }
    const trailingLayers = structure.layers.slice(fixedLayerEnd);
    if (trailingLayers.length > 1 || trailingLayers.some((layer) => layer.kind !== 'validity')) {
      throw new LanceError('CORRUPT_FILE', 'Lance 2.3 FixedSizeList terminal validity layers are invalid');
    }
    const actualDimensions = [
      ...fixedLayers.map((layer) => layer.dimension),
      ...(decoded.valueFixedSizeListDimensions ?? []),
    ];
    if (actualDimensions.length !== expectedDimensions.length ||
      actualDimensions.some((dimension, index) => dimension !== expectedDimensions[index])) {
      throw new LanceError('CORRUPT_FILE', 'Lance 2.3 FixedSizeList layers do not match the schema');
    }
    let leafValues: LanceFixedSizeListValue[] = decoded.items.map((item) =>
      item.value === undefined ? null : item.value as LanceFixedSizeListValue);
    const terminalValidity = trailingLayers[0];
    if (terminalValidity !== undefined &&
        (terminalValidity.parentDomainSize !== leafValues.length ||
          terminalValidity.childDomainSize !== leafValues.length ||
          terminalValidity.valid.length !== leafValues.length)) {
      throw new LanceError('CORRUPT_FILE', 'Lance 2.3 FixedSizeList terminal validity does not match the scalar item domain');
    }
    if (terminalValidity !== undefined) {
      const validity = terminalValidity;
      leafValues = leafValues.map((value, index) => validity.valid[index] ? value : null);
    }
    for (let layerIndex = fixedLayers.length - 1; layerIndex >= 0; layerIndex -= 1) {
      const fixedLayer = fixedLayers[layerIndex]!;
      if (fixedLayer.childDomainSize !== leafValues.length) {
        throw new LanceError('CORRUPT_FILE', 'Lance 2.3 FixedSizeList child domain does not match its values');
      }
      const parents: LanceFixedSizeListValue[] = new Array(fixedLayer.parentDomainSize);
      for (let parent = 0; parent < fixedLayer.parentDomainSize; parent += 1) {
        const start = parent * fixedLayer.dimension;
        const end = start + fixedLayer.dimension;
        if (end > leafValues.length) {
          throw new LanceError('CORRUPT_FILE', 'Lance 2.3 FixedSizeList child range is invalid');
        }
        parents[parent] = fixedLayer.valid[parent]
          ? leafValues.slice(start, end)
          : null;
      }
      leafValues = parents;
    }
    if (BigInt(leafValues.length) !== decoded.numRows || leafValues.length !== structure.outerDomainSize) {
      throw new LanceError('CORRUPT_FILE', 'Lance 2.3 FixedSizeList rows do not cover the outer domain');
    }
    const rowValidityLayers = leadingLayers.slice(options.outerValidityLayerCount ?? 0);
    if (rowValidityLayers.length > 0) {
      leafValues = leafValues.map((value, row) =>
        rowValidityLayers.every((validity) => validity.valid[row]) ? value : null);
    }
    return leafValues;
  }

  if (reader.version.minor === 0) {
    if (page.encoding.layout !== 'legacy-array' ||
      page.encoding.location.kind !== 'direct' || page.encoding.layoutPayload === undefined) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Lance 2.0 FixedSizeList page does not use a legacy array encoding');
    }
    return decodeLegacyFixedSizeListEncoding(
      reader, columnIndex, pageIndex, page.encoding.layoutPayload, logicalType, page.numRows,
    );
  }
  if (page.encoding.layout === 'constant') {
    const layout = pageLayout(page);
    if (layout.kind !== 2) {
      throw new LanceError('CORRUPT_FILE', 'Constant FixedSizeList page has an inconsistent layout descriptor');
    }
    const hasInlineValue = readProtoFields(layout.value).some((field) => field.number === 6);
    if (hasInlineValue || page.buffers.length === 1 || page.buffers.length === 3) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Non-null Constant FixedSizeList values are not supported');
    }
    const decoded = await decodeConstantPageLevels(
      reader, columnIndex, pageIndex, page, logicalType, layout.value,
    );
    if (decoded.layers.some(isListRepDefLayer) || !decoded.layers.includes(3) ||
        BigInt(decoded.items.length) !== page.numRows) {
      throw new LanceError('CORRUPT_FILE', 'Constant FixedSizeList page has invalid structural levels');
    }
    return decoded.items.map(() => null);
  }
  if (page.encoding.layout !== 'mini-block') {
    if (page.encoding.layout !== 'full-zip') {
      throw new LanceError('UNSUPPORTED_FEATURE', `Stable FixedSizeList page layout ${page.encoding.layout} is not supported`);
    }
    const stableLayout = pageLayout(page);
    if (stableLayout.kind !== 3) {
      throw new LanceError('CORRUPT_FILE', 'Full-zip FixedSizeList page has an inconsistent layout descriptor');
    }
    const generalLayout = fullZipGeneralScalarLayout(stableLayout.value, logicalType);
    if (generalLayout !== undefined) {
      const decoded = await decodeFullZipPerValueScalarPage(
        reader,
        columnIndex,
        pageIndex,
        page,
        logicalType,
        generalLayout,
        'fixed',
      );
      if (decoded.items.length !== Number(page.numRows)) {
        throw new LanceError('CORRUPT_FILE', 'FullZip General FixedSizeList values do not match the page row count');
      }
      return decoded.items.map((item) => {
        if (item.value === undefined || (item.value !== null && !Array.isArray(item.value))) {
          throw new LanceError('CORRUPT_FILE', 'FullZip General FixedSizeList page contains an invalid row');
        }
        return item.value as LanceFixedSizeListValue;
      });
    }
    const structuralLayout = fullZipFlatScalarLayout(stableLayout.value, logicalType);
    if (structuralLayout !== undefined) {
      const decoded = await decodeFullZipPerValueScalarPage(
        reader, columnIndex, pageIndex, page, logicalType, structuralLayout, 'flat',
      );
      if (structuralLayout.maxRepetition !== 0 || decoded.items.length !== Number(page.numRows)) {
        throw new LanceError('CORRUPT_FILE', 'FullZip FixedSizeList values do not match the page rows');
      }
      return decoded.items.map((item) => {
        // A null ancestor has no leaf value. Parent validity is decoded separately.
        if (item.value === undefined && item.definitionLevel > 0) return null;
        if (item.value === undefined || (item.value !== null && !Array.isArray(item.value))) {
          throw new LanceError('CORRUPT_FILE', 'FullZip FixedSizeList page contains an invalid row');
        }
        return item.value as LanceFixedSizeListValue;
      });
    }
    const fullZipLayout = fullZipValueLayout(stableLayout.value);
    return decodeFullZipFixedSizeListPage(
      reader, columnIndex, pageIndex, page, logicalType, fullZipLayout,
    );
  }
  const decoded = await decodeMiniBlockPage(reader, columnIndex, pageIndex, page, logicalType);
  if (decoded.layers.some(isListRepDefLayer)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'FixedSizeList scans cannot decode variable-list parent layers');
  }
  if (BigInt(decoded.items.length) !== page.numRows) {
    throw new LanceError('CORRUPT_FILE', 'FixedSizeList page values do not match its row count');
  }
  return decoded.items.map((item) => {
    if (item.value === undefined) {
      throw new LanceError('CORRUPT_FILE', 'FixedSizeList page contains an invisible row without a list layer');
    }
    if (item.value !== null && !Array.isArray(item.value)) {
      throw new LanceError('CORRUPT_FILE', 'FixedSizeList page contains a scalar value');
    }
    return item.value as LanceFixedSizeListValue;
  });
}

export async function* streamFixedSizeListColumn(
  reader: LanceFileReader,
  columnIndex: number,
  logicalType: string,
  options: LanceFixedSizeListDecodeOptions = {},
): AsyncIterable<LanceFixedSizeListValue> {
  fixedSizeListLogicalType(logicalType);
  if (reader.version.major !== 2 || reader.version.minor < 0 || reader.version.minor > 3) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'FixedSizeList columns currently support Lance 2.0–2.3 pages');
  }
  const column = await reader.readColumn(columnIndex);
  for (let pageIndex = 0; pageIndex < column.pages.length; pageIndex += 1) {
    yield* await decodeFixedSizeListPage(
      reader,
      columnIndex,
      pageIndex,
      column.pages[pageIndex]!,
      logicalType,
      options,
    );
  }
}
