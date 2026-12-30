import { LanceError } from '../../../errors.js';
import type { LanceFileReader } from '../../reader.js';
import type { LancePageMetadata } from '../../column-metadata.js';
import { asBytes, asInteger, readProtoFields } from '../../../protobuf/wire.js';
import { concatBytes, encodeProtoBytes, encodeProtoUint } from '../../../protobuf/writer.js';
import type {
  LancePackedStructField, LancePackedStructValue, LancePrimitiveLevelItem,
  LancePrimitiveLevelPage, LanceRepDefLayer, LanceSparseStructurePage,
} from '../types.js';
import { maxDefinitionLevel } from '../page-layout.js';
import { type PlanarPrimitiveLayout, parsePlanarPrimitiveLayout } from './layout.js';
import { planarEncodingVariant } from './encoding.js';
import { parsePlanarChunkedValuesLayout } from './chunked-layout.js';
import { decodePlanarChunkedScalarValues } from './chunks.js';
import { decodePlanarSparseStructure } from './sparse-structure.js';
import { fullZipControlWordBytes } from '../full-zip/layout.js';
import { decodeFullZipOffsets } from '../full-zip/offsets.js';
import { parsePlanarPackedStructEncoding } from './struct-layout.js';
import { decodePackedStructRow } from './struct-fields.js';

function validatePlanarPackedStructSparseStructure(
  structure: LanceSparseStructurePage,
  nullableLayers: readonly boolean[],
  expectedStructuralLayers: readonly LanceRepDefLayer[] | undefined,
): void {
  const validityLayers = structure.layers.filter((layer) => layer.kind === 'validity');
  const expectedValidityLayers = nullableLayers.filter(Boolean).length;
  if (expectedStructuralLayers === undefined) {
    if (validityLayers.filter((layer) => layer.valid.some((valid) => !valid)).length > expectedValidityLayers) {
      throw new LanceError('CORRUPT_FILE', 'Sparse PackedStruct validity layers do not match the schema path');
    }
    return;
  }

  let actualIndex = 0;
  const skipAllValidLayers = (): void => {
    while (structure.layers[actualIndex]?.kind === 'validity') {
      const layer = structure.layers[actualIndex]!;
      if (layer.kind !== 'validity' || layer.valid.some((valid) => !valid)) break;
      actualIndex += 1;
    }
  };
  const expectedLayers = [...expectedStructuralLayers].reverse();
  for (const [expectedIndex, expected] of expectedLayers.entries()) {
    const actual = structure.layers[actualIndex];
    if (expected === 1) {
      if (actual?.kind === 'validity' && actual.valid.every(Boolean)) actualIndex += 1;
    } else if (expected === 3) {
      let required = 1;
      for (const following of expectedLayers.slice(expectedIndex + 1)) {
        if (following === 2 || following === 4 || following === 5 || following === 6) break;
        if (following === 3) required += 1;
      }
      let available = 0;
      while (structure.layers[actualIndex + available]?.kind === 'validity') available += 1;
      while (available > required) {
        const extra = structure.layers[actualIndex]!;
        if (extra.kind !== 'validity' || extra.valid.some((valid) => !valid)) break;
        actualIndex += 1;
        available -= 1;
      }
      if (structure.layers[actualIndex]?.kind === 'validity') actualIndex += 1;
    } else if (expected === 2 || expected === 4) {
      skipAllValidLayers();
      const list = structure.layers[actualIndex];
      if (list?.kind !== 'list' || (expected === 2 && list.valid.some((valid) => !valid))) {
        throw new LanceError('CORRUPT_FILE', 'Sparse PackedStruct List layers do not match the schema path');
      }
      actualIndex += 1;
    } else if (expected === 5 || expected === 6) {
      skipAllValidLayers();
      const fixed = structure.layers[actualIndex];
      if (fixed?.kind !== 'fixed_size_list' || (expected === 5 && fixed.valid.some((valid) => !valid))) {
        throw new LanceError('CORRUPT_FILE', 'Sparse PackedStruct FixedSizeList layers do not match the schema path');
      }
      actualIndex += 1;
    } else if (expected !== 1) {
      throw new LanceError('CORRUPT_FILE', 'Sparse PackedStruct schema path has an unknown structural layer');
    }
  }
  skipAllValidLayers();
  if (actualIndex !== structure.layers.length) {
    throw new LanceError('CORRUPT_FILE', 'Sparse PackedStruct structure has extra schema layers');
  }
}

async function decodePlanarChunkedPackedStructPage(
  reader: LanceFileReader,
  columnIndex: number,
  pageIndex: number,
  page: LancePageMetadata,
  layout: PlanarPrimitiveLayout,
  fields: readonly LancePackedStructField[],
  nullableRoot: boolean,
): Promise<readonly (LancePackedStructValue | null)[]> {
  if (layout.structureKind !== 'dense' || layout.layers.length !== 1 ||
      (layout.layers[0] !== 1 && layout.layers[0] !== 3)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Chunked PackedStruct requires a single dense Struct layer');
  }
  const chunkFields = readProtoFields(layout.valueEncoding);
  const compressionFields = chunkFields.filter((field) => field.number === 1);
  if (compressionFields.length !== 1) {
    throw new LanceError('CORRUPT_FILE', 'Chunked PackedStruct must have one value encoding');
  }
  const compression = asBytes(compressionFields[0]!, 'Chunked PackedStruct compression');
  const packed = parsePlanarPackedStructEncoding(compression, fields);
  if (planarEncodingVariant(compression, 'Chunked PackedStruct compression').number !== 12 ||
      packed.fixedBitsPerValue === 0 || packed.fields.some((field) => field.kind !== 'fixed')) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Chunked PackedStruct requires fixed-width fields');
  }
  // PackedStruct mini-blocks store the concatenated fields as one flat value per row.
  const flat = encodeProtoBytes(1, encodeProtoUint(1, BigInt(packed.fixedBitsPerValue)));
  const flatLayout = concatBytes(chunkFields.map((field) =>
    field.number === 1 ? encodeProtoBytes(1, flat) : field.encoded));
  const byteType = `fixed_size_binary:${packed.fixedBitsPerValue / 8}`;
  const chunked = parsePlanarChunkedValuesLayout(flatLayout, byteType, 'dense');
  if (chunked.dictionary !== undefined || chunked.numItems !== page.numRows) {
    throw new LanceError('CORRUPT_FILE', 'Chunked PackedStruct counts do not match its rows');
  }
  const buffers = await reader.readPageBuffers(columnIndex, pageIndex);
  const decoded = await decodePlanarChunkedScalarValues(
    reader, chunked, byteType, chunked.numItems, buffers, layout.layers, page.numRows,
  );
  if (decoded.values.length !== Number(page.numRows) ||
      (decoded.definitions !== undefined && decoded.definitions.length !== decoded.values.length)) {
    throw new LanceError('CORRUPT_FILE', 'Chunked PackedStruct levels do not match its rows');
  }
  const values: Array<LancePackedStructValue | null> = [];
  for (let row = 0; row < decoded.values.length; row += 1) {
    const definition = decoded.definitions?.[row] ?? 0;
    if (definition !== 0) {
      if (definition !== 1 || !nullableRoot || layout.layers[0] !== 3) {
        throw new LanceError('CORRUPT_FILE', 'Chunked PackedStruct has an invalid null row');
      }
      values.push(null);
      continue;
    }
    const encoded = decoded.values[row];
    if (!(encoded instanceof Uint8Array)) {
      throw new LanceError('CORRUPT_FILE', 'Chunked PackedStruct row is not a fixed-width value');
    }
    values.push(await decodePackedStructRow(reader, fields, packed.fields, encoded, 'planar', page.numRows));
  }
  return values;
}

export async function decodePlanarPackedStructPage(
  reader: LanceFileReader,
  columnIndex: number,
  pageIndex: number,
  page: LancePageMetadata,
  fields: readonly LancePackedStructField[],
  nullableRoot: boolean,
  nullableLayers: readonly boolean[] = [nullableRoot],
  expectedStructuralLayers?: readonly LanceRepDefLayer[],
): Promise<readonly (LancePackedStructValue | null)[]> {
  if (reader.version.major !== 2 || reader.version.minor !== 3 ||
      page.encoding.location.kind !== 'direct' || page.encoding.layoutPayload === undefined) {
    throw new LanceError('CORRUPT_FILE', 'Planar PackedStruct page metadata is invalid');
  }
  if (page.numRows > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Planar PackedStruct page has too many rows for this runtime');
  }
  const layout = parsePlanarPrimitiveLayout(page.encoding.layoutPayload);
  if (layout.valueKind === 1) {
    return decodePlanarChunkedPackedStructPage(reader, columnIndex, pageIndex, page, layout, fields, nullableRoot);
  }
  if (layout.valueKind !== 2 ||
      (layout.structureKind === 'sparse' && layout.layers.length > 0) ||
      (layout.structureKind === 'dense' &&
        (layout.sparseStructuralLayers.length > 0 || layout.layers.length > 1 ||
          layout.layers.some((layer) => layer !== 1 && layer !== 3)))) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Planar PackedStruct values require a compatible row structure');
  }

  let compression: Uint8Array | undefined;
  let levels: Uint8Array | undefined;
  let bitsPerValue: bigint | undefined;
  let bitsPerOffset: bigint | undefined;
  let numItems: bigint | undefined;
  let numVisibleItems: bigint | undefined;
  for (const field of readProtoFields(layout.valueEncoding)) {
    if (field.number === 1) compression = asBytes(field, 'Planar PackedStruct compression');
    else if (field.number === 2) levels = asBytes(field, 'Planar PackedStruct dense levels');
    else if (field.number === 3) bitsPerValue = asInteger(field, 'Planar PackedStruct value width');
    else if (field.number === 4) bitsPerOffset = asInteger(field, 'Planar PackedStruct offset width');
    else if (field.number === 5) numItems = asInteger(field, 'Planar PackedStruct item count');
    else if (field.number === 6) numVisibleItems = asInteger(field, 'Planar PackedStruct visible item count');
  }
  if (compression === undefined || numItems === undefined || numVisibleItems === undefined ||
      (bitsPerValue === undefined) === (bitsPerOffset === undefined)) {
    throw new LanceError('CORRUPT_FILE', 'Planar PackedStruct value descriptor is incomplete or has inconsistent counts');
  }
  if (layout.structureKind === 'sparse') {
    if (levels !== undefined) {
      throw new LanceError('CORRUPT_FILE', 'Sparse Planar PackedStruct values cannot contain dense levels');
    }
  } else {
    let bitsRepetition = 0n;
    let bitsDefinition = 0n;
    if (levels !== undefined) {
      for (const field of readProtoFields(levels)) {
        if (field.number === 1) bitsRepetition = asInteger(field, 'Planar PackedStruct repetition width');
        else if (field.number === 2) bitsDefinition = asInteger(field, 'Planar PackedStruct definition width');
      }
    }
    const expectedDefinitionBits = maxDefinitionLevel(layout.layers) === 0
      ? 0
      : Math.ceil(Math.log2(maxDefinitionLevel(layout.layers) + 1));
    if (bitsRepetition !== 0n || bitsDefinition !== BigInt(expectedDefinitionBits)) {
      throw new LanceError('CORRUPT_FILE', 'Planar PackedStruct dense levels do not match its Struct row layer');
    }
  }

  const packed = parsePlanarPackedStructEncoding(compression, fields);
  if (bitsPerValue !== undefined) {
    if (bitsPerValue > 0xffff_ffffn || packed.fields.some((field) => field.kind !== 'fixed') ||
        bitsPerValue !== BigInt(packed.fixedBitsPerValue)) {
      throw new LanceError('CORRUPT_FILE', 'Planar PackedStruct fixed width does not match its child fields');
    }
  } else if ((bitsPerOffset !== 32n && bitsPerOffset !== 64n) ||
      planarEncodingVariant(compression, 'Planar PackedStruct compression').number !== 13) {
    throw new LanceError('CORRUPT_FILE', 'Planar PackedStruct variable row width is invalid');
  }

  const expectedBufferCount = bitsPerOffset === undefined ? 1 : 2;
  const buffers = await reader.readPageBuffers(columnIndex, pageIndex);
  const rowCount = Number(page.numRows);
  let rootValidity = new Array<boolean>(rowCount).fill(true);
  let storedRowPositions = Array.from({ length: rowCount }, (_, row) => row);
  let structuralBuffersConsumed = 0;
  let sparseTerminalDomainSize = rowCount;
  if (layout.structureKind === 'sparse') {
    const decodedStructure = await decodePlanarSparseStructure(
      reader,
      layout.sparseStructuralLayers,
      page.numRows,
      buffers,
      expectedBufferCount,
    );
    if (decodedStructure.structure.outerDomainSize !== rowCount ||
        decodedStructure.structure.layers.length !== layout.sparseStructuralLayers.length) {
      throw new LanceError('CORRUPT_FILE', 'Sparse PackedStruct structure does not match the page row domain');
    }
    structuralBuffersConsumed = decodedStructure.buffersConsumed;
    sparseTerminalDomainSize = decodedStructure.structure.terminalDomainSize;
    storedRowPositions = [...decodedStructure.materializedTerminalPositions];
    validatePlanarPackedStructSparseStructure(
      decodedStructure.structure,
      nullableLayers,
      expectedStructuralLayers,
    );
  }
  if (buffers.length !== expectedBufferCount + structuralBuffersConsumed) {
    throw new LanceError('CORRUPT_FILE', 'Planar PackedStruct page has missing or extra structural buffers');
  }
  const materializedCount = BigInt(storedRowPositions.length);
  if (layout.structureKind === 'sparse') {
    if (numItems !== materializedCount || numVisibleItems !== materializedCount) {
      throw new LanceError('CORRUPT_FILE', 'Sparse PackedStruct counts do not match its valid row slots');
    }
  } else if (numItems !== page.numRows || numVisibleItems !== page.numRows) {
    throw new LanceError('CORRUPT_FILE', 'Dense PackedStruct counts do not match the page row count');
  }

  const maxDefinition = BigInt(maxDefinitionLevel(layout.layers));
  let bitsDefinition = 0;
  if (levels !== undefined) {
    for (const field of readProtoFields(levels)) {
      if (field.number === 2) bitsDefinition = Number(asInteger(field, 'Planar PackedStruct definition width'));
    }
  }
  const controlWordBytes = fullZipControlWordBytes(bitsDefinition);
  const definitionMask = bitsDefinition === 0 ? 0n : (1n << BigInt(bitsDefinition)) - 1n;
  const readDefinition = (view: DataView, offset: number): number => {
    let controlWord = 0n;
    if (controlWordBytes === 1) controlWord = BigInt(view.getUint8(offset));
    else if (controlWordBytes === 2) controlWord = BigInt(view.getUint16(offset, true));
    else if (controlWordBytes === 4) controlWord = BigInt(view.getUint32(offset, true));
    const definition = Number(controlWord & definitionMask);
    if ((controlWord >> BigInt(bitsDefinition)) !== 0n || BigInt(definition) > maxDefinition ||
        (definition > 0 && (layout.layers[0] !== 3 || definition !== 1))) {
      throw new LanceError('CORRUPT_FILE', 'PackedStruct control word has an invalid definition level');
    }
    if (definition > 0 && !nullableRoot) {
      throw new LanceError('CORRUPT_FILE', 'Non-nullable PackedStruct root contains a null row');
    }
    return definition;
  };
  const valueDomainSize = layout.structureKind === 'sparse' ? sparseTerminalDomainSize : rowCount;
  const values: Array<LancePackedStructValue | null> = new Array(valueDomainSize).fill(null);
  const decodeRow = (encoded: Uint8Array, visibleRows: bigint): Promise<LancePackedStructValue> =>
    decodePackedStructRow(reader, fields, packed.fields, encoded, 'planar', visibleRows);

  if (bitsPerValue !== undefined) {
    const bytesPerRow = packed.fixedBitsPerValue / 8;
    const valueRowCount = layout.structureKind === 'sparse' ? storedRowPositions.length : rowCount;
    const expectedLength = valueRowCount * (bytesPerRow + controlWordBytes);
    const legacyPaddedLength = valueRowCount * (bytesPerRow + 1);
    if (!Number.isSafeInteger(expectedLength) || !Number.isSafeInteger(legacyPaddedLength) ||
        (buffers[0]!.byteLength !== expectedLength &&
          !(layout.structureKind === 'dense' && controlWordBytes === 0 && bytesPerRow > 0 &&
            buffers[0]!.byteLength === legacyPaddedLength))) {
      throw new LanceError('CORRUPT_FILE', 'Planar PackedStruct fixed-width buffer does not match its row count');
    }
    const legacyRowPadding = buffers[0]!.byteLength === legacyPaddedLength &&
      legacyPaddedLength !== expectedLength ? 1 : 0;
    const denseDefinitions: number[] = [];
    let offset = 0;
    for (let row = 0; row < valueRowCount; row += 1) {
      if (legacyRowPadding !== 0) {
        if (buffers[0]![offset] !== 0) {
          throw new LanceError('CORRUPT_FILE', 'Planar PackedStruct row padding must be zero');
        }
        offset += 1;
      }
      const definition = layout.structureKind === 'dense'
        ? readDefinition(new DataView(buffers[0]!.buffer, buffers[0]!.byteOffset, buffers[0]!.byteLength), offset)
        : 0;
      if (controlWordBytes > 0 && layout.structureKind === 'dense') offset += controlWordBytes;
      denseDefinitions.push(definition);
      if (offset + bytesPerRow > buffers[0]!.byteLength) {
        throw new LanceError('CORRUPT_FILE', 'Planar PackedStruct fixed-width row extends past its data buffer');
      }
      offset += bytesPerRow;
    }
    if (offset !== buffers[0]!.byteLength) {
      throw new LanceError('CORRUPT_FILE', 'Planar PackedStruct fixed-width buffer has unclaimed bytes');
    }
    const visibleRows = layout.structureKind === 'sparse'
      ? materializedCount
      : BigInt(denseDefinitions.filter((definition) => definition === 0).length);
    offset = 0;
    for (let index = 0; index < valueRowCount; index += 1) {
      if (legacyRowPadding !== 0) offset += 1;
      if (layout.structureKind === 'dense' && controlWordBytes > 0) offset += controlWordBytes;
      const encoded = buffers[0]!.subarray(offset, offset + bytesPerRow);
      offset += bytesPerRow;
      const definition = denseDefinitions[index] ?? 0;
      if (definition === 0) {
        const value = await decodeRow(encoded, visibleRows);
        values[storedRowPositions[index]!] = value;
        if (layout.structureKind === 'dense') rootValidity[index] = true;
      } else if (layout.structureKind === 'dense') {
        rootValidity[index] = false;
      }
    }
    return values;
  }

  const bitsPerLength = Number(bitsPerOffset!);
  const prefixBytes = bitsPerLength / 8;
  const data = buffers[0]!;
  const valueRowCount = layout.structureKind === 'sparse' ? storedRowPositions.length : rowCount;
  const rowOffsets = decodeFullZipOffsets(buffers[1]!, BigInt(valueRowCount), data.byteLength);
  const view = new DataView(data.buffer, data.byteOffset, data.byteLength);
  const denseDefinitions: number[] = [];
  const rowPayloads: Array<{ readonly start: number; readonly end: number } | undefined> = [];
  let offset = 0;
  for (let row = 0; row < valueRowCount; row += 1) {
    if (BigInt(offset) !== rowOffsets[row] || offset + controlWordBytes > data.byteLength) {
      throw new LanceError('CORRUPT_FILE', 'Planar PackedStruct row index does not match its length prefix');
    }
    const definition = layout.structureKind === 'dense'
      ? readDefinition(view, offset)
      : 0;
    if (layout.structureKind === 'dense') offset += controlWordBytes;
    denseDefinitions.push(definition);
    if (definition > 0) {
      if (offset !== Number(rowOffsets[row + 1])) {
        throw new LanceError('CORRUPT_FILE', 'Null PackedStruct row contains value bytes');
      }
      rowPayloads.push(undefined);
      continue;
    }
    if (offset + prefixBytes > Number(rowOffsets[row + 1]) || offset + prefixBytes > data.byteLength) {
      throw new LanceError('CORRUPT_FILE', 'Planar PackedStruct row length prefix is truncated');
    }
    const rowLength = bitsPerLength === 32
      ? BigInt(view.getUint32(offset, true))
      : view.getBigUint64(offset, true);
    offset += prefixBytes;
    const rowEnd = Number(rowOffsets[row + 1]);
    const remainingLength = rowEnd - offset;
    if (rowLength > BigInt(Number.MAX_SAFE_INTEGER) ||
        (rowLength !== BigInt(remainingLength) && rowLength !== BigInt(rowEnd - Number(rowOffsets[row])))) {
      throw new LanceError('CORRUPT_FILE', 'Planar PackedStruct row length does not match its row index');
    }
    rowPayloads.push({ start: offset, end: rowEnd });
    offset = rowEnd;
  }
  if (offset !== data.byteLength) {
    throw new LanceError('CORRUPT_FILE', 'Planar PackedStruct page contains unclaimed data bytes');
  }
  const visibleRows = layout.structureKind === 'sparse'
    ? materializedCount
    : BigInt(denseDefinitions.filter((definition) => definition === 0).length);
  for (let index = 0; index < rowPayloads.length; index += 1) {
    const payload = rowPayloads[index];
    if (payload === undefined) {
      if (layout.structureKind === 'dense') rootValidity[index] = false;
      continue;
    }
    const value = await decodeRow(data.subarray(payload.start, payload.end), visibleRows);
    values[storedRowPositions[index]!] = value;
    if (layout.structureKind === 'dense') rootValidity[index] = true;
  }
  return values;
}

export async function decodePlanarPackedStructColumnLevelsPageValues(
  reader: LanceFileReader,
  columnIndex: number,
  pageIndex: number,
  page: LancePageMetadata,
  fields: readonly LancePackedStructField[],
  nullableRoot: boolean,
  nullableLayers: readonly boolean[],
  expectedStructuralLayers?: readonly LanceRepDefLayer[],
): Promise<LancePrimitiveLevelPage> {
  if (page.encoding.layoutPayload === undefined) {
    throw new LanceError('CORRUPT_FILE', 'Planar PackedStruct page has no layout payload');
  }
  const layout = parsePlanarPrimitiveLayout(page.encoding.layoutPayload);
  if (layout.structureKind !== 'sparse' || (layout.valueKind !== 2 && layout.valueKind !== 4)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'PackedStruct level scans require sparse Planar values');
  }
  let valueBufferCount = 0;
  if (layout.valueKind === 2) {
    let bitsPerOffset: bigint | undefined;
    for (const field of readProtoFields(layout.valueEncoding)) {
      if (field.number === 4) bitsPerOffset = asInteger(field, 'Planar PackedStruct offset width');
    }
    valueBufferCount = bitsPerOffset === undefined ? 1 : 2;
  }
  const decodedValues = layout.valueKind === 2
    ? await decodePlanarPackedStructPage(
      reader,
      columnIndex,
      pageIndex,
      page,
      fields,
      nullableRoot,
      nullableLayers,
      expectedStructuralLayers,
    )
    : [];
  const buffers = await reader.readPageBuffers(columnIndex, pageIndex);
  const decodedStructure = await decodePlanarSparseStructure(
    reader,
    layout.sparseStructuralLayers,
    page.numRows,
    buffers,
    valueBufferCount,
  );
  if (decodedStructure.structure.outerDomainSize !== Number(page.numRows) ||
      decodedStructure.structure.layers.length !== layout.sparseStructuralLayers.length ||
      buffers.length !== valueBufferCount + decodedStructure.buffersConsumed) {
    throw new LanceError('CORRUPT_FILE', 'Sparse PackedStruct structure buffers do not match the page layout');
  }
  validatePlanarPackedStructSparseStructure(
    decodedStructure.structure,
    nullableLayers,
    expectedStructuralLayers,
  );
  if (layout.valueKind === 4 && decodedStructure.materializedTerminalPositions.length !== 0) {
    throw new LanceError('CORRUPT_FILE', 'Sparse PackedStruct None values contain materialized descriptors');
  }
  if (layout.valueKind === 2 && decodedValues.length < decodedStructure.structure.terminalDomainSize) {
    throw new LanceError('CORRUPT_FILE', 'PackedStruct values do not cover the sparse terminal domain');
  }
  const items = Array.from(
    { length: decodedStructure.structure.terminalDomainSize },
    (_, index): LancePrimitiveLevelItem => {
      const value = decodedValues[index] ?? null;
      if (decodedStructure.materializedTerminalPositions.includes(index) &&
          (value === null || typeof value !== 'object' || value instanceof Uint8Array || Array.isArray(value))) {
        throw new LanceError('CORRUPT_FILE', 'Sparse PackedStruct materialized slot has no Struct value');
      }
      return { repetitionLevel: 0, definitionLevel: 0, value };
    },
  );
  return {
    numRows: page.numRows,
    layers: [],
    items,
    sparseStructure: decodedStructure.structure,
  };
}
