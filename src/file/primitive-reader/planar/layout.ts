import { LanceError } from '../../../errors.js';
import type { LancePageMetadata } from '../../column-metadata.js';
import { asBytes, asInteger, readPackedVarints, readProtoFields } from '../../../protobuf/wire.js';
import { parseLanceBufferCompression, type LanceBufferCompression } from '../../compression.js';
import { isVariableWidthType, primitiveBitWidth, variableOffsetBits } from '../scalar.js';
import type { LancePrimitiveValue, LanceRepDefLayer } from '../types.js';
import { planarEncodingVariant } from './encoding.js';
import { validatePlanarVariableScalarEncoding } from './variable.js';
import { sparsePlanarLeafLogicalType } from './sparse-structure.js';
import { parseFsstSymbolTable } from '../fsst.js';

export interface PlanarPrimitiveLayout {
  readonly structureKind: 'dense' | 'sparse';
  readonly layers: readonly LanceRepDefLayer[];
  readonly sparseStructuralLayers: readonly PlanarSparseStructuralLayer[];
  readonly valueKind: 1 | 2 | 3 | 4 | 5;
  readonly valueEncoding: Uint8Array;
}

export interface PlanarChunkedValuesLayout {
  readonly compression: Uint8Array;
  readonly dictionary: {
    readonly compression: Uint8Array;
    readonly numItems: bigint;
    readonly fixedSizeListLayers: readonly PlanarValueFixedSizeListLayer[];
  } | undefined;
  readonly chunkCompressions: readonly LanceBufferCompression[];
  readonly valueCompression: Uint8Array;
  readonly valueKind:
    | 'flat'
    | 'variable'
    | 'byte-stream-split'
    | 'inline-bitpacked'
    | 'out-of-line-bitpacked'
    | 'integer-bitpacked'
    | 'shifted-bitpacked'
    | 'rle'
    | 'alp'
    | 'pcodec'
    | 'constant'
    | 'null-constant';
  readonly repetitionEncoding: Uint8Array | undefined;
  readonly definitionEncoding: Uint8Array | undefined;
  readonly repetitionIndexEncoding: Uint8Array | undefined;
  readonly repetitionIndexDepth: bigint;
  readonly numBuffers: number;
  readonly numItems: bigint;
  readonly offsetEncoding: Uint8Array | undefined;
  readonly offsetBits: 32 | 64 | undefined;
  readonly valueBits: number | undefined;
  readonly packedBits: number | undefined;
  readonly trailingZeroBits: number | undefined;
  readonly rleRunLengthBits: 8 | 16 | 32 | undefined;
  readonly rleValuesCompression: LanceBufferCompression | undefined;
  readonly rleRunLengthsCompression: LanceBufferCompression | undefined;
  readonly fsstTable: ReturnType<typeof parseFsstSymbolTable> | undefined;
  readonly fixedSizeListLayers: readonly PlanarValueFixedSizeListLayer[];
  readonly fixedSizeListValidityBuffers: number;
  readonly constantValue: LancePrimitiveValue | undefined;
}

export interface PlanarValueFixedSizeListLayer {
  readonly dimension: number;
  readonly hasValidity: boolean;
}

export interface PlanarZippedCompressionLayout {
  readonly generalCompressions: readonly LanceBufferCompression[];
  readonly fixedSizeListLayers: readonly PlanarValueFixedSizeListLayer[];
  readonly leafCompression: Uint8Array;
  readonly axisDelta: { readonly axisLength: number; readonly innerStride: number } | undefined;
}

export interface PlanarIndexedValuesLayout {
  readonly indicesEncoding: Uint8Array;
  readonly itemsCompression: Uint8Array;
  readonly itemCount: bigint;
  readonly bitsPerOffset: 32 | 64;
}

export interface PlanarSparseValidityLayer {
  readonly meaning: 1 | 2;
  readonly positionsEncoding: Uint8Array;
  readonly numPositions: bigint;
}

export type PlanarSparseStructuralLayer =
  | { readonly kind: 'validity'; readonly validity: PlanarSparseValidityLayer }
  | {
    readonly kind: 'list';
    readonly numChildSlots: bigint;
    readonly nonEmptyPositions: Uint8Array;
    readonly numNonEmptyPositions: bigint;
    readonly counts: Uint8Array;
    readonly validity: PlanarSparseValidityLayer | undefined;
  }
  | {
    readonly kind: 'fixed_size_list';
    readonly dimension: bigint;
    readonly validity: PlanarSparseValidityLayer | undefined;
  };

function parsePlanarSparseValidityLayer(bytes: Uint8Array): PlanarSparseValidityLayer {
  let meaning: bigint | undefined;
  let positionsEncoding: Uint8Array | undefined;
  let numPositions = 0n;
  for (const field of readProtoFields(bytes)) {
    if (field.number === 1) meaning = asInteger(field, 'sparse validity meaning');
    else if (field.number === 2) positionsEncoding = asBytes(field, 'sparse validity positions');
    else if (field.number === 3) numPositions = asInteger(field, 'sparse validity position count');
  }
  if ((meaning !== 1n && meaning !== 2n) || positionsEncoding === undefined) {
    throw new LanceError('CORRUPT_FILE', 'Sparse validity descriptor is incomplete or invalid');
  }
  return { meaning: Number(meaning) as 1 | 2, positionsEncoding, numPositions };
}

export function parsePlanarPrimitiveLayout(bytes: Uint8Array): PlanarPrimitiveLayout {
  const fields = readProtoFields(bytes);
  const structures = fields.filter((field) => field.number === 1);
  const valuePlanes = fields.filter((field) => field.number === 2);
  if (structures.length !== 1 || valuePlanes.length !== 1) {
    throw new LanceError('CORRUPT_FILE', 'Planar page must contain exactly one structure and value plane');
  }

  const structureCodecs = readProtoFields(asBytes(structures[0]!, 'planar structural plane'))
    .filter((field) => field.number === 1 || field.number === 2);
  if (structureCodecs.length !== 1) {
    throw new LanceError('CORRUPT_FILE', 'Planar structural plane must contain exactly one codec');
  }
  const layers: LanceRepDefLayer[] = [];
  const sparseStructuralLayers: PlanarSparseStructuralLayer[] = [];
  if (structureCodecs[0]!.number === 1) {
    for (const field of readProtoFields(asBytes(structureCodecs[0]!, 'dense structural plane'))) {
      if (field.number !== 1) continue;
      const values = field.wireType === 0
        ? [asInteger(field, 'dense structural layer')]
        : field.wireType === 2
          ? readPackedVarints(asBytes(field, 'packed dense structural layers'))
          : (() => { throw new LanceError('CORRUPT_FILE', 'Dense structural layer has an invalid wire type'); })();
      for (const layer of values) {
        if (layer < 1n || layer > 6n) {
          throw new LanceError('CORRUPT_FILE', 'Planar page has an unknown dense structural layer');
        }
        layers.push(Number(layer) as LanceRepDefLayer);
      }
    }
  } else {
    for (const layerField of readProtoFields(asBytes(structureCodecs[0]!, 'sparse structural plane'))) {
      if (layerField.number !== 1) continue;
      const variants = readProtoFields(asBytes(layerField, 'sparse structural layer'))
        .filter((field) => field.number >= 1 && field.number <= 3);
      if (variants.length !== 1) {
        throw new LanceError('CORRUPT_FILE', 'Sparse structural layer must contain exactly one layer variant');
      }
      const variant = variants[0]!;
      const value = asBytes(variant, 'sparse structural layer payload');
      if (variant.number === 1) {
        const validity = parsePlanarSparseValidityLayer(value);
        sparseStructuralLayers.push({ kind: 'validity', validity });
      } else if (variant.number === 2) {
        let numChildSlots = 0n;
        let nonEmptyPositions: Uint8Array | undefined;
        let numNonEmptyPositions = 0n;
        let counts: Uint8Array | undefined;
        let validity: PlanarSparseValidityLayer | undefined;
        for (const field of readProtoFields(value)) {
          if (field.number === 1) numChildSlots = asInteger(field, 'sparse list child-slot count');
          else if (field.number === 2) nonEmptyPositions = asBytes(field, 'sparse list non-empty positions');
          else if (field.number === 3) numNonEmptyPositions = asInteger(field, 'sparse list non-empty count');
          else if (field.number === 4) counts = asBytes(field, 'sparse list counts');
          else if (field.number === 5) {
            validity = parsePlanarSparseValidityLayer(asBytes(field, 'sparse list validity'));
          }
        }
        if (nonEmptyPositions === undefined || counts === undefined) {
          throw new LanceError('CORRUPT_FILE', 'Sparse List descriptor is incomplete');
        }
        sparseStructuralLayers.push({
          kind: 'list',
          numChildSlots,
          nonEmptyPositions,
          numNonEmptyPositions,
          counts,
          validity,
        });
      } else {
        let dimension: bigint | undefined;
        let validity: PlanarSparseValidityLayer | undefined;
        for (const field of readProtoFields(value)) {
          if (field.number === 1) dimension = asInteger(field, 'sparse FixedSizeList dimension');
          else if (field.number === 2) {
            validity = parsePlanarSparseValidityLayer(asBytes(field, 'sparse FixedSizeList validity'));
          }
        }
        if (dimension === undefined || dimension === 0n) {
          throw new LanceError('CORRUPT_FILE', 'Sparse FixedSizeList descriptor has an invalid dimension');
        }
        sparseStructuralLayers.push({ kind: 'fixed_size_list', dimension, validity });
      }
    }
  }

  const valueCodecs = readProtoFields(asBytes(valuePlanes[0]!, 'planar value plane'))
    .filter((field) => field.number >= 1 && field.number <= 5);
  if (valueCodecs.length !== 1) {
    throw new LanceError('CORRUPT_FILE', 'Planar value plane must contain exactly one codec');
  }
  if (valueCodecs[0]!.number !== 1 && valueCodecs[0]!.number !== 2 && valueCodecs[0]!.number !== 3 &&
    valueCodecs[0]!.number !== 4 && valueCodecs[0]!.number !== 5) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Planar page uses an unsupported value-plane codec');
  }
  return {
    structureKind: structureCodecs[0]!.number === 1 ? 'dense' : 'sparse',
    layers,
    sparseStructuralLayers,
    valueKind: valueCodecs[0]!.number,
    valueEncoding: asBytes(valueCodecs[0]!, 'planar primitive value encoding'),
  };
}

export function lancePageLogicalRowCount(page: LancePageMetadata): bigint {
  if (page.encoding.layout !== 'planar' || page.encoding.layoutPayload === undefined) return page.numRows;
  const layout = parsePlanarPrimitiveLayout(page.encoding.layoutPayload);
  if (layout.structureKind !== 'sparse') return page.numRows;
  const scale = layout.sparseStructuralLayers.reduce(
    (product, layer) => layer.kind === 'fixed_size_list' ? product * layer.dimension : product,
    1n,
  );
  if (scale <= 0n || page.numRows % scale !== 0n) {
    throw new LanceError('CORRUPT_FILE', 'Sparse FixedSizeList dimensions do not divide the page row count');
  }
  return page.numRows / scale;
}

export function parsePlanarValueFixedSizeListCompression(
  compression: Uint8Array,
  label: string,
): { readonly layers: readonly PlanarValueFixedSizeListLayer[]; readonly values: Uint8Array } {
  const layers: PlanarValueFixedSizeListLayer[] = [];
  let values = compression;
  for (let depth = 0; depth < 8; depth += 1) {
    const variant = planarEncodingVariant(values, label);
    if (variant.number !== 11) return { layers, values };
    let dimension: bigint | undefined;
    let hasValidity = false;
    let childEncoding: Uint8Array | undefined;
    for (const field of readProtoFields(variant.value)) {
      if (field.number === 1) dimension = asInteger(field, 'FixedSizeList value dimension');
      else if (field.number === 2) childEncoding = asBytes(field, 'FixedSizeList child value encoding');
      else if (field.number === 3) hasValidity = asInteger(field, 'FixedSizeList child validity flag') !== 0n;
    }
    if (dimension === undefined || dimension === 0n ||
      dimension > BigInt(Number.MAX_SAFE_INTEGER) || childEncoding === undefined) {
      throw new LanceError('CORRUPT_FILE', 'Planar FixedSizeList value descriptor is incomplete');
    }
    layers.push({ dimension: Number(dimension), hasValidity });
    values = childEncoding;
    if (depth === 7 && planarEncodingVariant(values, label).number === 11) {
      throw new LanceError('CORRUPT_FILE', 'Planar FixedSizeList value descriptor is too deeply nested');
    }
  }
  throw new LanceError('CORRUPT_FILE', 'Planar FixedSizeList value descriptor is too deeply nested');
}

export function parsePlanarZippedCompression(
  compression: Uint8Array,
  label: string,
  logicalType: string,
): PlanarZippedCompressionLayout {
  const generalCompressions: LanceBufferCompression[] = [];
  let values = compression;
  for (let depth = 0; depth < 8; depth += 1) {
    const variant = planarEncodingVariant(values, label);
    if (variant.number !== 10) break;
    let bufferCompression: Uint8Array | undefined;
    let innerValues: Uint8Array | undefined;
    for (const field of readProtoFields(variant.value)) {
      if (field.number === 1) bufferCompression = asBytes(field, `${label} General compression`);
      else if (field.number === 3) innerValues = asBytes(field, `${label} General values`);
    }
    if (bufferCompression === undefined || innerValues === undefined) {
      throw new LanceError('CORRUPT_FILE', `${label} General descriptor is incomplete`);
    }
    generalCompressions.push(parseLanceBufferCompression(bufferCompression, `${label} General`));
    values = innerValues;
    if (depth === 7 && planarEncodingVariant(values, label).number === 10) {
      throw new LanceError('CORRUPT_FILE', `${label} General encoding is too deeply nested`);
    }
  }

  let axisDelta: PlanarZippedCompressionLayout['axisDelta'] = undefined;
  const root = planarEncodingVariant(values, label);
  if (root.number === 16) {
    let axisValues: Uint8Array | undefined;
    let axisLength: bigint | undefined;
    let innerStride: bigint | undefined;
    for (const field of readProtoFields(root.value)) {
      if (field.number === 1) axisValues = asBytes(field, `${label} AxisDelta values`);
      else if (field.number === 2) axisLength = asInteger(field, `${label} AxisDelta axis length`);
      else if (field.number === 3) innerStride = asInteger(field, `${label} AxisDelta inner stride`);
    }
    if (axisValues === undefined || axisLength === undefined || axisLength === 0n ||
      innerStride === undefined || innerStride === 0n ||
      axisLength > BigInt(Number.MAX_SAFE_INTEGER) || innerStride > BigInt(Number.MAX_SAFE_INTEGER)) {
      throw new LanceError('CORRUPT_FILE', `${label} AxisDelta descriptor is incomplete or invalid`);
    }
    const fixedSizeListCompression = parsePlanarValueFixedSizeListCompression(axisValues, label);
    const scalarType = sparsePlanarLeafLogicalType(logicalType);
    const dimensions = fixedSizeListCompression.layers;
    if (dimensions.length === 0 || dimensions.some((layer) => layer.hasValidity) ||
      isVariableWidthType(scalarType) ||
      !['int8', 'uint8', 'int16', 'uint16', 'int32', 'uint32', 'int64', 'uint64'].includes(scalarType)) {
      throw new LanceError('CORRUPT_FILE', `${label} AxisDelta requires a fixed-size integer tensor without child validity`);
    }
    const leaf = planarEncodingVariant(fixedSizeListCompression.values, `${label} AxisDelta leaf`);
    let leafBits: bigint | undefined;
    let hasDataCompression = false;
    if (leaf.number === 1) {
      for (const field of readProtoFields(leaf.value)) {
        if (field.number === 1) leafBits = asInteger(field, `${label} AxisDelta Flat width`);
        else if (field.number === 2) hasDataCompression = true;
      }
    }
    if (leaf.number !== 1 || hasDataCompression ||
      leafBits !== BigInt(primitiveBitWidth(scalarType))) {
      throw new LanceError('CORRUPT_FILE', `${label} AxisDelta leaf must be plain Flat of the integer element width`);
    }
    const elementCount = dimensions.reduce((count, layer) => count * BigInt(layer.dimension), 1n);
    const spanLength = axisLength * innerStride;
    if (elementCount > BigInt(Number.MAX_SAFE_INTEGER) || spanLength > elementCount ||
      elementCount % spanLength !== 0n) {
      throw new LanceError('CORRUPT_FILE', `${label} AxisDelta span does not divide the tensor element count`);
    }
    axisDelta = { axisLength: Number(axisLength), innerStride: Number(innerStride) };
    values = fixedSizeListCompression.values;

    return {
      generalCompressions,
      fixedSizeListLayers: dimensions,
      leafCompression: values,
      axisDelta,
    };
  }

  const fixedSizeListCompression = parsePlanarValueFixedSizeListCompression(values, label);
  if (generalCompressions.length > 0 && fixedSizeListCompression.layers.length > 0 &&
    planarEncodingVariant(fixedSizeListCompression.values, label).number === 20) {
    throw new LanceError('CORRUPT_FILE', 'Planar General cannot wrap a ShiftedBitpacking FixedSizeList value');
  }
  return {
    generalCompressions,
    fixedSizeListLayers: fixedSizeListCompression.layers,
    leafCompression: fixedSizeListCompression.values,
    axisDelta,
  };
}

export function planarZippedHasShiftedFixedSizeListLeaf(
  compression: PlanarZippedCompressionLayout,
): boolean {
  return compression.fixedSizeListLayers.length > 0 &&
    planarEncodingVariant(compression.leafCompression, 'Planar Zipped FixedSizeList leaf codec').number === 20;
}

export function parsePlanarShiftedBitpackingDescriptor(
  bytes: Uint8Array,
  logicalType: string,
): { readonly widthBits: 16 | 32 | 64; readonly packedBits: number; readonly trailingZeroBits: number } {
  if (isVariableWidthType(logicalType)) {
    throw new LanceError('CORRUPT_FILE', 'Planar ShiftedBitpacking requires a fixed-width leaf type');
  }
  let bits: bigint | undefined;
  let packedBits: bigint | undefined;
  let trailingZeroBits: bigint | undefined;
  for (const field of readProtoFields(bytes)) {
    if (field.number === 1) bits = asInteger(field, 'planar ShiftedBitpacking value width');
    else if (field.number === 2) packedBits = asInteger(field, 'planar ShiftedBitpacking packed width');
    else if (field.number === 3) trailingZeroBits = asInteger(field, 'planar ShiftedBitpacking trailing-zero width');
  }
  const expectedBits = primitiveBitWidth(logicalType);
  if ((expectedBits !== 16 && expectedBits !== 32 && expectedBits !== 64) ||
    bits !== BigInt(expectedBits) || packedBits === undefined || packedBits < 1n ||
    trailingZeroBits === undefined || trailingZeroBits < 1n ||
    trailingZeroBits + packedBits > BigInt(expectedBits)) {
    throw new LanceError('CORRUPT_FILE', 'Planar ShiftedBitpacking descriptor does not match its fixed-width leaf');
  }
  return {
    widthBits: expectedBits,
    packedBits: Number(packedBits),
    trailingZeroBits: Number(trailingZeroBits),
  };
}

export function parsePlanarIndexedValuesLayout(
  bytes: Uint8Array,
  logicalType: string,
): PlanarIndexedValuesLayout {
  if (!isVariableWidthType(logicalType)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Planar Indexed values require a string or binary leaf');
  }
  let indicesEncoding: Uint8Array | undefined;
  let itemsBytes: Uint8Array | undefined;
  for (const field of readProtoFields(bytes)) {
    if (field.number === 1) indicesEncoding = asBytes(field, 'planar Indexed indices encoding');
    else if (field.number === 2) itemsBytes = asBytes(field, 'planar Indexed items');
  }
  if (indicesEncoding === undefined || itemsBytes === undefined) {
    throw new LanceError('CORRUPT_FILE', 'Planar Indexed descriptor is incomplete');
  }

  let itemsCompression: Uint8Array | undefined;
  let levelsPresent = false;
  let bitsPerValue: bigint | undefined;
  let bitsPerOffset: bigint | undefined;
  let itemCount: bigint | undefined;
  let visibleItemCount: bigint | undefined;
  for (const field of readProtoFields(itemsBytes)) {
    if (field.number === 1) itemsCompression = asBytes(field, 'planar Indexed item compression');
    else if (field.number === 2) levelsPresent = true;
    else if (field.number === 3) bitsPerValue = asInteger(field, 'planar Indexed item value width');
    else if (field.number === 4) bitsPerOffset = asInteger(field, 'planar Indexed item offset width');
    else if (field.number === 5) itemCount = asInteger(field, 'planar Indexed item count');
    else if (field.number === 6) visibleItemCount = asInteger(field, 'planar Indexed visible item count');
  }
  const expectedOffsetBits = variableOffsetBits(logicalType);
  if (itemsCompression === undefined || levelsPresent || bitsPerValue !== undefined ||
    bitsPerOffset !== BigInt(expectedOffsetBits) || itemCount === undefined || itemCount === 0n ||
    visibleItemCount !== itemCount) {
    throw new LanceError('CORRUPT_FILE', 'Planar Indexed items must be variable-width zipped values without levels');
  }
  validatePlanarVariableScalarEncoding(itemsCompression, logicalType);
  return {
    indicesEncoding,
    itemsCompression,
    itemCount,
    bitsPerOffset: expectedOffsetBits,
  };
}

export function assertPlanarPrimitiveLayers(layers: readonly LanceRepDefLayer[]): void {
  if (layers.length === 0 || (layers[0] !== 1 && layers[0] !== 3) ||
      layers.some((layer) => ![1, 2, 3, 4, 5, 6].includes(layer))) {
    throw new LanceError('CORRUPT_FILE', 'Planar dense primitive layers are empty or invalid');
  }
}
