import { LanceError } from '../../../errors.js';
import type { LanceFileReader } from '../../reader.js';
import type { LancePageMetadata } from '../../column-metadata.js';
import { asBytes, asInteger, readProtoFields } from '../../../protobuf/wire.js';
import { decodeLanceGenericUnsignedBlock } from '../../generic-unsigned.js';
import { decodeScalar, isVariableWidthType, primitiveBitWidth, variableOffsetBits } from '../scalar.js';
import type {
  LanceFixedSizeListValue, LancePrimitiveLevelItem, LancePrimitiveLevelPage,
  LancePrimitiveValue,
} from '../types.js';
import {
  type PlanarChunkedValuesLayout, type PlanarIndexedValuesLayout, type PlanarPrimitiveLayout,
  type PlanarValueFixedSizeListLayer, type PlanarZippedCompressionLayout,
  parsePlanarIndexedValuesLayout, parsePlanarZippedCompression,
  planarZippedHasShiftedFixedSizeListLeaf,
} from './layout.js';
import { parsePlanarChunkedValuesLayout } from './chunked-layout.js';
import {
  decodePlanarPerValueConstantScalar, decodePlanarScalar, decodePlanarVariableItems,
} from './scalar.js';
import { decodePlanarChunkedScalarValues } from './chunks.js';
import {
  decodePlanarFixedLengthVariableItems, planarHasRangeVariableOffset,
  validatePlanarVariableScalarEncoding,
} from './variable.js';
import { decodePlanarGeneralZippedItems, decodePlanarZippedFixedRow } from './zipped.js';
import {
  decodePlanarSparseStructure, sparsePlanarLeafLogicalType,
  validatePlanarFixedSizeListDimensions,
} from './sparse-structure.js';

async function decodeSparsePlanarStructuredPage(
  reader: LanceFileReader,
  columnIndex: number,
  pageIndex: number,
  page: LancePageMetadata,
  logicalType: string,
  layout: PlanarPrimitiveLayout,
): Promise<LancePrimitiveLevelPage> {
  const scalarType = sparsePlanarLeafLogicalType(logicalType);
  let valueBufferCount = 0;
  let chunkedLayout: PlanarChunkedValuesLayout | undefined;
  let indexedLayout: PlanarIndexedValuesLayout | undefined;
  let zippedEncoding: Uint8Array | undefined;
  let zippedCompression: PlanarZippedCompressionLayout | undefined;
  let zippedBits: number | undefined;
  let zippedOffsetBits: number | undefined;
  let zippedItems: bigint | undefined;
  let zippedVisibleItems: bigint | undefined;
  let constantValue: LancePrimitiveValue | undefined;
  let valueFixedSizeListLayers: readonly PlanarValueFixedSizeListLayer[] = [];

  if (layout.valueKind === 1) {
    chunkedLayout = parsePlanarChunkedValuesLayout(layout.valueEncoding, scalarType, 'sparse');
    valueFixedSizeListLayers = chunkedLayout.dictionary?.fixedSizeListLayers ?? chunkedLayout.fixedSizeListLayers;
    valueBufferCount = 2 + (chunkedLayout.dictionary === undefined ? 0 : 1);
  } else if (layout.valueKind === 2) {
    let levelsPresent = false;
    for (const field of readProtoFields(layout.valueEncoding)) {
      if (field.number === 1) zippedEncoding = asBytes(field, 'sparse planar zipped compression');
      else if (field.number === 2) levelsPresent = true;
      else if (field.number === 3) zippedBits = Number(asInteger(field, 'sparse planar value width'));
      else if (field.number === 4) zippedOffsetBits = Number(asInteger(field, 'sparse planar offset width'));
      else if (field.number === 5) zippedItems = asInteger(field, 'sparse planar item count');
      else if (field.number === 6) zippedVisibleItems = asInteger(field, 'sparse planar visible item count');
    }
    if (levelsPresent || zippedEncoding === undefined ||
      (zippedBits === undefined) === (zippedOffsetBits === undefined) ||
      zippedItems === undefined || zippedVisibleItems === undefined) {
      throw new LanceError('CORRUPT_FILE', 'Sparse planar zipped descriptor is incomplete or dense');
    }
    if (zippedBits !== undefined && (!Number.isSafeInteger(zippedBits) || zippedBits < 0)) {
      throw new LanceError('CORRUPT_FILE', 'Sparse planar zipped value width is invalid');
    }
    zippedCompression = parsePlanarZippedCompression(
      zippedEncoding,
      'sparse planar zipped compression',
      scalarType,
    );
    valueFixedSizeListLayers = zippedCompression.fixedSizeListLayers;
    if (valueFixedSizeListLayers.length > 0 && isVariableWidthType(scalarType)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Planar FixedSizeList values require fixed-width child values');
    }
    if (zippedOffsetBits === undefined && planarZippedHasShiftedFixedSizeListLeaf(zippedCompression)) {
      throw new LanceError('CORRUPT_FILE', 'Planar Zipped ShiftedBitpacking FixedSizeList values require offset addressing');
    }
    if (zippedOffsetBits !== undefined) {
      if (zippedOffsetBits !== 32 && zippedOffsetBits !== 64) {
        throw new LanceError('CORRUPT_FILE', 'Sparse planar zipped offset width must be 32 or 64 bits');
      }
      if (zippedCompression.generalCompressions.length === 0) {
        const shiftedFixedSizeList = planarZippedHasShiftedFixedSizeListLeaf(zippedCompression);
        if (!shiftedFixedSizeList && (valueFixedSizeListLayers.length > 0 ||
          !isVariableWidthType(scalarType) || zippedOffsetBits !== variableOffsetBits(scalarType))) {
          throw new LanceError('CORRUPT_FILE', 'Sparse planar offset width does not match the variable-width field');
        }
      }
      valueBufferCount = 2;
    } else {
      valueBufferCount = 1;
    }
  } else if (layout.valueKind === 3) {
    if (isVariableWidthType(scalarType)) {
      throw new LanceError('CORRUPT_FILE', 'Sparse planar Constant values must use a fixed-width scalar type');
    }
    let scalarBytes: Uint8Array | undefined;
    for (const field of readProtoFields(layout.valueEncoding)) {
      if (field.number === 1) scalarBytes = asBytes(field, 'sparse planar constant scalar');
    }
    if (scalarBytes === undefined) {
      throw new LanceError('CORRUPT_FILE', 'Sparse planar Constant has no scalar value');
    }
    constantValue = decodePlanarScalar(scalarBytes, scalarType);
  } else if (layout.valueKind === 5) {
    indexedLayout = parsePlanarIndexedValuesLayout(layout.valueEncoding, scalarType);
    valueBufferCount = 3;
  }

  const buffers = await reader.readPageBuffers(columnIndex, pageIndex);
  if (buffers.length < valueBufferCount) {
    throw new LanceError('CORRUPT_FILE', 'Sparse planar value buffer is missing');
  }
  const decodedStructure = await decodePlanarSparseStructure(
    reader,
    layout.sparseStructuralLayers,
    page.numRows,
    buffers,
    valueBufferCount,
  );
  if (buffers.length !== valueBufferCount + decodedStructure.buffersConsumed) {
    throw new LanceError('CORRUPT_FILE', 'Sparse planar page has missing or extra structural buffers');
  }
  const valueFixedSizeListDimensions = validatePlanarFixedSizeListDimensions(
    logicalType,
    decodedStructure.structure.layers,
    valueFixedSizeListLayers,
    layout.valueKind === 4 && decodedStructure.materializedTerminalPositions.length === 0,
  );
  const terminalCount = decodedStructure.structure.terminalDomainSize;
  const materializedPositions = decodedStructure.materializedTerminalPositions;
  const materializedCount = BigInt(materializedPositions.length);
  const terminalValues = new Array<LancePrimitiveValue | LanceFixedSizeListValue>(terminalCount).fill(null);

  if (chunkedLayout !== undefined) {
    const storedCount = chunkedLayout.numItems === 0n ? BigInt(terminalCount) : chunkedLayout.numItems;
    if (chunkedLayout.numItems !== 0n &&
        (storedCount !== materializedCount || storedCount >= BigInt(terminalCount))) {
      throw new LanceError('CORRUPT_FILE', 'Sparse Planar Chunked item count does not match its materialized slots');
    }
    const decoded = await decodePlanarChunkedScalarValues(
      reader,
      chunkedLayout,
      scalarType,
      storedCount,
      buffers.slice(0, valueBufferCount),
    );
    if (BigInt(decoded.values.length) !== storedCount || decoded.definitions !== undefined) {
      throw new LanceError('CORRUPT_FILE', 'Sparse Planar Chunked values do not match the terminal slot domain');
    }
    for (let index = 0; index < materializedPositions.length; index += 1) {
      const position = materializedPositions[index]!;
      terminalValues[position] = decoded.values[chunkedLayout.numItems === 0n ? position : index]!;
    }
  } else if (layout.valueKind === 2) {
    if (zippedItems !== materializedCount || zippedVisibleItems !== materializedCount) {
      throw new LanceError('CORRUPT_FILE', 'Sparse planar zipped counts do not match materialized leaf slots');
    }
    let decodedValues: readonly (LancePrimitiveValue | LanceFixedSizeListValue)[];
    const generalVariableRange = isVariableWidthType(scalarType) &&
      zippedCompression!.generalCompressions.length > 0 &&
      planarHasRangeVariableOffset(zippedCompression!.leafCompression);
    const shiftedFixedSizeListOffset = zippedOffsetBits !== undefined &&
      planarZippedHasShiftedFixedSizeListLeaf(zippedCompression!);
    if ((zippedCompression!.generalCompressions.length > 0 &&
      (!isVariableWidthType(scalarType) || generalVariableRange)) || shiftedFixedSizeListOffset) {
      if (zippedBits !== undefined || zippedOffsetBits === undefined) {
        throw new LanceError('CORRUPT_FILE', 'Sparse planar variable-width frames require offset addressing');
      }
      const bitsPerOffset = zippedOffsetBits as 32 | 64;
      decodedValues = await decodePlanarGeneralZippedItems(
        reader,
        scalarType,
        zippedCompression!,
        bitsPerOffset,
        materializedCount,
        buffers.slice(0, 2),
      );
    } else if (zippedOffsetBits !== undefined) {
      if (valueFixedSizeListLayers.length > 0) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Planar FixedSizeList values do not support variable-width zipped frames');
      }
      if (zippedBits !== undefined) {
        throw new LanceError('CORRUPT_FILE', 'Sparse planar variable values use fixed-width addressing');
      }
      if (zippedOffsetBits !== 32 && zippedOffsetBits !== 64) {
        throw new LanceError('CORRUPT_FILE', 'Sparse planar offset width does not match the variable-width field');
      }
      const bitsPerOffset: 32 | 64 = zippedOffsetBits;
      if (bitsPerOffset !== variableOffsetBits(scalarType)) {
        throw new LanceError('CORRUPT_FILE', 'Sparse planar offset width does not match the variable-width field');
      }
      validatePlanarVariableScalarEncoding(zippedEncoding!, scalarType);
      decodedValues = await decodePlanarVariableItems(
        reader,
        scalarType,
        zippedEncoding!,
        bitsPerOffset,
        materializedCount,
        buffers.slice(0, 2),
      );
    } else {
      if (zippedOffsetBits !== undefined || zippedBits === undefined) {
        throw new LanceError('CORRUPT_FILE', 'Sparse planar fixed-width values have invalid addressing');
      }
      if (valueFixedSizeListLayers.length > 0) {
        if (!Number.isSafeInteger(zippedBits) || zippedBits <= 0 || zippedBits % 8 !== 0) {
          throw new LanceError('CORRUPT_FILE', 'Sparse planar FixedSizeList zipped width is invalid');
        }
        const frameByteLength = zippedBits / 8;
        const expectedLength = materializedCount * BigInt(frameByteLength);
        if (expectedLength > BigInt(Number.MAX_SAFE_INTEGER) ||
          BigInt(buffers[0]!.byteLength) !== expectedLength) {
          throw new LanceError('CORRUPT_FILE', 'Sparse planar FixedSizeList frames do not match their row count');
        }
        decodedValues = Array.from({ length: materializedPositions.length }, (_, index) =>
          decodePlanarZippedFixedRow(
            buffers[0]!.subarray(index * frameByteLength, (index + 1) * frameByteLength),
            scalarType,
            zippedCompression!,
          ));
      } else if (isVariableWidthType(scalarType) && zippedBits !== 0) {
        decodedValues = decodePlanarFixedLengthVariableItems(
          zippedEncoding!,
          scalarType,
          BigInt(zippedBits),
          materializedCount,
          buffers[0]!,
        );
      } else if (zippedBits === 0) {
        if (materializedCount === 0n) {
          throw new LanceError('CORRUPT_FILE', 'Sparse planar per-value Constant requires materialized values');
        }
        const scalar = decodePlanarPerValueConstantScalar(
          zippedCompression!.leafCompression,
          scalarType,
          materializedCount,
        );
        if (buffers[0]!.byteLength !== 0) {
          throw new LanceError('CORRUPT_FILE', 'Sparse planar zero-width values must have an empty value buffer');
        }
        decodedValues = Array.from({ length: materializedPositions.length }, () =>
          scalar instanceof Uint8Array ? scalar.slice() : scalar);
      } else {
        const expectedBits = scalarType === 'bool' ? 8 : primitiveBitWidth(scalarType);
        if (zippedBits !== expectedBits || expectedBits % 8 !== 0) {
          throw new LanceError('CORRUPT_FILE', 'Sparse planar zipped width does not match the primitive type');
        }
        const variants = readProtoFields(zippedCompression!.leafCompression)
          .filter((field) => field.number >= 1 && field.number <= 20);
        if (variants.length !== 1 || variants[0]!.number !== 1) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'Sparse planar zipped values must use plain Flat encoding');
        }
        let flatBits: bigint | undefined;
        let hasDataCompression = false;
        for (const field of readProtoFields(asBytes(variants[0]!, 'sparse planar Flat encoding'))) {
          if (field.number === 1) flatBits = asInteger(field, 'sparse planar Flat width');
          else if (field.number === 2) hasDataCompression = true;
        }
        if (hasDataCompression) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'Sparse planar Flat buffer compression is not supported');
        }
        if (flatBits !== BigInt(expectedBits)) {
          throw new LanceError('CORRUPT_FILE', 'Sparse planar Flat width does not match the primitive type');
        }
        const payload = buffers[0]!;
        const valueWidth = expectedBits / 8;
        const expectedLength = materializedCount * BigInt(valueWidth);
        if (expectedLength > BigInt(Number.MAX_SAFE_INTEGER) ||
          BigInt(payload.byteLength) !== expectedLength) {
          throw new LanceError('CORRUPT_FILE', 'Sparse planar value buffer length does not match materialized leaf slots');
        }
        decodedValues = Array.from({ length: materializedPositions.length }, (_, index) =>
          decodeScalar(payload, index * valueWidth, scalarType));
      }
    }
    if (decodedValues.length !== materializedPositions.length) {
      throw new LanceError('CORRUPT_FILE', 'Sparse planar zipped values do not match materialized leaf slots');
    }
    for (let index = 0; index < materializedPositions.length; index += 1) {
      const value = decodedValues[index]!;
      terminalValues[materializedPositions[index]!] = value instanceof Uint8Array ? value.slice() : value;
    }
  } else if (indexedLayout !== undefined) {
    const materializedTerminalPositionSet = new Set(materializedPositions);
    const decodedIndices = await decodeLanceGenericUnsignedBlock(
      reader,
      indexedLayout.indicesEncoding,
      BigInt(terminalCount),
      32,
      buffers.slice(0, valueBufferCount),
    );
    if (decodedIndices.values.length !== terminalCount || decodedIndices.buffersConsumed > 1) {
      throw new LanceError('CORRUPT_FILE', 'Planar Indexed index count does not match terminal slots');
    }
    let indexBufferCount = decodedIndices.buffersConsumed;
    if (indexBufferCount === 0) {
      if (buffers[0]!.byteLength !== 0) {
        throw new LanceError('CORRUPT_FILE', 'Planar Indexed metadata-only indices require an empty buffer slot');
      }
      indexBufferCount = 1;
    }
    const itemValues = await decodePlanarVariableItems(
      reader,
      scalarType,
      indexedLayout.itemsCompression,
      indexedLayout.bitsPerOffset,
      indexedLayout.itemCount,
      buffers.slice(indexBufferCount, indexBufferCount + 2),
    );
    const maxOffset = variableOffsetBits(scalarType) === 32
      ? 0x7fff_ffffn
      : 0x7fff_ffff_ffff_ffffn;
    let totalValueBytes = 0n;
    for (let index = 0; index < decodedIndices.values.length; index += 1) {
      const itemIndex = decodedIndices.values[index]!;
      if (itemIndex >= indexedLayout.itemCount) {
        throw new LanceError('CORRUPT_FILE', 'Planar Indexed index is outside the dictionary item table');
      }
      if (!materializedTerminalPositionSet.has(index)) continue;
      const value = itemValues[Number(itemIndex)]!;
      totalValueBytes += BigInt(typeof value === 'string'
        ? new TextEncoder().encode(value).byteLength
        : (value as Uint8Array).byteLength);
      if (totalValueBytes > maxOffset) {
        throw new LanceError('CORRUPT_FILE', 'Planar Indexed values exceed the Arrow offset limit');
      }
      terminalValues[index] = value instanceof Uint8Array ? value.slice() : value;
    }
  } else if (layout.valueKind === 3) {
    if (materializedCount === 0n) {
      throw new LanceError('CORRUPT_FILE', 'Sparse planar Constant requires at least one materialized value');
    }
    for (const position of materializedPositions) {
      terminalValues[position] = constantValue instanceof Uint8Array
        ? constantValue.slice()
        : constantValue!;
    }
  } else if (layout.valueKind === 4) {
    if (materializedCount !== 0n) {
      throw new LanceError('CORRUPT_FILE', 'Sparse planar None requires no materialized leaf values');
    }
  }

  const items = terminalValues.map((value): LancePrimitiveLevelItem => ({
    repetitionLevel: 0,
    definitionLevel: 0,
    value,
  }));
  return {
    numRows: BigInt(decodedStructure.structure.outerDomainSize),
    layers: [],
    items,
    sparseStructure: decodedStructure.structure,
    ...(valueFixedSizeListDimensions.length === 0 ? {} : { valueFixedSizeListDimensions }),
  };
}

export async function decodeSparsePlanarPrimitivePage(
  reader: LanceFileReader,
  columnIndex: number,
  pageIndex: number,
  page: LancePageMetadata,
  logicalType: string,
  layout: PlanarPrimitiveLayout,
): Promise<LancePrimitiveLevelPage> {
  const decoded = await decodeSparsePlanarStructuredPage(
    reader,
    columnIndex,
    pageIndex,
    page,
    logicalType,
    layout,
  );
  if (layout.sparseStructuralLayers.length === 0 && !logicalType.startsWith('fixed_size_list:')) {
    return { numRows: decoded.numRows, layers: decoded.layers, items: decoded.items };
  }
  return decoded;
}
