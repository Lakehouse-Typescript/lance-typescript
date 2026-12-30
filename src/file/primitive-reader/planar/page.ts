import { LanceError } from '../../../errors.js';
import type { LanceFileReader } from '../../reader.js';
import type { LancePageMetadata } from '../../column-metadata.js';
import { asBytes, asInteger, readProtoFields } from '../../../protobuf/wire.js';
import {
  decodeScalar, isVariableWidthType, primitiveBitWidth, primitiveByteWidth,
  variableOffsetBits,
} from '../scalar.js';
import type {
  LancePackedStructField, LancePrimitiveLevelItem, LancePrimitiveLevelPage,
  LancePrimitiveValue,
} from '../types.js';
import {
  flatCompression, isListRepDefLayer, maxDefinitionLevel, maxVisibleDefinitionLevel,
} from '../page-layout.js';
import {
  assertPlanarPrimitiveLayers, parsePlanarPrimitiveLayout, parsePlanarZippedCompression,
  planarZippedHasShiftedFixedSizeListLeaf,
} from './layout.js';
import { planarEncodingVariant } from './encoding.js';
import { parsePlanarChunkedValuesLayout } from './chunked-layout.js';
import { decodePlanarPerValueConstantScalar, decodePlanarScalar } from './scalar.js';
import { decodePlanarChunkedScalarValues } from './chunks.js';
import {
  decodePlanarFixedLengthVariableScalar, planarFixedLengthVariableByteLength,
  planarHasRangeVariableOffset, planarRangeVariableByteLength,
  validatePlanarVariableScalarEncoding,
} from './variable.js';
import { decodePlanarGeneralZippedFrame, decodePlanarZippedFixedRow } from './zipped.js';
import {
  sparsePlanarLeafLogicalType, validatePlanarFixedSizeListDimensions,
} from './sparse-structure.js';
import { decodeSparsePlanarPrimitivePage } from './sparse-page.js';
import { decodePlanarDenseZippedEvents } from './dense-zip.js';
import { type VariablePackedStructFieldEncoding, fullZipControlWordBytes } from '../full-zip/layout.js';
import { decodeVariablePackedField } from '../full-zip/variable-field.js';
import { decodeFullZipOffsets } from '../full-zip/offsets.js';

export async function decodePlanarPrimitivePage(
  reader: LanceFileReader,
  columnIndex: number,
  pageIndex: number,
  page: LancePageMetadata,
  logicalType: string,
): Promise<LancePrimitiveLevelPage> {
  if (reader.version.major !== 2 || reader.version.minor !== 3) {
    throw new LanceError('CORRUPT_FILE', 'Planar page metadata requires Lance file version 2.3');
  }
  if (page.encoding.location.kind !== 'direct' || page.encoding.layoutPayload === undefined) {
    throw new LanceError('CORRUPT_FILE', 'Planar page must use inline encoding metadata');
  }
  if (page.numRows > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Planar page has too many rows for this runtime');
  }

  const layout = parsePlanarPrimitiveLayout(page.encoding.layoutPayload);
  if (logicalType === 'null') {
    const rowCount = reader.materializedPageRowCount(page.numRows, 'Planar Null page');
    if (layout.structureKind === 'sparse') {
      if (layout.valueKind !== 4) {
        throw new LanceError('CORRUPT_FILE', 'Planar Null fields require a None value plane');
      }
      return decodeSparsePlanarPrimitivePage(
        reader,
        columnIndex,
        pageIndex,
        page,
        logicalType,
        layout,
      );
    }
    if (layout.structureKind !== 'dense' || layout.layers.length !== 0 ||
        layout.valueKind !== 4 || layout.valueEncoding.byteLength !== 0 || page.buffers.length !== 0) {
      throw new LanceError('CORRUPT_FILE', 'Planar Null fields require a dense None page without buffers');
    }
    return {
      numRows: page.numRows,
      layers: [],
      items: Array.from({ length: rowCount }, (): LancePrimitiveLevelItem => ({
        repetitionLevel: 0,
        definitionLevel: 0,
        value: null,
      })),
    };
  }
  if (layout.structureKind === 'sparse') {
    return decodeSparsePlanarPrimitivePage(
      reader,
      columnIndex,
      pageIndex,
      page,
      logicalType,
      layout,
    );
  }
  if (layout.valueKind === 5) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Planar Indexed values require sparse structure');
  }
  assertPlanarPrimitiveLayers(layout.layers);
  if (layout.valueKind === 1) {
    const scalarType = sparsePlanarLeafLogicalType(logicalType);
    const chunkedLayout = parsePlanarChunkedValuesLayout(layout.valueEncoding, scalarType, 'dense');
    const expectedBuffers = 2 + (chunkedLayout.dictionary === undefined ? 0 : 1) +
      Number(chunkedLayout.repetitionIndexDepth > 0n);
    const hasLists = layout.layers.some(isListRepDefLayer);
    if ((!hasLists && chunkedLayout.numItems !== page.numRows) || page.buffers.length !== expectedBuffers) {
      throw new LanceError('CORRUPT_FILE', 'Dense Planar Chunked counts or page buffers do not match its structure');
    }
    const valueFixedSizeListDimensions = validatePlanarFixedSizeListDimensions(
      logicalType,
      [],
      chunkedLayout.dictionary?.fixedSizeListLayers ?? chunkedLayout.fixedSizeListLayers,
    );
    const buffers = await reader.readPageBuffers(columnIndex, pageIndex);
    const decoded = await decodePlanarChunkedScalarValues(
      reader,
      chunkedLayout,
      scalarType,
      chunkedLayout.numItems,
      buffers,
      layout.layers,
      page.numRows,
    );
    const eventCount = Math.max(
      decoded.repetitions?.length ?? 0,
      decoded.definitions?.length ?? 0,
      Number(chunkedLayout.numItems),
    );
    if (!hasLists && BigInt(eventCount) !== page.numRows) {
      throw new LanceError('CORRUPT_FILE', 'Dense Planar Chunked levels do not match the page row count');
    }
    const repetitions = decoded.repetitions ?? new Array<number>(eventCount).fill(0);
    const definitions = decoded.definitions ?? new Array<number>(eventCount).fill(0);
    if (repetitions.length !== eventCount || definitions.length !== eventCount ||
        decoded.values.length !== Number(chunkedLayout.numItems)) {
      throw new LanceError('CORRUPT_FILE', 'Dense Planar Chunked levels do not match their value slots');
    }
    const maxVisibleDefinition = maxVisibleDefinitionLevel(layout.layers);
    const items: LancePrimitiveLevelItem[] = [];
    let visibleIndex = 0;
    for (let event = 0; event < eventCount; event += 1) {
      const definition = definitions[event]!;
      let value: LancePrimitiveLevelItem['value'];
      if (definition <= maxVisibleDefinition) {
        value = decoded.values[visibleIndex++];
        if (layout.layers[0] === 3 && definition === 1) value = null;
      }
      items.push({
        repetitionLevel: repetitions[event]!,
        definitionLevel: definition,
        value,
      });
    }
    if (visibleIndex !== decoded.values.length) {
      throw new LanceError('CORRUPT_FILE', 'Dense Planar Chunked values do not match their visible level slots');
    }
    return {
      numRows: page.numRows,
      layers: layout.layers,
      items,
      ...(valueFixedSizeListDimensions.length === 0 ? {} : { valueFixedSizeListDimensions }),
    };
  }
  if (layout.valueKind === 4) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Dense planar None values are not supported for primitive scalars');
  }
  if (layout.valueKind === 3) {
    if (isVariableWidthType(logicalType)) {
      throw new LanceError('CORRUPT_FILE', 'Planar Constant values must use a fixed-width scalar type');
    }
    if (layout.layers.some((layer) => layer === 3)) {
      throw new LanceError('CORRUPT_FILE', 'Planar Constant pages require all-valid structure');
    }
    let scalar: Uint8Array | undefined;
    for (const field of readProtoFields(layout.valueEncoding)) {
      if (field.number === 1) scalar = asBytes(field, 'planar constant scalar');
    }
    if (scalar === undefined) {
      throw new LanceError('CORRUPT_FILE', 'Planar constant page has no scalar value');
    }
    if (page.buffers.length !== 0) {
      throw new LanceError('CORRUPT_FILE', 'Planar constant page must not have value buffers');
    }
    const rowCount = reader.materializedPageRowCount(page.numRows, 'Planar Constant page');
    const value = decodePlanarScalar(scalar, logicalType);
    const items = Array.from({ length: rowCount }, (): LancePrimitiveLevelItem => ({
      repetitionLevel: 0,
      definitionLevel: 0,
      value,
    }));
    return { numRows: page.numRows, layers: layout.layers, items };
  }

  let compression: Uint8Array | undefined;
  let levels: Uint8Array | undefined;
  let bitsPerValue: bigint | undefined;
  let bitsPerOffset: bigint | undefined;
  let numItems: bigint | undefined;
  let numVisibleItems: bigint | undefined;
  for (const field of readProtoFields(layout.valueEncoding)) {
    if (field.number === 1) compression = asBytes(field, 'planar zipped compression');
    else if (field.number === 2) levels = asBytes(field, 'planar dense zip levels');
    else if (field.number === 3) bitsPerValue = asInteger(field, 'planar zipped value width');
    else if (field.number === 4) bitsPerOffset = asInteger(field, 'planar zipped offset width');
    else if (field.number === 5) numItems = asInteger(field, 'planar zipped item count');
    else if (field.number === 6) numVisibleItems = asInteger(field, 'planar zipped visible item count');
  }
  if (compression === undefined || numItems === undefined || numVisibleItems === undefined ||
    (bitsPerValue === undefined) === (bitsPerOffset === undefined)) {
    throw new LanceError('CORRUPT_FILE', 'Planar zipped page descriptor is incomplete or has ambiguous addressing');
  }
  let bitsRepetition = 0n;
  let bitsDefinition = 0n;
  if (levels !== undefined) {
    for (const field of readProtoFields(levels)) {
      if (field.number === 1) bitsRepetition = asInteger(field, 'planar repetition level width');
      else if (field.number === 2) bitsDefinition = asInteger(field, 'planar definition level width');
    }
  }
  const maxRepetitionLevelValue = layout.layers.filter(isListRepDefLayer).length;
  const expectedRepetitionBits = maxRepetitionLevelValue === 0
    ? 0
    : Math.ceil(Math.log2(maxRepetitionLevelValue + 1));
  if (bitsRepetition !== BigInt(expectedRepetitionBits)) {
    throw new LanceError('CORRUPT_FILE', 'Planar repetition width does not match its structural layers');
  }
  const maxDefinitionLevelValue = maxDefinitionLevel(layout.layers);
  const expectedDefinitionBits = maxDefinitionLevelValue === 0
    ? 0
    : Math.ceil(Math.log2(maxDefinitionLevelValue + 1));
  if (bitsDefinition !== BigInt(expectedDefinitionBits)) {
    throw new LanceError('CORRUPT_FILE', 'Planar definition width does not match its structural layers');
  }
  if (numVisibleItems > numItems ||
      (bitsRepetition === 0n && (numItems !== page.numRows || numVisibleItems !== page.numRows))) {
    throw new LanceError('CORRUPT_FILE', 'Planar zipped item counts do not match the page row count');
  }

  const zippedValueEncoding = compression;
  const zippedCompression = parsePlanarZippedCompression(
    compression,
    'planar zipped compression',
    logicalType,
  );
  const valueFixedSizeListLayers = zippedCompression.fixedSizeListLayers;
  const shiftedFixedSizeList = planarZippedHasShiftedFixedSizeListLeaf(zippedCompression);
  if (shiftedFixedSizeList && bitsPerOffset === undefined) {
    throw new LanceError('CORRUPT_FILE', 'Planar Zipped ShiftedBitpacking FixedSizeList values require offset addressing');
  }
  compression = zippedCompression.leafCompression;
  const scalarType = sparsePlanarLeafLogicalType(logicalType);
  const generalVariableRange = isVariableWidthType(scalarType) &&
    zippedCompression.generalCompressions.length > 0 &&
    planarHasRangeVariableOffset(compression);

  if (bitsRepetition > 0n) {
    const valueFixedSizeListDimensions = validatePlanarFixedSizeListDimensions(
      logicalType,
      [],
      valueFixedSizeListLayers,
    );
    const buffers = await reader.readPageBuffers(columnIndex, pageIndex);
    if (bitsPerValue === 0n) {
      if (bitsPerOffset !== undefined || valueFixedSizeListLayers.length > 0) {
        throw new LanceError('CORRUPT_FILE', 'Dense Planar per-value Constant has an invalid value shape');
      }
      const events = await decodePlanarDenseZippedEvents(
        page,
        layout.layers,
        Number(bitsRepetition),
        Number(bitsDefinition),
        numItems,
        numVisibleItems,
        buffers,
        async (_data, _view, valueOffset, _rowEnd) => ({
          nextOffset: valueOffset,
          value: undefined,
        }),
      );
      const validCount = BigInt(events.reduce(
        (count, event) => count + Number(event.definitionLevel === 0),
        0,
      ));
      const scalar = decodePlanarPerValueConstantScalar(zippedValueEncoding, logicalType, validCount);
      const items = events.map((event): LancePrimitiveLevelItem => ({
        ...event,
        value: event.definitionLevel === 0
          ? scalar instanceof Uint8Array ? scalar.slice() : scalar
          : layout.layers[0] === 3 && event.definitionLevel === 1 ? null : undefined,
      }));
      return { numRows: page.numRows, layers: layout.layers, items };
    }

    let variableDescriptor: VariablePackedStructFieldEncoding | undefined;
    let variableField: LancePackedStructField | undefined;
    let fixedLengthVariableBytes: number | undefined;
    let fixedValueBytes: number | undefined;
    if (bitsPerOffset !== undefined) {
      if (bitsPerOffset !== 32n && bitsPerOffset !== 64n) {
        throw new LanceError('CORRUPT_FILE', 'Dense Planar Zipped offsets must use 32-bit or 64-bit lengths');
      }
      if (isVariableWidthType(scalarType)) {
        const expectedOffsetBits = variableOffsetBits(scalarType);
        if (bitsPerOffset !== BigInt(expectedOffsetBits)) {
          throw new LanceError('CORRUPT_FILE', 'Planar zipped offset width does not match the variable-width field');
        }
        if (generalVariableRange) {
          planarRangeVariableByteLength(compression, scalarType);
        } else {
          validatePlanarVariableScalarEncoding(zippedValueEncoding, scalarType);
        }
        variableField = {
          name: 'value',
          logicalType: scalarType,
          nullable: layout.layers[0] === 3,
        };
        variableDescriptor = {
          kind: 'variable',
          bits: expectedOffsetBits,
          valueEncoding: zippedValueEncoding,
        };
      } else if (zippedCompression.generalCompressions.length === 0 && !shiftedFixedSizeList) {
        throw new LanceError('CORRUPT_FILE', 'Fixed-width dense Planar Zipped values require General frames');
      }
    } else if (isVariableWidthType(scalarType)) {
      if (valueFixedSizeListLayers.length > 0 || zippedCompression.generalCompressions.length > 0 ||
          bitsPerValue === undefined || bitsPerValue <= 0n ||
          bitsPerValue > 0xffff_ffffn || bitsPerValue % 8n !== 0n) {
        throw new LanceError('CORRUPT_FILE', 'Dense Planar fixed-length Variable values have an invalid width or wrapper');
      }
      fixedLengthVariableBytes = planarFixedLengthVariableByteLength(
        zippedValueEncoding,
        scalarType,
        bitsPerValue,
      );
    } else {
      if (bitsPerValue === undefined || bitsPerValue <= 0n || bitsPerValue % 8n !== 0n) {
        throw new LanceError('CORRUPT_FILE', 'Dense Planar fixed-width values have an invalid frame width');
      }
      fixedValueBytes = Number(bitsPerValue / 8n);
      if (!Number.isSafeInteger(fixedValueBytes)) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Dense Planar Zipped value frame is too large for this runtime');
      }
      if (valueFixedSizeListLayers.length === 0) {
        const leaf = planarEncodingVariant(zippedCompression.leafCompression, 'Dense Planar scalar encoding');
        const expectedBits = primitiveByteWidth(scalarType) * 8;
        if (leaf.number !== 1 || fixedValueBytes * 8 !== expectedBits ||
          flatCompression(leaf.value, expectedBits) !== undefined) {
          throw new LanceError('CORRUPT_FILE', 'Dense Planar scalar frame does not match its field type');
        }
      }
    }

    const maxArrowOffset = bitsPerOffset === 32n ||
      (bitsPerOffset === undefined && isVariableWidthType(scalarType) && variableOffsetBits(scalarType) === 32)
      ? 0x7fff_ffffn
      : 0x7fff_ffff_ffff_ffffn;
    let totalVariableBytes = 0n;
    const items = await decodePlanarDenseZippedEvents(
      page,
      layout.layers,
      Number(bitsRepetition),
      Number(bitsDefinition),
      numItems,
      numVisibleItems,
      buffers,
      async (data, view, valueOffset, rowEnd, event) => {
        const definition = event.definitionLevel;
        const nullValue = event.hasVisibleValue && layout.layers[0] === 3 && definition === 1
          ? null
          : undefined;
        if (!event.hasVisibleValue) return { nextOffset: valueOffset, value: undefined };

        if (bitsPerOffset !== undefined) {
          if (definition > 0) return { nextOffset: valueOffset, value: nullValue };
          const prefixBytes = Number(bitsPerOffset / 8n);
          if (valueOffset + prefixBytes > rowEnd) {
            throw new LanceError('CORRUPT_FILE', 'Dense Planar Zipped value length prefix is truncated');
          }
          const frameLength = bitsPerOffset === 32n
            ? BigInt(view.getUint32(valueOffset, true))
            : view.getBigUint64(valueOffset, true);
          const frameOffset = valueOffset + prefixBytes;
          if (frameLength > BigInt(Number.MAX_SAFE_INTEGER) || frameLength > BigInt(rowEnd - frameOffset)) {
            throw new LanceError('CORRUPT_FILE', 'Dense Planar Zipped value frame extends past its row');
          }
          const frameEnd = frameOffset + Number(frameLength);
          const frame = data.subarray(frameOffset, frameEnd);
          let value: LancePrimitiveLevelItem['value'];
          if ((zippedCompression.generalCompressions.length > 0 &&
              (!isVariableWidthType(scalarType) || generalVariableRange)) || shiftedFixedSizeList) {
            value = await decodePlanarGeneralZippedFrame(reader, frame, scalarType, zippedCompression);
          } else if (isVariableWidthType(scalarType)) {
            value = await decodeVariablePackedField(reader, variableField!, variableDescriptor!, frame) as LancePrimitiveValue;
          } else {
            throw new LanceError('CORRUPT_FILE', 'Fixed-width dense Planar Zipped frames require General compression');
          }
          if (isVariableWidthType(scalarType)) {
            totalVariableBytes += BigInt(typeof value === 'string'
              ? new TextEncoder().encode(value).byteLength
              : (value as Uint8Array).byteLength);
            if (totalVariableBytes > maxArrowOffset) {
              throw new LanceError('CORRUPT_FILE', 'Dense Planar Zipped values exceed the Arrow offset limit');
            }
          }
          return { nextOffset: frameEnd, value };
        }

        if (fixedLengthVariableBytes !== undefined) {
          const frameEnd = valueOffset + fixedLengthVariableBytes;
          if (frameEnd > rowEnd) {
            throw new LanceError('CORRUPT_FILE', 'Dense Planar fixed-length Variable frame is truncated');
          }
          const value = decodePlanarFixedLengthVariableScalar(
            data.subarray(valueOffset, frameEnd),
            scalarType,
          );
          if (definition === 0) {
            totalVariableBytes += BigInt(fixedLengthVariableBytes);
            if (totalVariableBytes > maxArrowOffset) {
              throw new LanceError('CORRUPT_FILE', 'Dense Planar fixed-length Variable values exceed the Arrow offset limit');
            }
          }
          return { nextOffset: frameEnd, value: definition === 0 ? value : nullValue };
        }

        const frameEnd = valueOffset + fixedValueBytes!;
        if (frameEnd > rowEnd) {
          throw new LanceError('CORRUPT_FILE', 'Dense Planar fixed-width frame is truncated');
        }
        const frame = data.subarray(valueOffset, frameEnd);
        const value = definition === 0
          ? valueFixedSizeListLayers.length === 0
            ? decodePlanarScalar(frame, scalarType)
            : decodePlanarZippedFixedRow(frame, scalarType, zippedCompression)
          : nullValue;
        return { nextOffset: frameEnd, value };
      },
    );
    return {
      numRows: page.numRows,
      layers: layout.layers,
      items,
      ...(valueFixedSizeListDimensions.length === 0 ? {} : { valueFixedSizeListDimensions }),
    };
  }

  if ((zippedCompression.generalCompressions.length > 0 &&
    (!isVariableWidthType(scalarType) || generalVariableRange)) || shiftedFixedSizeList) {
    if (bitsPerValue !== undefined || (bitsPerOffset !== 32n && bitsPerOffset !== 64n)) {
      throw new LanceError('CORRUPT_FILE', 'Dense Planar General values require 32-bit or 64-bit frame addressing');
    }
    if (page.buffers.length !== 2) {
      throw new LanceError('CORRUPT_FILE', 'Dense Planar General page requires data and row-offset buffers');
    }
    const valueFixedSizeListDimensions = validatePlanarFixedSizeListDimensions(
      logicalType,
      [],
      valueFixedSizeListLayers,
    );
    const buffers = await reader.readPageBuffers(columnIndex, pageIndex);
    const bytes = buffers[0]!;
    const offsets = decodeFullZipOffsets(buffers[1]!, page.numRows, bytes.byteLength);
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const prefixBytes = Number(bitsPerOffset / 8n);
    const rowCount = Number(page.numRows);
    const controlWordBytes = fullZipControlWordBytes(expectedDefinitionBits);
    const definitionMask = expectedDefinitionBits === 0
      ? 0n
      : (1n << BigInt(expectedDefinitionBits)) - 1n;
    const maxDefinition = BigInt(maxDefinitionLevel(layout.layers));
    const items: LancePrimitiveLevelItem[] = [];
    let totalVariableBytes = 0n;
    let offset = 0;
    for (let row = 0; row < rowCount; row += 1) {
      const rowEnd = Number(offsets[row + 1]!);
      if (BigInt(offset) !== offsets[row]) {
        throw new LanceError('CORRUPT_FILE', 'Dense Planar General row offset does not match a value boundary');
      }
      if (offset + controlWordBytes > rowEnd) {
        throw new LanceError('CORRUPT_FILE', 'Dense Planar General control word is truncated');
      }
      let controlWord = 0n;
      if (controlWordBytes === 1) controlWord = BigInt(view.getUint8(offset));
      else if (controlWordBytes === 2) controlWord = BigInt(view.getUint16(offset, true));
      else if (controlWordBytes === 4) controlWord = BigInt(view.getUint32(offset, true));
      offset += controlWordBytes;
      const definition = Number(controlWord & definitionMask);
      if ((controlWord >> BigInt(expectedDefinitionBits)) !== 0n || BigInt(definition) > maxDefinition) {
        throw new LanceError('CORRUPT_FILE', 'Dense Planar General control word has an invalid definition level');
      }
      if (definition > 0) {
        if (offset !== rowEnd) {
          throw new LanceError('CORRUPT_FILE', 'Dense Planar General null row contains value bytes');
        }
        items.push({
          repetitionLevel: 0,
          definitionLevel: definition,
          value: layout.layers[0] === 3 && definition === 1 ? null : undefined,
        });
        continue;
      }
      if (offset + prefixBytes > rowEnd) {
        throw new LanceError('CORRUPT_FILE', 'Dense Planar General frame length prefix is truncated');
      }
      const frameLength = bitsPerOffset === 32n
        ? BigInt(view.getUint32(offset, true))
        : view.getBigUint64(offset, true);
      offset += prefixBytes;
      if (frameLength > BigInt(Number.MAX_SAFE_INTEGER) || frameLength !== BigInt(rowEnd - offset)) {
        throw new LanceError('CORRUPT_FILE', 'Dense Planar General frame length does not match its row offset');
      }
      const value = await decodePlanarGeneralZippedFrame(
        reader,
        bytes.subarray(offset, rowEnd),
        scalarType,
        zippedCompression,
      );
      if (isVariableWidthType(scalarType)) {
        totalVariableBytes += BigInt(typeof value === 'string'
          ? new TextEncoder().encode(value).byteLength
          : (value as Uint8Array).byteLength);
        const maxOffset = variableOffsetBits(scalarType) === 32
          ? 0x7fff_ffffn
          : 0x7fff_ffff_ffff_ffffn;
        if (totalVariableBytes > maxOffset) {
          throw new LanceError('CORRUPT_FILE', 'Dense Planar General Zipped values exceed the Arrow offset limit');
        }
      }
      items.push({ repetitionLevel: 0, definitionLevel: 0, value });
      offset = rowEnd;
    }
    if (offset !== bytes.byteLength) {
      throw new LanceError('CORRUPT_FILE', 'Dense Planar General page contains unclaimed data bytes');
    }
    return {
      numRows: page.numRows,
      layers: layout.layers,
      items,
      ...(valueFixedSizeListDimensions.length === 0 ? {} : { valueFixedSizeListDimensions }),
    };
  }

  if (valueFixedSizeListLayers.length > 0) {
    if (isVariableWidthType(scalarType) || bitsPerOffset !== undefined || bitsPerValue === undefined ||
      bitsPerValue <= 0n || bitsPerValue % 8n !== 0n) {
      throw new LanceError('CORRUPT_FILE', 'Dense Planar FixedSizeList values require fixed-width zipped frames');
    }
    const valueFixedSizeListDimensions = validatePlanarFixedSizeListDimensions(
      logicalType,
      [],
      valueFixedSizeListLayers,
    );
    const valueWidth = Number(bitsPerValue / 8n);
    const rowCount = Number(page.numRows);
    const controlWordBytes = fullZipControlWordBytes(expectedDefinitionBits);
    const rowStride = controlWordBytes + valueWidth;
    const expectedLength = rowCount * rowStride;
    if (!Number.isSafeInteger(valueWidth) || !Number.isSafeInteger(rowStride) ||
      !Number.isSafeInteger(expectedLength) || page.buffers.length !== 1) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Dense Planar FixedSizeList page is too large or has invalid buffers');
    }
    const buffers = await reader.readPageBuffers(columnIndex, pageIndex);
    if (buffers[0]!.byteLength !== expectedLength) {
      throw new LanceError('CORRUPT_FILE', 'Dense Planar FixedSizeList frames do not match their row count');
    }
    const bytes = buffers[0]!;
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const definitionMask = expectedDefinitionBits === 0
      ? 0n
      : (1n << BigInt(expectedDefinitionBits)) - 1n;
    const maxDefinition = BigInt(maxDefinitionLevel(layout.layers));
    const items: LancePrimitiveLevelItem[] = [];
    let offset = 0;
    for (let row = 0; row < rowCount; row += 1) {
      let controlWord = 0n;
      if (controlWordBytes === 1) controlWord = BigInt(view.getUint8(offset));
      else if (controlWordBytes === 2) controlWord = BigInt(view.getUint16(offset, true));
      else if (controlWordBytes === 4) controlWord = BigInt(view.getUint32(offset, true));
      offset += controlWordBytes;
      const definition = Number(controlWord & definitionMask);
      if ((controlWord >> BigInt(expectedDefinitionBits)) !== 0n || BigInt(definition) > maxDefinition) {
        throw new LanceError('CORRUPT_FILE', 'Dense Planar FixedSizeList control word has an invalid definition level');
      }
      const frame = bytes.subarray(offset, offset + valueWidth);
      const value = decodePlanarZippedFixedRow(
        frame,
        scalarType,
        zippedCompression,
      );
      offset += valueWidth;
      items.push({
        repetitionLevel: 0,
        definitionLevel: definition,
        value: definition === 0
          ? value
          : layout.layers[0] === 3 && definition === 1 ? null : undefined,
      });
    }
    if (offset !== bytes.byteLength) {
      throw new LanceError('CORRUPT_FILE', 'Dense Planar FixedSizeList page has trailing bytes');
    }
    return {
      numRows: page.numRows,
      layers: layout.layers,
      items,
      ...(valueFixedSizeListDimensions.length === 0 ? {} : { valueFixedSizeListDimensions }),
    };
  }

  if (bitsPerValue === 0n) {
    if (bitsPerOffset !== undefined) {
      throw new LanceError('CORRUPT_FILE', 'Planar zero-width values cannot use variable-width addressing');
    }
    if (page.buffers.length !== 1) {
      throw new LanceError('CORRUPT_FILE', 'Planar per-value Constant page requires one value buffer');
    }
    const buffers = await reader.readPageBuffers(columnIndex, pageIndex);
    const bytes = buffers[0]!;
    const rowCount = Number(page.numRows);
    const controlWordBytes = fullZipControlWordBytes(expectedDefinitionBits);
    const expectedLength = rowCount * controlWordBytes;
    if (!Number.isSafeInteger(expectedLength) || bytes.byteLength !== expectedLength) {
      throw new LanceError('CORRUPT_FILE', 'Planar per-value Constant control buffer does not match its row count');
    }
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const definitionMask = expectedDefinitionBits === 0
      ? 0n
      : (1n << BigInt(expectedDefinitionBits)) - 1n;
    const maxDefinition = BigInt(maxDefinitionLevel(layout.layers));
    const definitions: number[] = [];
    let validValues = 0n;
    for (let row = 0; row < rowCount; row += 1) {
      const offset = row * controlWordBytes;
      const controlWord = controlWordBytes === 1
        ? BigInt(view.getUint8(offset))
        : controlWordBytes === 2
          ? BigInt(view.getUint16(offset, true))
          : controlWordBytes === 4
            ? BigInt(view.getUint32(offset, true))
            : 0n;
      const definition = Number(controlWord & definitionMask);
      if ((controlWord >> BigInt(expectedDefinitionBits)) !== 0n || BigInt(definition) > maxDefinition) {
        throw new LanceError('CORRUPT_FILE', 'Planar per-value Constant control word has an invalid definition level');
      }
      definitions.push(definition);
      if (definition === 0) validValues += 1n;
    }
    const scalar = decodePlanarPerValueConstantScalar(compression, logicalType, validValues);
    const items = definitions.map((definition): LancePrimitiveLevelItem => ({
      repetitionLevel: 0,
      definitionLevel: definition,
      value: definition === 0
        ? scalar instanceof Uint8Array ? scalar.slice() : scalar
        : layout.layers[0] === 3 && definition === 1 ? null : undefined,
    }));
    return { numRows: page.numRows, layers: layout.layers, items };
  }

  if (isVariableWidthType(scalarType) && bitsPerValue !== undefined && bitsPerOffset === undefined) {
    if (valueFixedSizeListLayers.length > 0 || zippedCompression.generalCompressions.length > 0 ||
      bitsPerValue <= 0n || bitsPerValue > 0xffff_ffffn || bitsPerValue % 8n !== 0n) {
      throw new LanceError('CORRUPT_FILE', 'Dense Planar fixed-length Variable values have an invalid width or wrapper');
    }
    const itemByteLength = planarFixedLengthVariableByteLength(
      zippedValueEncoding,
      scalarType,
      bitsPerValue,
    );
    if (page.buffers.length !== 1) {
      throw new LanceError('CORRUPT_FILE', 'Dense Planar fixed-length Variable page requires one value buffer');
    }
    const controlWordBytes = fullZipControlWordBytes(expectedDefinitionBits);
    const rowStride = controlWordBytes + itemByteLength;
    const rowCount = Number(page.numRows);
    const expectedLength = rowCount * rowStride;
    if (!Number.isSafeInteger(rowStride) || !Number.isSafeInteger(expectedLength)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Dense Planar fixed-length Variable page is too large for this runtime');
    }
    const buffers = await reader.readPageBuffers(columnIndex, pageIndex);
    const bytes = buffers[0]!;
    if (bytes.byteLength !== expectedLength) {
      throw new LanceError('CORRUPT_FILE', 'Dense Planar fixed-length Variable buffer does not match its rows');
    }
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const definitionMask = expectedDefinitionBits === 0
      ? 0n
      : (1n << BigInt(expectedDefinitionBits)) - 1n;
    const maxDefinition = BigInt(maxDefinitionLevel(layout.layers));
    const maxArrowOffset = variableOffsetBits(scalarType) === 32
      ? 0x7fff_ffffn
      : 0x7fff_ffff_ffff_ffffn;
    const items: LancePrimitiveLevelItem[] = [];
    let totalValueBytes = 0n;
    let offset = 0;
    for (let row = 0; row < rowCount; row += 1) {
      let controlWord = 0n;
      if (controlWordBytes === 1) controlWord = BigInt(view.getUint8(offset));
      else if (controlWordBytes === 2) controlWord = BigInt(view.getUint16(offset, true));
      else if (controlWordBytes === 4) controlWord = BigInt(view.getUint32(offset, true));
      offset += controlWordBytes;
      const definition = Number(controlWord & definitionMask);
      if ((controlWord >> BigInt(expectedDefinitionBits)) !== 0n || BigInt(definition) > maxDefinition) {
        throw new LanceError('CORRUPT_FILE', 'Dense Planar fixed-length Variable control word is invalid');
      }
      const encoded = bytes.subarray(offset, offset + itemByteLength);
      const decodedValue = decodePlanarFixedLengthVariableScalar(encoded, scalarType);
      offset += itemByteLength;
      if (definition === 0) {
        totalValueBytes += BigInt(itemByteLength);
        if (totalValueBytes > maxArrowOffset) {
          throw new LanceError('CORRUPT_FILE', 'Dense Planar fixed-length Variable values exceed the Arrow offset limit');
        }
      }
      items.push({
        repetitionLevel: 0,
        definitionLevel: definition,
        value: definition === 0
          ? decodedValue
          : layout.layers[0] === 3 && definition === 1 ? null : undefined,
      });
    }
    if (offset !== bytes.byteLength) {
      throw new LanceError('CORRUPT_FILE', 'Dense Planar fixed-length Variable buffer has trailing bytes');
    }
    return { numRows: page.numRows, layers: layout.layers, items };
  }

  if (isVariableWidthType(logicalType)) {
    const expectedOffsetBits = variableOffsetBits(logicalType);
    if (bitsPerValue !== undefined || bitsPerOffset !== BigInt(expectedOffsetBits)) {
      throw new LanceError('CORRUPT_FILE', 'Planar zipped offset width does not match the variable-width field');
    }
    validatePlanarVariableScalarEncoding(zippedValueEncoding, logicalType);
    if (page.buffers.length !== 2) {
      throw new LanceError('CORRUPT_FILE', 'Planar variable-width zipped page requires a data buffer and byte index');
    }
    const buffers = await reader.readPageBuffers(columnIndex, pageIndex);
    const bytes = buffers[0]!;
    const offsets = decodeFullZipOffsets(buffers[1]!, page.numRows, bytes.byteLength);
    const prefixBytes = expectedOffsetBits / 8;
    const rowCount = Number(page.numRows);
    const controlWordBytes = fullZipControlWordBytes(expectedDefinitionBits);
    const field: LancePackedStructField = {
      name: 'value',
      logicalType,
      nullable: layout.layers[0] === 3,
    };
    const descriptor: VariablePackedStructFieldEncoding = {
      kind: 'variable',
      bits: expectedOffsetBits,
      valueEncoding: zippedValueEncoding,
    };
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const definitionMask = expectedDefinitionBits === 0
      ? 0n
      : (1n << BigInt(expectedDefinitionBits)) - 1n;
    const maxDefinition = BigInt(maxDefinitionLevel(layout.layers));
    const items: LancePrimitiveLevelItem[] = [];
    let totalValueBytes = 0n;
    let offset = 0;
    for (let row = 0; row < rowCount; row += 1) {
      const rowEnd = Number(offsets[row + 1]!);
      if (BigInt(offset) !== offsets[row]) {
        throw new LanceError('CORRUPT_FILE', 'Planar variable row index does not match a value boundary');
      }
      if (offset + controlWordBytes > rowEnd) {
        throw new LanceError('CORRUPT_FILE', 'Planar variable control word is truncated');
      }
      let controlWord = 0n;
      if (controlWordBytes === 1) controlWord = BigInt(view.getUint8(offset));
      else if (controlWordBytes === 2) controlWord = BigInt(view.getUint16(offset, true));
      else if (controlWordBytes === 4) controlWord = BigInt(view.getUint32(offset, true));
      offset += controlWordBytes;
      const definition = Number(controlWord & definitionMask);
      if ((controlWord >> BigInt(expectedDefinitionBits)) !== 0n || BigInt(definition) > maxDefinition) {
        throw new LanceError('CORRUPT_FILE', 'Planar variable control word contains an invalid definition level');
      }
      if (definition > 0) {
        const value = layout.layers[0] === 3 && definition === 1 ? null : undefined;
        items.push({ repetitionLevel: 0, definitionLevel: definition, value });
        if (offset !== rowEnd) {
          throw new LanceError('CORRUPT_FILE', 'Planar null row contains variable value bytes');
        }
        continue;
      }
      if (offset + prefixBytes > rowEnd) {
        throw new LanceError('CORRUPT_FILE', 'Planar variable length prefix is truncated');
      }
      const valueLength = expectedOffsetBits === 32
        ? BigInt(view.getUint32(offset, true))
        : view.getBigUint64(offset, true);
      offset += prefixBytes;
      if (valueLength > BigInt(Number.MAX_SAFE_INTEGER) ||
        valueLength !== BigInt(rowEnd - offset)) {
        throw new LanceError('CORRUPT_FILE', 'Planar variable length does not match its row index');
      }
      const encoded = bytes.subarray(offset, rowEnd);
      const value = await decodeVariablePackedField(reader, field, descriptor, encoded) as LancePrimitiveValue;
      totalValueBytes += BigInt(typeof value === 'string'
        ? new TextEncoder().encode(value).byteLength
        : (value as Uint8Array).byteLength);
      if (totalValueBytes > (expectedOffsetBits === 32 ? 0x7fff_ffffn : 0x7fff_ffff_ffff_ffffn)) {
        throw new LanceError('CORRUPT_FILE', 'Planar variable values exceed the Arrow offset limit');
      }
      items.push({
        repetitionLevel: 0,
        definitionLevel: 0,
        value,
      });
      offset = rowEnd;
    }
    if (offset !== bytes.byteLength) {
      throw new LanceError('CORRUPT_FILE', 'Planar variable page contains unclaimed data bytes');
    }
    return { numRows: page.numRows, layers: layout.layers, items };
  }

  if (bitsPerOffset !== undefined || bitsPerValue === undefined) {
    throw new LanceError('CORRUPT_FILE', 'Planar fixed-width scalar values use variable-width addressing');
  }

  const encodingVariants = readProtoFields(compression).filter((field) => field.number >= 1 && field.number <= 20);
  if (encodingVariants.length !== 1 || encodingVariants[0]!.number !== 1) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Planar zipped values must use plain Flat encoding');
  }
  const flatFields = readProtoFields(asBytes(encodingVariants[0]!, 'planar Flat encoding'));
  let flatBits: bigint | undefined;
  let hasFlatDataCompression = false;
  for (const field of flatFields) {
    if (field.number === 1) flatBits = asInteger(field, 'planar Flat value width');
    else if (field.number === 2) hasFlatDataCompression = true;
  }
  const expectedBits = logicalType === 'bool' ? 8 : primitiveBitWidth(logicalType);
  if (hasFlatDataCompression) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Planar zipped Flat buffer compression is not supported');
  }
  if (bitsPerValue !== BigInt(expectedBits) || flatBits !== BigInt(expectedBits) ||
    expectedBits % 8 !== 0) {
    throw new LanceError('CORRUPT_FILE', 'Planar Flat value width does not match the primitive field');
  }
  if (page.buffers.length !== 1) {
    throw new LanceError('CORRUPT_FILE', 'Planar fixed-width zipped page must contain one value buffer');
  }
  const buffers = await reader.readPageBuffers(columnIndex, pageIndex);
  const bytes = buffers[0]!;
  const rowCount = Number(page.numRows);
  const valueWidth = expectedBits / 8;
  const controlWordBytes = fullZipControlWordBytes(expectedDefinitionBits);
  const rowStride = controlWordBytes + valueWidth;
  const expectedLength = rowCount * rowStride;
  const legacyPaddingLength = rowCount * (valueWidth + 1);
  if (!Number.isSafeInteger(expectedLength) || !Number.isSafeInteger(legacyPaddingLength)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Planar zipped page is too large for this runtime');
  }
  const legacyPadding = controlWordBytes === 0 && bytes.byteLength === legacyPaddingLength &&
    bytes.byteLength !== expectedLength;
  if (bytes.byteLength !== expectedLength && !legacyPadding) {
    throw new LanceError('CORRUPT_FILE', 'Planar zipped buffer length does not match its row count');
  }
  const items: LancePrimitiveLevelItem[] = [];
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const definitionMask = expectedDefinitionBits === 0
    ? 0n
    : (1n << BigInt(expectedDefinitionBits)) - 1n;
  const maxDefinition = BigInt(maxDefinitionLevel(layout.layers));
  let offset = 0;
  for (let row = 0; row < rowCount; row += 1) {
    if (legacyPadding) {
      if (bytes[offset] !== 0) {
        throw new LanceError('CORRUPT_FILE', 'Planar zipped row padding must be zero');
      }
      offset += 1;
    }
    let controlWord = 0n;
    if (controlWordBytes === 1) controlWord = BigInt(view.getUint8(offset));
    else if (controlWordBytes === 2) controlWord = BigInt(view.getUint16(offset, true));
    else if (controlWordBytes === 4) controlWord = BigInt(view.getUint32(offset, true));
    offset += controlWordBytes;
    const definition = Number(controlWord & definitionMask);
    if ((controlWord >> BigInt(expectedDefinitionBits)) !== 0n || BigInt(definition) > maxDefinition) {
      throw new LanceError('CORRUPT_FILE', 'Planar control word contains an invalid definition level');
    }
    if (offset + valueWidth > bytes.byteLength) {
      throw new LanceError('CORRUPT_FILE', 'Planar zipped value frame is truncated');
    }
    const valueBytes = bytes.subarray(offset, offset + valueWidth);
    offset += valueWidth;
    const value = definition === 0
      ? logicalType === 'bool' ? valueBytes[0] !== 0 : decodeScalar(valueBytes, 0, logicalType)
      : layout.layers[0] === 3 && definition === 1 ? null : undefined;
    items.push({ repetitionLevel: 0, definitionLevel: definition, value });
  }
  if (offset !== bytes.byteLength) {
    throw new LanceError('CORRUPT_FILE', 'Planar zipped buffer has trailing bytes');
  }
  return { numRows: page.numRows, layers: layout.layers, items };
}
