import { LanceError } from '../../../errors.js';
import type { LanceFileReader } from '../../reader.js';
import type { LancePageMetadata } from '../../column-metadata.js';
import { isVariableWidthType, variableOffsetBits } from '../scalar.js';
import type {
  LancePackedStructField, LancePackedStructValue, LancePrimitiveLevelItem, LanceRepDefLayer,
} from '../types.js';
import {
  definitionLevelsForLayer, encodingVariant, isListRepDefLayer, maxDefinitionLevel,
} from '../page-layout.js';
import { type DecodedFullZipPackedStructRows, fullZipControlWordBytes } from './layout.js';
import { fullZipPackedFixedSizeListLayout } from './fixed-size-list.js';
import { fullZipVariablePackedStructLayout } from './struct-fields.js';
import { decodeFullZipOffsets } from './offsets.js';
import { decodePackedStructRow } from '../planar/struct-fields.js';

export async function decodeFullZipVariablePackedStructPage(
  reader: LanceFileReader,
  columnIndex: number,
  pageIndex: number,
  page: LancePageMetadata,
  fields: readonly LancePackedStructField[],
  layoutBytes: Uint8Array,
  nullableRoot: boolean,
  nullableLayers?: readonly boolean[],
  expectedStructuralLayers?: readonly LanceRepDefLayer[],
): Promise<DecodedFullZipPackedStructRows> {
  const layout = fullZipVariablePackedStructLayout(layoutBytes, fields, expectedStructuralLayers);
  if (page.numRows > BigInt(Number.MAX_SAFE_INTEGER) || layout.numItems > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'PackedStruct FullZip page has too many rows for this runtime');
  }
  if ((layout.maxRepetition === 0 && layout.numItems !== page.numRows) ||
      (layout.maxRepetition > 0 && layout.numItems < page.numRows) ||
      BigInt(layout.fields.length) !== BigInt(fields.length)) {
    throw new LanceError('CORRUPT_FILE', 'PackedStruct FullZip counts do not match the page schema');
  }
  if (expectedStructuralLayers === undefined) {
    const expectedLayers = nullableLayers ?? [nullableRoot];
    if (layout.layers.length !== expectedLayers.length ||
        layout.layers.some((layer, index) => (layer === 3) !== expectedLayers[index])) {
      throw new LanceError('CORRUPT_FILE', 'PackedStruct FullZip validity layers do not match the schema path');
    }
  } else {
    const valueLayers = layout.layers.filter((layer) => !isListRepDefLayer(layer));
    const expectedNullableLayers = nullableLayers ?? [nullableRoot];
    if (valueLayers.length !== expectedNullableLayers.length ||
        valueLayers.some((layer, index) => layer !== 1 && layer !== 3 ||
          (layer === 3 && !expectedNullableLayers[index]))) {
      throw new LanceError('CORRUPT_FILE', 'PackedStruct FullZip nullable value layers do not match the schema path');
    }
  }
  const allowedDefinitions = new Set<number>();
  let definitionLevel = 0;
  for (const layer of layout.layers) {
    const width = definitionLevelsForLayer(layer);
    for (let level = 0; level < width; level += 1) {
      allowedDefinitions.add(++definitionLevel);
    }
  }
  const fieldEncodings = layout.fields;
  for (let index = 0; index < fields.length; index += 1) {
    const field = fields[index]!;
    const encoding = fieldEncodings[index]!;
    const valueVariant = encodingVariant(encoding.valueEncoding, 'packed field value encoding');
    const hasGeneralWrapper = valueVariant.number === 10;
    const isVariable = isVariableWidthType(field.logicalType);
    const isFixedSizeList = field.logicalType.startsWith('fixed_size_list:');
    if (field.logicalType === 'struct') {
      const children = encoding.children ?? [];
      const childHasVariable = children.some((child) => child.kind === 'variable');
      const childFixedBits = children.reduce((total, child) => total + (child.kind === 'fixed' ? child.bits : 0), 0);
      if (field.children === undefined || children.length !== field.children.length ||
          (valueVariant.number !== 13 && valueVariant.number !== 12) ||
          (encoding.kind === 'fixed' && (childHasVariable || childFixedBits !== encoding.bits)) ||
          (encoding.kind === 'variable' && (!childHasVariable || (encoding.bits !== 32 && encoding.bits !== 64)))) {
        throw new LanceError('CORRUPT_FILE', `Nested PackedStruct layout does not match field ${field.name}`);
      }
    } else if (isFixedSizeList) {
      const valueLayout = fullZipPackedFixedSizeListLayout(field, encoding.valueEncoding);
      if (encoding.kind === 'variable' && (!hasGeneralWrapper || (encoding.bits !== 32 && encoding.bits !== 64))) {
        throw new LanceError('CORRUPT_FILE', `PackedStruct FixedSizeList field ${field.name} has an invalid variable layout`);
      }
      if (encoding.kind === 'fixed' && encoding.bits !== valueLayout.rowBytes * 8) {
        throw new LanceError('CORRUPT_FILE', `PackedStruct FixedSizeList width does not match field ${field.name}`);
      }
    } else if (!hasGeneralWrapper && isVariable !== (encoding.kind === 'variable')) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'PackedStruct FullZip requires fields matching their value layouts');
    }
    if (encoding.kind === 'variable' && !hasGeneralWrapper && isVariable &&
        encoding.bits !== variableOffsetBits(field.logicalType)) {
      throw new LanceError('CORRUPT_FILE', `PackedStruct length width does not match field ${field.name}`);
    }
  }
  if (page.buffers.length !== 2) {
    throw new LanceError('CORRUPT_FILE', 'VariablePackedStruct FullZip page requires data and repetition-index buffers');
  }
  const buffers = await reader.readPageBuffers(columnIndex, pageIndex);
  const data = buffers[0]!;
  const repetitionIndex = buffers[1]!;
  const repetitionOffsets = decodeFullZipOffsets(repetitionIndex, page.numRows, data.byteLength);
  const view = new DataView(data.buffer, data.byteOffset, data.byteLength);
  const prefixBytes = layout.bitsPerOffset / 8;
  const controlWordBytes = fullZipControlWordBytes(layout.definitionBits + layout.repetitionBits);
  const definitionMask = layout.definitionBits === 0
    ? 0n
    : (1n << BigInt(layout.definitionBits)) - 1n;
  const maxDefinition = BigInt(maxDefinitionLevel(layout.layers));
  const values: Array<LancePackedStructValue | null> = [];
  const items: LancePrimitiveLevelItem[] = [];
  const repetitions: number[] = [];
  const definitionLevels: number[] = [];
  let visibleCount = 0n;
  let itemCount = 0n;
  let offset = 0;
  for (let row = 0; row < Number(page.numRows); row += 1) {
    if (BigInt(offset) !== repetitionOffsets[row]) {
      throw new LanceError('CORRUPT_FILE', 'PackedStruct FullZip repetition index does not match a row boundary');
    }
    const rowEnd = Number(repetitionOffsets[row + 1]);
    let rowHasItem = false;
    while (offset < rowEnd) {
      if (offset + controlWordBytes > rowEnd) {
        throw new LanceError('CORRUPT_FILE', 'PackedStruct FullZip control word is truncated');
      }
      let controlWord = 0n;
      if (controlWordBytes === 1) controlWord = BigInt(view.getUint8(offset));
      else if (controlWordBytes === 2) controlWord = BigInt(view.getUint16(offset, true));
      else if (controlWordBytes === 4) controlWord = BigInt(view.getUint32(offset, true));
      offset += controlWordBytes;
      const definition = Number(controlWord & definitionMask);
      const repetition = Number(controlWord >> BigInt(layout.definitionBits));
      if (BigInt(definition) > maxDefinition || !allowedDefinitions.has(definition) && definition !== 0 ||
          repetition > layout.maxRepetition ||
          (controlWord >> BigInt(layout.definitionBits + layout.repetitionBits)) !== 0n ||
          (rowHasItem ? repetition === layout.maxRepetition : repetition !== layout.maxRepetition)) {
        throw new LanceError('CORRUPT_FILE', 'PackedStruct FullZip control word has an invalid repetition or definition level');
      }
      rowHasItem = true;
      itemCount += 1n;
      const visible = definition <= layout.maxVisibleDefinition;
      if (visible) visibleCount += 1n;

      let value: LancePackedStructValue | null | undefined;
      if (definition === 0) {
        if (offset + prefixBytes > rowEnd || offset + prefixBytes > data.byteLength) {
          throw new LanceError('CORRUPT_FILE', 'VariablePackedStruct value length prefix is truncated');
        }
        const valueLength = layout.bitsPerOffset === 32
          ? BigInt(view.getUint32(offset, true))
          : view.getBigUint64(offset, true);
        offset += prefixBytes;
        if (valueLength > BigInt(Number.MAX_SAFE_INTEGER) || valueLength > BigInt(rowEnd - offset)) {
          throw new LanceError('CORRUPT_FILE', 'VariablePackedStruct value extends past its row');
        }
        const valueEnd = offset + Number(valueLength);
        value = await decodePackedStructRow(
          reader,
          fields,
          fieldEncodings,
          data.subarray(offset, valueEnd),
          'full-zip',
          layout.numItems,
        );
        offset = valueEnd;
      } else if (visible && layout.layers[0] === 3 && definition === 1) {
        value = null;
      }
      repetitions.push(repetition);
      definitionLevels.push(definition);
      items.push({ repetitionLevel: repetition, definitionLevel: definition, value });
      values.push(value ?? null);
    }
    if (!rowHasItem || offset !== rowEnd) {
      throw new LanceError('CORRUPT_FILE', 'PackedStruct FullZip repetition index does not match a row boundary');
    }
  }
  if (offset !== data.byteLength || itemCount !== layout.numItems || visibleCount !== layout.numVisibleItems) {
    throw new LanceError('CORRUPT_FILE', 'VariablePackedStruct page contains unclaimed bytes');
  }
  return { values, items, numRows: page.numRows, repetitions, definitionLevels, layers: layout.layers };
}
