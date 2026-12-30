import { LanceError } from '../../../errors.js';
import type { LanceFileReader } from '../../reader.js';
import type { LancePageMetadata } from '../../column-metadata.js';
import { decodeScalar, primitiveBitWidth, variableOffsetBits } from '../scalar.js';
import type {
  LanceFixedSizeListValue, LancePackedStructField, LancePrimitiveLevelItem,
  LancePrimitiveLevelPage, LancePrimitiveValue,
} from '../types.js';
import { maxDefinitionLevel } from '../page-layout.js';
import {
  type FullZipPerValueScalarLayout, type VariablePackedStructFieldEncoding,
  fullZipControlWordBytes,
} from './layout.js';
import {
  decodeFullZipPackedFixedSizeListValue, fullZipPackedFixedSizeListLayout,
} from './fixed-size-list.js';
import { decodeVariablePackedField } from './variable-field.js';
import { decodeFullZipOffsets } from './offsets.js';

export async function decodeFullZipPerValueScalarPage(
  reader: LanceFileReader,
  columnIndex: number,
  pageIndex: number,
  page: LancePageMetadata,
  logicalType: string,
  layout: FullZipPerValueScalarLayout,
  kind: 'fixed' | 'variable' | 'flat',
): Promise<LancePrimitiveLevelPage> {
  if (page.numRows > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'FullZip page has too many rows for this runtime');
  }
  if (layout.numItems > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'FullZip page has too many items for this runtime');
  }
  const fixedRowBytes = kind === 'flat' && layout.maxRepetition === 0
    ? fullZipControlWordBytes(layout.definitionBits) + layout.bitsPerValue! / 8
    : undefined;
  if (page.buffers.length !== 2 && !(page.buffers.length === 1 && fixedRowBytes !== undefined)) {
    throw new LanceError('CORRUPT_FILE', 'FullZip scalar page requires data and row-offset buffers');
  }
  const buffers = await reader.readPageBuffers(columnIndex, pageIndex);
  const data = buffers[0]!;
  const rowOffsets = page.buffers.length === 2
    ? decodeFullZipOffsets(buffers[1]!, page.numRows, data.byteLength)
    : undefined;
  if (rowOffsets === undefined && BigInt(data.byteLength) !== page.numRows * BigInt(fixedRowBytes!)) {
    throw new LanceError('CORRUPT_FILE', 'FullZip scalar data length does not match its row count');
  }
  const view = new DataView(data.buffer, data.byteOffset, data.byteLength);
  const prefixBytes = kind === 'flat' ? 0 : layout.bitsPerOffset / 8;
  const controlWordBytes = fullZipControlWordBytes(layout.repetitionBits + layout.definitionBits);
  const definitionMask = layout.definitionBits === 0
    ? 0n
    : (1n << BigInt(layout.definitionBits)) - 1n;
  const maxDefinition = BigInt(maxDefinitionLevel(layout.layers));
  const allowedDefinitions = new Set<number>();
  let allowedDefinition = 0;
  for (const layer of layout.layers) {
    if (layer === 3 || layer === 4 || layer === 5) {
      allowedDefinitions.add(++allowedDefinition);
    } else if (layer === 6) {
      allowedDefinitions.add(++allowedDefinition);
      allowedDefinitions.add(++allowedDefinition);
    }
  }
  const field: LancePackedStructField = { name: 'value', logicalType, nullable: layout.nullable };
  const valueEncoding: VariablePackedStructFieldEncoding | undefined = kind === 'flat'
    ? undefined
    : {
      kind,
      bits: kind === 'variable'
        ? variableOffsetBits(logicalType)
        : logicalType.startsWith('fixed_size_list:')
          ? fullZipPackedFixedSizeListLayout(field, layout.valueEncoding).rowBytes * 8
        : logicalType === 'bool'
          ? 8
          : primitiveBitWidth(logicalType),
      valueEncoding: layout.valueEncoding,
    };
  const items: LancePrimitiveLevelItem[] = [];
  let offset = 0;
  let itemCount = 0n;
  let visibleCount = 0n;
  for (let row = 0; row < Number(page.numRows); row += 1) {
    if (rowOffsets !== undefined && BigInt(offset) !== rowOffsets[row]) {
      throw new LanceError('CORRUPT_FILE', 'FullZip row offset does not match a value boundary');
    }
    const rowEnd = rowOffsets === undefined ? (row + 1) * fixedRowBytes! : Number(rowOffsets[row + 1]);
    let rowHasItem = false;
    while (offset < rowEnd) {
      if (offset + controlWordBytes > rowEnd) {
        throw new LanceError('CORRUPT_FILE', 'FullZip control word is truncated');
      }
      let controlWord = 0n;
      if (controlWordBytes === 1) controlWord = BigInt(view.getUint8(offset));
      else if (controlWordBytes === 2) controlWord = BigInt(view.getUint16(offset, true));
      else if (controlWordBytes === 4) controlWord = BigInt(view.getUint32(offset, true));
      offset += controlWordBytes;
      const definition = Number(controlWord & definitionMask);
      const repetition = Number(controlWord >> BigInt(layout.definitionBits));
      if (BigInt(definition) > maxDefinition ||
          (definition !== 0 && !allowedDefinitions.has(definition)) ||
          repetition > layout.maxRepetition ||
          (controlWord >> BigInt(layout.definitionBits + layout.repetitionBits)) !== 0n ||
          (rowHasItem ? repetition === layout.maxRepetition : repetition !== layout.maxRepetition)) {
        throw new LanceError('CORRUPT_FILE', 'FullZip scalar control word has invalid repetition or definition levels');
      }
      rowHasItem = true;
      itemCount += 1n;
      const visible = definition <= layout.maxVisibleDefinition;
      if (visible) visibleCount += 1n;
      let value: LancePrimitiveValue | LanceFixedSizeListValue | undefined;
      if (definition > 0) {
        value = visible && layout.layers[0] === 3 && definition === 1 ? null : undefined;
        if (visible && kind === 'flat') {
          const valueBytes = layout.bitsPerValue! / 8;
          if (offset + valueBytes > rowEnd) {
            throw new LanceError('CORRUPT_FILE', 'FullZip fixed placeholder is truncated');
          }
          offset += valueBytes;
        }
      } else if (kind === 'flat') {
        const valueBytes = layout.bitsPerValue! / 8;
        if (offset + valueBytes > rowEnd) {
          throw new LanceError('CORRUPT_FILE', 'FullZip fixed value is truncated');
        }
        value = logicalType.startsWith('fixed_size_list:')
          ? decodeFullZipPackedFixedSizeListValue(field, {
            kind: 'fixed', bits: layout.bitsPerValue!, valueEncoding: layout.valueEncoding,
          }, data.subarray(offset, offset + valueBytes))
          : decodeScalar(data, offset, logicalType);
        offset += valueBytes;
      } else {
        if (offset + prefixBytes > rowEnd) {
          throw new LanceError('CORRUPT_FILE', 'FullZip value length prefix is truncated');
        }
        const valueLength = layout.bitsPerOffset === 32
          ? BigInt(view.getUint32(offset, true))
          : view.getBigUint64(offset, true);
        offset += prefixBytes;
        if (valueLength > BigInt(Number.MAX_SAFE_INTEGER) || valueLength > BigInt(rowEnd - offset)) {
          throw new LanceError('CORRUPT_FILE', 'FullZip value extends past its row');
        }
        const valueEnd = offset + Number(valueLength);
        value = await decodeVariablePackedField(
          reader,
          field,
          valueEncoding!,
          data.subarray(offset, valueEnd),
        ) as LancePrimitiveValue | LanceFixedSizeListValue;
        offset = valueEnd;
      }
      items.push({ repetitionLevel: repetition, definitionLevel: definition, value });
    }
    if (!rowHasItem || offset !== rowEnd) {
      throw new LanceError('CORRUPT_FILE', 'FullZip row offset does not match a value boundary');
    }
  }
  if (offset !== data.byteLength || itemCount !== layout.numItems || visibleCount !== layout.numVisibleItems) {
    throw new LanceError('CORRUPT_FILE', 'FullZip scalar item counts or data bytes do not match its layout');
  }
  return {
    numRows: page.numRows,
    layers: layout.layers,
    items,
  };
}
