import {
  isVariableWidthType, primitiveBitWidth, primitiveByteWidth, variableOffsetBits,
} from '../../primitive-reader.js';
import { MAX_MINI_BLOCK_BYTES, MAX_MINI_BLOCK_ITEMS, alignEight } from '../page-layout.js';
import type { PlanarFixedSizeListDictionaryRow } from '../tensor/dictionary-rows.js';

export interface PlanarDenseChunkedEvent {
  readonly repetitionLevel: number;
  readonly definitionLevel: number;
  readonly visible: boolean;
  readonly value: Uint8Array | null;
  readonly fixedSizeListRow?: PlanarFixedSizeListDictionaryRow;
}

interface PlanarDenseChunkedEventRange {
  readonly start: number;
  readonly end: number;
  readonly visibleCount: number;
  readonly isLast: boolean;
}

interface PlanarDenseChunkedFixedSizeListShape {
  readonly dimensions: readonly number[];
  readonly hasValidityLayers: readonly boolean[];
}

export function planarDenseChunkedEventRanges(
  events: readonly PlanarDenseChunkedEvent[],
  logicalType: string,
  hasRepetition: boolean,
  hasDefinition: boolean,
  fixedSizeList?: PlanarDenseChunkedFixedSizeListShape,
): readonly PlanarDenseChunkedEventRange[] | undefined {
  const visibleEnds: number[] = [];
  for (let index = 0; index < events.length; index += 1) {
    if (events[index]!.visible) visibleEnds.push(index + 1);
  }
  const rangeLength = (start: number, end: number): number | undefined => {
    const eventCount = end - start;
    if (eventCount <= 0 || eventCount > 0x7fff) return undefined;
    let visibleCount = 0;
    let valueBytes = 0n;
    for (let index = start; index < end; index += 1) {
      const event = events[index]!;
      if (!event.visible) continue;
      visibleCount += 1;
      if (event.value !== null) valueBytes += BigInt(event.value.byteLength);
    }
    let valueBufferBytes: bigint;
    let valueBufferCount = 1;
    if (fixedSizeList === undefined) {
      valueBufferBytes = isVariableWidthType(logicalType)
        ? BigInt(visibleCount + 1) * BigInt(variableOffsetBits(logicalType) / 8) + valueBytes
        : logicalType === 'bool'
          ? BigInt(Math.ceil(visibleCount / 8))
          : BigInt(visibleCount) * BigInt(primitiveBitWidth(logicalType) / 8);
    } else {
      let scalarCount = BigInt(visibleCount);
      let childrenPerRow = 1n;
      valueBufferBytes = 0n;
      for (let layer = 0; layer < fixedSizeList.dimensions.length; layer += 1) {
        childrenPerRow *= BigInt(fixedSizeList.dimensions[layer]!);
        if (fixedSizeList.hasValidityLayers[layer]) {
          const childCount = BigInt(visibleCount) * childrenPerRow;
          valueBufferBytes += (childCount + 7n) / 8n;
          valueBufferCount += 1;
        }
      }
      scalarCount *= childrenPerRow;
      valueBufferBytes += logicalType === 'bool'
        ? (scalarCount + 7n) / 8n
        : scalarCount * BigInt(primitiveByteWidth(logicalType));
    }
    const headerBytes = 2 + (hasRepetition ? 2 : 0) + (hasDefinition ? 2 : 0) + valueBufferCount * 4;
    let dataOffset = alignEight(headerBytes);
    if (hasRepetition) dataOffset = alignEight(dataOffset + eventCount * 2);
    if (hasDefinition) dataOffset = alignEight(dataOffset + eventCount * 2);
    const chunkBytes = BigInt(alignEight(dataOffset)) + valueBufferBytes;
    if (chunkBytes > 0x7fff_ffffn) return undefined;
    return alignEight(Number(chunkBytes));
  };
  const visibleBefore = (eventIndex: number): number => {
    let low = 0;
    let high = visibleEnds.length;
    while (low < high) {
      const middle = Math.floor((low + high) / 2);
      if (visibleEnds[middle]! <= eventIndex) low = middle + 1;
      else high = middle;
    }
    return low;
  };
  const eventEndAfterVisibleCount = (start: number, count: number): number => {
    const firstVisible = visibleBefore(start);
    return visibleEnds[firstVisible + count - 1]!;
  };
  const ranges: PlanarDenseChunkedEventRange[] = [];
  let start = 0;
  while (start < events.length) {
    const firstVisible = visibleBefore(start);
    const remainingVisible = visibleEnds.length - firstVisible;
    const finalLength = rangeLength(start, events.length);
    if (remainingVisible <= MAX_MINI_BLOCK_ITEMS && finalLength !== undefined) {
      ranges.push({ start, end: events.length, visibleCount: remainingVisible, isLast: true });
      break;
    }

    let selected: PlanarDenseChunkedEventRange | undefined;
    let target = 1;
    const maxTarget = Math.min(MAX_MINI_BLOCK_ITEMS, remainingVisible - 1, 0x7fff);
    while (target * 2 <= maxTarget) target *= 2;
    for (; target >= 2; target /= 2) {
      let end = eventEndAfterVisibleCount(start, target);
      const nextVisibleIndex = firstVisible + target;
      if (nextVisibleIndex < visibleEnds.length) {
        end = Math.max(end, visibleEnds[nextVisibleIndex]! - 1);
      }
      const chunkBytes = rangeLength(start, end);
      if (chunkBytes !== undefined && chunkBytes <= MAX_MINI_BLOCK_BYTES) {
        selected = { start, end, visibleCount: target, isLast: false };
        break;
      }
    }
    if (selected === undefined && remainingVisible > 2) {
      const end = eventEndAfterVisibleCount(start, 2);
      if (rangeLength(start, end) !== undefined) {
        selected = { start, end, visibleCount: 2, isLast: false };
      }
    }
    if (selected === undefined) return undefined;
    ranges.push(selected);
    start = selected.end;
  }
  if (ranges.length === 0) return undefined;
  return ranges;
}
