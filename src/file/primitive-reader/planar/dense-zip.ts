import { LanceError } from '../../../errors.js';
import type { LancePageMetadata } from '../../column-metadata.js';
import type { LancePrimitiveLevelItem, LanceRepDefLayer } from '../types.js';
import {
  definitionLevelsForLayer, isListRepDefLayer, maxDefinitionLevel, maxVisibleDefinitionLevel,
} from '../page-layout.js';
import { fullZipControlWordBytes } from '../full-zip/layout.js';
import { decodeFullZipOffsets } from '../full-zip/offsets.js';

interface PlanarDenseZipEvent {
  readonly repetitionLevel: number;
  readonly definitionLevel: number;
  readonly hasVisibleValue: boolean;
}

type PlanarDenseZipValueDecoder = (
  data: Uint8Array,
  view: DataView,
  valueOffset: number,
  rowEnd: number,
  event: PlanarDenseZipEvent,
) => Promise<{
  readonly nextOffset: number;
  readonly value: LancePrimitiveLevelItem['value'];
}>;

export async function decodePlanarDenseZippedEvents(
  page: LancePageMetadata,
  layers: readonly LanceRepDefLayer[],
  bitsRepetition: number,
  bitsDefinition: number,
  numItems: bigint,
  numVisibleItems: bigint,
  buffers: readonly Uint8Array[],
  decodeValue: PlanarDenseZipValueDecoder,
): Promise<LancePrimitiveLevelItem[]> {
  if (page.numRows > BigInt(Number.MAX_SAFE_INTEGER) ||
      numItems > BigInt(Number.MAX_SAFE_INTEGER) ||
      numVisibleItems > BigInt(Number.MAX_SAFE_INTEGER) ||
      numVisibleItems > numItems || buffers.length !== 2) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Dense Planar Zipped page is too large or has invalid buffers');
  }
  const data = buffers[0]!;
  const offsets = decodeFullZipOffsets(buffers[1]!, page.numRows, data.byteLength);
  const maxRepetition = layers.filter(isListRepDefLayer).length;
  const maxDefinition = maxDefinitionLevel(layers);
  const maxVisibleDefinition = maxVisibleDefinitionLevel(layers);
  const controlWordBytes = fullZipControlWordBytes(bitsRepetition + bitsDefinition);
  if (controlWordBytes === 0) {
    throw new LanceError('CORRUPT_FILE', 'Dense Planar Zipped repetition requires control words');
  }
  const repetitionMask = bitsRepetition === 0
    ? 0n
    : (1n << BigInt(bitsRepetition)) - 1n;
  const definitionMask = bitsDefinition === 0
    ? 0n
    : (1n << BigInt(bitsDefinition)) - 1n;
  const allowedDefinitions = new Set<number>();
  let allowedDefinition = 0;
  for (const layer of layers) {
    const width = definitionLevelsForLayer(layer);
    for (let bit = 0; bit < width; bit += 1) allowedDefinitions.add(++allowedDefinition);
  }
  const view = new DataView(data.buffer, data.byteOffset, data.byteLength);
  const items: LancePrimitiveLevelItem[] = [];
  let offset = 0;
  let eventCount = 0n;
  let visibleCount = 0n;
  for (let row = 0; row < Number(page.numRows); row += 1) {
    if (BigInt(offset) !== offsets[row]) {
      throw new LanceError('CORRUPT_FILE', 'Dense Planar Zipped row index does not match an event boundary');
    }
    const rowEnd = Number(offsets[row + 1]!);
    let rowHasEvent = false;
    while (offset < rowEnd) {
      if (offset + controlWordBytes > rowEnd) {
        throw new LanceError('CORRUPT_FILE', 'Dense Planar Zipped control word is truncated');
      }
      let controlWord = 0n;
      if (controlWordBytes === 1) controlWord = BigInt(view.getUint8(offset));
      else if (controlWordBytes === 2) controlWord = BigInt(view.getUint16(offset, true));
      else controlWord = BigInt(view.getUint32(offset, true));
      offset += controlWordBytes;
      const definition = Number(controlWord & definitionMask);
      const repetition = Number((controlWord >> BigInt(bitsDefinition)) & repetitionMask);
      if (definition > maxDefinition ||
          (definition !== 0 && !allowedDefinitions.has(definition)) ||
          repetition > maxRepetition ||
          (controlWord >> BigInt(bitsDefinition + bitsRepetition)) !== 0n ||
          (rowHasEvent ? repetition === maxRepetition : repetition !== maxRepetition)) {
        throw new LanceError('CORRUPT_FILE', 'Dense Planar Zipped control word has invalid repetition or definition levels');
      }
      rowHasEvent = true;
      eventCount += 1n;
      const hasVisibleValue = definition <= maxVisibleDefinition;
      if (hasVisibleValue) visibleCount += 1n;
      const event = { repetitionLevel: repetition, definitionLevel: definition, hasVisibleValue };
      const decoded = await decodeValue(data, view, offset, rowEnd, event);
      if (!Number.isSafeInteger(decoded.nextOffset) || decoded.nextOffset < offset ||
          decoded.nextOffset > rowEnd) {
        throw new LanceError('CORRUPT_FILE', 'Dense Planar Zipped value frame has an invalid range');
      }
      offset = decoded.nextOffset;
      items.push({
        repetitionLevel: repetition,
        definitionLevel: definition,
        value: decoded.value,
      });
    }
    if (!rowHasEvent || offset !== rowEnd) {
      throw new LanceError('CORRUPT_FILE', 'Dense Planar Zipped row index does not span its events');
    }
  }
  if (offset !== data.byteLength || eventCount !== numItems || visibleCount !== numVisibleItems) {
    throw new LanceError('CORRUPT_FILE', 'Dense Planar Zipped event counts do not match its descriptor');
  }
  return items;
}
