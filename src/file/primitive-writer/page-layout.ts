import { LanceError } from '../../errors.js';
import type { FsstEncoder } from '../fsst.js';
import { concatBytes, encodeProtoBytes } from '../../protobuf/writer.js';

export const PAGE_LAYOUT_TYPE = 'type.googleapis.com/lance.encodings21.PageLayout';
export const PLANAR_LAYOUT_TYPE = 'type.googleapis.com/lance.encodings23.PlanarLayout';
export const MAX_MINI_BLOCK_BYTES = 32_768;
export const MAX_MINI_BLOCK_ITEMS = 1 << 15;
export const MAX_PLANAR_SPARSE_DOMAIN_SIZE = 0xffff_fffe;

export function alignEight(value: number): number {
  return Math.ceil(value / 8) * 8;
}

export function fsstCompressiveEncoding(fsst: FsstEncoder, values: Uint8Array): Uint8Array {
  return encodeProtoBytes(6, concatBytes([
    encodeProtoBytes(1, fsst.symbolTable),
    encodeProtoBytes(2, values),
  ]));
}

export function maxChunkItems(bitWidth: number, hasDefinition: boolean): number {
  let count = 1;
  const definitionLimit = hasDefinition ? 1 << 14 : MAX_MINI_BLOCK_ITEMS;
  const chunkLength = (items: number): number => {
    const definitionSize = hasDefinition ? items * 2 : 0;
    const valueSize = bitWidth === 1 ? Math.ceil(items / 8) : items * bitWidth / 8;
    const headerSize = alignEight(hasDefinition ? 6 : 4);
    const valueStart = alignEight(headerSize + definitionSize);
    return alignEight(valueStart + valueSize);
  };
  if (chunkLength(count) > MAX_MINI_BLOCK_BYTES) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Fixed-size values larger than a mini-block are not supported');
  }
  while (count < definitionLimit) {
    const next = count * 2;
    if (chunkLength(next) > MAX_MINI_BLOCK_BYTES) break;
    count = next;
  }
  if (count === 1) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Fixed-size values of this width require a FullZip page');
  }
  return count;
}

export const MIN_FULL_ZIP_GENERAL_COMPRESSION_BYTES = 32 * 1024;
