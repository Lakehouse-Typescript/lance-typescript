import { LanceError } from '../../errors.js';
import type { LanceFileReader } from '../reader.js';
import type { LancePageMetadata } from '../column-metadata.js';
import { asBytes, asInteger, readProtoFields } from '../../protobuf/wire.js';
import { parseLanceBufferCompression, type LanceBufferCompression } from '../compression.js';
import type { LanceRepDefLayer } from './types.js';
import type { FlatCompressionLayout } from './mini-block/levels.js';

export function pageLayout(page: LancePageMetadata): { readonly kind: number; readonly value: Uint8Array } {
  const encoding = page.encoding;
  if (encoding.location.kind !== 'direct' || encoding.layoutPayload === undefined) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Page encoding is not an inline stable page layout');
  }
  if (!encoding.typeUrl?.endsWith('/lance.encodings21.PageLayout')) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Page encoding does not use the stable 2.1 page layout');
  }
  const layouts = readProtoFields(encoding.layoutPayload)
    .filter((field) => field.number >= 1 && field.number <= 4);
  if (layouts.length !== 1) {
    throw new LanceError('CORRUPT_FILE', 'Page layout must contain exactly one layout variant');
  }
  const layout = layouts[0]!;
  return { kind: layout.number, value: asBytes(layout, 'page layout') };
}

export function flatCompression(bytes: Uint8Array, expectedBits: number): LanceBufferCompression | undefined {
  let bitsPerValue: bigint | undefined;
  let dataCompression: Uint8Array | undefined;
  for (const field of readProtoFields(bytes)) {
    if (field.number === 1) bitsPerValue = asInteger(field, 'flat bits per value');
    else if (field.number === 2) dataCompression = asBytes(field, 'flat data compression');
  }
  if (bitsPerValue !== BigInt(expectedBits)) {
    throw new LanceError('CORRUPT_FILE', 'Flat value width does not match the page layout');
  }
  return dataCompression === undefined
    ? undefined
    : parseLanceBufferCompression(dataCompression, 'Flat buffer');
}

export async function decodeFlatBuffer(
  reader: LanceFileReader,
  encoded: Uint8Array,
  compression: FlatCompressionLayout,
  expectedBytes: number,
): Promise<Uint8Array> {
  let decoded = encoded;
  for (const scheme of compression.outer) {
    decoded = await reader.decompressBuffer(scheme, decoded);
  }
  if (compression.buffer !== undefined) {
    decoded = await reader.decompressBuffer(compression.buffer, decoded, expectedBytes);
  }
  if (decoded.byteLength !== expectedBytes) {
    throw new LanceError('CORRUPT_FILE', 'Flat buffer length does not match its value count');
  }
  return decoded;
}

export function isListRepDefLayer(layer: bigint | number): boolean {
  return layer === 2 || layer === 2n || layer === 4 || layer === 4n ||
    layer === 5 || layer === 5n || layer === 6 || layer === 6n;
}

export function definitionLevelsForLayer(layer: LanceRepDefLayer): number {
  if (layer === 3 || layer === 4 || layer === 5) return 1;
  if (layer === 6) return 2;
  return 0;
}

export function maxVisibleDefinitionLevel(layers: readonly LanceRepDefLayer[]): number {
  let max = 0;
  for (const layer of layers) {
    if (isListRepDefLayer(layer)) break;
    max += definitionLevelsForLayer(layer);
  }
  return max;
}

export function maxDefinitionLevel(layers: readonly LanceRepDefLayer[]): number {
  return layers.reduce((sum, layer) => sum + definitionLevelsForLayer(layer), 0);
}

export function alignedEight(value: number): number {
  return Math.ceil(value / 8) * 8;
}

export function encodingVariant(bytes: Uint8Array, label: string): { readonly number: number; readonly value: Uint8Array } {
  const variants = readProtoFields(bytes).filter((field) => field.number >= 1 && field.number <= 13);
  if (variants.length !== 1) {
    throw new LanceError('CORRUPT_FILE', `${label} must contain exactly one encoding variant`);
  }
  return { number: variants[0]!.number, value: asBytes(variants[0]!, label) };
}
