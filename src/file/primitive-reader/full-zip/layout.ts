import { LanceError } from '../../../errors.js';
import { asBytes, asInteger, readPackedVarints, readProtoFields } from '../../../protobuf/wire.js';
import type { LancePackedStructValue, LancePrimitiveLevelItem, LanceRepDefLayer } from '../types.js';
import type { MiniBlockFixedSizeListLayer } from '../mini-block/layout.js';
import { flatCompression } from '../page-layout.js';
import { parseFullZipFixedSizeListEncoding } from './fixed-size-list.js';

export interface FullZipFixedSizeListEncoding {
  readonly layers: readonly MiniBlockFixedSizeListLayer[];
  readonly leafKind: 'flat' | 'constant';
  readonly leafEncoding: Uint8Array;
}

export interface FullZipPackedFixedSizeListLayout {
  readonly encoding: FullZipFixedSizeListEncoding;
  readonly dimensions: readonly number[];
  readonly itemType: string;
  readonly rowBytes: number;
}

export interface FullZipValueLayout {
  readonly bitsPerValue: number;
  readonly numItems: bigint;
  readonly layers: readonly LanceRepDefLayer[];
  readonly fixedSizeList: FullZipFixedSizeListEncoding | undefined;
}

export interface VariablePackedStructFieldEncoding {
  readonly kind: 'fixed' | 'variable';
  readonly bits: number;
  readonly valueEncoding: Uint8Array;
  readonly children?: readonly VariablePackedStructFieldEncoding[];
}

export interface FullZipVariablePackedStructLayout {
  readonly bitsPerOffset: 32 | 64;
  readonly numItems: bigint;
  readonly numVisibleItems: bigint;
  readonly repetitionBits: number;
  readonly definitionBits: number;
  readonly maxRepetition: number;
  readonly maxVisibleDefinition: number;
  readonly layers: readonly LanceRepDefLayer[];
  readonly fields: readonly VariablePackedStructFieldEncoding[];
}

export interface DecodedFullZipPackedStructRows {
  readonly values: readonly (LancePackedStructValue | null)[];
  readonly items: readonly LancePrimitiveLevelItem[];
  readonly numRows: bigint;
  readonly repetitions: readonly number[];
  readonly definitionLevels: readonly number[];
  readonly layers: readonly LanceRepDefLayer[];
}

export function fullZipValueLayout(bytes: Uint8Array): FullZipValueLayout {
  let bitsRep = 0n;
  let bitsDef = 0n;
  let bitsPerValue: bigint | undefined;
  let numItems: bigint | undefined;
  let numVisibleItems: bigint | undefined;
  let valueCompression: Uint8Array | undefined;
  const layers: bigint[] = [];
  for (const field of readProtoFields(bytes)) {
    if (field.number === 1) bitsRep = asInteger(field, 'full-zip repetition width');
    else if (field.number === 2) bitsDef = asInteger(field, 'full-zip definition width');
    else if (field.number === 3) bitsPerValue = asInteger(field, 'full-zip value width');
    else if (field.number === 4) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Variable-width full-zip pages are not supported');
    } else if (field.number === 5) numItems = asInteger(field, 'full-zip item count');
    else if (field.number === 6) numVisibleItems = asInteger(field, 'full-zip visible item count');
    else if (field.number === 7) valueCompression = asBytes(field, 'full-zip value encoding');
    else if (field.number === 8) layers.push(...(field.wireType === 2
      ? readPackedVarints(asBytes(field, 'full-zip structural layers'))
      : [asInteger(field, 'full-zip structural layer')]));
  }
  if (layers.some((layer) => layer < 1n || layer > 6n)) {
    throw new LanceError('CORRUPT_FILE', 'Full-zip page has invalid structural layers');
  }
  if (bitsRep !== 0n || bitsDef !== 0n || layers.some((layer) => layer !== 1n)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Nullable or nested full-zip pages need structural decoding');
  }
  if (numItems !== numVisibleItems) {
    throw new LanceError('CORRUPT_FILE', 'Full-zip item counts are inconsistent');
  }
  if (valueCompression === undefined || bitsPerValue === undefined || numItems === undefined) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Full-zip page does not have fixed-width values');
  }
  const compressions = readProtoFields(valueCompression)
    .filter((field) => field.number >= 1 && field.number <= 13);
  if (compressions.length !== 1) {
    throw new LanceError('CORRUPT_FILE', 'Full-zip value encoding must contain exactly one variant');
  }
  let fixedSizeList: FullZipFixedSizeListEncoding | undefined;
  if (compressions[0]!.number === 1) {
    if (bitsPerValue <= 0n || bitsPerValue > 0xffff_ffffn) {
      throw new LanceError('CORRUPT_FILE', 'Full-zip scalar value width is invalid');
    }
    flatCompression(asBytes(compressions[0]!, 'flat value encoding'), Number(bitsPerValue));
  } else if (compressions[0]!.number === 11) {
    fixedSizeList = parseFullZipFixedSizeListEncoding(asBytes(compressions[0]!, 'FixedSizeList value encoding'));
    const legacyZeroWidthNulls = bitsPerValue === 0n &&
      fixedSizeList.leafKind === 'constant' &&
      fixedSizeList.layers.every((layer) => !layer.hasValidity);
    if ((bitsPerValue === 0n && !legacyZeroWidthNulls) ||
        bitsPerValue > BigInt(Number.MAX_SAFE_INTEGER) || bitsPerValue % 8n !== 0n) {
      throw new LanceError('CORRUPT_FILE', 'Full-zip FixedSizeList value width must be byte aligned and addressable');
    }
  } else {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Full-zip value encoding is not flat or FixedSizeList');
  }
  return {
    bitsPerValue: Number(bitsPerValue),
    numItems,
    layers: layers.map((layer) => Number(layer) as LanceRepDefLayer),
    fixedSizeList,
  };
}

export interface FullZipPerValueScalarLayout {
  readonly bitsPerOffset: 32 | 64;
  readonly bitsPerValue?: number;
  readonly numItems: bigint;
  readonly numVisibleItems: bigint;
  readonly valueEncoding: Uint8Array;
  readonly repetitionBits: number;
  readonly definitionBits: number;
  readonly maxRepetition: number;
  readonly maxVisibleDefinition: number;
  readonly nullable: boolean;
  readonly layers: readonly LanceRepDefLayer[];
}

export function fullZipControlWordBytes(bits: number): number {
  if (bits === 0) return 0;
  if (bits <= 8) return 1;
  if (bits <= 16) return 2;
  if (bits <= 32) return 4;
  throw new LanceError('UNSUPPORTED_FEATURE', 'FullZip control word is wider than 32 bits');
}
