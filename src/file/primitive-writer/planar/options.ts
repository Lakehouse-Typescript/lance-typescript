import { LanceError } from '../../../errors.js';
import type { LanceFieldDescriptor } from '../../descriptor.js';
import type { LanceBufferCompression, LanceCompressionEncoders } from '../../compression.js';
import { MIN_FULL_ZIP_GENERAL_COMPRESSION_BYTES } from '../page-layout.js';
import { fieldMetadataText, fixedSizeListType } from '../fields.js';
import { makeConstantPage } from '../constant-page.js';
import type { PlanarAlpMode } from './alp.js';
import { serializedPlanarPageSize } from './page-size.js';

type PlanarByteStreamSplitMode = 'off' | 'on' | 'auto';
type PlanarAxisDeltaMode =
  | { readonly kind: 'off' }
  | { readonly kind: 'auto'; readonly axis?: number }
  | { readonly kind: 'on'; readonly axis: number };

export interface PlanarGeneralCompressionSettings {
  readonly scheme: LanceBufferCompression;
  readonly level?: number;
}

export interface PlanarDictionaryItemCandidate {
  readonly compression: Uint8Array;
  readonly buffer: Uint8Array;
  readonly generalCompressionAllowed?: boolean;
}

const PLANAR_ALP_MODE_METADATA_KEY = 'lance-encoding:alp';
export const PLANAR_BYTE_STREAM_SPLIT_MODE_METADATA_KEY = 'lance-encoding:bss';
export const PLANAR_AXIS_DELTA_MODE_METADATA_KEY = 'lance-encoding:axis-delta';
export const PLANAR_CODECS_METADATA_KEY = 'lance-encoding:planar-codecs';
export const PLANAR_GENERAL_COMPRESSION_METADATA_KEY = 'lance-encoding:compression';
export const PLANAR_GENERAL_COMPRESSION_LEVEL_METADATA_KEY = 'lance-encoding:compression-level';
const PLANAR_DICTIONARY_VALUES_COMPRESSION_METADATA_KEY = 'lance-encoding:dict-values-compression';
const PLANAR_DICTIONARY_VALUES_COMPRESSION_LEVEL_METADATA_KEY = 'lance-encoding:dict-values-compression-level';
const PLANAR_DICTIONARY_DIVISOR_METADATA_KEY = 'lance-encoding:dict-divisor';
const PLANAR_DICTIONARY_SIZE_RATIO_METADATA_KEY = 'lance-encoding:dict-size-ratio';

interface LanceDictionarySettings {
  readonly minimumValues: number;
  readonly divisor: number;
  readonly maximumCardinality: number;
  readonly sizeRatio: number;
}

function planarAlpMode(field: LanceFieldDescriptor): PlanarAlpMode {
  const encodedMode = field.metadata.get(PLANAR_ALP_MODE_METADATA_KEY);
  if (encodedMode === undefined) return 'auto';
  let mode: string;
  try {
    mode = new TextDecoder('utf-8', { fatal: true }).decode(encodedMode);
  } catch {
    throw new LanceError('INVALID_ARGUMENT', 'Field metadata lance-encoding:alp must be valid UTF-8');
  }
  if (mode !== 'off' && mode !== 'on' && mode !== 'auto') {
    throw new LanceError('INVALID_ARGUMENT', 'Field metadata lance-encoding:alp must be off, on, or auto');
  }
  return mode;
}

export function planarByteStreamSplitMode(field: LanceFieldDescriptor): PlanarByteStreamSplitMode {
  const value = fieldMetadataText(field, PLANAR_BYTE_STREAM_SPLIT_MODE_METADATA_KEY) ?? 'auto';
  if (value !== 'off' && value !== 'on' && value !== 'auto') {
    throw new LanceError('INVALID_ARGUMENT', 'Field metadata lance-encoding:bss must be off, on, or auto');
  }
  return value;
}

function planarBytePositionAverageEntropy(
  valueCount: number,
  valueBits: 16 | 32 | 64,
  byteAt: (valueIndex: number, bytePosition: number) => number | undefined,
): number | undefined {
  const bytesPerValue = valueBits / 8;
  const sampleCount = Math.min(64, valueCount);
  if (sampleCount === 0) return undefined;
  let entropySum = 0;
  for (let bytePosition = 0; bytePosition < bytesPerValue; bytePosition += 1) {
    const counts = new Uint32Array(256);
    for (let index = 0; index < sampleCount; index += 1) {
      const byte = byteAt(index, bytePosition) ?? 0;
      counts[byte] = counts[byte]! + 1;
    }
    let entropy = 0;
    for (const count of counts) {
      if (count === 0) continue;
      const probability = count / sampleCount;
      entropy -= probability * Math.log2(probability);
    }
    entropySum += entropy;
  }
  return entropySum / bytesPerValue;
}

export function planarByteStreamSplitShouldUse(
  field: LanceFieldDescriptor,
  values: readonly (Uint8Array | null)[],
  valueBits: number,
): boolean {
  if (valueBits !== 16 && valueBits !== 32 && valueBits !== 64) return false;
  const mode = planarByteStreamSplitMode(field);
  if (mode === 'off') return false;
  const scalarType = planarFixedSizeListScalarType(field.logicalType);
  const isHalfFloat = scalarType === 'halffloat' || scalarType === 'lance.bfloat16';
  if (valueBits === 16 && !isHalfFloat) return false;
  if (mode === 'on') return values.length > 0;
  if (valueBits !== 16 && scalarType !== 'float' && scalarType !== 'double') return false;
  const bytesPerValue = valueBits / 8;
  const averageEntropy = planarBytePositionAverageEntropy(values.length, valueBits, (index, bytePosition) => {
    const value = values[index];
    if (value !== null && value !== undefined && value.byteLength !== bytesPerValue) {
      throw new LanceError('INTERNAL_ERROR', 'ByteStreamSplit input does not match its scalar width');
    }
    return value?.[bytePosition];
  });
  return averageEntropy !== undefined && averageEntropy < 4;
}

export function planarAlpShouldScan(
  field: LanceFieldDescriptor,
  bytes: Uint8Array,
  valueBits: 32 | 64,
): boolean {
  const mode = planarAlpMode(field);
  if (mode === 'off') return false;
  if (mode === 'on') return true;

  const bytesPerValue = valueBits / 8;
  const valueCount = Math.floor(bytes.byteLength / bytesPerValue);
  const averageEntropy = planarBytePositionAverageEntropy(valueCount, valueBits, (index, bytePosition) =>
    bytes[index * bytesPerValue + bytePosition]);
  return averageEntropy !== undefined && averageEntropy < 4.6;
}

export function planarUsesCurrentCodecs(field: LanceFieldDescriptor): boolean {
  const mode = fieldMetadataText(field, PLANAR_CODECS_METADATA_KEY) ?? 'pylance-15';
  if (mode !== 'pylance-15' && mode !== 'current') {
    throw new LanceError('INVALID_ARGUMENT',
      `Field metadata ${PLANAR_CODECS_METADATA_KEY} must be pylance-15 or current`);
  }
  return mode === 'current';
}

export function lanceDictionarySettings(field: LanceFieldDescriptor): LanceDictionarySettings {
  const runtime = globalThis as typeof globalThis & {
    readonly process?: {
      readonly env?: Readonly<Record<string, string | undefined>>;
    };
  };
  const environment = runtime.process?.env;
  const parseInteger = (value: string, label: string, minimum: number): number => {
    if (!/^(?:0|[1-9]\d*)$/u.test(value)) {
      throw new LanceError('INVALID_ARGUMENT', `${label} must be a non-negative integer`);
    }
    const parsed = Number(value);
    if (!Number.isSafeInteger(parsed) || parsed < minimum) {
      throw new LanceError('INVALID_ARGUMENT', `${label} must be at least ${minimum}`);
    }
    return parsed;
  };
  const minimumValues = parseInteger(
    environment?.LANCE_ENCODING_DICT_TOO_SMALL ?? '100',
    'LANCE_ENCODING_DICT_TOO_SMALL',
    0,
  );
  const divisorText = fieldMetadataText(field, PLANAR_DICTIONARY_DIVISOR_METADATA_KEY) ??
    environment?.LANCE_ENCODING_DICT_DIVISOR ?? '2';
  const divisor = parseInteger(divisorText, PLANAR_DICTIONARY_DIVISOR_METADATA_KEY, 2);
  const maximumCardinality = parseInteger(
    environment?.LANCE_ENCODING_DICT_MAX_CARDINALITY ?? '100000',
    'LANCE_ENCODING_DICT_MAX_CARDINALITY',
    0,
  );
  const ratioText = fieldMetadataText(field, PLANAR_DICTIONARY_SIZE_RATIO_METADATA_KEY) ??
    environment?.LANCE_ENCODING_DICT_SIZE_RATIO ?? '0.8';
  const sizeRatio = Number(ratioText);
  if (ratioText.trim().length === 0 || !Number.isFinite(sizeRatio) || sizeRatio < 0 || sizeRatio > 1) {
    throw new LanceError('INVALID_ARGUMENT', 'Dictionary size ratio must be between 0 and 1');
  }
  return { minimumValues, divisor, maximumCardinality, sizeRatio };
}

export function lanceDictionaryCardinalityLimit(
  valueCount: number,
  settings: LanceDictionarySettings,
): number {
  return Math.min(settings.maximumCardinality, Math.floor(valueCount / settings.divisor));
}

export function planarDictionaryMeetsSizeRatio(
  candidate: ReturnType<typeof makeConstantPage>,
  rawPage: ReturnType<typeof makeConstantPage>,
  sizeRatio: number,
): boolean {
  const denominator = 1_000_000_000n;
  const numerator = BigInt(Math.floor(sizeRatio * Number(denominator)));
  return serializedPlanarPageSize(candidate) * denominator <=
    serializedPlanarPageSize(rawPage) * numerator;
}

export function planarFixedSizeListScalarType(logicalType: string): string {
  let scalarType = logicalType;
  let fixed = fixedSizeListType(scalarType);
  while (fixed !== undefined) {
    scalarType = fixed.itemType;
    fixed = fixedSizeListType(scalarType);
  }
  return scalarType;
}

export function planarPcodecSettings(
  field: LanceFieldDescriptor,
  scalarType: string,
): { readonly width: 16 | 32 | 64; readonly compressionLevel: number } | undefined {
  if (fieldMetadataText(field, PLANAR_GENERAL_COMPRESSION_METADATA_KEY) !== 'pcodec') return undefined;
  const width = scalarType === 'halffloat' ? 16 : scalarType === 'float' ? 32 : scalarType === 'double' ? 64 : undefined;
  if (width === undefined) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Pcodec requires a float16, float32, or float64 field');
  }
  const encodedLevel = fieldMetadataText(field, PLANAR_GENERAL_COMPRESSION_LEVEL_METADATA_KEY);
  let compressionLevel = 8;
  if (encodedLevel !== undefined) {
    if (!/^-?\d+$/u.test(encodedLevel)) {
      throw new LanceError('INVALID_ARGUMENT', 'Pcodec compression level must be an integer');
    }
    const level = Number(encodedLevel);
    if (!Number.isSafeInteger(level) || level < 0 || level > 12) {
      throw new LanceError('INVALID_ARGUMENT', 'Pcodec compression level must be between 0 and 12');
    }
    compressionLevel = level;
  }
  return { width, compressionLevel };
}

export function planarAxisDeltaMode(field: LanceFieldDescriptor): PlanarAxisDeltaMode {
  const value = fieldMetadataText(field, PLANAR_AXIS_DELTA_MODE_METADATA_KEY) ?? 'auto';
  if (value === 'off') return { kind: 'off' };
  if (value === 'auto') return { kind: 'auto' };
  const match = /^(auto|on):(0|[1-9]\d*)$/u.exec(value);
  if (match === null) {
    throw new LanceError(
      'INVALID_ARGUMENT',
      'Field metadata lance-encoding:axis-delta must be off, auto, auto:<axis>, or on:<axis>',
    );
  }
  const axis = Number(match[2]);
  if (!Number.isSafeInteger(axis)) {
    throw new LanceError('INVALID_ARGUMENT', 'AxisDelta axis must be a non-negative safe integer');
  }
  return match[1] === 'on' ? { kind: 'on', axis } : { kind: 'auto', axis };
}

export function planarGeneralCompressionSettings(
  field: LanceFieldDescriptor,
): PlanarGeneralCompressionSettings | undefined {
  const value = fieldMetadataText(field, PLANAR_GENERAL_COMPRESSION_METADATA_KEY);
  const encodedLevel = fieldMetadataText(field, PLANAR_GENERAL_COMPRESSION_LEVEL_METADATA_KEY);
  if (value === 'fsst') {
    if (encodedLevel !== undefined) {
      throw new LanceError(
        'INVALID_ARGUMENT',
        'Field metadata lance-encoding:compression-level requires lz4 or zstd compression',
      );
    }
    return undefined;
  }
  if (value === undefined || value === 'none') {
    if (encodedLevel !== undefined) {
      throw new LanceError(
        'INVALID_ARGUMENT',
        'Field metadata lance-encoding:compression-level requires lz4 or zstd compression',
      );
    }
    return undefined;
  }
  if (value !== 'lz4' && value !== 'zstd') {
    throw new LanceError(
      'UNSUPPORTED_FEATURE',
      'General compression supports lz4 and zstd',
    );
  }
  if (encodedLevel === undefined) return { scheme: value };
  if (!/^-?\d+$/u.test(encodedLevel)) {
    throw new LanceError('INVALID_ARGUMENT', 'Compression level must be an integer');
  }
  const level = Number(encodedLevel);
  if (!Number.isSafeInteger(level)) {
    throw new LanceError('INVALID_ARGUMENT', 'Compression level must fit a safe integer');
  }
  if (value === 'lz4') {
    throw new LanceError('INVALID_ARGUMENT', 'LZ4 does not support compression levels');
  }
  if (level < -131_072 || level > 22) {
    throw new LanceError('INVALID_ARGUMENT', 'Zstandard compression level must be between -131072 and 22');
  }
  return { scheme: value, level };
}

export function planarGeneralCompressionCandidates(
  field: LanceFieldDescriptor,
  values: readonly Uint8Array[],
  compressionEncoders: LanceCompressionEncoders | undefined,
): readonly PlanarGeneralCompressionSettings[] {
  const metadataValue = fieldMetadataText(field, PLANAR_GENERAL_COMPRESSION_METADATA_KEY);
  const configured = planarGeneralCompressionSettings(field);
  if (configured !== undefined) return [configured];
  if (metadataValue !== undefined || compressionEncoders === undefined ||
      !values.some((value) => value.byteLength >= MIN_FULL_ZIP_GENERAL_COMPRESSION_BYTES)) {
    return [];
  }
  return [
    ...(compressionEncoders.lz4 === undefined ? [] : [{ scheme: 'lz4' as const }]),
    ...(compressionEncoders.zstd === undefined ? [] : [{ scheme: 'zstd' as const }]),
  ];
}

export function planarDictionaryValuesCompressionSettings(
  field: LanceFieldDescriptor,
): PlanarGeneralCompressionSettings | undefined {
  const runtime = globalThis as typeof globalThis & {
    readonly process?: {
      readonly env?: Readonly<Record<string, string | undefined>>;
    };
  };
  const value = fieldMetadataText(field, PLANAR_DICTIONARY_VALUES_COMPRESSION_METADATA_KEY) ??
    runtime.process?.env?.LANCE_ENCODING_DICT_VALUES_COMPRESSION ?? 'lz4';
  const encodedLevel = fieldMetadataText(field, PLANAR_DICTIONARY_VALUES_COMPRESSION_LEVEL_METADATA_KEY) ??
    runtime.process?.env?.LANCE_ENCODING_DICT_VALUES_COMPRESSION_LEVEL;
  if (value === 'none') {
    if (encodedLevel !== undefined) {
      throw new LanceError(
        'INVALID_ARGUMENT',
        'Dictionary value compression level requires lz4 or zstd compression',
      );
    }
    return undefined;
  }
  if (value !== 'lz4' && value !== 'zstd') {
    throw new LanceError(
      'INVALID_ARGUMENT',
      'Dictionary value compression must be lz4, zstd, or none',
    );
  }
  if (encodedLevel === undefined) return { scheme: value };
  if (!/^-?\d+$/u.test(encodedLevel)) {
    throw new LanceError('INVALID_ARGUMENT', 'Dictionary value compression level must be an integer');
  }
  const level = Number(encodedLevel);
  if (!Number.isSafeInteger(level)) {
    throw new LanceError('INVALID_ARGUMENT', 'Dictionary value compression level must fit a safe integer');
  }
  if (value === 'lz4') {
    throw new LanceError('INVALID_ARGUMENT', 'LZ4 dictionary value compression does not support a level');
  }
  if (level < -131_072 || level > 22) {
    throw new LanceError('INVALID_ARGUMENT', 'Zstandard dictionary value compression level must be between -131072 and 22');
  }
  return { scheme: value, level };
}
