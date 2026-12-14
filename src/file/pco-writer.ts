import { LanceError } from '../errors.js';
import { floatBitsToNumber, numberToFloatBits } from './pco.js';

type PcoFloatWidth = 16 | 32 | 64;
// The Pco reader bounds dictionary allocations to this many entries.
const MAX_PCO_DICTIONARY_ITEMS = 1 << 24;

class PcoBitWriter {
  private readonly bytes: number[] = [];
  private bitOffset = 0;

  writeUnsigned(value: bigint, width: number, label: string): void {
    if (!Number.isInteger(width) || width < 0 || width > 128 || value < 0n ||
      (width === 0 ? value !== 0n : value >= (1n << BigInt(width)))) {
      throw new LanceError('INTERNAL_ERROR', `Pcodec ${label} does not fit its bit width`);
    }
    for (let bit = 0; bit < width; bit += 1) {
      if (this.bitOffset % 8 === 0) this.bytes.push(0);
      if (((value >> BigInt(bit)) & 1n) !== 0n) {
        const byte = Math.floor(this.bitOffset / 8);
        this.bytes[byte] = this.bytes[byte]! | (1 << (this.bitOffset % 8));
      }
      this.bitOffset += 1;
    }
  }

  writeAlignedBytes(value: Uint8Array, label: string): void {
    if (this.bitOffset % 8 !== 0) {
      throw new LanceError('INTERNAL_ERROR', `Pcodec ${label} is not byte aligned`);
    }
    for (const byte of value) this.bytes.push(byte);
    this.bitOffset += value.byteLength * 8;
  }

  alignWithZeroes(): void {
    while (this.bitOffset % 8 !== 0) this.writeUnsigned(0n, 1, 'padding');
  }

  finish(): Uint8Array {
    this.alignWithZeroes();
    return Uint8Array.from(this.bytes);
  }
}

function pcoFloatType(width: PcoFloatWidth): number {
  return width === 16 ? 9 : width === 32 ? 5 : 6;
}

function floatRawToOrdered(raw: bigint, width: PcoFloatWidth): bigint {
  const sign = 1n << BigInt(width - 1);
  const mask = (1n << BigInt(width)) - 1n;
  return (raw & sign) === 0n ? raw ^ sign : raw ^ mask;
}

function floatOrderedToRaw(ordered: bigint, width: PcoFloatWidth): bigint {
  const sign = 1n << BigInt(width - 1);
  const mask = (1n << BigInt(width)) - 1n;
  return (ordered & sign) !== 0n ? ordered ^ sign : ordered ^ mask;
}

function floatPrecisionBits(width: PcoFloatWidth): number {
  return width === 16 ? 10 : width === 32 ? 23 : 52;
}

function floatRoundToWidth(value: number, width: PcoFloatWidth): number {
  return floatBitsToNumber(numberToFloatBits(value, width), width);
}

function floatRoundTiesAwayFromZero(value: number, width: PcoFloatWidth): number {
  if (!Number.isFinite(value)) return value;
  const rounded = value < 0 ? -Math.round(-value) : Math.round(value);
  return floatRoundToWidth(rounded, width);
}

function bitWidth(value: bigint): number {
  return value === 0n ? 0 : value.toString(2).length;
}

function readLittleEndianWord(bytes: Uint8Array, offset: number, widthBytes: number): bigint {
  let result = 0n;
  for (let index = widthBytes - 1; index >= 0; index -= 1) {
    result = (result << 8n) | BigInt(bytes[offset + index]!);
  }
  return result;
}

function writeClassicRangeChunk(
  writer: PcoBitWriter,
  values: readonly bigint[],
  width: PcoFloatWidth,
): void {
  let lower = values[0]!;
  let upper = lower;
  for (let index = 1; index < values.length; index += 1) {
    const value = values[index]!;
    if (value < lower) lower = value;
    if (value > upper) upper = value;
  }
  const offsetBits = bitWidth(upper - lower);

  writer.writeUnsigned(0n, 4, 'classic mode');
  writer.writeUnsigned(0n, 4, 'no-delta mode');
  writeSingleBinLatentMetadata(writer, lower, offsetBits, width, 'range');
  writer.alignWithZeroes();

  writeLatentOffsets(writer, values, lower, offsetBits, 'range');
  writer.alignWithZeroes();
}

interface PcoAnsBin {
  readonly count: number;
  readonly lower: bigint;
  readonly upper: bigint;
  readonly offsetBits: number;
}

interface PcoAnsSymbolInfo {
  readonly weight: number;
  readonly minRenormBits: number;
  readonly renormBitCutoff: number;
  readonly nextStates: readonly number[];
}

interface PcoAnsEncoder {
  readonly tableSize: number;
  readonly symbolInfos: readonly PcoAnsSymbolInfo[];
}

interface PcoAnsCode {
  readonly value: number;
  readonly bitCount: number;
}

function comparePcoWords(left: bigint, right: bigint): number {
  return left < right ? -1 : left > right ? 1 : 0;
}

function pcoUnoptimizedAnsBinsLog(valueCount: number, compressionLevel: number): number {
  const logCount = Math.floor(Math.log2(valueCount));
  const fastBinsLog = Math.max(0, logCount - 4);
  return compressionLevel <= fastBinsLog
    ? compressionLevel
    : fastBinsLog + Math.floor((compressionLevel - fastBinsLog) / 2);
}

function pcoAnsBinIndex(value: bigint, upperBounds: readonly bigint[]): number {
  let lower = 0;
  let upper = upperBounds.length;
  while (lower < upper) {
    const middle = Math.floor((lower + upper) / 2);
    if (value <= upperBounds[middle]!) upper = middle;
    else lower = middle + 1;
  }
  return lower;
}

function buildPcoAnsBins(
  values: readonly bigint[],
  binsLog: number,
): { readonly bins: readonly PcoAnsBin[]; readonly symbols: Uint16Array } | undefined {
  const sampleCount = Math.min(values.length, 4096);
  const targetBinCount = Math.min(2 ** binsLog, sampleCount);
  if (targetBinCount < 2) return undefined;

  const sample = Array.from({ length: sampleCount }, (_, index) => {
    const sampleIndex = sampleCount === 1
      ? 0
      : Math.floor(index * (values.length - 1) / (sampleCount - 1));
    return values[sampleIndex]!;
  });
  sample.sort(comparePcoWords);

  const upperBounds: bigint[] = [];
  for (let index = 1; index < targetBinCount; index += 1) {
    const sampleIndex = Math.ceil(index * sampleCount / targetBinCount) - 1;
    const boundary = sample[sampleIndex]!;
    if (upperBounds.length === 0 || boundary > upperBounds[upperBounds.length - 1]!) {
      upperBounds.push(boundary);
    }
  }
  if (upperBounds.length === 0) return undefined;

  const rawBins = Array.from({ length: upperBounds.length + 1 }, () => ({
    count: 0,
    lower: undefined as bigint | undefined,
    upper: undefined as bigint | undefined,
  }));
  const symbols = new Uint16Array(values.length);
  for (let index = 0; index < values.length; index += 1) {
    const value = values[index]!;
    const binIndex = pcoAnsBinIndex(value, upperBounds);
    symbols[index] = binIndex;
    const bin = rawBins[binIndex]!;
    bin.count += 1;
    if (bin.lower === undefined || value < bin.lower) bin.lower = value;
    if (bin.upper === undefined || value > bin.upper) bin.upper = value;
  }

  const compactIndexes = new Uint16Array(rawBins.length);
  const bins: PcoAnsBin[] = [];
  for (let index = 0; index < rawBins.length; index += 1) {
    const bin = rawBins[index]!;
    if (bin.count === 0 || bin.lower === undefined || bin.upper === undefined) continue;
    compactIndexes[index] = bins.length;
    bins.push({
      count: bin.count,
      lower: bin.lower,
      upper: bin.upper,
      offsetBits: bitWidth(bin.upper - bin.lower),
    });
  }
  if (bins.length < 2) return undefined;
  for (let index = 0; index < symbols.length; index += 1) {
    symbols[index] = compactIndexes[symbols[index]!]!;
  }
  return { bins, symbols };
}

function pcoAnsWeights(
  bins: readonly PcoAnsBin[],
  valueCount: number,
  ansSizeLog: number,
): number[] {
  const tableSize = 2 ** ansSizeLog;
  const remainingWeight = tableSize - bins.length;
  const floatSurplus = bins.map((bin) => bin.count * remainingWeight / valueCount);
  const weights = floatSurplus.map((surplus) => 1 + Math.floor(surplus));
  let unassigned = tableSize - weights.reduce((sum, weight) => sum + weight, 0);
  const allocationOrder = floatSurplus
    .map((surplus, index) => ({ index, remainder: surplus - Math.floor(surplus) }))
    .sort((left, right) => right.remainder - left.remainder || left.index - right.index);
  for (let index = 0; index < unassigned; index += 1) {
    weights[allocationOrder[index % allocationOrder.length]!.index]! += 1;
  }
  unassigned = tableSize - weights.reduce((sum, weight) => sum + weight, 0);
  if (unassigned !== 0) {
    throw new LanceError('INTERNAL_ERROR', 'Pcodec ANS weights do not fill their table');
  }
  return weights;
}

function makePcoAnsEncoder(weights: readonly number[], ansSizeLog: number): PcoAnsEncoder {
  const tableSize = 2 ** ansSizeLog;
  const stateSymbols = new Array<number>(tableSize).fill(-1);
  let stride = Math.floor(3 * tableSize / 5);
  if (stride % 2 === 0) stride += 1;
  let step = 0;
  for (let symbol = 0; symbol < weights.length; symbol += 1) {
    for (let occurrence = 0; occurrence < weights[symbol]!; occurrence += 1) {
      stateSymbols[(stride * step) & (tableSize - 1)] = symbol;
      step += 1;
    }
  }
  if (step !== tableSize || stateSymbols.some((symbol) => symbol < 0)) {
    throw new LanceError('INTERNAL_ERROR', 'Pcodec ANS state table is incomplete');
  }

  const nextStates = weights.map(() => [] as number[]);
  for (let stateIndex = 0; stateIndex < stateSymbols.length; stateIndex += 1) {
    nextStates[stateSymbols[stateIndex]!]!.push(tableSize + stateIndex);
  }
  const symbolInfos = weights.map((weight, symbol) => {
    const maxState = 2 * weight - 1;
    const minRenormBits = ansSizeLog - Math.floor(Math.log2(maxState));
    return {
      weight,
      minRenormBits,
      renormBitCutoff: 2 * weight * 2 ** minRenormBits,
      nextStates: nextStates[symbol]!,
    };
  });
  return { tableSize, symbolInfos };
}

function encodePcoAnsSymbol(
  encoder: PcoAnsEncoder,
  state: number,
  symbol: number,
): { readonly nextState: number; readonly code: PcoAnsCode } {
  const info = encoder.symbolInfos[symbol];
  if (info === undefined) {
    throw new LanceError('INTERNAL_ERROR', 'Pcodec ANS symbol is outside its table');
  }
  const bitCount = state >= info.renormBitCutoff
    ? info.minRenormBits + 1
    : info.minRenormBits;
  const statePrefix = Math.floor(state / 2 ** bitCount);
  const nextState = info.nextStates[statePrefix - info.weight];
  if (nextState === undefined) {
    throw new LanceError('INTERNAL_ERROR', 'Pcodec ANS transition is outside its table');
  }
  return {
    nextState,
    code: { value: state % (2 ** bitCount), bitCount },
  };
}

interface PcoRangeAnsEncoding {
  readonly bins: readonly PcoAnsBin[];
  readonly symbols: Uint16Array;
  readonly weights: readonly number[];
  readonly ansSizeLog: number;
  readonly encoder: PcoAnsEncoder;
}

function buildPcoRangeAnsEncoding(
  values: readonly bigint[],
  compressionLevel: number,
): PcoRangeAnsEncoding | undefined {
  if (values.length === 0) return undefined;
  const binsLog = pcoUnoptimizedAnsBinsLog(values.length, compressionLevel);
  const trained = buildPcoAnsBins(values, binsLog);
  const range = rangeOf(values);
  const bins: readonly PcoAnsBin[] = trained?.bins ?? [{
    count: values.length,
    lower: range.lower,
    upper: range.upper,
    offsetBits: range.offsetBits,
  }];
  const symbols = trained?.symbols ?? new Uint16Array(values.length);
  const minAnsSizeLog = Math.ceil(Math.log2(bins.length));
  const maxAnsSizeLog = Math.min(
    binsLog + 2,
    12,
    Math.ceil(Math.log2(values.length)),
  );
  const ansSizeLog = bins.length === 1
    ? 0
    : Math.max(minAnsSizeLog, maxAnsSizeLog);
  const weights = pcoAnsWeights(bins, values.length, ansSizeLog);
  return { bins, symbols, weights, ansSizeLog, encoder: makePcoAnsEncoder(weights, ansSizeLog) };
}

function writeSingleBinLatentMetadata(
  writer: PcoBitWriter,
  lower: bigint,
  offsetBits: number,
  width: PcoFloatWidth,
  label: string,
): void {
  writer.writeUnsigned(0n, 4, `${label} ANS table size`);
  writer.writeUnsigned(1n, 15, `${label} bin count`);
  writer.writeUnsigned(lower, width, `${label} range lower bound`);
  writer.writeUnsigned(BigInt(offsetBits), Math.log2(width) + 1, `${label} range offset width`);
}

function writeLatentOffsets(
  writer: PcoBitWriter,
  values: readonly bigint[],
  lower: bigint,
  offsetBits: number,
  label: string,
): void {
  for (const value of values) writer.writeUnsigned(value - lower, offsetBits, `${label} range offset`);
}

interface PcoLatentRange {
  readonly lower: bigint;
  readonly upper: bigint;
  readonly offsetBits: number;
}

interface PcoLatentStream {
  readonly encodedValues: readonly bigint[];
  readonly range: PcoLatentRange;
  readonly initialState: readonly bigint[];
  readonly deltaEncoded: boolean;
}

function rangeOf(values: readonly bigint[]): PcoLatentRange {
  let lower = values[0]!;
  let upper = lower;
  for (let index = 1; index < values.length; index += 1) {
    const value = values[index]!;
    if (value < lower) lower = value;
    if (value > upper) upper = value;
  }
  return { lower, upper, offsetBits: bitWidth(upper - lower) };
}

function wrapPcoValue(value: bigint, width: PcoFloatWidth): bigint {
  return value & ((1n << BigInt(width)) - 1n);
}

function plainLatentStream(values: readonly bigint[]): PcoLatentStream {
  return {
    encodedValues: values,
    range: rangeOf(values),
    initialState: [],
    deltaEncoded: false,
  };
}

function consecutiveLatentStream(
  values: readonly bigint[],
  width: PcoFloatWidth,
  order: number,
): PcoLatentStream | undefined {
  if (values.length <= order) return undefined;
  let differences = [...values];
  const initialState: bigint[] = [];
  for (let depth = 0; depth < order; depth += 1) {
    initialState.push(differences[0]!);
    const nextDifferences: bigint[] = [];
    for (let index = 0; index + 1 < differences.length; index += 1) {
      nextDifferences.push(wrapPcoValue(differences[index + 1]! - differences[index]!, width));
    }
    differences = nextDifferences;
  }

  const mid = 1n << BigInt(width - 1);
  const encodedValues = differences.map((difference) => wrapPcoValue(difference - mid, width));
  return {
    encodedValues,
    range: rangeOf(encodedValues),
    initialState,
    deltaEncoded: true,
  };
}

interface PcoAnsBatch {
  readonly start: number;
  readonly count: number;
}

interface PcoAnsStreamPlan {
  readonly encoding: PcoRangeAnsEncoding;
  readonly batches: readonly PcoAnsBatch[];
  readonly batchStartStates: readonly (readonly number[])[];
}

function planPcoAnsStream(
  stream: PcoLatentStream,
  valueCount: number,
  deltaOrder: number,
  compressionLevel: number,
): PcoAnsStreamPlan | undefined {
  const encoding = buildPcoRangeAnsEncoding(stream.encodedValues, compressionLevel);
  if (encoding === undefined) return undefined;
  const batches: PcoAnsBatch[] = [];
  let remaining = valueCount;
  let offset = 0;
  while (remaining > 0) {
    const batchCount = Math.min(256, remaining);
    const count = stream.deltaEncoded
      ? Math.min(batchCount, Math.max(remaining - deltaOrder, 0))
      : batchCount;
    batches.push({ start: offset, count });
    offset += count;
    remaining -= batchCount;
  }
  if (offset !== stream.encodedValues.length) return undefined;

  const defaultStates = Array.from({ length: 4 }, () => encoding.encoder.tableSize);
  const reverseStates = [...defaultStates];
  const batchStartStates = new Array<readonly number[]>(batches.length);
  for (let batchIndex = batches.length - 1; batchIndex >= 0; batchIndex -= 1) {
    const batch = batches[batchIndex]!;
    for (let localIndex = batch.count - 1; localIndex >= 0; localIndex -= 1) {
      const lane = localIndex % 4;
      reverseStates[lane] = encodePcoAnsSymbol(
        encoding.encoder,
        reverseStates[lane]!,
        encoding.symbols[batch.start + localIndex]!,
      ).nextState;
    }
    batchStartStates[batchIndex] = [...reverseStates];
  }
  return { encoding, batches, batchStartStates };
}

function writeAnsRangeLatentChunk(
  writer: PcoBitWriter,
  writeMode: (writer: PcoBitWriter) => void,
  streams: readonly PcoLatentStream[],
  width: PcoFloatWidth,
  valueCount: number,
  deltaOrder: number,
  secondaryDelta: boolean,
  label: string,
  compressionLevel: number,
): boolean {
  if (compressionLevel === 0 || streams.length === 0) return false;
  const plans: PcoAnsStreamPlan[] = [];
  let hasMultipleBins = false;
  for (const stream of streams) {
    const plan = planPcoAnsStream(stream, valueCount, deltaOrder, compressionLevel);
    if (plan === undefined) return false;
    plans.push(plan);
    if (plan.encoding.bins.length > 1) hasMultipleBins = true;
  }
  if (!hasMultipleBins) return false;

  writeMode(writer);
  if (deltaOrder === 0) {
    writer.writeUnsigned(0n, 4, `${label} no-delta mode`);
  } else {
    writer.writeUnsigned(1n, 4, `${label} consecutive-delta mode`);
    writer.writeUnsigned(BigInt(deltaOrder), 3, `${label} delta order`);
    writer.writeUnsigned(secondaryDelta ? 1n : 0n, 1, `${label} secondary-delta flag`);
  }

  for (const plan of plans) {
    const { encoding } = plan;
    writer.writeUnsigned(BigInt(encoding.ansSizeLog), 4, `${label} ANS table size`);
    writer.writeUnsigned(BigInt(encoding.bins.length), 15, `${label} bin count`);
    for (let index = 0; index < encoding.bins.length; index += 1) {
      const bin = encoding.bins[index]!;
      writer.writeUnsigned(
        BigInt(encoding.weights[index]! - 1),
        encoding.ansSizeLog,
        `${label} ANS bin weight`,
      );
      writer.writeUnsigned(bin.lower, width, `${label} bin lower bound`);
      writer.writeUnsigned(
        BigInt(bin.offsetBits),
        Math.log2(width) + 1,
        `${label} bin offset width`,
      );
    }
  }
  writer.alignWithZeroes();

  for (let streamIndex = 0; streamIndex < streams.length; streamIndex += 1) {
    const stream = streams[streamIndex]!;
    const plan = plans[streamIndex]!;
    if (stream.deltaEncoded) {
      for (const state of stream.initialState) {
        writer.writeUnsigned(state, width, `${label} delta state`);
      }
    }
    const initialStates = plan.batchStartStates[0];
    if (initialStates === undefined) {
      throw new LanceError('INTERNAL_ERROR', `${label} ANS stream has no initial batch`);
    }
    for (let lane = 0; lane < 4; lane += 1) {
      writer.writeUnsigned(
        BigInt(initialStates[lane]! - plan.encoding.encoder.tableSize),
        plan.encoding.ansSizeLog,
        `${label} ANS initial state`,
      );
    }
  }
  writer.alignWithZeroes();

  const batchCount = plans[0]!.batches.length;
  for (let batchIndex = 0; batchIndex < batchCount; batchIndex += 1) {
    for (let streamIndex = 0; streamIndex < streams.length; streamIndex += 1) {
      const plan = plans[streamIndex]!;
      const encoding = plan.encoding;
      const batch = plan.batches[batchIndex]!;
      const futureStates = batchIndex + 1 < batchCount
        ? plan.batchStartStates[batchIndex + 1]!
        : Array.from({ length: 4 }, () => encoding.encoder.tableSize);
      const batchStates = [...futureStates];
      const codes = new Array<PcoAnsCode>(batch.count);
      for (let localIndex = batch.count - 1; localIndex >= 0; localIndex -= 1) {
        const lane = localIndex % 4;
        const encoded = encodePcoAnsSymbol(
          encoding.encoder,
          batchStates[lane]!,
          encoding.symbols[batch.start + localIndex]!,
        );
        codes[localIndex] = encoded.code;
        batchStates[lane] = encoded.nextState;
      }
      if (batchStates.some((state, lane) => state !== plan.batchStartStates[batchIndex]![lane])) {
        throw new LanceError('INTERNAL_ERROR', `${label} ANS batch state did not match its page state`);
      }
      for (const code of codes) {
        writer.writeUnsigned(BigInt(code!.value), code!.bitCount, `${label} ANS symbol`);
      }
      const stream = streams[streamIndex]!;
      for (let localIndex = 0; localIndex < batch.count; localIndex += 1) {
        const valueIndex = batch.start + localIndex;
        const bin = encoding.bins[encoding.symbols[valueIndex]!]!;
        writer.writeUnsigned(
          stream.encodedValues[valueIndex]! - bin.lower,
          bin.offsetBits,
          `${label} latent offset`,
        );
      }
    }
  }
  writer.alignWithZeroes();
  return true;
}

function writeSingleBinRangeLatentChunk(
  writer: PcoBitWriter,
  writeMode: (writer: PcoBitWriter) => void,
  streams: readonly PcoLatentStream[],
  width: PcoFloatWidth,
  valueCount: number,
  deltaOrder: number,
  secondaryDelta: boolean,
  label: string,
): void {
  writeMode(writer);
  if (deltaOrder === 0) {
    writer.writeUnsigned(0n, 4, `${label} no-delta mode`);
  } else {
    writer.writeUnsigned(1n, 4, `${label} consecutive-delta mode`);
    writer.writeUnsigned(BigInt(deltaOrder), 3, `${label} delta order`);
    writer.writeUnsigned(secondaryDelta ? 1n : 0n, 1, `${label} secondary-delta flag`);
  }

  for (const stream of streams) {
    writeSingleBinLatentMetadata(
      writer,
      stream.range.lower,
      stream.range.offsetBits,
      width,
      `${label} latent`,
    );
  }
  writer.alignWithZeroes();

  for (const stream of streams) {
    if (stream.deltaEncoded) {
      for (const state of stream.initialState) {
        writer.writeUnsigned(state, width, `${label} delta state`);
      }
    }
  }
  writer.alignWithZeroes();

  const streamOffsets = new Array<number>(streams.length).fill(0);
  let remaining = valueCount;
  while (remaining > 0) {
    const batchCount = Math.min(256, remaining);
    const encodedCount = deltaOrder === 0
      ? batchCount
      : Math.min(batchCount, Math.max(remaining - deltaOrder, 0));
    for (let streamIndex = 0; streamIndex < streams.length; streamIndex += 1) {
      const stream = streams[streamIndex]!;
      const count = stream.deltaEncoded ? encodedCount : batchCount;
      const start = streamOffsets[streamIndex]!;
      const end = start + count;
      for (let index = start; index < end; index += 1) {
        writer.writeUnsigned(
          stream.encodedValues[index]! - stream.range.lower,
          stream.range.offsetBits,
          `${label} latent offset`,
        );
      }
      streamOffsets[streamIndex] = end;
    }
    remaining -= batchCount;
  }
  if (streamOffsets.some((offset, index) => offset !== streams[index]!.encodedValues.length)) {
    throw new LanceError('INTERNAL_ERROR', `${label} delta batches do not cover the encoded latents`);
  }
  writer.alignWithZeroes();
}

function writeRangeLatentChunk(
  writer: PcoBitWriter,
  writeMode: (writer: PcoBitWriter) => void,
  streams: readonly PcoLatentStream[],
  width: PcoFloatWidth,
  valueCount: number,
  deltaOrder: number,
  secondaryDelta: boolean,
  label: string,
  compressionLevel: number,
): void {
  const singleBinWriter = new PcoBitWriter();
  writeSingleBinRangeLatentChunk(
    singleBinWriter,
    writeMode,
    streams,
    width,
    valueCount,
    deltaOrder,
    secondaryDelta,
    label,
  );
  let best = singleBinWriter.finish();

  const ansWriter = new PcoBitWriter();
  if (writeAnsRangeLatentChunk(
    ansWriter,
    writeMode,
    streams,
    width,
    valueCount,
    deltaOrder,
    secondaryDelta,
    label,
    compressionLevel,
  )) {
    const ans = ansWriter.finish();
    if (ans.byteLength < best.byteLength) best = ans;
  }
  writer.writeAlignedBytes(best, `${label} range latent candidate`);
}

function pcoLookbackWindowLogs(
  compressionLevel: number,
  values: readonly bigint[],
): readonly number[] {
  if (compressionLevel === 0 || values.length < 2) return [];
  const maxUsefulLog = Math.min(24, Math.max(1, Math.ceil(Math.log2(values.length - 1))));
  const candidates = [5, 8, 11, 14, 17, 20, 23, 24]
    .slice(0, Math.ceil(compressionLevel * 8 / 12))
    .map((windowLog) => Math.min(windowLog, maxUsefulLog));
  const selected = new Set(candidates);
  const sampleCount = Math.min(4096, values.length);
  const previousIndex = new Map<bigint, number>();
  const repeatedDistanceCounts = new Map<number, number>();
  for (let sampleOffset = 0; sampleOffset < sampleCount; sampleOffset += 1) {
    const valueIndex = sampleCount === 1
      ? 0
      : Math.floor(sampleOffset * (values.length - 1) / (sampleCount - 1));
    const value = values[valueIndex]!;
    const previous = previousIndex.get(value);
    if (previous !== undefined) {
      const distance = valueIndex - previous;
      const windowLog = Math.max(1, Math.ceil(Math.log2(distance)));
      if (windowLog <= maxUsefulLog && !selected.has(windowLog)) {
        repeatedDistanceCounts.set(windowLog, (repeatedDistanceCounts.get(windowLog) ?? 0) + 1);
      }
    }
    previousIndex.set(value, valueIndex);
  }

  const dataDriven = [...repeatedDistanceCounts]
    .filter(([, count]) => count >= 2)
    .sort(([leftLog, leftCount], [rightLog, rightCount]) =>
      rightCount - leftCount || leftLog - rightLog)
    .slice(0, 2)
    .map(([windowLog]) => windowLog);
  return [...selected, ...dataDriven];
}

function writeLookbackLatentChunk(
  writer: PcoBitWriter,
  writeMode: (writer: PcoBitWriter) => void,
  values: readonly bigint[],
  width: PcoFloatWidth,
  windowLog: number,
  label: string,
  secondaryValues?: readonly bigint[],
  secondaryDelta = false,
): boolean {
  if (values.length < 2 || !Number.isInteger(windowLog) || windowLog < 1 || windowLog > 24 ||
    (secondaryValues !== undefined && secondaryValues.length !== values.length) ||
    (secondaryDelta && secondaryValues === undefined)) {
    return false;
  }

  const window = 2 ** windowLog;
  const previousIndex = new Map<bigint, number>();
  previousIndex.set(values[0]!, 0);
  const lookbacks: bigint[] = [];
  const residuals: bigint[] = [];
  let maximumLookback = 1;
  const mid = 1n << BigInt(width - 1);
  for (let index = 1; index < values.length; index += 1) {
    const value = values[index]!;
    const previous = previousIndex.get(value);
    const lookback = previous !== undefined && index - previous <= window
      ? index - previous
      : 1;
    maximumLookback = Math.max(maximumLookback, lookback);
    lookbacks.push(BigInt(lookback));
    residuals.push(wrapPcoValue(value - values[index - lookback]! - mid, width));
    previousIndex.set(value, index);
  }

  const stream: PcoLatentStream = {
    encodedValues: residuals,
    range: rangeOf(residuals),
    initialState: [values[0]!],
    deltaEncoded: true,
  };
  let secondaryStream: PcoLatentStream | undefined;
  if (secondaryValues !== undefined) {
    if (secondaryDelta) {
      const secondaryResiduals = secondaryValues.slice(1).map((value, index) => {
        const lookback = Number(lookbacks[index]!);
        return wrapPcoValue(value - secondaryValues[index + 1 - lookback]! - mid, width);
      });
      secondaryStream = {
        encodedValues: secondaryResiduals,
        range: rangeOf(secondaryResiduals),
        initialState: [secondaryValues[0]!],
        deltaEncoded: true,
      };
    } else {
      secondaryStream = plainLatentStream(secondaryValues);
    }
  }
  writeMode(writer);
  writer.writeUnsigned(2n, 4, `${label} lookback mode`);
  writer.writeUnsigned(BigInt(windowLog - 1), 5, `${label} lookback window`);
  writer.writeUnsigned(0n, 4, `${label} lookback state size`);
  writer.writeUnsigned(secondaryDelta ? 1n : 0n, 1, `${label} secondary-delta flag`);
  writeSingleBinLatentMetadata(
    writer,
    1n,
    bitWidth(BigInt(maximumLookback - 1)),
    32,
    `${label} lookback latent`,
  );
  writeSingleBinLatentMetadata(
    writer,
    stream.range.lower,
    stream.range.offsetBits,
    width,
    `${label} primary latent`,
  );
  if (secondaryStream !== undefined) {
    writeSingleBinLatentMetadata(
      writer,
      secondaryStream.range.lower,
      secondaryStream.range.offsetBits,
      width,
      `${label} secondary latent`,
    );
  }
  writer.alignWithZeroes();
  writer.writeUnsigned(stream.initialState[0]!, width, `${label} lookback initial state`);
  if (secondaryDelta && secondaryStream !== undefined) {
    writer.writeUnsigned(secondaryStream.initialState[0]!, width, `${label} secondary initial state`);
  }
  writer.alignWithZeroes();

  let valueOffset = 0;
  let lookbackOffset = 0;
  let secondaryOffset = 0;
  let remaining = values.length;
  while (remaining > 0) {
    const batchCount = Math.min(256, remaining);
    const encodedCount = Math.min(batchCount, Math.max(remaining - 1, 0));
    for (let index = 0; index < encodedCount; index += 1) {
      const lookback = lookbacks[lookbackOffset + index]!;
      writer.writeUnsigned(lookback - 1n, bitWidth(BigInt(maximumLookback - 1)), `${label} lookback offset`);
    }
    for (let index = 0; index < encodedCount; index += 1) {
      const value = stream.encodedValues[valueOffset + index]!;
      writer.writeUnsigned(
        value - stream.range.lower,
        stream.range.offsetBits,
        `${label} primary offset`,
      );
    }
    if (secondaryStream !== undefined) {
      const secondaryCount = secondaryDelta ? encodedCount : batchCount;
      for (let index = 0; index < secondaryCount; index += 1) {
        const value = secondaryStream.encodedValues[secondaryOffset + index]!;
        writer.writeUnsigned(
          value - secondaryStream.range.lower,
          secondaryStream.range.offsetBits,
          `${label} secondary offset`,
        );
      }
      secondaryOffset += secondaryCount;
    }
    valueOffset += encodedCount;
    lookbackOffset += encodedCount;
    remaining -= batchCount;
  }
  if (valueOffset !== stream.encodedValues.length || lookbackOffset !== lookbacks.length ||
    (secondaryStream !== undefined && secondaryOffset !== secondaryStream.encodedValues.length)) {
    throw new LanceError('INTERNAL_ERROR', `${label} lookback batches do not cover the encoded latents`);
  }
  writer.alignWithZeroes();
  return true;
}

function writeClassicConsecutiveChunk(
  writer: PcoBitWriter,
  values: readonly bigint[],
  width: PcoFloatWidth,
  order: number,
  compressionLevel: number,
): boolean {
  const stream = consecutiveLatentStream(values, width, order);
  if (stream === undefined) return false;
  writeRangeLatentChunk(
    writer,
    (chunkWriter) => chunkWriter.writeUnsigned(0n, 4, 'classic mode'),
    [stream],
    width,
    values.length,
    order,
    false,
    'classic consecutive',
    compressionLevel,
  );
  return true;
}

function writeFloatQuantChunk(
  writer: PcoBitWriter,
  orderedValues: readonly bigint[],
  width: PcoFloatWidth,
  shift: number,
  compressionLevel: number,
  deltaOrder = 0,
  secondaryDelta = false,
): boolean {
  const lowMask = (1n << BigInt(shift)) - 1n;
  const mid = 1n << BigInt(width - 1);
  const primaryMid = mid >> BigInt(shift);
  const primary: bigint[] = [];
  const secondary: bigint[] = [];
  for (const ordered of orderedValues) {
    const high = ordered >> BigInt(shift);
    const low = ordered & lowMask;
    primary.push(high);
    secondary.push(high < primaryMid ? lowMask ^ low : low);
  }
  const primaryStream = deltaOrder === 0
    ? plainLatentStream(primary)
    : consecutiveLatentStream(primary, width, deltaOrder);
  const secondaryOrder = deltaOrder > 0 && secondaryDelta ? deltaOrder : 0;
  const secondaryStream = secondaryOrder === 0
    ? plainLatentStream(secondary)
    : consecutiveLatentStream(secondary, width, secondaryOrder);
  if (primaryStream === undefined || secondaryStream === undefined) return false;

  writeRangeLatentChunk(
    writer,
    (chunkWriter) => {
      chunkWriter.writeUnsigned(3n, 4, 'float quantization mode');
      chunkWriter.writeUnsigned(BigInt(shift), 8, 'float quantization shift');
    },
    [primaryStream, secondaryStream],
    width,
    orderedValues.length,
    deltaOrder,
    secondaryDelta,
    'float quantization',
    compressionLevel,
  );
  return true;
}

function floatQuantCandidateShifts(
  values: readonly bigint[],
  width: PcoFloatWidth,
  compressionLevel: number,
): number[] {
  const precisionBits = width === 16 ? 10 : width === 32 ? 23 : 52;
  const maxShift = Math.ceil(precisionBits * compressionLevel / 12);
  if (maxShift === 0 || values.length === 0) return [];

  const valuesRange = rangeOf(values);
  const sampleCount = Math.min(256, values.length);
  const sample = Array.from({ length: sampleCount }, (_, index) => {
    const valueIndex = Math.floor(index * values.length / sampleCount);
    return values[valueIndex]!;
  });
  const scored: Array<{ shift: number; bitsPerValue: number }> = [];
  const mid = 1n << BigInt(width - 1);

  for (let shift = 1; shift <= maxShift; shift += 1) {
    const shiftBits = BigInt(shift);
    const lowMask = (1n << shiftBits) - 1n;
    let secondaryLower: bigint | undefined;
    let secondaryUpper: bigint | undefined;
    for (const ordered of sample) {
      const high = ordered >> shiftBits;
      const low = ordered & lowMask;
      const secondary = high < (mid >> shiftBits) ? lowMask ^ low : low;
      if (secondaryLower === undefined || secondary < secondaryLower) secondaryLower = secondary;
      if (secondaryUpper === undefined || secondary > secondaryUpper) secondaryUpper = secondary;
    }
    const primaryLower = valuesRange.lower >> shiftBits;
    const primaryUpper = valuesRange.upper >> shiftBits;
    const primaryBits = bitWidth(primaryUpper - primaryLower);
    const secondaryBits = secondaryLower === undefined || secondaryUpper === undefined
      ? 0
      : bitWidth(secondaryUpper - secondaryLower);
    scored.push({ shift, bitsPerValue: primaryBits + secondaryBits });
  }

  scored.sort((left, right) => left.bitsPerValue - right.bitsPerValue || left.shift - right.shift);
  return scored.slice(0, Math.min(4, scored.length)).map(({ shift }) => shift);
}

interface PcoFloatMultSample {
  readonly value: number;
  readonly raw: bigint;
}

function floatExponent(raw: bigint, width: PcoFloatWidth): number | undefined {
  const exponentBits = width === 16 ? 5 : width === 32 ? 8 : 11;
  const fractionBits = width - exponentBits - 1;
  const exponentMask = (1n << BigInt(exponentBits)) - 1n;
  const exponent = Number((raw >> BigInt(fractionBits)) & exponentMask);
  if (exponent === Number(exponentMask)) return undefined;
  return exponent - (width === 16 ? 15 : width === 32 ? 127 : 1023);
}

function floatRawIsNormal(raw: bigint, width: PcoFloatWidth): boolean {
  const exponentBits = width === 16 ? 5 : width === 32 ? 8 : 11;
  const fractionBits = width - exponentBits - 1;
  const exponentMask = (1n << BigInt(exponentBits)) - 1n;
  const exponent = (raw >> BigInt(fractionBits)) & exponentMask;
  return exponent !== 0n && exponent !== exponentMask;
}

function floatTrailingZeros(raw: bigint, width: PcoFloatWidth): number {
  let trailing = 0;
  while (trailing < width && (raw & 1n) === 0n) {
    trailing += 1;
    raw >>= 1n;
  }
  return trailing;
}

function pcoFloatMultSample(
  values: readonly bigint[],
  width: PcoFloatWidth,
): PcoFloatMultSample[] {
  const sampleCount = Math.min(200, values.length);
  if (sampleCount === 0) return [];
  const sign = 1n << BigInt(width - 1);
  const exponentBits = width === 16 ? 5 : width === 32 ? 8 : 11;
  const fractionBits = width - exponentBits - 1;
  const exponentMask = (1n << BigInt(exponentBits)) - 1n;
  const maxFiniteRaw = ((exponentMask - 1n) << BigInt(fractionBits)) |
    ((1n << BigInt(fractionBits)) - 1n);
  const maxForSampling = floatBitsToNumber(maxFiniteRaw, width) / 2;
  const sample: PcoFloatMultSample[] = [];
  for (let index = 0; index < sampleCount; index += 1) {
    const valueIndex = Math.floor(index * values.length / sampleCount);
    const raw = floatOrderedToRaw(values[valueIndex]!, width);
    const absoluteRaw = raw & (sign - 1n);
    if (!floatRawIsNormal(absoluteRaw, width)) continue;
    const value = floatBitsToNumber(absoluteRaw, width);
    if (value > 0 && value <= maxForSampling) sample.push({ value, raw: absoluteRaw });
  }
  return sample;
}

function floatMultPowerOfTenBase(
  sample: readonly PcoFloatMultSample[],
  width: PcoFloatWidth,
): number | undefined {
  if (sample.length < 10) return undefined;
  const sorted = sample.map(({ value }) => value).sort((left, right) => left - right);
  const typicalLog10 = Math.trunc(Math.log10(sorted[Math.floor((sorted.length - 1) / 2)]!));
  const precision = floatPrecisionBits(width);
  const log10Two = Math.log10(2);
  const minLog = Math.min(
    typicalLog10 - Math.trunc(precision * log10Two) + 1,
    -1,
  );
  const maxLog = Math.min(
    typicalLog10 - Math.trunc(precision * log10Two / 2) + 1,
    -1,
  );
  const nearInteger = floatRoundToWidth(0.01, width);
  for (let log = maxLog; log >= minLog; log -= 1) {
    const inverseBase = floatRoundToWidth(10 ** -log, width);
    if (!Number.isFinite(inverseBase) || inverseBase === 0) continue;
    let amenable = 0;
    for (const { value } of sample) {
      const mult = floatRoundToWidth(value * inverseBase, width);
      const rounded = floatRoundTiesAwayFromZero(mult, width);
      const error = floatRoundToWidth(Math.abs(mult - rounded), width);
      if (error < nearInteger) amenable += 1;
    }
    if (amenable >= sample.length / 2) {
      const base = floatRoundToWidth(1 / inverseBase, width);
      if (Number.isFinite(base) && base !== 0) return base;
    }
  }
  return undefined;
}

function gcdBigInt(left: bigint, right: bigint): bigint {
  while (right !== 0n) [left, right] = [right, left % right];
  return left;
}

function floatMultCandidateScore(gcd: number, count: number, total: number): number | undefined {
  const zetaTwo = Math.PI * Math.PI / 6;
  const probability = count / total;
  const naturalProbability = 1 / (zetaTwo * gcd * gcd);
  const standardDeviation = Math.sqrt(
    naturalProbability * (1 - naturalProbability) / total,
  );
  if (standardDeviation === 0 || (probability - naturalProbability) / standardDeviation < 3) {
    return undefined;
  }

  const lowerCount = count - Math.sqrt(count);
  if (lowerCount <= 0) return undefined;
  const congruenceProbability = Math.min(zetaTwo * lowerCount / total, 1);
  const otherCategories = gcd - 1;
  const entropyTerm = (value: number): number => value === 0 ? 0 : -value * Math.log2(value);
  const entropyDifference = (concentrated: number): number =>
    concentrated ** 3 + (1 - concentrated) ** 3 / (otherCategories * otherCategories) -
    congruenceProbability;
  let lower = 1 / gcd;
  let upper = Math.cbrt(congruenceProbability) + Number.EPSILON;
  let lowerValue = entropyDifference(lower);
  let upperValue = entropyDifference(upper);
  if (lowerValue > 0 || upperValue < 0) return undefined;
  while (upper - lower > 1e-4 && upperValue - lowerValue > 0) {
    const lowerProportion = 0.001 + 0.998 * upperValue / (upperValue - lowerValue);
    const middle = lowerProportion * lower + (1 - lowerProportion) * upper;
    const middleValue = entropyDifference(middle);
    if (middleValue < 0) {
      lower = middle;
      lowerValue = middleValue;
    } else {
      upper = middle;
      upperValue = middleValue;
    }
  }
  const concentrated = (lower + upper) / 2;
  const dispersed = (1 - concentrated) / otherCategories;
  const entropy = entropyTerm(concentrated) + otherCategories * entropyTerm(dispersed);
  const bitsSaved = Math.log2(gcd) - entropy;
  return bitsSaved >= 0.5 ? bitsSaved : undefined;
}

function floatMultTrailingZerosBase(
  sample: readonly PcoFloatMultSample[],
  width: PcoFloatWidth,
): number | undefined {
  if (sample.length < 10) return undefined;
  const precision = floatPrecisionBits(width);
  const required = Math.max(Math.ceil(sample.length / 2), 10);
  let commonPower = Number.POSITIVE_INFINITY;
  let count = 0;
  for (const { raw } of sample) {
    const trailing = floatTrailingZeros(raw, width);
    if (trailing < 5) continue;
    const exponent = floatExponent(raw, width);
    if (exponent === undefined) continue;
    const power = exponent - Math.max(precision - trailing, 0);
    commonPower = Math.min(commonPower, power);
    count += 1;
  }
  if (count < required || !Number.isFinite(commonPower)) return undefined;

  const intSample: bigint[] = [];
  const sign = 1n << BigInt(width - 1);
  const mask = (1n << BigInt(width)) - 1n;
  const lshift = width - precision - 1;
  for (const { raw } of sample) {
    const exponent = floatExponent(raw, width);
    if (exponent === undefined) continue;
    const trailing = floatTrailingZeros(raw, width);
    const power = exponent - Math.max(precision - trailing, 0);
    if (power < commonPower || exponent >= commonPower + width) continue;
    const rshift = width - 1 - (exponent - commonPower);
    const shifted = ((raw << BigInt(lshift)) & mask) | sign;
    intSample.push(shifted >> BigInt(rshift));
  }
  if (intSample.length < required) return undefined;

  const frequencies = new Map<bigint, number>();
  const totalTriples = Math.floor(intSample.length / 3);
  for (let index = 0; index + 2 < intSample.length; index += 3) {
    const triple = intSample.slice(index, index + 3).sort((left, right) =>
      left < right ? -1 : left > right ? 1 : 0);
    const candidate = gcdBigInt(triple[1]! - triple[0]!, triple[2]! - triple[0]!);
    if (candidate > 1n) frequencies.set(candidate, (frequencies.get(candidate) ?? 0) + 1);
  }
  let intBase = 1n;
  let bestScore = Number.NEGATIVE_INFINITY;
  for (const [candidate, frequency] of frequencies) {
    const score = floatMultCandidateScore(Number(candidate), frequency, totalTriples);
    if (score !== undefined && score > bestScore) {
      intBase = candidate;
      bestScore = score;
    }
  }
  const base = floatRoundToWidth(Number(intBase) * 2 ** commonPower, width);
  return Number.isFinite(base) && base !== 0 ? base : undefined;
}

function floatApproxPairGcd(
  greater: number,
  lesser: number,
  width: PcoFloatWidth,
): number | undefined {
  const precision = floatPrecisionBits(width);
  const insignificant = (small: number, big: number): boolean =>
    small <= floatRoundToWidth(big * 2 ** -Math.max(precision - 6, 0), width);
  if (insignificant(lesser, greater) || lesser === greater) return undefined;

  let left = { value: greater, error: 0 };
  let right = { value: lesser, error: 0 };
  const machineEpsilon = 2 ** -precision;
  for (let iteration = 0; iteration < 512; iteration += 1) {
    if (right.value <= 0 || !Number.isFinite(right.value)) return undefined;
    const previous = left.value;
    const ratio = floatRoundTiesAwayFromZero(left.value / right.value, width);
    if (!Number.isFinite(ratio)) return undefined;
    const propagatedError = floatRoundToWidth(ratio * right.error, width);
    const operationError = floatRoundToWidth(left.value * machineEpsilon, width);
    left.error = floatRoundToWidth(
      left.error + floatRoundToWidth(propagatedError + operationError, width),
      width,
    );
    left.value = floatRoundToWidth(
      Math.abs(left.value - floatRoundToWidth(ratio * right.value, width)),
      width,
    );
    if (left.value <= floatRoundToWidth(previous * 2 ** -16, width) ||
      left.value <= left.error) return right.value;
    if (insignificant(left.value, greater) ||
      left.value <= floatRoundToWidth(left.error * 2 ** 6, width)) return undefined;
    [left, right] = [right, left];
  }
  return undefined;
}

function floatMultEuclideanBase(
  sample: readonly PcoFloatMultSample[],
  width: PcoFloatWidth,
): number | undefined {
  const gcds: number[] = [];
  for (let index = 0; index + 1 < sample.length; index += 2) {
    const left = sample[index]!.value;
    const right = sample[index + 1]!.value;
    const gcd = floatApproxPairGcd(Math.max(left, right), Math.min(left, right), width);
    if (gcd !== undefined) gcds.push(gcd);
  }
  const required = 1 + Math.ceil(sample.length * 0.001);
  if (gcds.length < required) return undefined;
  gcds.sort((left, right) => left - right);
  const onePercent = floatRoundToWidth(0.01, width);
  let base: number | undefined;
  for (const percentile of [0.1, 0.3, 0.5]) {
    const candidate = gcds[Math.floor(percentile * gcds.length)]!;
    const similar = gcds.filter((gcd) =>
      Math.abs(gcd - candidate) < floatRoundToWidth(onePercent * candidate, width)).length;
    if (similar >= required) {
      base = candidate;
      break;
    }
  }
  if (base === undefined) return undefined;

  const precision = floatPrecisionBits(width);
  const inverseBase = floatRoundToWidth(1 / base, width);
  let tweakSum = 0;
  let tweakWeight = 0;
  for (const { value } of sample) {
    const mult = floatRoundTiesAwayFromZero(
      floatRoundToWidth(value * inverseBase, width),
      width,
    );
    if (mult === 0 || !Number.isFinite(mult)) continue;
    const exponent = floatExponent(numberToFloatBits(Math.abs(mult), width), width);
    if (exponent === undefined || exponent >= precision) continue;
    const overshoot = floatRoundToWidth(
      floatRoundToWidth(mult * base, width) - value,
      width,
    );
    const weight = floatRoundToWidth(precision - exponent, width);
    tweakSum = floatRoundToWidth(
      tweakSum + floatRoundToWidth(weight * floatRoundToWidth(overshoot / mult, width), width),
      width,
    );
    tweakWeight = floatRoundToWidth(tweakWeight + weight, width);
  }
  if (tweakWeight !== 0) {
    base = floatRoundToWidth(base - floatRoundToWidth(tweakSum / tweakWeight, width), width);
  }

  const reciprocal = floatRoundToWidth(1 / base, width);
  if (!Number.isFinite(reciprocal) || reciprocal === 0) return undefined;
  const roundedReciprocal = floatRoundTiesAwayFromZero(reciprocal, width);
  const decimalReciprocal = floatRoundToWidth(10 ** Math.round(Math.log10(reciprocal)), width);
  const difference = floatRoundToWidth(Math.abs(reciprocal - roundedReciprocal), width);
  if (difference < floatRoundToWidth(0.02, width) && roundedReciprocal !== 0) {
    base = floatRoundToWidth(1 / roundedReciprocal, width);
  } else if (floatRoundToWidth(difference / reciprocal, width) <
    floatRoundToWidth(0.01, width) && decimalReciprocal !== 0) {
    base = floatRoundToWidth(1 / decimalReciprocal, width);
  }
  return Number.isFinite(base) && base !== 0 ? base : undefined;
}

function floatMultCandidateBases(
  values: readonly bigint[],
  width: PcoFloatWidth,
): number[] {
  const sample = pcoFloatMultSample(values, width);
  if (sample.length < 10) return [];
  const candidates = [
    floatMultPowerOfTenBase(sample, width),
    floatMultTrailingZerosBase(sample, width),
    floatMultEuclideanBase(sample, width),
  ];
  const distinct: number[] = [];
  const seen = new Set<bigint>();
  for (const candidate of candidates) {
    if (candidate === undefined) continue;
    const raw = numberToFloatBits(candidate, width);
    const rounded = floatBitsToNumber(raw, width);
    if (!Number.isFinite(rounded) || rounded === 0 || seen.has(raw)) continue;
    seen.add(raw);
    distinct.push(rounded);
  }
  return distinct;
}

function floatIntToLatent(value: number, width: PcoFloatWidth): bigint | undefined {
  if (!Number.isFinite(value) || !Number.isInteger(value)) return undefined;
  const precision = floatPrecisionBits(width);
  const gpi = 1n << BigInt(precision + 1);
  const gpiRaw = numberToFloatBits(Number(gpi), width);
  const absolute = Math.abs(value);
  const absoluteBits = numberToFloatBits(absolute, width);
  const magnitude = absolute < Number(gpi)
    ? BigInt(absolute)
    : gpi + (absoluteBits - gpiRaw);
  const sign = 1n << BigInt(width - 1);
  if (magnitude >= sign) return undefined;
  const negative = value < 0 || Object.is(value, -0);
  return negative ? sign - 1n - magnitude : sign + magnitude;
}

function splitFloatMultLatents(
  orderedValues: readonly bigint[],
  width: PcoFloatWidth,
  base: number,
): { readonly primary: readonly bigint[]; readonly secondary: readonly bigint[] } | undefined {
  const baseRaw = numberToFloatBits(base, width);
  const baseValue = floatBitsToNumber(baseRaw, width);
  if (!Number.isFinite(baseValue) || baseValue === 0) return undefined;
  const inverseBase = floatRoundToWidth(1 / baseValue, width);
  if (!Number.isFinite(inverseBase) || inverseBase === 0) return undefined;
  const primary: bigint[] = [];
  const secondary: bigint[] = [];
  const mid = 1n << BigInt(width - 1);
  for (const ordered of orderedValues) {
    const targetRaw = floatOrderedToRaw(ordered, width);
    const target = floatBitsToNumber(targetRaw, width);
    const quotient = floatBitsToNumber(
      numberToFloatBits(target * inverseBase, width),
      width,
    );
    let mult = Number.isFinite(quotient)
      ? floatRoundTiesAwayFromZero(quotient, width)
      : 0;
    if (!Number.isFinite(mult)) mult = 0;
    let latent = floatIntToLatent(mult, width);
    if (latent === undefined) {
      mult = 0;
      latent = floatIntToLatent(mult, width);
    }
    if (latent === undefined) return undefined;
    primary.push(latent);
    const productRaw = numberToFloatBits(mult * baseValue, width);
    const productOrdered = floatRawToOrdered(productRaw, width);
    secondary.push(wrapPcoValue(ordered - productOrdered - mid, width));
  }
  return { primary, secondary };
}

function encodeFloatMultChunk(
  values: readonly bigint[],
  width: PcoFloatWidth,
  base: number,
  compressionLevel: number,
): Uint8Array | undefined {
  const latents = splitFloatMultLatents(values, width, base);
  if (latents === undefined) return undefined;
  const baseBits = floatRawToOrdered(numberToFloatBits(base, width), width);
  const writeMode = (writer: PcoBitWriter): void => {
    writer.writeUnsigned(2n, 4, 'float multiplier mode');
    writer.writeUnsigned(baseBits, width, 'float multiplier base');
  };
  const plainWriter = new PcoBitWriter();
  writeRangeLatentChunk(
    plainWriter,
    writeMode,
    [plainLatentStream(latents.primary), plainLatentStream(latents.secondary)],
    width,
    values.length,
    0,
    false,
    'float multiplier',
    compressionLevel,
  );
  let best = plainWriter.finish();
  const conv1 = encodeConv1LatentCandidates(
    latents.primary,
    width,
    writeMode,
    compressionLevel,
    'float multiplier',
    latents.secondary,
  );
  if (conv1 !== undefined && conv1.byteLength < best.byteLength) best = conv1;

  const maxDeltaOrder = Math.ceil(7 * compressionLevel / 12);
  for (let order = 1; order <= maxDeltaOrder; order += 1) {
    for (const secondaryDelta of [false, true]) {
      const primaryStream = consecutiveLatentStream(latents.primary, width, order);
      const secondaryStream = secondaryDelta
        ? consecutiveLatentStream(latents.secondary, width, order)
        : plainLatentStream(latents.secondary);
      if (primaryStream === undefined || secondaryStream === undefined) continue;
      const deltaWriter = new PcoBitWriter();
      writeRangeLatentChunk(
        deltaWriter,
        writeMode,
        [primaryStream, secondaryStream],
        width,
        values.length,
        order,
        secondaryDelta,
        'float multiplier',
        compressionLevel,
      );
      const delta = deltaWriter.finish();
      if (delta.byteLength < best.byteLength) best = delta;
    }
  }

  for (const windowLog of pcoLookbackWindowLogs(compressionLevel, latents.primary)) {
    for (const secondaryDelta of [false, true]) {
      const lookbackWriter = new PcoBitWriter();
      if (!writeLookbackLatentChunk(
        lookbackWriter,
        writeMode,
        latents.primary,
        width,
        windowLog,
        'float multiplier',
        latents.secondary,
        secondaryDelta,
      )) continue;
      const lookback = lookbackWriter.finish();
      if (lookback.byteLength < best.byteLength) best = lookback;
    }
  }
  return best;
}

interface PcoConv1Config {
  readonly order: number;
  readonly quantization: number;
  readonly bias: bigint;
  readonly weights: readonly bigint[];
}

function pcoConv1SampleBlocks(values: readonly bigint[]): bigint[][] {
  if (values.length <= 8192) return [[...values]];
  const blockCount = 16;
  const blockLength = 512;
  return Array.from({ length: blockCount }, (_, index) => {
    const start = Math.floor((values.length - blockLength) * index / (blockCount - 1));
    return values.slice(start, start + blockLength);
  });
}

function solvePcoConv1NormalEquations(matrix: number[][], values: number[]): number[] | undefined {
  const dimension = values.length;
  const augmented = matrix.map((row, index) => [...row, values[index]!]);
  for (let column = 0; column < dimension; column += 1) {
    let pivot = column;
    for (let row = column + 1; row < dimension; row += 1) {
      if (Math.abs(augmented[row]![column]!) > Math.abs(augmented[pivot]![column]!)) {
        pivot = row;
      }
    }
    if (augmented[pivot]![column] === 0) return undefined;
    [augmented[column], augmented[pivot]] = [augmented[pivot]!, augmented[column]!];
    const pivotValue = augmented[column]![column]!;
    for (let row = column + 1; row < dimension; row += 1) {
      const factor = augmented[row]![column]! / pivotValue;
      for (let entry = column + 1; entry <= dimension; entry += 1) {
        augmented[row]![entry] = augmented[row]![entry]! - factor * augmented[column]![entry]!;
      }
      augmented[row]![column] = 0;
    }
  }

  const solution = new Array<number>(dimension).fill(0);
  for (let row = dimension - 1; row >= 0; row -= 1) {
    let value = augmented[row]![dimension]!;
    for (let column = row + 1; column < dimension; column += 1) {
      value -= augmented[row]![column]! * solution[column]!;
    }
    solution[row] = value / augmented[row]![row]!;
    if (!Number.isFinite(solution[row]!)) return undefined;
  }
  return solution;
}

function roundIntegerTiesAwayFromZero(value: number): number {
  return value < 0 ? -Math.round(-value) : Math.round(value);
}

function pcoConv1Config(
  values: readonly bigint[],
  width: PcoFloatWidth,
  order: number,
): PcoConv1Config | undefined {
  if (width === 64 || values.length <= order || order < 1 || order > 32) return undefined;
  const blocks = pcoConv1SampleBlocks(values);
  const sample = blocks.flat();
  if (sample.length <= order) return undefined;
  const sorted = [...sample].sort((left, right) => left < right ? -1 : left > right ? 1 : 0);
  const center = sorted[Math.floor(sorted.length / 2)]!;
  const dimension = order + 1;
  const matrix = Array.from({ length: dimension }, () => new Array<number>(dimension).fill(0));
  const target = new Array<number>(dimension).fill(0);
  let observationCount = 0;
  for (const block of blocks) {
    for (let index = order; index < block.length; index += 1) {
      const features = Array.from({ length: order }, (_, lag) =>
        Number(block[index - order + lag]! - center));
      features.push(1);
      const next = Number(block[index]! - center);
      observationCount += 1;
      for (let row = 0; row < dimension; row += 1) {
        target[row] = target[row]! + features[row]! * next;
        for (let column = 0; column < dimension; column += 1) {
          matrix[row]![column] = matrix[row]![column]! + features[row]! * features[column]!;
        }
      }
    }
  }
  if (observationCount < dimension) return undefined;
  for (let index = 0; index < dimension; index += 1) matrix[index]![index] = matrix[index]![index]! + 0.1;
  const coefficients = solvePcoConv1NormalEquations(matrix, target);
  if (coefficients === undefined) return undefined;
  const weights = coefficients.slice(0, order);
  const weightSum = weights.reduce((sum, weight) => sum + weight, 0);
  const totalAbsWeight = weights.reduce((sum, weight) => sum + Math.abs(weight), 0);
  const floatBias = (1 - weightSum) * Number(center) + coefficients[order]!;
  if (!Number.isFinite(weightSum) || !Number.isFinite(totalAbsWeight) ||
    !Number.isFinite(floatBias)) return undefined;

  const convBits = width === 16 ? 32 : 64;
  const convMaximum = 2 ** (convBits - 1) - 1;
  const denominator = totalAbsWeight * Number((1n << BigInt(width)) - 1n) +
    Math.abs(floatBias) + 1;
  if (!Number.isFinite(denominator) || denominator <= 0) return undefined;
  let quantization = Math.min(
    Math.floor(Math.log2(convMaximum / denominator)) - 1,
    31,
    convBits - 1,
  );
  const signed32Min = -(1n << 31n);
  const signed32Max = (1n << 31n) - 1n;
  const signed64Min = -(1n << 63n);
  const signed64Max = (1n << 63n) - 1n;
  const accumulatorLimit = 1n << BigInt(convBits);
  const maxLatent = 1n << BigInt(width);
  const biasMin = width === 16 ? signed32Min : signed64Min;
  const biasMax = width === 16 ? signed32Max : signed64Max;
  while (quantization >= 0) {
    const factor = 2 ** quantization;
    const quantizedWeights = weights.map((weight) =>
      BigInt(roundIntegerTiesAwayFromZero(weight * factor)));
    const quantizedBias = BigInt(Math.trunc(floatBias * factor));
    const weightMagnitude = quantizedWeights.reduce(
      (sum, weight) => sum + (weight < 0n ? -weight : weight),
      0n,
    );
    const maximumPrediction = (quantizedBias < 0n ? -quantizedBias : quantizedBias) +
      maxLatent * weightMagnitude;
    if (quantizedBias >= biasMin && quantizedBias <= biasMax &&
      quantizedWeights.every((weight) => weight >= signed32Min && weight <= signed32Max) &&
      maximumPrediction < accumulatorLimit) {
      return { order, quantization, bias: quantizedBias, weights: quantizedWeights };
    }
    quantization -= 1;
  }
  return undefined;
}

function pcoConv1SampleScore(
  values: readonly bigint[],
  width: PcoFloatWidth,
  config: PcoConv1Config,
): number | undefined {
  const residuals: bigint[] = [];
  const mid = 1n << BigInt(width - 1);
  for (const block of pcoConv1SampleBlocks(values)) {
    for (let index = config.order; index < block.length; index += 1) {
      let prediction = config.bias;
      for (let weight = 0; weight < config.order; weight += 1) {
        prediction += config.weights[weight]! * block[index - config.order + weight]!;
      }
      const nonnegative = prediction > 0n ? prediction : 0n;
      const predicted = nonnegative >> BigInt(config.quantization);
      residuals.push(wrapPcoValue(block[index]! - predicted - mid, width));
    }
  }
  if (residuals.length === 0) return undefined;
  const range = rangeOf(residuals);
  const fixedBits = 4 + 5 + 64 + 5 + config.order * 32 + config.order * width;
  return range.offsetBits * residuals.length + fixedBits;
}

function signedOrderedBits(value: bigint, width: number): bigint {
  const mask = (1n << BigInt(width)) - 1n;
  return (value + (1n << BigInt(width - 1))) & mask;
}

function writeConv1LatentChunk(
  writer: PcoBitWriter,
  writeMode: (writer: PcoBitWriter) => void,
  values: readonly bigint[],
  width: PcoFloatWidth,
  config: PcoConv1Config,
  label: string,
  secondaryValues?: readonly bigint[],
): boolean {
  if (width === 64 || values.length <= config.order || config.weights.length !== config.order ||
    (secondaryValues !== undefined && secondaryValues.length !== values.length)) return false;
  const convBits = width === 16 ? 32 : 64;
  const weightMagnitude = config.weights.reduce(
    (sum, weight) => sum + (weight < 0n ? -weight : weight),
    0n,
  );
  const maximumPrediction = (config.bias < 0n ? -config.bias : config.bias) +
    (1n << BigInt(width)) * weightMagnitude;
  if (maximumPrediction >= (1n << BigInt(convBits))) return false;

  const residuals: bigint[] = [];
  const mid = 1n << BigInt(width - 1);
  for (let index = config.order; index < values.length; index += 1) {
    let prediction = config.bias;
    for (let weight = 0; weight < config.order; weight += 1) {
      prediction += config.weights[weight]! * values[index - config.order + weight]!;
    }
    const nonnegative = prediction > 0n ? prediction : 0n;
    const predicted = nonnegative >> BigInt(config.quantization);
    residuals.push(wrapPcoValue(values[index]! - predicted - mid, width));
  }
  const primaryRange = rangeOf(residuals);
  const secondaryStream = secondaryValues === undefined
    ? undefined
    : plainLatentStream(secondaryValues);

  writeMode(writer);
  writer.writeUnsigned(3n, 4, `${label} Conv1 mode`);
  writer.writeUnsigned(BigInt(config.quantization), 5, `${label} Conv1 quantization`);
  writer.writeUnsigned(signedOrderedBits(config.bias, 64), 64, `${label} Conv1 bias`);
  writer.writeUnsigned(BigInt(config.order - 1), 5, `${label} Conv1 order`);
  for (const weight of config.weights) {
    writer.writeUnsigned(signedOrderedBits(weight, 32), 32, `${label} Conv1 weight`);
  }
  writeSingleBinLatentMetadata(writer, primaryRange.lower, primaryRange.offsetBits, width, `${label} Conv1 primary`);
  if (secondaryStream !== undefined) {
    writeSingleBinLatentMetadata(
      writer,
      secondaryStream.range.lower,
      secondaryStream.range.offsetBits,
      width,
      `${label} Conv1 secondary`,
    );
  }
  writer.alignWithZeroes();
  for (let index = 0; index < config.order; index += 1) {
    writer.writeUnsigned(values[index]!, width, `${label} Conv1 initial state`);
  }
  writer.alignWithZeroes();

  let primaryOffset = 0;
  let secondaryOffset = 0;
  let remaining = values.length;
  while (remaining > 0) {
    const batchCount = Math.min(256, remaining);
    const encodedCount = Math.min(batchCount, Math.max(remaining - config.order, 0));
    for (let index = 0; index < encodedCount; index += 1) {
      writer.writeUnsigned(
        residuals[primaryOffset + index]! - primaryRange.lower,
        primaryRange.offsetBits,
        `${label} Conv1 primary offset`,
      );
    }
    primaryOffset += encodedCount;
    if (secondaryStream !== undefined) {
      for (let index = 0; index < batchCount; index += 1) {
        writer.writeUnsigned(
          secondaryStream.encodedValues[secondaryOffset + index]! - secondaryStream.range.lower,
          secondaryStream.range.offsetBits,
          `${label} Conv1 secondary offset`,
        );
      }
      secondaryOffset += batchCount;
    }
    remaining -= batchCount;
  }
  if (primaryOffset !== residuals.length ||
    (secondaryStream !== undefined && secondaryOffset !== secondaryStream.encodedValues.length)) {
    throw new LanceError('INTERNAL_ERROR', `${label} Conv1 batches do not cover the latent streams`);
  }
  writer.alignWithZeroes();
  return true;
}

function encodeConv1LatentCandidates(
  values: readonly bigint[],
  width: PcoFloatWidth,
  writeMode: (writer: PcoBitWriter) => void,
  compressionLevel: number,
  label: string,
  secondaryValues?: readonly bigint[],
): Uint8Array | undefined {
  const maxOrder = Math.min(6, Math.ceil(7 * compressionLevel / 12));
  const orders = new Set(Array.from({ length: maxOrder }, (_, index) => index + 1));
  if (compressionLevel >= 10) {
    const maximumHighOrder = Math.ceil(32 * compressionLevel / 12);
    for (const order of [8, 16, 24, 32]) {
      if (order <= maximumHighOrder) orders.add(order);
    }
  }
  const configs: Array<{ readonly config: PcoConv1Config; readonly score: number }> = [];
  for (const order of orders) {
    const config = pcoConv1Config(values, width, order);
    if (config === undefined) continue;
    const score = pcoConv1SampleScore(values, width, config);
    if (score !== undefined) configs.push({ config, score });
  }
  configs.sort((left, right) => left.score - right.score || left.config.order - right.config.order);

  let best: Uint8Array | undefined;
  const candidateCount = Math.min(3, Math.max(1, Math.ceil(compressionLevel / 4)));
  for (const { config } of configs.slice(0, candidateCount)) {
    const writer = new PcoBitWriter();
    if (!writeConv1LatentChunk(
      writer,
      writeMode,
      values,
      width,
      config,
      label,
      secondaryValues,
    )) continue;
    const candidate = writer.finish();
    if (best === undefined || candidate.byteLength < best.byteLength) best = candidate;
  }
  return best;
}

// Dict mode stores ordered float words and encodes their u32 dictionary indices.
function encodeDictionaryChunk(
  values: readonly bigint[],
  width: PcoFloatWidth,
  maxDictionaryItems: number,
  compressionLevel: number,
): Uint8Array | undefined {
  const firstSeenDictionary: bigint[] = [];
  const indexByValue = new Map<bigint, number>();
  for (const value of values) {
    let index = indexByValue.get(value);
    if (index === undefined) {
      index = firstSeenDictionary.length;
      firstSeenDictionary.push(value);
      if (firstSeenDictionary.length > maxDictionaryItems ||
        firstSeenDictionary.length > MAX_PCO_DICTIONARY_ITEMS) {
        return undefined;
      }
      indexByValue.set(value, index);
    }
  }
  if (firstSeenDictionary.length < 2 || firstSeenDictionary.length >= values.length ||
    firstSeenDictionary.length > MAX_PCO_DICTIONARY_ITEMS) return undefined;

  const sortedDictionary = [...firstSeenDictionary].sort((left, right) =>
    left < right ? -1 : left > right ? 1 : 0);
  const dictionaries = sortedDictionary.every((value, index) => value === firstSeenDictionary[index])
    ? [firstSeenDictionary]
    : [firstSeenDictionary, sortedDictionary];
  const maxDeltaOrder = Math.ceil(7 * compressionLevel / 12);
  let best: Uint8Array | undefined;

  for (const dictionary of dictionaries) {
    const sortedIndexByValue = new Map<bigint, number>();
    for (let index = 0; index < dictionary.length; index += 1) {
      sortedIndexByValue.set(dictionary[index]!, index);
    }
    const indexValues = values.map((value) => BigInt(sortedIndexByValue.get(value)!));
    for (let order = 0; order <= maxDeltaOrder; order += 1) {
      const stream = order === 0
        ? plainLatentStream(indexValues)
        : consecutiveLatentStream(indexValues, 32, order);
      if (stream === undefined) continue;
      const rangeWriter = new PcoBitWriter();
      writeRangeLatentChunk(
        rangeWriter,
        (chunkWriter) => {
          chunkWriter.writeUnsigned(4n, 4, 'dictionary mode');
          chunkWriter.writeUnsigned(BigInt(dictionary.length), 25, 'dictionary length');
          chunkWriter.alignWithZeroes();
          for (const value of dictionary) chunkWriter.writeUnsigned(value, width, 'dictionary value');
        },
        [stream],
        32,
        values.length,
        order,
        false,
        'dictionary index',
        compressionLevel,
      );
      const encoded = rangeWriter.finish();
      if (best === undefined || encoded.byteLength < best.byteLength) best = encoded;
    }
    for (const windowLog of pcoLookbackWindowLogs(compressionLevel, indexValues)) {
      const lookbackWriter = new PcoBitWriter();
      if (!writeLookbackLatentChunk(
        lookbackWriter,
        (chunkWriter) => {
          chunkWriter.writeUnsigned(4n, 4, 'dictionary mode');
          chunkWriter.writeUnsigned(BigInt(dictionary.length), 25, 'dictionary length');
          chunkWriter.alignWithZeroes();
          for (const value of dictionary) chunkWriter.writeUnsigned(value, width, 'dictionary value');
        },
        indexValues,
        32,
        windowLog,
        'dictionary index',
      )) continue;
      const encoded = lookbackWriter.finish();
      if (best === undefined || encoded.byteLength < best.byteLength) best = encoded;
    }

    const conv1 = encodeConv1LatentCandidates(
      indexValues,
      32,
      (writer) => {
        writer.writeUnsigned(4n, 4, 'dictionary mode');
        writer.writeUnsigned(BigInt(dictionary.length), 25, 'dictionary length');
        writer.alignWithZeroes();
        for (const value of dictionary) writer.writeUnsigned(value, width, 'dictionary value');
      },
      compressionLevel,
      'dictionary index',
    );
    if (conv1 !== undefined && (best === undefined || conv1.byteLength < best.byteLength)) best = conv1;
  }
  return best;
}

function encodePcoChunk(
  values: readonly bigint[],
  width: PcoFloatWidth,
  maxDictionaryItems: number,
  compressionLevel: number,
): Uint8Array {
  const rangeWriter = new PcoBitWriter();
  writeClassicRangeChunk(rangeWriter, values, width);
  let best = rangeWriter.finish();
  if (maxDictionaryItems >= 2 && values.length >= 3) {
    const dictionary = encodeDictionaryChunk(
      values,
      width,
      maxDictionaryItems,
      compressionLevel,
    );
    if (dictionary !== undefined && dictionary.byteLength < best.byteLength) best = dictionary;
  }

  const classicLatentWriter = new PcoBitWriter();
  writeRangeLatentChunk(
    classicLatentWriter,
    (chunkWriter) => chunkWriter.writeUnsigned(0n, 4, 'classic mode'),
    [plainLatentStream(values)],
    width,
    values.length,
    0,
    false,
    'classic',
    compressionLevel,
  );
  const classicAns = classicLatentWriter.finish();
  if (classicAns.byteLength < best.byteLength) best = classicAns;

  const maxDeltaOrder = Math.ceil(7 * compressionLevel / 12);
  for (let order = 1; order <= maxDeltaOrder; order += 1) {
    const deltaWriter = new PcoBitWriter();
    if (writeClassicConsecutiveChunk(deltaWriter, values, width, order, compressionLevel)) {
      const delta = deltaWriter.finish();
      if (delta.byteLength < best.byteLength) best = delta;
    }
  }

  for (const windowLog of pcoLookbackWindowLogs(compressionLevel, values)) {
    const lookbackWriter = new PcoBitWriter();
    if (writeLookbackLatentChunk(
      lookbackWriter,
      (chunkWriter) => chunkWriter.writeUnsigned(0n, 4, 'classic mode'),
      values,
      width,
      windowLog,
      'classic',
    )) {
      const lookback = lookbackWriter.finish();
      if (lookback.byteLength < best.byteLength) best = lookback;
    }
  }

  const classicConv1 = encodeConv1LatentCandidates(
    values,
    width,
    (writer) => writer.writeUnsigned(0n, 4, 'classic mode'),
    compressionLevel,
    'classic',
  );
  if (classicConv1 !== undefined && classicConv1.byteLength < best.byteLength) best = classicConv1;

  for (const base of floatMultCandidateBases(values, width)) {
    const floatMult = encodeFloatMultChunk(values, width, base, compressionLevel);
    if (floatMult !== undefined && floatMult.byteLength < best.byteLength) best = floatMult;
  }

  const quantShifts = floatQuantCandidateShifts(values, width, compressionLevel);
  for (const shift of quantShifts) {
    const floatQuantWriter = new PcoBitWriter();
    if (writeFloatQuantChunk(floatQuantWriter, values, width, shift, compressionLevel)) {
      const floatQuant = floatQuantWriter.finish();
      if (floatQuant.byteLength < best.byteLength) best = floatQuant;
    }
  }

  // Compare delta candidates at every sampled FloatQuant shift.
  for (const deltaQuantShift of quantShifts) {
    for (let order = 1; order <= maxDeltaOrder; order += 1) {
      for (const secondaryDelta of [false, true]) {
        const floatQuantDeltaWriter = new PcoBitWriter();
        if (writeFloatQuantChunk(
          floatQuantDeltaWriter,
          values,
          width,
          deltaQuantShift,
          compressionLevel,
          order,
          secondaryDelta,
        )) {
          const floatQuantDelta = floatQuantDeltaWriter.finish();
          if (floatQuantDelta.byteLength < best.byteLength) best = floatQuantDelta;
        }
      }
    }

    const shiftBits = BigInt(deltaQuantShift);
    const lowMask = (1n << shiftBits) - 1n;
    const primaryMid = (1n << BigInt(width - 1)) >> shiftBits;
    const primary: bigint[] = [];
    const secondary: bigint[] = [];
    for (const ordered of values) {
      const high = ordered >> shiftBits;
      const low = ordered & lowMask;
      primary.push(high);
      secondary.push(high < primaryMid ? lowMask ^ low : low);
    }
    const floatQuantConv1 = encodeConv1LatentCandidates(
      primary,
      width,
      (writer) => {
        writer.writeUnsigned(3n, 4, 'float quantization mode');
        writer.writeUnsigned(BigInt(deltaQuantShift), 8, 'float quantization shift');
      },
      compressionLevel,
      'float quantization',
      secondary,
    );
    if (floatQuantConv1 !== undefined && floatQuantConv1.byteLength < best.byteLength) {
      best = floatQuantConv1;
    }
    for (const windowLog of pcoLookbackWindowLogs(compressionLevel, primary)) {
      for (const secondaryDelta of [false, true]) {
        const floatQuantLookbackWriter = new PcoBitWriter();
        if (writeLookbackLatentChunk(
          floatQuantLookbackWriter,
          (chunkWriter) => {
            chunkWriter.writeUnsigned(3n, 4, 'float quantization mode');
            chunkWriter.writeUnsigned(BigInt(deltaQuantShift), 8, 'float quantization shift');
          },
          primary,
          width,
          windowLog,
          'float quantization',
          secondary,
          secondaryDelta,
        )) {
          const floatQuantLookback = floatQuantLookbackWriter.finish();
          if (floatQuantLookback.byteLength < best.byteLength) best = floatQuantLookback;
        }
      }
    }
  }
  return best;
}

/** Encode raw little-endian float words as a Pco standalone v3 / format 4.1 file. */
export function encodePcoFloatFile(
  values: Uint8Array,
  width: PcoFloatWidth,
  rowCount: number,
  valueDimension = 1,
  compressionLevel = 8,
): Uint8Array {
  const widthBytes = width / 8;
  const valueCount = rowCount * valueDimension;
  if (!Number.isSafeInteger(rowCount) || rowCount < 0 ||
    !Number.isSafeInteger(valueDimension) || valueDimension <= 0 ||
    !Number.isSafeInteger(compressionLevel) || compressionLevel < 0 || compressionLevel > 12 ||
    !Number.isSafeInteger(valueCount) || valueCount > Math.floor(0x7fff_ffff / widthBytes) ||
    values.byteLength !== valueCount * widthBytes) {
    throw new LanceError('INVALID_ARGUMENT', 'Pcodec input count does not match its float buffer');
  }

  const type = pcoFloatType(width);
  const writer = new PcoBitWriter();
  writer.writeAlignedBytes(Uint8Array.of(112, 99, 111, 33, 3, type), 'standalone header');
  const hintBits = Math.max(1, valueCount.toString(2).length);
  writer.writeUnsigned(BigInt(hintBits - 1), 6, 'standalone size hint width');
  writer.writeUnsigned(BigInt(valueCount), hintBits, 'standalone size hint');
  writer.alignWithZeroes();
  writer.writeAlignedBytes(Uint8Array.of(4, 1), 'format header');

  const maxChunkValues = 1 << 24;
  for (let start = 0; start < valueCount; start += maxChunkValues) {
    const count = Math.min(maxChunkValues, valueCount - start);
    const ordered = Array.from({ length: count }, (_, index) => {
      const itemIndex = start + index;
      const row = Math.floor(itemIndex / rowCount);
      const position = itemIndex % rowCount;
      const sourceIndex = position * valueDimension + row;
      return floatRawToOrdered(
        readLittleEndianWord(values, sourceIndex * widthBytes, widthBytes),
        width,
      );
    });
    writer.writeAlignedBytes(Uint8Array.of(type), 'chunk type');
    writer.writeUnsigned(BigInt(count - 1), 24, 'chunk count');
    const maxDictionaryItems = Math.min(
      MAX_PCO_DICTIONARY_ITEMS,
      Math.max(2, Math.ceil(count * compressionLevel / 12)),
    );
    writer.writeAlignedBytes(
      encodePcoChunk(ordered, width, maxDictionaryItems, compressionLevel),
      'chunk payload',
    );
  }

  writer.writeAlignedBytes(Uint8Array.of(0), 'file terminator');
  return writer.finish();
}
