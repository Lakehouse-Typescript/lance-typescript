import { LanceError } from '../errors.js';

type FloatWidth = 16 | 32 | 64;
type PcoMode =
  | { readonly kind: 'classic' }
  | { readonly kind: 'dict'; readonly values: readonly bigint[] }
  | { readonly kind: 'float-mult'; readonly base: bigint }
  | { readonly kind: 'float-quant'; readonly shift: number };

type PcoDelta =
  | { readonly kind: 'none' }
  | { readonly kind: 'consecutive'; readonly order: number; readonly secondary: boolean }
  | {
    readonly kind: 'lookback';
    readonly window: number;
    readonly state: number;
    readonly secondary: boolean;
  }
  | {
    readonly kind: 'conv1';
    readonly order: number;
    readonly quantization: number;
    readonly bias: bigint;
    readonly weights: readonly bigint[];
  };

interface PcoBin {
  readonly weight: number;
  readonly lower: bigint;
  readonly offsetBits: number;
}

interface PcoLatentMeta {
  readonly width: number;
  readonly ansSizeLog: number;
  readonly bins: readonly PcoBin[];
}

interface PcoLatentState {
  readonly deltaState: readonly bigint[];
  readonly ansStates: number[];
  readonly nodes: readonly PcoAnsNode[];
}

interface PcoAnsNode {
  readonly nextStateBase: number;
  readonly bitsToRead: number;
  readonly offsetBits: number;
  readonly lower: bigint;
}

interface PcoChunkMeta {
  readonly mode: PcoMode;
  readonly delta: PcoDelta;
  readonly deltaLatent: PcoLatentMeta | undefined;
  readonly primary: PcoLatentMeta;
  readonly secondary: PcoLatentMeta | undefined;
}

const FULL_BATCH_SIZE = 256;
const MAX_ENTRIES = 1 << 24;

class PcoBitReader {
  bitOffset = 0;

  constructor(readonly bytes: Uint8Array) {}

  readUnsigned(width: number, label: string): bigint {
    if (!Number.isInteger(width) || width < 0 || width > 128) {
      throw new LanceError('CORRUPT_FILE', `${label} has an invalid bit width`);
    }
    if (this.bitOffset + width > this.bytes.byteLength * 8) {
      throw new LanceError('CORRUPT_FILE', `Pcodec ${label} is truncated`);
    }
    let remaining = width;
    let result = 0n;
    let targetBit = 0;
    while (remaining > 0) {
      const byteIndex = Math.floor(this.bitOffset / 8);
      const sourceBit = this.bitOffset % 8;
      const take = Math.min(8 - sourceBit, remaining);
      const mask = (1 << take) - 1;
      const part = (this.bytes[byteIndex]! >> sourceBit) & mask;
      result |= BigInt(part) << BigInt(targetBit);
      this.bitOffset += take;
      targetBit += take;
      remaining -= take;
    }
    return result;
  }

  readNumber(width: number, label: string): number {
    return Number(this.readUnsigned(width, label));
  }

  readAlignedByte(label: string): number {
    if (this.bitOffset % 8 !== 0) {
      throw new LanceError('CORRUPT_FILE', `Pcodec ${label} is not byte aligned`);
    }
    return this.readNumber(8, label);
  }

  readAlignedBytes(count: number, label: string): Uint8Array {
    if (this.bitOffset % 8 !== 0 || !Number.isSafeInteger(count) || count < 0) {
      throw new LanceError('CORRUPT_FILE', `Pcodec ${label} has invalid byte framing`);
    }
    const start = this.bitOffset / 8;
    const end = start + count;
    if (!Number.isSafeInteger(end) || end > this.bytes.byteLength) {
      throw new LanceError('CORRUPT_FILE', `Pcodec ${label} is truncated`);
    }
    this.bitOffset = end * 8;
    return this.bytes.subarray(start, end);
  }

  alignWithZeroes(label: string): void {
    while (this.bitOffset % 8 !== 0) {
      if (this.readNumber(1, label) !== 0) {
        throw new LanceError('CORRUPT_FILE', `Pcodec ${label} contains nonzero padding`);
      }
    }
  }
}

function corrupt(message: string): never {
  throw new LanceError('CORRUPT_FILE', message);
}

function maskFor(width: number): bigint {
  return (1n << BigInt(width)) - 1n;
}

function wrap(value: bigint, width: number): bigint {
  return value & maskFor(width);
}

function readVarint(reader: PcoBitReader): bigint {
  const width = reader.readNumber(6, 'standalone size hint width') + 1;
  const value = reader.readUnsigned(width, 'standalone size hint');
  reader.alignWithZeroes('standalone size hint padding');
  return value;
}

function readSignedOrdered(reader: PcoBitReader, width: number, label: string): bigint {
  const sign = 1n << BigInt(width - 1);
  const value = reader.readUnsigned(width, label) ^ sign;
  return BigInt.asIntN(width, value);
}

function precisionBits(width: FloatWidth): number {
  return width === 16 ? 10 : width === 32 ? 23 : 52;
}

function floatRawToOrdered(bits: bigint, width: FloatWidth): bigint {
  const sign = 1n << BigInt(width - 1);
  const mask = maskFor(width);
  return (bits & sign) === 0n ? bits ^ sign : bits ^ mask;
}

function floatOrderedToRaw(bits: bigint, width: FloatWidth): bigint {
  const sign = 1n << BigInt(width - 1);
  const mask = maskFor(width);
  return (bits & sign) !== 0n ? bits ^ sign : bits ^ mask;
}

function float16ToNumber(bits: number): number {
  const sign = (bits & 0x8000) === 0 ? 1 : -1;
  const exponent = (bits >> 10) & 0x1f;
  const fraction = bits & 0x03ff;
  if (exponent === 0) return sign * 2 ** -14 * (fraction / 1024);
  if (exponent === 0x1f) return fraction === 0 ? sign * Infinity : Number.NaN;
  return sign * 2 ** (exponent - 15) * (1 + fraction / 1024);
}

function numberToFloat16(value: number): number {
  const buffer = new ArrayBuffer(4);
  const view = new DataView(buffer);
  view.setFloat32(0, value, true);
  const bits = view.getUint32(0, true);
  const sign = (bits >>> 16) & 0x8000;
  const exponent = (bits >>> 23) & 0xff;
  const fraction = bits & 0x7fffff;
  if (exponent === 0xff) return sign | (fraction === 0 ? 0x7c00 : 0x7e00);
  const halfExponent = exponent - 127 + 15;
  if (halfExponent >= 0x1f) return sign | 0x7c00;
  if (halfExponent <= 0) {
    if (halfExponent < -10) return sign;
    const mantissa = fraction | 0x800000;
    const shift = 14 - halfExponent;
    let halfFraction = mantissa >>> shift;
    const remainder = mantissa & ((1 << shift) - 1);
    const halfway = 1 << (shift - 1);
    if (remainder > halfway || (remainder === halfway && (halfFraction & 1) !== 0)) {
      halfFraction += 1;
    }
    return sign | halfFraction;
  }
  let halfFraction = fraction >>> 13;
  const remainder = fraction & 0x1fff;
  if (remainder > 0x1000 || (remainder === 0x1000 && (halfFraction & 1) !== 0)) {
    halfFraction += 1;
    if (halfFraction === 0x400) {
      halfFraction = 0;
      if (halfExponent + 1 >= 0x1f) return sign | 0x7c00;
      return sign | ((halfExponent + 1) << 10) | halfFraction;
    }
  }
  return sign | (halfExponent << 10) | halfFraction;
}

export function floatBitsToNumber(bits: bigint, width: FloatWidth): number {
  if (width === 16) return float16ToNumber(Number(bits));
  const buffer = new ArrayBuffer(8);
  const view = new DataView(buffer);
  if (width === 32) {
    view.setUint32(0, Number(bits), true);
    return view.getFloat32(0, true);
  }
  view.setBigUint64(0, bits, true);
  return view.getFloat64(0, true);
}

export function numberToFloatBits(value: number, width: FloatWidth): bigint {
  if (width === 16) return BigInt(numberToFloat16(value));
  const buffer = new ArrayBuffer(8);
  const view = new DataView(buffer);
  if (width === 32) {
    view.setFloat32(0, value, true);
    return BigInt(view.getUint32(0, true));
  }
  view.setFloat64(0, value, true);
  return view.getBigUint64(0, true);
}

function floatOrderedToNumber(bits: bigint, width: FloatWidth): number {
  return floatBitsToNumber(floatOrderedToRaw(bits, width), width);
}

function parseDelta(reader: PcoBitReader): PcoDelta {
  const variant = reader.readNumber(4, 'delta encoding variant');
  if (variant === 0) return { kind: 'none' };
  if (variant === 1) {
    const order = reader.readNumber(3, 'consecutive delta order');
    const secondary = reader.readNumber(1, 'consecutive secondary flag') !== 0;
    if (order === 0 || order > 7) corrupt('Pcodec consecutive delta order is invalid');
    return { kind: 'consecutive', order, secondary };
  }
  if (variant === 2) {
    const windowLog = 1 + reader.readNumber(5, 'lookback window size');
    const stateLog = reader.readNumber(4, 'lookback state size');
    const secondary = reader.readNumber(1, 'lookback secondary flag') !== 0;
    if (windowLog > 32 || stateLog > windowLog) corrupt('Pcodec lookback state exceeds its window');
    return { kind: 'lookback', window: 2 ** windowLog, state: 2 ** stateLog, secondary };
  }
  if (variant === 3) {
    const quantization = reader.readNumber(5, 'Conv1 quantization');
    const bias = readSignedOrdered(reader, 64, 'Conv1 bias');
    const order = 1 + reader.readNumber(5, 'Conv1 order');
    const weights: bigint[] = [];
    for (let index = 0; index < order; index += 1) {
      weights.push(readSignedOrdered(reader, 32, 'Conv1 weight'));
    }
    if (order > 32) corrupt('Pcodec Conv1 order is invalid');
    return { kind: 'conv1', order, quantization, bias, weights };
  }
  return corrupt(`Pcodec uses unknown delta encoding ${variant}`);
}

function stateLength(delta: PcoDelta): number {
  switch (delta.kind) {
    case 'none': return 0;
    case 'consecutive':
    case 'conv1': return delta.order;
    case 'lookback': return delta.state;
  }
}

function readLatentMeta(
  reader: PcoBitReader,
  width: number,
  lookbackWindow?: number,
): PcoLatentMeta {
  const ansSizeLog = reader.readNumber(4, 'ANS table size');
  const binCount = reader.readNumber(15, 'bin count');
  if (ansSizeLog > 14) corrupt('Pcodec ANS table exceeds the supported size');
  if ((2 ** ansSizeLog) < binCount || (binCount === 1 && ansSizeLog !== 0)) {
    corrupt('Pcodec ANS table size does not match its bin count');
  }
  const offsetWidth = Math.log2(width) + 1;
  const bins: PcoBin[] = [];
  let weightSum = 0;
  for (let index = 0; index < binCount; index += 1) {
    const weight = reader.readNumber(ansSizeLog, 'bin weight') + 1;
    const lower = reader.readUnsigned(width, 'bin lower bound');
    const offsetBits = reader.readNumber(offsetWidth, 'bin offset width');
    if (offsetBits > width) corrupt('Pcodec bin offset width exceeds its latent type');
    if (lookbackWindow !== undefined && (lower < 1n || lower > BigInt(lookbackWindow))) {
      corrupt('Pcodec lookback bin lower bound is outside its window');
    }
    weightSum += weight;
    bins.push({ weight, lower, offsetBits });
  }
  if (binCount > 0 && weightSum !== 2 ** ansSizeLog) {
    corrupt('Pcodec bin weights do not fill the ANS table');
  }
  return { width, ansSizeLog, bins };
}

function parseChunkMeta(reader: PcoBitReader, width: FloatWidth): PcoChunkMeta {
  const modeVariant = reader.readNumber(4, 'mode variant');
  let mode: PcoMode;
  if (modeVariant === 0) {
    mode = { kind: 'classic' };
  } else if (modeVariant === 1) {
    reader.readUnsigned(width, 'integer multiplier');
    corrupt('Pcodec integer multiplier mode cannot encode floats');
  } else if (modeVariant === 2) {
    const base = reader.readUnsigned(width, 'float multiplier base');
    mode = { kind: 'float-mult', base };
  } else if (modeVariant === 3) {
    mode = { kind: 'float-quant', shift: reader.readNumber(8, 'float quantization shift') };
  } else if (modeVariant === 4) {
    const dictLength = reader.readNumber(25, 'dictionary length');
    reader.alignWithZeroes('dictionary alignment');
    if (dictLength > MAX_ENTRIES) corrupt('Pcodec dictionary is too large');
    const values: bigint[] = [];
    for (let index = 0; index < dictLength; index += 1) {
      values.push(reader.readUnsigned(width, 'dictionary value'));
    }
    mode = { kind: 'dict', values };
  } else {
    return corrupt(`Pcodec uses unknown mode ${modeVariant}`);
  }

  const delta = parseDelta(reader);
  const deltaLatent = delta.kind === 'lookback'
    ? readLatentMeta(reader, 32, delta.window)
    : undefined;
  const primaryWidth = mode.kind === 'dict' ? 32 : width;
  const primary = readLatentMeta(reader, primaryWidth);
  const secondary = mode.kind === 'float-mult' || mode.kind === 'float-quant'
    ? readLatentMeta(reader, width)
    : undefined;

  if (mode.kind === 'float-quant' && (mode.shift === 0 || mode.shift > precisionBits(width))) {
    corrupt('Pcodec float quantization shift is outside the float precision');
  }
  if (mode.kind === 'float-mult') {
    const baseValue = floatOrderedToNumber(mode.base, width);
    if (!Number.isFinite(baseValue) || baseValue === 0) {
      corrupt('Pcodec float multiplier base is not finite and nonzero');
    }
  }
  if (delta.kind === 'conv1' && primaryWidth === 64) {
    corrupt('Pcodec Conv1 cannot use 64-bit latent values');
  }
  if (delta.kind === 'conv1') {
    const convBits = primaryWidth === 16 ? 32 : 64;
    const maximumPrediction = delta.bias < 0n ? -delta.bias : delta.bias;
    let coefficientMagnitude = 0n;
    for (const weight of delta.weights) coefficientMagnitude += weight < 0n ? -weight : weight;
    const maximum = maximumPrediction + (1n << BigInt(primaryWidth)) * coefficientMagnitude;
    if (maximum >= (1n << BigInt(convBits))) corrupt('Pcodec Conv1 parameters exceed their accumulator width');
  }

  return { mode, delta, deltaLatent, primary, secondary };
}

function deltaStateCount(delta: PcoDelta, useDelta: boolean): number {
  return useDelta ? stateLength(delta) : 0;
}

function ansNodes(meta: PcoLatentMeta): PcoAnsNode[] {
  if (meta.bins.length === 0) return [];
  const tableSize = 2 ** meta.ansSizeLog;
  const stateSymbols = new Array<number>(tableSize);
  let stride = Math.floor(3 * tableSize / 5);
  if (stride % 2 === 0) stride += 1;
  let step = 0;
  for (let symbol = 0; symbol < meta.bins.length; symbol += 1) {
    for (let occurrence = 0; occurrence < meta.bins[symbol]!.weight; occurrence += 1) {
      stateSymbols[(stride * step) & (tableSize - 1)] = symbol;
      step += 1;
    }
  }
  if (step !== tableSize || stateSymbols.some((symbol) => symbol === undefined)) {
    corrupt('Pcodec ANS state table is incomplete');
  }

  const symbolNext = meta.bins.map((bin) => bin.weight);
  const nodes: PcoAnsNode[] = [];
  const tableLog = meta.ansSizeLog;
  for (const symbol of stateSymbols) {
    const bin = meta.bins[symbol]!;
    const next = symbolNext[symbol]!;
    const bitsToRead = tableLog - Math.floor(Math.log2(next));
    const nextStateBase = next * 2 ** bitsToRead - tableSize;
    if (nextStateBase < 0 || nextStateBase >= tableSize) corrupt('Pcodec ANS transition is invalid');
    nodes.push({ nextStateBase, bitsToRead, offsetBits: bin.offsetBits, lower: bin.lower });
    symbolNext[symbol] = next + 1;
  }
  return nodes;
}

function readLatentState(
  reader: PcoBitReader,
  meta: PcoLatentMeta,
  stateCount: number,
): PcoLatentState {
  const deltaState: bigint[] = [];
  for (let index = 0; index < stateCount; index += 1) {
    deltaState.push(reader.readUnsigned(meta.width, 'page delta state'));
  }
  const ansStates: number[] = [];
  for (let index = 0; index < 4; index += 1) {
    const state = reader.readNumber(meta.ansSizeLog, 'page ANS state');
    if (state >= 2 ** meta.ansSizeLog) corrupt('Pcodec page ANS state exceeds its table');
    ansStates.push(state);
  }
  return { deltaState, ansStates, nodes: ansNodes(meta) };
}

function readLatentBatch(
  reader: PcoBitReader,
  meta: PcoLatentMeta,
  state: PcoLatentState,
  count: number,
): bigint[] {
  if (count === 0) return [];
  if (meta.bins.length === 0 || state.nodes.length === 0) {
    corrupt(`Pcodec has no bins for ${count} latent values`);
  }
  const selected: PcoAnsNode[] = [];
  for (let index = 0; index < count; index += 1) {
    const interleave = index % 4;
    const node = state.nodes[state.ansStates[interleave]!]!;
    const ansValue = reader.readNumber(node.bitsToRead, 'ANS symbol');
    const nextState = node.nextStateBase + ansValue;
    if (nextState >= state.nodes.length) corrupt('Pcodec ANS state transition exceeds its table');
    state.ansStates[interleave] = nextState;
    selected.push(node);
  }
  const values = new Array<bigint>(count);
  for (let index = 0; index < count; index += 1) {
    const node = selected[index]!;
    const offset = reader.readUnsigned(node.offsetBits, 'latent offset');
    values[index] = wrap(node.lower + offset, meta.width);
  }
  return values;
}

function reconstructLatents(
  encoded: readonly bigint[],
  initialState: readonly bigint[],
  delta: PcoDelta,
  width: number,
  lookbacks: readonly bigint[],
  expectedCount: number,
): bigint[] {
  const stateCount = stateLength(delta);
  const outputCount = expectedCount;
  const output = new Array<bigint>(outputCount);
  const modulusMid = 1n << BigInt(width - 1);
  if (delta.kind === 'none') {
    if (encoded.length !== expectedCount) corrupt('Pcodec latent count does not match its chunk');
    return [...encoded];
  }

  if (delta.kind === 'lookback') {
    for (let index = 0; index < Math.min(stateCount, outputCount); index += 1) {
      output[index] = initialState[index] ?? 0n;
    }
    if (encoded.length !== Math.max(0, outputCount - stateCount) || lookbacks.length !== encoded.length) {
      corrupt('Pcodec lookback count does not match its residuals');
    }
    for (let index = stateCount; index < outputCount; index += 1) {
      const encodedIndex = index - stateCount;
      const lookback = lookbacks[encodedIndex]!;
      if (lookback === 0n || lookback > BigInt(delta.window)) corrupt('Pcodec lookback exceeds its window');
      const prior = index - Number(lookback);
      const reference = prior < 0 ? 0n : output[prior]!;
      output[index] = wrap(reference + wrap(encoded[encodedIndex]! + modulusMid, width), width);
    }
    return output;
  }

  if (delta.kind === 'conv1') {
    if (encoded.length !== Math.max(0, outputCount - stateCount)) {
      corrupt('Pcodec Conv1 count does not match its residuals');
    }
    const state = Array.from({ length: delta.order }, (_, index) => initialState[index] ?? 0n);
    for (let index = 0; index < Math.min(delta.order, outputCount); index += 1) {
      output[index] = state[index]!;
    }
    for (let index = 0; index < encoded.length; index += 1) {
      let prediction = width === 16 ? BigInt.asIntN(32, delta.bias) : delta.bias;
      for (let weight = 0; weight < delta.order; weight += 1) {
        const latent = state[weight]!;
        const conv = width === 16
          ? BigInt.asIntN(32, latent)
          : BigInt.asIntN(64, latent);
        const coefficient = width === 16
          ? BigInt.asIntN(32, delta.weights[weight]!)
          : delta.weights[weight]!;
        prediction += coefficient * conv;
      }
      const nonnegative = prediction > 0n ? prediction : 0n;
      const decoded = wrap((nonnegative >> BigInt(delta.quantization)) +
        wrap(encoded[index]! + modulusMid, width), width);
      output[delta.order + index] = decoded;
      state.copyWithin(0, 1);
      state[delta.order - 1] = decoded;
    }
    return output;
  }

  const residuals = new Array<bigint>(outputCount).fill(modulusMid);
  if (encoded.length !== Math.max(0, outputCount - stateCount)) {
    corrupt('Pcodec consecutive count does not match its residuals');
  }
  for (let index = 0; index < encoded.length; index += 1) {
    residuals[index] = wrap(encoded[index]! + modulusMid, width);
  }
  const moments = Array.from({ length: stateCount }, (_, index) => initialState[index] ?? 0n);
  for (let order = stateCount - 1; order >= 0; order -= 1) {
    let moment = moments[order]!;
    for (let index = 0; index < outputCount; index += 1) {
      const residual = residuals[index]!;
      residuals[index] = moment;
      moment = wrap(moment + residual, width);
    }
  }
  return residuals;
}

function floatIntFromLatent(bits: bigint, width: FloatWidth): bigint {
  const sign = 1n << BigInt(width - 1);
  const mask = maskFor(width);
  const negative = (bits & sign) === 0n;
  const magnitude = (bits ^ (negative ? mask : 0n)) & (sign - 1n);
  const gpi = 1n << BigInt(precisionBits(width) + 1);
  let raw: bigint;
  if (magnitude < gpi) {
    raw = numberToFloatBits(Number(magnitude), width);
  } else {
    const gpiRaw = numberToFloatBits(Number(gpi), width);
    raw = wrap(magnitude + wrap(gpiRaw - gpi, width), width);
  }
  return raw | (negative ? sign : 0n);
}

function floatMultResult(mult: bigint, base: number, width: FloatWidth): bigint {
  const multRaw = floatIntFromLatent(mult, width);
  const exponentBits = width === 16 ? 5n : width === 32 ? 8n : 11n;
  const fractionBits = BigInt(width) - exponentBits - 1n;
  const fractionMask = (1n << fractionBits) - 1n;
  const exponentMask = (1n << exponentBits) - 1n;
  const exponent = (multRaw >> fractionBits) & exponentMask;
  const fraction = multRaw & fractionMask;
  if (exponent === exponentMask && fraction !== 0n) {
    return multRaw | (1n << (fractionBits - 1n));
  }
  const value = floatBitsToNumber(multRaw, width);
  return numberToFloatBits(value * base, width);
}

function joinFloatValues(
  mode: PcoMode,
  primary: readonly bigint[],
  secondary: readonly bigint[] | undefined,
  width: FloatWidth,
): Uint8Array {
  const byteWidth = width / 8;
  const output = new Uint8Array(primary.length * byteWidth);
  if (!Number.isSafeInteger(output.byteLength)) corrupt('Pcodec output is too large');
  const view = new DataView(output.buffer, output.byteOffset, output.byteLength);
  const mid = 1n << BigInt(width - 1);
  const mask = maskFor(width);
  for (let index = 0; index < primary.length; index += 1) {
    let bits: bigint;
    if (mode.kind === 'classic') {
      bits = floatOrderedToRaw(primary[index]!, width);
    } else if (mode.kind === 'dict') {
      const dictIndex = Number(primary[index]!);
      if (!Number.isSafeInteger(dictIndex) || dictIndex >= mode.values.length) {
        corrupt('Pcodec dictionary index exceeds its length');
      }
      bits = floatOrderedToRaw(mode.values[dictIndex]!, width);
    } else if (mode.kind === 'float-quant') {
      const value = secondary?.[index];
      if (value === undefined) corrupt('Pcodec float quantization has no secondary latent');
      const highMask = mask ^ ((1n << BigInt(mode.shift)) - 1n);
      const flip = primary[index]! < (mid >> BigInt(mode.shift)) ? highMask : mid;
      bits = ((primary[index]! << BigInt(mode.shift)) ^ value ^ flip) & mask;
    } else {
      const adjustment = secondary?.[index];
      if (adjustment === undefined) corrupt('Pcodec float multiplier has no secondary latent');
      const base = floatOrderedToNumber(mode.base, width);
      const unadjusted = floatMultResult(primary[index]!, base, width);
      const ordered = floatRawToOrdered(unadjusted, width);
      bits = floatOrderedToRaw(wrap(ordered + adjustment + mid, width), width);
    }
    const offset = index * byteWidth;
    if (width === 16) view.setUint16(offset, Number(bits), true);
    else if (width === 32) view.setUint32(offset, Number(bits), true);
    else view.setBigUint64(offset, bits, true);
  }
  return output;
}

function decodeChunk(
  reader: PcoBitReader,
  count: number,
  width: FloatWidth,
): Uint8Array {
  const chunk = parseChunkMeta(reader, width);
  reader.alignWithZeroes('chunk metadata padding');

  const primaryStateCount = deltaStateCount(chunk.delta, true);
  const secondaryUsesDelta = chunk.delta.kind !== 'none' &&
    (chunk.delta.kind === 'consecutive' || chunk.delta.kind === 'lookback'
      ? chunk.delta.secondary
      : false);
  const secondaryStateCount = chunk.secondary === undefined
    ? 0
    : deltaStateCount(chunk.delta, secondaryUsesDelta);
  const deltaState = chunk.deltaLatent === undefined
    ? undefined
    : readLatentState(reader, chunk.deltaLatent, 0);
  const primaryPageState = readLatentState(reader, chunk.primary, primaryStateCount);
  const secondaryPageState = chunk.secondary === undefined
    ? undefined
    : readLatentState(reader, chunk.secondary, secondaryStateCount);
  reader.alignWithZeroes('page metadata padding');

  const primaryEncoded: bigint[] = [];
  const secondaryEncoded: bigint[] = [];
  const lookbacks: bigint[] = [];
  let remaining = count;
  while (remaining > 0) {
    const batchCount = Math.min(FULL_BATCH_SIZE, remaining);
    const encodeCount = primaryStateCount === 0
      ? batchCount
      : Math.min(batchCount, Math.max(remaining - primaryStateCount, 0));
    if (chunk.deltaLatent !== undefined && deltaState !== undefined) {
      lookbacks.push(...readLatentBatch(reader, chunk.deltaLatent, deltaState, encodeCount));
    }
    primaryEncoded.push(...readLatentBatch(
      reader,
      chunk.primary,
      primaryPageState,
      primaryStateCount === 0 ? batchCount : encodeCount,
    ));
    if (chunk.secondary !== undefined && secondaryPageState !== undefined) {
      secondaryEncoded.push(...readLatentBatch(
        reader,
        chunk.secondary,
        secondaryPageState,
        secondaryStateCount === 0 ? batchCount : encodeCount,
      ));
    }
    remaining -= batchCount;
  }

  const primary = reconstructLatents(
    primaryEncoded,
    primaryPageState.deltaState,
    chunk.delta,
    chunk.primary.width,
    lookbacks,
    count,
  );
  const secondary = chunk.secondary === undefined || secondaryPageState === undefined
    ? undefined
    : reconstructLatents(
      secondaryEncoded,
      secondaryPageState.deltaState,
      secondaryUsesDelta ? chunk.delta : { kind: 'none' },
      chunk.secondary.width,
      secondaryUsesDelta ? lookbacks : [],
      count,
    );
  if (primary.length !== count || (secondary !== undefined && secondary.length !== count)) {
    corrupt('Pcodec decoded values do not match the chunk count');
  }

  const result = joinFloatValues(chunk.mode, primary, secondary, width);
  reader.alignWithZeroes('page data padding');
  return result;
}

/** Decode one Pco standalone v3 / format 4.1 file containing float values. */
export function decodePcoFloatFile(
  bytes: Uint8Array,
  expectedWidth: FloatWidth,
  expectedValueCount: number,
): Uint8Array {
  if (!Number.isSafeInteger(expectedValueCount) || expectedValueCount < 0) {
    throw new LanceError('CORRUPT_FILE', 'Pcodec expected item count is invalid');
  }
  const reader = new PcoBitReader(bytes);
  const magic = reader.readAlignedBytes(4, 'magic header');
  if (magic[0] !== 112 || magic[1] !== 99 || magic[2] !== 111 || magic[3] !== 33) {
    corrupt('Pcodec magic header is invalid');
  }
  const standaloneVersion = reader.readAlignedByte('standalone version');
  if (standaloneVersion !== 3) {
    throw new LanceError('UNSUPPORTED_VERSION', `Pcodec standalone version ${standaloneVersion} is not supported`);
  }
  const uniformType = reader.readAlignedByte('uniform number type');
  const nHint = readVarint(reader);
  const major = reader.readAlignedByte('format major version');
  const minor = reader.readAlignedByte('format minor version');
  if (major !== 4 || minor !== 1) {
    throw new LanceError('UNSUPPORTED_VERSION', `Pcodec format version ${major}.${minor} is not supported`);
  }
  const expectedType = expectedWidth === 16 ? 9 : expectedWidth === 32 ? 5 : 6;
  if (uniformType !== 0 && uniformType !== expectedType) {
    corrupt('Pcodec uniform number type does not match the Lance field');
  }

  const byteWidth = expectedWidth / 8;
  if (expectedValueCount > Math.floor(0x7fff_ffff / byteWidth)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Pcodec output exceeds the runtime byte limit');
  }
  const chunks: Uint8Array[] = [];
  let valueCount = 0;
  while (true) {
    const type = reader.readAlignedByte('chunk type or termination');
    if (type === 0) break;
    if (type !== expectedType || (uniformType !== 0 && type !== uniformType)) {
      corrupt('Pcodec chunk number type does not match the Lance field');
    }
    const chunkCount = reader.readNumber(24, 'chunk count') + 1;
    if (chunkCount > MAX_ENTRIES || valueCount + chunkCount > expectedValueCount) {
      corrupt('Pcodec chunk counts exceed the Lance value count');
    }
    const decoded = decodeChunk(reader, chunkCount, expectedWidth);
    chunks.push(decoded);
    valueCount += chunkCount;
  }
  reader.alignWithZeroes('file termination padding');
  if (reader.bitOffset !== bytes.byteLength * 8) corrupt('Pcodec file has trailing bytes');
  if (nHint !== 0n && nHint !== BigInt(valueCount)) corrupt('Pcodec size hint does not match its chunks');
  if (valueCount !== expectedValueCount) corrupt('Pcodec file count does not match its Lance chunk');

  const output = new Uint8Array(valueCount * byteWidth);
  let outputOffset = 0;
  for (const chunk of chunks) {
    output.set(chunk, outputOffset);
    outputOffset += chunk.byteLength;
  }
  return output;
}
