import { LanceError } from '../errors.js';

const COMMON_INPUTS = 'te/oasripcnw.hlm-du012g=:bf3y5&_4v9678k%?xCDASFIBEjPTzRNM+LOqHG';
const ENCODER = new TextEncoder();

/** Looks up a token in the serialized Rust fst map used by Lance token dictionaries. */
export function lookupLanceFtsToken(fst: Uint8Array, token: string): number | undefined {
  const corrupt = (): never => {
    throw new LanceError('CORRUPT_FILE', 'FTS token dictionary contains an invalid finite state map');
  };
  if (fst.byteLength < 32) return corrupt();
  const view = new DataView(fst.buffer, fst.byteOffset, fst.byteLength);
  const version = view.getBigUint64(0, true);
  if (version < 1n || version > 3n) {
    throw new LanceError('UNSUPPORTED_VERSION', 'FTS token dictionary uses an unsupported finite state map version');
  }
  const end = fst.byteLength - (version >= 3n ? 20 : 16);
  const root = view.getBigUint64(end + 8, true);
  if (root > BigInt(Number.MAX_SAFE_INTEGER)) return corrupt();
  let address = Number(root);
  let output = 0;
  const uint = (offset: number, size: number): number => {
    if (size < 0 || size > 8 || offset < 0 || offset + size > end) return corrupt();
    let value = 0n;
    for (let index = size - 1; index >= 0; index -= 1) value = (value << 8n) | BigInt(fst[offset + index]!);
    if (value > BigInt(Number.MAX_SAFE_INTEGER)) return corrupt();
    return Number(value);
  };
  const state = (): number => {
    if (address < 16 || address >= end) return corrupt();
    return fst[address]!;
  };
  const input = (value: number): number => {
    const common = value & 63;
    if (common !== 0) return COMMON_INPUTS.charCodeAt(common - 1);
    if (address <= 16) return corrupt();
    return fst[address - 1]!;
  };
  const addOutput = (value: number): void => {
    output += value;
    if (!Number.isSafeInteger(output) || output > 0xffff_ffff) corrupt();
  };
  for (const byte of ENCODER.encode(token)) {
    if (address === 0) return undefined;
    const value = state();
    const kind = value >>> 6;
    if (kind >= 2) {
      if (input(value) !== byte) return undefined;
      const inputLength = (value & 63) === 0 ? 1 : 0;
      if (kind === 3) {
        address -= inputLength + 1;
      } else {
        const sizes = uint(address - inputLength - 1, 1);
        const transitionSize = sizes >>> 4;
        const outputSize = sizes & 15;
        const start = address - inputLength - 1 - transitionSize - outputSize;
        const delta = uint(start + outputSize, transitionSize);
        addOutput(uint(start, outputSize));
        address = delta === 0 ? 0 : start - delta;
      }
      continue;
    }
    const countInState = value & 63;
    const count = countInState || (uint(address - 1, 1) === 1 ? 256 : uint(address - 1, 1));
    const sizesAt = address - (countInState === 0 ? 2 : 1);
    const sizes = uint(sizesAt, 1);
    const transitionSize = sizes >>> 4;
    const outputSize = sizes & 15;
    if (transitionSize > 8 || outputSize > 8) return corrupt();
    const indexSize = version >= 2n && count > 32 ? 256 : 0;
    const inputsAt = sizesAt - indexSize - count;
    const transitionsAt = inputsAt - count * transitionSize;
    const final = (value & 64) !== 0;
    const start = transitionsAt - (count + (final ? 1 : 0)) * outputSize;
    let index = 0;
    while (index < count && uint(inputsAt + count - 1 - index, 1) !== byte) index += 1;
    if (index === count) return undefined;
    const delta = uint(transitionsAt + (count - 1 - index) * transitionSize, transitionSize);
    addOutput(uint(transitionsAt - (index + 1) * outputSize, outputSize));
    address = delta === 0 ? 0 : start - delta;
  }
  if (address === 0) return output;
  const value = state();
  if (value >>> 6 !== 1) return undefined;
  const countInState = value & 63;
  const count = countInState || (uint(address - 1, 1) === 1 ? 256 : uint(address - 1, 1));
  const sizesAt = address - (countInState === 0 ? 2 : 1);
  const sizes = uint(sizesAt, 1);
  const transitionSize = sizes >>> 4;
  const outputSize = sizes & 15;
  const indexSize = version >= 2n && count > 32 ? 256 : 0;
  const finalOutputAt = sizesAt - indexSize - count * (1 + transitionSize + outputSize) - outputSize;
  addOutput(uint(finalOutputAt, outputSize));
  return output;
}
