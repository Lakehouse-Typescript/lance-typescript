const FSST_MAGIC = 0x4653_5354n;
const FSST_SYMBOL_TABLE_SIZE = 8 + 256 * 8 + 256;
const FSST_MAX_SYMBOLS = 255;
const FSST_MAX_SYMBOL_LENGTH = 8;
const FSST_SAMPLE_BYTES = 1 << 14;

interface FsstSymbol {
  readonly bytes: Uint8Array;
  readonly key: string;
  readonly score: number;
}

interface FsstTrieNode {
  code?: number;
  readonly children: Map<number, FsstTrieNode>;
}

export interface FsstEncoder {
  readonly symbolTable: Uint8Array;
  encode(value: Uint8Array): Uint8Array;
}

function byteSequenceKey(bytes: Uint8Array, start: number, length: number): string {
  let key = '';
  for (let index = 0; index < length; index += 1) {
    key += String.fromCharCode(bytes[start + index]!);
  }
  return key;
}

function sampleValues(values: readonly Uint8Array[]): Uint8Array[] {
  const samples: Uint8Array[] = [];
  let sampleBytes = 0;
  const add = (value: Uint8Array | undefined): void => {
    if (value === undefined || value.byteLength === 0 || sampleBytes >= FSST_SAMPLE_BYTES) return;
    const length = Math.min(value.byteLength, FSST_SAMPLE_BYTES - sampleBytes);
    samples.push(value.subarray(0, length));
    sampleBytes += length;
  };

  const stride = Math.max(1, Math.ceil(values.length / 2048));
  const sampledRows = new Set<number>();
  for (let row = 0; row < values.length && sampleBytes < FSST_SAMPLE_BYTES; row += stride) {
    sampledRows.add(row);
    add(values[row]);
  }
  for (let row = 0; row < values.length && sampleBytes < FSST_SAMPLE_BYTES; row += 1) {
    if (!sampledRows.has(row)) add(values[row]);
  }
  return samples;
}

function trainSymbols(values: readonly Uint8Array[]): FsstSymbol[] {
  const counts = new Map<string, { bytes: Uint8Array; count: number }>();
  for (const value of sampleValues(values)) {
    for (let start = 0; start < value.byteLength; start += 1) {
      const limit = Math.min(FSST_MAX_SYMBOL_LENGTH, value.byteLength - start);
      for (let length = 1; length <= limit; length += 1) {
        const key = byteSequenceKey(value, start, length);
        const current = counts.get(key);
        if (current === undefined) {
          counts.set(key, { bytes: value.subarray(start, start + length), count: 1 });
        } else {
          current.count += 1;
        }
      }
    }
  }

  return [...counts].map(([key, candidate]) => ({
    key,
    bytes: candidate.bytes.slice(),
    score: candidate.count * (candidate.bytes.byteLength === 1
      ? 1
      : candidate.bytes.byteLength * 2 - 1),
  }))
    .sort((left, right) => right.score - left.score ||
      right.bytes.byteLength - left.bytes.byteLength ||
      (left.key < right.key ? -1 : left.key > right.key ? 1 : 0))
    .slice(0, FSST_MAX_SYMBOLS);
}

function findSymbol(root: FsstTrieNode, value: Uint8Array, start: number): {
  readonly code: number;
  readonly length: number;
} | undefined {
  let node = root;
  let match: { readonly code: number; readonly length: number } | undefined;
  const limit = Math.min(FSST_MAX_SYMBOL_LENGTH, value.byteLength - start);
  for (let offset = 0; offset < limit; offset += 1) {
    const child = node.children.get(value[start + offset]!);
    if (child === undefined) break;
    node = child;
    if (node.code !== undefined) match = { code: node.code, length: offset + 1 };
  }
  return match;
}

export function createFsstEncoder(values: readonly Uint8Array[]): FsstEncoder | undefined {
  const symbols = trainSymbols(values);
  if (symbols.length === 0) return undefined;

  const symbolTable = new Uint8Array(FSST_SYMBOL_TABLE_SIZE);
  const info = (FSST_MAGIC << 32n) | (1n << 24n) | BigInt(symbols.length);
  new DataView(symbolTable.buffer).setBigUint64(0, info, true);
  const lengthsStart = 8 + symbols.length * 8;
  const trie: FsstTrieNode = { children: new Map() };
  for (let code = 0; code < symbols.length; code += 1) {
    const symbol = symbols[code]!;
    const tableOffset = 8 + code * 8;
    symbolTable.set(symbol.bytes, tableOffset);
    symbolTable[lengthsStart + code] = symbol.bytes.byteLength;

    let node = trie;
    for (const byte of symbol.bytes) {
      let child = node.children.get(byte);
      if (child === undefined) {
        child = { children: new Map() };
        node.children.set(byte, child);
      }
      node = child;
    }
    node.code = code;
  }

  return {
    symbolTable,
    encode(value: Uint8Array): Uint8Array {
      let outputLength = 0;
      for (let inputOffset = 0; inputOffset < value.byteLength;) {
        const match = findSymbol(trie, value, inputOffset);
        if (match === undefined) {
          outputLength += 2;
          inputOffset += 1;
        } else {
          outputLength += 1;
          inputOffset += match.length;
        }
        if (!Number.isSafeInteger(outputLength) || outputLength > 0xffff_ffff) {
          throw new RangeError('FSST output exceeds the Lance buffer limit');
        }
      }

      const output = new Uint8Array(outputLength);
      let outputOffset = 0;
      for (let inputOffset = 0; inputOffset < value.byteLength;) {
        const match = findSymbol(trie, value, inputOffset);
        if (match === undefined) {
          output[outputOffset++] = 255;
          output[outputOffset++] = value[inputOffset]!;
          inputOffset += 1;
        } else {
          output[outputOffset++] = match.code;
          inputOffset += match.length;
        }
      }
      return output;
    },
  };
}
