import { LanceError } from '../../errors.js';

export function parseFsstSymbolTable(bytes: Uint8Array): {
  readonly decoderSwitchOn: boolean;
  readonly symbols: readonly Uint8Array[];
} {
  if (bytes.byteLength !== 2312) {
    throw new LanceError('CORRUPT_FILE', 'FSST symbol table has an invalid length');
  }
  const info = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength).getBigUint64(0, true);
  if ((info >> 32n) !== 0x4653_5354n) {
    throw new LanceError('CORRUPT_FILE', 'FSST symbol table has an invalid magic value');
  }
  const decoderSwitchOn = (info & (1n << 24n)) !== 0n;
  const symbolCount = Number(info & 0xffn);
  const lengthsStart = 8 + symbolCount * 8;
  const symbols: Uint8Array[] = [];
  for (let index = 0; index < symbolCount; index += 1) {
    const length = bytes[lengthsStart + index]!;
    if (length < 1 || length > 8) {
      throw new LanceError('CORRUPT_FILE', `FSST symbol ${index} has an invalid length`);
    }
    const start = 8 + index * 8;
    symbols.push(bytes.subarray(start, start + length).slice());
  }
  if (decoderSwitchOn && symbolCount === 0) {
    throw new LanceError('CORRUPT_FILE', 'FSST symbol table has no symbols');
  }
  return { decoderSwitchOn, symbols };
}

export function decodeFsstValue(
  compressed: Uint8Array,
  table: { readonly decoderSwitchOn: boolean; readonly symbols: readonly Uint8Array[] },
): Uint8Array {
  if (!table.decoderSwitchOn) return compressed.slice();
  const pieces: Uint8Array[] = [];
  let outputLength = 0;
  for (let index = 0; index < compressed.byteLength;) {
    const code = compressed[index]!;
    let piece: Uint8Array;
    if (code === 255) {
      if (index + 1 >= compressed.byteLength) {
        throw new LanceError('CORRUPT_FILE', 'FSST escape has no literal byte');
      }
      piece = compressed.subarray(index + 1, index + 2);
      index += 2;
    } else {
      piece = table.symbols[code]!;
      if (piece === undefined) {
        throw new LanceError('CORRUPT_FILE', `FSST value uses undefined symbol ${code}`);
      }
      index += 1;
    }
    if (outputLength > Number.MAX_SAFE_INTEGER - piece.byteLength) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'FSST output is too large for this runtime');
    }
    pieces.push(piece);
    outputLength += piece.byteLength;
  }
  const output = new Uint8Array(outputLength);
  let offset = 0;
  for (const piece of pieces) {
    output.set(piece, offset);
    offset += piece.byteLength;
  }
  return output;
}
