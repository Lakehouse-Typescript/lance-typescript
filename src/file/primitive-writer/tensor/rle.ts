import { concatBytes, encodeProtoBytes, encodeProtoUint } from '../../../protobuf/writer.js';
import { bytesEqual } from '../fields.js';

function encodePlanarTensorRleFrame(
  values: Uint8Array,
  scalarBits: number,
  runLengthBits: 8 | 16 | 32 = 16,
): Uint8Array | undefined {
  if (![8, 16, 32, 64, 128, 256].includes(scalarBits) ||
      ![8, 16, 32].includes(runLengthBits)) return undefined;
  const valueWidth = scalarBits / 8;
  if (values.byteLength === 0 || values.byteLength % valueWidth !== 0) return undefined;
  const maxRunLength = runLengthBits === 32 ? 0xffff_ffff : (2 ** runLengthBits) - 1;

  const runValues: Uint8Array[] = [];
  const runLengths: number[] = [];
  for (let offset = 0; offset < values.byteLength; offset += valueWidth) {
    const value = values.subarray(offset, offset + valueWidth);
    const lastRun = runValues.length - 1;
    if (lastRun >= 0 && runLengths[lastRun]! < maxRunLength && bytesEqual(runValues[lastRun]!, value)) {
      runLengths[lastRun]! += 1;
    } else {
      runValues.push(value.slice());
      runLengths.push(1);
    }
  }

  const runLengthWidth = runLengthBits / 8;
  const valuesByteLength = runValues.length * valueWidth;
  const runLengthsByteLength = runLengths.length * runLengthWidth;
  const frameByteLength = 8 + valuesByteLength + runLengthsByteLength;
  if (!Number.isSafeInteger(valuesByteLength) || !Number.isSafeInteger(runLengthsByteLength) ||
      !Number.isSafeInteger(frameByteLength) || frameByteLength > 0xffff_ffff) {
    return undefined;
  }
  const valuesBuffer = concatBytes(runValues);
  const runLengthsBuffer = new Uint8Array(runLengthsByteLength);
  const runLengthsView = new DataView(runLengthsBuffer.buffer);
  runLengths.forEach((length, index) => {
    const offset = index * runLengthWidth;
    if (runLengthBits === 8) runLengthsView.setUint8(offset, length);
    else if (runLengthBits === 16) runLengthsView.setUint16(offset, length, true);
    else runLengthsView.setUint32(offset, length, true);
  });
  const frame = new Uint8Array(frameByteLength);
  new DataView(frame.buffer).setBigUint64(0, BigInt(valuesBuffer.byteLength), true);
  frame.set(valuesBuffer, 8);
  frame.set(runLengthsBuffer, 8 + valuesBuffer.byteLength);
  return frame;
}

function planarTensorRleLeafEncoding(
  scalarBits: number,
  runLengthBits: 8 | 16 | 32 = 16,
): Uint8Array {
  const runValues = encodeProtoBytes(1, encodeProtoUint(1, BigInt(scalarBits)));
  const runLengths = encodeProtoBytes(1, encodeProtoUint(1, BigInt(runLengthBits)));
  return encodeProtoBytes(8, concatBytes([
    encodeProtoBytes(1, runValues),
    encodeProtoBytes(2, runLengths),
  ]));
}

export function planarTensorRleCandidates(
  values: readonly Uint8Array[],
  scalarBits: number,
): readonly {
  readonly runLengthBits: 8 | 16 | 32;
  readonly leafEncoding: Uint8Array;
  readonly frames: readonly Uint8Array[];
}[] {
  if (values.length === 0) return [];
  const candidates: Array<{
    readonly runLengthBits: 8 | 16 | 32;
    readonly leafEncoding: Uint8Array;
    readonly frames: readonly Uint8Array[];
  }> = [];
  for (const runLengthBits of [8, 16, 32] as const) {
    const frames: Uint8Array[] = [];
    let valid = true;
    for (const value of values) {
      const frame = encodePlanarTensorRleFrame(value, scalarBits, runLengthBits);
      if (frame === undefined) {
        valid = false;
        break;
      }
      frames.push(frame);
    }
    if (valid) {
      candidates.push({
        runLengthBits,
        leafEncoding: planarTensorRleLeafEncoding(scalarBits, runLengthBits),
        frames,
      });
    }
  }
  return candidates;
}
