import { LanceError } from '../errors.js';
import {
  concatBytes,
  encodeProtoBytes,
  encodeProtoUint,
} from '../protobuf/writer.js';
import { asBytes, asInteger, readProtoFields } from '../protobuf/wire.js';

const MAX_U64 = 0xffff_ffff_ffff_ffffn;

export interface LanceRowIdSequence {
  readonly length: bigint;
  readonly maxValue?: bigint;
  valueAt(index: bigint | number): bigint;
}

export interface LanceRowDatasetVersionSequence {
  readonly length: bigint;
  valueAt(index: bigint | number): bigint;
}

interface ParsedU64Segment {
  readonly length: bigint;
  readonly maxValue: bigint;
  valueAt(index: bigint): bigint;
  contiguousRange(): { readonly start: bigint; readonly end: bigint } | undefined;
}

function corrupt(message: string): never {
  throw new LanceError('CORRUPT_FILE', message);
}

function requireU64(value: bigint, name: string): bigint {
  if (typeof value !== 'bigint' || value < 0n || value > MAX_U64) corrupt(`Lance ${name} is outside uint64`);
  return value;
}

function assertWritableU64(value: bigint, name: string): void {
  if (typeof value !== 'bigint' || value < 0n || value > MAX_U64) {
    throw new LanceError('INVALID_ARGUMENT', `Lance ${name} is outside uint64`);
  }
}

function sequenceIndex(index: bigint | number, length: bigint): bigint {
  let value: bigint;
  if (typeof index === 'number') {
    if (!Number.isSafeInteger(index) || index < 0) {
      throw new LanceError('INVALID_ARGUMENT', 'Lance row-lineage sequence index must be a non-negative safe integer');
    }
    value = BigInt(index);
  } else if (typeof index === 'bigint' && index >= 0n) {
    value = index;
  } else {
    throw new LanceError('INVALID_ARGUMENT', 'Lance row-lineage sequence index must be a non-negative integer');
  }
  if (value >= length) throw new LanceError('INVALID_ARGUMENT', 'Lance row-lineage sequence index is out of range');
  return value;
}

function parseEncodedU64Array(bytes: Uint8Array): readonly bigint[] {
  const fields = readProtoFields(bytes);
  const encodings = fields.filter((field) => field.number === 1 || field.number === 2 || field.number === 3);
  if (encodings.length !== 1) corrupt('Lance encoded uint64 array must select one encoding');
  const encoding = encodings[0]!;
  const nested = readProtoFields(asBytes(encoding, 'encoded uint64 array'));
  if (encoding.number === 3) {
    const valuesFields = nested.filter((field) => field.number === 2);
    if (valuesFields.length > 1) corrupt('Lance uint64 array has multiple values buffers');
    const valuesBytes = valuesFields.length === 0
      ? new Uint8Array(0)
      : asBytes(valuesFields[0]!, 'uint64 values');
    if (valuesBytes.byteLength % 8 !== 0) corrupt('Lance uint64 array has a partial value');
    const values = new Array<bigint>(valuesBytes.byteLength / 8);
    const view = new DataView(valuesBytes.buffer, valuesBytes.byteOffset, valuesBytes.byteLength);
    for (let index = 0; index < values.length; index += 1) {
      values[index] = view.getBigUint64(index * 8, true);
    }
    return values;
  }

  const baseFields = nested.filter((field) => field.number === 1);
  const offsetFields = nested.filter((field) => field.number === 2);
  if (baseFields.length > 1 || offsetFields.length > 1) {
    corrupt('Lance packed uint64 array has repeated base or offsets fields');
  }
  const base = baseFields.length === 0
    ? 0n
    : requireU64(asInteger(baseFields[0]!, 'uint64 array base'), 'array base');
  const offsets = offsetFields.length === 0
    ? new Uint8Array(0)
    : asBytes(offsetFields[0]!, 'uint64 array offsets');
  const width = encoding.number === 1 ? 2 : 4;
  if (offsets.byteLength % width !== 0) corrupt('Lance packed uint64 array has a partial offset');
  const count = offsets.byteLength / width;
  const values = new Array<bigint>(count);
  const view = new DataView(offsets.buffer, offsets.byteOffset, offsets.byteLength);
  for (let index = 0; index < count; index += 1) {
    const delta = BigInt(width === 2 ? view.getUint16(index * width, true) : view.getUint32(index * width, true));
    values[index] = requireU64(base + delta, 'decoded array value');
  }
  return values;
}

function parseU64Segment(bytes: Uint8Array): ParsedU64Segment {
  const fields = readProtoFields(bytes);
  const encodings = fields.filter((field) => field.number >= 1 && field.number <= 5);
  if (encodings.length !== 1) corrupt('Lance uint64 segment must select one encoding');
  const encoding = encodings[0]!;
  const nested = readProtoFields(asBytes(encoding, 'uint64 segment'));
  if (encoding.number === 1 || encoding.number === 2 || encoding.number === 3) {
    const startField = nested.find((field) => field.number === 1);
    const endField = nested.find((field) => field.number === 2);
    if (startField === undefined || endField === undefined) corrupt('Lance uint64 range is missing a bound');
    const start = requireU64(asInteger(startField, 'uint64 range start'), 'range start');
    const end = requireU64(asInteger(endField, 'uint64 range end'), 'range end');
    if (end < start) corrupt('Lance uint64 range ends before it starts');
    if (end === start) corrupt('Lance uint64 segment cannot be empty');
    const rangeLength = end - start;
    if (encoding.number === 1) {
      return {
        length: rangeLength,
        maxValue: end - 1n,
        valueAt(index) {
          return start + index;
        },
        contiguousRange: () => ({ start, end }),
      };
    }
    if (encoding.number === 2) {
      const holesFields = nested.filter((field) => field.number === 3);
      if (holesFields.length !== 1) corrupt('Lance range-with-holes is missing its holes array');
      const holes = parseEncodedU64Array(asBytes(holesFields[0]!, 'range holes'));
      let previous = -1n;
      for (const hole of holes) {
        if (hole < start || hole >= end || hole <= previous) {
          corrupt('Lance range-with-holes has unordered or out-of-range holes');
        }
        previous = hole;
      }
      const findHoleCount = (value: bigint): number => {
        let low = 0;
        let high = holes.length;
        while (low < high) {
          const middle = (low + high) >>> 1;
          if (holes[middle]! < value) low = middle + 1;
          else high = middle;
        }
        return low;
      };
      const length = rangeLength - BigInt(holes.length);
      if (length === 0n) corrupt('Lance range-with-holes segment cannot be empty');
      let maxValue = end - 1n;
      for (let index = holes.length - 1; index >= 0 && holes[index] === maxValue; index -= 1) {
        maxValue -= 1n;
      }
      return {
        length,
        maxValue,
        valueAt(index) {
          let low = start + index;
          let high = end - 1n;
          while (low < high) {
            const middle = (low + high) >> 1n;
            const presentBeforeOrAt = middle - start + 1n - BigInt(findHoleCount(middle + 1n));
            if (presentBeforeOrAt <= index) low = middle + 1n;
            else high = middle;
          }
          return low;
        },
        contiguousRange: () => holes.length === 0 ? { start, end } : undefined,
      };
    }

    const bitmapFields = nested.filter((field) => field.number === 3);
    if (bitmapFields.length !== 1) corrupt('Lance range-with-bitmap is missing its bitmap');
    const bitmap = asBytes(bitmapFields[0]!, 'range bitmap');
    const expectedBytes = (rangeLength + 7n) / 8n;
    if (expectedBytes !== BigInt(bitmap.byteLength)) corrupt('Lance range bitmap size does not match its bounds');
    const prefixCounts = new Array<number>(bitmap.byteLength + 1);
    prefixCounts[0] = 0;
    for (let index = 0; index < bitmap.byteLength; index += 1) {
      const byte = bitmap[index]!;
      let bits = byte;
      let count = 0;
      while (bits !== 0) {
        bits &= bits - 1;
        count += 1;
      }
      prefixCounts[index + 1] = prefixCounts[index]! + count;
    }
    const length = BigInt(prefixCounts[bitmap.byteLength]!);
    if (length === 0n) corrupt('Lance range bitmap segment cannot be empty');
    if (rangeLength % 8n !== 0n && bitmap.byteLength > 0) {
      const usedBits = Number(rangeLength % 8n);
      if ((bitmap[bitmap.byteLength - 1]! >>> usedBits) !== 0) {
        corrupt('Lance range bitmap sets positions beyond its range');
      }
    }
    let maxBitIndex = bitmap.length * 8 - 1;
    while (maxBitIndex >= 0 &&
        (bitmap[Math.floor(maxBitIndex / 8)]! & (1 << (maxBitIndex % 8))) === 0) {
      maxBitIndex -= 1;
    }
    return {
      length,
      maxValue: start + BigInt(maxBitIndex),
      valueAt(index) {
        let low = 0;
        let high = bitmap.byteLength;
        const target = Number(index + 1n);
        while (low < high) {
          const middle = (low + high) >>> 1;
          if (prefixCounts[middle + 1]! < target) low = middle + 1;
          else high = middle;
        }
        let remaining = target - prefixCounts[low]!;
        const byte = bitmap[low]!;
        for (let bit = 0; bit < 8; bit += 1) {
          if ((byte & (1 << bit)) === 0) continue;
          remaining -= 1;
          if (remaining === 0) return start + BigInt(low * 8 + bit);
        }
        corrupt('Lance range bitmap sequence is inconsistent');
      },
      contiguousRange: () => length === rangeLength ? { start, end } : undefined,
    };
  }

  const values = parseEncodedU64Array(asBytes(encoding, 'uint64 array segment'));
  if (values.length === 0) corrupt('Lance uint64 segment cannot be empty');
  if (encoding.number === 4) {
    for (let index = 1; index < values.length; index += 1) {
      if (values[index]! <= values[index - 1]!) corrupt('Lance sorted uint64 array is not strictly increasing');
    }
  }
  let contiguous = true;
  for (let index = 1; index < values.length; index += 1) {
    if (values[index] !== values[0]! + BigInt(index)) {
      contiguous = false;
      break;
    }
  }
  return {
    length: BigInt(values.length),
    maxValue: values.reduce((maximum, value) => value > maximum ? value : maximum, values[0]!),
    valueAt: (index) => values[Number(index)]!,
    contiguousRange: () => contiguous
      ? { start: values[0]!, end: values[0]! + BigInt(values.length) }
      : undefined,
  };
}

function sequenceFromSegments(segments: readonly ParsedU64Segment[]): LanceRowIdSequence {
  const starts: bigint[] = [];
  let length = 0n;
  let maxValue: bigint | undefined;
  for (const segment of segments) {
    starts.push(length);
    length += segment.length;
    if (maxValue === undefined || segment.maxValue > maxValue) maxValue = segment.maxValue;
    if (length > MAX_U64) corrupt('Lance row-lineage sequence exceeds uint64 length');
  }
  return {
    length,
    ...(maxValue === undefined ? {} : { maxValue }),
    valueAt(index) {
      const target = sequenceIndex(index, length);
      for (let segmentIndex = starts.length - 1; segmentIndex >= 0; segmentIndex -= 1) {
        const start = starts[segmentIndex]!;
        if (target < start) continue;
        return segments[segmentIndex]!.valueAt(target - start);
      }
      throw new LanceError('INVALID_ARGUMENT', 'Lance row-lineage sequence index is out of range');
    },
  };
}

export function parseLanceRowIdSequence(bytes: Uint8Array): LanceRowIdSequence {
  const segments = readProtoFields(bytes)
    .filter((field) => field.number === 1)
    .map((field) => parseU64Segment(asBytes(field, 'row ID segment')));
  return sequenceFromSegments(segments);
}

export function parseLanceRowDatasetVersionSequence(
  bytes: Uint8Array,
  expectedRows?: bigint,
): LanceRowDatasetVersionSequence {
  const runs = readProtoFields(bytes).filter((field) => field.number === 1).map((field) => {
    const fields = readProtoFields(asBytes(field, 'row version run'));
    const spanFields = fields.filter((candidate) => candidate.number === 1);
    const versionFields = fields.filter((candidate) => candidate.number === 2);
    if (spanFields.length !== 1 || versionFields.length !== 1) {
      corrupt('Lance row version run must contain one span and version');
    }
    const span = parseU64Segment(asBytes(spanFields[0]!, 'row version span'));
    const range = span.contiguousRange();
    if (range === undefined || range.end - range.start !== span.length) {
      corrupt('Lance row version run span must cover consecutive row positions');
    }
    return {
      start: range.start,
      end: range.end,
      version: requireU64(asInteger(versionFields[0]!, 'row version'), 'row version'),
    };
  });
  let length = 0n;
  for (const run of runs) {
    if (run.end <= run.start || run.start !== length) {
      corrupt('Lance row version runs must be non-empty and cover rows in order');
    }
    length = run.end;
  }
  if (expectedRows !== undefined && length !== expectedRows) {
    corrupt('Lance row version sequence length does not match fragment physical rows');
  }
  return {
    length,
    valueAt(index) {
      const target = sequenceIndex(index, length);
      let low = 0;
      let high = runs.length;
      while (low < high) {
        const middle = (low + high) >>> 1;
        if (runs[middle]!.end <= target) low = middle + 1;
        else high = middle;
      }
      const run = runs[low];
      if (run === undefined || target < run.start) {
        corrupt('Lance row version sequence does not cover a row position');
      }
      return run.version;
    },
  };
}

function protoRange(start: bigint, end: bigint): Uint8Array {
  return concatBytes([encodeProtoUint(1, start), encodeProtoUint(2, end)]);
}

function encodeRowVersionRun(start: bigint, end: bigint, version: bigint): Uint8Array {
  return concatBytes([
    encodeProtoBytes(1, encodeProtoBytes(1, protoRange(start, end))),
    encodeProtoUint(2, version),
  ]);
}

function protoU64Array(values: readonly bigint[]): Uint8Array {
  const base = values.reduce((minimum, value) => value < minimum ? value : minimum, values[0] ?? 0n);
  const maximumDelta = values.reduce((maximum, value) => value - base > maximum ? value - base : maximum, 0n);
  if (maximumDelta <= 0xffffn) {
    const offsets = new Uint8Array(values.length * 2);
    const view = new DataView(offsets.buffer);
    values.forEach((value, index) => view.setUint16(index * 2, Number(value - base), true));
    return encodeProtoBytes(1, concatBytes([
      ...(values.length === 0 ? [] : [encodeProtoUint(1, base)]),
      encodeProtoBytes(2, offsets),
    ]));
  }
  if (maximumDelta <= 0xffff_ffffn) {
    const offsets = new Uint8Array(values.length * 4);
    const view = new DataView(offsets.buffer);
    values.forEach((value, index) => view.setUint32(index * 4, Number(value - base), true));
    return encodeProtoBytes(2, concatBytes([
      ...(values.length === 0 ? [] : [encodeProtoUint(1, base)]),
      encodeProtoBytes(2, offsets),
    ]));
  }
  const encoded = new Uint8Array(values.length * 8);
  const view = new DataView(encoded.buffer);
  values.forEach((value, index) => view.setBigUint64(index * 8, value, true));
  return encodeProtoBytes(3, encodeProtoBytes(2, encoded));
}

function encodeU64Segment(values: readonly bigint[]): Uint8Array {
  if (values.length === 0) throw new LanceError('INVALID_ARGUMENT', 'Lance uint64 segments cannot be empty');
  const first = values[0]!;
  let contiguous = true;
  let sorted = true;
  for (let index = 0; index < values.length; index += 1) {
    assertWritableU64(values[index]!, 'row ID');
    if (index > 0) {
      if (values[index] !== first + BigInt(index)) contiguous = false;
      if (values[index]! <= values[index - 1]!) sorted = false;
    }
  }
  if (contiguous && first + BigInt(values.length) <= MAX_U64) {
    return encodeProtoBytes(1, protoRange(first, first + BigInt(values.length)));
  }
  return encodeProtoBytes(sorted ? 4 : 5, protoU64Array(values));
}

export function writeLanceRowIdSequence(values: readonly bigint[]): Uint8Array {
  if (!Array.isArray(values)) throw new LanceError('INVALID_ARGUMENT', 'Lance row IDs must be an array');
  if (values.length === 0) return new Uint8Array(0);
  return encodeProtoBytes(1, encodeU64Segment(values));
}

export function writeLanceRowIdRangeSequence(start: bigint, rowCount: bigint): Uint8Array {
  assertWritableU64(start, 'row ID start');
  assertWritableU64(rowCount, 'row count');
  if (rowCount === 0n) return new Uint8Array(0);
  const end = start + rowCount;
  if (end > MAX_U64) {
    throw new LanceError('INVALID_ARGUMENT', 'Lance row ID range exceeds uint64');
  }
  return encodeProtoBytes(1, encodeProtoBytes(1, protoRange(start, end)));
}

export function writeLanceRowDatasetVersionSequence(values: readonly bigint[]): Uint8Array {
  if (!Array.isArray(values)) throw new LanceError('INVALID_ARGUMENT', 'Lance row versions must be an array');
  const chunks: Uint8Array[] = [];
  let start = 0;
  while (start < values.length) {
    const version = values[start]!;
    assertWritableU64(version, 'row version');
    let end = start + 1;
    while (end < values.length && values[end] === version) end += 1;
    chunks.push(encodeProtoBytes(1, encodeRowVersionRun(BigInt(start), BigInt(end), version)));
    start = end;
  }
  return concatBytes(chunks);
}

export function writeLanceRowDatasetVersionRunSequence(
  rowCount: bigint,
  version: bigint,
): Uint8Array {
  assertWritableU64(rowCount, 'row count');
  assertWritableU64(version, 'row version');
  if (rowCount === 0n) return new Uint8Array(0);
  return encodeProtoBytes(1, encodeRowVersionRun(0n, rowCount, version));
}
