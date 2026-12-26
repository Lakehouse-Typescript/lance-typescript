import { bufferChecksumsField } from './buffer-checksum.js';
import { appendValues } from '../append-values.js';
import { LanceError } from '../errors.js';
import {
  asBytes,
  asInteger,
  asString,
  readPackedVarints,
  readProtoFields,
  type ProtoField,
} from '../protobuf/wire.js';

export interface LanceByteRange {
  readonly crc32?: number;
  readonly offset: bigint;
  readonly length: bigint;
}

export type LanceEncodingLocation =
  | { readonly kind: 'none' }
  | { readonly kind: 'direct'; readonly value: Uint8Array }
  | { readonly kind: 'deferred'; readonly location: bigint; readonly length: bigint };

export type LancePageLayoutKind =
  | 'legacy-array'
  | 'mini-block'
  | 'constant'
  | 'full-zip'
  | 'planar'
  | 'blob'
  | 'unknown';

export interface LancePageEncoding {
  readonly location: LanceEncodingLocation;
  readonly typeUrl?: string;
  readonly layout: LancePageLayoutKind;
  readonly layoutPayload?: Uint8Array;
}

export interface LancePageMetadata {
  readonly buffers: readonly LanceByteRange[];
  readonly numRows: bigint;
  readonly priority: bigint;
  readonly encoding: LancePageEncoding;
}

export interface LanceColumnMetadata {
  readonly buffers: readonly LanceByteRange[];
  readonly encoding: LanceEncodingLocation;
  readonly pages: readonly LancePageMetadata[];
}

function readRepeatedUint64(fields: readonly ProtoField[], number: number): bigint[] {
  const values: bigint[] = [];
  for (const field of fields) {
    if (field.number !== number) {
      continue;
    }
    if (field.wireType === 0) {
      values.push(asInteger(field, 'repeated uint64'));
    } else if (field.wireType === 2) {
      appendValues(values, readPackedVarints(asBytes(field, 'packed uint64 values')));
    } else {
      throw new LanceError('CORRUPT_FILE', 'Repeated uint64 field has an invalid wire type');
    }
  }
  return values;
}

function readRanges(
  fields: readonly ProtoField[],
  offsetsField: number,
  sizesField: number,
): LanceByteRange[] {
  const offsets = readRepeatedUint64(fields, offsetsField);
  const sizes = readRepeatedUint64(fields, sizesField);
  if (offsets.length !== sizes.length) {
    throw new LanceError('CORRUPT_FILE', 'Buffer offset and size counts differ');
  }
  const extensions = fields.filter((field) => field.number === bufferChecksumsField);
  const bytes = extensions.length ? asBytes(extensions[0]!, 'buffer checksums') : undefined;
  if (bytes === undefined) return offsets.map((offset, index) => ({ offset, length: sizes[index]! }));
  if (extensions.length !== 1 || bytes.length !== offsets.length * 4) {
    throw new LanceError('CORRUPT_FILE', 'Invalid buffer checksum count');
  }
  const checksums = new DataView(bytes.buffer, bytes.byteOffset, bytes.length);
  return offsets.map((offset, index) => ({
    offset, length: sizes[index]!, crc32: checksums.getUint32(index * 4, true),
  }));
}

function parseEncoding(bytes: Uint8Array): LanceEncodingLocation {
  let location: LanceEncodingLocation = { kind: 'none' };
  for (const field of readProtoFields(bytes)) {
    if (field.number === 1) {
      const deferredFields = readProtoFields(asBytes(field, 'deferred encoding'));
      let bufferLocation = 0n;
      let bufferLength = 0n;
      for (const deferredField of deferredFields) {
        if (deferredField.number === 1) {
          bufferLocation = asInteger(deferredField, 'deferred buffer location');
        } else if (deferredField.number === 2) {
          bufferLength = asInteger(deferredField, 'deferred buffer length');
        }
      }
      location = { kind: 'deferred', location: bufferLocation, length: bufferLength };
    } else if (field.number === 2) {
      let value: Uint8Array<ArrayBufferLike> = new Uint8Array(0);
      for (const directField of readProtoFields(asBytes(field, 'direct encoding'))) {
        if (directField.number === 1) {
          value = asBytes(directField, 'direct encoding value');
        }
      }
      location = { kind: 'direct', value };
    } else if (field.number === 3) {
      location = { kind: 'none' };
    }
  }
  return location;
}

function pageLayout(encoding: LanceEncodingLocation): LancePageEncoding {
  if (encoding.kind !== 'direct') {
    return { location: encoding, layout: 'unknown' };
  }
  let typeUrl: string | undefined;
  let value: Uint8Array | undefined;
  try {
    for (const field of readProtoFields(encoding.value)) {
      if (field.number === 1) {
        typeUrl = asString(field, 'encoding type URL');
      } else if (field.number === 2) {
        value = asBytes(field, 'encoding payload');
      }
    }
  } catch (error) {
    if (!(error instanceof LanceError) || error.lanceCode !== 'CORRUPT_FILE') {
      throw error;
    }
  }
  if (typeUrl === undefined || value === undefined) {
    return { location: encoding, layout: 'unknown' };
  }
  if (typeUrl.endsWith('/lance.encodings.ArrayEncoding')) {
    return { location: encoding, typeUrl, layout: 'legacy-array', layoutPayload: value };
  }
  if (typeUrl.endsWith('/lance.encodings23.PlanarLayout')) {
    return { location: encoding, typeUrl, layout: 'planar', layoutPayload: value };
  }
  if (!typeUrl.endsWith('/lance.encodings21.PageLayout')) {
    return { location: encoding, typeUrl, layout: 'unknown' };
  }
  let layout: LancePageLayoutKind = 'unknown';
  try {
    for (const field of readProtoFields(value)) {
      if (field.number === 1) layout = 'mini-block';
      else if (field.number === 2) layout = 'constant';
      else if (field.number === 3) layout = 'full-zip';
      else if (field.number === 4) layout = 'blob';
    }
  } catch (error) {
    if (!(error instanceof LanceError) || error.lanceCode !== 'CORRUPT_FILE') {
      throw error;
    }
  }
  return { location: encoding, typeUrl, layout, layoutPayload: value };
}

function parsePage(bytes: Uint8Array): LancePageMetadata {
  const fields = readProtoFields(bytes);
  let numRows = 0n;
  let priority = 0n;
  let encoding: LancePageEncoding = {
    location: { kind: 'none' },
    layout: 'unknown',
  };
  for (const field of fields) {
    if (field.number === 3) {
      numRows = asInteger(field, 'page length');
    } else if (field.number === 4) {
      encoding = pageLayout(parseEncoding(asBytes(field, 'page encoding')));
    } else if (field.number === 5) {
      priority = asInteger(field, 'page priority');
    }
  }
  return { buffers: readRanges(fields, 1, 2), numRows, priority, encoding };
}

export function parseLanceColumnMetadata(bytes: Uint8Array): LanceColumnMetadata {
  const fields = readProtoFields(bytes);
  let encoding: LanceEncodingLocation = { kind: 'none' };
  const pages: LancePageMetadata[] = [];
  for (const field of fields) {
    if (field.number === 1) {
      encoding = parseEncoding(asBytes(field, 'column encoding'));
    } else if (field.number === 2) {
      pages.push(parsePage(asBytes(field, 'page metadata')));
    }
  }
  return { buffers: readRanges(fields, 3, 4), encoding, pages };
}
