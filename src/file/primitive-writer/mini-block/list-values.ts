import { LanceError } from '../../../errors.js';
import type { FsstEncoder } from '../../fsst.js';
import { concatBytes, encodeProtoBytes, encodeProtoUint } from '../../../protobuf/writer.js';
import type { LanceFileVersion } from '../../footer.js';
import {
  isVariableWidthType, primitiveBitWidth, variableOffsetBits, type LancePrimitiveValue,
} from '../../primitive-reader.js';
import { PAGE_LAYOUT_TYPE, alignEight, fsstCompressiveEncoding } from '../page-layout.js';
import { isNullType } from '../fields.js';
import { encodeScalar, encodeVariableScalar } from '../scalar.js';
import { makeConstantPage } from '../constant-page.js';

export function listStructDefinitionLevel(
  childLayer: 1 | 3,
  structLayers: readonly (1 | 3)[],
  validityLayers: readonly (readonly (boolean | undefined)[])[] | undefined,
  index: number,
  leafValid: boolean | undefined,
): number {
  if (leafValid === false) return Number(childLayer === 3);
  let definition = Number(childLayer === 3);
  for (let layer = 0; layer < structLayers.length; layer += 1) {
    if (structLayers[layer] === 3) definition += 1;
    if (validityLayers?.[layer + 1]?.[index] === false) return definition;
  }
  return 0;
}

export interface ListMiniBlockEvent {
  readonly repetition: number;
  readonly definition: number;
}

export function makeNullRepeatedPage(
  layers: readonly number[],
  events: readonly ListMiniBlockEvent[],
  numRows: bigint,
  version: LanceFileVersion,
): ReturnType<typeof makeConstantPage> {
  const repetitions = new Uint8Array(events.length * 2);
  const definitions = new Uint8Array(events.length * 2);
  const repetitionView = new DataView(repetitions.buffer);
  const definitionView = new DataView(definitions.buffer);
  for (let index = 0; index < events.length; index += 1) {
    const event = events[index]!;
    if (event.repetition > 0xffff || event.definition > 0xffff) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Null List levels exceed the stable format limit');
    }
    repetitionView.setUint16(index * 2, event.repetition, true);
    definitionView.setUint16(index * 2, event.definition, true);
  }
  const levelEncoding = encodeProtoBytes(1, encodeProtoUint(1, 16n));
  const constant = concatBytes([
    ...layers.map((layer) => encodeProtoUint(5, BigInt(layer))),
    ...(version.minor >= 2 ? [
      encodeProtoBytes(7, levelEncoding), encodeProtoBytes(8, levelEncoding),
      encodeProtoUint(9, BigInt(events.length)), encodeProtoUint(10, BigInt(events.length)),
    ] : []),
  ]);
  return { numRows, priority: 0n, typeUrl: PAGE_LAYOUT_TYPE,
    encoding: encodeProtoBytes(2, constant), buffers: [repetitions, definitions] };
}

export function encodeListValueBuffer(
  values: readonly (LancePrimitiveValue | null)[],
  logicalType: string,
  fsst?: FsstEncoder,
): { readonly bytes: Uint8Array; readonly encoding: Uint8Array } {
  if (isNullType(logicalType)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'List children with the null logical type are not supported');
  }
  if (isVariableWidthType(logicalType)) {
    const offsetBits = variableOffsetBits(logicalType);
    const offsetWidth = offsetBits / 8;
    const tableLength = (values.length + 1) * offsetWidth;
    let payloadLength = 0;
    const encoded = values.map((value) => value === null ? null : encodeVariableScalar(value, logicalType));
    const storedValues = fsst === undefined
      ? encoded
      : encoded.map((value) => value === null ? null : fsst.encode(value));
    for (const value of storedValues) {
      if (value !== null) payloadLength += value.byteLength;
      if (!Number.isSafeInteger(payloadLength)) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Variable-width list values are too large');
      }
    }
    const valueLength = alignEight(tableLength + payloadLength);
    const bytes = new Uint8Array(valueLength);
    const view = new DataView(bytes.buffer);
    let offset = tableLength;
    const writeOffset = (index: number): void => {
      if (offsetBits === 32) {
        if (offset > 0x7fff_ffff) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'List values exceed the 32-bit offset range');
        }
        view.setInt32(index * offsetWidth, offset, true);
      } else {
        view.setBigInt64(index * offsetWidth, BigInt(offset), true);
      }
    };
    writeOffset(0);
    for (let index = 0; index < encoded.length; index += 1) {
      const value = storedValues[index];
      if (value !== null) {
        bytes.set(value!, offset);
        offset += value!.byteLength;
      }
      writeOffset(index + 1);
    }
    const flat = encodeProtoUint(1, BigInt(offsetBits));
    const variable = encodeProtoBytes(1, encodeProtoBytes(1, flat));
    const encoding = fsst === undefined
      ? encodeProtoBytes(2, variable)
      : fsstCompressiveEncoding(fsst, encodeProtoBytes(2, variable));
    return { bytes, encoding };
  }

  const bitWidth = primitiveBitWidth(logicalType);
  const byteLength = bitWidth === 1 ? Math.ceil(values.length / 8) : values.length * (bitWidth / 8);
  const bytes = new Uint8Array(byteLength);
  if (bitWidth === 1) {
    for (let index = 0; index < values.length; index += 1) {
      const value = values[index]!;
      if (value !== null && encodeScalar(value, logicalType)[0] === 1) {
        bytes[Math.floor(index / 8)]! |= 1 << (index % 8);
      }
    }
  } else {
    const width = bitWidth / 8;
    for (let index = 0; index < values.length; index += 1) {
      const value = values[index]!;
      if (value !== null) bytes.set(encodeScalar(value, logicalType), index * width);
    }
  }
  const flat = encodeProtoUint(1, BigInt(bitWidth));
  return { bytes, encoding: encodeProtoBytes(1, flat) };
}
