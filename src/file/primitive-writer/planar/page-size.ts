import {
  concatBytes, encodePackedUint64, encodeProtoBytes, encodeProtoString, encodeProtoUint,
} from '../../../protobuf/writer.js';
import { makeConstantPage } from '../constant-page.js';

function alignSixtyFour(value: bigint): bigint {
  return ((value + 63n) / 64n) * 64n;
}

export function serializedPlanarPageSize(page: ReturnType<typeof makeConstantPage>): bigint {
  const offsets: bigint[] = [];
  const sizes: bigint[] = [];
  let dataEnd = 0n;
  for (const buffer of page.buffers) {
    dataEnd = alignSixtyFour(dataEnd);
    offsets.push(dataEnd);
    sizes.push(BigInt(buffer.byteLength));
    dataEnd += BigInt(buffer.byteLength);
  }
  const any = concatBytes([
    encodeProtoString(1, page.typeUrl),
    encodeProtoBytes(2, page.encoding),
  ]);
  const direct = encodeProtoBytes(1, any);
  const location = encodeProtoBytes(2, direct);
  const metadata = concatBytes([
    encodePackedUint64(1, offsets),
    encodePackedUint64(2, sizes),
    page.numRows === 0n ? new Uint8Array(0) : encodeProtoUint(3, page.numRows),
    encodeProtoBytes(4, location),
  ]);
  return alignSixtyFour(dataEnd) + BigInt(metadata.byteLength);
}

export function choosePlanarPage(
  existing: ReturnType<typeof makeConstantPage>,
  chunked: ReturnType<typeof makeConstantPage> | undefined,
): ReturnType<typeof makeConstantPage> {
  if (chunked !== undefined && serializedPlanarPageSize(chunked) < serializedPlanarPageSize(existing)) {
    return chunked;
  }
  return existing;
}
