// Private, length-delimited protobuf extension on Page and ColumnMetadata.
// Readers without this extension skip the field. Legacy files have none.
export const bufferChecksumsField = 51001;

const table = Uint32Array.from({ length: 256 }, (_, byte) => {
  let crc = byte;
  for (let bit = 0; bit < 8; bit++) crc = (crc >>> 1) ^ ((crc & 1) ? 0xedb88320 : 0);
  return crc;
});

/** IEEE CRC-32 of the stored bytes, before decoding or decompressing. */
export function bufferChecksum(bytes: Uint8Array): number {
  let crc = 0xffff_ffff;
  for (let i = 0; i < bytes.length; i++) crc = table[(crc ^ bytes[i]!) & 255]! ^ (crc >>> 8);
  return ~crc >>> 0;
}

export function bufferChecksums(buffers: readonly Uint8Array[]): Uint8Array {
  const bytes = new Uint8Array(buffers.length * 4);
  const view = new DataView(bytes.buffer);
  buffers.forEach((buffer, i) => view.setUint32(i * 4, bufferChecksum(buffer), true));
  return bytes;
}
