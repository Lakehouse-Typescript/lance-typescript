import { LanceError } from './errors.js';

export function uuidV4(): { readonly text: string; readonly bytes: Uint8Array } {
  const provider = globalThis.crypto;
  if (provider?.getRandomValues === undefined) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'A cryptographic random source is required to create a Lance dataset');
  }
  const bytes = provider.getRandomValues(new Uint8Array(16));
  bytes[6] = (bytes[6]! & 0x0f) | 0x40;
  bytes[8] = (bytes[8]! & 0x3f) | 0x80;
  const hex = Array.from(bytes, (value) => value.toString(16).padStart(2, '0')).join('');
  return {
    text: `${hex.slice(0, 8)}-${hex.slice(8, 12)}-${hex.slice(12, 16)}-${hex.slice(16, 20)}-${hex.slice(20)}`,
    bytes,
  };
}
