import { readExact } from './random-access-file.js';
import type { LanceWritableStorage } from './storage.js';

export async function lanceFileMatches(
  storage: LanceWritableStorage,
  path: string,
  contents: Uint8Array,
): Promise<boolean> {
  const file = await storage.open(path);
  try {
    if (file.size !== BigInt(contents.byteLength)) return false;
    const existing = await readExact(file, 0n, contents.byteLength);
    return existing.every((value, index) => value === contents[index]);
  } finally {
    await file.close?.();
  }
}

/** Confirms an immutable write when a conditional retry reports that the file exists. */
export async function writeVerifiedLanceFile(
  storage: LanceWritableStorage,
  path: string,
  contents: Uint8Array,
): Promise<boolean> {
  try {
    if (await storage.writeIfAbsent(path, contents)) return true;
  } catch (error) {
    try {
      if (await lanceFileMatches(storage, path, contents)) return true;
    } catch {
      // Keep the original write error when its outcome cannot be verified.
    }
    throw error;
  }
  try {
    return await lanceFileMatches(storage, path, contents);
  } catch {
    return false;
  }
}
