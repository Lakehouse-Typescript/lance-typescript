import {
  getLanceManifestFragmentOverlays,
  getLanceManifestOverlayCoverage,
  type LanceManifestFragment,
} from './manifest.js';

export function collectLanceOverlayTouchedOffsets(
  fragment: LanceManifestFragment,
  fieldIds: Iterable<number>,
  signal?: AbortSignal,
): ReadonlySet<bigint> {
  const selectedFields = new Set(fieldIds);
  const offsets = new Set<bigint>();
  if (selectedFields.size === 0 || fragment.overlays.length === 0) return offsets;

  for (const overlay of getLanceManifestFragmentOverlays(fragment)) {
    signal?.throwIfAborted();
    for (let fieldIndex = 0; fieldIndex < overlay.dataFile.fieldIds.length; fieldIndex += 1) {
      if (!selectedFields.has(overlay.dataFile.fieldIds[fieldIndex]!)) continue;
      const coverage = getLanceManifestOverlayCoverage(overlay, fieldIndex);
      for (const offset of coverage.values()) {
        signal?.throwIfAborted();
        offsets.add(offset);
      }
    }
  }
  return offsets;
}
