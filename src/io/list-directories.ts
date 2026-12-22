/** Extracts immediate directory paths from relative object keys or prefixes. */
export function immediateDirectoryPaths(paths: Iterable<string>, prefix: string): readonly string[] {
  const directories = new Set<string>();
  const base = prefix === '' ? '' : prefix + '/';
  for (const path of paths) {
    if (!path.startsWith(base)) continue;
    const rest = path.slice(base.length);
    const separator = rest.indexOf('/');
    if (separator > 0) directories.add(base + rest.slice(0, separator));
  }
  return [...directories].sort();
}
