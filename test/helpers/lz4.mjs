export function decodeLz4Block(input, expected, limit = expected) {
  if (!Number.isSafeInteger(expected) || expected < 0 || expected > limit) throw new RangeError('Invalid LZ4 output size');
  const output = new Uint8Array(expected);
  let source = 0;
  let target = 0;
  const extendedLength = (initial) => {
    let length = initial;
    if (initial === 15) {
      let byte;
      do {
        if (source >= input.length) throw new Error('Truncated LZ4 length');
        byte = input[source++];
        length += byte;
      } while (byte === 255);
    }
    return length;
  };
  while (source < input.length) {
    const token = input[source++];
    const literals = extendedLength(token >>> 4);
    if (source + literals > input.length || target + literals > expected) throw new Error('Invalid LZ4 literals');
    output.set(input.subarray(source, source + literals), target);
    source += literals;
    target += literals;
    if (source === input.length) break;
    if (source + 2 > input.length) throw new Error('Truncated LZ4 offset');
    const distance = input[source] | (input[source + 1] << 8);
    source += 2;
    const match = extendedLength(token & 15) + 4;
    if (distance === 0 || distance > target || target + match > expected) throw new Error('Invalid LZ4 match');
    for (let index = 0; index < match; index += 1) output[target + index] = output[target + index - distance];
    target += match;
  }
  if (target !== expected) throw new Error('LZ4 output length does not match');
  return output;
}
