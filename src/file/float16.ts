function roundToEven(value: number): number {
  const integer = Math.floor(value);
  const fraction = value - integer;
  return integer + Number(fraction > 0.5 || (fraction === 0.5 && integer % 2 !== 0));
}

export function encodeFloat16(value: number): number {
  if (Number.isNaN(value)) return 0x7e00;
  const sign = value < 0 || Object.is(value, -0) ? 0x8000 : 0;
  const magnitude = Math.abs(value);
  if (magnitude >= 65520) return sign | 0x7c00;
  if (magnitude < 2 ** -14) return sign | roundToEven(magnitude * 2 ** 24);

  let exponent = Math.floor(Math.log2(magnitude));
  if (magnitude < 2 ** exponent) exponent -= 1;
  let significand = roundToEven(magnitude * 2 ** (10 - exponent));
  if (significand === 2048) {
    significand = 1024;
    exponent += 1;
  }
  return sign | ((exponent + 15) << 10) | (significand - 1024);
}

export function decodeFloat16(bits: number): number {
  const sign = (bits & 0x8000) === 0 ? 1 : -1;
  const exponent = (bits >>> 10) & 0x1f;
  const fraction = bits & 0x03ff;
  if (exponent === 0) return sign * fraction * 2 ** -24;
  if (exponent === 0x1f) return fraction === 0 ? sign * Infinity : Number.NaN;
  return sign * 2 ** (exponent - 15) * (1 + fraction / 1024);
}
