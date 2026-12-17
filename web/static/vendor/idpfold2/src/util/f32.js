// Float32 helpers. PyTorch evaluates the model in float32; the CPU reference uses float64 for
// the heavy linear algebra and these helpers wherever upstream rounding has to be mirrored.

export const fround = Math.fround;

/** True on little-endian hosts. Shards are little-endian and are viewed in place. */
export function isLittleEndian() {
  return new Uint8Array(new Uint16Array([1]).buffer)[0] === 1;
}

/** One IEEE 754 binary16 bit pattern to a number. */
export function float16BitsToNumber(bits) {
  const sign = bits & 0x8000 ? -1 : 1;
  const exp = (bits >> 10) & 0x1f;
  const frac = bits & 0x3ff;
  if (exp === 0) return sign * frac * 2 ** -24;
  if (exp === 31) return frac ? NaN : sign * Infinity;
  return sign * (1 + frac / 1024) * 2 ** (exp - 15);
}

/** Decodes binary16 values (as a Uint16Array) into a new Float32Array. Exact. */
export function float16ToFloat32Array(u16) {
  const out = new Float32Array(u16.length);
  for (let i = 0; i < u16.length; i++) out[i] = float16BitsToNumber(u16[i]);
  return out;
}

/** RMS(a - b) / RMS(b), accumulated in float64. */
export function relRms(a, b) {
  if (a.length !== b.length) throw new Error(`relRms: length ${a.length} != ${b.length}`);
  let num = 0;
  let den = 0;
  for (let i = 0; i < a.length; i++) {
    const d = a[i] - b[i];
    num += d * d;
    den += b[i] * b[i];
  }
  return Math.sqrt(num / den);
}

/** Cosine similarity of two flat arrays. */
export function cosine(a, b) {
  if (a.length !== b.length) throw new Error(`cosine: length ${a.length} != ${b.length}`);
  let ab = 0;
  let aa = 0;
  let bb = 0;
  for (let i = 0; i < a.length; i++) {
    ab += a[i] * b[i];
    aa += a[i] * a[i];
    bb += b[i] * b[i];
  }
  return ab / Math.sqrt(aa * bb);
}

/** max |a - b|. */
export function maxAbsDiff(a, b) {
  if (a.length !== b.length) throw new Error(`maxAbsDiff: length ${a.length} != ${b.length}`);
  let m = 0;
  for (let i = 0; i < a.length; i++) {
    const d = Math.abs(a[i] - b[i]);
    if (d > m) m = d;
  }
  return m;
}

/** Unaligned RMSD between two [L, 3] coordinate sets, in the unit of the inputs. */
export function rmsd(a, b) {
  if (a.length !== b.length) throw new Error(`rmsd: length ${a.length} != ${b.length}`);
  let s = 0;
  for (let i = 0; i < a.length; i++) {
    const d = a[i] - b[i];
    s += d * d;
  }
  return Math.sqrt(s / (a.length / 3));
}
