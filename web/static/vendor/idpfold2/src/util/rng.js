// Seeded PRNG: Mulberry32 uniforms and Box-Muller Gaussians. Deterministic for a given seed
// on every platform. It is NOT torch's generator, so parity tests feed the fixture's x0.

/** Mulberry32. Returns a function yielding uniforms in [0, 1) with 32 bits of resolution. */
export function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Seeded generator with uniform() in [0, 1) and standard-normal normal(). */
export function createRng(seed = 0) {
  const uniform = mulberry32(seed);
  let spare = 0;
  let hasSpare = false;
  const normal = () => {
    if (hasSpare) {
      hasSpare = false;
      return spare;
    }
    // 1 - u is in (0, 1], so the log is finite.
    const r = Math.sqrt(-2 * Math.log(1 - uniform()));
    const theta = 2 * Math.PI * uniform();
    spare = r * Math.sin(theta);
    hasSpare = true;
    return r * Math.cos(theta);
  };
  const fillNormal = (out) => {
    for (let i = 0; i < out.length; i++) out[i] = normal();
    return out;
  };
  return { uniform, normal, fillNormal };
}
