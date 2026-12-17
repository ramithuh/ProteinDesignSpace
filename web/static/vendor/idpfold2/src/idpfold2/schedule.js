// Time schedule, g(t) and the sinusoidal time embedding of the R3N flow matcher.
//
// Upstream evaluates all of this in float32. The functions below round with Math.fround after
// each upstream operation, which reproduces PyTorch to within a few float32 ulps of the
// ARGUMENT; for the time embedding that argument reaches ~2000 rad, so individual components
// can differ by up to ~5e-4. The default 200-step log schedule and its embeddings are therefore
// shipped as derived tensors computed by PyTorch itself, and the model prefers those.

const { fround } = Math;

/** ceil(1 / dt), as upstream derives the step count. */
export function numSteps(dt) {
  return Math.ceil(1 / dt);
}

/** torch.linspace(start, end, steps) in float32 (bit-exact for the shipped distance-bin limits). */
export function linspaceF32(start, end, steps) {
  const out = new Float32Array(steps);
  if (steps === 1) {
    out[0] = start;
    return out;
  }
  const s = fround(start);
  const e = fround(end);
  const step = fround((e - s) / (steps - 1));
  const half = Math.floor(steps / 2);
  // PyTorch's CPU kernel contracts step * i + start into one fused multiply-add: the product
  // is not rounded on its own. In float64 it is exact, so one rounding on store reproduces it.
  for (let i = 0; i < steps; i++) {
    out[i] = i < half ? s + step * i : e - step * (steps - 1 - i);
  }
  return out;
}

/** torch.logspace(start, end, steps) with base 10, in float32. */
export function logspaceF32(start, end, steps) {
  const out = new Float32Array(steps);
  const step = (end - start) / (steps - 1);
  const half = Math.floor(steps / 2);
  for (let i = 0; i < steps; i++) {
    out[i] = 10 ** (i < half ? start + step * i : end - step * (steps - 1 - i));
  }
  return out;
}

function normalize(t) {
  let min = Infinity;
  for (const v of t) if (v < min) min = v;
  for (let i = 0; i < t.length; i++) t[i] -= min;
  let max = -Infinity;
  for (const v of t) if (v > max) max = v;
  for (let i = 0; i < t.length; i++) t[i] /= max;
  return t;
}

function snrToT(snr) {
  const out = new Float32Array(snr.length);
  for (let i = 0; i < snr.length; i++) {
    const root = fround(Math.sqrt(Math.min(Math.max(snr[i], 1e-10), 1e10)));
    out[i] = root / fround(1 + root);
  }
  return out;
}

/**
 * R3NFlowMatcher.get_schedule: nsteps + 1 times from 0 to 1 (Float32Array).
 * mode: 'uniform' | 'power' | 'cos_sch_v_snr' | 'loglinear' | 'edm' | 'log'; `p` is upstream's p1.
 */
export function getSchedule({ mode, nsteps, p = null, eps = 1e-5 }) {
  const n = nsteps + 1;
  const needP = () => {
    if (p == null) throw new Error(`schedule '${mode}' needs p`);
  };
  switch (mode) {
    case 'uniform':
      return linspaceF32(0, 1, n);
    case 'power': {
      needP();
      const t = linspaceF32(0, 1, n);
      for (let i = 0; i < n; i++) t[i] = t[i] ** p;
      return t;
    }
    case 'cos_sch_v_snr': {
      needP();
      const t = linspaceF32(0, 1, n);
      const snr = new Float32Array(n);
      const halfPi = fround(Math.PI) / 2;
      for (let i = 0; i < n; i++) {
        const a = fround(fround(halfPi * 2 * fround(1 - t[i])) / 2);
        const num = fround(fround(Math.cos(a)) + eps);
        const den = fround(fround(Math.sin(a)) + eps);
        snr[i] = fround(num ** p) / fround(den ** p);
      }
      return normalize(snrToT(snr));
    }
    case 'loglinear':
      return normalize(snrToT(logspaceF32(-6, 6, n)));
    case 'edm': {
      needP();
      const snr = new Float32Array(n);
      const ir = 1 / p;
      const sMin = 0.002;
      const sMax = 80.0;
      for (let i = 0; i < n; i++) {
        const frac = fround(i / (n - 1));
        const sigma = fround(fround(sMax ** ir + fround(frac * (sMin ** ir - sMax ** ir))) ** p);
        snr[i] = 1 / fround(sigma * sigma);
      }
      return normalize(snrToT(snr));
    }
    case 'log': {
      needP();
      if (!(p > 0)) throw new Error(`log schedule needs p > 0, got ${p}`);
      const ls = logspaceF32(-p, 0, n);
      const t = new Float32Array(n);
      for (let i = 0; i < n; i++) t[i] = 1 - ls[n - 1 - i];
      return normalize(t);
    }
    default:
      throw new Error(`schedule mode not recognized: ${mode}`);
  }
}

/** Closed form of the 'log' schedule in float64: (1 - 10^(-p i / n)) / (1 - 10^-p). */
export function logScheduleClosedForm(nsteps, p) {
  const out = new Float64Array(nsteps + 1);
  for (let i = 0; i <= nsteps; i++) out[i] = (1 - 10 ** ((-p * i) / nsteps)) / (1 - 10 ** -p);
  return out;
}

/**
 * R3NFlowMatcher.get_gt evaluated at each t (pass ts[0 .. nsteps - 1]).
 * mode: 'us' | 'tan' | '1/t'; `p` is the power transform (1 = none); clampVal null = no upper clamp.
 */
export function getGt(t, { mode, p = 1, clampVal = null, eps = 1e-2 }) {
  const n = t.length;
  const gt = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const ti = fround(Math.min(Math.max(t[i], 0), 1 - 1e-5));
    if (mode === 'us') gt[i] = fround(1 - ti) / fround(ti + eps);
    else if (mode === 'tan') {
      const a = fround(fround(fround(1 - ti) * Math.PI) / 2);
      gt[i] = fround((Math.PI / 2) * fround(Math.sin(a))) / fround(fround(Math.cos(a)) + eps);
    } else if (mode === '1/t') gt[i] = 1 / fround(ti + eps);
    else throw new Error(`gt not implemented: ${mode}`);
  }
  if (p !== 1) {
    let mean = 0;
    const logGt = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      logGt[i] = Math.log(gt[i]);
      mean += logGt[i];
    }
    mean = fround(mean / n);
    for (let i = 0; i < n; i++) {
      const normalized = fround(1 / (1 + Math.exp(-fround(logGt[i] - mean)))) ** p;
      const clamped = Math.min(Math.max(fround(normalized), 1e-6), 1 - 1e-6); // torch.logit(eps=1e-6)
      gt[i] = Math.exp(fround(fround(Math.log(clamped / (1 - clamped))) + mean));
    }
  }
  for (let i = 0; i < n; i++) {
    gt[i] = Math.max(gt[i], 0);
    if (clampVal != null) gt[i] = Math.min(gt[i], clampVal);
  }
  return gt;
}

/**
 * get_time_embedding(t, edim, max_positions) in float32: with half = edim / 2 and
 * f_k = exp(-k ln(max_positions) / (half - 1)), returns [sin(max_positions t f_k)] ++ [cos(...)].
 */
export function timeEmbedding(t, edim = 256, maxPositions = 2000) {
  const half = edim >> 1;
  const out = new Float32Array(edim);
  const scaled = fround(fround(t) * maxPositions);
  const rate = Math.log(maxPositions) / (half - 1);
  for (let k = 0; k < half; k++) {
    const freq = fround(Math.exp(fround(k * -rate)));
    const arg = fround(scaled * freq);
    out[k] = Math.sin(arg);
    out[half + k] = Math.cos(arg);
  }
  return out;
}
