// CPU reference math. Activations are Float64Array in row-major [M, D]; weights stay in their
// stored form (int8 per-row symmetric, or float32) and are bound through WeightStore.get.

// ---------------------------------------------------------------------------------------------
// erf: port of the FreeBSD msun double-precision erf (s_erf.c), error below 1 ulp.
// ---------------------------------------------------------------------------------------------

const ERX = 8.45062911510467529297e-01;
const EFX = 1.28379167095512586316e-01;
const PP = [1.28379167095512558561e-01, -3.25042107247001499370e-01, -2.84817495755985104766e-02,
  -5.77027029648944159157e-03, -2.37630166566501626084e-05];
const QQ = [1, 3.97917223959155352819e-01, 6.50222499887672944485e-02, 5.08130628187576562776e-03,
  1.32494738004321644526e-04, -3.96022827877536812320e-06];
const PA = [-2.36211856075265944077e-03, 4.14856118683748331666e-01, -3.72207876035701323847e-01,
  3.18346619901161753674e-01, -1.10894694282396677476e-01, 3.54783043256182359371e-02,
  -2.16637559486879084300e-03];
const QA = [1, 1.06420880400844228286e-01, 5.40397917702171048937e-01, 7.18286544141962662868e-02,
  1.26171219808761642112e-01, 1.36370839120290507362e-02, 1.19844998467991074170e-02];
const RA = [-9.86494403484714822705e-03, -6.93858572707181764372e-01, -1.05586262253232909814e+01,
  -6.23753324503260060396e+01, -1.62396669462573470355e+02, -1.84605092906711035994e+02,
  -8.12874355063065934246e+01, -9.81432934416914548592e+00];
const SA = [1, 1.96512716674392571292e+01, 1.37657754143519042600e+02, 4.34565877475229228821e+02,
  6.45387271733267880336e+02, 4.29008140027567833386e+02, 1.08635005541779435134e+02,
  6.57024977031928170135e+00, -6.04244152148580987438e-02];
const RB = [-9.86494292470009928597e-03, -7.99283237680523006574e-01, -1.77579549177547519889e+01,
  -1.60636384855821916062e+02, -6.37566443368389627722e+02, -1.02509513161107724954e+03,
  -4.83519191608651397019e+02];
const SB = [1, 3.03380607434824582924e+01, 3.25792512996573918826e+02, 1.53672958608443695994e+03,
  3.19985821950859553908e+03, 2.55305040643316442583e+03, 4.74528541206955367215e+02,
  -2.24409524465858183362e+01];

/** The msun coefficient tables; the WGSL erff kernel is generated from the same numbers. */
export const ERF_COEFFICIENTS = Object.freeze({ ERX, EFX, PP, QQ, PA, QA, RA, SA, RB, SB });

function horner(c, x) {
  let acc = c[c.length - 1];
  for (let i = c.length - 2; i >= 0; i--) acc = acc * x + c[i];
  return acc;
}

const F64 = new Float64Array(1);
const U32 = new Uint32Array(F64.buffer);
const LOW_WORD = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1 ? 0 : 1;

/** x with the low 32 bits of its significand cleared. */
function truncLow(x) {
  F64[0] = x;
  U32[LOW_WORD] = 0;
  return F64[0];
}

/** Error function in double precision. */
export function erf(x) {
  if (x !== x) return NaN;
  const ax = Math.abs(x);
  if (ax < 0.84375) {
    if (ax < 3.7252902984e-09) return x + EFX * x; // |x| < 2^-28
    const z = x * x;
    return x + x * (horner(PP, z) / horner(QQ, z));
  }
  const sign = x < 0 ? -1 : 1;
  if (ax < 1.25) {
    const s = ax - 1;
    return sign * (ERX + horner(PA, s) / horner(QA, s));
  }
  if (ax >= 6) return sign;
  const s = 1 / (ax * ax);
  const ratio = ax < 1 / 0.35 ? horner(RA, s) / horner(SA, s) : horner(RB, s) / horner(SB, s);
  const z = truncLow(ax);
  const r = Math.exp(-z * z - 0.5625) * Math.exp((z - ax) * (z + ax) + ratio);
  return sign * (1 - r / ax);
}

// ---------------------------------------------------------------------------------------------
// Element-wise functions
// ---------------------------------------------------------------------------------------------

/** Exact GELU: 0.5 x (1 + erf(x / sqrt 2)). */
export function gelu(x) {
  return 0.5 * x * (1 + erf(x * Math.SQRT1_2));
}

export function sigmoid(x) {
  return 1 / (1 + Math.exp(-x));
}

export function silu(x) {
  return x / (1 + Math.exp(-x));
}

export function geluInPlace(x) {
  for (let i = 0; i < x.length; i++) x[i] = gelu(x[i]);
  return x;
}

export function sigmoidInPlace(x) {
  for (let i = 0; i < x.length; i++) x[i] = 1 / (1 + Math.exp(-x[i]));
  return x;
}

/**
 * SwiGLU over [M, 2H] rows: the FIRST half is the value, the SECOND half the gate.
 * Returns silu(gate) * value as [M, H].
 */
export function swiglu(u, M, twoH, out = new Float64Array(M * (twoH >> 1))) {
  const H = twoH >> 1;
  for (let m = 0; m < M; m++) {
    const uo = m * twoH;
    const oo = m * H;
    for (let k = 0; k < H; k++) {
      const g = u[uo + H + k];
      out[oo + k] = (g / (1 + Math.exp(-g))) * u[uo + k];
    }
  }
  return out;
}

export const LAYER_NORM_EPS = 1e-5;

/**
 * LayerNorm over the last axis of [M, D] with population variance and eps = 1e-5.
 * `weight` / `bias` (length D) may be null, which gives the plain normalization LN0.
 * `out` may alias `x`.
 */
export function layerNorm(x, M, D, weight = null, bias = null, out = new Float64Array(M * D)) {
  for (let m = 0; m < M; m++) {
    const o = m * D;
    let mean = 0;
    for (let k = 0; k < D; k++) mean += x[o + k];
    mean /= D;
    let variance = 0;
    for (let k = 0; k < D; k++) {
      const d = x[o + k] - mean;
      variance += d * d;
    }
    const inv = 1 / Math.sqrt(variance / D + LAYER_NORM_EPS);
    if (weight) {
      for (let k = 0; k < D; k++) out[o + k] = (x[o + k] - mean) * inv * weight[k] + bias[k];
    } else {
      for (let k = 0; k < D; k++) out[o + k] = (x[o + k] - mean) * inv;
    }
  }
  return out;
}

/** In-place softmax of x[offset .. offset + n). */
export function softmaxInPlace(x, offset = 0, n = x.length - offset) {
  let max = -Infinity;
  for (let i = 0; i < n; i++) if (x[offset + i] > max) max = x[offset + i];
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const e = Math.exp(x[offset + i] - max);
    x[offset + i] = e;
    sum += e;
  }
  const inv = 1 / sum;
  for (let i = 0; i < n; i++) x[offset + i] *= inv;
  return x;
}

// ---------------------------------------------------------------------------------------------
// Matmul. y[m, r] = sum_k W[r, k] x[m, k] for W stored row-major with row stride S >= K.
//
// The int8 and float32 kernels are textually the same but kept as separate functions so each
// stays monomorphic for the JIT. Tokens are taken eight (then four) at a time: one weight load
// and int-to-double conversion feeds eight independent accumulators.
// ---------------------------------------------------------------------------------------------

function dotRowsI8(w, S, R, K, x, M, y) {
  let m = 0;
  for (; m + 8 <= M; m += 8) {
    const x0 = m * K, x1 = x0 + K, x2 = x1 + K, x3 = x2 + K, x4 = x3 + K, x5 = x4 + K, x6 = x5 + K, x7 = x6 + K;
    for (let r = 0; r < R; r++) {
      const wo = r * S;
      let a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
      for (let k = 0; k < K; k++) {
        const q = w[wo + k];
        a0 += q * x[x0 + k];
        a1 += q * x[x1 + k];
        a2 += q * x[x2 + k];
        a3 += q * x[x3 + k];
        a4 += q * x[x4 + k];
        a5 += q * x[x5 + k];
        a6 += q * x[x6 + k];
        a7 += q * x[x7 + k];
      }
      const yo = m * R + r;
      y[yo] = a0;
      y[yo + R] = a1;
      y[yo + 2 * R] = a2;
      y[yo + 3 * R] = a3;
      y[yo + 4 * R] = a4;
      y[yo + 5 * R] = a5;
      y[yo + 6 * R] = a6;
      y[yo + 7 * R] = a7;
    }
  }
  for (; m + 4 <= M; m += 4) {
    const x0 = m * K, x1 = x0 + K, x2 = x1 + K, x3 = x2 + K;
    for (let r = 0; r < R; r++) {
      const wo = r * S;
      let a0 = 0, a1 = 0, a2 = 0, a3 = 0;
      for (let k = 0; k < K; k++) {
        const q = w[wo + k];
        a0 += q * x[x0 + k];
        a1 += q * x[x1 + k];
        a2 += q * x[x2 + k];
        a3 += q * x[x3 + k];
      }
      const yo = m * R + r;
      y[yo] = a0;
      y[yo + R] = a1;
      y[yo + 2 * R] = a2;
      y[yo + 3 * R] = a3;
    }
  }
  const K4 = K & ~3;
  for (; m < M; m++) {
    const xo = m * K;
    for (let r = 0; r < R; r++) {
      const wo = r * S;
      let a0 = 0, a1 = 0, a2 = 0, a3 = 0;
      let k = 0;
      for (; k < K4; k += 4) {
        a0 += w[wo + k] * x[xo + k];
        a1 += w[wo + k + 1] * x[xo + k + 1];
        a2 += w[wo + k + 2] * x[xo + k + 2];
        a3 += w[wo + k + 3] * x[xo + k + 3];
      }
      for (; k < K; k++) a0 += w[wo + k] * x[xo + k];
      y[m * R + r] = (a0 + a1) + (a2 + a3);
    }
  }
}

function dotRowsF32(w, S, R, K, x, M, y) {
  let m = 0;
  for (; m + 8 <= M; m += 8) {
    const x0 = m * K, x1 = x0 + K, x2 = x1 + K, x3 = x2 + K, x4 = x3 + K, x5 = x4 + K, x6 = x5 + K, x7 = x6 + K;
    for (let r = 0; r < R; r++) {
      const wo = r * S;
      let a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
      for (let k = 0; k < K; k++) {
        const q = w[wo + k];
        a0 += q * x[x0 + k];
        a1 += q * x[x1 + k];
        a2 += q * x[x2 + k];
        a3 += q * x[x3 + k];
        a4 += q * x[x4 + k];
        a5 += q * x[x5 + k];
        a6 += q * x[x6 + k];
        a7 += q * x[x7 + k];
      }
      const yo = m * R + r;
      y[yo] = a0;
      y[yo + R] = a1;
      y[yo + 2 * R] = a2;
      y[yo + 3 * R] = a3;
      y[yo + 4 * R] = a4;
      y[yo + 5 * R] = a5;
      y[yo + 6 * R] = a6;
      y[yo + 7 * R] = a7;
    }
  }
  for (; m + 4 <= M; m += 4) {
    const x0 = m * K, x1 = x0 + K, x2 = x1 + K, x3 = x2 + K;
    for (let r = 0; r < R; r++) {
      const wo = r * S;
      let a0 = 0, a1 = 0, a2 = 0, a3 = 0;
      for (let k = 0; k < K; k++) {
        const q = w[wo + k];
        a0 += q * x[x0 + k];
        a1 += q * x[x1 + k];
        a2 += q * x[x2 + k];
        a3 += q * x[x3 + k];
      }
      const yo = m * R + r;
      y[yo] = a0;
      y[yo + R] = a1;
      y[yo + 2 * R] = a2;
      y[yo + 3 * R] = a3;
    }
  }
  const K4 = K & ~3;
  for (; m < M; m++) {
    const xo = m * K;
    for (let r = 0; r < R; r++) {
      const wo = r * S;
      let a0 = 0, a1 = 0, a2 = 0, a3 = 0;
      let k = 0;
      for (; k < K4; k += 4) {
        a0 += w[wo + k] * x[xo + k];
        a1 += w[wo + k + 1] * x[xo + k + 1];
        a2 += w[wo + k + 2] * x[xo + k + 2];
        a3 += w[wo + k + 3] * x[xo + k + 3];
      }
      for (; k < K; k++) a0 += w[wo + k] * x[xo + k];
      y[m * R + r] = (a0 + a1) + (a2 + a3);
    }
  }
}

/**
 * y = x W^T (+ bias) for x [M, K] and a bound weight tensor W [R, K].
 *
 * int8 weights:  y[m, r] = scale[r] * sum_k q[r, k] x[m, k] + bias[r]
 * float weights: y[m, r] = sum_k W[r, k] x[m, k] + bias[r]
 *
 * `bias` is a plain array-like of length R or null. Returns `out` ([M, R]).
 */
export function linear(W, x, M, bias = null, out = null) {
  const R = W.rows;
  const K = W.cols;
  if (x.length < M * K) throw new Error(`linear(${W.name}): input has ${x.length} values, needs ${M}x${K}`);
  const y = out ?? new Float64Array(M * R);
  if (W.dtype === 'int8') {
    dotRowsI8(W.data, W.colsPadded, R, K, x, M, y);
    const scale = W.scale;
    for (let m = 0; m < M; m++) {
      const yo = m * R;
      if (bias) for (let r = 0; r < R; r++) y[yo + r] = scale[r] * y[yo + r] + bias[r];
      else for (let r = 0; r < R; r++) y[yo + r] *= scale[r];
    }
  } else {
    dotRowsF32(W.data, W.colsPadded, R, K, x, M, y);
    if (bias) {
      for (let m = 0; m < M; m++) {
        const yo = m * R;
        for (let r = 0; r < R; r++) y[yo + r] += bias[r];
      }
    }
  }
  return y;
}

/** Wraps a plain Float32Array/Float64Array matrix so `linear` can use it as a float weight. */
export function denseWeight(name, data, rows, cols) {
  return { name, dtype: 'float32', shape: [rows, cols], rows, cols, colsPadded: cols, data, scale: null };
}
