// erff in WGSL: the msun / glibc single-precision error function (s_erff.c), which is the
// double-precision routine with its coefficient tables rounded to float. Error stays below
// 1 ulp, so GELU here is the exact erf form ESM-2 was trained with, not the tanh approximation
// (whose ~1e-3 error would compound over 33 layers).
//
// WGSL has no erf builtin. Coefficients come from the CPU reference's tables, so both paths
// evaluate the same rational approximations.

import { ERF_COEFFICIENTS as C } from '../../reference/math.js';

const lit = (x) => x.toExponential(20);

/** Horner form of sum c[i] x^i as a WGSL expression in the variable `x`. */
function horner(c, x) {
  let expr = lit(c[c.length - 1]);
  for (let i = c.length - 2; i >= 0; i--) expr = `(${lit(c[i])} + ${x} * ${expr})`;
  return expr;
}

export const erfWgsl = /* wgsl */ `
fn erff(x: f32) -> f32 {
  let ax = abs(x);
  if (ax < 0.84375) {
    if (ax < 3.7252902984e-09) { return x + ${lit(C.EFX)} * x; }    // |x| < 2^-28
    let z = x * x;
    let r = ${horner(C.PP, 'z')};
    let s = ${horner(C.QQ, 'z')};
    return x + x * (r / s);
  }
  let sgn = select(1.0, -1.0, x < 0.0);
  if (ax < 1.25) {
    let s = ax - 1.0;
    let P = ${horner(C.PA, 's')};
    let Q = ${horner(C.QA, 's')};
    return sgn * (${lit(C.ERX)} + P / Q);
  }
  if (!(ax < 6.0)) {
    // saturated; NaN propagates
    return select(sgn, x, x != x);
  }
  let s = 1.0 / (ax * ax);
  var ratio: f32;
  if (ax < 2.857142857142857) {                                     // 1 / 0.35
    ratio = ${horner(C.RA, 's')} / ${horner(C.SA, 's')};
  } else {
    ratio = ${horner(C.RB, 's')} / ${horner(C.SB, 's')};
  }
  // exp(-ax^2) split as exp(-z^2 - 0.5625) * exp((z - ax)(z + ax)) with z = ax cut to 12 bits
  let z = bitcast<f32>(bitcast<u32>(ax) & 0xfffff000u);
  let r = exp(-z * z - 0.5625) * exp((z - ax) * (z + ax) + ratio);
  return sgn * (1.0 - r / ax);
}

// Exact GELU: 0.5 x (1 + erf(x / sqrt 2)).
fn gelu_erf(x: f32) -> f32 {
  return 0.5 * x * (1.0 + erff(x * 0.70710678118654752440));
}
`;
