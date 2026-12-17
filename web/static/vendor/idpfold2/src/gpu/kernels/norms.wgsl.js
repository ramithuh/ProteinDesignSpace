// LayerNorm kernels. One invocation normalizes one row; rows are read as vec4s, which also gives
// four partial sums per statistic (better conditioned than one running float32 sum).
//
//   ln        Y[m] = LN(X[m]) (* w + b)                                ESM-2, decoder, pair conditioning
//   adaln_ln  Y[m] = LN(LN0(X[m]) * gamma[rt] + beta[rt]; w, b)        IDPFold2 AdaLN + node_norm
//   qk_ln     in-place affine LN of the q and k thirds of the qkvg buffer
//
// LN is PyTorch's: population variance, eps = 1e-5 inside the square root. LN0 is LN without
// the affine. Offsets and strides ending in 4 are in vec4<f32> units; d4 = features / 4.

import { defineKernel } from '../kernel.js';

/** WGSL: mean and 1 / sqrt(var + eps) of `d4` vec4s of buffer `buf` starting at `base`. */
export function rowStatsWgsl(fn, buf) {
  return /* wgsl */ `
fn ${fn}(base: u32, d4: u32) -> vec2<f32> {
  var s = vec4<f32>(0.0);
  for (var k = 0u; k < d4; k++) { s += ${buf}[base + k]; }
  let n = f32(d4 * 4u);
  let mean = ((s.x + s.y) + (s.z + s.w)) / n;
  var q = vec4<f32>(0.0);
  for (var k = 0u; k < d4; k++) {
    let c = ${buf}[base + k] - mean;
    q += c * c;
  }
  let variance = ((q.x + q.y) + (q.z + q.w)) / n;
  return vec2<f32>(mean, 1.0 / sqrt(variance + 1e-5));
}`;
}

export const ln = defineKernel({
  name: 'ln',
  defaults: { AFFINE: true },
  params: [
    ['M', 'u32'], ['d4', 'u32'], ['x_stride4', 'u32'], ['x_off4', 'u32'],
    ['y_stride4', 'u32'], ['y_off4', 'u32'], ['w_off4', 'u32'], ['b_off4', 'u32'],
  ],
  bindings: (d) => [
    ['X', 'read', 'array<vec4<f32>>'],
    ...(d.AFFINE ? [['V', 'read', 'array<vec4<f32>>']] : []),
    ['Y', 'read_write', 'array<vec4<f32>>'],
  ],
  body: (d) => /* wgsl */ `
${rowStatsWgsl('row_stats', 'X')}

@compute @workgroup_size(16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let m = gid.x;
  if (m >= p.M) { return; }
  let xb = m * p.x_stride4 + p.x_off4;
  let yb = m * p.y_stride4 + p.y_off4;
  let st = row_stats(xb, p.d4);
  for (var k = 0u; k < p.d4; k++) {
    let n = (X[xb + k] - st.x) * st.y;
    Y[yb + k] = ${d.AFFINE ? 'n * V[p.w_off4 + k] + V[p.b_off4 + k]' : 'n'};
  }
}
`,
});

export const adalnLn = defineKernel({
  name: 'adaln_ln',
  params: [
    ['M', 'u32'], ['d4', 'u32'], ['n_reg', 'u32'], ['g_res4', 'u32'],
    ['g_reg4', 'u32'], ['b_res4', 'u32'], ['b_reg4', 'u32'], ['w_off4', 'u32'],
    ['bias_off4', 'u32'],
  ],
  bindings: () => [
    ['X', 'read', 'array<vec4<f32>>'],
    ['CT', 'read', 'array<vec4<f32>>'],
    ['V', 'read', 'array<vec4<f32>>'],
    ['Y', 'read_write', 'array<vec4<f32>>'],
  ],
  body: () => /* wgsl */ `
${rowStatsWgsl('row_stats', 'X')}

@compute @workgroup_size(16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let m = gid.x;
  if (m >= p.M) { return; }
  let d4 = p.d4;
  let xb = m * d4;
  let reg = m < p.n_reg;
  let gb = select(p.g_res4, p.g_reg4, reg);
  let bb = select(p.b_res4, p.b_reg4, reg);
  let st = row_stats(xb, d4);
  let n = f32(d4 * 4u);

  // a = LN0(x) * gamma + beta is recomputed per pass instead of being stored
  var s = vec4<f32>(0.0);
  for (var k = 0u; k < d4; k++) { s += (X[xb + k] - st.x) * st.y * CT[gb + k] + CT[bb + k]; }
  let mean = ((s.x + s.y) + (s.z + s.w)) / n;
  var q = vec4<f32>(0.0);
  for (var k = 0u; k < d4; k++) {
    let c = ((X[xb + k] - st.x) * st.y * CT[gb + k] + CT[bb + k]) - mean;
    q += c * c;
  }
  let inv = 1.0 / sqrt(((q.x + q.y) + (q.z + q.w)) / n + 1e-5);
  for (var k = 0u; k < d4; k++) {
    let a = (X[xb + k] - st.x) * st.y * CT[gb + k] + CT[bb + k];
    Y[xb + k] = (a - mean) * inv * V[p.w_off4 + k] + V[p.bias_off4 + k];
  }
}
`,
});

export const qkLn = defineKernel({
  name: 'qk_ln',
  params: [
    ['M', 'u32'], ['d4', 'u32'], ['stride4', 'u32'], ['q_off4', 'u32'],
    ['k_off4', 'u32'], ['wq4', 'u32'], ['bq4', 'u32'], ['wk4', 'u32'],
    ['bk4', 'u32'],
  ],
  bindings: () => [
    ['V', 'read', 'array<vec4<f32>>'],
    ['Y', 'read_write', 'array<vec4<f32>>'],
  ],
  body: () => /* wgsl */ `
${rowStatsWgsl('row_stats', 'Y')}

// gid.y = 0 normalizes q, 1 normalizes k
@compute @workgroup_size(16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let m = gid.x;
  if (m >= p.M || gid.y >= 2u) { return; }
  let is_k = gid.y == 1u;
  let base = m * p.stride4 + select(p.q_off4, p.k_off4, is_k);
  let wb = select(p.wq4, p.wk4, is_k);
  let bb = select(p.bq4, p.bk4, is_k);
  let st = row_stats(base, p.d4);
  for (var k = 0u; k < p.d4; k++) {
    Y[base + k] = (Y[base + k] - st.x) * st.y * V[wb + k] + V[bb + k];
  }
}
`,
});
