// IDPFold2 kernels around the trunk: per-step conditioning, the pair-bias table, token
// embedding, and the decoder + Euler update that close a sampling step on the GPU.
//
//   select_step    TEMB = time-embedding row of the step counter STATE[0]
//   cond_norm      NC[j] = LN(c; norm_cond of conditioned module j), NC[M] = c
//   cond_vectors   gamma / beta / z of the 7 conditioned modules of one layer -> CT (residue rows)
//   pair_table     Z[u] = LN0(Rn[u] * gamma_p + beta_p) for all 4224 (distance bin, rel pos) rows
//   dist_index     U[i, j] = bin(|x_i - x_j|) * 66 + rel[i, j]
//   embed3d        tokens = registers ++ (W_3d x + s_init)
//   decode         o_i = W_dec LN(token_i) for the residue tokens
//   euler          x1 = x + (1 - t) o;  v = (center(x1) - center(x)) / (1 - t)   (literal form)
//                  vf: x <- center(x + v dt)
//                  sc: x <- center(x + (v + g (t v - x) / denom) dt + std eps)
//                  then STATE[0] += 1 and STATE[1] += number of non-finite values seen
//
// The sampling loop never leaves the GPU: the step counter lives in STATE, and everything that
// depends on the step (t, dt, mode, g, the time embedding, the noise) is read from tables
// indexed by it. Coordinates are vec4 per residue (w unused).
//
// Offsets and strides ending in 4 are in vec4<f32> units.

import { defineKernel } from '../kernel.js';
import { rowStatsWgsl } from './norms.wgsl.js';
import { weightAccess, weightStride, weightType } from './matmul.wgsl.js';

/** Words of the STATE buffer: step counter, non-finite count, 2 spare. */
export const STATE_WORDS = 4;
/** vec4s per step in the step table: (t, 1 - t, dt, mode), (g, std, denom, 0). */
export const STEP_STRIDE4 = 2;

export const selectStep = defineKernel({
  name: 'select_step',
  params: [['d4', 'u32']],
  bindings: () => [
    ['STATE', 'read', 'array<u32>'],
    ['TT', 'read', 'array<vec4<f32>>'],       // [nsteps, d4]
    ['TEMB', 'read_write', 'array<vec4<f32>>'],
  ],
  body: () => /* wgsl */ `
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= p.d4) { return; }
  TEMB[gid.x] = TT[STATE[0] * p.d4 + gid.x];
}
`,
});

export const condNorm = defineKernel({
  name: 'cond_norm',
  params: [['M', 'u32'], ['d4', 'u32'], ['w_off4', 'u32']],
  bindings: () => [
    ['X', 'read', 'array<vec4<f32>>'],        // c, one row
    ['V', 'read', 'array<vec4<f32>>'],        // per module: weight (d4), bias (d4)
    ['Y', 'read_write', 'array<vec4<f32>>'],  // [M + 1, d4]
  ],
  body: () => /* wgsl */ `
${rowStatsWgsl('row_stats', 'X')}

@compute @workgroup_size(8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let j = gid.x;
  if (j > p.M) { return; }
  let yb = j * p.d4;
  if (j == p.M) {
    for (var k = 0u; k < p.d4; k++) { Y[yb + k] = X[k]; }
    return;
  }
  let st = row_stats(0u, p.d4);
  let wb = p.w_off4 + j * 2u * p.d4;
  for (var k = 0u; k < p.d4; k++) {
    Y[yb + k] = (X[k] - st.x) * st.y * V[wb + k] + V[wb + p.d4 + k];
  }
}
`,
});

export const condVectors = defineKernel({
  name: 'cond_vectors',
  defaults: { FMT: 'i8x4', UNPACK: 'builtin' },
  params: [
    ['J', 'u32'], ['nc_row', 'u32'], ['raw_row', 'u32'], ['w_off', 'u32'],
    ['s_off4', 'u32'], ['b_off4', 'u32'], ['ct_off4', 'u32'],
  ],
  bindings: (d) => [
    ['NC', 'read', 'array<vec4<f32>>'],       // from cond_norm
    ['W', 'read', weightType(d.FMT)],         // J matrices [R, K]: module-major, kind (gamma, beta, z) minor
    ['V', 'read', 'array<vec4<f32>>'],        // row scales at s_off4, biases at b_off4 (zeros for beta)
    ['CT', 'read_write', 'array<vec4<f32>>'],
  ],
  body: (d) => /* wgsl */ `
override K4: u32;   // conditioning features / 4
override R: u32;    // token features

${weightAccess(d.FMT, d.UNPACK)}

@compute @workgroup_size(8, 4)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let tile = gid.x;
  let j = gid.y;
  if (tile * 4u >= R || j >= p.J) { return; }
  let kind = j % 3u;
  // gamma and beta read LN(c) of their module, z reads c itself
  let xb = select(p.nc_row + j / 3u, p.raw_row, kind == 2u) * K4;
  let ws = ${weightStride(d.FMT)};
  let w0 = p.w_off + (j * R + tile * 4u) * ws;
  let w1 = w0 + ws;
  let w2 = w1 + ws;
  let w3 = w2 + ws;
  var acc = vec4<f32>(0.0);
  for (var k = 0u; k < K4; k++) {
    let xv = NC[xb + k];
    acc += vec4<f32>(dot(wrow(w0, k), xv), dot(wrow(w1, k), xv), dot(wrow(w2, k), xv), dot(wrow(w3, k), xv));
  }
  let o = j * (R / 4u) + tile;
  var y = acc * V[p.s_off4 + o] + V[p.b_off4 + o];
  if (kind != 1u) { y = 1.0 / (1.0 + exp(-y)); }
  CT[p.ct_off4 + o] = y;
}
`,
});

export const pairTable = defineKernel({
  name: 'pair_table',
  params: [['M', 'u32'], ['d4', 'u32'], ['g_off4', 'u32'], ['b_off4', 'u32']],
  bindings: () => [
    ['RN', 'read', 'array<vec4<f32>>'],       // [M, d4], LN0-normalized initial pair rows
    ['PC', 'read', 'array<vec4<f32>>'],       // pair AdaLN gamma and beta
    ['Z', 'read_write', 'array<vec4<f32>>'],
  ],
  body: () => /* wgsl */ `
@compute @workgroup_size(16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let u = gid.x;
  if (u >= p.M) { return; }
  let d4 = p.d4;
  let base = u * d4;
  let n = f32(d4 * 4u);
  var s = vec4<f32>(0.0);
  for (var k = 0u; k < d4; k++) { s += RN[base + k] * PC[p.g_off4 + k] + PC[p.b_off4 + k]; }
  let mean = ((s.x + s.y) + (s.z + s.w)) / n;
  var q = vec4<f32>(0.0);
  for (var k = 0u; k < d4; k++) {
    let c = (RN[base + k] * PC[p.g_off4 + k] + PC[p.b_off4 + k]) - mean;
    q += c * c;
  }
  let inv = 1.0 / sqrt(((q.x + q.y) + (q.z + q.w)) / n + 1e-5);
  for (var k = 0u; k < d4; k++) {
    Z[base + k] = ((RN[base + k] * PC[p.g_off4 + k] + PC[p.b_off4 + k]) - mean) * inv;
  }
}
`,
});

export const distIndex = defineKernel({
  name: 'dist_index',
  params: [['L', 'u32'], ['n_limits', 'u32'], ['lim_off4', 'u32'], ['rel_codes', 'u32']],
  bindings: () => [
    ['XC', 'read', 'array<vec4<f32>>'],
    ['REL', 'read', 'array<u32>'],            // [L, L] relative-position codes
    ['V', 'read', 'array<vec4<f32>>'],        // bin limits at lim_off4
    ['U', 'read_write', 'array<u32>'],
  ],
  body: () => /* wgsl */ `
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let j = gid.x;
  let i = gid.y;
  if (i >= p.L || j >= p.L) { return; }
  let d = XC[i].xyz - XC[j].xyz;
  let q = d * d;
  let dist = sqrt((q.x + q.y) + q.z);
  // bucketize, right = False: the number of limits strictly below the distance
  var bin = 0u;
  for (var k = 0u; k < p.n_limits; k++) {
    if (V[p.lim_off4 + (k >> 2u)][k & 3u] < dist) { bin++; }
  }
  U[i * p.L + j] = bin * p.rel_codes + REL[i * p.L + j];
}
`,
});

export const embed3d = defineKernel({
  name: 'embed3d',
  params: [['N', 'u32'], ['d4', 'u32'], ['n_reg', 'u32'], ['reg_off4', 'u32'], ['w_off4', 'u32']],
  bindings: () => [
    ['XC', 'read', 'array<vec4<f32>>'],
    ['SI', 'read', 'array<vec4<f32>>'],       // s_init [L, d4]
    ['V', 'read', 'array<vec4<f32>>'],        // registers at reg_off4; the 3 columns of W_3d at w_off4
    ['X', 'read_write', 'array<vec4<f32>>'],
  ],
  body: () => /* wgsl */ `
@compute @workgroup_size(16, 4)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let k = gid.x;
  let m = gid.y;
  if (k >= p.d4 || m >= p.N) { return; }
  let o = m * p.d4 + k;
  if (m < p.n_reg) {
    X[o] = V[p.reg_off4 + o];
    return;
  }
  let r = m - p.n_reg;
  let c = XC[r];
  let wb = p.w_off4 + k;
  X[o] = ((V[wb] * c.x + V[wb + p.d4] * c.y) + V[wb + 2u * p.d4] * c.z) + SI[r * p.d4 + k];
}
`,
});

export const decode = defineKernel({
  name: 'decode',
  params: [['L', 'u32'], ['d4', 'u32'], ['n_reg', 'u32'], ['norm_w4', 'u32'], ['norm_b4', 'u32'], ['w_off4', 'u32']],
  bindings: () => [
    ['X', 'read', 'array<vec4<f32>>'],
    ['V', 'read', 'array<vec4<f32>>'],        // decoder norm; the 3 rows of W_dec at w_off4
    ['O', 'read_write', 'array<vec4<f32>>'],  // [L]
  ],
  body: () => /* wgsl */ `
${rowStatsWgsl('row_stats', 'X')}

@compute @workgroup_size(16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= p.L) { return; }
  let d4 = p.d4;
  let xb = (i + p.n_reg) * d4;
  let st = row_stats(xb, d4);
  var ax = vec4<f32>(0.0);
  var ay = vec4<f32>(0.0);
  var az = vec4<f32>(0.0);
  for (var k = 0u; k < d4; k++) {
    let n = (X[xb + k] - st.x) * st.y * V[p.norm_w4 + k] + V[p.norm_b4 + k];
    ax += V[p.w_off4 + k] * n;
    ay += V[p.w_off4 + d4 + k] * n;
    az += V[p.w_off4 + 2u * d4 + k] * n;
  }
  O[i] = vec4<f32>((ax.x + ax.y) + (ax.z + ax.w), (ay.x + ay.y) + (ay.z + ay.w), (az.x + az.y) + (az.z + az.w), 0.0);
}
`,
});

export const euler = defineKernel({
  name: 'euler',
  params: [['L', 'u32']],
  bindings: () => [
    ['O', 'read', 'array<vec4<f32>>'],
    ['ST', 'read', 'array<vec4<f32>>'],       // step table, STEP_STRIDE4 vec4s per step
    ['NZ', 'read', 'array<vec4<f32>>'],       // [nsteps, L] standard normals (sc steps only)
    ['XC', 'read_write', 'array<vec4<f32>>'],
    ['STATE', 'read_write', 'array<u32>'],
  ],
  body: () => /* wgsl */ `
fn non_finite(v: vec3<f32>) -> u32 {
  let e = (bitcast<vec3<u32>>(v) & vec3<u32>(0x7f800000u)) == vec3<u32>(0x7f800000u);
  return u32(e.x) + u32(e.y) + u32(e.z);
}

// One invocation walks all residues: the centre of mass couples them, and L is small.
@compute @workgroup_size(1)
fn main() {
  let step = STATE[0];
  let s0 = ST[step * ${STEP_STRIDE4}u];
  let s1 = ST[step * ${STEP_STRIDE4}u + 1u];
  let t = s0.x;
  let one_minus_t = s0.y;
  let dt = s0.z;
  let stochastic = s0.w > 0.5;
  let n = f32(p.L);

  var bad = 0u;
  var sum0 = vec3<f32>(0.0);
  var sum1 = vec3<f32>(0.0);
  for (var i = 0u; i < p.L; i++) {
    let x = XC[i].xyz;
    let o = O[i].xyz;
    bad += non_finite(o);
    sum0 += x;
    sum1 += x + one_minus_t * o;
  }
  let m0 = sum0 / n;
  let m1 = sum1 / n;

  var sum2 = vec3<f32>(0.0);
  for (var i = 0u; i < p.L; i++) {
    let x = XC[i].xyz;
    let x1 = x + one_minus_t * O[i].xyz;
    // xt_dot, kept literal: (center(x1) - center(x)) / (1 - t)
    let v = ((x1 - m1) - (x - m0)) / one_minus_t;
    var next: vec3<f32>;
    if (stochastic) {
      let score = (t * v - x) / s1.z;
      next = x + ((v + s1.x * score) * dt + s1.y * NZ[step * p.L + i].xyz);
    } else {
      next = x + v * dt;
    }
    sum2 += next;
    XC[i] = vec4<f32>(next, 0.0);
  }
  let m2 = sum2 / n;
  for (var i = 0u; i < p.L; i++) {
    let c = XC[i].xyz - m2;
    bad += non_finite(c);
    XC[i] = vec4<f32>(c, 0.0);
  }
  STATE[0] = step + 1u;
  STATE[1] = STATE[1] + bad;
}
`,
});
