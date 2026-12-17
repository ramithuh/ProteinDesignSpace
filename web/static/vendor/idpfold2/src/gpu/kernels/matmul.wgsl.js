// Core matmul: Y[m, r] = act(s[r] * sum_k q[r, k] X[m, k] + b[r]), tiled.
//
// One invocation computes 4 adjacent output columns of one input row: each vec4 of X is loaded
// once and dotted against 4 weight rows. Weights are row-major in one of three formats:
//
//   i8x4   four int8 per u32, little-endian (the shipped INT8 sets); decoded with unpack4xI8, or
//          with shifts where the packed_4x8_integer_dot_product language feature is missing
//   f16x2  two binary16 per u32 (unpack2x16float)
//   f32    vec4<f32>
//
// K (input features) and R (output rows) are multiples of 4 and are WGSL overrides: they are
// specialization constants of the pipeline and part of its cache key.
//
// Template parameters:
//   FMT     i8x4 | f16x2 | f32
//   UNPACK  builtin | shift            int8 decode path (i8x4 only)
//   SCALE   apply the per-row scale V[s_off4 ..]   (int8 weights)
//   BIAS    add V[b_off4 ..]
//   ACT     none | relu | sigmoid | gelu_erf
//   SWIGLU  rows r and r + R/2 are computed together and silu(gate) * value is written (R/2 columns)
//   EPI     none | residual (Y += y) | scale_residual (Y += y * z[row type])
//   EXPERT  the weight block of each input row is picked by the MoE route table (see moe.wgsl.js)
//
// All offsets and strides ending in 4 are in vec4<f32> units.

import { defineKernel } from '../kernel.js';
import { erfWgsl } from './erf.wgsl.js';

/** Words of the route table per token: e1, e2, w1, w2 (f32 bits), then the 5 router probabilities. */
export const ROUTE_STRIDE = 12;

/** WGSL type of a weight buffer in format `fmt`. */
export function weightType(fmt) {
  if (fmt === 'i8x4' || fmt === 'f16x2') return 'array<u32>';
  if (fmt === 'f32') return 'array<vec4<f32>>';
  throw new Error(`unknown weight format '${fmt}'`);
}

/** Elements of the weight array per row, as a WGSL expression in K4. */
export function weightStride(fmt) {
  return fmt === 'f16x2' ? '(2u * K4)' : 'K4';
}

/** JS twin of weightStride: array elements per row for K input features. */
export function weightRowElements(fmt, K) {
  return fmt === 'f16x2' ? K / 2 : K / 4;
}

/**
 * WGSL function `wrow(base, k)`: the k-th vec4 of the weight row starting at array element `base`
 * of the buffer named `W`.
 */
export function weightAccess(fmt, unpack, W = 'W') {
  if (fmt === 'f32') return `fn wrow(base: u32, k: u32) -> vec4<f32> { return ${W}[base + k]; }`;
  if (fmt === 'f16x2') {
    return `fn wrow(base: u32, k: u32) -> vec4<f32> {
  let i = base + 2u * k;
  return vec4<f32>(unpack2x16float(${W}[i]), unpack2x16float(${W}[i + 1u]));
}`;
  }
  if (fmt !== 'i8x4') throw new Error(`unknown weight format '${fmt}'`);
  if (unpack === 'builtin') return `fn wrow(base: u32, k: u32) -> vec4<f32> { return vec4<f32>(unpack4xI8(${W}[base + k])); }`;
  if (unpack === 'shift') {
    return `fn wrow(base: u32, k: u32) -> vec4<f32> {
  return vec4<f32>(vec4<i32>(vec4<u32>(${W}[base + k]) << vec4<u32>(24u, 16u, 8u, 0u)) >> vec4<u32>(24u));
}`;
  }
  throw new Error(`unknown unpack mode '${unpack}'`);
}

/** WGSL function `expert_of(m)`: the weight block of slot row m = 3 * token + slot. */
export const expertOfWgsl = /* wgsl */ `
fn expert_of(m: u32) -> u32 {
  let slot = m % 3u;
  if (slot == 0u) { return p.shared_expert; }
  return RT[(m / 3u) * ${ROUTE_STRIDE}u + slot - 1u];
}`;

const ACTIVATIONS = {
  none: '',
  relu: 'y = max(y, vec4<f32>(0.0));',
  sigmoid: 'y = 1.0 / (1.0 + exp(-y));',
  gelu_erf: 'y = vec4<f32>(gelu_erf(y.x), gelu_erf(y.y), gelu_erf(y.z), gelu_erf(y.w));',
};

export const matmul = defineKernel({
  name: 'matmul',
  defaults: {
    FMT: 'i8x4', UNPACK: 'builtin', SCALE: true, BIAS: false, ACT: 'none', SWIGLU: false, EPI: 'none', EXPERT: false,
  },
  params: [
    ['M', 'u32'], ['x_stride4', 'u32'], ['x_off4', 'u32'], ['y_stride4', 'u32'],
    ['y_off4', 'u32'], ['w_off', 'u32'], ['s_off4', 'u32'], ['b_off4', 'u32'],
    ['z_res4', 'u32'], ['z_reg4', 'u32'], ['n_reg', 'u32'], ['shared_expert', 'u32'],
  ],
  bindings: (d) => [
    ['X', 'read', 'array<vec4<f32>>'],
    ['W', 'read', weightType(d.FMT)],
    ...(d.SCALE || d.BIAS ? [['V', 'read', 'array<vec4<f32>>']] : []),
    ['Y', 'read_write', 'array<vec4<f32>>'],
    ...(d.EPI === 'scale_residual' ? [['Z', 'read', 'array<vec4<f32>>']] : []),
    ...(d.EXPERT ? [['RT', 'read', 'array<u32>']] : []),
  ],
  body: (d) => {
    if (!(d.ACT in ACTIVATIONS)) throw new Error(`matmul: unknown ACT '${d.ACT}'`);
    if (!['none', 'residual', 'scale_residual'].includes(d.EPI)) throw new Error(`matmul: unknown EPI '${d.EPI}'`);
    const rows = d.SWIGLU ? [0, 1, 2, 3, 4, 5, 6, 7] : [0, 1, 2, 3];
    const WS = weightStride(d.FMT);
    const dots = (from) => `vec4<f32>(${[0, 1, 2, 3].map((i) => `dot(wrow(w${from + i}, k), xv)`).join(', ')})`;
    return /* wgsl */ `
override K4: u32;   // input features / 4
override R: u32;    // weight rows per block

${weightAccess(d.FMT, d.UNPACK)}
${d.EXPERT ? expertOfWgsl : ''}
${d.ACT === 'gelu_erf' ? erfWgsl : ''}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let tile = gid.x;
  let m = gid.y;
  let r0 = tile * 4u;
  let out_rows = ${d.SWIGLU ? 'R / 2u' : 'R'};
  if (r0 >= out_rows || m >= p.M) { return; }
  let ws = ${WS};
${d.EXPERT
    ? '  let block = expert_of(m);\n  let wb = p.w_off + block * R * ws;\n  let sb = p.s_off4 + block * (R / 4u);'
    : '  let wb = p.w_off;\n  let sb = p.s_off4;'}
  let xb = m * p.x_stride4 + p.x_off4;
  let w0 = wb + r0 * ws;
${rows.slice(1).map((i) => `  let w${i} = ${i === 4 ? 'w0 + (R / 2u) * ws' : `w${i - 1} + ws`};`).join('\n')}
  var acc = vec4<f32>(0.0);
${d.SWIGLU ? '  var gacc = vec4<f32>(0.0);' : ''}
  for (var k = 0u; k < K4; k++) {
    let xv = X[xb + k];
    acc += ${dots(0)};
${d.SWIGLU ? `    gacc += ${dots(4)};` : ''}
  }
  var y = acc;
${d.SCALE ? '  y *= V[sb + tile];' : ''}
${d.BIAS ? '  y += V[p.b_off4 + tile];' : ''}
${d.SWIGLU ? `  var g = gacc;
${d.SCALE ? '  g *= V[sb + R / 8u + tile];' : ''}
${d.BIAS ? '  g += V[p.b_off4 + R / 8u + tile];' : ''}
  y = (g / (1.0 + exp(-g))) * y;       // silu(gate) * value` : ''}
  ${ACTIVATIONS[d.ACT]}
  let o = m * p.y_stride4 + p.y_off4 + tile;
${d.EPI === 'residual' ? '  y += Y[o];' : ''}
${d.EPI === 'scale_residual' ? '  y = y * Z[select(p.z_res4, p.z_reg4, m < p.n_reg) + tile] + Y[o];' : ''}
  Y[o] = y;
}
`;
  },
});

/**
 * createOp spec for one matmul: Y[M, R] = f(X[M, K] W^T). `V` carries the row scales (int8
 * weights) and the bias; offsets go in `params` (w_off, s_off4, b_off4, x_off4, y_off4, ...).
 */
export function matmulSpec({
  label, fmt = 'i8x4', K, R, M, X, W, V = null, Y, Z = null, RT = null,
  bias = false, act = 'none', swiglu = false, epi = 'none', expert = false, params = {},
}) {
  if (K % 4 || R % (swiglu ? 8 : 4)) throw new Error(`${label}: matmul needs K and R in multiples of 4 (K = ${K}, R = ${R})`);
  const scale = fmt === 'i8x4';
  const out = swiglu ? R / 2 : R;
  const buffers = { X, W, Y };
  if (scale || bias) buffers.V = V;
  if (epi === 'scale_residual') buffers.Z = Z;
  if (expert) buffers.RT = RT;
  return {
    label,
    defines: { FMT: fmt, SCALE: scale, BIAS: bias, ACT: act, SWIGLU: swiglu, EPI: epi, EXPERT: expert },
    overrides: { K4: K / 4, R },
    params: { M, x_stride4: K / 4, y_stride4: out / 4, ...params },
    buffers,
    dispatch: [Math.ceil(out / 32), Math.ceil(M / 8)],
  };
}
