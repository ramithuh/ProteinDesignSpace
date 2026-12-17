// Attention kernels.
//
//   rope_apply      ESM-2 rotary embedding on q and k in place, with the q scaling folded in
//   pair_bias_attn  one invocation per (query, head): scores, optional pair-bias table lookup,
//                   online softmax, weighted sum of v, optional sigmoid gate. No N x N score
//                   buffer is ever materialized.
//
// pair_bias_attn serves both models:
//   IDPFold2  BIAS = 'table', GATE = true:  softmax_j(q_i . k_j * scale + T[u(i, j), layer, h]),
//             output gated by sigmoid(g). u = U[i - n_reg, j - n_reg] for residue pairs and the
//             register row for any pair that touches a register.
//   ESM-2     BIAS = 'none', GATE = false:  softmax_j(q_i . k_j) with q pre-scaled by rope_apply.
//
// HEAD_DIM is a template parameter because local array sizes must be constant expressions.
// Offsets and strides ending in 4 are in vec4<f32> units.

import { defineKernel } from '../kernel.js';

export const ropeApply = defineKernel({
  name: 'rope_apply',
  defaults: { HEAD_DIM: 64 },
  params: [
    ['T', 'u32'], ['heads', 'u32'], ['stride4', 'u32'], ['q_off4', 'u32'],
    ['k_off4', 'u32'], ['q_scale', 'f32'],
  ],
  bindings: () => [
    ['ROT', 'read', 'array<vec4<f32>>'],     // [T][cos (HEAD_DIM / 2), sin (HEAD_DIM / 2)]
    ['Y', 'read_write', 'array<vec4<f32>>'],
  ],
  body: (d) => {
    if (d.HEAD_DIM % 8) throw new Error('rope_apply: HEAD_DIM must be a multiple of 8');
    return /* wgsl */ `
const HALF4 = ${d.HEAD_DIM / 8}u;   // vec4s in half a head

// z * cos + rotate_half(z) * sin with rotate_half([z1, z2]) = [-z2, z1]
fn rotate(base: u32, rot: u32, scale: f32) {
  for (var d = 0u; d < HALF4; d++) {
    let c = ROT[rot + d];
    let s = ROT[rot + HALF4 + d];
    let z1 = Y[base + d];
    let z2 = Y[base + HALF4 + d];
    Y[base + d] = (z1 * c - z2 * s) * scale;
    Y[base + HALF4 + d] = (z2 * c + z1 * s) * scale;
  }
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let pos = gid.x;
  let h = gid.y;
  if (pos >= p.T || h >= p.heads) { return; }
  let rot = pos * 2u * HALF4;
  let head = h * 2u * HALF4;
  rotate(pos * p.stride4 + p.q_off4 + head, rot, p.q_scale);
  rotate(pos * p.stride4 + p.k_off4 + head, rot, 1.0);
}
`;
  },
});

export const pairBiasAttn = defineKernel({
  name: 'pair_bias_attn',
  defaults: { HEAD_DIM: 64, BIAS: 'none', GATE: false },
  params: [
    ['N', 'u32'], ['heads', 'u32'], ['stride4', 'u32'], ['q_off4', 'u32'],
    ['k_off4', 'u32'], ['v_off4', 'u32'], ['g_off4', 'u32'], ['o_stride4', 'u32'],
    ['scale', 'f32'], ['n_reg', 'u32'], ['L', 'u32'], ['bias_stride', 'u32'],
    ['bias_off', 'u32'], ['reg_row', 'u32'],
  ],
  bindings: (d) => [
    ['QKV', 'read', 'array<vec4<f32>>'],
    ...(d.BIAS === 'table' ? [['T', 'read', 'array<f32>'], ['U', 'read', 'array<u32>']] : []),
    ['O', 'read_write', 'array<vec4<f32>>'],
  ],
  body: (d) => {
    if (d.HEAD_DIM % 4) throw new Error('pair_bias_attn: HEAD_DIM must be a multiple of 4');
    if (d.BIAS !== 'none' && d.BIAS !== 'table') throw new Error(`pair_bias_attn: unknown BIAS '${d.BIAS}'`);
    return /* wgsl */ `
const HD4 = ${d.HEAD_DIM / 4}u;

@compute @workgroup_size(8, 4)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  let h = gid.y;
  if (i >= p.N || h >= p.heads) { return; }
  let head = h * HD4;
  var q: array<vec4<f32>, HD4>;
  let qb = i * p.stride4 + p.q_off4 + head;
  for (var d = 0u; d < HD4; d++) { q[d] = QKV[qb + d]; }
${d.BIAS === 'table' ? `  let i_reg = i < p.n_reg;
  let urow = (i - p.n_reg) * p.L;
  let tcol = p.bias_off + h;` : ''}

  var mx = -3.4028234e38;
  var z = 0.0;
  var acc: array<vec4<f32>, HD4>;
  for (var j = 0u; j < p.N; j++) {
    let kb = j * p.stride4 + p.k_off4 + head;
    var sv = vec4<f32>(0.0);
    for (var d = 0u; d < HD4; d++) { sv += q[d] * QKV[kb + d]; }
    var s = ((sv.x + sv.y) + (sv.z + sv.w)) * p.scale;
${d.BIAS === 'table' ? `    var u = p.reg_row;
    if (!i_reg && j >= p.n_reg) { u = U[urow + (j - p.n_reg)]; }
    s += T[u * p.bias_stride + tcol];` : ''}
    if (s > mx) {
      // new running maximum: rescale what has been accumulated so far
      let f = exp(mx - s);
      z *= f;
      for (var d = 0u; d < HD4; d++) { acc[d] *= f; }
      mx = s;
    }
    let w = exp(s - mx);
    z += w;
    let vb = j * p.stride4 + p.v_off4 + head;
    for (var d = 0u; d < HD4; d++) { acc[d] += w * QKV[vb + d]; }
  }

  let inv = 1.0 / z;
  let ob = i * p.o_stride4 + head;
${d.GATE ? '  let gb = i * p.stride4 + p.g_off4 + head;' : ''}
  for (var d = 0u; d < HD4; d++) {
    O[ob + d] = ${d.GATE ? '(1.0 / (1.0 + exp(-QKV[gb + d]))) * (acc[d] * inv)' : 'acc[d] * inv'};
  }
}
`;
  },
});
