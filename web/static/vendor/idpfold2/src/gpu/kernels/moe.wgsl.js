// Mixture-of-experts transition of one IDPFold2 layer, in three dispatches:
//
//   moe_route_adaln   per token: router softmax, top-2, normalized weights -> RT; and the AdaLN
//                     inputs of its three expert evaluations -> H[3 * token + slot]
//                     (slot 0 = shared expert, slots 1 and 2 = the routed experts e1, e2)
//   matmul (EXPERT, SWIGLU)   A[m] = swiglu(W_up[expert_of(m)] H[m]), see matmul.wgsl.js
//   moe_down_combine  X[i] += (z_s E_s + 2 omega_i (z_e1 E_e1 + z_e2 E_e2)) / 3,  E = W_down[..] A[..]
//
// omega_i reproduces upstream's indexing literally. binned_scatter does
// `index_select(expert_weights, 0, indices)` with the TOKEN index into the flattened [N, 2]
// normalized-weight array, so both routed experts of token i are scaled by
//
//   omega_i = weights.flatten()[i] = weight of token (i >> 1), slot (i & 1)
//
// and not by token i's own two weights. The checkpoint was trained with it. That lookup crosses
// tokens, which is why the weights are applied in moe_down_combine, after every token's RT row
// has been written by the routing dispatch.
//
// Route table row (ROUTE_STRIDE u32 per token): e1, e2, w1, w2 (f32 bits), p[0..4] (f32 bits).
//
// Conditioning table CT, in vec4 units from the layer's base (residue rows use ct_res4, register
// rows ct_reg4): module * 3 * d4 + kind * d4, module = weight block + 1 (0 is the attention
// block, the shared expert is block 5), kind 0 = gamma, 1 = beta, 2 = z.

import { defineKernel } from '../kernel.js';
import { rowStatsWgsl } from './norms.wgsl.js';
import { ROUTE_STRIDE, expertOfWgsl, weightAccess, weightStride, weightType } from './matmul.wgsl.js';

export { ROUTE_STRIDE };

export const moeRouteAdaln = defineKernel({
  name: 'moe_route_adaln',
  defaults: { EXPERTS: 5 },
  params: [
    ['N', 'u32'], ['d4', 'u32'], ['n_reg', 'u32'], ['r_off4', 'u32'],
    ['ct_res4', 'u32'], ['ct_reg4', 'u32'], ['shared_expert', 'u32'],
  ],
  bindings: () => [
    ['X', 'read', 'array<vec4<f32>>'],
    ['V', 'read', 'array<vec4<f32>>'],        // router weight rows at r_off4, d4 vec4s each
    ['CT', 'read', 'array<vec4<f32>>'],
    ['RT', 'read_write', 'array<u32>'],
    ['H', 'read_write', 'array<vec4<f32>>'],
  ],
  body: (d) => /* wgsl */ `
const E = ${d.EXPERTS}u;
${rowStatsWgsl('row_stats', 'X')}

@compute @workgroup_size(16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= p.N) { return; }
  let d4 = p.d4;
  let xb = i * d4;

  // router: softmax(W_r x) on the raw tokens
  var prob: array<f32, E>;
  var mx = -3.4028234e38;
  for (var e = 0u; e < E; e++) {
    let wb = p.r_off4 + e * d4;
    var acc = vec4<f32>(0.0);
    for (var k = 0u; k < d4; k++) { acc += V[wb + k] * X[xb + k]; }
    prob[e] = (acc.x + acc.y) + (acc.z + acc.w);
    mx = max(mx, prob[e]);
  }
  var sum = 0.0;
  for (var e = 0u; e < E; e++) {
    prob[e] = exp(prob[e] - mx);
    sum += prob[e];
  }
  for (var e = 0u; e < E; e++) { prob[e] /= sum; }

  // top-2 on the probabilities; ties go to the lowest index, as torch.topk does here
  var e1 = 0u;
  for (var e = 1u; e < E; e++) { if (prob[e] > prob[e1]) { e1 = e; } }
  var e2 = select(0u, 1u, e1 == 0u);
  for (var e = 0u; e < E; e++) { if (e != e1 && prob[e] > prob[e2]) { e2 = e; } }
  let p1 = prob[e1];
  let p2 = prob[e2];
  let rb = i * ${ROUTE_STRIDE}u;
  RT[rb] = e1;
  RT[rb + 1u] = e2;
  RT[rb + 2u] = bitcast<u32>(p1 / (p1 + p2));
  RT[rb + 3u] = bitcast<u32>(p2 / (p1 + p2));
  for (var e = 0u; e < E; e++) { RT[rb + 4u + e] = bitcast<u32>(prob[e]); }

  // AdaLN inputs: LN0(x) is shared by the three experts
  let st = row_stats(xb, d4);
  let ct = select(p.ct_res4, p.ct_reg4, i < p.n_reg);
  let gs = ct + (p.shared_expert + 1u) * 3u * d4;
  let g1 = ct + (e1 + 1u) * 3u * d4;
  let g2 = ct + (e2 + 1u) * 3u * d4;
  let hb = i * 3u * d4;
  for (var k = 0u; k < d4; k++) {
    let n = (X[xb + k] - st.x) * st.y;
    H[hb + k] = n * CT[gs + k] + CT[gs + d4 + k];
    H[hb + d4 + k] = n * CT[g1 + k] + CT[g1 + d4 + k];
    H[hb + 2u * d4 + k] = n * CT[g2 + k] + CT[g2 + d4 + k];
  }
}
`,
});

export const moeDownCombine = defineKernel({
  name: 'moe_down_combine',
  defaults: { FMT: 'i8x4', UNPACK: 'builtin' },
  params: [
    ['N', 'u32'], ['n_reg', 'u32'], ['w_off', 'u32'], ['s_off4', 'u32'],
    ['ct_res4', 'u32'], ['ct_reg4', 'u32'], ['shared_expert', 'u32'],
  ],
  bindings: (d) => [
    ['A', 'read', 'array<vec4<f32>>'],        // [3N, K]
    ['W', 'read', weightType(d.FMT)],         // (experts + 1) blocks of [R, K]
    ['V', 'read', 'array<vec4<f32>>'],        // row scales of every block at s_off4
    ['CT', 'read', 'array<vec4<f32>>'],
    ['RT', 'read', 'array<u32>'],
    ['X', 'read_write', 'array<vec4<f32>>'],  // [N, R], updated in place
  ],
  body: (d) => /* wgsl */ `
override K4: u32;   // hidden features / 4
override R: u32;    // token features

${weightAccess(d.FMT, d.UNPACK)}
${expertOfWgsl}

// 4 output columns of one slot row: z * (s * (W_down[block] a))
fn slot_out(m: u32, tile: u32, ct: u32) -> vec4<f32> {
  let ws = ${weightStride(d.FMT)};
  let block = expert_of(m);
  let w0 = p.w_off + (block * R + tile * 4u) * ws;
  let w1 = w0 + ws;
  let w2 = w1 + ws;
  let w3 = w2 + ws;
  let ab = m * K4;
  var acc = vec4<f32>(0.0);
  for (var k = 0u; k < K4; k++) {
    let a = A[ab + k];
    acc += vec4<f32>(dot(wrow(w0, k), a), dot(wrow(w1, k), a), dot(wrow(w2, k), a), dot(wrow(w3, k), a));
  }
  let y = acc * V[p.s_off4 + block * (R / 4u) + tile];
  return y * CT[ct + ((block + 1u) * 3u + 2u) * (R / 4u) + tile];
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let tile = gid.x;
  let i = gid.y;
  if (tile * 4u >= R || i >= p.N) { return; }
  let ct = select(p.ct_res4, p.ct_reg4, i < p.n_reg);
  // upstream: expert_weights.flatten()[i], the weight of token i >> 1, slot i & 1
  let omega = bitcast<f32>(RT[(i >> 1u) * ${ROUTE_STRIDE}u + 2u + (i & 1u)]);
  let shared_out = slot_out(3u * i, tile, ct);
  let routed = omega * slot_out(3u * i + 1u, tile, ct) + omega * slot_out(3u * i + 2u, tile, ct);
  let o = i * (R / 4u) + tile;
  X[o] = X[o] + (shared_out + routed * 2.0) / 3.0;
}
`,
});
