/**
 * WGSL generators for the PALM LightAttention head
 * (`src/helpers/pytorch/light_attention.py:139-243`).
 *
 * `convolutionSource` is the uniform-parameterised 1D convolution of
 * `evodiff/webgpu/shaders.js:40` — `[CI, KW, CO]` weight layout flattened to
 * `[CI*KW, CO]`, symmetric `KW/2` zero padding, F32 / F16 (core `unpack2x16float`
 * or native `f16`) / packed 4xI8 `u32` with `scale[co]` — extended with the batch
 * index so variable-length sequences never bleed across batch boundaries and
 * padded input positions are zeroed per upstream `LA_custom_collate`.
 *
 * Zero npm dependencies and zero Node built-ins.
 */
import {
  PARAMS,
  NEG_INF,
  decl,
  uniformDecl,
  weightType,
  weightFn,
  f16Prelude,
  SIGMOID_FN,
} from "./esm2-shaders.js";

/** Upstream's fill before the attention softmax and the reduction softmax. */
export const MASK_FILL = "-1e9";
export const BATCHNORM_EPS = 1e-5;

/** Reduction-mode ids shared with the engine; `flags` of `reduceSource`. */
export const REDUCTION_IDS = {
  weighted_mean_three: 0,
  weighted_mean_two: 1,
  weighted_mean: 2,
  max: 3,
  mean: 4,
  sum: 5,
};

/**
 * `[batch, len, dim]` -> `[batch, dim, len]`, zeroing padded positions.
 *
 * `LA_custom_collate` hands `LightAttentionModule` a `[B, H, T]` tensor; this is
 * the one permute the whole head needs, and its output is the `padded_input` trace.
 *
 * len = T, dim = channels, flags&1 = mask present.
 */
export function permuteSource() {
  return `${PARAMS}${decl(0, "x")}${decl(1, "mask", "i32")}${decl(2, "y", "f32", true)}${uniformDecl(3)}
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) g:vec3<u32>) {
  let i = g.x + g.y * p.stride;
  if (i >= p.batch * p.len * p.dim) { return; }
  let b = i / (p.len * p.dim);
  let rem = i % (p.len * p.dim);
  let t = rem / p.dim;
  let c = rem % p.dim;
  var v = x[i];
  if ((p.flags & 1u) != 0u && mask[b*p.len + t] == 0) { v = 0.0; }
  y[(b*p.dim + c)*p.len + t] = v;
}`;
}

/**
 * Batched Conv1d over `[B, CI, T]` with the exported `[CI*KW, CO]` weight layout
 * (row `ci*KW + kw`, column `co`) and symmetric `padding = floor(KW/2)`, writing
 * `[B, CO, T]`.
 *
 * len = T, dim = CI, outDim = CO, kernel = KW, flags&1 = zero masked input positions.
 * Workgroup tile: 8 output positions x 32 output channels, K-blocked by 32.
 */
export function convolutionSource(dtype = "F32", useF16 = false) {
  return `${f16Prelude(dtype, useF16)}${PARAMS}${decl(0, "x")}${decl(1, "w", weightType(dtype, useF16))}${decl(2, "bias")}${decl(3, "wscale")}${decl(4, "mask", "i32")}${decl(5, "y", "f32", true)}${uniformDecl(6)}
${weightFn(dtype, useF16)}
var<workgroup> tileA : array<f32, 256>;
var<workgroup> tileB : array<f32, 1024>;
@compute @workgroup_size(8,8) fn main(@builtin(local_invocation_id) t:vec3<u32>,
                                      @builtin(workgroup_id) g:vec3<u32>) {
  let tid = t.y*8u + t.x;
  let row = g.y*8u + t.y;
  let col = g.x*32u + t.x*4u;
  let b = g.z;
  let kw = p.kernel;
  let pad = kw / 2u;
  let K = p.dim * kw;
  let xbase = b * p.dim * p.len;
  var acc = vec4<f32>(0.0);
  for (var start = 0u; start < K; start += 32u) {
    for (var j = tid; j < 256u; j += 64u) {
      let r = g.y*8u + j/32u;
      let k = start + j%32u;
      var v = 0.0;
      if (r < p.len && k < K) {
        let pos = i32(r) + i32(k % kw) - i32(pad);
        if (pos >= 0 && pos < i32(p.len)) {
          v = x[xbase + (k / kw)*p.len + u32(pos)];
          if ((p.flags & 1u) != 0u && mask[b*p.len + u32(pos)] == 0) { v = 0.0; }
        }
      }
      tileA[j] = v;
    }
    for (var j = tid; j < 1024u; j += 64u) {
      let k = start + j/32u;
      let o = g.x*32u + j%32u;
      var v = 0.0;
      if (k < K && o < p.outDim) { v = weight(k*p.outDim + o, o); }
      tileB[j] = v;
    }
    workgroupBarrier();
    for (var k = 0u; k < 32u; k++) {
      let a = tileA[t.y*32u + k];
      let idx = k*32u + t.x*4u;
      acc += a * vec4<f32>(tileB[idx], tileB[idx+1u], tileB[idx+2u], tileB[idx+3u]);
    }
    workgroupBarrier();
  }
  if (row < p.len) {
    for (var j = 0u; j < 4u; j++) {
      if (col + j < p.outDim) {
        y[(b*p.outDim + col + j)*p.len + row] = acc[j] + bias[col + j];
      }
    }
  }
}`;
}

/**
 * `a.masked_fill(mask[:, None, :] == False, -1e9)` materialised over `[B, CO, T]`,
 * which upstream computes before the attention softmax (trace parity only).
 */
export function maskFillSource() {
  return `${PARAMS}${decl(0, "x")}${decl(1, "mask", "i32")}${decl(2, "y", "f32", true)}${uniformDecl(3)}
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) g:vec3<u32>) {
  let i = g.x + g.y * p.stride;
  if (i >= p.batch * p.outDim * p.len) { return; }
  let b = i / (p.outDim * p.len);
  let t = i % p.len;
  let live = (p.flags & 1u) == 0u || mask[b*p.len + t] != 0;
  y[i] = select(${MASK_FILL}, x[i], live);
}`;
}

/**
 * `softmax(masked_fill(a, -1e9), dim=-1)` over T, independently per `(batch, channel)`.
 * One workgroup per `(batch, channel)` row of `[B, CO, T]`.
 *
 * len = T, outDim = CO, flags&1 = mask present.
 */
export function maskedSoftmaxSource() {
  return `${PARAMS}${decl(0, "x")}${decl(1, "mask", "i32")}${decl(2, "y", "f32", true)}${uniformDecl(3)}
var<workgroup> red : array<f32, 256>;
@compute @workgroup_size(256) fn main(@builtin(local_invocation_index) j:u32,
                                      @builtin(workgroup_id) g:vec3<u32>) {
  let b = g.y;
  let off = (b*p.outDim + g.x) * p.len;
  let masked = (p.flags & 1u) != 0u;
  var m = ${NEG_INF};
  for (var t = j; t < p.len; t += 256u) {
    let live = !masked || mask[b*p.len + t] != 0;
    m = max(m, select(${MASK_FILL}, x[off + t], live));
  }
  red[j] = m;
  workgroupBarrier();
  for (var n = 128u; n > 0u; n /= 2u) { if (j < n) { red[j] = max(red[j], red[j+n]); } workgroupBarrier(); }
  m = red[0];
  var s = 0.0;
  for (var t = j; t < p.len; t += 256u) {
    let live = !masked || mask[b*p.len + t] != 0;
    s += exp(select(${MASK_FILL}, x[off + t], live) - m);
  }
  workgroupBarrier();
  red[j] = s;
  workgroupBarrier();
  for (var n = 128u; n > 0u; n /= 2u) { if (j < n) { red[j] += red[j+n]; } workgroupBarrier(); }
  let den = red[0];
  for (var t = j; t < p.len; t += 256u) {
    let live = !masked || mask[b*p.len + t] != 0;
    y[off + t] = exp(select(${MASK_FILL}, x[off + t], live) - m) / den;
  }
}`;
}

/**
 * `(o * softmax(a)).permute(0, 2, 1)`: `[B, CO, T]` x `[B, CO, T]` -> `[B, T, CO]`,
 * the `[B*T, CO]` row block the post-attention MLP consumes.
 */
export function applyAttentionSource() {
  return `${PARAMS}${decl(0, "o")}${decl(1, "a")}${decl(2, "y", "f32", true)}${uniformDecl(3)}
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) g:vec3<u32>) {
  let i = g.x + g.y * p.stride;
  if (i >= p.batch * p.outDim * p.len) { return; }
  let b = i / (p.outDim * p.len);
  let rem = i % (p.outDim * p.len);
  let c = rem / p.len;
  let t = rem % p.len;
  y[(b*p.len + t)*p.outDim + c] = o[i] * a[i];
}`;
}

export function reluSource() {
  return `${PARAMS}${decl(0, "x")}${decl(1, "y", "f32", true)}${uniformDecl(2)}
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) g:vec3<u32>) {
  let i = g.x + g.y * p.stride;
  if (i < p.len) { y[i] = max(x[i], 0.0); }
}`;
}

/**
 * `BatchNorm1d(C)` in eval mode over `[rows, dim]`:
 * `(x - running_mean) / sqrt(running_var + eps) * weight + bias`.
 *
 * len = rows, dim = channels, eps = 1e-5.
 */
export function batchNormSource() {
  return `${PARAMS}${decl(0, "x")}${decl(1, "w")}${decl(2, "b")}${decl(3, "mean")}${decl(4, "variance")}${decl(5, "y", "f32", true)}${uniformDecl(6)}
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) g:vec3<u32>) {
  let i = g.x + g.y * p.stride;
  if (i >= p.len * p.dim) { return; }
  let c = i % p.dim;
  let scale = w[c] * inverseSqrt(variance[c] + p.eps);
  y[i] = (x[i] - mean[c]) * scale + b[c];
}`;
}

/**
 * `output_dim > 1` is averaged to one logit per row before the reduction; for the
 * published `output_dim = 1` heads this is a straight copy.
 *
 * len = rows, dim = output_dim.
 */
export function logitMeanSource() {
  return `${PARAMS}${decl(0, "x")}${decl(1, "y", "f32", true)}${uniformDecl(2)}
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) g:vec3<u32>) {
  let r = g.x + g.y * p.stride;
  if (r >= p.len) { return; }
  var s = 0.0;
  for (var j = 0u; j < p.dim; j++) { s += x[r*p.dim + j]; }
  y[r] = select(s, s / f32(p.dim), p.dim > 1u);
}`;
}

/**
 * Every reduction branch of upstream `forward`, one workgroup per batch item.
 *
 * `weighted_mean_three` softmaxes the PRE-sigmoid logits divided by
 * `temperature.clamp(min=0.01)` and weights the POST-sigmoid probabilities — two
 * different tensors. `weighted_mean` instead softmaxes the post-sigmoid values;
 * `max` masks probabilities to 0 and max-pools; `mean` is a `nanmean` over live
 * positions; `sum` reports PRE-sigmoid logits and sigmoids their sum.
 *
 * len = T, flags&7 = reduction id, flags&8 = mask present, alpha = temperature,
 * beta = the padding fill `mean` reports (NaN; WGSL cannot const-evaluate one).
 */
export function reduceSource() {
  return `${PARAMS}${SIGMOID_FN}${decl(0, "logits")}${decl(1, "mask", "i32")}${decl(2, "residueProbs", "f32", true)}${decl(3, "seqScore", "f32", true)}${uniformDecl(4)}
var<workgroup> red : array<f32, 256>;
fn live(b:u32, t:u32)->bool { return (p.flags & 8u) == 0u || mask[b*p.len + t] != 0; }
@compute @workgroup_size(256) fn main(@builtin(local_invocation_index) j:u32,
                                      @builtin(workgroup_id) g:vec3<u32>) {
  let b = g.x;
  let off = b * p.len;
  let mode = p.flags & 7u;
  if (mode == 5u) {
    var s = 0.0;
    for (var t = j; t < p.len; t += 256u) {
      let v = select(0.0, logits[off + t], live(b, t));
      residueProbs[off + t] = v;
      s += v;
    }
    red[j] = s;
    workgroupBarrier();
    for (var n = 128u; n > 0u; n /= 2u) { if (j < n) { red[j] += red[j+n]; } workgroupBarrier(); }
    if (j == 0u) { seqScore[b] = sigmoid(red[0]); }
    return;
  }
  for (var t = j; t < p.len; t += 256u) { residueProbs[off + t] = sigmoid(logits[off + t]); }
  workgroupBarrier();
  if (mode == 3u) {
    var best = ${NEG_INF};
    for (var t = j; t < p.len; t += 256u) {
      if (!live(b, t)) { residueProbs[off + t] = 0.0; }
      best = max(best, residueProbs[off + t]);
    }
    red[j] = best;
    workgroupBarrier();
    for (var n = 128u; n > 0u; n /= 2u) { if (j < n) { red[j] = max(red[j], red[j+n]); } workgroupBarrier(); }
    if (j == 0u) { seqScore[b] = red[0]; }
    return;
  }
  if (mode == 4u) {
    var s = 0.0;
    var n = 0.0;
    for (var t = j; t < p.len; t += 256u) {
      if (live(b, t)) { s += residueProbs[off + t]; n += 1.0; }
      else { residueProbs[off + t] = p.beta; }
    }
    red[j] = s;
    workgroupBarrier();
    for (var m = 128u; m > 0u; m /= 2u) { if (j < m) { red[j] += red[j+m]; } workgroupBarrier(); }
    let total = red[0];
    workgroupBarrier();
    red[j] = n;
    workgroupBarrier();
    for (var m = 128u; m > 0u; m /= 2u) { if (j < m) { red[j] += red[j+m]; } workgroupBarrier(); }
    if (j == 0u) { seqScore[b] = total / red[0]; }
    return;
  }
  // weighted_mean_three (0), weighted_mean_two (1), weighted_mean (2)
  let scale = select(1.0, max(p.alpha, 0.01), mode == 0u);
  var m = ${NEG_INF};
  for (var t = j; t < p.len; t += 256u) {
    let src = select(logits[off + t], residueProbs[off + t], mode == 2u);
    m = max(m, select(${MASK_FILL}, src, live(b, t)) / scale);
  }
  red[j] = m;
  workgroupBarrier();
  for (var n = 128u; n > 0u; n /= 2u) { if (j < n) { red[j] = max(red[j], red[j+n]); } workgroupBarrier(); }
  m = red[0];
  var s = 0.0;
  for (var t = j; t < p.len; t += 256u) {
    let src = select(logits[off + t], residueProbs[off + t], mode == 2u);
    s += exp(select(${MASK_FILL}, src, live(b, t)) / scale - m);
  }
  workgroupBarrier();
  red[j] = s;
  workgroupBarrier();
  for (var n = 128u; n > 0u; n /= 2u) { if (j < n) { red[j] += red[j+n]; } workgroupBarrier(); }
  let den = red[0];
  var acc = 0.0;
  for (var t = j; t < p.len; t += 256u) {
    let src = select(logits[off + t], residueProbs[off + t], mode == 2u);
    acc += residueProbs[off + t] * exp(select(${MASK_FILL}, src, live(b, t)) / scale - m) / den;
  }
  workgroupBarrier();
  red[j] = acc;
  workgroupBarrier();
  for (var n = 128u; n > 0u; n /= 2u) { if (j < n) { red[j] += red[j+n]; } workgroupBarrier(); }
  if (j == 0u) { seqScore[b] = select(min(red[0], 1.0), red[0], mode == 2u); }
}`;
}

/**
 * OneHot 20-AA encoding of a padded residue-index grid (`-1` = padding), so the
 * `PALM_NNK_OH` embedder also runs as a WGSL kernel rather than a CPU memcpy.
 *
 * len = T, dim = 20.
 */
export function oneHotSource() {
  return `${PARAMS}${decl(0, "indices", "i32")}${decl(1, "y", "f32", true)}${uniformDecl(2)}
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) g:vec3<u32>) {
  let i = g.x + g.y * p.stride;
  if (i >= p.batch * p.len * p.dim) { return; }
  let r = i / p.dim;
  let d = i % p.dim;
  y[i] = select(0.0, 1.0, indices[r] == i32(d));
}`;
}
