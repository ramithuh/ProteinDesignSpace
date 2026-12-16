/**
 * WGSL generators for the reusable MIT `esm2-webgpu` backbone.
 *
 * Every kernel is uniform-parameterised (the `Params` block below) rather than
 * specialised per shape, so one pipeline per (kernel, storage dtype) covers every
 * sequence length, batch size and checkpoint — `8M / 35M / 150M / 650M` run the
 * identical WGSL with no hardcoded layer, width or head counts.
 *
 * Storage precisions are F32, F16 (core `unpack2x16float` or native `shader-f16`)
 * and packed 4xI8 `u32` with a per-output-row F32 `scale`; accumulation and all
 * activations stay F32 in every variant.
 *
 * Zero npm dependencies and zero Node built-ins.
 */

/**
 * The single uniform block shared by every kernel. Field meanings are per-kernel
 * and documented at each generator; `PARAM_SLOTS` u32/f32 words are written by
 * `packParams` in the engine.
 */
export const PARAM_SLOTS = 12;
export const PARAMS = `struct Params {
  batch : u32,
  len : u32,
  dim : u32,
  outDim : u32,
  kernel : u32,
  heads : u32,
  stride : u32,
  flags : u32,
  eps : f32,
  scale : f32,
  alpha : f32,
  beta : f32,
};
`;

/** Lowest f32; used as the softmax identity so masked keys vanish exactly. */
export const NEG_INF = "-3.402823e38";

export const decl = (binding, name, type = "f32", rw = false) =>
  `@group(0) @binding(${binding}) var<storage,${rw ? "read_write" : "read"}> ${name}: array<${type}>;\n`;

export const uniformDecl = (binding) =>
  `@group(0) @binding(${binding}) var<uniform> p: Params;\n`;

/**
 * The exact-erf GELU of the original ESM repo, evaluated with Abramowitz-Stegun
 * 7.1.26 (|error| <= 1.5e-7) exactly as `evodiff/webgpu/shaders.js:10-14`.
 */
export const GELU_FN = `fn gelu(x:f32)->f32 {
  let z = abs(x) * 0.7071067811865476;
  let t = 1.0 / (1.0 + 0.3275911 * z);
  let e = 1.0 - (((((1.061405429*t - 1.453152027)*t) + 1.421413741)*t - 0.284496736)*t + 0.254829592)*t*exp(-z*z);
  return x * 0.5 * (1.0 + select(e, -e, x < 0.0));
}
`;

export const SIGMOID_FN = `fn sigmoid(z:f32)->f32 {
  return select(exp(z) / (1.0 + exp(z)), 1.0 / (1.0 + exp(-z)), z >= 0.0);
}
`;

/** Storage element type for a weight array at each precision. */
export function weightType(dtype, useF16) {
  if (dtype === "F32") return "f32";
  return dtype === "F16" && useF16 ? "f16" : "u32";
}

/**
 * `weight(i, o)` dequantises flat element `i` of a weight tensor, where `o` is the
 * output channel that owns the I8 scale (row of an `[O, I]` Linear, column `co` of a
 * `[CI*KW, CO]` Conv1d).
 */
export function weightFn(dtype, useF16) {
  const native = dtype === "F16" && useF16;
  const body =
    dtype === "F32"
      ? "return w[i];"
      : dtype === "F16"
        ? native
          ? "return f32(w[i]);"
          : "return unpack2x16float(w[i/2u])[i%2u];"
        : "let q = i32((w[i/4u] >> ((i%4u)*8u)) & 255u); return f32(select(q, q-256, q>=128)) * wscale[o];";
  return `fn weight(i:u32, o:u32)->f32 {${body}}\n`;
}

/** `enable f16;` must precede every other declaration in the module. */
export const f16Prelude = (dtype, useF16) =>
  dtype === "F16" && useF16 ? "enable f16;\n" : "";

/**
 * Per-sequence `token_dropout` denominator.
 *
 * `EsmEmbeddings.forward` divides by `1 - n_mask / src_lengths`. `EsmModel.forward`
 * never forwards `attention_mask`, so upstream's `src_lengths` is the PADDED width
 * shared by the whole batch; `flags & 1` selects the per-sequence
 * `attention_mask.sum(-1)` variant instead.
 *
 * len = padded width, kernel = mask_token_id, flags&1 = use attention_mask.
 * One workgroup per batch item; writes `factor[b]`.
 */
export function tokenStatsSource() {
  return `${PARAMS}${decl(0, "tokens", "i32")}${decl(1, "mask", "i32")}${decl(2, "factor", "f32", true)}${uniformDecl(3)}
var<workgroup> red : array<u32, 512>;
@compute @workgroup_size(256) fn main(@builtin(local_invocation_index) j:u32,
                                      @builtin(workgroup_id) g:vec3<u32>) {
  let b = g.x;
  var masked = 0u;
  var live = 0u;
  for (var t = j; t < p.len; t += 256u) {
    masked += select(0u, 1u, tokens[b*p.len + t] == i32(p.kernel));
    live += select(0u, 1u, mask[b*p.len + t] != 0);
  }
  red[j] = masked;
  red[256u + j] = live;
  workgroupBarrier();
  for (var n = 128u; n > 0u; n /= 2u) {
    if (j < n) {
      red[j] += red[j + n];
      red[256u + j] += red[256u + j + n];
    }
    workgroupBarrier();
  }
  if (j == 0u) {
    let src = select(p.len, red[256u], (p.flags & 1u) != 0u);
    factor[b] = 1.0 - f32(red[0]) / f32(src);
  }
}`;
}

/**
 * Embedding lookup with `masked_fill(input_ids == mask_token_id, 0.0)` followed by
 * the `token_dropout` rescale `* (1 - mask_ratio_train) / factor[b]`, which runs with
 * no `self.training` guard and therefore scales EVERY embedding (by 0.88 even when
 * no mask is present).
 *
 * len = padded width, dim = hidden size, kernel = mask_token_id,
 * scale = 1 - mask_ratio_train, flags&1 = zero padded rows (attention-mask variant),
 * flags&2 = token_dropout enabled.
 */
export function embeddingSource() {
  return `${PARAMS}${decl(0, "tokens", "i32")}${decl(1, "table")}${decl(2, "factor")}${decl(3, "mask", "i32")}${decl(4, "y", "f32", true)}${uniformDecl(5)}
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) g:vec3<u32>) {
  let i = g.x + g.y * p.stride;
  let total = p.batch * p.len * p.dim;
  if (i >= total) { return; }
  let r = i / p.dim;
  let d = i % p.dim;
  let b = r / p.len;
  let id = tokens[r];
  var v = select(table[u32(id)*p.dim + d], 0.0, id == i32(p.kernel));
  if ((p.flags & 2u) != 0u) { v = (v * p.scale) / factor[b]; }
  if ((p.flags & 1u) != 0u && mask[r] == 0) { v = 0.0; }
  y[i] = v;
}`;
}

/**
 * LayerNorm over `dim` trailing channels of each row.
 *
 * len = row count, dim = channels, stride = input row stride, kernel = input offset
 * inside the row, eps = layer_norm_eps, flags&1 = affine bias present.
 * One workgroup per row; output rows are tightly packed at stride `dim`.
 */
export function normSource() {
  return `${PARAMS}${decl(0, "x")}${decl(1, "w")}${decl(2, "b")}${decl(3, "y", "f32", true)}${uniformDecl(4)}
var<workgroup> red : array<f32, 256>;
@compute @workgroup_size(256) fn main(@builtin(local_invocation_index) j:u32,
                                      @builtin(workgroup_id) g:vec3<u32>) {
  let base = g.x * p.stride + p.kernel;
  var s = 0.0;
  for (var c = j; c < p.dim; c += 256u) { s += x[base + c]; }
  red[j] = s;
  workgroupBarrier();
  for (var n = 128u; n > 0u; n /= 2u) { if (j < n) { red[j] += red[j+n]; } workgroupBarrier(); }
  let mean = red[0] / f32(p.dim);
  var v = 0.0;
  for (var c = j; c < p.dim; c += 256u) { let z = x[base + c] - mean; v += z*z; }
  workgroupBarrier();
  red[j] = v;
  workgroupBarrier();
  for (var n = 128u; n > 0u; n /= 2u) { if (j < n) { red[j] += red[j+n]; } workgroupBarrier(); }
  let inv = inverseSqrt(red[0] / f32(p.dim) + p.eps);
  let out = g.x * p.dim;
  for (var c = j; c < p.dim; c += 256u) {
    y[out + c] = (x[base + c] - mean) * inv * w[c] + select(0.0, b[c], (p.flags & 1u) != 0u);
  }
}`;
}

/**
 * Tiled GEMM `Y = X W^T + bias` for a row-major `[outDim, dim]` weight.
 *
 * len = M rows, dim = K, outDim = N, flags&1 = bias present. F32 accumulation for
 * F32 / F16 / packed-I8 storage alike.
 */
export function matmulSource(dtype = "F32", useF16 = false) {
  return `${f16Prelude(dtype, useF16)}${PARAMS}${decl(0, "x")}${decl(1, "w", weightType(dtype, useF16))}${decl(2, "bias")}${decl(3, "wscale")}${decl(4, "y", "f32", true)}${uniformDecl(5)}
${weightFn(dtype, useF16)}
var<workgroup> at : array<f32, 256>;
var<workgroup> bt : array<f32, 256>;
@compute @workgroup_size(16,16) fn main(@builtin(local_invocation_id) t:vec3<u32>,
                                        @builtin(workgroup_id) g:vec3<u32>) {
  let row = g.y*16u + t.y;
  let col = g.x*16u + t.x;
  let idx = t.y*16u + t.x;
  var sum = 0.0;
  for (var base = 0u; base < p.dim; base += 16u) {
    var av = 0.0;
    var bv = 0.0;
    if (row < p.len && base + t.x < p.dim) { av = x[row*p.dim + base + t.x]; }
    if (col < p.outDim && base + t.y < p.dim) { bv = weight(col*p.dim + base + t.y, col); }
    at[idx] = av;
    bt[idx] = bv;
    workgroupBarrier();
    for (var k = 0u; k < 16u; k++) { sum += at[t.y*16u + k] * bt[k*16u + t.x]; }
    workgroupBarrier();
  }
  if (row < p.len && col < p.outDim) {
    y[row*p.outDim + col] = sum + select(0.0, bias[col], (p.flags & 1u) != 0u);
  }
}`;
}

/**
 * Split-half (NeoX-style) RoPE driven by the checkpoint's own `inv_freq` buffer.
 *
 * Works for any even `head_dim` (16 for 8M, 24 for 35M, 32 for 150M, 64 for 650M):
 * `x1 = x[:half]`, `x2 = x[half:]`, `emb = cat(freqs, freqs)`.
 *
 * len = positions per sequence, dim = hidden size, kernel = head_dim.
 */
export function ropeSource() {
  return `${PARAMS}${decl(0, "x")}${decl(1, "invFreq")}${decl(2, "y", "f32", true)}${uniformDecl(3)}
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) g:vec3<u32>) {
  let i = g.x + g.y * p.stride;
  if (i >= p.batch * p.len * p.dim) { return; }
  let pos = (i / p.dim) % p.len;
  let d = i % p.kernel;
  let half = p.kernel / 2u;
  let j = select(d, d - half, d >= half);
  let angle = f32(pos) * invFreq[j];
  let other = select(i + half, i - half, d >= half);
  y[i] = x[i] * cos(angle) + select(-1.0, 1.0, d >= half) * x[other] * sin(angle);
}`;
}

/**
 * Scaled dot-product attention logits `[batch, heads, len, len]` with an additive
 * mask that drops padded KEY positions.
 *
 * ESM applies `head_dim**-0.5` to Q before RoPE (`EsmSelfAttention.scaling = 1.0`),
 * so no further scaling happens here.
 *
 * len = L, dim = hidden size, heads = H, kernel = head_dim, flags&1 = mask present.
 */
export function scoresSource() {
  return `${PARAMS}${decl(0, "q")}${decl(1, "k")}${decl(2, "mask", "i32")}${decl(3, "y", "f32", true)}${uniformDecl(4)}
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g:vec3<u32>) {
  let i = g.x + g.y * p.stride;
  let plane = p.heads * p.len * p.len;
  if (i >= p.batch * plane) { return; }
  let b = i / plane;
  let rem = i % plane;
  let h = rem / (p.len * p.len);
  let r = (rem / p.len) % p.len;
  let c = rem % p.len;
  let qo = (b*p.len + r)*p.dim + h*p.kernel;
  let ko = (b*p.len + c)*p.dim + h*p.kernel;
  var s = 0.0;
  for (var d = 0u; d < p.kernel; d++) { s += q[qo + d] * k[ko + d]; }
  let live = (p.flags & 1u) == 0u || mask[b*p.len + c] != 0;
  y[i] = select(${NEG_INF}, s, live);
}`;
}

/**
 * Row-wise softmax over the trailing `len` axis; one workgroup per row.
 *
 * len = row width, batch = row count, stride = workgroups in X (rows spill into Y
 * past `maxComputeWorkgroupsPerDimension`, so the row guard below is load-bearing).
 */
export function softmaxSource() {
  return `${PARAMS}${decl(0, "x")}${decl(1, "y", "f32", true)}${uniformDecl(2)}
var<workgroup> red : array<f32, 256>;
@compute @workgroup_size(256) fn main(@builtin(local_invocation_index) j:u32,
                                      @builtin(workgroup_id) g:vec3<u32>) {
  let row = g.x + g.y * p.stride;
  // Uniform control flow: every invocation of this workgroup shares one row.
  if (row >= p.batch) { return; }
  let off = row * p.len;
  var m = ${NEG_INF};
  for (var t = j; t < p.len; t += 256u) { m = max(m, x[off + t]); }
  red[j] = m;
  workgroupBarrier();
  for (var n = 128u; n > 0u; n /= 2u) { if (j < n) { red[j] = max(red[j], red[j+n]); } workgroupBarrier(); }
  m = red[0];
  var s = 0.0;
  for (var t = j; t < p.len; t += 256u) { s += exp(x[off + t] - m); }
  workgroupBarrier();
  red[j] = s;
  workgroupBarrier();
  for (var n = 128u; n > 0u; n /= 2u) { if (j < n) { red[j] += red[j+n]; } workgroupBarrier(); }
  let den = red[0];
  for (var t = j; t < p.len; t += 256u) { y[off + t] = exp(x[off + t] - m) / den; }
}`;
}

/** `context[b, r, h*dh + d] = sum_j prob[b, h, r, j] * v[b, j, h*dh + d]`. */
export function contextSource() {
  return `${PARAMS}${decl(0, "prob")}${decl(1, "v")}${decl(2, "y", "f32", true)}${uniformDecl(3)}
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g:vec3<u32>) {
  let i = g.x + g.y * p.stride;
  if (i >= p.batch * p.len * p.dim) { return; }
  let b = i / (p.len * p.dim);
  let rem = i % (p.len * p.dim);
  let r = rem / p.dim;
  let d = rem % p.dim;
  let h = d / p.kernel;
  let po = ((b*p.heads + h)*p.len + r) * p.len;
  var s = 0.0;
  for (var j = 0u; j < p.len; j++) { s += prob[po + j] * v[(b*p.len + j)*p.dim + d]; }
  y[i] = s;
}`;
}

/**
 * Streaming (online-softmax) attention: never materialises `[B, H, L, L]`, so
 * L = 1024 stays far under `maxStorageBufferBindingSize` and ~110 MB of VRAM.
 *
 * One workgroup of 64 lanes owns 64 query rows of one (batch, head); key/value
 * tiles are staged in workgroup memory, sized at runtime from `head_dim` so any
 * even `head_dim <= STREAMING_MAX_HEAD_DIM` works unchanged.
 */
export const STREAMING_MAX_HEAD_DIM = 64;
export const STREAMING_TILE_FLOATS = 1024;

export function streamingAttentionSource() {
  return `${PARAMS}${decl(0, "q")}${decl(1, "k")}${decl(2, "v")}${decl(3, "mask", "i32")}${decl(4, "y", "f32", true)}${uniformDecl(5)}
var<workgroup> keyTile : array<f32, ${STREAMING_TILE_FLOATS}>;
var<workgroup> valTile : array<f32, ${STREAMING_TILE_FLOATS}>;
@compute @workgroup_size(64) fn main(@builtin(local_invocation_index) lane:u32,
                                     @builtin(workgroup_id) g:vec3<u32>) {
  let row = g.x*64u + lane;
  let h = g.y;
  let b = g.z;
  let dh = p.kernel;
  let safeRow = min(row, p.len - 1u);
  let qo = (b*p.len + safeRow)*p.dim + h*dh;
  var acc : array<f32, ${STREAMING_MAX_HEAD_DIM}>;
  for (var d = 0u; d < dh; d++) { acc[d] = 0.0; }
  var maximum = ${NEG_INF};
  var denominator = 0.0;
  let tile = max(1u, ${STREAMING_TILE_FLOATS}u / dh);
  for (var start = 0u; start < p.len; start += tile) {
    let n = min(tile, p.len - start);
    for (var t = lane; t < n*dh; t += 64u) {
      let col = start + t / dh;
      let d = t % dh;
      keyTile[t] = k[(b*p.len + col)*p.dim + h*dh + d];
      valTile[t] = v[(b*p.len + col)*p.dim + h*dh + d];
    }
    workgroupBarrier();
    for (var jj = 0u; jj < n; jj++) {
      let col = start + jj;
      if ((p.flags & 1u) == 0u || mask[b*p.len + col] != 0) {
        var s = 0.0;
        for (var d = 0u; d < dh; d++) { s += q[qo + d] * keyTile[jj*dh + d]; }
        let nextMax = max(maximum, s);
        let previous = exp(maximum - nextMax);
        let w = exp(s - nextMax);
        denominator = denominator * previous + w;
        for (var d = 0u; d < dh; d++) { acc[d] = acc[d]*previous + w*valTile[jj*dh + d]; }
        maximum = nextMax;
      }
    }
    workgroupBarrier();
  }
  if (row < p.len) {
    let inv = select(0.0, 1.0 / denominator, denominator > 0.0);
    for (var d = 0u; d < dh; d++) { y[qo + d] = acc[d] * inv; }
  }
}`;
}

/** Elementwise helpers over `len` values (len = total element count). */
export function geluSource() {
  return `${PARAMS}${GELU_FN}${decl(0, "x")}${decl(1, "y", "f32", true)}${uniformDecl(2)}
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) g:vec3<u32>) {
  let i = g.x + g.y * p.stride;
  if (i < p.len) { y[i] = gelu(x[i]); }
}`;
}

export function residualSource() {
  return `${PARAMS}${decl(0, "x")}${decl(1, "b")}${decl(2, "y", "f32", true)}${uniformDecl(3)}
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) g:vec3<u32>) {
  let i = g.x + g.y * p.stride;
  if (i < p.len) { y[i] = x[i] + b[i]; }
}`;
}

/** `y[i] = x[i] * scale`; used for the pre-RoPE `head_dim**-0.5` on Q. */
export function scaleSource() {
  return `${PARAMS}${decl(0, "x")}${decl(1, "y", "f32", true)}${uniformDecl(2)}
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) g:vec3<u32>) {
  let i = g.x + g.y * p.stride;
  if (i < p.len) { y[i] = x[i] * p.scale; }
}`;
}

/**
 * Mean over rows `[kernel, kernel + len)` of a `[*, dim]` block — the reusable
 * backbone's `mean_pooled` readout.
 */
export function meanPoolSource() {
  return `${PARAMS}${decl(0, "x")}${decl(1, "y", "f32", true)}${uniformDecl(2)}
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) g:vec3<u32>) {
  let d = g.x + g.y * p.stride;
  if (d >= p.dim) { return; }
  var s = 0.0;
  for (var r = 0u; r < p.len; r++) { s += x[(p.kernel + r)*p.dim + d]; }
  y[d] = s / f32(p.len);
}`;
}
