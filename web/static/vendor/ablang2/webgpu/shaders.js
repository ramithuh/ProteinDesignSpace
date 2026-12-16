/**
 * Pure WGSL compute-shader generators for AbLang2 / TCRLang.
 *
 * Every kernel accumulates and activates in **F32** regardless of storage
 * precision, which `matmulSource` reads as `F32`, `F16` (core
 * `unpack2x16float` over `u32`, or native `f16` under `enable f16;`) or `I8`
 * (four weights packed per `u32` with a per-output-row F32 `scale`).
 *
 * Nothing here is hardcoded to AbLang2: `vocab_size`, `layer_norm_eps`,
 * `attn_scale`, `residual_scale`, `swiglu_gate_second`, `activation` and
 * `use_qk_layernorm` all arrive as generator arguments from the manifest
 * `config` block (ARCHITECTURE.md §4).
 */

/** `maxComputeWorkgroupsPerDimension` floor every WebGPU implementation guarantees. */
export const WORKGROUP_LIMIT = 65535;

const decl = (i, name, type = "f32", rw = false) =>
  `@group(0) @binding(${i}) var<storage,${rw ? "read_write" : "read"}> ${name}: array<${type}>;\n`;

/**
 * A WGSL f32 literal. `${1}` would emit `1`, an i32 literal, and fail to
 * compile wherever an f32 is wanted; `1e-12` must survive verbatim.
 */
export function f32lit(x) {
  if (typeof x !== "number" || !Number.isFinite(x))
    throw new RangeError(`Non-finite shader constant: ${x}`);
  const s = String(x);
  return /[.eE]/.test(s) ? s : `${s}.0`;
}

/** `[x, y]` workgroup counts; `y` only exceeds 1 past `WORKGROUP_LIMIT` groups. */
export function dispatchGroups(n, perGroup = 256) {
  const total = Math.max(1, Math.ceil(n / perGroup));
  return [Math.min(WORKGROUP_LIMIT, total), Math.ceil(total / WORKGROUP_LIMIT)];
}

/** `[x, y]` workgroup counts for one-workgroup-per-row kernels. */
export function rowGroups(rows) {
  const total = Math.max(1, rows);
  return [Math.min(WORKGROUP_LIMIT, total), Math.ceil(total / WORKGROUP_LIMIT)];
}

/** Flat invocation index across the 2D grid `dispatchGroups` produces. */
const flatIndex = (perGroup) =>
  `let i = g.x + g.y * ${WORKGROUP_LIMIT * perGroup}u;`;
/** Flat row index across the 2D grid `rowGroups` produces. `workgroup_id` is uniform. */
const rowIndexOf = (rows) =>
  `let r = g.x + g.y * ${WORKGROUP_LIMIT}u;\n if (r >= ${rows}u) { return; }`;

/**
 * `y = a @ w^T + bias`, `a` is `[M, K]` F32 and `w` is row-major `[N, K]` in
 * `dtype`. 16x16 workgroup tiles, F32 accumulation in registers.
 *
 * `I8` dequantizes as `int8 * scale[outputRow]` with four weights per `u32`;
 * `F16` either unpacks two halves from a `u32` (core WGSL, no extensions) or
 * reads a native `f16` array when `useF16` and the device has `shader-f16`.
 */
export function matmulSource(M, N, K, dtype = "F32", hasBias = false, useF16 = false) {
  const native = dtype === "F16" && useF16;
  if (!["F32", "F16", "I8"].includes(dtype))
    throw new RangeError(`Unsupported weight dtype: ${dtype}`);
  const read =
    dtype === "F32"
      ? "return w[i];"
      : dtype === "F16"
        ? native
          ? "return f32(w[i]);"
          : "return unpack2x16float(w[i / 2u])[i % 2u];"
        : "let q = i32((w[i / 4u] >> ((i % 4u) * 8u)) & 255u); return f32(select(q, q - 256, q >= 128)) * scale[outputRow];";
  return `${native ? "enable f16;\n" : ""}${decl(0, "a")}${decl(
    1,
    "w",
    dtype === "F32" ? "f32" : native ? "f16" : "u32",
  )}${decl(2, "bias")}${decl(3, "scale")}${decl(4, "y", "f32", true)}
fn weight(i: u32, outputRow: u32) -> f32 { ${read} }
var<workgroup> at: array<f32, 256>;
var<workgroup> bt: array<f32, 256>;
@compute @workgroup_size(16, 16) fn main(@builtin(local_invocation_id) tid: vec3<u32>,
                                         @builtin(workgroup_id) gid: vec3<u32>) {
 let row = gid.y * 16u + tid.y;
 let col = gid.x * 16u + tid.x;
 let idx = tid.y * 16u + tid.x;
 var sum = 0.0;
 for (var base = 0u; base < ${K}u; base += 16u) {
  var av = 0.0;
  var bv = 0.0;
  if (row < ${M}u && base + tid.x < ${K}u) { av = a[row * ${K}u + base + tid.x]; }
  if (col < ${N}u && base + tid.y < ${K}u) { bv = weight(col * ${K}u + base + tid.y, col); }
  at[idx] = av; bt[idx] = bv;
  workgroupBarrier();
  for (var k = 0u; k < 16u; k++) { sum = sum + at[tid.y * 16u + k] * bt[k * 16u + tid.x]; }
  workgroupBarrier();
 }
 if (row < ${M}u && col < ${N}u) { y[row * ${N}u + col] = sum${hasBias ? " + bias[col]" : ""}; }
}`;
}

/**
 * F32 two-pass LayerNorm over `L` rows of `D` channels, reading `x` with a
 * configurable `stride`/`offset` so a fused `qkv` block can be normalised in
 * place, and writing a compact `[L, D]` result.
 *
 * `eps` is a required caller decision: AbLang2 uses `layer_norm_eps = 1e-12`,
 * which is where the usual `1e-5` default would diverge immediately.
 */
export function normSource(L, D, { stride = D, offset = 0, eps, bias = true } = {}) {
  if (typeof eps !== "number")
    throw new TypeError("normSource requires an explicit layer_norm_eps");
  return `${decl(0, "x")}${decl(1, "w")}${decl(2, "b")}${decl(3, "y", "f32", true)}
var<workgroup> temp: array<f32, 256>;
@compute @workgroup_size(256) fn main(@builtin(local_invocation_index) t: u32,
                                      @builtin(workgroup_id) g: vec3<u32>) {
 ${rowIndexOf(L)}
 let base = r * ${stride}u + ${offset}u;
 var s = 0.0;
 for (var j = t; j < ${D}u; j += 256u) { s += x[base + j]; }
 temp[t] = s;
 workgroupBarrier();
 for (var n = 128u; n > 0u; n /= 2u) { if (t < n) { temp[t] += temp[t + n]; } workgroupBarrier(); }
 let mean = temp[0] / ${f32lit(D)};
 var v = 0.0;
 for (var j = t; j < ${D}u; j += 256u) { let z = x[base + j] - mean; v += z * z; }
 workgroupBarrier();
 temp[t] = v;
 workgroupBarrier();
 for (var n = 128u; n > 0u; n /= 2u) { if (t < n) { temp[t] += temp[t + n]; } workgroupBarrier(); }
 let inv = inverseSqrt(temp[0] / ${f32lit(D)} + ${f32lit(eps)});
 for (var j = t; j < ${D}u; j += 256u) {
  y[r * ${D}u + j] = (x[base + j] - mean) * inv * w[j]${bias ? " + b[j]" : ""};
 }
}`;
}

/** Element-wise kernel over `n` outputs; `inputs` read-only bindings then `y`. */
export function elementSource(n, expression, inputs = 1) {
  return (
    Array.from({ length: inputs }, (_, i) => decl(i, ["x", "b", "c", "d"][i])).join("") +
    decl(inputs, "y", "f32", true) +
    `
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
 ${flatIndex(256)}
 if (i < ${n}u) { ${expression} }
}`
  );
}

/**
 * Token-embedding lookup over `B_L = batch * length` rows. Row `pad_token_id`
 * is an ordinary trained row here — the tied MLM head updated it, so zeroing
 * it diverges from upstream (ARCHITECTURE.md §2.1.11).
 */
export function gatherSource(B_L, D) {
  return (
    decl(0, "tokens", "u32") +
    decl(1, "w") +
    decl(2, "y", "f32", true) +
    `
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
 ${flatIndex(256)}
 if (i < ${B_L * D}u) { y[i] = w[tokens[i / ${D}u] * ${D}u + i % ${D}u]; }
}`
  );
}

/**
 * Split-half rotary embedding over contiguous positions `0..L-1` within each
 * batch row (`pos = row % L`): nothing restarts at the `|` separator and
 * nothing skips padding (§2.1.6). `q`/`k` output rows were permuted at export
 * time so the split-half rotation reproduces upstream's interleaved one
 * (§2.1.5).
 *
 * `inv_freq` is read from a storage buffer rather than recomputed with `pow`,
 * so the checkpoint's own `rope.inv_freq` values are used bit-for-bit.
 * `x` is read with `stride`/`offset` so `q` and `k` come straight out of the
 * fused `qkv` block; `y` is a compact `[B*L, D]` buffer.
 *
 * The angle `pos * inv_freq[j]` reaches ~8191 rad at the model's length limit,
 * where a bare `cos`/`sin` loses most of its mantissa. The three-term
 * Cody-Waite reduction below keeps the worst-case error at 1.9e-7 (measured
 * against F64 over every position and channel) instead of 1.4e-5.
 */
export function ropeSource(B, L, D, H, { stride = D, offset = 0 } = {}) {
  const dh = D / H,
    half = dh / 2;
  if (!Number.isInteger(dh) || !Number.isInteger(half))
    throw new RangeError(`head_dim ${dh} must be an even divisor of d_model`);
  return (
    decl(0, "x") +
    decl(1, "inv_freq") +
    decl(2, "y", "f32", true) +
    `
// 2*pi split so that k * TWO_PI_HI is exact in f32 for every k this reaches.
const TWO_PI_HI = 6.28125;
const TWO_PI_MID = 0.0019353071693331003;
const TWO_PI_LO = 1.0253131677018246e-11;
const INV_TWO_PI = 0.15915493667125702;
fn reduce(a: f32) -> f32 {
 let k = round(a * INV_TWO_PI);
 return ((a - k * TWO_PI_HI) - k * TWO_PI_MID) - k * TWO_PI_LO;
}
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
 ${flatIndex(256)}
 if (i >= ${B * L * D}u) { return; }
 let row = i / ${D}u;
 let d = i % ${D}u;
 let c = d % ${dh}u;
 let j = c % ${half}u;
 let pos = row % ${L}u;
 let angle = reduce(f32(pos) * inv_freq[j]);
 let upper = c >= ${half}u;
 let partner = select(d + ${half}u, d - ${half}u, upper);
 let sign = select(-1.0, 1.0, upper);
 let base = row * ${stride}u + ${offset}u;
 y[i] = x[base + d] * cos(angle) + sign * x[base + partner] * sin(angle);
}`
  );
}

/**
 * Batched attention logits `(q @ k^T) * attnScale` into `[B, H, L, L]`.
 *
 * `attnScale` is `1 / head_dim` for AbLang2, not `1 / sqrt(head_dim)`: upstream
 * scales `q` once and the logits again (§2.1.1). The padding mask is
 * **key-side only**, so pad query rows are still computed and still flow
 * through `out_proj` and both residuals (§2.1.8).
 */
export function scoresSource(B, L, D, H, attnScale) {
  const dh = D / H,
    total = B * H * L * L;
  return (
    decl(0, "q") +
    decl(1, "k") +
    decl(2, "paddingMask", "u32") +
    decl(3, "y", "f32", true) +
    `
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
 ${flatIndex(64)}
 if (i >= ${total}u) { return; }
 let b = i / ${H * L * L}u;
 let rest = i % ${H * L * L}u;
 let h = rest / ${L * L}u;
 let row = (rest / ${L}u) % ${L}u;
 let col = rest % ${L}u;
 let qo = (b * ${L}u + row) * ${D}u + h * ${dh}u;
 let ko = (b * ${L}u + col) * ${D}u + h * ${dh}u;
 var s = 0.0;
 for (var j = 0u; j < ${dh}u; j++) { s += q[qo + j] * k[ko + j]; }
 y[i] = select(s * ${f32lit(attnScale)}, -3.402823e38, paddingMask[b * ${L}u + col] != 0u);
}`
  );
}

/**
 * F32 row-wise softmax over `L` keys for all `B * H * L` query rows. A fully
 * masked row (every key padded) yields exact zeros, matching the CPU
 * reference; `select` keeps that branch-free so the workgroup barriers stay in
 * uniform control flow.
 */
export function softmaxSource(B, L, H) {
  const rows = B * H * L;
  return (
    decl(0, "x") +
    decl(1, "y", "f32", true) +
    `
var<workgroup> temp: array<f32, 256>;
@compute @workgroup_size(256) fn main(@builtin(local_invocation_index) t: u32,
                                      @builtin(workgroup_id) g: vec3<u32>) {
 ${rowIndexOf(rows)}
 let off = r * ${L}u;
 var m = -3.402823e38;
 for (var k = t; k < ${L}u; k += 256u) { m = max(m, x[off + k]); }
 temp[t] = m;
 workgroupBarrier();
 for (var n = 128u; n > 0u; n /= 2u) { if (t < n) { temp[t] = max(temp[t], temp[t + n]); } workgroupBarrier(); }
 m = temp[0];
 let masked = m <= -3.0e38;
 var s = 0.0;
 for (var k = t; k < ${L}u; k += 256u) { s += exp(x[off + k] - m); }
 workgroupBarrier();
 temp[t] = s;
 workgroupBarrier();
 for (var n = 128u; n > 0u; n /= 2u) { if (t < n) { temp[t] += temp[t + n]; } workgroupBarrier(); }
 let den = temp[0];
 for (var k = t; k < ${L}u; k += 256u) {
  y[off + k] = select(exp(x[off + k] - m) / den, 0.0, masked);
 }
}`
  );
}

/**
 * `prob @ v` into `[B*L, D]`, reading `v` straight out of the fused `qkv`
 * buffer (`stride = 3 * D`, `offset = 2 * D`).
 */
export function contextSource(B, L, D, H, { stride = D, offset = 0 } = {}) {
  const dh = D / H,
    total = B * L * D;
  return (
    decl(0, "p") +
    decl(1, "v") +
    decl(2, "y", "f32", true) +
    `
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
 ${flatIndex(64)}
 if (i >= ${total}u) { return; }
 let row = i / ${D}u;
 let d = i % ${D}u;
 let h = d / ${dh}u;
 let b = row / ${L}u;
 let q = row % ${L}u;
 let po = ((b * ${H}u + h) * ${L}u + q) * ${L}u;
 var s = 0.0;
 for (var j = 0u; j < ${L}u; j++) { s += p[po + j] * v[(b * ${L}u + j) * ${stride}u + ${offset}u + d]; }
 y[i] = s;
}`
  );
}

/**
 * Upstream `SwiGLU.forward` is `x, gate = chunk(2, -1); silu(gate) * x`, i.e.
 * `silu(second_half) * first_half` — the opposite of the common convention
 * (§2.1.2). `gateSecond = false` restores the common one.
 */
export function swigluSource(B_L, F, gateSecond = true) {
  const half = F >> 1;
  if (F % 2) throw new RangeError(`SwiGLU width ${F} must be even`);
  const gate = gateSecond ? "second" : "first",
    value = gateSecond ? "first" : "second";
  return elementSource(
    B_L * half,
    `let r = i / ${half}u; let j = i % ${half}u;
 let first = x[r * ${F}u + j];
 let second = x[r * ${F}u + ${half}u + j];
 let gate = ${gate};
 y[i] = (gate / (1.0 + exp(-gate))) * ${value};`,
  );
}

/** `activation === "gelu"` compatibility path; same erf approximation as `cpu/`. */
export function geluSource(n) {
  return elementSource(
    n,
    `let z = x[i];
 let a = abs(z) * 0.7071067811865476;
 let t = 1.0 / (1.0 + 0.3275911 * a);
 let e = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-a * a);
 y[i] = 0.5 * z * (1.0 + select(e, -e, z < 0.0));`,
  );
}

/** `x + y / residualScale`; AbLang2 has `residual_scale = 1.0`, so a plain add. */
export function residualSource(n, residualScale = 1) {
  return elementSource(
    n,
    residualScale === 1
      ? "y[i] = x[i] + b[i];"
      : `y[i] = x[i] + b[i] / ${f32lit(residualScale)};`,
    2,
  );
}

/**
 * Gather `count` whole rows of `dim` channels by index — the `rowOnly` path
 * that runs the MLM head on one token position per batch row, which is what
 * makes masked-marginal PLL and CDR LLR sweeps cheap.
 */
export function copyRowsSource(count, dim) {
  return (
    decl(0, "x") +
    decl(1, "rows", "u32") +
    decl(2, "y", "f32", true) +
    `
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
 ${flatIndex(256)}
 if (i < ${count * dim}u) { y[i] = x[rows[i / ${dim}u] * ${dim}u + i % ${dim}u]; }
}`
  );
}

/** Contiguous strided slice `x[r * stride + offset .. + dim]` into `[rows, dim]`. */
export function sliceSource(rows, dim, { stride = dim, offset = 0 } = {}) {
  return elementSource(
    rows * dim,
    `y[i] = x[(i / ${dim}u) * ${stride}u + ${offset}u + i % ${dim}u];`,
  );
}
