import { decodeTensor, loadWeights } from "../shared/weights.js";
import {
  prepareInput,
  unpaddedLengths,
  MAX_SEQUENCE_LENGTH,
} from "../shared/input.js";
import { runTask, runBatch } from "../shared/tasks.js";

/**
 * Exact FP32 reference forward for AbLang2 / TCRLang (ARCHITECTURE.md §2).
 *
 * Every upstream quirk is reproduced: the folded `1/head_dim` attention scale,
 * SwiGLU gating on the *second* half, `eps = 1e-12`, split-half RoPE over
 * contiguous positions `0..L-1`, the key-side-only padding mask with pad rows
 * still computed, the non-zero pad embedding row, and the tied head output
 * projection (`g @ embed.weight^T + head.bias`).
 */

const REQUIRED = ["embed.weight", "final_ln.weight", "head.fc.weight", "head.bias"];

/** `y = x @ w^T + b`, with `w` row-major `[outDim, dim]`. Eight rows per weight pass. */
export function linear(x, w, b, rows, dim, outDim) {
  const y = new Float32Array(rows * outDim);
  let r = 0;
  for (; r + 7 < rows; r += 8) {
    const base = r * dim,
      out = r * outDim;
    for (let o = 0; o < outDim; o++) {
      const wi = o * dim;
      let a0 = 0,
        a1 = 0,
        a2 = 0,
        a3 = 0,
        a4 = 0,
        a5 = 0,
        a6 = 0,
        a7 = 0;
      for (let k = 0; k < dim; k++) {
        const wv = w[wi + k],
          p = base + k;
        a0 += x[p] * wv;
        a1 += x[p + dim] * wv;
        a2 += x[p + 2 * dim] * wv;
        a3 += x[p + 3 * dim] * wv;
        a4 += x[p + 4 * dim] * wv;
        a5 += x[p + 5 * dim] * wv;
        a6 += x[p + 6 * dim] * wv;
        a7 += x[p + 7 * dim] * wv;
      }
      const bias = b ? b[o] : 0;
      y[out + o] = a0 + bias;
      y[out + outDim + o] = a1 + bias;
      y[out + 2 * outDim + o] = a2 + bias;
      y[out + 3 * outDim + o] = a3 + bias;
      y[out + 4 * outDim + o] = a4 + bias;
      y[out + 5 * outDim + o] = a5 + bias;
      y[out + 6 * outDim + o] = a6 + bias;
      y[out + 7 * outDim + o] = a7 + bias;
    }
  }
  for (; r < rows; r++) {
    const base = r * dim,
      out = r * outDim;
    for (let o = 0; o < outDim; o++) {
      const wi = o * dim;
      let s = 0;
      for (let k = 0; k < dim; k++) s += x[base + k] * w[wi + k];
      y[out + o] = s + (b ? b[o] : 0);
    }
  }
  return y;
}

/** Two-pass LayerNorm with F64 statistics — `eps = 1e-12` underflows F16 entirely. */
export function layerNorm(x, w, b, rows, dim, eps) {
  const y = new Float32Array(rows * dim);
  for (let r = 0; r < rows; r++) {
    const off = r * dim;
    let mean = 0;
    for (let j = 0; j < dim; j++) mean += x[off + j];
    mean /= dim;
    let variance = 0;
    for (let j = 0; j < dim; j++) {
      const d = x[off + j] - mean;
      variance += d * d;
    }
    const inv = 1 / Math.sqrt(variance / dim + eps);
    for (let j = 0; j < dim; j++)
      y[off + j] = (x[off + j] - mean) * inv * w[j] + (b ? b[j] : 0);
  }
  return y;
}

/**
 * Upstream `SwiGLU.forward`: `x, gate = x.chunk(2, -1); silu(gate) * x` — the
 * gate is the *second* half, the opposite of the common convention.
 */
export function swiglu(x, rows, dim, gateSecond = true) {
  const half = dim >> 1,
    y = new Float32Array(rows * half);
  for (let r = 0; r < rows; r++) {
    const i = r * dim,
      o = r * half;
    for (let j = 0; j < half; j++) {
      const first = x[i + j],
        second = x[i + half + j],
        gate = gateSecond ? second : first,
        value = gateSecond ? first : second;
      y[o + j] = (gate / (1 + Math.exp(-gate))) * value;
    }
  }
  return y;
}

export function gelu(x) {
  const y = new Float32Array(x.length);
  for (let i = 0; i < x.length; i++) {
    const z = x[i],
      a = Math.abs(z) / Math.SQRT2,
      t = 1 / (1 + 0.3275911 * a),
      erf =
        1 -
        ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t -
          0.284496736) *
          t +
          0.254829592) *
          t *
          Math.exp(-a * a);
    y[i] = 0.5 * z * (1 + (z < 0 ? -erf : erf));
  }
  return y;
}

/** In-place split-half rotation; channels were permuted at export time (§2.1.5). */
function applyRope(x, batch, length, heads, headDim, dim, cos, sin) {
  const half = headDim >> 1;
  for (let b = 0; b < batch; b++)
    for (let p = 0; p < length; p++) {
      const row = (b * length + p) * dim,
        angle = p * half;
      for (let h = 0; h < heads; h++) {
        const ch = row + h * headDim;
        for (let j = 0; j < half; j++) {
          const c = cos[angle + j],
            s = sin[angle + j],
            left = x[ch + j],
            right = x[ch + half + j];
          x[ch + j] = left * c - right * s;
          x[ch + half + j] = right * c + left * s;
        }
      }
    }
}

/**
 * Post-softmax attention. The mask is key-side only (`[B, 1, 1, L]`), so pad
 * *rows* still produce finite outputs that flow through `out_proj` and both
 * residuals — skipping them diverges from upstream (§2.1.8).
 */
function attention(q, k, v, batch, length, heads, headDim, dim, scale, padMask, maps) {
  const y = new Float32Array(batch * length * dim),
    probs = new Float64Array(length),
    acc = new Float64Array(headDim);
  for (let b = 0; b < batch; b++)
    for (let h = 0; h < heads; h++) {
      const ch = h * headDim;
      for (let i = 0; i < length; i++) {
        const qi = (b * length + i) * dim + ch;
        let max = -Infinity;
        for (let j = 0; j < length; j++) {
          if (padMask[b * length + j]) {
            probs[j] = -Infinity;
            continue;
          }
          const kj = (b * length + j) * dim + ch;
          let s = 0;
          for (let d = 0; d < headDim; d++) s += q[qi + d] * k[kj + d];
          s *= scale;
          probs[j] = s;
          if (s > max) max = s;
        }
        if (max === -Infinity) probs.fill(0);
        else {
          let sum = 0;
          for (let j = 0; j < length; j++) {
            const e = probs[j] === -Infinity ? 0 : Math.exp(probs[j] - max);
            probs[j] = e;
            sum += e;
          }
          for (let j = 0; j < length; j++) probs[j] /= sum;
        }
        if (maps) maps.set(probs, ((b * heads + h) * length + i) * length);
        acc.fill(0);
        for (let j = 0; j < length; j++) {
          const p = probs[j];
          if (p === 0) continue;
          const vj = (b * length + j) * dim + ch;
          for (let d = 0; d < headDim; d++) acc[d] += p * v[vj + d];
        }
        const yi = (b * length + i) * dim + ch;
        for (let d = 0; d < headDim; d++) y[yi + d] = acc[d];
      }
    }
  return y;
}

function addResidual(x, y, scale) {
  const out = new Float32Array(x.length);
  if (!scale || scale === 1) for (let i = 0; i < x.length; i++) out[i] = x[i] + y[i];
  else for (let i = 0; i < x.length; i++) out[i] = x[i] + y[i] / scale;
  return out;
}

/** Analytic `rotary_embedding_torch` 'lang' frequencies: `1 / theta ** (2j / dh)`. */
export function ropeInvFreq(headDim, theta = 10000) {
  const half = headDim >> 1,
    freqs = new Float32Array(half);
  for (let j = 0; j < half; j++) freqs[j] = 1 / theta ** ((2 * j) / headDim);
  return freqs;
}

export class AbLang2CPU {
  constructor(bundle) {
    this.config = bundle.config;
    this.manifest = bundle.manifest;
    this.supportsRowOnly = true;
    this.w = {};
    for (const [name, tensor] of Object.entries(bundle.weights ?? {}))
      this.w[name] = decodeTensor(tensor);
    const missing = REQUIRED.filter((name) => !this.w[name]);
    if (missing.length && Object.keys(this.w).length)
      throw new Error(`Bundle is missing tensors: ${missing.join(", ")}`);
    const { head_dim: dh, rope_theta: theta = 10000 } = this.config;
    this.invFreq =
      this.w["rope.inv_freq"]?.length === dh >> 1
        ? this.w["rope.inv_freq"]
        : ropeInvFreq(dh, theta);
    this.destroyed = false;
  }

  /** SwiGLU halves its input; GELU does not. */
  #activate(x, rows, dim) {
    const { activation, swiglu_gate_second: gateSecond = true } = this.config;
    if (activation === "swiglu") return swiglu(x, rows, dim, gateSecond !== false);
    if (activation === "gelu") return gelu(x);
    throw new Error(`Unsupported activation: ${activation}`);
  }

  #activatedDim(dim) {
    return this.config.activation === "swiglu" ? dim >> 1 : dim;
  }

  /**
   * Run the stack.
   *
   * `input` is a token row (`Int32Array` / number array, with `batch` for a
   * `[batch, length]` block) or anything `prepareInput` accepts.
   * `rowOnly` (a position, or one per batch row) evaluates the MLM head only
   * there and returns `logits` as `[batch, vocabSize]`.
   * `traceRow` slices recorded intermediates to a single token row.
   */
  forward(input, options = {}) {
    if (this.destroyed) throw new Error("Engine destroyed");
    const {
      batch: batchOption,
      returnIntermediates = false,
      returnAttentions = false,
      rowOnly,
      traceRow,
      maxLength,
      fragmented = false,
      signal,
    } = options;
    signal?.throwIfAborted();
    const start = globalThis.performance?.now?.() ?? Date.now(),
      config = this.config,
      w = this.w,
      {
        d_model: D,
        n_heads: H,
        head_dim: dh,
        n_layers: layers,
        vocab_size: V,
        layer_norm_eps: eps,
        attn_scale: scale,
        residual_scale: residual,
        pad_token_id: pad,
        ffn_hidden: ffnHidden,
        head_hidden: headHidden,
      } = config;

    let tokens, formatted, prepared;
    if (
      input instanceof Int32Array ||
      input instanceof Uint32Array ||
      input instanceof Int16Array ||
      input instanceof Uint16Array ||
      input instanceof Uint8Array ||
      (Array.isArray(input) && input.every((t) => typeof t === "number"))
    )
      tokens = Int32Array.from(input);
    else {
      prepared = prepareInput(input, {
        maxLength: maxLength ?? config.max_sequence_length ?? MAX_SEQUENCE_LENGTH,
        fragmented,
      });
      tokens = prepared.tokens;
      formatted = prepared.formatted;
    }
    const batch = batchOption ?? 1;
    if (!Number.isInteger(batch) || batch < 1)
      throw new RangeError("batch must be a positive integer");
    if (!tokens.length || tokens.length % batch)
      throw new RangeError(
        `${tokens.length} tokens do not divide into ${batch} rows`,
      );
    const length = tokens.length / batch,
      rows = batch * length;
    if (length > (config.max_sequence_length ?? MAX_SEQUENCE_LENGTH))
      throw new RangeError(`Sequence of ${length} tokens exceeds the model limit`);
    for (let i = 0; i < rows; i++)
      if (!Number.isInteger(tokens[i]) || tokens[i] < 0 || tokens[i] >= V)
        throw new RangeError(`Invalid token id ${tokens[i]} at index ${i}`);
    if (
      traceRow !== undefined &&
      (!Number.isInteger(traceRow) || traceRow < 0 || traceRow >= length || batch !== 1)
    )
      throw new RangeError("traceRow must be a token position of a single-row batch");

    let headRows = null;
    if (rowOnly !== undefined) {
      const list =
        Array.isArray(rowOnly) || ArrayBuffer.isView(rowOnly)
          ? Array.from(rowOnly)
          : [rowOnly];
      if (list.length !== 1 && list.length !== batch)
        throw new RangeError("rowOnly must be one position, or one per batch row");
      headRows = Int32Array.from({ length: batch }, (_, b) =>
        list.length === 1 ? list[0] : list[b],
      );
      for (const p of headRows)
        if (!Number.isInteger(p) || p < 0 || p >= length)
          throw new RangeError(`Invalid rowOnly position ${p}`);
    }

    const padMask = new Uint8Array(rows);
    for (let i = 0; i < rows; i++) padMask[i] = tokens[i] === pad ? 1 : 0;
    const traces = returnIntermediates ? { tokens } : null,
      attentions = returnAttentions ? new Array(layers).fill(undefined) : null,
      wantLayer = (i) =>
        returnAttentions === true ||
        (Array.isArray(returnAttentions) && returnAttentions.includes(i));
    const save = (name, value, dim = D) => {
      if (traces)
        traces[name] =
          traceRow === undefined
            ? value
            : value.slice(traceRow * dim, (traceRow + 1) * dim);
    };
    const saveHead = (name, value, dim) => {
      if (traces)
        traces[name] =
          traceRow === undefined || headRows
            ? value
            : value.slice(traceRow * dim, (traceRow + 1) * dim);
    };

    // Token lookup. Row 21 is NOT zero: the tied head trained it (§2.1.11).
    let h = new Float32Array(rows * D);
    for (let r = 0; r < rows; r++)
      h.set(w["embed.weight"].subarray(tokens[r] * D, (tokens[r] + 1) * D), r * D);
    save("embedding", h);

    // Contiguous rotary positions 0..L-1; nothing restarts at `|` (§2.1.6).
    const half = dh >> 1,
      cos = new Float32Array(length * half),
      sin = new Float32Array(length * half);
    for (let p = 0; p < length; p++)
      for (let j = 0; j < half; j++) {
        const a = Math.fround(p * this.invFreq[j]);
        cos[p * half + j] = Math.cos(a);
        sin[p * half + j] = Math.sin(a);
      }

    for (let i = 0; i < layers; i++) {
      signal?.throwIfAborted();
      const b = `blocks.${i}.`;
      const normed = layerNorm(h, w[b + "attn_ln.weight"], w[b + "attn_ln.bias"], rows, D, eps),
        qkv = linear(normed, w[b + "attn.qkv.weight"], w[b + "attn.qkv.bias"], rows, D, 3 * D);
      let q = new Float32Array(rows * D),
        k = new Float32Array(rows * D);
      const v = new Float32Array(rows * D);
      for (let r = 0; r < rows; r++) {
        q.set(qkv.subarray(r * 3 * D, r * 3 * D + D), r * D);
        k.set(qkv.subarray(r * 3 * D + D, r * 3 * D + 2 * D), r * D);
        v.set(qkv.subarray(r * 3 * D + 2 * D, (r + 1) * 3 * D), r * D);
      }
      if (config.use_qk_layernorm) {
        q = layerNorm(q, w[b + "attn.q_ln.weight"], w[b + "attn.q_ln.bias"], rows, D, eps);
        k = layerNorm(k, w[b + "attn.k_ln.weight"], w[b + "attn.k_ln.bias"], rows, D, eps);
      }
      applyRope(q, batch, length, H, dh, D, cos, sin);
      applyRope(k, batch, length, H, dh, D, cos, sin);
      const maps =
        attentions && wantLayer(i)
          ? new Float32Array(batch * H * length * length)
          : null;
      const context = attention(q, k, v, batch, length, H, dh, D, scale, padMask, maps);
      if (maps) {
        attentions[i] = maps;
        if (traces) traces[`attention.${i}`] = maps;
      }
      h = addResidual(
        h,
        linear(context, w[b + "attn.out_proj.weight"], w[b + "attn.out_proj.bias"], rows, D, D),
        residual,
      );
      const pre = layerNorm(h, w[b + "ffn_ln.weight"], w[b + "ffn_ln.bias"], rows, D, eps),
        wide = linear(pre, w[b + "ffn.fc1.weight"], w[b + "ffn.fc1.bias"], rows, D, ffnHidden),
        act = this.#activate(wide, rows, ffnHidden);
      h = addResidual(
        h,
        linear(
          act,
          w[b + "ffn.fc2.weight"],
          w[b + "ffn.fc2.bias"],
          rows,
          this.#activatedDim(ffnHidden),
          D,
        ),
        residual,
      );
      save(`block.${i}`, h);
    }

    signal?.throwIfAborted();
    const hiddenStates = layerNorm(h, w["final_ln.weight"], w["final_ln.bias"], rows, D, eps);
    save("final_ln", hiddenStates);

    let headInput = hiddenStates,
      headRowCount = rows;
    if (headRows) {
      headInput = new Float32Array(batch * D);
      for (let b = 0; b < batch; b++) {
        const at = (b * length + headRows[b]) * D;
        headInput.set(hiddenStates.subarray(at, at + D), b * D);
      }
      headRowCount = batch;
    }
    let g = linear(headInput, w["head.fc.weight"], w["head.fc.bias"], headRowCount, D, headHidden);
    saveHead("head.fc", g, headHidden);
    g = this.#activate(g, headRowCount, headHidden);
    const actDim = this.#activatedDim(headHidden);
    saveHead("head.act", g, actDim);
    g = layerNorm(g, w["head.ln.weight"], w["head.ln.bias"], headRowCount, actDim, eps);
    saveHead("head.ln", g, actDim);
    // Tied output projection: `g @ embed.weight^T + head.bias`.
    const logits = linear(g, w["embed.weight"], w["head.bias"], headRowCount, actDim, V);
    saveHead("logits", logits, V);

    signal?.throwIfAborted();
    return {
      tokens,
      formatted,
      batch,
      length,
      lengths: prepared
        ? Int32Array.of(prepared.unpaddedLength)
        : unpaddedLengths(tokens, batch, length),
      paddingMask: padMask,
      hiddenStates,
      logits,
      logitPositions: headRows,
      ...(attentions ? { attentions } : {}),
      ...(traces ? { intermediates: traces } : {}),
      timingMs: (globalThis.performance?.now?.() ?? Date.now()) - start,
    };
  }

  run(input, options) {
    return runTask(this, input, options);
  }

  batch(inputs, options) {
    return runBatch(this, inputs, options);
  }

  destroy() {
    this.w = {};
    this.destroyed = true;
  }
}

export async function createCpuEngine({
  baseUrl,
  precision = "fp32",
  read,
  cache = "none",
  onProgress,
  signal,
} = {}) {
  if (typeof baseUrl !== "string" || !baseUrl)
    throw new TypeError("createCpuEngine requires a baseUrl");
  if (!["fp32", "fp16", "int8"].includes(precision))
    throw new RangeError(`Unknown precision: ${precision}`);
  return new AbLang2CPU(
    await loadWeights(`${baseUrl.replace(/\/$/, "")}/${precision}`, {
      read,
      cache,
      onProgress,
      signal,
    }),
  );
}

export const createCpuAbLang2Engine = createCpuEngine;
