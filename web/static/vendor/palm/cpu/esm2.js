/**
 * Reusable, config-driven MIT ESM-2 FP32 CPU reference.
 *
 * Parameterised entirely by `config.esm2`, so the same code runs the published
 * `8M / 35M / 150M / 650M` checkpoints with no hardcoded layer, width or head counts.
 * Mirrors `transformers.models.esm.modeling_esm` exactly:
 *
 *   - `token_dropout` with no `self.training` guard, so it is active in eval mode
 *   - split-half (NeoX-style) RoPE driven by the checkpoint's own `inv_freq` buffer
 *   - pre-LN attention with `head_dim**-0.5` applied to Q BEFORE RoPE (`scaling = 1.0`)
 *   - pre-LN FFN with the exact-erf GELU from the original ESM repo
 *   - a final `emb_layer_norm_after`
 *
 * Zero npm dependencies and zero Node built-ins.
 */
import {
  resolveEsm2Config,
  validateEsm2Config,
} from "../shared/esm2-config.js";
import { decodeTensor } from "../shared/weights.js";

/** `y[r, o] = x[r, :] · w[o, :] + b[o]` for a row-major `[outDim, dim]` weight. */
export function linear(x, w, b, rows, dim, outDim) {
  const y = new Float32Array(rows * outDim);
  for (let r = 0; r < rows; r++) {
    const xi = r * dim;
    for (let o = 0; o < outDim; o++) {
      const wi = o * dim;
      let s0 = 0,
        s1 = 0,
        s2 = 0,
        s3 = 0,
        k = 0;
      for (; k + 3 < dim; k += 4) {
        s0 += x[xi + k] * w[wi + k];
        s1 += x[xi + k + 1] * w[wi + k + 1];
        s2 += x[xi + k + 2] * w[wi + k + 2];
        s3 += x[xi + k + 3] * w[wi + k + 3];
      }
      let s = s0 + s1 + s2 + s3;
      for (; k < dim; k++) s += x[xi + k] * w[wi + k];
      y[r * outDim + o] = s + (b ? b[o] : 0);
    }
  }
  return y;
}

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
 * `erf` to full double precision via the all-positive confluent series
 *   erf(x) = 2x/sqrt(pi) * e^(-x^2) * sum_n (2x^2)^n / (2n+1)!!
 * which has no cancellation; |x| >= 6 is 1 to within double rounding.
 */
export function erf(x) {
  const ax = Math.abs(x);
  if (ax >= 6) return x < 0 ? -1 : 1;
  const x2 = ax * ax;
  let term = 1,
    sum = 1;
  for (let n = 1; n < 400; n++) {
    term *= (2 * x2) / (2 * n + 1);
    sum += term;
    if (term < 1e-17 * sum) break;
  }
  const r = (2 / Math.sqrt(Math.PI)) * ax * Math.exp(-x2) * sum;
  return x < 0 ? -r : r;
}

/** The exact GELU from the original ESM repo (`modeling_esm.py:gelu`). */
export function gelu(x) {
  return x * 0.5 * (1 + erf(x / Math.SQRT2));
}

function geluInPlace(a) {
  for (let i = 0; i < a.length; i++) a[i] = gelu(a[i]);
  return a;
}

/**
 * Split-half RoPE over a `[rows, dim]` buffer whose rows are `(batch, position)`.
 * `cos`/`sin` are `[width, half]` tables; `x1 = x[:half]`, `x2 = x[half:]`.
 */
function applyRope(x, rows, dim, heads, headDim, width, cos, sin) {
  const half = headDim >> 1;
  for (let r = 0; r < rows; r++) {
    const p = r % width,
      off = r * dim,
      tableOff = p * half;
    for (let h = 0; h < heads; h++) {
      const base = off + h * headDim;
      for (let j = 0; j < half; j++) {
        const c = cos[tableOff + j],
          s = sin[tableOff + j],
          a = x[base + j],
          b = x[base + half + j];
        x[base + j] = Math.fround(Math.fround(a * c) - Math.fround(b * s));
        x[base + half + j] = Math.fround(Math.fround(b * c) + Math.fround(a * s));
      }
    }
  }
  return x;
}

function ropeTables(invFreq, width) {
  const half = invFreq.length,
    cos = new Float32Array(width * half),
    sin = new Float32Array(width * half);
  for (let p = 0; p < width; p++)
    for (let j = 0; j < half; j++) {
      const angle = Math.fround(p * invFreq[j]);
      cos[p * half + j] = Math.fround(Math.cos(angle));
      sin[p * half + j] = Math.fround(Math.sin(angle));
    }
  return { cos, sin };
}

/** Bidirectional masked attention; `mask[b * width + j] === 0` keys are dropped. */
function attention(q, k, v, batch, width, dim, heads, headDim, mask) {
  const y = new Float32Array(batch * width * dim),
    probs = new Float32Array(width);
  for (let b = 0; b < batch; b++)
    for (let h = 0; h < heads; h++) {
      const ho = h * headDim;
      for (let i = 0; i < width; i++) {
        const qo = (b * width + i) * dim + ho;
        let max = -Infinity;
        for (let j = 0; j < width; j++) {
          if (mask && !mask[b * width + j]) {
            probs[j] = -Infinity;
            continue;
          }
          const ko = (b * width + j) * dim + ho;
          let s = 0;
          for (let d = 0; d < headDim; d++) s += q[qo + d] * k[ko + d];
          probs[j] = s;
          if (s > max) max = s;
        }
        let sum = 0;
        for (let j = 0; j < width; j++) {
          probs[j] = probs[j] === -Infinity ? 0 : Math.exp(probs[j] - max);
          sum += probs[j];
        }
        const yo = (b * width + i) * dim + ho;
        for (let d = 0; d < headDim; d++) {
          let s = 0;
          for (let j = 0; j < width; j++)
            if (probs[j]) s += probs[j] * v[(b * width + j) * dim + ho + d];
          y[yo + d] = s / sum;
        }
      }
    }
  return y;
}

function addInPlace(x, y) {
  for (let i = 0; i < x.length; i++) x[i] += y[i];
  return x;
}

export class Esm2Cpu {
  /**
   * @param {object} options
   * @param {object} options.config           resolved `config.esm2`
   * @param {object} options.weights          decoded Float32Arrays or loader tensors
   * @param {string} [options.prefix]         weight-name prefix (`esm2.` in every bundle)
   * @param {boolean} [options.embeddingsAttentionMask]
   *   `EsmModel.forward` does NOT forward `attention_mask` into `EsmEmbeddings`, so
   *   upstream computes `token_dropout` against the PADDED width and never zeroes
   *   padded rows. Set true for the per-sequence `attention_mask.sum(-1)` variant.
   */
  constructor({ config, weights, prefix = "esm2.", embeddingsAttentionMask = false }) {
    this.config = validateEsm2Config({ ...resolveEsm2Config(config) });
    this.prefix = prefix;
    this.embeddingsAttentionMask = !!embeddingsAttentionMask;
    this.w = {};
    for (const [name, value] of Object.entries(weights)) {
      if (!name.startsWith(prefix)) continue;
      const key = name.slice(prefix.length);
      if (value instanceof Float32Array) this.w[key] = value;
      else if (value && value.dtype) {
        if (value.inferenceUnused || value.dtype === "I64") continue;
        this.w[key] = decodeTensor(value);
      }
    }
    for (let i = 0; i < this.config.num_layers; i++)
      for (const suffix of [
        "attention.self.query.weight",
        "attention.self.key.weight",
        "attention.self.value.weight",
        "attention.output.dense.weight",
        "attention.LayerNorm.weight",
        "intermediate.dense.weight",
        "output.dense.weight",
        "LayerNorm.weight",
      ])
        this.get(`encoder.layer.${i}.${suffix}`);
    this.get("embeddings.word_embeddings.weight");
    this.get("encoder.emb_layer_norm_after.weight");
  }

  get(name) {
    const t = this.w[name];
    if (!t) throw new Error(`Missing ESM-2 weight ${this.prefix}${name}`);
    return t;
  }

  /** `inv_freq` ships with the checkpoint (FP16-rounded); recomputing it costs 1.5e-4. */
  invFreq(layer) {
    const name = `encoder.layer.${layer}.attention.self.rotary_embeddings.inv_freq`;
    if (this.w[name]) return this.w[name];
    const half = this.config.head_dim >> 1,
      out = new Float32Array(half);
    for (let j = 0; j < half; j++)
      out[j] = Math.fround(
        1 / this.config.rope_theta ** ((2 * j) / this.config.head_dim),
      );
    return out;
  }

  /**
   * @param {Int32Array|number[]} tokens  flat `[batch, width]` token ids
   * @param {Int32Array|number[]} [attentionMask] flat `[batch, width]`, 1 = real token
   * @param {object} [options] `{batch, width, returnIntermediates, signal}`; `batch`
   *   defaults to 1 and `width` to the full token length (a single sequence).
   */
  forward(tokens, attentionMask, options = {}) {
    const {
      batch = 1,
      width = Math.floor(tokens.length / batch),
      returnIntermediates = false,
      signal,
    } = options;
    signal?.throwIfAborted();
    const cfg = this.config,
      ids = Int32Array.from(tokens),
      mask = attentionMask ? Int32Array.from(attentionMask) : null;
    if (!Number.isSafeInteger(batch) || batch < 1)
      throw new RangeError("batch must be a positive integer");
    if (!Number.isSafeInteger(width) || width < 1)
      throw new RangeError("width must be a positive integer");
    if (ids.length !== batch * width)
      throw new RangeError("Token grid does not match batch * width");
    if (mask && mask.length !== ids.length)
      throw new RangeError("attention_mask length must match the token grid");
    for (let i = 0; i < ids.length; i++)
      if (!Number.isInteger(ids[i]) || ids[i] < 0 || ids[i] >= cfg.vocab_size)
        throw new RangeError(`Token id out of range at ${i}: ${ids[i]}`);
    return this.#run(
      ids,
      mask,
      batch,
      width,
      cfg.hidden_size,
      cfg.num_heads,
      cfg.head_dim,
      cfg.intermediate_size,
      cfg.layer_norm_eps,
      { returnIntermediates, signal },
    );
  }

  #run(ids, mask, batch, width, D, H, dh, F, eps, { returnIntermediates, signal }) {
    const cfg = this.config,
      rows = batch * width,
      traces = {};
    const save = (name, value) => {
      if (returnIntermediates) traces[name] = value;
    };
    const embed = this.get("embeddings.word_embeddings.weight");
    let x = new Float32Array(rows * D);
    for (let r = 0; r < rows; r++) {
      const id = ids[r];
      // `masked_fill(input_ids == mask_token_id, 0.0)` precedes the rescale.
      if (id !== cfg.mask_token_id)
        x.set(embed.subarray(id * D, (id + 1) * D), r * D);
    }
    if (cfg.token_dropout) {
      const k = Math.fround(1 - cfg.mask_ratio_train);
      for (let b = 0; b < batch; b++) {
        let masked = 0,
          srcLength = width;
        for (let t = 0; t < width; t++)
          if (ids[b * width + t] === cfg.mask_token_id) masked++;
        if (this.embeddingsAttentionMask && mask) {
          srcLength = 0;
          for (let t = 0; t < width; t++) srcLength += mask[b * width + t];
        }
        const denominator = Math.fround(1 - Math.fround(masked / srcLength));
        if (!(denominator > 0))
          throw new RangeError("token_dropout: every token is masked");
        for (let i = b * width * D; i < (b + 1) * width * D; i++)
          x[i] = Math.fround(Math.fround(x[i] * k) / denominator);
      }
      if (this.embeddingsAttentionMask && mask)
        for (let r = 0; r < rows; r++)
          if (!mask[r]) x.fill(0, r * D, (r + 1) * D);
    }
    save("embedding", x.slice());
    for (let layer = 0; layer < cfg.num_layers; layer++) {
      signal?.throwIfAborted();
      const p = `encoder.layer.${layer}.`,
        hLn = layerNorm(
          x,
          this.get(p + "attention.LayerNorm.weight"),
          this.get(p + "attention.LayerNorm.bias"),
          rows,
          D,
          eps,
        );
      const q = linear(
          hLn,
          this.get(p + "attention.self.query.weight"),
          this.get(p + "attention.self.query.bias"),
          rows,
          D,
          D,
        ),
        kk = linear(
          hLn,
          this.get(p + "attention.self.key.weight"),
          this.get(p + "attention.self.key.bias"),
          rows,
          D,
          D,
        ),
        vv = linear(
          hLn,
          this.get(p + "attention.self.value.weight"),
          this.get(p + "attention.self.value.bias"),
          rows,
          D,
          D,
        );
      // ESM scales Q (not the logits) and does it BEFORE RoPE; `scaling = 1.0`.
      const qScale = Math.fround(dh ** -0.5);
      for (let i = 0; i < q.length; i++) q[i] = Math.fround(q[i] * qScale);
      const { cos, sin } = ropeTables(this.invFreq(layer), width);
      applyRope(q, rows, D, H, dh, width, cos, sin);
      applyRope(kk, rows, D, H, dh, width, cos, sin);
      const context = attention(q, kk, vv, batch, width, D, H, dh, mask);
      const attnOut = linear(
        context,
        this.get(p + "attention.output.dense.weight"),
        this.get(p + "attention.output.dense.bias"),
        rows,
        D,
        D,
      );
      addInPlace(attnOut, x);
      const ffnLn = layerNorm(
          attnOut,
          this.get(p + "LayerNorm.weight"),
          this.get(p + "LayerNorm.bias"),
          rows,
          D,
          eps,
        ),
        inter = geluInPlace(
          linear(
            ffnLn,
            this.get(p + "intermediate.dense.weight"),
            this.get(p + "intermediate.dense.bias"),
            rows,
            D,
            F,
          ),
        );
      x = linear(
        inter,
        this.get(p + "output.dense.weight"),
        this.get(p + "output.dense.bias"),
        rows,
        F,
        D,
      );
      addInPlace(x, attnOut);
      save(`layer.${layer}`, x.slice());
    }
    const lastHiddenState = layerNorm(
      x,
      this.get("encoder.emb_layer_norm_after.weight"),
      this.get("encoder.emb_layer_norm_after.bias"),
      rows,
      D,
      eps,
    );
    save("emb_layer_norm_after", lastHiddenState.slice());
    save("last_hidden_state", lastHiddenState.slice());
    if (returnIntermediates) {
      traces.tokens = ids;
      if (mask) traces.attention_mask = mask;
    }
    return {
      tokens: ids,
      attentionMask: mask,
      batch,
      width,
      hiddenSize: D,
      lastHiddenState,
      ...(returnIntermediates ? { intermediates: traces } : {}),
    };
  }
}

/** `lastHiddenState[b, start : start + count]` as a dense `[count, D]` block. */
export function sliceRows(lastHiddenState, { batch, width, hiddenSize }, b, start, count) {
  if (b < 0 || b >= batch) throw new RangeError("Batch index out of range");
  if (start < 0 || count < 0 || start + count > width)
    throw new RangeError("Row slice out of range");
  const from = (b * width + start) * hiddenSize;
  return lastHiddenState.slice(from, from + count * hiddenSize);
}

/** Conventional residue window `[:, 1:L+1]` for the reusable backbone. */
export function residueEmbeddings(out, b, length) {
  return sliceRows(out.lastHiddenState, out, b, 1, length);
}

/**
 * The upstream PALM slice `last_hidden_state[b, :s_len]` (`embedders.py:177`), which
 * keeps `<cls>` at row 0 and drops the final residue and `<eos>`.
 */
export function palmInputSlice(out, b, length) {
  return sliceRows(out.lastHiddenState, out, b, 0, length);
}

export function meanPool(rows, count, dim) {
  const out = new Float32Array(dim);
  for (let r = 0; r < count; r++)
    for (let d = 0; d < dim; d++) out[d] += rows[r * dim + d];
  for (let d = 0; d < dim; d++) out[d] /= count;
  return out;
}
