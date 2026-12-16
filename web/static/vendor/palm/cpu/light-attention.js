/**
 * Complete PALM LightAttention FP32 CPU reference
 * (`src/helpers/pytorch/light_attention.py:139-243`, unmodified upstream semantics).
 *
 *   x [B, H, T]  (zero-padded by LA_custom_collate, then permuted)
 *   o       = feature_convolution(x)             Conv1d(H, H, K, padding=K//2)
 *   a       = attention_convolution(x)           Conv1d(H, H, K, padding=K//2)
 *   a       = a.masked_fill(mask[:, None, :] == False, -1e9)
 *   applied = o * softmax(a, dim=-1)             softmax over T, per channel
 *   logits  = mlp(applied.permute(0, 2, 1).flatten(0, 1))
 *   score   = reduce(logits, mask)
 *
 * `Dropout` is inert in `eval()` and `BatchNorm1d` runs on its stored running
 * statistics, so both are folded into the arithmetic below.
 *
 * Zero npm dependencies and zero Node built-ins.
 */
import { linear } from "./esm2.js";
import {
  convOutputDim,
  POST_ATTENTION_MODES,
  REDUCTION_MODES,
} from "../shared/esm2-config.js";

/** Upstream's padding fill before the attention softmax and the reduction softmax. */
export const MASK_FILL = -1e9;
export const BATCHNORM_EPS = 1e-5;

/**
 * Conv1d over `[B, CI, T]` with the exported `[CI * KW, CO]` weight layout
 * (row `ci * KW + kw`, column `co`) and symmetric `padding = floor(KW / 2)`.
 */
export function conv1d(x, weight, bias, { batch, inChannels, outChannels, kernelSize, length }) {
  if (x.length !== batch * inChannels * length)
    throw new RangeError("Conv1d input does not match [batch, inChannels, length]");
  if (weight.length !== inChannels * kernelSize * outChannels)
    throw new RangeError("Conv1d weight does not match [inChannels * kernelSize, outChannels]");
  const padding = kernelSize >> 1,
    out = new Float32Array(batch * outChannels * length),
    acc = new Float64Array(length);
  for (let b = 0; b < batch; b++)
    for (let co = 0; co < outChannels; co++) {
      acc.fill(bias ? bias[co] : 0);
      for (let ci = 0; ci < inChannels; ci++) {
        const xo = (b * inChannels + ci) * length;
        for (let kw = 0; kw < kernelSize; kw++) {
          const wv = weight[(ci * kernelSize + kw) * outChannels + co];
          if (wv === 0) continue;
          const shift = kw - padding,
            from = Math.max(0, -shift),
            to = Math.min(length, length - shift);
          for (let t = from; t < to; t++) acc[t] += wv * x[xo + t + shift];
        }
      }
      out.set(acc, (b * outChannels + co) * length);
    }
  return out;
}

/** `softmax(masked_fill(a, -1e9), dim=-1)` over T, independently per `(b, channel)`. */
export function maskedSoftmaxOverLength(a, mask, { batch, channels, length }) {
  const out = new Float32Array(a.length);
  for (let b = 0; b < batch; b++)
    for (let c = 0; c < channels; c++) {
      const off = (b * channels + c) * length;
      let max = -Infinity;
      for (let t = 0; t < length; t++) {
        const v = mask && !mask[b * length + t] ? MASK_FILL : a[off + t];
        out[off + t] = v;
        if (v > max) max = v;
      }
      let sum = 0;
      for (let t = 0; t < length; t++) {
        const e = Math.exp(out[off + t] - max);
        out[off + t] = e;
        sum += e;
      }
      for (let t = 0; t < length; t++) out[off + t] /= sum;
    }
  return out;
}

/** `masked_fill(a, mask == False, -1e9)` as a materialised tensor (trace parity). */
export function maskFill(a, mask, { batch, channels, length }, value = MASK_FILL) {
  const out = Float32Array.from(a);
  if (!mask) return out;
  for (let b = 0; b < batch; b++)
    for (let t = 0; t < length; t++)
      if (!mask[b * length + t])
        for (let c = 0; c < channels; c++) out[(b * channels + c) * length + t] = value;
  return out;
}

/** `(o * weights).permute(0, 2, 1)`: `[B, C, T]` -> `[B, T, C]`. */
export function applyAttention(o, weights, { batch, channels, length }) {
  const out = new Float32Array(o.length);
  for (let b = 0; b < batch; b++)
    for (let c = 0; c < channels; c++) {
      const src = (b * channels + c) * length;
      for (let t = 0; t < length; t++)
        out[(b * length + t) * channels + c] = o[src + t] * weights[src + t];
    }
  return out;
}

export function relu(a) {
  for (let i = 0; i < a.length; i++) if (a[i] < 0) a[i] = 0;
  return a;
}

/** `BatchNorm1d(C)` in eval mode: running statistics, `eps = 1e-5`. */
export function batchNorm1d(a, weight, bias, runningMean, runningVar, rows, channels, eps = BATCHNORM_EPS) {
  const scale = new Float64Array(channels),
    shift = new Float64Array(channels);
  for (let c = 0; c < channels; c++) {
    scale[c] = weight[c] / Math.sqrt(runningVar[c] + eps);
    shift[c] = bias[c] - runningMean[c] * scale[c];
  }
  for (let r = 0; r < rows; r++)
    for (let c = 0; c < channels; c++) {
      const i = r * channels + c;
      a[i] = a[i] * scale[c] + shift[c];
    }
  return a;
}

export function sigmoid(z) {
  return z >= 0 ? 1 / (1 + Math.exp(-z)) : Math.exp(z) / (1 + Math.exp(z));
}

/**
 * Post-attention head. Layer indices follow `nn.Sequential`, so the inert `Dropout`
 * and the `ReLU` occupy slots that carry no weights:
 *   mlp:      0 Linear(D, 32) | 2 ReLU | 3 BatchNorm1d(32) | 4 Linear(32, out)
 *   mlp_deep: 0 Linear(D, 256) | 3 Linear(256, 64) | 6 Linear(64, 32) | 8 BN | 9 Linear
 *   linear:   0 Linear(D, out)
 */
export function postAttentionMlp(x, w, prefix, rows, dim, { postAttention, outputDim }) {
  if (!POST_ATTENTION_MODES.includes(postAttention))
    throw new RangeError(
      `Provided option for post-attention ${postAttention} is not supported`,
    );
  const get = (name) => {
    const t = w[prefix + name];
    if (!t) throw new Error(`Missing head weight ${prefix}${name}`);
    return t;
  };
  const dense = (input, idx, inDim, outDim_) =>
    linear(input, get(`mlp.${idx}.weight`), get(`mlp.${idx}.bias`), rows, inDim, outDim_);
  if (postAttention === "linear") return dense(x, 0, dim, outputDim);
  if (postAttention === "mlp") {
    const h = relu(dense(x, 0, dim, 32));
    batchNorm1d(
      h,
      get("mlp.3.weight"),
      get("mlp.3.bias"),
      get("mlp.3.running_mean"),
      get("mlp.3.running_var"),
      rows,
      32,
    );
    return dense(h, 4, 32, outputDim);
  }
  let h = relu(dense(x, 0, dim, 256));
  h = relu(dense(h, 3, 256, 64));
  h = relu(dense(h, 6, 64, 32));
  batchNorm1d(
    h,
    get("mlp.8.weight"),
    get("mlp.8.bias"),
    get("mlp.8.running_mean"),
    get("mlp.8.running_var"),
    rows,
    32,
  );
  return dense(h, 9, 32, outputDim);
}

/**
 * Every reduction branch of upstream `forward`. Returns the reported residue track
 * (`o_unflattened`, post-sigmoid for all modes except `sum`) and the sequence score.
 *
 * `weighted_mean_three` derives its weights from the PRE-sigmoid logits with the
 * learnable `temperature.clamp(min=0.01)` and weights the POST-sigmoid probabilities;
 * `weighted_mean` instead softmaxes the post-sigmoid values. The two are different
 * tensors and must not be conflated.
 */
export function reduceLogits(logits, mask, { batch, length, reductionMode, temperature }) {
  if (!REDUCTION_MODES.includes(reductionMode))
    throw new RangeError(`Unknown reduction mode: ${reductionMode}`);
  const residueProbs = new Float32Array(batch * length),
    seqScore = new Float32Array(batch),
    on = (b, t) => !mask || !!mask[b * length + t];
  const softmaxOver = (values, b, scale = 1) => {
    const weights = new Float64Array(length);
    let max = -Infinity;
    for (let t = 0; t < length; t++) {
      weights[t] = (on(b, t) ? values[b * length + t] : MASK_FILL) / scale;
      if (weights[t] > max) max = weights[t];
    }
    let sum = 0;
    for (let t = 0; t < length; t++) {
      weights[t] = Math.exp(weights[t] - max);
      sum += weights[t];
    }
    for (let t = 0; t < length; t++) weights[t] /= sum;
    return weights;
  };
  if (reductionMode === "sum") {
    for (let b = 0; b < batch; b++) {
      let sum = 0;
      for (let t = 0; t < length; t++) {
        const v = on(b, t) ? logits[b * length + t] : 0;
        residueProbs[b * length + t] = v;
        sum += v;
      }
      seqScore[b] = sigmoid(sum);
    }
    return { residueProbs, seqScore };
  }
  for (let i = 0; i < residueProbs.length; i++) residueProbs[i] = sigmoid(logits[i]);
  if (reductionMode === "max") {
    for (let b = 0; b < batch; b++) {
      let best = -Infinity;
      for (let t = 0; t < length; t++) {
        if (!on(b, t)) residueProbs[b * length + t] = 0;
        best = Math.max(best, residueProbs[b * length + t]);
      }
      seqScore[b] = best;
    }
    return { residueProbs, seqScore };
  }
  if (reductionMode === "mean") {
    for (let b = 0; b < batch; b++) {
      let sum = 0,
        n = 0;
      for (let t = 0; t < length; t++) {
        if (!on(b, t)) {
          // Upstream fills padding with NaN and calls torch.nanmean.
          residueProbs[b * length + t] = NaN;
          continue;
        }
        sum += residueProbs[b * length + t];
        n++;
      }
      seqScore[b] = sum / n;
    }
    return { residueProbs, seqScore };
  }
  const scale =
    reductionMode === "weighted_mean_three" ? Math.max(temperature, 0.01) : 1;
  for (let b = 0; b < batch; b++) {
    const weights = softmaxOver(
      reductionMode === "weighted_mean" ? residueProbs : logits,
      b,
      scale,
    );
    let sum = 0;
    for (let t = 0; t < length; t++) sum += residueProbs[b * length + t] * weights[t];
    seqScore[b] =
      reductionMode === "weighted_mean" ? sum : Math.min(sum, 1);
  }
  return { residueProbs, seqScore };
}

/**
 * One fold of the LightAttention head over a padded `[B, T, H]` embedding batch.
 *
 * @param {Float32Array} embeddings zero-padded `[batch, length, dim]` (row-major)
 * @param {Int32Array} mask         `[batch, length]`, 1 for real residues
 */
export function lightAttentionForward(
  embeddings,
  mask,
  { weights, prefix, config, batch, length, reductionMode, returnIntermediates = false, signal },
) {
  signal?.throwIfAborted();
  const dim = config.embeddings_dim,
    outChannels = convOutputDim(config),
    kernelSize = config.kernel_size,
    mode = reductionMode ?? config.reduction_mode,
    outputDim = config.output_dim;
  if (embeddings.length !== batch * length * dim)
    throw new RangeError("Embeddings do not match [batch, length, embeddings_dim]");
  if (mask && mask.length !== batch * length)
    throw new RangeError("Head mask does not match [batch, length]");
  if (!REDUCTION_MODES.includes(mode))
    throw new RangeError(`Unknown reduction mode: ${mode}`);
  const get = (name) => {
    const t = weights[prefix + name];
    if (!t) throw new Error(`Missing head weight ${prefix}${name}`);
    return t;
  };
  // LA_custom_collate hands the module [B, H, T]; permute the [B, T, H] rows once.
  const x = new Float32Array(batch * dim * length);
  for (let b = 0; b < batch; b++)
    for (let t = 0; t < length; t++)
      for (let c = 0; c < dim; c++)
        x[(b * dim + c) * length + t] = embeddings[(b * length + t) * dim + c];
  const geometry = { batch, inChannels: dim, outChannels, kernelSize, length },
    channels = { batch, channels: outChannels, length };
  const featureConv = conv1d(
      x,
      get("feature_convolution.weight"),
      get("feature_convolution.bias"),
      geometry,
    ),
    attentionConv = conv1d(
      x,
      get("attention_convolution.weight"),
      get("attention_convolution.bias"),
      geometry,
    );
  const attentionWeights = maskedSoftmaxOverLength(attentionConv, mask, channels),
    attentionApplied = applyAttention(featureConv, attentionWeights, channels);
  signal?.throwIfAborted();
  const rows = batch * length,
    mlpLogits = postAttentionMlp(attentionApplied, weights, prefix, rows, outChannels, {
      postAttention: config.post_attention,
      outputDim,
    });
  // output_dim > 1 is averaged to a single logit per row before the reduction.
  const logits = new Float32Array(rows);
  for (let r = 0; r < rows; r++) {
    let s = 0;
    for (let j = 0; j < outputDim; j++) s += mlpLogits[r * outputDim + j];
    logits[r] = outputDim > 1 ? s / outputDim : s;
  }
  const temperature = mode === "weighted_mean_three" ? get("temperature")[0] : 1,
    { residueProbs, seqScore } = reduceLogits(logits, mask, {
      batch,
      length,
      reductionMode: mode,
      temperature,
    });
  const result = {
    batch,
    length,
    channels: outChannels,
    reductionMode: mode,
    mask,
    mlpLogits,
    residueProbs,
    seqScore,
    ...(mode === "weighted_mean_three" ? { temperature } : {}),
  };
  if (returnIntermediates)
    result.intermediates = {
      padded_input: x,
      mask,
      feature_conv: featureConv,
      attention_conv: attentionConv,
      attention_masked: maskFill(attentionConv, mask, channels),
      attention_weights: attentionWeights,
      attention_applied: attentionApplied,
      mlp_logits: mlpLogits,
      residue_probs: residueProbs,
      seq_score: seqScore,
      ...(mode === "weighted_mean_three"
        ? { temperature: Float32Array.of(temperature) }
        : {}),
    };
  return result;
}
